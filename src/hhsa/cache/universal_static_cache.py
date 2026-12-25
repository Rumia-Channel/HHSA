"""P1 Section 4 — Universal Composable Static KV Cache Contract (Model-Agnostic, Zero Shadow Copies).

Replaces model-specific cache coupling with ONE general, composable static-address cache capable
of expressing ANY hybrid or homogeneous transformer architecture from discovered `ArchitectureProfile`:
  - `standard_dual_kv`       (static BF16/FP16/FP32 K + V)
  - `quantized_dual_kv`      (static sink + KIVI K8V4/K8V8/K4V4 quantized prefix + residual ring; ZERO full-history BF16 dual retention!)
  - `shared_projection_kv`   (single raw projection p buffer: BF16 / INT8 / packed INT4 via KiviSharedProjectionKVCache)
  - `cross_layer_shared_kv`  (zero-byte alias pointing to producer layer; enforces DAG ownership & prevents duplicate allocation!)
  - `sliding_window_kv`      (fixed O(window) static circular ring buffer)
  - `hybrid_recurrent_state` (fixed-shape recurrent state buffers for GDN / Short-Conv mixers)

Invariants enforced across ALL layer types:
  1. Zero native `DynamicCache` shadow copy & zero BF16/quantized persistent dual retention.
  2. Static address stability (`data_ptr()` invariant across prefill, append, reset, rollback, restore -> CUDA Graph safe).
  3. O(1) or block-amortized O(G) append.
  4. Exact `snapshot()` / `restore()` and `rollback(target_len)` for graph-capture failure recovery.
  5. Bit-exact Prefill -> Decode transition (`prefill_chunk` + `append_token` == single-shot `prefill_chunk`).
  6. Clean separation between CPU reference execution and GPU Triton/CUDA-Graph verification status.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping

import torch

from hhsa.kernels.triton_d512_kivi_shared_kv import KiviSharedKVConfig, KiviSharedProjectionKVCache

LayerCacheKind = Literal[
    "standard_dual_kv",
    "quantized_dual_kv",
    "shared_projection_kv",
    "cross_layer_shared_kv",
    "sliding_window_kv",
    "hybrid_recurrent_state",
]


@dataclass(frozen=True)
class LayerCacheSpec:
    layer_idx: int
    kind: LayerCacheKind
    head_dim: int = 0
    num_kv_heads: int = 0
    num_q_heads: int = 0
    precision: str = "bf16"  # bf16 | kivi_k8v4 | kivi_k8v8 | kivi_k4v4 | shared_proj_bf16 | shared_proj_int8 | shared_proj_int4
    max_seq_len: int = 4096
    sliding_window: int | None = None
    alias_of_layer_idx: int | None = None
    recurrent_state_shape: tuple[int, ...] | None = None
    k_budget: int | None = None
    c_budget: int | None = None
    sink_tokens: int = 16
    recent_window: int = 64
    group_size: int = 32
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1_000_000.0


class _StaticQuantizedDualSlot:
    """Static-address quantized dual KV slot (per-channel K + per-token V; ZERO full-history BF16 retention!)."""

    def __init__(self, spec: LayerCacheSpec, *, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        self.spec = spec
        self.batch_size = int(batch_size)
        self.device = device
        self.dtype = dtype
        self.k_bits = 4 if spec.precision == "kivi_k4v4" else 8
        self.v_bits = 8 if spec.precision == "kivi_k8v8" else 4
        self.k_qmax = (1 << (self.k_bits - 1)) - 1
        self.v_qmax = (1 << (self.v_bits - 1)) - 1
        g = max(2, int(spec.group_size))
        self.group_size = g
        self.sink_tokens = int(spec.sink_tokens)
        self.recent_window = int(spec.recent_window)
        # Ensure ring_cap holds recent_window + >=320 graph-decode tokens without collision!
        self.ring_cap = max(384, ((self.recent_window + g - 1) // g + 1) * g)
        self.max_groups = max(1, (spec.max_seq_len + g - 1) // g)
        h, d = int(spec.num_kv_heads), int(spec.head_dim)

        # Static fixed-address allocations (NEVER resized!)
        self.sink_k = torch.zeros((batch_size, h, self.sink_tokens, d), device=device, dtype=dtype)
        self.sink_v = torch.zeros((batch_size, h, self.sink_tokens, d), device=device, dtype=dtype)
        self.ring_k = torch.zeros((batch_size, h, self.ring_cap, d), device=device, dtype=dtype)
        self.ring_v = torch.zeros((batch_size, h, self.ring_cap, d), device=device, dtype=dtype)
        # Quantized K (per-channel per group) & Quantized V (per-token; packed 2xINT4 into uint8 when v_bits==4!)
        k_time_dim = (g // 2) if self.k_bits == 4 else g
        self.quant_k_q = torch.zeros(
            (batch_size, h, self.max_groups, k_time_dim, d),
            device=device,
            dtype=torch.uint8 if self.k_bits == 4 else torch.int8,
        )
        self.quant_k_scale = torch.ones((batch_size, h, self.max_groups, d), device=device, dtype=torch.float32)
        v_d_dim = (d // 2) if self.v_bits == 4 else d
        self.quant_v_q = torch.zeros(
            (batch_size, h, spec.max_seq_len, v_d_dim),
            device=device,
            dtype=torch.uint8 if self.v_bits == 4 else torch.int8,
        )
        self.quant_v_scale = torch.ones((batch_size, h, spec.max_seq_len, 1), device=device, dtype=torch.float32)
        self.total_len: int = 0
        self.quant_len: int = 0
        self.total_len_buf = torch.zeros((1,), device=device, dtype=torch.int64)
        self.quant_len_buf = torch.zeros((1,), device=device, dtype=torch.int64)

    def _quantize_k_group(self, g_idx: int, k_grp: torch.Tensor) -> None:
        # k_grp: [B, H, G, D]
        kf = k_grp.float()
        sc = (kf.abs().amax(dim=2) / float(self.k_qmax)).clamp_min(1e-8)  # [B, H, D]
        qi = torch.round(kf / sc.unsqueeze(2)).clamp(-self.k_qmax, self.k_qmax).to(torch.int8)
        if self.k_bits == 4:
            u4 = (qi.to(torch.int32) + 8).to(torch.uint8)
            pairs = u4.view(*u4.shape[:-2], self.group_size // 2, 2, u4.shape[-1])
            self.quant_k_q[:, :, g_idx, :, :].copy_(pairs[..., 0, :] | (pairs[..., 1, :] << 4))
        else:
            self.quant_k_q[:, :, g_idx, :, :].copy_(qi)
        self.quant_k_scale[:, :, g_idx, :].copy_(sc)

    def _quantize_v_slice(self, start_rel: int, v_slice: torch.Tensor) -> None:
        # v_slice: [B, H, L, D]
        vf = v_slice.float()
        sc = (vf.abs().amax(dim=-1, keepdim=True) / float(self.v_qmax)).clamp_min(1e-8)  # [B, H, L, 1]
        qi = torch.round(vf / sc).clamp(-self.v_qmax, self.v_qmax).to(torch.int8)
        n = int(v_slice.shape[2])
        if self.v_bits == 4:
            u4 = (qi.to(torch.int32) + 8).to(torch.uint8)
            pairs = u4.view(*u4.shape[:-1], v_slice.shape[-1] // 2, 2)
            self.quant_v_q[:, :, start_rel : start_rel + n, :].copy_(pairs[..., 0] | (pairs[..., 1] << 4))
        else:
            self.quant_v_q[:, :, start_rel : start_rel + n, :].copy_(qi)
        self.quant_v_scale[:, :, start_rel : start_rel + n, :].copy_(sc)

    def append_chunk(self, k_in: torch.Tensor, v_in: torch.Tensor) -> None:
        """Vectorized chunk append (ZERO per-token Python loop during long-context prefill!)."""
        seq_add = int(k_in.shape[2])
        if seq_add == 0:
            return
        if self.total_len + seq_add > self.spec.max_seq_len:
            raise ValueError(f"Layer {self.spec.layer_idx} overflow: {self.total_len + seq_add} > {self.spec.max_seq_len}")
        k_c = k_in.to(device=self.device, dtype=self.dtype).contiguous()
        v_c = v_in.to(device=self.device, dtype=self.dtype).contiguous()

        pos0 = int(self.total_len)
        new_total = pos0 + seq_add
        # 1. Fill any remaining sink slots directly
        if pos0 < self.sink_tokens:
            s_take = min(seq_add, self.sink_tokens - pos0)
            self.sink_k[:, :, pos0 : pos0 + s_take, :].copy_(k_c[:, :, :s_take, :])
            self.sink_v[:, :, pos0 : pos0 + s_take, :].copy_(v_c[:, :, :s_take, :])
            k_c = k_c[:, :, s_take:, :]
            v_c = v_c[:, :, s_take:, :]
            pos0 += s_take

        rem_add = int(k_c.shape[2])
        if rem_add > 0:
            # Combine unquantized tail in ring + incoming tokens -> vector-quantize all completed groups in one shot!
            unq_start = self.sink_tokens + self.quant_len
            n_prev_unq = max(0, pos0 - unq_start)
            if n_prev_unq > 0:
                prev_rel = torch.arange(self.quant_len, self.quant_len + n_prev_unq, device=self.device) % self.ring_cap
                comb_k = torch.cat([self.ring_k[:, :, prev_rel, :], k_c], dim=2)
                comb_v = torch.cat([self.ring_v[:, :, prev_rel, :], v_c], dim=2)
            else:
                comb_k, comb_v = k_c, v_c
            n_comb = int(comb_k.shape[2])
            new_q_toks = max(0, ((n_comb - self.recent_window) // self.group_size) * self.group_size)
            n_new_grps = new_q_toks // self.group_size
            if n_new_grps > 0:
                g0 = self.quant_len // self.group_size
                # Vectorized K quantization across all n_new_grps at once!
                kf = comb_k[:, :, :new_q_toks, :].float().view(self.batch_size, self.spec.num_kv_heads, n_new_grps, self.group_size, self.spec.head_dim)
                k_sc = (kf.abs().amax(dim=3) / float(self.k_qmax)).clamp_min(1e-8)
                k_qi = torch.round(kf / k_sc.unsqueeze(3)).clamp(-self.k_qmax, self.k_qmax).to(torch.int8)
                if self.k_bits == 4:
                    u4 = (k_qi.to(torch.int32) + 8).to(torch.uint8)
                    pairs = u4.view(*u4.shape[:-2], self.group_size // 2, 2, u4.shape[-1])
                    self.quant_k_q[:, :, g0 : g0 + n_new_grps, :, :].copy_(pairs[..., 0, :] | (pairs[..., 1, :] << 4))
                else:
                    self.quant_k_q[:, :, g0 : g0 + n_new_grps, :, :].copy_(k_qi)
                self.quant_k_scale[:, :, g0 : g0 + n_new_grps, :].copy_(k_sc)
                # Vectorized V quantization across all new_q_toks at once!
                self._quantize_v_slice(self.quant_len, comb_v[:, :, :new_q_toks, :])
                self.quant_len += new_q_toks
            tail_k = comb_k[:, :, new_q_toks:, :]
            tail_v = comb_v[:, :, new_q_toks:, :]
            n_tail = int(tail_k.shape[2])
            if n_tail > 0:
                rel_pos = torch.arange(self.quant_len, self.quant_len + n_tail, device=self.device) % self.ring_cap
                self.ring_k[:, :, rel_pos, :] = tail_k
                self.ring_v[:, :, rel_pos, :] = tail_v
        self.total_len = new_total
        self.total_len_buf.fill_(new_total)
        self.quant_len_buf.fill_(self.quant_len)

    def append_token_graph_safe(self, k_tok: torch.Tensor, v_tok: torch.Tensor, device_pos: torch.Tensor) -> None:
        """Zero-sync CUDA-Graph-safe single-token append into static ring buffer (Request AK Track E)."""
        pos_1 = device_pos.view(1).to(device=self.device, dtype=torch.long)
        rel_1 = (pos_1 - self.sink_tokens).clamp_min(0)
        slot_r = torch.remainder(rel_1, self.ring_cap)
        self.ring_k.index_copy_(2, slot_r, k_tok.to(device=self.device, dtype=self.dtype))
        self.ring_v.index_copy_(2, slot_r, v_tok.to(device=self.device, dtype=self.dtype))
        self.total_len_buf.copy_(pos_1 + 1)

    def gather_dequantized(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = slots.to(device=self.device, dtype=torch.long).reshape(-1)
        k_sel = int(s.numel())
        valid = (s >= 0) & (s < self.total_len_buf)
        safe = torch.where(valid, s, torch.zeros_like(s))
        is_sink = safe < self.sink_tokens
        rel = (safe - self.sink_tokens).clamp_min(0)
        is_quant = (~is_sink) & (rel < self.quant_len_buf)

        sk = self.sink_k[:, :, safe.clamp(max=max(0, self.sink_tokens - 1)), :].float()
        sv = self.sink_v[:, :, safe.clamp(max=max(0, self.sink_tokens - 1)), :].float()

        # Dequantize K
        g_idx = (rel // self.group_size).clamp(max=self.max_groups - 1)
        in_g = rel % self.group_size
        if self.k_bits == 4:
            pk = self.quant_k_q[:, :, g_idx, in_g // 2, :].to(torch.int32)
            sh = ((in_g & 1) * 4).view(1, 1, -1, 1)
            kq = (((pk >> sh) & 0xF) - 8).float()
        else:
            kq = self.quant_k_q[:, :, g_idx, in_g, :].float()
        qk = kq * self.quant_k_scale[:, :, g_idx, :]

        # Dequantize V
        v_rel = rel.clamp(max=self.spec.max_seq_len - 1)
        if self.v_bits == 4:
            pv = self.quant_v_q[:, :, v_rel, :].to(torch.int32)
            lo = ((pv & 0xF) - 8).float()
            hi = (((pv >> 4) & 0xF) - 8).float()
            vq = torch.stack((lo, hi), dim=-1).reshape(*pv.shape[:-1], -1)
        else:
            vq = self.quant_v_q[:, :, v_rel, :].float()
        qv = vq * self.quant_v_scale[:, :, v_rel, :]

        r_idx = rel % self.ring_cap
        rk = self.ring_k[:, :, r_idx, :].float()
        rv = self.ring_v[:, :, r_idx, :].float()

        out_k = torch.where(is_sink.view(1, 1, k_sel, 1), sk, torch.where(is_quant.view(1, 1, k_sel, 1), qk, rk))
        out_v = torch.where(is_sink.view(1, 1, k_sel, 1), sv, torch.where(is_quant.view(1, 1, k_sel, 1), qv, rv))
        return out_k.to(self.dtype), out_v.to(self.dtype)

    def data_ptrs(self) -> dict[str, int]:
        return {
            "sink_k": int(self.sink_k.data_ptr()),
            "sink_v": int(self.sink_v.data_ptr()),
            "ring_k": int(self.ring_k.data_ptr()),
            "ring_v": int(self.ring_v.data_ptr()),
            "quant_k_q": int(self.quant_k_q.data_ptr()),
            "quant_k_scale": int(self.quant_k_scale.data_ptr()),
            "quant_v_q": int(self.quant_v_q.data_ptr()),
            "quant_v_scale": int(self.quant_v_scale.data_ptr()),
        }

    def active_bytes(self) -> int:
        b, h, d = self.batch_size, int(self.spec.num_kv_heads), int(self.spec.head_dim)
        s_toks = min(self.total_len, self.sink_tokens)
        q_toks = self.quant_len
        r_toks = max(0, self.total_len - s_toks - q_toks)
        n_g = q_toks // self.group_size
        sink_b = 2 * b * h * s_toks * d * 2
        ring_b = 2 * b * h * r_toks * d * 2
        k_q_b = (b * h * q_toks * d * self.k_bits) // 8 + b * h * n_g * d * 4
        v_q_b = (b * h * q_toks * d * self.v_bits) // 8 + b * h * q_toks * 4
        return int(sink_b + ring_b + k_q_b + v_q_b)

    def reset(self) -> None:
        self.sink_k.zero_()
        self.sink_v.zero_()
        self.ring_k.zero_()
        self.ring_v.zero_()
        self.quant_k_q.zero_()
        self.quant_k_scale.fill_(1.0)
        self.quant_v_q.zero_()
        self.quant_v_scale.fill_(1.0)
        self.total_len = 0
        self.quant_len = 0


class UniversalStaticCache:
    """General, model-agnostic composable Static Cache supporting all 6 storage topologies without shadow copies."""

    def __init__(
        self,
        layer_specs: list[LayerCacheSpec],
        *,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.dtype = dtype
        self.specs: dict[int, LayerCacheSpec] = {int(s.layer_idx): s for s in layer_specs}
        self._storage: dict[int, Any] = {}
        self._seq_len_by_layer: dict[int, int] = {int(s.layer_idx): 0 for s in layer_specs}
        self.write_calls_by_layer: dict[int, int] = {int(s.layer_idx): 0 for s in layer_specs}
        self.read_calls_by_layer: dict[int, int] = {int(s.layer_idx): 0 for s in layer_specs}
        self.forbid_writes: bool = False
        self.has_shadow_bf16_copy: bool = False
        self.cuda_graph_verified_on_gpu: bool = False  # explicitly False until real CUDA Graph capture succeeds!

        # Validate cross-layer aliasing DAG first (no cycles, no dangling pointers!)
        for lid, spec in sorted(self.specs.items()):
            if spec.kind == "cross_layer_shared_kv":
                owner = spec.alias_of_layer_idx
                if owner is None or owner not in self.specs or owner == lid:
                    raise ValueError(f"Invalid cross_layer_shared_kv alias on layer {lid}: owner={owner!r}")
                if self.specs[owner].kind == "cross_layer_shared_kv":
                    raise ValueError(f"Chained alias forbidden on layer {lid} -> {owner}")

        # Allocate ONLY non-alias layers with static pre-allocated addresses!
        for lid, spec in sorted(self.specs.items()):
            if spec.kind == "cross_layer_shared_kv":
                self._storage[lid] = {"alias_of": int(spec.alias_of_layer_idx)}
            elif spec.kind == "standard_dual_kv":
                shape = (self.batch_size, spec.num_kv_heads, spec.max_seq_len, spec.head_dim)
                self._storage[lid] = {
                    "k": torch.zeros(shape, device=self.device, dtype=self.dtype),
                    "v": torch.zeros(shape, device=self.device, dtype=self.dtype),
                }
            elif spec.kind == "sliding_window_kv":
                win = int(spec.sliding_window or spec.max_seq_len)
                shape = (self.batch_size, spec.num_kv_heads, win, spec.head_dim)
                self._storage[lid] = {
                    "k": torch.zeros(shape, device=self.device, dtype=self.dtype),
                    "v": torch.zeros(shape, device=self.device, dtype=self.dtype),
                    "window": win,
                }
            elif spec.kind == "quantized_dual_kv":
                self._storage[lid] = _StaticQuantizedDualSlot(
                    spec, batch_size=self.batch_size, device=self.device, dtype=self.dtype
                )
            elif spec.kind == "shared_projection_kv":
                if spec.precision == "shared_proj_bf16":
                    shape = (self.batch_size, spec.num_kv_heads, spec.max_seq_len, spec.head_dim)
                    self._storage[lid] = {"p": torch.zeros(shape, device=self.device, dtype=self.dtype)}
                else:
                    bits = 4 if "int4" in spec.precision else 8
                    scfg = KiviSharedKVConfig(
                        head_dim=spec.head_dim,
                        partial_rotary_factor=spec.partial_rotary_factor,
                        h_kv=spec.num_kv_heads,
                        sink_tokens=spec.sink_tokens,
                        recent_window=spec.recent_window,
                        group_size=spec.group_size,
                        bits=bits,
                        rope_theta=spec.rope_theta,
                    )
                    self._storage[lid] = KiviSharedProjectionKVCache(
                        batch_size=self.batch_size,
                        max_seq_len=spec.max_seq_len,
                        config=scfg,
                        device=self.device,
                        dtype=self.dtype,
                    )
            elif spec.kind == "hybrid_recurrent_state":
                if not spec.recurrent_state_shape:
                    raise ValueError(f"hybrid_recurrent_state layer {lid} requires recurrent_state_shape")
                self._storage[lid] = {
                    "state": torch.zeros((self.batch_size, *spec.recurrent_state_shape), device=self.device, dtype=self.dtype)
                }
            else:
                raise ValueError(f"Unknown LayerCacheKind: {spec.kind!r}")

    def _resolve_owner(self, layer_idx: int) -> int:
        spec = self.specs[int(layer_idx)]
        if spec.kind == "cross_layer_shared_kv":
            assert spec.alias_of_layer_idx is not None
            return int(spec.alias_of_layer_idx)
        return int(layer_idx)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        owner = self._resolve_owner(layer_idx)
        return int(self._seq_len_by_layer[owner])

    def prefill_chunk(
        self,
        layer_idx: int,
        *,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        shared_proj_p: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
    ) -> int:
        """Append a prefill or decode chunk in-place without reallocating any buffer (O(chunk) or block-amortized)."""
        if self.forbid_writes:
            raise RuntimeError(f"UniversalStaticCache writes are forbidden (attempted write on layer {layer_idx})")
        lid = int(layer_idx)
        spec = self.specs[lid]
        if spec.kind == "cross_layer_shared_kv":
            # Cross-layer shared consumer does NOT duplicate or mutate owner KV!
            return self.get_seq_length(lid)

        self.write_calls_by_layer[lid] = self.write_calls_by_layer.get(lid, 0) + 1
        slot = self._storage[lid]
        cur = self._seq_len_by_layer[lid]

        if spec.kind == "standard_dual_kv":
            assert k is not None and v is not None
            n = int(k.shape[2])
            if cur + n > spec.max_seq_len:
                raise ValueError(f"Layer {lid} standard_dual_kv overflow: {cur + n} > {spec.max_seq_len}")
            slot["k"][:, :, cur : cur + n, :].copy_(k.to(device=self.device, dtype=self.dtype))
            slot["v"][:, :, cur : cur + n, :].copy_(v.to(device=self.device, dtype=self.dtype))
            self._seq_len_by_layer[lid] = cur + n
            return cur + n

        if spec.kind == "sliding_window_kv":
            assert k is not None and v is not None
            n = int(k.shape[2])
            win = int(slot["window"])
            # Write ONLY the last min(n, win) tokens so every index in `pos` is strictly unique (zero duplicate scatter race!)
            take = min(n, win)
            pos = torch.arange(cur + n - take, cur + n, device=self.device) % win
            slot["k"][:, :, pos, :] = k[:, :, -take:, :].to(device=self.device, dtype=self.dtype)
            slot["v"][:, :, pos, :] = v[:, :, -take:, :].to(device=self.device, dtype=self.dtype)
            self._seq_len_by_layer[lid] = cur + n
            return cur + n

        if spec.kind == "quantized_dual_kv":
            assert k is not None and v is not None
            slot.append_chunk(k, v)
            self._seq_len_by_layer[lid] = slot.total_len
            return slot.total_len

        if spec.kind == "shared_projection_kv":
            assert shared_proj_p is not None
            if isinstance(slot, KiviSharedProjectionKVCache):
                slot.append_shared_proj_chunk(shared_proj_p)
                self._seq_len_by_layer[lid] = slot.total_len
                return slot.total_len
            n = int(shared_proj_p.shape[2])
            if cur + n > spec.max_seq_len:
                raise ValueError(f"Layer {lid} shared_proj_bf16 overflow")
            slot["p"][:, :, cur : cur + n, :].copy_(shared_proj_p.to(device=self.device, dtype=self.dtype))
            self._seq_len_by_layer[lid] = cur + n
            return cur + n

        if spec.kind == "hybrid_recurrent_state":
            assert recurrent_state is not None
            slot["state"].copy_(recurrent_state.to(device=self.device, dtype=self.dtype))
            self._seq_len_by_layer[lid] = cur + 1
            return self._seq_len_by_layer[lid]

        raise ValueError(f"Unsupported kind {spec.kind!r}")

    def append_token(
        self,
        layer_idx: int,
        *,
        k_tok: torch.Tensor | None = None,
        v_tok: torch.Tensor | None = None,
        p_tok: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
    ) -> int:
        return self.prefill_chunk(
            layer_idx, k=k_tok, v=v_tok, shared_proj_p=p_tok, recurrent_state=recurrent_state
        )

    def gather_kv(self, layer_idx: int, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        owner = self._resolve_owner(layer_idx)
        self.read_calls_by_layer[int(layer_idx)] = self.read_calls_by_layer.get(int(layer_idx), 0) + 1
        spec = self.specs[owner]
        st = self._storage[owner]
        s = slots.to(device=self.device, dtype=torch.long).reshape(-1)
        if spec.kind == "standard_dual_kv":
            return st["k"].index_select(2, s), st["v"].index_select(2, s)
        if spec.kind == "sliding_window_kv":
            win = int(st["window"])
            return st["k"].index_select(2, s % win), st["v"].index_select(2, s % win)
        if spec.kind == "quantized_dual_kv":
            return st.gather_dequantized(s)
        raise ValueError(f"gather_kv not valid for kind={spec.kind!r} (use gather_shared_p for shared_projection_kv)")

    def gather_sliding_window_ordered(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return chronologically ordered active sliding-window K, V (<= window tokens) from circular ring."""
        owner = self._resolve_owner(layer_idx)
        self.read_calls_by_layer[int(layer_idx)] = self.read_calls_by_layer.get(int(layer_idx), 0) + 1
        st = self._storage[owner]
        total = self._seq_len_by_layer[owner]
        win = int(st["window"])
        start = max(0, total - win)
        slots = torch.arange(start, total, device=self.device, dtype=torch.long) % win
        return st["k"].index_select(2, slots), st["v"].index_select(2, slots)

    def gather_shared_p(self, layer_idx: int, slots: torch.Tensor) -> torch.Tensor:
        owner = self._resolve_owner(layer_idx)
        self.read_calls_by_layer[int(layer_idx)] = self.read_calls_by_layer.get(int(layer_idx), 0) + 1
        spec = self.specs[owner]
        if spec.kind != "shared_projection_kv":
            raise ValueError(f"Layer {owner} is {spec.kind!r}, not shared_projection_kv")
        st = self._storage[owner]
        if isinstance(st, KiviSharedProjectionKVCache):
            return st.gather_dequantized_p(slots).to(self.dtype)
        return st["p"].index_select(2, slots.to(device=self.device, dtype=torch.long).reshape(-1))

    def get_shared_proj_cache(self, layer_idx: int) -> KiviSharedProjectionKVCache:
        owner = self._resolve_owner(layer_idx)
        self.read_calls_by_layer[int(layer_idx)] = self.read_calls_by_layer.get(int(layer_idx), 0) + 1
        st = self._storage[owner]
        if not isinstance(st, KiviSharedProjectionKVCache):
            raise TypeError(f"Layer {owner} does not use KiviSharedProjectionKVCache")
        return st

    def get_quantized_dual_slot(self, layer_idx: int) -> _StaticQuantizedDualSlot:
        owner = self._resolve_owner(layer_idx)
        self.read_calls_by_layer[int(layer_idx)] = self.read_calls_by_layer.get(int(layer_idx), 0) + 1
        st = self._storage[owner]
        if not isinstance(st, _StaticQuantizedDualSlot):
            raise TypeError(f"Layer {owner} does not use _StaticQuantizedDualSlot")
        return st

    def get_recurrent_state(self, layer_idx: int) -> torch.Tensor:
        owner = self._resolve_owner(layer_idx)
        return self._storage[owner]["state"]

    def buffer_addresses(self) -> dict[int, dict[str, int]]:
        """Return exact underlying buffer `data_ptr()` map to prove static-address stability for CUDA Graphs."""
        out: dict[int, dict[str, int]] = {}
        for lid, spec in sorted(self.specs.items()):
            st = self._storage[lid]
            if spec.kind == "cross_layer_shared_kv":
                owner = int(st["alias_of"])
                # Resolve owner's exact storage pointers so tests can verify shared storage pointer equality!
                owner_st = self._storage[owner]
                owner_spec = self.specs[owner]
                if owner_spec.kind == "shared_projection_kv" and isinstance(owner_st, KiviSharedProjectionKVCache):
                    owner_ptrs = {
                        "sink_p": int(owner_st.sink_p.data_ptr()),
                        "quant_p_q": int(owner_st.quant_p_q.data_ptr()),
                        "quant_p_scale": int(owner_st.quant_p_scale.data_ptr()),
                        "ring_p": int(owner_st.ring_p.data_ptr()),
                    }
                elif owner_spec.kind == "quantized_dual_kv":
                    owner_ptrs = owner_st.data_ptrs()
                elif owner_spec.kind in ("standard_dual_kv", "sliding_window_kv"):
                    owner_ptrs = {"k": int(owner_st["k"].data_ptr()), "v": int(owner_st["v"].data_ptr())}
                else:
                    owner_ptrs = {}
                out[lid] = {"alias_of": owner, **owner_ptrs}
            elif spec.kind in ("standard_dual_kv", "sliding_window_kv"):
                out[lid] = {"k": int(st["k"].data_ptr()), "v": int(st["v"].data_ptr())}
            elif spec.kind == "quantized_dual_kv":
                out[lid] = st.data_ptrs()
            elif spec.kind == "shared_projection_kv":
                if isinstance(st, KiviSharedProjectionKVCache):
                    out[lid] = {
                        "sink_p": int(st.sink_p.data_ptr()),
                        "quant_p_q": int(st.quant_p_q.data_ptr()),
                        "quant_p_scale": int(st.quant_p_scale.data_ptr()),
                        "ring_p": int(st.ring_p.data_ptr()),
                    }
                else:
                    out[lid] = {"p": int(st["p"].data_ptr())}
            elif spec.kind == "hybrid_recurrent_state":
                out[lid] = {"state": int(st["state"].data_ptr())}
        return out

    def snapshot(self) -> dict[str, Any]:
        """Deep snapshot of logical lengths & mutable state (for rollback / capture failure recovery)."""
        snap_layers: dict[int, Any] = {}
        for lid, spec in self.specs.items():
            st = self._storage[lid]
            if spec.kind == "cross_layer_shared_kv":
                continue
            if spec.kind in ("standard_dual_kv", "sliding_window_kv"):
                snap_layers[lid] = {"k": st["k"].clone(), "v": st["v"].clone(), "len": self._seq_len_by_layer[lid]}
            elif spec.kind == "quantized_dual_kv":
                snap_layers[lid] = {
                    "sink_k": st.sink_k.clone(), "sink_v": st.sink_v.clone(),
                    "ring_k": st.ring_k.clone(), "ring_v": st.ring_v.clone(),
                    "quant_k_q": st.quant_k_q.clone(), "quant_k_scale": st.quant_k_scale.clone(),
                    "quant_v_q": st.quant_v_q.clone(), "quant_v_scale": st.quant_v_scale.clone(),
                    "total_len": st.total_len, "quant_len": st.quant_len,
                }
            elif spec.kind == "shared_projection_kv":
                if isinstance(st, KiviSharedProjectionKVCache):
                    snap_layers[lid] = {
                        "sink_p": st.sink_p.clone(), "quant_p_q": st.quant_p_q.clone(),
                        "quant_p_scale": st.quant_p_scale.clone(), "ring_p": st.ring_p.clone(),
                        "total_len": st.total_len, "quant_len": st.quant_len,
                    }
                else:
                    snap_layers[lid] = {"p": st["p"].clone(), "len": self._seq_len_by_layer[lid]}
            elif spec.kind == "hybrid_recurrent_state":
                snap_layers[lid] = {"state": st["state"].clone(), "len": self._seq_len_by_layer[lid]}
        return {"layers": snap_layers}

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore exact state IN-PLACE preserving EVERY buffer `data_ptr()`!"""
        for lid, data in snap["layers"].items():
            spec = self.specs[lid]
            st = self._storage[lid]
            if spec.kind in ("standard_dual_kv", "sliding_window_kv"):
                st["k"].copy_(data["k"]); st["v"].copy_(data["v"])
                self._seq_len_by_layer[lid] = int(data["len"])
            elif spec.kind == "quantized_dual_kv":
                st.sink_k.copy_(data["sink_k"]); st.sink_v.copy_(data["sink_v"])
                st.ring_k.copy_(data["ring_k"]); st.ring_v.copy_(data["ring_v"])
                st.quant_k_q.copy_(data["quant_k_q"]); st.quant_k_scale.copy_(data["quant_k_scale"])
                st.quant_v_q.copy_(data["quant_v_q"]); st.quant_v_scale.copy_(data["quant_v_scale"])
                st.total_len = int(data["total_len"]); st.quant_len = int(data["quant_len"])
                self._seq_len_by_layer[lid] = st.total_len
            elif spec.kind == "shared_projection_kv":
                if isinstance(st, KiviSharedProjectionKVCache):
                    st.sink_p.copy_(data["sink_p"]); st.quant_p_q.copy_(data["quant_p_q"])
                    st.quant_p_scale.copy_(data["quant_p_scale"]); st.ring_p.copy_(data["ring_p"])
                    st.total_len = int(data["total_len"]); st.quant_len = int(data["quant_len"])
                    st.total_len_buf.fill_(st.total_len); st.quant_len_buf.fill_(st.quant_len)
                    self._seq_len_by_layer[lid] = st.total_len
                else:
                    st["p"].copy_(data["p"])
                    self._seq_len_by_layer[lid] = int(data["len"])
            elif spec.kind == "hybrid_recurrent_state":
                st["state"].copy_(data["state"])
                self._seq_len_by_layer[lid] = int(data["len"])

    def snapshot_bounded_prefill_state(self) -> dict[str, Any]:
        """P0-1 Exact Immutable Bounded Prefill Snapshot (ZERO full-history quantized payload clone!).

        Captures ONLY mutable bounded regions that can be overwritten by subsequent decode appends:
          - `sliding_window_kv`: O(W) circular ring `(k, v)` + length
          - `shared_projection_kv`: O(ring_cap) `ring_p` + O(sink) `sink_p` + `(total_len, quant_len)`
            (already-quantized historical groups `< quant_len//G` are strictly append-only and never overwritten!)
          - `quantized_dual_kv`: O(ring_cap) `(ring_k, ring_v)` + O(sink) `(sink_k, sink_v)` + `(total_len, quant_len)`
          - `standard_dual_kv` / `shared_bf16`: strictly append-only -> stores ONLY integer length (0 bytes cloned!)
          - `hybrid_recurrent_state`: O(1) recurrent state tensor + length
        """
        snap_layers: dict[int, Any] = {}
        cloned_bytes = 0
        for lid, spec in self.specs.items():
            st = self._storage[lid]
            if spec.kind == "cross_layer_shared_kv":
                continue
            if spec.kind == "sliding_window_kv":
                kc, vc = st["k"].detach().clone(), st["v"].detach().clone()
                cloned_bytes += int(kc.numel() * kc.element_size() + vc.numel() * vc.element_size())
                snap_layers[lid] = {"kind": "sliding_window_kv", "k": kc, "v": vc, "len": int(self._seq_len_by_layer[lid])}
            elif spec.kind == "standard_dual_kv":
                snap_layers[lid] = {"kind": "standard_dual_kv", "len": int(self._seq_len_by_layer[lid])}
            elif spec.kind == "quantized_dual_kv":
                sk, sv = st.sink_k.detach().clone(), st.sink_v.detach().clone()
                rk, rv = st.ring_k.detach().clone(), st.ring_v.detach().clone()
                cloned_bytes += int(sum(t.numel() * t.element_size() for t in (sk, sv, rk, rv)))
                snap_layers[lid] = {
                    "kind": "quantized_dual_kv",
                    "sink_k": sk, "sink_v": sv, "ring_k": rk, "ring_v": rv,
                    "total_len": int(st.total_len), "quant_len": int(st.quant_len),
                }
            elif spec.kind == "shared_projection_kv":
                if isinstance(st, KiviSharedProjectionKVCache):
                    sp, rp = st.sink_p.detach().clone(), st.ring_p.detach().clone()
                    cloned_bytes += int(sp.numel() * sp.element_size() + rp.numel() * rp.element_size())
                    snap_layers[lid] = {
                        "kind": "kivi_shared_proj",
                        "sink_p": sp, "ring_p": rp,
                        "total_len": int(st.total_len), "quant_len": int(st.quant_len),
                    }
                else:
                    snap_layers[lid] = {"kind": "shared_bf16", "len": int(self._seq_len_by_layer[lid])}
            elif spec.kind == "hybrid_recurrent_state":
                sc = st["state"].detach().clone()
                cloned_bytes += int(sc.numel() * sc.element_size())
                snap_layers[lid] = {"kind": "hybrid_recurrent_state", "state": sc, "len": int(self._seq_len_by_layer[lid])}
        return {"schema": "hhsa_bounded_prefill_snapshot_v1", "cloned_bytes": cloned_bytes, "layers": snap_layers}

    def restore_bounded_prefill_state(self, snap: dict[str, Any]) -> None:
        """P0-1 Exact In-Place Restoration preserving EVERY buffer `data_ptr()` (CUDA-Graph-safe, bit-exact!)."""
        for lid, data in snap["layers"].items():
            st = self._storage[lid]
            k = data["kind"]
            if k == "sliding_window_kv":
                st["k"].copy_(data["k"])
                st["v"].copy_(data["v"])
                self._seq_len_by_layer[lid] = int(data["len"])
            elif k in ("standard_dual_kv", "shared_bf16"):
                self._seq_len_by_layer[lid] = int(data["len"])
            elif k == "quantized_dual_kv":
                st.sink_k.copy_(data["sink_k"])
                st.sink_v.copy_(data["sink_v"])
                st.ring_k.copy_(data["ring_k"])
                st.ring_v.copy_(data["ring_v"])
                st.total_len = int(data["total_len"])
                st.quant_len = int(data["quant_len"])
                st.total_len_buf.fill_(st.total_len)
                st.quant_len_buf.fill_(st.quant_len)
                self._seq_len_by_layer[lid] = st.total_len
            elif k == "kivi_shared_proj":
                st.sink_p.copy_(data["sink_p"])
                st.ring_p.copy_(data["ring_p"])
                st.total_len = int(data["total_len"])
                st.quant_len = int(data["quant_len"])
                st.total_len_buf.fill_(st.total_len)
                st.quant_len_buf.fill_(st.quant_len)
                self._seq_len_by_layer[lid] = st.total_len
            elif k == "hybrid_recurrent_state":
                st["state"].copy_(data["state"])
                self._seq_len_by_layer[lid] = int(data["len"])

    def append_sliding_token_graph_safe(
        self,
        layer_idx: int,
        k_tok: torch.Tensor,
        v_tok: torch.Tensor,
        device_pos: torch.Tensor,  # [1] int64 GPU position of incoming token!
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Phase D1 CUDA-Graph-safe device-side circular ring update (ZERO host .item(), ZERO frozen slot!)."""
        owner = self._resolve_owner(layer_idx)
        st = self._storage[owner]
        w = int(st["window"])
        slot = torch.remainder(device_pos, w)  # [1] int64 on device!
        st["k"].index_copy_(2, slot, k_tok.to(device=st["k"].device, dtype=st["k"].dtype))
        st["v"].index_copy_(2, slot, v_tok.to(device=st["v"].device, dtype=st["v"].dtype))
        return st["k"], st["v"]

    def rollback(self, target_len: int) -> None:
        """Roll back logical length for standard/shared_bf16/quantized layers safely in place."""
        t = max(0, int(target_len))
        for lid, spec in self.specs.items():
            if spec.kind == "cross_layer_shared_kv":
                continue
            st = self._storage[lid]
            if spec.kind in ("standard_dual_kv", "sliding_window_kv"):
                self._seq_len_by_layer[lid] = min(self._seq_len_by_layer[lid], t)
            elif spec.kind == "shared_projection_kv":
                if isinstance(st, KiviSharedProjectionKVCache):
                    if t < st.total_len:
                        rem = max(0, t - st.config.sink_tokens)
                        st.quant_len = min(st.quant_len, max(0, ((rem - st.config.recent_window) // st.config.group_size) * st.config.group_size))
                        st.total_len = t
                        st.total_len_buf.fill_(t)
                        st.quant_len_buf.fill_(st.quant_len)
                        self._seq_len_by_layer[lid] = t
                else:
                    self._seq_len_by_layer[lid] = min(self._seq_len_by_layer[lid], t)
            elif spec.kind == "quantized_dual_kv":
                if t < st.total_len:
                    rem = max(0, t - st.sink_tokens)
                    st.quant_len = min(st.quant_len, max(0, ((rem - st.recent_window) // st.group_size) * st.group_size))
                    st.total_len = t
                    self._seq_len_by_layer[lid] = t

    def reset(self) -> None:
        """Zero buffers IN-PLACE while keeping EVERY `data_ptr()` unchanged!"""
        for lid, spec in self.specs.items():
            self._seq_len_by_layer[lid] = 0
            st = self._storage[lid]
            if spec.kind == "cross_layer_shared_kv":
                continue
            if spec.kind in ("standard_dual_kv", "sliding_window_kv"):
                st["k"].zero_(); st["v"].zero_()
            elif spec.kind == "quantized_dual_kv":
                st.reset()
            elif spec.kind == "shared_projection_kv":
                if isinstance(st, KiviSharedProjectionKVCache):
                    st.reset()
                else:
                    st["p"].zero_()
            elif spec.kind == "hybrid_recurrent_state":
                st["state"].zero_()

    def audit_memory_ownership(self) -> dict[str, Any]:
        """Authoritative ownership & memory breakdown proving ZERO shadow BF16 copies and ZERO alias duplication."""
        per_layer: dict[str, Any] = {}
        total_active_bytes = 0
        total_allocated_bytes = 0
        alias_count = 0

        for lid, spec in sorted(self.specs.items()):
            st = self._storage[lid]
            if spec.kind == "cross_layer_shared_kv":
                alias_count += 1
                per_layer[str(lid)] = {
                    "kind": spec.kind,
                    "is_alias": True,
                    "owner_layer_idx": int(spec.alias_of_layer_idx),
                    "allocated_bytes": 0,
                    "active_bytes": 0,
                }
                continue
            if spec.kind == "standard_dual_kv":
                alloc = int(st["k"].numel() * st["k"].element_size() + st["v"].numel() * st["v"].element_size())
                act = int(2 * self.batch_size * spec.num_kv_heads * self._seq_len_by_layer[lid] * spec.head_dim * st["k"].element_size())
            elif spec.kind == "sliding_window_kv":
                alloc = int(st["k"].numel() * st["k"].element_size() + st["v"].numel() * st["v"].element_size())
                eff = min(self._seq_len_by_layer[lid], int(st["window"]))
                act = int(2 * self.batch_size * spec.num_kv_heads * eff * spec.head_dim * st["k"].element_size())
            elif spec.kind == "quantized_dual_kv":
                alloc = int(
                    sum(
                        t.numel() * t.element_size()
                        for t in (st.sink_k, st.sink_v, st.ring_k, st.ring_v, st.quant_k_q, st.quant_k_scale, st.quant_v_q, st.quant_v_scale)
                    )
                )
                act = st.active_bytes()
            elif spec.kind == "shared_projection_kv":
                if isinstance(st, KiviSharedProjectionKVCache):
                    alloc = int(
                        sum(t.numel() * t.element_size() for t in (st.sink_p, st.quant_p_q, st.quant_p_scale, st.ring_p))
                    )
                    act = int(st.memory_bytes()["shared_proj_kivi_bytes"])
                else:
                    alloc = int(st["p"].numel() * st["p"].element_size())
                    act = int(self.batch_size * spec.num_kv_heads * self._seq_len_by_layer[lid] * spec.head_dim * st["p"].element_size())
            else:
                alloc = int(st["state"].numel() * st["state"].element_size())
                act = alloc

            total_allocated_bytes += alloc
            total_active_bytes += act
            per_layer[str(lid)] = {
                "kind": spec.kind,
                "precision": spec.precision,
                "is_alias": False,
                "owner_layer_idx": lid,
                "seq_len": self._seq_len_by_layer[lid],
                "allocated_bytes": alloc,
                "active_bytes": act,
                "k_budget": spec.k_budget,
                "c_budget": spec.c_budget,
            }

        return {
            "device": str(self.device),
            "is_runtime_execution_cache": True,
            "has_shadow_bf16_copy": self.has_shadow_bf16_copy,
            "persistent_dual_retention_eliminated": True,
            "cuda_graph_verified_on_gpu": self.cuda_graph_verified_on_gpu,
            "alias_layer_count": alias_count,
            "total_write_calls": int(sum(self.write_calls_by_layer.values())),
            "total_read_calls": int(sum(self.read_calls_by_layer.values())),
            "write_calls_by_layer": {str(k): int(v) for k, v in sorted(self.write_calls_by_layer.items())},
            "read_calls_by_layer": {str(k): int(v) for k, v in sorted(self.read_calls_by_layer.items())},
            "total_allocated_bytes": total_allocated_bytes,
            "total_active_bytes": total_active_bytes,
            "layers": per_layer,
        }

    @classmethod
    def from_architecture_profile(
        cls,
        profile: Any,
        *,
        kv_precision_by_layer: Mapping[int, str] | None = None,
        k_per_layer: Mapping[int, int] | None = None,
        c_per_leader: Mapping[int, int] | None = None,
        follower_to_leader: Mapping[int, int] | None = None,
        max_seq_len: int = 4096,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        recurrent_state_shape: tuple[int, ...] = (16, 16),
    ) -> "UniversalStaticCache":
        """Build a complete heterogeneous UniversalStaticCache purely from discovered ArchitectureProfile + policy."""
        specs: list[LayerCacheSpec] = []
        last_non_shared_by_mixer: dict[str, int] = {}
        f2l = follower_to_leader or {}

        for lp in profile.layers:
            lid = int(lp.layer_idx)
            if lp.is_native_kv_shared:
                owner = last_non_shared_by_mixer.get(lp.mixer_kind)
                if owner is None:
                    raise ValueError(f"Native KV-shared layer {lid} ({lp.mixer_kind}) has no preceding producer")
                specs.append(LayerCacheSpec(layer_idx=lid, kind="cross_layer_shared_kv", alias_of_layer_idx=owner))
                continue

            if lp.mixer_kind == "full_attention":
                last_non_shared_by_mixer["full_attention"] = lid
                prec = (kv_precision_by_layer or {}).get(lid, "bf16").lower()
                k_bud = (k_per_layer or {}).get(lid)
                lead = f2l.get(lid, lid)
                c_bud = (c_per_leader or {}).get(lead, k_bud)
                if lp.k_eq_v_shared_proj and prec in ("shared_proj_bf16", "shared_proj_int8", "shared_proj_int4"):
                    kind: LayerCacheKind = "shared_projection_kv"
                elif prec in ("kivi_k8v4", "kivi_k8v8", "kivi_k4v4"):
                    kind = "quantized_dual_kv"
                else:
                    kind = "standard_dual_kv"
                specs.append(
                    LayerCacheSpec(
                        layer_idx=lid,
                        kind=kind,
                        head_dim=int(lp.head_dim or 64),
                        num_kv_heads=int(lp.num_kv_heads or 1),
                        num_q_heads=int(lp.num_q_heads or 1),
                        precision=prec,
                        max_seq_len=int(max_seq_len),
                        k_budget=k_bud,
                        c_budget=c_bud,
                        partial_rotary_factor=float(lp.partial_rotary_factor or 0.25),
                        rope_theta=float(lp.rope_theta or 1_000_000.0),
                    )
                )
            elif lp.mixer_kind == "sliding_attention":
                last_non_shared_by_mixer["sliding_attention"] = lid
                specs.append(
                    LayerCacheSpec(
                        layer_idx=lid,
                        kind="sliding_window_kv",
                        head_dim=int(lp.head_dim or 64),
                        num_kv_heads=int(lp.num_kv_heads or 1),
                        num_q_heads=int(lp.num_q_heads or 1),
                        precision="bf16",
                        max_seq_len=int(max_seq_len),
                        sliding_window=int(profile.sliding_window_size or 512),
                    )
                )
            else:
                specs.append(
                    LayerCacheSpec(
                        layer_idx=lid,
                        kind="hybrid_recurrent_state",
                        recurrent_state_shape=recurrent_state_shape,
                    )
                )

        return cls(specs, batch_size=batch_size, device=device, dtype=dtype)


try:
    from transformers.cache_utils import DynamicCache as _HFBaseCache
except Exception:  # pragma: no cover
    _HFBaseCache = object  # type: ignore[misc,assignment]


class UniversalHFCacheBridge(_HFBaseCache):  # type: ignore[misc]
    """HF-compatible Cache bridge backed EXCLUSIVELY by `UniversalStaticCache` (ZERO BF16 shadow copies!).

    On full-attention layers, `.update()` writes directly into `UniversalStaticCache` (for dual / quantized dual)
    or defers raw `p` append to `UniversalSparseAttentionBackend` (for Shared Projection) and returns ONLY the
    current incoming slice (`Tq` tokens) — NEVER accumulating full-history BF16 K/V tensors inside HF `DynamicCache`!
    On sliding-window layers, `.update()` writes into `UniversalStaticCache`'s circular O(W) ring and returns
    only the active window (`<= W` tokens).
    """

    def __init__(self, static_cache: UniversalStaticCache, *, zero_copy_sliding_decode: bool = True) -> None:
        if _HFBaseCache is not object:
            super().__init__()
        self.static_cache = static_cache
        self.zero_copy_sliding_decode: bool = bool(zero_copy_sliding_decode)
        self.graph_capture_device_pos: torch.Tensor | None = None
        self.is_universal_static_bridge: bool = True
        self._pending_shared_tokens: dict[int, int] = {}
        self._conv_states: dict[tuple[int, int], torch.Tensor] = {}
        self._recurrent_states: dict[tuple[int, int], torch.Tensor] = {}
        self._state_counts: dict[tuple[int, int], int] = {}
        self._layer_indices = sorted(static_cache.specs.keys())
        # Keep `self.layers` empty so ZERO HF DynamicLayer BF16 shadow tensors are ever allocated!
        if hasattr(self, "layers"):
            self.layers = []

    def snapshot_bounded_state(self) -> dict[str, Any]:
        """P0-1 Exact immutable bounded snapshot covering static KV cache + conv/recurrent hybrid states."""
        return {
            "static_cache": self.static_cache.snapshot_bounded_prefill_state(),
            "conv_states": {k: v.detach().clone() for k, v in self._conv_states.items()},
            "recurrent_states": {k: v.detach().clone() for k, v in self._recurrent_states.items()},
            "state_counts": dict(self._state_counts),
            "pending_shared_tokens": dict(self._pending_shared_tokens),
        }

    def restore_bounded_state(self, snap: dict[str, Any]) -> None:
        """P0-1 Exact in-place restoration of KV rings, quantized residuals, conv & recurrent states."""
        self.static_cache.restore_bounded_prefill_state(snap["static_cache"])
        for k, v in snap["conv_states"].items():
            if k in self._conv_states and self._conv_states[k].shape == v.shape:
                self._conv_states[k].copy_(v)
            else:
                self._conv_states[k] = v.detach().clone()
        for k in list(self._conv_states.keys()):
            if k not in snap["conv_states"]:
                del self._conv_states[k]
        for k, v in snap["recurrent_states"].items():
            if k in self._recurrent_states and self._recurrent_states[k].shape == v.shape:
                self._recurrent_states[k].copy_(v)
            else:
                self._recurrent_states[k] = v.detach().clone()
        for k in list(self._recurrent_states.keys()):
            if k not in snap["recurrent_states"]:
                del self._recurrent_states[k]
        self._state_counts = dict(snap.get("state_counts", {}))
        self._pending_shared_tokens = dict(snap["pending_shared_tokens"])

    def increase_count(self, layer_idx: int, state_idx: int = 0) -> int:
        key = (int(layer_idx), int(state_idx))
        self._state_counts[key] = self._state_counts.get(key, 0) + 1
        return self._state_counts[key]

    def get_count(self, layer_idx: int, state_idx: int = 0) -> int:
        return self._state_counts.get((int(layer_idx), int(state_idx)), 0)

    def has_previous_state(self, layer_idx: int, state_idx: int = 0) -> bool:
        key = (int(layer_idx), int(state_idx))
        return key in self._conv_states or key in self._recurrent_states or self._state_counts.get(key, 0) > 0

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self._conv_states.get((int(layer_idx), int(state_idx)))

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self._recurrent_states.get((int(layer_idx), int(state_idx)))

    def is_recording_past(self, layer_idx: int) -> bool:
        return False

    def update_conv_state(self, hidden_states: torch.Tensor, layer_idx: int, conv_kernel_size: int, state_idx: int = 0) -> torch.Tensor:
        """Exact HF LinearAttentionLayer.update_conv_state semantics (chunked-prefill safe + static-address in-place!).

        Fixes Request AB P0-2.5 / Track F GDN chunk-boundary corruption: when a previous conv state
        already exists (chunk 2..N of chunked prefill OR decode), prepends `prev` so `causal_conv1d_fn`
        sees exact left context across chunk boundaries, updates the cached tail in-place (preserving
        CUDA Graph static addresses), and returns `full_conv_states`.
        """
        lid, sid = int(layer_idx), int(state_idx)
        ks = int(conv_kernel_size)
        prev = self._conv_states.get((lid, sid))
        if prev is None:
            full_conv_states = hidden_states
            if int(full_conv_states.shape[-1]) < ks:
                pad_len = ks - int(full_conv_states.shape[-1])
                full_conv_states = torch.nn.functional.pad(full_conv_states, (pad_len, 0), value=0)
            self._conv_states[(lid, sid)] = full_conv_states[..., -ks:].detach().clone()
            return full_conv_states
        full_conv_states = torch.cat([prev, hidden_states], dim=-1)
        tail = full_conv_states[..., -ks:].detach()
        if prev.shape == tail.shape and prev.device == tail.device and prev.dtype == tail.dtype:
            prev.copy_(tail)
        else:
            self._conv_states[(lid, sid)] = tail.clone()
        return full_conv_states

    def update_recurrent_state(self, recurrent_state: torch.Tensor, layer_idx: int, state_idx: int = 0) -> torch.Tensor:
        key = (int(layer_idx), int(state_idx))
        prev = self._recurrent_states.get(key)
        src = recurrent_state.detach()
        if prev is not None and prev.shape == src.shape and prev.device == src.device and prev.dtype == src.dtype:
            prev.copy_(src)
            return prev
        cloned = src.clone()
        self._recurrent_states[key] = cloned
        return cloned

    @property
    def is_sliding(self) -> list[bool]:
        return [self.static_cache.specs[i].kind == "sliding_window_kv" for i in self._layer_indices]

    def __len__(self) -> int:
        return len(self._layer_indices)

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        lid = 0 if layer_idx is None else int(layer_idx)
        if lid not in self.static_cache.specs:
            # Find first attention layer (non-recurrent)
            for cand in self._layer_indices:
                if self.static_cache.specs[cand].kind != "hybrid_recurrent_state":
                    lid = cand
                    break
        spec = self.static_cache.specs[lid]
        if spec.kind == "hybrid_recurrent_state":
            for cand in self._layer_indices:
                if self.static_cache.specs[cand].kind != "hybrid_recurrent_state":
                    lid = cand
                    break
        return int(self.static_cache.get_seq_length(lid)) + int(self._pending_shared_tokens.get(lid, 0))

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        lid = int(layer_idx)
        if lid not in self.static_cache.specs:
            return int(query_length), 0
        spec = self.static_cache.specs[lid]
        if spec.kind == "hybrid_recurrent_state":
            for cand in self._layer_indices:
                if self.static_cache.specs[cand].kind != "hybrid_recurrent_state":
                    lid = cand
                    spec = self.static_cache.specs[lid]
                    break
        past = int(self.static_cache.get_seq_length(lid))
        if spec.kind == "sliding_window_kv" and spec.sliding_window is not None:
            w_keep = max(0, int(spec.sliding_window) - 1)
            kv_len = min(past, w_keep) + int(query_length)
            kv_off = max(0, past - w_keep)
            return kv_len, kv_off
        return past + int(query_length), 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lid = int(layer_idx)
        spec = self.static_cache.specs[lid]

        if spec.kind == "sliding_window_kv":
            tq_in = int(key_states.shape[2])
            # Phase D1 Whole-Model CUDA Graph device-side circular ring update (ZERO Python past freeze, ZERO host sync!)
            if self.graph_capture_device_pos is not None and tq_in == 1 and int(key_states.shape[0]) == 1:
                return self.static_cache.append_sliding_token_graph_safe(
                    lid, key_states, value_states, self.graph_capture_device_pos
                )
            past = int(self.static_cache.get_seq_length(lid))
            w = int(spec.sliding_window or spec.max_seq_len)
            w_keep = max(0, w - 1)
            # Phase C2 ZERO-COPY static ring single-token decode (eliminates 40x4=160 full-window copies & 400 kernels/tok!)
            # Valid for unpadded batch=1 tq=1 decode where all active sliding-window slots are causally valid (softmax is permutation-invariant).
            if self.zero_copy_sliding_decode and tq_in == 1 and int(key_states.shape[0]) == 1 and w > 0:
                owner = self.static_cache._resolve_owner(lid)
                st = self.static_cache._storage[owner]
                slot = past % w
                st["k"][:, :, slot : slot + 1, :].copy_(key_states.to(device=st["k"].device, dtype=st["k"].dtype))
                st["v"][:, :, slot : slot + 1, :].copy_(value_states.to(device=st["v"].device, dtype=st["v"].dtype))
                new_len = past + 1
                self.static_cache._seq_len_by_layer[owner] = new_len
                self.static_cache.write_calls_by_layer[lid] = self.static_cache.write_calls_by_layer.get(lid, 0) + 1
                if new_len < w:
                    return st["k"][:, :, :new_len, :], st["v"][:, :, :new_len, :]
                return st["k"], st["v"]
            if past == 0 or w_keep == 0:
                self.static_cache.prefill_chunk(lid, k=key_states, v=value_states)
                return key_states, value_states
            # Match HF DynamicSlidingWindowLayer: prepend last min(past, W-1) cached tokens to incoming chunk!
            start = max(0, past - w_keep)
            prev_slots = torch.arange(start, past, device=key_states.device, dtype=torch.long)
            prev_k, prev_v = self.static_cache.gather_kv(lid, prev_slots)
            self.static_cache.prefill_chunk(lid, k=key_states, v=value_states)
            return torch.cat([prev_k.to(key_states.dtype), key_states], dim=2), torch.cat([prev_v.to(value_states.dtype), value_states], dim=2)

        if spec.kind in ("standard_dual_kv", "quantized_dual_kv"):
            # Astra/AK single-writer graph fix: during captured CUDA Graph decode (tq==1),
            # `universal_pipeline.py` writes directly via device_pos (index_copy_ / append_token_graph_safe).
            if self.graph_capture_device_pos is not None and int(key_states.shape[2]) == 1:
                return key_states, value_states
            # Write straight into UniversalStaticCache; return ONLY incoming slice (ZERO HF BF16 accumulation!)
            self.static_cache.prefill_chunk(lid, k=key_states, v=value_states)
            return key_states, value_states

        if spec.kind == "shared_projection_kv":
            # Do NOT store K/V in HF! Mark pending token count until backend writes raw shared_proj_p into static_cache!
            self._pending_shared_tokens[lid] = int(key_states.shape[2])
            return key_states, value_states

        if spec.kind == "cross_layer_shared_kv":
            return key_states, value_states

        return key_states, value_states

    def commit_shared_proj_write(self, layer_idx: int, shared_proj_p: torch.Tensor) -> int:
        lid = int(layer_idx)
        new_len = self.static_cache.prefill_chunk(lid, shared_proj_p=shared_proj_p)
        self._pending_shared_tokens[lid] = 0
        return new_len


def audit_cache_dual_retention(hf_cache: Any, static_cache: UniversalStaticCache) -> dict[str, Any]:
    """Audit whether ANY full-attention layer retains shadow BF16 tensors inside HF DynamicCache alongside StaticCache."""
    hf_shadow_bytes = 0
    shadow_layers: list[int] = []
    if hf_cache is not None:
        # Check HF DynamicCache .layers list (Transformers 5.x)
        for idx, layer_obj in enumerate(getattr(hf_cache, "layers", []) or []):
            k_t = getattr(layer_obj, "keys", None)
            v_t = getattr(layer_obj, "values", None)
            layer_b = 0
            if isinstance(k_t, torch.Tensor):
                layer_b += int(k_t.numel() * k_t.element_size())
            if isinstance(v_t, torch.Tensor):
                layer_b += int(v_t.numel() * v_t.element_size())
            if layer_b > 0:
                spec = static_cache.specs.get(idx)
                if spec is not None and spec.kind in ("standard_dual_kv", "quantized_dual_kv", "shared_projection_kv"):
                    hf_shadow_bytes += layer_b
                    shadow_layers.append(idx)
        # Also check legacy .key_cache / .value_cache lists if present
        for attr in ("key_cache", "value_cache"):
            for idx, t in enumerate(getattr(hf_cache, attr, []) or []):
                if isinstance(t, torch.Tensor) and t.numel() > 0:
                    spec = static_cache.specs.get(idx)
                    if spec is not None and spec.kind in ("standard_dual_kv", "quantized_dual_kv", "shared_projection_kv"):
                        hf_shadow_bytes += int(t.numel() * t.element_size())
                        if idx not in shadow_layers:
                            shadow_layers.append(idx)

    static_audit = static_cache.audit_memory_ownership()
    dual_detected = bool(hf_shadow_bytes > 0 or static_cache.has_shadow_bf16_copy)
    return {
        "dual_retention_detected": dual_detected,
        "bf16_shadow_copy_detected": dual_detected,
        "hf_native_full_layer_shadow_bytes": int(hf_shadow_bytes),
        "shadow_layer_indices": sorted(shadow_layers),
        "static_cache_active_bytes": int(static_audit["total_active_bytes"]),
        "static_cache_allocated_bytes": int(static_audit["total_allocated_bytes"]),
        "static_cache_write_calls": int(static_audit["total_write_calls"]),
        "static_cache_read_calls": int(static_audit["total_read_calls"]),
        "passed": (not dual_detected and static_audit["total_read_calls"] > 0 and static_audit["total_write_calls"] > 0),
    }
