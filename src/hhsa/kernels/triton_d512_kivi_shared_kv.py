"""Step 3 (Phase 8C): D=512 Sparse Decode + KIVI + Gemma 4 Shared-Projection KV Fused Kernel.

Aligned strictly with official Gemma 4 Config & HuggingFace Transformers v5.x primary implementation:
  - **Gemma 4 Proportional RoPE (`_compute_proportional_rope_parameters` + `rotate_half`)**:
    * Default `partial_rotary_factor = 0.25` for `full_attention` (`global_head_dim = 512`),
      giving `rope_angles = int(0.25 * 512 // 2) = 64` rotated pairs (`128` channels) and
      `nope_angles = 256 - 64 = 192` identity pairs (`384` channels).
    * Frequency formula uses FULL `head_dim` as denominator (NOT `rotary_dim`):
        `inv_freq_rotated = 1.0 / (theta ** (arange(0, 2 * rope_angles, 2) / head_dim))`
        `inv_freq = cat([inv_freq_rotated, zeros(nope_angles)])`  # length `head_dim // 2`
    * NeoX-style `rotate_half` layout pairs `[0 : D//2]` with `[D//2 : D]`:
        - `[0 : rope_angles]` rotates with `[D//2 : D//2 + rope_angles]` (`[0:64]` <-> `[256:320]`)
        - `[rope_angles : D//2]` and `[D//2 + rope_angles : D]` have `cos=1, sin=0` (exact identity).
  - **D=512 Split-D Register Tiling (`2 x 256`)**:
    Holds `lo = [0, 256)` and `hi = [256, 512)` in registers, aligning 1-to-1 with
    NeoX `rotate_half` for ANY `partial_rotary_factor` without extra L1 reloads or register spills.
  - **Gemma 4 `attention_k_eq_v=true` Shared-Projection + KIVI**:
    Stores ONLY ONE projection buffer `p = k_proj(x)` (sink BF16 + KIVI per-channel INT8/INT4
    quantized prefix + BF16 residual ring buffer), reconstructing `K` and `V` strictly on `K_sel`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from hhsa.kernels.triton_kivi_static_graph import (
    KiviSplitKWorkspace,
    allocate_kivi_splitk_workspace,
)

try:
    import triton
    import triton.language as tl

    from hhsa.kernels.triton_kivi_static_graph import (
        _static_kivi_sparse_attn_splitk_reduce_kernel,
    )

    TRITON_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - CPU-only environments
    TRITON_AVAILABLE = False


__all__ = [
    "TRITON_AVAILABLE",
    "KiviSharedKVConfig",
    "KiviSharedProjectionKVCache",
    "KiviSplitKWorkspace",
    "allocate_kivi_splitk_workspace",
    "pack_int4_pairs",
    "unpack_int4_pairs",
    "resolve_d512_splitk_num_splits",
    "merge_splitk_online_softmax",
    "compute_proportional_rope_inv_freq",
    "build_proportional_rope_cos_sin",
    "apply_proportional_rope",
    "d512_kivi_shared_kv_sparse_decode",
]


def pack_int4_pairs(q_signed: torch.Tensor) -> torch.Tensor:
    """Pack signed `[-7,7]` INT4 pairs along time; `[...,G,D]→[...,G/2,D] uint8`.

    Low nibble=even time, high nibble=odd time. Signed q offset +8; G even.
    """
    if q_signed.shape[-2] % 2 != 0: raise ValueError("INT4 pack requires even group time length")
    q_u4 = (q_signed.to(torch.int32).clamp(-7, 7) + 8).to(torch.uint8)
    q_pairs = q_u4.reshape(*q_u4.shape[:-2], q_u4.shape[-2] // 2, 2, q_u4.shape[-1])
    return (q_pairs[..., 0, :] | (q_pairs[..., 1, :] << 4)).contiguous()


def unpack_int4_pairs(packed: torch.Tensor) -> torch.Tensor:
    """Invert `pack_int4_pairs`, restoring signed symmetric INT4 `[...,G,D]`."""
    p = packed.to(torch.int32); lo = p & 0xF; hi = (p >> 4) & 0xF; leading = p.shape[:-2]; D = p.shape[-1]; G = p.shape[-2] * 2
    both = torch.stack((lo - 8, hi - 8), dim=-2); return both.reshape(*leading, G, D).to(torch.int32)


@dataclass(frozen=True)
class KiviSharedKVConfig:
    """Configuration for Gemma 4 D=512 KIVI Shared-Projection KV Cache."""

    head_dim: int = 512
    partial_rotary_factor: float = 0.25  # Official Gemma 4 full_attention default (0.25)
    h_kv: int = 2  # MQA=1 or GQA=2
    sink_tokens: int = 16
    recent_window: int = 64
    group_size: int = 32
    bits: int = 8  # 8 (INT8) or 4 (INT4 per-channel)
    norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0

    @property
    def rope_angles(self) -> int:
        return int(float(self.partial_rotary_factor) * int(self.head_dim) // 2)

    @property
    def nope_angles(self) -> int:
        return int(self.head_dim) // 2 - self.rope_angles


def compute_proportional_rope_inv_freq(
    head_dim: int,
    *,
    partial_rotary_factor: float = 0.25,
    theta: float = 1_000_000.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Exact replica of HF Transformers `_compute_proportional_rope_parameters`.

    Returns `inv_freq` of shape `[head_dim // 2]` (float32):
      - First `rope_angles = int(partial_rotary_factor * head_dim // 2)` entries use
        `1.0 / (theta ** (arange(0, 2 * rope_angles, 2) / head_dim))` (denominator = `head_dim`).
      - Remaining `nope_angles = head_dim // 2 - rope_angles` entries are `0.0`.
    """
    hd = int(head_dim)
    if hd % 2 != 0:
        raise ValueError(f"head_dim must be even, got {hd}")
    rope_angles = int(float(partial_rotary_factor) * hd // 2)
    nope_angles = hd // 2 - rope_angles
    if rope_angles > 0:
        inv_freq_rot = 1.0 / (
            float(theta)
            ** (torch.arange(0, 2 * rope_angles, 2, device=device, dtype=torch.float32) / float(hd))
        )
    else:
        inv_freq_rot = torch.empty((0,), device=device, dtype=torch.float32)
    if nope_angles > 0:
        inv_freq = torch.cat(
            [inv_freq_rot, torch.zeros((nope_angles,), device=device, dtype=torch.float32)],
            dim=0,
        )
    else:
        inv_freq = inv_freq_rot
    return inv_freq


def build_proportional_rope_cos_sin(
    max_seq_len: int,
    head_dim: int = 512,
    *,
    partial_rotary_factor: float = 0.25,
    theta: float = 1_000_000.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `[max_seq_len, head_dim // 2]` cos/sin tables matching Gemma 4 Proportional RoPE.

    For `nope_angles` (`[rope_angles : head_dim // 2]`), `freqs == 0`, so `cos == 1.0`, `sin == 0.0`.
    Note: Concatenating `(cos_half, cos_half)` and `(sin_half, sin_half)` yields the exact
    `[max_seq_len, head_dim]` tensors returned by HF Transformers `Gemma4RotaryEmbedding`.
    """
    inv_freq = compute_proportional_rope_inv_freq(
        head_dim,
        partial_rotary_factor=partial_rotary_factor,
        theta=theta,
        device=device,
    )
    pos = torch.arange(int(max_seq_len), device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [max_seq_len, head_dim // 2]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_proportional_rope(
    x: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> torch.Tensor:
    """Apply Gemma 4 Proportional RoPE matching HF Transformers `apply_rotary_pos_emb`.

    Exact equivalence with `x * cat(cos_half, cos_half) + rotate_half(x) * cat(sin_half, sin_half)`
    where `rotate_half(x) = cat(-x[..., D//2:], x[..., :D//2])`:
      - `out_lo = x_lo * cos_half - x_hi * sin_half`
      - `out_hi = x_lo * sin_half + x_hi * cos_half`
    For `nope_angles` (`cos_half=1, sin_half=0`), `out_lo = x_lo` and `out_hi = x_hi` identically.
    """
    half = x.shape[-1] // 2
    x_lo = x[..., :half]
    x_hi = x[..., half:]
    out_lo = x_lo * cos_half - x_hi * sin_half
    out_hi = x_lo * sin_half + x_hi * cos_half
    return torch.cat([out_lo, out_hi], dim=-1)


class KiviSharedProjectionKVCache:
    """Single-buffer KIVI-quantized Shared-Projection KV Cache (`attention_k_eq_v=true`)."""

    def __init__(
        self,
        *,
        batch_size: int,
        max_seq_len: int,
        config: KiviSharedKVConfig | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.config = config or KiviSharedKVConfig()
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.device = torch.device(device)
        self.dtype = dtype

        c = self.config
        if int(c.group_size) < 1: raise ValueError(f"group_size must be >=1, got {c.group_size}")
        if int(c.bits) not in (4, 8): raise ValueError(f"supported bits are 4 or 8, got {c.bits}")
        if int(c.bits) == 4 and (c.group_size < 2 or c.group_size % 2 != 0):
            raise ValueError(f"INT4 requires even group_size >=2, got {c.group_size}")
        self.qmax = (1 << (int(c.bits) - 1)) - 1  # 127 for INT8, 7 for INT4
        n_ring_blocks = (c.recent_window + c.group_size - 1) // c.group_size + 1
        self.ring_cap = max(c.group_size, n_ring_blocks * c.group_size)
        self.max_groups = max(1, (self.max_seq_len + c.group_size - 1) // c.group_size)
        quant_time_dim = (c.group_size // 2) if int(c.bits) == 4 else c.group_size

        self.sink_p = torch.zeros(
            (self.batch_size, c.h_kv, c.sink_tokens, c.head_dim), dtype=dtype, device=self.device
        )
        self.quant_p_q = torch.zeros(
            (self.batch_size, c.h_kv, self.max_groups, quant_time_dim, c.head_dim),
            dtype=torch.uint8 if int(c.bits) == 4 else torch.int8,
            device=self.device,
        )
        self.quant_p_scale = torch.ones(
            (self.batch_size, c.h_kv, self.max_groups, c.head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.ring_p = torch.zeros(
            (self.batch_size, c.h_kv, self.ring_cap, c.head_dim), dtype=dtype, device=self.device
        )

        self.total_len_buf = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.quant_len_buf = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # Pre-allocated O(G) offset vector for branchless CUDA-Graph-safe append (independent of S)
        self._group_offsets = torch.arange(c.group_size, dtype=torch.int64, device=self.device)
        self.total_len: int = 0
        self.quant_len: int = 0

    def prefill_from_shared_proj(self, p: torch.Tensor) -> None:
        """Populate sink, KIVI-quantized prefix, and residual ring buffer from `p [B, H_kv, L, D]`."""
        c = self.config
        seq_len = int(p.shape[2])
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}")

        p_in = p.to(device=self.device, dtype=self.dtype).contiguous(); s_end = min(seq_len, c.sink_tokens)
        if s_end > 0: self.sink_p[:, :, :s_end, :].copy_(p_in[:, :, :s_end, :])

        rem = max(0, seq_len - c.sink_tokens); quant_tokens = max(0, ((rem - c.recent_window) // c.group_size) * c.group_size); n_groups = quant_tokens // c.group_size

        if n_groups > 0:
            q_slice = p_in[:, :, c.sink_tokens : c.sink_tokens + quant_tokens, :].to(torch.float32)
            q_slice = q_slice.view(self.batch_size, c.h_kv, n_groups, c.group_size, c.head_dim)
            amax = q_slice.abs().amax(dim=3)
            scale = (amax / float(self.qmax)).clamp_min(1e-8)
            q_int = torch.round(q_slice / scale.unsqueeze(3)).clamp(-self.qmax, self.qmax).to(torch.int8)
            q_store = pack_int4_pairs(q_int) if int(c.bits) == 4 else q_int
            self.quant_p_q[:, :, :n_groups, :, :].copy_(q_store)
            self.quant_p_scale[:, :, :n_groups, :].copy_(scale)

        res_start = c.sink_tokens + quant_tokens
        if res_start < seq_len:
            positions = torch.arange(res_start, seq_len, device=p_in.device); ring_indices = (positions - c.sink_tokens) % self.ring_cap; self.ring_p[:, :, ring_indices, :] = p_in[:, :, res_start:seq_len, :]

        self.total_len = seq_len
        self.quant_len = quant_tokens
        self.total_len_buf.fill_(seq_len)
        self.quant_len_buf.fill_(quant_tokens)

    def reset(self) -> None:
        """Reset logical lengths and zero static buffers in place (preserving data_ptr)."""
        self.sink_p.zero_()
        self.quant_p_q.zero_()
        self.quant_p_scale.fill_(1.0)
        self.ring_p.zero_()
        self.total_len = 0
        self.quant_len = 0
        self.total_len_buf.zero_()
        self.quant_len_buf.zero_()

    def append_shared_proj_token(self, p_tok: torch.Tensor) -> None:
        """Incrementally append one decode token `p_tok [B, H_kv, 1, D]` and quantize completed groups.

        Bit-exact with calling `prefill_from_shared_proj` on the concatenated sequence:
        tokens in `[0, sink_tokens)` write to `sink_p`; later tokens write to `ring_p`, and
        whenever `total_len - sink_tokens - quant_len >= recent_window + group_size`, the
        oldest full `group_size` tokens in `ring_p` are per-channel quantized into
        `quant_p_q` / `quant_p_scale`.
        """
        c = self.config
        expected = (self.batch_size, c.h_kv, 1, c.head_dim)
        if tuple(int(x) for x in p_tok.shape) != expected:
            raise ValueError(f"p_tok shape {tuple(p_tok.shape)} != expected {expected}")
        pos = int(self.total_len)
        if pos + 1 > self.max_seq_len:
            raise ValueError(f"append at pos={pos} exceeds max_seq_len={self.max_seq_len}")

        tok_cast = p_tok.to(device=self.device, dtype=self.dtype)
        if pos < c.sink_tokens:
            self.sink_p[:, :, pos : pos + 1, :].copy_(tok_cast)
        else:
            ring_idx = (pos - c.sink_tokens) % self.ring_cap
            self.ring_p[:, :, ring_idx : ring_idx + 1, :].copy_(tok_cast)

        new_total = pos + 1
        rem = max(0, new_total - c.sink_tokens)
        target_quant = max(0, ((rem - c.recent_window) // c.group_size) * c.group_size)
        while self.quant_len < target_quant:
            grp_idx = self.quant_len // c.group_size
            start_rel = self.quant_len
            ring_indices = (
                torch.arange(start_rel, start_rel + c.group_size, device=self.device)
                % self.ring_cap
            )
            q_slice = self.ring_p[:, :, ring_indices, :].to(torch.float32)  # [B, H_kv, G, D]
            amax = q_slice.abs().amax(dim=2)  # [B, H_kv, D]
            scale = (amax / float(self.qmax)).clamp_min(1e-8)
            q_int = torch.round(q_slice / scale.unsqueeze(2)).clamp(-self.qmax, self.qmax).to(torch.int8)
            q_store = pack_int4_pairs(q_int) if int(c.bits) == 4 else q_int
            self.quant_p_q[:, :, grp_idx, :, :].copy_(q_store)
            self.quant_p_scale[:, :, grp_idx, :].copy_(scale)
            self.quant_len += c.group_size

        self.total_len = new_total
        self.total_len_buf.fill_(new_total)
        self.quant_len_buf.fill_(self.quant_len)

    def append_shared_proj_chunk(self, p_chunk: torch.Tensor) -> None:
        """Append a multi-token prefill chunk `[B, H_kv, L_chunk, D]` incrementally (bit-exact with full prefill!)."""
        c = self.config
        l_chunk = int(p_chunk.shape[2])
        if l_chunk == 0:
            return
        if self.total_len == 0:
            self.prefill_from_shared_proj(p_chunk)
            return
        if l_chunk == 1:
            self.append_shared_proj_token(p_chunk)
            return
        pos0 = int(self.total_len)
        new_total = pos0 + l_chunk
        if new_total > self.max_seq_len:
            raise ValueError(f"chunk append [{pos0}:{new_total}] exceeds max_seq_len={self.max_seq_len}")
        p_in = p_chunk.to(device=self.device, dtype=self.dtype).contiguous()
        # Any tokens still in sink region
        if pos0 < c.sink_tokens:
            s_take = min(l_chunk, c.sink_tokens - pos0)
            self.sink_p[:, :, pos0 : pos0 + s_take, :].copy_(p_in[:, :, :s_take, :])
            p_in = p_in[:, :, s_take:, :]
            pos0 += s_take
        rem_chunk = int(p_in.shape[2])
        if rem_chunk > 0:
            # Concatenate existing unquantized tail in ring_p + incoming chunk -> quantize all full groups in one shot!
            unq_start = c.sink_tokens + self.quant_len
            n_prev_unq = max(0, pos0 - unq_start)
            if n_prev_unq > 0:
                prev_rel = torch.arange(self.quant_len, self.quant_len + n_prev_unq, device=self.device) % self.ring_cap
                prev_tail = self.ring_p[:, :, prev_rel, :]
                combined = torch.cat([prev_tail, p_in], dim=2)
            else:
                combined = p_in
            n_comb = int(combined.shape[2])
            new_quant_toks = max(0, ((n_comb - c.recent_window) // c.group_size) * c.group_size)
            n_new_groups = new_quant_toks // c.group_size
            if n_new_groups > 0:
                g0 = self.quant_len // c.group_size
                q_slice = combined[:, :, :new_quant_toks, :].to(torch.float32).view(
                    self.batch_size, c.h_kv, n_new_groups, c.group_size, c.head_dim
                )
                amax = q_slice.abs().amax(dim=3)
                scale = (amax / float(self.qmax)).clamp_min(1e-8)
                q_int = torch.round(q_slice / scale.unsqueeze(3)).clamp(-self.qmax, self.qmax).to(torch.int8)
                q_store = pack_int4_pairs(q_int) if int(c.bits) == 4 else q_int
                self.quant_p_q[:, :, g0 : g0 + n_new_groups, :, :].copy_(q_store)
                self.quant_p_scale[:, :, g0 : g0 + n_new_groups, :].copy_(scale)
                self.quant_len += new_quant_toks
            tail = combined[:, :, new_quant_toks:, :]
            n_tail = int(tail.shape[2])
            if n_tail > 0:
                rel_pos = torch.arange(self.quant_len, self.quant_len + n_tail, device=self.device) % self.ring_cap
                self.ring_p[:, :, rel_pos, :] = tail
        self.total_len = new_total
        self.total_len_buf.fill_(new_total)
        self.quant_len_buf.fill_(self.quant_len)

    @torch.no_grad()
    def append_shared_proj_token_graph_safe(self, p_tok: torch.Tensor) -> None:
        """Branchless, zero-host-sync, O(G)-per-step CUDA-Graph-safe append (INT8 & packed INT4).

        Reads only fixed-address device buffers `total_len_buf` and `quant_len_buf` (no `.item()`,
        no Python `if/while` on sequence position, no O(S) full-history scans or allocations).
        Bit-exact with `append_shared_proj_token` and `prefill_from_shared_proj` on matching dtype.
        Note: `self.total_len` / `self.quant_len` Python shadow ints are NOT synced during capture;
        call `sync_host_lengths()` outside CUDA Graph when CPU inspection is needed.
        """
        c = self.config
        expected = (self.batch_size, c.h_kv, 1, c.head_dim)
        if tuple(int(x) for x in p_tok.shape) != expected:
            raise ValueError(f"p_tok shape {tuple(p_tok.shape)} != expected {expected}")
        if not (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            cur_total = int(self.total_len_buf.item())
            if cur_total >= self.max_seq_len:
                raise IndexError(
                    f"KiviSharedProjectionKVCache capacity exceeded: total_len={cur_total} >= max_seq_len={self.max_seq_len}"
                )

        tok_cast = p_tok.to(device=self.device, dtype=self.dtype)
        pos = self.total_len_buf  # [1] int64
        qlen = self.quant_len_buf  # [1] int64

        if c.sink_tokens > 0:
            is_sink = (pos < c.sink_tokens).view(1, 1, 1, 1)
            sink_idx = pos.clamp(0, c.sink_tokens - 1)
            old_sink = self.sink_p.index_select(2, sink_idx)
            new_sink = torch.where(is_sink, tok_cast, old_sink)
            self.sink_p.index_copy_(2, sink_idx, new_sink)
            write_ring = ~is_sink
        else:
            write_ring = torch.ones((1, 1, 1, 1), dtype=torch.bool, device=self.device)

        ring_idx = torch.remainder((pos - c.sink_tokens).clamp_min(0), self.ring_cap)
        old_ring = self.ring_p.index_select(2, ring_idx)
        new_ring = torch.where(write_ring, tok_cast, old_ring)
        self.ring_p.index_copy_(2, ring_idx, new_ring)

        new_total = pos + 1
        rem = (new_total - c.sink_tokens).clamp_min(0)
        should_flush = (rem - qlen) >= (c.recent_window + c.group_size)  # [1] bool

        grp_idx = torch.div(qlen, c.group_size, rounding_mode="floor").clamp(0, self.max_groups - 1)
        ring_indices = torch.remainder(qlen + self._group_offsets, self.ring_cap)  # [G] O(G), S-independent
        q_slice = self.ring_p.index_select(2, ring_indices).to(torch.float32)  # [B, H_kv, G, D]
        amax = q_slice.abs().amax(dim=2)  # [B, H_kv, D]
        scale = (amax / float(self.qmax)).clamp_min(1e-8)  # [B, H_kv, D]
        q_int = torch.round(q_slice / scale.unsqueeze(2)).clamp(-self.qmax, self.qmax).to(torch.int8)
        q_store = (pack_int4_pairs(q_int) if int(c.bits) == 4 else q_int).unsqueeze(2)  # [B, H_kv, 1, G_t, D]
        scale_u = scale.unsqueeze(2)  # [B, H_kv, 1, D]

        flush_q_mask = should_flush.view(1, 1, 1, 1, 1)
        flush_s_mask = should_flush.view(1, 1, 1, 1)
        old_q = self.quant_p_q.index_select(2, grp_idx)
        old_s = self.quant_p_scale.index_select(2, grp_idx)
        self.quant_p_q.index_copy_(2, grp_idx, torch.where(flush_q_mask, q_store, old_q))
        self.quant_p_scale.index_copy_(2, grp_idx, torch.where(flush_s_mask, scale_u, old_s))

        self.total_len_buf.add_(1)
        self.quant_len_buf.add_(should_flush.to(torch.int64) * int(c.group_size))

    def sync_host_lengths(self) -> tuple[int, int]:
        """Sync Python shadow counters from device length buffers (call outside CUDA Graph)."""
        self.total_len = int(self.total_len_buf.item())
        self.quant_len = int(self.quant_len_buf.item())
        return self.total_len, self.quant_len

    def allocated_resident_bytes(self) -> dict[str, int]:
        """Exact physically allocated tensor bytes (distinct from logical active `memory_bytes()`)."""
        def _tb(t: torch.Tensor) -> int:
            return int(t.numel() * t.element_size())

        sink_b = _tb(self.sink_p)
        quant_payload_b = _tb(self.quant_p_q)
        quant_scale_b = _tb(self.quant_p_scale)
        ring_b = _tb(self.ring_p)
        meta_bufs_b = _tb(self.total_len_buf) + _tb(self.quant_len_buf) + _tb(self._group_offsets)
        return {
            "allocated_sink_bytes": sink_b,
            "allocated_quant_payload_bytes": quant_payload_b,
            "allocated_quant_scale_bytes": quant_scale_b,
            "allocated_ring_bytes": ring_b,
            "allocated_index_meta_bytes": meta_bufs_b,
            "allocated_total_resident_bytes": sink_b + quant_payload_b + quant_scale_b + ring_b + meta_bufs_b,
        }

    def gather_dequantized_p(self, slot_ids: torch.Tensor) -> torch.Tensor:
        """Gather & KIVI-dequantize `p` strictly for selected `slot_ids [K_sel]` (never full L)."""
        c = self.config
        slots = slot_ids.to(torch.int64).to(self.device)
        k_sel = int(slots.numel())
        valid = (slots >= 0) & (slots < self.total_len_buf)
        safe = torch.where(valid, slots, torch.zeros_like(slots))

        is_sink = safe < c.sink_tokens
        rel = (safe - c.sink_tokens).clamp_min(0)
        is_quant = (~is_sink) & (rel < self.quant_len_buf)

        sink_idx = safe.clamp(max=max(0, c.sink_tokens - 1))
        if int(c.sink_tokens) > 0:
            p_sink = self.sink_p[:, :, sink_idx, :].to(torch.float32)
        else:
            p_sink = torch.zeros((1, 1, k_sel, c.head_dim), dtype=torch.float32, device=self.device)

        grp_idx = (rel // c.group_size).clamp(max=self.max_groups - 1); in_grp = rel % c.group_size
        if int(c.bits) == 4:
            packed = self.quant_p_q[:, :, grp_idx, in_grp // 2, :].to(torch.int32)
            nibble_shift = ((in_grp & 1) * 4).view(1, 1, -1, 1); nibble = (packed >> nibble_shift) & 0xF; q_vals = (nibble - 8).to(torch.float32)
        else:
            q_vals = self.quant_p_q[:, :, grp_idx, in_grp, :].to(torch.float32)
        q_scales = self.quant_p_scale[:, :, grp_idx, :]; p_quant = q_vals * q_scales

        ring_idx = rel % self.ring_cap
        p_ring = self.ring_p[:, :, ring_idx, :].to(torch.float32)

        p_sel = torch.where(
            is_sink.view(1, 1, k_sel, 1),
            p_sink,
            torch.where(is_quant.view(1, 1, k_sel, 1), p_quant, p_ring),
        )
        return torch.where(valid.view(1, 1, k_sel, 1), p_sel, torch.zeros_like(p_sel))

    def memory_bytes(self) -> dict[str, int | float]:
        """Compare Shared-Projection KIVI footprint vs standard separate K+V BF16."""
        c = self.config
        el_bytes = 2
        std_kv_bf16 = 2 * self.batch_size * c.h_kv * self.total_len * c.head_dim * el_bytes
        shared_bf16 = self.batch_size * c.h_kv * self.total_len * c.head_dim * el_bytes
        sink_bytes = self.batch_size * c.h_kv * min(self.total_len, c.sink_tokens) * c.head_dim * el_bytes
        quant_elem_bytes = 1.0 if c.bits == 8 else 0.5
        n_groups = self.quant_len // c.group_size
        quant_bytes = int(
            self.batch_size * c.h_kv * self.quant_len * c.head_dim * quant_elem_bytes
            + self.batch_size * c.h_kv * n_groups * c.head_dim * 4  # FP32 per-channel scales, no zero-point
        )
        res_tokens = max(0, self.total_len - min(self.total_len, c.sink_tokens) - self.quant_len)
        res_bytes = self.batch_size * c.h_kv * res_tokens * c.head_dim * el_bytes
        kivi_shared = sink_bytes + quant_bytes + res_bytes
        return {
            "standard_separate_kv_bf16_bytes": int(std_kv_bf16),
            "shared_proj_bf16_bytes": int(shared_bf16),
            "shared_proj_kivi_bytes": int(kivi_shared),
            "compression_ratio_vs_std_bf16": round(std_kv_bf16 / max(1, kivi_shared), 3),
        }


if TRITON_AVAILABLE:

    @triton.jit
    def _triton_d512_kivi_shared_kv_decode_kernel(
        q_ptr,  # [H_q, 512] fp32/bf16
        sink_p_ptr,  # [H_kv, S, 512]
        quant_q_ptr,  # [H_kv, max_groups, G, 512] int8
        quant_s_ptr,  # [H_kv, max_groups, 512] fp32
        ring_p_ptr,  # [H_kv, R_cap, 512]
        k_norm_w_ptr,  # [512] fp32
        cos_half_ptr,  # [max_seq, 256] fp32 (Gemma 4 proportional RoPE, nope dims cos=1)
        sin_half_ptr,  # [max_seq, 256] fp32 (Gemma 4 proportional RoPE, nope dims sin=0)
        slot_ids_ptr,  # [K_sel] int32
        total_len_ptr,  # [1] int64
        quant_len_ptr,  # [1] int64
        out_ptr,  # [H_q, 512] fp32
        stride_qh: tl.constexpr,
        stride_sh: tl.constexpr,
        stride_st: tl.constexpr,
        stride_qgh: tl.constexpr,
        stride_qgg: tl.constexpr,
        stride_qgt: tl.constexpr,
        stride_qsh: tl.constexpr,
        stride_qsg: tl.constexpr,
        stride_rh: tl.constexpr,
        stride_rt: tl.constexpr,
        stride_cos: tl.constexpr,
        H_Q_PER_KV: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        RING_CAP: tl.constexpr,
        K_SEL: tl.constexpr,
        NORM_EPS: tl.constexpr,
        SCALE: tl.constexpr,
        HALF_D: tl.constexpr,  # 256
        QUANT_BITS: tl.constexpr = 8,
    ):
        """Fused D=512 Split-D (2x256) KIVI + Shared-Projection KV + Gemma 4 Proportional RoPE.

        Directly matches HF Transformers `rotate_half` (`lo=[0..256)` paired with `hi=[256..512)`)
        for ANY `partial_rotary_factor` (default 0.25) with zero extra L1 reloads.
        """
        hq_id = tl.program_id(0)
        hkv_id = hq_id // H_Q_PER_KV

        total_len = tl.load(total_len_ptr)
        quant_len = tl.load(quant_len_ptr)

        offs_h = tl.arange(0, HALF_D)

        q_lo = tl.load(q_ptr + hq_id * stride_qh + offs_h).to(tl.float32)
        q_hi = tl.load(q_ptr + hq_id * stride_qh + HALF_D + offs_h).to(tl.float32)

        knw_lo = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
        knw_hi = tl.load(k_norm_w_ptr + HALF_D + offs_h).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc_lo = tl.zeros((HALF_D,), dtype=tl.float32)
        acc_hi = tl.zeros((HALF_D,), dtype=tl.float32)

        for idx in range(0, K_SEL):
            slot = tl.load(slot_ids_ptr + idx).to(tl.int64)
            if (slot >= 0) & (slot < total_len):
                if slot < SINK_TOKENS:
                    base = hkv_id * stride_sh + slot * stride_st
                    p_lo = tl.load(sink_p_ptr + base + offs_h).to(tl.float32)
                    p_hi = tl.load(sink_p_ptr + base + HALF_D + offs_h).to(tl.float32)
                else:
                    rel = slot - SINK_TOKENS
                    if rel < quant_len:
                        g_id = rel // GROUP_SIZE
                        g_off = rel - g_id * GROUP_SIZE
                        s_base = hkv_id * stride_qsh + g_id * stride_qsg
                        if QUANT_BITS == 4:
                            q_base4 = hkv_id * stride_qgh + g_id * stride_qgg + (g_off // 2) * stride_qgt
                            nibble_shift = (g_off & 1) * 4
                            packed_lo = tl.load(quant_q_ptr + q_base4 + offs_h).to(tl.int32)
                            packed_hi = tl.load(quant_q_ptr + q_base4 + HALF_D + offs_h).to(tl.int32)
                            q_lo_i = ((packed_lo >> nibble_shift) & 0xF) - 8
                            q_hi_i = ((packed_hi >> nibble_shift) & 0xF) - 8
                            p_lo = q_lo_i.to(tl.float32) * tl.load(quant_s_ptr + s_base + offs_h)
                            p_hi = q_hi_i.to(tl.float32) * tl.load(quant_s_ptr + s_base + HALF_D + offs_h)
                        else:
                            q_base = hkv_id * stride_qgh + g_id * stride_qgg + g_off * stride_qgt
                            p_lo = tl.load(quant_q_ptr + q_base + offs_h).to(tl.float32) * tl.load(quant_s_ptr + s_base + offs_h)
                            p_hi = tl.load(quant_q_ptr + q_base + HALF_D + offs_h).to(tl.float32) * tl.load(quant_s_ptr + s_base + HALF_D + offs_h)
                    else:
                        r_idx = rel % RING_CAP
                        r_base = hkv_id * stride_rh + r_idx * stride_rt
                        p_lo = tl.load(ring_p_ptr + r_base + offs_h).to(tl.float32)
                        p_hi = tl.load(ring_p_ptr + r_base + HALF_D + offs_h).to(tl.float32)

                # Full D=512 RMSNorm across both halves
                ss = (tl.sum(p_lo * p_lo) + tl.sum(p_hi * p_hi)) / 512.0
                rms_inv = 1.0 / tl.sqrt(ss + NORM_EPS)

                # V = v_norm_no_scale(p)
                v_lo = p_lo * rms_inv
                v_hi = p_hi * rms_inv

                # K_pre = k_norm(p)
                k_lo_pre = v_lo * knw_lo
                k_hi_pre = v_hi * knw_hi

                # Gemma 4 Proportional RoPE (NeoX rotate_half: lo <-> hi, nope dims cos=1, sin=0)
                cos_v = tl.load(cos_half_ptr + slot * stride_cos + offs_h)
                sin_v = tl.load(sin_half_ptr + slot * stride_cos + offs_h)
                k_lo_rot = k_lo_pre * cos_v - k_hi_pre * sin_v
                k_hi_rot = k_lo_pre * sin_v + k_hi_pre * cos_v

                score = (tl.sum(q_lo * k_lo_rot) + tl.sum(q_hi * k_hi_rot)) * SCALE

                m_new = tl.maximum(m_i, score)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
                p_w = tl.exp(score - m_new)
                l_i = l_i * alpha + p_w
                acc_lo = acc_lo * alpha + p_w * v_lo
                acc_hi = acc_hi * alpha + p_w * v_hi
                m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        tl.store(out_ptr + hq_id * stride_qh + offs_h, acc_lo * inv_l)
        tl.store(out_ptr + hq_id * stride_qh + HALF_D + offs_h, acc_hi * inv_l)

    @triton.jit
    def _triton_d512_kivi_shared_kv_decode_splitk_stage1_kernel(
        q_ptr,  # [H_q, 512] fp32/bf16
        sink_p_ptr,  # [H_kv, S, 512]
        quant_q_ptr,  # [H_kv, max_groups, G, 512] int8
        quant_s_ptr,  # [H_kv, max_groups, 512] fp32
        ring_p_ptr,  # [H_kv, R_cap, 512]
        k_norm_w_ptr,  # [512] fp32
        cos_half_ptr,  # [max_seq, 256] fp32
        sin_half_ptr,  # [max_seq, 256] fp32
        slot_ids_ptr,  # [K_sel] int32
        total_len_ptr,  # [1] int64
        quant_len_ptr,  # [1] int64
        partial_acc_ptr,  # [H_q, NUM_SPLITS, 512] fp32 (reuses KiviSplitKWorkspace)
        partial_m_ptr,  # [H_q, NUM_SPLITS] fp32
        partial_l_ptr,  # [H_q, NUM_SPLITS] fp32
        stride_qh: tl.constexpr,
        stride_sh: tl.constexpr,
        stride_st: tl.constexpr,
        stride_qgh: tl.constexpr,
        stride_qgg: tl.constexpr,
        stride_qgt: tl.constexpr,
        stride_qsh: tl.constexpr,
        stride_qsg: tl.constexpr,
        stride_rh: tl.constexpr,
        stride_rt: tl.constexpr,
        stride_cos: tl.constexpr,
        stride_pah: tl.constexpr,
        stride_pas: tl.constexpr,
        stride_pmh: tl.constexpr,
        stride_pms: tl.constexpr,
        stride_plh: tl.constexpr,
        stride_pls: tl.constexpr,
        k_sel,
        split_len,
        H_Q_PER_KV: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        RING_CAP: tl.constexpr,
        NORM_EPS: tl.constexpr,
        SCALE: tl.constexpr,
        HALF_D: tl.constexpr,  # 256
        QUANT_BITS: tl.constexpr = 8,
    ):
        """Split-K Stage 1 for D=512 Split-D (2x256) KIVI + Shared-Projection KV + Proportional RoPE.

        Grid: `(H_q, num_splits)`. Populates `KiviSplitKWorkspace` (`partial_acc`, `partial_m`,
        `partial_l`) so Stage 2 directly reuses D=256 `_static_kivi_sparse_attn_splitk_reduce_kernel`.
        """
        hq_id = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1).to(tl.int64)
        hkv_id = hq_id // H_Q_PER_KV

        total_len = tl.load(total_len_ptr)
        quant_len = tl.load(quant_len_ptr)

        k_start = split_id * split_len
        k_end = tl.minimum(k_start + split_len, k_sel)

        offs_h = tl.arange(0, HALF_D)

        q_lo = tl.load(q_ptr + hq_id * stride_qh + offs_h).to(tl.float32)
        q_hi = tl.load(q_ptr + hq_id * stride_qh + HALF_D + offs_h).to(tl.float32)

        knw_lo = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
        knw_hi = tl.load(k_norm_w_ptr + HALF_D + offs_h).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc_lo = tl.zeros((HALF_D,), dtype=tl.float32)
        acc_hi = tl.zeros((HALF_D,), dtype=tl.float32)

        for idx in range(k_start, k_end):
            slot = tl.load(slot_ids_ptr + idx).to(tl.int64)
            if (slot >= 0) & (slot < total_len):
                if slot < SINK_TOKENS:
                    base = hkv_id * stride_sh + slot * stride_st
                    p_lo = tl.load(sink_p_ptr + base + offs_h).to(tl.float32)
                    p_hi = tl.load(sink_p_ptr + base + HALF_D + offs_h).to(tl.float32)
                else:
                    rel = slot - SINK_TOKENS
                    if rel < quant_len:
                        g_id = rel // GROUP_SIZE
                        g_off = rel - g_id * GROUP_SIZE
                        s_base = hkv_id * stride_qsh + g_id * stride_qsg
                        if QUANT_BITS == 4:
                            q_base4 = hkv_id * stride_qgh + g_id * stride_qgg + (g_off // 2) * stride_qgt
                            nibble_shift = (g_off & 1) * 4
                            packed_lo = tl.load(quant_q_ptr + q_base4 + offs_h).to(tl.int32)
                            packed_hi = tl.load(quant_q_ptr + q_base4 + HALF_D + offs_h).to(tl.int32)
                            q_lo_i = ((packed_lo >> nibble_shift) & 0xF) - 8
                            q_hi_i = ((packed_hi >> nibble_shift) & 0xF) - 8
                            p_lo = q_lo_i.to(tl.float32) * tl.load(quant_s_ptr + s_base + offs_h)
                            p_hi = q_hi_i.to(tl.float32) * tl.load(quant_s_ptr + s_base + HALF_D + offs_h)
                        else:
                            q_base = hkv_id * stride_qgh + g_id * stride_qgg + g_off * stride_qgt
                            p_lo = tl.load(quant_q_ptr + q_base + offs_h).to(tl.float32) * tl.load(quant_s_ptr + s_base + offs_h)
                            p_hi = tl.load(quant_q_ptr + q_base + HALF_D + offs_h).to(tl.float32) * tl.load(quant_s_ptr + s_base + HALF_D + offs_h)
                    else:
                        r_idx = rel % RING_CAP
                        r_base = hkv_id * stride_rh + r_idx * stride_rt
                        p_lo = tl.load(ring_p_ptr + r_base + offs_h).to(tl.float32)
                        p_hi = tl.load(ring_p_ptr + r_base + HALF_D + offs_h).to(tl.float32)

                ss = (tl.sum(p_lo * p_lo) + tl.sum(p_hi * p_hi)) / 512.0
                rms_inv = 1.0 / tl.sqrt(ss + NORM_EPS)

                v_lo = p_lo * rms_inv
                v_hi = p_hi * rms_inv

                k_lo_pre = v_lo * knw_lo
                k_hi_pre = v_hi * knw_hi

                cos_v = tl.load(cos_half_ptr + slot * stride_cos + offs_h)
                sin_v = tl.load(sin_half_ptr + slot * stride_cos + offs_h)
                k_lo_rot = k_lo_pre * cos_v - k_hi_pre * sin_v
                k_hi_rot = k_lo_pre * sin_v + k_hi_pre * cos_v

                score = (tl.sum(q_lo * k_lo_rot) + tl.sum(q_hi * k_hi_rot)) * SCALE

                m_new = tl.maximum(m_i, score)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
                p_w = tl.exp(score - m_new)
                l_i = l_i * alpha + p_w
                acc_lo = acc_lo * alpha + p_w * v_lo
                acc_hi = acc_hi * alpha + p_w * v_hi
                m_i = m_new

        pa_base = hq_id * stride_pah + split_id * stride_pas
        tl.store(partial_acc_ptr + pa_base + offs_h, acc_lo)
        tl.store(partial_acc_ptr + pa_base + HALF_D + offs_h, acc_hi)
        tl.store(partial_m_ptr + hq_id * stride_pmh + split_id * stride_pms, m_i)
        tl.store(partial_l_ptr + hq_id * stride_plh + split_id * stride_pls, l_i)


def resolve_d512_splitk_num_splits(
    h_q: int,
    k_sel: int,
    *,
    target_ctas: int = 256,
    min_tokens_per_split: int = 64,
    max_splits: int = 32,
) -> int:
    """Choose a power-of-two `num_splits` so `(H_q * num_splits)` saturates A100/A800 SMs (provisional standard: splits=32 for H_q=8, K>=2048)."""
    hq = max(1, int(h_q))
    ks = max(1, int(k_sel))
    desired = max(1, (int(target_ctas) + hq - 1) // hq)
    cap_by_tokens = max(1, ks // max(1, int(min_tokens_per_split)))
    raw = min(desired, cap_by_tokens, max(1, int(max_splits)))
    # Largest power of two <= raw (minimum 1)
    p = 1
    while (p << 1) <= raw:
        p <<= 1
    return p


def merge_splitk_online_softmax(
    partial_acc: torch.Tensor,  # [H_q, S, D] fp32
    partial_m: torch.Tensor,  # [H_q, S] fp32
    partial_l: torch.Tensor,  # [H_q, S] fp32
) -> torch.Tensor:
    """Exact numerically-stable online-softmax reduction matching D=256 Split-K Stage 2."""
    h_q, num_splits, d = partial_acc.shape
    device = partial_acc.device
    m_glob = torch.full((h_q,), float("-inf"), dtype=torch.float32, device=device)
    l_glob = torch.zeros((h_q,), dtype=torch.float32, device=device)
    acc_glob = torch.zeros((h_q, d), dtype=torch.float32, device=device)

    for s_idx in range(num_splits):
        m_s = partial_m[:, s_idx]
        l_s = partial_l[:, s_idx]
        acc_s = partial_acc[:, s_idx, :]
        has_s = l_s > 0.0
        new_m = torch.where(has_s, torch.maximum(m_glob, m_s), m_glob)
        alpha_g = torch.where(m_glob == float("-inf"), torch.zeros_like(new_m), torch.exp(m_glob - new_m))
        alpha_s = torch.where(has_s, torch.exp(m_s - new_m), torch.zeros_like(new_m))
        l_glob = l_glob * alpha_g + l_s * alpha_s
        acc_glob = acc_glob * alpha_g.unsqueeze(-1) + acc_s * alpha_s.unsqueeze(-1)
        m_glob = new_m

    inv_l = torch.where(l_glob > 0.0, 1.0 / l_glob, torch.zeros_like(l_glob))
    return acc_glob * inv_l.unsqueeze(-1)


def d512_kivi_shared_kv_sparse_decode(
    q: torch.Tensor,  # [B, H_q, 1, D] (already Q-normed + Proportional-RoPEd)
    cache: KiviSharedProjectionKVCache,
    slot_ids: torch.Tensor,  # [K_sel] int32
    k_norm_weight: torch.Tensor,  # [D]
    cos_half_table: torch.Tensor,  # [max_seq, D // 2]
    sin_half_table: torch.Tensor,  # [max_seq, D // 2]
    *,
    scaling: float | None = None,
    num_splits: int = 1,
    splitk_workspace: KiviSplitKWorkspace | None = None,
    out: torch.Tensor | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Execute D=512 Sparse Decode with KIVI + Gemma 4 Shared-Projection KV + Proportional RoPE.

    When `num_splits > 1`, parallelizes across K-slices (`grid=(H_q, num_splits)`) using the
    reused D=256 `KiviSplitKWorkspace` and `_static_kivi_sparse_attn_splitk_reduce_kernel`.
    """
    b, h_q, q_len, d = q.shape
    c = cache.config
    assert q_len == 1, "Decode expects q_len == 1"
    assert d == c.head_dim, f"Expected D={c.head_dim}, got {d}"
    assert h_q % c.h_kv == 0, f"H_q={h_q} must be divisible by H_kv={c.h_kv}"
    assert cos_half_table.shape[-1] == d // 2, f"Expected cos_half width {d // 2}, got {cos_half_table.shape[-1]}"
    h_q_per_kv = h_q // c.h_kv
    scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(d)))
    ns = max(1, int(num_splits))
    k_sel = int(slot_ids.numel())

    if use_triton and TRITON_AVAILABLE and q.is_cuda and b == 1 and d == 512:
        q_2d = q.squeeze(0).squeeze(1).contiguous()
        out_4d = out if out is not None else torch.empty((1, h_q, 1, d), dtype=torch.float32, device=q.device)
        out_2d = out_4d.view(h_q, d)

        if ns <= 1:
            _triton_d512_kivi_shared_kv_decode_kernel[(h_q,)](
                q_2d,
                cache.sink_p.squeeze(0),
                cache.quant_p_q.squeeze(0),
                cache.quant_p_scale.squeeze(0),
                cache.ring_p.squeeze(0),
                k_norm_weight.to(torch.float32).contiguous(),
                cos_half_table.to(torch.float32).contiguous(),
                sin_half_table.to(torch.float32).contiguous(),
                slot_ids.to(torch.int32).contiguous(),
                cache.total_len_buf,
                cache.quant_len_buf,
                out_2d,
                stride_qh=q_2d.stride(0),
                stride_sh=cache.sink_p.stride(1),
                stride_st=cache.sink_p.stride(2),
                stride_qgh=cache.quant_p_q.stride(1),
                stride_qgg=cache.quant_p_q.stride(2),
                stride_qgt=cache.quant_p_q.stride(3),
                stride_qsh=cache.quant_p_scale.stride(1),
                stride_qsg=cache.quant_p_scale.stride(2),
                stride_rh=cache.ring_p.stride(1),
                stride_rt=cache.ring_p.stride(2),
                stride_cos=cos_half_table.stride(0),
                H_Q_PER_KV=h_q_per_kv,
                SINK_TOKENS=c.sink_tokens,
                GROUP_SIZE=c.group_size,
                RING_CAP=cache.ring_cap,
                K_SEL=k_sel,
                NORM_EPS=c.norm_eps,
                SCALE=scale,
                HALF_D=256,
                QUANT_BITS=int(c.bits),
            )
            return out_4d.to(q.dtype)

        ws = splitk_workspace
        if ws is None:
            ws = allocate_kivi_splitk_workspace(h_q, d, ns, q.device)
        if ws.num_splits < ns or ws.partial_acc.shape[0] < h_q or ws.partial_acc.shape[2] != d:
            raise ValueError(
                f"splitk_workspace shape mismatch: got ({ws.partial_acc.shape}), need (>= {h_q}, >= {ns}, {d})"
            )

        split_len = max(1, (k_sel + ns - 1) // ns)
        _triton_d512_kivi_shared_kv_decode_splitk_stage1_kernel[(h_q, ns)](
            q_2d,
            cache.sink_p.squeeze(0),
            cache.quant_p_q.squeeze(0),
            cache.quant_p_scale.squeeze(0),
            cache.ring_p.squeeze(0),
            k_norm_weight.to(torch.float32).contiguous(),
            cos_half_table.to(torch.float32).contiguous(),
            sin_half_table.to(torch.float32).contiguous(),
            slot_ids.to(torch.int32).contiguous(),
            cache.total_len_buf,
            cache.quant_len_buf,
            ws.partial_acc,
            ws.partial_m,
            ws.partial_l,
            stride_qh=q_2d.stride(0),
            stride_sh=cache.sink_p.stride(1),
            stride_st=cache.sink_p.stride(2),
            stride_qgh=cache.quant_p_q.stride(1),
            stride_qgg=cache.quant_p_q.stride(2),
            stride_qgt=cache.quant_p_q.stride(3),
            stride_qsh=cache.quant_p_scale.stride(1),
            stride_qsg=cache.quant_p_scale.stride(2),
            stride_rh=cache.ring_p.stride(1),
            stride_rt=cache.ring_p.stride(2),
            stride_cos=cos_half_table.stride(0),
            stride_pah=ws.partial_acc.stride(0),
            stride_pas=ws.partial_acc.stride(1),
            stride_pmh=ws.partial_m.stride(0),
            stride_pms=ws.partial_m.stride(1),
            stride_plh=ws.partial_l.stride(0),
            stride_pls=ws.partial_l.stride(1),
            k_sel=k_sel,
            split_len=split_len,
            H_Q_PER_KV=h_q_per_kv,
            SINK_TOKENS=c.sink_tokens,
            GROUP_SIZE=c.group_size,
            RING_CAP=cache.ring_cap,
            NORM_EPS=c.norm_eps,
            SCALE=scale,
            HALF_D=256,
            QUANT_BITS=int(c.bits),
        )
        # Directly reuse D=256 Stage-2 Split-K online-softmax merge kernel
        _static_kivi_sparse_attn_splitk_reduce_kernel[(h_q,)](
            ws.partial_acc,
            ws.partial_m,
            ws.partial_l,
            out_4d,
            ws.partial_acc.stride(0),
            ws.partial_acc.stride(1),
            ws.partial_acc.stride(2),
            ws.partial_m.stride(0),
            ws.partial_m.stride(1),
            ws.partial_l.stride(0),
            ws.partial_l.stride(1),
            out_4d.stride(1),
            out_4d.stride(3),
            NUM_SPLITS=ns,
            D=d,
            BLOCK_D=512,
        )
        return out_4d.to(q.dtype)

    # Exact PyTorch reference: gather & dequantize ONLY K_sel slots, then fuse K/V reconstruction
    slots = slot_ids.to(torch.int64).to(q.device)
    valid = (slots >= 0) & (slots < cache.total_len)
    safe_slots = torch.where(valid, slots, torch.zeros_like(slots))

    p_sel = cache.gather_dequantized_p(slots)  # [B, H_kv, K_sel, D]
    rms_inv = torch.rsqrt(p_sel.pow(2).mean(dim=-1, keepdim=True) + c.norm_eps)
    v_sel = p_sel * rms_inv  # Gemma 4 v_norm_no_scale
    k_pre = v_sel * k_norm_weight.to(torch.float32).view(1, 1, 1, d)

    cos_sel = cos_half_table[safe_slots].to(torch.float32).view(1, 1, -1, d // 2)
    sin_sel = sin_half_table[safe_slots].to(torch.float32).view(1, 1, -1, d // 2)
    k_sel_t = apply_proportional_rope(k_pre, cos_sel, sin_sel)

    k_exp = k_sel_t.repeat_interleave(h_q_per_kv, dim=1)
    v_exp = v_sel.repeat_interleave(h_q_per_kv, dim=1)

    scores = torch.matmul(q.to(torch.float32), k_exp.transpose(-2, -1)) * scale
    scores = scores.masked_fill(~valid.view(1, 1, 1, -1), float("-inf"))

    if ns > 1 and b == 1:
        ws = splitk_workspace
        if ws is None:
            ws = allocate_kivi_splitk_workspace(h_q, d, ns, q.device)
        if ws.num_splits < ns or ws.partial_acc.shape[0] < h_q or ws.partial_acc.shape[2] != d:
            raise ValueError(
                f"splitk_workspace shape mismatch: got ({ws.partial_acc.shape}), need (>= {h_q}, >= {ns}, {d})"
            )
        split_len = max(1, (k_sel + ns - 1) // ns)
        sc_2d = scores[0, :, 0, :]  # [H_q, K_sel]
        v_3d = v_exp[0]  # [H_q, K_sel, D]
        for s_idx in range(ns):
            s0 = s_idx * split_len
            s1 = min(s0 + split_len, k_sel)
            if s0 >= s1:
                ws.partial_m[:h_q, s_idx].fill_(float("-inf"))
                ws.partial_l[:h_q, s_idx].zero_()
                ws.partial_acc[:h_q, s_idx, :].zero_()
                continue
            sc_slice = sc_2d[:, s0:s1]
            v_slice = v_3d[:, s0:s1, :]
            m_s = sc_slice.max(dim=-1).values
            has_valid = torch.isfinite(m_s)
            m_safe = torch.where(has_valid, m_s, torch.zeros_like(m_s))
            p_s = torch.where(torch.isfinite(sc_slice), torch.exp(sc_slice - m_safe.unsqueeze(-1)), torch.zeros_like(sc_slice))
            l_s = p_s.sum(dim=-1)
            acc_s = torch.bmm(p_s.unsqueeze(1), v_slice).squeeze(1)
            ws.partial_m[:h_q, s_idx].copy_(m_s)
            ws.partial_l[:h_q, s_idx].copy_(l_s)
            ws.partial_acc[:h_q, s_idx, :].copy_(acc_s)
        merged = merge_splitk_online_softmax(
            ws.partial_acc[:h_q, :ns, :],
            ws.partial_m[:h_q, :ns],
            ws.partial_l[:h_q, :ns],
        ).view(1, h_q, 1, d)
        if out is not None:
            out.copy_(merged)
            return out
        return merged

    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    res = torch.matmul(probs, v_exp)
    if out is not None:
        out.copy_(res)
        return out
    return res
