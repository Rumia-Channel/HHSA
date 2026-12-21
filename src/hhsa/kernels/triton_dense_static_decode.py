"""Audit #1: CUDA-Graph-Safe Split-K FlashDecoding Triton Kernel for Dense BF16 over StaticCache.

Eliminates the 4D `attn_mask` SDPA dispatch penalty observed on HuggingFace `StaticCache`
at 16K/32K (`33.84 ms/tok` vs hardware-optimal KV-bandwidth floor) by:
  1. Reading GPU-resident `q_pos` (`[1]` int64) directly inside the kernel (zero 4D mask,
     zero host sync, 100% CUDA-Graph capturable).
  2. Partitioning `[0 .. q_pos]` across a fixed `NUM_SPLITS=16` grid `(Hq, NUM_SPLITS)`
     (= 256 CTAs for Qwen3.5-9B `Hq=16`), saturating all 108 A100 SMs with online FP32 softmax.
  3. Using pre-allocated static-address reduction buffers so Whole-Model CUDA Graph capture
     has zero dynamic allocations.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.adapters.base import AttentionInputs, AttentionOutput

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE: bool = True
except ImportError:  # pragma: no cover
    TRITON_AVAILABLE = False

DEFAULT_NUM_SPLITS: int = 16


def _mark_static(t: torch.Tensor) -> None:
    mark = getattr(getattr(torch, "_dynamo", None), "mark_static_address", None)
    if callable(mark):
        try:
            mark(t)
        except Exception:
            pass


if TRITON_AVAILABLE:

    @triton.jit
    def _dense_static_splitk_stage1_kernel(
        Q,  # [1, Hq, 1, D]
        K,  # [1, Hkv, max_cache_len, D]
        V,  # [1, Hkv, max_cache_len, D]
        Q_POS,  # [1] int64 GPU-resident query position
        OUT_ACC,  # [Hq, NUM_SPLITS, D] FP32 unnormalized weighted sum
        OUT_M,  # [Hq, NUM_SPLITS] FP32 max logit
        OUT_L,  # [Hq, NUM_SPLITS] FP32 exp sum
        sqh,
        sqd,
        skh,
        skn,
        skd,
        svh,
        svn,
        svd,
        so_h,
        so_s,
        so_d,
        scale,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        h_q = tl.program_id(0)
        split_id = tl.program_id(1)
        h_kv = h_q // N_REP

        cur_len = tl.load(Q_POS).to(tl.int32) + 1
        chunk = (cur_len + NUM_SPLITS - 1) // NUM_SPLITS
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        split_start = split_id * chunk
        split_end = tl.minimum(split_start + chunk, cur_len)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        if split_start >= split_end:
            tl.store(OUT_M + h_q * NUM_SPLITS + split_id, float("-inf"))
            tl.store(OUT_L + h_q * NUM_SPLITS + split_id, 0.0)
            tl.store(
                OUT_ACC + h_q * so_h + split_id * so_s + d_offs * so_d,
                tl.zeros([BLOCK_D], dtype=tl.float32),
                mask=d_mask,
            )
            return

        q = tl.load(Q + h_q * sqh + d_offs * sqd, mask=d_mask, other=0.0).to(tl.float32)
        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        k_base = K + h_kv * skh
        v_base = V + h_kv * svh

        for start_n in range(split_start, split_end, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offs < split_end

            k_tile = tl.load(
                k_base + n_offs[:, None] * skn + d_offs[None, :] * skd,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(k_tile * q[None, :], axis=1) * scale
            qk = tl.where(n_mask, qk, float("-inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)

            v_tile = tl.load(
                v_base + n_offs[:, None] * svn + d_offs[None, :] * svd,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        tl.store(OUT_M + h_q * NUM_SPLITS + split_id, m_i)
        tl.store(OUT_L + h_q * NUM_SPLITS + split_id, l_i)
        tl.store(OUT_ACC + h_q * so_h + split_id * so_s + d_offs * so_d, acc, mask=d_mask)

    @triton.jit
    def _dense_static_splitk_reduce_kernel(
        IN_ACC,  # [Hq, NUM_SPLITS, D] FP32
        IN_M,  # [Hq, NUM_SPLITS] FP32
        IN_L,  # [Hq, NUM_SPLITS] FP32
        OUT,  # [1, Hq, 1, D]
        si_h,
        si_s,
        si_d,
        so_h,
        so_d,
        D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        h_q = tl.program_id(0)
        s_offs = tl.arange(0, NUM_SPLITS)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        m_s = tl.load(IN_M + h_q * NUM_SPLITS + s_offs)
        l_s = tl.load(IN_L + h_q * NUM_SPLITS + s_offs)
        m_global = tl.max(m_s, axis=0)
        safe_m_global = tl.where(m_global > float("-inf"), m_global, 0.0)

        valid_s = m_s > float("-inf")
        scale_s = tl.where(valid_s, tl.exp(m_s - safe_m_global), 0.0)
        l_global = tl.sum(l_s * scale_s, axis=0)
        inv_l = tl.where(l_global > 0.0, 1.0 / l_global, 0.0)

        acc_tile = tl.load(
            IN_ACC + h_q * si_h + s_offs[:, None] * si_s + d_offs[None, :] * si_d,
            mask=d_mask[None, :],
            other=0.0,
        )
        out = tl.sum(acc_tile * scale_s[:, None], axis=0) * inv_l
        tl.store(OUT + h_q * so_h + d_offs * so_d, out, mask=d_mask)

    @triton.jit
    def _sparse_static_splitk_stage1_kernel(
        Q,  # [1, Hq, 1, D]
        K,  # [1, Hkv, max_cache_len, D]
        V,  # [1, Hkv, max_cache_len, D]
        SLOTS,  # [K_sel] int32/int64 (-1 padded)
        OUT_ACC,  # [Hq, NUM_SPLITS, D] FP32 unnormalized weighted sum
        OUT_M,  # [Hq, NUM_SPLITS] FP32 max logit
        OUT_L,  # [Hq, NUM_SPLITS] FP32 exp sum
        sqh,
        sqd,
        skh,
        skn,
        skd,
        svh,
        svn,
        svd,
        s_slot,
        so_h,
        so_s,
        so_d,
        ksel,
        tk,
        scale,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        h_q = tl.program_id(0)
        split_id = tl.program_id(1)
        h_kv = h_q // N_REP

        chunk = (ksel + NUM_SPLITS - 1) // NUM_SPLITS
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        split_start = split_id * chunk
        split_end = tl.minimum(split_start + chunk, ksel)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        if split_start >= split_end:
            tl.store(OUT_M + h_q * NUM_SPLITS + split_id, float("-inf"))
            tl.store(OUT_L + h_q * NUM_SPLITS + split_id, 0.0)
            tl.store(
                OUT_ACC + h_q * so_h + split_id * so_s + d_offs * so_d,
                tl.zeros([BLOCK_D], dtype=tl.float32),
                mask=d_mask,
            )
            return

        q = tl.load(Q + h_q * sqh + d_offs * sqd, mask=d_mask, other=0.0).to(tl.float32)
        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        k_base = K + h_kv * skh
        v_base = V + h_kv * svh

        for start_n in range(split_start, split_end, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offs < split_end
            slot = tl.load(SLOTS + n_offs * s_slot, mask=n_mask, other=-1).to(tl.int64)
            valid = n_mask & (slot >= 0) & (slot < tk)
            safe_slot = tl.where(valid, slot, 0)

            k_tile = tl.load(
                k_base + safe_slot[:, None] * skn + d_offs[None, :] * skd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(k_tile * q[None, :], axis=1) * scale
            qk = tl.where(valid, qk, float("-inf"))

            m_ij = tl.max(qk, axis=0)
            has_valid = m_ij > float("-inf")
            m_new = tl.where(has_valid, tl.maximum(m_i, m_ij), m_i)
            safe_m_new = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.where(m_i > float("-inf"), tl.exp(m_i - safe_m_new), 0.0)
            p = tl.where(valid & has_valid, tl.exp(qk - safe_m_new), 0.0)

            v_tile = tl.load(
                v_base + safe_slot[:, None] * svn + d_offs[None, :] * svd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        tl.store(OUT_M + h_q * NUM_SPLITS + split_id, m_i)
        tl.store(OUT_L + h_q * NUM_SPLITS + split_id, l_i)
        tl.store(OUT_ACC + h_q * so_h + split_id * so_s + d_offs * so_d, acc, mask=d_mask)


def triton_sparse_static_decode(
    q: torch.Tensor,  # [1, Hq, 1, D]
    k: torch.Tensor,  # [1, Hkv, max_cache_len, D]
    v: torch.Tensor,  # [1, Hkv, max_cache_len, D]
    token_slots: torch.Tensor,  # [1, 1, K_sel] or [K_sel] int32/int64 (-1 padded)
    *,
    scaling: float,
    num_splits: int = DEFAULT_NUM_SPLITS,
    scratch_acc: torch.Tensor | None = None,
    scratch_m: torch.Tensor | None = None,
    scratch_l: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bounded Split-K (CUDA-Graph-safe) FlashDecoding for Sparse BF16/FP32 over StaticCache.

    Uses fixed `NUM_SPLITS` (default 16 -> 256 CTAs for Hq=16) and static reduction scratch
    buffers so register usage stays O(1) independent of K (safe from K=512 through K=65536+).
    """
    b, hq, tq, d = q.shape
    hkv = int(k.shape[1])
    tk = int(k.shape[2])
    if b != 1 or tq != 1:
        raise ValueError(f"Expected single-token decode [1, Hq, 1, D], got {tuple(q.shape)}")
    n_rep = hq // hkv
    slots_1d = token_slots.reshape(-1)
    ksel = int(slots_1d.numel())
    if ksel == 0:
        return torch.zeros_like(q)

    if TRITON_AVAILABLE and q.is_cuda and k.is_cuda and v.is_cuda:
        ns = 1 << (max(1, int(num_splits)) - 1).bit_length()
        block_d = 1 << (d - 1).bit_length()
        if scratch_acc is None:
            scratch_acc = torch.empty((hq, ns, d), dtype=torch.float32, device=q.device)
        if scratch_m is None:
            scratch_m = torch.empty((hq, ns), dtype=torch.float32, device=q.device)
        if scratch_l is None:
            scratch_l = torch.empty((hq, ns), dtype=torch.float32, device=q.device)
        out = torch.empty_like(q)

        _sparse_static_splitk_stage1_kernel[(hq, ns)](
            q,
            k,
            v,
            slots_1d,
            scratch_acc,
            scratch_m,
            scratch_l,
            q.stride(1),
            q.stride(3),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            slots_1d.stride(0),
            scratch_acc.stride(0),
            scratch_acc.stride(1),
            scratch_acc.stride(2),
            ksel,
            tk,
            float(scaling),
            N_REP=n_rep,
            D=d,
            NUM_SPLITS=ns,
            BLOCK_N=64,
            BLOCK_D=block_d,
        )
        _dense_static_splitk_reduce_kernel[(hq,)](
            scratch_acc,
            scratch_m,
            scratch_l,
            out,
            scratch_acc.stride(0),
            scratch_acc.stride(1),
            scratch_acc.stride(2),
            out.stride(1),
            out.stride(3),
            D=d,
            NUM_SPLITS=ns,
            BLOCK_D=block_d,
        )
        return out

    # Exact CPU / non-Triton fallback
    slots = slots_1d.to(torch.long)
    valid = (slots >= 0) & (slots < tk)
    safe = slots.clamp(min=0, max=max(0, tk - 1))
    k_sel = k.index_select(2, safe)
    v_sel = v.index_select(2, safe)
    if n_rep > 1:
        k_sel = k_sel.repeat_interleave(n_rep, dim=1)
        v_sel = v_sel.repeat_interleave(n_rep, dim=1)
    scores = torch.matmul(q.to(torch.float32), k_sel.to(torch.float32).transpose(-1, -2)) * float(scaling)
    scores = scores.masked_fill(~valid.view(1, 1, 1, -1), float("-inf"))
    has_any = valid.any()
    weights = torch.where(has_any, F.softmax(scores, dim=-1), torch.zeros_like(scores)).to(q.dtype)
    return torch.matmul(weights, v_sel)


def triton_dense_static_decode(
    q: torch.Tensor,  # [1, Hq, 1, D]
    k: torch.Tensor,  # [1, Hkv, max_cache_len, D]
    v: torch.Tensor,  # [1, Hkv, max_cache_len, D]
    q_pos: torch.Tensor,  # [1] int64
    *,
    scaling: float,
    num_splits: int = DEFAULT_NUM_SPLITS,
    scratch_acc: torch.Tensor | None = None,
    scratch_m: torch.Tensor | None = None,
    scratch_l: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-mask, CUDA-Graph-safe Split-K FlashDecoding for Dense StaticCache decode."""
    b, hq, tq, d = q.shape
    hkv = int(k.shape[1])
    if b != 1 or tq != 1:
        raise ValueError(f"Expected single-token decode [1, Hq, 1, D], got {tuple(q.shape)}")
    n_rep = hq // hkv

    if TRITON_AVAILABLE and q.is_cuda and k.is_cuda and v.is_cuda:
        ns = 1 << (max(1, int(num_splits)) - 1).bit_length()
        block_d = 1 << (d - 1).bit_length()
        if scratch_acc is None:
            scratch_acc = torch.empty((hq, ns, d), dtype=torch.float32, device=q.device)
        if scratch_m is None:
            scratch_m = torch.empty((hq, ns), dtype=torch.float32, device=q.device)
        if scratch_l is None:
            scratch_l = torch.empty((hq, ns), dtype=torch.float32, device=q.device)
        out = torch.empty_like(q)

        _dense_static_splitk_stage1_kernel[(hq, ns)](
            q,
            k,
            v,
            q_pos,
            scratch_acc,
            scratch_m,
            scratch_l,
            q.stride(1),
            q.stride(3),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            scratch_acc.stride(0),
            scratch_acc.stride(1),
            scratch_acc.stride(2),
            float(scaling),
            N_REP=n_rep,
            D=d,
            NUM_SPLITS=ns,
            BLOCK_N=64,
            BLOCK_D=block_d,
        )
        _dense_static_splitk_reduce_kernel[(hq,)](
            scratch_acc,
            scratch_m,
            scratch_l,
            out,
            scratch_acc.stride(0),
            scratch_acc.stride(1),
            scratch_acc.stride(2),
            out.stride(1),
            out.stride(3),
            D=d,
            NUM_SPLITS=ns,
            BLOCK_D=block_d,
        )
        return out

    # Exact CPU / non-Triton fallback
    max_len = int(k.shape[2])
    k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
    pos_idx = torch.arange(max_len, device=q.device, dtype=torch.long)
    mask = (pos_idx <= q_pos.reshape(1)).view(1, 1, 1, max_len)
    return F.scaled_dot_product_attention(
        q, k_exp, v_exp, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=float(scaling)
    )


class StaticDenseTritonGraphBackend:
    """Fair, unpenalized Dense BF16 AttentionBackend for StaticCache + Full-Model CUDA Graph."""

    def __init__(
        self,
        *,
        num_q_heads: int,
        head_dim: int,
        device: torch.device,
        num_splits: int = DEFAULT_NUM_SPLITS,
    ) -> None:
        self.num_q_heads = int(num_q_heads)
        self.head_dim = int(head_dim)
        self.num_splits = 1 << (max(1, int(num_splits)) - 1).bit_length()
        self.device = device
        self._scratch_acc = torch.empty(
            (self.num_q_heads, self.num_splits, self.head_dim), dtype=torch.float32, device=device
        )
        self._scratch_m = torch.empty(
            (self.num_q_heads, self.num_splits), dtype=torch.float32, device=device
        )
        self._scratch_l = torch.empty(
            (self.num_q_heads, self.num_splits), dtype=torch.float32, device=device
        )
        _mark_static(self._scratch_acc)
        _mark_static(self._scratch_m)
        _mark_static(self._scratch_l)

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: Any = None,
    ) -> AttentionOutput:
        return self.forward(inputs)

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        q, k, v = inputs.query, inputs.key, inputs.value
        tq = int(q.shape[2])
        scaling = float(inputs.scaling)
        if tq > 1:
            k_act = k[:, :, :tq, :]
            v_act = v[:, :, :tq, :]
            n_rep = int(q.shape[1]) // int(k_act.shape[1])
            if n_rep > 1:
                k_act = k_act.repeat_interleave(n_rep, dim=1)
                v_act = v_act.repeat_interleave(n_rep, dim=1)
            out = F.scaled_dot_product_attention(
                q, k_act, v_act, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scaling
            )
            return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})

        q_pos = inputs.query_positions.reshape(1).to(torch.long)
        out = triton_dense_static_decode(
            q,
            k,
            v,
            q_pos,
            scaling=scaling,
            num_splits=self.num_splits,
            scratch_acc=self._scratch_acc,
            scratch_m=self._scratch_m,
            scratch_l=self._scratch_l,
        )
        return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})


class StaticDenseKiviGraphBackend:
    """True Dense + KIVI K8V4 control AttentionBackend (attends to 100% of [0..total_len-1] tokens).

    ZERO Indexer, ZERO candidate selection, ZERO sparsity — strictly isolates KIVI KV compression
    from HHSA sparse selection under identical CUDA Graph & Split-K execution conditions.
    """

    def __init__(
        self,
        *,
        num_q_heads: int,
        head_dim: int,
        max_cache_len: int,
        device: torch.device,
        num_splits: int = DEFAULT_NUM_SPLITS,
        kivi_kernel_variant: str = "ref",
    ) -> None:
        from hhsa.kernels.triton_kivi_static_graph import allocate_kivi_splitk_workspace

        self.num_q_heads = int(num_q_heads)
        self.head_dim = int(head_dim)
        self.max_cache_len = int(max_cache_len)
        self.num_splits = max(1, int(num_splits))
        self.kivi_kernel_variant = str(kivi_kernel_variant or "ref")
        self.device = device
        self._dense_slots = torch.arange(self.max_cache_len, device=device, dtype=torch.int32).view(1, 1, self.max_cache_len)
        _mark_static(self._dense_slots)
        self._kivi_ws = allocate_kivi_splitk_workspace(self.num_q_heads, self.head_dim, self.num_splits, device)
        self._audit_counts: dict[str, int] = {"kivi_decode_calls": 0, "silent_fallbacks": 0, "indexer_calls": 0}

    def reset_state(self) -> None:
        pass

    def runtime_audit(self, cache: Any = None) -> dict[str, Any]:
        kivi_info: dict[str, Any] = {}
        if cache is not None and bool(getattr(cache, "is_static_kivi", False)):
            zero_dual = True
            for lid in getattr(cache, "full_attention_layers", ()):
                layer = cache.get_kivi_layer(lid)
                if layer.keys is not None or layer.values is not None:
                    zero_dual = False
            kivi_info = {
                "is_static_kivi": True,
                "zero_bf16_dual_retention": zero_dual,
                "mode": getattr(cache, "mode_name", "kivi_static"),
                "memory_breakdown": (
                    cache.detailed_memory_breakdown()
                    if hasattr(cache, "detailed_memory_breakdown")
                    else {}
                ),
            }
        return {
            "backend": "StaticDenseKiviGraphBackend",
            "sparse_selection_bypassed": True,
            "dense_kivi_all_tokens_attended": True,
            "use_int8_indexer": False,
            "kivi_kernel_variant": self.kivi_kernel_variant,
            "kivi_num_splits": self.num_splits,
            "dispatch_counts": dict(self._audit_counts),
            "memory_bytes": {
                "kivi_splitk_workspace_bytes": int(
                    self._kivi_ws.partial_acc.numel() * self._kivi_ws.partial_acc.element_size()
                    + self._kivi_ws.partial_m.numel() * self._kivi_ws.partial_m.element_size()
                    + self._kivi_ws.partial_l.numel() * self._kivi_ws.partial_l.element_size()
                ),
            },
            "kivi_cache_audit": kivi_info,
        }

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: Any = None,
    ) -> AttentionOutput:
        return self.forward(inputs)

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        from hhsa.kernels.triton_kivi_static_graph_opt import dispatch_kivi_k8v4_attention

        q, k, v = inputs.query, inputs.key, inputs.value
        tq = int(q.shape[2])
        scaling = float(inputs.scaling)
        if tq > 1:
            k_act = k[:, :, :tq, :]
            v_act = v[:, :, :tq, :]
            n_rep = int(q.shape[1]) // int(k_act.shape[1])
            if n_rep > 1:
                k_act = k_act.repeat_interleave(n_rep, dim=1)
                v_act = v_act.repeat_interleave(n_rep, dim=1)
            out = F.scaled_dot_product_attention(
                q, k_act, v_act, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scaling
            )
            return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})

        kivi_cache = inputs.kivi_cache
        if kivi_cache is None or not getattr(kivi_cache, "is_static_kivi", False):
            raise RuntimeError("StaticDenseKiviGraphBackend requires HybridKiviStaticCache (refusing silent BF16 fallback)")
        self._audit_counts["kivi_decode_calls"] += 1
        if not (TRITON_AVAILABLE and q.is_cuda):
            self._audit_counts["silent_fallbacks"] += 1
        layer = kivi_cache.get_kivi_layer(int(inputs.layer_idx))
        out = dispatch_kivi_k8v4_attention(
            self.kivi_kernel_variant,
            q,
            layer,
            self._dense_slots,
            scaling=scaling,
            num_splits=self.num_splits,
            splitk_workspace=self._kivi_ws,
        )
        return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})
