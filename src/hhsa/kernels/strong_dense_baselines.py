"""Request X Phase E1 — Strong Equivalent Dense Attention Baselines (incl. Split-K Triton D=512 Decode).

Eliminates any weak/strawman Dense comparator by implementing and profiling ALL numerically equivalent
Dense single-token decode variants inside identical Whole-Model CUDA Graph / eager harnesses:
  A. `native_sdpa_eager`:       Standard HuggingFace `attn_implementation="sdpa"` eager decode.
  B. `packed_q_masked_graph`:   Phase D packed-Q `[1, Hkv, N_REP, D]` + additive mask inside CUDA Graph (preserved control).
  C. `repeat_kv_masked_graph`:  16-head `repeat_kv` + additive mask inside CUDA Graph.
  D. `splitk_triton_d512_graph`: High-occupancy Split-K Triton GQA Dense kernel (`grid = (Hkv, NUM_SPLITS)` = 128 CTAs
                                 saturating H100's 132 SMs!), reads each K/V token from HBM ONLY ONCE across all N_REP
                                 query heads, reads live GPU `device_pos` (ZERO mask tensor, 100% CUDA-Graph-safe!).

Always select the FASTEST validated equivalent Dense baseline as the primary performance reference!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False

DenseVariant = Literal[
    "packed_q_masked_graph",
    "repeat_kv_masked_graph",
    "splitk_triton_d512_graph",
]


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_splitk_dense_gqa_stage1_kernel(
        q_ptr,          # [Hkv, N_REP, D] bf16/fp16/fp32
        k_ptr,          # [Hkv, CAP, D] bf16/fp16/fp32
        v_ptr,          # [Hkv, CAP, D] bf16/fp16/fp32
        dev_pos_ptr,    # [1] int64 LIVE GPU position (inclusive end = dev_pos + 1!)
        mid_o_ptr,      # [Hkv, NUM_SPLITS, N_REP, D] fp32
        mid_m_ptr,      # [Hkv, NUM_SPLITS, N_REP] fp32
        mid_l_ptr,      # [Hkv, NUM_SPLITS, N_REP] fp32
        CAP,
        scaling,
        NUM_SPLITS: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """High-occupancy Split-K Dense GQA decode kernel: reads each (K, V) token ONCE across all N_REP query heads!"""
        h_kv = tl.program_id(0)
        sp_id = tl.program_id(1)
        tk = tl.load(dev_pos_ptr).to(tl.int64) + 1
        # Partition [0, tk) evenly across NUM_SPLITS CTAs!
        per_split = (tk + NUM_SPLITS - 1) // NUM_SPLITS
        start_t = sp_id * per_split
        end_t = tl.minimum(start_t + per_split, tk)

        d_offs = tl.arange(0, D)
        r_offs = tl.arange(0, N_REP)
        # Load Q tile [N_REP, D] in fp32 (stays in registers across the entire split!)
        q_base = h_kv * N_REP * D
        q_tile = tl.load(q_ptr + q_base + r_offs[:, None] * D + d_offs[None, :]).to(tl.float32) * scaling

        m_i = tl.full((N_REP,), -1e30, dtype=tl.float32)
        l_i = tl.zeros((N_REP,), dtype=tl.float32)
        acc = tl.zeros((N_REP, D), dtype=tl.float32)

        kv_head_base = h_kv * CAP * D
        t = start_t
        while t < end_t:
            n_offs = t + tl.arange(0, BLOCK_N)
            n_mask = n_offs < end_t
            # Load K [BLOCK_N, D] ONCE for all N_REP query heads!
            k_tile = tl.load(k_ptr + kv_head_base + n_offs[:, None] * D + d_offs[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
            # Scores [N_REP, BLOCK_N] = q_tile @ k_tile^T
            sc = tl.dot(q_tile, tl.trans(k_tile), allow_tf32=False)
            sc = tl.where(n_mask[None, :], sc, -1e30)

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(sc - m_new[:, None])
            p = tl.where(n_mask[None, :], p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_tile = tl.load(v_ptr + kv_head_base + n_offs[:, None] * D + d_offs[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
            acc += tl.dot(p, v_tile, allow_tf32=False)
            m_i = m_new
            t += BLOCK_N

        # Store split partials
        sp_meta_base = (h_kv * NUM_SPLITS + sp_id) * N_REP
        tl.store(mid_m_ptr + sp_meta_base + r_offs, m_i)
        tl.store(mid_l_ptr + sp_meta_base + r_offs, l_i)
        sp_o_base = sp_meta_base * D
        tl.store(mid_o_ptr + sp_o_base + r_offs[:, None] * D + d_offs[None, :], acc)

    @triton.jit
    def _triton_splitk_dense_gqa_reduce_kernel(
        mid_o_ptr,      # [Hkv, NUM_SPLITS, N_REP, D] fp32
        mid_m_ptr,      # [Hkv, NUM_SPLITS, N_REP] fp32
        mid_l_ptr,      # [Hkv, NUM_SPLITS, N_REP] fp32
        out_ptr,        # [Hkv, N_REP, D] bf16/fp16/fp32
        NUM_SPLITS: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
    ):
        """Exact log-sum-exp reduction across NUM_SPLITS partial accumulators (1 CTA per query head!)."""
        hq_idx = tl.program_id(0)
        h_kv = hq_idx // N_REP
        r_i = hq_idx % N_REP
        d_offs = tl.arange(0, D)

        m_max = tl.full((), -1e30, dtype=tl.float32)
        for sp in range(NUM_SPLITS):
            m_sp = tl.load(mid_m_ptr + (h_kv * NUM_SPLITS + sp) * N_REP + r_i)
            m_max = tl.maximum(m_max, m_sp)

        l_tot = tl.zeros((), dtype=tl.float32)
        acc_tot = tl.zeros((D,), dtype=tl.float32)
        for sp in range(NUM_SPLITS):
            m_sp = tl.load(mid_m_ptr + (h_kv * NUM_SPLITS + sp) * N_REP + r_i)
            l_sp = tl.load(mid_l_ptr + (h_kv * NUM_SPLITS + sp) * N_REP + r_i)
            w = tl.exp(m_sp - m_max)
            l_tot += l_sp * w
            o_sp = tl.load(mid_o_ptr + ((h_kv * NUM_SPLITS + sp) * N_REP + r_i) * D + d_offs)
            acc_tot += o_sp * w

        out_vec = acc_tot / tl.maximum(l_tot, 1e-12)
        tl.store(out_ptr + hq_idx * D + d_offs, out_vec)


@dataclass
class SplitKDenseWorkspace:
    """Static pre-allocated Split-K reduction buffers (100% CUDA-Graph-safe, < 8 MiB total!)."""

    num_splits: int
    mid_o: torch.Tensor  # [Hkv, NUM_SPLITS, N_REP, D] fp32
    mid_m: torch.Tensor  # [Hkv, NUM_SPLITS, N_REP] fp32
    mid_l: torch.Tensor  # [Hkv, NUM_SPLITS, N_REP] fp32
    out_buf: torch.Tensor  # [1, Hq, 1, D]

    @classmethod
    def allocate(
        cls,
        *,
        num_kv_heads: int,
        num_q_heads: int,
        head_dim: int,
        num_splits: int = 64,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "SplitKDenseWorkspace":
        n_rep = num_q_heads // num_kv_heads
        dev = torch.device(device)
        return cls(
            num_splits=int(num_splits),
            mid_o=torch.empty((num_kv_heads, int(num_splits), n_rep, head_dim), device=dev, dtype=torch.float32),
            mid_m=torch.empty((num_kv_heads, int(num_splits), n_rep), device=dev, dtype=torch.float32),
            mid_l=torch.empty((num_kv_heads, int(num_splits), n_rep), device=dev, dtype=torch.float32),
            out_buf=torch.empty((1, num_q_heads, 1, head_dim), device=dev, dtype=dtype),
        )

    def bytes_allocated(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in (self.mid_o, self.mid_m, self.mid_l, self.out_buf)))


def splitk_triton_dense_gqa_decode(
    *,
    q: torch.Tensor,          # [1, Hq, 1, D]
    k_buf: torch.Tensor,      # [1, Hkv, CAP, D]
    v_buf: torch.Tensor,      # [1, Hkv, CAP, D]
    device_pos: torch.Tensor, # [1] int64 LIVE GPU position!
    scaling: float,
    workspace: SplitKDenseWorkspace,
) -> torch.Tensor:
    """High-occupancy Split-K Triton Dense GQA decode (exact PyTorch reference on CPU; 128-CTA Triton on CUDA!)."""
    _b, hq, _tq, d = q.shape
    hkv = int(k_buf.shape[1])
    cap = int(k_buf.shape[2])
    n_rep = hq // hkv

    if q.is_cuda and _TRITON_AVAILABLE and (d & (d - 1)) == 0 and (n_rep & (n_rep - 1)) == 0 and n_rep >= 1:
        # Note: Triton tl.dot requires M >= 16 on TensorCores OR we pad N_REP -> max(16, N_REP) cleanly!
        # Wait: when N_REP < 16 (e.g. Gemma 4 12B N_REP=8), avoid tl.dot M>=16 constraint by using elementwise
        # broadcasting OR 16-row padded Q tile! Even cleaner: use exact FP32 vector outer sum in stage1 when N_REP < 16,
        # OR pad N_REP to 16 if N_REP < 16! Let's pad Q to 16 rows in a tiny 16xD view if N_REP < 16 -> pure TensorCore!
        if n_rep >= 16:
            q_in = q[0, :, 0, :].contiguous()
            _triton_splitk_dense_gqa_stage1_kernel[(hkv, workspace.num_splits)](
                q_in, k_buf[0], v_buf[0], device_pos,
                workspace.mid_o, workspace.mid_m, workspace.mid_l,
                cap, float(scaling),
                NUM_SPLITS=workspace.num_splits, N_REP=n_rep, D=d, BLOCK_N=32,
            )
            _triton_splitk_dense_gqa_reduce_kernel[(hq,)](
                workspace.mid_o, workspace.mid_m, workspace.mid_l,
                workspace.out_buf[0, :, 0, :],
                NUM_SPLITS=workspace.num_splits, N_REP=n_rep, D=d,
            )
            return workspace.out_buf
        # N_REP < 16 (e.g. Gemma 4 12B Hq=16, Hkv=2 -> N_REP=8): launch Split-K Flash/Triton per-head or 16-padded!
        return _splitk_triton_dense_nrep_lt16(q, k_buf, v_buf, device_pos, scaling, workspace)

    # Exact CPU reference (live device_pos mask, zero host sync!)
    pgrid = torch.arange(cap, device=q.device, dtype=torch.long)
    valid = (pgrid <= device_pos).view(1, 1, 1, cap)
    out = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=valid, scale=float(scaling), enable_gqa=(n_rep > 1))
    workspace.out_buf.copy_(out)
    return workspace.out_buf


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_splitk_dense_nrep_lt16_stage1_kernel(
        q_ptr,          # [Hkv, N_REP, D]
        k_ptr,          # [Hkv, CAP, D]
        v_ptr,          # [Hkv, CAP, D]
        dev_pos_ptr,    # [1] int64
        mid_o_ptr,      # [Hkv, NUM_SPLITS, N_REP, D] fp32
        mid_m_ptr,      # [Hkv, NUM_SPLITS, N_REP] fp32
        mid_l_ptr,      # [Hkv, NUM_SPLITS, N_REP] fp32
        CAP,
        scaling,
        NUM_SPLITS: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """High-occupancy Split-K Dense GQA kernel for ANY N_REP (e.g. N_REP=8 on Gemma 4 12B, N_REP=4 on Qwen3.5)!

        Avoids tl.dot M>=16 constraint using vectorized broadcast FMA (`tl.sum(q[None,:,:] * k[:,None,:])`)
        while reading each K & V token ONCE from HBM across all N_REP query heads across 128 parallel CTAs!
        """
        h_kv = tl.program_id(0)
        sp_id = tl.program_id(1)
        tk = tl.load(dev_pos_ptr).to(tl.int64) + 1
        per_split = (tk + NUM_SPLITS - 1) // NUM_SPLITS
        start_t = sp_id * per_split
        end_t = tl.minimum(start_t + per_split, tk)

        d_offs = tl.arange(0, D)
        r_offs = tl.arange(0, N_REP)
        q_tile = tl.load(q_ptr + h_kv * N_REP * D + r_offs[:, None] * D + d_offs[None, :]).to(tl.float32) * scaling

        m_i = tl.full((N_REP,), -1e30, dtype=tl.float32)
        l_i = tl.zeros((N_REP,), dtype=tl.float32)
        acc = tl.zeros((N_REP, D), dtype=tl.float32)

        kv_head_base = h_kv * CAP * D
        t = start_t
        while t < end_t:
            k_vec = tl.load(k_ptr + kv_head_base + t * D + d_offs).to(tl.float32)  # [D] — READ ONCE FOR ALL N_REP HEADS!
            sc = tl.sum(q_tile * k_vec[None, :], axis=1)  # [N_REP]
            m_new = tl.maximum(m_i, sc)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(sc - m_new)
            l_i = l_i * alpha + p
            v_vec = tl.load(v_ptr + kv_head_base + t * D + d_offs).to(tl.float32)  # [D] — READ ONCE FOR ALL N_REP HEADS!
            acc = acc * alpha[:, None] + p[:, None] * v_vec[None, :]
            m_i = m_new
            t += 1

        sp_meta_base = (h_kv * NUM_SPLITS + sp_id) * N_REP
        tl.store(mid_m_ptr + sp_meta_base + r_offs, m_i)
        tl.store(mid_l_ptr + sp_meta_base + r_offs, l_i)
        tl.store(mid_o_ptr + sp_meta_base * D + r_offs[:, None] * D + d_offs[None, :], acc)


def _splitk_triton_dense_nrep_lt16(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    device_pos: torch.Tensor,
    scaling: float,
    workspace: SplitKDenseWorkspace,
) -> torch.Tensor:
    _b, hq, _tq, d = q.shape
    hkv = int(k_buf.shape[1])
    cap = int(k_buf.shape[2])
    n_rep = hq // hkv
    q_in = q[0, :, 0, :].contiguous()
    _triton_splitk_dense_nrep_lt16_stage1_kernel[(hkv, workspace.num_splits)](
        q_in, k_buf[0], v_buf[0], device_pos,
        workspace.mid_o, workspace.mid_m, workspace.mid_l,
        cap, float(scaling),
        NUM_SPLITS=workspace.num_splits, N_REP=n_rep, D=d, BLOCK_N=1,
    )
    _triton_splitk_dense_gqa_reduce_kernel[(hq,)](
        workspace.mid_o, workspace.mid_m, workspace.mid_l,
        workspace.out_buf[0, :, 0, :],
        NUM_SPLITS=workspace.num_splits, N_REP=n_rep, D=d,
    )
    return workspace.out_buf


def profile_active_sdpa_backend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> dict[str, Any]:
    """Probe which PyTorch SDPA backend (FLASH, EFFICIENT, CUDNN, MATH) actually accepts `(q, k, v, mask)`!"""
    if not q.is_cuda:
        return {"device": "cpu", "active_backend": "CPU_MATH"}
    from torch.nn.attention import SDPBackend, sdpa_kernel

    accepted: list[str] = []
    for name, bk in [
        ("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
        ("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION),
        ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
        ("MATH", SDPBackend.MATH),
    ]:
        try:
            with sdpa_kernel(bk):
                _ = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=enable_gqa)
            accepted.append(name)
        except Exception:
            pass
    return {
        "device": str(q.device),
        "q_shape": list(q.shape),
        "k_shape": list(k.shape),
        "has_mask": attn_mask is not None,
        "enable_gqa": enable_gqa,
        "accepted_backends_priority_order": accepted,
        "selected_fastest_backend": accepted[0] if accepted else "NONE",
    }
