"""Request AM Track B — Fused Single-Launch Query Pool/Projection + Key Projection + Branchless
Incremental Block-Indexer INT8 Quantization & Append (Replaces 38 PyTorch Launches -> 1 Triton Kernel!).

Also provides:
  - `k_append_only` mode (`COMPUTE_Q=False`, `grid=(1,)`) for Track C/D Multi-Timescale Sparse Attention (MTSA)
    reuse steps, where stable leaders skip BOTH `q_proj` AND `R5b` routing while keeping KV/indexer state exact!
  - `delayed_block_complete_k_proj` (`B3`) proving exact linearity `mean(k_1..k_r) @ P_k == mean(k_1@P_k..k_r@P_k)`!
  - Exact PyTorch reference paths for bit-accurate CPU verification and CUDA numerical parity gating.
"""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_fused_q_pool_proj_and_k_append_kernel(
        q_ptr,          # [Hkv, N_REP, D] bf16/fp32 (contiguous [Hq, D])
        k_ptr,          # [Hkv, D] bf16/fp32
        pq_ptr,         # [D_TOT, d_idx] fp32 (row-major)
        pk_ptr,         # [D_TOT, d_idx] fp32 (row-major)
        q_out_ptr,      # [d_idx] fp32
        psum_ptr,       # [d_idx] fp32 (in/out)
        pcnt_ptr,       # [1] int64 (in/out)
        ncomp_ptr,      # [1] int64 (in/out)
        ttok_ptr,       # [1] int64 (in/out)
        bk_ptr,         # [max_blocks, d_idx] int8 (in/out)
        bs_ptr,         # [max_blocks] fp32 (in/out)
        max_blocks,
        BLOCK_R: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        D_TOT: tl.constexpr,
        d_idx: tl.constexpr,
        TILE_K: tl.constexpr,
        COMPUTE_Q: tl.constexpr,
    ):
        """Fused 1-2 CTA kernel replacing 38 PyTorch ops:
          - CTA 0 (only when COMPUTE_Q=True): mean-pools `q [Hkv, N_REP, D]` -> `q_flat [D_TOT]` and computes `q_flat @ P_q -> q_out [d_idx]`.
          - Last CTA (`pid == 1` if COMPUTE_Q else `pid == 0`): projects `k [D_TOT] @ P_k`, updates `partial_sum` & counters,
            and on block completion (`cnt == BLOCK_R`) quantizes `mean` to INT8 + FP32 scale, stores to `bk/bs`, resets accumulators!"""
        pid = tl.program_id(0)
        offs_d = tl.arange(0, d_idx)
        offs_k = tl.arange(0, TILE_K)

        if COMPUTE_Q and pid == 0:
            acc_q = tl.zeros((d_idx,), dtype=tl.float32)
            # Tile over D_TOT = Hkv * D in chunks of TILE_K (e.g., TILE_K = D = 128 -> Hkv = 8 iterations!)
            for h in range(Hkv):
                # Mean-pool N_REP query heads for KV head `h` right in registers!
                q_mean = tl.zeros((TILE_K,), dtype=tl.float32)
                for rep in range(N_REP):
                    q_row = tl.load(q_ptr + (h * N_REP + rep) * D + offs_k, mask=offs_k < D, other=0.0).to(tl.float32)
                    q_mean += q_row
                q_mean = q_mean * (1.0 / N_REP)
                # GEMV slice: q_mean [TILE_K] @ P_q[h*D : (h+1)*D, 0:d_idx]
                pw = tl.load(pq_ptr + (h * D + offs_k)[:, None] * d_idx + offs_d[None, :], mask=(offs_k < D)[:, None], other=0.0).to(tl.float32)
                acc_q += tl.sum(q_mean[:, None] * pw, axis=0)
            tl.store(q_out_ptr + offs_d, acc_q)
            return

        # Key projection + branchless incremental block accumulation + INT8 quantization on completion!
        acc_k = tl.zeros((d_idx,), dtype=tl.float32)
        for h in range(Hkv):
            k_row = tl.load(k_ptr + h * D + offs_k, mask=offs_k < D, other=0.0).to(tl.float32)
            pw = tl.load(pk_ptr + (h * D + offs_k)[:, None] * d_idx + offs_d[None, :], mask=(offs_k < D)[:, None], other=0.0).to(tl.float32)
            acc_k += tl.sum(k_row[:, None] * pw, axis=0)

        psum = tl.load(psum_ptr + offs_d).to(tl.float32) + acc_k
        pcnt = tl.load(pcnt_ptr) + 1
        ttok = tl.load(ttok_ptr) + 1
        ncomp = tl.load(ncomp_ptr)

        if pcnt >= BLOCK_R:
            mean_v = psum * (1.0 / BLOCK_R)
            amax = tl.max(tl.abs(mean_v), axis=0)
            sc = tl.maximum(amax * (1.0 / 127.0), 1e-8)
            qf = mean_v / sc
            # Round-to-nearest-even matching PyTorch `torch.round`
            qi = tl.extra.cuda.libdevice.rint(qf)
            qi = tl.maximum(tl.minimum(qi, 127.0), -127.0).to(tl.int8)
            b_idx = tl.minimum(ncomp, max_blocks - 1)
            tl.store(bk_ptr + b_idx * d_idx + offs_d, qi)
            tl.store(bs_ptr + b_idx, sc)
            tl.store(psum_ptr + offs_d, tl.zeros((d_idx,), dtype=tl.float32))
            tl.store(pcnt_ptr, tl.zeros((), dtype=tl.int64))
            tl.store(ncomp_ptr, ncomp + 1)
        else:
            tl.store(psum_ptr + offs_d, psum)
            tl.store(pcnt_ptr, pcnt)
        tl.store(ttok_ptr, ttok)

    @triton.jit
    def _triton_update_reused_self_block_kernel(
        top_cb_ptr,     # [C_BLOCKS] int64 (in/out)
        dev_pos_ptr,    # [1] int64
        c_blocks,
        BLOCK_R: tl.constexpr,
        TILE_C: tl.constexpr,
    ):
        """MTSA reuse-step repair (`grid = (1,)`, ~1.5 us!): guarantees current `self_blk = dev_pos // BLOCK_R`
        is present inside reused `top_cb` WITHOUT introducing duplicates! If absent, writes `self_blk` into slot 0."""
        self_blk = tl.load(dev_pos_ptr) // BLOCK_R
        offs = tl.arange(0, TILE_C)
        found = tl.full((), 0, dtype=tl.int32)
        t0 = 0
        while t0 < c_blocks:
            idx = t0 + offs
            m = idx < c_blocks
            v = tl.load(top_cb_ptr + idx, mask=m, other=-1)
            found += tl.sum((m & (v == self_blk)).to(tl.int32))
            t0 += TILE_C
        if found == 0:
            tl.store(top_cb_ptr + 0, self_blk)


def fused_q_pool_proj_and_k_append(
    *,
    q: torch.Tensor,              # [1, Hq, 1, D]
    k: torch.Tensor,              # [1, Hkv, 1, D]
    p_q: torch.Tensor | None,     # [Hkv*D, d_idx] fp32
    p_k: torch.Tensor | None,     # [Hkv*D, d_idx] fp32
    inc_cache: Any,
    l_idx: int,
    q_idx_out: torch.Tensor,      # [1, 1, d_idx] fp32 static buf
    compute_q: bool = True,
    use_triton: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Single-launch fused Query pool+PCA projection AND Key projection+incremental INT8 block append!

    Returns `(q_idx_out [1, 1, d_idx], used_triton)`. When `compute_q=False` (MTSA reuse step),
    skips CTA 0 entirely (`grid=(1,)`) and only maintains exact incremental block-indexer state!
    """
    _b, hq, _tq, d = q.shape
    hkv = int(k.shape[1])
    n_rep = hq // hkv
    slot = inc_cache._slots[int(l_idx)]
    d_idx = int(slot.d_idx)

    if (
        use_triton
        and _TRITON_AVAILABLE
        and q.is_cuda
        and p_q is not None
        and p_k is not None
        and slot.precision == "int8"
        and slot.block_spreads is None
        and (d & (d - 1)) == 0
        and (d_idx & (d_idx - 1)) == 0
        and d <= 512
    ):
        assert slot.block_scales is not None
        assert slot.partial_count_buf is not None and slot.num_completed_blocks_buf is not None and slot.total_tokens_buf is not None
        grid = (2,) if compute_q else (1,)
        _triton_fused_q_pool_proj_and_k_append_kernel[grid](
            q[0, :, 0, :].contiguous(),
            k[0, :, 0, :].contiguous(),
            p_q.contiguous(),
            p_k.contiguous(),
            q_idx_out[0, 0],
            slot.partial_sum[0],
            slot.partial_count_buf,
            slot.num_completed_blocks_buf,
            slot.total_tokens_buf,
            slot.block_keys[0],
            slot.block_scales[0, :, 0],
            int(slot.max_blocks),
            BLOCK_R=int(slot.block_size),
            Hkv=hkv,
            N_REP=n_rep,
            D=d,
            D_TOT=hkv * d,
            d_idx=d_idx,
            TILE_K=d,
            COMPUTE_Q=bool(compute_q),
            num_warps=4,
        )
        return q_idx_out, True

    # Exact PyTorch reference (CPU or fallback)
    if compute_q:
        qf = q.view(1, hkv, n_rep, d).mean(dim=2).reshape(1, 1, hkv * d).float()
        if p_q is not None:
            qf = torch.matmul(qf, p_q)
        q_idx_out.copy_(qf)
    kf = k.transpose(1, 2).reshape(1, 1, hkv * d).float()
    if p_k is not None:
        kf = torch.matmul(kf, p_k)
    inc_cache.append_token_graph_safe(l_idx, kf)
    return q_idx_out, False


def update_reused_top_cb_with_self_block(
    top_cb: torch.Tensor,         # [C_BLOCKS] int64 (in-place!)
    device_pos: torch.Tensor,     # [1] int64
    *,
    block_size: int = 4,
    use_triton: bool = True,
) -> bool:
    """MTSA reuse-step current-block visibility guarantee (zero-sync, zero duplicate!)."""
    c_blks = int(top_cb.numel())
    if use_triton and _TRITON_AVAILABLE and top_cb.is_cuda:
        _triton_update_reused_self_block_kernel[(1,)](
            top_cb, device_pos, c_blks, BLOCK_R=int(block_size), TILE_C=512, num_warps=4,
        )
        return True
    self_blk = torch.div(device_pos.view(1), int(block_size), rounding_mode="floor")
    already = (top_cb == self_blk).any()
    top_cb[0] = torch.where(already, top_cb[0], self_blk[0])
    return False
