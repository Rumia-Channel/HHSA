"""CUDA inference kernel over prevalidated, unique physical key slots.

The producer enforces causality and document isolation. This kernel does not
interpret logical positions or build a dense mask. Online softmax keeps the
weighted sum in FP32 instead of rounding individual probabilities to BF16.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - triton is optional on non-CUDA platforms
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _update_head(q, kg, vg, valid, scale, maximum, total, acc, score_ty: tl.constexpr):
        dot = tl.sum(kg * q[None, :], axis=1)
        scores = (dot.to(score_ty).to(tl.float32) * scale).to(score_ty).to(tl.float32)
        neg_inf = float("-inf")
        scores = tl.where(valid, scores, neg_inf)
        m_new = tl.maximum(maximum, tl.max(scores, axis=0))
        # An empty tile must not evaluate exp(-inf - -inf).
        m_safe = tl.where(m_new == neg_inf, 0.0, m_new)
        alpha = tl.where(m_new == neg_inf, 1.0, tl.exp(maximum - m_safe))
        p = tl.exp(scores - m_safe)
        return m_new, total * alpha + tl.sum(p, axis=0), acc * alpha + tl.sum(p[:, None] * vg, axis=0)

    @triton.jit
    def _sparse_attn_fwd_kernel(
        Q, K, V, SEL, OUT,
        sqb, sqh, sqm, sqd,
        skb, skh, skn, skd,
        svb, svh, svn, svd,
        ssb, ssm, ssk,
        sob, soh, som, sod,
        groups, n_rep, Tq, Tk, Ksel, scale,
        GROUP: tl.constexpr,
        SPLIT_K: tl.constexpr,
        D: tl.constexpr,
        Dv: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = pid % Tq
        bh = pid // Tq
        h0 = (bh % groups) * GROUP
        b = bh // groups
        hkv = h0 // n_rep

        d_offs = tl.arange(0, BLOCK_D)
        v_offs = tl.arange(0, BLOCK_DV)
        queries, maxima, totals, accumulators = (), (), (), ()
        for g in tl.static_range(GROUP):
            q_ptr = Q + b * sqb + (h0 + g) * sqh + row * sqm + d_offs * sqd
            queries += (tl.load(q_ptr, mask=d_offs < D, other=0).to(tl.float32),)
            maxima += (tl.full((), float("-inf"), tl.float32),)
            totals += (tl.full((), 0.0, tl.float32),)
            accumulators += (tl.zeros([BLOCK_DV], dtype=tl.float32),)

        start = tl.program_id(1) * BLOCK_K if SPLIT_K else 0
        end = start + BLOCK_K if SPLIT_K else Ksel
        for k0 in range(start, end, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            sel_ptr = SEL + b * ssb + row * ssm + k_offs * ssk
            idx = tl.load(sel_ptr, mask=k_offs < Ksel, other=-1)
            valid = (idx >= 0) & (idx < Tk)
            idx = tl.where(valid, idx, 0)

            kptr = K + b * skb + hkv * skh + idx[:, None] * skn + d_offs[None, :] * skd
            kg = tl.load(kptr, mask=valid[:, None] & (d_offs[None, :] < D), other=0).to(tl.float32)
            vptr = V + b * svb + hkv * svh + idx[:, None] * svn + v_offs[None, :] * svd
            vg = tl.load(vptr, mask=valid[:, None] & (v_offs[None, :] < Dv), other=0).to(tl.float32)

            # Keep each head's reductions two-dimensional; only the tile loads are shared.
            next_maxima, next_totals, next_accumulators = (), (), ()
            for g in tl.static_range(GROUP):
                m, l, a = _update_head(
                    queries[g], kg, vg, valid, scale, maxima[g], totals[g], accumulators[g], Q.dtype.element_ty
                )
                next_maxima += (m,)
                next_totals += (l,)
                next_accumulators += (a,)
            maxima, totals, accumulators = next_maxima, next_totals, next_accumulators

        if SPLIT_K:
            for g in tl.static_range(GROUP):
                ptr = OUT + b * sob + (h0 + g) * soh + tl.program_id(1) * som
                tl.store(ptr + v_offs * sod, accumulators[g], mask=v_offs < Dv)
                tl.store(ptr + Dv * sod, maxima[g])
                tl.store(ptr + (Dv + 1) * sod, totals[g])
        else:
            for g in tl.static_range(GROUP):
                out = accumulators[g] / tl.where(totals[g] > 0.0, totals[g], 1.0)
                o_ptr = OUT + b * sob + (h0 + g) * soh + row * som + v_offs * sod
                tl.store(o_ptr, out, mask=v_offs < Dv)

    @triton.jit
    def _merge_decode_splits(PARTIAL, OUT, count, Dv: tl.constexpr, S: tl.constexpr, V: tl.constexpr):
        row = tl.program_id(0)
        split = tl.arange(0, S)
        d = tl.arange(0, V)
        ptr = PARTIAL + (row * count + split) * (Dv + 2)
        maxima = tl.load(ptr + Dv, mask=split < count, other=float("-inf"))
        totals = tl.load(ptr + Dv + 1, mask=split < count, other=0)
        maximum = tl.max(maxima, axis=0)
        factors = tl.exp(maxima - tl.where(maximum == float("-inf"), 0.0, maximum))
        total = tl.sum(factors * totals, axis=0)
        acc = tl.load(ptr[:, None] + d[None, :], mask=(split[:, None] < count) & (d[None, :] < Dv), other=0)
        out = tl.sum(factors[:, None] * acc, axis=0) / tl.where(total > 0.0, total, 1.0)
        tl.store(OUT + row * Dv + d, out, mask=d < Dv)


def triton_available() -> bool:
    return TRITON_AVAILABLE and torch.cuda.is_available()


# Valid explicit `block_k` range (Wave 1 Step 1e): 16 keeps the tile wide enough for a
# useful reduction. The 256 ceiling bounds the key tile only; head dimensions are a
# separate limit (see `_MAX_HEAD_DIM`), so a 512-wide host does not need a 512-wide tile.
_MIN_BLOCK_K = 16
_MAX_BLOCK_K = 256
_MAX_HEAD_DIM = 512


def _validate_block_k(block_k: int) -> None:
    """Reject an explicit `block_k` that is not a power of two in [16, 256]."""
    if isinstance(block_k, bool) or not isinstance(block_k, int):
        raise ValueError(
            f"block_k must be an int power of two in [{_MIN_BLOCK_K}, {_MAX_BLOCK_K}], "
            f"got {type(block_k).__name__}"
        )
    if block_k < _MIN_BLOCK_K or block_k > _MAX_BLOCK_K or block_k & (block_k - 1):
        raise ValueError(
            f"block_k must be a power of two in [{_MIN_BLOCK_K}, {_MAX_BLOCK_K}], got {block_k}"
        )


def _resolve_block_k(block_k: int | None, ksel: int) -> int:
    """Resolve the key-tile width for `ksel` selections.

    ``None`` keeps the historical ``min(64, next_power_of_2(ksel))`` tile byte-for-byte.
    An explicit ``block_k`` is capped by ``next_power_of_2(ksel)``, so short selections
    (including ``ksel < 16``) still launch a legal power-of-two tile instead of crashing.
    """
    tile = triton.next_power_of_2(int(ksel))
    if block_k is None:
        return min(64, tile)
    return min(int(block_k), tile)


def triton_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sel_idx: torch.Tensor,
    scaling: float,
    *,
    grouped: bool = False,
    split_k: bool = False,
    block_k: int | None = None,
) -> torch.Tensor:
    """Compute attention for Q [B,Hq,Tq,D], K [B,Hkv,Tk,D], V [B,Hkv,Tk,Dv].

    ``sel_idx`` is [B,Tq,K] with unique, causal, document-valid physical slots;
    out-of-range slots (including -1) are ignored. Returns [B,Hq,Tq,Dv].

    ``grouped`` shares K/V tile loads across query heads mapped to the same KV head.
    ``split_k`` parallelizes one-token Decode across key tiles, independently of grouping.

    ``block_k`` optionally overrides the key-tile width for tuning (``split_k`` grid and
    in-kernel tile). It must be a power of two in [16, 256]; the effective tile is
    ``min(block_k, next_power_of_2(K))`` so selections with fewer than 16 slots stay legal.
    ``None`` (default) keeps the original ``min(64, next_power_of_2(K))`` behavior exactly.

    Head dims are limited separately from the key tile: ``D`` and ``Dv`` must each be in
    ``[1, 512]`` (Gemma 4 full-attention layers use ``global_head_dim=512``).
    """
    if block_k is not None:
        # Validated before the device checks so a malformed config fails identically on
        # CPU-only hosts and on CUDA hosts.
        _validate_block_k(block_k)
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available in this environment")
    if not q.is_cuda or any(t.device != q.device for t in (k, v, sel_idx)):
        raise ValueError("q/k/v and selections must share a CUDA device")
    if q.dtype not in (torch.float32, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q/k/v must share an FP32 or BF16 dtype")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q/k/v must be 4D [B, H, T, D]")
    b, hq, tq, d = q.shape
    bk, hkv, tk, dk = k.shape
    dv = v.shape[-1]
    if bk != b or v.shape[0] != b or v.shape[1] != hkv or v.shape[2] != tk:
        raise ValueError("k/v shape mismatch with q")
    if dk != d or not (0 < d <= _MAX_HEAD_DIM and 0 < dv <= _MAX_HEAD_DIM):
        raise ValueError(
            f"q/k head dims must match; q/v head dims must be in [1, {_MAX_HEAD_DIM}]"
        )
    if not hkv or not hq or hq % hkv:
        raise ValueError("Hq and Hkv must be positive, and Hq divisible by Hkv")
    if sel_idx.ndim != 3 or sel_idx.shape[:2] != (b, tq) or sel_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("selections must be an int32/int64 [B, Tq, K] tensor")
    if split_k and tq != 1:
        raise ValueError("split_k requires one query token (tq == 1)")

    ksel = sel_idx.shape[2]
    shape = (b, hq, tq, dv)
    if not (b and tq and tk and ksel):
        return q.new_zeros(shape)

    n_rep = hq // hkv
    group = n_rep if grouped else 1
    groups = hq // group
    out = q.new_empty(shape)
    tile_k = _resolve_block_k(block_k, ksel)
    count = triton.cdiv(ksel, tile_k) if split_k else 1
    target = q.new_empty((b, hq, count, dv + 2), dtype=torch.float32) if count > 1 else out
    grid = (b * groups * tq, count) if count > 1 else (b * groups * tq,)
    with torch.cuda.device(q.device):
        _sparse_attn_fwd_kernel[grid](
            q, k, v, sel_idx, target,
            *q.stride(), *k.stride(), *v.stride(), *sel_idx.stride(), *target.stride(),
            groups, n_rep, tq, tk, ksel, scaling,
            GROUP=group, SPLIT_K=count > 1,
            D=d, Dv=dv, BLOCK_D=triton.next_power_of_2(d), BLOCK_DV=triton.next_power_of_2(dv),
            BLOCK_K=tile_k,
        )
        if count > 1:
            _merge_decode_splits[(b * hq,)](
                target, out, count, Dv=dv, S=triton.next_power_of_2(count), V=triton.next_power_of_2(dv)
            )
    return out
