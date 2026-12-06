"""Fused single-token Decode Indexer scoring kernel (Wave 1 Step 1e, candidate A1).

`TokenIndexer.score_from_qk` / `TokenIndexer.score_candidates` are the exact PyTorch
references used for training. For one-token Decode they dispatch a chain of cast/matmul/
reduction kernels and, in the GQA path, materialize an FP32 copy of the entire cached
Indexer key buffer before the dot products. This module adds a single fused Triton kernel
for that single-row inference case::

    out[0, 0, j] = sum_{h=0..Hq-1} (w_idx[h] if w_idx is not None else 1.0)
                   * max(0.0, dot(q_fp32[h], k_fp32[slot(j)]) * scaling)

where ``slot(j) = j`` for ``cand_slots=None`` and ``slot(j) = max(0, cand_slots[0, 0, j])``
otherwise (negative slots clamp to 0, matching `TokenIndexer.score_candidates`).

Key properties:

* ``k_idx`` is read in its native dtype (BF16 or FP32) inside the kernel and upcast to FP32
  in registers: no full-buffer FP32 cast is allocated in Python. BF16 Indexer KV caches
  therefore keep their bandwidth and capacity savings while scoring stays FP32.
* ``q_idx``, ``k_idx``, ``w_idx`` and ``cand_slots`` are addressed through their real
  strides, so non-contiguous transposed / permuted cache layouts are supported directly.
* Non-power-of-two ``D`` and ``N_out`` are masked with ``BLOCK_D = next_power_of_2(D)`` and
  ``BLOCK_N = 64``; the head loop uses ``tl.static_range(HQ)`` and each head's reduction
  stays one-dimensional. The target Decode shape on ROCm/CDNA3 is ``Hq=4, D=128``.
* Empty outputs (``N_out == 0``) return an empty FP32 ``[1, 1, 0]`` tensor without launching.

Scope and invariants (Wave 1 = inference only, no training changes):

* The kernel is not autograd-aware. Decode callers must keep it off the training path
  and call it under ``torch.no_grad()`` / ``torch.inference_mode()``.
* Stateless: this module defines no ``nn.Module``, parameter, buffer or module attribute, so
  every existing ``indexer.pt`` checkpoint keeps loading with ``strict=True`` unchanged.
* Argument validation is importable and runnable on CPU; numerical parity tests require
  CUDA (ROCm exposes itself through the ``torch.cuda`` API) and skip cleanly elsewhere.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - triton is optional on non-GPU platforms
    TRITON_AVAILABLE = False


# One output tile per program: 64 candidate scores, matching the A1/A2 Decode tile choice.
BLOCK_N: int = 64
_MAX_HEADS: int = 16
_MAX_HEAD_DIM: int = 256
_SCORE_DTYPES = (torch.float32, torch.bfloat16)
_SLOT_DTYPES = (torch.int32, torch.int64)


if TRITON_AVAILABLE:

    @triton.jit
    def _indexer_score_decode_kernel(
        Q,  # [1, Hq, 1, D]
        K,  # [1, 1, N_blk, D]
        W,  # [1, Hq, 1] or unused
        CAND,  # [1, 1, N_out] or unused
        OUT,  # [1, 1, N_out] FP32
        sqh,
        sqd,
        skn,
        skd,
        swh,
        scm,
        som,
        n_out,
        n_blk,
        scale,
        HQ: tl.constexpr,
        D: tl.constexpr,
        HAS_W: tl.constexpr,
        HAS_CAND: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # A strided view can span more than 2**31 elements even with few selected rows.
        n_offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < n_out
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        if HAS_CAND:
            slot = tl.load(CAND + n_offs * scm, mask=n_mask, other=0)
            # `TokenIndexer.score_candidates` clamps negatives to slot 0 before the gather.
            slot = tl.maximum(slot, 0).to(tl.int64)
            # Mask out-of-range loads without synchronizing candidate indices to the host.
            k_valid = n_mask & (slot < n_blk)
        else:
            slot = n_offs
            k_valid = n_mask

        k_ptr = K + slot[:, None] * skn + d_offs[None, :] * skd
        k_tile = tl.load(k_ptr, mask=k_valid[:, None] & d_mask[None, :], other=0.0)
        # Single native-dtype load, one in-register upcast shared by every query head.
        k_fp32 = k_tile.to(tl.float32)

        scores = tl.zeros([BLOCK_N], dtype=tl.float32)
        for h in tl.static_range(HQ):
            q_ptr = Q + h * tl.cast(sqh, tl.int64) + d_offs * sqd
            q = tl.load(q_ptr, mask=d_mask, other=0.0).to(tl.float32)
            dot = tl.sum(k_fp32 * q[None, :], axis=1)
            relu_dot = tl.maximum(dot * scale, 0.0, propagate_nan=tl.PropagateNan.ALL)
            if HAS_W:
                w = tl.load(W + h * tl.cast(swh, tl.int64)).to(tl.float32)
                scores += w * relu_dot
            else:
                scores += relu_dot

        tl.store(OUT + n_offs * som, scores, mask=n_mask)


def triton_indexer_score_available() -> bool:
    """Whether the fused Decode Indexer scoring kernel can run in this environment."""
    return TRITON_AVAILABLE and torch.cuda.is_available()


def _validate_score_inputs(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor | None,
    cand_slots: torch.Tensor | None,
    scaling: float,
) -> int:
    """Validate the documented Decode scoring contract and return ``N_out``.

    Only structural checks run before the device checks, so every malformed argument is
    rejected with `ValueError`/`TypeError` even on a CPU-only machine (where valid CUDA
    inputs cannot be constructed); the Triton/CUDA availability gates come last.
    """
    for name, tensor in (("q_idx", q_idx), ("k_idx", k_idx)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not isinstance(scaling, (int, float)) or isinstance(scaling, bool):
        raise TypeError(f"scaling must be a real number, got {type(scaling).__name__}")
    if not math.isfinite(float(scaling)):
        raise ValueError(f"scaling must be finite, got {scaling!r}")

    if q_idx.ndim != 4:
        raise ValueError(f"q_idx must be 4D [1, Hq, 1, D], got shape {tuple(q_idx.shape)}")
    if int(q_idx.shape[0]) != 1 or int(q_idx.shape[2]) != 1:
        raise ValueError(
            "q_idx must hold exactly one Decode token [1, Hq, 1, D], "
            f"got shape {tuple(q_idx.shape)}"
        )
    hq = int(q_idx.shape[1])
    d = int(q_idx.shape[3])
    if not 1 <= hq <= _MAX_HEADS:
        raise ValueError(f"q_idx Hq must be in [1, {_MAX_HEADS}], got {hq}")
    if not 1 <= d <= _MAX_HEAD_DIM:
        raise ValueError(f"q_idx D must be in [1, {_MAX_HEAD_DIM}], got {d}")
    if q_idx.dtype not in _SCORE_DTYPES:
        raise ValueError(f"q_idx must be FP32 or BF16, got {q_idx.dtype}")

    if k_idx.ndim != 4:
        raise ValueError(f"k_idx must be 4D [1, 1, N_blk, D], got shape {tuple(k_idx.shape)}")
    if int(k_idx.shape[0]) != 1 or int(k_idx.shape[1]) != 1:
        raise ValueError(
            "k_idx must have one batch element and one Indexer KV head [1, 1, N_blk, D], "
            f"got shape {tuple(k_idx.shape)}"
        )
    if int(k_idx.shape[3]) != d:
        raise ValueError(f"k_idx head dim {int(k_idx.shape[3])} must match q_idx D {d}")
    if k_idx.dtype not in _SCORE_DTYPES:
        raise ValueError(f"k_idx must be FP32 or BF16, got {k_idx.dtype}")

    if w_idx is not None:
        if not isinstance(w_idx, torch.Tensor):
            raise TypeError(f"w_idx must be a torch.Tensor or None, got {type(w_idx).__name__}")
        if w_idx.ndim != 3 or tuple(w_idx.shape) != (1, hq, 1):
            raise ValueError(f"w_idx must be [1, {hq}, 1], got shape {tuple(w_idx.shape)}")
        if w_idx.dtype not in _SCORE_DTYPES:
            raise ValueError(f"w_idx must be FP32 or BF16, got {w_idx.dtype}")

    if cand_slots is not None:
        if not isinstance(cand_slots, torch.Tensor):
            raise TypeError(
                f"cand_slots must be a torch.Tensor or None, got {type(cand_slots).__name__}"
            )
        if cand_slots.ndim != 3 or int(cand_slots.shape[0]) != 1 or int(cand_slots.shape[1]) != 1:
            raise ValueError(f"cand_slots must be [1, 1, M], got shape {tuple(cand_slots.shape)}")
        if cand_slots.dtype not in _SLOT_DTYPES:
            raise ValueError(f"cand_slots must be int32 or int64, got {cand_slots.dtype}")

    for name, tensor in (
        ("q_idx", q_idx),
        ("k_idx", k_idx),
        ("w_idx", w_idx),
        ("cand_slots", cand_slots),
    ):
        if tensor is None:
            continue
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor, got device {tensor.device}")
        if tensor.device != q_idx.device:
            raise ValueError(
                f"{name} must share q_idx's CUDA device {q_idx.device}, got {tensor.device}"
            )

    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available in this environment")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment")

    return int(cand_slots.shape[2]) if cand_slots is not None else int(k_idx.shape[2])


def _launch_indexer_score(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor | None,
    cand_slots: torch.Tensor | None,
    scaling: float,
    n_out: int,
) -> torch.Tensor:
    """Launch the fused kernel for already validated inputs (no re-validation)."""
    n_blk = k_idx.shape[2]
    if n_out and n_blk == 0:
        # Match score_candidates' empty-cache result, even for non-finite queries/weights.
        return torch.zeros((1, 1, n_out), dtype=torch.float32, device=q_idx.device)

    out = torch.empty((1, 1, n_out), dtype=torch.float32, device=q_idx.device)
    if n_out == 0:
        return out

    grid = (triton.cdiv(n_out, BLOCK_N),)
    block_d = triton.next_power_of_2(q_idx.shape[3])
    # On CDNA3, wide candidate gathers spill SGPRs at four waves per program.
    wide_hip_gather = cand_slots is not None and block_d >= 128 and torch.version.hip is not None
    with torch.cuda.device(q_idx.device):
        _indexer_score_decode_kernel[grid](
            q_idx,
            k_idx,
            w_idx if w_idx is not None else q_idx,
            cand_slots if cand_slots is not None else q_idx,
            out,
            q_idx.stride(1),
            q_idx.stride(3),
            k_idx.stride(2),
            k_idx.stride(3),
            w_idx.stride(1) if w_idx is not None else 0,
            cand_slots.stride(2) if cand_slots is not None else 0,
            out.stride(2),
            n_out,
            n_blk,
            scaling,
            HQ=int(q_idx.shape[1]),
            D=int(q_idx.shape[3]),
            HAS_W=w_idx is not None,
            HAS_CAND=cand_slots is not None,
            BLOCK_N=BLOCK_N,
            BLOCK_D=block_d,
            num_warps=8 if wide_hip_gather else 4,
            # PyTorch rounds each weighted head score before summing across heads.
            enable_fp_fusion=False,
        )
    return out


def triton_indexer_score_decode(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor | None = None,
    *,
    scaling: float,
    cand_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score one Decode token against cached Indexer keys with one fused Triton kernel.

    Parameters
    ----------
    q_idx:
        ``[1, Hq, 1, D]`` CUDA FP32/BF16 query row (``1 <= Hq <= 16``, ``1 <= D <= 256``).
        Arbitrary strides are supported; only head and head-dim strides are used.
    k_idx:
        ``[1, 1, N_blk, D]`` CUDA FP32/BF16 cached Indexer keys, read in their native
        dtype (no Python-side FP32 materialization) and upcast to FP32 in registers.
    w_idx:
        Optional ``[1, Hq, 1]`` CUDA FP32/BF16 per-head weights. ``None`` means 1.0.
    scaling:
        Score scale, normally ``1 / sqrt(D)`` (``TokenIndexer.scaling``).
    cand_slots:
        Optional ``[1, 1, M]`` CUDA int32/int64 candidate slots. ``None`` scores all
        ``0..N_blk-1`` contiguously (``N_out == N_blk``); otherwise ``N_out == M`` and each
        entry gathers ``k_idx[0, 0, slot]`` with negative slots clamped to 0 (matching
        `TokenIndexer.score_candidates`). Non-negative slots must be in range when
        the key cache is nonempty.

    Returns
    -------
    torch.Tensor
        ``[1, 1, N_out]`` FP32 scores. Empty key caches produce zero scores.

    Notes
    -----
    Inference only (no autograd graph).
    """
    n_out = _validate_score_inputs(q_idx, k_idx, w_idx, cand_slots, scaling)
    return _launch_indexer_score(q_idx, k_idx, w_idx, cand_slots, float(scaling), n_out)
