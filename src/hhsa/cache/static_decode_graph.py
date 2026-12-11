"""Phase 8A: opt-in fixed-shape, zero-sync static sparse Decode buffer and graph runner.

Motivation
----------
The accepted Phase 7 single-token Decode path still builds host-visible values every step:
the cache length is read as a Python ``int`` (a GPU->CPU synchronization), the compact token
slot tensor is rebuilt with ``torch.cat``/``torch.topk`` whose shape depends on that length,
and a CUDA Graph therefore cannot replay the step. This module removes those three
dependencies for callers that opt in:

* **Fixed shapes.** Persistent state tensors are allocated once from a
  :class:`StaticDecodeConfig`. The K/V history is ``[1, Hkv, max_cache_len, D]``, the Indexer
  block Keys are ``[1, 1, max_blocks, D_idx]``, the rolling pre-pool tail is
  ``[1, r, D_idx_raw]`` and the current write position lives on the device as
  ``pos_tensor [1]``. No ``.item()`` is called and no ``torch.cat`` is used on the steady-state
  path, so all shapes are static and the whole step is capturable into a CUDA/HIP Graph whose
  replays reuse a fixed graph memory pool (eager fallback uses standard ATen temporaries).
* **Fixed selection.** ``(token_budget - r) // r`` blocks are always selected (padded with
  ``-1`` while fewer completed blocks exist) plus the ``r``-slot causal tail of the current
  block. Blocks whose index is ``>= pos_tensor // r`` are masked to ``-inf`` before Top-K, so
  an incomplete block and every future block are excluded. The mandatory sink block(s)
  (``mandatory_sink_blocks=1`` by default) are forced to ``+inf`` so they can never be
  dropped by Top-K.
* **Dense fallback.** While ``pos_tensor + 1 <= token_budget`` the buffer emits the dense
  causal prefix ``0..pos_tensor`` instead of the block selection. This branch is a device
  scalar ``torch.where`` (never a Python ``if``), so it is also capturable and gives exact
  parity with dense attention for short sequences.
* **Graph replay.** :class:`SparseDecodeGraphRunner` wraps the step in
  ``torch.cuda.CUDAGraph`` when CUDA/ROCm is available; otherwise (CPU, XPU, capture failure)
  it runs the same device code eagerly as the CPU reference fallback.

The feature is opt-in: no existing caller is changed by importing this module, and the
classes allocate nothing until instantiated.

Causality and padding
---------------------
The buffer writes only the slot ``pos_tensor`` on each step, so K/V slots beyond the current
position are never read *and never written*: they may hold arbitrary garbage (``1e4`` or
``NaN``) without affecting an output. Padding slots in the gathered slot tensor are clamped to
slot 0 for the gather and masked out before the softmax, so an all-padding row yields exact
zeros instead of ``NaN`` (defensive only: every step has at least the current token).

Scope
-----
One sequence (``B == 1``), one query token per step, ``r >= 1`` fixed block size,
``token_budget % r == 0`` and ``max_cache_len % r == 0``. ``num_q_heads`` may exceed
``num_kv_heads`` (GQA); query head ``h`` reads KV head ``h // (num_q_heads // num_kv_heads)``.
The attention arithmetic is the FP32 reference (gather -> FP32 softmax -> FP32 matmul) and is
not itself a performance claim: the performance property of this module is the fixed-shape,
zero-sync step contract that makes graph capture possible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

import torch

from hhsa.kernels.triton_sparse import triton_available, triton_sparse_attention

__all__ = [
    "CudaGraphBackend",
    "SparseDecodeGraphRunner",
    "StaticDecodeConfig",
    "StaticSparseDecodeBuffer",
]

_NEG_INF = float("-inf")
_POS_INF = float("inf")


@dataclass(frozen=True)
class StaticDecodeConfig:
    """Static shapes and selection constants for one layer's sparse Decode buffer.

    Parameters
    ----------
    num_q_heads / num_kv_heads:
        GQA head counts. ``num_q_heads % num_kv_heads == 0`` is required.
    head_dim:
        Key/query head dimension. ``head_dim_v`` defaults to the same value.
    max_cache_len:
        Fixed capacity of the K/V history. Must be a multiple of ``block_size`` and at least
        ``token_budget``.
    block_size:
        The fixed block size ``r`` (4 in all accepted HHSA configurations).
    token_budget:
        Number of selected token slots emitted per step. Must be a multiple of ``r`` and at
        least ``2 * r`` so that ``(token_budget - r) // r >= 1`` block can be selected.
    indexer_head_dim / indexer_raw_head_dim:
        Width of the pooled Indexer block Key and of the pre-pool raw tail. They may differ
        only when a ``block_pool`` callable is supplied to the buffer.
    num_indexer_heads:
        Number of Indexer query heads. Their dot products are summed into one block score
        (optionally ReLU'd per head with ``indexer_relu``).
    mandatory_sink_blocks:
        Number of leading blocks forced into every selection. Must be ``>= 1`` and fit inside
        ``(token_budget - r) // r``. Defaults to the accepted Phase 8A value 1.
    scaling:
        Softmax scale; ``head_dim ** -0.5`` when ``None``.
    dtype / index_dtype / device:
        Storage dtype for K/V and the Indexer tensors, dtype of the Indexer scores, and the
        device every buffer is allocated on.
    """

    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    max_cache_len: int
    block_size: int = 4
    token_budget: int = 512
    value_head_dim: int | None = None
    indexer_head_dim: int = 64
    indexer_raw_head_dim: int | None = None
    num_indexer_heads: int = 1
    mandatory_sink_blocks: int = 1
    indexer_relu: bool = False
    scaling: float | None = None
    dtype: torch.dtype = torch.float32
    index_dtype: torch.dtype = torch.float32
    device: torch.device | str = "cpu"
    use_triton: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", torch.device(self.device))

    @property
    def effective_value_head_dim(self) -> int:
        """Value/output head dimension (``head_dim`` when ``value_head_dim`` is ``None``)."""
        return int(self.head_dim if self.value_head_dim is None else self.value_head_dim)

    @property
    def effective_indexer_raw_head_dim(self) -> int:
        """Raw pre-pool tail width (``indexer_head_dim`` when unset)."""
        return int(
            self.indexer_head_dim
            if self.indexer_raw_head_dim is None
            else self.indexer_raw_head_dim
        )

    @property
    def num_blocks(self) -> int:
        """Fixed number of selectable blocks (``(token_budget - r) // r``)."""
        return (int(self.token_budget) - int(self.block_size)) // int(self.block_size)

    @property
    def max_blocks(self) -> int:
        """Number of block slots in the block-Key buffer (``max_cache_len // r``)."""
        return int(self.max_cache_len) // int(self.block_size)

    def validate(self) -> None:
        """Raise ``ValueError`` for a configuration that cannot describe a valid buffer."""
        d = self
        if d.num_q_heads < 1 or d.num_kv_heads < 1:
            raise ValueError(
                "num_q_heads and num_kv_heads must be >= 1, got "
                f"{d.num_q_heads} and {d.num_kv_heads}"
            )
        if d.num_q_heads % d.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads {d.num_q_heads} must be a multiple of num_kv_heads "
                f"{d.num_kv_heads} (GQA)"
            )
        if d.head_dim < 1 or d.effective_value_head_dim < 1:
            raise ValueError(
                "head dimensions must be >= 1, got "
                f"{d.head_dim} and {d.effective_value_head_dim}"
            )
        if d.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {d.block_size}")
        if d.token_budget % d.block_size != 0:
            raise ValueError(
                f"token_budget {d.token_budget} must be a multiple of block_size "
                f"{d.block_size}"
            )
        if d.token_budget < 2 * d.block_size:
            raise ValueError(
                f"token_budget {d.token_budget} must be at least 2 * block_size "
                f"({2 * d.block_size}) so one block plus the tail fits"
            )
        if d.max_cache_len % d.block_size != 0:
            raise ValueError(
                f"max_cache_len {d.max_cache_len} must be a multiple of block_size "
                f"{d.block_size}"
            )
        if d.max_cache_len < d.token_budget:
            raise ValueError(
                f"max_cache_len {d.max_cache_len} must be >= token_budget {d.token_budget}"
            )
        if d.indexer_head_dim < 1 or d.effective_indexer_raw_head_dim < 1:
            raise ValueError(
                "indexer head dimensions must be >= 1, got "
                f"{d.indexer_head_dim} and {d.effective_indexer_raw_head_dim}"
            )
        if d.num_indexer_heads < 1:
            raise ValueError(
                f"num_indexer_heads must be >= 1, got {d.num_indexer_heads}"
            )
        if d.mandatory_sink_blocks < 1:
            raise ValueError(
                "mandatory_sink_blocks must be >= 1 (Phase 8A enforces the sink block), "
                f"got {d.mandatory_sink_blocks}"
            )
        if d.mandatory_sink_blocks > d.num_blocks:
            raise ValueError(
                f"mandatory_sink_blocks {d.mandatory_sink_blocks} exceeds the "
                f"{d.num_blocks} selectable blocks"
            )
        if d.scaling is not None and not float(d.scaling) > 0.0:
            raise ValueError(f"scaling must be positive, got {d.scaling}")
        if not isinstance(d.dtype, torch.dtype) or not d.dtype.is_floating_point:
            raise ValueError(f"dtype must be a floating-point torch.dtype, got {d.dtype}")
        if not isinstance(d.index_dtype, torch.dtype) or not d.index_dtype.is_floating_point:
            raise ValueError(
                f"index_dtype must be a floating-point torch.dtype, got {d.index_dtype}"
            )


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA expand ``[1, Hkv, N, D]`` to ``[1, Hq, N, D]`` (head ``h`` reads ``h // n_rep``)."""
    if n_rep == 1:
        return x
    b, h = int(x.shape[0]), int(x.shape[1])
    expanded = x[:, :, None].expand(b, h, n_rep, *x.shape[2:])
    return expanded.reshape(b, h * n_rep, *x.shape[2:])


class StaticSparseDecodeBuffer:
    """One layer's fixed-shape sparse Decode state: cache, Indexer blocks and selection.

    The buffer owns every tensor it reads or writes. Callers copy a step's inputs into the
    staging tensors with :meth:`load_inputs` (or pass them to :meth:`step`) and read
    :attr:`out`. All selection and attention arithmetic is device-side tensor code: there is
    no ``.item()``, no ``torch.cat``, no Python branch on a tensor value and no shape that
    depends on the cached length.

    Attributes
    ----------
    k / v:
        ``[1, Hkv, max_cache_len, D]`` and ``[1, Hkv, max_cache_len, Dv]`` history.
    idx_block_k:
        ``[1, 1, max_blocks, D_idx]`` mean-pooled Indexer block Keys.
    idx_raw_tail:
        ``[1, r, D_idx_raw]`` rolling pre-pool tail of the last ``r`` raw Indexer Keys.
    pos:
        ``[1]`` int64 device tensor holding the current (0-based) token position.
    block_scores / selected_blocks / slots / valid / out:
        Per-step diagnostics and outputs, replaced in place on every :meth:`compute`.

    Notes
    -----
    The caller must not step past ``max_cache_len``: the buffer is fixed-capacity by design
    and cannot validate ``pos`` without a host read, so the final ``append`` of an overlong
    sequence is an out-of-range device write (it raises on the indexing op). Capture a graph
    before the first step, or with at least ``warmup_steps + 1`` positions of headroom.
    """

    def __init__(
        self,
        config: StaticDecodeConfig,
        *,
        block_pool: Callable[[torch.Tensor], torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        if not isinstance(config, StaticDecodeConfig):
            raise TypeError(
                f"config must be a StaticDecodeConfig, got {type(config).__name__}"
            )
        config.validate()
        if block_pool is not None and not callable(block_pool):
            raise TypeError("block_pool must be callable or None")
        if (
            block_pool is None
            and config.indexer_head_dim != config.effective_indexer_raw_head_dim
        ):
            raise ValueError(
                "indexer_head_dim "
                f"{config.indexer_head_dim} != indexer_raw_head_dim "
                f"{config.effective_indexer_raw_head_dim}; pass a block_pool callable to map "
                "the raw tail to the block-Key width"
            )
        self.config = config
        self.block_pool = block_pool
        self.generator = generator
        d = config
        self.r = int(d.block_size)
        self.token_budget = int(d.token_budget)
        self.max_cache_len = int(d.max_cache_len)
        self.head_dim = int(d.head_dim)
        self.value_head_dim = int(d.effective_value_head_dim)
        self.indexer_head_dim = int(d.indexer_head_dim)
        self.indexer_raw_head_dim = int(d.effective_indexer_raw_head_dim)
        self.n_rep = int(d.num_q_heads) // int(d.num_kv_heads)
        self.mandatory_sink_blocks = int(d.mandatory_sink_blocks)
        self.n_selected_blocks = int(d.num_blocks)
        self.scaling = (
            float(d.scaling) if d.scaling is not None else float(self.head_dim) ** -0.5
        )
        self.dtype = d.dtype
        self.index_dtype = d.index_dtype
        self.device = torch.device(d.device)

        def _zeros(*shape: int, dtype: torch.dtype | None = None) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype or self.dtype, device=self.device)

        # --- fixed storage (the contract shapes) --------------------------------------
        hkv, hq = int(d.num_kv_heads), int(d.num_q_heads)
        self.k = _zeros(1, hkv, self.max_cache_len, self.head_dim)
        self.v = _zeros(1, hkv, self.max_cache_len, self.value_head_dim)
        self.idx_block_k = _zeros(
            1, 1, int(d.max_blocks), self.indexer_head_dim
        )
        self.idx_raw_tail = _zeros(1, self.r, self.indexer_raw_head_dim)
        self.pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        #: Contract name for the single device position counter (`[1]`, int64, on device).
        self.pos_tensor = self.pos

        # --- fixed per-step buffers ----------------------------------------------------
        self.stage_k = _zeros(1, hkv, 1, self.head_dim)
        self.stage_v = _zeros(1, hkv, 1, self.value_head_dim)
        self.stage_idx_raw = _zeros(1, 1, self.indexer_raw_head_dim)
        self.stage_query = _zeros(1, hq, 1, self.head_dim)
        self.stage_idx_query = _zeros(1, int(d.num_indexer_heads), 1, self.indexer_head_dim)

        self.block_scores = _zeros(1, int(d.max_blocks), dtype=self.index_dtype)
        self.selected_blocks = torch.full(
            (1, self.n_selected_blocks), -1, dtype=torch.long, device=self.device
        )
        self.slots = torch.full(
            (1, self.token_budget), -1, dtype=torch.long, device=self.device
        )
        self.valid = torch.zeros((1, self.token_budget), dtype=torch.bool, device=self.device)
        self.out = _zeros(1, hq, 1, self.value_head_dim)

        # --- private scratch (never reallocated) ---------------------------------------
        self._block_arange = torch.arange(int(d.max_blocks), device=self.device)
        #: Contract name for the block index range used by the `-inf` mask.
        self.blk_arange = self._block_arange
        self._block_offsets = torch.arange(self.r, device=self.device)
        self._pooled = _zeros(1, 1, 1, self.indexer_head_dim)
        self._sparse_slots = torch.full(
            (1, self.token_budget), -1, dtype=torch.long, device=self.device
        )
        self._dense_slots = torch.arange(self.token_budget, device=self.device).reshape(
            1, self.token_budget
        )
        self._dense_or_sparse = torch.full(
            (1, self.token_budget), -1, dtype=torch.long, device=self.device
        )
        self._block_slots = torch.full(
            (1, self.n_selected_blocks), -1, dtype=torch.long, device=self.device
        )
        self._block_expanded = torch.full(
            (1, self.n_selected_blocks, self.r),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        self._tail_slots = torch.full(
            (1, self.r), -1, dtype=torch.long, device=self.device
        )
        self._tail_roll = torch.zeros(
            (1, self.r, self.indexer_raw_head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self._tail_masked = torch.zeros(
            (1, self.r, self.indexer_raw_head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self._zero = torch.zeros((), dtype=self.dtype, device=self.device)

    # ------------------------------------------------------------------ inputs
    def _check_like(self, name: str, value: Any, reference: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(value):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
        if value.dtype != reference.dtype:
            raise ValueError(f"{name} dtype {value.dtype} != buffer dtype {reference.dtype}")
        if value.device != reference.device:
            raise ValueError(
                f"{name} device {value.device} != buffer device {reference.device}"
            )
        return value

    def _copy_into(
        self, name: str, value: torch.Tensor, target: torch.Tensor
    ) -> None:
        tensor = self._check_like(name, value, target)
        tgt_shape = tuple(int(s) for s in target.shape)
        src_shape = tuple(int(s) for s in tensor.shape)
        if src_shape != tgt_shape:
            # Allow squeezing only singleton B==1 / Tq==1 axes when head and feature axes match;
            # reject semantic layout swaps such as [2, 1, 1, D] for [1, 2, 1, D].
            allowed: set[tuple[int, ...]] = {tgt_shape}
            if len(tgt_shape) == 4 and tgt_shape[0] == 1 and tgt_shape[2] == 1:
                _, h, _, d = tgt_shape
                allowed.update({(1, h, d), (h, 1, d), (h, d)})
            elif len(tgt_shape) == 3 and tgt_shape[0] == 1 and tgt_shape[1] == 1:
                _, _, d = tgt_shape
                allowed.update({(1, d), (d,)})
            if src_shape not in allowed:
                raise ValueError(
                    f"{name} shape {src_shape} is incompatible with target shape {tgt_shape}"
                )
        target.copy_(tensor.reshape(tgt_shape))

    @torch.no_grad()
    def load_inputs(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        idx_raw: torch.Tensor,
        *,
        query: torch.Tensor | None = None,
        idx_query: torch.Tensor | None = None,
    ) -> "StaticSparseDecodeBuffer":
        """Copy one step's inputs into the fixed staging tensors (no device synchronization)."""
        self._copy_into("k_new", k_new, self.stage_k)
        self._copy_into("v_new", v_new, self.stage_v)
        self._copy_into("idx_raw", idx_raw, self.stage_idx_raw)
        if query is not None:
            self._copy_into("query", query, self.stage_query)
        if idx_query is not None:
            self._copy_into("idx_query", idx_query, self.stage_idx_query)
        return self

    # ------------------------------------------------------------------ step
    @torch.no_grad()
    def compute(self) -> torch.Tensor:
        """Run one already-staged step in place and return :attr:`out`.

        Every operation has a shape fixed by :class:`StaticDecodeConfig`; the only changing
        quantity is the device value of :attr:`pos`, so this method is safe to capture and
        replay in a CUDA Graph.
        """
        pos = self.pos
        r = self.r

        # 1. Append the new token exactly at `pos` (future slots are never touched).
        self.k.index_copy_(2, pos, self.stage_k)
        self.v.index_copy_(2, pos, self.stage_v)

        # 2. Roll the fixed pre-pool tail by one slot and insert the new raw Indexer Key.
        #    The shift goes through a fixed scratch buffer: copying between two overlapping
        #    views of the tail is rejected by PyTorch, and this keeps the roll allocation-free.
        self._tail_roll[:, :-1].copy_(self.idx_raw_tail[:, 1:])
        self._tail_roll[:, self.r - 1 :].copy_(self.stage_idx_raw)
        self.idx_raw_tail.copy_(self._tail_roll)

        # 3. Mean-pool the observed part of the current block into its block-Key slot (in FP32
        #    so FP16/BF16 sums of up to r finite elements never overflow before division).
        block_start = (pos // r) * r
        tail_positions = pos - (r - 1) + self._block_offsets
        in_block = tail_positions >= block_start
        weights_f32 = in_block.to(dtype=torch.float32)
        weight_sum_f32 = weights_f32.sum(dim=-1, keepdim=True).unsqueeze(-1)
        # `torch.where` (not multiplication) keeps an untouched tail slot that holds garbage
        # (including NaN) from contributing: 0 * NaN would be NaN.
        self._tail_masked.copy_(
            torch.where(in_block.unsqueeze(-1), self.idx_raw_tail, self._zero)
        )
        pooled = (
            self._tail_masked.to(torch.float32).sum(dim=1, keepdim=True) / weight_sum_f32
        ).to(dtype=self.dtype)
        if self.block_pool is not None:
            pooled = self.block_pool(pooled)
        self._pooled.copy_(pooled.reshape(self._pooled.shape))
        self.idx_block_k.index_copy_(2, (pos // r), self._pooled)

        # 4. Score blocks, mask every block at/after the current one, force the sink block.
        scores = torch.matmul(self.stage_idx_query, self.idx_block_k.transpose(-1, -2))
        scores = scores[:, :, 0, :]  # [1, H_idx, max_blocks]
        if bool(self.config.indexer_relu):
            scores = torch.relu(scores)
        raw_scores = scores.sum(dim=1).to(dtype=self.index_dtype)
        sanitized = torch.nan_to_num(
            raw_scores, nan=0.0, posinf=0.0, neginf=0.0
        )
        complete = self._block_arange < (pos // r)
        causal_scores = torch.where(
            complete, sanitized, torch.full_like(sanitized, _NEG_INF)
        )
        # Public `block_scores` exposes only causally completed blocks; incomplete/future blocks
        # are always `-inf` so untouched future buffer capacity never leaks.
        self.block_scores.copy_(causal_scores)
        sink = self._block_arange < self.mandatory_sink_blocks
        masked = torch.where(
            sink & complete, torch.full_like(causal_scores, _POS_INF), causal_scores
        )

        top_vals, top_idx = torch.topk(
            masked, k=self.n_selected_blocks, dim=-1, largest=True, sorted=True
        )
        order = torch.argsort(top_idx, dim=-1)
        sorted_idx = torch.gather(top_idx, 1, order)
        sorted_vals = torch.gather(top_vals, 1, order)
        block_valid = sorted_vals > _NEG_INF
        self._block_slots.copy_(torch.where(block_valid, sorted_idx, sorted_idx.new_full((), -1)))
        self.selected_blocks.copy_(self._block_slots)

        # 5. Expand the selected blocks to token slots and append the r-slot causal tail.
        self._block_expanded.copy_(self._block_slots.unsqueeze(-1) * r)
        self._block_expanded.add_(self._block_offsets)
        self._block_expanded.masked_fill_(~block_valid.unsqueeze(-1), -1)
        n_block_slots = self.n_selected_blocks * r
        self._sparse_slots[:, :n_block_slots].copy_(
            self._block_expanded.reshape(1, n_block_slots)
        )
        self._tail_slots.copy_(block_start + self._block_offsets)
        self._tail_slots.masked_fill_(self._tail_slots > pos, -1)
        self._sparse_slots[:, n_block_slots:].copy_(self._tail_slots)

        # 6. Dense fallback for short sequences, selected by a device scalar (graph-safe).
        self._dense_or_sparse.copy_(self._dense_slots)
        self._dense_or_sparse.masked_fill_(self._dense_slots > pos, -1)
        dense = (pos + 1) <= self.token_budget
        self.slots.copy_(torch.where(dense, self._dense_or_sparse, self._sparse_slots))
        self.valid.copy_(self.slots >= 0)

        # 7. Sparse attention over the fixed slot tensor (opt-in single-kernel Triton gather on
        #    CUDA/ROCm when `config.use_triton=True`, else FP32 reference gather + softmax).
        if (
            bool(self.config.use_triton)
            and self.device.type == "cuda"
            and triton_available()
            and self.dtype in (torch.float32, torch.bfloat16)
        ):
            out = triton_sparse_attention(
                self.stage_query,
                self.k,
                self.v,
                self.slots.unsqueeze(1).to(torch.int32),
                self.scaling,
                grouped=False,
                split_k=False,
                block_k=min(128, max(16, 1 << (max(1, self.token_budget) - 1).bit_length())),
            )
            self.out.copy_(out.reshape(self.out.shape))
        else:
            hkv = int(self.config.num_kv_heads)
            kv_len = self.token_budget
            safe_slots = self.slots.clamp_min(0)
            k_index = safe_slots[:, None, :, None].expand(1, hkv, kv_len, self.head_dim)
            v_index = safe_slots[:, None, :, None].expand(
                1, hkv, kv_len, self.value_head_dim
            )
            k_sel = torch.gather(self.k, 2, k_index)
            v_sel = torch.gather(self.v, 2, v_index)
            k_sel = _repeat_kv(k_sel, self.n_rep).to(torch.float32)
            v_sel = _repeat_kv(v_sel, self.n_rep).to(torch.float32)
            query = self.stage_query.to(torch.float32)
            attn_scores = torch.matmul(query, k_sel.transpose(-1, -2)) * self.scaling
            attn_scores = attn_scores.masked_fill(
                ~self.valid[:, None, None, :], _NEG_INF
            )
            probs = torch.softmax(attn_scores, dim=-1)
            has_any = self.valid.any(dim=-1, keepdim=True)
            probs = torch.where(has_any[:, None, None, :], probs, torch.zeros_like(probs))
            out = torch.matmul(probs, v_sel).to(self.dtype)
            self.out.copy_(out.reshape(self.out.shape))

        # 8. Advance the single device position counter (no host read).
        pos.add_(1)
        return self.out

    @torch.no_grad()
    def step(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        idx_raw: torch.Tensor,
        *,
        query: torch.Tensor | None = None,
        idx_query: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Copy inputs then :meth:`compute` (the eager reference execution)."""
        self.load_inputs(
            k_new, v_new, idx_raw, query=query, idx_query=idx_query
        )
        return self.compute()

    @torch.no_grad()
    def reset(self) -> None:
        """Zero every buffer and rewind ``pos`` to 0; allocations are unchanged."""
        for tensor in (
            self.k,
            self.v,
            self.idx_block_k,
            self.idx_raw_tail,
            self.stage_k,
            self.stage_v,
            self.stage_idx_raw,
            self.stage_query,
            self.stage_idx_query,
            self.block_scores,
            self.out,
            self.pos,
        ):
            tensor.zero_()
        self.slots.fill_(-1)
        self.valid.fill_(False)
        self.selected_blocks.fill_(-1)
        self._sparse_slots.fill_(-1)
        self._dense_or_sparse.fill_(-1)
        self._block_slots.fill_(-1)
        self._block_expanded.fill_(-1)
        self._tail_slots.fill_(-1)
        self._tail_roll.zero_()
        self._tail_masked.zero_()
        self._pooled.zero_()

    # ------------------------------------------------------------------ diagnostics
    def shapes(self) -> dict[str, tuple[int, ...]]:
        """The fixed shapes of the contract tensors (for audits and tests)."""
        return {
            "k": tuple(self.k.shape),
            "v": tuple(self.v.shape),
            "idx_block_k": tuple(self.idx_block_k.shape),
            "idx_raw_tail": tuple(self.idx_raw_tail.shape),
            "pos": tuple(self.pos.shape),
            "slots": tuple(self.slots.shape),
            "out": tuple(self.out.shape),
        }


class _GraphBackend(Protocol):  # pragma: no cover - structural typing only
    name: str

    def is_available(self) -> bool: ...

    def unavailable_reason(self) -> str: ...

    def capture(self, step_fn: Callable[[], Any]) -> Any: ...

    def replay(self, graph: Any) -> None: ...


class CudaGraphBackend:
    """``torch.cuda.CUDAGraph`` backend (also used by ROCm/HIP, which exposes ``torch.cuda``).

    ``capture`` warms the step on a side stream (two calls, as CUDA Graph capture requires
    pending work to be initialized) and then records it. Both warm-up calls execute the real
    step, so :class:`SparseDecodeGraphRunner` snapshots and restores ``pos``/``idx_raw_tail``
    around capture.
    """

    name = "torch.cuda.CUDAGraph"

    def __init__(self, *, warmup_steps: int = 2) -> None:
        if int(warmup_steps) < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {warmup_steps}")
        self.warmup_steps = int(warmup_steps)

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available())

    def unavailable_reason(self) -> str:
        return (
            "torch.cuda.CUDAGraph requires a CUDA/ROCm device; "
            f"torch.cuda.is_available() is {torch.cuda.is_available()}"
        )

    def capture(
        self,
        step_fn: Callable[[], Any],
        *,
        device: torch.device | None = None,
    ) -> Any:
        if not self.is_available():
            raise RuntimeError(self.unavailable_reason())
        if device is not None and device.type != "cuda":
            raise RuntimeError(
                f"torch.cuda.CUDAGraph requires a CUDA/ROCm buffer device, got {device}"
            )
        dev_idx = (
            device.index
            if (device is not None and device.index is not None)
            else torch.cuda.current_device()
        )
        with torch.cuda.device(dev_idx):
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=dev_idx)
            stream.wait_stream(torch.cuda.current_stream(dev_idx))
            with torch.cuda.stream(stream):
                for _ in range(self.warmup_steps):
                    step_fn()
            torch.cuda.current_stream(dev_idx).wait_stream(stream)
            with torch.cuda.graph(graph, stream=stream):
                step_fn()
        return graph

    def replay(self, graph: Any) -> None:
        graph.replay()


class SparseDecodeGraphRunner:
    """Capture/replay a :class:`StaticSparseDecodeBuffer` step with a CPU fallback.

    ``capture()`` attempts ``torch.cuda.CUDAGraph`` capture. When the device or the capture
    itself is unavailable (CPU, XPU, a non-capturable op) the runner records the reason and
    ``replay()`` executes the identical eager code instead. ``capture()`` is idempotent and
    never raises for an unavailable backend; it returns ``True`` only when a graph is live.

    The runner snapshots ``pos`` and the raw Indexer tail around capture because capture
    warm-up runs the real step; restoring them makes the first post-capture replay see exactly
    the pre-capture state. K/V and block-Key writes performed by warm-up happen at or after
    the current position and are overwritten by the first real replay.
    """

    def __init__(
        self,
        buffer: StaticSparseDecodeBuffer,
        *,
        backend: Any | None = None,
    ) -> None:
        if not isinstance(buffer, StaticSparseDecodeBuffer):
            raise TypeError(
                "buffer must be a StaticSparseDecodeBuffer, got "
                f"{type(buffer).__name__}"
            )
        self.buffer = buffer
        self.backend = backend if backend is not None else CudaGraphBackend()
        if not hasattr(self.backend, "capture") or not hasattr(self.backend, "replay"):
            raise TypeError("backend must implement capture(step_fn) and replay(graph)")
        self._graph: Any | None = None
        self._capture_attempted = False
        self._capture_reason = "capture not attempted"

    # ------------------------------------------------------------------ introspection
    @property
    def is_captured(self) -> bool:
        """Whether a live CUDA Graph will serve :meth:`replay`."""
        return self._graph is not None

    @property
    def capture_reason(self) -> str:
        """Why the graph is not live (empty string when captured)."""
        return self._capture_reason

    @property
    def backend_name(self) -> str:
        """Name of the active graph backend (for reports)."""
        return str(getattr(self.backend, "name", type(self.backend).__name__))

    # ------------------------------------------------------------------ capture / replay
    def load_inputs(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        idx_raw: torch.Tensor,
        *,
        query: torch.Tensor | None = None,
        idx_query: torch.Tensor | None = None,
    ) -> "SparseDecodeGraphRunner":
        """Stage one step's inputs without running the step."""
        self.buffer.load_inputs(
            k_new, v_new, idx_raw, query=query, idx_query=idx_query
        )
        return self

    def capture(self) -> bool:
        """Try to capture the step; return ``True`` only when a graph is live."""
        if self._graph is not None:
            return True
        if self._capture_attempted:
            return False
        self._capture_attempted = True
        buffer = self.buffer
        available = getattr(self.backend, "is_available", None)
        if available is not None and not bool(available()):
            reason = getattr(self.backend, "unavailable_reason", None)
            self._capture_reason = (
                str(reason()) if callable(reason) else "graph backend unavailable"
            )
            return False
        if isinstance(self.backend, CudaGraphBackend) and buffer.device.type != "cuda":
            self._capture_reason = (
                f"torch.cuda.CUDAGraph requires a CUDA/ROCm buffer device, got {buffer.device}"
            )
            return False
        state_tensors = (
            buffer.k,
            buffer.v,
            buffer.idx_block_k,
            buffer.idx_raw_tail,
            buffer.pos,
            buffer.block_scores,
            buffer.selected_blocks,
            buffer.slots,
            buffer.valid,
            buffer.out,
        )
        snapshots = tuple(t.clone() for t in state_tensors)
        try:
            if isinstance(self.backend, CudaGraphBackend):
                graph = self.backend.capture(buffer.compute, device=buffer.device)
            else:
                graph = self.backend.capture(buffer.compute)
        except Exception as exc:  # capture failure must fall back, never break Decode
            self._graph = None
            self._capture_reason = f"{type(exc).__name__}: {exc}"
            return False
        finally:
            for dst, snap in zip(state_tensors, snapshots):
                dst.copy_(snap)
        if graph is None:
            self._graph = None
            self._capture_reason = "graph backend returned no graph"
            return False
        self._graph = graph
        self._capture_reason = ""
        return True

    def replay(self) -> torch.Tensor:
        """Run the last staged step (graph replay when captured, eager otherwise)."""
        if self._graph is not None:
            self.backend.replay(self._graph)
        else:
            self.buffer.compute()
        return self.buffer.out

    def step(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        idx_raw: torch.Tensor,
        *,
        query: torch.Tensor | None = None,
        idx_query: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage inputs and run one step through the graph (or the CPU fallback)."""
        self.load_inputs(
            k_new, v_new, idx_raw, query=query, idx_query=idx_query
        )
        return self.replay()

    def release_graph(self) -> None:
        """Drop a captured graph; the next ``capture()`` may try again."""
        self._graph = None
        self._capture_attempted = False
        self._capture_reason = "capture not attempted"

    @torch.no_grad()
    def reset(self) -> None:
        """Reset the underlying buffer (the captured graph itself stays valid)."""
        self.buffer.reset()
