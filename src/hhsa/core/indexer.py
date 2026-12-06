"""DSA-style learnable r=1 Token Indexer, bank container, KV cache, and KL loss."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from hhsa.core.contracts import ModelSpec

try:  # Wave 1 Step 1e (Candidate A1): optional Triton single-token Indexer Score kernel.
    from hhsa.kernels.triton_indexer_score import (
        triton_indexer_score_available,
        triton_indexer_score_decode,
    )
except ImportError:  # pragma: no cover - the kernel module is optional and may not exist yet
    # Keep `indexer.py` importable on CPU hosts and on checkouts where the Triton kernel
    # has not landed: Decode scoring then stays on the accepted PyTorch reference path.
    def triton_indexer_score_available() -> bool:
        return False

    triton_indexer_score_decode = None


@dataclass(frozen=True)
class IndexerConfig:
    """Model-agnostic hyperparameters for r=1 or micro-block (r>1) Indexer modules."""

    num_q_heads: int = 4
    num_k_heads: int = 1
    head_dim: int = 64
    use_head_weights: bool = True
    positive_head_weights: bool = True
    use_qk_norm: bool = True
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    block_size: int = 1
    teacher_pool: str = "sum"
    block_rope_position: str = "start"
    partial_rotary_factor: float = 1.0
    pre_pool_k_norm: bool = False

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    def validate(self) -> None:
        if self.block_size < 1:
            raise ValueError(f"Indexer block_size must be >= 1, got {self.block_size}")
        if self.teacher_pool not in ("sum", "max"):
            raise ValueError(f"Indexer teacher_pool must be 'sum' or 'max', got {self.teacher_pool!r}")
        if self.block_rope_position not in ("start",):
            raise ValueError(
                f"Indexer block_rope_position must be 'start', got {self.block_rope_position!r}"
            )
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"Indexer head_dim must be a positive even integer, got {self.head_dim}")
        if not (0.0 <= float(self.partial_rotary_factor) <= 1.0):
            raise ValueError(
                f"Indexer partial_rotary_factor must be in [0, 1], got {self.partial_rotary_factor}"
            )
        rd = self.rotary_dim
        if rd < 0 or rd > self.head_dim or rd % 2 != 0:
            raise ValueError(
                f"Indexer rotary_dim must be even in [0, {self.head_dim}], got {rd}"
            )
        if self.num_q_heads <= 0 or self.num_k_heads <= 0:
            raise ValueError("Indexer head counts must be positive")
        if self.num_q_heads % self.num_k_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by num_k_heads ({self.num_k_heads})"
            )


def rms_normalize_no_weight(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply parameter-free RMS normalization along the last dimension in FP32."""
    orig_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    return (x_fp32 * torch.rsqrt(var + eps)).to(orig_dtype)


class IndexerRMSNorm(nn.Module):
    """Per-head RMSNorm computed in FP32 matching modern Transformer QK-Norm."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        normed = rms_normalize_no_weight(x.to(torch.float32), eps=self.eps)
        return (normed * self.weight.to(torch.float32)).to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


# Wave 1 Step 1d: the RoPE inverse-frequency table only depends on `(device, rotary_dim,
# rope_theta)`, so cache it per device instead of rebuilding it on every Indexer call. This
# is a plain module-level dict, deliberately *not* a `nn.Module` buffer, so existing
# `indexer.pt` checkpoints keep loading with `strict=True` unchanged.
_ROPE_INV_FREQ_CACHE: dict[tuple[str, int | None, int, float], torch.Tensor] = {}


def _get_rope_inv_freq(
    device: torch.device, rotary_dim: int, rope_theta: float
) -> torch.Tensor:
    """Cached FP32 `1 / theta^(2i/rd)` table for `apply_rope_from_positions`."""
    key = (device.type, device.index, int(rotary_dim), float(rope_theta))
    inv_freq = _ROPE_INV_FREQ_CACHE.get(key)
    if inv_freq is None:
        inv_idx = torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (float(rope_theta) ** (inv_idx / float(rotary_dim)))
        _ROPE_INV_FREQ_CACHE[key] = inv_freq
    return inv_freq


def apply_rope_from_positions(
    x: torch.Tensor,
    positions: torch.LongTensor,
    rope_theta: float,
    *,
    rotary_dim: int | None = None,
) -> torch.Tensor:
    """Apply (partial) rotary position embedding to x [B, H, T, D] using logical positions [B, T]."""
    head_dim = x.shape[-1]
    rd = head_dim if rotary_dim is None else int(rotary_dim)
    if rd == 0:
        return x
    if rd < 0 or rd > head_dim or rd % 2 != 0:
        raise ValueError(f"rotary_dim must be even in [0, {head_dim}], got {rd}")

    x_rope = x if rd == head_dim else x[..., :rd]
    orig_dtype = x.dtype
    inv_freq = _get_rope_inv_freq(x.device, rd, rope_theta)

    # Clamp -1 padding sentinels to >=0; masked out keys will be excluded downstream.
    pos_fp32 = positions.to(device=x.device, dtype=torch.float32).clamp_min(0.0)
    freqs = torch.einsum("bt,f->btf", pos_fp32, inv_freq)  # [B, T, rd/2]
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # [B, 1, T, rd]
    cos = emb.cos()
    sin = emb.sin()
    x_fp32 = x_rope.to(torch.float32)
    out_rope = ((x_fp32 * cos) + (_rotate_half(x_fp32) * sin)).to(orig_dtype)
    if rd == head_dim:
        return out_rope
    return torch.cat((out_rope, x[..., rd:]), dim=-1)


# Initial per-layer completed-block capacity for `IndexerKVCache.update_blocks` (grows by
# doubling on overflow). Only the active `[:n_blks]` slice is ever exposed or accounted.
_MIN_BLOCK_CAPACITY = 256


class IndexerKVCache:
    """Per-request cache holding projected Indexer keys `[B, Hk, Tk, d_idx]` (r=1)
    or compressed micro-block keys `[B, Hk, N_blk, d_idx]` plus O(r) pending buffer (r>1).

    Stored tensors always use the Indexer projection dtype, so a BF16 `IndexerBank`
    (Wave 1 Step 1c `J3-BF16`, opt-in) halves `used_bytes()`/`memory_bytes()` versus FP32
    without changing the RoPE/norm/score math, which is always computed in FP32.
    """

    def __init__(self) -> None:
        self._keys: dict[int, torch.Tensor] = {}
        self._block_keys: dict[int, torch.Tensor] = {}
        self._block_positions: dict[int, torch.LongTensor] = {}
        self._block_valid: dict[int, torch.BoolTensor] = {}
        self._block_state: dict[int, tuple[torch.Tensor, torch.LongTensor, torch.BoolTensor]] = {}
        self._pending_raw: dict[int, torch.Tensor] = {}
        self._pending_pos: dict[int, torch.LongTensor] = {}
        # Wave 1 Step 1d single-token Decode pending state: a preallocated `[1, Hk, r, D]`
        # raw-key buffer plus a `[1, r]` position buffer, and the number of active slots.
        # `_pending_raw`/`_pending_pos` always view exactly the active prefix so
        # `used_bytes()`/`memory_bytes()` never count capacity slack.
        self._pending_buf: dict[int, torch.Tensor] = {}
        self._pending_pos_buf: dict[int, torch.LongTensor] = {}
        self._pending_count: dict[int, int] = {}
        self._ragged: dict[int, dict[str, Any]] = {}
        self._tokens_seen: dict[int, int] = {}
        self._chunked_prefill_tk: dict[int, int] = {}

    def _reset_blocks(self, layer_idx: int) -> None:
        self._block_keys.pop(layer_idx, None)
        self._block_positions.pop(layer_idx, None)
        self._block_valid.pop(layer_idx, None)
        self._block_state.pop(layer_idx, None)
        self._pending_raw.pop(layer_idx, None)
        self._pending_pos.pop(layer_idx, None)
        self._pending_buf.pop(layer_idx, None)
        self._pending_pos_buf.pop(layer_idx, None)
        self._pending_count.pop(layer_idx, None)
        self._ragged.pop(layer_idx, None)

    def _active_block_state(
        self, layer_idx: int, batch: int, head_dim: int
    ) -> tuple[torch.Tensor, torch.LongTensor, torch.BoolTensor] | None:
        """Return the doubling capacity buffers for `layer_idx` when they still own the active slice."""
        state = self._block_state.get(layer_idx)
        if state is None:
            return None
        buf_k, _buf_pos, _buf_val = state
        active = self._block_keys.get(layer_idx)
        if int(buf_k.shape[0]) != batch or int(buf_k.shape[3]) != head_dim:
            return None
        if active is not None and buf_k.data_ptr() != active.data_ptr():
            return None
        return state

    def _append_blocks(
        self,
        layer_idx: int,
        new_block_keys: torch.Tensor,
        new_block_positions: torch.LongTensor,
    ) -> None:
        """Append completed blocks in-place into a doubling capacity buffer (no `torch.cat`)."""
        b, hk, n_new, d = new_block_keys.shape
        device = new_block_keys.device
        prev_k = self._block_keys.get(layer_idx)
        prev_pos = self._block_positions.get(layer_idx)
        n_prev = 0 if prev_k is None else int(prev_k.shape[2])
        n_total = n_prev + n_new

        state = self._active_block_state(layer_idx, b, d)
        capacity = 0 if state is None else int(state[0].shape[2])
        if state is None or capacity < n_total:
            new_capacity = max(n_total, 2 * capacity, _MIN_BLOCK_CAPACITY)
            buf_k = new_block_keys.new_zeros((b, hk, new_capacity, d))
            buf_pos = torch.zeros((b, new_capacity), dtype=torch.long, device=device)
            buf_val = torch.ones((b, new_capacity), dtype=torch.bool, device=device)
            if n_prev > 0:
                assert prev_pos is not None
                buf_k[:, :, :n_prev] = prev_k
                buf_pos[:, :n_prev] = prev_pos
            state = (buf_k, buf_pos, buf_val)
            self._block_state[layer_idx] = state

        buf_k, buf_pos, buf_val = state
        buf_k[:, :, n_prev:n_total] = new_block_keys
        buf_pos[:, n_prev:n_total] = new_block_positions
        buf_val[:, n_prev:n_total] = True
        self._block_keys[layer_idx] = buf_k[:, :, :n_total]
        self._block_positions[layer_idx] = buf_pos[:, :n_total]
        self._block_valid[layer_idx] = buf_val[:, :n_total]

    def active_block_count(self, layer_idx: int) -> int:
        """Number of completed micro-blocks currently exposed for `layer_idx`."""
        blocks = self._block_keys.get(layer_idx)
        return 0 if blocks is None else int(blocks.shape[2])

    def used_bytes(self) -> int:
        """Exact active logical bytes held by the block/token buffers (no capacity slack)."""
        return self.memory_bytes()

    def allocated_bytes(self) -> int:
        """Physical bytes allocated, including unused doubling capacity headroom."""
        total = sum(
            int(t.numel() * t.element_size())
            for state in self._block_state.values()
            for t in state
        )
        total += sum(int(t.numel() * t.element_size()) for t in self._keys.values())
        total += sum(
            int(t.numel() * t.element_size())
            for layer, t in self._pending_raw.items()
            if layer not in self._pending_buf
        )
        total += sum(int(t.numel() * t.element_size()) for t in self._pending_buf.values())
        total += sum(
            int(t.numel() * t.element_size()) for t in self._pending_pos_buf.values()
        )
        return total

    def _ensure_pending_buffer(
        self,
        layer_idx: int,
        *,
        heads: int,
        head_dim: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.LongTensor] | None:
        """Return the `[1, Hk, r, D]` preallocated pending buffers for `layer_idx`.

        A buffer is reusable only for the same shape/dtype/device. When it is missing but a
        generic `_pending_raw` view exists (e.g. left by a multi-token Prefill chunk), the
        active tokens are copied into the fresh buffer so the following Decode steps can keep
        appending in place with zero `torch.cat`. Returns `None` when the existing pending
        state cannot be represented (the caller then takes the generic `torch.cat` path).
        """
        pending_raw = self._pending_raw.get(layer_idx)
        pending_pos = self._pending_pos.get(layer_idx)
        pending_len = 0 if pending_raw is None else int(pending_raw.shape[2])
        if pending_len >= int(block_size):
            return None
        if pending_pos is not None and int(pending_pos.shape[1]) != pending_len:
            return None

        buf = self._pending_buf.get(layer_idx)
        pos_buf = self._pending_pos_buf.get(layer_idx)
        reusable = (
            buf is not None
            and pos_buf is not None
            and int(buf.shape[1]) == int(heads)
            and int(buf.shape[2]) == int(block_size)
            and int(buf.shape[3]) == int(head_dim)
            and buf.dtype == dtype
            and buf.device == device
        )
        count = self._pending_count.get(layer_idx)
        if not reusable:
            buf = torch.empty(
                (1, int(heads), int(block_size), int(head_dim)),
                dtype=dtype,
                device=device,
            )
            pos_buf = torch.empty((1, int(block_size)), dtype=torch.long, device=device)
            self._pending_buf[layer_idx] = buf
            self._pending_pos_buf[layer_idx] = pos_buf
            count = None
        if count is None or int(count) != pending_len:
            if pending_len > 0:
                assert pending_raw is not None and pending_pos is not None
                buf[:, :, :pending_len, :] = pending_raw
                pos_buf[:, :pending_len] = pending_pos
            count = pending_len
        self._pending_count[layer_idx] = int(count)
        assert buf is not None and pos_buf is not None
        return buf, pos_buf

    def begin_chunked_prefill(self, layer_idx: int, final_tk: int) -> None:
        """Opt in to accumulating several query chunks that together cover `final_tk` tokens.

        `CompressedKVBackend` evaluates long prefills in causal query chunks while wrapping an
        Indexer-backed attention backend. In that mode each inner call sees a query chunk whose
        `Tq` is smaller than the full `Tk`, so the Indexer cache must accept incremental appends
        that only become complete at `final_tk`. This scope is strictly opt-in: when it is not
        active, `update`/`update_blocks` keep their original strict single-call length checks.
        """
        if final_tk < 1:
            raise ValueError(f"final_tk must be >= 1, got {final_tk}")
        key = int(layer_idx)
        prior = self._chunked_prefill_tk.get(key)
        if prior is not None and prior != int(final_tk):
            raise ValueError(
                f"IndexerKVCache layer {key} already in chunked prefill for Tk {prior}, "
                f"cannot switch to {final_tk}"
            )
        self._chunked_prefill_tk[key] = int(final_tk)

    def end_chunked_prefill(self, layer_idx: int) -> None:
        """Leave the opt-in chunked prefill scope started by `begin_chunked_prefill`."""
        self._chunked_prefill_tk.pop(int(layer_idx), None)

    def is_chunked_prefill_active(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._chunked_prefill_tk

    def set_precomputed(self, layer_idx: int, keys: torch.Tensor) -> None:
        self._keys[layer_idx] = keys.detach()

    def get_precomputed(self, layer_idx: int, expected_tk: int) -> torch.Tensor:
        if layer_idx not in self._keys:
            raise KeyError(f"IndexerKVCache missing layer {layer_idx}")
        k = self._keys[layer_idx]
        if k.shape[2] != expected_tk:
            raise ValueError(
                f"IndexerKVCache layer {layer_idx} length {k.shape[2]} != expected {expected_tk}"
            )
        return k

    def update(self, layer_idx: int, new_keys: torch.Tensor, expected_tk: int) -> torch.Tensor:
        """Append `new_keys` `[B, Hk, Tq, d_idx]` and validate total cached length == `expected_tk`."""
        prev = self._keys.get(layer_idx)
        tq = new_keys.shape[2]
        chunk_final = self._chunked_prefill_tk.get(int(layer_idx))
        if chunk_final is not None:
            if int(expected_tk) != chunk_final:
                raise ValueError(
                    f"IndexerKVCache chunked prefill layer {layer_idx} final Tk {chunk_final} "
                    f"!= expected_tk {expected_tk}"
                )
            if prev is not None and prev.shape[0] != new_keys.shape[0]:
                raise ValueError(
                    f"IndexerKVCache batch mismatch on layer {layer_idx}: "
                    f"prev={prev.shape[0]}, new={new_keys.shape[0]}"
                )
            is_restart = prev is not None and prev.shape[2] == chunk_final
            if prev is None or is_restart:
                if tq > chunk_final:
                    raise ValueError(
                        f"IndexerKVCache chunked prefill len {tq} > final Tk {chunk_final} "
                        f"on layer {layer_idx}"
                    )
                full = new_keys.detach()
            elif prev.shape[2] + tq <= chunk_final:
                full = torch.cat([prev, new_keys.detach()], dim=2)
            else:
                raise ValueError(
                    f"IndexerKVCache chunked prefill length mismatch on layer {layer_idx}: "
                    f"prev={prev.shape[2]}, new={tq}, final_tk={chunk_final}"
                )
            self._keys[layer_idx] = full
            return full
        if prev is None:
            if tq != expected_tk:
                raise ValueError(
                    f"Initial IndexerKVCache update len {tq} != expected Tk {expected_tk}"
                )
            full = new_keys.detach()
        elif prev.shape[0] == new_keys.shape[0] and prev.shape[2] + tq == expected_tk:
            full = torch.cat([prev, new_keys.detach()], dim=2)
        elif prev.shape[0] == new_keys.shape[0] and prev.shape[2] == expected_tk and tq == expected_tk:
            # Repeated prefill of identical sequence length overwrites cleanly
            full = new_keys.detach()
        else:
            raise ValueError(
                f"IndexerKVCache length mismatch on layer {layer_idx}: "
                f"prev={prev.shape[2]}, new={tq}, expected_tk={expected_tk}"
            )
        self._keys[layer_idx] = full
        return full

    def update_blocks(
        self,
        layer_idx: int,
        new_raw_keys: torch.Tensor,
        new_positions: torch.LongTensor,
        new_valid_mask: torch.BoolTensor,
        *,
        block_size: int,
        k_norm: IndexerRMSNorm | None,
        rope_theta: float,
        rotary_dim: int | None = None,
        pre_pool_k_norm: bool = False,
        rms_norm_eps: float = 1e-6,
        expected_tk: int,
        assume_all_valid: bool = False,
    ) -> tuple[torch.Tensor, torch.LongTensor, torch.BoolTensor]:
        """Buffer pre-RoPE `new_raw_keys` `[B, Hk, Tq, d_idx]` into completed micro-blocks.

        Returns `(block_keys [B, Hk, N_blk, d_idx], block_positions [B, N_blk], block_valid [B, N_blk])`.
        Completed blocks accumulate in a per-layer doubling capacity buffer, so appends are
        in-place writes and the returned tensors are active slice views of it (no `torch.cat`).

        `assume_all_valid=True` is an opt-in Wave 1 A2 fast-runtime hint: the caller proved
        every row of `new_valid_mask` is True (uniform contiguous positions), so the
        `new_valid_mask.all().item()` GPU->CPU synchronization is skipped for `b == 1`.
        Defaults preserve the exact legacy behavior and syncs.

        Wave 1 Step 1d additionally turns `assume_all_valid=True` with a single new token
        (`b == 1, Tq == 1`) into an in-place append into a preallocated `[1, Hk, r, D]`
        buffer (no `torch.cat` per Decode step); the completed block is pooled/RoPE'd and
        appended once per `r` tokens. `used_bytes()`/`memory_bytes()` still count only the
        active logical pending tokens, never the buffer's capacity slack.
        """
        r = int(block_size)
        b, hk, tq, d = new_raw_keys.shape
        device = new_raw_keys.device
        dtype = new_raw_keys.dtype

        prev_seen = self._tokens_seen.get(layer_idx)
        chunk_final = self._chunked_prefill_tk.get(int(layer_idx))
        if chunk_final is not None:
            if int(expected_tk) != chunk_final:
                raise ValueError(
                    f"IndexerKVCache chunked prefill layer {layer_idx} final Tk {chunk_final} "
                    f"!= expected_tk {expected_tk}"
                )
            is_overwrite = prev_seen is not None and prev_seen == chunk_final
            is_initial = prev_seen is None or is_overwrite
            if is_initial:
                if tq > chunk_final:
                    raise ValueError(
                        f"Initial IndexerKVCache update_blocks len {tq} > final Tk {chunk_final}"
                    )
            elif prev_seen + tq > chunk_final:
                raise ValueError(
                    f"IndexerKVCache chunked prefill block length mismatch on layer {layer_idx}: "
                    f"prev={prev_seen}, new={tq}, final_tk={chunk_final}"
                )
            next_seen = tq if is_initial else prev_seen + tq
        else:
            is_overwrite = prev_seen is not None and prev_seen == expected_tk and tq == expected_tk
            is_initial = prev_seen is None or is_overwrite
            if is_initial:
                if tq != expected_tk:
                    raise ValueError(
                        f"Initial IndexerKVCache update_blocks len {tq} != expected Tk {expected_tk}"
                    )
            elif prev_seen + tq != expected_tk:
                raise ValueError(
                    f"IndexerKVCache block length mismatch on layer {layer_idx}: "
                    f"prev={prev_seen}, new={tq}, expected_tk={expected_tk}"
                )
            next_seen = expected_tk
        if is_initial:
            self._reset_blocks(layer_idx)
        self._tokens_seen[layer_idx] = next_seen

        if assume_all_valid and b == 1:
            all_valid = True
        else:
            all_valid = bool(new_valid_mask.all().item())
        uniform_pos = bool((new_positions == new_positions[:1, :]).all().item()) if b > 1 else True

        # Wave 1 Step 1d: uniform single-token Decode appends in place into a preallocated
        # `[1, Hk, r, D]` buffer (zero `torch.cat`) and flushes exactly on token `r - 1`.
        # Opt-in only (`assume_all_valid=True`), so the generic path is byte-for-byte the
        # same for every other caller/shape.
        if (
            assume_all_valid
            and b == 1
            and tq == 1
            and r > 1
            and chunk_final is None
            and layer_idx not in self._ragged
        ):
            expected_blocks = 0 if prev_seen is None else int(prev_seen) // r
            if self.active_block_count(layer_idx) == expected_blocks:
                pending = self._ensure_pending_buffer(
                    layer_idx,
                    heads=hk,
                    head_dim=d,
                    block_size=r,
                    dtype=dtype,
                    device=device,
                )
                if pending is not None:
                    pending_buf, pending_pos_buf = pending
                    count = int(self._pending_count.get(layer_idx, 0))
                    expected_count = 0 if prev_seen is None else int(prev_seen) % r
                    if count == expected_count and count < r:
                        pending_buf[:, :, count : count + 1, :] = new_raw_keys
                        pending_pos_buf[:, count : count + 1] = new_positions
                        count += 1
                        if count == r:
                            blk_slice = pending_buf.view(1, hk, 1, r, d).to(torch.float32)
                            if pre_pool_k_norm:
                                blk_slice = rms_normalize_no_weight(blk_slice, eps=rms_norm_eps)
                            pooled = blk_slice.mean(dim=3).to(dtype)
                            normed = k_norm(pooled) if k_norm is not None else pooled
                            blk_start_pos = pending_pos_buf[:, 0:1].clone()
                            roped = apply_rope_from_positions(
                                normed, blk_start_pos, rope_theta, rotary_dim=rotary_dim
                            ).detach()
                            self._append_blocks(layer_idx, roped, blk_start_pos)
                            self._pending_raw.pop(layer_idx, None)
                            self._pending_pos.pop(layer_idx, None)
                            self._pending_count[layer_idx] = 0
                            return (
                                self._block_keys[layer_idx],
                                self._block_positions[layer_idx],
                                self._block_valid[layer_idx],
                            )
                        self._pending_raw[layer_idx] = pending_buf[:, :, :count, :]
                        self._pending_pos[layer_idx] = pending_pos_buf[:, :count]
                        self._pending_count[layer_idx] = count
                        if layer_idx in self._block_keys:
                            return (
                                self._block_keys[layer_idx],
                                self._block_positions[layer_idx],
                                self._block_valid[layer_idx],
                            )
                        return (
                            new_raw_keys.new_empty((b, hk, 0, d)),
                            torch.empty((b, 0), dtype=torch.long, device=device),
                            torch.empty((b, 0), dtype=torch.bool, device=device),
                        )

        if all_valid and uniform_pos and layer_idx not in self._ragged:
            raw_det = new_raw_keys.detach()
            pos_det = new_positions.detach()
            if layer_idx in self._pending_raw:
                buf_raw = torch.cat([self._pending_raw[layer_idx], raw_det], dim=2)
                buf_pos = torch.cat([self._pending_pos[layer_idx], pos_det], dim=1)
            else:
                buf_raw = raw_det
                buf_pos = pos_det

            t_buf = buf_raw.shape[2]
            n_new_blks = t_buf // r
            used = n_new_blks * r
            if n_new_blks > 0:
                blk_slice = buf_raw[:, :, :used, :].view(b, hk, n_new_blks, r, d).to(torch.float32)
                if pre_pool_k_norm:
                    blk_slice = rms_normalize_no_weight(blk_slice, eps=rms_norm_eps)
                pooled = blk_slice.mean(dim=3).to(dtype)
                normed = k_norm(pooled) if k_norm is not None else pooled
                blk_start_pos = buf_pos[:, 0:used:r].clone()
                roped = apply_rope_from_positions(
                    normed, blk_start_pos, rope_theta, rotary_dim=rotary_dim
                ).detach()
                self._append_blocks(layer_idx, roped, blk_start_pos)

            if used < t_buf:
                self._pending_raw[layer_idx] = buf_raw[:, :, used:, :]
                self._pending_pos[layer_idx] = buf_pos[:, used:].clone()
            else:
                self._pending_raw.pop(layer_idx, None)
                self._pending_pos.pop(layer_idx, None)

            # Keep the Wave 1 Step 1d in-place Decode buffer consistent with the pending
            # tokens just written by the generic `torch.cat` path (or invalidate it when the
            # state cannot be represented, so the next call falls back safely).
            if layer_idx in self._pending_buf:
                synced = self._ensure_pending_buffer(
                    layer_idx,
                    heads=hk,
                    head_dim=d,
                    block_size=r,
                    dtype=dtype,
                    device=device,
                )
                if synced is None:
                    self._pending_buf.pop(layer_idx, None)
                    self._pending_pos_buf.pop(layer_idx, None)
                    self._pending_count.pop(layer_idx, None)

            if layer_idx in self._block_keys:
                return (
                    self._block_keys[layer_idx],
                    self._block_positions[layer_idx],
                    self._block_valid[layer_idx],
                )
            return (
                new_raw_keys.new_empty((b, hk, 0, d)),
                torch.empty((b, 0), dtype=torch.long, device=device),
                torch.empty((b, 0), dtype=torch.bool, device=device),
            )

        # Vectorized ragged fallback (e.g., mixed left/right padding across batch rows)
        if layer_idx not in self._ragged:
            row_blks: list[torch.Tensor] = [
                new_raw_keys.new_empty((hk, 0, d)) for _ in range(b)
            ]
            row_bpos: list[torch.LongTensor] = [
                torch.empty((0,), dtype=torch.long, device=device) for _ in range(b)
            ]
            row_pend_r: list[torch.Tensor] = [
                new_raw_keys.new_empty((hk, 0, d)) for _ in range(b)
            ]
            row_pend_p: list[torch.LongTensor] = [
                torch.empty((0,), dtype=torch.long, device=device) for _ in range(b)
            ]
            # Migrate prior uniform completed blocks/pending tokens without unpacking
            if layer_idx in self._block_keys:
                prev_bk = self._block_keys.pop(layer_idx)
                prev_bp = self._block_positions.pop(layer_idx)
                self._block_valid.pop(layer_idx, None)
                self._block_state.pop(layer_idx, None)
                for bi in range(b):
                    row_blks[bi] = prev_bk[bi]
                    row_bpos[bi] = prev_bp[bi]
            if layer_idx in self._pending_raw:
                pr = self._pending_raw.pop(layer_idx)
                pp = self._pending_pos.pop(layer_idx)
                for bi in range(b):
                    row_pend_r[bi] = pr[bi]
                    row_pend_p[bi] = pp[bi]
            self._ragged[layer_idx] = {
                "blk_k": row_blks,
                "blk_p": row_bpos,
                "pend_r": row_pend_r,
                "pend_p": row_pend_p,
                "dirty": True,
            }

        st = self._ragged[layer_idx]
        valid_row = new_valid_mask & (new_positions >= 0)
        valid_counts = valid_row.sum(dim=1).tolist()
        raw_det = new_raw_keys.detach()
        pos_det = new_positions.detach()
        for bi in range(b):
            vcnt = int(valid_counts[bi])
            if vcnt == 0:
                continue
            if vcnt == tq:
                r_new = raw_det[bi]
                p_new = pos_det[bi]
            else:
                v_idx = torch.nonzero(valid_row[bi], as_tuple=False).squeeze(-1)
                r_new = raw_det[bi, :, v_idx, :]
                p_new = pos_det[bi, v_idx]
            buf_r = (
                torch.cat([st["pend_r"][bi], r_new], dim=1)
                if st["pend_r"][bi].shape[1] > 0
                else r_new
            )
            buf_p = (
                torch.cat([st["pend_p"][bi], p_new], dim=0)
                if st["pend_p"][bi].shape[0] > 0
                else p_new
            )
            n_new = buf_r.shape[1] // r
            used = n_new * r
            if n_new > 0:
                blk_slice = buf_r[:, :used, :].view(1, hk, n_new, r, d).to(torch.float32)
                if pre_pool_k_norm:
                    blk_slice = rms_normalize_no_weight(blk_slice, eps=rms_norm_eps)
                pooled = blk_slice.mean(dim=3).to(dtype)
                normed = k_norm(pooled) if k_norm is not None else pooled
                bpos_new = buf_p[0:used:r].unsqueeze(0)
                roped = (
                    apply_rope_from_positions(
                        normed, bpos_new, rope_theta, rotary_dim=rotary_dim
                    )
                    .squeeze(0)
                    .detach()
                )
                st["blk_k"][bi] = (
                    torch.cat([st["blk_k"][bi], roped], dim=1)
                    if st["blk_k"][bi].shape[1] > 0
                    else roped
                )
                st["blk_p"][bi] = (
                    torch.cat([st["blk_p"][bi], bpos_new.squeeze(0)], dim=0)
                    if st["blk_p"][bi].shape[0] > 0
                    else bpos_new.squeeze(0)
                )
                st["dirty"] = True
            st["pend_r"][bi] = buf_r[:, used:, :]
            st["pend_p"][bi] = buf_p[used:]

        if not st["dirty"] and layer_idx in self._block_keys:
            return (
                self._block_keys[layer_idx],
                self._block_positions[layer_idx],
                self._block_valid[layer_idx],
            )

        max_blks = max((int(x.shape[1]) for x in st["blk_k"]), default=0)
        if max_blks == 0:
            out_k = new_raw_keys.new_empty((b, hk, 0, d))
            out_pos = torch.empty((b, 0), dtype=torch.long, device=device)
            out_val = torch.empty((b, 0), dtype=torch.bool, device=device)
        else:
            out_k = new_raw_keys.new_zeros((b, hk, max_blks, d))
            out_pos = torch.full((b, max_blks), -1, dtype=torch.long, device=device)
            out_val = torch.zeros((b, max_blks), dtype=torch.bool, device=device)
            for bi in range(b):
                nb = int(st["blk_k"][bi].shape[1])
                if nb > 0:
                    out_k[bi, :, :nb, :] = st["blk_k"][bi]
                    out_pos[bi, :nb] = st["blk_p"][bi]
                    out_val[bi, :nb] = True
        self._block_keys[layer_idx] = out_k
        self._block_positions[layer_idx] = out_pos
        self._block_valid[layer_idx] = out_val
        st["dirty"] = False
        return out_k, out_pos, out_val

    def clear(self) -> None:
        self._keys.clear()
        self._block_keys.clear()
        self._block_positions.clear()
        self._block_valid.clear()
        self._block_state.clear()
        self._pending_raw.clear()
        self._pending_pos.clear()
        self._pending_buf.clear()
        self._pending_pos_buf.clear()
        self._pending_count.clear()
        self._ragged.clear()
        self._tokens_seen.clear()
        self._chunked_prefill_tk.clear()

    def memory_bytes(self) -> int:
        total = sum(int(t.numel() * t.element_size()) for t in self._keys.values())
        total += sum(int(t.numel() * t.element_size()) for t in self._block_keys.values())
        total += sum(int(t.numel() * t.element_size()) for t in self._pending_raw.values())
        return total


class TokenIndexer(nn.Module):
    """Independent DSA-style r=1 query/key/weight projections with ReLU multi-head aggregation."""

    def __init__(self, hidden_size: int, config: IndexerConfig) -> None:
        super().__init__()
        config.validate()
        self.hidden_size = int(hidden_size)
        self.config = config
        self.num_q_heads = config.num_q_heads
        self.num_k_heads = config.num_k_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_q_heads // self.num_k_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(self.hidden_size, self.num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_k_heads * self.head_dim, bias=False)
        self.w_proj = (
            nn.Linear(self.hidden_size, self.num_q_heads, bias=True)
            if config.use_head_weights
            else None
        )
        self.q_norm = (
            IndexerRMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.use_qk_norm else None
        )
        self.k_norm = (
            IndexerRMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.use_qk_norm else None
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.q_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=0.02)
        if self.w_proj is not None:
            nn.init.normal_(self.w_proj.weight, mean=0.0, std=0.02)
            if self.config.positive_head_weights:
                nn.init.constant_(self.w_proj.bias, math.log(math.e - 1.0))
            else:
                nn.init.ones_(self.w_proj.bias)

    def _cast_input(
        self, hidden_states: torch.Tensor, weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Cast hidden states to the owning projection's dtype (`q_proj` by default).

        An opt-in BF16 `IndexerBank` (Wave 1 Step 1c `J3-BF16`) can be fed FP32 or BF16 hidden
        states: both are cast cleanly to the projection weight dtype so no mixed-dtype matmul
        is attempted. FP32 banks are unaffected (`hidden_states.to(float32)` is a no-op view).
        """
        target = self.q_proj.weight if weight is None else weight
        target_dtype = target.dtype
        if hidden_states.dtype != target_dtype:
            return hidden_states.to(target_dtype)
        return hidden_states

    def project_q(
        self, hidden_states: torch.Tensor, positions: torch.LongTensor
    ) -> torch.Tensor:
        b, tq, _ = hidden_states.shape
        x = self._cast_input(hidden_states, self.q_proj.weight)
        q = self.q_proj(x).view(b, tq, self.num_q_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
        return apply_rope_from_positions(
            q, positions, self.config.rope_theta, rotary_dim=self.config.rotary_dim
        )

    def project_k_raw(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project hidden states `[B, Tk, hidden]` -> pre-norm, pre-RoPE `[B, Hk, Tk, D]`.

        The result keeps the `k_proj` weight dtype, so a BF16 bank stores BF16 Indexer keys
        (the compressed block cache then halves in bytes) while norm/RoPE/score math stays FP32.
        """
        b, tk, _ = hidden_states.shape
        x = self._cast_input(hidden_states, self.k_proj.weight)
        return self.k_proj(x).view(b, tk, self.num_k_heads, self.head_dim).transpose(1, 2)

    def finalize_k(
        self, raw_k: torch.Tensor, positions: torch.LongTensor
    ) -> torch.Tensor:
        """Apply optional RMSNorm and RoPE at logical `positions` `[B, Tk]`."""
        k = self.k_norm(raw_k) if self.k_norm is not None else raw_k
        return apply_rope_from_positions(
            k, positions, self.config.rope_theta, rotary_dim=self.config.rotary_dim
        )

    def project_k(
        self, hidden_states: torch.Tensor, positions: torch.LongTensor
    ) -> torch.Tensor:
        return self.finalize_k(self.project_k_raw(hidden_states), positions)

    def project_w(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self.w_proj is None:
            return None
        x = self._cast_input(hidden_states, self.w_proj.weight)
        if self.config.positive_head_weights:
            x_norm = rms_normalize_no_weight(x, eps=self.config.rms_norm_eps)
            raw_w = self.w_proj(x_norm).transpose(1, 2).to(torch.float32)
            return F.softplus(raw_w)
        return self.w_proj(x).transpose(1, 2).to(torch.float32)  # [B, Hq, Tq]

    def _can_dispatch_triton_decode_score(
        self,
        q_idx: torch.Tensor,
        k_idx: torch.Tensor,
        w_idx: torch.Tensor | None = None,
    ) -> bool:
        """Wave 1 Step 1e (Candidate A1) eligibility guard for the Triton Score kernel.

        The kernel replaces the PyTorch FP32 matmul/ReLU/weighted-sum chain for a
        `B=1, Tq=1, Hk=1` single-token Decode step. It builds no autograd graph
        and does not implement autocast's lower-precision matmul.
        """
        if torch.is_grad_enabled():
            return False
        if (
            q_idx.requires_grad
            or k_idx.requires_grad
            or (w_idx is not None and w_idx.requires_grad)
        ):
            return False
        if not (q_idx.is_cuda and k_idx.is_cuda):
            return False
        if torch.is_autocast_enabled("cuda"):
            return False
        if q_idx.dtype not in (torch.float32, torch.bfloat16):
            return False
        if k_idx.dtype not in (torch.float32, torch.bfloat16):
            return False
        if q_idx.ndim != 4 or k_idx.ndim != 4:
            return False
        b, _hq, tq, d = q_idx.shape
        if b != 1 or tq != 1 or int(k_idx.shape[0]) != 1 or int(k_idx.shape[1]) != 1:
            return False
        if int(k_idx.shape[3]) != int(d):
            return False
        if not (1 <= int(self.num_q_heads) <= 16):
            return False
        if not (1 <= int(d) <= 256):
            return False
        # Checked last so CPU inference / training never pays for the kernel availability
        # probe, which queries the Triton/runtime state.
        if triton_indexer_score_decode is None or not triton_indexer_score_available():
            return False
        return True

    def score_from_qk(
        self,
        q_idx: torch.Tensor,
        k_idx: torch.Tensor,
        w_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute FP32 ReLU-aggregated Indexer relevance scores [B, Tq, Tk]."""
        if self._can_dispatch_triton_decode_score(q_idx, k_idx, w_idx):
            # Wave 1 Step 1e: single-token Decode scores all `Tk` keys in one fused kernel
            # (cast + matmul + ReLU + head-weight reduction), skipping the FP32 cast of the
            # whole `[B, Hk, Tk, D]` key tensor. `cand_slots=None` means "score every key".
            return triton_indexer_score_decode(  # type: ignore[misc]
                q_idx, k_idx, w_idx, scaling=self.scaling, cand_slots=None
            )
        if self.n_rep > 1:
            # Wave 1 Step 1d: view the GQA-expanded query as [B, Hkv, n_rep*Tq, D] and
            # matmul straight against [B, Hkv, D, Tk] instead of materializing a
            # `k_idx.expand(...).reshape(...)` copy of shape [B, Hq, Tk, D] (same head/
            # position grouping: q head = hkv * n_rep + rep). Results are reshaped back
            # to [B, Hq, Tq, Tk] without any further copy.
            b, hkv, tk, d = k_idx.shape
            tq = int(q_idx.shape[2])
            q_grp = q_idx.to(torch.float32).reshape(b, hkv, self.n_rep * tq, d)
            dots = torch.matmul(q_grp, k_idx.to(torch.float32).transpose(-1, -2))
            dots = dots.reshape(b, self.num_q_heads, tq, tk)
        else:
            dots = torch.matmul(
                q_idx.to(torch.float32), k_idx.transpose(2, 3).to(torch.float32)
            )
        relu_dots = F.relu(dots * self.scaling)
        if w_idx is not None:
            return (relu_dots * w_idx.to(torch.float32).unsqueeze(-1)).sum(dim=1)
        return relu_dots.sum(dim=1)

    def score_chunk(
        self,
        hidden_q: torch.Tensor,
        q_pos: torch.LongTensor,
        k_idx_all: torch.Tensor,
    ) -> torch.Tensor:
        """Score query chunk [B, Tq_c, hidden] against cached keys [B, Hk, Tk, d_idx]."""
        q_idx = self.project_q(hidden_q, q_pos)
        w_idx = self.project_w(hidden_q)
        return self.score_from_qk(q_idx, k_idx_all, w_idx)

    def score_candidates(
        self,
        hidden_q: torch.Tensor,
        q_pos: torch.LongTensor,
        k_idx_all: torch.Tensor,
        cand_slot_idx: torch.LongTensor,
    ) -> torch.Tensor:
        """Score query chunk [B, Tq_c, hidden] strictly on gathered block slots [B, Tq_c, M]."""
        b, tq_c, m = cand_slot_idx.shape
        if m == 0 or k_idx_all.shape[2] == 0:
            return torch.zeros((b, tq_c, m), dtype=torch.float32, device=hidden_q.device)

        q_idx = self.project_q(hidden_q, q_pos)
        w_idx = self.project_w(hidden_q)

        if (
            cand_slot_idx.is_cuda
            and cand_slot_idx.device == k_idx_all.device
            and self._can_dispatch_triton_decode_score(q_idx, k_idx_all, w_idx)
        ):
            # Wave 1 Step 1e: one fused kernel gathers the `M` candidate keys, casts to FP32,
            # scores and reduces over heads. `cand_slot_idx` keeps its PyTorch padding
            # semantics (`-1` selects block 0 here, because the reference below clamps with
            # `clamp_min(0)`), so the kernel must clamp negative slots the same way.
            return triton_indexer_score_decode(  # type: ignore[misc]
                q_idx,
                k_idx_all,
                w_idx,
                scaling=self.scaling,
                cand_slots=cand_slot_idx,
            )

        q_idx = q_idx.to(torch.float32)

        hk = k_idx_all.shape[1]
        d = k_idx_all.shape[3]
        if b == 1 and tq_c == 1 and hk == 1:
            # Wave 1 Step 1d single-token Decode: index-select the `[M, D]` candidate keys
            # from the `[Tk, D]` key matrix and run one direct `[Hq, D] @ [D, M]` matmul,
            # avoiding the 5D view/expand/gather/permute/reshape chain.
            #
            # Wave 1 Step 1e: gather the `M` candidate keys *before* casting to FP32 on
            # inference/forward-only paths. A candidate set is typically far smaller than the
            # full `Tk` key matrix, so the old order (`k_idx_all[0, 0].to(float32)` then
            # `index_select`) materialized an `[Tk, D]` FP32 copy. bf16 -> fp32 is exact, so
            # gathering first is bit-identical in the forward pass.
            slots = cand_slot_idx[0, 0].to(device=k_idx_all.device).clamp_min(0)
            if (
                torch.is_grad_enabled()
                and k_idx_all.requires_grad
                and k_idx_all.dtype != torch.float32
            ):
                # Training-autograd parity is stricter than the forward memory optimization:
                # the accepted path gathered from the FP32 cast, so `index_select` backward
                # scatter-accumulated duplicate/padded slots in FP32 before casting the dense
                # gradient back to the key dtype. Gathering first would accumulate those
                # contributions in BF16/FP16/FP64 instead. Keep the legacy order only when
                # the key tensor is actually part of an autograd graph.
                k_cand = torch.index_select(k_idx_all[0, 0].to(torch.float32), 0, slots)
            else:
                k_cand = torch.index_select(k_idx_all[0, 0], 0, slots).to(torch.float32)
            dots = torch.matmul(q_idx[0, :, 0, :], k_cand.transpose(0, 1))
            dots = dots.unsqueeze(0).unsqueeze(0)
        else:
            idx_exp = cand_slot_idx.clamp_min(0).view(b, 1, tq_c * m, 1).expand(b, hk, tq_c * m, d)
            k_cand = (
                torch.gather(k_idx_all, dim=2, index=idx_exp)
                .to(torch.float32)
                .view(b, hk, tq_c, m, d)
                .permute(0, 2, 1, 3, 4)
            )  # [B, Tq_c, Hk, M, D]

            q_grp = q_idx.permute(0, 2, 1, 3).reshape(b, tq_c, hk, self.n_rep, d)
            dots = torch.matmul(q_grp, k_cand.transpose(-1, -2)).reshape(
                b, tq_c, self.num_q_heads, m
            )
        relu_dots = F.relu(dots * self.scaling)
        if w_idx is not None:
            w_exp = w_idx.permute(0, 2, 1).to(torch.float32).unsqueeze(-1)
            return (relu_dots * w_exp).sum(dim=2)
        return relu_dots.sum(dim=2)


class IndexerBank(nn.Module):
    """Per-layer collection of TokenIndexers instantiated dynamically from ModelSpec."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_layers: int,
        config: IndexerConfig,
        sparse_layers: Iterable[int] | None = None,
    ) -> None:
        super().__init__()
        config.validate()
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.config = config
        if sparse_layers is None:
            layers = list(range(self.num_layers))
        else:
            layers = sorted({int(i) for i in sparse_layers})
        for idx in layers:
            if idx < 0 or idx >= self.num_layers:
                raise ValueError(f"sparse layer index {idx} out of range [0, {self.num_layers})")
        self._sparse_layers = layers
        self._sparse_set = frozenset(layers)
        self.layers = nn.ModuleDict({str(i): TokenIndexer(self.hidden_size, config) for i in layers})

    @classmethod
    def from_model_spec(
        cls,
        spec: ModelSpec,
        config: IndexerConfig,
        sparse_layers: Iterable[int] | None = None,
    ) -> IndexerBank:
        """Instantiate an IndexerBank purely from dynamic ModelSpec (no hardcoded constants)."""
        effective_cfg = IndexerConfig(
            num_q_heads=config.num_q_heads,
            num_k_heads=config.num_k_heads,
            head_dim=config.head_dim,
            use_head_weights=config.use_head_weights,
            positive_head_weights=config.positive_head_weights,
            use_qk_norm=config.use_qk_norm,
            rope_theta=float(spec.rope_theta) if spec.rope_theta is not None else config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            block_size=config.block_size,
            teacher_pool=config.teacher_pool,
            block_rope_position=config.block_rope_position,
            partial_rotary_factor=config.partial_rotary_factor,
            pre_pool_k_norm=config.pre_pool_k_norm,
        )
        return cls(
            hidden_size=spec.hidden_size,
            num_layers=spec.num_layers,
            config=effective_cfg,
            sparse_layers=sparse_layers,
        )

    @property
    def layer_indices(self) -> list[int]:
        return list(self._sparse_layers)

    def has_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._sparse_set

    def get_layer(self, layer_idx: int) -> TokenIndexer:
        return self.layers[str(int(layer_idx))]  # type: ignore[return-value]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def kv_bytes_per_token(self, dtype: torch.dtype = torch.bfloat16) -> int | float:
        elem_size = torch.tensor([], dtype=dtype).element_size()
        raw_bytes = len(self._sparse_layers) * self.config.num_k_heads * self.config.head_dim * elem_size
        r = max(1, int(self.config.block_size))
        if raw_bytes % r == 0:
            return raw_bytes // r
        return raw_bytes / r

    def save_checkpoint(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "config": asdict(self.config),
            "sparse_layers": self._sparse_layers,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls, path: Path, map_location: str | torch.device = "cpu"
    ) -> tuple[IndexerBank, dict[str, Any]]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        cfg_dict = dict(payload["config"])
        cfg_dict.setdefault("positive_head_weights", False)
        cfg_dict.setdefault("teacher_pool", "sum")
        cfg_dict.setdefault("block_rope_position", "start")
        cfg_dict.setdefault("partial_rotary_factor", 1.0)
        cfg_dict.setdefault("pre_pool_k_norm", False)
        cfg = IndexerConfig(**cfg_dict)
        bank = cls(
            hidden_size=int(payload["hidden_size"]),
            num_layers=int(payload["num_layers"]),
            config=cfg,
            sparse_layers=payload["sparse_layers"],
        )
        bank.load_state_dict(payload["state_dict"])
        return bank, dict(payload.get("metadata", {}))


def compute_indexer_kl_loss(
    indexer_scores: torch.Tensor,
    teacher_probs: torch.Tensor,
    effective_mask: torch.BoolTensor,
) -> tuple[torch.Tensor, int]:
    """Compute NaN-free FP32 KL(teacher || softmax(indexer_scores)) sum and active row count.

    Rows with fewer than 2 valid candidate keys are excluded from the KL objective (they have
    zero information to rank or softmax entropy == 0). All-invalid rows are masked safely
    before log_softmax so backward gradients never contain NaN.
    """
    num_valid = effective_mask.sum(dim=-1)  # [B, Tq_c]
    active_rows = num_valid >= 2
    active_count = int(active_rows.sum().item())
    if active_count == 0:
        return (indexer_scores.to(torch.float32) * 0.0).sum(), 0

    scores_fp32 = indexer_scores.to(torch.float32)
    masked_logits = scores_fp32.masked_fill(~effective_mask, float("-inf"))
    # Replace completely empty rows before log_softmax so gradients remain zero rather than NaN.
    safe_logits = torch.where(active_rows.unsqueeze(-1), masked_logits, torch.zeros_like(masked_logits))
    log_q = F.log_softmax(safe_logits, dim=-1)
    safe_log_q = torch.where(effective_mask & active_rows.unsqueeze(-1), log_q, 0.0)

    p_raw = teacher_probs.detach().to(torch.float32).masked_fill(~effective_mask, 0.0)
    p_sum = p_raw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    safe_p = torch.where(effective_mask & active_rows.unsqueeze(-1), p_raw / p_sum, 0.0)
    p_log_p = torch.where(safe_p > 0.0, safe_p * torch.log(safe_p.clamp_min(1e-12)), 0.0)

    row_kl = (p_log_p - safe_p * safe_log_q).sum(dim=-1)
    kl_sum = torch.where(active_rows, row_kl, torch.zeros_like(row_kl)).sum()
    return kl_sum, active_count
