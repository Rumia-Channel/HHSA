"""Fused single-token Decode attention over a resident KIVI cache (Candidate E3 + A1).

`hhsa.cache.quantized_kv_cache` stores a KIVI history in four regions per layer: a
full-precision sink, per-channel-quantized Keys with per-token-quantized Values, and an
unquantized residual tail. `hhsa.cache.hf_kivi_cache.sparse_attention_from_kivi_slots` is the
exact PyTorch reference over that layout: it gathers the selected slots through Candidate E3
(`gather_dequantize_slots`), materializes `[B, Hkv, Tq, Ksel, D]` K/V tensors, repeats K/V
across the GQA groups and runs two matmuls plus an FP32 softmax. For one-token Decode that is
a chain of many small kernels plus two `Ksel`-sized intermediates per layer and per step.

This module fuses the whole chain into **one** Triton kernel that reads the layer's resident
KIVI tensors directly::

    out[0, h, 0, :] = sum_j p_j * V[slot_j]        p = softmax_j(scale * dot(q_h, K[slot_j]))

with, per selected physical slot,

    K = fp32_dequant(payload, scale, zero_point) -> stored dtype -> query dtype
    p = FP32 online softmax over the valid slots (exactly zero for an all-padding row)

No `[B, Hkv, Tq, Ksel, D]` gathered tensor is materialized and neither `dequantize_full` nor
`gather_dequantize_slots` is ever called.

Physical offsets (must match `HHSAKiviCache.gather_dequantize_slots`)
--------------------------------------------------------------------
Let `sink = num_sink`, `nq = num_quantized`, `T = num_tokens`, `G = group_size` and
`rel = slot - sink` for a slot inside the quantized region.

* **Keys** (`key_bits` 8 or 4), per channel and per *time group*:
  `group = rel // G`, `offset = rel % G`.
  The INT8 payload `[B, Hkv, Ng, G, Dk]` stores one value per entry, so the element index is
  `group * stride_g + offset * stride_o`; `scale`/`zero_point` are `[B, Hkv, Ng, 1, Dk]` and
  are indexed by `group` only.
  The INT4 payload `[B, Hkv, Ng, G/2, Dk]` packs two **time-adjacent** values per byte, so the
  element index is `group * stride_g + (offset // 2) * stride_o` and the nibble lane is
  `offset % 2` (even lane = low nibble), exactly like `quantize_kv_per_channel`.
* **Values** (`value_bits` 8 or 4), per token:
  the INT8 payload `[B, Hkv, nq, Dv]` is *signed* with one symmetric scale per token
  (`[B, Hkv, nq, 1]`) -> `code * scale`.
  The INT4 payload `[B, Hkv, nq, Dv/Vg, Vg/2]` (`Vg = group_size`) packs two
  **head-dim-adjacent** values per byte: for head lane `d`, `j = d // Vg`, `lane = d % Vg`,
  byte `j * stride_g + (lane // 2) * stride_o`, with asymmetric `scale`/`zero_point` of shape
  `[B, Hkv, nq, Dv/Vg]` -> `code * scale + zero_point`.

Same rounding order as the reference
------------------------------------
`gather_dequantize_slots` dequantizes in FP32, casts to the stored dtype, and
`sparse_attention_from_kivi_slots` casts that to the query dtype, rounds each `Q@K` dot to the
query dtype, multiplies by the scalar scale and rounds again, runs softmax in FP32, rounds the
probabilities to the query dtype, and finally rounds the output to the query dtype. The kernel
reproduces that order (`CACHE_FP32` records whether the stored dtype is FP32 or BF16), so FP32
parity is limited only by summation order and BF16 parity by the reference's own rounding.
The `P@V` reduction accumulates unrounded FP32 probabilities (online softmax), which is at
least as accurate as the reference's per-row rounded probabilities.

Padding and empty rows
----------------------
Every negative slot is padding: the load is redirected to slot 0 and the contribution is
masked out before the softmax (`-inf` score, `0` probability, `0` value). A row whose slots are
all padding therefore keeps `total == 0`, so the output is exactly zero (never NaN).
Non-negative slots `>= num_tokens` are treated as padding too; the kernel never reads them.
Because the reference would raise for such a slot, callers must prevalidate them (the
`Phase5ReuseBackend` fast Decode path already certifies unique, in-range slots).

CDNA3 / gfx942 (MI300X) notes
-----------------------------
* `GROUP = n_rep` (one program serves every query head of one KV head) only while
  `n_rep <= 2` and the widest head dim is `<= 128`; past that the extra accumulators and the
  doubled `[BLOCK_K, D]` tile registers would spill. `GROUP = 1` otherwise.
* `BLOCK_K = min(64, next_power_of_2(Ksel))`: a 64-slot tile keeps the Key reduction inside
  one wavefront and matches the A1 Decode tile choice.
* The only 2-D intermediates are the K tile and the V tile of the current slot block; the V
  tile is materialized only after the head scores have been reduced, and every reduction is
  one-dimensional.
* All slot/head/dim offsets are `int64`, so a cache larger than `2**31` elements stays
  addressable. `num_stages=1` because no `tl.dot` pipeline exists to stage through LDS, and
  the kernel reads strides from the tensors, so transposed/permuted layouts load correctly.

Scope
-----
Single batch and single query token (`B == 1, Tq == 1`), `unique_slots=True`, FP32/BF16
queries with `1 <= Dk, Dv <= 256`, `Hq % Hkv == 0`, inference only (no autograd graph), and
storage in the KIVI layout above. Every other case must keep using
`sparse_attention_from_kivi_slots`. The module is stateless: it defines no `nn.Module`,
parameter, buffer or module attribute, so no checkpoint is affected.

Fast Decode plan (opt-in, Phase 8A)
-----------------------------------
`_prepare_decode_plan(..., fast_plan=True)` reads one `HHSAKiviCache.layer_decode_view`
(direct tensor references plus Python-int lengths) instead of formatting a
`{f"layer{lid}.<name>": tensor}` dict through `live_tensors`, so a per-token plan allocates
no key strings and performs no device synchronization. Both planners end in
`_build_decode_plan` and produce the same plan for the same cache state; `fast_plan`
defaults to `False`, which keeps the validated Phase 0-7 path unchanged.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - triton is optional on non-GPU platforms
    TRITON_AVAILABLE = False

if TYPE_CHECKING:  # pragma: no cover - typing only; the runtime import is lazy (cycle)
    from hhsa.cache.hf_kivi_cache import HHSAKiviCache

__all__ = [
    "KIVI_SPARSE_BLOCK_K",
    "KiviSparseDecodePlan",
    "TRITON_AVAILABLE",
    "triton_kivi_sparse_attention",
    "triton_kivi_sparse_available",
]

#: Fused Decode Key tile, matching the A1 Decode scoring tile.
KIVI_SPARSE_BLOCK_K: int = 64
_MAX_HEAD_DIM: int = 256
#: Widest head dim that still allows one program to serve every head of a KV group.
_GROUPED_MAX_HEAD_DIM: int = 128
_SCORE_DTYPES = (torch.float32, torch.bfloat16)
_SLOT_DTYPES = (torch.int32, torch.int64)

#: Layout names of the per-layer tensors the kernel reads (see the module docstring).
_LAYER_TENSOR_NAMES: tuple[str, ...] = (
    "sink_k",
    "sink_v",
    "residual_k",
    "residual_v",
    "k_quant.payload",
    "k_quant.scale",
    "k_quant.zero_point",
    "v_quant.payload",
    "v_quant.scale",
    "v_quant.zero_point",
)


if TRITON_AVAILABLE:

    @triton.jit
    def _kivi_sparse_attn_decode_kernel(
        Q,  # [1, Hq, 1, Dk]
        SINK_K, SINK_V,  # [1, Hkv, S, Dk] / [1, Hkv, S, Dv], unused if not HAS_SINK
        KQ_P, KQ_S, KQ_Z,  # [1, Hkv, Ng, G or G/2, Dk] / [1, Hkv, Ng, 1, Dk] x2
        VQ_P, VQ_S, VQ_Z,  # [1, Hkv, nq, ...] payload / scale / zero point
        RES_K, RES_V,  # [1, Hkv, R, Dk] / [1, Hkv, R, Dv], unused if not HAS_RES
        SEL,  # [1, 1, Ksel] int32/int64 physical slots
        OUT,  # [1, Hq, 1, Dv]
        sqh, sqd,
        skh, sks, skd,
        svh, svs, svd,
        kqh, kqg, kqo, kqd,
        kqsh, kqsg, kqsd,
        kqzh, kqzg, kqzd,
        vqh, vqt, vqd, vqg, vqo,
        vqsh, vqst, vqsg,
        vqzh, vqzt, vqzg,
        rkh, rkt, rkd,
        rvh, rvt, rvd,
        ssel, soh, sod,
        n_rep, sink_len, quant_len, total, ksel, scale,
        GROUP: tl.constexpr,
        KEY_BITS: tl.constexpr,
        VAL_BITS: tl.constexpr,
        HAS_SINK: tl.constexpr,
        HAS_QUANT: tl.constexpr,
        HAS_RES: tl.constexpr,
        K_GROUP_SIZE: tl.constexpr,
        V_GROUP_SIZE: tl.constexpr,
        D: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        BLOCK_K: tl.constexpr,
        CACHE_FP32: tl.constexpr,
    ):
        """One Decode token, `GROUP` query heads of one KV head, one physical slot set."""
        # On a GPU `tl.program_id` is a scalar while the Triton CPU interpreter returns a
        # one-element block; reducing that block along its only axis normalizes both to a
        # scalar, so every derived index has the same rank in either execution mode.
        pid = tl.sum(tl.zeros([1], dtype=tl.int32) + tl.program_id(0), axis=0)
        # `GROUP <= n_rep` when `GROUP > 1`, so every head of this program reads the same K/V.
        h0 = pid * GROUP
        hkv = h0.to(tl.int64) // n_rep

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        v_offs = tl.arange(0, BLOCK_DV).to(tl.int64)
        d_mask = d_offs < D
        v_mask = v_offs < DV

        queries = ()
        maxima = ()
        totals = ()
        accs = ()
        for g in tl.static_range(GROUP):
            q_ptr = Q + (h0 + g).to(tl.int64) * sqh + d_offs * sqd
            queries += (tl.load(q_ptr, mask=d_mask, other=0.0),)
            maxima += (tl.full((), float("-inf"), tl.float32),)
            totals += (tl.full((), 0.0, tl.float32),)
            accs += (tl.zeros([BLOCK_DV], dtype=tl.float32),)

        for k0 in range(0, ksel, BLOCK_K):
            slot_offs = k0 + tl.arange(0, BLOCK_K)
            in_range = slot_offs < ksel
            slot = tl.load(
                SEL + slot_offs.to(tl.int64) * ssel, mask=in_range, other=-1
            ).to(tl.int64)
            valid = in_range & (slot >= 0) & (slot < total)
            # Redirect padding to slot 0 so no load ever leaves the tensor.
            slot = tl.where(valid, slot, 0)

            k_vals = tl.zeros([BLOCK_K, BLOCK_D], dtype=tl.float32)
            v_vals = tl.zeros([BLOCK_K, BLOCK_DV], dtype=tl.float32)

            if HAS_SINK:
                in_sink = valid & (slot < sink_len)
                sink_idx = tl.where(in_sink, slot, 0)
                sink_row = in_sink[:, None]
                k_ptr = SINK_K + hkv * skh + sink_idx[:, None] * sks + d_offs[None, :] * skd
                sink_k = tl.load(k_ptr, mask=sink_row & d_mask[None, :], other=0.0)
                k_vals = tl.where(sink_row, sink_k.to(tl.float32), k_vals)
                v_ptr = SINK_V + hkv * svh + sink_idx[:, None] * svs + v_offs[None, :] * svd
                sink_v = tl.load(v_ptr, mask=sink_row & v_mask[None, :], other=0.0)
                v_vals = tl.where(sink_row, sink_v.to(tl.float32), v_vals)

            if HAS_QUANT:
                rel = slot - sink_len
                in_quant = valid & (rel >= 0) & (rel < quant_len)
                rel_safe = tl.where(in_quant, rel, 0)
                quant_row = in_quant[:, None]

                # --- Keys: per-channel dequantization inside a time group -------------
                k_group = rel_safe // K_GROUP_SIZE
                k_off = rel_safe % K_GROUP_SIZE
                if KEY_BITS == 8:
                    k_index = k_group * kqg + k_off * kqo
                else:
                    k_index = k_group * kqg + (k_off // 2) * kqo
                kp_ptr = KQ_P + hkv * kqh + k_index[:, None] + d_offs[None, :] * kqd
                k_packed = tl.load(kp_ptr, mask=quant_row & d_mask[None, :], other=0)
                if KEY_BITS == 8:
                    k_code = k_packed.to(tl.float32)
                else:
                    k_lane = (k_off % 2)[:, None]
                    k_low = (k_packed & 0x0F).to(tl.float32)
                    k_high = ((k_packed >> 4) & 0x0F).to(tl.float32)
                    k_code = tl.where(k_lane == 0, k_low, k_high)
                k_sc_ptr = (
                    KQ_S + hkv * kqsh + k_group[:, None] * kqsg + d_offs[None, :] * kqsd
                )
                k_scale = tl.load(
                    k_sc_ptr, mask=quant_row & d_mask[None, :], other=0.0
                ).to(tl.float32)
                k_zp_ptr = (
                    KQ_Z + hkv * kqzh + k_group[:, None] * kqzg + d_offs[None, :] * kqzd
                )
                k_zero = tl.load(
                    k_zp_ptr, mask=quant_row & d_mask[None, :], other=0.0
                ).to(tl.float32)
                k_deq = k_code * k_scale + k_zero
                k_vals = tl.where(quant_row, k_deq, k_vals)

                # --- Values: per-token dequantization ---------------------------------
                if VAL_BITS == 8:
                    vp_ptr = (
                        VQ_P + hkv * vqh + rel_safe[:, None] * vqt + v_offs[None, :] * vqd
                    )
                    v_packed = tl.load(vp_ptr, mask=quant_row & v_mask[None, :], other=0)
                    v_sc_ptr = VQ_S + hkv * vqsh + rel_safe * vqst
                    v_scale = tl.load(v_sc_ptr, mask=in_quant, other=0.0).to(tl.float32)
                    v_deq = v_packed.to(tl.float32) * v_scale[:, None]
                else:
                    v_group = v_offs // V_GROUP_SIZE
                    v_lane = v_offs % V_GROUP_SIZE
                    vp_ptr = (
                        VQ_P
                        + hkv * vqh
                        + rel_safe[:, None] * vqt
                        + v_group[None, :] * vqg
                        + (v_lane[None, :] // 2) * vqo
                    )
                    v_packed = tl.load(vp_ptr, mask=quant_row & v_mask[None, :], other=0)
                    v_low = (v_packed & 0x0F).to(tl.float32)
                    v_high = ((v_packed >> 4) & 0x0F).to(tl.float32)
                    v_code = tl.where((v_lane[None, :] % 2) == 0, v_low, v_high)
                    v_sc_ptr = (
                        VQ_S
                        + hkv * vqsh
                        + rel_safe[:, None] * vqst
                        + v_group[None, :] * vqsg
                    )
                    v_scale = tl.load(
                        v_sc_ptr, mask=quant_row & v_mask[None, :], other=0.0
                    ).to(tl.float32)
                    v_zp_ptr = (
                        VQ_Z
                        + hkv * vqzh
                        + rel_safe[:, None] * vqzt
                        + v_group[None, :] * vqzg
                    )
                    v_zero = tl.load(
                        v_zp_ptr, mask=quant_row & v_mask[None, :], other=0.0
                    ).to(tl.float32)
                    v_deq = v_code * v_scale + v_zero
                v_vals = tl.where(quant_row, v_deq, v_vals)

            if HAS_RES:
                rel = slot - (sink_len + quant_len)
                in_res = valid & (rel >= 0)
                res_idx = tl.where(in_res, rel, 0)
                res_row = in_res[:, None]
                k_ptr = RES_K + hkv * rkh + res_idx[:, None] * rkt + d_offs[None, :] * rkd
                res_k = tl.load(k_ptr, mask=res_row & d_mask[None, :], other=0.0)
                k_vals = tl.where(res_row, res_k.to(tl.float32), k_vals)
                v_ptr = RES_V + hkv * rvh + res_idx[:, None] * rvt + v_offs[None, :] * rvd
                res_v = tl.load(v_ptr, mask=res_row & v_mask[None, :], other=0.0)
                v_vals = tl.where(res_row, res_v.to(tl.float32), v_vals)

            # The reference rounds the dequantized values to the stored dtype (exact for the
            # sink/residual tiles) and then to the query dtype before both matmuls.
            if not CACHE_FP32:
                k_vals = k_vals.to(tl.bfloat16).to(tl.float32)
                v_vals = v_vals.to(tl.bfloat16).to(tl.float32)
            k_tile = k_vals.to(Q.dtype.element_ty).to(tl.float32)
            v_tile = v_vals.to(Q.dtype.element_ty).to(tl.float32)

            next_maxima = ()
            next_totals = ()
            next_accs = ()
            for g in tl.static_range(GROUP):
                dot = tl.sum(k_tile * queries[g][None, :], axis=1)
                scores = (
                    (dot.to(Q.dtype.element_ty).to(tl.float32) * scale)
                    .to(Q.dtype.element_ty)
                    .to(tl.float32)
                )
                scores = tl.where(valid, scores, float("-inf"))
                m_new = tl.maximum(maxima[g], tl.max(scores, axis=0))
                # An all-padding tile must not evaluate exp(-inf - -inf).
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(maxima[g] - m_safe))
                p = tl.exp(scores - m_safe)
                next_maxima += (m_new,)
                next_totals += (totals[g] * alpha + tl.sum(p, axis=0),)
                next_accs += (accs[g] * alpha + tl.sum(p[:, None] * v_tile, axis=0),)
            maxima, totals, accs = next_maxima, next_totals, next_accs

        for g in tl.static_range(GROUP):
            out = accs[g] / tl.where(totals[g] > 0.0, totals[g], 1.0)
            o_ptr = OUT + (h0 + g).to(tl.int64) * soh + v_offs * sod
            tl.store(o_ptr, out.to(OUT.dtype.element_ty), mask=v_mask)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _next_power_of_two(value: int) -> int:
    """Smallest power of two `>= value` (at least 1), so `tl.arange(0, n)` stays legal."""
    return 1 << (max(1, int(value)) - 1).bit_length()


def _resolve_block_k(ksel: int) -> int:
    """`min(KIVI_SPARSE_BLOCK_K, next_power_of_2(Ksel))`, matching the A1 Decode tile."""
    return min(KIVI_SPARSE_BLOCK_K, _next_power_of_two(ksel))


def _resolve_group(n_rep: int, dk: int, dv: int) -> int:
    """Heads per program: the whole GQA group only while it stays register-cheap."""
    if n_rep <= 2 and max(int(dk), int(dv)) <= _GROUPED_MAX_HEAD_DIM:
        return max(1, int(n_rep))
    return 1


def _resolve_num_warps(block_k: int, block_d: int, block_dv: int) -> int:
    """Keep the widest tile at roughly 64 FP32 registers per thread (CDNA3 budget)."""
    elements = max(1, int(block_k) * max(int(block_d), int(block_dv)))
    return min(8, max(2, elements // 2048))


def _kivi_cache_type() -> type:
    """Resolve `HHSAKiviCache` lazily: `hhsa.cache.hf_kivi_cache` imports this module."""
    from hhsa.cache.hf_kivi_cache import HHSAKiviCache

    return HHSAKiviCache


def _layer_tensors(
    kivi_cache: "HHSAKiviCache", layer_idx: int
) -> dict[str, torch.Tensor | None]:
    """Snapshot the layer's live KIVI tensors by layout name (`None` when absent)."""
    live = kivi_cache.live_tensors(int(layer_idx))
    prefix = f"layer{int(layer_idx)}."
    return {name: live.get(prefix + name) for name in _LAYER_TENSOR_NAMES}


def _require_tensor(name: str, value: Any) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


# ---------------------------------------------------------------------------
# Launch plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KiviSparseDecodePlan:
    """Immutable launch description for one fused KIVI Decode call.

    Built by `_prepare_decode_plan` (validation plus argument assembly, no device API and no
    host synchronization) and consumed by `_launch_decode_plan`. Keeping the two halves apart
    is what lets the Triton CPU interpreter tests exercise the production code path.
    """

    out: torch.Tensor
    device: torch.device
    args: tuple[Any, ...]
    constexprs: dict[str, Any]
    grid: tuple[int, ...]
    num_warps: int
    num_stages: int
    ksel: int
    total: int
    dk: int
    dv: int
    hkv: int
    n_rep: int
    group: int
    block_k: int
    sink_len: int
    quant_len: int
    res_len: int
    key_bits: int
    value_bits: int

    @property
    def is_empty(self) -> bool:
        """No slot to read or no cached token: the zero output is already final."""
        return self.ksel == 0 or self.total == 0


def _strided(tensor: torch.Tensor | None, index: int) -> int:
    """`tensor.stride(index)`, or 0 for an absent (unused) region."""
    return 0 if tensor is None else int(tensor.stride(index))


def _check_region(
    layer_idx: int,
    name: str,
    length: int,
    k_tensor: torch.Tensor | None,
    v_tensor: torch.Tensor | None,
) -> None:
    """The presence of a region's K/V tensors must agree with its token count."""
    if (k_tensor is None) != (v_tensor is None):
        raise RuntimeError(
            f"inconsistent KIVI {name} storage for layer {layer_idx}: only one of "
            f"{name}_k/{name}_v is present"
        )
    if (length > 0) != (k_tensor is not None):
        state = "present" if k_tensor is not None else "absent"
        raise RuntimeError(
            f"inconsistent KIVI {name} storage for layer {layer_idx}: "
            f"{name} tokens={length}, tensors={state}"
        )


def _build_decode_plan(
    query: torch.Tensor,
    sel_slots: torch.Tensor,
    scale: float,
    *,
    sink_k: torch.Tensor | None,
    sink_v: torch.Tensor | None,
    kq_p: torch.Tensor | None,
    kq_s: torch.Tensor | None,
    kq_z: torch.Tensor | None,
    vq_p: torch.Tensor | None,
    vq_s: torch.Tensor | None,
    vq_z: torch.Tensor | None,
    res_k: torch.Tensor | None,
    res_v: torch.Tensor | None,
    sink_len: int,
    quant_len: int,
    res_len: int,
    total: int,
    ksel: int,
    hq: int,
    hkv: int,
    n_rep: int,
    dk: int,
    dv: int,
    key_bits: int,
    value_bits: int,
    group_size: int,
    cache_fp32: bool,
) -> KiviSparseDecodePlan:
    """Assemble a launch plan from validated geometry and direct tensor references.

    Both planners funnel through here: the default one that validates a `live_tensors` dict
    and the opt-in `fast_plan` one that reads `HHSAKiviCache.layer_decode_view`. For the same
    cache state they therefore build an identical plan (same constexprs, strides, argument
    order, grid, warps and output allocation). This function performs no device work and no
    host/device synchronization.
    """
    block_k = _resolve_block_k(ksel)
    block_d = _next_power_of_two(dk)
    block_dv = _next_power_of_two(dv)
    group = _resolve_group(n_rep, dk, dv)
    num_warps = _resolve_num_warps(block_k, block_d, block_dv)
    # A non-empty launch stores every output element (including the exact zeros of an
    # all-padding row), so it must not pay for a second zero-fill operation. The empty plan
    # is the only case that needs zero-initialized storage because no kernel is launched.
    is_empty = ksel == 0 or total == 0
    out = (
        query.new_zeros((1, hq, 1, dv))
        if is_empty
        else query.new_empty((1, hq, 1, dv))
    )

    constexprs: dict[str, Any] = {
        "GROUP": group,
        "KEY_BITS": key_bits,
        "VAL_BITS": value_bits,
        "HAS_SINK": sink_len > 0,
        "HAS_QUANT": quant_len > 0,
        "HAS_RES": res_len > 0,
        "K_GROUP_SIZE": group_size,
        "V_GROUP_SIZE": group_size,
        "D": dk,
        "DV": dv,
        "BLOCK_D": block_d,
        "BLOCK_DV": block_dv,
        "BLOCK_K": block_k,
        "CACHE_FP32": cache_fp32,
    }

    if is_empty:
        return KiviSparseDecodePlan(
            out=out,
            device=query.device,
            args=(),
            constexprs=constexprs,
            grid=(0,),
            num_warps=num_warps,
            num_stages=1,
            ksel=ksel,
            total=total,
            dk=dk,
            dv=dv,
            hkv=hkv,
            n_rep=n_rep,
            group=group,
            block_k=block_k,
            sink_len=sink_len,
            quant_len=quant_len,
            res_len=res_len,
            key_bits=key_bits,
            value_bits=value_bits,
        )

    # Unused regions are replaced by `query` (a valid pointer on the same device) with zero
    # strides; their loads are compiled out by the `HAS_*` constexpr branches.
    dummy = query
    args: tuple[Any, ...] = (
        query,
        sink_k if sink_k is not None else dummy,
        sink_v if sink_v is not None else dummy,
        kq_p if kq_p is not None else dummy,
        kq_s if kq_s is not None else dummy,
        kq_z if kq_z is not None else dummy,
        vq_p if vq_p is not None else dummy,
        vq_s if vq_s is not None else dummy,
        vq_z if vq_z is not None else dummy,
        res_k if res_k is not None else dummy,
        res_v if res_v is not None else dummy,
        sel_slots,
        out,
        # Query [1, Hq, 1, Dk]
        _strided(query, 1),
        _strided(query, 3),
        # Sink K/V [1, Hkv, S, D]
        _strided(sink_k, 1),
        _strided(sink_k, 2),
        _strided(sink_k, 3),
        _strided(sink_v, 1),
        _strided(sink_v, 2),
        _strided(sink_v, 3),
        # Key payload [1, Hkv, Ng, G or G/2, Dk]
        _strided(kq_p, 1),
        _strided(kq_p, 2),
        _strided(kq_p, 3),
        _strided(kq_p, 4),
        # Key scale / zero point [1, Hkv, Ng, 1, Dk]
        _strided(kq_s, 1),
        _strided(kq_s, 2),
        _strided(kq_s, 4),
        _strided(kq_z, 1),
        _strided(kq_z, 2),
        _strided(kq_z, 4),
        # Value payload [1, Hkv, nq, Dv] (INT8) or [1, Hkv, nq, Dv/Vg, Vg/2] (INT4)
        _strided(vq_p, 1),
        _strided(vq_p, 2),
        _strided(vq_p, 3),
        _strided(vq_p, 3) if value_bits == 4 else 0,
        _strided(vq_p, 4) if value_bits == 4 else 0,
        # Value scale / zero point [1, Hkv, nq, 1] or [1, Hkv, nq, Dv/Vg]
        _strided(vq_s, 1),
        _strided(vq_s, 2),
        _strided(vq_s, 3),
        _strided(vq_z, 1),
        _strided(vq_z, 2),
        _strided(vq_z, 3),
        # Residual K/V [1, Hkv, R, D]
        _strided(res_k, 1),
        _strided(res_k, 2),
        _strided(res_k, 3),
        _strided(res_v, 1),
        _strided(res_v, 2),
        _strided(res_v, 3),
        # Selection [1, 1, Ksel] and output [1, Hq, 1, Dv]
        _strided(sel_slots, 2),
        _strided(out, 1),
        _strided(out, 3),
        # Runtime scalars
        n_rep,
        sink_len,
        quant_len,
        total,
        ksel,
        scale,
    )
    return KiviSparseDecodePlan(
        out=out,
        device=query.device,
        args=args,
        constexprs=constexprs,
        grid=(hq // group,),
        num_warps=num_warps,
        num_stages=1,
        ksel=ksel,
        total=total,
        dk=dk,
        dv=dv,
        hkv=hkv,
        n_rep=n_rep,
        group=group,
        block_k=block_k,
        sink_len=sink_len,
        quant_len=quant_len,
        res_len=res_len,
        key_bits=key_bits,
        value_bits=value_bits,
    )


def _prepare_decode_plan(
    query: torch.Tensor,
    kivi_cache: "HHSAKiviCache",
    layer_idx: int,
    sel_slots: torch.Tensor,
    scaling: float,
    *,
    unique_slots: bool = True,
    fast_plan: bool = False,
) -> KiviSparseDecodePlan:
    """Validate one fused Decode call and assemble its kernel arguments.

    All checks are device-agnostic (no Triton import, no CUDA call, no host/GPU
    synchronization), so this function is directly testable on CPU-only hosts and under the
    Triton CPU interpreter.

    `fast_plan=True` (opt-in Phase 8A, default `False`) skips the dict-based snapshot and
    validation below and builds the identical launch description from
    `HHSAKiviCache.layer_decode_view` instead; see `_prepare_fast_decode_plan`.
    """
    if not isinstance(fast_plan, bool):
        raise TypeError(f"fast_plan must be a bool, got {type(fast_plan).__name__}")
    if fast_plan:
        return _prepare_fast_decode_plan(
            query,
            kivi_cache,
            layer_idx,
            sel_slots,
            scaling,
            unique_slots=unique_slots,
        )
    if not isinstance(kivi_cache, _kivi_cache_type()):
        raise TypeError(
            f"kivi_cache must be an HHSAKiviCache, got {type(kivi_cache).__name__}"
        )
    _require_tensor("query", query)
    _require_tensor("sel_slots", sel_slots)
    if isinstance(scaling, (bool, str)):
        raise TypeError(f"scaling must be a real number, got {type(scaling).__name__}")
    try:
        scale = float(scaling)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise TypeError(
            f"scaling must be a real number, got {type(scaling).__name__}"
        ) from exc
    if not math.isfinite(scale):
        raise ValueError(f"scaling must be finite, got {scale!r}")
    if unique_slots is not True:
        raise ValueError(
            "the fused KIVI decode kernel implements set semantics only for slots that are "
            "already unique; pass unique_slots=True or use "
            "sparse_attention_from_kivi_slots"
        )

    if query.ndim != 4:
        raise ValueError(f"query must be [1, Hq, 1, Dk], got shape {tuple(query.shape)}")
    b, hq, tq, dk = (int(x) for x in query.shape)
    if b != 1 or tq != 1:
        raise ValueError(
            "the fused KIVI decode kernel supports exactly one batch element and one query "
            f"token ([1, Hq, 1, Dk]), got shape {tuple(query.shape)}"
        )
    if hq < 1:
        raise ValueError(f"query Hq must be >= 1, got {hq}")
    if query.dtype not in _SCORE_DTYPES:
        raise ValueError(f"query must be FP32 or BF16, got {query.dtype}")
    if not 1 <= dk <= _MAX_HEAD_DIM:
        raise ValueError(f"query Dk must be in [1, {_MAX_HEAD_DIM}], got {dk}")

    if sel_slots.ndim != 3 or int(sel_slots.shape[0]) != 1 or int(sel_slots.shape[1]) != 1:
        raise ValueError(
            f"sel_slots must be [1, 1, Ksel], got shape {tuple(sel_slots.shape)}"
        )
    if sel_slots.dtype not in _SLOT_DTYPES:
        raise ValueError(f"sel_slots must be int32 or int64, got {sel_slots.dtype}")
    if sel_slots.device != query.device:
        raise ValueError(
            f"sel_slots device {sel_slots.device} != query device {query.device}"
        )
    ksel = int(sel_slots.shape[2])

    lid = int(layer_idx)
    geometry = kivi_cache.layer_geometry(lid)
    if int(geometry.batch_size) != 1:
        raise ValueError(
            "the fused KIVI decode kernel requires a single-sequence cache (B=1); "
            f"layer {lid} holds B={int(geometry.batch_size)}"
        )
    if geometry.orig_dtype not in _SCORE_DTYPES:
        raise ValueError(
            "the fused KIVI decode kernel supports BF16 or FP32 caches, "
            f"layer {lid} stores {geometry.orig_dtype}"
        )
    hkv = int(geometry.num_kv_heads)
    dk_cache = int(geometry.head_dim_k)
    dv = int(geometry.head_dim_v)
    if hkv < 1 or hq % hkv != 0:
        raise ValueError(f"query heads {hq} must be a multiple of KV heads {hkv} (GQA)")
    if dk_cache != dk:
        raise ValueError(f"query head_dim {dk} != cache Key head_dim {dk_cache}")
    if not 1 <= dv <= _MAX_HEAD_DIM:
        raise ValueError(f"cache Value head_dim must be in [1, {_MAX_HEAD_DIM}], got {dv}")

    total = int(kivi_cache.tokens(lid))
    sink_len = int(kivi_cache.sink_tokens(lid))
    quant_len = int(kivi_cache.quantized_tokens(lid))
    res_len = int(kivi_cache.residual_tokens(lid))
    if sink_len < 0 or quant_len < 0 or res_len < 0:
        raise RuntimeError(
            f"layer {lid} reports negative region lengths: sink={sink_len}, "
            f"quantized={quant_len}, residual={res_len}"
        )
    if sink_len + quant_len + res_len != total:
        raise RuntimeError(
            f"KIVI layer accounting mismatch for layer {lid}: sink={sink_len} + "
            f"quantized={quant_len} + residual={res_len} != tokens={total}"
        )
    key_bits = int(kivi_cache.key_bits)
    value_bits = int(kivi_cache.value_bits)
    group_size = int(kivi_cache.group_size)
    if key_bits not in (4, 8):
        raise ValueError(f"key_bits must be 4 or 8, got {key_bits}")
    if value_bits not in (4, 8):
        raise ValueError(f"value_bits must be 4 or 8, got {value_bits}")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if key_bits == 4 and (group_size < 2 or group_size % 2 != 0):
        raise ValueError(f"INT4 Keys need an even group_size >= 2, got {group_size}")
    if value_bits == 4 and dv % group_size != 0:
        raise ValueError(
            f"INT4 Values need head_dim_v={dv} divisible by group_size={group_size}"
        )
    if quant_len and quant_len % group_size != 0:
        raise ValueError(
            f"quantized length {quant_len} is not a multiple of group_size={group_size}"
        )

    tensors = _layer_tensors(kivi_cache, lid)
    for name, tensor in tensors.items():
        if tensor is None:
            continue
        if tensor.device != query.device:
            raise ValueError(
                f"query device {query.device} != cache tensor {name} device {tensor.device}"
            )

    sink_k, sink_v = tensors["sink_k"], tensors["sink_v"]
    res_k, res_v = tensors["residual_k"], tensors["residual_v"]
    _check_region(lid, "sink", sink_len, sink_k, sink_v)
    _check_region(lid, "residual", res_len, res_k, res_v)
    # The kernel reads `[0, hkv)` on axis 1 and `slot < region_length` on axis 2, so both must
    # match the layer: a stale region must fail here rather than be read out of bounds.
    for name, tensor, dim in (
        ("sink_k", sink_k, dk),
        ("sink_v", sink_v, dv),
        ("residual_k", res_k, dk),
        ("residual_v", res_v, dv),
    ):
        if tensor is None:
            continue
        if (
            tensor.ndim != 4
            or int(tensor.shape[0]) != 1
            or int(tensor.shape[1]) != hkv
            or int(tensor.shape[-1]) != dim
        ):
            raise ValueError(
                f"{name} must be [1, {hkv}, T, {dim}], got shape {tuple(tensor.shape)}"
            )
    if sink_k is not None and int(sink_k.shape[2]) < sink_len:
        raise ValueError(
            f"sink storage holds {int(sink_k.shape[2])} tokens, fewer than the {sink_len} "
            "recorded"
        )
    if sink_v is not None and int(sink_v.shape[2]) < sink_len:
        raise ValueError(
            f"sink Value storage holds {int(sink_v.shape[2])} tokens, fewer than the {sink_len} "
            "recorded"
        )
    if res_k is not None and int(res_k.shape[2]) < res_len:
        raise ValueError(
            f"residual storage holds {int(res_k.shape[2])} tokens, fewer than the {res_len} "
            "recorded"
        )
    if res_v is not None and int(res_v.shape[2]) < res_len:
        raise ValueError(
            f"residual Value storage holds {int(res_v.shape[2])} tokens, fewer than the {res_len} "
            "recorded"
        )

    kq_p, kq_s, kq_z = (
        tensors["k_quant.payload"],
        tensors["k_quant.scale"],
        tensors["k_quant.zero_point"],
    )
    vq_p, vq_s, vq_z = (
        tensors["v_quant.payload"],
        tensors["v_quant.scale"],
        tensors["v_quant.zero_point"],
    )
    _check_region(lid, "quantized", quant_len, kq_p, vq_p)
    if quant_len:
        if kq_p is None or kq_s is None or kq_z is None:
            raise RuntimeError(
                f"layer {lid} holds {quant_len} quantized tokens without a per-channel Key "
                "payload/scale/zero point"
            )
        if vq_s is None:
            raise RuntimeError(
                f"layer {lid} holds {quant_len} quantized tokens without a Value scale"
            )
        expected_groups = quant_len // group_size
        quant_rows = [
            ("Key payload", kq_p, expected_groups),
            ("Key scale", kq_s, expected_groups),
            ("Key zero point", kq_z, expected_groups),
            ("Value payload", vq_p, quant_len),
            ("Value scale", vq_s, quant_len),
        ]
        if vq_z is not None:
            quant_rows.append(("Value zero point", vq_z, quant_len))
        for name, tensor, needed in quant_rows:
            if tensor.ndim < 4 or int(tensor.shape[0]) != 1 or int(tensor.shape[1]) != hkv:
                raise ValueError(
                    f"{name} must start with [1, {hkv}, ...], got shape "
                    f"{tuple(tensor.shape)}"
                )
            if int(tensor.shape[2]) < needed:
                raise ValueError(
                    f"{name} holds {int(tensor.shape[2])} rows, fewer than the {needed} "
                    f"needed for {quant_len} quantized tokens"
                )
        if kq_p.dtype != torch.uint8:
            raise ValueError(
                f"per-channel Key payload must be uint8, got {kq_p.dtype}"
            )
        if not kq_s.is_floating_point() or not kq_z.is_floating_point():
            raise ValueError(
                "Key scales and zero points must be floating point, got "
                f"{kq_s.dtype} and {kq_z.dtype}"
            )
        if kq_z.dtype != kq_s.dtype:
            raise ValueError(
                f"Key zero points must share the scale dtype {kq_s.dtype}, got {kq_z.dtype}"
            )
        if kq_p.ndim != 5 or int(kq_p.shape[-1]) != dk:
            raise ValueError(
                f"Key payload must be [B, Hkv, Ng, G, Dk] with Dk={dk}, "
                f"got shape {tuple(kq_p.shape)}"
            )
        expected_rows = group_size if key_bits == 8 else group_size // 2
        if int(kq_p.shape[3]) != expected_rows:
            raise ValueError(
                f"Key INT{key_bits} payload needs {expected_rows} rows per group, "
                f"got shape {tuple(kq_p.shape)}"
            )
        for name, tensor in (("scale", kq_s), ("zero point", kq_z)):
            if tensor.ndim != 5 or int(tensor.shape[3]) != 1 or int(tensor.shape[-1]) != dk:
                raise ValueError(
                    f"per-channel Key {name} must be [B, Hkv, Ng, 1, Dk] with Dk={dk}, "
                    f"got shape {tuple(tensor.shape)}"
                )
        if value_bits == 8:
            if vq_p.dtype != torch.int8:
                raise ValueError(
                    f"INT8 Value payload must be int8, got {vq_p.dtype}"
                )
            if vq_p.ndim != 4 or int(vq_p.shape[-1]) != dv:
                raise ValueError(
                    f"INT8 Value payload must be [B, Hkv, nq, Dv] with Dv={dv}, "
                    f"got shape {tuple(vq_p.shape)}"
                )
            if vq_s.ndim != 4 or int(vq_s.shape[-1]) != 1:
                raise ValueError(
                    "INT8 Value scale must be [B, Hkv, nq, 1], "
                    f"got shape {tuple(vq_s.shape)}"
                )
        else:
            if vq_p.dtype != torch.uint8:
                raise ValueError(
                    f"INT4 Value payload must be uint8, got {vq_p.dtype}"
                )
            if vq_z is None:
                raise RuntimeError("INT4 Value quantization requires a zero point")
            n_value_groups = dv // group_size
            if vq_p.ndim != 5 or int(vq_p.shape[3]) != n_value_groups or (
                int(vq_p.shape[4]) != group_size // 2
            ):
                raise ValueError(
                    "INT4 Value payload must be "
                    f"[B, Hkv, nq, {n_value_groups}, {group_size // 2}], "
                    f"got shape {tuple(vq_p.shape)}"
                )
            for name, tensor in (("scale", vq_s), ("zero point", vq_z)):
                if tensor.ndim != 4 or int(tensor.shape[-1]) != n_value_groups:
                    raise ValueError(
                        f"INT4 Value {name} must be [B, Hkv, nq, {n_value_groups}], "
                        f"got shape {tuple(tensor.shape)}"
                    )
        if not vq_s.is_floating_point():
            raise ValueError(f"Value scales must be floating point, got {vq_s.dtype}")
        if vq_z is not None and not vq_z.is_floating_point():
            raise ValueError(f"Value zero points must be floating point, got {vq_z.dtype}")
        if vq_z is not None and vq_z.dtype != vq_s.dtype:
            raise ValueError(
                f"Value zero points must share the scale dtype {vq_s.dtype}, got {vq_z.dtype}"
            )

    n_rep = hq // hkv
    return _build_decode_plan(
        query,
        sel_slots,
        scale,
        sink_k=sink_k,
        sink_v=sink_v,
        kq_p=kq_p,
        kq_s=kq_s,
        kq_z=kq_z,
        vq_p=vq_p,
        vq_s=vq_s,
        vq_z=vq_z,
        res_k=res_k,
        res_v=res_v,
        sink_len=sink_len,
        quant_len=quant_len,
        res_len=res_len,
        total=total,
        ksel=ksel,
        hq=hq,
        hkv=hkv,
        n_rep=n_rep,
        dk=dk,
        dv=dv,
        key_bits=key_bits,
        value_bits=value_bits,
        group_size=group_size,
        cache_fp32=geometry.orig_dtype == torch.float32,
    )


def _prepare_fast_decode_plan(
    query: torch.Tensor,
    kivi_cache: "HHSAKiviCache",
    layer_idx: int,
    sel_slots: torch.Tensor,
    scaling: float,
    *,
    unique_slots: bool = True,
) -> KiviSparseDecodePlan:
    """Zero-dict planner for the opt-in fixed-shape fast Decode path (Phase 8A).

    The default planner snapshots `HHSAKiviCache.live_tensors` into a
    `{f"layer{lid}.<name>": tensor}` dict and re-validates the complete payload layout on
    every call. This planner reads one `HHSAKiviCache.layer_decode_view` instead: direct
    tensor references plus Python-int lengths, with no key formatting and no dict. Both
    planners end in `_build_decode_plan`, so for the same cache state they produce an
    identical launch description.

    `fast_plan=True` is only requested together with `strict_validation=False` (see
    `hhsa.cache.hf_kivi_cache._triton_kivi_decode`), so the payload *policy* checks are
    deliberately not repeated: tensor dtypes and the exact INT4 packing layout are
    established once by `HHSAKiviCache.append` / `_flush`. Everything whose violation could
    address the wrong memory is still re-checked on every call -- tensor/device agreement,
    region presence and accounting, head geometry, bit widths, group geometry and every
    storage capacity the kernel indexes into. Like the default planner, this function never
    calls a device API and never synchronizes.
    """
    if unique_slots is not True:
        raise ValueError(
            "the fused KIVI decode kernel implements set semantics only for slots that are "
            "already unique; pass unique_slots=True or use "
            "sparse_attention_from_kivi_slots"
        )
    if not isinstance(kivi_cache, _kivi_cache_type()):
        raise TypeError(
            f"kivi_cache must be an HHSAKiviCache, got {type(kivi_cache).__name__}"
        )
    _require_tensor("query", query)
    _require_tensor("sel_slots", sel_slots)
    if isinstance(scaling, (bool, str)):
        raise TypeError(f"scaling must be a real number, got {type(scaling).__name__}")
    try:
        scale = float(scaling)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise TypeError(
            f"scaling must be a real number, got {type(scaling).__name__}"
        ) from exc
    if not math.isfinite(scale):
        raise ValueError(f"scaling must be finite, got {scale!r}")

    if query.ndim != 4:
        raise ValueError(f"query must be [1, Hq, 1, Dk], got shape {tuple(query.shape)}")
    b, hq, tq, dk = (int(x) for x in query.shape)
    if b != 1 or tq != 1:
        raise ValueError(
            "the fused KIVI decode kernel supports exactly one batch element and one query "
            f"token ([1, Hq, 1, Dk]), got shape {tuple(query.shape)}"
        )
    if hq < 1:
        raise ValueError(f"query Hq must be >= 1, got {hq}")
    if query.dtype not in _SCORE_DTYPES:
        raise ValueError(f"query must be FP32 or BF16, got {query.dtype}")
    if not 1 <= dk <= _MAX_HEAD_DIM:
        raise ValueError(f"query Dk must be in [1, {_MAX_HEAD_DIM}], got {dk}")

    if sel_slots.ndim != 3 or int(sel_slots.shape[0]) != 1 or int(sel_slots.shape[1]) != 1:
        raise ValueError(
            f"sel_slots must be [1, 1, Ksel], got shape {tuple(sel_slots.shape)}"
        )
    if sel_slots.dtype not in _SLOT_DTYPES:
        raise ValueError(f"sel_slots must be int32 or int64, got {sel_slots.dtype}")
    if sel_slots.device != query.device:
        raise ValueError(
            f"sel_slots device {sel_slots.device} != query device {query.device}"
        )
    ksel = int(sel_slots.shape[2])

    lid = int(layer_idx)
    view = kivi_cache.layer_decode_view(lid)
    if int(view.batch_size) != 1:
        raise ValueError(
            "the fused KIVI decode kernel requires a single-sequence cache (B=1); "
            f"layer {lid} holds B={int(view.batch_size)}"
        )
    if view.orig_dtype not in _SCORE_DTYPES:
        raise ValueError(
            "the fused KIVI decode kernel supports BF16 or FP32 caches, "
            f"layer {lid} stores {view.orig_dtype}"
        )
    hkv = int(view.num_kv_heads)
    dv = int(view.head_dim_v)
    if hkv < 1 or hq % hkv != 0:
        raise ValueError(f"query heads {hq} must be a multiple of KV heads {hkv} (GQA)")
    if int(view.head_dim_k) != dk:
        raise ValueError(
            f"query head_dim {dk} != cache Key head_dim {int(view.head_dim_k)}"
        )
    if not 1 <= dv <= _MAX_HEAD_DIM:
        raise ValueError(f"cache Value head_dim must be in [1, {_MAX_HEAD_DIM}], got {dv}")

    total = int(view.tokens)
    sink_len = int(view.sink_tokens)
    quant_len = int(view.quantized_tokens)
    res_len = int(view.residual_tokens)
    if sink_len < 0 or quant_len < 0 or res_len < 0:
        raise RuntimeError(
            f"layer {lid} reports negative region lengths: sink={sink_len}, "
            f"quantized={quant_len}, residual={res_len}"
        )
    if sink_len + quant_len + res_len != total:
        raise RuntimeError(
            f"KIVI layer accounting mismatch for layer {lid}: sink={sink_len} + "
            f"quantized={quant_len} + residual={res_len} != tokens={total}"
        )
    key_bits = int(kivi_cache.key_bits)
    value_bits = int(kivi_cache.value_bits)
    group_size = int(kivi_cache.group_size)
    if key_bits not in (4, 8):
        raise ValueError(f"key_bits must be 4 or 8, got {key_bits}")
    if value_bits not in (4, 8):
        raise ValueError(f"value_bits must be 4 or 8, got {value_bits}")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if key_bits == 4 and (group_size < 2 or group_size % 2 != 0):
        raise ValueError(f"INT4 Keys need an even group_size >= 2, got {group_size}")
    if value_bits == 4 and dv % group_size != 0:
        raise ValueError(
            f"INT4 Values need head_dim_v={dv} divisible by group_size={group_size}"
        )
    if quant_len and quant_len % group_size != 0:
        raise ValueError(
            f"quantized length {quant_len} is not a multiple of group_size={group_size}"
        )

    sink_k, sink_v = view.sink_k, view.sink_v
    res_k, res_v = view.residual_k, view.residual_v
    kq_p, kq_s, kq_z = view.k_payload, view.k_scale, view.k_zero_point
    vq_p, vq_s, vq_z = view.v_payload, view.v_scale, view.v_zero_point
    for name, tensor in (
        ("sink_k", sink_k),
        ("sink_v", sink_v),
        ("residual_k", res_k),
        ("residual_v", res_v),
        ("k_quant.payload", kq_p),
        ("k_quant.scale", kq_s),
        ("k_quant.zero_point", kq_z),
        ("v_quant.payload", vq_p),
        ("v_quant.scale", vq_s),
        ("v_quant.zero_point", vq_z),
    ):
        if tensor is not None and tensor.device != query.device:
            raise ValueError(
                f"query device {query.device} != cache tensor {name} device {tensor.device}"
            )
    _check_region(lid, "sink", sink_len, sink_k, sink_v)
    _check_region(lid, "residual", res_len, res_k, res_v)
    _check_region(lid, "quantized", quant_len, kq_p, vq_p)

    for name, tensor, dim in (
        ("sink_k", sink_k, dk),
        ("sink_v", sink_v, dv),
        ("residual_k", res_k, dk),
        ("residual_v", res_v, dv),
    ):
        if tensor is None:
            continue
        if (
            tensor.ndim != 4
            or int(tensor.shape[0]) != 1
            or int(tensor.shape[1]) != hkv
            or int(tensor.shape[-1]) != dim
        ):
            raise ValueError(
                f"{name} must be [1, {hkv}, T, {dim}], got shape {tuple(tensor.shape)}"
            )
    if sink_k is not None and int(sink_k.shape[2]) < sink_len:
        raise ValueError(
            f"sink storage holds {int(sink_k.shape[2])} tokens, fewer than the {sink_len} "
            "recorded"
        )
    if sink_v is not None and int(sink_v.shape[2]) < sink_len:
        raise ValueError(
            f"sink Value storage holds {int(sink_v.shape[2])} tokens, fewer than the {sink_len} "
            "recorded"
        )
    if res_k is not None and int(res_k.shape[2]) < res_len:
        raise ValueError(
            f"residual storage holds {int(res_k.shape[2])} tokens, fewer than the {res_len} "
            "recorded"
        )
    if res_v is not None and int(res_v.shape[2]) < res_len:
        raise ValueError(
            f"residual Value storage holds {int(res_v.shape[2])} tokens, fewer than the {res_len} "
            "recorded"
        )

    if quant_len:
        if kq_p is None or kq_s is None or kq_z is None:
            raise RuntimeError(
                f"layer {lid} holds {quant_len} quantized tokens without a per-channel Key "
                "payload/scale/zero point"
            )
        if vq_s is None:
            raise RuntimeError(
                f"layer {lid} holds {quant_len} quantized tokens without a Value scale"
            )
        expected_groups = quant_len // group_size
        expected_key_rows = group_size if key_bits == 8 else group_size // 2
        if (
            kq_p.ndim != 5
            or int(kq_p.shape[0]) != 1
            or int(kq_p.shape[1]) != hkv
            or int(kq_p.shape[2]) < expected_groups
            or int(kq_p.shape[3]) < expected_key_rows
            or int(kq_p.shape[4]) != dk
        ):
            raise ValueError(
                f"Key INT{key_bits} payload storage is too small for {quant_len} quantized "
                f"tokens: {tuple(kq_p.shape)}"
            )
        for name, tensor in (("scale", kq_s), ("zero point", kq_z)):
            if (
                tensor.ndim != 5
                or int(tensor.shape[0]) != 1
                or int(tensor.shape[1]) != hkv
                or int(tensor.shape[2]) < expected_groups
                or int(tensor.shape[3]) != 1
                or int(tensor.shape[4]) != dk
            ):
                raise ValueError(
                    f"per-channel Key {name} storage is too small for {quant_len} quantized "
                    f"tokens: {tuple(tensor.shape)}"
                )
        if value_bits == 8:
            if (
                vq_p.ndim != 4
                or int(vq_p.shape[0]) != 1
                or int(vq_p.shape[1]) != hkv
                or int(vq_p.shape[2]) < quant_len
                or int(vq_p.shape[3]) != dv
            ):
                raise ValueError(
                    f"INT8 Value payload storage is too small for {quant_len} quantized "
                    f"tokens: {tuple(vq_p.shape)}"
                )
            if (
                vq_s.ndim != 4
                or int(vq_s.shape[0]) != 1
                or int(vq_s.shape[1]) != hkv
                or int(vq_s.shape[2]) < quant_len
                or int(vq_s.shape[3]) != 1
            ):
                raise ValueError(
                    f"INT8 Value scale storage is too small for {quant_len} quantized "
                    f"tokens: {tuple(vq_s.shape)}"
                )
        else:
            if vq_z is None:
                raise RuntimeError("INT4 Value quantization requires a zero point")
            n_value_groups = dv // group_size
            if (
                vq_p.ndim != 5
                or int(vq_p.shape[0]) != 1
                or int(vq_p.shape[1]) != hkv
                or int(vq_p.shape[2]) < quant_len
                or int(vq_p.shape[3]) != n_value_groups
                or int(vq_p.shape[4]) != group_size // 2
            ):
                raise ValueError(
                    f"INT4 Value payload storage is too small for {quant_len} quantized "
                    f"tokens: {tuple(vq_p.shape)}"
                )
            for name, tensor in (("scale", vq_s), ("zero point", vq_z)):
                if (
                    tensor.ndim != 4
                    or int(tensor.shape[0]) != 1
                    or int(tensor.shape[1]) != hkv
                    or int(tensor.shape[2]) < quant_len
                    or int(tensor.shape[3]) != n_value_groups
                ):
                    raise ValueError(
                        f"INT4 Value {name} storage is too small for {quant_len} quantized "
                        f"tokens: {tuple(tensor.shape)}"
                    )

    n_rep = hq // hkv
    return _build_decode_plan(
        query,
        sel_slots,
        scale,
        sink_k=sink_k,
        sink_v=sink_v,
        kq_p=kq_p,
        kq_s=kq_s,
        kq_z=kq_z,
        vq_p=vq_p,
        vq_s=vq_s,
        vq_z=vq_z,
        res_k=res_k,
        res_v=res_v,
        sink_len=sink_len,
        quant_len=quant_len,
        res_len=res_len,
        total=total,
        ksel=ksel,
        hq=hq,
        hkv=hkv,
        n_rep=n_rep,
        dk=dk,
        dv=dv,
        key_bits=key_bits,
        value_bits=value_bits,
        group_size=group_size,
        cache_fp32=view.orig_dtype == torch.float32,
    )


def _launch_decode_plan(plan: KiviSparseDecodePlan) -> torch.Tensor:
    """Run `plan` on its device (CUDA/ROCm, or the Triton CPU interpreter) and return `out`."""
    if plan.is_empty:
        return plan.out
    if not TRITON_AVAILABLE:  # pragma: no cover - the public entry checks this first
        raise RuntimeError("triton is not available in this environment")
    # `TRITON_INTERPRET=1` executes the same kernel on CPU tensors, where selecting a CUDA
    # device is meaningless, so only the GPU path enters a device context.
    device_context = (
        torch.cuda.device(plan.device)
        if plan.device.type == "cuda"
        else contextlib.nullcontext()
    )
    with device_context:
        _kivi_sparse_attn_decode_kernel[plan.grid](
            *plan.args,
            **plan.constexprs,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
        )
    return plan.out


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------


def triton_kivi_sparse_available() -> bool:
    """Whether the fused KIVI Decode kernel can run in this environment."""
    return TRITON_AVAILABLE and torch.cuda.is_available()


@torch.no_grad()
def triton_kivi_sparse_attention(
    query: torch.Tensor,
    kivi_cache: "HHSAKiviCache",
    layer_idx: int,
    sel_slots: torch.Tensor,
    scaling: float,
    *,
    unique_slots: bool = True,
    fast_plan: bool = False,
) -> torch.Tensor:
    """Fused GQA attention over one Decode token's selected KIVI slots.

    Parameters
    ----------
    query:
        `[1, Hq, 1, Dk]` CUDA FP32/BF16 query row. `Hq` must be a multiple of the cache's
        `Hkv`: query head `h` reads KV head `h // (Hq // Hkv)`, natively (no `repeat_kv`).
    kivi_cache:
        The layer's `HHSAKiviCache`; only its resident tensors are read.
    layer_idx:
        Layer whose KIVI history is used.
    sel_slots:
        `[1, 1, Ksel]` int32/int64 physical slots. Negative entries (conventionally `-1`) are
        padding, and non-negative entries `>= num_tokens` are ignored rather than read.
        Because the reference raises on such a slot, callers must prevalidate them.
    scaling:
        Softmax scale, normally `Dk ** -0.5`.
    unique_slots:
        Must stay `True`: the kernel implements dense set semantics only for already unique
        slots (duplicate collapsing is `O(Ksel^2)` and belongs to the reference path).
    fast_plan:
        Opt-in Phase 8A flag (default `False`). `True` assembles the same launch plan from
        `HHSAKiviCache.layer_decode_view` with no `layer{lid}.` key dict and no key-string
        formatting. `False` keeps the validated Phase 0-7 planner exactly. Only meaningful
        together with certified-unique slots and a stable cache layout (the zero-sync
        `strict_validation=False` Decode path); the launch is byte-identical either way.

    Returns
    -------
    `[1, Hq, 1, Dv]` in the query dtype. An all-padding slot row yields exact zeros (no NaN).
    No gathered `[1, Hkv, 1, Ksel, D]` tensor and no dense dequantization is produced.

    Raises
    ------
    ValueError / TypeError
        Structural or layout violations, raised before any device work.
    RuntimeError
        Triton or CUDA/ROCm is unavailable.
    """
    plan = _prepare_decode_plan(
        query,
        kivi_cache,
        layer_idx,
        sel_slots,
        scaling,
        unique_slots=unique_slots,
        fast_plan=fast_plan,
    )
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not available in this environment")
    if not query.is_cuda:
        raise ValueError(f"query must be a CUDA tensor, got device {query.device}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment")
    return _launch_decode_plan(plan)
