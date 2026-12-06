"""Tests for the fused E3 + A1 KIVI Decode attention kernel.

`hhsa.kernels.triton_kivi_sparse` fuses Candidate E3 (on-demand selected-slot
dequantization) and A1 (single-token Decode attention) into one Triton kernel that reads a
layer's resident KIVI tensors directly: no `[1, Hkv, 1, Ksel, D]` gathered K/V tensor, no
`gather_dequantize_slots`, no `dequantize_full`, no `repeat_kv`.

The file has four layers of evidence, all comparing against the unchanged PyTorch reference
`sparse_attention_from_kivi_slots` (`atol=1e-4` FP32, `atol=2e-3`/`rtol=2e-2` BF16):

1. **CPU contract tests** (always run): the launch plan's geometry and validation, the exact
   payload addressing the kernel uses (re-implemented in torch and compared bit-exactly with
   `gather_dequantize_slots`), and a torch emulation of the kernel's arithmetic that must match
   the reference. These pin everything the kernel does except instruction selection.
2. **Triton CPU interpreter tests** (`TRITON_INTERPRET=1`, skipped when Triton is absent):
   the real kernel source is executed by Triton's numpy interpreter on CPU tensors and must
   match the reference. Triton's interpreter is invoked from a subprocess because the flag is
   read at import time; `test_cpu_interpreter_parity` owns that subprocess.
3. **CUDA/ROCm parity tests** (skipped without a GPU): the full required matrix
   (`kivi_k8v8`, `kivi_k8v4`, `kivi_k4v4` x FP32/BF16, `Hq=16, Hkv=8, D=128, Ksel=512`, mixed
   sink + quantized + residual slots, `-1` padding, all-`-1` rows, missing regions) ready for
   MI300X (gfx942) validation.
4. **Dispatch tests**: `sparse_attention_from_kivi_slots` uses the fused kernel exactly for
   the supported contract and keeps the PyTorch native-GQA path everywhere else.

`triton_kivi_sparse_available()` is `TRITON_AVAILABLE and torch.cuda.is_available()`, so on a
CPU-only host only layers 1, 2 and 4 run and every GPU test reports a clean skip.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import hhsa.cache.hf_kivi_cache as hf_kivi_module
from hhsa.cache.hf_kivi_cache import (
    HHSAKiviCache,
    KiviLayerGeometry,
    sparse_attention_from_kivi_slots,
)
from hhsa.cache.quantized_kv_cache import QuantizedKVConfig
from hhsa.kernels import triton_kivi_sparse as kivi_kernel

TRITON_AVAILABLE: bool = kivi_kernel.TRITON_AVAILABLE
CUDA_AVAILABLE: bool = torch.cuda.is_available()
#: True inside the `TRITON_INTERPRET=1` subprocess spawned by `test_cpu_interpreter_parity`.
INTERPRETER: bool = os.environ.get("TRITON_INTERPRET") == "1"
REPO_ROOT = Path(__file__).resolve().parents[1]

requires_triton = pytest.mark.skipif(not TRITON_AVAILABLE, reason="requires Triton")
requires_cuda = pytest.mark.skipif(
    not kivi_kernel.triton_kivi_sparse_available(), reason="requires CUDA/ROCm and Triton"
)
requires_interpreter = pytest.mark.skipif(
    not INTERPRETER, reason="runs inside the TRITON_INTERPRET=1 subprocess only"
)

MIXED_SLOT_MODES = ((8, 8), (8, 4), (4, 4))
MODE_IDS = ("k8v8", "k8v4", "k4v4")

#: Tolerances required by the roadmap for kernel-vs-reference parity.
_FP32_TOL = {"atol": 1e-4, "rtol": 0.0}
_BF16_TOL = {"atol": 2e-3, "rtol": 2e-2}


@pytest.fixture(autouse=True)
def _exact_fp32_reference():
    """Keep the PyTorch parity reference in true FP32 (never a TF32 downcast)."""
    previous_precision = torch.get_float32_matmul_precision()
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _kivi_config(
    key_bits: int = 8,
    value_bits: int = 8,
    *,
    group_size: int = 8,
    recent_window: int = 16,
    sink_tokens: int = 4,
    scale_dtype: str = "float16",
) -> QuantizedKVConfig:
    return QuantizedKVConfig(
        bits=8,
        group_size=group_size,
        scale_dtype=scale_dtype,
        quantize_recent_window=recent_window,
        key_bits=key_bits,
        value_bits=value_bits,
        key_quant_axis="per_channel",
        value_quant_axis="per_token",
        sink_tokens=sink_tokens,
    )


def _kv_tensors(
    *,
    seed: int,
    batch: int = 1,
    heads: int = 2,
    tokens: int = 200,
    dim_k: int = 64,
    dim_v: int | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Channel-magnitude spread so per-channel Key scales are actually exercised."""
    dim_v = dim_k if dim_v is None else dim_v
    gen = torch.Generator(device="cpu").manual_seed(seed)
    channel_scale = torch.logspace(-1.0, 0.5, dim_k)
    channel_scale[3 % dim_k] = channel_scale[3 % dim_k] * 40.0
    key = (
        channel_scale[None, None, None, :]
        * torch.randn((batch, heads, tokens, dim_k), generator=gen)
    ).to(dtype)
    value = torch.randn((batch, heads, tokens, dim_v), generator=gen).to(dtype)
    return key.to(device), value.to(device)


def _build_cache(
    key_bits: int = 8,
    value_bits: int = 8,
    *,
    seed: int = 17,
    batch: int = 1,
    heads: int = 2,
    tokens: int = 200,
    dim_k: int = 64,
    dim_v: int | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    group_size: int = 8,
    recent_window: int = 16,
    sink_tokens: int = 4,
    scale_dtype: str = "float16",
    layer_idx: int = 0,
) -> tuple[HHSAKiviCache, torch.Tensor, torch.Tensor]:
    """Build a KIVI cache covering the sink, quantized and residual regions at once."""
    key, value = _kv_tensors(
        seed=seed,
        batch=batch,
        heads=heads,
        tokens=tokens,
        dim_k=dim_k,
        dim_v=dim_v,
        dtype=dtype,
        device=device,
    )
    cache = HHSAKiviCache(
        _kivi_config(
            key_bits,
            value_bits,
            group_size=group_size,
            recent_window=recent_window,
            sink_tokens=sink_tokens,
            scale_dtype=scale_dtype,
        )
    )
    cache.append(layer_idx, key, value)
    return cache, key, value


def _mixed_slots(
    cache: HHSAKiviCache,
    layer_idx: int = 0,
    *,
    ksel: int = 96,
    padding: int = 3,
    seed: int = 5,
) -> torch.Tensor:
    """Unique slots spanning sink, INT4 nibble lanes, group borders and the residual tail.

    The last `padding` entries are `-1`, so every parity check exercises padded slots.
    """
    sink = cache.sink_tokens(layer_idx)
    nq = cache.quantized_tokens(layer_idx)
    total = cache.tokens(layer_idx)
    g = cache.group_size
    must = [0, sink - 1] if sink > 0 else []
    if nq > 0:
        must += [sink, sink + 1, sink + g - 1, sink + g, sink + nq - 2, sink + nq - 1]
    if cache.residual_tokens(layer_idx) > 0:
        must += [sink + nq, total - 1]
    must = sorted({slot for slot in must if 0 <= slot < total})
    # Keep at least one valid slot so a `ksel=1` selection is a real single-slot attention.
    padding = min(padding, max(0, ksel - 1))
    budget = ksel - padding
    must = must[:budget]
    gen = torch.Generator().manual_seed(seed)
    pool = [slot for slot in torch.randperm(total, generator=gen).tolist() if slot not in must]
    row = must + pool[: budget - len(must)]
    assert len(row) == budget
    row += [-1] * padding
    device = next(iter(cache.live_tensors(layer_idx).values())).device
    return torch.tensor(row, dtype=torch.int64).reshape(1, 1, ksel).to(device)


def _query(
    *, heads: int = 4, dim_k: int = 64, dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu", seed: int = 23,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((1, heads, 1, dim_k), generator=gen).to(dtype).to(device)


def _reference(
    query: torch.Tensor,
    cache: HHSAKiviCache,
    sel_slots: torch.Tensor,
    scaling: float,
    *,
    unique_slots: bool = True,
    layer_idx: int = 0,
) -> torch.Tensor:
    """Evaluate the PyTorch reference path even on a host where dispatch is available.

    On CUDA `sparse_attention_from_kivi_slots` itself dispatches eligible inputs to the fused
    kernel; using it unmodified would make the GPU parity matrix compare the kernel with
    itself. Temporarily hiding only the availability flag forces the unchanged native-GQA
    implementation while preserving the public call's validation and arithmetic.
    """
    availability = hf_kivi_module.triton_kivi_sparse_available
    hf_kivi_module.triton_kivi_sparse_available = lambda: False
    try:
        return sparse_attention_from_kivi_slots(
            query,
            cache,
            layer_idx,
            sel_slots,
            scaling,
            unique_slots=unique_slots,
            strict_validation=True,
        )
    finally:
        hf_kivi_module.triton_kivi_sparse_available = availability


def _kernel_attention(
    query: torch.Tensor,
    cache: HHSAKiviCache,
    sel_slots: torch.Tensor,
    scaling: float,
    *,
    layer_idx: int = 0,
) -> torch.Tensor:
    """Run the production kernel entry point (`_prepare_decode_plan` + `_launch_decode_plan`).

    Splitting those two calls is what lets the Triton CPU interpreter tests drive the same
    validation and launch code that CUDA uses, minus the device availability gate.
    """
    plan = kivi_kernel._prepare_decode_plan(
        query, cache, layer_idx, sel_slots, scaling
    )
    return kivi_kernel._launch_decode_plan(plan)


def _assert_attention_close(
    actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype
) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    tolerance = _FP32_TOL if dtype == torch.float32 else _BF16_TOL
    torch.testing.assert_close(actual, expected, **tolerance)


def _kernel_slot_dequant(
    cache: HHSAKiviCache, sel_slots: torch.Tensor, layer_idx: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-implement the kernel's payload addressing in torch.

    This mirrors `_kivi_sparse_attn_decode_kernel` line by line (same strides, same group /
    offset / nibble-lane arithmetic, same fp32 dequantization then cast to the stored dtype)
    so a layout mistake in either implementation shows up as a mismatch. Returns
    `[B, Hkv, 1, Ksel, D]` K/V exactly like `gather_dequantize_slots`.
    """
    state = cache.live_tensors(layer_idx)
    prefix = f"layer{layer_idx}."
    geometry = cache.layer_geometry(layer_idx)
    hkv, dk, dv = geometry.num_kv_heads, geometry.head_dim_k, geometry.head_dim_v
    orig_dtype = geometry.orig_dtype
    key_bits, value_bits = cache.key_bits, cache.value_bits
    g = cache.group_size
    sink_len = cache.sink_tokens(layer_idx)
    quant_len = cache.quantized_tokens(layer_idx)
    res_len = cache.residual_tokens(layer_idx)

    sel = sel_slots.reshape(-1).to(torch.long)  # [Ksel]
    valid = sel >= 0
    slot = torch.where(valid, sel, torch.zeros_like(sel))
    ksel = int(sel.numel())

    def _t(name: str) -> torch.Tensor:
        return state[prefix + name]

    k_out = torch.zeros((hkv, ksel, dk), dtype=orig_dtype)
    v_out = torch.zeros((hkv, ksel, dv), dtype=orig_dtype)
    d_offs = torch.arange(dk, dtype=torch.long)
    v_offs = torch.arange(dv, dtype=torch.long)

    def _flatten(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.flatten()

    def _offset(
        tensor: torch.Tensor,
        head: int,
        index: tuple[torch.Tensor, ...],
        dims: tuple[int, ...],
    ) -> torch.Tensor:
        """Element offset from the real strides, `index` selecting `dims` axes."""
        out = index[0] * tensor.stride(dims[0])
        for axis, values in zip(dims[1:], index[1:]):
            out = out + values * tensor.stride(axis)
        return out + head * tensor.stride(1)

    if sink_len > 0:
        in_sink = valid & (slot < sink_len)
        idx = torch.where(in_sink, slot, torch.zeros_like(slot))
        for head in range(hkv):
            k_ptr = _offset(_t("sink_k"), head, (idx[:, None], d_offs[None, :]), (2, 3))
            v_ptr = _offset(_t("sink_v"), head, (idx[:, None], v_offs[None, :]), (2, 3))
            k_vals = _flatten(_t("sink_k"))[k_ptr].to(torch.float32)
            v_vals = _flatten(_t("sink_v"))[v_ptr].to(torch.float32)
            k_out[head] = torch.where(in_sink[:, None], k_vals, k_out[head].float())
            v_out[head] = torch.where(in_sink[:, None], v_vals, v_out[head].float())

    if quant_len > 0:
        rel = slot - sink_len
        in_quant = valid & (rel >= 0) & (rel < quant_len)
        rel_safe = torch.where(in_quant, rel, torch.zeros_like(rel))
        k_group = rel_safe // g
        k_off = rel_safe % g
        v_group = v_offs // g
        v_lane = v_offs % g
        for head in range(hkv):
            kp = _t("k_quant.payload")
            if key_bits == 8:
                k_index = k_group.unsqueeze(1) * kp.stride(2) + (k_off.unsqueeze(1) * kp.stride(3))
            else:
                k_index = k_group.unsqueeze(1) * kp.stride(2) + (
                    (k_off // 2).unsqueeze(1) * kp.stride(3)
                )
            k_index = k_index + d_offs[None, :] * kp.stride(4) + head * kp.stride(1)
            packed = _flatten(kp)[k_index].to(torch.int32)
            if key_bits == 8:
                code = packed.to(torch.float32)
            else:
                lane = (k_off % 2).unsqueeze(1)
                low = (packed & 0x0F).float()
                high = ((packed >> 4) & 0x0F).float()
                code = torch.where(lane == 0, low, high)
            ks = _t("k_quant.scale")
            kz = _t("k_quant.zero_point")
            scale_index = (
                k_group.unsqueeze(1) * ks.stride(2)
                + d_offs[None, :] * ks.stride(4)
                + head * ks.stride(1)
            )
            k_scale = _flatten(ks)[scale_index].to(torch.float32)
            k_zero = _flatten(kz)[scale_index].to(torch.float32)
            k_deq = (code * k_scale + k_zero).to(orig_dtype).float()
            k_out[head] = torch.where(in_quant[:, None], k_deq, k_out[head].float())

            vp = _t("v_quant.payload")
            if value_bits == 8:
                v_index = (
                    rel_safe.unsqueeze(1) * vp.stride(2)
                    + v_offs[None, :] * vp.stride(3)
                    + head * vp.stride(1)
                )
                v_packed = _flatten(vp)[v_index]
                vs = _t("v_quant.scale")
                v_scale_index = rel_safe * vs.stride(2) + head * vs.stride(1)
                v_scale = _flatten(vs)[v_scale_index].to(torch.float32)
                v_deq = (
                    v_packed.to(torch.float32) * v_scale.unsqueeze(1)
                ).to(orig_dtype).float()
            else:
                v_index = (
                    rel_safe.unsqueeze(1) * vp.stride(2)
                    + v_group[None, :] * vp.stride(3)
                    + (v_lane[None, :] // 2) * vp.stride(4)
                    + head * vp.stride(1)
                )
                v_packed = _flatten(vp)[v_index].to(torch.int32)
                low = (v_packed & 0x0F).float()
                high = ((v_packed >> 4) & 0x0F).float()
                v_code = torch.where((v_lane[None, :] % 2) == 0, low, high)
                vs = _t("v_quant.scale")
                vz = _t("v_quant.zero_point")
                v_scale_index = (
                    rel_safe.unsqueeze(1) * vs.stride(2)
                    + v_group[None, :] * vs.stride(3)
                    + head * vs.stride(1)
                )
                v_scale = _flatten(vs)[v_scale_index].to(torch.float32)
                v_zero = _flatten(vz)[v_scale_index].to(torch.float32)
                v_deq = (v_code * v_scale + v_zero).to(orig_dtype).float()
            v_out[head] = torch.where(in_quant[:, None], v_deq, v_out[head].float())

    if res_len > 0:
        rel = slot - (sink_len + quant_len)
        in_res = valid & (rel >= 0)
        idx = torch.where(in_res, rel, torch.zeros_like(rel))
        for head in range(hkv):
            k_ptr = _offset(_t("residual_k"), head, (idx[:, None], d_offs[None, :]), (2, 3))
            v_ptr = _offset(_t("residual_v"), head, (idx[:, None], v_offs[None, :]), (2, 3))
            k_vals = _flatten(_t("residual_k"))[k_ptr].to(torch.float32)
            v_vals = _flatten(_t("residual_v"))[v_ptr].to(torch.float32)
            k_out[head] = torch.where(in_res[:, None], k_vals, k_out[head].float())
            v_out[head] = torch.where(in_res[:, None], v_vals, v_out[head].float())

    return (
        k_out.to(orig_dtype).reshape(1, hkv, 1, ksel, dk),
        v_out.to(orig_dtype).reshape(1, hkv, 1, ksel, dv),
    )


def _emulated_kernel_math(
    query: torch.Tensor,
    cache: HHSAKiviCache,
    sel_slots: torch.Tensor,
    scaling: float,
    layer_idx: int = 0,
) -> torch.Tensor:
    """Torch emulation of the fused kernel's arithmetic (GPU-equivalent bf16 rounding).

    The kernel dequantizes, casts to the query dtype, rounds each `Q@K` dot and the scaled
    score to the query dtype, runs the softmax in FP32 and accumulates `P@V` in FP32 without
    rounding the probabilities. This reproduces that order so the CPU-only suite can validate
    the arithmetic even where Triton is unavailable.
    """
    k_gathered, v_gathered = cache.gather_dequantize_slots(layer_idx, sel_slots)
    geometry = cache.layer_geometry(layer_idx)
    hq = int(query.shape[1])
    n_rep = hq // int(geometry.num_kv_heads)
    qdtype = query.dtype
    k_rep = k_gathered[:, :, 0].to(qdtype).float().repeat_interleave(n_rep, dim=1)
    v_rep = v_gathered[:, :, 0].to(qdtype).float().repeat_interleave(n_rep, dim=1)
    scores = torch.einsum("bhd,bhkd->bhk", query[:, :, 0].float(), k_rep)
    scores = (scores.to(qdtype).float() * float(scaling)).to(qdtype).float()
    valid = sel_slots >= 0  # [1, 1, Ksel]
    scores = scores.masked_fill(~valid, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(valid.any(dim=-1, keepdim=True), probs, torch.zeros_like(probs))
    return torch.einsum("bhk,bhkd->bhd", probs, v_rep).unsqueeze(2).to(qdtype)


# ---------------------------------------------------------------------------
# CPU: module contract, geometry and launch plan
# ---------------------------------------------------------------------------


def test_module_is_stateless() -> None:
    """The kernel module must not own any parameter, buffer or `nn.Module`."""
    assert isinstance(TRITON_AVAILABLE, bool)
    for name, value in vars(kivi_kernel).items():
        assert not isinstance(value, torch.nn.Module), name
        if isinstance(value, type):
            assert not issubclass(value, torch.nn.Module), name
    assert not hasattr(kivi_kernel, "parameters")
    assert not hasattr(kivi_kernel, "state_dict")


def test_available_flag_matches_contract() -> None:
    expected = TRITON_AVAILABLE and torch.cuda.is_available()
    assert kivi_kernel.triton_kivi_sparse_available() is expected


@pytest.mark.parametrize("key_bits,value_bits", MIXED_SLOT_MODES, ids=MODE_IDS)
def test_layer_geometry_reports_physical_layout(key_bits: int, value_bits: int) -> None:
    cache, key, value = _build_cache(
        key_bits, value_bits, heads=3, tokens=180, dim_k=48, dim_v=32, dtype=torch.bfloat16
    )
    geometry = cache.layer_geometry(0)
    assert isinstance(geometry, KiviLayerGeometry)
    assert geometry == KiviLayerGeometry(
        batch_size=1,
        num_kv_heads=3,
        head_dim_k=48,
        head_dim_v=32,
        orig_dtype=torch.bfloat16,
    )
    assert geometry.orig_dtype is torch.bfloat16
    # A missing layer must still raise the cache's own KeyError.
    with pytest.raises(KeyError, match="no KIVI state"):
        cache.layer_geometry(1)


@pytest.mark.parametrize("key_bits,value_bits", MIXED_SLOT_MODES, ids=MODE_IDS)
def test_plan_geometry_and_constexprs(key_bits: int, value_bits: int) -> None:
    cache, _k, _v = _build_cache(key_bits, value_bits, tokens=200, dim_k=64, dim_v=64)
    assert cache.sink_tokens(0) == 4
    assert cache.quantized_tokens(0) == 176
    assert cache.residual_tokens(0) == 20
    query = _query(heads=4, dim_k=64)
    sel = _mixed_slots(cache, ksel=96)
    plan = kivi_kernel._prepare_decode_plan(query, cache, 0, sel, 0.125)

    assert plan.grid == (2,)  # Hq=4, n_rep=2 -> GROUP=2
    assert plan.group == 2
    assert plan.n_rep == 2
    assert plan.hkv == 2
    assert plan.dk == 64 and plan.dv == 64
    assert plan.block_k == 64  # min(64, next_pow2(96)) -> 64
    assert plan.total == 200
    assert plan.sink_len == 4 and plan.quant_len == 176 and plan.res_len == 20
    assert plan.key_bits == key_bits and plan.value_bits == value_bits
    assert plan.is_empty is False
    assert plan.constexprs == {
        "GROUP": 2,
        "KEY_BITS": key_bits,
        "VAL_BITS": value_bits,
        "HAS_SINK": True,
        "HAS_QUANT": True,
        "HAS_RES": True,
        "K_GROUP_SIZE": 8,
        "V_GROUP_SIZE": 8,
        "D": 64,
        "DV": 64,
        "BLOCK_D": 64,
        "BLOCK_DV": 64,
        "BLOCK_K": 64,
        "CACHE_FP32": True,
    }
    assert 2 <= plan.num_warps <= 8
    assert plan.num_stages == 1
    assert plan.out.shape == (1, 4, 1, 64)
    assert plan.out.dtype == torch.float32
    assert plan.args[-1] == 0.125


def test_plan_geometry_tracks_group_tile_and_warps() -> None:
    """`GROUP`/`BLOCK_K`/`num_warps` follow the documented CDNA3 rules."""
    # n_rep=8 -> GROUP=1; ksel=1 -> BLOCK_K=1; D=32 -> two warps.
    cache, _k, _v = _build_cache(8, 8, heads=2, tokens=64, dim_k=32, dim_v=32)
    query = _query(heads=16, dim_k=32)
    plan = kivi_kernel._prepare_decode_plan(query, cache, 0, torch.zeros((1, 1, 1), dtype=torch.long), 0.25)
    assert plan.n_rep == 8 and plan.group == 1 and plan.grid == (16,)
    assert plan.block_k == 1
    assert plan.num_warps == 2

    # n_rep=2 with a 256-wide head dim must not group (register budget).
    cache256, _k2, _v2 = _build_cache(8, 8, heads=2, tokens=128, dim_k=256, dim_v=256)
    plan256 = kivi_kernel._prepare_decode_plan(
        _query(heads=4, dim_k=256), cache256, 0,
        torch.zeros((1, 1, 64), dtype=torch.long), 0.0625,
    )
    assert plan256.n_rep == 2 and plan256.group == 1
    assert plan256.block_k == 64
    assert plan256.num_warps == 8  # 64 x 256 tile -> 8 warps
    assert plan256.constexprs["BLOCK_D"] == 256


def test_plan_is_empty_without_selection() -> None:
    cache, _k, _v = _build_cache(8, 8)
    query = _query()
    plan = kivi_kernel._prepare_decode_plan(
        query, cache, 0, torch.zeros((1, 1, 0), dtype=torch.long), 0.125
    )
    assert plan.is_empty is True
    out = kivi_kernel._launch_decode_plan(plan)
    assert out.shape == (1, 4, 1, 64)
    assert torch.count_nonzero(out) == 0


# ---------------------------------------------------------------------------
# CPU: exact payload addressing (the kernel's offset math in torch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key_bits,value_bits", MIXED_SLOT_MODES, ids=MODE_IDS)
def test_slot_dequant_addressing_matches_gather(
    key_bits: int, value_bits: int
) -> None:
    cache, _k, _v = _build_cache(
        key_bits, value_bits, seed=100 + key_bits * 10 + value_bits, tokens=180, dim_k=48, dim_v=32
    )
    sel = _mixed_slots(cache, ksel=90)
    expected_k, expected_v = cache.gather_dequantize_slots(0, sel)
    actual_k, actual_v = _kernel_slot_dequant(cache, sel)

    assert actual_k.shape == expected_k.shape == (1, 2, 1, 90, 48)
    assert actual_v.shape == expected_v.shape == (1, 2, 1, 90, 32)
    # Bit-exact: identical fp32 dequantization, identical cast to the stored dtype.
    assert torch.equal(actual_k, expected_k)
    assert torch.equal(actual_v, expected_v)
    # Coverage is real: sink, quantized groups (both INT4 nibble lanes) and residual.
    flat = sel[sel >= 0]
    assert bool((flat < 4).any())
    assert bool(((flat >= 4) & (flat < 180)).any())
    offsets = {(int(slot) - 4) % 8 for slot in flat.tolist() if 4 <= slot < 180}
    assert {0, 1, 6, 7}.issubset(offsets)


@pytest.mark.parametrize("key_bits,value_bits", MIXED_SLOT_MODES, ids=MODE_IDS)
def test_slot_dequant_addressing_padding_is_zero(key_bits: int, value_bits: int) -> None:
    cache, _k, _v = _build_cache(key_bits, value_bits, tokens=120, dim_k=32, dim_v=32)
    sel = torch.tensor([[[-1, 0, -7, 5, -1]]], dtype=torch.int64)
    k_dec, v_dec = _kernel_slot_dequant(cache, sel)
    padded = (sel < 0).unsqueeze(1).unsqueeze(-1).expand_as(k_dec)
    assert torch.count_nonzero(k_dec.masked_select(padded)) == 0
    padded_v = (sel < 0).unsqueeze(1).unsqueeze(-1).expand_as(v_dec)
    assert torch.count_nonzero(v_dec.masked_select(padded_v)) == 0


def test_slot_addressing_handles_zero_sink_and_no_residual() -> None:
    """`HAS_SINK=False` / `HAS_RES=False` must not shift the quantized region."""
    cache, _k, _v = _build_cache(
        8, 4, tokens=128, dim_k=32, dim_v=32, sink_tokens=0, recent_window=0, group_size=8
    )
    assert cache.sink_tokens(0) == 0
    assert cache.residual_tokens(0) == 0
    assert cache.quantized_tokens(0) == 128
    sel = torch.tensor([[[0, 1, 2, 7, 64, 127, -1]]], dtype=torch.int64)
    expected_k, expected_v = cache.gather_dequantize_slots(0, sel)
    actual_k, actual_v = _kernel_slot_dequant(cache, sel)
    assert torch.equal(actual_k, expected_k)
    assert torch.equal(actual_v, expected_v)


@pytest.mark.parametrize("scale_dtype", ["float16", "bfloat16", "float32"])
def test_slot_dequant_addressing_scale_dtypes(scale_dtype: str) -> None:
    """Scale dtype must not change the kernel's payload/scale/zero-point addressing."""
    cache, _k, _v = _build_cache(
        4, 4, tokens=180, dim_k=48, dim_v=32, scale_dtype=scale_dtype
    )
    sel = _mixed_slots(cache, ksel=90)
    expected_k, expected_v = cache.gather_dequantize_slots(0, sel)
    actual_k, actual_v = _kernel_slot_dequant(cache, sel)
    assert torch.equal(actual_k, expected_k)
    assert torch.equal(actual_v, expected_v)


# ---------------------------------------------------------------------------
# CPU: the kernel's arithmetic against the PyTorch reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("key_bits,value_bits", MIXED_SLOT_MODES, ids=MODE_IDS)
def test_emulated_kernel_math_matches_reference(key_bits: int, value_bits: int, dtype) -> None:
    cache, _k, _v = _build_cache(
        key_bits, value_bits, seed=200 + key_bits * 10 + value_bits, dtype=dtype,
        tokens=200, dim_k=64, dim_v=64,
    )
    query = _query(heads=4, dim_k=64, dtype=dtype)
    sel = _mixed_slots(cache, ksel=96)
    scaling = 64**-0.5
    expected = _reference(query, cache, sel, scaling)
    actual = _emulated_kernel_math(query, cache, sel, scaling)
    _assert_attention_close(actual, expected, dtype)


@pytest.mark.parametrize(
    "cache_dtype,query_dtype",
    [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)],
    ids=["bf16-cache-fp32-query", "fp32-cache-bf16-query"],
)
def test_emulated_kernel_math_mixed_cache_query_dtype(cache_dtype, query_dtype) -> None:
    """The reference's stored-dtype then query-dtype rounding order holds across dtypes."""
    cache, _k, _v = _build_cache(
        8, 4, seed=233, dtype=cache_dtype, tokens=200, dim_k=64, dim_v=64
    )
    query = _query(heads=4, dim_k=64, dtype=query_dtype)
    sel = _mixed_slots(cache, ksel=96)
    expected = _reference(query, cache, sel, 0.125)
    actual = _emulated_kernel_math(query, cache, sel, 0.125)
    _assert_attention_close(actual, expected, query_dtype)


def test_emulated_kernel_math_all_padding_row_is_zero() -> None:
    cache, _k, _v = _build_cache(8, 4, dtype=torch.bfloat16, tokens=120, dim_k=64, dim_v=64)
    query = _query(heads=4, dim_k=64, dtype=torch.bfloat16)
    sel = torch.full((1, 1, 16), -1, dtype=torch.int64)
    actual = _emulated_kernel_math(query, cache, sel, 0.125)
    assert torch.count_nonzero(actual) == 0
    assert not torch.isnan(actual).any()
    expected = _reference(query, cache, sel, 0.125)
    assert torch.count_nonzero(expected) == 0


# ---------------------------------------------------------------------------
# CPU: input validation and the unchanged dispatcher
# ---------------------------------------------------------------------------


def test_rejects_non_kivi_cache() -> None:
    query = _query()
    with pytest.raises(TypeError, match="HHSAKiviCache"):
        kivi_kernel._prepare_decode_plan(
            query, object(), 0, torch.zeros((1, 1, 2), dtype=torch.long), 0.125
        )


@pytest.mark.parametrize(
    "shape,error",
    [
        ((4, 1, 64), r"query must be \[1, Hq, 1, Dk\]"),
        ((2, 4, 1, 64), "exactly one batch element"),
        ((1, 4, 2, 64), "exactly one batch element"),
        ((1, 4, 1, 0), "query Dk must be in"),
        ((1, 4, 1, 257), "query Dk must be in"),
        ((1, 0, 1, 64), "query Hq must be >= 1"),
    ],
)
def test_rejects_wrong_query_shape(shape, error) -> None:
    cache, _k, _v = _build_cache(8, 8)
    with pytest.raises(ValueError, match=error):
        kivi_kernel._prepare_decode_plan(
            torch.randn(shape), cache, 0, torch.zeros((1, 1, 2), dtype=torch.long), 0.125
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64, torch.int32])
def test_rejects_unsupported_query_dtype(dtype) -> None:
    cache, _k, _v = _build_cache(8, 8)
    with pytest.raises(ValueError, match="query must be FP32 or BF16"):
        kivi_kernel._prepare_decode_plan(
            torch.zeros((1, 4, 1, 64), dtype=dtype), cache, 0,
            torch.zeros((1, 1, 2), dtype=torch.long), 0.125,
        )


@pytest.mark.parametrize(
    "slots,error",
    [
        (torch.zeros((1, 4), dtype=torch.long), r"sel_slots must be \[1, 1, Ksel\]"),
        (torch.zeros((2, 1, 2), dtype=torch.long), r"sel_slots must be \[1, 1, Ksel\]"),
        (torch.zeros((1, 1, 2), dtype=torch.float32), "int32 or int64"),
    ],
)
def test_rejects_bad_slots(slots, error) -> None:
    cache, _k, _v = _build_cache(8, 8)
    with pytest.raises(ValueError, match=error):
        kivi_kernel._prepare_decode_plan(_query(), cache, 0, slots, 0.125)


def test_rejects_bad_scaling_and_tensor_types() -> None:
    cache, _k, _v = _build_cache(8, 8)
    sel = torch.zeros((1, 1, 2), dtype=torch.long)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="scaling must be finite"):
            kivi_kernel._prepare_decode_plan(_query(), cache, 0, sel, bad)
    for bad in (True, "0.5"):
        with pytest.raises(TypeError, match="scaling must be a real number"):
            kivi_kernel._prepare_decode_plan(_query(), cache, 0, sel, bad)
    with pytest.raises(TypeError, match="query must be a torch.Tensor"):
        kivi_kernel._prepare_decode_plan([[0.0]], cache, 0, sel, 0.125)


def test_rejects_non_unique_slots_flag() -> None:
    cache, _k, _v = _build_cache(8, 8)
    with pytest.raises(ValueError, match="unique_slots=True"):
        kivi_kernel._prepare_decode_plan(
            _query(), cache, 0, torch.zeros((1, 1, 2), dtype=torch.long), 0.125,
            unique_slots=False,
        )


def test_rejects_gqa_and_head_dim_mismatch() -> None:
    cache, _k, _v = _build_cache(8, 8, heads=2, tokens=120, dim_k=64)
    sel = torch.zeros((1, 1, 2), dtype=torch.long)
    with pytest.raises(ValueError, match="multiple of KV heads"):
        kivi_kernel._prepare_decode_plan(_query(heads=5, dim_k=64), cache, 0, sel, 0.125)
    with pytest.raises(ValueError, match="cache Key head_dim"):
        kivi_kernel._prepare_decode_plan(_query(heads=4, dim_k=32), cache, 0, sel, 0.125)


def test_rejects_fp16_and_multi_batch_caches() -> None:
    fp16_cache, _k, _v = _build_cache(8, 8, tokens=64, dim_k=32, dtype=torch.float16)
    with pytest.raises(ValueError, match="BF16 or FP32 caches"):
        # FP32 query, FP16 cache: the query dtype is legal, the stored dtype is not.
        kivi_kernel._prepare_decode_plan(
            _query(heads=4, dim_k=32, dtype=torch.float32), fp16_cache, 0,
            torch.zeros((1, 1, 2), dtype=torch.long), 0.125,
        )

    batched, _k2, _v2 = _build_cache(8, 8, batch=2, tokens=64, dim_k=32)
    with pytest.raises(ValueError, match="single-sequence cache"):
        kivi_kernel._prepare_decode_plan(
            _query(heads=4, dim_k=32), batched, 0,
            torch.zeros((1, 1, 2), dtype=torch.long), 0.125,
        )


def test_rejects_inconsistent_region_storage() -> None:
    cache, _k, _v = _build_cache(8, 8, tokens=200, dim_k=32)
    assert cache.residual_tokens(0) > 0
    cache._layers[0].residual_k = None  # deliberately corrupt the invariant
    with pytest.raises(RuntimeError, match="inconsistent KIVI residual storage"):
        kivi_kernel._prepare_decode_plan(
            _query(heads=4, dim_k=32), cache, 0,
            torch.zeros((1, 1, 2), dtype=torch.long), 0.125,
        )


def test_rejects_stale_region_shapes() -> None:
    """A truncated or wrongly shaped region must fail instead of being read out of bounds."""
    cache, _k, _v = _build_cache(8, 8, tokens=200, dim_k=32, dim_v=32, heads=2)
    query = _query(heads=4, dim_k=32)
    sel = torch.zeros((1, 1, 2), dtype=torch.long)
    assert cache.sink_tokens(0) == 4

    cache._layers[0].sink_k = cache._layers[0].sink_k[:, :, :2].contiguous()
    with pytest.raises(ValueError, match="sink storage holds 2 tokens"):
        kivi_kernel._prepare_decode_plan(query, cache, 0, sel, 0.125)

    fresh, _k2, _v2 = _build_cache(8, 8, tokens=200, dim_k=32, dim_v=32, heads=2)
    fresh._layers[0].residual_k = fresh._layers[0].residual_k[:, :1].contiguous()
    with pytest.raises(ValueError, match=r"residual_k must be \[1, 2, T, 32\]"):
        kivi_kernel._prepare_decode_plan(query, fresh, 0, sel, 0.125)


def test_requires_a_cuda_query() -> None:
    cache, _k, _v = _build_cache(8, 8, tokens=64, dim_k=32)
    query = _query(heads=4, dim_k=32)  # CPU tensor
    sel = torch.zeros((1, 1, 2), dtype=torch.long)
    error = (
        ValueError if TRITON_AVAILABLE else RuntimeError
    )
    message = "must be a CUDA tensor" if TRITON_AVAILABLE else "triton is not available"
    with pytest.raises(error, match=message):
        kivi_kernel.triton_kivi_sparse_attention(query, cache, 0, sel, 0.125)


def test_dispatcher_keeps_reference_path_when_kernel_module_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed `try/except ImportError` in the cache module must leave the path working."""
    cache, _k, _v = _build_cache(8, 4, tokens=200, dim_k=64)
    query = _query(heads=4, dim_k=64)
    sel = _mixed_slots(cache, ksel=32)
    expected = _reference(query, cache, sel, 0.125)

    with monkeypatch.context() as scoped:
        scoped.setattr(hf_kivi_module, "triton_kivi_sparse_attention", None)
        scoped.setattr(hf_kivi_module, "triton_kivi_sparse_available", None)
        actual = hf_kivi_module.sparse_attention_from_kivi_slots(
            query, cache, 0, sel, 0.125, unique_slots=True
        )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_dispatcher_keeps_reference_path_on_cpu() -> None:
    """No dispatch without CUDA: the CPU path still matches dense-mask attention."""
    cache, _k, _v = _build_cache(8, 4, tokens=200, dim_k=64)
    query = _query(heads=4, dim_k=64)
    sel = _mixed_slots(cache, ksel=32)
    out = _reference(query, cache, sel, 0.125)
    assert out.shape == (1, 4, 1, 64)
    assert torch.isfinite(out).all()

    # tq > 1 and duplicates keep using the PyTorch path without touching the kernel module.
    stacked = torch.cat([query, query], dim=2)
    stacked_sel = torch.cat([sel, sel], dim=1)
    out2 = _reference(stacked, cache, stacked_sel, 0.125)
    assert out2.shape == (1, 4, 2, 64)
    duplicated = sel.clone()
    duplicated[0, 0, 1] = duplicated[0, 0, 0]
    out_dup = _reference(query, cache, duplicated, 0.125, unique_slots=False)
    assert out_dup.shape == (1, 4, 1, 64)


#: Every non-empty region-presence combination. Token counts are chosen so post-sink
#: completed groups quantize exactly where expected; in particular `tokens=20, sink=4,
#: group=8, window=0` is the true sink+quantized/no-residual case (144 would leave 4 residual).
_REGION_SPECS = (
    dict(group=8, window=0, sink=64, tokens=48, regions=(True, False, False)),
    dict(group=8, window=0, sink=0, tokens=144, regions=(False, True, False)),
    dict(group=8, window=64, sink=0, tokens=48, regions=(False, False, True)),
    dict(group=8, window=0, sink=4, tokens=20, regions=(True, True, False)),
    dict(group=8, window=64, sink=4, tokens=48, regions=(True, False, True)),
    dict(group=8, window=16, sink=0, tokens=48, regions=(False, True, True)),
    dict(group=8, window=16, sink=4, tokens=200, regions=(True, True, True)),
)
_REGION_IDS = (
    "sink-only",
    "quant-only",
    "residual-only",
    "sink-quant",
    "sink-residual",
    "quant-residual",
    "all-regions",
)


# ---------------------------------------------------------------------------
# Triton CPU interpreter: the real kernel source on CPU tensors
# ---------------------------------------------------------------------------


@requires_interpreter
@requires_triton
@pytest.mark.parametrize(
    "key_bits,value_bits,kv_heads,heads,tokens,dim_k,dim_v,ksel",
    [
        (8, 8, 2, 4, 200, 64, 64, 96),
        (8, 4, 2, 4, 200, 64, 32, 96),
        (4, 4, 2, 4, 200, 64, 64, 96),
        # Multi-tile Ksel (BLOCK_K=64 -> three tiles) with n_rep=4 (GROUP=1).
        (4, 4, 2, 8, 200, 32, 48, 150),
        # Single-slot selection clamps BLOCK_K to 1.
        (8, 4, 2, 2, 120, 32, 32, 1),
    ],
    ids=["k8v8", "k8v4", "k4v4", "k4v4-multitile-group1", "k8v4-ksel1"],
)
def test_interpreter_matches_reference(
    key_bits, value_bits, kv_heads, heads, tokens, dim_k, dim_v, ksel
) -> None:
    cache, _k, _v = _build_cache(
        key_bits, value_bits, heads=kv_heads, tokens=tokens, dim_k=dim_k, dim_v=dim_v
    )
    query = _query(heads=heads, dim_k=dim_k)
    sel = _mixed_slots(cache, ksel=ksel)
    scaling = dim_k**-0.5
    expected = _reference(query, cache, sel, scaling)
    actual = _kernel_attention(query, cache, sel, scaling)
    _assert_attention_close(actual, expected, torch.float32)


@requires_interpreter
@requires_triton
@pytest.mark.parametrize("spec", list(_REGION_SPECS), ids=_REGION_IDS)
def test_interpreter_region_combinations(spec) -> None:
    """The real kernel must match the reference for every non-empty region combination."""
    cache, _k, _v = _build_cache(
        8, 4, seed=350 + len(spec["regions"]), heads=2, tokens=spec["tokens"],
        dim_k=32, dim_v=32, group_size=spec["group"],
        recent_window=spec["window"], sink_tokens=spec["sink"],
    )
    assert (
        cache.sink_tokens(0) > 0,
        cache.quantized_tokens(0) > 0,
        cache.residual_tokens(0) > 0,
    ) == spec["regions"]
    query = _query(heads=4, dim_k=32)
    sel = _mixed_slots(cache, ksel=min(32, cache.tokens(0)), seed=71)
    expected = _reference(query, cache, sel, 0.125)
    actual = _kernel_attention(query, cache, sel, 0.125)
    _assert_attention_close(actual, expected, torch.float32)


@requires_interpreter
@requires_triton
def test_interpreter_noncontiguous_query_and_slots() -> None:
    cache, _k, _v = _build_cache(8, 4, tokens=200, dim_k=64, dim_v=32)
    padded_query = torch.randn((1, 4, 1, 128), generator=torch.Generator().manual_seed(31))
    query = padded_query[..., 1::2]
    assert not query.is_contiguous()
    base = torch.zeros((1, 1, 192), dtype=torch.int64)
    base[0, 0, 1::2] = _mixed_slots(cache, ksel=96)
    sel = base[..., 1::2]
    assert not sel.is_contiguous()
    expected = _reference(query, cache, sel, 0.125)
    actual = _kernel_attention(query, cache, sel, 0.125)
    _assert_attention_close(actual, expected, torch.float32)


@requires_interpreter
@requires_triton
def test_interpreter_all_padding_row_is_zero() -> None:
    cache, _k, _v = _build_cache(8, 4, tokens=120, dim_k=32, dim_v=32)
    query = _query(heads=4, dim_k=32)
    sel = torch.full((1, 1, 16), -1, dtype=torch.int64)
    out = _kernel_attention(query, cache, sel, 0.125)
    assert torch.count_nonzero(out) == 0
    assert not torch.isnan(out).any()

    # A single valid slot must survive the all-padding tiles around it.
    mixed = torch.full((1, 1, 80), -1, dtype=torch.int64)
    mixed[0, 0, 70] = 5
    mixed_out = _kernel_attention(query, cache, mixed, 0.125)
    expected = _reference(query, cache, mixed, 0.125)
    _assert_attention_close(mixed_out, expected, torch.float32)


@requires_interpreter
@requires_triton
def test_interpreter_does_not_gather_or_dequantize_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fused path must read the resident tensors itself (E3 without the gather)."""
    cache, _k, _v = _build_cache(8, 4, tokens=200, dim_k=64, dim_v=64)
    query = _query(heads=4, dim_k=64)
    sel = _mixed_slots(cache, ksel=32)
    expected = _reference(query, cache, sel, 0.125)

    def _explode(*_args, **_kwargs):
        raise AssertionError("the fused kernel must not call the gather/dequantize path")

    with monkeypatch.context() as scoped:
        scoped.setattr(HHSAKiviCache, "gather_dequantize_slots", _explode)
        scoped.setattr(HHSAKiviCache, "dequantize_full", _explode)
        actual = _kernel_attention(query, cache, sel, 0.125)
    _assert_attention_close(actual, expected, torch.float32)


@requires_interpreter
@requires_triton
def test_interpreter_bf16_smoke() -> None:
    """BF16 parity under the interpreter (loose: its bf16 conversion truncates, not RNE)."""
    cache, _k, _v = _build_cache(
        8, 4, tokens=200, dim_k=64, dim_v=64, dtype=torch.bfloat16
    )
    query = _query(heads=4, dim_k=64, dtype=torch.bfloat16)
    sel = _mixed_slots(cache, ksel=96)
    expected = _reference(query, cache, sel, 0.125)
    actual = _kernel_attention(query, cache, sel, 0.125)
    assert actual.dtype is torch.bfloat16
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    # Triton's CPU interpreter converts FP32->BF16 by truncation, so it cannot reproduce
    # PyTorch's round-to-nearest reference. CUDA/ROCm parity is asserted in the GPU tests.
    torch.testing.assert_close(actual, expected, atol=5e-2, rtol=5e-2)


#: Child entry point for `test_cpu_interpreter_parity`: restore the parent's DLL search
#: path (Windows needs it for torch), then run pytest on the interpreter tests only.
_INTERPRETER_CHILD = """
import os
import sys

for directory in os.environ.get("HHSA_CHILD_DLL_DIRS", "").split(os.pathsep):
    if directory and os.path.isdir(directory) and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(directory)
        except OSError:
            pass

import pytest

sys.exit(pytest.main(["-p", "no:cacheprovider", "-q", *sys.argv[1:]]))
"""


@requires_triton
@pytest.mark.skipif(INTERPRETER, reason="guards against recursive subprocess spawning")
def test_cpu_interpreter_parity() -> None:
    """Run the real kernel through Triton's CPU interpreter in a fresh process."""
    node_ids = [
        "tests/test_triton_kivi_sparse.py::test_interpreter_matches_reference",
        "tests/test_triton_kivi_sparse.py::test_interpreter_region_combinations",
        "tests/test_triton_kivi_sparse.py::test_interpreter_noncontiguous_query_and_slots",
        "tests/test_triton_kivi_sparse.py::test_interpreter_all_padding_row_is_zero",
        "tests/test_triton_kivi_sparse.py::test_interpreter_does_not_gather_or_dequantize_full",
        "tests/test_triton_kivi_sparse.py::test_interpreter_bf16_smoke",
    ]
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    # Forward the parent's import path (repository `src` + this venv's site-packages).
    search_path = [str(REPO_ROOT / "src")]
    search_path += [entry for entry in sys.path if entry and os.path.isdir(entry)]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(search_path))
    venv = REPO_ROOT / ".venv"
    dll_dirs = [
        venv / "Library" / "bin",
        venv / "Library" / "bin" / "pti",
        venv / "Lib" / "site-packages" / "torch" / "lib",
    ]
    env["HHSA_CHILD_DLL_DIRS"] = os.pathsep.join(str(d) for d in dll_dirs if d.is_dir())
    completed = subprocess.run(
        [sys.executable, "-c", _INTERPRETER_CHILD, *node_ids],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert completed.returncode == 0, (
        "TRITON_INTERPRET=1 subprocess failed\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert " passed" in completed.stdout


# ---------------------------------------------------------------------------
# CUDA/ROCm parity (ready for MI300X / gfx942)
# ---------------------------------------------------------------------------


def _required_matrix_cache(
    key_bits: int, value_bits: int, dtype: torch.dtype, *, device: torch.device
) -> tuple[HHSAKiviCache, torch.Tensor, torch.Tensor]:
    """`Hq=16, Hkv=8, D=128`, 2048 tokens: sink 4 + quantized 1856 + residual 188."""
    cache, key, value = _build_cache(
        key_bits,
        value_bits,
        seed=300 + key_bits * 10 + value_bits,
        heads=8,
        tokens=2048,
        dim_k=128,
        dim_v=128,
        dtype=dtype,
        device=device,
        group_size=64,
        recent_window=128,
        sink_tokens=4,
    )
    return cache, key, value


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("key_bits,value_bits", MIXED_SLOT_MODES, ids=MODE_IDS)
def test_cuda_parity_required_matrix(key_bits: int, value_bits: int, dtype) -> None:
    device = torch.device("cuda")
    cache, _k, _v = _required_matrix_cache(key_bits, value_bits, dtype, device=device)
    assert cache.sink_tokens(0) == 4
    assert cache.quantized_tokens(0) == 1856
    assert cache.residual_tokens(0) == 188

    query = _query(heads=16, dim_k=128, dtype=dtype, device=device)
    sel = _mixed_slots(cache, ksel=512, padding=3)
    scaling = 128**-0.5
    expected = _reference(query, cache, sel, scaling)
    actual = _kernel_attention(query, cache, sel, scaling)
    _assert_attention_close(actual, expected, dtype)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_cuda_parity_group_paths_and_head_dims(dtype) -> None:
    device = torch.device("cuda")
    configurations = [
        # Grouped path: Hq=16, Hkv=8 -> n_rep=2 -> GROUP=2, Dk=Dv=128.
        dict(heads=8, dim_k=128, dim_v=128, hq=16, ksel=256, group=64, window=96),
        # GROUP=1 (n_rep=8), MQA-style, Dk != Dv.
        dict(heads=2, dim_k=128, dim_v=64, hq=16, ksel=200, group=32, window=64),
        # GROUP=1 because the head dim exceeds the register budget.
        dict(heads=2, dim_k=256, dim_v=256, hq=8, ksel=70, group=16, window=32),
        # Small head dim, non-power-of-two Dv.
        dict(heads=3, dim_k=48, dim_v=96, hq=6, ksel=33, group=16, window=24),
    ]
    for index, spec in enumerate(configurations):
        cache, _k, _v = _build_cache(
            8, 4, seed=400 + index, heads=spec["heads"], tokens=600, dim_k=spec["dim_k"],
            dim_v=spec["dim_v"], dtype=dtype, device=device, group_size=spec["group"],
            recent_window=spec["window"], sink_tokens=4,
        )
        query = _query(heads=spec["hq"], dim_k=spec["dim_k"], dtype=dtype, device=device, seed=40 + index)
        sel = _mixed_slots(cache, ksel=spec["ksel"], seed=60 + index)
        scaling = spec["dim_k"] ** -0.5
        expected = _reference(query, cache, sel, scaling)
        actual = _kernel_attention(query, cache, sel, scaling)
        _assert_attention_close(actual, expected, dtype)


@requires_cuda
@pytest.mark.parametrize(
    "cache_dtype,query_dtype",
    [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)],
    ids=["bf16-cache-fp32-query", "fp32-cache-bf16-query"],
)
def test_cuda_parity_mixed_cache_query_dtype(cache_dtype, query_dtype) -> None:
    """Cross-dtype cache/query combinations keep the reference rounding order on GPU."""
    device = torch.device("cuda")
    cache, _k, _v = _build_cache(
        8, 4, seed=460, heads=2, tokens=400, dim_k=64, dim_v=64,
        dtype=cache_dtype, device=device, group_size=16, recent_window=32, sink_tokens=4,
    )
    query = _query(heads=4, dim_k=64, dtype=query_dtype, device=device, seed=46)
    sel = _mixed_slots(cache, ksel=128, seed=47)
    expected = _reference(query, cache, sel, 0.125)
    actual = _kernel_attention(query, cache, sel, 0.125)
    _assert_attention_close(actual, expected, query_dtype)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_cuda_parity_region_combinations(dtype) -> None:
    """Every `HAS_SINK` / `HAS_QUANT` / `HAS_RES` combination must be exact."""
    device = torch.device("cuda")
    configurations = list(_REGION_SPECS)
    for index, spec in enumerate(configurations):
        cache, _k, _v = _build_cache(
            8, 8, seed=500 + index, heads=2, tokens=spec["tokens"], dim_k=64, dim_v=64,
            dtype=dtype, device=device, group_size=spec["group"],
            recent_window=spec["window"], sink_tokens=spec["sink"],
        )
        assert (
            cache.sink_tokens(0) > 0,
            cache.quantized_tokens(0) > 0,
            cache.residual_tokens(0) > 0,
        ) == spec["regions"]
        query = _query(heads=4, dim_k=64, dtype=dtype, device=device, seed=50 + index)
        sel = _mixed_slots(cache, ksel=min(64, cache.tokens(0)), seed=70 + index)
        scaling = 0.125
        expected = _reference(query, cache, sel, scaling)
        actual = _kernel_attention(query, cache, sel, scaling)
        _assert_attention_close(actual, expected, dtype)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_cuda_all_padding_row_and_out_of_range_slots(dtype) -> None:
    device = torch.device("cuda")
    cache, _k, _v = _build_cache(
        8, 4, seed=600, heads=2, tokens=200, dim_k=64, dim_v=64, dtype=dtype, device=device
    )
    query = _query(heads=4, dim_k=64, dtype=dtype, device=device)

    all_padding = torch.full((1, 1, 32), -1, dtype=torch.int64, device=device)
    zero = _kernel_attention(query, cache, all_padding, 0.125)
    assert torch.count_nonzero(zero) == 0
    assert not torch.isnan(zero).any()

    # Strict validation must retain the reference error semantics when the fused path is
    # otherwise eligible: out-of-range non-negative slots are rejected before the launch.
    strict_bad = torch.tensor([[[0, cache.tokens(0) + 5, 7]]], dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match=r">= num_tokens"):
        hf_kivi_module.sparse_attention_from_kivi_slots(
            query, cache, 0, strict_bad, 0.125, unique_slots=True, strict_validation=True
        )

    # Out-of-range non-negative slots are read as padding (the kernel never loads them).
    total = cache.tokens(0)
    holes = torch.tensor([[[0, total + 5, 7, -1, total + 1000, 12]]], dtype=torch.int64, device=device)
    sanitised = torch.where((holes >= 0) & (holes < total), holes, torch.full_like(holes, -1))
    actual = _kernel_attention(query, cache, holes, 0.125)
    expected = _reference(query, cache, sanitised, 0.125)
    _assert_attention_close(actual, expected, dtype)


@requires_cuda
@pytest.mark.parametrize("key_bits,value_bits", MIXED_SLOT_MODES, ids=MODE_IDS)
def test_cuda_dispatch_uses_fused_kernel(key_bits: int, value_bits: int) -> None:
    device = torch.device("cuda")
    cache, _k, _v = _build_cache(
        key_bits, value_bits, seed=700, heads=8, tokens=2048, dim_k=128, dim_v=128,
        dtype=torch.bfloat16, device=device, group_size=64, recent_window=128, sink_tokens=4,
    )
    query = _query(heads=16, dim_k=128, dtype=torch.bfloat16, device=device)
    sel = _mixed_slots(cache, ksel=128)
    expected = _reference(query, cache, sel, 128**-0.5)

    calls: list[int] = []
    fused = hf_kivi_module.triton_kivi_sparse_attention
    assert fused is not None

    def _counting(*args, **kwargs):
        calls.append(1)
        return fused(*args, **kwargs)

    with torch.no_grad():
        with pytest.MonkeyPatch.context() as scoped:
            scoped.setattr(hf_kivi_module, "triton_kivi_sparse_attention", _counting)
            out = hf_kivi_module.sparse_attention_from_kivi_slots(
                query, cache, 0, sel, 128**-0.5, unique_slots=True, strict_validation=False
            )
            assert len(calls) == 1
            torch.testing.assert_close(out, expected, **_BF16_TOL)

            # CPU-resident slots are valid input for the reference (it copies them to the cache
            # device), so they must fall back rather than fail the kernel's same-device contract.
            cpu_slots_out = hf_kivi_module.sparse_attention_from_kivi_slots(
                query, cache, 0, sel.cpu(), 128**-0.5, unique_slots=True
            )
            torch.testing.assert_close(cpu_slots_out, expected, **_BF16_TOL)
            assert len(calls) == 1

            # Duplicates, a multi-token query and a grad-enabled caller must all fall back.
            duplicated = sel.clone()
            duplicated[0, 0, 1] = duplicated[0, 0, 0]
            hf_kivi_module.sparse_attention_from_kivi_slots(query, cache, 0, duplicated, 0.1)
            stacked = torch.cat([query, query], dim=2)
            stacked_sel = torch.cat([sel, sel], dim=1)
            hf_kivi_module.sparse_attention_from_kivi_slots(stacked, cache, 0, stacked_sel, 0.1)
            with torch.enable_grad():
                hf_kivi_module.sparse_attention_from_kivi_slots(
                    query, cache, 0, sel, 0.1, unique_slots=True
                )
            assert len(calls) == 1

        # The fused path must not reach the gather either.
        def _explode(*_args, **_kwargs):
            raise AssertionError("dispatched Decode must not call gather_dequantize_slots")

        with pytest.MonkeyPatch.context() as scoped:
            scoped.setattr(HHSAKiviCache, "gather_dequantize_slots", _explode)
            fused_out = hf_kivi_module.sparse_attention_from_kivi_slots(
                query, cache, 0, sel, 128**-0.5, unique_slots=True
            )
        torch.testing.assert_close(fused_out, expected, **_BF16_TOL)


@requires_cuda
def test_cuda_single_valid_slot_returns_v_exactly() -> None:
    """One valid slot must reproduce that slot's V row bit-for-bit (no extra rounding)."""
    device = torch.device("cuda")
    cache, _k, _v = _build_cache(
        8, 8, seed=800, heads=2, tokens=256, dim_k=128, dim_v=128,
        dtype=torch.bfloat16, device=device,
    )
    query = _query(heads=4, dim_k=128, dtype=torch.bfloat16, device=device, seed=81)
    # A single valid slot: the output must be that slot's V row exactly.
    sel = torch.tensor([[[37, -1, -1, -1]]], dtype=torch.int64, device=device)
    out = _kernel_attention(query, cache, sel, 0.0625)
    expected_v = cache.gather_dequantize_slots(0, sel)[1][:, :, 0, 0, :]
    expected = expected_v.repeat_interleave(2, dim=1).unsqueeze(2)
    assert torch.equal(out, expected)
