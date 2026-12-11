"""Phase 8A tests: opt-in runtime, static/graph Decode and zero-dict fast plans.

Covers `docs/hhsa_optimization_roadmap.md` §8 Wave 4 (`StaticCache` / HIP Graph /
CDNA3 single-kernel Decode) and the Phase 8A acceptance constraints:

* **(1) CDNA3 single-kernel Decode schedule** — `_select_triton_decode_schedule` keeps the
  exact Phase 7 `(split_k, grouped, block_k)` values with the flag off, selects
  `(False, False, 128)` only for HIP one-token Decode with `Ksel <= 512`, and
  `run_sparse_core_chunk` forwards the resulting `block_k`.
* **(2) Zero-dict fast Decode plan** — `HHSAKiviCache.layer_decode_view` returns direct tensor
  references without `live_tensors`' key dict, and `fast_plan=True` builds a launch plan that
  is field-for-field identical to the validated default planner while never touching
  `live_tensors`. `_triton_kivi_decode` enables it only for
  `use_fast_decode_plan and not strict_validation`.
* **(3) Fixed-shape zero-sync static Decode** — `StaticSparseDecodeBuffer` reproduces a dynamic
  causal reference for every position `0..20` across the `r=4` boundaries (dense fallback
  below `token_budget`, completed-block Top-K plus the fixed causal tail above it), never
  calls `.item()` or `torch.cat`, never reads or writes a future slot (poisoned with `1e4` /
  `NaN`), and `SparseDecodeGraphRunner` captures/replays a CUDA Graph with an eager fallback.

All features are opt-in and default to off; the tests assert the default values explicitly so
a regression that flips a default fails here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch

import hhsa.cache.hf_kivi_cache as hf_kivi_module
import hhsa.core.sparse_attention as sa
from hhsa.cache.hf_kivi_cache import (
    HHSAKiviCache,
    KiviLayerDecodeView,
    sparse_attention_from_kivi_slots,
)
from hhsa.cache.quantized_kv_cache import QuantizedKVConfig
from hhsa.cache.static_decode_graph import (
    CudaGraphBackend,
    SparseDecodeGraphRunner,
    StaticDecodeConfig,
    StaticSparseDecodeBuffer,
)
from hhsa.core.sparse_attention import _select_triton_decode_schedule, run_sparse_core_chunk
from hhsa.kernels.triton_kivi_sparse import _launch_decode_plan, _prepare_decode_plan
from hhsa.utils.device import set_seed

PHASE7 = "phase7"
PHASE8 = "phase8a"


# ===========================================================================
# (1) CDNA3 single-kernel Decode schedule
# ===========================================================================


def _phase7_schedule(
    tq_c: int, ksel: int, n_rep_c: int, head_dim: int
) -> tuple[bool, bool, int | None]:
    """The accepted Phase 7 schedule, written independently of the implementation."""
    split_k = tq_c == 1 and ksel >= 64
    grouped = (not split_k) and n_rep_c <= 2 and head_dim <= 128
    return split_k, grouped, None


@pytest.mark.parametrize(
    "tq_c,ksel,n_rep_c,head_dim",
    [
        (1, 1, 1, 128),
        (1, 4, 2, 128),
        (1, 64, 1, 128),
        (1, 512, 2, 128),
        (1, 513, 1, 128),
        (1, 1024, 2, 64),
        (2, 128, 1, 128),
        (4, 512, 4, 256),
        (16, 512, 8, 128),
    ],
)
def test_phase8_optin_off_keeps_phase7_schedule(
    tq_c: int, ksel: int, n_rep_c: int, head_dim: int
) -> None:
    """The default flag is off and is bit-identical to the Phase 7 formula on HIP and CUDA."""
    expected = _phase7_schedule(tq_c, ksel, n_rep_c, head_dim)
    for is_hip in (True, False):
        assert (
            _select_triton_decode_schedule(
                tq_c,
                ksel,
                n_rep_c,
                head_dim,
                is_hip=is_hip,
                rocm_single_kernel_decode=False,
            )
            == expected
        )


@pytest.mark.parametrize("ksel", [0, 1, 4, 63, 64, 128, 511, 512])
def test_phase8a_hip_short_decode_is_one_kernel_with_block_k_128(ksel: int) -> None:
    """HIP one-token Decode with `Ksel <= 512` uses the measured CDNA3 single-kernel shape."""
    assert _select_triton_decode_schedule(
        1, ksel, 1, 128, is_hip=True, rocm_single_kernel_decode=True
    ) == (False, False, 128)
    # n_rep/head_dim do not affect the opt-in branch (a single kernel tiles the key axis).
    assert _select_triton_decode_schedule(
        1, ksel, 4, 256, is_hip=True, rocm_single_kernel_decode=True
    ) == (False, False, 128)


@pytest.mark.parametrize(
    "tq_c,ksel,n_rep_c,head_dim,is_hip",
    [
        (1, 513, 1, 128, True),  # Ksel above the single-kernel window
        (1, 1024, 2, 128, True),
        (2, 128, 1, 128, True),  # Prefill/chunked query, never Decode
        (1, 512, 1, 128, False),  # CUDA, not CDNA3/HIP
    ],
)
def test_phase8a_optin_inapplicable_keeps_phase7_schedule(
    tq_c: int, ksel: int, n_rep_c: int, head_dim: int, is_hip: bool
) -> None:
    expected = _phase7_schedule(tq_c, ksel, n_rep_c, head_dim)
    assert (
        _select_triton_decode_schedule(
            tq_c,
            ksel,
            n_rep_c,
            head_dim,
            is_hip=is_hip,
            rocm_single_kernel_decode=True,
        )
        == expected
    )


def test_phase8a_run_sparse_core_chunk_forwards_block_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`run_sparse_core_chunk` threads the opt-in schedule into `triton_sparse_attention`."""
    set_seed(3)
    q = torch.randn(1, 2, 1, 8)
    k = torch.randn(1, 1, 4, 8)
    v = torch.randn(1, 1, 4, 8)
    slots = torch.tensor([[[0, 1, 2, 3]]], dtype=torch.int32)
    calls: list[dict[str, object]] = []

    def fake_kernel(q_chunk, k_raw, v_raw, sel_slots, scaling, **kwargs):
        calls.append(dict(kwargs))
        return torch.zeros_like(q_chunk)

    monkeypatch.setattr(sa, "triton_available", lambda: True)
    monkeypatch.setattr(sa, "triton_sparse_attention", fake_kernel)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.version, "hip", "gfx942")

    kwargs = dict(
        q_chunk=q,
        k_rep_t=None,
        v_rep=None,
        scaling=0.5,
        sel_mask=None,
        mask_chunk=None,
        q_pos_chunk=torch.tensor([[0]], dtype=torch.long),
        key_positions=torch.arange(4, dtype=torch.long).unsqueeze(0),
        layer_idx=0,
        out_dtype=torch.float32,
        dropout_p=0.0,
        training=False,
        return_attn_probs=False,
        observer=None,
        compute_teacher=False,
        core_kernel="triton",
        k_raw=k,
        v_raw=v,
        max_slots=4,
        sel_slots=slots,
    )
    run_sparse_core_chunk(**kwargs, rocm_single_kernel_decode=False)
    assert calls[-1]["split_k"] is False
    assert calls[-1]["grouped"] is True
    assert calls[-1]["block_k"] is None

    run_sparse_core_chunk(**kwargs, rocm_single_kernel_decode=True)
    assert calls[-1]["split_k"] is False
    assert calls[-1]["grouped"] is False
    assert calls[-1]["block_k"] == 128


def test_indexed_sparse_backend_defaults_rocm_flag_off_and_accepts_opt_in() -> None:
    """The single-kernel Decode schedule is carried by the backend and defaults to off."""
    from hhsa.core.indexer import IndexerBank, IndexerConfig

    bank = IndexerBank(
        hidden_size=8,
        num_layers=1,
        config=IndexerConfig(
            num_q_heads=2,
            num_k_heads=1,
            head_dim=4,
            block_size=R,
        ),
    )
    default = sa.IndexedSparseAttentionBackend(bank, TOKEN_BUDGET)
    assert default.rocm_single_kernel_decode is False
    opted_in = sa.IndexedSparseAttentionBackend(
        bank, TOKEN_BUDGET, rocm_single_kernel_decode=True
    )
    assert opted_in.rocm_single_kernel_decode is True


# ===========================================================================
# (2) Zero-dict `layer_decode_view` and `fast_plan` parity
# ===========================================================================


def _kivi_config(
    *,
    key_bits: int = 8,
    value_bits: int = 8,
    group_size: int = 4,
    recent_window: int = 8,
    sink_tokens: int = 2,
) -> QuantizedKVConfig:
    return QuantizedKVConfig(
        bits=8,
        group_size=group_size,
        scale_dtype="float16",
        quantize_recent_window=recent_window,
        key_bits=key_bits,
        value_bits=value_bits,
        key_quant_axis="per_channel",
        value_quant_axis="per_token",
        sink_tokens=sink_tokens,
    )


def _kivi_tensors(
    *, seed: int = 17, heads: int = 2, tokens: int = 24, dim_k: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    channel_scale = torch.logspace(-1.0, 0.5, dim_k)
    channel_scale[3] *= 20.0
    key = channel_scale[None, None, None, :] * torch.randn(
        (1, heads, tokens, dim_k), generator=gen
    )
    value = torch.randn((1, heads, tokens, dim_k), generator=gen)
    return key, value


def _build_kivi_cache(
    *, tokens: int = 24, use_fast_plan: bool = False, heads: int = 2, dim: int = 16
) -> HHSAKiviCache:
    cache = HHSAKiviCache(_kivi_config(), use_fast_decode_plan=use_fast_plan)
    key, value = _kivi_tensors(heads=heads, tokens=tokens, dim_k=dim)
    cache.append(0, key, value)
    return cache


def _decode_query_and_slots(
    *, heads: int = 4, dim: int = 16, slots: int = 8, tokens: int = 24
) -> tuple[torch.Tensor, torch.Tensor]:
    set_seed(23)
    query = torch.randn(1, heads, 1, dim)
    # Unique, in-range slots spanning the sink, quantized and residual regions.
    chosen = torch.linspace(0, tokens - 1, steps=slots).long().unique_consecutive()
    if int(chosen.numel()) < slots:
        chosen = torch.arange(slots, dtype=torch.long)
    return query, chosen.reshape(1, 1, -1)


def test_layer_decode_view_returns_direct_references_and_lengths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = _build_kivi_cache()
    live = cache.live_tensors(0)
    view = cache.layer_decode_view(0)
    assert isinstance(view, KiviLayerDecodeView)
    assert view.layer_idx == 0
    assert view.batch_size == cache.batch_size(0) == 1
    assert view.num_kv_heads == 2
    assert view.head_dim_k == view.head_dim_v == 16
    assert view.tokens == cache.tokens(0)
    assert view.sink_tokens == cache.sink_tokens(0)
    assert view.quantized_tokens == cache.quantized_tokens(0)
    assert view.residual_tokens == cache.residual_tokens(0)
    assert view.tokens == view.sink_tokens + view.quantized_tokens + view.residual_tokens
    for view_field, live_name in (
        ("sink_k", "layer0.sink_k"),
        ("sink_v", "layer0.sink_v"),
        ("residual_k", "layer0.residual_k"),
        ("residual_v", "layer0.residual_v"),
        ("k_payload", "layer0.k_quant.payload"),
        ("k_scale", "layer0.k_quant.scale"),
        ("k_zero_point", "layer0.k_quant.zero_point"),
        ("v_payload", "layer0.v_quant.payload"),
        ("v_scale", "layer0.v_quant.scale"),
        ("v_zero_point", "layer0.v_quant.zero_point"),
    ):
        if live_name not in live:  # absent optional metadata (e.g. INT8 Value zero point)
            assert getattr(view, view_field) is None, view_field
            continue
        assert live[live_name] is getattr(view, view_field), view_field
    assert view.geometry.orig_dtype is torch.float32
    assert view.num_tokens == view.tokens
    assert view.num_sink == view.sink_tokens
    assert view.num_quantized == view.quantized_tokens
    assert view.num_residual == view.residual_tokens

    # The view must not take the dict/key-string path at all.
    def _explode(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("layer_decode_view must not call live_tensors")

    monkeypatch.setattr(HHSAKiviCache, "live_tensors", _explode)
    second = cache.layer_decode_view(0)
    assert second.sink_k is view.sink_k
    assert second.tokens == view.tokens


def test_use_fast_decode_plan_defaults_off_and_is_opt_in() -> None:
    cache = _build_kivi_cache()
    assert cache.use_fast_decode_plan is False
    assert _build_kivi_cache(use_fast_plan=True).use_fast_decode_plan is True
    config = _kivi_config()
    object.__setattr__(config, "use_fast_decode_plan", True)  # HHSAKiviConfig-style carrier
    assert HHSAKiviCache(config).use_fast_decode_plan is True
    with pytest.raises(TypeError, match="use_fast_decode_plan"):
        HHSAKiviCache(_kivi_config(), use_fast_decode_plan=1)  # type: ignore[arg-type]


@dataclass(frozen=True)
class _PlanSnapshot:
    fields: dict[str, object]
    constexprs: dict[str, object]
    tensor_args: list[torch.Tensor]
    scalar_args: list[object]
    dtype: torch.dtype
    shape: tuple[int, ...]


def _snapshot_plan(plan) -> _PlanSnapshot:
    fields = {
        name: getattr(plan, name)
        for name in (
            "device",
            "grid",
            "num_warps",
            "num_stages",
            "ksel",
            "total",
            "dk",
            "dv",
            "hkv",
            "n_rep",
            "group",
            "block_k",
            "sink_len",
            "quant_len",
            "res_len",
            "key_bits",
            "value_bits",
            "is_empty",
        )
    }
    tensors = [arg for arg in plan.args if isinstance(arg, torch.Tensor)]
    scalars = [arg for arg in plan.args if not isinstance(arg, torch.Tensor)]
    return _PlanSnapshot(
        fields=fields,
        constexprs=dict(plan.constexprs),
        tensor_args=tensors,
        scalar_args=scalars,
        dtype=plan.out.dtype,
        shape=tuple(plan.out.shape),
    )


@pytest.mark.parametrize("key_bits,value_bits", [(8, 8), (8, 4), (4, 4)])
def test_fast_plan_is_field_identical_to_the_default_plan(
    monkeypatch: pytest.MonkeyPatch, key_bits: int, value_bits: int
) -> None:
    cache = HHSAKiviCache(_kivi_config(key_bits=key_bits, value_bits=value_bits))
    key, value = _kivi_tensors()
    cache.append(0, key, value)
    query, slots = _decode_query_and_slots()
    scale = 16 ** -0.5

    default_plan = _prepare_decode_plan(
        query, cache, 0, slots, scale, unique_slots=True, fast_plan=False
    )
    expected = _snapshot_plan(default_plan)

    # `fast_plan=True` must build the same plan without the `live_tensors` key dict.
    def _explode(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("fast_plan=True must not call live_tensors")

    monkeypatch.setattr(HHSAKiviCache, "live_tensors", _explode)
    fast_plan = _prepare_decode_plan(
        query, cache, 0, slots, scale, unique_slots=True, fast_plan=True
    )
    got = _snapshot_plan(fast_plan)
    assert got.fields == expected.fields
    assert got.constexprs == expected.constexprs
    assert got.scalar_args == expected.scalar_args
    assert got.dtype is expected.dtype
    assert got.shape == expected.shape
    assert len(got.tensor_args) == len(expected.tensor_args)
    for index, (left, right) in enumerate(
        zip(got.tensor_args, expected.tensor_args)
    ):
        assert left.shape == right.shape, index
        assert left.dtype == right.dtype, index
        assert left.device == right.device, index
        assert left.stride() == right.stride(), index
        if left is fast_plan.out:
            assert right is default_plan.out, index
        else:
            # Cache references are the same live tensors in both plans.
            assert left is right, index
    # And the plan is executable/launchable through the shared launcher (CPU interpreter not
    # required to inspect it: an empty plan launches nothing and returns the zero output).
    empty = _prepare_decode_plan(
        query,
        cache,
        0,
        torch.empty((1, 1, 0), dtype=torch.int64),
        scale,
        fast_plan=True,
    )
    assert empty.is_empty
    assert torch.equal(_launch_decode_plan(empty), torch.zeros_like(empty.out))


def test_fast_plan_rejects_non_bool() -> None:
    cache = _build_kivi_cache()
    query, slots = _decode_query_and_slots()
    with pytest.raises(TypeError, match="fast_plan"):
        _prepare_decode_plan(
            query, cache, 0, slots, 0.25, unique_slots=True, fast_plan=1  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "cache_fast,strict_validation,expected",
    [
        (True, False, True),
        (True, True, False),
        (False, False, False),
        (False, True, False),
    ],
)
def test_triton_decode_enables_fast_plan_only_for_zero_sync_callers(
    monkeypatch: pytest.MonkeyPatch,
    cache_fast: bool,
    strict_validation: bool,
    expected: bool,
) -> None:
    """`_triton_kivi_decode` passes `fast_plan=use_fast_decode_plan and not strict`."""
    cache = _build_kivi_cache(use_fast_plan=cache_fast)
    query, slots = _decode_query_and_slots()
    calls: list[dict[str, object]] = []

    def fake_kernel(query_arg, cache_arg, layer_arg, slot_arg, scale_arg, **kwargs):
        calls.append(dict(kwargs))
        return torch.zeros_like(query_arg)

    monkeypatch.setattr(hf_kivi_module, "triton_kivi_sparse_attention", fake_kernel)
    monkeypatch.setattr(hf_kivi_module, "triton_kivi_sparse_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    with torch.no_grad():
        out = hf_kivi_module._triton_kivi_decode(
            query,
            cache,
            0,
            slots,
            0.25,
            unique_slots=True,
            strict_validation=strict_validation,
        )
    assert isinstance(out, torch.Tensor)
    assert calls and calls[-1]["unique_slots"] is True
    assert calls[-1]["fast_plan"] is expected


def test_sparse_attention_from_kivi_slots_reference_path_unchanged() -> None:
    """The strict default reference path still computes exact sparse attention."""
    cache = HHSAKiviCache(_kivi_config())
    key, value = _kivi_tensors()
    cache.append(0, key, value)
    query, slots = _decode_query_and_slots(heads=2)
    got = sparse_attention_from_kivi_slots(
        query, cache, 0, slots, 0.25, strict_validation=True
    )
    k, v = cache.dequantize_full(0)
    slot_list = slots[0, 0].tolist()
    k_sel = k[0][:, slot_list]  # [Hkv, Ksel, D]
    v_sel = v[0][:, slot_list]
    n_rep = int(query.shape[1]) // int(k_sel.shape[0])
    k_rep = k_sel.repeat_interleave(n_rep, dim=0).to(torch.float32)
    v_rep = v_sel.repeat_interleave(n_rep, dim=0).to(torch.float32)
    scores = torch.einsum("hqd,hkd->hqk", query[0], k_rep) * 0.25
    probs = torch.softmax(scores, dim=-1)
    expected = torch.einsum("hqk,hkd->hqd", probs, v_rep).unsqueeze(0)
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


# ===========================================================================
# (3) StaticSparseDecodeBuffer: fixed shapes, selection and causal parity
# ===========================================================================

R = 4
TOKEN_BUDGET = 16
MAX_CACHE = 64
HEAD_DIM = 8
HQ = 2
HKV = 1


def _static_cfg(**overrides) -> StaticDecodeConfig:
    base = dict(
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=HEAD_DIM,
        max_cache_len=MAX_CACHE,
        block_size=R,
        token_budget=TOKEN_BUDGET,
        indexer_head_dim=HEAD_DIM,
    )
    base.update(overrides)
    return StaticDecodeConfig(**base)


def _fixed_step_inputs(count: int) -> list[dict[str, torch.Tensor]]:
    """Identical input stream for repeated/parallel runs (selection scores well spaced)."""
    inputs: list[dict[str, torch.Tensor]] = []
    for step in range(count):
        set_seed(7000 + step)
        block = step // R
        inputs.append(
            dict(
                k_new=torch.randn(1, HKV, 1, HEAD_DIM),
                v_new=torch.randn(1, HKV, 1, HEAD_DIM),
                idx_raw=torch.randn(1, 1, HEAD_DIM) + 0.5 * block,
                query=torch.randn(1, HQ, 1, HEAD_DIM),
                idx_query=torch.full((1, 1, 1, HEAD_DIM), 0.5),
            )
        )
    return inputs


class _DynamicReference:
    """Dynamic-length causal reference: append + mean-pool blocks + sparse attention."""

    def __init__(self, config: StaticDecodeConfig) -> None:
        self.config = config
        self.r = int(config.block_size)
        self.k_budget = int(config.token_budget)
        self.n_blocks = int(config.num_blocks)
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.raws: list[torch.Tensor] = []
        self.scale = float(config.scaling) if config.scaling else float(HEAD_DIM) ** -0.5

    @property
    def pos(self) -> int:
        return len(self.raws) - 1

    def append(self, tensors: dict[str, torch.Tensor]) -> None:
        self.keys.append(tensors["k_new"].reshape(HKV, HEAD_DIM))
        self.values.append(tensors["v_new"].reshape(HKV, HEAD_DIM))
        self.raws.append(tensors["idx_raw"].reshape(-1))

    def block_key(self, block: int, observed: int | None = None) -> torch.Tensor:
        end = (block + 1) * self.r if observed is None else observed
        return torch.stack(self.raws[block * self.r : end]).mean(dim=0)

    def complete_block_scores(self, idx_query: torch.Tensor) -> torch.Tensor:
        # A block is only selectable once the position has moved into a later block
        # (`blk < pos // r`); the current block is covered by the fixed causal tail instead.
        n_complete = self.pos // self.r
        if n_complete == 0:
            return torch.empty(0)
        keys = torch.stack([self.block_key(b) for b in range(n_complete)])
        return (keys * idx_query.reshape(-1)).sum(dim=-1)

    def selection(self, block_scores: torch.Tensor) -> tuple[list[int], list[int]]:
        """Return `(selected_blocks, slots)` exactly as the static contract defines them."""
        pos = self.pos
        n_complete = pos // self.r
        scores = torch.full((max(n_complete, self.n_blocks),), float("-inf"))
        scores[: int(block_scores.numel())] = block_scores
        if n_complete > 0 and self.config.mandatory_sink_blocks > 0:
            scores[0] = float("inf")
        top_vals, top_idx = torch.topk(scores, k=self.n_blocks)
        valid_blocks = sorted(
            int(index)
            for value, index in zip(top_vals.tolist(), top_idx.tolist())
            if not (math.isinf(value) and value < 0)
        )
        blocks = valid_blocks + [-1] * (self.n_blocks - len(valid_blocks))
        # The block Top-K is computed for diagnostics in every regime; the dense fallback only
        # changes which slot tensor the attention reads.
        if pos + 1 <= self.k_budget:
            slots = list(range(pos + 1)) + [-1] * (self.k_budget - pos - 1)
            return blocks, slots
        selected: list[int] = []
        for index in valid_blocks:
            selected.extend(index * self.r + i for i in range(self.r))
        tail_start = n_complete * self.r
        selected.extend(
            p for p in range(tail_start, min(tail_start + self.r, pos + 1))
        )
        selected.extend([-1] * (self.k_budget - len(selected)))
        return blocks, selected

    def attention(self, slots: list[int], query: torch.Tensor) -> torch.Tensor:
        k_all = torch.stack(self.keys).permute(1, 0, 2)  # [Hkv, T, D]
        v_all = torch.stack(self.values).permute(1, 0, 2)
        gather_slots = torch.tensor([max(slot, 0) for slot in slots], dtype=torch.long)
        k_sel = k_all[:, gather_slots]
        v_sel = v_all[:, gather_slots]
        n_rep = HQ // HKV
        k_rep = k_sel.repeat_interleave(n_rep, dim=0).to(torch.float32)
        v_rep = v_sel.repeat_interleave(n_rep, dim=0).to(torch.float32)
        scores = torch.einsum("hqd,hkd->hqk", query[0].to(torch.float32), k_rep)
        scores = scores * self.scale
        mask = torch.tensor([slot < 0 for slot in slots], dtype=torch.bool)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hqk,hkd->hqd", probs, v_rep).unsqueeze(0)


def test_static_buffer_contract_shapes_and_defaults() -> None:
    config = StaticDecodeConfig(
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        max_cache_len=4096,
        indexer_head_dim=64,
        indexer_raw_head_dim=64,
    )
    assert config.block_size == R
    assert config.token_budget == 512
    assert config.mandatory_sink_blocks == 1
    assert config.num_blocks == (512 - 4) // 4 == 127
    assert config.max_blocks == 4096 // 4 == 1024
    buffer = StaticSparseDecodeBuffer(config)
    assert buffer.shapes() == {
        "k": (1, 2, 4096, 128),
        "v": (1, 2, 4096, 128),
        "idx_block_k": (1, 1, 1024, 64),
        "idx_raw_tail": (1, 4, 64),
        "pos": (1,),
        "slots": (1, 512),
        "out": (1, 8, 1, 128),
    }
    assert buffer.pos.item() == 0
    assert buffer.pos_tensor is buffer.pos
    assert buffer.pos_tensor.shape == (1,)
    assert buffer.pos_tensor.device == buffer.k.device
    assert buffer.blk_arange.shape == (1024,)
    assert buffer.slots.shape == (1, 512)
    assert buffer.valid.tolist() == [[False] * 512]
    assert buffer.scaling == pytest.approx(128 ** -0.5)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"num_q_heads": 3, "num_kv_heads": 2}, "multiple of num_kv_heads"),
        ({"token_budget": 15}, "multiple of block_size"),
        ({"token_budget": 4}, "at least 2 \\* block_size"),
        ({"max_cache_len": 63}, "multiple of block_size"),
        ({"max_cache_len": 8}, "must be >= token_budget"),
        ({"mandatory_sink_blocks": 0}, "mandatory_sink_blocks"),
        ({"mandatory_sink_blocks": 9}, "exceeds"),
        ({"indexer_head_dim": 0}, "indexer head dimensions"),
        ({"block_size": 0}, "block_size"),
        ({"scaling": 0.0}, "scaling"),
    ],
)
def test_static_config_rejects_invalid_shapes(overrides, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        StaticSparseDecodeBuffer(_static_cfg(**overrides))


def test_static_buffer_multi_step_parity_across_r4_boundaries() -> None:
    """Dynamic reference parity for every position 0..20, including all `r=4` crossings."""
    config = _static_cfg()
    buffer = StaticSparseDecodeBuffer(config)
    reference = _DynamicReference(config)
    steps = _fixed_step_inputs(21)
    n_selected = int(config.num_blocks)

    for pos, tensors in enumerate(steps):
        out = buffer.step(**tensors).clone()
        reference.append(tensors)

        # Indexer score parity for every complete block and the partial current block.
        manual_scores = reference.complete_block_scores(tensors["idx_query"])
        n_complete = pos // R
        if n_complete:
            torch.testing.assert_close(
                buffer.block_scores[0, :n_complete],
                manual_scores,
                atol=1e-6,
                rtol=1e-6,
            )
        torch.testing.assert_close(
            buffer.idx_block_k[0, 0, pos // R],
            reference.block_key(pos // R, observed=min(pos + 1, (pos // R + 1) * R)),
            atol=1e-6,
            rtol=1e-6,
        )

        # Selection and slot layout parity.
        blocks, slots = reference.selection(manual_scores)
        assert buffer.selected_blocks[0].tolist() == blocks, pos
        assert buffer.slots[0].tolist() == slots, pos

        # Contract-level invariants.
        valid_slots = [slot for slot in slots if slot >= 0]
        assert len(valid_slots) == len(set(valid_slots)), f"duplicate slot at pos={pos}"
        assert all(0 <= slot <= pos for slot in valid_slots)
        if pos + 1 <= TOKEN_BUDGET:
            assert valid_slots == list(range(pos + 1))
            assert len(valid_slots) == pos + 1
        else:
            tail_len = pos % R + 1
            assert len(valid_slots) == n_selected * R + tail_len
            for block in blocks:
                if block >= 0:
                    assert block < pos // R, (pos, block)
        assert 0 in [block for block in blocks if block >= 0] or pos // R == 0

        expected = reference.attention(slots, tensors["query"])
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
        assert bool(torch.isfinite(out).all()), pos
        assert int(buffer.pos.item()) == pos + 1


def test_static_buffer_dense_fallback_switches_at_token_budget() -> None:
    config = _static_cfg()
    buffer = StaticSparseDecodeBuffer(config)
    steps = _fixed_step_inputs(TOKEN_BUDGET + 2)
    for pos, tensors in enumerate(steps):
        buffer.step(**tensors)
        valid = buffer.valid[0]
        assert int(valid.sum()) == (pos + 1 if pos + 1 <= TOKEN_BUDGET else config.num_blocks * R + pos % R + 1)
        if pos + 1 <= TOKEN_BUDGET:
            assert buffer.slots[0, : pos + 1].tolist() == list(range(pos + 1))
        else:
            # The last r slots are the causal tail of the current block, padded with -1.
            tail = buffer.slots[0, -R:].tolist()
            start = (pos // R) * R
            expected_tail = [p if p <= pos else -1 for p in range(start, start + R)]
            assert tail == expected_tail
        assert int(buffer.pos.item()) == pos + 1


def test_static_buffer_forces_mandatory_sink_block() -> None:
    """Block 0 is selected even when every other block scores higher."""
    config = _static_cfg()
    buffer = StaticSparseDecodeBuffer(config)
    for step in range(TOKEN_BUDGET + 4):
        block = step // R
        raw = (
            torch.zeros((1, 1, HEAD_DIM))
            if block == 0
            else torch.full((1, 1, HEAD_DIM), 4.0 + block)
        )
        buffer.step(
            torch.randn(1, HKV, 1, HEAD_DIM),
            torch.randn(1, HKV, 1, HEAD_DIM),
            raw,
            query=torch.randn(1, HQ, 1, HEAD_DIM),
            idx_query=torch.ones((1, 1, 1, HEAD_DIM)),
        )
        if step >= TOKEN_BUDGET:
            selected = [b for b in buffer.selected_blocks[0].tolist() if b >= 0]
            assert selected == sorted(selected)
            # Three blocks fit the budget: the forced sink plus the two highest others.
            assert selected == [0, 2, 3], (step, selected)
            assert buffer.block_scores[0, 0].item() == pytest.approx(0.0)
            assert buffer.block_scores[0, 1].item() > 0.0


def test_static_buffer_step_uses_no_item_and_no_cat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _static_cfg()
    buffer = StaticSparseDecodeBuffer(config)
    steps = _fixed_step_inputs(21)
    outputs: list[torch.Tensor] = []

    def _no_item(self):  # type: ignore[no-untyped-def]
        raise AssertionError("Tensor.item() must not be called on the Decode path")

    def _no_cat(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("torch.cat must not be called on the Decode path")

    monkeypatch.setattr(torch.Tensor, "item", _no_item)
    monkeypatch.setattr(torch, "cat", _no_cat)
    for tensors in steps:
        outputs.append(buffer.step(**tensors).clone())
    assert len(outputs) == 21
    assert int(buffer.pos.sum().detach().cpu()) == 21
    assert all(bool(torch.isfinite(out).all()) for out in outputs)


def test_static_buffer_does_not_read_or_write_future_slots() -> None:
    """Future K/V and Indexer storage poisoned with `1e4`/`NaN` never leaks into a step."""
    config = _static_cfg()
    clean = StaticSparseDecodeBuffer(config)
    poisoned = StaticSparseDecodeBuffer(config)
    poisoned.k.fill_(float("nan"))
    poisoned.v.fill_(1e4)
    poisoned.k[0, 0, ::2, 0] = 1e4
    poisoned.v[0, 0, 1::2, 0] = float("nan")
    poisoned.idx_block_k.fill_(float("nan"))
    poisoned.idx_raw_tail.fill_(float("nan"))
    future_k = poisoned.k[:, :, 5:, :].clone()
    future_v = poisoned.v[:, :, 5:, :].clone()

    steps = _fixed_step_inputs(21)
    for pos, tensors in enumerate(steps):
        expected = clean.step(**tensors).clone()
        got = poisoned.step(**tensors).clone()
        assert torch.equal(got, expected), f"poison leaked at pos={pos}"
        assert bool(torch.isfinite(got).all()), pos
        # Public `block_scores` must also mask incomplete/future blocks to `-inf` (no NaN leak).
        assert torch.equal(poisoned.block_scores, clean.block_scores), f"block_scores leaked at pos={pos}"
        assert not bool(torch.isnan(poisoned.block_scores).any()), pos
        # Completed-block selection can never cite a block at/after the current one.
        for block in poisoned.selected_blocks[0].tolist():
            assert block < 0 or block < pos // R

    # Slots at/after the current position were never overwritten.
    _assert_same_including_nan(
        poisoned.k[:, :, 21:, :], future_k[:, :, 16:, :]
    )
    _assert_same_including_nan(
        poisoned.v[:, :, 21:, :], future_v[:, :, 16:, :]
    )
    assert bool(torch.isnan(poisoned.idx_block_k[0, 0, 6]).all())


def _assert_same_including_nan(left: torch.Tensor, right: torch.Tensor) -> None:
    """`torch.equal` plus NaN-position equality (NaN != NaN makes `equal` useless there)."""
    assert torch.equal(torch.isnan(left), torch.isnan(right))
    assert torch.equal(
        torch.nan_to_num(left, nan=0.0), torch.nan_to_num(right, nan=0.0)
    )


def test_static_buffer_reset_restores_initial_state() -> None:
    config = _static_cfg()
    buffer = StaticSparseDecodeBuffer(config)
    first = [buffer.step(**t).clone() for t in _fixed_step_inputs(9)]
    buffer.reset()
    assert int(buffer.pos.item()) == 0
    assert buffer.valid.tolist() == [[False] * TOKEN_BUDGET]
    second = [buffer.step(**t).clone() for t in _fixed_step_inputs(9)]
    for left, right in zip(first, second):
        assert torch.equal(left, right)


def test_static_buffer_block_pool_maps_the_raw_tail() -> None:
    config = _static_cfg(indexer_head_dim=4, indexer_raw_head_dim=8)
    with pytest.raises(ValueError, match="block_pool"):
        StaticSparseDecodeBuffer(config)
    calls: list[torch.Tensor] = []

    def pool(raw: torch.Tensor) -> torch.Tensor:
        calls.append(raw.detach().clone())
        return raw.reshape(1, 1, 2, 4).mean(dim=2)

    buffer = StaticSparseDecodeBuffer(config, block_pool=pool)
    tensors = _fixed_step_inputs(1)[0]
    tensors["idx_raw"] = torch.randn(1, 1, 8)
    tensors["idx_query"] = torch.full((1, 1, 1, 4), 0.5)
    buffer.step(**tensors)
    assert calls and calls[0].shape == (1, 1, 8)
    assert buffer.idx_block_k.shape == (1, 1, 16, 4)


# ===========================================================================
# (4) SparseDecodeGraphRunner: CUDA Graph + CPU reference fallback
# ===========================================================================


class _UnavailableBackend:
    name = "stub-unavailable"

    def is_available(self) -> bool:
        return False

    def unavailable_reason(self) -> str:
        return "test backend: no graphics device"

    def capture(self, step_fn):  # type: ignore[no-untyped-def]
        raise AssertionError("capture must not be attempted when is_available() is False")

    def replay(self, graph) -> None:  # type: ignore[no-untyped-def]
        raise AssertionError("no graph can exist")


class _StubGraphBackend:
    """Records capture/replay calls and executes the captured callable like a real graph."""

    name = "stub-graph"

    def __init__(self) -> None:
        self.capture_calls = 0
        self.replay_calls = 0
        self.step_fn = None

    def is_available(self) -> bool:
        return True

    def unavailable_reason(self) -> str:
        return ""

    def capture(self, step_fn):  # type: ignore[no-untyped-def]
        self.capture_calls += 1
        self.step_fn = step_fn
        step_fn()  # capture warm-up executes the body once, as CUDAGraph capture does
        return object()

    def replay(self, graph) -> None:  # type: ignore[no-untyped-def]
        self.replay_calls += 1
        assert self.step_fn is not None
        self.step_fn()


class _FailingBackend(_StubGraphBackend):
    name = "stub-failing"

    def capture(self, step_fn):  # type: ignore[no-untyped-def]
        raise RuntimeError("capture boom")


def test_graph_runner_reports_unavailable_backend_and_falls_back() -> None:
    config = _static_cfg()
    buffer = StaticSparseDecodeBuffer(config)
    runner = SparseDecodeGraphRunner(buffer, backend=_UnavailableBackend())
    assert runner.backend_name == "stub-unavailable"
    assert runner.capture() is False
    assert runner.is_captured is False
    assert "no graphics device" in runner.capture_reason
    # capture() is idempotent and never raises for an unavailable backend.
    assert runner.capture() is False
    first = _fixed_step_inputs(1)[0]
    runner.load_inputs(**first)
    reference = StaticSparseDecodeBuffer(config)
    expected = reference.step(**first).clone()
    got = runner.replay()
    assert torch.equal(got, expected)
    assert torch.equal(got, buffer.out)


def test_graph_runner_captures_and_replays_through_backend() -> None:
    config = _static_cfg()
    buffer = StaticSparseDecodeBuffer(config)
    reference = StaticSparseDecodeBuffer(config)
    backend = _StubGraphBackend()
    runner = SparseDecodeGraphRunner(buffer, backend=backend)
    steps = _fixed_step_inputs(3)

    runner.load_inputs(**steps[0])
    assert runner.capture() is True
    assert runner.is_captured is True
    assert runner.capture_reason == ""
    assert backend.capture_calls == 1
    # Warming up during capture executes the step; the runner restores `pos` and the raw tail.
    assert int(buffer.pos.item()) == 0
    assert torch.count_nonzero(buffer.idx_raw_tail) == 0

    for index, tensors in enumerate(steps):
        runner.load_inputs(**tensors)
        got = runner.replay().clone()
        expected = reference.step(**tensors).clone()
        assert torch.equal(got, expected), index
        assert int(buffer.pos.item()) == index + 1
    assert backend.replay_calls == len(steps)
    assert runner.capture() is True  # already captured
    assert backend.capture_calls == 1


def test_graph_runner_capture_failure_uses_eager_fallback() -> None:
    config = _static_cfg()
    buffer = StaticSparseDecodeBuffer(config)
    reference = StaticSparseDecodeBuffer(config)
    runner = SparseDecodeGraphRunner(buffer, backend=_FailingBackend())
    steps = _fixed_step_inputs(4)
    runner.load_inputs(**steps[0])
    assert runner.capture() is False
    assert runner.is_captured is False
    assert "capture boom" in runner.capture_reason
    for tensors in steps:
        got = runner.step(**tensors).clone()
        expected = reference.step(**tensors).clone()
        assert torch.equal(got, expected)
    runner.release_graph()
    assert runner.capture_reason == "capture not attempted"
    assert runner.capture() is False  # the failing backend is retried and fails again


def test_cuda_graph_backend_reflects_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = CudaGraphBackend()
    assert backend.is_available() is torch.cuda.is_available()
    if not backend.is_available():
        assert "CUDA" in backend.unavailable_reason()
        with pytest.raises(RuntimeError, match="CUDA"):
            backend.capture(lambda: None)
    # Even on a CUDA host, a CPU buffer must NOT capture an empty CUDAGraph.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cpu_buf = StaticSparseDecodeBuffer(_static_cfg())
    cpu_runner = SparseDecodeGraphRunner(cpu_buf)
    assert cpu_runner.capture() is False
    assert "buffer device" in cpu_runner.capture_reason


def test_static_buffer_review_regressions() -> None:
    """Cover Sol review edge cases: layout mismatch rejection, FP16 pool overflow, full capture rollback."""
    cfg_hkv2 = _static_cfg(num_q_heads=4, num_kv_heads=2)
    buf_hkv2 = StaticSparseDecodeBuffer(cfg_hkv2)
    with pytest.raises(ValueError, match="incompatible with target shape"):
        buf_hkv2.load_inputs(
            torch.zeros(2, 1, 1, HEAD_DIM),
            torch.zeros(1, 2, 1, HEAD_DIM),
            torch.zeros(1, 1, HEAD_DIM),
        )

    # Four FP16 values of 20000.0 overflow an FP16 sum (80000 > 65504) unless pooled in FP32.
    cfg_fp16 = _static_cfg(dtype=torch.float16, index_dtype=torch.float32)
    buf_fp16 = StaticSparseDecodeBuffer(cfg_fp16)
    for _ in range(R):
        buf_fp16.step(
            torch.zeros(1, HKV, 1, HEAD_DIM, dtype=torch.float16),
            torch.zeros(1, HKV, 1, HEAD_DIM, dtype=torch.float16),
            torch.full((1, 1, HEAD_DIM), 20000.0, dtype=torch.float16),
            query=torch.zeros(1, HQ, 1, HEAD_DIM, dtype=torch.float16),
            idx_query=torch.ones(1, 1, 1, HEAD_DIM, dtype=torch.float16),
        )
    assert bool(torch.isfinite(buf_fp16.idx_block_k[0, 0, 0]).all())
    assert float(buf_fp16.idx_block_k[0, 0, 0, 0].item()) == pytest.approx(20000.0)

    # `capture()` must preserve k/v/idx_block_k/out and future sentinels unchanged.
    poison_buf = StaticSparseDecodeBuffer(_static_cfg())
    poison_buf.k.fill_(float("nan"))
    poison_buf.v.fill_(1e4)
    poison_buf.idx_block_k.fill_(float("nan"))
    k_before = poison_buf.k.clone()
    v_before = poison_buf.v.clone()
    blk_before = poison_buf.idx_block_k.clone()
    out_before = poison_buf.out.clone()
    stub_runner = SparseDecodeGraphRunner(poison_buf, backend=_StubGraphBackend())
    stub_runner.load_inputs(**_fixed_step_inputs(1)[0])
    assert stub_runner.capture() is True
    _assert_same_including_nan(poison_buf.k, k_before)
    _assert_same_including_nan(poison_buf.v, v_before)
    _assert_same_including_nan(poison_buf.idx_block_k, blk_before)
    assert torch.equal(poison_buf.out, out_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
def test_cuda_graph_runner_matches_eager_reference() -> None:
    config = StaticDecodeConfig(**_static_cfg_kwargs_cuda())
    eager = StaticSparseDecodeBuffer(config)
    graph_buffer = StaticSparseDecodeBuffer(config)
    runner = SparseDecodeGraphRunner(graph_buffer)
    steps = [
        {key: value.to("cuda") for key, value in tensors.items()}
        for tensors in _fixed_step_inputs(5)
    ]
    runner.load_inputs(**steps[0])
    assert runner.capture() is True, runner.capture_reason
    for tensors in steps:
        expected = eager.step(**tensors).clone()
        got = runner.step(**tensors).clone()
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


def _static_cfg_kwargs_cuda() -> dict[str, object]:
    return dict(
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=HEAD_DIM,
        max_cache_len=MAX_CACHE,
        block_size=R,
        token_budget=TOKEN_BUDGET,
        indexer_head_dim=HEAD_DIM,
        device="cuda",
    )
