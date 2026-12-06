"""Wave 1 Step 1c tests: opt-in K-1 hybrid Prefill runtime and J3-BF16 Indexer inference.

Hypothesis (roadmap Section 8, Step 1c)
---------------------------------------
* (K-1) A Prefill that uses exact causal Dense SDPA while still populating `IndexerKVCache`
  for the layers that own Indexer keys leaves the following sparse Top-K Decode path intact,
  because Decode only needs the Indexer block cache (never the Prefill selections, the
  candidate pool, or Prefill attention probabilities).
* (J3-BF16) Holding the Indexer weights, the projected keys, and the compressed block keys in
  BF16 halves `IndexerKVCache` bytes while RoPE / RMSNorm / scoring stay in FP32, so no dtype
  mismatch appears and outputs stay finite.

Everything is exercised opt-in: `Phase5Config(prefill_mode='dense_sdpa', fast_runtime=True)`
and `IndexerBank.to(torch.bfloat16)`. The accepted defaults (`prefill_mode='sparse'`,
`indexer_dtype='float32'`) are checked side by side and must stay unchanged.

Acceptance mapping
------------------
(a) Dense Prefill equals `dense_attention_reference` on a real tiny `Qwen3ForCausalLM`.
(b) The Indexer cache populated in Dense Prefill is bit-exact with the sparse Prefill cache
    (14 `p5_selective_reuse_g4` reuse layers skipped), and sparse Decode keeps working.
(c) Causal prefix invariance under future-suffix perturbation.
(d) Fallback to the untouched sparse/general path for batch > 1, padding, and packing.
(e) BF16 Indexer: no dtype errors in both runtimes, `used_bytes()` halved, finite outputs.
(f) CLI parser and runner wiring for `--prefill-mode` / `--indexer-dtype`.
"""

from __future__ import annotations

import importlib
import json
import math
import shutil
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache

import hhsa.core.phase5_reuse as p5
from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.contracts import AttentionInputs, ModelSpec
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache, TokenIndexer
from hhsa.core.phase5_reuse import (
    VALID_PREFILL_MODES,
    Phase5Config,
    Phase5ReuseBackend,
    build_phase5_schedule,
)
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.utils.device import set_seed

BLOCK_SIZE = 4
TOKEN_BUDGET = 8
CANDIDATE_BUDGET = 16
GROUP_SIZE = 4
TINY_LAYERS = 4
TINY_HIDDEN = 64
TINY_HEADS = 4
TINY_KV_HEADS = 2
TINY_HEAD_DIM = 16
VOCAB = 256
# 4-layer analogue of the accepted `p5_selective_reuse_g4` schedule: leader, reuse, reindex, reuse.
LAYER_OVERRIDES = {2: "reindex"}
# The accepted Phase 5 Gate-5 selective reuse layers on the 28-layer Qwen3-0.6B host.
FULL_LAYERS = 28
REUSE_LAYERS = (1, 5, 7, 9, 10, 13, 14, 15, 17, 19, 21, 22, 23, 27)
# group_size=4 over 28 layers -> leaders {0,4,8,12,16,20,24}; the 14 reuse overrides are all
# followers, so the remaining 7 followers stay `reindex`: 14 layers own Indexer keys.
EXPECTED_INDEXER_LAYERS = (0, 2, 3, 4, 6, 8, 11, 12, 16, 18, 20, 24, 25, 26)

EVAL_MODULES = ("profile_stages", "e2e_benchmark")
RUNNERS = {"profile_stages": "run_profile", "e2e_benchmark": "run_e2e_benchmark"}


# ---------------------------------------------------------------------------
# Fixtures / tiny model + bank builders
# ---------------------------------------------------------------------------


@pytest.fixture()
def scratch_dir() -> Iterator[Path]:
    """Workspace-local scratch dir, deleted even when a test fails (no `tmp_path`)."""
    root = Path(__file__).resolve().parents[1] / f".pytest_wave1_hybrid_{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _tiny_qwen3(
    seed: int = 42, *, num_layers: int = TINY_LAYERS, impl: str = "sdpa"
) -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=TINY_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=TINY_HEADS,
        num_key_value_heads=TINY_KV_HEADS,
        head_dim=TINY_HEAD_DIM,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = impl
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _host_spec(num_layers: int = FULL_LAYERS) -> ModelSpec:
    return ModelSpec(
        model_family="qwen3",
        num_layers=int(num_layers),
        num_q_heads=TINY_HEADS,
        num_kv_heads=TINY_KV_HEADS,
        head_dim=TINY_HEAD_DIM,
        hidden_size=TINY_HIDDEN,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        vocab_size=VOCAB,
    )


def _tiny_bank(
    *,
    model: Qwen3ForCausalLM | None = None,
    spec: ModelSpec | None = None,
    block_size: int = BLOCK_SIZE,
    dtype: torch.dtype = torch.float32,
    sparse_layers: list[int] | None = None,
    seed: int = 11,
) -> IndexerBank:
    set_seed(seed)
    if spec is None:
        assert model is not None
        spec = Qwen3Adapter().get_model_spec(model)
    config = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=10000.0,
        block_size=block_size,
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(spec, config, sparse_layers=sparse_layers)
    bank.eval().to(dtype=dtype)
    return bank


def _backend(
    bank: IndexerBank,
    *,
    fast: bool,
    prefill_mode: str = "sparse",
    strict_validation: bool = True,
    token_budget: int = TOKEN_BUDGET,
    candidate_budget: int = CANDIDATE_BUDGET,
    overrides: dict[int, str] | None = LAYER_OVERRIDES,
    follower_mode: str = "reuse",
    group_size: int = GROUP_SIZE,
) -> Phase5ReuseBackend:
    cfg = Phase5Config(
        group_size=group_size,
        candidate_budget=candidate_budget,
        token_budget=token_budget,
        default_follower_mode=follower_mode,
        layer_mode_overrides=dict(overrides) if overrides else None,
        fast_runtime=fast,
        strict_validation=strict_validation,
        prefill_mode=prefill_mode,
    )
    return Phase5ReuseBackend(bank, cfg)


@torch.no_grad()
def _prefill(
    model: Qwen3ForCausalLM,
    backend: Phase5ReuseBackend,
    ids: torch.LongTensor,
    *,
    query_chunk_size: int | None = None,
) -> torch.Tensor:
    adapter = Qwen3Adapter(query_chunk_size=query_chunk_size, attention_backend=backend)
    adapter.install(model)
    try:
        with adapter.request_context("wave1-hybrid"):
            logits = model(input_ids=ids, use_cache=False).logits
    finally:
        adapter.uninstall(model)
    return logits


@torch.no_grad()
def _with_fallback_inputs(
    model: Qwen3ForCausalLM,
    backend: Phase5ReuseBackend,
    ids: torch.LongTensor,
    *,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    doc_ids: torch.LongTensor | None = None,
) -> torch.Tensor:
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    try:
        with adapter.request_context("wave1-hybrid", doc_ids=doc_ids):
            logits = model(
                input_ids=ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).logits
    finally:
        adapter.uninstall(model)
    return logits


@torch.no_grad()
def _prefill_with_cache(
    model: Qwen3ForCausalLM,
    backend: Phase5ReuseBackend,
    ids: torch.LongTensor,
    *,
    n_prefill: int,
    steps: int = 0,
) -> tuple[torch.Tensor, DynamicCache, IndexerKVCache | None, Any]:
    """Run a cached Prefill (+ optional Decode) and capture the caches before `uninstall`.

    `Qwen3Adapter.uninstall` calls `reset_state()`, which clears its per-cache Indexer /
    Candidate tracking, so the caches must be read while the adapter is still installed.
    """
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    cache = DynamicCache()
    indexer_cache: IndexerKVCache | None = None
    candidate_cache: Any = None
    try:
        with adapter.request_context("wave1-hybrid"):
            logits = model(
                input_ids=ids[:, :n_prefill], cache=cache, use_cache=True
            ).logits
            for step in range(n_prefill, n_prefill + steps):
                logits = model(
                    input_ids=ids[:, step : step + 1], cache=cache, use_cache=True
                ).logits
        indexer_cache = adapter._indexer_caches.get(cache)
        candidate_cache = adapter.get_candidate_cache(cache)
    finally:
        adapter.uninstall(model)
    return logits, cache, indexer_cache, candidate_cache


# ---------------------------------------------------------------------------
# Recording helpers
# ---------------------------------------------------------------------------


class _LayerTrace:
    """Counts Indexer projections/updates and captures per-layer backend calls."""

    def __init__(self) -> None:
        self.current_layer = -1
        self.calls: list[tuple[int, AttentionInputs, Any]] = []
        self.projected_layers: list[int] = []
        self.updated_layers: list[int] = []
        self.score_chunk_calls = 0
        self.score_candidate_calls = 0
        self.dense_prefill_calls = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> "_LayerTrace":
        original_call = p5.Phase5ReuseBackend.__call__
        original_project = TokenIndexer.project_k_raw
        original_update = IndexerKVCache.update_blocks
        original_score_chunk = TokenIndexer.score_chunk
        original_score_candidates = TokenIndexer.score_candidates
        original_dense = p5.Phase5ReuseBackend._forward_dense_prefill

        def call(inner, inputs, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.current_layer = int(inputs.layer_idx)
            output = original_call(inner, inputs, *args, **kwargs)
            self.calls.append((int(inputs.layer_idx), inputs, output))
            return output

        def project(inner, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.projected_layers.append(self.current_layer)
            return original_project(inner, *args, **kwargs)

        def update(inner, layer_idx, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.updated_layers.append(int(layer_idx))
            return original_update(inner, layer_idx, *args, **kwargs)

        def score_chunk(inner, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.score_chunk_calls += 1
            return original_score_chunk(inner, *args, **kwargs)

        def score_candidates(inner, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.score_candidate_calls += 1
            return original_score_candidates(inner, *args, **kwargs)

        def dense(inner, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.dense_prefill_calls += 1
            return original_dense(inner, *args, **kwargs)

        monkeypatch.setattr(p5.Phase5ReuseBackend, "__call__", call)
        monkeypatch.setattr(TokenIndexer, "project_k_raw", project)
        monkeypatch.setattr(IndexerKVCache, "update_blocks", update)
        monkeypatch.setattr(TokenIndexer, "score_chunk", score_chunk)
        monkeypatch.setattr(TokenIndexer, "score_candidates", score_candidates)
        monkeypatch.setattr(p5.Phase5ReuseBackend, "_forward_dense_prefill", dense)
        return self

    @property
    def layers(self) -> list[int]:
        return [layer for layer, _inputs, _output in self.calls]

    def reset(self) -> None:
        self.calls = []
        self.projected_layers = []
        self.updated_layers = []
        self.score_chunk_calls = 0
        self.score_candidate_calls = 0
        self.dense_prefill_calls = 0


def _block_state(
    cache: IndexerKVCache, layer_idx: int
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    return (
        cache._block_keys.get(layer_idx),
        cache._block_positions.get(layer_idx),
        cache._block_valid.get(layer_idx),
    )


# ---------------------------------------------------------------------------
# (0) Defaults are unchanged
# ---------------------------------------------------------------------------


def test_prefill_mode_default_and_validation() -> None:
    assert VALID_PREFILL_MODES == ("sparse", "dense_sdpa")
    default = Phase5Config()
    default.validate()
    assert default.prefill_mode == "sparse"
    assert default.fast_runtime is False

    for mode in VALID_PREFILL_MODES:
        Phase5Config(prefill_mode=mode).validate()

    with pytest.raises(ValueError, match="prefill_mode must be one of"):
        Phase5Config(prefill_mode="dense").validate()


def test_sparse_default_outputs_are_byte_identical_to_the_accepted_path() -> None:
    """`prefill_mode='sparse'` must not change any number, including in the fast runtime."""
    model = _tiny_qwen3()
    bank = _tiny_bank(model=model)
    set_seed(17)
    ids = torch.randint(0, VOCAB, (1, 48))

    for fast in (False, True):
        baseline = _prefill(model, _backend(bank, fast=fast), ids)
        explicit = _prefill(model, _backend(bank, fast=fast, prefill_mode="sparse"), ids)
        assert torch.equal(baseline, explicit)
        assert torch.isfinite(baseline).all()


# ---------------------------------------------------------------------------
# (a) Dense Prefill output matches the dense reference on a real tiny model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("query_chunk_size", [None, 7])
def test_dense_prefill_matches_dense_attention_reference(
    monkeypatch: pytest.MonkeyPatch, query_chunk_size: int | None
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model=model)
    set_seed(3)
    ids = torch.randint(0, VOCAB, (1, 64))
    trace = _LayerTrace().install(monkeypatch)

    logits = _prefill(
        model,
        _backend(bank, fast=True, prefill_mode="dense_sdpa"),
        ids,
        query_chunk_size=query_chunk_size,
    )

    assert logits.shape == (1, 64, VOCAB)
    assert torch.isfinite(logits).all()
    assert trace.layers == [0, 1, 2, 3]
    # Dense Prefill: no Prefill Indexer scoring at all, exact SDPA on every layer.
    assert trace.score_chunk_calls == 0
    assert trace.score_candidate_calls == 0
    assert trace.dense_prefill_calls == TINY_LAYERS

    for layer_idx, inputs, output in trace.calls:
        reference = dense_attention_reference(inputs)
        assert output.output.shape == inputs.query.shape
        torch.testing.assert_close(
            output.output, reference.output, atol=1e-5, rtol=1e-4
        ), f"layer {layer_idx} dense Prefill differs from the dense reference"

    # Indexer keys were still cached for the layers that own them (leader 0, reindex 2).
    assert trace.projected_layers == [0, 2]
    assert trace.updated_layers == [0, 2]


def test_dense_prefill_falls_back_when_enable_gqa_is_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Older PyTorch raises TypeError for `enable_gqa`; the repeat_kv fallback must match."""
    import hhsa.core.phase5_reuse as module

    original_sdpa = module.F.scaled_dot_product_attention
    enable_gqa_seen: list[bool] = []

    def sdpa(*args: Any, **kwargs: Any) -> torch.Tensor:
        enable_gqa_seen.append("enable_gqa" in kwargs)
        if "enable_gqa" in kwargs:
            raise TypeError(
                "scaled_dot_product_attention() got an unexpected keyword argument 'enable_gqa'"
            )
        return original_sdpa(*args, **kwargs)

    monkeypatch.setattr(module.F, "scaled_dot_product_attention", sdpa)

    model = _tiny_qwen3()
    bank = _tiny_bank(model=model)
    set_seed(5)
    ids = torch.randint(0, VOCAB, (1, 32))
    trace = _LayerTrace().install(monkeypatch)
    logits = _prefill(model, _backend(bank, fast=True, prefill_mode="dense_sdpa"), ids)

    assert True in enable_gqa_seen and False in enable_gqa_seen, enable_gqa_seen
    assert torch.isfinite(logits).all()
    for _layer_idx, inputs, output in trace.calls:
        reference = dense_attention_reference(inputs)
        torch.testing.assert_close(output.output, reference.output, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# (b1) IndexerKVCache parity: Dense Prefill vs sparse Prefill, 14 reuse layers skipped
# ---------------------------------------------------------------------------


def _slice_inputs(base: AttentionInputs, start: int, end: int) -> AttentionInputs:
    """Restrict one synthetic layer call to query rows `[start, end)` over keys `[0, end)`."""
    return replace(
        base,
        query=base.query[:, :, start:end, :].contiguous(),
        key=base.key[:, :, :end, :].contiguous(),
        value=base.value[:, :, :end, :].contiguous(),
        query_positions=base.query_positions[:, start:end].contiguous(),
        key_positions=base.key_positions[:, :end].contiguous(),
        valid_mask=torch.ones(1, end - start, end, dtype=torch.bool),
        hidden_states=base.hidden_states[:, start:end, :].contiguous(),
    )


def _synthetic_layer_inputs(
    layer_idx: int, *, tk: int = 32, seed: int = 7
) -> AttentionInputs:
    generator = torch.Generator().manual_seed(seed)
    hidden_states = torch.randn(1, tk, TINY_HIDDEN, generator=generator)
    w_q = torch.randn(TINY_HEADS * TINY_HEAD_DIM, TINY_HIDDEN, generator=generator)
    w_k = torch.randn(TINY_KV_HEADS * TINY_HEAD_DIM, TINY_HIDDEN, generator=generator)
    scale = TINY_HIDDEN**-0.5
    query = (
        (hidden_states[0] @ (w_q * scale).T)
        .view(tk, TINY_HEADS, TINY_HEAD_DIM)
        .transpose(0, 1)
        .unsqueeze(0)
        .contiguous()
    )
    key = (
        (hidden_states[0] @ (w_k * scale).T)
        .view(tk, TINY_KV_HEADS, TINY_HEAD_DIM)
        .transpose(0, 1)
        .unsqueeze(0)
        .contiguous()
    )
    value = torch.randn(1, TINY_KV_HEADS, tk, TINY_HEAD_DIM, generator=generator)
    positions = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    return AttentionInputs(
        query=query,
        key=key,
        value=value,
        query_positions=positions,
        key_positions=positions.clone(),
        valid_mask=torch.ones(1, tk, tk, dtype=torch.bool),
        scaling=1.0 / math.sqrt(TINY_HEAD_DIM),
        layer_idx=int(layer_idx),
        hidden_states=hidden_states,
        doc_ids=None,
        indexer_state=None,
        candidate_state=None,
        request_id="wave1-hybrid-parity",
        dropout_p=0.0,
        training=False,
        return_attn_probs=False,
        all_valid_mask=True,
    )


def test_dense_prefill_indexer_cache_is_bit_exact_to_sparse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hybrid Prefill must populate the Decode Indexer cache exactly as sparse does."""
    bank = _tiny_bank(spec=_host_spec(FULL_LAYERS), sparse_layers=None)
    config = Phase5Config(
        group_size=GROUP_SIZE,
        candidate_budget=CANDIDATE_BUDGET,
        token_budget=TOKEN_BUDGET,
        default_follower_mode="reindex",
        layer_mode_overrides={layer: "reuse" for layer in REUSE_LAYERS},
        fast_runtime=True,
        strict_validation=True,
    )
    schedule = build_phase5_schedule(bank.layer_indices, config)
    needs_indexer = tuple(
        layer
        for layer, plan in schedule.items()
        if plan.is_leader or plan.base_mode in ("full", "reindex")
    )
    reuse_layers = tuple(layer for layer in schedule if layer not in needs_indexer)
    # This is the accepted 7-leader / 7-reindex / 14-reuse Phase 5 shape.
    assert needs_indexer == EXPECTED_INDEXER_LAYERS
    assert len(reuse_layers) == len(REUSE_LAYERS)
    assert set(reuse_layers) == set(REUSE_LAYERS)

    trace = _LayerTrace().install(monkeypatch)
    sparse_cache = IndexerKVCache()
    sparse_backend = Phase5ReuseBackend(bank, replace(config, prefill_mode="sparse"))
    for layer_idx in range(FULL_LAYERS):
        out = sparse_backend(
            replace(_synthetic_layer_inputs(layer_idx), indexer_state=sparse_cache)
        )
        assert out.output.shape == (1, TINY_HEADS, 32, TINY_HEAD_DIM)
        assert torch.isfinite(out.output).all()
    sparse = {
        "projected": list(trace.projected_layers),
        "updated": list(trace.updated_layers),
        "scored": trace.score_chunk_calls + trace.score_candidate_calls,
        "dense": trace.dense_prefill_calls,
        "outputs": [item[2].output for item in trace.calls],
    }
    trace.reset()

    dense_cache = IndexerKVCache()
    dense_backend = Phase5ReuseBackend(bank, replace(config, prefill_mode="dense_sdpa"))
    for layer_idx in range(FULL_LAYERS):
        out = dense_backend(
            replace(_synthetic_layer_inputs(layer_idx), indexer_state=dense_cache)
        )
        assert out.output.shape == (1, TINY_HEADS, 32, TINY_HEAD_DIM)
        assert torch.isfinite(out.output).all()
    dense = {
        "projected": list(trace.projected_layers),
        "updated": list(trace.updated_layers),
        "scored": trace.score_chunk_calls + trace.score_candidate_calls,
        "dense": trace.dense_prefill_calls,
        "outputs": [item[2].output for item in trace.calls],
    }

    # Both prefills populated the Indexer cache for exactly the 14 owning layers.
    assert sparse["projected"] == list(EXPECTED_INDEXER_LAYERS)
    assert dense["projected"] == list(EXPECTED_INDEXER_LAYERS)
    assert sparse["updated"] == list(EXPECTED_INDEXER_LAYERS)
    assert dense["updated"] == list(EXPECTED_INDEXER_LAYERS)
    assert sorted(sparse_cache._block_keys) == list(EXPECTED_INDEXER_LAYERS)
    assert sorted(dense_cache._block_keys) == list(EXPECTED_INDEXER_LAYERS)
    for skipped in reuse_layers:
        assert skipped not in dense_cache._block_keys
    # The sparse Prefill scored/selected; the hybrid Prefill did neither.
    assert sparse["scored"] > 0
    assert dense["scored"] == 0
    assert sparse["dense"] == 0
    assert dense["dense"] == FULL_LAYERS

    # Bit-exact Indexer block state on every owning layer.
    for layer_idx in EXPECTED_INDEXER_LAYERS:
        s_keys, s_pos, s_valid = _block_state(sparse_cache, layer_idx)
        d_keys, d_pos, d_valid = _block_state(dense_cache, layer_idx)
        assert s_keys is not None and d_keys is not None
        assert s_keys.dtype == d_keys.dtype == torch.float32
        assert s_keys.shape == d_keys.shape
        assert torch.equal(s_keys, d_keys), f"layer {layer_idx} block keys differ"
        assert torch.equal(s_pos, d_pos)
        assert torch.equal(s_valid, d_valid)
        assert sparse_cache.active_block_count(
            layer_idx
        ) == dense_cache.active_block_count(layer_idx)
    assert sparse_cache.used_bytes() == dense_cache.used_bytes() > 0
    assert sparse_cache.allocated_bytes() == dense_cache.allocated_bytes()

    # Each layer's hybrid Prefill output is still exact causal dense attention.
    for layer_idx in range(FULL_LAYERS):
        reference = dense_attention_reference(_synthetic_layer_inputs(layer_idx))
        torch.testing.assert_close(
            dense["outputs"][layer_idx], reference.output, atol=1e-5, rtol=1e-4
        )


# ---------------------------------------------------------------------------
# (b2) Dense Prefill then unchanged sparse Decode
# ---------------------------------------------------------------------------


def test_dense_prefill_skips_candidate_cache_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model=model)
    set_seed(19)
    ids = torch.randint(0, VOCAB, (1, 32))
    backend = _backend(bank, fast=True, prefill_mode="dense_sdpa")
    _logits, _cache, _indexer, candidate_cache = _prefill_with_cache(
        model, backend, ids, n_prefill=32
    )
    assert candidate_cache is not None
    assert candidate_cache.memory_bytes() == 0
    assert candidate_cache.peak_memory_bytes() == 0


def test_dense_prefill_then_sparse_decode_is_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model=model)
    set_seed(23)
    ids = torch.randint(0, VOCAB, (1, 64))
    trace = _LayerTrace().install(monkeypatch)

    backend = _backend(bank, fast=True, prefill_mode="dense_sdpa")
    logits, _cache, indexer_cache, _candidates = _prefill_with_cache(
        model, backend, ids, n_prefill=32, steps=6
    )

    assert logits.shape == (1, 1, VOCAB)
    assert torch.isfinite(logits).all()
    # Hybrid Prefill ran once per layer; the six Decode steps stayed sparse.
    assert trace.dense_prefill_calls == TINY_LAYERS
    assert trace.score_chunk_calls + trace.score_candidate_calls > 0
    assert len(trace.calls) == TINY_LAYERS * (1 + 6)
    for layer_idx, inputs, output in trace.calls[-TINY_LAYERS:]:
        assert layer_idx in (0, 1, 2, 3)
        assert int(inputs.query.shape[2]) == 1
        assert output.output.shape == inputs.query.shape
        assert torch.isfinite(output.output).all()

    # The Decode Indexer cache was built in the dense Prefill and extended by Decode:
    # 32 prefill tokens -> 8 completed blocks, then 32 + 6 = 38 tokens -> 9 completed blocks.
    assert indexer_cache is not None
    assert sorted(indexer_cache._block_keys) == [0, 2]
    assert indexer_cache.active_block_count(0) == 9
    assert indexer_cache.active_block_count(2) == 9
    assert indexer_cache.used_bytes() > 0


def test_dense_prefill_decode_selections_stay_causal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model=model)
    set_seed(29)
    ids = torch.randint(0, VOCAB, (1, 48))

    observed: list[dict[str, Any]] = []
    original = p5.run_sparse_core_chunk

    def patched(**kwargs: Any) -> Any:
        observed.append(dict(kwargs))
        return original(**kwargs)

    monkeypatch.setattr(p5, "run_sparse_core_chunk", patched)
    backend = _backend(bank, fast=True, prefill_mode="dense_sdpa")
    logits, _cache, _indexer, _candidates = _prefill_with_cache(
        model, backend, ids, n_prefill=24, steps=4
    )
    assert torch.isfinite(logits).all()
    # Dense Prefill never reaches the sparse core; every Decode layer does.
    assert len(observed) == TINY_LAYERS * 4
    for kwargs in observed:
        slots = kwargs["sel_slots"]
        assert slots is not None
        q_pos = kwargs["q_pos_chunk"]
        tk = int(kwargs["key_positions"].shape[1])
        assert slots.dtype in (torch.int32, torch.int64)
        # `sel_slots` are token positions: causal, unique enough, and inside the key range.
        assert int(slots.max()) <= int(q_pos.max())
        assert int(slots.max()) < tk
        assert int(slots.min()) >= -1


# ---------------------------------------------------------------------------
# (c) Causality: future suffix perturbation leaves the prefix untouched
# ---------------------------------------------------------------------------


def test_dense_prefill_causality_under_suffix_perturbation() -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model=model)
    set_seed(31)
    ids = torch.randint(0, VOCAB, (1, 64))
    perturbed = ids.clone()
    perturbed[:, 48:] = (perturbed[:, 48:] + 11) % VOCAB

    backend = _backend(bank, fast=True, prefill_mode="dense_sdpa")
    base = _prefill(model, backend, ids)
    other = _prefill(model, backend, perturbed)

    assert torch.equal(base[:, :48, :], other[:, :48, :]), (
        base[:, :48, :] - other[:, :48, :]
    ).abs().max().item()
    assert not torch.equal(base[:, 48:, :], other[:, 48:, :])


# ---------------------------------------------------------------------------
# (d) Fallback to the untouched sparse / general path
# ---------------------------------------------------------------------------


def test_dense_prefill_falls_back_for_batch_padding_and_packing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model=model)
    set_seed(37)
    ids = torch.randint(0, VOCAB, (1, 40))
    padded = torch.cat(
        [torch.zeros(1, 6, dtype=torch.long), torch.ones(1, 34, dtype=torch.long)], dim=1
    )
    cases: list[tuple[str, dict[str, Any]]] = [
        ("batch>1", {"ids": torch.randint(0, VOCAB, (2, 40))}),
        ("padded mask", {"ids": ids, "attention_mask": padded}),
        ("doc_ids", {"ids": ids, "doc_ids": torch.zeros_like(ids)}),
        ("non-contiguous positions", {"ids": ids, "position_ids": torch.arange(40).add(1).unsqueeze(0)}),
    ]
    for name, case in cases:
        kwargs = dict(case)
        case_ids = kwargs.pop("ids")
        trace = _LayerTrace().install(monkeypatch)
        got = _with_fallback_inputs(
            model,
            _backend(bank, fast=True, prefill_mode="dense_sdpa"),
            case_ids,
            **kwargs,
        )
        assert trace.dense_prefill_calls == 0, f"{name} must not use the dense Prefill"
        reference_trace = _LayerTrace().install(monkeypatch)
        reference = _with_fallback_inputs(
            model,
            _backend(bank, fast=True, prefill_mode="sparse"),
            case_ids,
            **kwargs,
        )
        assert reference_trace.dense_prefill_calls == 0
        torch.testing.assert_close(got, reference, atol=1e-5, rtol=1e-4)
        assert torch.isfinite(got).all()


def test_dense_prefill_is_inert_without_the_fast_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model=model)
    set_seed(41)
    ids = torch.randint(0, VOCAB, (1, 40))

    trace = _LayerTrace().install(monkeypatch)
    got = _prefill(model, _backend(bank, fast=False, prefill_mode="dense_sdpa"), ids)
    assert trace.dense_prefill_calls == 0
    reference = _prefill(model, _backend(bank, fast=False, prefill_mode="sparse"), ids)
    assert torch.equal(got, reference)


def test_dense_prefill_only_applies_to_the_initial_contiguous_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later cached Prefill chunk has `Tq < Tk`, so it must stay on the sparse path."""
    bank = _tiny_bank(spec=_host_spec(TINY_LAYERS))
    cache = IndexerKVCache()
    trace = _LayerTrace().install(monkeypatch)
    dense_backend = _backend(bank, fast=True, prefill_mode="dense_sdpa")
    full = _synthetic_layer_inputs(0, tk=16, seed=13)

    # First chunk: Tq == Tk == 8 -> the hybrid Dense Prefill.
    first = replace(_slice_inputs(full, 0, 8), indexer_state=cache)
    out_first = dense_backend(first)
    assert torch.isfinite(out_first.output).all()
    assert trace.dense_prefill_calls == 1
    assert trace.score_chunk_calls + trace.score_candidate_calls == 0

    # Second chunk: Tq == 8 < Tk == 16 -> not an initial Prefill, so the sparse path runs.
    trace.reset()
    second = replace(_slice_inputs(full, 8, 16), indexer_state=cache)
    out_second = dense_backend(second)
    assert torch.isfinite(out_second.output).all()
    assert trace.dense_prefill_calls == 0
    assert trace.score_chunk_calls + trace.score_candidate_calls > 0

    # The sparse path itself is unaffected by `prefill_mode` (same code, same numbers).
    sparse_cache = IndexerKVCache()
    sparse_backend = _backend(bank, fast=True, prefill_mode="sparse")
    for chunk in ((0, 8), (8, 16)):
        sparse_backend(
            replace(_slice_inputs(full, *chunk), indexer_state=sparse_cache)
        )
    hy = _block_state(cache, 0)
    sp = _block_state(sparse_cache, 0)
    assert hy[0] is not None and sp[0] is not None
    assert torch.equal(hy[0], sp[0])


# ---------------------------------------------------------------------------
# (e) BF16 Indexer (J3-BF16)
# ---------------------------------------------------------------------------


def test_bfloat16_indexer_projection_scoring_and_cache_dtype() -> None:
    spec = _host_spec(TINY_LAYERS)
    fp32_bank = _tiny_bank(spec=spec)
    bf16_bank = _tiny_bank(spec=spec, dtype=torch.bfloat16)
    fp32_layer = fp32_bank.get_layer(0)
    bf16_layer = bf16_bank.get_layer(0)
    assert fp32_layer.q_proj.weight.dtype == torch.float32
    assert bf16_layer.q_proj.weight.dtype == torch.bfloat16
    assert bf16_layer.k_proj.weight.dtype == torch.bfloat16
    assert bf16_layer.w_proj is not None
    assert bf16_layer.w_proj.weight.dtype == torch.bfloat16

    set_seed(47)
    hidden_fp32 = torch.randn(1, 32, TINY_HIDDEN)
    hidden_bf16 = hidden_fp32.to(torch.bfloat16)
    positions = torch.arange(32, dtype=torch.long).unsqueeze(0)
    all_valid = torch.ones(1, 32, dtype=torch.bool)

    for hidden in (hidden_fp32, hidden_bf16):
        raw_k = bf16_layer.project_k_raw(hidden)
        assert raw_k.dtype == torch.bfloat16, hidden.dtype
        cache = IndexerKVCache()
        keys, blk_pos, blk_valid = cache.update_blocks(
            0,
            raw_k,
            positions,
            all_valid,
            block_size=BLOCK_SIZE,
            k_norm=bf16_layer.k_norm,
            rope_theta=bf16_layer.config.rope_theta,
            rotary_dim=bf16_layer.config.rotary_dim,
            expected_tk=32,
        )
        assert keys.dtype == torch.bfloat16
        assert keys.shape == (1, 1, 8, TINY_HEAD_DIM)
        assert torch.isfinite(keys.float()).all()
        assert bool(blk_valid.all())
        assert torch.equal(blk_pos[0], torch.arange(8) * BLOCK_SIZE)

        scores = bf16_layer.score_chunk(hidden, positions, keys)
        assert scores.dtype == torch.float32
        assert scores.shape == (1, 32, 8)
        assert torch.isfinite(scores).all()

        cand_slots = torch.arange(8, dtype=torch.long).view(1, 1, 8).expand(1, 32, 8)
        cand_scores = bf16_layer.score_candidates(hidden, positions, keys, cand_slots)
        assert cand_scores.dtype == torch.float32
        assert cand_scores.shape == (1, 32, 8)
        assert torch.isfinite(cand_scores).all()

    # RoPE / RMSNorm keep FP32 internal math, so BF16 block keys track the FP32 reference.
    def _keys(layer: TokenIndexer) -> torch.Tensor:
        keys, _pos, _valid = IndexerKVCache().update_blocks(
            0,
            layer.project_k_raw(hidden_fp32),
            positions,
            all_valid,
            block_size=BLOCK_SIZE,
            k_norm=layer.k_norm,
            rope_theta=layer.config.rope_theta,
            rotary_dim=layer.config.rotary_dim,
            expected_tk=32,
        )
        return keys

    fp32_keys = _keys(fp32_layer)
    bf16_keys = _keys(bf16_layer)
    assert fp32_keys.dtype == torch.float32 and bf16_keys.dtype == torch.bfloat16
    torch.testing.assert_close(bf16_keys.float(), fp32_keys, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("fast", [True, False])
def test_bfloat16_phase5_backend_runs_and_halves_indexer_cache_bytes(fast: bool) -> None:
    model = _tiny_qwen3()
    set_seed(53)
    ids = torch.randint(0, VOCAB, (1, 64))

    bytes_by_dtype: dict[torch.dtype, int] = {}
    owned_layers: dict[torch.dtype, list[int]] = {}
    for indexer_dtype in (torch.float32, torch.bfloat16):
        bank = _tiny_bank(model=model, dtype=indexer_dtype)
        backend = _backend(bank, fast=fast, prefill_mode="dense_sdpa")
        adapter = Qwen3Adapter(attention_backend=backend)
        adapter.install(model)
        cache = DynamicCache()
        try:
            with torch.no_grad():
                with adapter.request_context("wave1-bf16"):
                    logits = model(
                        input_ids=ids[:, :32], cache=cache, use_cache=True
                    ).logits
                    for step in range(32, 40):
                        logits = model(
                            input_ids=ids[:, step : step + 1],
                            cache=cache,
                            use_cache=True,
                        ).logits
            indexer_cache = adapter._indexer_caches.get(cache)
        finally:
            adapter.uninstall(model)
        assert torch.isfinite(logits).all(), indexer_dtype
        assert logits.shape == (1, 1, VOCAB)

        assert indexer_cache is not None
        bytes_by_dtype[indexer_dtype] = indexer_cache.used_bytes()
        assert bytes_by_dtype[indexer_dtype] > 0
        owned_layers[indexer_dtype] = sorted(indexer_cache._block_keys)
        for layer_idx in owned_layers[indexer_dtype]:
            keys, _pos, _valid = _block_state(indexer_cache, layer_idx)
            assert keys is not None and keys.dtype == indexer_dtype

    # The fast runtime only projects the layers that own Indexer keys (leader 0, reindex 2);
    # the general path allocates one per layer. Both must halve in BF16.
    assert owned_layers[torch.float32] == owned_layers[torch.bfloat16]
    assert len(owned_layers[torch.float32]) == (2 if fast else TINY_LAYERS)
    assert bytes_by_dtype[torch.bfloat16] * 2 == bytes_by_dtype[torch.float32]


@pytest.mark.parametrize("fast", [True, False])
def test_bfloat16_indexer_keeps_finite_scores_in_general_and_fast_paths(fast: bool) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model=model, dtype=torch.bfloat16)
    backend = _backend(bank, fast=fast, prefill_mode="sparse")
    set_seed(59)
    ids = torch.randint(0, VOCAB, (1, 40))
    logits = _prefill(model, backend, ids)
    assert torch.isfinite(logits).all()
    assert {param.dtype for param in bank.parameters()} == {torch.bfloat16}


# ---------------------------------------------------------------------------
# (f) CLI parser and runner wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_name", EVAL_MODULES)
def test_eval_cli_hybrid_flags_parse(module_name: str) -> None:
    module = importlib.import_module(f"hhsa.eval.{module_name}")
    parser = module.build_parser()

    defaults = parser.parse_args(["--out", "x.json", "--mode", "phase5"])
    assert defaults.prefill_mode == "sparse"
    assert defaults.indexer_dtype == "float32"

    flags = parser.parse_args(
        [
            "--out",
            "x.json",
            "--mode",
            "phase5",
            "--prefill-mode",
            "dense_sdpa",
            "--indexer-dtype",
            "bfloat16",
        ]
    )
    assert flags.prefill_mode == "dense_sdpa"
    assert flags.indexer_dtype == "bfloat16"

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--out", "x.json", "--prefill-mode", "dense"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--out", "x.json", "--indexer-dtype", "float16"])
    assert exc.value.code == 2


@pytest.mark.parametrize("module_name", EVAL_MODULES)
def test_eval_cli_rejects_dense_prefill_outside_phase5(module_name: str) -> None:
    module = importlib.import_module(f"hhsa.eval.{module_name}")
    with pytest.raises(SystemExit) as exc:
        module.main(["--out", "x.json", "--mode", "qsa", "--prefill-mode", "dense_sdpa"])
    assert exc.value.code == 2


@pytest.mark.parametrize("module_name", EVAL_MODULES)
def test_eval_backend_builder_forwards_hybrid_flags(module_name: str) -> None:
    module = importlib.import_module(f"hhsa.eval.{module_name}")
    bank = _tiny_bank(spec=_host_spec(TINY_LAYERS), dtype=torch.bfloat16)

    defaults = module.build_sparse_backend("phase5", bank, core_kernel="dense_mask")
    assert defaults.config.prefill_mode == "sparse"

    backend = module.build_sparse_backend(
        "phase5",
        bank,
        core_kernel="dense_mask",
        fast_runtime=True,
        prefill_mode="dense_sdpa",
    )
    assert backend.config.prefill_mode == "dense_sdpa"
    assert backend.config.fast_runtime is True

    with pytest.raises(ValueError, match="prefill_mode"):
        module.build_sparse_backend(
            "phase5", bank, core_kernel="dense_mask", prefill_mode="dense"
        )
    with pytest.raises(ValueError, match="only supported with mode='phase5'"):
        module.build_sparse_backend(
            "qsa", bank, core_kernel="dense_mask", prefill_mode="dense_sdpa"
        )


@pytest.mark.parametrize("module_name", EVAL_MODULES)
def test_eval_runners_reject_invalid_hybrid_flags(
    module_name: str, scratch_dir: Path
) -> None:
    module = importlib.import_module(f"hhsa.eval.{module_name}")
    runner = getattr(module, RUNNERS[module_name])
    bank = _tiny_bank(spec=_host_spec(TINY_LAYERS))
    common: dict[str, Any] = dict(
        out=scratch_dir / "reject.json",
        lengths=[16],
        mode="phase5",
        device=torch.device("cpu"),
        dtype=torch.float32,
        warmup=0,
        repeats=1,
        indexer_bank=bank,
    )
    if module_name == "e2e_benchmark":
        common["gen_tokens"] = 2
    else:
        common["decode_steps"] = 1

    with pytest.raises(ValueError, match="prefill_mode"):
        runner(**common, prefill_mode="dense")
    with pytest.raises(ValueError, match="only supported with mode='phase5'"):
        runner(**{**common, "mode": "qsa"}, prefill_mode="dense_sdpa")
    with pytest.raises(ValueError, match="indexer_dtype"):
        runner(**common, indexer_dtype="float16")


def test_run_profile_records_and_uses_hybrid_flags(
    scratch_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hhsa.eval import profile_stages as profile

    captured: list[dict[str, Any]] = []
    original_build = profile.build_sparse_backend
    original_dense = p5.Phase5ReuseBackend._forward_dense_prefill

    def build(mode, bank, **kwargs):  # type: ignore[no-untyped-def]
        captured.append(
            {
                "prefill_mode": kwargs.get("prefill_mode"),
                "bank_dtype": bank.get_layer(bank.layer_indices[0]).q_proj.weight.dtype,
                "fast_runtime": kwargs.get("fast_runtime"),
            }
        )
        return original_build(mode, bank, **kwargs)

    dense_calls = [0]

    def dense(inner, *args, **kwargs):  # type: ignore[no-untyped-def]
        dense_calls[0] += 1
        return original_dense(inner, *args, **kwargs)

    monkeypatch.setattr(profile, "build_sparse_backend", build)
    monkeypatch.setattr(p5.Phase5ReuseBackend, "_forward_dense_prefill", dense)

    def dense_factory():
        return _tiny_qwen3(impl="sdpa"), None

    def hhsa_factory():
        return _tiny_qwen3(impl="sdpa"), None, Qwen3Adapter(query_chunk_size=16)

    out = scratch_dir / "profile_hybrid.json"
    report = profile.run_profile(
        out=out,
        lengths=[16],
        decode_steps=1,
        warmup=0,
        repeats=1,
        mode="phase5",
        follower_mode="reindex",
        reuse_layers=[1],
        dense_factory=dense_factory,
        hhsa_factory=hhsa_factory,
        indexer_bank=_tiny_bank(spec=_host_spec(TINY_LAYERS)),
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=7,
        query_chunk_size=16,
        token_budget=TOKEN_BUDGET,
        candidate_budget=CANDIDATE_BUDGET,
        block_size=BLOCK_SIZE,
        group_size=2,
        mandatory_sink_blocks=0,
        fast_runtime=True,
        prefill_mode="dense_sdpa",
        indexer_dtype="bfloat16",
    )

    written = json.loads(out.read_text(encoding="utf-8"))
    for payload in (report, written):
        assert payload["prefill_mode"] == "dense_sdpa"
        assert payload["indexer_dtype"] == "bfloat16"
        assert payload["indexer"]["dtype"] == "bfloat16"
        assert payload["indexer"]["layers"] == [0, 1, 2, 3]
    assert captured, "phase5 backend was never constructed"
    assert all(item["prefill_mode"] == "dense_sdpa" for item in captured)
    assert all(item["fast_runtime"] is True for item in captured)
    assert all(item["bank_dtype"] == torch.bfloat16 for item in captured)
    assert dense_calls[0] > 0, "the hybrid dense Prefill branch never ran"
    assert report["arms"][profile.DENSE_MASK_ARM]["status"] == "ok"
    assert report["arms"][profile.DENSE_ARM]["status"] == "ok"
    assert report["arms"][profile.DENSE_MASK_ARM]["lengths"]["16"]["prefill"]["status"] == "ok"


def test_run_e2e_benchmark_records_and_uses_hybrid_flags(
    scratch_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hhsa.eval import e2e_benchmark as bench

    captured: list[dict[str, Any]] = []
    original_build = bench.build_sparse_backend

    def build(mode, bank, **kwargs):  # type: ignore[no-untyped-def]
        captured.append(
            {
                "prefill_mode": kwargs.get("prefill_mode"),
                "bank_dtype": bank.get_layer(bank.layer_indices[0]).q_proj.weight.dtype,
                "fast_runtime": kwargs.get("fast_runtime"),
            }
        )
        return original_build(mode, bank, **kwargs)

    monkeypatch.setattr(bench, "build_sparse_backend", build)

    def dense_factory():
        return _tiny_qwen3(impl="sdpa"), None

    def hhsa_factory():
        return _tiny_qwen3(impl="sdpa"), None, Qwen3Adapter(query_chunk_size=None)

    out = scratch_dir / "e2e_hybrid.json"
    report = bench.run_e2e_benchmark(
        out=out,
        lengths=[16],
        gen_tokens=2,
        warmup=0,
        repeats=1,
        mode="phase5",
        follower_mode="reindex",
        layer_mode_overrides={1: "reuse"},
        mandatory_sink_blocks=0,
        dense_factory=dense_factory,
        hhsa_factory=hhsa_factory,
        indexer_bank=_tiny_bank(spec=_host_spec(TINY_LAYERS)),
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=7,
        query_chunk_size=None,
        token_budget=TOKEN_BUDGET,
        candidate_budget=CANDIDATE_BUDGET,
        block_size=BLOCK_SIZE,
        group_size=2,
        fast_runtime=True,
        prefill_mode="dense_sdpa",
        indexer_dtype="bfloat16",
    )

    written = json.loads(out.read_text(encoding="utf-8"))
    for payload in (report, written):
        assert payload["prefill_mode"] == "dense_sdpa"
        assert payload["indexer_dtype"] == "bfloat16"
        assert payload["indexer"]["dtype"] == "bfloat16"
    assert captured and all(item["prefill_mode"] == "dense_sdpa" for item in captured)
    assert all(item["bank_dtype"] == torch.bfloat16 for item in captured)
    assert report["arms"][bench.DENSE_MASK_ARM]["status"] == "ok"
    row = report["arms"][bench.DENSE_MASK_ARM]["lengths"]["16"]
    assert row["status"] == "ok"
    assert row["prefill_ms"]["median"] > 0
    stats = report["arms"][bench.DENSE_MASK_ARM]["runtime_stats"]
    assert stats["fast_calls"] > 0
    assert stats["dense_prefill_calls"] > 0
    assert stats["legacy_calls"] == 0


def test_default_hhsa_factories_use_sdpa_for_qwen3_and_profile_fast_substages(
    scratch_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: Qwen3 default factories must use sdpa so fast_runtime does not fall back."""
    from hhsa.eval import e2e_benchmark as bench
    from hhsa.eval import profile_stages as profile
    from hhsa.training.host_loading import HostBackbone

    seen_impls: list[tuple[str, str | None, str]] = []

    def fake_load(tag: str):
        def _loader(**kwargs: Any) -> HostBackbone:
            impl = str(kwargs.get("attn_implementation", "eager"))
            seen_impls.append((tag, kwargs.get("host_key"), impl))
            model = _tiny_qwen3(impl=impl)
            return HostBackbone(
                model=model,
                tokenizer=None,
                adapter=Qwen3Adapter(query_chunk_size=kwargs.get("query_chunk_size")),
                model_sha="fake",
            )

        return _loader

    monkeypatch.setattr(profile, "load_host_backbone", fake_load("profile"))
    monkeypatch.setattr(bench, "load_host_backbone", fake_load("e2e"))

    prof_out = scratch_dir / "prof_fast_default.json"
    prof_report = profile.run_profile(
        out=prof_out,
        lengths=[16],
        decode_steps=2,
        warmup=0,
        repeats=1,
        mode="phase5",
        follower_mode="reindex",
        reuse_layers=[1],
        mandatory_sink_blocks=0,
        dense_factory=lambda: (_tiny_qwen3(impl="sdpa"), None),
        indexer_bank=_tiny_bank(spec=_host_spec(TINY_LAYERS)),
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=13,
        query_chunk_size=None,
        token_budget=TOKEN_BUDGET,
        candidate_budget=CANDIDATE_BUDGET,
        block_size=BLOCK_SIZE,
        group_size=2,
        fast_runtime=True,
        strict_validation=False,
        prefill_mode="dense_sdpa",
    )
    prof_arm = prof_report["arms"][profile.DENSE_MASK_ARM]
    assert prof_arm["attn_implementation"] == "sdpa"
    assert prof_arm["runtime_stats"]["fast_calls"] > 0
    assert prof_arm["runtime_stats"]["dense_prefill_calls"] > 0
    assert prof_arm["runtime_stats"]["legacy_calls"] == 0
    prefill_rec = prof_arm["lengths"]["16"]["prefill"]
    decode_rec = prof_arm["lengths"]["16"]["decode"]
    assert prefill_rec["indexer_proj_and_cache_ms"] > 0.0
    assert prefill_rec["core_attention_kernel_ms"] > 0.0
    assert decode_rec["indexer_score_and_select_ms"] > 0.0
    assert decode_rec["core_attention_kernel_ms"] > 0.0

    e2e_out = scratch_dir / "e2e_fast_default.json"
    e2e_report = bench.run_e2e_benchmark(
        out=e2e_out,
        lengths=[16],
        gen_tokens=2,
        warmup=0,
        repeats=1,
        mode="phase5",
        follower_mode="reindex",
        layer_mode_overrides={1: "reuse"},
        mandatory_sink_blocks=0,
        dense_factory=lambda: (_tiny_qwen3(impl="sdpa"), None),
        indexer_bank=_tiny_bank(spec=_host_spec(TINY_LAYERS)),
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=13,
        query_chunk_size=None,
        token_budget=TOKEN_BUDGET,
        candidate_budget=CANDIDATE_BUDGET,
        block_size=BLOCK_SIZE,
        group_size=2,
        fast_runtime=True,
        strict_validation=False,
        prefill_mode="dense_sdpa",
    )
    e2e_arm = e2e_report["arms"][bench.DENSE_MASK_ARM]
    assert e2e_arm["attn_implementation"] == "sdpa"
    assert e2e_arm["runtime_stats"]["fast_calls"] > 0
    assert e2e_arm["runtime_stats"]["dense_prefill_calls"] > 0
    assert e2e_arm["runtime_stats"]["legacy_calls"] == 0
    assert seen_impls == [("profile", None, "sdpa"), ("e2e", None, "sdpa")]
