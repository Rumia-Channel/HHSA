"""Phase 6 Step 3b end-to-end tests: HF `Cache` replacement + Candidate E3.

Covers `docs/hhsa_optimization_roadmap.md` §8 Step 3b and `AGENTS.md` §11/§14:

* `HFKiviDynamicCache` implements the HF `Cache` contract used by a real
  `Qwen3ForCausalLM` Prefill/Decode loop and returns only the incoming Key/Value slice,
  so no dense `[B, Hkv, Tk, D]` BF16 history is kept next to the KIVI payload.
* `Qwen3Adapter` passes the logical `total_kv_len` and the KIVI store to
  `Phase5ReuseBackend`, whose fast runtime never calls `HHSAKiviCache.dequantize_full`
  during Prefill + multi-step Decode (E3 selected-slot dequantization instead).
* Multi-step Decode logits match the legacy `fast_runtime=False` reference (which
  reconstructs the dense history through `dequantize_full` + dense mask) within
  `atol=1e-4, rtol=1e-3`, across both `r=4` block boundaries and KIVI group boundaries,
  including the dense-limit -> sparse transition.
* `e2e_benchmark.run_e2e_benchmark(..., kv_cache_mode='kivi_k8v4')` replaces the HHSA
  arms' cache, records real live bytes / compression ratio / bytes per token, and leaves
  the Dense SDPA reference arm on the standard BF16 `DynamicCache`.
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.cache.hf_kivi_cache import (
    KIVI_CACHE_MODES,
    HFKiviDynamicCache,
    HHSAKiviCache,
    make_kivi_cache_for_mode,
)
from hhsa.core.contracts import AttentionInputs, validate_attention_inputs
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.eval import e2e_benchmark as bench
from hhsa.utils.device import set_seed

VOCAB = 256
TINY_LAYERS = 4
TINY_HIDDEN = 64
TINY_HEADS = 4
TINY_KV_HEADS = 2
TINY_HEAD_DIM = 16
BLOCK_SIZE = 4
TOKEN_BUDGET = 12
CANDIDATE_BUDGET = 32
PHASE5_GROUP = 2
PREFILL_TOKENS = 12
DECODE_STEPS = 18
KIVI_GROUP = 8
KIVI_RECENT = 8
KIVI_SINK = 4
MODES = ("kivi_k8v8", "kivi_k8v4", "kivi_k4v4")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def scratch_dir() -> Iterator[Path]:
    """Workspace-local scratch dir, deleted even when a test fails (no `tmp_path`)."""
    root = Path(__file__).resolve().parents[1] / f".pytest_hf_kivi_{uuid.uuid4().hex}"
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
        max_position_embeddings=128,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = impl
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _tiny_bank(model: Qwen3ForCausalLM, *, seed: int = 11) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    config = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=float(spec.rope_theta) if spec.rope_theta is not None else 10000.0,
        block_size=BLOCK_SIZE,
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(spec, config)
    bank.eval()
    return bank


def _backend(bank: IndexerBank, *, fast: bool) -> Phase5ReuseBackend:
    config = Phase5Config(
        group_size=PHASE5_GROUP,
        candidate_budget=CANDIDATE_BUDGET,
        token_budget=TOKEN_BUDGET,
        mandatory_sink_blocks=0,
        default_follower_mode="reindex",
        layer_mode_overrides={1: "reuse"},
        fast_runtime=fast,
        strict_validation=True,
        prefill_mode="dense_sdpa" if fast else "sparse",
    )
    return Phase5ReuseBackend(bank, config)


def _kivi_cache(mode: str = "kivi_k8v8") -> HFKiviDynamicCache:
    return make_kivi_cache_for_mode(
        mode,
        group_size=KIVI_GROUP,
        recent_window=KIVI_RECENT,
        sink_tokens=KIVI_SINK,
    )


@torch.no_grad()
def _generate(
    model: Qwen3ForCausalLM,
    bank: IndexerBank,
    ids: torch.LongTensor,
    *,
    mode: str,
    fast: bool,
    steps: int = DECODE_STEPS,
) -> tuple[list[torch.Tensor], HFKiviDynamicCache, Phase5ReuseBackend, dict]:
    """Run one cached Prefill + Decode loop and return per-call logits and KIVI state."""
    backend = _backend(bank, fast=fast)
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    cache = _kivi_cache(mode)
    logits: list[torch.Tensor] = []
    try:
        with adapter.request_context("hf-kivi-e2e"):
            logits.append(
                model(
                    input_ids=ids[:, :PREFILL_TOKENS], cache=cache, use_cache=True
                ).logits
            )
            for step in range(PREFILL_TOKENS, PREFILL_TOKENS + steps):
                logits.append(
                    model(
                        input_ids=ids[:, step : step + 1], cache=cache, use_cache=True
                    ).logits
                )
        summary = cache.kivi.summary()
    finally:
        adapter.uninstall(model)
    return logits, cache, backend, summary


def _assert_no_full_length_tensor(cache: HFKiviDynamicCache) -> None:
    """Every live tensor's token/group axis must be shorter than the cached history."""
    total = max(
        (int(cache.kivi.tokens(layer)) for layer in cache.kivi.layers), default=0
    )
    assert total > 0
    live = cache.kivi.live_tensors()
    assert live
    for name, tensor in live.items():
        assert tensor.ndim >= 3, (name, tuple(tensor.shape))
        assert int(tensor.shape[2]) < total, (name, tuple(tensor.shape), total)


# ---------------------------------------------------------------------------
# (a) HF Cache contract and zero dense history
# ---------------------------------------------------------------------------


def test_make_kivi_cache_for_mode_covers_all_supported_modes() -> None:
    assert KIVI_CACHE_MODES == {
        "kivi_k8v8": (8, 8),
        "kivi_k8v4": (8, 4),
        "kivi_k4v4": (4, 4),
    }
    for mode, (key_bits, value_bits) in KIVI_CACHE_MODES.items():
        cache = make_kivi_cache_for_mode(mode, group_size=8, recent_window=4, sink_tokens=2)
        assert isinstance(cache, HFKiviDynamicCache)
        assert cache.mode_name == mode
        assert cache.kivi.key_bits == key_bits
        assert cache.kivi.value_bits == value_bits
    with pytest.raises(ValueError, match="Unknown kv cache mode"):
        make_kivi_cache_for_mode("kivi_k3v3")


def test_hf_kivi_dynamic_cache_contract() -> None:
    cache = make_kivi_cache_for_mode(
        "kivi_k8v8", group_size=KIVI_GROUP, recent_window=KIVI_RECENT, sink_tokens=2
    )
    # Empty-cache queries used by HF mask construction must not raise.
    assert cache.get_seq_length() == 0
    assert cache.get_seq_length(3) == 0
    assert cache.get_mask_sizes(5, 0) == (5, 0)
    assert cache.get_mask_sizes(torch.arange(5), 0) == (5, 0)
    assert cache.get_max_length() is None
    assert cache.is_initialized is False
    assert cache.batch_size == 0
    assert len(cache) == 0
    assert cache.has_previous_state is False

    key = torch.randn((1, TINY_KV_HEADS, 32, TINY_HEAD_DIM))
    value = torch.randn((1, TINY_KV_HEADS, 32, TINY_HEAD_DIM))
    returned_k, returned_v = cache.update(key, value, 0)
    # Zero duplication: update returns exactly the incoming slice, not a dense history.
    assert returned_k is key and returned_v is value
    assert cache.get_seq_length(0) == 32
    assert cache.get_mask_sizes(4, 0) == (36, 0)
    assert cache.get_mask_sizes(torch.arange(4), 0) == (36, 0)
    assert cache.is_initialized is True
    assert cache.batch_size == 1
    assert len(cache) == 1
    assert cache.has_previous_state is True
    assert cache.is_sliding == [False]
    assert cache.is_linear == [False]
    assert cache.is_dummy == [False]
    assert cache.is_compileable is False
    assert cache.live_bytes() < cache.uncompressed_equivalent_bytes()
    assert cache.kivi.summary()["full_length_bf16_retained"] is False
    _assert_no_full_length_tensor(cache)

    cache.reset()
    assert cache.get_seq_length() == 0
    assert cache.is_initialized is False
    assert len(cache) == 0


def test_qwen3_adapter_passes_kivi_cache_and_logical_length() -> None:
    """The wrapper must hand Core only the incoming slice plus `total_kv_len`."""
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    backend = _backend(bank, fast=True)
    calls: list[tuple[int, int, int, int]] = []
    original = Phase5ReuseBackend.__call__

    def recording(inner, inputs, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(
            (
                int(inputs.layer_idx),
                int(inputs.key.shape[2]),
                int(inputs.query.shape[2]),
                int(inputs.total_kv_len) if inputs.total_kv_len is not None else -1,
            )
        )
        assert isinstance(inputs.kivi_cache, HHSAKiviCache)
        return original(inner, inputs, *args, **kwargs)

    import hhsa.core.phase5_reuse as phase5

    phase5.Phase5ReuseBackend.__call__ = recording  # type: ignore[method-assign]
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    cache = _kivi_cache()
    set_seed(7)
    ids = torch.randint(0, VOCAB, (1, PREFILL_TOKENS + 3))
    try:
        with torch.no_grad(), adapter.request_context("hf-kivi-contract"):
            model(input_ids=ids[:, :PREFILL_TOKENS], cache=cache, use_cache=True)
            for step in range(PREFILL_TOKENS, PREFILL_TOKENS + 3):
                model(input_ids=ids[:, step : step + 1], cache=cache, use_cache=True)
    finally:
        phase5.Phase5ReuseBackend.__call__ = original  # type: ignore[method-assign]
        adapter.uninstall(model)

    prefill_calls = [call for call in calls if call[1] == PREFILL_TOKENS]
    assert len(prefill_calls) == TINY_LAYERS
    assert all(call[1] == call[2] == call[3] for call in prefill_calls)
    decode_calls = [call for call in calls if call[1] != PREFILL_TOKENS]
    assert len(decode_calls) == 3 * TINY_LAYERS
    # Decode carries exactly one incoming token and the full logical history length.
    assert all(call[1] == 1 and call[3] > call[1] for call in decode_calls)


def test_qwen3_generate_uses_e3_cache_without_dense_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Qwen3ForCausalLM.generate` replaces DynamicCache and stays on the E3 path."""

    def fail(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("dequantize_full must not run under generate()")

    monkeypatch.setattr(HHSAKiviCache, "dequantize_full", fail)
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    backend = _backend(bank, fast=True)
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    cache = _kivi_cache()
    set_seed(21)
    ids = torch.randint(0, VOCAB, (1, PREFILL_TOKENS))
    try:
        output = model.generate(
            input_ids=ids,
            cache=cache,
            max_new_tokens=16,
            do_sample=False,
            use_cache=True,
        )
    finally:
        adapter.uninstall(model)

    assert output.shape == (1, PREFILL_TOKENS + 16)
    assert backend.runtime_stats["legacy_calls"] == 0
    assert backend.runtime_stats["dense_prefill_calls"] == TINY_LAYERS
    assert backend.runtime_stats["fast_decode_calls"] > 0
    # The final sampled token has not been forwarded through the model yet.
    assert cache.get_seq_length(0) == PREFILL_TOKENS + 15
    assert cache.live_bytes() < cache.uncompressed_equivalent_bytes()
    _assert_no_full_length_tensor(cache)


def test_attention_inputs_allow_kivi_incoming_slice_with_logical_length() -> None:
    """The contract accepts `key.shape[2] == Tq` only when KIVI/`total_kv_len` are set."""
    b, tq, tk = 1, 1, 9
    generator = torch.Generator().manual_seed(3)
    inputs = AttentionInputs(
        query=torch.randn((b, 4, tq, 16), generator=generator),
        key=torch.randn((b, 2, tq, 16), generator=generator),
        value=torch.randn((b, 2, tq, 16), generator=generator),
        query_positions=torch.tensor([[tk - 1]]),
        key_positions=torch.arange(tk).view(1, tk),
        valid_mask=torch.ones((b, tq, tk), dtype=torch.bool),
        scaling=16**-0.5,
        layer_idx=0,
        kivi_cache=object(),
        total_kv_len=tk,
    )
    validate_attention_inputs(inputs)

    with pytest.raises(ValueError, match="key_positions shape"):
        validate_attention_inputs(
            replace(inputs, key_positions=torch.arange(tk - 1).view(1, tk - 1))
        )
    with pytest.raises(ValueError, match="valid_mask shape"):
        validate_attention_inputs(
            replace(inputs, valid_mask=torch.ones((b, tq, tk - 1), dtype=torch.bool))
        )
    with pytest.raises(ValueError, match="KIVI-backed key length"):
        validate_attention_inputs(
            replace(
                inputs,
                key=torch.randn((b, 2, 3, 16), generator=generator),
                value=torch.randn((b, 2, 3, 16), generator=generator),
            )
        )
    # Without the KIVI fields the original `Tk == key.shape[2]` contract still applies.
    with pytest.raises(ValueError, match="key_positions shape"):
        validate_attention_inputs(
            replace(inputs, kivi_cache=None, total_kv_len=None)
        )


# ---------------------------------------------------------------------------
# (b) dequantize_full is never used by the E3 fast path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_dequantize_full_never_called_during_prefill_and_decode(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    def fail(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("dequantize_full must never run on the E3 fast path")

    monkeypatch.setattr(HHSAKiviCache, "dequantize_full", fail)
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(5)
    ids = torch.randint(0, VOCAB, (1, PREFILL_TOKENS + DECODE_STEPS))
    logits, cache, backend, summary = _generate(model, bank, ids, mode=mode, fast=True)

    assert len(logits) == 1 + DECODE_STEPS
    assert torch.isfinite(logits[-1]).all()
    assert backend.runtime_stats["dense_prefill_calls"] == TINY_LAYERS
    assert backend.runtime_stats["fast_decode_calls"] > 0
    assert backend.runtime_stats["legacy_calls"] == 0
    assert summary["quantized_tokens"] >= KIVI_GROUP
    assert summary["full_length_bf16_retained"] is False


# ---------------------------------------------------------------------------
# (c) Multi-step Decode parity with the dense-dequantized legacy reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_decode_matches_dense_dequantized_legacy_reference(mode: str) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(7)
    ids = torch.randint(0, VOCAB, (1, PREFILL_TOKENS + DECODE_STEPS))

    got, cache, backend, summary = _generate(model, bank, ids, mode=mode, fast=True)
    ref, ref_cache, ref_backend, ref_summary = _generate(
        model, bank, ids, mode=mode, fast=False
    )

    assert backend.runtime_stats["legacy_calls"] == 0
    assert backend.runtime_stats["dense_prefill_calls"] == TINY_LAYERS
    # Prefill is 12 = token_budget (dense limit); Decode starts at Tk=13 (sparse).
    assert backend.runtime_stats["fast_decode_calls"] == DECODE_STEPS * TINY_LAYERS
    assert ref_backend.runtime_stats["legacy_calls"] == (1 + DECODE_STEPS) * TINY_LAYERS

    for index, (fast_logits, reference_logits) in enumerate(zip(got, ref)):
        torch.testing.assert_close(
            fast_logits,
            reference_logits,
            atol=1e-4,
            rtol=1e-3,
            msg=f"Prefill+Decode call {index}",
        )

    # Both runs crossed KIVI's group boundary and flushed quantized tokens while the
    # r=4 block boundaries moved from dense-limit into sparse Decode.
    assert summary["quantized_tokens"] >= 2 * KIVI_GROUP
    assert ref_summary["quantized_tokens"] == summary["quantized_tokens"]
    assert cache.live_bytes() < cache.uncompressed_equivalent_bytes()
    assert ref_cache.live_bytes() < ref_cache.uncompressed_equivalent_bytes()
    _assert_no_full_length_tensor(cache)
    assert cache.kivi.sink_tokens(0) == KIVI_SINK
    assert cache.kivi.quantized_tokens(0) >= KIVI_GROUP
    assert cache.kivi.residual_tokens(0) < KIVI_RECENT + KIVI_GROUP


def test_dense_limit_to_sparse_transition_never_dequantizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tk <= token_budget uses the dense-slot limit; the next Decode is sparse Top-K."""

    def fail(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("dequantize_full called on E3 path")

    monkeypatch.setattr(HHSAKiviCache, "dequantize_full", fail)
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(9)
    ids = torch.randint(0, VOCAB, (1, TOKEN_BUDGET + 2))
    logits, cache, backend, summary = _generate(
        model, bank, ids, mode="kivi_k8v8", fast=True, steps=2
    )
    assert len(logits) == 1 + 2
    assert backend.runtime_stats["fast_decode_calls"] == 2 * TINY_LAYERS
    assert backend.runtime_stats["dense_prefill_calls"] == TINY_LAYERS
    # Prefill is inside the dense limit (Tk == token_budget); the two Decode steps are
    # sparse (Tk > token_budget) but still below the first KIVI group flush.
    assert cache.get_seq_length(0) == TOKEN_BUDGET + 2
    assert summary["quantized_tokens"] == 0


# ---------------------------------------------------------------------------
# (d) e2e_benchmark wiring and real KV accounting
# ---------------------------------------------------------------------------


def test_e2e_benchmark_records_kivi_mode_and_reduced_bytes(scratch_dir: Path) -> None:
    out = scratch_dir / "e2e_kivi_k8v4.json"
    report = bench.run_e2e_benchmark(
        out=out,
        lengths=[PREFILL_TOKENS],
        gen_tokens=4,
        warmup=0,
        repeats=1,
        mode="phase5",
        follower_mode="reindex",
        layer_mode_overrides={1: "reuse"},
        mandatory_sink_blocks=0,
        dense_factory=lambda: (_tiny_qwen3(), None),
        hhsa_factory=lambda: (
            _tiny_qwen3(),
            None,
            Qwen3Adapter(query_chunk_size=None),
        ),
        indexer_bank=_tiny_bank(_tiny_qwen3()),
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=7,
        query_chunk_size=None,
        token_budget=TOKEN_BUDGET,
        candidate_budget=CANDIDATE_BUDGET,
        block_size=BLOCK_SIZE,
        group_size=PHASE5_GROUP,
        fast_runtime=True,
        prefill_mode="dense_sdpa",
        kv_cache_mode="kivi_k8v4",
        kivi_group_size=KIVI_GROUP,
        kivi_recent_window=4,
        kivi_sink_tokens=2,
    )

    assert report["kv_cache_mode"] == "kivi_k8v4"
    assert report["kivi_group_size"] == KIVI_GROUP
    assert report["kivi_recent_window"] == 4
    assert report["kivi_sink_tokens"] == 2

    dense_row = report["arms"][bench.DENSE_ARM]["lengths"][str(PREFILL_TOKENS)]
    assert dense_row["status"] == "ok"
    assert report["arms"][bench.DENSE_ARM]["kv_cache_mode"] == "bf16"
    assert "kv_cache_live_bytes" not in dense_row["memory"]

    arm = report["arms"][bench.DENSE_MASK_ARM]
    assert arm["kv_cache_mode"] == "kivi_k8v4"
    row = arm["lengths"][str(PREFILL_TOKENS)]
    assert row["status"] == "ok"
    assert row["kv_cache_mode"] == "kivi_k8v4"
    assert "peak_vram_bytes" in row
    memory = row["memory"]
    assert memory["kv_cache_mode"] == "kivi_k8v4"
    assert memory["kv_cache_live_bytes"] > 0
    assert memory["kv_cache_live_bytes"] < memory["kv_uncompressed_equivalent_bytes"]
    assert memory["kv_compression_ratio"] > 1.0
    assert memory["kv_bytes_per_token"] > 0
    # Real reduction versus the BF16 DynamicCache reference arm on the same prompt.
    assert memory["kv_bytes_per_token"] < dense_row["memory"]["kv_bytes_per_token"]
    assert arm["runtime_stats"]["dense_prefill_calls"] > 0
    assert arm["runtime_stats"]["legacy_calls"] == 0


@pytest.mark.parametrize("mode", MODES)
def test_e3_fast_decode_zero_sync_and_native_gqa_parity(mode: str) -> None:
    """Fast decode (`unique_slots=True, strict_validation=False`, native GQA `Tq=1`) matches reference."""
    from hhsa.cache.hf_kivi_cache import sparse_attention_from_kivi_slots

    set_seed(13)
    cache = make_kivi_cache_for_mode(
        mode, group_size=KIVI_GROUP, recent_window=KIVI_RECENT, sink_tokens=KIVI_SINK
    )
    b, hq, hkv, tk, d = 1, TINY_HEADS, TINY_KV_HEADS, 28, TINY_HEAD_DIM
    k = torch.randn((b, hkv, tk, d), dtype=torch.float32)
    v = torch.randn((b, hkv, tk, d), dtype=torch.float32)
    cache.update(k, v, 0)
    assert cache.kivi.sink_tokens(0) == KIVI_SINK
    assert cache.kivi.quantized_tokens(0) >= 2 * KIVI_GROUP
    assert cache.kivi.residual_tokens(0) > 0

    q1 = torch.randn((b, hq, 1, d), dtype=torch.float32)
    slots_1 = torch.tensor([[[0, 1, 5, 11, 18, 25, 27, -1]]], dtype=torch.int32)
    scale = d**-0.5

    ref_strict = sparse_attention_from_kivi_slots(
        q1, cache.kivi, 0, slots_1, scale, unique_slots=False, strict_validation=True
    )
    fast_decode = sparse_attention_from_kivi_slots(
        q1, cache.kivi, 0, slots_1, scale, unique_slots=True, strict_validation=False
    )
    # Compare against the general Tq > 1 einsum path by stacking a second query row.
    q2 = torch.cat([q1, q1], dim=2)
    slots_2 = torch.cat([slots_1, slots_1], dim=1)
    ref_tq2 = sparse_attention_from_kivi_slots(
        q2, cache.kivi, 0, slots_2, scale, unique_slots=False, strict_validation=True
    )[:, :, :1, :]

    torch.testing.assert_close(fast_decode, ref_strict, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(fast_decode, ref_tq2, atol=1e-6, rtol=1e-5)

