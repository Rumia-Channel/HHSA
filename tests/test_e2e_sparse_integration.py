"""Phase 7 integration tests: slot packing, sparse-core parity, and e2e benchmark wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.contracts import AttentionInputs
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalSparseAttentionBackend,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.core.sparse_attention import (
    IndexedSparseAttentionBackend,
    extract_unique_slot_indices,
    run_sparse_core_chunk,
)
from hhsa.eval import e2e_benchmark as bench
from hhsa.kernels.torch_reference import repeat_kv
from hhsa.kernels.triton_sparse import triton_available, triton_sparse_attention
from hhsa.utils.device import set_seed

CUDA = torch.cuda.is_available()
TRITON = triton_available()


# ---------------------------------------------------------------------------
# Shared tiny-host helpers (no downloads, no external weights).
# ---------------------------------------------------------------------------


def _tiny_qwen3(
    seed: int = 42, *, num_layers: int = 2, attn_implementation: str = "eager"
) -> Qwen3ForCausalLM:
    set_seed(seed)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    config._attn_implementation = attn_implementation
    model = Qwen3ForCausalLM(config).to(dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _tiny_bank(
    model: Qwen3ForCausalLM, *, block_size: int = 4, seed: int = 11, dtype: torch.dtype = torch.float32
) -> IndexerBank:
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
        block_size=block_size,
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(spec, config)
    bank.eval().to(dtype=dtype)
    return bank


def _causal_inputs(
    *,
    batch: int = 2,
    hq: int = 4,
    hkv: int = 2,
    tq: int = 7,
    tk: int = 19,
    head_dim: int = 8,
    value_dim: int = 8,
    hidden_size: int = 64,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    seed: int = 7,
) -> AttentionInputs:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    query = torch.randn((batch, hq, tq, head_dim), generator=generator, dtype=torch.float32).to(
        dtype=dtype, device=device
    )
    key = torch.randn((batch, hkv, tk, head_dim), generator=generator, dtype=torch.float32).to(
        dtype=dtype, device=device
    )
    value = torch.randn((batch, hkv, tk, value_dim), generator=generator, dtype=torch.float32).to(
        dtype=dtype, device=device
    )
    hidden = torch.randn((batch, tk, hidden_size), generator=generator, dtype=torch.float32).to(
        dtype=dtype, device=device
    )
    query_positions = torch.arange(tk - tq, tk, dtype=torch.long, device=device).expand(batch, tq).clone()
    key_positions = torch.arange(tk, dtype=torch.long, device=device).expand(batch, tk).clone()
    valid_mask = torch.ones((batch, tq, tk), dtype=torch.bool, device=device)
    return AttentionInputs(
        query=query,
        key=key,
        value=value,
        query_positions=query_positions,
        key_positions=key_positions,
        valid_mask=valid_mask,
        scaling=head_dim**-0.5,
        layer_idx=0,
        hidden_states=hidden,
    )


def _random_selection(effective_mask: torch.BoolTensor, *, seed: int = 13) -> torch.BoolTensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    probability = torch.rand(effective_mask.shape, generator=generator).to(effective_mask.device)
    selected = effective_mask & (probability < 0.35)
    selected[:, -1, :] = False  # exercise an empty row
    selected[:, 0, :] = effective_mask[:, 0, :]  # exercise a full row
    return selected


def _slot_gather_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    slots: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Gather K/V by packed slot indices and run the same softmax math as the core."""
    batch, hq, tq, head_dim = query.shape
    hkv = key.shape[1]
    n_rep = hq // hkv
    k_rep = repeat_kv(key, n_rep)
    v_rep = repeat_kv(value, n_rep)
    tk = key.shape[2]
    value_dim = value.shape[-1]
    ksel = slots.shape[-1]
    valid = slots >= 0
    indices = slots.clamp_min(0)

    k_gather_idx = indices[:, None, :, :, None].expand(batch, hq, tq, ksel, head_dim)
    v_gather_idx = indices[:, None, :, :, None].expand(batch, hq, tq, ksel, value_dim)
    k_gathered = torch.gather(
        k_rep[:, :, None, :, :].expand(batch, hq, tq, tk, head_dim), 3, k_gather_idx
    )
    v_gathered = torch.gather(
        v_rep[:, :, None, :, :].expand(batch, hq, tq, tk, value_dim), 3, v_gather_idx
    )

    scores = torch.matmul(query.unsqueeze(-2), k_gathered.transpose(-1, -2)).squeeze(-2)
    scores_fp32 = (scores * scaling).to(torch.float32).masked_fill(~valid[:, None, :, :], float("-inf"))
    has_valid = valid[:, None, :, :].any(dim=-1, keepdim=True)
    probs = torch.softmax(scores_fp32, dim=-1)
    probs = torch.where(has_valid, probs, torch.zeros_like(probs))
    return torch.matmul(probs.to(query.dtype).unsqueeze(-2), v_gathered).squeeze(-2)


# ---------------------------------------------------------------------------
# extract_unique_slot_indices
# ---------------------------------------------------------------------------


def test_extract_unique_slot_indices_ragged_rows_padding_and_uniqueness() -> None:
    batch, tq, tk = 3, 4, 11
    generator = torch.Generator(device="cpu").manual_seed(0)
    selected = torch.zeros((batch, tq, tk), dtype=torch.bool)
    for b in range(batch):
        for t in range(tq):
            count = (b * tq + t) % (tk + 1)  # includes an empty row and a full row
            if count:
                chosen = torch.randperm(tk, generator=generator)[:count]
                selected[b, t, chosen] = True

    slots = extract_unique_slot_indices(selected)
    assert slots.shape == (batch, tq, tk)
    assert slots.dtype == torch.int32

    for b in range(batch):
        for t in range(tq):
            row = slots[b, t]
            chosen = row[row >= 0]
            expected = torch.nonzero(selected[b, t], as_tuple=False).flatten()
            assert torch.equal(chosen, expected.to(torch.int32))
            assert torch.unique(chosen).numel() == chosen.numel()
            assert torch.equal(row[len(chosen):], torch.full_like(row[len(chosen):], -1))


def test_extract_unique_slot_indices_empty_full_and_zero_width() -> None:
    never = torch.zeros((2, 3, 9), dtype=torch.bool)
    empty = extract_unique_slot_indices(never)
    assert empty.shape == (2, 3, 1)
    assert torch.equal(empty, torch.full_like(empty, -1))

    full = torch.ones((2, 3, 9), dtype=torch.bool)
    packed = extract_unique_slot_indices(full)
    assert packed.shape == (2, 3, 9)
    expected = torch.arange(9, dtype=torch.int32).expand(2, 3, 9)
    assert torch.equal(packed, expected)

    zero_width = extract_unique_slot_indices(torch.zeros((2, 3, 0), dtype=torch.bool))
    assert zero_width.shape == (2, 3, 0)


def test_extract_unique_slot_indices_max_slots_cap() -> None:
    selected = torch.zeros((1, 2, 8), dtype=torch.bool)
    selected[0, 0, [1, 3, 5, 7]] = True
    selected[0, 1, [0, 2]] = True
    capped = extract_unique_slot_indices(selected, max_slots=3)
    assert capped.shape == (1, 2, 3)
    assert capped[0, 0].tolist() == [1, 3, 5]
    assert capped[0, 1].tolist() == [0, 2, -1]


def test_extract_unique_slot_indices_decode_fast_path_matches_generic() -> None:
    tk = 37
    generator = torch.Generator(device="cpu").manual_seed(5)
    selected = torch.rand((1, 1, tk), generator=generator) < 0.25
    selected[0, 0, 0] = True
    decode_slots = extract_unique_slot_indices(selected)
    assert decode_slots.shape[0] == 1 and decode_slots.shape[1] == 1

    generic_slots = extract_unique_slot_indices(selected.expand(2, 1, tk).clone())
    assert torch.equal(decode_slots[0], generic_slots[0])
    chosen = decode_slots[0, 0]
    expected = torch.nonzero(selected[0, 0], as_tuple=False).flatten().to(torch.int32)
    assert torch.equal(chosen[: expected.numel()], expected)
    assert torch.equal(chosen[expected.numel():], torch.full_like(chosen[expected.numel():], -1))

    empty = extract_unique_slot_indices(torch.zeros((1, 1, tk), dtype=torch.bool))
    assert empty.shape == (1, 1, 1)
    assert empty.item() == -1


# ---------------------------------------------------------------------------
# Slot gather vs dense-mask core
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,hq,hkv,tolerance",
    [
        (torch.float32, 4, 2, (1e-5, 1e-4)),
        (torch.float32, 6, 2, (1e-5, 1e-4)),
        (torch.bfloat16, 4, 2, (0.008, 0.01)),
        (torch.bfloat16, 6, 2, (0.008, 0.01)),
    ],
)
def test_slot_gather_matches_dense_mask_core(
    dtype: torch.dtype, hq: int, hkv: int, tolerance: tuple[float, float]
) -> None:
    inputs = _causal_inputs(hq=hq, hkv=hkv, dtype=dtype)
    logical_causal = inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None]
    effective_mask = inputs.valid_mask & logical_causal
    selected = _random_selection(effective_mask)
    assert not selected[:, -1].any()
    assert bool((selected[:, 0] == effective_mask[:, 0]).all())

    k_rep = repeat_kv(inputs.key, hq // hkv)
    v_rep = repeat_kv(inputs.value, hq // hkv)
    dense, _teacher, _probs = run_sparse_core_chunk(
        q_chunk=inputs.query,
        k_rep_t=k_rep.transpose(2, 3),
        v_rep=v_rep,
        scaling=inputs.scaling,
        sel_mask=selected,
        mask_chunk=effective_mask,
        q_pos_chunk=inputs.query_positions,
        key_positions=inputs.key_positions,
        layer_idx=0,
        out_dtype=dtype,
        dropout_p=0.0,
        training=False,
        return_attn_probs=False,
        observer=None,
        compute_teacher=False,
        core_kernel="dense_mask",
        k_raw=inputs.key,
        v_raw=inputs.value,
        max_slots=selected.sum(dim=-1).max().item(),
    )
    slots = extract_unique_slot_indices(selected)
    gathered = _slot_gather_attention(inputs.query, inputs.key, inputs.value, slots, inputs.scaling)

    torch.testing.assert_close(gathered, dense, atol=tolerance[0], rtol=tolerance[1])
    assert torch.isfinite(dense).all()

    # Packing must preserve the exact selection mask (including the empty row).
    reconstructed = torch.zeros_like(selected)
    batch_idx, query_idx, slot_idx = torch.nonzero(slots >= 0, as_tuple=True)
    reconstructed[batch_idx, query_idx, slots[batch_idx, query_idx, slot_idx].to(torch.long)] = True
    assert torch.equal(reconstructed, selected)

# ---------------------------------------------------------------------------
# core_kernel wiring on all three backends
# ---------------------------------------------------------------------------


def _make_backend(kind: str, bank: IndexerBank, core_kernel: str):
    if kind == "qsa":
        return IndexedSparseAttentionBackend(bank, 8, core_kernel=core_kernel)
    if kind == "hierarchical":
        config = HierarchicalConfig(
            group_size=2,
            candidate_budget=16,
            token_budget=8,
            mandatory_sink_blocks=0,
        )
        return HierarchicalSparseAttentionBackend(bank, config, core_kernel=core_kernel)
    if kind == "phase5":
        config = Phase5Config(
            group_size=2,
            candidate_budget=16,
            token_budget=8,
            default_follower_mode="reuse",
            mandatory_sink_blocks=0,
        )
        return Phase5ReuseBackend(bank, config, core_kernel=core_kernel)
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["qsa", "hierarchical", "phase5"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_core_kernel_triton_cpu_fallback_matches_dense_mask(kind: str, dtype: torch.dtype) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model, block_size=4, dtype=torch.float32)
    inputs = _causal_inputs(dtype=dtype, device="cpu")
    assert not inputs.query.is_cuda

    with torch.no_grad():
        dense = _make_backend(kind, bank, "dense_mask")(inputs).output
        fallback = _make_backend(kind, bank, "triton")(inputs).output

    assert torch.isfinite(dense).all()
    assert torch.isfinite(fallback).all()
    torch.testing.assert_close(fallback, dense, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not (CUDA and TRITON), reason="requires CUDA and Triton")
@pytest.mark.parametrize("kind", ["qsa", "hierarchical", "phase5"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_core_kernel_triton_cuda_parity(kind: str, dtype: torch.dtype) -> None:
    device = torch.device("cuda")
    model = _tiny_qwen3()
    bank = _tiny_bank(model, block_size=4, dtype=torch.float32).to(device)
    inputs = _causal_inputs(dtype=dtype, device=device)

    with torch.no_grad():
        dense = _make_backend(kind, bank, "dense_mask")(inputs).output
        triton = _make_backend(kind, bank, "triton")(inputs).output

    tolerance = (1e-5, 1e-4) if dtype == torch.float32 else (0.008, 0.01)
    torch.testing.assert_close(triton, dense, atol=tolerance[0], rtol=tolerance[1])


@pytest.mark.skipif(not (CUDA and TRITON), reason="requires CUDA and Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_slot_gather_matches_dense_mask_core(dtype: torch.dtype) -> None:
    inputs = _causal_inputs(dtype=dtype, device="cuda")
    logical_causal = inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None]
    effective_mask = inputs.valid_mask & logical_causal
    selected = _random_selection(effective_mask)
    k_rep = repeat_kv(inputs.key, inputs.query.shape[1] // inputs.key.shape[1])
    v_rep = repeat_kv(inputs.value, inputs.query.shape[1] // inputs.key.shape[1])
    dense, _teacher, _probs = run_sparse_core_chunk(
        q_chunk=inputs.query,
        k_rep_t=k_rep.transpose(2, 3),
        v_rep=v_rep,
        scaling=inputs.scaling,
        sel_mask=selected,
        mask_chunk=effective_mask,
        q_pos_chunk=inputs.query_positions,
        key_positions=inputs.key_positions,
        layer_idx=0,
        out_dtype=dtype,
        dropout_p=0.0,
        training=False,
        return_attn_probs=False,
        observer=None,
        compute_teacher=False,
        core_kernel="dense_mask",
    )
    slots = extract_unique_slot_indices(selected)
    actual = triton_sparse_attention(
        inputs.query, inputs.key, inputs.value, slots, inputs.scaling, grouped=True
    )
    tolerance = (1e-5, 1e-4) if dtype == torch.float32 else (0.008, 0.01)
    torch.testing.assert_close(actual, dense, atol=tolerance[0], rtol=tolerance[1])


@pytest.mark.skipif(not (CUDA and TRITON), reason="requires CUDA and Triton")
def test_phase5_triton_fast_path_skips_repeat_kv(monkeypatch: pytest.MonkeyPatch) -> None:
    import hhsa.core.phase5_reuse as phase5_module

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("repeat_kv must not run on the Phase 5 Triton fast path")

    monkeypatch.setattr(phase5_module, "repeat_kv", _forbidden)
    device = torch.device("cuda")
    model = _tiny_qwen3()
    bank = _tiny_bank(model, block_size=4, dtype=torch.float32).to(device)
    inputs = _causal_inputs(dtype=torch.bfloat16, device=device)
    config = Phase5Config(
        group_size=2,
        candidate_budget=16,
        token_budget=8,
        default_follower_mode="reuse",
        mandatory_sink_blocks=0,
    )
    backend = Phase5ReuseBackend(bank, config, core_kernel="triton")
    with torch.no_grad():
        output = backend(inputs).output
    assert output.shape == inputs.query.shape
    assert torch.isfinite(output).all()


# ---------------------------------------------------------------------------
# e2e_benchmark helpers and CLI
# ---------------------------------------------------------------------------


def test_parse_lengths_and_parser_defaults() -> None:
    assert bench.parse_lengths(None) == list(bench.DEFAULT_LENGTHS)
    assert bench.parse_lengths([64, 32, 64]) == [64, 32]
    with pytest.raises(ValueError):
        bench.parse_lengths([0])
    with pytest.raises(ValueError):
        bench.parse_lengths([])

    parser = bench.build_parser()
    defaults = parser.parse_args(["--out", "out.json"])
    assert defaults.gen_tokens == bench.DEFAULT_GEN_TOKENS
    assert defaults.warmup == bench.DEFAULT_WARMUP
    assert defaults.repeats == bench.DEFAULT_REPEATS
    assert defaults.mode == "qsa"
    assert defaults.checkpoint is None

    parsed = parser.parse_args(
        [
            "--length",
            "2048",
            "--length",
            "4096",
            "--gen-tokens",
            "4",
            "--warmup",
            "1",
            "--repeats",
            "3",
            "--mode",
            "phase5",
            "--checkpoint",
            "ckpt.pt",
            "--out",
            "out.json",
        ]
    )
    assert parsed.lengths == [2048, 4096]
    assert parsed.mode == "phase5"
    assert parsed.checkpoint == Path("ckpt.pt")


def test_main_rejects_invalid_arguments() -> None:
    with pytest.raises(SystemExit) as exc:
        bench.main(["--out", "out.json", "--length", "0"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        bench.main(["--out", "out.json", "--gen-tokens", "0"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        bench.main(["--out", "out.json", "--token-budget", "64", "--candidate-budget", "32"])
    assert exc.value.code == 2


def test_summarize_ms_and_prompt_helpers() -> None:
    summary = bench.summarize_ms([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary["median"] == 3.0
    assert summary["p95"] == pytest.approx(4.8)
    assert summary["n"] == 5
    with pytest.raises(ValueError):
        bench.summarize_ms([])

    first = bench.synthesize_prompt(32, vocab_size=256, seed=7, device=torch.device("cpu"))
    second = bench.synthesize_prompt(32, vocab_size=256, seed=7, device=torch.device("cpu"))
    other = bench.synthesize_prompt(32, vocab_size=256, seed=8, device=torch.device("cpu"))
    assert first.shape == (1, 32)
    assert torch.equal(first, second)
    assert not torch.equal(first, other)
    assert int(first.min()) >= 2 and int(first.max()) < 256


def test_measure_cache_kv_bytes_and_memory_breakdown() -> None:
    model = _tiny_qwen3(attn_implementation="eager")
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        model(input_ids=torch.randint(0, 256, (1, 12)), cache=cache, use_cache=True)
    size, length = bench.measure_cache_kv_bytes(cache)
    assert length == 12
    assert size > 0
    breakdown = bench._memory_breakdown(cache, None)
    assert breakdown["main_kv_bytes"] == size
    assert breakdown["indexer_kv_bytes"] == 0
    assert breakdown["candidate_cache_peak_bytes"] == 0
    assert breakdown["main_kv_bytes_per_token"] == pytest.approx(size / 12)


def test_triton_runtime_reports_cpu_unavailable() -> None:
    available, reason = bench._triton_runtime(torch.device("cpu"))
    assert available is False
    assert reason is not None and "CUDA" in reason
    assert bench._max_or_none(None, 3, 7) == 7
    assert bench._max_or_none(None, None) is None


@pytest.mark.parametrize("mode", ["qsa", "hierarchical", "phase5"])
def test_run_e2e_benchmark_cpu_writes_report(mode: str, tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = _tiny_qwen3(attn_implementation="eager")
    bank = _tiny_bank(model, block_size=4)

    def dense_factory():
        return _tiny_qwen3(attn_implementation="sdpa"), None

    def hhsa_factory():
        return _tiny_qwen3(attn_implementation="eager"), None, Qwen3Adapter(query_chunk_size=8)

    out = tmp_path / f"e2e_{mode}.json"
    report = bench.run_e2e_benchmark(
        out=out,
        lengths=[16, 24],
        gen_tokens=2,
        warmup=0,
        repeats=2,
        mode=mode,
        device=device,
        dtype=torch.float32,
        indexer_bank=bank,
        token_budget=8,
        candidate_budget=16,
        group_size=2,
        mandatory_sink_blocks=0,
        dense_factory=dense_factory,
        hhsa_factory=hhsa_factory,
    )
    assert out.is_file()
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["mode"] == mode
    assert written["lengths"] == [16, 24]
    assert written["environment"]["device_type"] == "cpu"

    arms = report["arms"]
    assert set(arms) == {bench.DENSE_ARM, bench.DENSE_MASK_ARM, bench.TRITON_ARM}
    for arm in (bench.DENSE_ARM, bench.DENSE_MASK_ARM):
        assert arms[arm]["status"] == "ok"
        for length in ("16", "24"):
            row = arms[arm]["lengths"][length]
            expected_kv_len = int(length) + 2 - 1
            assert row["status"] == "ok"
            assert row["prefill_ms"]["median"] > 0
            assert row["e2e_ms"]["median"] >= row["prefill_ms"]["median"] * 0.5
            assert row["memory"]["main_kv_bytes"] > 0
            assert row["memory"]["kv_len"] == expected_kv_len
            assert row["peak_allocated_vram_bytes"] is None

    assert arms[bench.TRITON_ARM]["status"] == "unavailable"
    assert "CUDA" in arms[bench.TRITON_ARM]["reason"]
    comparison = report["comparison"]["16"][bench.DENSE_MASK_ARM]
    assert set(comparison["speedup_vs_dense_sdpa"]) == {
        "prefill_ms",
        "ttft_ms",
        "e2e_ms",
        "decode_ms_per_token",
    }
    assert comparison["speedup_vs_dense_sdpa"]["prefill_ms"] > 0
