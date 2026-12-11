"""Tests for the Directive Section 5.1 stage-breakdown profiler."""

from __future__ import annotations

import json
import math
import shutil
import uuid
from pathlib import Path

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter, Qwen3AttentionWrapper
from hhsa.cache.candidate_cache import CandidateCache
from hhsa.core.indexer import IndexerBank, IndexerConfig, TokenIndexer
from hhsa.eval.profile_stages import (
    ADDITIVE_STAGE_KEYS,
    DENSE_ARM,
    DENSE_MASK_ARM,
    HHSA_SUBSTAGE_KEYS,
    STAGE_KEYS,
    TRITON_ARM,
    aggregate_stage_samples,
    amdahl_max_model_speedup,
    build_parser,
    compose_stage_metrics,
    main,
    parse_lengths,
    parse_reuse_layers,
    run_profile,
    synthesize_prompt,
)


@pytest.fixture()
def scratch_dir():
    """Workspace-local scratch dir (deleted even when the test fails)."""
    root = Path(__file__).resolve().parents[1] / f".pytest_profile_stages_{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=128,
        attention_dropout=0.0,
        layer_types=["full_attention", "full_attention"],
    )


def _tiny_model(attn_implementation: str = "eager") -> Qwen3ForCausalLM:
    model = Qwen3ForCausalLM(_tiny_config())
    model.config._attn_implementation = attn_implementation
    return model.eval()


def _tiny_bank(block_size: int = 4) -> IndexerBank:
    spec_model = _tiny_model("eager")
    spec = Qwen3Adapter().get_model_spec(spec_model)
    config = IndexerConfig(
        num_q_heads=2,
        num_k_heads=1,
        head_dim=8,
        use_head_weights=True,
        use_qk_norm=True,
        rope_theta=1_000_000.0,
        block_size=block_size,
        teacher_pool="sum",
    )
    return IndexerBank.from_model_spec(
        spec, config, sparse_layers=(0, 1)
    ).eval()


def _profile(
    scratch_dir: Path,
    *,
    mode: str = "phase5",
    follower_mode: str = "reindex",
    reuse_layers: list[int] | None = None,
    lengths: list[int] | None = None,
    decode_steps: int = 1,
    warmup: int = 0,
    repeats: int = 1,
    created_models: list[Qwen3ForCausalLM] | None = None,
) -> dict:
    def dense_factory():
        return _tiny_model("sdpa"), None

    def hhsa_factory():
        model = _tiny_model("eager")
        if created_models is not None:
            created_models.append(model)
        return model, None, Qwen3Adapter(query_chunk_size=16)

    return run_profile(
        out=scratch_dir / "profile.json",
        lengths=lengths or [16],
        decode_steps=decode_steps,
        warmup=warmup,
        repeats=repeats,
        mode=mode,
        follower_mode=follower_mode,
        reuse_layers=reuse_layers,
        dense_factory=dense_factory,
        hhsa_factory=hhsa_factory,
        indexer_bank=_tiny_bank(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=7,
        query_chunk_size=16,
        token_budget=8,
        candidate_budget=16,
        block_size=4,
        group_size=2,
        mandatory_sink_blocks=1,
    )


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------


def test_parser_defaults_and_repeatable_lengths() -> None:
    parser = build_parser()
    defaults = parser.parse_args(["--out", "profile.json"])
    assert defaults.model_root is None
    assert defaults.host is None
    assert defaults.checkpoint is None
    assert defaults.mode == "phase5"
    assert defaults.follower_mode == "reuse"
    assert defaults.decode_steps == 1
    assert defaults.warmup == 1
    assert defaults.repeats == 3
    assert parse_lengths(defaults.lengths) == [2048, 4096, 8192, 16384]

    args = parser.parse_args(
        [
            "--out",
            "profile.json",
            "--length",
            "32",
            "--length",
            "64",
            "--length",
            "32",
            "--mode",
            "qsa",
            "--follower-mode",
            "reindex",
            "--reuse-layers",
            "1,5",
            "--decode-steps",
            "2",
            "--warmup",
            "0",
            "--repeats",
            "5",
            "--model-root",
            "weights",
            "--host",
            "qwen35",
        ]
    )
    assert args.lengths == [32, 64, 32]
    assert parse_lengths(args.lengths) == [32, 64]
    assert args.mode == "qsa"
    assert args.follower_mode == "reindex"
    assert args.reuse_layers == "1,5"
    assert parse_reuse_layers(args.reuse_layers) == [1, 5]
    assert args.model_root == Path("weights")
    assert args.host == "qwen35"

    with pytest.raises(SystemExit):
        parser.parse_args([])  # --out is required
    with pytest.raises(SystemExit):
        parser.parse_args(["--out", "x", "--mode", "not-a-mode"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--out", "x", "--follower-mode", "not-a-mode"])


def test_main_rejects_invalid_arguments(scratch_dir: Path) -> None:
    out = str(scratch_dir / "profile.json")
    invalid = (
        ["--out", out, "--length", "0"],
        ["--out", out, "--warmup", "-1"],
        ["--out", out, "--decode-steps", "0"],
        ["--out", out, "--candidate-budget", "8", "--token-budget", "16"],
        ["--out", out, "--mode", "qsa", "--reuse-layers", "1"],
        ["--out", out, "--host", "qwen35"],
    )
    for argv in invalid:
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2


def test_parse_lengths_and_reuse_layers_validation() -> None:
    assert parse_lengths([64, 32, 64]) == [64, 32]
    with pytest.raises(ValueError):
        parse_lengths([])
    with pytest.raises(ValueError):
        parse_lengths([0])
    with pytest.raises(ValueError):
        parse_lengths([-4])

    assert parse_reuse_layers(None) is None
    assert parse_reuse_layers("") is None
    assert parse_reuse_layers("  ") is None
    assert parse_reuse_layers("1, 5,1") == [1, 5]
    assert parse_reuse_layers([3, 1, 3]) == [3, 1]
    with pytest.raises(ValueError):
        parse_reuse_layers("1,x")
    with pytest.raises(ValueError):
        parse_reuse_layers("-1,5")


# ---------------------------------------------------------------------------
# Pure metric math
# ---------------------------------------------------------------------------


def test_amdahl_math_matches_closed_form_and_clamps() -> None:
    assert amdahl_max_model_speedup(0.0) == pytest.approx(1.0)
    assert amdahl_max_model_speedup(0.5) == pytest.approx(2.0)
    assert amdahl_max_model_speedup(0.75) == pytest.approx(4.0)
    assert amdahl_max_model_speedup(0.9) == pytest.approx(10.0)
    assert amdahl_max_model_speedup(1.0) == pytest.approx(1e6)
    assert amdahl_max_model_speedup(5.0) == pytest.approx(1e6)
    assert amdahl_max_model_speedup(-1.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        amdahl_max_model_speedup(float("nan"))


def test_compose_stage_metrics_stage_sum_accounting() -> None:
    substages = {
        "indexer_proj_and_cache_ms": 6.0,
        "indexer_score_and_select_ms": 8.0,
        "candidate_cache_ms": 2.0,
        "core_attention_kernel_ms": 3.0,
    }
    stages = compose_stage_metrics(
        wall_total_ms=100.0,
        gpu_event_total_ms=80.0,
        decoder_layer_total_ms=70.0,
        attention_total_ms=40.0,
        cache_update_ms=5.0,
        hhsa_backend_ms=20.0,
        substage_ms=substages,
        device_type="cuda",
    )
    assert stages["backbone_qkv_o_ms"] == pytest.approx(15.0)
    assert stages["backbone_ffn_non_attn_ms"] == pytest.approx(30.0)
    assert stages["lm_head_and_other_ms"] == pytest.approx(30.0)
    assert stages["main_kv_cache_update_ms"] == pytest.approx(5.0)
    assert stages["hhsa_attention_total_ms"] == pytest.approx(20.0)
    assert stages["hhsa_substage_sum_ms"] == pytest.approx(19.0)
    assert stages["hhsa_backend_other_ms"] == pytest.approx(1.0)
    assert stages["estimated_host_sync_overhead_ms"] == pytest.approx(20.0)
    assert stages["hhsa_replaceable_fraction"] == pytest.approx(0.2)
    assert stages["amdahl_max_model_speedup"] == pytest.approx(1.25)
    assert stages["stage_sum_ms"] == pytest.approx(100.0)
    assert stages["stage_sum_rel_error"] == pytest.approx(0.0)
    for key in STAGE_KEYS:
        assert key in stages
    for key in ADDITIVE_STAGE_KEYS:
        assert float(stages[key]) >= 0.0
    assert float(stages["stage_sum_ms"]) == pytest.approx(
        sum(float(stages[key]) for key in ADDITIVE_STAGE_KEYS)
    )

    cpu = compose_stage_metrics(
        wall_total_ms=10.0,
        gpu_event_total_ms=None,
        decoder_layer_total_ms=8.0,
        attention_total_ms=4.0,
        cache_update_ms=0.5,
        hhsa_backend_ms=2.0,
        substage_ms=substages,
        device_type="cpu",
    )
    assert cpu["gpu_event_total_ms"] is None
    assert cpu["estimated_host_sync_overhead_ms"] == 0.0
    assert cpu["stage_sum_ms"] == pytest.approx(10.0)

    with pytest.raises(ValueError):
        compose_stage_metrics(
            wall_total_ms=-1.0,
            gpu_event_total_ms=None,
            decoder_layer_total_ms=0.0,
            attention_total_ms=0.0,
            cache_update_ms=0.0,
            hhsa_backend_ms=0.0,
            substage_ms=substages,
            device_type="cpu",
        )
    with pytest.raises(ValueError):
        compose_stage_metrics(
            wall_total_ms=10.0,
            gpu_event_total_ms=None,
            decoder_layer_total_ms=8.0,
            attention_total_ms=4.0,
            cache_update_ms=0.5,
            hhsa_backend_ms=2.0,
            substage_ms={"indexer_proj_and_cache_ms": 1.0},
            device_type="cpu",
        )
    with pytest.raises(ValueError):
        compose_stage_metrics(
            wall_total_ms=10.0,
            gpu_event_total_ms=5.0,
            decoder_layer_total_ms=8.0,
            attention_total_ms=4.0,
            cache_update_ms=0.5,
            hhsa_backend_ms=2.0,
            substage_ms=substages,
            device_type="cpu",
        )


def test_aggregate_stage_samples_recomputes_derived_values() -> None:
    samples = []
    for index, backend in enumerate((18.0, 20.0, 22.0)):
        samples.append(
            compose_stage_metrics(
                wall_total_ms=100.0,
                gpu_event_total_ms=None,
                decoder_layer_total_ms=70.0,
                attention_total_ms=40.0,
                cache_update_ms=5.0,
                hhsa_backend_ms=backend,
                substage_ms={
                    "indexer_proj_and_cache_ms": 6.0,
                    "indexer_score_and_select_ms": 8.0,
                    "candidate_cache_ms": 2.0,
                    "core_attention_kernel_ms": 3.0,
                },
                device_type="cpu",
            )
        )
    aggregate = aggregate_stage_samples(samples, device_type="cpu")
    assert aggregate["sample_count"] == 3
    assert aggregate["gpu_event_total_ms"] is None
    assert aggregate["hhsa_attention_total_ms"] == pytest.approx(20.0)
    assert aggregate["hhsa_replaceable_fraction"] == pytest.approx(0.2)
    assert aggregate["amdahl_max_model_speedup"] == pytest.approx(1.25)
    assert aggregate["stage_sum_ms"] == pytest.approx(
        sum(float(aggregate[key]) for key in ADDITIVE_STAGE_KEYS)
    )
    assert aggregate["hhsa_substage_sum_ms"] == pytest.approx(
        sum(float(aggregate[key]) for key in HHSA_SUBSTAGE_KEYS)
    )
    assert aggregate["p95"]["wall_total_ms"] == pytest.approx(100.0)
    for key in STAGE_KEYS:
        assert key in aggregate
        assert key in aggregate["p95"]


def test_run_profile_rejects_invalid_configuration(scratch_dir: Path) -> None:
    out = scratch_dir / "profile.json"
    with pytest.raises(ValueError, match="reuse_layers"):
        run_profile(
            out=out,
            mode="qsa",
            reuse_layers=[1],
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="Local pinned weights"):
        run_profile(
            out=out,
            model_root=scratch_dir,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="candidate_budget"):
        run_profile(
            out=out,
            token_budget=8,
            candidate_budget=4,
            device=torch.device("cpu"),
        )


def test_synthesize_prompt_is_deterministic_and_in_vocab() -> None:
    first = synthesize_prompt(
        32, vocab_size=64, seed=123, device=torch.device("cpu")
    )
    second = synthesize_prompt(
        32, vocab_size=64, seed=123, device=torch.device("cpu")
    )
    assert first.shape == (1, 32)
    assert first.dtype == torch.long
    assert torch.equal(first, second)
    assert int(first.min()) >= 2
    assert int(first.max()) < 64


# ---------------------------------------------------------------------------
# End-to-end CPU runs on a tiny synthetic Qwen3 host
# ---------------------------------------------------------------------------


def test_end_to_end_cpu_stage_breakdown(scratch_dir: Path) -> None:
    created: list[Qwen3ForCausalLM] = []
    original_cache_update = DynamicCache.update
    original_score_chunk = TokenIndexer.score_chunk
    original_put_chunk = CandidateCache.put_chunk
    report = _profile(
        scratch_dir,
        mode="phase5",
        follower_mode="reindex",
        reuse_layers=[1],
        lengths=[16, 32],
        decode_steps=2,
        warmup=1,
        repeats=2,
        created_models=created,
    )
    output = scratch_dir / "profile.json"
    assert output.is_file()
    saved = json.loads(output.read_text(encoding="utf-8"))

    assert saved["harness"] == "section_5_1_stage_breakdown_profiler"
    assert saved["directive_section"] == "5.1"
    assert saved["status"] == "ok"
    assert saved["device"] == "cpu"
    assert saved["dtype"] == "float32"
    assert saved["mode"] == "phase5"
    assert saved["follower_mode"] == "reindex"
    assert saved["reuse_layers"] == [1]
    assert saved["lengths"] == [16, 32]
    assert set(saved["arms"]) == {DENSE_ARM, DENSE_MASK_ARM, TRITON_ARM}

    assert saved["arms"][DENSE_ARM]["status"] == "ok"
    assert saved["arms"][DENSE_MASK_ARM]["status"] == "ok"
    assert saved["arms"][DENSE_MASK_ARM]["backend"] == "Phase5ReuseBackend"
    assert saved["arms"][TRITON_ARM]["status"] == "unavailable"
    assert saved["arms"][TRITON_ARM]["lengths"] == {}

    for arm in (DENSE_ARM, DENSE_MASK_ARM):
        for length_key in ("16", "32"):
            row = saved["arms"][arm]["lengths"][length_key]
            assert row["status"] == "ok"
            assert row["effective_seq_len"] == int(length_key)
            for phase, sample_count in (("prefill", 2), ("decode", 4)):
                record = row[phase]
                assert record["status"] == "ok"
                assert record["phase"] == phase
                assert record["sample_count"] == sample_count
                assert record["gpu_event_available"] is False
                assert record["gpu_event_total_ms"] is None
                assert record["estimated_host_sync_overhead_ms"] == 0.0
                assert record["wall_total_ms"] > 0.0
                for key in STAGE_KEYS:
                    assert key in record, f"{arm}/{length_key}/{phase} missing {key}"
                    assert key in record["p95"]
                for key in STAGE_KEYS:
                    if key == "gpu_event_total_ms":
                        continue
                    assert isinstance(record[key], (int, float))
                    assert math.isfinite(float(record[key]))
                    assert float(record[key]) >= 0.0
                for key in HHSA_SUBSTAGE_KEYS:
                    assert record[key] >= 0.0
                assert record["hhsa_replaceable_fraction"] == pytest.approx(
                    min(1.0, record["hhsa_attention_total_ms"] / record["wall_total_ms"])
                )
                assert record["amdahl_max_model_speedup"] == pytest.approx(
                    1.0
                    / max(
                        1e-6,
                        1.0 - record["hhsa_replaceable_fraction"],
                    )
                )
                assert record["stage_sum_ms"] == pytest.approx(
                    sum(float(record[key]) for key in ADDITIVE_STAGE_KEYS)
                )
                assert record["stage_sum_ms"] == pytest.approx(record["wall_total_ms"])
                assert record["stage_sum_rel_error"] <= 0.1
                assert record["hhsa_substage_sum_ms"] == pytest.approx(
                    sum(float(record[key]) for key in HHSA_SUBSTAGE_KEYS)
                )
                assert record["hhsa_backend_other_ms"] >= 0.0

            if arm == DENSE_ARM:
                for phase in ("prefill", "decode"):
                    record = row[phase]
                    assert record["hhsa_attention_total_ms"] == 0.0
                    assert record["hhsa_replaceable_fraction"] == 0.0
                    assert record["amdahl_max_model_speedup"] == pytest.approx(1.0)
                    assert record["hhsa_substage_sum_ms"] == 0.0
            else:
                for phase in ("prefill", "decode"):
                    record = row[phase]
                    assert record["hhsa_attention_total_ms"] > 0.0
                    assert record["hhsa_replaceable_fraction"] > 0.0
                    assert record["amdahl_max_model_speedup"] > 1.0
                    assert record["hhsa_substage_sum_ms"] > 0.0
                    assert record["hhsa_substage_sum_ms"] <= (
                        record["hhsa_attention_total_ms"] * 1.05 + 1e-6
                    )

    # The profiler writes exactly the requested artifact (no scratch/temp dirs).
    assert sorted(path.name for path in scratch_dir.iterdir()) == ["profile.json"]

    # HHSA instrumentation is removed and adapters are uninstalled after profiling.
    assert DynamicCache.update is original_cache_update
    assert TokenIndexer.score_chunk is original_score_chunk
    assert CandidateCache.put_chunk is original_put_chunk
    assert created
    for model in created:
        for layer in model.model.layers:
            assert not isinstance(layer.self_attn, Qwen3AttentionWrapper)
            assert len(layer._forward_pre_hooks) == 0
            assert len(layer._forward_hooks) == 0
            assert len(layer.self_attn._forward_pre_hooks) == 0
            assert len(layer.self_attn._forward_hooks) == 0


@pytest.mark.parametrize("mode", ["qsa", "hierarchical"])
def test_cpu_other_sparse_modes(scratch_dir: Path, mode: str) -> None:
    report = _profile(scratch_dir, mode=mode, lengths=[16], repeats=1)
    assert report["arms"][DENSE_ARM]["status"] == "ok"
    assert report["arms"][DENSE_MASK_ARM]["status"] == "ok"
    assert report["arms"][TRITON_ARM]["status"] == "unavailable"
    row = report["arms"][DENSE_MASK_ARM]["lengths"]["16"]
    assert row["status"] == "ok"
    for phase in ("prefill", "decode"):
        record = row[phase]
        for key in STAGE_KEYS:
            assert key in record
        assert record["hhsa_attention_total_ms"] > 0.0
        assert record["hhsa_substage_sum_ms"] > 0.0
        assert record["stage_sum_rel_error"] <= 0.1
    assert sorted(path.name for path in scratch_dir.iterdir()) == ["profile.json"]


def test_stage15_non_moe_and_cuda_semantics() -> None:
    from hhsa.eval.profile_stages import (
        STAGE15_KEYS,
        aggregate_stage15_samples,
        compose_stage15_metrics,
    )

    stages_10 = {
        "wall_total_ms": 10.0,
        "gpu_event_total_ms": 8.5,
        "estimated_host_sync_overhead_ms": 1.5,
        "attention_total_ms": 4.0,
        "measured_qkv_o_projection_ms": 1.0,
        "main_kv_cache_update_ms": 0.5,
        "hhsa_attention_total_ms": 2.5,
        "candidate_cache_ms": 0.2,
        "measured_ffn_module_ms": 3.0,
    }
    bucket_ms = {
        "core_attention_kernel": 1.2,
        "stage15_indexer_projection": 0.3,
        "stage15_key_compression": 0.2,
        "stage15_indexer_scoring": 0.4,
        "stage15_topk_topc_selection": 0.2,
        "stage15_quant_dequant": 0.0,
        "stage15_h2d_d2h_transfer": 0.1,
    }
    s1 = compose_stage15_metrics(
        stages_10=stages_10,
        bucket_ms=bucket_ms,
        device_type="cuda",
        model_has_moe=False,
    )
    assert s1["schema"] == "hhsa_stage15_v1"
    assert s1["measurement_mode"] == "cuda_event"
    assert s1["model_has_moe"] is False
    for key in STAGE15_KEYS:
        assert key in s1["items"]
    for moe_key in ("moe_router_ms", "expert_dispatch_combine_ms", "expert_gemm_ms"):
        assert s1["items"][moe_key]["ms"] is None
        assert s1["items"][moe_key]["applicability"] == "not_applicable"
    assert s1["items"]["main_attention_ms"]["ms"] == pytest.approx(1.2)
    assert s1["items"]["cpu_gpu_sync_ms"]["ms"] == pytest.approx(1.4)
    assert s1["items"]["h2d_d2h_transfer_ms"]["ms"] == pytest.approx(0.1)

    agg = aggregate_stage15_samples([s1, s1])
    assert agg["sample_count"] == 2
    assert agg["items"]["moe_router_ms"]["median_ms"] is None
    assert agg["items"]["main_attention_ms"]["median_ms"] == pytest.approx(1.2)


def test_stage15_moe_and_nested_text_config() -> None:
    from types import SimpleNamespace
    from hhsa.eval.profile_stages import _model_max_positions, compose_stage15_metrics

    class _NestedCfg:
        def get_text_config(self, decoder: bool = True):
            return SimpleNamespace(vocab_size=248320, max_position_embeddings=262144)

    fake_model = SimpleNamespace(config=_NestedCfg())
    assert _model_max_positions(fake_model) == 262144

    s_moe = compose_stage15_metrics(
        stages_10={"wall_total_ms": 10.0, "gpu_event_total_ms": None, "measured_ffn_module_ms": 5.0},
        bucket_ms={
            "stage15_moe_router": 0.5,
            "stage15_moe_dispatch_combine": 0.7,
            "stage15_moe_expert_gemm": 2.3,
        },
        device_type="cpu",
        model_has_moe=True,
    )
    assert s_moe["model_has_moe"] is True
    assert s_moe["items"]["moe_router_ms"]["applicability"] == "measured"
    assert s_moe["items"]["ffn_ms"]["ms"] == pytest.approx(1.5)
    assert s_moe["items"]["cpu_gpu_sync_ms"]["applicability"] == "cpu_only_na"
