"""Pre-GPU Mandatory Gate Regression Suite (P0-1 through P0-4, CPU, zero GPU/Compute).

Proves all 4 code-level preconditions before any GPU/VM launch is permitted:
1. P0-1: Real Frozen-Backbone CPU tiny Qwen3ForCausalLM end-to-end collection on train.jsonl
         -> collect_curves_from_frozen_model -> p1_auto_budget_calibrate --formal
         -> calibration_provenance -> p8b_formal_gate.resolve_and_validate_effective_budget_policy
         (zero weight mutation, zero NotImplementedError).
2. P0-2: 9-check `p0_gpu_gate.py` (never marks unexecuted checks as passed; refuses `--mode gpu` on CPU).
3. P0-3: Failure-injection tests proving `validate_stage_semantic_gate()` wired into `StagedRunner`
         blocks P1 when P0 fails, blocks P3b when P3a fails/is incomplete, AND rejects a forged
         completed artifact with matching SHA on `resume=True` BEFORE `setup()`.
4. P0-4: Measurement-only `temporal_telemetry_harness` wired to `p8b_formal_gate --temporal-telemetry`
         producing all 7 metrics without mutating selections or contaminating formal speed.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.calibration_provenance import validate_formal_train_calibration_policy
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval import p1_auto_budget_calibrate as p1_cal
from hhsa.eval import p1_collect_train_corpus_v2_curves as p1_col
from hhsa.eval import p8b_formal_gate as fg
from hhsa.eval.p0_gpu_gate import run_p0_gate
from hhsa.eval.p8b_gpu_pipeline import (
    PipelinePaths,
    build_p0_p3_stages,
    run_pipeline_with_semantic_gates,
    validate_stage_semantic_gate,
)
from hhsa.eval.staged_runner import StageError, StagedRunner, sha256_file
from hhsa.eval.temporal_telemetry_harness import run_temporal_telemetry_for_book


class _ByteTokenizer:
    """Minimal deterministic byte tokenizer for CPU tiny-model end-to-end tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 256 for b in text.encode("utf-8", errors="ignore")]


def _make_tiny_qwen3_and_indexer(tmp_path: Path):
    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    idx_cfg = IndexerConfig(num_q_heads=2, num_k_heads=1, head_dim=16, block_size=4)
    bank = IndexerBank(hidden_size=64, num_layers=4, config=idx_cfg, sparse_layers=[0, 1, 2, 3]).eval()
    ckpt_path = tmp_path / "tiny_indexer.pt"
    bank.save_checkpoint(ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)
    return model, bank, ckpt_path, ckpt_sha, Qwen3Adapter()


def test_p0_1_tiny_frozen_model_end_to_end_train_v2_collection_and_formal_gate_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, bank, ckpt_path, ckpt_sha, adapter = _make_tiny_qwen3_and_indexer(tmp_path)
    weights_before = {n: p.detach().clone() for n, p in model.named_parameters()}

    corpus_dir = tmp_path / "train_corpus_v2"
    corpus_dir.mkdir()
    with (corpus_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(4):
            txt = f"Sample document {i}: " + ("The quick brown fox jumps over the lazy dog. " * 12)
            fh.write(json.dumps({"doc_id": f"train_v2_doc_{i:03d}", "text": txt}) + "\n")

    # Monkeypatch SHA verifier only for the tiny temp corpus file; real canonical SHA stays intact elsewhere
    monkeypatch.setattr(p1_col, "validate_train_corpus_v2", lambda p, **kw: Path(p))
    monkeypatch.setattr(p1_cal, "validate_train_corpus_v2", lambda p, **kw: Path(p))

    curves_json = tmp_path / "curves_tiny.json"
    f2l = {1: 0, 3: 2}
    bundle = p1_col.collect_curves_from_frozen_model(
        model=model,
        tokenizer=_ByteTokenizer(),
        adapter=adapter,
        bank=bank,
        cache_argument="past_key_values",
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        model_revision="tiny_rev_001",
        corpus_dir=corpus_dir,
        out_json=curves_json,
        full_attention_layers=[0, 1, 2, 3],
        follower_to_leader=f2l,
        k_grid=[16, 32, 48],
        c_grid=[32, 48],
        seq_len=64,
        eval_tokens=6,
        n_samples=2,
        num_q_heads=4,
        head_dim=16,
        device=torch.device("cpu"),
        kv_mode="bf16",
        use_int8_indexer=False,
        verify_corpus_sha256=True,
    )
    assert curves_json.is_file()
    # Frozen Backbone verified bit-for-bit!
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), weights_before[n]), f"Backbone parameter {n} mutated!"

    # Provenance & per-sample records populated from real forward passes
    prov = bundle["measurement_provenance"]
    assert prov["checkpoint_sha256"] == ckpt_sha
    assert prov["conditions"]["frozen_backbone"] is True
    assert prov["conditions"]["model_revision"] == "tiny_rev_001"
    assert len(prov["sample_ids"]) == 2
    assert len(prov["measurement_records"]) == 4 * 3 * 2  # 4 layers * 3 K * 2 samples

    # Calibrate formal policy & verify full round-trip through calibration_provenance & p8b_formal_gate!
    pol_path = tmp_path / "formal_policy_tiny.json"
    pol = p1_cal.calibrate_from_curves_json(
        curves_json,
        total_token_budget=128,
        corpus_dir=corpus_dir,
        verify_corpus_sha256=True,
        formal=True,
        output_path=pol_path,
    )
    assert validate_formal_train_calibration_policy(pol) == pol
    eff_k, eff_c, meta = fg.resolve_and_validate_effective_budget_policy(
        budget_policy_json=pol_path,
        cli_k_overrides={},
        cli_c_overrides={},
        full_attention_layers=[0, 1, 2, 3],
        follower_to_leader=f2l,
        block_size=4,
        checkpoint_sha256=ckpt_sha,
        model_revision="tiny_rev_001",
    )
    assert meta is not None and meta["policy_classification"] == "formal_auto_calibrated"
    assert set(eff_k) == {0, 1, 2, 3} and set(eff_c) == {0, 2}


def test_p0_2_nine_check_gpu_gate_never_marks_unexecuted_as_passed(tmp_path: Path) -> None:
    rep_path = tmp_path / "p0_cpu_report.json"
    rep = run_p0_gate(rep_path, mode="cpu-self-check")
    assert rep["schema"] == "hhsa_p0_gate_report_v2"
    assert rep["gpu_verified"] is False
    assert rep["counts"]["total"] == 9
    assert rep["counts"]["failed"] == 0
    assert rep["counts"]["not_executed_requires_cuda"] == 2
    assert rep["checks"]["cuda_graph_capture_and_replay_parity"]["status"] == "not_executed_requires_cuda"
    assert rep["checks"]["multi_replay_state_consistency"]["status"] == "not_executed_requires_cuda"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="requires CUDA"):
            run_p0_gate(tmp_path / "p0_gpu_report.json", mode="gpu")


def test_p0_3_semantic_gate_blocks_downstream_on_initial_run_and_forged_resume(tmp_path: Path) -> None:
    paths = PipelinePaths(
        run_dir=tmp_path / "run_p0_fail",
        model_root=tmp_path / "models",
        arm8a_checkpoint=tmp_path / "arm8a.pt",
        arm8c_checkpoint=tmp_path / "arm8c.pt",
        train_corpus_dir=tmp_path / "train_corpus_v2",
        dev_corpus_dir=tmp_path / "pg19_long_v1",
    )
    # 1) P0 fails semantically (artifact EXISTS on disk, yet gpu_verified=False) -> P1 MUST NOT RUN!
    stages_10 = [replace(s, estimated_cost_usd=0.0) for s in build_p0_p3_stages(paths, tier="tier_10_usd")]
    ran_stages: list[str] = []

    def exec_p0_semantic_fail(stage, stage_dir):
        ran_stages.append(stage.stage_id)
        for art in stage.artifacts:
            (stage_dir / art).write_text(json.dumps({"passed": True, "gpu_verified": False}), encoding="utf-8")
        return []

    with pytest.raises(StageError, match="semantic gate validation failed"):
        run_pipeline_with_semantic_gates(
            stages_10, paths.run_dir, run_id="test_p0_fail", dry_run=False, executor=exec_p0_semantic_fail
        )
    assert ran_stages == ["P0_gpu_kernel_and_graph_gate"]  # P1a NEVER ran!

    # 2) P3a fails semantically (`formal_gate_passed=False`) -> P3b MUST NOT RUN!
    paths_40 = PipelinePaths(**{**paths.__dict__, "run_dir": tmp_path / "run_p3a_fail"})
    stages_40 = [replace(s, estimated_cost_usd=0.0) for s in build_p0_p3_stages(paths_40, tier="tier_40_usd")]
    # Keep P0 -> P1a -> P1b -> P3a -> P3b dependency chain cleanly
    chain = [s for s in stages_40 if s.stage_id in {
        "P0_gpu_kernel_and_graph_gate", "P1a_collect_arm8a_train_v2", "P1b_calibrate_arm8a_formal",
        "P3a_formal_k8v4_int8_arm8a", "P3b_formal_k4v4_int8_arm8a"
    }]
    ran_chain: list[str] = []

    def exec_p3a_fail(stage, stage_dir):
        ran_chain.append(stage.stage_id)
        for art in stage.artifacts:
            if art == "p0_gate_report.json":
                payload = {"passed": True, "gpu_verified": True}
            elif art == "p8b_formal_gate_summary.json" and stage.stage_id == "P3a_formal_k8v4_int8_arm8a":
                payload = {"status": "ok", "formal_gate_passed": False, "gate_outcome": "failed"}
            else:
                payload = {"ok": True}
            out_p = stage_dir / art
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload), encoding="utf-8")
        return []

    with pytest.raises(StageError, match="did not pass formal gate"):
        run_pipeline_with_semantic_gates(
            chain, paths_40.run_dir, run_id="test_p3a_fail", dry_run=False, executor=exec_p3a_fail
        )
    assert "P3a_formal_k8v4_int8_arm8a" in ran_chain
    assert "P3b_formal_k4v4_int8_arm8a" not in ran_chain  # P3b BLOCKED!

    # 3) FORGED RESUME: artifact file exists + SHA matches + runner_state says "completed",
    #    YET artifact JSON says formal_gate_passed=False -> resume MUST FAIL BEFORE setup()!
    forged_dir = tmp_path / "run_forged_resume"
    forged_chain = [replace(s, estimated_cost_usd=0.0) for s in chain[:4]]
    # First run WITHOUT stage_validator to create valid SHA-hashed "completed" checkpoint containing a failed P3a JSON
    StagedRunner(forged_chain, forged_dir, run_id="forged").run(dry_run=False, executor=exec_p3a_fail)
    # Now resume WITH semantic gate validator -> MUST fail BEFORE setup() is ever called!
    setup_called = 0

    def fail_if_setup():
        nonlocal setup_called
        setup_called += 1
        return "vm"

    with pytest.raises(StageError, match="semantic"):
        run_pipeline_with_semantic_gates(
            forged_chain,
            forged_dir,
            run_id="forged",
            dry_run=False,
            resume=True,
            executor=exec_p3a_fail,
            setup=fail_if_setup,
        )
    assert setup_called == 0


def test_p0_4_temporal_telemetry_measurement_only_and_zero_selection_mutation(tmp_path: Path) -> None:
    model, bank, ckpt_path, _sha, adapter = _make_tiny_qwen3_and_indexer(tmp_path)
    arm = fg.ArmSpec(arm_id="hhsa_tiny", kind="hhsa", k_tokens=24, c_tokens=40, follower_to_leader=((1, 0), (3, 2)))
    backend = fg.build_runtime_arm_backend(
        arm,
        bank=bank,
        full_attn_layers=[0, 1, 2, 3],
        max_cache_len=128,
        num_q_heads=4,
        head_dim=16,
        device=torch.device("cpu"),
    )
    prompt_ids = [int((i * 13 + 7) % 256) for i in range(64)]

    # Verify CLI flags parse cleanly
    parsed = fg.build_arg_parser().parse_args([
        "--out-dir", str(tmp_path / "out"),
        "--checkpoint", str(ckpt_path),
        "--temporal-telemetry",
        "--temporal-telemetry-steps", "16",
        "--temporal-telemetry-books", "1",
    ])
    assert parsed.temporal_telemetry is True
    assert parsed.temporal_telemetry_steps == 16
    assert parsed.temporal_telemetry_books == 1

    adapter.install(model)
    try:
        adapter.set_attention_backend(backend)
        rep = run_temporal_telemetry_for_book(
            model=model,
            backend=backend,
            cache_argument="past_key_values",
            prompt_ids=prompt_ids,
            decode_steps=10,
            max_cache_len=96,
            device=torch.device("cpu"),
            kv_mode="bf16",
            block_size=4,
            doc_id="tiny_doc_0",
        )
    finally:
        adapter.uninstall(model)

    assert rep["measurement_only"] is True
    assert rep["selection_mutated"] is False
    assert rep["isolated_from_formal_speed"] is True
    ov = rep["overall"]
    assert ov["n_layers"] == 2  # Leaders 0 and 2!
    assert ov["mean_step_query_drift"] is not None
    assert 0.0 <= ov["mean_topk_overlap"] <= 1.0
    assert 0.0 <= ov["mean_jaccard_similarity"] <= 1.0
    assert abs(ov["selection_change_rate"] - (1.0 - ov["mean_topk_overlap"])) < 1e-3
    assert ov["mean_retained_attention_mass"] is not None and 0.0 < ov["mean_retained_attention_mass"] <= 1.0
    assert len(rep["layer_wise_temporal_stability_ranking"]) == 2
    for lid in ("0", "2"):
        lr = rep["by_leader_layer"][lid]
        assert set(lr["estimated_refresh_frequency"].keys()) == {"delta_0.05", "delta_0.08", "delta_0.12"}
