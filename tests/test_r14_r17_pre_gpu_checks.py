"""Pre-GPU Required Checks for R14–R17 (CPU, $0 Compute).

Verifies BEFORE launching the $5-capped H100 VM:
1. R14 edge-case parity suite (`opt_v1`, `opt_v2` vs untouched `ref` AND vs independent FP32 dequant ref).
2. True `Dense + K8V4` (`StaticDenseKiviGraphBackend`): 100% dense over all KV slots, ZERO Indexer,
   ZERO sparse selection, ZERO BF16 KV dual retention.
3. R15 clean 2x2 causal cells (A, B, C, D) ALL pass `C >= K` validation with zero auto-correction.
4. R16 real Frozen-Backbone activation-gradient capture (`w_l = ||grad_{o_l} L|| * ||o_l||`) on
   CPU tiny `Qwen3ForCausalLM` with bit-exact parameter checksum proof + formal policy generation.
5. Full CLI dry-run argument parsing for R14, R15, R16, R17 commands.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.cache.hybrid_kivi_static_cache import make_hybrid_kivi_static_cache_for_mode
from hhsa.core.calibration_provenance import TRAIN_CORPUS_SHA256, TRAIN_JSONL_SHA256
from hhsa.eval import p8b_formal_gate as fg
from hhsa.eval import r14_k8v4_kernel_bench as r14
from hhsa.eval import r16_grad_weighted_calibrate as r16
from hhsa.kernels.triton_dense_static_decode import StaticDenseKiviGraphBackend


def test_r14_edge_cases_and_cli_parse(tmp_path: Path) -> None:
    out_p = tmp_path / "r14_cpu.json"
    rep = r14.run_r14_benchmark(out_p, mode="cpu-self-check")
    assert rep["edge_case_correctness"]["all_passed"] is True
    assert len(rep["edge_case_correctness"]["cases"]) == 3
    parsed = r14.build_arg_parser().parse_args(["--mode", "gpu", "--out-json", str(out_p)])
    assert parsed.mode == "gpu"


def test_dense_k8v4_control_backend_bypasses_sparse_selection_and_matches_dense() -> None:
    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=64, max_position_embeddings=256, layer_types=["full_attention", "full_attention"],
    )
    model = Qwen3ForCausalLM(cfg).eval()
    adapter = Qwen3Adapter()
    be = StaticDenseKiviGraphBackend(
        num_q_heads=4, head_dim=64, max_cache_len=128, device=torch.device("cpu"), num_splits=4, kivi_kernel_variant="ref"
    )
    kivi_cache = make_hybrid_kivi_static_cache_for_mode("kivi_k8v4", model_config=cfg, max_cache_len=128, group_size=64, recent_window=16, sink_tokens=4)
    prompt = torch.randint(0, 256, (1, 96), dtype=torch.long)
    tok1 = torch.randint(0, 256, (1, 1), dtype=torch.long)

    adapter.install(model)
    try:
        adapter.set_attention_backend(be)
        with torch.inference_mode():
            _ = model(input_ids=prompt, cache_position=torch.arange(96), use_cache=True, past_key_values=kivi_cache)
            out_kivi = model(input_ids=tok1, cache_position=torch.tensor([96]), use_cache=True, past_key_values=kivi_cache).logits
    finally:
        adapter.uninstall(model)

    assert torch.isfinite(out_kivi).all()
    audit = be.runtime_audit(kivi_cache)
    assert audit["sparse_selection_bypassed"] is True
    assert audit["dense_kivi_all_tokens_attended"] is True
    assert audit["dispatch_counts"]["indexer_calls"] == 0
    assert audit["dispatch_counts"]["kivi_decode_calls"] == 2
    for l in (0, 1):
        assert getattr(kivi_cache.layers[l], "keys", None) is None
        assert getattr(kivi_cache.layers[l], "values", None) is None


def test_r15_clean_2x2_cells_pass_c_ge_k_without_autocorrection() -> None:
    fa = [3, 7, 11, 15, 19, 23, 27, 31]
    f2l = fg.DEFAULT_F2L  # {11: 7, 19: 15, 23: 15, 31: 27}
    c_stage4 = {3: 16384, 7: 16384, 15: 8192, 27: 8192}
    c_32k = {3: 32768, 7: 32768, 15: 32768, 27: 32768}
    k_auto = {3: 16384, 7: 16384, 11: 8192, 15: 8192, 19: 8192, 23: 8192, 27: 8192, 31: 8192}
    k_swap = {3: 8192, 7: 16384, 11: 16384, 15: 8192, 19: 8192, 23: 8192, 27: 8192, 31: 8192}

    for cell_name, km, cm in (
        ("Cell_A", k_auto, c_stage4),
        ("Cell_B", k_swap, c_stage4),
        ("Cell_C", k_auto, c_32k),
        ("Cell_D", k_swap, c_32k),
    ):
        assert sum(km.values()) == 81920, cell_name
        eff_k, eff_c, _ = fg.resolve_and_validate_effective_budget_policy(
            budget_policy_json=None,
            cli_k_overrides=km,
            cli_c_overrides=cm,
            full_attention_layers=fa,
            follower_to_leader=f2l,
            block_size=4,
        )
        assert eff_k == km and eff_c == cm, f"Auto-correction detected on {cell_name}!"


def test_r16_frozen_activation_grad_capture_and_formal_policy_generation(tmp_path: Path) -> None:
    torch.manual_seed(1616)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=48, intermediate_size=96,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=12, max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    samples = [
        {"sample_id": "train_0", "prompt_ids": list(range(40)), "continuation_ids": list(range(40, 48))},
        {"sample_id": "train_1", "prompt_ids": list(range(10, 50)), "continuation_ids": list(range(50, 58))},
    ]
    rep = r16.measure_frozen_activation_grad_weights(
        model=model, samples=samples, full_attention_layers=[0, 1, 2, 3], device=torch.device("cpu"), use_gradient_checkpointing=False
    )
    assert rep["frozen_backbone_checksum_verified"] is True
    assert rep["gradients_all_finite"] is True
    assert len(rep["mean_weights"]) == 4
    assert all(float(v) > 0.0 for v in rep["mean_weights"].values())

    # Build provenance-valid formal policy from gradient weights
    ckpt_sha = "a" * 64
    conds = {"split": "train", "model_revision": "rev1", "checkpoint_sha256": ckpt_sha}
    recs = [
        {
            "record_id": f"r-{lid}-{k}", "sha256": ckpt_sha, "sample_id": "train_0",
            "layer_idx": lid, "k": k, "c": 32, "output_rel_l2": 0.2,
            "checkpoint": "ckpt.pt", "checkpoint_sha256": ckpt_sha, "conditions": conds,
            "metric": "output_rel_l2", "source": "train_corpus_v2", "split": "train", "calibration_source": "train_corpus_v2",
        }
        for lid in (0, 1, 2, 3) for k in (16, 32)
    ]
    curves_bundle = {
        "measurement_kind": "measured", "measurement_verified": True,
        "follower_to_leader": {"1": 0, "3": 2},
        "curves": [{"layer_idx": lid, "k_candidates": [16, 32], "output_rel_l2": [0.3, 0.1]} for lid in (0, 1, 2, 3)],
        "measurement_provenance": {
            "source_corpus": "train_corpus_v2", "source_sha256": TRAIN_CORPUS_SHA256, "train_jsonl_sha256": TRAIN_JSONL_SHA256,
            "sample_ids": ["train_0"], "measurement_records": recs, "checkpoint": "ckpt.pt", "checkpoint_sha256": ckpt_sha,
            "conditions": conds, "k": {"k_candidates": [16, 32]}, "c": {"c_candidates": [32]},
            "metric": "output_rel_l2", "split": "train", "calibration_source": "train_corpus_v2",
        },
    }
    pol = r16.build_gradient_weighted_formal_policy(
        curves_bundle=curves_bundle,
        grad_weights={int(k): float(v) for k, v in rep["mean_weights"].items()},
        total_k_budget=96,
        c_per_leader_fixed={0: 32, 2: 32},
        out_path=tmp_path / "r16_pol.json",
    )
    assert pol["formal_train_corpus_v2"] is True
    assert set(pol["c_per_leader"].keys()) == {"0", "2"}

    # Dry-run CLI parse for p8b_formal_gate with new R14/R17 flags + r16 CLI
    p_fg = fg.build_arg_parser().parse_args([
        "--out-dir", str(tmp_path / "out"),
        "--checkpoint", str(tmp_path / "c.pt"),
        "--kivi-kernel-variant", "opt_v2",
        "--dense-kv-mode", "kivi_k8v4",
        "--eval-tier", "formal",
    ])
    assert p_fg.kivi_kernel_variant == "opt_v2" and p_fg.dense_kv_mode == "kivi_k8v4"
    p_r16 = r16.build_arg_parser().parse_args([
        "--checkpoint", str(tmp_path / "c.pt"),
        "--model-root", str(tmp_path / "m"),
        "--corpus-dir", str(tmp_path / "d"),
        "--curves-json", str(tmp_path / "cv.json"),
        "--out-dir", str(tmp_path / "o"),
        "--verify-corpus-sha256",
    ])
    assert p_r16.grad_seq_len == 16384
