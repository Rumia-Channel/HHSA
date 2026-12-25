"""Request AF — Comprehensive Pre-GPU CPU Regression & Adversarial Test Suite.

Covers:
  - P0-2.1: Fail-closed single-natural-document evaluation provenance guard + adversarial tests.
  - P0-2.2: Gemma 4 `<turn|>` (ID 106) + generation_config stop-token collection + conflicting_identifier metric.
  - Track A: Exact `mean_h(q_h . mean_i(k_i)) == block_mean(R1)` proof + ALL 10/10 adversarial counterexamples.
  - Track B: Physical aligned storage tier accounting (infeasible tier flagging).
  - Track C/F: Genuine leader-only Indexer cache allocation (physical memory shrinks 50% / 75% / 87.5%!) AND
               zero-parameter training-free `stat_block_key_mean` (plus calibration PCA projection) parity,
               snapshot/restore, and deterministic replay.
  - Track G: Analytical Statistical-vs-Learned HBM crossover matrix.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.memory_accounting import collect_authoritative_session_memory_mib
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.data.eval_provenance_guard import select_clean_single_natural_eval_docs
from hhsa.eval.strict_retrieval_eval import collect_model_stop_token_ids, score_strict_retrieval_response
from hhsa.theory.request_af_theory_and_selectors import (
    build_request_ae_completion_ledger,
    build_track_g_crossover_matrix,
    physical_block_storage_accounting,
    verify_track_a_theory_and_10_counterexamples,
)


def test_p0_2_1_eval_provenance_guard_adversarial(tmp_path: Path) -> None:
    # 1. Forbidden train_fit path rejected immediately!
    bad_train = tmp_path / "train_fit_v4.jsonl"
    bad_train.write_text('{"doc_id":"d1","group_id":"g1","language":"en","split":"dev","text":"hello world "}\n')
    with pytest.raises(PermissionError, match="FAIL-CLOSED"):
        select_clean_single_natural_eval_docs(
            dev_paths=[bad_train], forbidden_families=set(),
            tokenize_fn=lambda s: [1] * len(s.split()),
            per_language_counts={"en": 1}, context_len=4, target_len=2,
        )

    # 2. Accidental split="train" inside a dev filename rejected immediately!
    poisoned_dev = tmp_path / "dev_long.jsonl"
    poisoned_dev.write_text('{"doc_id":"d1","group_id":"g1","language":"en","split":"train","text":"a b c d e f g h"}\n')
    with pytest.raises(ValueError, match="non-dev split"):
        select_clean_single_natural_eval_docs(
            dev_paths=[poisoned_dev], forbidden_families=set(),
            tokenize_fn=lambda s: [1] * len(s.split()),
            per_language_counts={"en": 1}, context_len=4, target_len=2,
        )

    # 3. Short docs + duplicate families + train-family overlap -> refuses fallback/concatenation!
    clean_dev = tmp_path / "dev_clean.jsonl"
    rows = [
        {"doc_id": "short1", "group_id": "gf_short", "language": "en", "split": "dev", "text": "one two three"},
        {"doc_id": "overlap", "group_id": "gf_train", "language": "en", "split": "dev", "text": "w " * 40},
        {"doc_id": "good1", "group_id": "gf_ok1", "language": "en", "split": "dev", "text": "token " * 30},
        {"doc_id": "dup_fam", "group_id": "gf_ok1", "language": "en", "split": "dev", "text": "other " * 30},
    ]
    clean_dev.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    # Asking for 2 EN docs must FAIL-CLOSED (only 1 clean unique family >= 12 tokens exists!)
    with pytest.raises(RuntimeError, match="refusing train_fit fallback"):
        select_clean_single_natural_eval_docs(
            dev_paths=[clean_dev], forbidden_families={"gf_train"},
            tokenize_fn=lambda s: [1] * len(s.split()),
            per_language_counts={"en": 2}, context_len=10, target_len=2,
        )
    # Asking for 1 EN doc succeeds cleanly with full provenance!
    picked = select_clean_single_natural_eval_docs(
        dev_paths=[clean_dev], forbidden_families={"gf_train"},
        tokenize_fn=lambda s: [1] * len(s.split()),
        per_language_counts={"en": 1}, context_len=10, target_len=2,
    )
    assert len(picked) == 1
    assert picked[0]["doc_id"] == "good1"
    assert picked[0]["is_single_natural_doc"] is True
    assert picked[0]["context_span"] == [0, 10] and picked[0]["target_span"] == [10, 12]


def test_p0_2_2_gemma4_turn_stop_token_and_conflicting_id_metric() -> None:
    class _MockGemma4Tok:
        eos_token_id = 1
        unk_token_id = 3
        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<turn|>": 106, "<|turn>": 105, "<eos>": 1}.get(s, 3)

    mock_model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[1, 106]))
    stops = collect_model_stop_token_ids(_MockGemma4Tok(), model=mock_model)
    assert 1 in stops and 106 in stops and 3 not in stops

    sc_conflict = score_strict_retrieval_response(
        expected="VAL_40400", generated_text="VAL_40400 or VAL_70001",
        category="near_identical_distractor", distractor_values=["VAL_70001"],
    )
    assert sc_conflict["conflicting_identifier"] is True
    assert sc_conflict["canonical_final_answer_em"] is False


def test_track_a_exact_identity_and_all_10_counterexamples() -> None:
    res = verify_track_a_theory_and_10_counterexamples()
    assert res["exact_r1_block_mean_identity"]["identity_exact"] is True
    assert res["exact_r1_block_mean_identity"]["abs_diff"] < 1e-13
    assert res["counterexamples_proven"] == 10
    assert res["counterexamples_total"] == 10


def test_track_b_physical_storage_tiers_and_track_g_crossover() -> None:
    t128 = physical_block_storage_accounting(h_kv=1, d=512, tier_bytes=128)
    assert t128["stat_mean_int8"]["fits_tier"] is False
    assert t128["proj_d64_int8"]["fits_tier"] is True
    t512 = physical_block_storage_accounting(h_kv=1, d=512, tier_bytes=512)
    assert t512["stat_mean_int4_packed"]["fits_tier"] is True
    assert t512["stat_mean_int8"]["fits_tier"] is False  # 512 + 4 + 4 = 520 -> 528B aligned > 512!

    tg = build_track_g_crossover_matrix(seq_len=65536, r=4, d_idx_learned=128)
    assert len(tg["architectures"]) == 7
    g4_row = tg["architectures"][0]
    mha_row = tg["architectures"][-1]
    assert g4_row["crossover_seq_len_B1_tokens"] > mha_row["crossover_seq_len_B1_tokens"]
    assert build_request_ae_completion_ledger()["total_items"] >= 14


def test_track_c_leader_only_allocation_and_track_f_stat_block_key_mean_runtime() -> None:
    """Verify genuine leader-only physical memory release, zero-param C3b & PCA-32 runtime, rollback parity, AND continuous E2E!"""
    torch.manual_seed(17)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    prompt_ids = torch.randint(1, 200, (1, 32), dtype=torch.long)

    def _run_case(f2l: dict[int, int], pca_proj: dict[int, torch.Tensor] | None = None) -> tuple[float, int, list[int]]:
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=prof, indexer=None,
            prompt_ids=prompt_ids, k_budget=16, kv_mode="bf16",
            prefill_design="streaming_bounded_staging", prefill_chunk_size=16,
            rerank_mode="R1_compressed_kv_qk", cand_multiplier=2,
            graph_mode="eager", max_new_tokens=16, use_triton=False,
            follower_to_leader=f2l,
            cross_layer_sharing_mode=("shared_candidates_local_r1" if f2l else "none"),
            requested_scorer="stat_block_key_mean",
            stat_key_proj_by_layer=pca_proj,
        ) as sess:
            g1 = sess.generate_greedy(max_new_tokens=6, eos_token_ids=[0])
            g2 = sess.generate_greedy(max_new_tokens=6, eos_token_ids=[0])
            assert g1["generated_token_ids"] == g2["generated_token_ids"], "Rollback+replay must be bit-exact!"
            assert "stop_reason" in g1 and "generated_token_ids_raw" in g1
            # Test P0-2.4 continuous single-request E2E measurement!
            e2e = sess.measure_continuous_single_request_e2e(decode_steps=6, is_warm=True)
            assert e2e["measurement_type"] == "continuous_single_request_e2e"
            assert e2e["total_e2e_wall_ms"] >= e2e["ttft_wall_ms"] > 0.0
            mem = collect_authoritative_session_memory_mib(
                static_cache=sess.sc, backend=sess.bk, indexer=None, device=torch.device("cpu"),
            )
            ic = next(iter(sess.bk._inc_indexer_caches.values()))
            ic_bytes = sum(
                t.numel() * t.element_size()
                for sl in ic._slots.values()
                for t in (sl.block_keys, sl.block_scales, sl.partial_sum)
                if t is not None
            )
            return int(ic_bytes), len(ic._slots), g1["generated_token_ids"]

    mem_4l, slots_4l, _ = _run_case({})
    mem_2l, slots_2l, _ = _run_case({1: 0, 3: 2})
    mem_1l, slots_1l, _ = _run_case({1: 0, 2: 0, 3: 0})
    assert slots_4l == 4 and slots_2l == 2 and slots_1l == 1
    assert mem_2l == mem_4l // 2
    assert mem_1l == mem_4l // 4

    # Also test Calibration-Only Key-Space PCA-16 on 1 leader (physically shrinks cache bytes by >50%!)
    torch.manual_seed(9)
    pca_m = {0: torch.randn(64, 16)}  # H_kv*D = 2*32 = 64 -> 16
    mem_1l_pca, slots_1l_pca, _ = _run_case({1: 0, 2: 0, 3: 0}, pca_proj=pca_m)
    assert slots_1l_pca == 1
    assert mem_1l_pca < mem_1l * 0.5
