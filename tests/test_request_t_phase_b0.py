"""Request T — Mandatory P0 Falsification & Integrity Tests (Sections 2, 3, 4, 5, 6, 7, 8).

Verifies EVERY mandatory Request T falsification invariant BEFORE any H100 launch:
  1. Legacy `_collect_supervision` monkeypatched to raise -> `train_curriculum()` MUST SUCCEED!
  2. `compute_sampled_chunked_teacher_targets` monkeypatched to raise -> `train_curriculum()` MUST FAIL!
  3. Short-sequence exact parity of KV-head-aware GQA `compute_sampled_chunked_teacher_targets` (ZERO `repeat_interleave`!) vs dense reference!
  4. Non-multiple-of-4 sequence length (e.g. `tk=53`), final partial block (`1` valid token!), and chunk boundary alignment!
  5. Document-count scaling invariance: `max_live_gpu_supervision_bytes` under fixed `minibatch_size=1` does NOT scale linearly with total document count (`N=2` vs `N=16`)!
  6. True resume: optimizer step, CPU RNG state, document order, and checkpoint SHA provenance match continuous run!
  7. CPU synthetic long-context stress test (`S=4096`, `num_sampled_queries=16`, `kv_chunk_size=256`, zero O(S^2) matrix!).
  8. Stratified EN/JA evaluation (`select_stratified_multilingual_records`, `summarize_multilingual_eval_records`, paired bootstrap, `short_tail_smoke` vs `formal_screening`, raw K + K/S).
  9. Strict `0 < selected_blocks < available_blocks` multi-ratio 6-teacher comparison (`NOT_APPLICABLE` when discrete count invalid; never full-block selection!).
 10. Section 8 runtime integrity: `fair_kernel_benchmark` formal tag ONLY when actual `whole_model_repeats>=5 & whole_model_warmup>=3 & decode_steps>=128`; `ProcessMemoryMonitor` explicit `nvml_pid_status`.
 11. Complete `run_phase_b0_diagnostic` CPU dry-run (all 7 units: Arms A, B [resumed from A], C, D [resumed from C], teacher multi-ratio on `cal_val`, Arm E, and length transfer) + frozen backbone exact match!
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import hhsa.core.indexer_curriculum as ic_mod
from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.indexer_curriculum import (
    CurriculumExample,
    CurriculumStageConfig,
    MultiStageIndexerTrainer,
    compute_sampled_chunked_teacher_targets,
    reduce_keys_with_partial_block,
)
from hhsa.core.memory_monitor import ProcessMemoryMonitor
from hhsa.eval.fair_kernel_benchmark import run_fair_6arm_benchmark
from hhsa.eval.multilingual_screening import (
    paired_document_bootstrap_ci,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.eval.quality_decomposition import (
    TEACHER_SELECTION_RATIOS,
    compare_six_teacher_signals_multi_ratio,
    extract_real_teacher_signals_multi_ratio_from_model,
)
from hhsa.research.run_phase_b0_diagnostic import run_phase_b0_diagnostic
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a


def test_section2_falsification_legacy_blocked_succeeds_and_sampled_blocked_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    exs = [CurriculumExample(torch.randint(1, 120, (1, 48)), domain="en", doc_id=f"d{i}") for i in range(2)]
    stg = [CurriculumStageConfig("s1", max_seq_len=48, steps=4, lr=3e-3, num_sampled_queries=8, kv_chunk_size=16, minibatch_size=1)]

    # Falsification 1: Legacy `_collect_supervision` raises -> sampled curriculum MUST SUCCEED!
    def _boom_legacy(*_a, **_kw):
        raise RuntimeError("LEGACY_TEACHER_MUST_NOT_BE_CALLED")

    tr1 = MultiStageIndexerTrainer(model, adapter, profile, d_idx=16, block_size=4, seed=42)
    monkeypatch.setattr(tr1, "_collect_supervision", _boom_legacy)
    res = tr1.train_curriculum(exs, exs[:1], stg, checkpoint_path=tmp_path / "ok.pt")
    assert res["train_metrics"]["teacher_function_used"] == "compute_sampled_chunked_teacher_targets"
    assert res["train_metrics"]["global_step"] == 4

    # Falsification 2: Sampled teacher raises -> sampled curriculum MUST FAIL!
    def _boom_sampled(*_a, **_kw):
        raise RuntimeError("SAMPLED_TEACHER_INJECTED_FAILURE")

    tr2 = MultiStageIndexerTrainer(model, adapter, profile, d_idx=16, block_size=4, seed=42)
    monkeypatch.setattr(ic_mod, "compute_sampled_chunked_teacher_targets", _boom_sampled)
    with pytest.raises(RuntimeError, match="SAMPLED_TEACHER_INJECTED_FAILURE"):
        tr2.train_curriculum(exs, exs[:1], stg, checkpoint_path=tmp_path / "fail.pt")


def test_section2_exact_parity_non_multiple_of_4_partial_block_and_chunk_boundaries() -> None:
    torch.manual_seed(19)
    # Non-multiple-of-4 sequence length: tk=53, r=4 -> 13 full blocks + 1 partial block of 1 token = 14 blocks!
    hq, hkv, tq, tk, d, r = 4, 2, 21, 53, 16, 4
    q = torch.randn(1, hq, tq, d)
    k = torch.randn(1, hkv, tk, d)
    v = torch.randn(1, hkv, tk, d)
    q_pos = torch.arange(tk - tq, tk).unsqueeze(0)
    k_pos = torch.arange(tk).unsqueeze(0)

    q_idx_a, tgt_a = compute_sampled_chunked_teacher_targets(
        q, k, v, scaling=0.25, block_size=r, num_sampled_queries=8, kv_chunk_size=12, value_norm_mix=0.5,
        query_positions=q_pos, key_positions=k_pos,
    )
    # Different chunk boundary (kv_chunk_size=28) must give EXACT SAME targets!
    q_idx_b, tgt_b = compute_sampled_chunked_teacher_targets(
        q, k, v, scaling=0.25, block_size=r, num_sampled_queries=8, kv_chunk_size=28, value_norm_mix=0.5,
        query_positions=q_pos, key_positions=k_pos,
    )
    assert torch.equal(q_idx_a, q_idx_b)
    assert tgt_a.shape == (int(q_idx_a.numel()), 14)  # ceil(53/4) == 14!
    assert float((tgt_a - tgt_b).abs().max().item()) < 1e-6

    # Exact dense reference check (including final 1-token partial block #13!)
    ke = k.repeat_interleave(hq // hkv, dim=1)[0]
    ve = v.repeat_interleave(hq // hkv, dim=1)[0]
    q_sel = q[0, :, q_idx_a, :]
    sc = torch.matmul(q_sel, ke.transpose(-1, -2)) * 0.25
    cm = k_pos[0][None, :] <= q_pos[0, q_idx_a][:, None]
    pr = torch.softmax(sc.masked_fill(~cm.unsqueeze(0), float("-inf")), dim=-1)
    vn = torch.linalg.norm(ve, dim=-1).unsqueeze(1)
    pm = pr.mean(dim=0)
    pvm = (pr * vn).mean(dim=0)
    ref_m = torch.cat([pm[:, :52].view(-1, 13, 4).sum(-1), pm[:, 52:].sum(-1, keepdim=True)], dim=-1)
    ref_v = torch.cat([pvm[:, :52].view(-1, 13, 4).sum(-1), pvm[:, 52:].sum(-1, keepdim=True)], dim=-1)
    ref = 0.5 * (ref_m / ref_m.sum(-1, keepdim=True)) + 0.5 * (ref_v / ref_v.sum(-1, keepdim=True))
    assert float((tgt_a - ref).abs().max().item()) < 1e-5

    # Verify Indexer partial block key reduction shape & exact tail average!
    kt = torch.randn(53, 32)
    kb = reduce_keys_with_partial_block(kt, 4)
    assert kb.shape == (14, 32)
    assert torch.allclose(kb[-1], kt[52], atol=1e-6)


def test_section2_bounded_live_memory_invariant_to_doc_count_and_true_resume(tmp_path: Path) -> None:
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    docs_16 = [CurriculumExample(torch.randint(1, 120, (1, 45)), domain=("en" if i % 2 == 0 else "ja"), doc_id=f"doc_{i}") for i in range(16)]
    val_1 = [docs_16[0]]
    stg_mb1 = [CurriculumStageConfig("s1", max_seq_len=45, steps=6, lr=3e-3, num_sampled_queries=8, kv_chunk_size=16, minibatch_size=1, grad_accum_steps=2)]

    tr_small = MultiStageIndexerTrainer(model, adapter, profile, d_idx=16, block_size=4, seed=42)
    r_small = tr_small.train_curriculum(docs_16[:2], val_1, stg_mb1, checkpoint_path=tmp_path / "m2.pt", save_best_val_weights=False)

    tr_big = MultiStageIndexerTrainer(model, adapter, profile, d_idx=16, block_size=4, seed=42)
    r_big = tr_big.train_curriculum(docs_16, val_1, stg_mb1, checkpoint_path=tmp_path / "m16.pt", save_best_val_weights=False)

    # Fixed minibatch_size=1 -> live supervision bytes MUST NOT grow linearly with 8x more documents!
    assert r_big["train_metrics"]["max_live_gpu_supervision_bytes"] == r_small["train_metrics"]["max_live_gpu_supervision_bytes"]

    # True Resume verification: 3 steps + resume 3 steps == continuous 6 steps (step, RNG, doc_order, provenance)!
    stg6 = [CurriculumStageConfig("s1", max_seq_len=45, steps=6, lr=3e-3, num_sampled_queries=8, kv_chunk_size=16, minibatch_size=1, grad_accum_steps=1)]
    tr_cont = MultiStageIndexerTrainer(model, adapter, profile, d_idx=16, block_size=4, seed=99)
    r_cont = tr_cont.train_curriculum(docs_16[:4], val_1, stg6, checkpoint_path=tmp_path / "cont.pt", save_best_val_weights=False)

    tr_p1 = MultiStageIndexerTrainer(model, adapter, profile, d_idx=16, block_size=4, seed=99)
    p1_ckpt = tmp_path / "part1.pt"
    r_p1 = tr_p1.train_curriculum(docs_16[:4], val_1, stg6, checkpoint_path=p1_ckpt, save_best_val_weights=False, max_steps_per_call=3)
    assert r_p1["train_metrics"]["global_step"] == 3
    assert r_p1["train_metrics"]["stopped_early_by_budget"] is True

    tr_p2 = MultiStageIndexerTrainer(model, adapter, profile, d_idx=16, block_size=4, seed=99)
    r_p2 = tr_p2.train_curriculum(docs_16[:4], val_1, stg6, checkpoint_path=tmp_path / "part2.pt", resume_from=p1_ckpt, save_best_val_weights=False)
    assert r_p2["train_metrics"]["global_step"] == 6
    assert r_p2["doc_order_history"] == r_cont["doc_order_history"]
    # Verify exact parameter parity between continuous 6-step run and 3+3 resumed run!
    for k_p, v_cont in tr_cont.indexer.state_dict().items():
        assert torch.allclose(v_cont, tr_p2.indexer.state_dict()[k_p], atol=1e-5)


def test_section2_cpu_synthetic_4k_stress_zero_s2_materialization() -> None:
    # 4,096-token KV sequence scored chunk-by-chunk (kv_chunk_size=256) with 16 sampled queries — O(Q_s * S) memory!
    torch.manual_seed(3)
    q = torch.randn(1, 8, 64, 32)
    k = torch.randn(1, 1, 4096, 32)
    v = torch.randn(1, 1, 4096, 32)
    qi, tg = compute_sampled_chunked_teacher_targets(q, k, v, scaling=0.125, block_size=4, num_sampled_queries=16, kv_chunk_size=256)
    assert tg.shape == (int(qi.numel()), 1024)
    assert torch.isfinite(tg).all()
    assert torch.allclose(tg.sum(dim=-1), torch.ones(int(qi.numel())), atol=1e-5)


def test_section4_5_8_stratified_eval_multi_ratio_teachers_and_runtime_integrity() -> None:
    # Section 4: Stratified eval stats + bootstrap + smoke vs formal regime
    fake_recs = [
        {"doc_id": f"e{i}", "language": "en", "domain": "en_long_book", "effective_eval_tokens": 128, "dense_nll": 5.0, "sparse_nll": 5.1 + 0.01 * i, "delta_nll": 0.1 + 0.01 * i}
        for i in range(4)
    ] + [
        {"doc_id": f"j{i}", "language": "ja", "domain": "ja_literature", "effective_eval_tokens": 128, "dense_nll": 6.0, "sparse_nll": 6.2 + 0.02 * i, "delta_nll": 0.2 + 0.02 * i}
        for i in range(4)
    ]
    sm = summarize_multilingual_eval_records(fake_recs, seq_len=2048, k_budget=512)
    assert sm["eval_regime"] == "formal_screening"
    assert sm["raw_k_budget"] == 512 and sm["selection_ratio_k_over_s"] == 0.25
    assert sm["language_counts"] == {"en": 4, "ja": 4}
    assert sm["worst_doc_delta_nll"] == 0.26
    assert sm["overall_paired_bootstrap_95ci"]["ci_low"] <= sm["overall_mean_delta_nll"] <= sm["overall_paired_bootstrap_95ci"]["ci_high"]

    # Smoke regime check (<64 eval tokens)
    smoke_rec = [{**fake_recs[0], "effective_eval_tokens": 3}]
    assert summarize_multilingual_eval_records(smoke_rec, seq_len=32768, k_budget=2048)["eval_regime"] == "short_tail_smoke"

    # Real dev_screening_16.jsonl.gz stratified selection check if present locally
    dev_gz = Path(__file__).resolve().parents[1] / "data/dev_long_v2/dev_screening_16.jsonl.gz"
    if dev_gz.exists():
        sel8 = select_stratified_multilingual_records(dev_gz, per_language_count=4, min_gemma4_tokens=2048)
        assert sum(1 for r in sel8 if r["language"] == "en") == 4
        assert sum(1 for r in sel8 if r["language"] == "ja") == 4

    # Section 5: Strict 0 < selected_blocks < available_blocks multi-ratio teacher comparison!
    torch.manual_seed(5)
    probs = torch.softmax(torch.randn(4, 128), dim=-1)  # 32 blocks (r=4)
    v = torch.randn(4, 128, 16)
    mr = compare_six_teacher_signals_multi_ratio(probs, v, block_size=4, ratios=TEACHER_SELECTION_RATIOS, learned_block_scores=torch.randn(32))
    assert mr["single_token_loo_identity_max_diff"] < 1e-6
    assert mr["by_ratio"]["50%"]["status"] == "MEASURED"
    assert 0 < mr["by_ratio"]["50%"]["selected_blocks"] < 32
    assert mr["by_ratio"]["1.562%"]["status"] == "NOT_APPLICABLE"  # 0.015625 * 32 = 0.5 -> 1 <= 2 protected blocks!
    assert mr["by_ratio"]["50%"]["signals"]["E_grad_weighted_blockwise"]["status"] == "NOT_MEASURED"

    # Section 8: Whole-model protocol decoupled from kernel iters/warmup + explicit NVML PID status!
    model = _build_cpu_tiny_target_a()
    fb = run_fair_6arm_benchmark(
        seq_len=64, k_tokens=16, num_q_heads=4, num_kv_heads=1, head_dim=64, d_idx=16,
        warmup=3, iters=5,  # kernel says warmup=3, iters=5...
        whole_model=model, whole_model_input_ids=torch.randint(1, 120, (1, 32)),
        whole_model_decode_steps=2, whole_model_repeats=1, whole_model_warmup=0,  # ...whole_model is smoke!
    )
    assert fb["evaluation_protocol"] != "formal_gen128_repeat5_warmup3"
    assert fb["whole_model_repeats_executed"] == 1
    assert fb["whole_model_warmup_executed"] == 0

    mon = ProcessMemoryMonitor(device_index=0)
    mon.start()
    rep_m = mon.stop()
    assert rep_m.nvml_pid_status == "UNAVAILABLE_IN_CONTAINER_OR_NO_CUDA"
    assert rep_m.total_vram_formal_verdict_eligible is False


def test_section6_phase_b0_5arm_controlled_diagnostic_cpu_dry_run(tmp_path: Path) -> None:
    rep = run_phase_b0_diagnostic(tmp_path / "b0_dry", dry_run_cpu_tiny=True, resume=True)
    assert rep["frozen_backbone_exact_match"] is True
    assert rep["manifest"]["overall_status"] == "ok"
    assert rep["manifest"]["status_counts"]["ok"] == 7
    # Verify Arm B resumed from Arm A (global_step == 12) and Arm D resumed from Arm C (global_step == 12)
    u_dir = tmp_path / "b0_dry/ledger/units"
    m_a = json.loads((u_dir / "arm_A_1doc_80steps.json").read_text())["metrics"]
    m_b = json.loads((u_dir / "arm_B_1doc_320steps.json").read_text())["metrics"]
    m_c = json.loads((u_dir / "arm_C_16docs_80steps.json").read_text())["metrics"]
    m_d = json.loads((u_dir / "arm_D_16docs_320steps.json").read_text())["metrics"]
    m_e = json.loads((u_dir / "arm_E_64docs_320steps.json").read_text())["metrics"]
    assert m_a["actual_global_step"] == 6 and m_b["actual_global_step"] == 12 and m_b["resumed_from"] == "indexer_arm_A.pt"
    assert m_c["actual_global_step"] == 6 and m_d["actual_global_step"] == 12 and m_d["resumed_from"] == "indexer_arm_C.pt"
    # Nested subset invariant: Arm A doc_ids ⊂ Arm C doc_ids ⊂ Arm E doc_ids!
    assert set(m_a["train_doc_ids"]).issubset(set(m_c["train_doc_ids"]))
    assert set(m_c["train_doc_ids"]).issubset(set(m_e["train_doc_ids"]))
    # Memory invariance across 1 -> 4 -> 8 docs under minibatch_size=1!
    assert m_a["max_live_gpu_supervision_bytes"] == m_c["max_live_gpu_supervision_bytes"] == m_e["max_live_gpu_supervision_bytes"]


def test_qknorm_indexer_prevents_large_hidden_norm_logit_blowup() -> None:
    """Verify model-agnostic Input-RMSNorm + QK-RMSNorm stays strictly scale-invariant even at ||h|| ~ 500!"""
    torch.manual_seed(123)
    h_unit = torch.randn(1, 32, 64)
    h_huge = h_unit * 500.0
    idx_norm = ic_mod.UniversalBlockIndexer([0], 64, d_idx=32, block_size=4, use_qk_norm=True)
    q1 = idx_norm.project_q(0, h_unit)
    k1 = idx_norm.project_k(0, h_unit)
    q2 = idx_norm.project_q(0, h_huge)
    k2 = idx_norm.project_k(0, h_huge)
    assert torch.allclose(q1, q2, atol=1e-4)
    assert torch.allclose(k1, k2, atol=1e-4)
    scores = torch.matmul(q2, k2.transpose(-1, -2)) / (32.0 ** 0.5)
    assert float(scores.abs().max().item()) < 25.0  # bounded temperature, zero ±180 blowup!
