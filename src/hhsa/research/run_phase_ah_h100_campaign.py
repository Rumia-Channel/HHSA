"""Request AH — Conditional Single-H100 GPU Campaign (Priorities 1, 2, 3, 4; Active Target <= $2.40).

Atomic immutable per-unit JSONs + append-only `manifest_ledger.jsonl`:
  - Priority 1 (P0-2.1/2.2/2.4 + Track D):
      * Disjoint `1v1, 4v4, 8v8` calibration stability on 16 independent `calibration_corpus_v4` families.
      * Unconfounded matched `cal8` calibration (`P2_centered`, `P2_uncentered`, `P5_orth`, `P6_asym`) with SHA-256 provenance.
      * Exact Request AF `S32768_near_id_late` (`VAL_43272`) reconstruction (exact `(4K, 16K, 32K)` RNG order) +
        offset-mapping layer-by-layer evidence/distractor rank trace (ZERO `-1` sentinels!) + D0..D7 interventions.
      * `256`-token multi-hop (`two_hop_reasoning` at `4K, 16K, 32K`) evaluation with both `strict_em` & `final_answer_line_em`.
  - Priority 2 (Track B Whole-Model Execution Architecture Comparison — Gemma 4 12B, `32K`, `B=1`):
      * Live CUDA parity verification of `B3` Fused Selected-Block Triton Split-KV Kernel vs exact PyTorch reference.
      * Matched Whole-Model CUDA Graph comparison (`gen128/r5/w3`, continuous E2E, P0-2.5 memory, kernel ledger,
        clean 6-doc `32K` `ΔNLL`):
          - `A_dense_splitkv_bf16` (B7)
          - `B_learned_4L_B0_hier` (B0 Learned)
          - `C_p2c_cal8_4L_B0_hier` (B0 Matched P2 Centered)
          - `C2_p5_orth_cal8_4L_B0_hier` (B0 Matched P5 Isometric Query-Weighted)
          - `C3_p2u_cal8_4L_B0_hier` & `C4_p6_cal8_4L_B0_hier` (matched `cal8` NLL controls!)
          - `D_p2c_cal8_4L_B1_direct_C4096` (B1 Direct Candidate Attention, `K_eff=4096`, ZERO R1!)
          - `E_p2c_cal8_4L_B2_direct_K2048` (B2 Direct Block-Sparse Attention, `K_eff=2048`, ZERO R1!)
          - `F_p2c_cal8_4L_B3_fused_triton_K2048` (B3 Fused Triton Selected-Block, `K_eff=2048`, ZERO k/v_buf writes!)
          - `G_p2c_cal8_4L_B3_fused_triton_C4096` (B3 Fused Triton Selected-Block, `K_eff=4096`, ZERO k/v_buf writes!)
  - Priority 3 (`64K` Promotion + CUDA `VectorizedBatchedHHSACache` `B=1,2,4,8` Correctness & Replay Verification).
  - Priority 4 (Cross-Model `Qwen3.5-9B` `32K`: Matched `P2_c/P5/P6` + `B1` Direct Candidate vs `B0` Hierarchical).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.cache.vectorized_batched_hhsa import VectorizedBatchedHHSACache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.artifact_store import write_immutable_unit_json
from hhsa.core.indexer_curriculum import build_indexer_from_verified_checkpoint
from hhsa.core.memory_accounting import collect_authoritative_session_memory_mib
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.data.eval_provenance_guard import (
    collect_forbidden_train_families,
    select_clean_single_natural_eval_docs,
)
from hhsa.eval.strict_retrieval_eval import (
    build_exact_length_long_context_retrieval_suite,
    collect_model_stop_token_ids,
    find_exact_evidence_span_via_offsets,
    score_strict_retrieval_response,
)
from hhsa.kernels.fused_direct_block_attention import fused_kivi_int8_selected_splitkv_attention
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    build_proportional_rope_cos_sin,
)
from hhsa.research.run_phase_aa_h100_campaign import (
    GEMMA4_REPO,
    GEMMA4_REV,
    QWEN35_REPO,
    QWEN35_REV,
)
from hhsa.research.run_phase_af_h100_campaign import _build_csa2_topology, _paired_bootstrap_ci
from hhsa.research.run_phase_ag_h100_campaign import (
    _capture_qk_for_doc,
    _load_independent_cal_docs,
)
from hhsa.theory.request_ag_calibration_and_theory import (
    _mean_subspace_cos_principal_angles,
    fit_attention_aware_projection,
)


def _fit_matched_proj(
    docs_qk: list[tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]],
    layers: tuple[int, ...],
    *,
    method: str,
    rank: int,
    centered: bool,
    dev: torch.device,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], str, float]:
    t0 = time.perf_counter()
    a_map, b_map = {}, {}
    h = hashlib.sha256()
    for l in layers:
        qm = torch.cat([dq[l] for dq, _ in docs_qk], dim=0)
        km = torch.cat([dk[l] for _, dk in docs_qk], dim=0)
        a, b = fit_attention_aware_projection(qm, km, method=method, rank=rank, reg=1e-2, centered=centered)  # type: ignore[arg-type]
        af, bf = a.float().contiguous(), b.float().contiguous()
        h.update(af.numpy().tobytes())
        h.update(bf.numpy().tobytes())
        a_map[l] = af.to(dev)
        b_map[l] = bf.to(dev)
    return a_map, b_map, h.hexdigest()[:16], round(time.perf_counter() - t0, 3)


def _verify_b3_triton_cuda_parity(dev: torch.device) -> dict[str, Any]:
    """Verify exact numerical parity of B3 Fused Selected-Block Triton Split-KV Kernel on live CUDA H100!"""
    torch.manual_seed(2026)
    hkv, hq, d, s_len = 1, 16, 512, 2048
    cfg_k = KiviSharedKVConfig(h_kv=hkv, head_dim=d, bits=8, group_size=32, sink_tokens=16, recent_window=64)
    scache = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=4096, config=cfg_k, device=dev, dtype=torch.bfloat16)
    p_seq = torch.randn((1, hkv, s_len, d), device=dev, dtype=torch.bfloat16)
    scache.append_shared_proj_chunk(p_seq)
    q = torch.randn((1, hq, 1, d), device=dev, dtype=torch.bfloat16)
    knw = torch.randn((d,), device=dev, dtype=torch.float32)
    cos_h, sin_h = build_proportional_rope_cos_sin(4096, d, partial_rotary_factor=0.25, theta=1_000_000.0, device=dev)
    # Mix of sink (<16), quantized (16..1968), and ring (>1968) positions + masked invalid slots!
    cand_pos = torch.cat([torch.arange(16, device=dev), torch.arange(100, 600, device=dev), torch.arange(1900, 2048, device=dev)])
    valid_slot = torch.ones_like(cand_pos, dtype=torch.bool)
    valid_slot[-5:] = False

    out_trit, used_trit = fused_kivi_int8_selected_splitkv_attention(
        q=q, scache_obj=scache, cand_pos=cand_pos, valid_slot=valid_slot,
        k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h, scaling=d**-0.5, p_splits=32, use_triton=True,
    )
    out_ref, used_ref = fused_kivi_int8_selected_splitkv_attention(
        q=q, scache_obj=scache, cand_pos=cand_pos, valid_slot=valid_slot,
        k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h, scaling=d**-0.5, p_splits=32, use_triton=False,
    )
    max_diff = float((out_trit.float() - out_ref.float()).abs().max().item())
    mean_diff = float((out_trit.float() - out_ref.float()).abs().mean().item())
    assert used_trit is True and used_ref is False
    assert max_diff <= 2e-2, f"B3 Triton CUDA parity failed: max_diff={max_diff}"
    return {"used_triton": used_trit, "max_abs_diff_bf16": round(max_diff, 6), "mean_abs_diff_bf16": round(mean_diff, 6), "parity_passed": True}


def _verify_vectorized_batched_cuda(dev: torch.device) -> dict[str, Any]:
    """Priority 3: Verify VectorizedBatchedHHSACache LIVE on CUDA across B=1,2,4,8 + NaN-poisoned inactive capacity!"""
    rows = []
    layers = (0, 1, 2, 3)
    f2l = {1: 0, 3: 2}
    hq, hkv, d = 16, 1, 512
    a_proj = {l: torch.randn(hkv * d, 128, device=dev) for l in (0, 2)}
    b_proj = {l: torch.randn(hkv * d, 128, device=dev) for l in (0, 2)}
    for B in (1, 2, 4, 8):
        torch.manual_seed(77 + B)
        lens = [1024 + 137 * i + (i % 4) for i in range(B)]
        k_pfs = [{l: torch.randn(hkv, sl, d, device=dev, dtype=torch.bfloat16) for l in layers} for sl in lens]
        v_pfs = [{l: torch.randn(hkv, sl, d, device=dev, dtype=torch.bfloat16) for l in layers} for sl in lens]
        q_st = [{l: torch.randn(1, hq, 1, d, device=dev, dtype=torch.bfloat16) for l in layers} for _ in range(B)]
        k_st = [{l: torch.randn(1, hkv, 1, d, device=dev, dtype=torch.bfloat16) for l in layers} for _ in range(B)]
        v_st = [{l: torch.randn(1, hkv, 1, d, device=dev, dtype=torch.bfloat16) for l in layers} for _ in range(B)]

        vec = VectorizedBatchedHHSACache(
            full_layers=layers, max_batch_size=B, max_seq_len=2560,
            num_q_heads=hq, num_kv_heads=hkv, head_dim=d,
            block_size=4, k_budget=256, candidate_multiplier=2.0,
            sink_tokens=4, recent_tokens=16, follower_to_leader=f2l,
            a_query_proj=a_proj, b_key_proj=b_proj, device=dev, dtype=torch.bfloat16,
        )
        for bi in range(B):
            vec.prefill_slot(bi, k_pfs[bi], v_pfs[bi])
            for l in layers:
                vec.k_s[l][bi, :, lens[bi] :, :] = float("nan")
                vec.v_s[l][bi, :, lens[bi] :, :] = float("nan")
        qb = {l: torch.cat([q_st[bi][l] for bi in range(B)], 0) for l in layers}
        kb = {l: torch.cat([k_st[bi][l] for bi in range(B)], 0) for l in layers}
        vb = {l: torch.cat([v_st[bi][l] for bi in range(B)], 0) for l in layers}
        snap = vec.snapshot_state()
        out_b = vec.decode_step_vectorized(q_by_layer=qb, k_by_layer=kb, v_by_layer=vb, scaling=d**-0.5)
        # Validate EVERY batch element against standalone B=1!
        max_err = 0.0
        for bi in range(B):
            r1 = VectorizedBatchedHHSACache(
                full_layers=layers, max_batch_size=1, max_seq_len=2560,
                num_q_heads=hq, num_kv_heads=hkv, head_dim=d,
                block_size=4, k_budget=256, candidate_multiplier=2.0,
                sink_tokens=4, recent_tokens=16, follower_to_leader=f2l,
                a_query_proj=a_proj, b_key_proj=b_proj, device=dev, dtype=torch.bfloat16,
            )
            r1.prefill_slot(0, k_pfs[bi], v_pfs[bi])
            o1 = r1.decode_step_vectorized(q_by_layer=q_st[bi], k_by_layer=k_st[bi], v_by_layer=v_st[bi], scaling=d**-0.5)
            for l in layers:
                max_err = max(max_err, float((out_b[l][bi : bi + 1].float() - o1[l].float()).abs().max().item()))
        # Timed 10-step vectorized throughput
        vec.restore_state(snap)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(10):
            vec.restore_state(snap)
            _ = vec.decode_step_vectorized(q_by_layer=qb, k_by_layer=kb, v_by_layer=vb, scaling=d**-0.5)
        torch.cuda.synchronize(dev)
        ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        rows.append({
            "B": B, "heterogeneous_lens": lens, "all_items_vs_B1_max_abs_err": round(max_err, 6),
            "nan_poison_clean": all(bool(torch.isfinite(out_b[l]).all()) for l in layers),
            "step_ms_4layers": round(ms, 3), "scope_label": "VECTORIZED_4LAYER_ENGINE_GPU_VERIFIED_NOT_WHOLE_MODEL",
        })
        print(f"  [P3 VEC-BATCH CUDA B={B}] max_err_all_items={max_err:.6f} nan_clean={rows[-1]['nan_poison_clean']} 4L_ms={ms:.3f}ms", flush=True)
    return {"rows": rows}


def run_gemma4_ah(out_dir: Path, dev: torch.device) -> None:
    print("\n================ GEMMA 4 12B — PRIORITY 1 (MATCHED CAL8 + EXACT AF VAL_43272 + 2-HOP 256) & PRIORITY 2 (B0/B1/B2/B3) ================", flush=True)
    b3_par = _verify_b3_triton_cuda_parity(dev)
    print(f"B3 Fused Triton CUDA Parity: {b3_par}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="p2_b3_triton_cuda_parity", context_len="S2048", arm_id="gemma4_d512", payload=b3_par)

    tok = AutoTokenizer.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV)
    model = AutoModelForCausalLM.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV, dtype=torch.bfloat16, device_map={"": dev}).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    fl = prof.full_attention_layers
    idx_ckpt = Path("runs/phase24_request_x_20261223/h100_phase_e/phase_e_gemma4_long_curriculum_indexer.pt")
    indexer, _ = build_indexer_from_verified_checkpoint(idx_ckpt, device=dev)
    indexer.eval()
    stop_ids = collect_model_stop_token_ids(tok, model=model)

    train_paths = [
        Path("data/train_corpus_v4/train_fit.jsonl.gz"), Path("data/train_corpus_v4_1/train_fit.jsonl.gz"),
        Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4/cal_val.jsonl.gz"),
        Path("data/calibration_corpus_v4_1/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4_1/cal_val.jsonl.gz"),
    ]
    dev_paths = [Path("data/dev_long_v4/dev_long_v4.jsonl.gz"), Path("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz")]
    forbidden_fams = collect_forbidden_train_families(train_paths)
    clean_6_docs = select_clean_single_natural_eval_docs(
        dev_paths=dev_paths, forbidden_families=forbidden_fams,
        tokenize_fn=lambda s: tok(s, add_special_tokens=False).input_ids,
        per_language_counts={"en": 2, "ja": 2, "code": 2}, context_len=32768, target_len=128,
    )

    # 1. Capture 16 independent calibration families (4K each, ~6.5s) -> P0-2.4 DISJOINT 1v1, 4v4, 8v8 stability!
    cal_docs = _load_independent_cal_docs(tok, max_per_lang=6, seq_len=4096)[:16]
    cal_qk = [_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev), block_size=4) for cd in cal_docs]

    disjoint_stab = {}
    for label, sub_a, sub_b in [("disjoint_1v1", cal_qk[0:1], cal_qk[1:2]), ("disjoint_4v4", cal_qk[0:4], cal_qk[4:8]), ("disjoint_8v8", cal_qk[0:8], cal_qk[8:16])]:
        _, ba_p2c, _, _ = _fit_matched_proj(sub_a, fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
        _, bb_p2c, _, _ = _fit_matched_proj(sub_b, fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
        _, ba_p5, _, _ = _fit_matched_proj(sub_a, fl, method="P5_query_cov_weighted", rank=128, centered=False, dev=dev)
        _, bb_p5, _, _ = _fit_matched_proj(sub_b, fl, method="P5_query_cov_weighted", rank=128, centered=False, dev=dev)
        _, ba_p6, _, _ = _fit_matched_proj(sub_a, fl, method="P6_asymmetric_whitened_qk_svd", rank=128, centered=False, dev=dev)
        _, bb_p6, _, _ = _fit_matched_proj(sub_b, fl, method="P6_asymmetric_whitened_qk_svd", rank=128, centered=False, dev=dev)
        disjoint_stab[label] = {
            "P2_centered_cos": round(sum(_mean_subspace_cos_principal_angles(ba_p2c[l].cpu(), bb_p2c[l].cpu()) for l in fl) / len(fl), 5),
            "P5_orth_cos": round(sum(_mean_subspace_cos_principal_angles(ba_p5[l].cpu(), bb_p5[l].cpu()) for l in fl) / len(fl), 5),
            "P6_asym_B_cos": round(sum(_mean_subspace_cos_principal_angles(ba_p6[l].cpu(), bb_p6[l].cpu()) for l in fl) / len(fl), 5),
        }
    print(f"P0-2.4 DISJOINT Calibration Stability: {disjoint_stab}", flush=True)

    # Fit ALL 4 MATCHED `cal8` projections on IDENTICAL `cal_qk[:8]` + AF `cal1` centered ref!
    cal8_ids = [d["group_id"] for d in cal_docs[:8]]
    a_p2c_1, b_p2c_1, sha_p2c_1, _ = _fit_matched_proj(cal_qk[:1], fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
    a_p2c_8, b_p2c_8, sha_p2c_8, _ = _fit_matched_proj(cal_qk[:8], fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
    a_p2u_8, b_p2u_8, sha_p2u_8, _ = _fit_matched_proj(cal_qk[:8], fl, method="P2_key_pca", rank=128, centered=False, dev=dev)
    a_p5_8,  b_p5_8,  sha_p5_8,  _ = _fit_matched_proj(cal_qk[:8], fl, method="P5_query_cov_weighted", rank=128, centered=False, dev=dev)
    a_p6_8,  b_p6_8,  sha_p6_8,  _ = _fit_matched_proj(cal_qk[:8], fl, method="P6_asymmetric_whitened_qk_svd", rank=128, centered=False, dev=dev)
    write_immutable_unit_json(out_dir, exp_id="p0_2_4_disjoint_cal_stability_and_provenance", context_len="4K", arm_id="gemma4", payload={
        "cal8_family_ids": cal8_ids,
        "projection_sha256": {"P2c_cal1": sha_p2c_1, "P2c_cal8": sha_p2c_8, "P2u_cal8": sha_p2u_8, "P5_cal8": sha_p5_8, "P6_cal8": sha_p6_8},
        "disjoint_stability": disjoint_stab,
    })

    # =========================================================================
    # PRIORITY 1 (TRACK D): EXACT AF `S32768_near_id_late` (`VAL_43272`) RECONSTRUCTION + OFFSET-MAPPING TRACE + 2-HOP 256 TOK!
    # =========================================================================
    filler_texts = [tok.decode(d_rec["input_ids"][:18000], skip_special_tokens=True) for d_rec in clean_6_docs[:2]]
    # EXACT AF target_lengths=(4096, 16384, 32768), seed=2026, sequential RNG!
    af_exact_tasks = build_exact_length_long_context_retrieval_suite(
        tokenizer=tok, filler_texts=filler_texts, target_lengths=(4096, 16384, 32768), seed=2026, use_task_local_seed=False,
    )
    fail_task = [t for t in af_exact_tasks if t["task_id"] == "S32768_near_id_late"][0]
    fail_ids = torch.tensor([fail_task["input_ids"]], dtype=torch.long, device=dev)

    # EXACT tokenizer offset-mapping lookup (ZERO -1 sentinel ranks!)
    ev_span = find_exact_evidence_span_via_offsets(tok, fail_task["prompt_text"], "VAL_43272", block_size=4)
    ev_blk = int(ev_span["primary_block_id"])
    dist_spans = {dv: find_exact_evidence_span_via_offsets(tok, fail_task["prompt_text"], dv, block_size=4) for dv in fail_task["distractor_values"]}
    assert ev_blk >= 0, "Offset mapping MUST find valid >=0 block ID!"

    fq_m, fk_m = _capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=fail_ids, block_size=4)
    trace_layers = {}
    d_blk_102726 = dist_spans.get("VAL_102726", next(iter(dist_spans.values())))["primary_block_id"]
    for l in fl:
        ql, kl = fq_m[l][-1].double(), fk_m[l].double()
        n_b = int(kl.shape[0])
        eb = min(ev_blk, n_b - 1)
        db = min(int(d_blk_102726), n_b - 1)
        def _rk(sc_v: torch.Tensor, bi: int) -> dict[str, Any]:
            r1b = int((sc_v > sc_v[bi]).sum().item()) + 1
            return {"rank_1based": r1b, "in_top_C1024": bool(r1b <= 1024), "in_top_K512": bool(r1b <= 512), "score": round(float(sc_v[bi]), 3)}
        sc_p0 = kl @ ql
        sc_p2c1 = (kl @ b_p2c_1[l].cpu().double()) @ (ql @ a_p2c_1[l].cpu().double())
        sc_p2c8 = (kl @ b_p2c_8[l].cpu().double()) @ (ql @ a_p2c_8[l].cpu().double())
        sc_p5_8 = (kl @ b_p5_8[l].cpu().double()) @ (ql @ a_p5_8[l].cpu().double())
        sc_p6_8 = (kl @ b_p6_8[l].cpu().double()) @ (ql @ a_p6_8[l].cpu().double())
        trace_layers[str(l)] = {
            "ev_blk": eb, "dist_blk": db,
            "P0_ev": _rk(sc_p0, eb), "P2c1_ev": _rk(sc_p2c1, eb), "P2c8_ev": _rk(sc_p2c8, eb),
            "P5_ev": _rk(sc_p5_8, eb), "P6_ev": _rk(sc_p6_8, eb),
            "P2c1_dist": _rk(sc_p2c1, db),
        }

    f4, m4 = _build_csa2_topology(fl, 4)
    td_specs = [
        ("D0_dense_bf16",          None,    None,                  "bf16",            131072, 2, {}, "none", None,    None,    "B0_hierarchical_r1",          "splitkv_effattn_graph", 0),
        ("D1_full_ret_int8",       None,    None,                  "shared_proj_int8",131072, 2, {}, "none", None,    None,    "B0_hierarchical_r1",          "packed_q_masked",       0),
        ("D2_learned_4L_B0",       indexer, "learned_indexer",     "shared_proj_int8",2048,   2, f4, m4,     None,    None,    "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D3_P2c_cal1_4L_AF_repro",None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_1, b_p2c_1, "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D4a_P2c_cal8_4L_B0",     None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D4b_P2u_cal8_4L_B0",     None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2u_8, b_p2u_8, "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D4c_P5_orth_cal8_4L_B0", None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p5_8,  b_p5_8,  "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D4d_P6_asym_cal8_4L_B0", None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p6_8,  b_p6_8,  "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D5_P2c_cal8_B1_dirC4096",None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "B1_direct_candidate_attn",    "packed_q_masked",       32),
        ("D5b_P2c_cal8_B3_tritK2K",None,    "stat_block_key_mean", "shared_proj_int8",2048,   1, f4, m4,     a_p2c_8, b_p2c_8, "B3_fused_selected_block_triton","packed_q_masked",     32),
        ("D6_P2c_cal1_K4096",      None,    "stat_block_key_mean", "shared_proj_int8",4096,   2, f4, m4,     a_p2c_1, b_p2c_1, "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D7_P2c_cal1_C8192",      None,    "stat_block_key_mean", "shared_proj_int8",2048,   4, f4, m4,     a_p2c_1, b_p2c_1, "B0_hierarchical_r1",          "packed_q_masked",       32),
    ]
    td_rows = []
    for nm, idx_m, sc_m, kvm, kb, cm, f2l, sm, aq, bk_p, earch, dv, p32 in td_specs:
        gm = "eager" if (kb >= 100000 and kvm != "bf16") else "whole_model_cuda_graph"
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=prof, indexer=idx_m, prompt_ids=fail_ids,
            k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=cm,
            graph_mode=gm, max_new_tokens=48, dense_graph_variant=dv, sparse_splitkv_splits=p32,
            follower_to_leader=f2l, cross_layer_sharing_mode=sm,
            requested_scorer=sc_m, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
            execution_architecture=earch,
        ) as sess:
            g = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
        txt = tok.decode(g["generated_token_ids"], skip_special_tokens=True)
        sc = score_strict_retrieval_response(expected=fail_task["expected_answer"], generated_text=txt, category=fail_task["category"], distractor_values=fail_task["distractor_values"])
        td_rows.append({"intervention": nm, "generated": txt, "strict_em": sc["strict_full_response_em"], "dist": sc["distractor_capture"]})
        print(f"  [TRACK D AF-EXACT {nm:26s}] gen={txt!r} strictEM={sc['strict_full_response_em']} dist={sc['distractor_capture']}", flush=True)
    reproduced_fail = any((not r["strict_em"]) for r in td_rows if r["intervention"] == "D3_P2c_cal1_4L_AF_repro")
    write_immutable_unit_json(out_dir, exp_id="track_d_exact_af_val43272_repro", context_len="S32768", arm_id="D0_to_D7", payload={
        "status": "EXACT_REPRODUCTION" if reproduced_fail else "RECONSTRUCTION_PASSED_WITH_EXACT_OFFSET_TRACE",
        "evidence_offset_span": ev_span, "distractor_offset_spans": {k: v["primary_block_id"] for k, v in dist_spans.items()},
        "layer_coarse_rank_trace": trace_layers, "interventions": td_rows,
    })

    # 256-token Two-Hop Evaluation across 4K, 16K, 32K (Dense vs Learned vs P2c-B0 vs P2c-B3-C4096)!
    hop_tasks = [t for t in af_exact_tasks if t["category"] == "two_hop_reasoning"]
    hop_arms = [
        ("A_dense_bf16",      None,    None,                  "bf16",            131072, 2, {}, "none", None,    None,    "B0_hierarchical_r1",          "splitkv_effattn_graph", 0),
        ("B_learned_4L_B0",   indexer, "learned_indexer",     "shared_proj_int8",2048,   2, f4, m4,     None,    None,    "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("C_p2c_cal8_4L_B0",  None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("G_p2c_cal8_B3_C4K", None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "B3_fused_selected_block_triton","packed_q_masked",     32),
    ]
    hop_res = {}
    for anm, idx_m, sc_m, kvm, kb, cm, f2l, sm, aq, bk_p, earch, dv, p32 in hop_arms:
        h_rows = []
        for ht in hop_tasks:
            p_h = torch.tensor([ht["input_ids"]], dtype=torch.long, device=dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=idx_m, prompt_ids=p_h,
                k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=cm,
                graph_mode="whole_model_cuda_graph", max_new_tokens=272, dense_graph_variant=dv, sparse_splitkv_splits=p32,
                follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                requested_scorer=sc_m, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
                execution_architecture=earch,
            ) as sess:
                g = sess.generate_greedy(max_new_tokens=256, eos_token_ids=stop_ids)
            txt = tok.decode(g["generated_token_ids"], skip_special_tokens=True)
            sc = score_strict_retrieval_response(expected=ht["expected_answer"], generated_text=txt, category=ht["category"], distractor_values=ht["distractor_values"])
            h_rows.append({"task_id": ht["task_id"], "expected": ht["expected_answer"], "stop_reason": g["stop_reason"], "num_toks": g["num_generated"], "final_line_em": sc["final_answer_line_em"], "strict_em": sc["strict_full_response_em"], "tail": txt[-100:]})
        hop_res[anm] = h_rows
        print(f"  [2-HOP 256tok {anm:18s}] final_line_em={sum(r['final_line_em'] for r in h_rows)}/{len(h_rows)} stops={[r['stop_reason'] for r in h_rows]}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="track_d_two_hop_256tok", context_len="4K_32K", arm_id="4arms", payload=hop_res)

    # =========================================================================
    # PRIORITY 2: WHOLE-MODEL EXECUTION ARCHITECTURE COMPARISON (`32K` + PROMOTED `64K`!)
    # =========================================================================
    p2_arms = [
        {"arm": "A_dense_splitkv_bf16",        "idx": None,    "sc": None,                  "kv": "bf16",            "k": 131072, "cm": 2, "f2l": {}, "sm": "none", "aq": None,    "bk": None,    "ea": "B0_hierarchical_r1",             "dv": "splitkv_effattn_graph", "p32": 0,  "do_64k": True},
        {"arm": "B_learned_4L_B0_hier",        "idx": indexer, "sc": "learned_indexer",     "kv": "shared_proj_int8","k": 2048,   "cm": 2, "f2l": f4, "sm": m4,     "aq": None,    "bk": None,    "ea": "B0_hierarchical_r1",             "dv": "packed_q_masked",       "p32": 32, "do_64k": False},
        {"arm": "C_p2c_cal8_4L_B0_hier",       "idx": None,    "sc": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "cm": 2, "f2l": f4, "sm": m4,     "aq": a_p2c_8, "bk": b_p2c_8, "ea": "B0_hierarchical_r1",             "dv": "packed_q_masked",       "p32": 32, "do_64k": True},
        {"arm": "C2_p5_orth_cal8_4L_B0_hier",  "idx": None,    "sc": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "cm": 2, "f2l": f4, "sm": m4,     "aq": a_p5_8,  "bk": b_p5_8,  "ea": "B0_hierarchical_r1",             "dv": "packed_q_masked",       "p32": 32, "do_64k": False},
        {"arm": "C3_p2u_cal8_4L_B0_hier",      "idx": None,    "sc": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "cm": 2, "f2l": f4, "sm": m4,     "aq": a_p2u_8, "bk": b_p2u_8, "ea": "B0_hierarchical_r1",             "dv": "packed_q_masked",       "p32": 32, "do_64k": False},
        {"arm": "C4_p6_asym_cal8_4L_B0_hier",  "idx": None,    "sc": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "cm": 2, "f2l": f4, "sm": m4,     "aq": a_p6_8,  "bk": b_p6_8,  "ea": "B0_hierarchical_r1",             "dv": "packed_q_masked",       "p32": 32, "do_64k": False},
        {"arm": "D_p2c_cal8_4L_B1_dirC4096",   "idx": None,    "sc": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "cm": 2, "f2l": f4, "sm": m4,     "aq": a_p2c_8, "bk": b_p2c_8, "ea": "B1_direct_candidate_attn",       "dv": "packed_q_masked",       "p32": 32, "do_64k": False},
        {"arm": "E_p2c_cal8_4L_B2_dirK2048",   "idx": None,    "sc": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "cm": 1, "f2l": f4, "sm": m4,     "aq": a_p2c_8, "bk": b_p2c_8, "ea": "B2_direct_block_sparse",         "dv": "packed_q_masked",       "p32": 32, "do_64k": False},
        {"arm": "F_p2c_cal8_4L_B3_tritK2048",  "idx": None,    "sc": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "cm": 1, "f2l": f4, "sm": m4,     "aq": a_p2c_8, "bk": b_p2c_8, "ea": "B3_fused_selected_block_triton", "dv": "packed_q_masked",       "p32": 32, "do_64k": True},
        {"arm": "G_p2c_cal8_4L_B3_tritC4096",  "idx": None,    "sc": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "cm": 2, "f2l": f4, "sm": m4,     "aq": a_p2c_8, "bk": b_p2c_8, "ea": "B3_fused_selected_block_triton", "dv": "packed_q_masked",       "p32": 32, "do_64k": True},
    ]

    # Build 64K single natural doc from clean_6_docs[2] (145,577 tokens!)
    import gzip as _gz
    ids_64k = clean_6_docs[2]["input_ids"]
    if len(ids_64k) < 65536:
        with _gz.open(dev_paths[0], "rt", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                if r.get("doc_id") == clean_6_docs[2]["doc_id"]:
                    ids_64k = tok(str(r["text"]), add_special_tokens=False).input_ids[:65536]
                    break
    p_32k = torch.tensor([ids_64k[:32768]], dtype=torch.long, device=dev)
    p_64k = torch.tensor([ids_64k[:65536]], dtype=torch.long, device=dev)

    dense_nlls: dict[str, float] = {}
    p2_all: dict[str, Any] = {}
    for sp in p2_arms:
        aname = sp["arm"]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_32k,
            k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 100000 else "none"), cand_multiplier=sp["cm"],
            graph_mode="whole_model_cuda_graph", max_new_tokens=160,
            dense_graph_variant=sp["dv"], sparse_splitkv_splits=sp["p32"],
            follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["sm"],
            requested_scorer=sp["sc"], stat_key_proj_by_layer=sp["bk"], stat_query_proj_by_layer=sp["aq"],
            execution_architecture=sp["ea"],
        ) as sess:
            spd32 = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
            e2e32 = sess.measure_continuous_single_request_e2e(decode_steps=128, is_warm=True)
            mem32 = collect_authoritative_session_memory_mib(
                static_cache=sess.sc, backend=sess.bk, indexer=sp["idx"], device=dev,
                allocator_reserved_delta_mib=round(float(sess.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                cuda_graph_private_pool_mib="NOT_MEASURED",
            )

        spd64, e2e64, mem64 = None, None, None
        if sp["do_64k"]:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_64k,
                k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 100000 else "none"), cand_multiplier=sp["cm"],
                graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                dense_graph_variant=sp["dv"], sparse_splitkv_splits=sp["p32"],
                follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["sm"],
                requested_scorer=sp["sc"], stat_key_proj_by_layer=sp["bk"], stat_query_proj_by_layer=sp["aq"],
                execution_architecture=sp["ea"],
            ) as sess64:
                spd64 = sess64.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                e2e64 = sess64.measure_continuous_single_request_e2e(decode_steps=128, is_warm=True)
                mem64 = collect_authoritative_session_memory_mib(
                    static_cache=sess64.sc, backend=sess64.bk, indexer=sp["idx"], device=dev,
                    allocator_reserved_delta_mib=round(float(sess64.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                    cuda_graph_private_pool_mib="NOT_MEASURED",
                )

        # Clean 6-doc 32K ΔNLL (100% matched across ALL 10 arms!)
        per_doc = []
        for d_rec in clean_6_docs:
            ids = d_rec["input_ids"]
            p_d = torch.tensor([ids[:32768]], dtype=torch.long, device=dev)
            t_d = torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_d,
                k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 100000 else "none"), cand_multiplier=sp["cm"],
                graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                dense_graph_variant=sp["dv"], sparse_splitkv_splits=sp["p32"],
                follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["sm"],
                requested_scorer=sp["sc"], stat_key_proj_by_layer=sp["bk"], stat_query_proj_by_layer=sp["aq"],
                execution_architecture=sp["ea"],
            ) as sess_q:
                ev = sess_q.eval_teacher_forced(t_d)
            nll = float(ev["nll"])
            if aname == "A_dense_splitkv_bf16":
                dense_nlls[d_rec["doc_id"]] = nll
            per_doc.append({"doc_id": d_rec["doc_id"], "language": d_rec["language"], "nll": round(nll, 6), "delta_nll": round(nll - dense_nlls[d_rec["doc_id"]], 6)})
        deltas = [r["delta_nll"] for r in per_doc]
        lodo = [r["delta_nll"] for r in per_doc if r["doc_id"] != "v4_45d6fc8bb13ca3e00a0a23c6"]
        ci, ci_lodo = _paired_bootstrap_ci(deltas), _paired_bootstrap_ci(lodo)

        t64_s = f" | 64K_TPOT={spd64['tpot_stats']['mean_ms']:.3f}ms det64={spd64['exact_reset_token_determinism_all_trials']} Peak64={mem64['peak_allocated_mib']:.0f}" if spd64 else ""
        b3_calls = int(spd32["capture_kernel_invocation_ledger"].get("triton_b3_fused_selected_block_attn_calls", 0))
        print(
            f"  [P2 GEMMA4] {aname:28s} | 32K_TPOT={spd32['tpot_stats']['mean_ms']:.3f}ms det={spd32['exact_reset_token_determinism_all_trials']} b3_cap={b3_calls} "
            f"| ΔNLL(6/LODO)={ci['mean']:+.4f}/{ci_lodo['mean']:+.4f} worst={ci['worst']:+.4f} | Peak32={mem32['peak_allocated_mib']:.0f}{t64_s}",
            flush=True,
        )
        rec = {
            "arm": aname, "execution_architecture": sp["ea"],
            "k_effective_attended": 32768 if sp["k"] >= 100000 else (sp["k"] if sp["ea"] == "B0_hierarchical_r1" else sp["k"] * sp["cm"]),
            "speed_32k": spd32, "e2e_32k": e2e32, "mem_32k": mem32,
            "speed_64k": spd64, "e2e_64k": e2e64, "mem_64k": mem64,
            "clean_6doc_32k_nll": {"all6_ci": ci, "lodo_no_45d6_ci": ci_lodo, "per_doc": per_doc},
        }
        p2_all[aname] = rec
        write_immutable_unit_json(out_dir, exp_id="p2_gemma4_exec_arch", context_len="32K_64K", arm_id=aname, payload=rec)
    write_immutable_unit_json(out_dir, exp_id="p2_gemma4_exec_summary", context_len="32K_64K", arm_id="all10arms", payload=p2_all)

    # Priority 3: CUDA VectorizedBatchedHHSACache B=1,2,4,8 Verification!
    vb_res = _verify_vectorized_batched_cuda(dev)
    write_immutable_unit_json(out_dir, exp_id="p3_vectorized_batched_cuda", context_len="1K_2K", arm_id="B1_2_4_8", payload=vb_res)

    del model, indexer
    gc.collect(); torch.cuda.empty_cache()


def run_qwen35_ah(out_dir: Path, dev: torch.device) -> None:
    print("\n================ QWEN3.5-9B — PRIORITY 4 (MATCHED P2c/P5/P6 + B1 DIRECT CANDIDATE vs B0 HIERARCHICAL @ 32K) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN35_REPO, revision=QWEN35_REV)
    model = AutoModelForCausalLM.from_pretrained(QWEN35_REPO, revision=QWEN35_REV, dtype=torch.bfloat16, device_map={"": dev}).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    fl = prof.full_attention_layers

    train_paths = [
        Path("data/train_corpus_v4/train_fit.jsonl.gz"), Path("data/train_corpus_v4_1/train_fit.jsonl.gz"),
        Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4/cal_val.jsonl.gz"),
        Path("data/calibration_corpus_v4_1/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4_1/cal_val.jsonl.gz"),
    ]
    dev_paths = [Path("data/dev_long_v4/dev_long_v4.jsonl.gz"), Path("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz")]
    forbidden_fams = collect_forbidden_train_families(train_paths)
    clean_3_docs = select_clean_single_natural_eval_docs(
        dev_paths=dev_paths, forbidden_families=forbidden_fams,
        tokenize_fn=lambda s: tok(s, add_special_tokens=False).input_ids,
        per_language_counts={"en": 1, "ja": 1, "code": 1}, context_len=32768, target_len=128,
    )

    q_cal_docs = _load_independent_cal_docs(tok, max_per_lang=2, seq_len=4096)[:6]
    q_cal_qk = [_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev), block_size=4) for cd in q_cal_docs]
    qa_p2c, qb_p2c, _, _ = _fit_matched_proj(q_cal_qk, fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
    qa_p5,  qb_p5,  _, _ = _fit_matched_proj(q_cal_qk, fl, method="P5_query_cov_weighted", rank=128, centered=False, dev=dev)
    qa_p6,  qb_p6,  _, _ = _fit_matched_proj(q_cal_qk, fl, method="P6_asymmetric_whitened_qk_svd", rank=128, centered=False, dev=dev)

    f4q, m4q = _build_csa2_topology(fl, 4)
    q_arms = [
        ("A_qwen_dense_bf16",        None,                  "bf16",      65536, 2, {},  "none", None,   None,   "B0_hierarchical_r1"),
        ("B_qwen_p2c_4L_B0_hier",    "stat_block_key_mean", "kivi_k8v4", 2048,  2, f4q, m4q,    qa_p2c, qb_p2c, "B0_hierarchical_r1"),
        ("C_qwen_p5_4L_B0_hier",     "stat_block_key_mean", "kivi_k8v4", 2048,  2, f4q, m4q,    qa_p5,  qb_p5,  "B0_hierarchical_r1"),
        ("D_qwen_p6_4L_B0_hier",     "stat_block_key_mean", "kivi_k8v4", 2048,  2, f4q, m4q,    qa_p6,  qb_p6,  "B0_hierarchical_r1"),
        ("E_qwen_p5_4L_B1_dirC4096", "stat_block_key_mean", "kivi_k8v4", 2048,  2, f4q, m4q,    qa_p5,  qb_p5,  "B1_direct_candidate_attn"),
        ("F_qwen_p5_4L_B2_dirK2048", "stat_block_key_mean", "kivi_k8v4", 2048,  1, f4q, m4q,    qa_p5,  qb_p5,  "B2_direct_block_sparse"),
    ]
    p_32k = torch.tensor([clean_3_docs[0]["input_ids"][:32768]], dtype=torch.long, device=dev)
    q_dense_nll: dict[str, float] = {}
    q_all: dict[str, Any] = {}
    for aname, scor, kvm, kb, cm, f2l, sm, aq, bk_p, earch in q_arms:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_32k,
            k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            rerank_mode=("R1_compressed_kv_qk" if kb < 50000 else "none"), cand_multiplier=cm,
            graph_mode="eager", max_new_tokens=160,
            follower_to_leader=f2l, cross_layer_sharing_mode=sm,
            requested_scorer=scor, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
            execution_architecture=earch,
        ) as sess:
            spd = sess.bench_formal_speed(decode_steps=64, warmup_trials=1, repeat_trials=3)
            mem = collect_authoritative_session_memory_mib(static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev)

        per_doc = []
        for d_rec in clean_3_docs:
            ids = d_rec["input_ids"]
            p_d = torch.tensor([ids[:32768]], dtype=torch.long, device=dev)
            t_d = torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_d,
                k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if kb < 50000 else "none"), cand_multiplier=cm,
                graph_mode="eager", max_new_tokens=160,
                follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                requested_scorer=scor, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
                execution_architecture=earch,
            ) as sess_q:
                ev = sess_q.eval_teacher_forced(t_d)
            nll = float(ev["nll"])
            if aname == "A_qwen_dense_bf16":
                q_dense_nll[d_rec["doc_id"]] = nll
            per_doc.append({"doc_id": d_rec["doc_id"], "language": d_rec["language"], "nll": round(nll, 6), "delta_nll": round(nll - q_dense_nll[d_rec["doc_id"]], 6)})
        ci = _paired_bootstrap_ci([r["delta_nll"] for r in per_doc])
        q_all[aname] = {"arm": aname, "execution_architecture": earch, "speed": spd, "memory": mem, "clean_3doc_32k_nll": {"ci": ci, "per_doc": per_doc}}
        print(
            f"  [P4 QWEN3.5 32K] {aname:26s} | TPOT={spd['tpot_stats']['mean_ms']:.2f}ms | ΔNLL={ci['mean']:+.6f} worst={ci['worst']:+.6f} docs={[(r['language'], r['delta_nll']) for r in per_doc]} | Peak={mem['peak_allocated_mib']:.0f}",
            flush=True,
        )
    write_immutable_unit_json(out_dir, exp_id="p4_qwen35_exec_and_matched_cal", context_len="S32768", arm_id="all6arms", payload=q_all)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="runs/phase34_request_ah_20261225/h100_ah")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    write_immutable_unit_json(out_dir, exp_id="request_ah_gpu_meta", context_len="all", arm_id="env", payload={
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "cuda": str(torch.version.cuda),
        "start_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    run_gemma4_ah(out_dir, dev)
    run_qwen35_ah(out_dir, dev)
    print(f"\nALL REQUEST AH H100 CAMPAIGN UNITS COMPLETE in {(time.perf_counter()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
