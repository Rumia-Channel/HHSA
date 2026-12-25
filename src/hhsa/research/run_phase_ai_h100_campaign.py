"""Request AI — Conditional Single-H100 GPU Campaign (Priorities 1, 2, 3; Active Target <= $2.40).

Atomic immutable per-unit JSONs + append-only `manifest_ledger.jsonl`:
  - Priority 1 (P0-2.1/2.2/2.3 + Track A + Track B):
      * Live CUDA parity & PTX inspection proving `COMPUTE_R1=False` physically compiles out R1 query loads/FMAs!
      * Live CUDA parity of `B2b` (genuine block-ID gather-only) & `B3b` (genuine block-ID Hopper BF16 `tl.dot`!).
      * Whole-Model CUDA Graph Execution Lower-Bound Ladder at `32K` AND `64K` (`B = 1`, `gen128/r5/w3`, `det128`):
        `A0` Dense, `A1` Global-Attn Bypass (exact floor!), `A2` Precomputed Sel, `A3` Pre-Reconstructed KV,
        `A5` B0, `A6` B1 ref (NOW AT 64K!), `A7` B1b TRUE no-R1, `A8` B2b genuine block-ID, `A9` B3b `tl.dot` K2K,
        `A10` B3b `tl.dot` C4K + P0-2.3 measured effective budget counters!
  - Priority 2 (Track D Direct Causal Interventions + `B1b/B2b/B3b` Clean 6-Doc `32K` `ΔNLL`):
      * Direct causal interventions `D0..D9` on exact AF `S32768_near_id_late` (`VAL_43272`) with architecture-relative
        first/final global-layer Dense & Learned exceptions + ALL 3 evidence blocks `[6948, 6949, 6950]` trace!
      * Clean 6-doc `32K` `ΔNLL` verification for `B1b`, `B2b`, and `B3b_C4K`.
  - Priority 3 (Track E — Genuine Whole-Model Multi-Request Batched `Gemma 4 12B`, `B = 2` & `B = 4` at `16K` & `32K`!):
      * Distinct real EN/JA/Code `dev` documents, heterogeneous lengths, Whole-Model CUDA Graph, element-by-element
        `B=1` parity check, and apples-to-apples Batched Dense BF16 vs Batched HHSA INT8 throughput & VRAM!
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.artifact_store import write_immutable_unit_json
from hhsa.core.batched_whole_model_runner import BatchedWholeModelHHSASession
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
from hhsa.kernels.accelerated_hierarchical_decode import (
    _triton_kivi_int8_fused_gather_norm_rope_r1_kernel,
)
from hhsa.kernels.fused_direct_block_attention import (
    fused_b3b_tensorcore_block_id_splitkv_attention,
    fused_kivi_int8_selected_splitkv_attention,
    genuine_block_id_gather_no_r1,
    measure_actual_effective_budget,
)
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    build_proportional_rope_cos_sin,
)
from hhsa.research.run_phase_aa_h100_campaign import GEMMA4_REPO, GEMMA4_REV
from hhsa.research.run_phase_af_h100_campaign import _build_csa2_topology, _paired_bootstrap_ci
from hhsa.research.run_phase_ag_h100_campaign import _capture_qk_for_doc, _load_independent_cal_docs
from hhsa.research.run_phase_ah_h100_campaign import _fit_matched_proj


def _verify_ptx_no_r1_and_b2b_b3b_cuda_parity(dev: torch.device) -> dict[str, Any]:
    """P0-2.1 & P0-2.2: Verify CUDA numerical parity of B1b, B2b, B3b AND inspect compiled Triton PTX for COMPUTE_R1=True vs False!"""
    torch.manual_seed(2026)
    hkv, hq, d, s_len = 1, 16, 512, 2048
    cfg_k = KiviSharedKVConfig(h_kv=hkv, head_dim=d, bits=8, group_size=32, sink_tokens=16, recent_window=64)
    scache = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=4096, config=cfg_k, device=dev, dtype=torch.bfloat16)
    scache.append_shared_proj_chunk(torch.randn((1, hkv, s_len, d), device=dev, dtype=torch.bfloat16))
    q = torch.randn((1, hq, 1, d), device=dev, dtype=torch.bfloat16)
    knw = torch.randn((d,), device=dev, dtype=torch.float32)
    cos_h, sin_h = build_proportional_rope_cos_sin(4096, d, partial_rotary_factor=0.25, theta=1_000_000.0, device=dev)
    dev_pos = torch.tensor([s_len - 1], device=dev, dtype=torch.long)
    top_cb = torch.arange(0, 512, 2, device=dev, dtype=torch.long)  # 256 blocks -> 1024 + 4 + 16 = 1044 slots!
    r, sink_n, rec_n = 4, 4, 16

    # 1. Inspect compiled Triton PTX for COMPUTE_R1=True vs COMPUTE_R1=False!
    cand_pos = torch.arange(1024, device=dev, dtype=torch.long)
    k_o1 = torch.empty((1, hkv, 1024, d), device=dev, dtype=torch.bfloat16)
    v_o1 = torch.empty((1, hkv, 1024, d), device=dev, dtype=torch.bfloat16)
    r1_o = torch.empty((1024,), device=dev, dtype=torch.float32)
    k_o2 = torch.empty_like(k_o1); v_o2 = torch.empty_like(v_o1)
    qf = q[0, :, 0, :].float().contiguous()
    kw_common = dict(
        S_sink=16, G=32, max_groups=int(scache.max_groups), R_cap=int(scache.ring_cap),
        Hq=hq, Hkv=hkv, N_REP=hq // hkv, D=d, HALF_D=d // 2, scaling=float(d**-0.5),
    )
    compiled_r1 = _triton_kivi_int8_fused_gather_norm_rope_r1_kernel[(1024,)](
        scache.sink_p, scache.quant_p_q, scache.quant_p_scale, scache.ring_p,
        cand_pos, scache.quant_len_buf, knw, cos_h, sin_h, qf, k_o1, v_o1, r1_o, 1024,
        COMPUTE_R1=True, **kw_common,
    )
    compiled_no_r1 = _triton_kivi_int8_fused_gather_norm_rope_r1_kernel[(1024,)](
        scache.sink_p, scache.quant_p_q, scache.quant_p_scale, scache.ring_p,
        cand_pos, scache.quant_len_buf, knw, cos_h, sin_h, qf, k_o2, v_o2, r1_o, 1024,
        COMPUTE_R1=False, **kw_common,
    )
    ptx_r1 = compiled_r1.asm.get("ptx", "") if hasattr(compiled_r1, "asm") else ""
    ptx_no_r1 = compiled_no_r1.asm.get("ptx", "") if hasattr(compiled_no_r1, "asm") else ""
    ptx_audit = {
        "k_out_bit_exact": bool(torch.equal(k_o1, k_o2)),
        "v_out_bit_exact": bool(torch.equal(v_o1, v_o2)),
        "ptx_r1_lines": len(ptx_r1.splitlines()),
        "ptx_no_r1_lines": len(ptx_no_r1.splitlines()),
        "ptx_r1_ld_global_count": ptx_r1.count("ld.global"),
        "ptx_no_r1_ld_global_count": ptx_no_r1.count("ld.global"),
        "ptx_r1_fma_count": ptx_r1.count("fma.rn.f32"),
        "ptx_no_r1_fma_count": ptx_no_r1.count("fma.rn.f32"),
        "ptx_r1_st_global_count": ptx_r1.count("st.global"),
        "ptx_no_r1_st_global_count": ptx_no_r1.count("st.global"),
        "r1_physically_eliminated_in_ptx": bool(
            ptx_no_r1.count("ld.global") < ptx_r1.count("ld.global")
            and ptx_no_r1.count("fma.rn.f32") < ptx_r1.count("fma.rn.f32")
        ),
    }

    # 2. Verify B2b & B3b (Hopper BF16 Tensor-Core `tl.dot`!) CUDA numerical parity against exact PyTorch ref!
    tot = len(top_cb) * r + sink_n + rec_n
    kb_t = torch.empty((1, hkv, tot, d), device=dev, dtype=torch.bfloat16)
    vb_t = torch.empty((1, hkv, tot, d), device=dev, dtype=torch.bfloat16)
    val_t = torch.empty((tot,), device=dev, dtype=torch.uint8)
    kb_r = torch.empty_like(kb_t); vb_r = torch.empty_like(vb_t); val_r = torch.empty_like(val_t)
    k_g1, v_g1, vg1, used_b2b = genuine_block_id_gather_no_r1(
        scache_obj=scache, top_cb=top_cb, device_pos=dev_pos, k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h,
        block_size=r, sink_tokens=sink_n, recent_tokens=rec_n, k_out_buf=kb_t, v_out_buf=vb_t, valid_out_buf=val_t, use_triton=True,
    )
    k_g0, v_g0, vg0, _ = genuine_block_id_gather_no_r1(
        scache_obj=scache, top_cb=top_cb, device_pos=dev_pos, k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h,
        block_size=r, sink_tokens=sink_n, recent_tokens=rec_n, k_out_buf=kb_r, v_out_buf=vb_r, valid_out_buf=val_r, use_triton=False,
    )
    b2b_max_diff = float(max((k_g1.float() - k_g0.float()).abs().max().item(), (v_g1.float() - v_g0.float()).abs().max().item()))
    assert used_b2b and torch.equal(vg1, vg0) and b2b_max_diff <= 2e-2

    out_b3b_tc, used_b3b = fused_b3b_tensorcore_block_id_splitkv_attention(
        q=q, scache_obj=scache, top_cb=top_cb, device_pos=dev_pos, k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h,
        scaling=float(d**-0.5), block_size=r, sink_tokens=sink_n, recent_tokens=rec_n, p_splits=32, use_triton=True,
    )
    out_b3b_ref, _ = fused_b3b_tensorcore_block_id_splitkv_attention(
        q=q, scache_obj=scache, top_cb=top_cb, device_pos=dev_pos, k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h,
        scaling=float(d**-0.5), block_size=r, sink_tokens=sink_n, recent_tokens=rec_n, p_splits=32, use_triton=False,
    )
    b3b_max_diff = float((out_b3b_tc.float() - out_b3b_ref.float()).abs().max().item())
    b3b_mean_diff = float((out_b3b_tc.float() - out_b3b_ref.float()).abs().mean().item())
    assert used_b3b and b3b_max_diff <= 2e-2, f"B3b Tensor-Core parity failed: max_diff={b3b_max_diff}"

    # P0-2.3 exact measured effective budget check on this sample!
    c_raw = (top_cb.unsqueeze(-1) * r + torch.arange(r, device=dev).unsqueeze(0)).reshape(-1)
    c_pos = torch.cat([c_raw, torch.arange(sink_n, device=dev), torch.arange(s_len - rec_n, s_len, device=dev)]).clamp(0, s_len - 1)
    bud = measure_actual_effective_budget(cand_pos=c_pos, valid_slot=vg1, sink_tokens=sink_n, recent_tokens=rec_n, tk=s_len, selected_blocks=len(top_cb))
    return {
        "ptx_no_r1_audit": ptx_audit,
        "b2b_used_triton": used_b2b, "b2b_max_abs_diff": round(b2b_max_diff, 6),
        "b3b_used_tensorcore_triton": used_b3b, "b3b_max_abs_diff": round(b3b_max_diff, 6), "b3b_mean_abs_diff": round(b3b_mean_diff, 6),
        "sample_measured_effective_budget": bud,
    }


def _unit_path(out_dir: Path, exp_id: str, context_len: str, arm_id: str) -> Path:
    return out_dir / f"{exp_id}__S{context_len}__{arm_id}.json"


def _unit_done(out_dir: Path, exp_id: str, context_len: str, arm_id: str) -> dict[str, Any] | None:
    p = _unit_path(out_dir, exp_id, context_len, arm_id)
    if p.is_file():
        return json.loads(p.read_text())
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="runs/phase35_request_ai_20261225/h100_ai")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    if _unit_done(out_dir, "request_ai_gpu_meta", "all", "env") is None:
        write_immutable_unit_json(out_dir, exp_id="request_ai_gpu_meta", context_len="all", arm_id="env", payload={
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "cuda": str(torch.version.cuda),
            "start_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

    # 0. P0-2.1/2.2 PTX No-R1 Verification + B2b & B3b Tensor-Core CUDA Parity!
    if _unit_done(out_dir, "p0_ptx_no_r1_and_b2b_b3b_parity", "S2048", "gemma4_d512") is None:
        ptx_par = _verify_ptx_no_r1_and_b2b_b3b_cuda_parity(dev)
        print(f"=== P0-2.1/2.2 PTX & CUDA PARITY ===\n  PTX: {ptx_par['ptx_no_r1_audit']}\n  B2b_diff={ptx_par['b2b_max_abs_diff']} | B3b_TC_diff={ptx_par['b3b_max_abs_diff']} (mean={ptx_par['b3b_mean_abs_diff']})", flush=True)
        write_immutable_unit_json(out_dir, exp_id="p0_ptx_no_r1_and_b2b_b3b_parity", context_len="S2048", arm_id="gemma4_d512", payload=ptx_par)

    # Load Gemma 4 12B + verified indexer + clean 6 dev docs + matched cal8 P2c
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
    # Fit matched cal8 P2c projection (~3s!)
    cal_docs = _load_independent_cal_docs(tok, max_per_lang=3, seq_len=4096)[:8]
    cal_qk = [_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev), block_size=4) for cd in cal_docs]
    a_p2c_8, b_p2c_8, sha_p2c_8, _ = _fit_matched_proj(cal_qk, fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
    f4, m4 = _build_csa2_topology(fl, 4)

    # Load full 145K tokens of clean_6_docs[2] for 32K, 64K, and 128K!
    ids_long = clean_6_docs[2]["input_ids"]
    with gzip.open(dev_paths[0], "rt", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r.get("doc_id") == clean_6_docs[2]["doc_id"]:
                ids_long = tok(str(r["text"]), add_special_tokens=False).input_ids
                break

    # =========================================================================
    # GPU PRIORITY 1 — EXECUTION LOWER-BOUND LADDER (`A0..A10` @ `32K` & `64K`, + `A0/A1/A8/A9` @ `128K`!)
    # =========================================================================
    print("\n================ PRIORITY 1: WHOLE-MODEL EXECUTION LOWER-BOUND LADDER (32K, 64K, 128K) ================", flush=True)
    lb_arms = [
        ("A0_dense_splitkv_bf16",          None, None,                  "bf16",            262144, 2, {}, "none", None,    None,    "B0_hierarchical_r1",             "splitkv_effattn_graph", 0,  True),
        ("A1_diag_global_attn_bypass",     None, "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "diag_A1_global_attn_bypass",     "packed_q_masked",       32, True),
        ("A2_diag_precomputed_selection",  None, "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "diag_A2_precomputed_selection",  "packed_q_masked",       32, False),
        ("A3_diag_prereconstructed_kv",    None, "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "diag_A3_prereconstructed_kv_attn","packed_q_masked",      32, False),
        ("A5_B0_hier_r1_ref",              None, "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "B0_hierarchical_r1",             "packed_q_masked",       32, False),
        ("A6_B1_ref_unused_r1_C4K",        None, "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "B1_direct_candidate_attn",       "packed_q_masked",       32, False),
        ("A7_B1b_true_no_r1_C4K",          None, "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "B1b_true_no_r1_direct_candidate","packed_q_masked",       32, False),
        ("A8_B2b_genuine_block_id_C4K",    None, "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "B2b_genuine_block_id_direct",    "packed_q_masked",       32, True),
        ("A9_B3b_tensorcore_blkid_K2K",    None, "stat_block_key_mean", "shared_proj_int8",2048,   1, f4, m4,     a_p2c_8, b_p2c_8, "B3b_tensorcore_block_id_triton", "packed_q_masked",       32, True),
        ("A10_B3b_tensorcore_blkid_C4K",   None, "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2c_8, b_p2c_8, "B3b_tensorcore_block_id_triton", "packed_q_masked",       32, True),
    ]
    lb_results: dict[str, dict[str, Any]] = {"32768": {}, "65536": {}, "131072": {}}
    for s_ctx in (32768, 65536, 131072):
        p_t = torch.tensor([ids_long[:s_ctx]], dtype=torch.long, device=dev)
        for nm, idx_m, sc_m, kvm, kb, cm, f2l, sm, aq, bk_p, earch, dv, p32, do128 in lb_arms:
            if s_ctx == 131072 and not do128:
                continue
            prev = _unit_done(out_dir, "p1_lower_bound_ladder", f"S{s_ctx}", nm)
            if prev is not None:
                lb_results[str(s_ctx)][nm] = prev
                print(f"  [P1 S={s_ctx:6d}] {nm:30s} | RESUMED_FROM_DISK TPOT={prev['speed']['tpot_stats']['mean_ms']:.3f}ms", flush=True)
                continue
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=idx_m, prompt_ids=p_t,
                k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=cm,
                graph_mode="whole_model_cuda_graph", max_new_tokens=160, dense_graph_variant=dv, sparse_splitkv_splits=p32,
                follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                requested_scorer=sc_m, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
                execution_architecture=earch,
            ) as sess:
                spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                mem = collect_authoritative_session_memory_mib(
                    static_cache=sess.sc, backend=sess.bk, indexer=idx_m, device=dev,
                    allocator_reserved_delta_mib=round(float(sess.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                    cuda_graph_private_pool_mib="NOT_MEASURED",
                )
            cap_led = spd["capture_kernel_invocation_ledger"]
            tpot_m = float(spd["tpot_stats"]["mean_ms"])
            rec = {"arm": nm, "context_len": s_ctx, "execution_architecture": earch, "speed": spd, "memory": mem}
            lb_results[str(s_ctx)][nm] = rec
            print(
                f"  [P1 S={s_ctx:6d}] {nm:30s} | TPOT={tpot_m:.3f}ms det128={spd['exact_reset_token_determinism_all_trials']} "
                f"| R1_cap={cap_led.get('r1_score_computations',0)} NoR1_cap={cap_led.get('triton_kivi_int8_gather_only_no_r1_calls',0)} B2b_cap={cap_led.get('triton_b2b_direct_block_id_gather_calls',0)} B3bTC_cap={cap_led.get('triton_b3b_tensorcore_block_id_attn_calls',0)} "
                f"| KV={mem['total_kv_mib']:.1f} Peak={mem['peak_allocated_mib']:.0f}",
                flush=True,
            )
            write_immutable_unit_json(out_dir, exp_id="p1_lower_bound_ladder", context_len=f"S{s_ctx}", arm_id=nm, payload=rec)
    if _unit_done(out_dir, "p1_lower_bound_summary", "32K_64K_128K", "all") is None:
        write_immutable_unit_json(out_dir, exp_id="p1_lower_bound_summary", context_len="32K_64K_128K", arm_id="all", payload=lb_results)

    # =========================================================================
    # GPU PRIORITY 2 — DIRECT CAUSAL INTERVENTIONS ON `VAL_43272` (`D0..D9`) + CLEAN 6-DOC `32K` NLL FOR `B1b/B2b/B3b`!
    # =========================================================================
    print("\n================ PRIORITY 2: DIRECT CAUSAL INTERVENTIONS ON VAL_43272 + B1b/B2b/B3b 6-DOC 32K NLL ================", flush=True)
    filler_texts = [tok.decode(d_rec["input_ids"][:18000], skip_special_tokens=True) for d_rec in clean_6_docs[:2]]
    af_tasks = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=filler_texts, target_lengths=(4096, 16384, 32768), seed=2026, use_task_local_seed=False)
    fail_task = [t for t in af_tasks if t["task_id"] == "S32768_near_id_late"][0]
    fail_ids = torch.tensor([fail_task["input_ids"]], dtype=torch.long, device=dev)
    ev_span = find_exact_evidence_span_via_offsets(tok, fail_task["prompt_text"], "VAL_43272", block_size=4)

    # Trace ALL 3 evidence blocks [6948, 6949, 6950] under ACTUAL CSA2 leader-follower mapping!
    fq_m, fk_m = _capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=fail_ids, block_size=4)
    all3_trace = {}
    for l in fl:
        ldr_actual = f4.get(l, l)  # ACTUAL CSA2 leader supplying coarse candidates to layer l!
        ql, kl = fq_m[ldr_actual][-1].double(), fk_m[ldr_actual].double()
        sc_p2 = (kl @ b_p2c_8[ldr_actual].cpu().double()) @ (ql @ a_p2c_8[ldr_actual].cpu().double())
        all3_trace[str(l)] = {
            "actual_csa2_leader": ldr_actual,
            "evidence_block_ranks": {
                str(eb): {"rank_1based": int((sc_p2 > sc_p2[min(eb, len(sc_p2)-1)]).sum().item()) + 1, "in_top_C1024": bool(int((sc_p2 > sc_p2[min(eb, len(sc_p2)-1)]).sum().item()) + 1 <= 1024)}
                for eb in ev_span["block_ids"]
            },
        }

    first_g, last_g = int(fl[0]), int(fl[-1])  # Architecture-relative (NEVER hardcoded!)
    d_interventions = [
        ("D0_dense_bf16",              None,    None,                  "bf16",            131072, {}, "none", set(),            set(),            "B0_hierarchical_r1",          "splitkv_effattn_graph", 0),
        ("D2_learned_4L_ref",          indexer, "learned_indexer",     "shared_proj_int8",2048,   f4, m4,     set(),            set(),            "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D3_P2c_cal8_4L_ref",         None,    "stat_block_key_mean", "shared_proj_int8",2048,   f4, m4,     set(),            set(),            "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D4_P2c_plus_first_Dense",    None,    "stat_block_key_mean", "shared_proj_int8",2048,   f4, m4,     {first_g},        set(),            "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D5_P2c_plus_last_Dense",     None,    "stat_block_key_mean", "shared_proj_int8",2048,   f4, m4,     {last_g},         set(),            "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D6_P2c_plus_first_last_Dns", None,    "stat_block_key_mean", "shared_proj_int8",2048,   f4, m4,     {first_g, last_g},set(),            "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D7_P2c_plus_first_Learned",  indexer, "stat_block_key_mean", "shared_proj_int8",2048,   f4, m4,     set(),            {first_g},        "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D8_P2c_plus_last_Learned",   indexer, "stat_block_key_mean", "shared_proj_int8",2048,   f4, m4,     set(),            {last_g},         "B0_hierarchical_r1",          "packed_q_masked",       32),
        ("D9_P2c_8L_indep_no_sharing", None,    "stat_block_key_mean", "shared_proj_int8",2048,   {}, "none", set(),            set(),            "B0_hierarchical_r1",          "packed_q_masked",       32),
    ]
    d_rows = []
    for nm, idx_m, sc_m, kvm, kb, f2l, sm, dexc, lexc, earch, dv, p32 in d_interventions:
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=prof, indexer=idx_m, prompt_ids=fail_ids,
            k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=2,
            graph_mode="whole_model_cuda_graph", max_new_tokens=48, dense_graph_variant=dv, sparse_splitkv_splits=p32,
            follower_to_leader=f2l, cross_layer_sharing_mode=sm,
            requested_scorer=sc_m, stat_key_proj_by_layer=(b_p2c_8 if sc_m == "stat_block_key_mean" else None),
            stat_query_proj_by_layer=(a_p2c_8 if sc_m == "stat_block_key_mean" else None),
            execution_architecture=earch, dense_exception_layers=dexc, learned_exception_layers=lexc,
        ) as sess:
            g = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
        txt = tok.decode(g["generated_token_ids"], skip_special_tokens=True)
        sc = score_strict_retrieval_response(expected=fail_task["expected_answer"], generated_text=txt, category=fail_task["category"], distractor_values=fail_task["distractor_values"])
        d_rows.append({"intervention": nm, "generated": txt, "strict_em": sc["strict_full_response_em"], "dist": sc["distractor_capture"]})
        print(f"  [TRACK D CAUSAL {nm:28s}] gen={txt!r} strictEM={sc['strict_full_response_em']}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="p2_track_d_causal_layer_exceptions", context_len="S32768", arm_id="D0_to_D9", payload={
        "evidence_offset_span": ev_span, "all3_evidence_blocks_csa2_trace": all3_trace, "interventions": d_rows,
    })

    # Clean 6-doc 32K ΔNLL verification for B1b, B2b, and B3b_C4K (exact same clean_6_docs!)
    nll_arms = [
        ("A0_dense_bf16",               None, "bf16",            131072, 2, {}, "none", None,    None,    "B0_hierarchical_r1",             "splitkv_effattn_graph", 0),
        ("A7_B1b_true_no_r1_C4K",       "stat_block_key_mean", "shared_proj_int8", 2048, 2, f4, m4, a_p2c_8, b_p2c_8, "B1b_true_no_r1_direct_candidate", "packed_q_masked", 32),
        ("A8_B2b_genuine_block_id_C4K", "stat_block_key_mean", "shared_proj_int8", 2048, 2, f4, m4, a_p2c_8, b_p2c_8, "B2b_genuine_block_id_direct",     "packed_q_masked", 32),
        ("A10_B3b_tensorcore_C4K",      "stat_block_key_mean", "shared_proj_int8", 2048, 2, f4, m4, a_p2c_8, b_p2c_8, "B3b_tensorcore_block_id_triton",  "packed_q_masked", 32),
    ]
    dn_map: dict[str, float] = {}
    nll_sum = {}
    for nm, sc_m, kvm, kb, cm, f2l, sm, aq, bk_p, earch, dv, p32 in nll_arms:
        pd = []
        for d_rec in clean_6_docs:
            ids = d_rec["input_ids"]
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=torch.tensor([ids[:32768]], dtype=torch.long, device=dev),
                k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=cm,
                graph_mode="whole_model_cuda_graph", max_new_tokens=160, dense_graph_variant=dv, sparse_splitkv_splits=p32,
                follower_to_leader=f2l, cross_layer_sharing_mode=sm, requested_scorer=sc_m,
                stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq, execution_architecture=earch,
            ) as sess:
                ev = sess.eval_teacher_forced(torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev))
            nll = float(ev["nll"])
            if nm == "A0_dense_bf16":
                dn_map[d_rec["doc_id"]] = nll
            pd.append({"doc_id": d_rec["doc_id"], "language": d_rec["language"], "nll": round(nll, 6), "delta_nll": round(nll - dn_map[d_rec["doc_id"]], 6)})
        deltas = [r["delta_nll"] for r in pd]
        lodo = [r["delta_nll"] for r in pd if r["doc_id"] != "v4_45d6fc8bb13ca3e00a0a23c6"]
        ci, ci_l = _paired_bootstrap_ci(deltas), _paired_bootstrap_ci(lodo)
        nll_sum[nm] = {"all6_ci": ci, "lodo_ci": ci_l, "per_doc": pd}
        print(f"  [P2 CLEAN 6-DOC NLL] {nm:28s} | All6={ci['mean']:+.4f} CI_hi={ci['ci95_hi']:+.4f} | LODO={ci_l['mean']:+.4f} worst={ci['worst']:+.4f}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="p2_b1b_b2b_b3b_6doc_32k_nll", context_len="S32768", arm_id="4arms", payload=nll_sum)

    # =========================================================================
    # GPU PRIORITY 3 — GENUINE WHOLE-MODEL MULTI-REQUEST BATCHED `Gemma 4 12B` (`B = 1, 2, 4` @ `16K` & `32K`!)
    # =========================================================================
    print("\n================ PRIORITY 3: GENUINE WHOLE-MODEL MULTI-REQUEST BATCHED GEMMA 4 12B (B=1, 2, 4) ================", flush=True)
    batch_results = []
    # Distinct EN, JA, Code documents with genuinely heterogeneous non-aligned prompt lengths!
    for base_len in (16384, 32768):
        for B in (1, 2, 4):
            # Heterogeneous distinct lengths around `base_len` (e.g. -17, +0, -53, -9 -> non-block-aligned!)
            offs = [0, -17, -53, -9][:B]
            b_prompts = [clean_6_docs[i]["input_ids"][: base_len + offs[i]] for i in range(B)]
            b_langs = [clean_6_docs[i]["language"] for i in range(B)]
            for mode in ("dense_bf16", "hhsa_int8"):
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
                with BatchedWholeModelHHSASession(
                    model=model, adapter=adapter, profile=prof, prompts_ids=b_prompts,
                    mode=mode, k_budget=2048, candidate_multiplier=2.0, block_size=4,  # type: ignore[arg-type]
                    follower_to_leader=f4, a_query_proj=a_p2c_8, b_key_proj=b_p2c_8,
                    direct_candidate_attn=True, max_new_tokens=160, prefill_chunk_size=2048, use_cuda_graph=True,
                ) as bsess:
                    br = bsess.bench_batched_decode(decode_steps=128, warmup_trials=3, repeat_trials=5)
                    pk_alloc = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1)
                    pk_res = round(torch.cuda.max_memory_reserved(dev) / (1024**2), 1)
                row = {
                    "base_context_len": base_len, "batch_size": B, "languages": b_langs,
                    "prompt_lengths": [len(p) for p in b_prompts], "mode": mode,
                    "peak_allocated_mib": pk_alloc, "peak_reserved_mib": pk_res, **br,
                }
                batch_results.append(row)
                print(
                    f"  [P3 WHOLE-MODEL BATCH S={base_len} B={B} {mode:10s}] graph={br['graph_captured']} det={br['deterministic_all_trials']} "
                    f"| TPOT/req={br['per_request_tpot_mean_ms']:.3f}ms | Agg={br['aggregate_decode_tok_per_s']:.1f} tok/s "
                    f"| KV={br['memory']['total_kv_mib']:.1f} ({br['memory']['kv_mib_per_request']:.1f}/req) Idx={br['memory']['indexer_state_mib']:.1f} | Peak={pk_alloc:.0f} MiB",
                    flush=True,
                )
                write_immutable_unit_json(out_dir, exp_id="p3_whole_model_batched", context_len=f"S{base_len}", arm_id=f"B{B}_{mode}", payload={k: v for k, v in row.items() if k != "generated_tokens_trial0"})

    # Verify element-by-element token parity for B=2 vs standalone B=1 at S=16384 (slot 0)!
    b1_h = [r for r in batch_results if r["base_context_len"] == 16384 and r["batch_size"] == 1 and r["mode"] == "hhsa_int8"][0]["generated_tokens_trial0"][0]
    b2_h0 = [r for r in batch_results if r["base_context_len"] == 16384 and r["batch_size"] == 2 and r["mode"] == "hhsa_int8"][0]["generated_tokens_trial0"][0]
    b4_h0 = [r for r in batch_results if r["base_context_len"] == 16384 and r["batch_size"] == 4 and r["mode"] == "hhsa_int8"][0]["generated_tokens_trial0"][0]
    par_16k = {
        "slot0_B2_vs_B1_exact_128_tokens": bool(b1_h == b2_h0),
        "slot0_B4_vs_B1_exact_128_tokens": bool(b1_h == b4_h0),
        "slot0_B2_first_mismatch_step": next((i for i, (x, y) in enumerate(zip(b1_h, b2_h0)) if x != y), None),
        "slot0_B4_first_mismatch_step": next((i for i, (x, y) in enumerate(zip(b1_h, b4_h0)) if x != y), None),
    }
    print(f"  [P3 WHOLE-MODEL BATCH PARITY S=16384]: {par_16k}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="p3_whole_model_batched_summary", context_len="16K_32K", arm_id="B1_2_4", payload={
        "slot0_parity_vs_B1": par_16k,
        "rows": [{k: v for k, v in r.items() if k != "generated_tokens_trial0"} for r in batch_results],
    })
    print(f"\nALL REQUEST AI H100 CAMPAIGN UNITS COMPLETE in {(time.perf_counter()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
