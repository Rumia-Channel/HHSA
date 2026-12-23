import gc, json, time, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.confidence_adaptive_k import compute_learned_confidence_signals, evaluate_uncertainty_error_correlation
from hhsa.core.grouped_head_selection import grouped_head_rerank_and_attend
from hhsa.core.indexer_curriculum import build_indexer_from_verified_checkpoint, compute_backbone_fingerprint
from hhsa.core.indexer_guards import dump_strict_json, save_verified_indexer_checkpoint
from hhsa.core.long_context_curriculum import CurriculumStageSpec, run_progressive_long_context_curriculum
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend, select_universal_adapter
from hhsa.eval.formal_benchmark_harness import paired_speedup_bootstrap_ci
from hhsa.eval.multilingual_screening import assert_stratified_language_balance, select_stratified_multilingual_records
from hhsa.eval.quality_bottleneck_decomposition import diagnose_single_query_layer_decomposition
from hhsa.kernels.accelerated_hierarchical_decode import score_int8_block_indexer_fast
from hhsa.kernels.triton_d512_kivi_shared_kv import apply_proportional_rope
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_phase_d_h100_campaign import _clean_bench_arm_exact_restore
from hhsa.research.run_phase_e_h100_campaign import _wide_k_quality_sweep_with_snapshot_reuse

class _SpyBackend:
    def __init__(self, inner, fl_set, cap_dict):
        self.inner = inner
        self.fl_set = fl_set
        self.cap_dict = cap_dict
    def __call__(self, inp, *a, **kw):
        if int(inp.query.shape[2]) == 1 and int(inp.layer_idx) in self.fl_set:
            self.cap_dict[int(inp.layer_idx)] = (
                inp.query.detach().clone(),
                inp.hidden_states.detach().clone(),
                inp.k_norm_weight.detach().clone() if inp.k_norm_weight is not None else None,
                float(inp.scaling),
            )
        return self.inner(inp, *a, **kw)
    def __getattr__(self, name):
        return getattr(self.inner, name)

t0 = time.perf_counter()
dev = torch.device("cuda:0")
out_dir = Path("/root/phase_e_out")
g_repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
g_rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"

print("[SPRINT] Loading Gemma 4 12B Unified...", flush=True)
model = AutoModelForImageTextToText.from_pretrained(g_repo, revision=g_rev, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev}).eval()
tok = AutoTokenizer.from_pretrained(g_repo, revision=g_rev)
prof = discover_architecture(model)
ad = Gemma4Adapter()
fl = prof.full_attention_layers
fp = compute_backbone_fingerprint(prof)
ckpt0 = out_dir / "gemma4_stage0_2k_indexer.pt"
idx0, _ = build_indexer_from_verified_checkpoint(ckpt0, expected_backbone_fingerprint=fp, expected_full_layers=fl, expected_hidden_size=prof.hidden_size, expected_block_size=4, device=dev)

dl3 = Path("/root/HHSA/data/dev_long_v3/dev_long_v3.jsonl.gz")
l_rows = select_stratified_multilingual_records(dl3, per_language_count=2, min_gemma4_tokens=65536, seed=42)
long_docs = [{"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": tok(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids.to(dev)} for r in l_rows]

# ===== STEP 1: E2 (12-Arm Oracle Decomposition) + E6 (Grouped Heads) + E8 (Uncertainty Corr) @ 32K EN + JA (~45s) =====
print("[S1-E2/E6/E8] Running 12-Arm Oracle Decomposition + Grouped Heads @ 32K on EN + JA...", flush=True)
e2_by_doc, e6_by_doc, e8_u, e8_e = {}, {}, [], []
for drec in long_docs[:2]:
    ids = drec["input_ids"][:, -32768:]
    pol_pf = _make_policy(prof, {l: 32800 for l in fl}, {l: "shared_proj_int8" for l in fl})
    sc = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer=pol_pf.kv_precision_by_layer, max_seq_len=32800, device=dev, dtype=torch.bfloat16)
    bk = UniversalSparseAttentionBackend(prof, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=32800, requested_scorer="learned_indexer", indexer_module=idx0, indexer_cache_precision="int8", rerank_mode="none", fast_decode_mode=False)
    bk.prefill_mode = "streaming_bounded_staging"
    br = UniversalHFCacheBridge(sc)
    cap_q = {}
    spy = _SpyBackend(bk, set(fl), cap_q)
    ad.install(model)
    try:
        ad.set_attention_backend(spy)
        with torch.no_grad():
            for st in range(0, 32767, 1024):
                _ = model(input_ids=ids[:, st:min(32767, st+1024)], use_cache=True, **{prof.cache_argument_name: br})
            _ = model(input_ids=ids[:, 32767:32768], use_cache=True, **{prof.cache_argument_name: br})
    finally:
        ad.uninstall(model)
    ic0 = next(iter(bk._inc_indexer_caches.values()))
    all_p = torch.arange(32768, device=dev, dtype=torch.long)
    le2, le6 = {}, {}
    for lid in sorted(set([fl[0], fl[len(fl)//2], fl[-1]])):
        if lid not in cap_q or lid not in bk._prefill_staging_kv:
            continue
        ql, hsl, knwl, scl = cap_q[lid]
        lp = next(x for x in prof.layers if x.layer_idx == lid)
        dl = int(lp.head_dim)
        sbuf = bk._prefill_staging_kv[lid]
        ch, sh = bk._get_rope_tables(dev, dl, float(lp.partial_rotary_factor or 0.25), float(lp.rope_theta or 1_000_000.0))
        pa = sc.gather_shared_p(lid, all_p).float()
        rm = torch.rsqrt(pa.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        vc = pa * rm
        kc = apply_proportional_rope(vc * knwl.float().view(1, 1, 1, dl), ch[:32768].view(1, 1, 32768, dl//2), sh[:32768].view(1, 1, 32768, dl//2))
        tks = min(32768, sbuf.length)
        kdl, vdl = sbuf.k_buf[:, :, :tks, :], sbuf.v_buf[:, :, :tks, :]
        kcl, vcl = kc[:, :, :tks, :], vc[:, :, :tks, :]
        qil = idx0.project_q(lid, hsl).float()
        blkl = score_int8_block_indexer_fast(ic0, lid, qil, use_triton=False)[: (tks+3)//4]
        decl = diagnose_single_query_layer_decomposition(q=ql, k_dense=kdl, v_dense=vdl, k_comp=kcl, v_comp=vcl, blk_scores_learned=blkl, scaling=scl, k_budget=512, block_size=4)
        decl_2048 = diagnose_single_query_layer_decomposition(q=ql, k_dense=kdl, v_dense=vdl, k_comp=kcl, v_comp=vcl, blk_scores_learned=blkl, scaling=scl, k_budget=2048, block_size=4)
        le2[str(lid)] = {"K_512": decl, "K_2048": decl_2048}
        cs = compute_learned_confidence_signals(blkl, block_size=4, k_floor=512)
        e8_u.append(cs.composite_uncertainty); e8_e.append(decl["arms"]["I_learned_H3_CK2"]["attn_output_rel_l2"])
        tb = torch.topk(blkl, k=min(int(blkl.numel()), 256)).indices
        rc = (tb.unsqueeze(-1)*4 + torch.arange(4, device=dev)).reshape(-1)
        cp = torch.unique(rc[rc < tks])
        vc_m = torch.ones((int(cp.numel()),), device=dev, dtype=torch.bool)
        pc_m = (cp < 4) | (cp >= tks - 16)
        le6[str(lid)] = {f"G{gn}": grouped_head_rerank_and_attend(q=ql, k_cand=kcl[:, :, cp, :], v_cand=vcl[:, :, cp, :], cand_pos=cp, valid_slot=vc_m, prot_slot=pc_m, scaling=scl, k_per_group=512, num_groups=gn, agg_mode="mean", k_full_dense=kdl, v_full_dense=vdl)[1] for gn in (1, 2, 4, 8)}
        print(f"  [E2 K=512] {drec['doc_id']} L{lid}: F_OrTok_mass={decl['arms']['F_oracle_token_attn_mass_diag']['attention_mass_retained']:.3f} | G_OrBlk_mass={decl['arms']['G_oracle_block_loo_diag']['attention_mass_retained']:.3f} | I_H3CK2_mass={decl['arms']['I_learned_H3_CK2']['attention_mass_retained']:.3f} | J_CK4={decl['arms']['J_learned_H3_CK4']['attention_mass_retained']:.3f} | L_OrCand+Rerank={decl['arms']['L_oracle_cand_plus_learned_rerank_diag']['attention_mass_retained']:.3f} | attr={decl['error_attribution_rel_l2']}", flush=True)
        print(f"  [E2 K=2048] {drec['doc_id']} L{lid}: F_OrTok={decl_2048['arms']['F_oracle_token_attn_mass_diag']['attention_mass_retained']:.3f} | I_H3CK2={decl_2048['arms']['I_learned_H3_CK2']['attention_mass_retained']:.3f} | L_OrCand={decl_2048['arms']['L_oracle_cand_plus_learned_rerank_diag']['attention_mass_retained']:.3f}", flush=True)
    bk.release_prefill_staging()
    del sc, bk, br, spy
    torch.cuda.empty_cache()
    e2_by_doc[drec["doc_id"]] = {"language": drec["language"], "layers": le2}
    e6_by_doc[drec["doc_id"]] = {"language": drec["language"], "layers": le6}

dump_strict_json(out_dir / "p3_e2_12arm_e6_heads_e8_REAL.json", {"phase_e2_12arm_decomposition": e2_by_doc, "phase_e6_grouped_heads": e6_by_doc, "phase_e8_corr": evaluate_uncertainty_error_correlation(e8_u, e8_e), "duration_s": round(time.perf_counter()-t0, 2)})
print(f"[S1-E2/E6/E8 SAVED at {time.perf_counter()-t0:.1f}s!]", flush=True)

# ===== STEP 2: Phase E5 Progressive Long-Context Curriculum (4K -> 8K -> 16K -> 32K, strictly cal_val!) (~3.5m) =====
print("[S2-E5] Training Progressive Long-Context Indexer Curriculum (4K -> 8K -> 16K -> 32K)...", flush=True)
idx_long, _ = build_indexer_from_verified_checkpoint(ckpt0, expected_backbone_fingerprint=fp, expected_full_layers=fl, expected_hidden_size=prof.hidden_size, expected_block_size=4, device=dev)
stages = (
    CurriculumStageSpec("stage1_4k", seq_len=4096, max_docs=9, num_sampled_queries=32, steps=80, lr=5e-4),
    CurriculumStageSpec("stage2_8k", seq_len=8192, max_docs=9, num_sampled_queries=32, steps=100, lr=3.5e-4),
    CurriculumStageSpec("stage3_16k", seq_len=16384, max_docs=8, num_sampled_queries=32, steps=120, lr=2.0e-4),
    CurriculumStageSpec("stage4_32k", seq_len=32768, max_docs=6, num_sampled_queries=32, steps=100, lr=1.2e-4),
)
curr_rep = run_progressive_long_context_curriculum(
    model=model, adapter=ad, profile=prof, tokenizer=tok, indexer=idx_long,
    train_corpus_paths=[Path("/root/HHSA/data/train_corpus_v3/train_fit.jsonl.gz"), Path("/root/HHSA/data/train_corpus_v3_1/train_fit_v3_1_long.jsonl.gz")],
    cal_val_path=Path("/root/HHSA/data/train_corpus_v3/cal_val.jsonl.gz"),
    work_dir=out_dir / "e5_curr_cache", stages=stages, seed=42, device=dev,
)
ckpt_long = out_dir / "phase_e_gemma4_long_curriculum_indexer.pt"
save_verified_indexer_checkpoint(ckpt_long, idx_long, backbone_fingerprint=fp, full_attention_layers=fl, hidden_size=prof.hidden_size, d_idx=128, block_size=4, train_metrics={"cal_val_kl": curr_rep["stages"][-1].get("cal_val_kl", 0.5)})
dump_strict_json(out_dir / "p4_e5_curriculum_REAL.json", curr_rep)
print(f"[S2-E5 SAVED at {time.perf_counter()-t0:.1f}s!]", flush=True)

# ===== STEP 3: Phase E5 Quality Recovery Verification on 32K & 64K EN 2 + JA 2 (K=512, 2048, 4096, 8192) =====
print("[S3-E5] Evaluating Long-Context Curriculum Indexer on 32K & 64K EN 2 + JA 2...", flush=True)
for sl in (32768, 65536):
    qs = _wide_k_quality_sweep_with_snapshot_reuse(model=model, adapter=ad, profile=prof, indexer=idx_long, docs=long_docs, seq_len=sl, k_grid=(512, 2048, 4096, 8192), eval_tokens=128, kv_mode="shared_proj_int8", chunk_size=1024, device=dev, label="E5_CURRIC", seed=42)
    dump_strict_json(out_dir / f"p5_curriculum_quality_{sl}_REAL.json", qs)
    for kv in ("K_512", "K_2048", "K_4096", "K_8192"):
        ci = qs[kv]["overall_paired_bootstrap_95ci"]
        print(f"  [S3 SUMMARY] S={sl} {kv}: mean={qs[kv]['overall_mean_delta_nll']:+.5f} CI95=[{ci['ci_low']:+.5f}, {ci['ci_high']:+.5f}] worst={qs[kv]['worst_doc_delta_nll']:+.5f} STRICT_003_PASS={qs[kv]['overall_mean_delta_nll']<=0.03 and ci['ci_high']<=0.03}", flush=True)
print(f"[SPRINT COMPLETE AT {time.perf_counter()-t0:.1f}s!!]", flush=True)
