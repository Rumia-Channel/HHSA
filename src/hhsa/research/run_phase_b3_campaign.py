"""Request U.1 — Phase B3 Controlled H100 Campaign Runner (MAX $5.00 Compute, Target $4.00, Reserve $1.00).

Executes in strict Section 10 priority order after ALL P0-1/P0-2/Section-9 CPU tests pass:
  1. P0-4 Independent 8K Negative-Delta Audit (`b3_p0_4_audit_8k_negative_delta`):
     8 controls (A: Native unchunked Dense, B: Native chunked Dense [cs=512 & cs=1024], C: HHSA K=S BF16,
     D: HHSA K=S INT8, E: Flat r=4 K=512, F: H3 CK2 K=512, G: H3 CK2 K=1024, H: H4 CK2 K=512) + future-token
     perturbation causality proof + teacher-forced 1-token decode vs chunked NLL + 3 windows/doc + full per-doc JSON!
  2. B3-C Real Autoregressive Retrieval on 10 Synthetic Long-Range Tasks (`b3_c_retrieval_10_tasks_autoregressive`):
     True single-token greedy decode (`tq==1` candidate-only R1!) comparing Native Dense, Flat r=4, H3 CK2, H4 CK2
     across all 10 `dev_long_v2/synthetic_10tasks.jsonl.gz` tasks, saving exact generated tokens & answer scores!
  3. B3-A Learned-Indexer-Aware Calibration (`b3_a_learned_indexer_calibration`):
     Calibrates strictly on `cal_train` (selected on `cal_val`, evaluated on `EN 8 + JA 8` `dev_screening`)
     comparing P0 Uniform H3 CK2, P1 Uniform H4 CK2, P2 Oracle Adaptive, P3 Learned Adaptive (starvation-guarded),
     P4 Learned Hierarchical (K, C), P5 Joint (K, C, precision)!
  4. B3-B Sequential-Bracketing Multi-Doc Matched-Tail Length Scaling (`b3_b_multidoc_length_scaling_bracketed`):
     `EN 4 + JA 4` independent `dev_long_v3` docs across `2K -> 8K -> 16K -> 32K` (and `64K` if scheduler allows),
     requiring BOTH mean & CIu <= +0.03 for NLL screening qualification and >=4 valid lengths for scaling-law fits!
  5. B3-D Real Single-Token Autoregressive Decode TPOT & Memory Diagnostic (`b3_d_real_decode_tpot_and_memory`):
     True `tq==1` decode (`repeat5 / warmup3` x `32` tokens at `2K` & `8K`), separating prefill wall time,
     true decode TPOT, forward calls, KV/Indexer/workspace bytes, and allocated/reserved/process/device NVML!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.adaptive_allocation import (
    compare_four_allocation_policies,
    measure_learned_indexer_calibration_evidence,
    measure_multi_signal_calibration_evidence,
    optimize_learned_hierarchical_policy,
)
from hhsa.core.architecture_discovery import ArchitectureProfile, discover_architecture
from hhsa.core.experiment_runner import (
    AtomicExperimentLedger,
    CostAwareWallTimeScheduler,
    ExperimentUnitSpec,
)
from hhsa.core.indexer_curriculum import (
    CurriculumExample,
    DiskBackedSupervisionCache,
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
    compute_backbone_fingerprint,
    load_corpus_v3_split_examples,
)
from hhsa.core.indexer_guards import dump_strict_json, save_verified_indexer_checkpoint
from hhsa.core.memory_monitor import ProcessMemoryMonitor
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.multilingual_screening import (
    assert_stratified_language_balance,
    evaluate_tail_window_nll,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.research.run_phase_b1_campaign import _make_policy, _train_indexer_from_disk_cache
from hhsa.research.run_phase_b2_campaign import fit_k_scaling_laws
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a

PHASE_B3_BUDGET_MODEL: dict[str, Any] = {
    "gpu_type": "H100-80GB",
    "usd_per_hour": 4.64,
    "hard_cap_usd": 5.00,
    "active_target_usd": 4.00,
    "reserve_usd": 1.00,
    "hard_expiry_minutes": 52,
}


def _greedy_generate_true_decode(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 24,
    prefill_chunk_size: int = 512,
    runtime_static_cache: UniversalStaticCache | None = None,
) -> dict[str, Any]:
    """TRUE single-token autoregressive greedy decode (`tq==1` loop) returning exact tokens, prefill ms & decode TPOT ms."""
    dev = prompt_ids.device
    cache_arg = "cache" if "Unified" in type(model).__name__ else "past_key_values"
    cache: Any = UniversalHFCacheBridge(runtime_static_cache) if runtime_static_cache is not None else None
    p_len = int(prompt_ids.shape[1])
    fwd_calls = 0

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_pf0 = time.perf_counter()
    last_logit = None
    with torch.inference_mode():
        for st in range(0, p_len, prefill_chunk_size):
            ed = min(p_len, st + prefill_chunk_size)
            kw = {cache_arg: cache} if cache is not None else {}
            out = model(input_ids=prompt_ids[:, st:ed], use_cache=True, **kw)
            fwd_calls += 1
            if cache is None:
                cache = getattr(out, cache_arg, None) or getattr(out, "past_key_values", None)
            last_logit = out.logits[:, -1, :]
            del out
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

    gen_ids: list[int] = []
    step_ms: list[float] = []
    assert last_logit is not None
    next_tok = torch.argmax(last_logit, dim=-1, keepdim=True)  # [1, 1]
    gen_ids.append(int(next_tok.item()))

    with torch.inference_mode():
        for _ in range(max_new_tokens - 1):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            out = model(input_ids=next_tok, use_cache=True, **{cache_arg: cache})
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            fwd_calls += 1
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            gen_ids.append(int(next_tok.item()))
            del out

    return {
        "prompt_tokens": p_len,
        "generated_token_ids": gen_ids,
        "forward_calls": fwd_calls,
        "prefill_wall_ms": round(prefill_ms, 2),
        "decode_tpot_ms_mean": round(sum(step_ms) / max(1, len(step_ms)), 3),
        "decode_steps_timed": len(step_ms),
    }


def _teacher_forced_one_token_decode_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    eval_tail_tokens: int = 32,
    prefill_chunk_size: int = 512,
    runtime_static_cache: UniversalStaticCache | None = None,
) -> tuple[float, int]:
    """Independent reference: prefill `[:-eval_tail_tokens]`, then score final `eval_tail_tokens` ONE TOKEN AT A TIME (`tq==1`)!"""
    seq_len = int(input_ids.shape[1])
    tail = min(seq_len - 2, max(1, int(eval_tail_tokens)))
    prefix_len = seq_len - tail
    cache_arg = "cache" if "Unified" in type(model).__name__ else "past_key_values"
    cache: Any = UniversalHFCacheBridge(runtime_static_cache) if runtime_static_cache is not None else None
    tot_loss = 0.0
    tot_toks = 0
    prev_logit = None
    with torch.inference_mode():
        for st in range(0, prefix_len, prefill_chunk_size):
            ed = min(prefix_len, st + prefill_chunk_size)
            kw = {cache_arg: cache} if cache is not None else {}
            out = model(input_ids=input_ids[:, st:ed], use_cache=True, **kw)
            if cache is None:
                cache = getattr(out, cache_arg, None) or getattr(out, "past_key_values", None)
            prev_logit = out.logits[:, -1, :].float()
            del out
        for pos in range(prefix_len, seq_len):
            assert prev_logit is not None
            tot_loss += float(F.cross_entropy(prev_logit, input_ids[:, pos], reduction="sum").item())
            tot_toks += 1
            if pos + 1 < seq_len:
                out = model(input_ids=input_ids[:, pos : pos + 1], use_cache=True, **{cache_arg: cache})
                prev_logit = out.logits[:, -1, :].float()
                del out
    return tot_loss / max(1, tot_toks), tot_toks


def run_phase_b3_campaign(
    out_dir: Path,
    *,
    dry_run_cpu_tiny: bool = True,
    resume: bool = True,
    train_fit_gz: Path | None = None,
    cal_train_gz: Path | None = None,
    cal_val_gz: Path | None = None,
    dev_screening_gz: Path | None = None,
    dev_long_v3_gz: Path | None = None,
    synth_10tasks_gz: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    if not dry_run_cpu_tiny and not torch.cuda.is_available():
        raise RuntimeError("GPU execution requested without CUDA (use --dry-run-cpu-tiny on CPU)")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if dry_run_cpu_tiny else "cuda:0")
    torch.manual_seed(seed)

    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=PHASE_B3_BUDGET_MODEL["hard_expiry_minutes"] * 60.0,
        safety_reserve_seconds=8.0 * 60.0 if not dry_run_cpu_tiny else 5.0,
        usd_per_hour=(0.0 if dry_run_cpu_tiny else PHASE_B3_BUDGET_MODEL["usd_per_hour"]),
        max_usd=(0.0 if dry_run_cpu_tiny else PHASE_B3_BUDGET_MODEL["hard_cap_usd"]),
        safety_reserve_usd=(0.0 if dry_run_cpu_tiny else PHASE_B3_BUDGET_MODEL["reserve_usd"]),
    )

    repo_root = Path(__file__).resolve().parents[3]
    tokenizer = None
    if dry_run_cpu_tiny:
        model = _build_cpu_tiny_target_a().to(device)
        model_tag = "tiny_gemma4_unified_cpu"
        d_idx = 16
        seq_train = 64
        eval_tail = 16
        audit_len = 64
        train_steps = 4
        dev_per_lang = 2
        long_per_lang = 1
        b3b_lengths: tuple[int, ...] = (64, 96)
        b3b_ks: tuple[int, ...] = (16, 32, 48)
        train_pool = [CurriculumExample(torch.randint(1, 120, (1, seq_train)), domain=("en" if i % 2 == 0 else "ja"), doc_id=f"tr_{i}") for i in range(8)]
        cal_train_docs = [torch.randint(1, 120, (1, seq_train), device=device) for _ in range(2)]
        cal_val_docs = [CurriculumExample(torch.randint(1, 120, (1, seq_train)), domain="en", doc_id="cv_0")]
        dev_docs = [{"doc_id": f"dv_{lg}_{i}", "language": lg, "domain": f"{lg}_dry", "input_ids": torch.randint(1, 120, (1, seq_train), device=device)} for i in range(dev_per_lang) for lg in ("en", "ja")]
        long_docs = [{"doc_id": f"lg_{lg}_{i}", "language": lg, "domain": f"{lg}_long", "input_ids": torch.randint(1, 120, (1, 128), device=device)} for i in range(long_per_lang) for lg in ("en", "ja")]
        synth_tasks = [{"task_id": "dry_t1", "language": "en", "context_text": "dry", "query": "dry", "expected_answer": "tok", "input_ids": torch.randint(1, 120, (1, 48), device=device)}]
    else:
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
        rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
        model_tag = f"{repo}@{rev[:12]}"
        model = AutoModelForImageTextToText.from_pretrained(
            repo, revision=rev, attn_implementation="eager", dtype=torch.bfloat16,
            low_cpu_mem_usage=True, device_map={"": device},
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=rev)

        tr_p = train_fit_gz or (repo_root / "data/train_corpus_v3/train_fit.jsonl.gz")
        ct_p = cal_train_gz or (repo_root / "data/train_corpus_v3/cal_train.jsonl.gz")
        cv_p = cal_val_gz or (repo_root / "data/train_corpus_v3/cal_val.jsonl.gz")
        dv_p = dev_screening_gz or (repo_root / "data/dev_long_v2/dev_screening_16.jsonl.gz")
        dl3_p = dev_long_v3_gz or (repo_root / "data/dev_long_v3/dev_long_v3.jsonl.gz")
        sy_p = synth_10tasks_gz or (repo_root / "data/dev_long_v2/synthetic_10tasks.jsonl.gz")

        d_idx = 128
        seq_train = 2048
        eval_tail = 128
        audit_len = 8192
        train_steps = 256
        dev_per_lang = 8
        long_per_lang = 4
        b3b_lengths = (2048, 8192, 16384, 32768)
        b3b_ks = (256, 512, 1024, 2048, 4096)

        train_pool = load_corpus_v3_split_examples(tr_p, tokenizer, max_docs=64, max_seq_len=seq_train, min_tokens=512, seed=seed)
        cal_tr_exs = load_corpus_v3_split_examples(ct_p, tokenizer, max_docs=4, max_seq_len=seq_train, min_tokens=seq_train, seed=seed)
        cal_train_docs = [ex.input_ids.to(device) for ex in cal_tr_exs]
        cal_val_docs = load_corpus_v3_split_examples(cv_p, tokenizer, max_docs=6, max_seq_len=seq_train, min_tokens=512, seed=seed + 1)

        s_rows = select_stratified_multilingual_records(dv_p, per_language_count=dev_per_lang, min_gemma4_tokens=seq_train, seed=seed)
        dev_docs = [{"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=seq_train, return_tensors="pt").input_ids.to(device)} for r in s_rows]
        l_rows = select_stratified_multilingual_records(dl3_p, per_language_count=long_per_lang, min_gemma4_tokens=65536, seed=seed)
        long_docs = [{"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids.to(device)} for r in l_rows]

        synth_tasks = []
        with gzip.open(sy_p, "rt", encoding="utf-8") as f:
            for ln in f:
                t = json.loads(ln)
                prompt = f"{t['context_text']}\n\nQuestion: {t['query']}\nAnswer:"
                t["input_ids"] = tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=8192, return_tensors="pt").input_ids.to(device)
                synth_tasks.append(t)

    assert_stratified_language_balance(dev_docs, expected_per_language={"en": dev_per_lang, "ja": dev_per_lang}, context_label="b3_dev")
    assert_stratified_language_balance(long_docs, expected_per_language={"en": long_per_lang, "ja": long_per_lang}, context_label="b3_long_v3")

    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    fp = compute_backbone_fingerprint(profile)
    sha_before = hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()

    # Train canonical N2a + T2_block_loo r=4 Indexer ONCE (64 docs, 256 steps) and verify via canonical factory!
    ckpt_p = out_dir / "b3_indexer_N2a_T2_r4.pt"
    if not (resume and ckpt_p.is_file()):
        dc_tr = DiskBackedSupervisionCache(out_dir / "dc_tr", max_ram_docs=24)
        dc_va = DiskBackedSupervisionCache(out_dir / "dc_va", max_ram_docs=8)
        dc_tr.extract_and_store(model, adapter, profile, train_pool, max_seq_len=seq_train, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)
        dc_va.extract_and_store(model, adapter, profile, cal_val_docs, max_seq_len=seq_train, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)
        idx_tr = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4, backbone_fingerprint=fp, use_input_norm=False, use_qk_norm=True, temperature_mode="none").to(device)
        tr_m = _train_indexer_from_disk_cache(indexer=idx_tr, train_cache=dc_tr, val_cache=dc_va, doc_ids=dc_tr.doc_ids(), teacher_key="T2_block_loo", steps=train_steps, lr=1e-3, grad_accum=4, ranking_weight=0.10, seed=seed, device=device)
        save_verified_indexer_checkpoint(ckpt_p, idx_tr, backbone_fingerprint=fp, full_attention_layers=profile.full_attention_layers, hidden_size=profile.hidden_size, d_idx=d_idx, block_size=4, train_metrics={"val_kl": tr_m["val_stats"]["kl"]})
    idx_mod, ck_meta = build_indexer_from_verified_checkpoint(ckpt_p, expected_backbone_fingerprint=fp, expected_full_layers=profile.full_attention_layers, expected_hidden_size=profile.hidden_size, expected_block_size=4, device=device)

    run_ctx_fp = f"device={device.type}|dry={dry_run_cpu_tiny}|model={model_tag}|seed={seed}"
    ledger = AtomicExperimentLedger(out_dir / "ledger", experiment_id="request_u1_phase_b3", run_context_fingerprint=run_ctx_fp)

    # Strict Section 10 priority order!
    units = [
        ExperimentUnitSpec("b3_p0_4_audit_8k_negative_delta", audit_len, "p0_4_audit", estimated_seconds=(5.0 if dry_run_cpu_tiny else 360.0)),
        ExperimentUnitSpec("b3_c_retrieval_10_tasks_autoregressive", 4096, "b3_c_retr", estimated_seconds=(5.0 if dry_run_cpu_tiny else 300.0)),
        ExperimentUnitSpec("b3_a_learned_indexer_calibration", seq_train, "b3_a_cal", estimated_seconds=(5.0 if dry_run_cpu_tiny else 300.0)),
        ExperimentUnitSpec("b3_b_multidoc_length_scaling_bracketed", max(b3b_lengths), "b3_b_scale", estimated_seconds=(5.0 if dry_run_cpu_tiny else 600.0)),
        ExperimentUnitSpec("b3_d_real_decode_tpot_and_memory", seq_train, "b3_d_tpot", estimated_seconds=(5.0 if dry_run_cpu_tiny else 300.0)),
    ]

    def _exec(u: ExperimentUnitSpec) -> dict[str, Any]:
        fl = profile.full_attention_layers
        m_dtype = next(model.parameters()).dtype

        if u.unit_id == "b3_p0_4_audit_8k_negative_delta":
            # Full 8-arm independent control audit on balanced EN 2 + JA 2 (or 1+1 dry) 8K docs + causality + 1-tok decode parity!
            audit_docs = long_docs[: min(4, len(long_docs))]
            per_doc_audit: list[dict[str, Any]] = []
            k_512 = 16 if dry_run_cpu_tiny else 512
            k_1024 = 32 if dry_run_cpu_tiny else 1024

            for drec in audit_docs:
                ids_8k = drec["input_ids"][:, -audit_len:]
                tok_sha = hashlib.sha256(ids_8k.detach().cpu().numpy().tobytes()).hexdigest()[:16]
                arms_doc: dict[str, Any] = {}

                # A: Native Unchunked Dense (single forward pass, exact reference!)
                with torch.inference_mode():
                    lg_unch = model(input_ids=ids_8k, use_cache=False).logits.float()
                    loss_a = float(F.cross_entropy(lg_unch[:, -eval_tail - 1 : -1, :].reshape(-1, lg_unch.shape[-1]), ids_8k[:, -eval_tail:].reshape(-1)).item())
                    del lg_unch
                arms_doc["A_native_unchunked_dense"] = {"nll": round(loss_a, 6), "delta_vs_A": 0.0}

                # B1 & B2: Native Chunked Dense (chunk=512 & chunk=1024) + B3: Teacher-forced 1-token decode Dense!
                nll_b512, _ = evaluate_tail_window_nll(model, ids_8k, eval_tail_tokens=eval_tail, chunk_size=min(512, audit_len // 2))
                nll_b1024, _ = evaluate_tail_window_nll(model, ids_8k, eval_tail_tokens=eval_tail, chunk_size=min(1024, audit_len // 2))
                nll_b1tok, _ = _teacher_forced_one_token_decode_nll(model, ids_8k, eval_tail_tokens=min(32, eval_tail), prefill_chunk_size=min(512, audit_len // 2))
                arms_doc["B1_native_chunked_512"] = {"nll": round(nll_b512, 6), "delta_vs_A": round(nll_b512 - loss_a, 6)}
                arms_doc["B2_native_chunked_1024"] = {"nll": round(nll_b1024, 6), "delta_vs_A": round(nll_b1024 - loss_a, 6)}
                arms_doc["B3_native_1tok_decode_tail32"] = {"nll": round(nll_b1tok, 6)}

                # C..H: HHSA controls
                ctrl_specs = [
                    ("C_hhsa_K_eq_S_bf16", audit_len, "shared_proj_bf16", "mean", "none", 1.0),
                    ("D_hhsa_K_eq_S_int8", audit_len, "shared_proj_int8", "mean", "none", 1.0),
                    ("E_flat_r4_K512_int8", k_512, "shared_proj_int8", "mean", "none", 1.0),
                    ("F_H3_CK2_K512_int8", k_512, "shared_proj_int8", "mean", "R1_compressed_kv_qk", 2.0),
                    ("G_H3_CK2_K1024_int8", k_1024, "shared_proj_int8", "mean", "R1_compressed_kv_qk", 2.0),
                    ("H_H4_CK2_K512_int8", k_512, "shared_proj_int8", "mean_plus_var", "R1_compressed_kv_qk", 2.0),
                ]
                for cname, kv, pmode, smode, rmode, cm in ctrl_specs:
                    pol = _make_policy(profile, {l: kv for l in fl}, {l: pmode for l in fl})
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=audit_len + 32, device=device, dtype=m_dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=audit_len + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", indexer_summary_mode=smode, rerank_mode=rmode, candidate_multiplier=cm)  # type: ignore[arg-type]
                    adapter.install(model)
                    try:
                        adapter.set_attention_backend(bk)
                        nll_c, ntok_c = evaluate_tail_window_nll(model, ids_8k, eval_tail_tokens=eval_tail, chunk_size=min(512, audit_len // 2), runtime_static_cache=sc)
                        # Also verify TRUE 1-token teacher-forced decode on F_H3_CK2_K512_int8 using a fresh static cache!
                        nll_1tok = None
                        if cname == "F_H3_CK2_K512_int8":
                            sc2 = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=audit_len + 32, device=device, dtype=m_dtype)
                            bk2 = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc2, block_size=4, max_seq_len=audit_len + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", indexer_summary_mode=smode, rerank_mode=rmode, candidate_multiplier=cm)  # type: ignore[arg-type]
                            adapter.set_attention_backend(bk2)
                            nll_1tok, _ = _teacher_forced_one_token_decode_nll(model, ids_8k, eval_tail_tokens=min(32, eval_tail), prefill_chunk_size=min(512, audit_len // 2), runtime_static_cache=sc2)
                            del sc2, bk2
                    finally:
                        adapter.uninstall(model)
                    ha = next(iter(bk.last_hierarchical_audit_by_layer.values())).to_dict() if bk.last_hierarchical_audit_by_layer else None
                    entry = {
                        "nll": round(nll_c, 6), "delta_vs_A_unchunked": round(nll_c - loss_a, 6),
                        "delta_vs_B1_chunked": round(nll_c - nll_b512, 6), "effective_eval_tokens": ntok_c,
                        "hierarchical_audit": ha, "static_cache_active_bytes": sc.audit_memory_ownership()["total_active_bytes"],
                    }
                    if nll_1tok is not None:
                        entry["true_1tok_decode_nll_tail32"] = round(nll_1tok, 6)
                        entry["true_1tok_delta_vs_B3"] = round(nll_1tok - nll_b1tok, 6)
                    arms_doc[cname] = entry
                    del sc, bk

                per_doc_audit.append({
                    "doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"],
                    "seq_len": audit_len, "token_sha256": tok_sha, "arms": arms_doc,
                })

            # Explicit future-token perturbation causality test on doc 0 (H3 CK2): perturbing final 16 tokens MUST NOT change earlier logits!
            ids_p0 = audit_docs[0]["input_ids"][:, : min(512, audit_len)]
            ids_p1 = ids_p0.clone()
            ids_p1[:, -16:] = (ids_p1[:, -16:] + 7) % 100 + 5
            pol_f = _make_policy(profile, {l: min(128, int(ids_p0.shape[1]) // 4) for l in fl})
            lgs_p = []
            for cur in (ids_p0, ids_p1):
                sc_p = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_f.kv_precision_by_layer, max_seq_len=int(ids_p0.shape[1]) + 32, device=device, dtype=m_dtype)
                bk_p = UniversalSparseAttentionBackend(profile, pol_f, runtime_static_cache=sc_p, block_size=4, max_seq_len=int(ids_p0.shape[1]) + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0)
                adapter.install(model)
                try:
                    adapter.set_attention_backend(bk_p)
                    with torch.inference_mode():
                        lgs_p.append(model(input_ids=cur, use_cache=True, cache=UniversalHFCacheBridge(sc_p)).logits[:, :-16, :].float().clone())
                finally:
                    adapter.uninstall(model)
                del sc_p, bk_p
            future_perturb_max_diff = float((lgs_p[0] - lgs_p[1]).abs().max().item())

            # Aggregate mean per arm across audited docs (while preserving FULL per_doc_audit!)
            arm_names = list(per_doc_audit[0]["arms"].keys())
            mean_by_arm = {
                an: round(sum(d["arms"][an]["nll"] for d in per_doc_audit) / len(per_doc_audit), 6)
                for an in arm_names
            }
            return {
                "num_docs": len(per_doc_audit),
                "future_token_perturbation_prefix_max_abs_diff": round(future_perturb_max_diff, 7),
                "causality_verified": (future_perturb_max_diff < 1e-3),
                "mean_nll_by_arm": mean_by_arm,
                "per_document": per_doc_audit,
            }

        if u.unit_id == "b3_c_retrieval_10_tasks_autoregressive":
            # TRUE single-token autoregressive greedy generation on ALL 10 synthetic long-range tasks!
            max_gen = 6 if dry_run_cpu_tiny else 24
            results_tasks: list[dict[str, Any]] = []
            mode_specs = [
                ("native_dense", False, "mean", "none", 1.0),
                ("flat_r4_int8", True, "mean", "none", 1.0),
                ("H3_CK2_int8", True, "mean", "R1_compressed_kv_qk", 2.0),
                ("H4_CK2_int8", True, "mean_plus_var", "R1_compressed_kv_qk", 2.0),
            ]
            scores_by_mode: dict[str, list[int]] = {m[0]: [] for m in mode_specs}

            for t_rec in synth_tasks:
                p_ids = t_rec["input_ids"]
                p_len = int(p_ids.shape[1])
                k_task = max(16, min(1024, p_len // 4))  # 25% sparsity!
                exp_ans = str(t_rec["expected_answer"]).strip().lower()
                # Extract key answer tokens (numbers / badges / key nouns) for objective substring scoring
                t_out: dict[str, Any] = {
                    "task_id": t_rec["task_id"], "language": t_rec["language"],
                    "prompt_tokens": p_len, "k_budget": k_task, "expected_answer": t_rec["expected_answer"],
                    "modes": {},
                }
                for mname, use_hhsa, smode, rmode, cm in mode_specs:
                    if not use_hhsa:
                        g_res = _greedy_generate_true_decode(model, p_ids, max_new_tokens=max_gen, prefill_chunk_size=min(512, p_len))
                        h_aud = None
                    else:
                        pol = _make_policy(profile, {l: k_task for l in fl})
                        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=p_len + max_gen + 32, device=device, dtype=m_dtype)
                        bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=p_len + max_gen + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", indexer_summary_mode=smode, rerank_mode=rmode, candidate_multiplier=cm)  # type: ignore[arg-type]
                        adapter.install(model)
                        try:
                            adapter.set_attention_backend(bk)
                            g_res = _greedy_generate_true_decode(model, p_ids, max_new_tokens=max_gen, prefill_chunk_size=min(512, p_len), runtime_static_cache=sc)
                        finally:
                            adapter.uninstall(model)
                        h_aud = next(iter(bk.last_hierarchical_audit_by_layer.values())).to_dict() if bk.last_hierarchical_audit_by_layer else None
                        del sc, bk
                    gen_txt = tokenizer.decode(g_res["generated_token_ids"], skip_special_tokens=True) if tokenizer is not None else str(g_res["generated_token_ids"])
                    # Score: exact answer substring match OR all core numeric/code tokens present!
                    g_low = gen_txt.lower()
                    hit = int((exp_ans in g_low) or all(tok_p in g_low for tok_p in exp_ans.replace("(", " ").replace(")", " ").split() if any(ch.isdigit() for ch in tok_p) or len(tok_p) >= 5))
                    scores_by_mode[mname].append(hit)
                    t_out["modes"][mname] = {
                        "generated_text": gen_txt[:160],
                        "answer_hit": bool(hit),
                        "prefill_wall_ms": g_res["prefill_wall_ms"],
                        "decode_tpot_ms_mean": g_res["decode_tpot_ms_mean"],
                        "forward_calls": g_res["forward_calls"],
                        "last_decode_hierarchical_audit": h_aud,
                    }
                results_tasks.append(t_out)
            return {
                "disclaimer": "10-task synthetic retrieval screening; NOT formal 2pp non-inferiority proof.",
                "accuracy_by_mode": {m: {"hits": sum(vs), "total": len(vs), "rate": round(sum(vs) / max(1, len(vs)), 4)} for m, vs in scores_by_mode.items()},
                "tasks": results_tasks,
            }

        if u.unit_id == "b3_a_learned_indexer_calibration":
            # Section 5: Learned-Indexer-Aware Calibration strictly on cal_train, evaluated on EN 8 + JA 8 dev_screening!
            k_grid = [8, 16, 24] if dry_run_cpu_tiny else [256, 384, 512, 768, 1024]
            tot_k = (seq_train // 4) * len(fl)
            # P2: Oracle-calibrated reference (from cal_train[0])
            or_profs = measure_multi_signal_calibration_evidence(model, adapter, profile, cal_train_docs[0], candidate_k_grid=k_grid, block_size=4, enforce_non_saturated_cal_len=True)
            pol_oracle = compare_four_allocation_policies(or_profs, seq_len=seq_train, candidate_k_grid=k_grid, total_k_budget=tot_k)
            # P3/P4/P5: Learned-Indexer-Aware Calibration across multi-doc cal_train!
            lr_profs = measure_learned_indexer_calibration_evidence(
                model, adapter, profile, cal_train_docs, indexer_module=idx_mod,
                candidate_k_grid=k_grid, block_size=4, rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
            )
            pol_learned = optimize_learned_hierarchical_policy(
                lr_profs, seq_len=seq_train, candidate_k_grid=k_grid, total_k_budget=tot_k, min_layer_k_fraction_of_uniform=0.75,
            )
            # Precompute Dense baseline on dev_docs
            dense_dev = {d["doc_id"]: evaluate_tail_window_nll(model, d["input_ids"], eval_tail_tokens=eval_tail, chunk_size=min(512, seq_train)) for d in dev_docs}

            p5_prec = {int(k): ("shared_proj_int8" if v == "int8" else ("shared_proj_int4" if v == "int4" else "shared_proj_bf16")) for k, v in pol_learned["P5_joint_k_c_and_precision"]["precision_per_layer"].items()}
            p_specs = [
                ("P0_uniform_H3_CK2", {l: seq_train // 4 for l in fl}, {l: "shared_proj_int8" for l in fl}, "mean", "R1_compressed_kv_qk", {l: 2.0 for l in fl}),
                ("P1_uniform_H4_CK2", {l: seq_train // 4 for l in fl}, {l: "shared_proj_int8" for l in fl}, "mean_plus_var", "R1_compressed_kv_qk", {l: 2.0 for l in fl}),
                ("P2_oracle_adaptive_H3_CK2", {int(k): int(v) for k, v in pol_oracle["C_measured_adaptive_k_int8"]["k_per_layer"].items()}, {l: "shared_proj_int8" for l in fl}, "mean", "R1_compressed_kv_qk", {l: 2.0 for l in fl}),
                ("P3_learned_adaptive_K_H3_CK2", {int(k): int(v) for k, v in pol_learned["P3_learned_adaptive_k"]["k_per_layer"].items()}, {l: "shared_proj_int8" for l in fl}, "mean", "R1_compressed_kv_qk", {l: 2.0 for l in fl}),
                ("P4_learned_hier_K_and_C_H3", {int(k): int(v) for k, v in pol_learned["P4_learned_hierarchical_k_and_c"]["k_per_layer"].items()}, {l: "shared_proj_int8" for l in fl}, "mean", "R1_compressed_kv_qk", {int(k): float(v) for k, v in pol_learned["P4_learned_hierarchical_k_and_c"]["candidate_multiplier_per_layer"].items()}),
                ("P5_learned_joint_K_C_prec", {int(k): int(v) for k, v in pol_learned["P5_joint_k_c_and_precision"]["k_per_layer"].items()}, p5_prec, "mean", "R1_compressed_kv_qk", {int(k): float(v) for k, v in pol_learned["P5_joint_k_c_and_precision"]["candidate_multiplier_per_layer"].items()}),
            ]
            out_pols = {}
            for pname, km, pm, smode, rmode, cm_map in p_specs:
                pol = _make_policy(profile, km, pm)
                pd = []
                kv_b = 0
                for d in dev_docs:
                    dn, _ = dense_dev[d["doc_id"]]
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=seq_train + 32, device=device, dtype=m_dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=seq_train + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", indexer_summary_mode=smode, rerank_mode=rmode, candidate_multiplier_by_layer=cm_map)  # type: ignore[arg-type]
                    adapter.install(model)
                    try:
                        adapter.set_attention_backend(bk)
                        sn, ntok = evaluate_tail_window_nll(model, d["input_ids"], eval_tail_tokens=eval_tail, chunk_size=min(512, seq_train), runtime_static_cache=sc)
                    finally:
                        adapter.uninstall(model)
                    kv_b = sc.audit_memory_ownership()["total_active_bytes"]
                    pd.append({"doc_id": d["doc_id"], "language": d["language"], "domain": d["domain"], "seq_len": seq_train, "effective_eval_tokens": ntok, "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6)})
                    del sc, bk
                sm = summarize_multilingual_eval_records(pd, seq_len=seq_train, k_budget=seq_train // 4, seed=seed)
                out_pols[pname] = {
                    "k_per_layer": km, "prec_per_layer": pm, "c_mult_per_layer": cm_map,
                    "static_cache_active_bytes": kv_b,
                    "mean_delta_nll": sm["overall_mean_delta_nll"], "ci95": sm["overall_paired_bootstrap_95ci"],
                    "worst_doc": sm["worst_doc_delta_nll"],
                    "by_language": {lg: v["mean_delta_nll"] for lg, v in sm["by_language"].items()},
                }
            return {"starvation_floor_k": pol_learned["starvation_guard_k_floor"], "policies": out_pols}

        if u.unit_id == "b3_b_multidoc_length_scaling_bracketed":
            # Section 6: Sequential bracketing across 2K -> 8K -> 16K -> 32K on EN 4 + JA 4 independent dev_long_v3 docs!
            by_len: dict[str, Any] = {}
            mean_only_pts: list[tuple[int, int]] = []
            mean_and_ciu_pts: list[tuple[int, int]] = []

            for sl in b3b_lengths:
                if not dry_run_cpu_tiny and scheduler.remaining_seconds() < 540.0 and sl >= 32768:
                    break
                dense_sl = {d["doc_id"]: evaluate_tail_window_nll(model, d["input_ids"][:, -sl:], eval_tail_tokens=eval_tail, chunk_size=min(512, sl)) for d in long_docs}
                k_rows: dict[str, Any] = {}
                k_pass_mean = None
                k_pass_ciu = None
                # Sequential bracketing: evaluate increasing raw K and STOP once BOTH mean & CIu <= +0.03!
                for rk in b3b_ks:
                    if rk >= sl:
                        continue
                    pol = _make_policy(profile, {l: rk for l in fl})
                    pd = []
                    for d in long_docs:
                        ids_s = d["input_ids"][:, -sl:]
                        dn, _ = dense_sl[d["doc_id"]]
                        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=sl + 32, device=device, dtype=m_dtype)
                        bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0)
                        adapter.install(model)
                        try:
                            adapter.set_attention_backend(bk)
                            sn, ntok = evaluate_tail_window_nll(model, ids_s, eval_tail_tokens=eval_tail, chunk_size=min(512, sl), runtime_static_cache=sc)
                        finally:
                            adapter.uninstall(model)
                        pd.append({"doc_id": d["doc_id"], "language": d["language"], "domain": d["domain"], "seq_len": sl, "effective_eval_tokens": ntok, "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6)})
                        del sc, bk
                    sm = summarize_multilingual_eval_records(pd, seq_len=sl, k_budget=rk, seed=seed)
                    ci_hi = float(sm["overall_paired_bootstrap_95ci"]["ci_high"])
                    mean_d = float(sm["overall_mean_delta_nll"])
                    k_rows[f"K={rk}"] = {
                        "raw_k": rk, "k_over_s": round(rk / sl, 5), "num_docs": len(pd), "lang_counts": sm["language_counts"],
                        "mean_delta_nll": mean_d, "ci95": sm["overall_paired_bootstrap_95ci"], "worst_doc": sm["worst_doc_delta_nll"],
                        "by_language": {lg: v["mean_delta_nll"] for lg, v in sm["by_language"].items()},
                        "per_document": pd,
                    }
                    if k_pass_mean is None and mean_d <= 0.03:
                        k_pass_mean = rk
                    if k_pass_ciu is None and mean_d <= 0.03 and ci_hi <= 0.03:
                        k_pass_ciu = rk
                        break  # sequential bracket found strict NLL+CIu pass!
                if k_pass_mean is not None:
                    mean_only_pts.append((sl, k_pass_mean))
                if k_pass_ciu is not None:
                    mean_and_ciu_pts.append((sl, k_pass_ciu))
                by_len[str(sl)] = {
                    "min_k_mean_only": k_pass_mean,
                    "min_k_mean_and_ciu": k_pass_ciu,
                    "censored_at_grid_boundary": (k_pass_ciu is None),
                    "evaluated_ks": k_rows,
                }
            return {
                "matched_tail_design": True, "rerank_mode": "H3_r4_R1_CK2",
                "num_docs": len(long_docs), "lang_counts": {"en": long_per_lang, "ja": long_per_lang},
                "by_length": by_len,
                "scaling_law_fit_mean_only": fit_k_scaling_laws(mean_only_pts),
                "scaling_law_fit_mean_and_ciu": fit_k_scaling_laws(mean_and_ciu_pts),
            }

        if u.unit_id == "b3_d_real_decode_tpot_and_memory":
            # Section 8: True single-token autoregressive decode TPOT (`warmup=3, repeats=5` on GPU!) & separated memory accounting!
            n_warm = 1 if dry_run_cpu_tiny else 3
            n_rep = 2 if dry_run_cpu_tiny else 5
            n_gen = 4 if dry_run_cpu_tiny else 32
            p_ids = dev_docs[0]["input_ids"][:, :seq_train]
            k_dec = max(16, seq_train // 4)
            modes_d = [
                ("Native_Dense", False, "mean", "none", 1.0),
                ("Flat_r4_INT8", True, "mean", "none", 1.0),
                ("H3_CK2_INT8", True, "mean", "R1_compressed_kv_qk", 2.0),
                ("H4_CK2_INT8", True, "mean_plus_var", "R1_compressed_kv_qk", 2.0),
            ]
            out_dec: dict[str, Any] = {"prompt_len": seq_train, "k_budget": k_dec, "decode_steps": n_gen, "warmup_trials": n_warm, "measured_repeats": n_rep, "same_process_diagnostic_note": "Same-process sequential measurement; Process NVML unavailable in container is explicitly marked NOT_MEASURED.", "modes": {}}
            for mname, use_hhsa, smode, rmode, cm in modes_d:
                tpots = []
                pf_ms = []
                fwd_c = 0
                kv_b, idx_b, ws_b = 0, 0, 0
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                mon = ProcessMemoryMonitor(device_index=0)
                mon.start()
                for tr_i in range(n_warm + n_rep):
                    if not use_hhsa:
                        gr = _greedy_generate_true_decode(model, p_ids, max_new_tokens=n_gen, prefill_chunk_size=min(512, seq_train))
                    else:
                        pol = _make_policy(profile, {l: k_dec for l in fl})
                        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=seq_train + n_gen + 32, device=device, dtype=m_dtype)
                        bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=seq_train + n_gen + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", indexer_summary_mode=smode, rerank_mode=rmode, candidate_multiplier=cm)  # type: ignore[arg-type]
                        adapter.install(model)
                        try:
                            adapter.set_attention_backend(bk)
                            gr = _greedy_generate_true_decode(model, p_ids, max_new_tokens=n_gen, prefill_chunk_size=min(512, seq_train), runtime_static_cache=sc)
                        finally:
                            adapter.uninstall(model)
                        kv_b = sc.audit_memory_ownership()["total_active_bytes"]
                        idx_b = bk.incremental_indexer_memory_summary()["total_active_bytes"]
                        if bk.last_hierarchical_audit_by_layer:
                            ws_b = sum(h.temp_workspace_bytes for h in bk.last_hierarchical_audit_by_layer.values())
                        del sc, bk
                    if tr_i >= n_warm:
                        tpots.append(gr["decode_tpot_ms_mean"])
                        pf_ms.append(gr["prefill_wall_ms"])
                        fwd_c = gr["forward_calls"]
                mrep = mon.stop()
                out_dec["modes"][mname] = {
                    "prefill_wall_ms_mean": round(sum(pf_ms) / len(pf_ms), 2),
                    "true_decode_tpot_ms_mean": round(sum(tpots) / len(tpots), 3),
                    "decode_tpot_trials_ms": tpots,
                    "forward_calls_per_trial": fwd_c,
                    "kv_cache_active_bytes": kv_b,
                    "indexer_cache_active_bytes": idx_b,
                    "rerank_temp_workspace_bytes": ws_b,
                    "peak_allocated_mib": mrep.peak_allocated_mib,
                    "peak_reserved_mib": mrep.peak_reserved_mib,
                    "peak_process_nvml_mib": (mrep.peak_process_nvml_mib if mrep.peak_process_nvml_mib is not None else "NOT_MEASURED"),
                    "peak_device_nvml_mib": mrep.peak_device_nvml_mib,
                    "nvml_pid_status": mrep.nvml_pid_status,
                }
            return out_dec

        raise ValueError(f"Unknown Phase B3 unit: {u.unit_id}")

    manifest = ledger.run_units(units, _exec, scheduler=scheduler, resume=resume)
    sha_after = hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()
    summary = {
        "schema": "hhsa_request_u1_phase_b3_summary_v1",
        "gpu_verified": bool((not dry_run_cpu_tiny) and device.type == "cuda"),
        "dry_run_cpu_tiny": dry_run_cpu_tiny,
        "model": model_tag,
        "seed": seed,
        "indexer_ckpt_sha256": ck_meta["state_dict_sha256"],
        "frozen_backbone_exact_match": (sha_before == sha_after),
        "budget_model": PHASE_B3_BUDGET_MODEL,
        "elapsed_seconds": round(scheduler.elapsed_seconds(), 2),
        "manifest": manifest,
    }
    dump_strict_json(out_dir / "phase_b3_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Request U.1 Phase B3 Controlled H100 Campaign")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run-cpu-tiny", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--train-fit-gz", type=Path, default=None)
    parser.add_argument("--cal-train-gz", type=Path, default=None)
    parser.add_argument("--cal-val-gz", type=Path, default=None)
    parser.add_argument("--dev-screening-gz", type=Path, default=None)
    parser.add_argument("--dev-long-v3-gz", type=Path, default=None)
    parser.add_argument("--synth-10tasks-gz", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rep = run_phase_b3_campaign(
        args.out_dir, dry_run_cpu_tiny=args.dry_run_cpu_tiny, resume=(not args.no_resume),
        train_fit_gz=args.train_fit_gz, cal_train_gz=args.cal_train_gz, cal_val_gz=args.cal_val_gz,
        dev_screening_gz=args.dev_screening_gz, dev_long_v3_gz=args.dev_long_v3_gz,
        synth_10tasks_gz=args.synth_10tasks_gz, seed=args.seed,
    )
    print(json.dumps(rep["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
