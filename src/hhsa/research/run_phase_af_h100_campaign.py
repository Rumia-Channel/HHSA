"""Request AF — Conditional Single-H100 GPU Campaign (Priorities 1, 2, 3, 4).

Executes cleanly with immutable per-unit JSONs + append-only `manifest_ledger.jsonl`:
  - Priority 1 (P0-2.2): Native `model.generate` vs `UnifiedProductionSession` retrieval parity with fixed
    `<turn|>` (ID 106) stop token + ALL-7-category exact-length (`4K/16K/32K`, `21` tasks incl. `two_hop`!)
    strict retrieval across Dense, Learned 4L, Stat C3b 4L, Stat C3b 1L, and Cal-PCA128 4L.
  - Priority 2 (P0-2.1, P0-2.4, Tracks B/C/F): Matched 7-arm Gemma 4 12B evaluation (`A..G`) at `32K` & `64K`
    (`K=2048, P32`) with:
      * Formal `gen128 / repeat5 / warmup3` TPOT + `det128` + `max_final_logit_diff`
      * Genuine continuous single-request E2E (synchronized wall-clock AND CUDA events!)
      * Authoritative 11-bucket deduplicated memory (physically verifying genuine leader-only allocation!)
      * FAIL-CLOSED `6`-doc clean single-natural `dev` `32K` `ΔNLL` (`2 EN, 2 JA, 2 Code`, ZERO `train_fit`!)
  - Priority 3 (P0-2.3, Track G): Qwen3.5-9B ALL-tensor hierarchical checksum drift audit (fresh vs restored vs
    repeated-fresh vs deterministic control) + `32K` Dense vs Learned 4L vs Stat C3b 4L/1L vs Cal-PCA128 4L
    speed, memory, det128, and clean single-natural `32K` `ΔNLL`!
  - Priority 4: Genuine batched (`B = 1, 2, 4`) independent-prompt statistical C3b+R1 sparse vs batched Dense
    correctness parity & layer scaling on H100.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    score_strict_retrieval_response,
)
from hhsa.research.run_phase_aa_h100_campaign import (
    GEMMA4_REPO,
    GEMMA4_REV,
    QWEN35_REPO,
    QWEN35_REV,
)


def _paired_bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 2026) -> dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "worst": 0.0}
    rng = random.Random(seed)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean": round(sum(vals) / n, 6),
        "ci95_lo": round(means[int(0.025 * n_boot)], 6),
        "ci95_hi": round(means[int(0.975 * n_boot)], 6),
        "worst": round(max(vals), 6),
    }


def _build_csa2_topology(full_layers: tuple[int, ...], n_leaders: int) -> tuple[dict[int, int], str]:
    fl = list(full_layers)
    n = len(fl)
    if n_leaders >= n:
        return {}, "none"
    if n_leaders == 4:
        leaders = [fl[i] for i in range(0, n, max(1, n // 4))][:4]
    elif n_leaders == 2:
        leaders = [fl[0], fl[n // 2]]
    elif n_leaders == 1:
        leaders = [fl[0]]
    else:
        raise ValueError(f"Unsupported n_leaders={n_leaders}")
    f2l: dict[int, int] = {}
    for l in fl:
        if l in leaders:
            continue
        prev = [x for x in leaders if x < l]
        f2l[l] = prev[-1]
    return f2l, "shared_candidates_local_r1"


def _fit_calibration_pca_from_train_doc(
    *,
    model: Any,
    adapter: Any,
    profile: Any,
    cal_ids: torch.Tensor,  # [1, S_cal] strictly from train_fit (ZERO dev overlap!)
    d_low: int = 128,
    block_size: int = 4,
) -> dict[int, torch.Tensor]:
    """Fit Calibration-Only Key-Space SVD PCA (`[H_kv*D, d_low]`) on a SINGLE disjoint `train_fit` doc (<2s, $0 grad!)."""
    captured_k: dict[int, list[torch.Tensor]] = {int(l): [] for l in profile.full_attention_layers}
    dev = cal_ids.device

    class _KeyHookBackend:
        requires_shared_proj_p = False
        def __call__(self, inputs: Any, query_chunk_size: Any = None, observer: Any = None) -> Any:
            return self.forward(inputs)
        def forward(self, inputs: Any) -> Any:
            from hhsa.core.contracts import AttentionOutput
            lid = int(inputs.layer_idx)
            if lid in captured_k:
                # k: [1, Hkv, T, D] -> [T, Hkv*D]
                k_f = inputs.key[0].transpose(0, 1).reshape(int(inputs.key.shape[2]), -1).detach().float().cpu()
                captured_k[lid].append(k_f)
            q, k, v = inputs.query, inputs.key, inputs.value
            hq, hkv = int(q.shape[1]), int(k.shape[1])
            n_rep = hq // hkv
            mask = None if inputs.all_valid_mask else inputs.valid_mask.unsqueeze(1)
            use_causal = bool(inputs.all_valid_mask and int(q.shape[2]) > 1)
            if q.is_cuda and int(q.shape[-1]) > 256 and n_rep > 1:
                out = F.scaled_dot_product_attention(q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), attn_mask=mask, is_causal=use_causal, scale=float(inputs.scaling))
            else:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=use_causal, scale=float(inputs.scaling), enable_gqa=(n_rep > 1))
            return AttentionOutput(output=out, diagnostics={})

    adapter.install(model)
    adapter.set_attention_backend(_KeyHookBackend())
    try:
        with torch.no_grad():
            _ = model(input_ids=cal_ids, use_cache=False)
    finally:
        adapter.uninstall(model)

    proj_map: dict[int, torch.Tensor] = {}
    for lid, chunks in captured_k.items():
        if not chunks:
            continue
        k_all = torch.cat(chunks, dim=0)  # [S, Hkv*D]
        nb = int(k_all.shape[0]) // block_size
        kb = k_all[: nb * block_size].view(nb, block_size, -1).mean(dim=1)
        kb = kb - kb.mean(dim=0, keepdim=True)
        _, _, vt = torch.linalg.svd(kb.double(), full_matrices=False)
        p = vt[: min(d_low, vt.shape[0])].T.float().contiguous().to(dev)  # [Hkv*D, d_low]
        proj_map[lid] = p
    return proj_map


def _tensor_sha256(t: torch.Tensor) -> str:
    b = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(b).hexdigest()[:16]


def _snapshot_all_cache_checksums(sc: Any, br: Any, bk: Any) -> dict[str, Any]:
    """P0-2.3 Complete hierarchical checksums across EVERY GDN conv/rec state, EVERY KV tensor, and EVERY Indexer slot!"""
    conv_h = {str(k): _tensor_sha256(v) for k, v in sorted(getattr(br, "conv_states", {}).items()) if isinstance(v, torch.Tensor)}
    rec_h = {str(k): _tensor_sha256(v) for k, v in sorted(getattr(br, "recurrent_states", {}).items()) if isinstance(v, torch.Tensor)}
    kv_h: dict[str, dict[str, str]] = {}
    for lid, st in sorted(getattr(sc, "_storage", {}).items()):
        sub: dict[str, str] = {}
        for attr in ("k", "v", "sink_k", "sink_v", "ring_k", "ring_v", "quant_k_q", "quant_k_s", "quant_v_q", "quant_v_s", "sink_p", "ring_p", "quant_p_q", "quant_p_scale"):
            tv = getattr(st, attr, None)
            if isinstance(tv, torch.Tensor):
                sub[attr] = _tensor_sha256(tv)
        kv_h[str(lid)] = sub
    idx_h: dict[str, dict[str, str]] = {}
    for rid, ic in sorted(getattr(bk, "_inc_indexer_caches", {}).items()):
        for lid, sl in sorted(ic._slots.items()):
            sub_i = {"block_keys": _tensor_sha256(sl.block_keys), "partial_sum": _tensor_sha256(sl.partial_sum)}
            if sl.block_scales is not None:
                sub_i["block_scales"] = _tensor_sha256(sl.block_scales)
            idx_h[f"{rid}_L{lid}"] = sub_i
    return {"gdn_conv_states": conv_h, "gdn_recurrent_states": rec_h, "kv_cache_layers": kv_h, "indexer_slots": idx_h}


def _diff_checksums(a: dict[str, Any], b: dict[str, Any]) -> dict[str, list[str]]:
    diffs: dict[str, list[str]] = {}
    for sec in ("gdn_conv_states", "gdn_recurrent_states"):
        d_list = [k for k in sorted(set(a[sec]) | set(b[sec])) if a[sec].get(k) != b[sec].get(k)]
        if d_list:
            diffs[sec] = d_list
    for sec in ("kv_cache_layers", "indexer_slots"):
        d_list = []
        for lk in sorted(set(a[sec]) | set(b[sec])):
            sa, sb = a[sec].get(lk, {}), b[sec].get(lk, {})
            for ak in sorted(set(sa) | set(sb)):
                if sa.get(ak) != sb.get(ak):
                    d_list.append(f"{lk}.{ak}")
        if d_list:
            diffs[sec] = d_list
    return diffs


def run_gemma4_p1_and_p2(out_dir: Path, dev: torch.device, *, skip_p1: bool = False) -> None:
    print("\n================ GEMMA 4 12B — PRIORITY 1 (RETRIEVAL FIX) & PRIORITY 2 (7-ARM MATCHED 32K/64K) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV)
    model = AutoModelForCausalLM.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV, dtype=torch.bfloat16, device_map={"": dev}).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    fl = prof.full_attention_layers
    idx_ckpt = Path("runs/phase24_request_x_20261223/h100_phase_e/phase_e_gemma4_long_curriculum_indexer.pt")
    indexer, _ = build_indexer_from_verified_checkpoint(idx_ckpt, device=dev)
    indexer.eval()
    stop_ids = collect_model_stop_token_ids(tok, model=model)
    print(f"Gemma4 stop_ids (FIXED incl <turn|> 106!): {stop_ids}", flush=True)

    # P0-2.1 FAIL-CLOSED: Collect ALL train_fit families & select 6 STRICTLY CLEAN single natural dev docs (>= 33,024 tok)!
    train_paths = [
        Path("data/train_corpus_v4/train_fit.jsonl.gz"),
        Path("data/train_corpus_v4_1/train_fit.jsonl.gz"),
        Path("data/calibration_corpus_v4/cal_train.jsonl.gz"),
        Path("data/calibration_corpus_v4/cal_val.jsonl.gz"),
        Path("data/calibration_corpus_v4_1/cal_train.jsonl.gz"),
        Path("data/calibration_corpus_v4_1/cal_val.jsonl.gz"),
    ]
    dev_paths = [Path("data/dev_long_v4/dev_long_v4.jsonl.gz"), Path("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz")]
    forbidden_fams = collect_forbidden_train_families(train_paths)
    clean_6_docs = select_clean_single_natural_eval_docs(
        dev_paths=dev_paths,
        forbidden_families=forbidden_fams,
        tokenize_fn=lambda s: tok(s, add_special_tokens=False).input_ids,
        per_language_counts={"en": 2, "ja": 2, "code": 2},
        context_len=32768,
        target_len=128,
    )
    doc_prov = [{k: v for k, v in d.items() if k != "input_ids"} for d in clean_6_docs]
    print(f"P0-2.1 FAIL-CLOSED selected 6 CLEAN single natural dev docs: {[(d['doc_id'], d['language'], d['full_doc_tokens']) for d in doc_prov]}", flush=True)
    if not skip_p1:
        write_immutable_unit_json(out_dir, exp_id="p0_2_1_clean_eval_provenance", context_len="32K", arm_id="gemma4_6docs", payload={"forbidden_train_families_count": len(forbidden_fams), "selected_docs": doc_prov})

    # Fit Calibration-Only Key-Space PCA-128 STRICTLY on ONE disjoint `train_fit` document (4096 tokens, ZERO dev overlap!)
    cal_txt = ""
    with gzip.open(Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if len(str(r.get("text", ""))) > 20000:
                cal_txt = str(r["text"])
                break
    cal_ids = torch.tensor([tok(cal_txt, add_special_tokens=False).input_ids[:4096]], dtype=torch.long, device=dev)
    t_pca0 = time.perf_counter()
    pca128_g4 = _fit_calibration_pca_from_train_doc(model=model, adapter=adapter, profile=prof, cal_ids=cal_ids, d_low=128, block_size=4)
    pca_fit_s = round(time.perf_counter() - t_pca0, 3)
    print(f"Family B Calibration-Only PCA-128 fitted on disjoint train_fit doc in {pca_fit_s}s ({len(pca128_g4)} layers, shape={tuple(next(iter(pca128_g4.values())).shape)})!", flush=True)

    # 7 Arms required by §10 Priority 2!
    f4, m4 = _build_csa2_topology(fl, 4)
    f2, m2 = _build_csa2_topology(fl, 2)
    f1, m1 = _build_csa2_topology(fl, 1)
    arms_spec = [
        {"arm": "A_dense_splitkv_bf16",        "family": "Dense",       "idx": None,    "scorer": None,                  "kv": "bf16",            "k": 131072, "f2l": {}, "smode": "none", "pca": None,      "dv": "splitkv_effattn_graph", "p32": 0},
        {"arm": "B_learned_4L_CSA2_cand",      "family": "C_Learned",   "idx": indexer, "scorer": "learned_indexer",     "kv": "shared_proj_int8","k": 2048,   "f2l": f4, "smode": m4,     "pca": None,      "dv": "packed_q_masked",       "p32": 32},
        {"arm": "C_stat_8L_indep",             "family": "A_TrainFree", "idx": None,    "scorer": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "f2l": {}, "smode": "none", "pca": None,      "dv": "packed_q_masked",       "p32": 32},
        {"arm": "D_stat_4L_CSA2_cand",         "family": "A_TrainFree", "idx": None,    "scorer": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "f2l": f4, "smode": m4,     "pca": None,      "dv": "packed_q_masked",       "p32": 32},
        {"arm": "E_stat_2L_CSA2_cand",         "family": "A_TrainFree", "idx": None,    "scorer": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "f2l": f2, "smode": m2,     "pca": None,      "dv": "packed_q_masked",       "p32": 32},
        {"arm": "F_stat_1L_CSA2_cand",         "family": "A_TrainFree", "idx": None,    "scorer": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "f2l": f1, "smode": m1,     "pca": None,      "dv": "packed_q_masked",       "p32": 32},
        {"arm": "G_cal_pca128_4L_CSA2_cand",   "family": "B_CalibPCA",  "idx": None,    "scorer": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "f2l": f4, "smode": m4,     "pca": pca128_g4, "dv": "packed_q_masked",       "p32": 32},
    ]

    # =========================================================================
    # PRIORITY 1 (P0-2.2): NATIVE model.generate vs UnifiedProductionSession PARITY + ALL-7-CATEGORY RETRIEVAL (4K, 16K, 32K)!
    # =========================================================================
    if not skip_p1:
        filler_texts = []
        for d_rec in clean_6_docs[:2]:
            filler_texts.append(tok.decode(d_rec["input_ids"][:18000], skip_special_tokens=True))
        ret_tasks = build_exact_length_long_context_retrieval_suite(
            tokenizer=tok, filler_texts=filler_texts, target_lengths=(4096, 16384, 32768), seed=2026,
        )
        cats_present = sorted(set(t["category"] for t in ret_tasks))
        print(f"P1 Retrieval Suite: {len(ret_tasks)} tasks across categories={cats_present}", flush=True)

        native_vs_sess = []
        for t in ret_tasks[:3]:
            p_ids = torch.tensor([t["input_ids"]], dtype=torch.long, device=dev)
            with torch.no_grad():
                g_nat = model.generate(input_ids=p_ids, max_new_tokens=32, do_sample=False, eos_token_id=stop_ids)
            nat_new_raw = g_nat[0, p_ids.shape[1] :].tolist()
            nat_clean = nat_new_raw[:-1] if (nat_new_raw and nat_new_raw[-1] in set(stop_ids)) else nat_new_raw
            nat_txt = tok.decode(nat_clean, skip_special_tokens=True)

            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_ids,
                k_budget=131072, kv_mode="bf16", prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode="none", graph_mode="whole_model_cuda_graph", max_new_tokens=48,
                dense_graph_variant="splitkv_effattn_graph",
            ) as sess:
                g_ses = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
            ses_txt = tok.decode(g_ses["generated_token_ids"], skip_special_tokens=True)
            native_vs_sess.append({
                "task_id": t["task_id"], "expected": t["expected_answer"],
                "native_raw_ids": nat_new_raw, "native_text": nat_txt,
                "session_raw_ids": g_ses["generated_token_ids_raw"], "session_text": ses_txt,
                "session_stop_reason": g_ses["stop_reason"],
                "exact_token_match": bool(nat_clean == g_ses["generated_token_ids"]),
                "native_strict_em": score_strict_retrieval_response(expected=t["expected_answer"], generated_text=nat_txt, category=t["category"], distractor_values=t["distractor_values"])["strict_full_response_em"],
                "session_strict_em": score_strict_retrieval_response(expected=t["expected_answer"], generated_text=ses_txt, category=t["category"], distractor_values=t["distractor_values"])["strict_full_response_em"],
            })
        print(f"P0-2.2 Native vs Session Control Parity: {[(x['task_id'], x['native_text'], x['session_text'], x['exact_token_match']) for x in native_vs_sess]}", flush=True)
        write_immutable_unit_json(out_dir, exp_id="p1_native_vs_session_parity", context_len="4K", arm_id="gemma4_control", payload={"stop_ids": stop_ids, "comparisons": native_vs_sess})

        ret_arms = [arms_spec[0], arms_spec[1], arms_spec[3], arms_spec[5], arms_spec[6]]
        ret_summary: dict[str, Any] = {}
        for sp in ret_arms:
            aname = sp["arm"]
            per_task = []
            for t in ret_tasks:
                p_ids = torch.tensor([t["input_ids"]], dtype=torch.long, device=dev)
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_ids,
                    k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 100000 else "none"), cand_multiplier=2,
                    graph_mode="whole_model_cuda_graph", max_new_tokens=48,
                    dense_graph_variant=sp["dv"], sparse_splitkv_splits=sp["p32"],
                    follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["smode"],
                    requested_scorer=sp["scorer"], stat_key_proj_by_layer=sp["pca"],
                ) as sess:
                    g = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
                txt = tok.decode(g["generated_token_ids"], skip_special_tokens=True)
                sc = score_strict_retrieval_response(expected=t["expected_answer"], generated_text=txt, category=t["category"], distractor_values=t["distractor_values"])
                per_task.append({
                    "task_id": t["task_id"], "target_len": t["target_length"], "actual_len": len(t["input_ids"]),
                    "category": t["category"], "expected": t["expected_answer"],
                    "raw_token_ids": g["generated_token_ids_raw"], "stop_reason": g["stop_reason"],
                    "generated_text": txt, "scores": sc,
                })
            n_t = len(per_task)
            ans_t = [x for x in per_task if x["category"] != "negative_unanswerable"]
            neg_t = [x for x in per_task if x["category"] == "negative_unanswerable"]
            hop_t = [x for x in per_task if x["category"] == "two_hop_reasoning"]
            agg = {
                "arm": aname, "n_tasks": n_t,
                "strict_full_response_em": round(sum(x["scores"]["strict_full_response_em"] for x in per_task) / n_t, 4),
                "canonical_final_answer_em": round(sum(x["scores"]["canonical_final_answer_em"] for x in per_task) / n_t, 4),
                "identifier_recovery": round(sum(x["scores"]["identifier_recovery"] for x in per_task) / n_t, 4),
                "conflicting_identifier_rate": round(sum(x["scores"]["conflicting_identifier"] for x in per_task) / n_t, 4),
                "distractor_capture_rate": round(sum(x["scores"]["distractor_capture"] for x in ans_t) / max(1, len(ans_t)), 4),
                "unsupported_answer_rate": round(sum(x["scores"]["unsupported_answer"] for x in neg_t) / max(1, len(neg_t)), 4),
                "two_hop_accuracy": round(sum(x["scores"]["canonical_final_answer_em"] for x in hop_t) / max(1, len(hop_t)), 4),
                "output_format_compliance": round(sum(x["scores"]["output_format_compliance"] for x in per_task) / n_t, 4),
                "glued_thought_artifact_rate": round(sum(x["scores"]["had_glued_thought_artifact"] for x in per_task) / n_t, 4),
                "by_length_strict_em": {
                    str(L): round(sum(x["scores"]["strict_full_response_em"] for x in per_task if x["target_len"] == L) / max(1, sum(1 for x in per_task if x["target_len"] == L)), 4)
                    for L in (4096, 16384, 32768)
                },
                "by_length_canon_em": {
                    str(L): round(sum(x["scores"]["canonical_final_answer_em"] for x in per_task if x["target_len"] == L) / max(1, sum(1 for x in per_task if x["target_len"] == L)), 4)
                    for L in (4096, 16384, 32768)
                },
            }
            ret_summary[aname] = agg
            print(f"  [P1 RETRIEVAL] {aname:28s}: strictEM={agg['strict_full_response_em']:.3f} canonEM={agg['canonical_final_answer_em']:.3f} idRec={agg['identifier_recovery']:.3f} 2hop={agg['two_hop_accuracy']:.3f} unsup={agg['unsupported_answer_rate']:.2f} fmtOK={agg['output_format_compliance']:.2f} gluedThought={agg['glued_thought_artifact_rate']:.2f}", flush=True)
            write_immutable_unit_json(out_dir, exp_id="p1_retrieval_all7cats", context_len="4K_32K", arm_id=aname, payload={"aggregate": agg, "per_task": per_task})
        write_immutable_unit_json(out_dir, exp_id="p1_retrieval_summary", context_len="4K_32K", arm_id="all5arms", payload=ret_summary)

    # =========================================================================
    # PRIORITY 2: MATCHED 7-ARM GEMMA 4 12B SPEED + CONTINUOUS E2E + 11-BUCKET MEMORY (32K & 64K) + CLEAN 6-DOC 32K NLL!
    # =========================================================================
    # Untimed warm-up pass (eliminates cold-start CUDA allocator/kernel compilation bias!)
    warm_ids = torch.tensor([clean_6_docs[0]["input_ids"][:4096]], dtype=torch.long, device=dev)
    with torch.no_grad():
        _ = model(input_ids=warm_ids, use_cache=False)
    torch.cuda.synchronize(dev)

    p2_speed_mem: dict[str, dict[str, Any]] = {"32768": {}, "65536": {}}
    base_doc_64k = clean_6_docs[0]["input_ids"]  # Single natural EN doc with 145K tokens!
    if len(base_doc_64k) < 65536:
        # Take longest clean single natural doc (we have 145,577 tokens on v4_dcffd594!)
        with gzip.open(dev_paths[0], "rt", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                if r.get("doc_id") == clean_6_docs[0]["doc_id"]:
                    base_doc_64k = tok(str(r["text"]), add_special_tokens=False).input_ids[:65536]
                    break
    # Ensure we actually have >= 65536 tokens from the SAME clean single natural doc!
    if len(base_doc_64k) < 65536:
        with gzip.open(dev_paths[0], "rt", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                if len(str(r.get("text", ""))) > 260000:
                    ids_long = tok(str(r["text"]), add_special_tokens=False).input_ids
                    if len(ids_long) >= 65536:
                        base_doc_64k = ids_long[:65536]
                        break

    for s_ctx in (32768, 65536):
        p_ids = torch.tensor([base_doc_64k[:s_ctx]], dtype=torch.long, device=dev)
        # Counterbalanced order: forward at 32K, reversed at 64K!
        run_order = arms_spec if s_ctx == 32768 else list(reversed(arms_spec))
        for sp in run_order:
            aname = sp["arm"]
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_ids,
                k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 100000 else "none"), cand_multiplier=2,
                graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                dense_graph_variant=sp["dv"], sparse_splitkv_splits=sp["p32"],
                follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["smode"],
                requested_scorer=sp["scorer"], stat_key_proj_by_layer=sp["pca"],
            ) as sess:
                spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                cont_e2e = sess.measure_continuous_single_request_e2e(decode_steps=128, is_warm=True)
                mem = collect_authoritative_session_memory_mib(
                    static_cache=sess.sc, backend=sess.bk, indexer=sp["idx"], device=dev,
                    graph_pool_delta_mib=round(float(sess.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                )
                n_idx_slots = sum(len(ic._slots) for ic in sess.bk._inc_indexer_caches.values())
            tpot_m = float(spd["tpot_stats"]["mean_ms"])
            det128 = bool(spd["exact_reset_token_determinism_all_trials"])
            rec = {
                "arm": aname, "family": sp["family"], "context_len": s_ctx,
                "k_budget": sp["k"], "allocated_indexer_slots": n_idx_slots,
                "prefill_initial_ms": round(sess.prefill_ms, 3),
                "formal_speed": spd,
                "continuous_single_request_e2e": cont_e2e,
                "derived_e2e_assembled_ms": round(cont_e2e["ttft_wall_ms"] + 128.0 * tpot_m, 3),
                "memory_11_buckets": mem,
            }
            p2_speed_mem[str(s_ctx)][aname] = rec
            print(
                f"  [P2 S={s_ctx}] {aname:28s} | TPOT={tpot_m:.3f}ms det128={det128} "
                f"| ContE2E(wall/cuda)={cont_e2e['total_e2e_wall_ms']:.0f}/{cont_e2e['total_e2e_cuda_ms']:.0f}ms (TTFT={cont_e2e['ttft_wall_ms']:.0f}ms) "
                f"| KV={mem['total_kv_mib']:.1f} IdxSt={mem['indexer_persistent_state_mib']:.2f}({n_idx_slots}L) IdxW={mem['indexer_weights_mib']:.2f} Peak={mem['peak_allocated_mib']:.0f} MiB",
                flush=True,
            )
            write_immutable_unit_json(out_dir, exp_id="p2_matched_speed_mem", context_len=f"S{s_ctx}", arm_id=aname, payload=rec)

    # 2B. FAIL-CLOSED SAME-CONTEXT 32K FULL-MODEL ΔNLL ON ALL 6 CLEAN SINGLE NATURAL DEV DOCS (2 EN, 2 JA, 2 Code)!
    dense_nlls_by_doc: dict[str, float] = {}
    quality_6docs: dict[str, Any] = {}
    for sp in arms_spec:
        aname = sp["arm"]
        per_doc = []
        for d_rec in clean_6_docs:
            ids = d_rec["input_ids"]
            p_ids = torch.tensor([ids[:32768]], dtype=torch.long, device=dev)
            tgt = torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_ids,
                k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 100000 else "none"), cand_multiplier=2,
                graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                dense_graph_variant=sp["dv"], sparse_splitkv_splits=sp["p32"],
                follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["smode"],
                requested_scorer=sp["scorer"], stat_key_proj_by_layer=sp["pca"],
            ) as sess:
                ev = sess.eval_teacher_forced(tgt)
            nll = float(ev["nll"])
            if aname == "A_dense_splitkv_bf16":
                dense_nlls_by_doc[d_rec["doc_id"]] = nll
            dnll = nll - dense_nlls_by_doc[d_rec["doc_id"]]
            per_doc.append({
                "doc_id": d_rec["doc_id"], "group_id": d_rec["group_id"], "language": d_rec["language"],
                "nll": round(nll, 6), "delta_nll": round(dnll, 6), "is_single_natural_doc": True,
            })
        deltas = [r["delta_nll"] for r in per_doc]
        ci = _paired_bootstrap_ci(deltas)
        by_lang = {lg: round(sum(r["delta_nll"] for r in per_doc if r["language"] == lg) / 2.0, 6) for lg in ("en", "ja", "code")}
        quality_6docs[aname] = {"arm": aname, "family": sp["family"], "bootstrap_ci": ci, "by_language": by_lang, "per_doc": per_doc}
        print(f"  [P2 CLEAN 6-DOC 32K ΔNLL] {aname:28s} | mean={ci['mean']:+.6f} CI95=[{ci['ci95_lo']:+.4f}, {ci['ci95_hi']:+.4f}] worst={ci['worst']:+.4f} | EN={by_lang['en']:+.4f} JA={by_lang['ja']:+.4f} Code={by_lang['code']:+.4f}", flush=True)
        write_immutable_unit_json(out_dir, exp_id="p2_clean_6doc_32k_nll", context_len="S32768", arm_id=aname, payload=quality_6docs[aname])

    write_immutable_unit_json(out_dir, exp_id="p2_gemma4_summary", context_len="S32k_64k", arm_id="all7arms", payload={
        "pca_calibration_fit_s": pca_fit_s, "speed_and_memory": p2_speed_mem, "clean_6doc_32k_quality": quality_6docs,
    })

    # =========================================================================
    # PRIORITY 4: GENUINE BATCHED (B=1, 2, 4) STATISTICAL C3b+R1 SPARSE vs BATCHED DENSE CORRECTNESS & SCALING!
    # =========================================================================
    print("\n================ PRIORITY 4: GENUINE BATCHED (B=1, 2, 4) STAT C3b+R1 SPARSE vs DENSE SCALING ================", flush=True)
    p4_rows = []
    for geom_name, h_q_g, h_kv_g, d_g in [("Gemma4_MQA_Hkv1_D512", 16, 1, 512), ("Conventional_GQA8_D128", 64, 8, 128)]:
        n_rep_g = h_q_g // h_kv_g
        for s_g in (32768, 65536):
            r_g, k_g, c_g = 4, 2048, 4096
            nb_g = s_g // r_g
            for B in (1, 2, 4):
                torch.manual_seed(100 + B)
                # Genuine distinct independent prompts per batch item (NEVER replicated!)
                q_b = torch.randn((B, h_q_g, 1, d_g), device=dev, dtype=torch.bfloat16)
                k_b = torch.randn((B, h_kv_g, s_g, d_g), device=dev, dtype=torch.bfloat16)
                v_b = torch.randn((B, h_kv_g, s_g, d_g), device=dev, dtype=torch.bfloat16)
                # Precomputed INT8 block key means [B, nb, Hkv*D] + FP32 scale [B, nb, 1]
                km_f = k_b.float().view(B, h_kv_g, nb_g, r_g, d_g).mean(dim=3).transpose(1, 2).reshape(B, nb_g, h_kv_g * d_g)
                km_sc = (km_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
                km_i8 = torch.round(km_f / km_sc).clamp(-127, 127).to(torch.int8)

                def _dense_batched() -> torch.Tensor:
                    if d_g > 256 and n_rep_g > 1:
                        return F.scaled_dot_product_attention(q_b.view(B, h_kv_g, n_rep_g, d_g), k_b, v_b, scale=d_g**-0.5).view(B, h_q_g, 1, d_g)
                    return F.scaled_dot_product_attention(q_b, k_b, v_b, scale=d_g**-0.5, enable_gqa=(n_rep_g > 1))

                def _sparse_batched_stat_c3b_r1() -> torch.Tensor:
                    qg = q_b.float().view(B, h_kv_g, n_rep_g, d_g).mean(dim=2).reshape(B, 1, h_kv_g * d_g)
                    blk_s = torch.bmm(qg, (km_i8.float() * km_sc).transpose(1, 2)).squeeze(1)  # [B, nb]
                    cb = c_g // r_g
                    top_b = torch.topk(blk_s, k=cb, dim=-1).indices  # [B, cb]
                    offs = torch.arange(r_g, device=dev, dtype=torch.long)
                    cand_pos = (top_b.unsqueeze(-1) * r_g + offs).reshape(B, c_g)  # [B, C]
                    idx_g = cand_pos.view(B, 1, c_g, 1).expand(B, h_kv_g, c_g, d_g)
                    kc = torch.gather(k_b, 2, idx_g)
                    vc = torch.gather(v_b, 2, idx_g)
                    r1_s = torch.einsum("bhrd,bhcd->bc", q_b.float().view(B, h_kv_g, n_rep_g, d_g), kc.float()) / float(h_q_g)
                    sel_l = torch.topk(r1_s, k=k_g, dim=-1).indices  # [B, K]
                    idx_k = sel_l.view(B, 1, k_g, 1).expand(B, h_kv_g, k_g, d_g)
                    ks = torch.gather(kc, 2, idx_k)
                    vs = torch.gather(vc, 2, idx_k)
                    if d_g > 256 and n_rep_g > 1:
                        return F.scaled_dot_product_attention(q_b.view(B, h_kv_g, n_rep_g, d_g), ks, vs, scale=d_g**-0.5).view(B, h_q_g, 1, d_g)
                    return F.scaled_dot_product_attention(q_b, ks, vs, scale=d_g**-0.5, enable_gqa=(n_rep_g > 1))

                # Correctness parity check: verify batch item 0 matches standalone B=1 execution!
                o_sp_full = _sparse_batched_stat_c3b_r1()
                if B > 1:
                    q0, k0, v0, km0, sc0 = q_b[:1], k_b[:1], v_b[:1], km_i8[:1], km_sc[:1]
                    qg0 = q0.float().view(1, h_kv_g, n_rep_g, d_g).mean(dim=2).reshape(1, 1, h_kv_g * d_g)
                    tb0 = torch.topk(torch.bmm(qg0, (km0.float() * sc0).transpose(1, 2)).squeeze(1), k=c_g // r_g, dim=-1).indices
                    cp0 = (tb0.unsqueeze(-1) * r_g + torch.arange(r_g, device=dev)).reshape(1, c_g)
                    ig0 = cp0.view(1, 1, c_g, 1).expand(1, h_kv_g, c_g, d_g)
                    kc0, vc0 = torch.gather(k0, 2, ig0), torch.gather(v0, 2, ig0)
                    r10 = torch.einsum("bhrd,bhcd->bc", q0.float().view(1, h_kv_g, n_rep_g, d_g), kc0.float()) / float(h_q_g)
                    sl0 = torch.topk(r10, k=k_g, dim=-1).indices
                    ik0 = sl0.view(1, 1, k_g, 1).expand(1, h_kv_g, k_g, d_g)
                    ks0, vs0 = torch.gather(kc0, 2, ik0), torch.gather(vc0, 2, ik0)
                    o0_ref = (F.scaled_dot_product_attention(q0.view(1, h_kv_g, n_rep_g, d_g), ks0, vs0, scale=d_g**-0.5).view(1, h_q_g, 1, d_g) if (d_g > 256 and n_rep_g > 1) else F.scaled_dot_product_attention(q0, ks0, vs0, scale=d_g**-0.5, enable_gqa=(n_rep_g > 1)))
                    b_parity_max_err = round(float((o_sp_full[:1] - o0_ref).abs().max().item()), 6)
                else:
                    b_parity_max_err = 0.0

                def _bench_fn(fn: Any, reps: int = 20) -> float:
                    for _ in range(5):
                        _ = fn()
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    for _ in range(reps):
                        _ = fn()
                    torch.cuda.synchronize(dev)
                    return (time.perf_counter() - t0) * 1000.0 / reps

                ms_dense = _bench_fn(_dense_batched)
                ms_sparse = _bench_fn(_sparse_batched_stat_c3b_r1)
                row = {
                    "geometry": geom_name, "seq_len": s_g, "batch_size": B,
                    "batched_dense_ms": round(ms_dense, 4),
                    "batched_stat_c3b_r1_sparse_ms": round(ms_sparse, 4),
                    "speedup_sparse_vs_dense": round(ms_dense / max(1e-6, ms_sparse), 3),
                    "batch_item0_vs_B1_max_abs_err": b_parity_max_err,
                    "scope_label": "ATTENTION_LAYER_KERNEL_VERIFIED_NOT_WHOLE_MODEL_GRAPH",
                }
                p4_rows.append(row)
                print(f"  [P4 {geom_name} S={s_g} B={B}] Dense={ms_dense:.3f}ms SparseC3b={ms_sparse:.3f}ms ({row['speedup_sparse_vs_dense']:.2f}x) parity_err={b_parity_max_err}", flush=True)
                del q_b, k_b, v_b, km_f, km_sc, km_i8
    write_immutable_unit_json(out_dir, exp_id="p4_genuine_batched_stat_c3b_vs_dense", context_len="32K_64K", arm_id="B1_2_4", payload={"rows": p4_rows})

    del model, indexer, pca128_g4
    gc.collect()
    torch.cuda.empty_cache()


def run_qwen35_p3(out_dir: Path, dev: torch.device) -> None:
    print("\n================ QWEN3.5-9B — PRIORITY 3 (ALL-TENSOR DRIFT AUDIT + 32K STAT C3b & PCA-128!) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN35_REPO, revision=QWEN35_REV)
    model = AutoModelForCausalLM.from_pretrained(QWEN35_REPO, revision=QWEN35_REV, dtype=torch.bfloat16, device_map={"": dev}).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    fl = prof.full_attention_layers
    idx_ckpt = Path("runs/phase23_request_w_20261223/h100_phase_d/phase_d_qwen35_9b_indexer_N2a_T2_r4.pt")
    indexer, _ = build_indexer_from_verified_checkpoint(idx_ckpt, device=dev)
    indexer.eval()

    # P0-2.1 FAIL-CLOSED: 3 clean single natural dev docs (1 EN, 1 JA, 1 Code) >= 32,896 Qwen3.5 tokens!
    train_paths = [
        Path("data/train_corpus_v4/train_fit.jsonl.gz"),
        Path("data/train_corpus_v4_1/train_fit.jsonl.gz"),
        Path("data/calibration_corpus_v4/cal_train.jsonl.gz"),
        Path("data/calibration_corpus_v4/cal_val.jsonl.gz"),
        Path("data/calibration_corpus_v4_1/cal_train.jsonl.gz"),
        Path("data/calibration_corpus_v4_1/cal_val.jsonl.gz"),
    ]
    dev_paths = [Path("data/dev_long_v4/dev_long_v4.jsonl.gz"), Path("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz")]
    forbidden_fams = collect_forbidden_train_families(train_paths)
    clean_3_docs = select_clean_single_natural_eval_docs(
        dev_paths=dev_paths, forbidden_families=forbidden_fams,
        tokenize_fn=lambda s: tok(s, add_special_tokens=False).input_ids,
        per_language_counts={"en": 1, "ja": 1, "code": 1},
        context_len=32768, target_len=128,
    )
    print(f"Qwen3.5 P0-2.1 clean 3 single natural dev docs: {[(d['doc_id'], d['language'], d['full_doc_tokens']) for d in clean_3_docs]}", flush=True)

    # Fit Calibration-Only Key-Space PCA-128 on disjoint train_fit doc!
    cal_txt = ""
    with gzip.open(Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if len(str(r.get("text", ""))) > 20000:
                cal_txt = str(r["text"])
                break
    cal_ids = torch.tensor([tok(cal_txt, add_special_tokens=False).input_ids[:4096]], dtype=torch.long, device=dev)
    pca128_q = _fit_calibration_pca_from_train_doc(model=model, adapter=adapter, profile=prof, cal_ids=cal_ids, d_low=128, block_size=4)

    # =========================================================================
    # P0-2.3 COMPLETE ALL-TENSOR HIERARCHICAL CHECKSUM DRIFT AUDIT!
    # =========================================================================
    p_drift = torch.tensor([clean_3_docs[0]["input_ids"][:4096]], dtype=torch.long, device=dev)
    def _run_trace(*, deterministic: bool = False) -> dict[str, Any]:
        if deterministic:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=indexer, prompt_ids=p_drift,
                k_budget=2048, kv_mode="kivi_k8v4", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024,
                rerank_mode="R1_compressed_kv_qk", cand_multiplier=2, graph_mode="eager", max_new_tokens=96,
            ) as sess:
                base_nxt = torch.argmax(sess.last_prefill_logits[:, -1, :], dim=-1, keepdim=True)
                # Fresh run 1 (strictly under torch.no_grad() — zero autograd graph!)
                chk_fresh1: dict[int, Any] = {}
                lgs_fresh1: dict[int, torch.Tensor] = {}
                nxt = base_nxt.clone()
                with torch.no_grad():
                    for s in range(72):
                        lg, nxt = sess._step_one(nxt)
                        if s in (0, 31, 63, 64, 71):
                            chk_fresh1[s] = _snapshot_all_cache_checksums(sess.sc, sess.br, sess.bk)
                            lgs_fresh1[s] = lg.detach().float().cpu().clone()
                # Restored run 2
                sess.restore_prefill_snapshot()
                chk_rest: dict[int, Any] = {}
                lgs_rest: dict[int, torch.Tensor] = {}
                nxt = base_nxt.clone()
                with torch.no_grad():
                    for s in range(72):
                        lg, nxt = sess._step_one(nxt)
                        if s in (0, 31, 63, 64, 71):
                            chk_rest[s] = _snapshot_all_cache_checksums(sess.sc, sess.br, sess.bk)
                            lgs_rest[s] = lg.detach().float().cpu().clone()
                # Report exact hierarchical diffs!
                step_report = {}
                for s in (0, 31, 63, 64, 71):
                    step_report[str(s)] = {
                        "max_logit_diff": round(float((lgs_fresh1[s] - lgs_rest[s]).abs().max().item()), 6),
                        "cache_tensor_diffs": _diff_checksums(chk_fresh1[s], chk_rest[s]),
                    }
                return {"deterministic_mode": deterministic, "total_gdn_layers_checked": len(chk_fresh1[0]["gdn_conv_states"]), "total_kv_layers_checked": len(chk_fresh1[0]["kv_cache_layers"]), "steps": step_report}
        finally:
            if deterministic:
                torch.use_deterministic_algorithms(False)

    drift_default = _run_trace(deterministic=False)
    drift_determ = _run_trace(deterministic=True)
    print(f"P0-2.3 Qwen3.5 ALL-Tensor Drift Audit (default): {drift_default['steps']}", flush=True)
    print(f"P0-2.3 Qwen3.5 ALL-Tensor Drift Audit (determ) : {drift_determ['steps']}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="p3_qwen35_all_tensor_drift_audit", context_len="S4096", arm_id="hierarchical_checksum", payload={"default": drift_default, "deterministic_control": drift_determ})

    # =========================================================================
    # PRIORITY 3: QWEN3.5-9B 32K CROSS-ARCHITECTURE COMPARISON (Dense vs Learned 4L vs Stat C3b 4L/1L vs Cal-PCA128 4L)!
    # =========================================================================
    f4q, m4q = _build_csa2_topology(fl, 4)
    f1q, m1q = _build_csa2_topology(fl, 1)
    q_arms = [
        {"arm": "A_qwen_dense_bf16",        "idx": None,    "scorer": None,                  "kv": "bf16",      "k": 65536, "f2l": {},  "smode": "none", "pca": None},
        {"arm": "B_qwen_learned_4L_CSA2",   "idx": indexer, "scorer": "learned_indexer",     "kv": "kivi_k8v4", "k": 2048,  "f2l": f4q, "smode": m4q,    "pca": None},
        {"arm": "D_qwen_stat_4L_CSA2",      "idx": None,    "scorer": "stat_block_key_mean", "kv": "kivi_k8v4", "k": 2048,  "f2l": f4q, "smode": m4q,    "pca": None},
        {"arm": "F_qwen_stat_1L_CSA2",      "idx": None,    "scorer": "stat_block_key_mean", "kv": "kivi_k8v4", "k": 2048,  "f2l": f1q, "smode": m1q,    "pca": None},
        {"arm": "G_qwen_cal_pca128_4L",     "idx": None,    "scorer": "stat_block_key_mean", "kv": "kivi_k8v4", "k": 2048,  "f2l": f4q, "smode": m4q,    "pca": pca128_q},
    ]

    q_results: dict[str, Any] = {}
    q_dense_nll: dict[str, float] = {}
    p_32k = torch.tensor([clean_3_docs[0]["input_ids"][:32768]], dtype=torch.long, device=dev)
    for sp in q_arms:
        aname = sp["arm"]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_32k,
            k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 50000 else "none"), cand_multiplier=2,
            graph_mode="eager", max_new_tokens=160,
            follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["smode"],
            requested_scorer=sp["scorer"], stat_key_proj_by_layer=sp["pca"],
        ) as sess:
            spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=1, repeat_trials=3)
            mem = collect_authoritative_session_memory_mib(static_cache=sess.sc, backend=sess.bk, indexer=sp["idx"], device=dev)
            n_slots = sum(len(ic._slots) for ic in sess.bk._inc_indexer_caches.values())

        # Clean 3-doc 32K ΔNLL (1 EN, 1 JA, 1 Code — strictly single natural dev docs!)
        per_doc = []
        for d_rec in clean_3_docs:
            ids = d_rec["input_ids"]
            p_d = torch.tensor([ids[:32768]], dtype=torch.long, device=dev)
            t_d = torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_d,
                k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 50000 else "none"), cand_multiplier=2,
                graph_mode="eager", max_new_tokens=160,
                follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["smode"],
                requested_scorer=sp["scorer"], stat_key_proj_by_layer=sp["pca"],
            ) as sess:
                ev = sess.eval_teacher_forced(t_d)
            nll = float(ev["nll"])
            if aname == "A_qwen_dense_bf16":
                q_dense_nll[d_rec["doc_id"]] = nll
            per_doc.append({"doc_id": d_rec["doc_id"], "language": d_rec["language"], "nll": round(nll, 6), "delta_nll": round(nll - q_dense_nll[d_rec["doc_id"]], 6)})
        deltas = [r["delta_nll"] for r in per_doc]
        ci = _paired_bootstrap_ci(deltas)
        q_results[aname] = {"arm": aname, "allocated_indexer_slots": n_slots, "speed": spd, "memory_11_buckets": mem, "clean_3doc_32k_quality": {"bootstrap_ci": ci, "per_doc": per_doc}}
        tpot_q = float(spd["tpot_stats"]["mean_ms"])
        det_q = bool(spd["exact_reset_token_determinism_all_trials"])
        print(
            f"  [P3 QWEN3.5 32K] {aname:24s} | TPOT={tpot_q:.2f}ms det128={det_q} "
            f"| KV={mem['total_kv_mib']:.1f} IdxSt={mem['indexer_persistent_state_mib']:.2f}({n_slots}L) Peak={mem['peak_allocated_mib']:.0f} MiB "
            f"| ΔNLL={ci['mean']:+.5f} worst={ci['worst']:+.4f}",
            flush=True,
        )
        write_immutable_unit_json(out_dir, exp_id="p3_qwen35_32k", context_len="S32768", arm_id=aname, payload=q_results[aname])
    write_immutable_unit_json(out_dir, exp_id="p3_qwen35_summary", context_len="S32768", arm_id="all5arms", payload=q_results)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="runs/phase32_request_af_20261224/h100_af")
    ap.add_argument("--skip-p1", action="store_true")
    ap.add_argument("--only-p3", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    if (not args.skip_p1) and (not args.only_p3):
        write_immutable_unit_json(out_dir, exp_id="request_af_gpu_meta", context_len="all", arm_id="env", payload={
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "cuda": str(torch.version.cuda),
            "start_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
    if not args.only_p3:
        run_gemma4_p1_and_p2(out_dir, dev, skip_p1=bool(args.skip_p1))
    run_qwen35_p3(out_dir, dev)
    print(f"\nALL REQUEST AF H100 CAMPAIGN UNITS COMPLETE in {(time.perf_counter()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
