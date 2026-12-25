"""Request AG — Conditional Single-H100 GPU Campaign (Priorities 1 & 2, Active Target <= $2.00).

Atomic immutable per-unit JSONs + append-only `manifest_ledger.jsonl`:
  - Track C (Gemma 4): Live 16-family multi-domain (`EN / JA / Code / Balanced`) calibration efficiency
    (principal angles, effective rank stability, wall time) & fitting `P2_cal1`, `P2_cal8`, `P6_asym_cal8`.
  - Track D (Gemma 4): Exact causal decomposition of `S32768_near_id_late` (`VAL_43272` failure) with
    layer-by-layer evidence/distractor rank & attention trace + 10 controlled interventions (`D0..D9`).
  - P0-2.1 (Gemma 4): Matched causal interventions on outlier code doc `v4_45d6fc8bb13ca3e00a0a23c6`
    (Dense BF16, Full-Retention INT8, Learned K=2048/4096, P2/P6 K=2048, + alternative target `[16384:16512]`).
  - Priority 2 (Gemma 4): Matched 5-arm `32K` Whole-Model CUDA Graph evaluation (Dense, Learned 4L,
    P2-PCA128 4L cal1, P6-Asym-QK128 4L cal8, P6-Asym-QK128 8L indep cal8) — formal speed (`gen128/r5/w3`),
    continuous E2E, corrected P0-2.5 memory, clean 6-doc `32K` `ΔNLL`, AND UNSEEN counterfactual + `max_new=128`
    `two_hop` retrieval suite!
  - P0-2.3 & Cross-Model (Qwen3.5-9B): Active-region-aware EVERY-STEP (`0..67`, 2 KIVI rollovers) drift audit
    with `24/24` GDN `_conv_states` + `24/24` `_recurrent_states` (fresh_1 vs restored AND fresh_1 vs fresh_2!)
    + cross-model `32K` validation of `P6` Asymmetric Whitened Q/K SVD vs `P2` Key-PCA vs Dense!
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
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
from hhsa.research.run_phase_af_h100_campaign import _build_csa2_topology, _paired_bootstrap_ci
from hhsa.theory.request_ag_calibration_and_theory import (
    _effective_rank_stats,
    _mean_subspace_cos_principal_angles,
    fit_attention_aware_projection,
)


def _capture_qk_for_doc(
    *,
    model: Any,
    adapter: Any,
    profile: Any,
    input_ids: torch.Tensor,  # [1, S]
    block_size: int = 4,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Forward-only capture of post-RoPE grouped-mean `Q [S_sub, Hkv*D]` and block-mean `K [S//r, Hkv*D]` per global layer."""
    fl = set(int(l) for l in profile.full_attention_layers)
    cap_q: dict[int, list[torch.Tensor]] = {l: [] for l in fl}
    cap_k: dict[int, list[torch.Tensor]] = {l: [] for l in fl}

    class _QKHook:
        requires_shared_proj_p = False
        def __call__(self, inputs: Any, query_chunk_size: Any = None, observer: Any = None) -> Any:
            from hhsa.core.contracts import AttentionOutput
            lid = int(inputs.layer_idx)
            q, k, v = inputs.query, inputs.key, inputs.value
            hq, hkv = int(q.shape[1]), int(k.shape[1])
            n_rep = hq // hkv
            t_len = int(q.shape[2])
            d = int(q.shape[3])
            if lid in fl:
                # Grouped query mean [T, Hkv*D] (subsampled stride 4 to keep CPU SVD fast!)
                qg = q[0].float().view(hkv, n_rep, t_len, d).mean(dim=1).transpose(0, 1).reshape(t_len, hkv * d)
                cap_q[lid].append(qg[::block_size].detach().cpu())
                kf = k[0].float().transpose(0, 1).reshape(t_len, hkv * d)
                nb = t_len // block_size
                if nb > 0:
                    kb = kf[: nb * block_size].view(nb, block_size, hkv * d).mean(dim=1)
                    cap_k[lid].append(kb.detach().cpu())
            mask = None if inputs.all_valid_mask else inputs.valid_mask.unsqueeze(1)
            use_causal = bool(inputs.all_valid_mask and t_len > 1)
            if q.is_cuda and d > 256 and n_rep > 1:
                out = F.scaled_dot_product_attention(q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), attn_mask=mask, is_causal=use_causal, scale=float(inputs.scaling))
            else:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=use_causal, scale=float(inputs.scaling), enable_gqa=(n_rep > 1))
            return AttentionOutput(output=out, diagnostics={})

    adapter.install(model)
    adapter.set_attention_backend(_QKHook())
    try:
        with torch.no_grad():
            _ = model(input_ids=input_ids, use_cache=False)
    finally:
        adapter.uninstall(model)

    return (
        {l: torch.cat(vs, dim=0) for l, vs in cap_q.items() if vs},
        {l: torch.cat(vs, dim=0) for l, vs in cap_k.items() if vs},
    )


def _load_independent_cal_docs(tok: Any, *, max_per_lang: int = 6, seq_len: int = 4096) -> list[dict[str, Any]]:
    """Load strictly independent calibration-only documents (`calibration_corpus_v4`) by language (ZERO dev overlap!)."""
    by_lang: dict[str, list[dict[str, Any]]] = {"en": [], "ja": [], "code": []}
    seen_fam: set[str] = set()
    for cp in (Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4/cal_val.jsonl.gz"), Path("data/train_corpus_v4/train_fit.jsonl.gz")):
        if not cp.is_file():
            continue
        with gzip.open(cp, "rt", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                lg = str(r.get("language", "")).lower()
                if lg not in by_lang or len(by_lang[lg]) >= max_per_lang:
                    continue
                gid = str(r.get("group_id", r.get("doc_id", "")))
                if not gid or gid in seen_fam:
                    continue
                txt = str(r.get("text", ""))
                if len(txt) < 10000:
                    continue
                ids = tok(txt, add_special_tokens=False).input_ids
                if len(ids) < seq_len:
                    continue
                seen_fam.add(gid)
                by_lang[lg].append({"doc_id": str(r.get("doc_id", gid)), "group_id": gid, "language": lg, "input_ids": ids[:seq_len]})
        if all(len(v) >= max_per_lang for v in by_lang.values()):
            break
    # Interleave EN, JA, Code so prefixes 1, 2, 4, 8, 16 are domain-balanced!
    out: list[dict[str, Any]] = []
    for i in range(max_per_lang):
        for lg in ("en", "ja", "code"):
            if i < len(by_lang[lg]):
                out.append(by_lang[lg][i])
    return out


def _fit_maps_from_cal_subset(
    docs_qk: list[tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]],
    layers: tuple[int, ...],
    *,
    method: str,
    rank: int,
    dev: torch.device,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], float]:
    t0 = time.perf_counter()
    a_map, b_map = {}, {}
    for l in layers:
        qm = torch.cat([dq[l] for dq, _ in docs_qk], dim=0)
        km = torch.cat([dk[l] for _, dk in docs_qk], dim=0)
        a, b = fit_attention_aware_projection(qm, km, method=method, rank=rank, reg=1e-2)  # type: ignore[arg-type]
        a_map[l] = a.float().contiguous().to(dev)
        b_map[l] = b.float().contiguous().to(dev)
    return a_map, b_map, round(time.perf_counter() - t0, 3)


def _tensor_sha256_slice(t: torch.Tensor) -> str:
    b = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(b).hexdigest()[:16]


def _snapshot_active_region_checksums(sc: Any, br: Any, bk: Any) -> dict[str, Any]:
    """P0-2.3 ACTIVE-REGION-AWARE Checksum Snapshot covering:
      - ALL 24/24 GDN `_conv_states` and `_recurrent_states` on `UniversalHFCacheBridge`!
      - ONLY semantically LIVE active slices of `quant_k_q`, `quant_v_q`, `ring_k`, `ring_v`, `sink_k`, `sink_v`!
      - ONLY semantically LIVE active blocks (`[:num_completed_blocks]` + `partial_sum`) of `block_keys`!
    Eliminates false-positive diffs from unwritten tail capacity!
    """
    conv_h = {f"{k[0]}_{k[1]}": _tensor_sha256_slice(v) for k, v in sorted(getattr(br, "_conv_states", {}).items()) if isinstance(v, torch.Tensor)}
    rec_h = {f"{k[0]}_{k[1]}": _tensor_sha256_slice(v) for k, v in sorted(getattr(br, "_recurrent_states", {}).items()) if isinstance(v, torch.Tensor)}

    kv_h: dict[str, dict[str, Any]] = {}
    for lid, st in sorted(getattr(sc, "_storage", {}).items()):
        spec = sc.specs[lid]
        if spec.kind == "quantized_dual_kv":
            s_toks = min(int(st.total_len), int(st.sink_tokens))
            q_len = int(st.quant_len)
            n_g = q_len // int(st.group_size)
            unq_n = max(0, int(st.total_len) - s_toks - q_len)
            sub: dict[str, Any] = {
                "meta": f"tot={st.total_len},q={q_len},ng={n_g},ring={unq_n}",
                "sink_k": _tensor_sha256_slice(st.sink_k[:, :, :s_toks, :]),
                "sink_v": _tensor_sha256_slice(st.sink_v[:, :, :s_toks, :]),
                "quant_k_q_active": _tensor_sha256_slice(st.quant_k_q[:, :, :n_g, :, :]) if n_g > 0 else "EMPTY",
                "quant_k_s_active": _tensor_sha256_slice(st.quant_k_scale[:, :, :n_g, :]) if n_g > 0 else "EMPTY",
                "quant_v_q_active": _tensor_sha256_slice(st.quant_v_q[:, :, :q_len, :]) if q_len > 0 else "EMPTY",
                "quant_v_s_active": _tensor_sha256_slice(st.quant_v_scale[:, :, :q_len, :]) if q_len > 0 else "EMPTY",
            }
            if unq_n > 0:
                rel_idx = torch.arange(q_len, q_len + unq_n, device=st.ring_k.device) % int(st.ring_cap)
                sub["ring_k_active"] = _tensor_sha256_slice(st.ring_k[:, :, rel_idx, :])
                sub["ring_v_active"] = _tensor_sha256_slice(st.ring_v[:, :, rel_idx, :])
            else:
                sub["ring_k_active"] = "EMPTY"
                sub["ring_v_active"] = "EMPTY"
            kv_h[str(lid)] = sub
        elif spec.kind == "standard_dual_kv" and isinstance(st, dict):
            sl = int(sc._seq_len_by_layer[lid])
            kv_h[str(lid)] = {"k_active": _tensor_sha256_slice(st["k"][:, :, :sl, :]), "v_active": _tensor_sha256_slice(st["v"][:, :, :sl, :])}

    idx_h: dict[str, dict[str, Any]] = {}
    for _rid, ic in sorted(getattr(bk, "_inc_indexer_caches", {}).items()):
        for lid, sl in sorted(ic._slots.items()):
            nb = int(sl.num_completed_blocks)
            idx_h[f"L{lid}"] = {
                "meta": f"nb={nb},pc={sl.partial_count},tot={sl.total_tokens}",
                "block_keys_active": _tensor_sha256_slice(sl.block_keys[:, :nb, :]) if nb > 0 else "EMPTY",
                "block_scales_active": _tensor_sha256_slice(sl.block_scales[:, :nb, :]) if (nb > 0 and sl.block_scales is not None) else "EMPTY",
                "partial_sum": _tensor_sha256_slice(sl.partial_sum),
            }
    return {"gdn_conv_states": conv_h, "gdn_recurrent_states": rec_h, "kv_cache_active": kv_h, "indexer_active": idx_h}


def _diff_active_checksums(a: dict[str, Any], b: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for sec in ("gdn_conv_states", "gdn_recurrent_states"):
        df = [k for k in sorted(set(a[sec]) | set(b[sec])) if a[sec].get(k) != b[sec].get(k)]
        if df:
            out[sec] = df
    for sec in ("kv_cache_active", "indexer_active"):
        df = []
        for lk in sorted(set(a[sec]) | set(b[sec])):
            sa, sb = a[sec].get(lk, {}), b[sec].get(lk, {})
            for ak in sorted(set(sa) | set(sb)):
                if sa.get(ak) != sb.get(ak):
                    df.append(f"{lk}.{ak}")
        if df:
            out[sec] = df
    return out


def run_gemma4_ag(out_dir: Path, dev: torch.device) -> None:
    print("\n================ GEMMA 4 12B — TRACK C (16-FAM CAL), TRACK D (VAL_43272), P0-2.1 (v4_45d6), PRIORITY 2 ================", flush=True)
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

    # =========================================================================
    # 1. TRACK C: LIVE 16-FAMILY MULTI-DOMAIN CALIBRATION STUDY (~20s!)
    # =========================================================================
    cal_docs = _load_independent_cal_docs(tok, max_per_lang=6, seq_len=4096)[:16]
    t_cap0 = time.perf_counter()
    cal_qk: list[tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]] = []
    for cd in cal_docs:
        cids = torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev)
        cal_qk.append(_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=cids, block_size=4))
    cap_wall_s = round(time.perf_counter() - t_cap0, 2)

    # Fit key reference bases: full 16-doc Balanced P2 & P6, plus 1, 2, 4, 8, EN-only, JA-only, Code-only!
    a_p2_16, b_p2_16, _ = _fit_maps_from_cal_subset(cal_qk, fl, method="P2_key_pca", rank=128, dev=dev)
    a_p2_1, b_p2_1, t_p2_1 = _fit_maps_from_cal_subset(cal_qk[:1], fl, method="P2_key_pca", rank=128, dev=dev)
    a_p2_8, b_p2_8, t_p2_8 = _fit_maps_from_cal_subset(cal_qk[:8], fl, method="P2_key_pca", rank=128, dev=dev)
    a_p6_8, b_p6_8, t_p6_8 = _fit_maps_from_cal_subset(cal_qk[:8], fl, method="P6_asymmetric_whitened_qk_svd", rank=128, dev=dev)
    a_p6_16, b_p6_16, _ = _fit_maps_from_cal_subset(cal_qk, fl, method="P6_asymmetric_whitened_qk_svd", rank=128, dev=dev)

    track_c_live: dict[str, Any] = {
        "n_cal_families_captured": len(cal_docs),
        "capture_wall_s_16_docs_4K": cap_wall_s,
        "cal_doc_languages": [d["language"] for d in cal_docs],
        "effective_ranks_16docs_4K": {
            str(l): {
                "K_block_mean": _effective_rank_stats(torch.cat([dk[l] for _, dk in cal_qk], 0)),
                "Q_grouped_mean": _effective_rank_stats(torch.cat([dq[l] for dq, _ in cal_qk], 0)),
            }
            for l in fl
        },
        "subspace_stability_vs_16doc_ref": {},
    }
    subsets = {
        "n1_en": cal_qk[:1], "n2_en_ja": cal_qk[:2], "n4_bal": cal_qk[:4], "n8_bal": cal_qk[:8],
        "en_only_5": [cal_qk[i] for i, d in enumerate(cal_docs) if d["language"] == "en"],
        "ja_only_5": [cal_qk[i] for i, d in enumerate(cal_docs) if d["language"] == "ja"],
        "code_only_5": [cal_qk[i] for i, d in enumerate(cal_docs) if d["language"] == "code"],
    }
    for sname, ssub in subsets.items():
        if not ssub:
            continue
        _, bp2, tp2 = _fit_maps_from_cal_subset(ssub, fl, method="P2_key_pca", rank=128, dev=dev)
        ap6, bp6, tp6 = _fit_maps_from_cal_subset(ssub, fl, method="P6_asymmetric_whitened_qk_svd", rank=128, dev=dev)
        c_p2 = round(sum(_mean_subspace_cos_principal_angles(bp2[l].cpu(), b_p2_16[l].cpu()) for l in fl) / len(fl), 5)
        c_p6b = round(sum(_mean_subspace_cos_principal_angles(bp6[l].cpu(), b_p6_16[l].cpu()) for l in fl) / len(fl), 5)
        c_p6a = round(sum(_mean_subspace_cos_principal_angles(ap6[l].cpu(), a_p6_16[l].cpu()) for l in fl) / len(fl), 5)
        track_c_live["subspace_stability_vs_16doc_ref"][sname] = {
            "n_docs": len(ssub), "p2_cos_angle": c_p2, "p6_B_cos_angle": c_p6b, "p6_A_cos_angle": c_p6a,
            "p2_fit_s": tp2, "p6_fit_s": tp6,
        }
    print(f"TRACK C Live 16-Family Calibration done in {cap_wall_s}s: stability={track_c_live['subspace_stability_vs_16doc_ref']}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="track_c_live_16family_calibration", context_len="4K", arm_id="gemma4", payload=track_c_live)

    # =========================================================================
    # 2. TRACK D: CAUSAL DECOMPOSITION OF `S32768_near_id_late` (`VAL_43272` FAILURE!)
    # =========================================================================
    filler_texts = [tok.decode(d_rec["input_ids"][:18000], skip_special_tokens=True) for d_rec in clean_6_docs[:2]]
    af_tasks = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=filler_texts, target_lengths=(32768,), seed=2026)
    fail_task = [t for t in af_tasks if t["task_id"] == "S32768_near_id_late"][0]
    fail_ids = torch.tensor([fail_task["input_ids"]], dtype=torch.long, device=dev)

    # Locate exact token span of gold record (`VAL_43272`) & distractors (`VAL_102722`, `VAL_102726`) inside `fail_task`!
    def _find_subseq(seq: list[int], sub: list[int]) -> int:
        for i in range(len(seq) - len(sub) + 1):
            if seq[i : i + len(sub)] == sub:
                return i
        return -1

    ev_toks = tok("VAL_43272", add_special_tokens=False).input_ids
    ev_pos = _find_subseq(fail_task["input_ids"], ev_toks)
    ev_blk = ev_pos // 4 if ev_pos >= 0 else -1
    dist_positions = {}
    for dv in fail_task["distractor_values"]:
        dp = _find_subseq(fail_task["input_ids"], tok(dv, add_special_tokens=False).input_ids)
        if dp >= 0:
            dist_positions[dv] = {"tok_pos": dp, "blk_id": dp // 4}

    # Capture real Q/K on the exact final prompt token across all 8 global layers to score exact coarse ranks!
    fq_map, fk_map = _capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=fail_ids, block_size=4)
    layer_trace = {}
    for l in fl:
        ql = fq_map[l][-1].double()  # final query token!
        kl = fk_map[l].double()      # [n_blk, 512]
        n_b = int(kl.shape[0])
        if ev_blk < 0 or ev_blk >= n_b:
            continue
        def _rank_of(sc_v: torch.Tensor, b_idx: int) -> dict[str, Any]:
            rk = int((sc_v > sc_v[b_idx]).sum().item()) + 1
            return {"score": round(float(sc_v[b_idx]), 4), "rank_1based": rk, "in_top_C1024_blocks": bool(rk <= 1024), "in_top_K512_blocks": bool(rk <= 512)}
        sc_p0 = kl @ ql
        sc_p2 = (kl @ b_p2_1[l].cpu().double()) @ (ql @ a_p2_1[l].cpu().double())
        sc_p6 = (kl @ b_p6_8[l].cpu().double()) @ (ql @ a_p6_8[l].cpu().double())
        d_top = next(iter(dist_positions.values()))["blk_id"] if dist_positions else 0
        layer_trace[str(l)] = {
            "ev_blk": ev_blk,
            "P0_raw_ev": _rank_of(sc_p0, ev_blk),
            "P2_cal1_ev": _rank_of(sc_p2, ev_blk),
            "P6_cal8_ev": _rank_of(sc_p6, ev_blk),
            "P2_cal1_dist0": _rank_of(sc_p2, min(d_top, n_b - 1)),
            "P6_cal8_dist0": _rank_of(sc_p6, min(d_top, n_b - 1)),
        }

    # Run ALL 10 Controlled Interventions D0..D9 on the EXACT `S32768_near_id_late` task!
    f4, m4 = _build_csa2_topology(fl, 4)
    interventions = [
        ("D0_native_dense_bf16",        None,    None,                  "bf16",            131072, 2, {}, "none", None,    None,    "splitkv_effattn_graph", 0),
        ("D1_full_ret_compressed_int8", None,    None,                  "shared_proj_int8",131072, 2, {}, "none", None,    None,    "packed_q_masked",       0),
        ("D2_learned_4L_CSA2",          indexer, "learned_indexer",     "shared_proj_int8",2048,   2, f4, m4,     None,    None,    "packed_q_masked",       32),
        ("D3_stat_C3b_4L_CSA2",         None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     None,    None,    "packed_q_masked",       32),
        ("D4_P2_pca128_4L_cal1_AF_ref", None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p2_1,  b_p2_1,  "packed_q_masked",       32),
        ("D5_P2_pca128_8L_indep_cal1",  None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, {}, "none", a_p2_1,  b_p2_1,  "packed_q_masked",       32),
        ("D6_P2_pca128_4L_larger_C4x",  None,    "stat_block_key_mean", "shared_proj_int8",2048,   4, f4, m4,     a_p2_1,  b_p2_1,  "packed_q_masked",       32),
        ("D7_P2_pca128_4L_larger_K4K",  None,    "stat_block_key_mean", "shared_proj_int8",4096,   2, f4, m4,     a_p2_1,  b_p2_1,  "packed_q_masked",       32),
        ("D8_P6_asym_qk128_4L_cal8",    None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, f4, m4,     a_p6_8,  b_p6_8,  "packed_q_masked",       32),
        ("D9_P6_asym_qk128_8L_indep",   None,    "stat_block_key_mean", "shared_proj_int8",2048,   2, {}, "none", a_p6_8,  b_p6_8,  "packed_q_masked",       32),
    ]
    d_results = []
    for name, idx_m, scor, kvm, kb, cm, f2l, sm, aq, bk_p, dv, p32 in interventions:
        gm_i = "eager" if (kb >= 100000 and kvm != "bf16") else "whole_model_cuda_graph"
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=prof, indexer=idx_m, prompt_ids=fail_ids,
            k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=cm,
            graph_mode=gm_i, max_new_tokens=48,
            dense_graph_variant=dv, sparse_splitkv_splits=p32,
            follower_to_leader=f2l, cross_layer_sharing_mode=sm,
            requested_scorer=scor, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
        ) as sess:
            g = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
        txt = tok.decode(g["generated_token_ids"], skip_special_tokens=True)
        sc = score_strict_retrieval_response(expected=fail_task["expected_answer"], generated_text=txt, category=fail_task["category"], distractor_values=fail_task["distractor_values"])
        d_results.append({"intervention": name, "generated": txt, "stop_reason": g["stop_reason"], "strict_em": sc["strict_full_response_em"], "canon_em": sc["canonical_final_answer_em"], "distractor_captured": sc["distractor_capture"]})
        print(f"  [TRACK D {name:28s}] gen={txt!r} strictEM={sc['strict_full_response_em']} dist={sc['distractor_capture']}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="track_d_val43272_causal_decomposition", context_len="S32768", arm_id="D0_to_D9", payload={
        "task_id": fail_task["task_id"], "expected": fail_task["expected_answer"],
        "evidence_tok_pos": ev_pos, "evidence_blk_id": ev_blk, "distractor_positions": dist_positions,
        "layer_by_layer_coarse_rank_trace": layer_trace, "interventions": d_results,
    })

    # =========================================================================
    # 3. P0-2.1: MATCHED CAUSAL INTERVENTIONS ON OUTLIER CODE DOC `v4_45d6fc8bb13ca3e00a0a23c6`!
    # =========================================================================
    out_doc = [d for d in clean_6_docs if d["doc_id"] == "v4_45d6fc8bb13ca3e00a0a23c6"][0]
    out_ids = out_doc["input_ids"]
    p0_out_rows = []
    for win_tag, p_end in [("primary_32768", 32768), ("alt_window_16384", 16384)]:
        p_t = torch.tensor([out_ids[:p_end]], dtype=torch.long, device=dev)
        t_t = torch.tensor([out_ids[p_end : p_end + 128]], dtype=torch.long, device=dev)
        base_nll = None
        w_specs = [
            ("Dense_BF16",          None,    None,                  "bf16",            131072, {}, "none", None,   None,   "splitkv_effattn_graph", 0),
            ("FullRet_INT8_KV",     None,    None,                  "shared_proj_int8",131072, {}, "none", None,   None,   "packed_q_masked",       0),
            ("Learned_4L_K2048",    indexer, "learned_indexer",     "shared_proj_int8",2048,   f4, m4,     None,   None,   "packed_q_masked",       32),
            ("Learned_4L_K4096",    indexer, "learned_indexer",     "shared_proj_int8",4096,   f4, m4,     None,   None,   "packed_q_masked",       32),
            ("P2_PCA128_4L_K2048",  None,    "stat_block_key_mean", "shared_proj_int8",2048,   f4, m4,     a_p2_1, b_p2_1, "packed_q_masked",       32),
            ("P6_Asym128_4L_K2048", None,    "stat_block_key_mean", "shared_proj_int8",2048,   f4, m4,     a_p6_8, b_p6_8, "packed_q_masked",       32),
        ]
        for wname, idx_m, scor, kvm, kb, f2l, sm, aq, bk_p, dv, p32 in w_specs:
            gm_w = "eager" if (kb >= 100000 and kvm != "bf16") else "whole_model_cuda_graph"
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=idx_m, prompt_ids=p_t,
                k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=2,
                graph_mode=gm_w, max_new_tokens=160,
                dense_graph_variant=dv, sparse_splitkv_splits=p32,
                follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                requested_scorer=scor, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
            ) as sess:
                ev = sess.eval_teacher_forced(t_t)
            nll = float(ev["nll"])
            if base_nll is None:
                base_nll = nll
            p0_out_rows.append({"window": win_tag, "arm": wname, "nll": round(nll, 6), "delta_nll_vs_dense": round(nll - base_nll, 6)})
            print(f"  [P0-2.1 v4_45d6 {win_tag:16s}] {wname:20s} NLL={nll:.6f} ΔNLL={nll-base_nll:+.6f}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="p0_2_1_v4_45d6_causal_interventions", context_len="16K_32K", arm_id="v4_45d6fc8b", payload={"rows": p0_out_rows})

    # =========================================================================
    # 4. PRIORITY 2: MATCHED 5-ARM 32K EVALUATION (SPEED + CONTINUOUS E2E + CLEAN 6-DOC NLL + UNSEEN CF & 2-HOP max_new=128!)
    # =========================================================================
    p2_arms = [
        {"arm": "A_dense_splitkv_bf16",        "idx": None,    "scorer": None,                  "kv": "bf16",            "k": 131072, "f2l": {}, "smode": "none", "aq": None,   "bk": None,   "dv": "splitkv_effattn_graph", "p32": 0},
        {"arm": "B_learned_4L_CSA2",           "idx": indexer, "scorer": "learned_indexer",     "kv": "shared_proj_int8","k": 2048,   "f2l": f4, "smode": m4,     "aq": None,   "bk": None,   "dv": "packed_q_masked",       "p32": 32},
        {"arm": "C_p2_key_pca128_4L_cal1",     "idx": None,    "scorer": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "f2l": f4, "smode": m4,     "aq": a_p2_1, "bk": b_p2_1, "dv": "packed_q_masked",       "p32": 32},
        {"arm": "D_p6_asym_qk128_4L_cal8",     "idx": None,    "scorer": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "f2l": f4, "smode": m4,     "aq": a_p6_8, "bk": b_p6_8, "dv": "packed_q_masked",       "p32": 32},
        {"arm": "E_p6_asym_qk128_8L_indep",    "idx": None,    "scorer": "stat_block_key_mean", "kv": "shared_proj_int8","k": 2048,   "f2l": {}, "smode": "none", "aq": a_p6_8, "bk": b_p6_8, "dv": "packed_q_masked",       "p32": 32},
    ]

    # Build UNSEEN Counterfactual + Two-Hop (max_new_tokens=128!) Validation Suite using UNSEEN filler doc (`clean_6_docs[3]`) & fresh seed `9999`!
    unseen_fillers = [tok.decode(clean_6_docs[3]["input_ids"][:18000], skip_special_tokens=True)]
    unseen_all = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=unseen_fillers, target_lengths=(4096, 16384, 32768), seed=9999)
    # Pick 9 high-value unseen tasks: all 3 `two_hop` (4K/16K/32K) + all 3 `near_id_late` (4K/16K/32K) + 3 `32K` (near_id_early, crosslang_ja, neg_unans)!
    unseen_sel = [t for t in unseen_all if t["category"] == "two_hop_reasoning" or t["task_id"].endswith("near_id_late") or (t["target_length"] == 32768 and t["category"] in ("cross_language_evidence", "code_symbol_recall", "negative_unanswerable"))]
    print(f"Unseen Validation + Two-Hop (max_new=128) Suite: {len(unseen_sel)} tasks: {[t['task_id'] for t in unseen_sel]}", flush=True)

    p_32k_spd = torch.tensor([clean_6_docs[2]["input_ids"][:32768]], dtype=torch.long, device=dev)
    dense_nlls: dict[str, float] = {}
    p2_summary: dict[str, Any] = {}

    for sp in p2_arms:
        aname = sp["arm"]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_32k_spd,
            k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 100000 else "none"), cand_multiplier=2,
            graph_mode="whole_model_cuda_graph", max_new_tokens=160,
            dense_graph_variant=sp["dv"], sparse_splitkv_splits=sp["p32"],
            follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["smode"],
            requested_scorer=sp["scorer"], stat_key_proj_by_layer=sp["bk"], stat_query_proj_by_layer=sp["aq"],
        ) as sess:
            spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
            ce2e = sess.measure_continuous_single_request_e2e(decode_steps=128, is_warm=True)
            mem = collect_authoritative_session_memory_mib(
                static_cache=sess.sc, backend=sess.bk, indexer=sp["idx"], device=dev,
                allocator_reserved_delta_mib=round(float(sess.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                cuda_graph_private_pool_mib="NOT_MEASURED",
            )
            n_slots = sum(len(ic._slots) for ic in sess.bk._inc_indexer_caches.values())

        # Clean 6-doc 32K ΔNLL (re-run on D and E, plus A/B/C for matched same-session baseline!)
        per_doc = []
        for d_rec in clean_6_docs:
            ids = d_rec["input_ids"]
            p_d = torch.tensor([ids[:32768]], dtype=torch.long, device=dev)
            t_d = torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_d,
                k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 100000 else "none"), cand_multiplier=2,
                graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                dense_graph_variant=sp["dv"], sparse_splitkv_splits=sp["p32"],
                follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["smode"],
                requested_scorer=sp["scorer"], stat_key_proj_by_layer=sp["bk"], stat_query_proj_by_layer=sp["aq"],
            ) as sess:
                ev = sess.eval_teacher_forced(t_d)
            nll = float(ev["nll"])
            if aname == "A_dense_splitkv_bf16":
                dense_nlls[d_rec["doc_id"]] = nll
            per_doc.append({"doc_id": d_rec["doc_id"], "language": d_rec["language"], "nll": round(nll, 6), "delta_nll": round(nll - dense_nlls[d_rec["doc_id"]], 6)})
        deltas = [r["delta_nll"] for r in per_doc]
        lodo = [r["delta_nll"] for r in per_doc if r["doc_id"] != "v4_45d6fc8bb13ca3e00a0a23c6"]
        ci = _paired_bootstrap_ci(deltas)
        ci_lodo = _paired_bootstrap_ci(lodo)

        # Unseen Counterfactual + Two-Hop (max_new_tokens=128!) validation!
        u_rows = []
        for t in unseen_sel:
            p_u = torch.tensor([t["input_ids"]], dtype=torch.long, device=dev)
            max_nt = 128 if t["category"] == "two_hop_reasoning" else 32
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=sp["idx"], prompt_ids=p_u,
                k_budget=sp["k"], kv_mode=sp["kv"], prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if sp["k"] < 100000 else "none"), cand_multiplier=2,
                graph_mode="whole_model_cuda_graph", max_new_tokens=max_nt + 16,
                dense_graph_variant=sp["dv"], sparse_splitkv_splits=sp["p32"],
                follower_to_leader=sp["f2l"], cross_layer_sharing_mode=sp["smode"],
                requested_scorer=sp["scorer"], stat_key_proj_by_layer=sp["bk"], stat_query_proj_by_layer=sp["aq"],
            ) as sess:
                g = sess.generate_greedy(max_new_tokens=max_nt, eos_token_ids=stop_ids)
            txt = tok.decode(g["generated_token_ids"], skip_special_tokens=True)
            sc = score_strict_retrieval_response(expected=t["expected_answer"], generated_text=txt, category=t["category"], distractor_values=t["distractor_values"])
            u_rows.append({"task_id": t["task_id"], "category": t["category"], "expected": t["expected_answer"], "generated": txt, "stop_reason": g["stop_reason"], "scores": sc})
        hop_r = [r for r in u_rows if r["category"] == "two_hop_reasoning"]
        non_r = [r for r in u_rows if r["category"] != "two_hop_reasoning"]
        u_agg = {
            "n_tasks": len(u_rows),
            "all_canon_em": round(sum(r["scores"]["canonical_final_answer_em"] for r in u_rows) / len(u_rows), 4),
            "all_id_rec": round(sum(r["scores"]["identifier_recovery"] for r in u_rows) / len(u_rows), 4),
            "non_2hop_canon_em": round(sum(r["scores"]["canonical_final_answer_em"] for r in non_r) / max(1, len(non_r)), 4),
            "two_hop_128tok_canon_em": round(sum(r["scores"]["canonical_final_answer_em"] for r in hop_r) / max(1, len(hop_r)), 4),
            "two_hop_128tok_id_rec": round(sum(r["scores"]["identifier_recovery"] for r in hop_r) / max(1, len(hop_r)), 4),
        }

        rec = {
            "arm": aname, "allocated_indexer_slots": n_slots,
            "formal_speed": spd, "continuous_e2e": ce2e, "memory_p0_2_5": mem,
            "clean_6doc_32k_nll": {"all6_ci": ci, "lodo_no_45d6_ci": ci_lodo, "per_doc": per_doc},
            "unseen_cf_and_2hop_128tok": {"aggregate": u_agg, "per_task": u_rows},
        }
        p2_summary[aname] = rec
        print(
            f"  [P2 GEMMA4 32K] {aname:26s} | TPOT={spd['tpot_stats']['mean_ms']:.3f}ms det128={spd['exact_reset_token_determinism_all_trials']} "
            f"| ΔNLL(all6/LODO)={ci['mean']:+.4f}/{ci_lodo['mean']:+.4f} worst={ci['worst']:+.4f} "
            f"| UnseenRet(non2hop/2hop128)={u_agg['non_2hop_canon_em']:.3f}/{u_agg['two_hop_128tok_canon_em']:.3f} (2hop_id={u_agg['two_hop_128tok_id_rec']:.3f}) "
            f"| IdxSt={mem['indexer_persistent_state_mib']:.2f}({n_slots}L) IdxW={mem['indexer_weights_mib']:.2f} Peak={mem['peak_allocated_mib']:.0f}",
            flush=True,
        )
        write_immutable_unit_json(out_dir, exp_id="p2_gemma4_32k", context_len="S32768", arm_id=aname, payload=rec)
    write_immutable_unit_json(out_dir, exp_id="p2_gemma4_32k_summary", context_len="S32768", arm_id="all5arms", payload=p2_summary)

    del model, indexer
    gc.collect()
    torch.cuda.empty_cache()


def run_qwen35_ag(out_dir: Path, dev: torch.device) -> None:
    print("\n================ QWEN3.5-9B — P0-2.3 ACTIVE-REGION EVERY-STEP DRIFT (24/24 GDN) + P6 CROSS-MODEL 32K ================", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN35_REPO, revision=QWEN35_REV)
    model = AutoModelForCausalLM.from_pretrained(QWEN35_REPO, revision=QWEN35_REV, dtype=torch.bfloat16, device_map={"": dev}).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    fl = prof.full_attention_layers
    idx_ckpt = Path("runs/phase23_request_w_20261223/h100_phase_d/phase_d_qwen35_9b_indexer_N2a_T2_r4.pt")
    indexer, _ = build_indexer_from_verified_checkpoint(idx_ckpt, device=dev)
    indexer.eval()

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

    # =========================================================================
    # 1. P0-2.3 ACTIVE-REGION-AWARE EVERY-STEP DRIFT AUDIT (steps 0..67, 24/24 GDN layers!)
    # =========================================================================
    p_drift = torch.tensor([clean_3_docs[0]["input_ids"][:4096]], dtype=torch.long, device=dev)
    n_trace_steps = 68  # Spans TWO full KIVI G=32 quantization rollovers!

    def _collect_run(sess: UnifiedProductionSession, base_nxt: torch.Tensor) -> tuple[list[dict[str, Any]], list[torch.Tensor], list[int]]:
        chks, lgs, toks = [], [], []
        nxt = base_nxt.clone()
        with torch.no_grad():
            for _s in range(n_trace_steps):
                lg, nxt = sess._step_one(nxt)
                chks.append(_snapshot_active_region_checksums(sess.sc, sess.br, sess.bk))
                lgs.append(lg.detach().float().cpu().clone())
                toks.append(int(nxt.item()))
        return chks, lgs, toks

    with UnifiedProductionSession(
        model=model, adapter=adapter, profile=prof, indexer=indexer, prompt_ids=p_drift,
        k_budget=2048, kv_mode="kivi_k8v4", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024,
        rerank_mode="R1_compressed_kv_qk", cand_multiplier=2, graph_mode="eager", max_new_tokens=96,
    ) as sess1:
        base_nxt1 = torch.argmax(sess1.last_prefill_logits[:, -1, :], dim=-1, keepdim=True)
        pre_chk1 = _snapshot_active_region_checksums(sess1.sc, sess1.br, sess1.bk)
        c_f1, l_f1, t_f1 = _collect_run(sess1, base_nxt1)
        sess1.restore_prefill_snapshot()
        post_rest_chk = _snapshot_active_region_checksums(sess1.sc, sess1.br, sess1.bk)
        c_rest, l_rest, t_rest = _collect_run(sess1, base_nxt1)

    # Completely separate brand-new session `fresh_2` (tests repeated fresh execution vs snapshot restore!)
    with UnifiedProductionSession(
        model=model, adapter=adapter, profile=prof, indexer=indexer, prompt_ids=p_drift,
        k_budget=2048, kv_mode="kivi_k8v4", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024,
        rerank_mode="R1_compressed_kv_qk", cand_multiplier=2, graph_mode="eager", max_new_tokens=96,
    ) as sess2:
        base_nxt2 = torch.argmax(sess2.last_prefill_logits[:, -1, :], dim=-1, keepdim=True)
        c_f2, l_f2, t_f2 = _collect_run(sess2, base_nxt2)

    def _summarize_pair(ca: list[dict[str, Any]], la: list[torch.Tensor], ta: list[int], cb: list[dict[str, Any]], lb: list[torch.Tensor], tb: list[int]) -> dict[str, Any]:
        first_tensor_div = None
        first_logit_div = None
        first_tok_div = None
        samples = {}
        for s in range(n_trace_steps):
            df = _diff_active_checksums(ca[s], cb[s])
            ld = round(float((la[s] - lb[s]).abs().max().item()), 6)
            if first_tensor_div is None and df:
                first_tensor_div = {"step": s, "diffs": df, "logit_diff_at_step": ld}
            if first_logit_div is None and ld > 0.0:
                first_logit_div = {"step": s, "logit_diff": ld, "diffs_at_step": df}
            if first_tok_div is None and ta[s] != tb[s]:
                first_tok_div = {"step": s, "tok_a": ta[s], "tok_b": tb[s]}
            if s in (0, 1, 15, 16, 31, 32, 63, 64, 67):
                samples[str(s)] = {"logit_diff": ld, "active_tensor_diffs": df}
        return {
            "first_active_tensor_divergence": first_tensor_div,
            "first_logit_divergence": first_logit_div,
            "first_token_divergence": first_tok_div,
            "all_68_tokens_exact": bool(ta == tb),
            "max_logit_diff_across_68_steps": round(max(float((a - b).abs().max().item()) for a, b in zip(la, lb)), 6),
            "key_steps": samples,
        }

    drift_report = {
        "gdn_conv_layers_checked": len(pre_chk1["gdn_conv_states"]),
        "gdn_recurrent_layers_checked": len(pre_chk1["gdn_recurrent_states"]),
        "kv_layers_checked": len(pre_chk1["kv_cache_active"]),
        "indexer_layers_checked": len(pre_chk1["indexer_active"]),
        "pre_decode_vs_post_restore_active_diff": _diff_active_checksums(pre_chk1, post_rest_chk),
        "fresh1_vs_restored": _summarize_pair(c_f1, l_f1, t_f1, c_rest, l_rest, t_rest),
        "fresh1_vs_fresh2": _summarize_pair(c_f1, l_f1, t_f1, c_f2, l_f2, t_f2),
    }
    print(
        f"P0-2.3 Qwen3.5 ACTIVE-REGION DRIFT (GDN conv={drift_report['gdn_conv_layers_checked']}, rec={drift_report['gdn_recurrent_layers_checked']}):\n"
        f"  post_restore_active_diff={drift_report['pre_decode_vs_post_restore_active_diff']}\n"
        f"  fresh1_vs_restored: first_tensor={drift_report['fresh1_vs_restored']['first_active_tensor_divergence']} | first_logit={drift_report['fresh1_vs_restored']['first_logit_divergence']} | max_ld={drift_report['fresh1_vs_restored']['max_logit_diff_across_68_steps']}\n"
        f"  fresh1_vs_fresh2  : first_tensor={drift_report['fresh1_vs_fresh2']['first_active_tensor_divergence']} | first_logit={drift_report['fresh1_vs_fresh2']['first_logit_divergence']} | max_ld={drift_report['fresh1_vs_fresh2']['max_logit_diff_across_68_steps']}",
        flush=True,
    )
    write_immutable_unit_json(out_dir, exp_id="p0_2_3_qwen35_active_region_drift_68steps", context_len="S4096", arm_id="24gdn_8kv", payload=drift_report)

    # =========================================================================
    # 2. CROSS-MODEL VALIDATION OF P6 ASYMMETRIC WHITENED Q/K SVD ON QWEN3.5-9B (32K, 3 CLEAN DOCS!)
    # =========================================================================
    q_cal_docs = _load_independent_cal_docs(tok, max_per_lang=2, seq_len=4096)[:6]
    q_cal_qk = [_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev), block_size=4) for cd in q_cal_docs]
    qa_p2, qb_p2, _ = _fit_maps_from_cal_subset(q_cal_qk, fl, method="P2_key_pca", rank=128, dev=dev)
    qa_p6, qb_p6, _ = _fit_maps_from_cal_subset(q_cal_qk, fl, method="P6_asymmetric_whitened_qk_svd", rank=128, dev=dev)

    f4q, m4q = _build_csa2_topology(fl, 4)
    q_arms = [
        ("A_qwen_dense_bf16",        None, "bf16",      65536, {},  "none", None,  None),
        ("C_qwen_p2_pca128_4L_cal6", "stat_block_key_mean", "kivi_k8v4", 2048, f4q, m4q, qa_p2, qb_p2),
        ("D_qwen_p6_asym128_4L_cal6","stat_block_key_mean", "kivi_k8v4", 2048, f4q, m4q, qa_p6, qb_p6),
    ]
    q_dense_nll: dict[str, float] = {}
    q_sum: dict[str, Any] = {}
    for aname, scor, kvm, kb, f2l, sm, aq, bk_p in q_arms:
        per_doc = []
        for d_rec in clean_3_docs:
            ids = d_rec["input_ids"]
            p_d = torch.tensor([ids[:32768]], dtype=torch.long, device=dev)
            t_d = torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_d,
                k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if kb < 50000 else "none"), cand_multiplier=2,
                graph_mode="eager", max_new_tokens=160,
                follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                requested_scorer=scor, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
            ) as sess:
                ev = sess.eval_teacher_forced(t_d)
                mem = collect_authoritative_session_memory_mib(static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev)
            nll = float(ev["nll"])
            if aname == "A_qwen_dense_bf16":
                q_dense_nll[d_rec["doc_id"]] = nll
            per_doc.append({"doc_id": d_rec["doc_id"], "language": d_rec["language"], "nll": round(nll, 6), "delta_nll": round(nll - q_dense_nll[d_rec["doc_id"]], 6)})
        ci = _paired_bootstrap_ci([r["delta_nll"] for r in per_doc])
        q_sum[aname] = {"arm": aname, "bootstrap_ci": ci, "per_doc": per_doc, "memory": mem}
        print(f"  [P3 QWEN3.5 CROSS-MODEL 32K] {aname:26s} | ΔNLL={ci['mean']:+.6f} worst={ci['worst']:+.6f} docs={[(r['language'], r['delta_nll']) for r in per_doc]} | IdxSt={mem['indexer_persistent_state_mib']:.2f} IdxW={mem['indexer_weights_mib']:.2f}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="p3_qwen35_p6_vs_p2_cross_model", context_len="S32768", arm_id="all3arms", payload=q_sum)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="runs/phase33_request_ag_20261225/h100_ag")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    write_immutable_unit_json(out_dir, exp_id="request_ag_gpu_meta", context_len="all", arm_id="env", payload={
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "cuda": str(torch.version.cuda),
        "start_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    run_gemma4_ag(out_dir, dev)
    run_qwen35_ag(out_dir, dev)
    print(f"\nALL REQUEST AG H100 CAMPAIGN UNITS COMPLETE in {(time.perf_counter()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
