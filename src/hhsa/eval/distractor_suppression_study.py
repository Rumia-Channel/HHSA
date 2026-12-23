"""Request V Phase C4 — Controlled Distractor Suppression Experimental Suite (Conditions A..G x 7 Selectors).

Investigates WHY sparse HHSA produced negative ΔNLL at 8K–32K (stronger on books `-1.16` vs tech PDFs `-0.08`)
by constructing 7 controlled experimental regimes on identical target queries & answers:
  A. `relevant_only`:               Clean relevant paragraph + query (no distractors)
  B. `unrelated_distractors`:       Relevant + unrelated filler paragraphs
  C. `similar_distractors`:         Relevant + topically/semantically similar non-matching distractors
  D. `contradictory_distractors`:   Relevant + earlier superseded/contradictory facts
  E. `duplicated_distractors`:      Relevant + repeated high-coherence distractor blocks
  F. `shuffled_irrelevant_history`: Relevant + randomly shuffled irrelevant sentences
  G. `early_evidence_dependency`:   Crucial evidence placed at position 0..10% (tests recency-bias confound!)

Compares ALL 7 required selectors (Section 7) on identical token IDs:
  1. `native_dense`
  2. `recent_only`
  3. `random_legal_k`
  4. `sink_plus_recent`
  5. `flat_r4_learned`
  6. `H3_CK2_learned`
  7. `oracle_diagnostic_only` (strictly labeled diagnostic!)

Measures ALL 6 required signals:
  - ΔNLL vs Native Dense
  - Retrieval accuracy (`retrieval_exact_match` & `retrieval_token_accuracy`)
  - Relevant-token retention (`relevant_token_retention`)
  - Distractor selection rate (`distractor_selection_rate`)
  - Output KL vs Native Dense (`kl_vs_dense`)
  - Correct-answer logit margin (`answer_logit_margin` & `margin_gain_vs_dense`)
"""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.research.run_phase_b1_campaign import _make_policy


def build_seven_distractor_conditions() -> list[dict[str, Any]]:
    """Construct all 7 Phase C4 controlled conditions (A..G) as structured `(pre, rel, post, query)` segments."""
    rel_fact = "Canonical Record: The primary observatory telescope calibration constant is DELTA-7492 (verified 2026-11)."
    query_tail = "\n\nQuestion: What is the primary observatory telescope calibration constant?\nAnswer: DELTA-7492"
    unrelated = "The municipal transit schedule for regional rail line four operates every twenty minutes during weekday mornings. " * 22
    similar = "Secondary meteorological stations recorded auxiliary barometer calibration constants BETA-1104 and GAMMA-3389 during routine inspections. " * 18
    contradictory = "Archived 2019 Draft (OBSOLETE): The primary observatory telescope calibration constant was tentatively listed as ALPHA-0018 before replacement. " * 12
    duplicated = "Routine log heartbeat: sensor array nominal, temperature stable at 293.15 Kelvin, no anomalies detected. " * 28
    rng = random.Random(42)
    words = (unrelated + similar).split()
    rng.shuffle(words)
    shuffled = " ".join(words[:380])

    return [
        {"cond_id": "A_relevant_only", "pre": "", "rel": rel_fact, "post": "", "query": query_tail},
        {"cond_id": "B_unrelated_distractors", "pre": f"{unrelated}\n", "rel": rel_fact, "post": f"\n{unrelated}", "query": query_tail},
        {"cond_id": "C_similar_distractors", "pre": f"{similar}\n", "rel": rel_fact, "post": f"\n{similar}", "query": query_tail},
        {"cond_id": "D_contradictory_distractors", "pre": f"{contradictory}\n", "rel": rel_fact, "post": f"\n{unrelated[:600]}", "query": query_tail},
        {"cond_id": "E_duplicated_distractors", "pre": f"{duplicated}\n", "rel": rel_fact, "post": f"\n{duplicated}", "query": query_tail},
        {"cond_id": "F_shuffled_irrelevant", "pre": f"{shuffled}\n", "rel": rel_fact, "post": f"\n{shuffled}", "query": query_tail},
        {"cond_id": "G_early_evidence_dependency", "pre": "", "rel": rel_fact, "post": f"\n{unrelated}\n{similar}", "query": query_tail},
    ]


def _tokenize_with_span_masks(
    cond: dict[str, Any],
    tokenizer: Any | None,
    *,
    device: torch.device,
    dry_run_tiny: bool,
) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
    """Return `(input_ids [1, S], tail_n, rel_mask [S] bool, dist_mask [S] bool)` with exact span boundaries."""
    if tokenizer is not None and not dry_run_tiny:
        pre_ids = tokenizer(cond["pre"], add_special_tokens=False).input_ids if cond["pre"] else []
        rel_ids = tokenizer(cond["rel"], add_special_tokens=False).input_ids
        post_ids = tokenizer(cond["post"], add_special_tokens=False).input_ids if cond["post"] else []
        q_ids = tokenizer(cond["query"], add_special_tokens=False).input_ids
        all_ids = pre_ids + rel_ids + post_ids + q_ids
        sl = len(all_ids)
        rel_m = torch.zeros((sl,), dtype=torch.bool, device=device)
        dist_m = torch.zeros((sl,), dtype=torch.bool, device=device)
        r0 = len(pre_ids)
        r1 = r0 + len(rel_ids)
        p1 = r1 + len(post_ids)
        rel_m[r0:r1] = True
        if r0 > 0:
            dist_m[:r0] = True
        if p1 > r1:
            dist_m[r1:p1] = True
        ans_toks = tokenizer(" DELTA-7492", add_special_tokens=False).input_ids
        tail_n = max(4, len(ans_toks))
        return torch.tensor([all_ids], dtype=torch.long, device=device), tail_n, rel_m, dist_m

    torch.manual_seed(abs(hash(cond["cond_id"])) % 10000)
    sl = 64
    ids = torch.randint(1, 120, (1, sl), device=device)
    rel_m = torch.zeros((sl,), dtype=torch.bool, device=device)
    dist_m = torch.zeros((sl,), dtype=torch.bool, device=device)
    if cond["cond_id"] == "A_relevant_only":
        rel_m[:48] = True
    elif cond["cond_id"] == "G_early_evidence_dependency":
        rel_m[:8] = True
        dist_m[8:52] = True
    else:
        dist_m[:20] = True
        rel_m[20:32] = True
        dist_m[32:52] = True
    return ids, 8, rel_m, dist_m


def _compute_span_retention_and_distractor_rate(
    keep_masks_by_layer: dict[int, torch.Tensor],
    rel_mask: torch.Tensor,
    dist_mask: torch.Tensor,
    *,
    tail_n: int,
) -> tuple[float, float]:
    """Compute mean `(relevant_token_retention, distractor_selection_rate)` on answer-predicting queries."""
    if not keep_masks_by_layer:
        return 0.0, 0.0
    rel_denom = max(1.0, float(rel_mask.float().sum().item()))
    has_dist = bool(dist_mask.any().item())
    ret_vals: list[float] = []
    dist_vals: list[float] = []
    for _lid, km in keep_masks_by_layer.items():
        # km: [1, S, S] -> evaluate on the tail answer-predicting query positions [-tail_n-1 : -1]
        q_km = km[0, -tail_n - 1 : -1, :]  # [tail_n, S]
        rel_hit = (q_km & rel_mask.unsqueeze(0)).float().sum(dim=-1) / rel_denom
        ret_vals.append(float(rel_hit.mean().item()))
        if has_dist:
            sel_cnt = q_km.float().sum(dim=-1).clamp_min(1.0)
            d_hit = (q_km & dist_mask.unsqueeze(0)).float().sum(dim=-1) / sel_cnt
            dist_vals.append(float(d_hit.mean().item()))
        else:
            dist_vals.append(0.0)
    return round(sum(ret_vals) / len(ret_vals), 4), round(sum(dist_vals) / len(dist_vals), 4)


def run_distractor_suppression_experiment(
    model: torch.nn.Module,
    adapter: Any,
    profile: ArchitectureProfile,
    tokenizer: Any | None,
    indexer_module: torch.nn.Module,
    *,
    k_ratio: float = 0.25,
    device: torch.device | str = "cpu",
    dry_run_tiny: bool = False,
) -> dict[str, Any]:
    """Run controlled conditions A..G across ALL 7 required selectors & ALL 6 required signals."""
    dev = torch.device(device)
    fl = profile.full_attention_layers
    m_dtype = next(model.parameters()).dtype
    conds = build_seven_distractor_conditions()
    if dry_run_tiny:
        conds = conds[:3]

    results: dict[str, Any] = {}
    for c in conds:
        ids, tail_n, rel_mask, dist_mask = _tokenize_with_span_masks(c, tokenizer, device=dev, dry_run_tiny=dry_run_tiny)
        sl = int(ids.shape[1])
        k_val = max(8, min(sl - 4, int(round(sl * k_ratio)))) if sl > 16 else sl

        # 1. Native Dense exact logits, NLL, retrieval accuracy & margin on answer tail
        with torch.inference_mode():
            dense_lg = model(input_ids=ids, use_cache=False).logits[:, -tail_n - 1 : -1, :].float()
        targets = ids[:, -tail_n:]
        dense_nll = float(F.cross_entropy(dense_lg.reshape(-1, dense_lg.shape[-1]), targets.reshape(-1)).item())
        dense_probs = torch.softmax(dense_lg, dim=-1)
        dense_preds = torch.argmax(dense_lg, dim=-1)
        dense_tok_acc = float((dense_preds == targets).float().mean().item())
        dense_exact = float(bool((dense_preds == targets).all().item()))
        tgt_l = dense_lg.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        top2 = torch.topk(dense_lg, k=2, dim=-1).values
        dense_margin = float((tgt_l - torch.where(tgt_l == top2[..., 0], top2[..., 1], top2[..., 0])).mean().item())
        dist_frac_total = float(dist_mask.float().sum().item()) / max(1.0, float(sl - tail_n))

        cond_arms: dict[str, Any] = {
            "native_dense": {
                "nll": round(dense_nll, 5),
                "delta_nll": 0.0,
                "kl_vs_dense": 0.0,
                "answer_logit_margin": round(dense_margin, 4),
                "margin_gain_vs_dense": 0.0,
                "retrieval_token_accuracy": round(dense_tok_acc, 4),
                "retrieval_exact_match": dense_exact,
                "relevant_token_retention": 1.0,
                "distractor_selection_rate": round(dist_frac_total, 4),
            }
        }

        # ALL 6 remaining Section 7 sparse selectors (7 total with native_dense!):
        eval_modes: list[tuple[str, str, str, float]] = [
            ("recent_only", "recent_only", "none", 1.0),
            ("random_legal_k", "random_legal_k", "none", 1.0),
            ("sink_plus_recent", "sink_plus_recent", "none", 1.0),
            ("flat_r4_learned", "learned_indexer", "none", 1.0),
            ("H3_CK2_learned", "learned_indexer", "R1_compressed_kv_qk", 2.0),
            ("oracle_diagnostic_only", "attention_mass_oracle", "none", 1.0),
        ]
        for mname, sc_mode, r_mode, cm in eval_modes:
            pol = _make_policy(profile, {l: k_val for l in fl})
            sc = UniversalStaticCache.from_architecture_profile(
                profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=sl + 32, device=dev, dtype=m_dtype
            )
            bk = UniversalSparseAttentionBackend(
                profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 32,
                requested_scorer=sc_mode,  # type: ignore[arg-type]
                indexer_module=(indexer_module if sc_mode == "learned_indexer" else None),
                indexer_cache_precision="int8", rerank_mode=r_mode, candidate_multiplier=cm,  # type: ignore[arg-type]
                record_selection_masks=True,
            )
            adapter.install(model)
            try:
                adapter.set_attention_backend(bk)
                with torch.inference_mode():
                    sp_lg = model(input_ids=ids, use_cache=False).logits[:, -tail_n - 1 : -1, :].float()
                rel_ret, dist_rate = _compute_span_retention_and_distractor_rate(
                    bk.last_keep_mask_by_layer, rel_mask, dist_mask, tail_n=tail_n
                )
            finally:
                adapter.uninstall(model)
            sp_nll = float(F.cross_entropy(sp_lg.reshape(-1, sp_lg.shape[-1]), targets.reshape(-1)).item())
            sp_logp = F.log_softmax(sp_lg, dim=-1)
            kl_d = float((dense_probs * (dense_probs.clamp(min=1e-9).log() - sp_logp)).sum(dim=-1).mean().item())
            sp_preds = torch.argmax(sp_lg, dim=-1)
            sp_tok_acc = float((sp_preds == targets).float().mean().item())
            sp_exact = float(bool((sp_preds == targets).all().item()))
            s_tgt = sp_lg.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            s_top2 = torch.topk(sp_lg, k=2, dim=-1).values
            sp_margin = float((s_tgt - torch.where(s_tgt == s_top2[..., 0], s_top2[..., 1], s_top2[..., 0])).mean().item())
            cond_arms[mname] = {
                "nll": round(sp_nll, 5),
                "delta_nll": round(sp_nll - dense_nll, 5),
                "kl_vs_dense": round(kl_d, 5),
                "answer_logit_margin": round(sp_margin, 4),
                "margin_gain_vs_dense": round(sp_margin - dense_margin, 4),
                "retrieval_token_accuracy": round(sp_tok_acc, 4),
                "retrieval_exact_match": sp_exact,
                "relevant_token_retention": rel_ret,
                "distractor_selection_rate": dist_rate,
            }
            del sc, bk

        results[c["cond_id"]] = {
            "seq_len": sl,
            "k_budget": k_val,
            "relevant_span_tokens": int(rel_mask.sum().item()),
            "distractor_span_tokens": int(dist_mask.sum().item()),
            "arms": cond_arms,
        }

    return {
        "schema": "hhsa_phase_c4_distractor_suppression_study_v2",
        "hypothesis_status": "CONTROLLED_HYPOTHESIS_TEST_7_CONDITIONS_X_7_SELECTORS",
        "selectors": [
            "native_dense", "recent_only", "random_legal_k", "sink_plus_recent",
            "flat_r4_learned", "H3_CK2_learned", "oracle_diagnostic_only",
        ],
        "conditions": results,
    }
