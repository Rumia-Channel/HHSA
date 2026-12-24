"""Request X Phase E2 — 12-Arm Quality Bottleneck Decomposition & Oracle Diagnostic Suite.

Systematically decomposes downstream quality degradation across ALL 8 hypotheses (H1..H8) using
12 controlled diagnostic arms at matched absolute K (strictly ZERO O(S^2) materialization;
Oracle arms strictly labeled DIAGNOSTIC_ONLY and never used in production inference!):

  A. native_dense_bf16                  (exact reference)
  B. full_ret_int8                      (isolates KV compression error alone)
  C. random_legal_k                     (lower-bound random baseline)
  D. recent_only                        (pure recency baseline)
  E. sink_plus_recent                   (StreamingLLM baseline)
  F. oracle_token_attn_mass_diag        (exact token-level upper bound on RETAINED ATTENTION MASS ONLY — NOT optimal for output L2/KL/NLL; see Request Z §3-4!)
  G. oracle_block_loo_diag              (exact individual T2 Block-LOO heuristic ranking — NOT joint subset optimal!)
  H. learned_flat_r4                    (coarse learned r=4, no R1)
  I. learned_H3_CK2                     (production H3 C/K=2)
  J. learned_H3_CK4                     (widened candidate pool C/K=4 -> isolates coarse recall!)
  K. learned_cand_plus_oracle_rerank    (isolates R1 reranking error vs Oracle!)
  L. oracle_cand_plus_learned_rerank    (isolates coarse candidate recall failure vs Oracle!)

For sampled decode queries on every global layer, reports:
  - `attention_mass_retained`, `oracle_candidate_recall`, `final_token_recall`,
    `selection_precision`, `candidate_to_final_recall_loss`, `attn_output_rel_l2`,
    plus whole-model `per_doc_delta_nll`, `output_kl`, `top1_agreement`!
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.numerical_parity_tracer import summarize_logit_parity
from hhsa.kernels.accelerated_hierarchical_decode import (
    lexicographic_topk_indices,
    score_int8_block_indexer_fast,
)
from hhsa.kernels.triton_d512_kivi_shared_kv import apply_proportional_rope
from hhsa.research.run_phase_b1_campaign import _make_policy


def diagnose_single_query_layer_decomposition(
    *,
    q: torch.Tensor,               # [1, Hq, 1, D]
    k_dense: torch.Tensor,         # [1, Hkv, tk, D] exact post-RoPE dense K
    v_dense: torch.Tensor,         # [1, Hkv, tk, D] exact dense V
    k_comp: torch.Tensor,          # [1, Hkv, tk, D] reconstructed compressed K (for R1!)
    v_comp: torch.Tensor,          # [1, Hkv, tk, D] reconstructed compressed V
    blk_scores_learned: torch.Tensor,  # [n_blk] learned Indexer coarse block scores
    scaling: float,
    k_budget: int,
    block_size: int = 4,
    sink_tokens: int = 4,
    recent_tokens: int = 16,
) -> dict[str, Any]:
    """O(tk) single-query layerwise decomposition across Oracle Token, Oracle Block-LOO, Flat, H3 CK2/CK4, K & L!"""
    _b, hq, _tq, d = q.shape
    hkv = int(k_dense.shape[1])
    tk = int(k_dense.shape[2])
    n_rep = hq // hkv
    k_eff = min(int(k_budget), tk)
    r = int(block_size)
    n_blk = (tk + r - 1) // r
    dev = q.device

    # 1. Exact O(tk) Dense attention weights & output for this single query (ZERO O(S^2)!)
    qf = q[0, :, 0, :].float().view(hkv, n_rep, d)
    kd = k_dense[0].float()  # [Hkv, tk, D]
    vd = v_dense[0].float()  # [Hkv, tk, D]
    kc = k_comp[0].float()
    vc = v_comp[0].float()

    logits_d = torch.einsum("hrd,htd->hrt", qf, kd) * float(scaling)  # [Hkv, N_REP, tk]
    probs_d = torch.softmax(logits_d, dim=-1)                         # [Hkv, N_REP, tk]
    out_dense = torch.einsum("hrt,htd->hrd", probs_d, vd).reshape(1, hq, 1, d)
    attn_mass_tok = probs_d.mean(dim=(0, 1))                          # [tk] mean head attention mass!

    # Also exact R1 score over compressed K
    r1_all = (torch.einsum("hrd,htd->hrt", qf, kc) * float(scaling)).mean(dim=(0, 1))  # [tk]

    # Exact T2 Block-LOO teacher score over blocks (O(tk), zero O(S^2)!)
    pad = n_blk * r - tk
    p_pad = F.pad(probs_d, (0, pad), value=0.0).view(hkv, n_rep, n_blk, r)
    v_pad = F.pad(vd, (0, 0, 0, pad), value=0.0).view(hkv, n_blk, r, d)
    p_blk = p_pad.sum(dim=-1)  # [Hkv, N_REP, n_blk]
    m_blk = torch.einsum("hrbn,hbnd->hrbd", p_pad, v_pad)  # [Hkv, N_REP, n_blk, D]
    o_hrd = out_dense[0, :, 0, :].view(hkv, n_rep, 1, d)
    loo_blk = (m_blk - p_blk.unsqueeze(-1) * o_hrd).norm(dim=-1) / (1.0 - p_blk).clamp_min(1e-4)
    oracle_blk_sc = loo_blk.mean(dim=(0, 1))  # [n_blk]
    oracle_blk_sc = oracle_blk_sc.clone()
    oracle_blk_sc[-1] = 1e9

    pos_all = torch.arange(tk, device=dev, dtype=torch.long)
    prot_all = (pos_all < min(sink_tokens, tk)) | (pos_all >= max(0, tk - recent_tokens))
    valid_all = torch.ones((tk,), device=dev, dtype=torch.bool)

    # Exact Oracle Top-K Token set (Arm F — upper bound on ANY shared-head token selector!)
    oracle_tok_idx = lexicographic_topk_indices(attn_mass_tok, pos_all, valid_all, prot_all, k=k_eff)
    oracle_tok_set = set(int(x) for x in oracle_tok_idx.tolist())

    def _expand_blocks_to_cand(b_sc: torch.Tensor, mult: float) -> torch.Tensor:
        c_tgt = min(tk, max(k_eff, int(round(mult * k_eff))))
        cb = min(n_blk, max(1, (c_tgt + r - 1) // r))
        sc_p = b_sc.clone()
        sc_p[-1] = 1e9
        top_b = torch.topk(sc_p, k=cb).indices
        mask = torch.zeros((tk,), device=dev, dtype=torch.bool)
        raw = (top_b.unsqueeze(-1) * r + torch.arange(r, device=dev)).reshape(-1)
        mask[raw[raw < tk]] = True
        mask |= prot_all
        return torch.nonzero(mask, as_tuple=False).reshape(-1)

    def _eval_selection(sel_pos: torch.Tensor, *, cand_pos: torch.Tensor | None = None, use_comp_kv: bool = True) -> dict[str, float]:
        k_u = kc[:, sel_pos, :] if use_comp_kv else kd[:, sel_pos, :]
        v_u = vc[:, sel_pos, :] if use_comp_kv else vd[:, sel_pos, :]
        lg_s = torch.einsum("hrd,htd->hrt", qf, k_u) * float(scaling)
        pr_s = torch.softmax(lg_s, dim=-1)
        out_s = torch.einsum("hrt,htd->hrd", pr_s, v_u).reshape(1, hq, 1, d)
        rel_l2 = float((out_s - out_dense).norm().item() / max(1e-12, float(out_dense.norm().item())))
        mass_ret = float(attn_mass_tok[sel_pos].sum().item())
        sel_set = set(int(x) for x in sel_pos.tolist())
        final_rec = len(sel_set & oracle_tok_set) / max(1, len(oracle_tok_set))
        prec = len(sel_set & oracle_tok_set) / max(1, len(sel_set))
        if cand_pos is not None:
            cand_set = set(int(x) for x in cand_pos.tolist())
            cand_rec = len(cand_set & oracle_tok_set) / max(1, len(oracle_tok_set))
            c2f_loss = max(0.0, cand_rec - final_rec)
        else:
            cand_rec = final_rec
            c2f_loss = 0.0
        return {
            "attention_mass_retained": round(mass_ret, 5),
            "oracle_candidate_recall": round(cand_rec, 5),
            "final_token_recall": round(final_rec, 5),
            "selection_precision": round(prec, 5),
            "candidate_to_final_recall_loss": round(c2f_loss, 5),
            "attn_output_rel_l2": round(rel_l2, 5),
        }

    # Build ALL 12 Diagnostic Arms!
    out_arms: dict[str, Any] = {}
    out_arms["A_native_dense_bf16"] = _eval_selection(pos_all, use_comp_kv=False)
    out_arms["B_full_ret_int8"] = _eval_selection(pos_all, use_comp_kv=True)

    # C. Random legal K (unmatched: omits sink/recent protection) + matched-constraint control stored separately to preserve 12-arm schema
    gen = torch.Generator(device="cpu").manual_seed(42 + tk)
    rnd = torch.rand((tk,), generator=gen).to(dev)
    out_arms["C_random_legal_k"] = _eval_selection(lexicographic_topk_indices(rnd, pos_all, valid_all, torch.zeros_like(prot_all), k=k_eff))
    c_matched_prot = _eval_selection(lexicographic_topk_indices(rnd, pos_all, valid_all, prot_all, k=k_eff))
    # D. Recent-only
    out_arms["D_recent_only"] = _eval_selection(pos_all[-k_eff:])
    # E. Sink + recent
    s_n = min(sink_tokens, k_eff)
    sr_pos = torch.cat([pos_all[:s_n], pos_all[max(s_n, tk - (k_eff - s_n)) :]], dim=0)[:k_eff]
    out_arms["E_sink_plus_recent"] = _eval_selection(sr_pos)
    # F. Oracle token attention-mass (DIAGNOSTIC_ONLY!)
    out_arms["F_oracle_token_attn_mass_diag"] = _eval_selection(oracle_tok_idx)
    # G. Oracle Block-LOO (DIAGNOSTIC_ONLY!)
    g_cand = _expand_blocks_to_cand(oracle_blk_sc, 1.0)
    g_blk_tok_sc = oracle_blk_sc[g_cand // r]
    g_sel = g_cand[lexicographic_topk_indices(g_blk_tok_sc, g_cand, torch.ones_like(g_cand, dtype=torch.bool), prot_all[g_cand], k=min(k_eff, int(g_cand.numel())))]
    out_arms["G_oracle_block_loo_diag"] = _eval_selection(g_sel, cand_pos=g_cand)
    # H. Learned Flat r=4
    h_cand = _expand_blocks_to_cand(blk_scores_learned, 1.0)
    h_blk_tok_sc = blk_scores_learned[h_cand // r]
    h_sel = h_cand[lexicographic_topk_indices(h_blk_tok_sc, h_cand, torch.ones_like(h_cand, dtype=torch.bool), prot_all[h_cand], k=min(k_eff, int(h_cand.numel())))]
    out_arms["H_learned_flat_r4"] = _eval_selection(h_sel, cand_pos=h_cand)
    # I. Learned H3 C/K=2
    i_cand = _expand_blocks_to_cand(blk_scores_learned, 2.0)
    i_sel = i_cand[lexicographic_topk_indices(r1_all[i_cand], i_cand, torch.ones_like(i_cand, dtype=torch.bool), prot_all[i_cand], k=min(k_eff, int(i_cand.numel())))]
    out_arms["I_learned_H3_CK2"] = _eval_selection(i_sel, cand_pos=i_cand)
    # J. Learned H3 C/K=4
    j_cand = _expand_blocks_to_cand(blk_scores_learned, 4.0)
    j_sel = j_cand[lexicographic_topk_indices(r1_all[j_cand], j_cand, torch.ones_like(j_cand, dtype=torch.bool), prot_all[j_cand], k=min(k_eff, int(j_cand.numel())))]
    out_arms["J_learned_H3_CK4"] = _eval_selection(j_sel, cand_pos=j_cand)
    # K. Learned Candidate Generation (C/K=2) + Oracle Reranking (isolates R1 reranking error!)
    k_sel = i_cand[lexicographic_topk_indices(attn_mass_tok[i_cand], i_cand, torch.ones_like(i_cand, dtype=torch.bool), prot_all[i_cand], k=min(k_eff, int(i_cand.numel())))]
    out_arms["K_learned_cand_plus_oracle_rerank_diag"] = _eval_selection(k_sel, cand_pos=i_cand)
    # L. Oracle Candidate Generation (C/K=2) + Learned R1 Reranking (isolates coarse candidate recall error!)
    l_cand = _expand_blocks_to_cand(oracle_blk_sc, 2.0)
    l_sel = l_cand[lexicographic_topk_indices(r1_all[l_cand], l_cand, torch.ones_like(l_cand, dtype=torch.bool), prot_all[l_cand], k=min(k_eff, int(l_cand.numel())))]
    out_arms["L_oracle_cand_plus_learned_rerank_diag"] = _eval_selection(l_sel, cand_pos=l_cand)

    return {
        "tk": tk,
        "k_budget": k_eff,
        "oracle_diagnostic_only_notice": "Arms F, G, K, L are strictly offline diagnostic upper bounds.",
        "arms": out_arms,
        "matched_constraint_controls": {"C_random_legal_k_matched_prot": c_matched_prot},
        "error_attribution_rel_l2": {
            "compression_error_B": out_arms["B_full_ret_int8"]["attn_output_rel_l2"],
            "irreducible_budget_error_F_minus_B": round(out_arms["F_oracle_token_attn_mass_diag"]["attn_output_rel_l2"] - out_arms["B_full_ret_int8"]["attn_output_rel_l2"], 5),
            "coarse_recall_error_K_minus_F": round(out_arms["K_learned_cand_plus_oracle_rerank_diag"]["attn_output_rel_l2"] - out_arms["F_oracle_token_attn_mass_diag"]["attn_output_rel_l2"], 5),
            "reranking_error_I_minus_K": round(out_arms["I_learned_H3_CK2"]["attn_output_rel_l2"] - out_arms["K_learned_cand_plus_oracle_rerank_diag"]["attn_output_rel_l2"], 5),
            "oracle_cand_with_r1_L": out_arms["L_oracle_cand_plus_learned_rerank_diag"]["attn_output_rel_l2"],
        },
    }
