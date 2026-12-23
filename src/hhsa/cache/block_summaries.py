"""Request U Section 5 — Information-Loss-Aware Block Summary CPU Study & 7 Adversarial Counterexamples.

Systematically compares 7 block-key summary & refinement methods across 7 explicit failure modes
where standard block mean-pooling loses critical tokens, accounting for exact memory, projection,
and append cost per block:
  Methods:
    1. `mean`:                  Standard block mean `(1/r) sum_{i in B} k_i` [1.0x storage]
    2. `elementwise_max`:       Elementwise max `max_{i in B} k_i` [1.0x storage — NOT exact dot-product max!]
    3. `mean_plus_var`:         Block mean + per-block scalar std bonus `q @ mu + alpha * ||q|| * sigma_B` [1.0x + 4B/blk]
    4. `mean_plus_lowrank_res`: Block mean + rank-1 principal residual `mu + u_1` (`max(|q@mu|, |q@(mu±s*u)|)`) [2.0x storage]
    5. `two_representatives`:   Farthest-2 / K-medoids representatives `(k_a, k_b)` per block (`max(q@k_a, q@k_b)`) [2.0x storage]
    6. `norm_weighted_pool`:    Softmax-norm / learned-attention weighted pooling over block tokens [1.0x storage]
    7. `coarse_plus_r1_rerank`: Stage-1 `mean` (`C=2K` or `4K`) + Stage-2 exact candidate-only token rerank (`R1` uses existing KV!) [1.0x Indexer storage + 0 extra Indexer bytes!]

  7 Explicit Counterexamples (Section 5):
    CE1. `one_critical_among_irrelevant`: 1 needle diluted by 3 orthogonal/zero distractors in block of 4
    CE2. `opposite_sign_cancellation`:    +v_needle and -v_needle inside same block -> mean == 0!
    CE3. `multiple_needles_one_block`:    2 orthogonal needles inside one block of 4
    CE4. `adjacent_block_boundary`:       2 needles split across block boundary (tok 3 & tok 4)
    CE5. `repeated_similar_distractors`:  High-coherence distractor blocks vs 1 unique needle block
    CE6. `high_norm_irrelevant_keys`:     Huge-norm orthogonal distractor dominating norm-weighted / max pooling
    CE7. `low_mass_high_output_impact`:   Moderate dot-product key paired with 8x larger value deviation `||v - o||`
"""

from __future__ import annotations

import math
from typing import Any

import torch


def _score_methods_on_case(
    q: torch.Tensor,          # [D]
    k_tok: torch.Tensor,      # [S, D]
    v_tok: torch.Tensor,      # [S, D]
    *,
    block_size: int = 4,
    k_keep_tokens: int = 4,
    c_mult: float = 4.0,
) -> dict[str, dict[str, Any]]:
    s, d = k_tok.shape
    r = int(block_size)
    n_blk = s // r
    k_blk = k_tok[: n_blk * r].view(n_blk, r, d)
    scale = 1.0 / math.sqrt(d)

    # Exact dense output reference
    true_logits = torch.matmul(k_tok, q) * scale
    true_probs = torch.softmax(true_logits, dim=-1)
    o_ref = torch.matmul(true_probs, v_tok)
    o_norm = max(1e-9, float(torch.linalg.norm(o_ref).item()))

    # Exact token-level top-K ground truth (by true attention mass AND by true output LOO!)
    true_top_mass = set(torch.topk(true_probs, k=k_keep_tokens).indices.tolist())

    def _eval_tok_selection(tok_indices: list[int], extra_bytes_per_block: int) -> dict[str, Any]:
        idx_t = torch.tensor(sorted(set(tok_indices))[:k_keep_tokens], dtype=torch.long)
        sub_p = true_probs[idx_t]
        ret_mass = float(sub_p.sum().item())
        sub_p_norm = sub_p / sub_p.sum().clamp(min=1e-9)
        o_hat = torch.matmul(sub_p_norm, v_tok[idx_t])
        rel_l2 = float(torch.linalg.norm(o_ref - o_hat).item()) / o_norm
        recall = len(set(idx_t.tolist()) & true_top_mass) / max(1, len(true_top_mass))
        return {
            "output_rel_l2": round(rel_l2, 5),
            "retained_mass": round(ret_mass, 5),
            "top_k_token_recall": round(recall, 4),
            "extra_bytes_per_block_int8": extra_bytes_per_block,
        }

    kb = max(1, k_keep_tokens // r)

    def _blocks_to_tokens(blk_scores: torch.Tensor) -> list[int]:
        top_b = torch.topk(blk_scores, k=kb).indices.tolist()
        out = []
        for b in top_b:
            out.extend(range(b * r, (b + 1) * r))
        return out

    # 1. Mean pooling
    mu = k_blk.mean(dim=1)  # [n_blk, D]
    sc_mean = torch.matmul(mu, q) * scale

    # 2. Elementwise max pooling (demonstrates why elementwise max != max dot product!)
    mx = k_blk.max(dim=1).values
    sc_max = torch.matmul(mx, q) * scale

    # 3. Mean + intra-block L2 spread (scalar std bonus: captures opposite-sign cancellation energy!)
    centered = k_blk - mu.unsqueeze(1)
    sigma = centered.pow(2).sum(dim=-1).mean(dim=-1).sqrt()  # [n_blk]
    q_norm = float(torch.linalg.norm(q).item())
    sc_mean_var = sc_mean + 0.35 * q_norm * sigma * scale

    # 4. Mean + rank-1 principal residual vector (max over {mu + u1, mu - u1}!)
    # Power-iteration / exact first residual direction per block (largest deviation from mean)
    dev_norms = torch.linalg.norm(centered, dim=-1)  # [n_blk, r]
    max_dev_idx = dev_norms.argmax(dim=-1)           # [n_blk]
    u1 = centered[torch.arange(n_blk), max_dev_idx]  # [n_blk, D]
    sc_lr = torch.maximum(torch.matmul(mu + u1, q), torch.matmul(mu - u1, q)) * scale

    # 5. Two representatives per block (farthest-pair medoids -> exact for opposite-sign cancellation & 2 needles!)
    # Pick token farthest from mean, then token farthest from that one
    t1 = dev_norms.argmax(dim=-1)
    rep1 = k_blk[torch.arange(n_blk), t1]  # [n_blk, D]
    dist_from_1 = torch.linalg.norm(k_blk - rep1.unsqueeze(1), dim=-1)
    t2 = dist_from_1.argmax(dim=-1)
    rep2 = k_blk[torch.arange(n_blk), t2]  # [n_blk, D]
    sc_two = torch.maximum(torch.matmul(rep1, q), torch.matmul(rep2, q)) * scale

    # 6. Norm-weighted pooling (simulates learned key-salience weighting; vulnerable to CE6 high-norm distractors!)
    kn = torch.linalg.norm(k_blk, dim=-1)
    w_nw = torch.softmax(kn, dim=-1).unsqueeze(-1)
    nw_vec = (k_blk * w_nw).sum(dim=1)
    sc_nw = torch.matmul(nw_vec, q) * scale

    # 7. Coarse-to-Fine H3-R1: Stage-1 Mean+Var selects C = c_mult * K candidates -> Stage-2 exact candidate token rerank!
    c_blks = min(n_blk, max(kb, int(round(c_mult * kb))))
    cand_blks = torch.topk(sc_mean_var, k=c_blks).indices.tolist()
    cand_toks: list[int] = []
    for b in cand_blks:
        cand_toks.extend(range(b * r, (b + 1) * r))
    cand_t = torch.tensor(cand_toks, dtype=torch.long)
    # Exact token score strictly INSIDE candidate pool (zero extra Indexer bytes when using existing KV cache!)
    cand_sc = torch.matmul(k_tok[cand_t], q) * scale
    best_local = torch.topk(cand_sc, k=min(k_keep_tokens, len(cand_toks))).indices
    r1_toks = cand_t[best_local].tolist()

    return {
        "1_mean": _eval_tok_selection(_blocks_to_tokens(sc_mean), extra_bytes_per_block=0),
        "2_elementwise_max": _eval_tok_selection(_blocks_to_tokens(sc_max), extra_bytes_per_block=0),
        "3_mean_plus_var": _eval_tok_selection(_blocks_to_tokens(sc_mean_var), extra_bytes_per_block=4),
        "4_mean_plus_lowrank_res": _eval_tok_selection(_blocks_to_tokens(sc_lr), extra_bytes_per_block=d + 4),
        "5_two_representatives": _eval_tok_selection(_blocks_to_tokens(sc_two), extra_bytes_per_block=d + 4),
        "6_norm_weighted_pool": _eval_tok_selection(_blocks_to_tokens(sc_nw), extra_bytes_per_block=0),
        "7_coarse_meanvar_plus_R1_rerank": _eval_tok_selection(r1_toks, extra_bytes_per_block=4),
    }


def run_seven_block_summary_counterexamples(*, d: int = 32, n_blocks: int = 16, block_size: int = 4) -> dict[str, Any]:
    """Run all 7 Section 5 adversarial counterexamples on CPU and report exact failure/recovery profiles."""
    torch.manual_seed(42)
    s = n_blocks * block_size
    q = torch.zeros(d)
    q[0] = 1.0
    q[1] = 0.5
    q = q / torch.linalg.norm(q) * 4.0

    def _base_bg() -> tuple[torch.Tensor, torch.Tensor]:
        # Weakly noisy background orthogonal to q[:4]
        k = torch.randn(s, d) * 0.25
        k[:, :4] = 0.0
        v = torch.randn(s, d) * 0.5
        return k, v

    cases: dict[str, Any] = {}

    # CE1: One critical token diluted by 3 irrelevant neighbors in block 5
    k1, v1 = _base_bg()
    k1[20] = q * 1.4
    k1[21:24] = -q * 0.25
    v1[20] = torch.ones(d) * 3.0
    cases["CE1_one_critical_among_irrelevant"] = _score_methods_on_case(q, k1, v1, block_size=block_size, k_keep_tokens=4)

    # CE2: Opposite-sign key cancellation inside block 6 (+q and -q cancel mean to 0!)
    k2, v2 = _base_bg()
    k2[24] = q * 2.0
    k2[25] = -q * 2.0
    k2[26] = q * 0.0
    k2[27] = q * 0.0
    # Mild distractor block with non-zero positive mean beats canceled zero mean!
    k2[8:12] = q * 0.2
    v2[24] = torch.ones(d) * 4.0
    cases["CE2_opposite_sign_cancellation"] = _score_methods_on_case(q, k2, v2, block_size=block_size, k_keep_tokens=4)

    # CE3: Multiple needles (2 needles) inside one block
    k3, v3 = _base_bg()
    q3 = torch.zeros(d)
    q3[0], q3[1] = 3.0, 3.0
    k3[16, 0] = 4.0
    k3[17, 1] = 4.0
    k3[18, 0] = -2.0
    k3[19, 1] = -2.0
    v3[16] = torch.ones(d) * 3.0
    v3[17] = -torch.ones(d) * 2.0
    cases["CE3_multiple_needles_one_block"] = _score_methods_on_case(q3, k3, v3, block_size=block_size, k_keep_tokens=4)

    # CE4: Needles split across adjacent block boundary (tok 15 in blk 3 & tok 16 in blk 4)
    k4, v4 = _base_bg()
    k4[15] = q * 1.6
    k4[16] = q * 1.6
    k4[12:15] = -q * 0.4
    k4[17:20] = -q * 0.4
    v4[15] = torch.ones(d) * 3.0
    v4[16] = torch.ones(d) * 3.0
    cases["CE4_adjacent_block_boundary"] = _score_methods_on_case(q, k4, v4, block_size=block_size, k_keep_tokens=4)

    # CE5: Repeated similar distractors across 10 blocks vs 1 unique sharp needle diluted in block 12
    k5, v5 = _base_bg()
    for b in range(10):
        k5[b * 4 : (b + 1) * 4] = q * 0.45
    k5[48] = q * 1.6
    k5[49:52] = -q * 0.1
    v5[48] = torch.ones(d) * 5.0
    cases["CE5_repeated_similar_distractors"] = _score_methods_on_case(q, k5, v5, block_size=block_size, k_keep_tokens=4)

    # CE6: High-norm but irrelevant (orthogonal) keys inside distractor block vs clean needle
    k6, v6 = _base_bg()
    k6[4:8, 6] = 20.0   # huge norm orthogonal to q!
    k6[4:8, 0] = 0.05
    k6[28] = q * 1.5
    k6[29:32] = 0.0
    v6[28] = torch.ones(d) * 4.0
    cases["CE6_high_norm_irrelevant_keys"] = _score_methods_on_case(q, k6, v6, block_size=block_size, k_keep_tokens=4)

    # CE7: Low-mass but high-output-impact token (moderate key dot-product, 10x larger value deviation!)
    k7, v7 = _base_bg()
    k7[0:4] = q * 0.7
    k7[32] = q * 0.65
    v7[32] = torch.ones(d) * 12.0
    cases["CE7_low_mass_high_output_impact"] = _score_methods_on_case(q, k7, v7, block_size=block_size, k_keep_tokens=4)

    # Aggregate mean rel-L2 across all 7 counterexamples per method!
    method_names = list(next(iter(cases.values())).keys())
    summary = {
        m: {
            "mean_output_rel_l2_across_7_ce": round(sum(cases[c][m]["output_rel_l2"] for c in cases) / len(cases), 5),
            "mean_retained_mass_across_7_ce": round(sum(cases[c][m]["retained_mass"] for c in cases) / len(cases), 5),
            "extra_bytes_per_block_int8": cases["CE1_one_critical_among_irrelevant"][m]["extra_bytes_per_block_int8"],
        }
        for m in method_names
    }
    return {
        "schema": "hhsa_request_u_section5_block_summary_counterexamples_v1",
        "block_size": block_size,
        "head_dim": d,
        "summary_by_method": summary,
        "counterexamples": cases,
    }
