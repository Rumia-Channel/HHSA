"""CPU-Only Float64 Exact Subset Oracle Laboratory & Mathematical Counterexamples (Request Z §§4, 5, 6).

Implements:
1. Exact float64 verification of the fundamental subset output-error identity:
       o_S - o = (sum_{i in S} p_i (v_i - o)) / (sum_{i in S} p_i)
               = -(sum_{j not in S} p_j (v_j - o)) / (sum_{i in S} p_i)
2. Mandatory Section 4 counterexample (p=[0.44, 0.36, 0.11, 0.09], v=[+1,+1,-1,-1], K=2)
   plus generalizations to block selection (r=4), multi-head / GQA shared selection,
   protected sink/recent tokens, post-W_O projection, quantized logits/values,
   non-monotonicity, and non-submodularity.
3. Exact Exhaustive Subset Enumeration Engine verifying:
       E_free <= E_route <= E_learned
   over tractable configurations (S in {8, 12, 16, 24}, r in {1, 2, 4}, K in {2, 4, 8},
   C in {K, 2K, 4K, S}) with realistic protection rules, partial blocks, adversarial ties,
   and matched compression controls — NEVER labeling a heuristic globally optimal.
4. Section 6 analysis of regimes where increasing candidate budget C improves coarse
   recall yet DEGRADES final output preservation under fixed R1 reranking.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import torch


# ---------------------------------------------------------------------------
# 1. Exact Float64 Subset Attention Primitives & Fundamental Identity (§4)
# ---------------------------------------------------------------------------
def exact_subset_attention_output_f64(
    logits_f64: torch.Tensor,  # [H, S] float64
    v_f64: torch.Tensor,       # [H, S, D] float64
    subset_indices: Sequence[int] | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact renormalized subset attention output o_S [H, D] and retained mass P_S [H]."""
    idx = (
        subset_indices.to(dtype=torch.long)
        if isinstance(subset_indices, torch.Tensor)
        else torch.tensor(list(subset_indices), dtype=torch.long, device=logits_f64.device)
    )
    probs_full = torch.softmax(logits_f64, dim=-1)  # [H, S]
    p_sel = probs_full[:, idx]                      # [H, K]
    mass_s = p_sel.sum(dim=-1)                      # [H]
    # Exact renormalized weights within S (numerically identical to softmax over logits[:, idx])
    w_s = torch.softmax(logits_f64[:, idx], dim=-1) # [H, K]
    o_s = torch.einsum("hk,hkd->hd", w_s, v_f64[:, idx, :])
    return o_s, mass_s


def verify_exact_subset_output_identity(
    logits_f64: torch.Tensor,  # [H, S] float64
    v_f64: torch.Tensor,       # [H, S, D] float64
    subset_indices: Sequence[int],
    *,
    w_o_f64: torch.Tensor | None = None,  # optional [H*D, H*D] or [D_out, H*D]
) -> dict[str, Any]:
    """Verify exact float64 identity:
       o_S - o = sum_{i in S} p_i (v_i - o) / sum_{i in S} p_i
               = -sum_{j not in S} p_j (v_j - o) / sum_{i in S} p_i
    """
    h, s = int(logits_f64.shape[0]), int(logits_f64.shape[1])
    probs = torch.softmax(logits_f64, dim=-1)           # [H, S]
    o_full = torch.einsum("hs,hsd->hd", probs, v_f64)   # [H, D]
    o_s, mass_s = exact_subset_attention_output_f64(logits_f64, v_f64, subset_indices)
    lhs = o_s - o_full                                  # [H, D]

    idx_s = sorted(set(int(i) for i in subset_indices))
    idx_sc = [j for j in range(s) if j not in set(idx_s)]

    # RHS 1 (retained form)
    t_s = torch.tensor(idx_s, dtype=torch.long, device=logits_f64.device)
    diff_s = v_f64[:, t_s, :] - o_full.unsqueeze(1)     # [H, K, D]
    rhs_retained = torch.einsum("hk,hkd->hd", probs[:, t_s], diff_s) / mass_s.unsqueeze(-1)

    # RHS 2 (omitted directional-gap form)
    if idx_sc:
        t_sc = torch.tensor(idx_sc, dtype=torch.long, device=logits_f64.device)
        diff_sc = v_f64[:, t_sc, :] - o_full.unsqueeze(1)
        rhs_omitted = -torch.einsum("hj,hjd->hd", probs[:, t_sc], diff_sc) / mass_s.unsqueeze(-1)
    else:
        rhs_omitted = torch.zeros_like(lhs)

    err_ret = float((lhs - rhs_retained).abs().max().item())
    err_omi = float((lhs - rhs_omitted).abs().max().item())

    out: dict[str, Any] = {
        "max_abs_identity_err_retained_form": err_ret,
        "max_abs_identity_err_omitted_form": err_omi,
        "identity_verified_f64": bool(err_ret < 1e-12 and err_omi < 1e-12),
        "output_l2_err": float(lhs.pow(2).sum().sqrt().item()),
        "output_rel_l2_err": float(lhs.pow(2).sum().sqrt().item() / max(float(o_full.pow(2).sum().sqrt().item()), 1e-15)),
        "mean_retained_mass": float(mass_s.mean().item()),
    }
    if w_o_f64 is not None:
        lhs_proj = w_o_f64 @ lhs.reshape(-1)
        rhs_proj = w_o_f64 @ rhs_retained.reshape(-1)
        o_full_proj = w_o_f64 @ o_full.reshape(-1)
        out["post_wo_identity_err"] = float((lhs_proj - rhs_proj).abs().max().item())
        out["post_wo_l2_err"] = float(lhs_proj.norm().item())
        out["post_wo_rel_l2_err"] = float(lhs_proj.norm().item() / max(float(o_full_proj.norm().item()), 1e-15))
    return out


def compute_individual_loo_scores_f64(
    logits_f64: torch.Tensor,  # [H, S]
    v_f64: torch.Tensor,       # [H, S, D]
    block_size: int = 1,
) -> torch.Tensor:
    """Exact float64 individual token/block Leave-One-Out output-L2 distortion when removing block b alone."""
    h, s, d = v_f64.shape
    probs = torch.softmax(logits_f64, dim=-1)
    o_full = torch.einsum("hs,hsd->hd", probs, v_f64)
    n_blk = (s + block_size - 1) // block_size
    loo = torch.zeros((n_blk,), dtype=torch.float64, device=logits_f64.device)
    for b in range(n_blk):
        st = b * block_size
        ed = min(s, st + block_size)
        p_b = probs[:, st:ed].sum(dim=-1)  # [H]
        keep_mass = (1.0 - p_b).clamp_min(1e-15)
        # By exact identity with S = All \ b: o_{All\b} - o = -(sum_{j in b} p_j (v_j - o)) / (1 - p_b)
        num = torch.einsum("ht,htd->hd", probs[:, st:ed], v_f64[:, st:ed, :] - o_full.unsqueeze(1))
        delta = -num / keep_mass.unsqueeze(-1)
        loo[b] = delta.pow(2).sum().sqrt()
    return loo


# ---------------------------------------------------------------------------
# 2. Mandatory Section 4 Counterexample + Generalizations + Non-Monotone/Non-Submodular Proofs
# ---------------------------------------------------------------------------
def run_section4_counterexamples() -> dict[str, Any]:
    """Reproduce mandatory §4 counterexample & all required generalizations in float64."""
    # A. Mandatory scalar counterexample: p=[0.44, 0.36, 0.11, 0.09], v=[+1,+1,-1,-1], K=2
    p_vec = torch.tensor([[0.44, 0.36, 0.11, 0.09]], dtype=torch.float64)
    logits = p_vec.log()
    v = torch.tensor([[[1.0], [1.0], [-1.0], [-1.0]]], dtype=torch.float64)
    o_dense = float((p_vec * v[:, :, 0]).sum().item())  # 0.6

    mass_topk = [0, 1]
    loo_scores = compute_individual_loo_scores_f64(logits, v, block_size=1)
    loo_topk = sorted(torch.topk(loo_scores, k=2).indices.tolist())

    o_mass, _ = exact_subset_attention_output_f64(logits, v, mass_topk)
    o_loo, _ = exact_subset_attention_output_f64(logits, v, loo_topk)
    o_opt_13, _ = exact_subset_attention_output_f64(logits, v, [0, 2])  # 1-indexed {1, 3}
    o_opt_24, _ = exact_subset_attention_output_f64(logits, v, [1, 3])  # 1-indexed {2, 4}

    id_check = verify_exact_subset_output_identity(logits, v, [0, 2])
    scalar_ce = {
        "dense_output": round(o_dense, 12),
        "mass_topk_0idx": mass_topk,
        "mass_topk_output": round(float(o_mass.item()), 12),
        "mass_topk_abs_err": round(abs(float(o_mass.item()) - o_dense), 12),
        "individual_loo_scores": [round(float(x), 8) for x in loo_scores.tolist()],
        "loo_topk_0idx": loo_topk,
        "loo_topk_output": round(float(o_loo.item()), 12),
        "loo_topk_abs_err": round(abs(float(o_loo.item()) - o_dense), 12),
        "exact_optimal_pair_13_output": round(float(o_opt_13.item()), 12),
        "exact_optimal_pair_13_abs_err": round(abs(float(o_opt_13.item()) - o_dense), 12),
        "exact_optimal_pair_24_output": round(float(o_opt_24.item()), 12),
        "exact_optimal_pair_24_abs_err": round(abs(float(o_opt_24.item()) - o_dense), 12),
        "identity_check": id_check,
    }

    # B. Block selection generalization (r=4, S=16 -> 4 blocks of size 4, K=8 tokens = 2 blocks)
    p_blk = torch.tensor([[0.11] * 4 + [0.09] * 4 + [0.0275] * 4 + [0.0225] * 4], dtype=torch.float64)
    v_blk = torch.tensor([[[1.0]] * 8 + [[-1.0]] * 8], dtype=torch.float64)
    l_blk = p_blk.log()
    loo_r4 = compute_individual_loo_scores_f64(l_blk, v_blk, block_size=4)
    mass_r4_sel = list(range(0, 8))          # blocks 0, 1
    opt_r4_sel = list(range(0, 4)) + list(range(8, 12))  # blocks 0, 2
    o_r4_mass, _ = exact_subset_attention_output_f64(l_blk, v_blk, mass_r4_sel)
    o_r4_opt, _ = exact_subset_attention_output_f64(l_blk, v_blk, opt_r4_sel)
    block_r4_ce = {
        "S": 16, "r": 4, "K": 8, "dense_output": 0.6,
        "loo_block_scores": [round(float(x), 8) for x in loo_r4.tolist()],
        "mass_and_loo_blocks": [0, 1],
        "mass_and_loo_err": round(abs(float(o_r4_mass.item()) - 0.6), 12),
        "complementary_blocks_0_2_err": round(abs(float(o_r4_opt.item()) - 0.6), 12),
    }

    # C. Multi-head / GQA shared selection (H_q=4 heads sharing 1 KV head, K=2 out of S=4)
    # Heads 0,1 attend to {0,1} (+1/-1 balanced); Heads 2,3 attend to {2,3} with large value norm!
    p_gqa = torch.tensor([
        [0.44, 0.36, 0.11, 0.09],
        [0.44, 0.36, 0.11, 0.09],
        [0.10, 0.10, 0.45, 0.35],
        [0.10, 0.10, 0.45, 0.35],
    ], dtype=torch.float64)
    v_gqa = torch.tensor([
        [[1.0], [1.0], [-1.0], [-1.0]],
        [[1.0], [1.0], [-1.0], [-1.0]],
        [[0.1], [0.1], [5.0], [-5.0]],
        [[0.1], [0.1], [5.0], [-5.0]],
    ], dtype=torch.float64)
    l_gqa = p_gqa.log()
    o_gqa_full = torch.einsum("hs,hsd->hd", p_gqa, v_gqa)
    mean_mass = p_gqa.mean(dim=0)
    gqa_mass_sel = sorted(torch.topk(mean_mass, k=2).indices.tolist())
    gqa_mass_err = float((exact_subset_attention_output_f64(l_gqa, v_gqa, gqa_mass_sel)[0] - o_gqa_full).pow(2).sum().sqrt().item())
    best_gqa_err, best_gqa_sel = 1e9, []
    for comb in itertools.combinations(range(4), 2):
        e = float((exact_subset_attention_output_f64(l_gqa, v_gqa, comb)[0] - o_gqa_full).pow(2).sum().sqrt().item())
        if e < best_gqa_err:
            best_gqa_err, best_gqa_sel = e, list(comb)
    gqa_ce = {
        "H_q": 4, "H_kv": 1, "K": 2,
        "mean_mass_topk_sel": gqa_mass_sel, "mean_mass_topk_l2_err": round(gqa_mass_err, 6),
        "exhaustive_optimal_sel": best_gqa_sel, "exhaustive_optimal_l2_err": round(best_gqa_err, 6),
    }

    # D. Protected sink/recent token counterexample (token 0 is protected sink with +1, K=2 -> 1 free slot)
    # Mass/LOO picks token 1 (+1 -> output 1.0, err 0.4), optimal picks token 2 (-1 -> output 0.6, err 0.0)!
    o_prot_mass, _ = exact_subset_attention_output_f64(logits, v, [0, 1])
    o_prot_opt, _ = exact_subset_attention_output_f64(logits, v, [0, 2])
    protected_ce = {
        "protected_tokens": [0], "K": 2,
        "mass_pick_with_sink": [0, 1], "mass_err": round(abs(float(o_prot_mass.item()) - o_dense), 12),
        "optimal_pick_with_sink": [0, 2], "optimal_err": round(abs(float(o_prot_opt.item()) - o_dense), 12),
    }

    # E. Post-W_O projection mismatch: pre-W_O optimal subset != post-W_O optimal subset!
    # Dim 0 has large norm (10.0) in W_O's near-nullspace (scale 0.01); Dim 1 has smaller norm amplified 50x by W_O!
    p_wo = torch.tensor([[0.40, 0.30, 0.20, 0.10]], dtype=torch.float64)
    v_wo = torch.tensor([[
        [10.0, 2.0],
        [-10.0, 2.0],
        [0.0, 0.0],
        [0.0, 0.0],
    ]], dtype=torch.float64)
    w_o = torch.diag(torch.tensor([0.01, 50.0], dtype=torch.float64))
    l_wo = p_wo.log()
    o_wo_full = torch.einsum("hs,hsd->hd", p_wo, v_wo)
    best_pre_sel, best_pre_err = None, 1e9
    best_post_sel, best_post_err = None, 1e9
    pre_at_post, post_at_pre = 0.0, 0.0
    for comb in itertools.combinations(range(4), 2):
        os_, _ = exact_subset_attention_output_f64(l_wo, v_wo, comb)
        diff = (os_ - o_wo_full).reshape(-1)
        e_pre = float(diff.norm().item())
        e_post = float((w_o @ diff).norm().item())
        if e_pre < best_pre_err:
            best_pre_err, best_pre_sel, post_at_pre = e_pre, list(comb), e_post
        if e_post < best_post_err:
            best_post_err, best_post_sel, pre_at_post = e_post, list(comb), e_pre
    wo_ce = {
        "best_pre_wo_sel": best_pre_sel, "best_pre_wo_err": round(best_pre_err, 6), "post_wo_err_of_pre_opt": round(post_at_pre, 6),
        "best_post_wo_sel": best_post_sel, "best_post_wo_err": round(best_post_err, 6), "pre_wo_err_of_post_opt": round(pre_at_post, 6),
        "pre_and_post_optima_differ": best_pre_sel != best_post_sel,
    }

    # F. Non-monotonicity & Non-submodularity proofs for f(S) = -||o_S - o||_2 (higher = better)
    # Using mandatory counterexample:
    #   S = {0, 2}: err = 0.0 -> f({0, 2}) = 0.0
    #   S u {1} = {0, 1, 2}: output = (0.44+0.36-0.11)/(0.44+0.36+0.11) = 0.69/0.91 = 0.75824 -> err = 0.15824 > 0.0!
    #   Adding token 1 DECREASES f(S) (INCREASES error!) -> STRICTLY NON-MONOTONE!
    def _f_util(sel: Sequence[int]) -> float:
        os_, _ = exact_subset_attention_output_f64(logits, v, sel)
        return -abs(float(os_.item()) - o_dense)

    f_02 = _f_util([0, 2])
    f_012 = _f_util([0, 1, 2])
    # Submodularity violation: A = {0} subset B = {0, 1}, add x = 2:
    #   A={0}: o=1.0 -> f(A)=-0.4; A u {2}={0,2}: o=0.6 -> f(A u {2})=0.0 => gain(x|A) = +0.4000
    #   Now test A2={1} subset B2={0,1}, add x=3:
    #   f({1}) = -0.4, f({1,3}) = 0.0 (gain=+0.4). Wait: check diminishing returns violation directly over all A subset B!
    submod_violation = None
    all_sets = [frozenset(c) for r_sz in range(1, 5) for c in itertools.combinations(range(4), r_sz)]
    for A in all_sets:
        for B in all_sets:
            if A < B:
                for x in range(4):
                    if x not in B:
                        g_a = _f_util(sorted(A | {x})) - _f_util(sorted(A))
                        g_b = _f_util(sorted(B | {x})) - _f_util(sorted(B))
                        if g_b > g_a + 1e-9:
                            submod_violation = {
                                "A": sorted(A), "B": sorted(B), "x": x,
                                "marginal_gain_A": round(g_a, 8),
                                "marginal_gain_B": round(g_b, 8),
                                "violation_gap_gB_minus_gA": round(g_b - g_a, 8),
                            }
                            break
                if submod_violation:
                    break
        if submod_violation:
            break

    return {
        "schema": "hhsa_section4_mathematical_counterexamples_v1",
        "mandatory_scalar_counterexample": scalar_ce,
        "block_r4_generalization": block_r4_ce,
        "gqa_shared_selection_generalization": gqa_ce,
        "protected_sink_generalization": protected_ce,
        "post_wo_projection_mismatch": wo_ce,
        "non_monotonicity_proof": {
            "S": [0, 2], "S_plus_x": [0, 1, 2],
            "err_S": round(-f_02, 8), "err_S_plus_x": round(-f_012, 8),
            "is_monotone": bool(f_012 >= f_02 - 1e-12),
        },
        "non_submodularity_proof": {
            "is_submodular": submod_violation is None,
            "counterexample": submod_violation,
        },
    }


# ---------------------------------------------------------------------------
# 3. Exact Float64 Exhaustive Subset Oracle Laboratory (§5): E_free <= E_route <= E_learned
# ---------------------------------------------------------------------------
def _production_r1_select_f64(
    cand_positions: Sequence[int],
    r1_scores_f64: torch.Tensor,  # [S] scalar R1 token score (head-mean q·k_comp * scale)
    protected_set: set[int],
    k_budget: int,
) -> list[int]:
    """Exact deterministic lexicographic R1 token selection matching production tier=(prot, score, pos)."""
    uniq = sorted(set(int(p) for p in cand_positions))
    ranked = sorted(
        uniq,
        key=lambda p: (1 if p in protected_set else 0, float(r1_scores_f64[p].item()), int(p)),
        reverse=True,
    )
    return sorted(ranked[: min(int(k_budget), len(ranked))])


def _expand_blocks_with_protection(
    block_ids: Sequence[int],
    *,
    seq_len: int,
    block_size: int,
    protected_set: set[int],
) -> list[int]:
    toks = set(protected_set)
    for b in block_ids:
        st = int(b) * block_size
        ed = min(seq_len, st + block_size)
        for p in range(st, ed):
            toks.add(p)
    return sorted(toks)


def run_exhaustive_subset_oracle_experiment(
    *,
    logits_dense_f64: torch.Tensor,     # [H, S] float64 (true dense reference)
    v_dense_f64: torch.Tensor,          # [H, S, D] float64 (true dense reference)
    logits_exec_f64: torch.Tensor,      # [H, S] float64 (compressed or unquantized execution logits)
    v_exec_f64: torch.Tensor,           # [H, S, D] float64 (compressed or unquantized execution values)
    r1_scores_f64: torch.Tensor,        # [S] float64 (R1 compressed-KV rerank score)
    learned_blk_scores_f64: torch.Tensor,  # [N_blk] float64 (actual learned Indexer block scores)
    k_budget: int,
    c_budget: int,
    block_size: int = 4,
    protected_tokens: Sequence[int] = (),
    w_o_f64: torch.Tensor | None = None,
    max_exact_combos: int = 250_000,
) -> dict[str, Any]:
    """Compute exact float64 E_free <= E_route <= E_learned with full routing & compression separation."""
    h, s = int(logits_dense_f64.shape[0]), int(logits_dense_f64.shape[1])
    probs_ref = torch.softmax(logits_dense_f64, dim=-1)
    o_ref = torch.einsum("hs,hsd->hd", probs_ref, v_dense_f64)
    o_ref_norm = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
    if w_o_f64 is not None:
        o_ref_proj = w_o_f64 @ o_ref.reshape(-1)
        o_ref_proj_norm = max(float(o_ref_proj.norm().item()), 1e-15)
    else:
        o_ref_proj = None
        o_ref_proj_norm = 1.0

    def _loss(sel: Sequence[int]) -> float:
        o_s, _ = exact_subset_attention_output_f64(logits_exec_f64, v_exec_f64, sel)
        diff = o_s - o_ref
        if w_o_f64 is not None:
            return float((w_o_f64 @ diff.reshape(-1)).norm().item() / o_ref_proj_norm)
        return float(diff.pow(2).sum().sqrt().item() / o_ref_norm)

    prot_set = set(int(p) for p in protected_tokens if 0 <= int(p) < s)
    if len(prot_set) > k_budget:
        raise ValueError(f"protected_tokens ({len(prot_set)}) exceeds k_budget ({k_budget})")

    # Matched compression control: full retention (S tokens) using execution (compressed) KV vs dense reference
    e_full_ret_comp = _loss(list(range(s)))

    # 1. E_free: exact exhaustive search over ALL legal K-token subsets containing protected_tokens
    free_pool = [p for p in range(s) if p not in prot_set]
    k_free_need = min(len(free_pool), k_budget - len(prot_set))
    n_free_combos = math.comb(len(free_pool), k_free_need)
    if n_free_combos <= max_exact_combos:
        e_free = float("inf")
        best_free_sel: list[int] = []
        for comb in itertools.combinations(free_pool, k_free_need):
            sel = sorted(prot_set | set(comb))
            val = _loss(sel)
            if val < e_free:
                e_free = val
                best_free_sel = sel
        e_free_status = "EXACT_GLOBAL_OPTIMUM"
    else:
        # Honest fallback: never label heuristic globally optimal!
        e_free = float("nan")
        best_free_sel = []
        e_free_status = f"UNTRACTABLE_EXACT_COMBOS_{n_free_combos}_GT_{max_exact_combos}"

    # 2. E_block & E_R1: exact exhaustive search over ALL legal coarse candidate block sets under (r, C, protected)
    #    - E_block: minimum over legal coarse C-block sets with OPTIMAL final K-token selection INSIDE each candidate!
    #    - E_R1 (alias E_route): minimum over legal coarse C-block sets with FIXED production R1 reranking!
    #    Guarantee: E_free <= E_block <= E_R1 <= E_learned (under identical feasible constraints & >=K unique tokens)!
    n_blk = (s + block_size - 1) // block_size
    c_eff = max(k_budget, min(s, int(c_budget)))
    k_blocks_cand = min(n_blk, max(1, (c_eff + block_size - 1) // block_size))
    n_route_combos = math.comb(n_blk, k_blocks_cand)
    underfilled_cand_count = 0

    if n_route_combos <= max_exact_combos:
        e_r1 = float("inf")
        best_r1_blks: list[int] = []
        best_r1_sel: list[int] = []
        e_block = float("inf")
        best_block_blks: list[int] = []
        best_block_sel: list[int] = []
        block_inner_exact = True
        total_inner_evals = 0

        for b_comb in itertools.combinations(range(n_blk), k_blocks_cand):
            cand = _expand_blocks_with_protection(b_comb, seq_len=s, block_size=block_size, protected_set=prot_set)
            # Strict check (Request AA P0-3.2): candidate sets with < K valid unique tokens cannot form a legal K-subset!
            if len(cand) < k_budget:
                underfilled_cand_count += 1
                continue

            # Level 3: E_R1 (fixed production R1 reranking inside this candidate set)
            sel_r1 = _production_r1_select_f64(cand, r1_scores_f64, prot_set, k_budget)
            val_r1 = _loss(sel_r1)
            if val_r1 < e_r1:
                e_r1 = val_r1
                best_r1_blks = list(b_comb)
                best_r1_sel = sel_r1

            # Level 2: E_block (EXACT optimal K-token subset inside this candidate set!)
            cand_free = [p for p in cand if p not in prot_set]
            inner_need = k_budget - len(prot_set)
            n_inner = math.comb(len(cand_free), inner_need)
            if block_inner_exact and (total_inner_evals + n_inner <= max_exact_combos * 4):
                total_inner_evals += n_inner
                for inner_comb in itertools.combinations(cand_free, inner_need):
                    sel_b = sorted(prot_set | set(inner_comb))
                    val_b = _loss(sel_b)
                    if val_b < e_block:
                        e_block = val_b
                        best_block_blks = list(b_comb)
                        best_block_sel = sel_b
            else:
                block_inner_exact = False
                e_block = float("nan")

        e_r1_status = "EXACT_GLOBAL_OPTIMUM" if math.isfinite(e_r1) else "NO_FEASIBLE_CANDIDATE_WITH_GE_K_TOKENS"
        e_block_status = (
            "EXACT_GLOBAL_OPTIMUM"
            if (block_inner_exact and math.isfinite(e_block))
            else (f"UNTRACTABLE_INNER_EXACT_EVALS_GT_{max_exact_combos * 4}" if not block_inner_exact else "NO_FEASIBLE_CANDIDATE_WITH_GE_K_TOKENS")
        )
    else:
        e_r1 = float("nan")
        e_block = float("nan")
        best_r1_blks, best_r1_sel = [], []
        best_block_blks, best_block_sel = [], []
        e_r1_status = f"UNTRACTABLE_EXACT_COMBOS_{n_route_combos}_GT_{max_exact_combos}"
        e_block_status = e_r1_status

    # 3. E_learned: actual learned Indexer with the EXACT SAME routing mechanism (k_blocks_cand + fixed R1)
    ranked_blks = sorted(range(n_blk), key=lambda b: (float(learned_blk_scores_f64[b].item()), b), reverse=True)
    learned_blks = sorted(ranked_blks[:k_blocks_cand])
    learned_cand = _expand_blocks_with_protection(learned_blks, seq_len=s, block_size=block_size, protected_set=prot_set)
    learned_cand_underfilled = len(learned_cand) < k_budget
    if learned_cand_underfilled:
        # Ensure learned_cand has >= K unique tokens only if enough legal tokens exist; flag explicitly!
        e_learned = float("nan")
        learned_sel: list[int] = []
    else:
        learned_sel = _production_r1_select_f64(learned_cand, r1_scores_f64, prot_set, k_budget)
        e_learned = _loss(learned_sel)

    # 4. Also compute Attention-Mass Top-K and Individual Block-LOO baselines on the exact same instance!
    tok_mass = probs_ref.mean(dim=0)
    mass_sel = _production_r1_select_f64(list(range(s)), tok_mass, prot_set, k_budget)
    e_mass_topk = _loss(mass_sel)

    loo_blk_sc = compute_individual_loo_scores_f64(logits_dense_f64, v_dense_f64, block_size=block_size)
    loo_blks = sorted(sorted(range(n_blk), key=lambda b: (float(loo_blk_sc[b].item()), b), reverse=True)[:k_blocks_cand])
    loo_cand = _expand_blocks_with_protection(loo_blks, seq_len=s, block_size=block_size, protected_set=prot_set)
    loo_sel = _production_r1_select_f64(loo_cand, r1_scores_f64, prot_set, k_budget) if len(loo_cand) >= k_budget else []
    e_loo_route = _loss(loo_sel) if loo_sel else float("nan")

    ineq_3level = bool(
        e_free_status == "EXACT_GLOBAL_OPTIMUM"
        and e_r1_status == "EXACT_GLOBAL_OPTIMUM"
        and math.isfinite(e_learned)
        and (e_free <= e_r1 + 1e-12)
        and (e_r1 <= e_learned + 1e-12)
    )
    ineq_4level = bool(
        ineq_3level
        and e_block_status == "EXACT_GLOBAL_OPTIMUM"
        and (e_free <= e_block + 1e-12)
        and (e_block <= e_r1 + 1e-12)
    )

    return {
        "S": s,
        "r": block_size,
        "K": k_budget,
        "C": c_eff,
        "k_blocks_cand": k_blocks_cand,
        "protected_tokens": sorted(prot_set),
        "n_free_combos": n_free_combos,
        "n_route_combos": n_route_combos,
        "underfilled_candidate_sets_skipped": underfilled_cand_count,
        "learned_candidate_underfilled": learned_cand_underfilled,
        "e_free_status": e_free_status,
        "e_block_status": e_block_status,
        "e_r1_status": e_r1_status,
        "e_route_status": e_r1_status,
        "E_full_ret_comp_control": round(e_full_ret_comp, 10),
        "E_free": round(e_free, 10) if math.isfinite(e_free) else None,
        "E_block": round(e_block, 10) if math.isfinite(e_block) else None,
        "E_R1": round(e_r1, 10) if math.isfinite(e_r1) else None,
        "E_route": round(e_r1, 10) if math.isfinite(e_r1) else None,
        "E_learned": round(e_learned, 10) if math.isfinite(e_learned) else None,
        "E_attn_mass_topk": round(e_mass_topk, 10),
        "E_individual_loo_route": round(e_loo_route, 10) if math.isfinite(e_loo_route) else None,
        "inequality_E_free_le_E_route_le_E_learned": ineq_3level,
        "inequality_E_free_le_E_block_le_E_R1_le_E_learned": ineq_4level,
        "gap_block_granularity": round(e_block - e_free, 10) if (math.isfinite(e_free) and math.isfinite(e_block)) else None,
        "gap_fixed_r1_reranker": round(e_r1 - e_block, 10) if (math.isfinite(e_block) and math.isfinite(e_r1)) else None,
        "gap_routing_and_r1": round(e_r1 - e_free, 10) if (math.isfinite(e_free) and math.isfinite(e_r1)) else None,
        "gap_learned_indexer": round(e_learned - e_r1, 10) if (math.isfinite(e_r1) and math.isfinite(e_learned)) else None,
        "best_free_sel": best_free_sel,
        "best_block_blks": best_block_blks,
        "best_block_sel": best_block_sel,
        "best_route_blks": best_r1_blks,
        "best_route_sel": best_r1_sel,
        "learned_blks": learned_blks,
        "learned_sel": learned_sel,
    }


# ---------------------------------------------------------------------------
# 4. Section 6: Testing Whether Larger Candidate Sets C Can Hurt Fixed R1
# ---------------------------------------------------------------------------
def run_larger_c_hurts_analysis(seed: int = 42) -> dict[str, Any]:
    """Construct exact cases & measure prevalence where increasing C hurts final output under fixed R1."""
    # A. Exact deterministic counterexample (S=16, r=4, K=4, C in {4, 8, 12, 16}):
    # Block 0: 2 strong +1 tokens (high logit) + 2 complementary -1 tokens (medium logit) -> balanced output!
    # Blocks 1,2,3: redundant high-logit +1 tokens (higher logit than Block 0's -1 tokens!)
    # At C=4 (Block 0 only): R1 MUST keep all 4 tokens of Block 0 -> output ~0.6 (near-zero error!)
    # At C=8,12,16: coarse candidate pool exposes Blocks 1..3's high-logit +1 tokens -> fixed logit-based R1
    #   EVICTS Block 0's complementary -1 tokens in favor of redundant +1 tokens -> output jumps to +1.0 (HUGE error!)
    logits_ce = torch.tensor([[
        3.2, 3.1, 1.8, 1.7,    # Block 0: two +1 (high logit) + two -1 (complementary, moderate logit)
        2.6, 2.5, 0.2, 0.1,    # Block 1: two redundant +1 tokens (higher logit than 1.8/1.7!)
        2.4, 2.3, 0.1, 0.0,    # Block 2: two more redundant +1 tokens
        0.5, 0.4, 0.0, -0.1,   # Block 3: low-logit filler
    ]], dtype=torch.float64)
    v_ce = torch.tensor([[
        [1.0], [1.0], [-4.5], [-4.5],
        [1.0], [1.0], [0.0], [0.0],
        [1.0], [1.0], [0.0], [0.0],
        [-1.0], [-1.0], [0.0], [0.0],
    ]], dtype=torch.float64)
    # Learned coarse scorer prefers Block 0 first, then 1, 2, 3
    blk_scores_ce = torch.tensor([10.0, 5.0, 4.0, 1.0], dtype=torch.float64)
    r1_ce = logits_ce[0].clone()  # fixed production R1 = query-key dot product!
    probs_ce = torch.softmax(logits_ce, dim=-1)
    o_ref_ce = torch.einsum("hs,hsd->hd", probs_ce, v_ce)
    o_ref_ce_norm = max(float(o_ref_ce.norm().item()), 1e-12)
    oracle_top4_mass = set(torch.topk(probs_ce[0], k=4).indices.tolist())

    ce_by_c: dict[str, Any] = {}
    for c_val in (4, 8, 12, 16):
        kb = c_val // 4
        blks = sorted(torch.topk(blk_scores_ce, k=kb).indices.tolist())
        cand = _expand_blocks_with_protection(blks, seq_len=16, block_size=4, protected_set=set())
        sel = _production_r1_select_f64(cand, r1_ce, set(), k_budget=4)
        o_s, mass_s = exact_subset_attention_output_f64(logits_ce, v_ce, sel)
        rel_l2 = float((o_s - o_ref_ce).norm().item() / o_ref_ce_norm)
        cand_cov = len(set(cand) & oracle_top4_mass) / 4.0
        ce_by_c[f"C_{c_val}"] = {
            "C": c_val,
            "blocks_selected": blks,
            "cand_size": len(cand),
            "oracle_mass_topK_candidate_coverage": round(cand_cov, 4),
            "final_selected_tokens": sel,
            "final_retained_attn_mass": round(float(mass_s.item()), 6),
            "final_output_rel_l2": round(rel_l2, 6),
            "bytes_read_relative_to_C_eq_K": round(c_val / 4.0, 2),
        }

    # B. Multi-regime synthetic prevalence study (N=80 queries per regime, S=32, r=4, K=4, C in {4, 8, 16, 32})
    gen = torch.Generator().manual_seed(int(seed))
    regimes = ("concentrated_aligned", "complementary_cancellation", "redundant_high_logit_cluster", "distributed_flat", "high_norm_outlier_value")
    prevalence: dict[str, Any] = {}
    for reg in regimes:
        hurt_2k_vs_k = 0
        hurt_full_vs_k = 0
        mean_err_by_c = {4: 0.0, 8: 0.0, 16: 0.0, 32: 0.0}
        mean_mass_by_c = {4: 0.0, 8: 0.0, 16: 0.0, 32: 0.0}
        n_q = 80
        for _ in range(n_q):
            s_r, d_r = 32, 8
            if reg == "concentrated_aligned":
                lg = torch.randn((1, s_r), generator=gen, dtype=torch.float64) * 2.5
                vv = torch.randn((1, s_r, d_r), generator=gen, dtype=torch.float64) * 0.5
            elif reg == "complementary_cancellation":
                lg = torch.randn((1, s_r), generator=gen, dtype=torch.float64) * 1.4
                u = torch.randn((d_r,), generator=gen, dtype=torch.float64)
                u = u / u.norm()
                vv = torch.randn((1, s_r, d_r), generator=gen, dtype=torch.float64) * 0.15
                # High-logit tokens point +u; medium-logit tokens point -3u!
                top_pos = torch.topk(lg[0], k=8).indices
                mid_pos = torch.topk(lg[0], k=16).indices[8:]
                vv[0, top_pos] += 2.0 * u
                vv[0, mid_pos] -= 3.5 * u
            elif reg == "redundant_high_logit_cluster":
                lg = torch.randn((1, s_r), generator=gen, dtype=torch.float64) * 0.4
                u = torch.randn((d_r,), generator=gen, dtype=torch.float64)
                u = u / u.norm()
                vv = torch.randn((1, s_r, d_r), generator=gen, dtype=torch.float64) * 0.15
                # Block 0 [0:4]: 2 strong +u tokens (logit 3.0) + 2 complementary -3.5u tokens (logit 1.5)
                lg[0, 0:2] = 3.0
                lg[0, 2:4] = 1.5
                vv[0, 0:2] = 1.5 * u
                vv[0, 2:4] = -3.5 * u
                # Blocks 1 & 2 [4:12]: redundant high-logit +u tokens (logit 2.3 > 1.5!)
                lg[0, 4:12] = 2.3
                vv[0, 4:12] = 1.5 * u
            elif reg == "distributed_flat":
                lg = torch.randn((1, s_r), generator=gen, dtype=torch.float64) * 0.4
                vv = torch.randn((1, s_r, d_r), generator=gen, dtype=torch.float64)
            else:  # high_norm_outlier_value
                lg = torch.randn((1, s_r), generator=gen, dtype=torch.float64) * 1.5
                vv = torch.randn((1, s_r, d_r), generator=gen, dtype=torch.float64) * 0.2
                # Inject 2 moderate-logit tokens with 15x value norm!
                mid = torch.argsort(lg[0])[s_r // 2 : s_r // 2 + 2]
                vv[0, mid] *= 15.0

            probs_r = torch.softmax(lg, dim=-1)
            o_ref_r = torch.einsum("hs,hsd->hd", probs_r, vv)
            o_ref_rn = max(float(o_ref_r.norm().item()), 1e-12)
            # Coarse scorer = exact block LOO (even with an ideal LOO coarse scorer!)
            loo_b = compute_individual_loo_scores_f64(lg, vv, block_size=4)
            errs_c = {}
            for cv in (4, 8, 16, 32):
                blks = sorted(torch.topk(loo_b, k=cv // 4).indices.tolist())
                cand = _expand_blocks_with_protection(blks, seq_len=s_r, block_size=4, protected_set=set())
                sel = _production_r1_select_f64(cand, lg[0], set(), k_budget=4)
                os_, ms_ = exact_subset_attention_output_f64(lg, vv, sel)
                err_v = float((os_ - o_ref_r).norm().item() / o_ref_rn)
                errs_c[cv] = err_v
                mean_err_by_c[cv] += err_v / n_q
                mean_mass_by_c[cv] += float(ms_.item()) / n_q
            if errs_c[8] > errs_c[4] + 1e-9:
                hurt_2k_vs_k += 1
            if errs_c[32] > errs_c[4] + 1e-9:
                hurt_full_vs_k += 1
        prevalence[reg] = {
            "n_queries": n_q,
            "pct_hurt_C2K_gt_CK": round(100.0 * hurt_2k_vs_k / n_q, 2),
            "pct_hurt_Cfull_gt_CK": round(100.0 * hurt_full_vs_k / n_q, 2),
            "mean_rel_l2_by_C": {f"C_{k}": round(v, 5) for k, v in mean_err_by_c.items()},
            "mean_retained_mass_by_C": {f"C_{k}": round(v, 5) for k, v in mean_mass_by_c.items()},
        }

    return {
        "schema": "hhsa_section6_larger_c_hurts_v1",
        "deterministic_counterexample": ce_by_c,
        "counterexample_verified_C16_worse_than_C4": bool(
            ce_by_c["C_16"]["final_output_rel_l2"] > ce_by_c["C_4"]["final_output_rel_l2"] + 0.1
            and ce_by_c["C_16"]["oracle_mass_topK_candidate_coverage"] > ce_by_c["C_4"]["oracle_mass_topK_candidate_coverage"]
        ),
        "regime_prevalence": prevalence,
    }
