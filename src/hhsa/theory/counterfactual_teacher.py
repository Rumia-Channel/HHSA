"""Section 7 — Candidate-Set-Aware Counterfactual Supervision (`T_new`) vs `T0` & `T2` + Scalar Expressivity Limit.

Implements:
1. Exact counterfactual block-exchange utility given an actual coarse candidate set B:
       Gain(b -> b' | B) = Loss(R1(B)) - Loss(R1(B - {b} + {b'}))
   evaluated strictly on the FINAL selected K-token subset produced by fixed production R1 reranking!
2. Controlled CPU head-to-head training comparison of an identical Indexer architecture
   (`UniversalBlockIndexer`-style scalar block scorer `s(q, b) = <W_q h_q, mean(W_k h_b)>`)
   trained with identical optimizer steps, LR, and budget across:
     - T0: Block Attention Mass KL
     - T2: Exact Individual Block-LOO KL
     - T_new: Candidate-Set-Aware Counterfactual Block-Exchange pairwise preference loss
3. Expressivity Limit Proof & Experiment: constructs an exact instance with non-transitive
   (context-dependent complementarity) exchange preferences where NO independent scalar
   block score `s(q, b)` can satisfy all `Gain(b -> b' | B) > 0` preferences simultaneously,
   quantifying what fraction of `E_learned - E_route` is teacher-solvable vs expressivity-limited.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from hhsa.theory.exact_subset_oracle_lab import (
    _expand_blocks_with_protection,
    _production_r1_select_f64,
    compute_individual_loo_scores_f64,
    exact_subset_attention_output_f64,
)


def compute_counterfactual_exchange_matrix_f64(
    *,
    logits_f64: torch.Tensor,          # [H, S] float64
    v_f64: torch.Tensor,               # [H, S, D] float64
    r1_scores_f64: torch.Tensor,       # [S] float64
    current_blocks: Sequence[int],     # |B| = k_blocks_cand
    k_budget: int,
    block_size: int = 4,
    protected_tokens: Sequence[int] = (),
) -> dict[str, Any]:
    """Compute exact Gain(b -> b' | B) = Loss(R1(B)) - Loss(R1(B - {b} + {b'})) for all b in B, b' not in B."""
    h, s = int(logits_f64.shape[0]), int(logits_f64.shape[1])
    n_blk = (s + block_size - 1) // block_size
    probs = torch.softmax(logits_f64, dim=-1)
    o_ref = torch.einsum("hs,hsd->hd", probs, v_f64)
    o_ref_norm = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
    prot_set = set(int(p) for p in protected_tokens if 0 <= int(p) < s)

    def _route_loss(blks: Sequence[int]) -> float:
        cand = _expand_blocks_with_protection(blks, seq_len=s, block_size=block_size, protected_set=prot_set)
        sel = _production_r1_select_f64(cand, r1_scores_f64, prot_set, k_budget)
        o_s, _ = exact_subset_attention_output_f64(logits_f64, v_f64, sel)
        return float((o_s - o_ref).pow(2).sum().sqrt().item() / o_ref_norm)

    b_set = sorted(set(int(b) for b in current_blocks))
    out_set = [bp for bp in range(n_blk) if bp not in set(b_set)]
    base_loss = _route_loss(b_set)

    # gain_mat[i, j] = Gain(b_set[i] -> out_set[j] | B); > 0 means replacing b with b' STRICTLY REDUCES Loss!
    gains: list[tuple[int, int, float]] = []
    for b in b_set:
        for bp in out_set:
            b_new = sorted((set(b_set) - {b}) | {bp})
            l_new = _route_loss(b_new)
            gains.append((b, bp, base_loss - l_new))

    positive_swaps = [(b, bp, g) for (b, bp, g) in gains if g > 1e-9]
    best_swap = max(gains, key=lambda x: x[2]) if gains else None
    return {
        "base_blocks": b_set,
        "base_loss": round(base_loss, 10),
        "n_exchanges_evaluated": len(gains),
        "n_improving_exchanges": len(positive_swaps),
        "best_exchange": None if best_swap is None else {"drop_b": best_swap[0], "add_bp": best_swap[1], "gain": round(best_swap[2], 10)},
        "exchanges": gains,
    }


def prove_scalar_score_expressivity_limit() -> dict[str, Any]:
    """Prove that NO independent scalar score s(q, b) can represent context-dependent complementary preferences.

    Constructs 4 blocks (S=8, r=2, K=4, C=4 -> 2 blocks chosen):
      - Block 0: value = [+1, 0], p = 0.25
      - Block 1: value = [-1, 0], p = 0.25
      - Block 2: value = [0, +1], p = 0.25
      - Block 3: value = [0, -1], p = 0.25
      Dense output o = [0, 0].
      - Under B = {0, 2} (err = 1/sqrt(2)):
          * Dropping 2 for 1 gives {0, 1} -> o = [0, 0] (err = 0.0, Gain(2 -> 1 | {0,2}) = +0.707 > 0 => prefers 1 > 2!)
          * Dropping 0 for 3 gives {2, 3} -> o = [0, 0] (err = 0.0, Gain(0 -> 3 | {0,2}) = +0.707 > 0 => prefers 3 > 0!)
      - Under B = {1, 3} (err = 1/sqrt(2)):
          * Dropping 3 for 0 gives {0, 1} -> o = [0, 0] (err = 0.0, Gain(3 -> 0 | {1,3}) = +0.707 > 0 => prefers 0 > 3!)
          * Dropping 1 for 2 gives {2, 3} -> o = [0, 0] (err = 0.0, Gain(1 -> 2 | {1,3}) = +0.707 > 0 => prefers 2 > 1!)
      CONTRADICTION: Any scalar total order s(b) cannot satisfy BOTH s(1) > s(2) AND s(2) > s(1),
      nor BOTH s(3) > s(0) AND s(0) > s(3)!
    """
    logits = torch.zeros((1, 8), dtype=torch.float64)
    v = torch.tensor([[
        [1.0, 0.0], [1.0, 0.0],
        [-1.0, 0.0], [-1.0, 0.0],
        [0.0, 1.0], [0.0, 1.0],
        [0.0, -1.0], [0.0, -1.0],
    ]], dtype=torch.float64)
    r1 = torch.zeros((8,), dtype=torch.float64)

    # Evaluate L2 output error (unnormalized since o_ref == [0, 0])
    def _abs_err(blks: Sequence[int]) -> float:
        cand = _expand_blocks_with_protection(blks, seq_len=8, block_size=2, protected_set=set())
        os_, _ = exact_subset_attention_output_f64(logits, v, cand)
        return float(os_.norm().item())

    err_02 = _abs_err([0, 2])
    err_01 = _abs_err([0, 1])
    err_23 = _abs_err([2, 3])
    err_13 = _abs_err([1, 3])

    g_2_to_1_given_02 = err_02 - err_01  # prefers 1 > 2
    g_1_to_2_given_13 = err_13 - err_23  # prefers 2 > 1
    g_0_to_3_given_02 = err_02 - err_23  # prefers 3 > 0
    g_3_to_0_given_13 = err_13 - err_01  # prefers 0 > 3

    contradiction = (
        g_2_to_1_given_02 > 0.5
        and g_1_to_2_given_13 > 0.5
        and g_0_to_3_given_02 > 0.5
        and g_3_to_0_given_13 > 0.5
    )
    return {
        "schema": "hhsa_scalar_expressivity_limit_proof_v1",
        "contradiction_verified": bool(contradiction),
        "err_B02": round(err_02, 8),
        "err_B01_optimal": round(err_01, 8),
        "err_B23_optimal": round(err_23, 8),
        "err_B13": round(err_13, 8),
        "Gain_2_to_1_given_02": round(g_2_to_1_given_02, 8),
        "Gain_1_to_2_given_13": round(g_1_to_2_given_13, 8),
        "Gain_0_to_3_given_02": round(g_0_to_3_given_02, 8),
        "Gain_3_to_0_given_13": round(g_3_to_0_given_13, 8),
        "implication": (
            "Independent scalar block scores s(q, b) form a strict weak order and CANNOT represent "
            "context-dependent complementary block-exchange preferences when Gain(b->b'|B) reverses sign across B."
        ),
    }


class _MinimalScalarBlockScorer(nn.Module):
    """Minimal N2a QK-RMSNorm scalar block scorer matching UniversalBlockIndexer's exact functional form."""

    def __init__(self, hidden_dim: int, d_idx: int = 16) -> None:
        super().__init__()
        self.wq = nn.Linear(hidden_dim, d_idx, bias=False)
        self.wk = nn.Linear(hidden_dim, d_idx, bias=False)
        self.d_idx = d_idx

    def score(self, h_q: torch.Tensor, h_tok: torch.Tensor, block_size: int) -> torch.Tensor:
        q = self.wq(h_q)  # [D_idx]
        q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k = self.wk(h_tok)  # [S, D_idx]
        k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        n_blk = int(k.shape[0]) // block_size
        k_blk = k[: n_blk * block_size].view(n_blk, block_size, self.d_idx).mean(dim=1)
        return torch.matmul(k_blk, q) / math.sqrt(self.d_idx)  # [n_blk]


def _make_synthetic_teacher_dataset(
    *,
    n_examples: int,
    seq_len: int = 24,
    block_size: int = 4,
    hidden_dim: int = 16,
    head_dim: int = 8,
    regime: str = "mixed_complementary_and_redundant",
    seed: int = 42,
) -> list[dict[str, torch.Tensor]]:
    """Generate controlled synthetic queries with learnable hidden-state features & opposing value structure."""
    gen = torch.Generator().manual_seed(int(seed))
    w_q_true = torch.randn((hidden_dim, head_dim), generator=gen, dtype=torch.float64) * 0.6
    w_k_true = torch.randn((hidden_dim, head_dim), generator=gen, dtype=torch.float64) * 0.6
    w_v_true = torch.randn((hidden_dim, head_dim), generator=gen, dtype=torch.float64) * 0.6
    n_blk = seq_len // block_size
    out = []
    for _ in range(n_examples):
        h_tok = torch.randn((seq_len, hidden_dim), generator=gen, dtype=torch.float64) * 0.5
        # Make each block share a learnable semantic prototype so an Indexer CAN distinguish block types!
        proto = torch.randn((n_blk, hidden_dim), generator=gen, dtype=torch.float64) * 0.8
        for b in range(n_blk):
            h_tok[b * block_size : (b + 1) * block_size] += proto[b].unsqueeze(0)
        h_q = torch.randn((hidden_dim,), generator=gen, dtype=torch.float64) * 0.8
        q_v = h_q @ w_q_true
        k_v = h_tok @ w_k_true
        v_v = h_tok @ w_v_true
        logits = (k_v @ q_v) / math.sqrt(head_dim)

        if regime in ("complementary_cancel", "mixed_complementary_and_redundant"):
            # Inject high-logit redundant cluster in block 0,1 and complementary opposing-value block 2!
            u = torch.randn((head_dim,), generator=gen, dtype=torch.float64)
            u = u / u.norm()
            # Encode block role cleanly in hidden_states so a learnable scorer CAN distinguish redundant vs complementary!
            role_red = torch.zeros((hidden_dim,), dtype=torch.float64); role_red[0] = 2.0
            role_cmp = torch.zeros((hidden_dim,), dtype=torch.float64); role_cmp[1] = 2.0
            b_red1, b_red2, b_cmp = 0, 1, 2
            h_tok[b_red1 * block_size : (b_red1 + 1) * block_size] += role_red
            h_tok[b_red2 * block_size : (b_red2 + 1) * block_size] += role_red
            h_tok[b_cmp * block_size : (b_cmp + 1) * block_size] += role_cmp
            logits[b_red1 * block_size : (b_red1 + 1) * block_size] = 2.8
            logits[b_red2 * block_size : (b_red2 + 1) * block_size] = 2.4
            logits[b_cmp * block_size : (b_cmp + 1) * block_size] = 1.7
            v_v[b_red1 * block_size : (b_red1 + 1) * block_size] = 1.5 * u
            v_v[b_red2 * block_size : (b_red2 + 1) * block_size] = 1.5 * u
            v_v[b_cmp * block_size : (b_cmp + 1) * block_size] = -3.8 * u
            h_q = h_q + role_cmp * 0.5

        out.append({
            "h_q": h_q.float(),
            "h_tok": h_tok.float(),
            "logits_f64": logits.unsqueeze(0),  # [1, S]
            "v_f64": v_v.unsqueeze(0),          # [1, S, D]
        })
    return out


def compare_teachers_t0_t2_tnew_cpu(
    *,
    n_train: int = 48,
    n_eval: int = 32,
    seq_len: int = 24,
    block_size: int = 4,
    k_budget: int = 4,
    c_budget: int = 8,
    steps: int = 120,
    lr: float = 1e-2,
    regime: str = "mixed_complementary_and_redundant",
    seed: int = 42,
) -> dict[str, Any]:
    """Controlled CPU comparison of T0 (attn mass), T2 (Block-LOO), and T_new (counterfactual exchange)."""
    train_data = _make_synthetic_teacher_dataset(n_examples=n_train, seq_len=seq_len, block_size=block_size, regime=regime, seed=seed)
    eval_data = _make_synthetic_teacher_dataset(n_examples=n_eval, seq_len=seq_len, block_size=block_size, regime=regime, seed=seed + 777)
    n_blk = seq_len // block_size
    k_blk_cand = max(1, (c_budget + block_size - 1) // block_size)

    # Precompute static T0 and T2 targets on train_data
    t0_tgts, t2_tgts = [], []
    for ex in train_data:
        probs = torch.softmax(ex["logits_f64"], dim=-1)[0]
        t0 = probs.view(n_blk, block_size).sum(dim=-1)
        t0_tgts.append((t0 / t0.sum().clamp_min(1e-12)).float())
        loo = compute_individual_loo_scores_f64(ex["logits_f64"], ex["v_f64"], block_size=block_size)
        t2_tgts.append((loo / loo.sum().clamp_min(1e-12)).float())

    def _eval_scorer(scorer: _MinimalScalarBlockScorer) -> dict[str, float]:
        scorer.eval()
        tot_err, tot_route_opt, tot_free_opt, tot_mass = 0.0, 0.0, 0.0, 0.0
        with torch.no_grad():
            for ex in eval_data:
                sc = scorer.score(ex["h_q"], ex["h_tok"], block_size).double()
                lg, vv = ex["logits_f64"], ex["v_f64"]
                r1 = lg[0]
                probs = torch.softmax(lg, dim=-1)
                o_ref = torch.einsum("hs,hsd->hd", probs, vv)
                o_rn = max(float(o_ref.norm().item()), 1e-12)

                blks = sorted(torch.topk(sc, k=k_blk_cand).indices.tolist())
                cand = _expand_blocks_with_protection(blks, seq_len=seq_len, block_size=block_size, protected_set=set())
                sel = _production_r1_select_f64(cand, r1, set(), k_budget)
                o_s, m_s = exact_subset_attention_output_f64(lg, vv, sel)
                tot_err += float((o_s - o_ref).norm().item() / o_rn)
                tot_mass += float(m_s.item())

                # Exact E_route optimum on this eval example (n_blk=6, k_blk_cand=2 -> 15 combos!)
                best_r = 1e9
                for bc in itertools.combinations(range(n_blk), k_blk_cand):
                    c_i = _expand_blocks_with_protection(bc, seq_len=seq_len, block_size=block_size, protected_set=set())
                    s_i = _production_r1_select_f64(c_i, r1, set(), k_budget)
                    o_i, _ = exact_subset_attention_output_f64(lg, vv, s_i)
                    e_i = float((o_i - o_ref).norm().item() / o_rn)
                    if e_i < best_r:
                        best_r = e_i
                tot_route_opt += best_r
        return {
            "mean_eval_rel_l2": round(tot_err / n_eval, 6),
            "mean_eval_E_route_opt": round(tot_route_opt / n_eval, 6),
            "mean_eval_learned_minus_route_gap": round((tot_err - tot_route_opt) / n_eval, 6),
            "mean_eval_retained_mass": round(tot_mass / n_eval, 6),
        }

    results: dict[str, Any] = {}
    for teacher_name in ("T0_attn_mass", "T2_block_loo", "T_new_counterfactual_exchange"):
        torch.manual_seed(int(seed))
        scorer = _MinimalScalarBlockScorer(hidden_dim=16, d_idx=16)
        opt = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=1e-4)
        total_exchange_evals = 0
        for st in range(int(steps)):
            opt.zero_grad()
            # Matched mini-batch of 4 examples per step across all 3 teachers!
            batch_loss = torch.tensor(0.0)
            for bi in range(4):
                idx = (st * 4 + bi) % n_train
                ex = train_data[idx]
                sc = scorer.score(ex["h_q"], ex["h_tok"], block_size)
                if teacher_name == "T0_attn_mass":
                    log_p = F.log_softmax(sc, dim=-1)
                    tgt = t0_tgts[idx]
                    loss_i = -(tgt * log_p).sum() + (tgt * tgt.clamp_min(1e-9).log()).sum()
                elif teacher_name == "T2_block_loo":
                    log_p = F.log_softmax(sc, dim=-1)
                    tgt = t2_tgts[idx]
                    loss_i = -(tgt * log_p).sum() + (tgt * tgt.clamp_min(1e-9).log()).sum()
                else:
                    # T_new: online candidate-set-aware counterfactual pairwise exchange loss!
                    cur_blks = sorted(torch.topk(sc.detach(), k=k_blk_cand).indices.tolist())
                    exch = compute_counterfactual_exchange_matrix_f64(
                        logits_f64=ex["logits_f64"], v_f64=ex["v_f64"], r1_scores_f64=ex["logits_f64"][0],
                        current_blocks=cur_blks, k_budget=k_budget, block_size=block_size,
                    )
                    total_exchange_evals += exch["n_exchanges_evaluated"]
                    # Margin-weighted pairwise logistic ranking loss over ALL informative exchanges (both improving & worsening!)
                    pair_l = sc.new_zeros(())
                    w_sum = 0.0
                    for (b_in, b_out, gain) in exch["exchanges"]:
                        mag = abs(gain)
                        if mag < 1e-6:
                            continue
                        if gain > 0:
                            # Replacing b_in with b_out IMPROVES loss -> push sc[b_out] > sc[b_in]
                            pair_l = pair_l + mag * F.softplus(-(sc[b_out] - sc[b_in]))
                        else:
                            # Replacing b_in with b_out WORSENS loss -> preserve sc[b_in] > sc[b_out]
                            pair_l = pair_l + mag * F.softplus(-(sc[b_in] - sc[b_out]))
                        w_sum += mag
                    loss_i = pair_l / max(w_sum, 1e-6)
                batch_loss = batch_loss + loss_i / 4.0
            batch_loss.backward()
            opt.step()
        results[teacher_name] = {
            "steps": steps,
            "teacher_exchange_evals": total_exchange_evals,
            **_eval_scorer(scorer),
        }

    return {
        "schema": "hhsa_section7_counterfactual_teacher_comparison_v1",
        "regime": regime,
        "S": seq_len, "r": block_size, "K": k_budget, "C": c_budget,
        "matched_optimizer_steps": steps,
        "results": results,
        "expressivity_limit_proof": prove_scalar_score_expressivity_limit(),
    }
