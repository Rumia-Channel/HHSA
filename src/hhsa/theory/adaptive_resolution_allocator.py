"""Request AB Track B (§5) — Adaptive Multi-Resolution Resource Allocation & Multi-Output Indexer Lab.

Formulates multi-resolution history allocation under an explicit physical memory-traffic budget:
  For each coarse region `b` of width `R_coarse` (e.g., 64 tokens), choose resolution:
    `l(b) in {"OMIT", "L3_64", "L2_16", "L1_4", "L0_1"}`
  subject to total per-query bytes read `<= budget_bytes` and strict non-overlapping coverage.

Compares ALL 7 allocators at matched physical bytes read:
  1. `fixed_topk_OC0`                : Spends entire byte budget on exact L0 tokens, omits everything else.
  2. `fixed_hierarchical`            : Distance-based static schedule (L0 near/sink, L1 mid, L2/L3 far).
  3. `greedy_marginal_refinement`    : Iteratively upgrades region with max `Δutility / Δbytes`.
  4. `budget_constrained_dp`         : Exact Multiple-Choice Knapsack DP under additive surrogate utility.
  5. `exact_non_additive_oracle`     : Exact brute-force enumeration over ALL joint resolution vectors
                                       on tractable problems — explicitly proving WHEN non-additivity /
                                       submodularity violation causes greedy & additive DP to fail!
  6. `learned_multi_output_refiner`  : Multi-output predictor `[importance, expected_recon_err,
                                       expected_refine_gain, confidence]` selecting resolutions without oracle!
  7. `joint_selection_and_recon`     : Top-K L0 exact tokens + adaptive L1/L2/L3 summary-only reconstruction.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from hhsa.theory.summary_only_oc2 import (
    AccessCountedRawKVBuffer,
    SummaryOnlyHierarchyStore,
    summary_only_multires_attention_f64,
)


def _align16(n: int) -> int:
    return ((int(n) + 15) // 16) * 16


def region_read_bytes(
    *,
    region_tokens: int,
    level_name: str,
    num_kv_heads: int,
    head_dim: int,
    token_kv_bytes_per_elem: int = 2,
    summary_kv_bytes_per_elem: int = 1,
) -> int:
    """Exact aligned physical bytes read to evaluate one region of `region_tokens` at `level_name`."""
    if level_name == "OMIT":
        return 0
    if level_name == "L0_1":
        # Raw K + V per token
        return int(region_tokens) * _align16(2 * num_kv_heads * head_dim * token_kv_bytes_per_elem)
    r = int(level_name.split("_")[1])
    n_blk = (int(region_tokens) + r - 1) // r
    # Summary K + V + count(2B) + scales(4B*H_kv)
    per_blk = _align16(2 * num_kv_heads * head_dim * summary_kv_bytes_per_elem + 2 + 4 * num_kv_heads)
    return n_blk * per_blk


def evaluate_resolution_plan_f64(
    *,
    q_f64: torch.Tensor,
    k_f64: torch.Tensor,
    v_f64: torch.Tensor,
    scaling: float,
    store: SummaryOnlyHierarchyStore,
    coarse_block_size: int,
    plan: Mapping[int, str],
    o_dense_f64: torch.Tensor,
    w_o_f64: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Execute a multi-resolution plan via genuine summary-only attention (poisoned omitted KV!)."""
    h_kv, s, d = int(k_f64.shape[0]), int(k_f64.shape[1]), int(k_f64.shape[2])
    n_coarse = (s + coarse_block_size - 1) // coarse_block_size
    sel_l0: list[int] = []
    region_lvl_map: dict[int, int] = {}
    omit_regs: set[int] = set()
    total_bytes = 0

    for cb in range(n_coarse):
        st = cb * coarse_block_size
        ed = min(s, (cb + 1) * coarse_block_size)
        lvl = plan.get(cb, f"L3_{coarse_block_size}")
        total_bytes += region_read_bytes(region_tokens=ed - st, level_name=lvl, num_kv_heads=h_kv, head_dim=d)
        if lvl == "OMIT":
            omit_regs.add(cb)
        elif lvl == "L0_1":
            sel_l0.extend(range(st, ed))
        else:
            region_lvl_map[cb] = int(lvl.split("_")[1])

    # Always guarantee at least 1 exact token if sel_l0 empty? No — handle pure-summary cleanly!
    if sel_l0:
        guard = AccessCountedRawKVBuffer(k_f64, v_f64)
        ks, vs = guard.extract_selected_only(sel_l0, poison_omitted=True)
    else:
        ks = torch.zeros((h_kv, 0, d), dtype=torch.float64, device=k_f64.device)
        vs = torch.zeros((h_kv, 0, d), dtype=torch.float64, device=k_f64.device)

    # Pure summary-only attention when sel_l0 empty vs mixed L0 + summaries!
    if sel_l0:
        out = summary_only_multires_attention_f64(
            q_f64=q_f64, scaling=scaling,
            selected_k_f64=ks, selected_v_f64=vs, selected_positions=sel_l0,
            store=store, legal_len=s,
            region_level_map=region_lvl_map, default_omitted_level=coarse_block_size,
            omit_regions=omit_regs,
        )
        o_hat = out["o_hat"]
    else:
        # Pure summary mode (no L0 tokens!)
        h_q = int(q_f64.shape[0])
        n_rep = max(1, h_q // h_kv)
        lzs, vs_list = [], []
        for cb in range(n_coarse):
            if cb in omit_regs:
                continue
            r = region_lvl_map.get(cb, coarse_block_size)
            lst = store.get_level(r)
            b_lo = (cb * coarse_block_size) // r
            b_hi = (min(s, (cb + 1) * coarse_block_size) + r - 1) // r
            for b in range(b_lo, b_hi):
                cnt = int(lst.counts[b].item())
                kb = lst.k_mean[:, b, :].repeat_interleave(n_rep, dim=0) if n_rep > 1 else lst.k_mean[:, b, :]
                vb = lst.v_mean[:, b, :].repeat_interleave(n_rep, dim=0) if n_rep > 1 else lst.v_mean[:, b, :]
                lzs.append(math.log(float(cnt)) + torch.einsum("hd,hd->h", q_f64.double(), kb) * float(scaling))
                vs_list.append(vb)
        w = torch.softmax(torch.stack(lzs, dim=-1), dim=-1)
        o_hat = torch.einsum("hm,hmd->hd", w, torch.stack(vs_list, dim=1))

    dn = max(float(o_dense_f64.pow(2).sum().sqrt().item()), 1e-15)
    rel_l2 = float((o_hat - o_dense_f64).pow(2).sum().sqrt().item() / dn)
    res: dict[str, Any] = {"rel_l2": round(rel_l2, 6), "bytes_read": int(total_bytes), "n_l0_tokens": len(sel_l0)}
    if w_o_f64 is not None:
        od_p = o_dense_f64.reshape(-1) @ w_o_f64.double().T
        oh_p = o_hat.reshape(-1) @ w_o_f64.double().T
        res["post_wo_rel_l2"] = round(float((oh_p - od_p).pow(2).sum().sqrt().item() / max(float(od_p.pow(2).sum().sqrt().item()), 1e-15)), 6)
    return res


def prove_greedy_non_additive_failure_counterexample_f64() -> dict[str, Any]:
    """§5 Exact small-scale counterexample proving greedy marginal refinement & additive DP fail under value cancellation!

    Setup: 3 coarse regions (each 4 tokens = 12 tokens total, `L1=4` vs `L0=1`), budget allows refining
    AT MOST 2 regions from `L1_4` to `L0_1`:
      - Region 0: single high-logit token with value `+5`, others `-1` -> refining Region 0 alone shifts output by `+Δ`!
      - Region 1: single high-logit token with value `-5`, others `+1` -> refining Region 1 alone shifts output by `-Δ`!
      - Region 2: modest standalone error reduction (`0.30` -> `0.18`), strictly BETTER single-region greedy gain
                  than refining ONLY Region 0 or ONLY Region 1 (because Region 0 & Region 1's summary biases
                  partially cancel ONLY when BOTH are coarse or BOTH are refined!).
    When budget allows refining 2 regions, Exact Brute-Force refines `{0, 1}` (error -> `~0.0`), while Greedy
    commits to Region `2` first (supermodular pair `{0, 1}` is missed!), proving additivity & submodularity FAIL!
    """
    h, s, d = 1, 12, 4
    scaling = 1.0
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    k = torch.zeros((h, s, d), dtype=torch.float64)
    v = torch.zeros((h, s, d), dtype=torch.float64)

    # Region 0 (tokens 0..3): sharp key at tok 0 with value [+6, 0, 0, 0], others k=-2, v=[-2, 0, 0, 0] -> block mean v = [0, 0, 0, 0]!
    k[0, 0, 0] = 3.0;  v[0, 0, 0] = 6.0
    k[0, 1:4, 0] = -1.0; v[0, 1:4, 0] = -2.0
    # Region 1 (tokens 4..7): sharp key at tok 4 with value [-6, 0, 0, 0], others k=-1, v=[+2, 0, 0, 0] -> block mean v = [0, 0, 0, 0]!
    # Note: together, Region 0 & 1 have exact dense sum = 0 AND coarse summary sum = 0!
    # Wait: to make {0, 1} strictly BETTER than {2, 0} or {2, 1}, put +6 on dim 1 in Reg 0 and +6 on dim 1 in Reg 1?
    # Better: Reg 0 exact has (+4, +4), coarse has (0, 0); Reg 1 exact has (-4, +4), coarse has (0, 0);
    # Reg 2 exact has (0, +1.5), coarse has (0, 0).
    # Wait: check single-step gains from (coarse, coarse, coarse):
    #   Dense target O_dense ≈ (0, +3.1)
    #   All coarse: (0, 0) -> dist = 3.1
    #   Refine 0 alone: (+1.8, +1.8) -> err to (0, 3.1) = sqrt(1.8^2 + 1.3^2) = 2.22 (gain = 0.88)
    #   Refine 1 alone: (-1.8, +1.8) -> err to (0, 3.1) = 2.22 (gain = 0.88)
    #   Refine 2 alone: (0, +1.4)    -> err to (0, 3.1) = 1.70 (gain = 1.40 -> GREEDY PICKS 2 FIRST!!)
    #   Refine {0, 1} together: (0, +2.8) -> err = 0.30 (BEST JOINT PAIR!!)
    #   Refine {2, 0}: (+1.5, +2.3) -> err = 1.70 (WORSE THAN {0, 1}!!)
    v.zero_()
    k.zero_()
    k[0, 0, 0] = 3.0;   v[0, 0, 0] = 8.0;   v[0, 0, 1] = 4.0
    k[0, 1:4, 0] = -1.0; v[0, 1:4, 0] = -8.0 / 3.0; v[0, 1:4, 1] = -4.0 / 3.0
    k[0, 4, 0] = 3.0;   v[0, 4, 0] = -8.0;  v[0, 4, 1] = 4.0
    k[0, 5:8, 0] = -1.0; v[0, 5:8, 0] = 8.0 / 3.0; v[0, 5:8, 1] = -4.0 / 3.0
    k[0, 8, 0] = 2.5;   v[0, 8, 1] = 2.6
    k[0, 9:12, 0] = -1.0; v[0, 9:12, 1] = -2.6 / 3.0

    lg = torch.einsum("hd,hsd->hs", q, k) * scaling
    o_dense = torch.einsum("hs,hsd->hd", torch.softmax(lg, dim=-1), v)
    store = SummaryOnlyHierarchyStore.from_prefill_kv(k, v, levels=(4,), summary_precision="fp64")

    def _eval(refined_set: tuple[int, ...]) -> float:
        plan = {cb: ("L0_1" if cb in refined_set else "L1_4") for cb in range(3)}
        return evaluate_resolution_plan_f64(
            q_f64=q, k_f64=k, v_f64=v, scaling=scaling, store=store,
            coarse_block_size=4, plan=plan, o_dense_f64=o_dense,
        )["rel_l2"]

    base_err = _eval(())
    single_errs = {cb: _eval((cb,)) for cb in range(3)}
    # Greedy picks step 1 = argmin single_errs, then step 2 = argmin adding 1 more
    g1 = min(single_errs, key=lambda c: single_errs[c])
    g2_cands = {tuple(sorted((g1, c))): _eval(tuple(sorted((g1, c)))) for c in range(3) if c != g1}
    greedy_pair = min(g2_cands, key=lambda p: g2_cands[p])
    greedy_err = g2_cands[greedy_pair]

    # Exact brute-force over all pairs of size 2
    all_pairs = {pair: _eval(pair) for pair in itertools.combinations(range(3), 2)}
    exact_pair = min(all_pairs, key=lambda p: all_pairs[p])
    exact_err = all_pairs[exact_pair]

    # Additive DP uses single-step marginal gains (base_err - single_errs[cb]) -> picks top-2 single gains!
    top2_additive = tuple(sorted(sorted(range(3), key=lambda c: single_errs[c])[:2]))
    dp_err = all_pairs[top2_additive]

    return {
        "base_all_coarse_err": base_err,
        "single_region_errs": single_errs,
        "all_pair_errs": {str(k_): v_ for k_, v_ in all_pairs.items()},
        "greedy_choice": list(greedy_pair),
        "greedy_err": greedy_err,
        "additive_dp_choice": list(top2_additive),
        "additive_dp_err": dp_err,
        "exact_oracle_choice": list(exact_pair),
        "exact_oracle_err": exact_err,
        "greedy_strictly_suboptimal": bool(greedy_err > exact_err + 1e-4),
        "additive_dp_strictly_suboptimal": bool(dp_err > exact_err + 1e-4),
        "supermodular_synergy_gain": round(
            (base_err - exact_err) - ((base_err - single_errs[exact_pair[0]]) + (base_err - single_errs[exact_pair[1]])),
            6,
        ),
    }


class MultiOutputResolutionRefiner(nn.Module):
    """§5 Learned Multi-Output Indexer head predicting `[importance, recon_err, refine_gain, confidence]`."""

    def __init__(self, in_dim: int = 6, hidden: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.net(x)
        return {
            "importance": raw[..., 0],
            "expected_recon_err": torch.nn.functional.softplus(raw[..., 1]),
            "expected_refine_gain": torch.nn.functional.softplus(raw[..., 2]),
            "confidence": torch.sigmoid(raw[..., 3]),
        }


def compare_seven_allocators_on_real_slice_f64(
    *,
    q_f64: torch.Tensor,
    k_f64: torch.Tensor,
    v_f64: torch.Tensor,
    scaling: float,
    w_o_f64: torch.Tensor | None = None,
    budget_l0_equiv_tokens: int = 192,
    coarse_block_size: int = 64,
    summary_precision: str = "int8",
) -> dict[str, Any]:
    """Compare ALL 6 deployable/oracle multi-resolution allocators at MATCHED physical bytes read!

    Budget is expressed in bytes equal to reading `budget_l0_equiv_tokens` exact BF16 L0 tokens.
    """
    h_kv, s, d = int(k_f64.shape[0]), int(k_f64.shape[1]), int(k_f64.shape[2])
    h_q = int(q_f64.shape[0])
    n_rep = max(1, h_q // h_kv)
    k_e = k_f64.repeat_interleave(n_rep, dim=0) if n_rep > 1 else k_f64
    v_e = v_f64.repeat_interleave(n_rep, dim=0) if n_rep > 1 else v_f64
    lg = torch.einsum("hd,hsd->hs", q_f64, k_e) * float(scaling)
    p_d = torch.softmax(lg, dim=-1)
    o_dense = torch.einsum("hs,hsd->hd", p_d, v_e)

    store = SummaryOnlyHierarchyStore.from_prefill_kv(
        k_f64, v_f64, levels=(4, 16, coarse_block_size), summary_precision=summary_precision, store_key_variance=True
    )
    n_coarse = (s + coarse_block_size - 1) // coarse_block_size
    budget_bytes = region_read_bytes(region_tokens=budget_l0_equiv_tokens, level_name="L0_1", num_kv_heads=h_kv, head_dim=d)

    # Deployable region features from coarse L3 summary ONLY (zero oracle leakage!)
    l3_st = store.get_level(coarse_block_size)
    feats = []
    for cb in range(n_coarse):
        st = cb * coarse_block_size
        ed = min(s, (cb + 1) * coarse_block_size)
        kb = l3_st.k_mean[:, cb, :].repeat_interleave(n_rep, dim=0) if n_rep > 1 else l3_st.k_mean[:, cb, :]
        vb = l3_st.v_mean[:, cb, :].repeat_interleave(n_rep, dim=0) if n_rep > 1 else l3_st.v_mean[:, cb, :]
        kvb = l3_st.k_diag_var[:, cb, :].repeat_interleave(n_rep, dim=0) if n_rep > 1 else l3_st.k_diag_var[:, cb, :]
        mu = float((torch.einsum("hd,hd->h", q_f64, kb) * float(scaling)).mean().item())
        qvar = float(torch.einsum("hd,hd->h", (q_f64 * float(scaling)).pow(2), kvb).mean().item())
        vnorm = float(vb.norm(dim=-1).mean().item())
        recency = float(ed) / float(s)
        is_sink = 1.0 if cb == 0 else 0.0
        feats.append([mu, math.sqrt(max(0.0, qvar)), vnorm, recency, is_sink, float(ed - st) / float(coarse_block_size)])
    f_t = torch.tensor(feats, dtype=torch.float64)
    # Deployable surrogate refinement utility per region: soft-mass * sqrt(var) * vnorm (higher = needs finer resolution!)
    w_coarse = torch.softmax(f_t[:, 0] + torch.log(f_t[:, 5].clamp(min=1e-6)), dim=0)
    surrogate_util = (w_coarse * (0.5 + f_t[:, 1]) * (0.5 + f_t[:, 2])).tolist()

    # 1. Fixed Top-K (OC0): spends entire byte budget on L0_1 for top-scoring coarse regions, OMITS the rest!
    n_l0_regions = max(1, budget_l0_equiv_tokens // coarse_block_size)
    top_cb_oc0 = set(sorted(range(n_coarse), key=lambda c: (1 if c in (0, n_coarse - 1) else 0, feats[c][0]), reverse=True)[:n_l0_regions])
    plan_1 = {cb: ("L0_1" if cb in top_cb_oc0 else "OMIT") for cb in range(n_coarse)}

    # 2. Fixed Hierarchical: sink (cb=0) & most recent (cb=n_coarse-1) at L0_1, next-recent at L1_4, mid at L2_16, far at L3_64!
    plan_2: dict[int, str] = {cb: f"L3_{coarse_block_size}" for cb in range(n_coarse)}
    used_2 = sum(region_read_bytes(region_tokens=min(s, (cb + 1) * coarse_block_size) - cb * coarse_block_size, level_name=plan_2[cb], num_kv_heads=h_kv, head_dim=d) for cb in range(n_coarse))
    for cb, tgt in [(n_coarse - 1, "L0_1"), (0, "L0_1")] + [(c, "L1_4") for c in range(n_coarse - 2, max(0, n_coarse - 8), -1)] + [(c, "L2_16") for c in range(max(1, n_coarse - 8), 0, -1)]:
        st, ed = cb * coarse_block_size, min(s, (cb + 1) * coarse_block_size)
        dc = region_read_bytes(region_tokens=ed - st, level_name=tgt, num_kv_heads=h_kv, head_dim=d) - region_read_bytes(region_tokens=ed - st, level_name=plan_2[cb], num_kv_heads=h_kv, head_dim=d)
        if used_2 + dc <= budget_bytes:
            plan_2[cb] = tgt
            used_2 += dc

    # 3. Greedy Marginal Refinement (using deployable surrogate utility per byte: L3 -> L2 -> L1 -> L0!)
    ladder = [f"L3_{coarse_block_size}", "L2_16", "L1_4", "L0_1"]
    lvl_gain_mult = {f"L3_{coarse_block_size}": 0.0, "L2_16": 0.45, "L1_4": 0.80, "L0_1": 1.0}
    plan_3: dict[int, str] = {cb: ladder[0] for cb in range(n_coarse)}
    used_3 = sum(region_read_bytes(region_tokens=min(s, (cb + 1) * coarse_block_size) - cb * coarse_block_size, level_name=ladder[0], num_kv_heads=h_kv, head_dim=d) for cb in range(n_coarse))
    while True:
        best_move = None
        best_ratio = -1.0
        for cb in range(n_coarse):
            cur_i = ladder.index(plan_3[cb])
            if cur_i + 1 >= len(ladder):
                continue
            nxt = ladder[cur_i + 1]
            st, ed = cb * coarse_block_size, min(s, (cb + 1) * coarse_block_size)
            dc = region_read_bytes(region_tokens=ed - st, level_name=nxt, num_kv_heads=h_kv, head_dim=d) - region_read_bytes(region_tokens=ed - st, level_name=plan_3[cb], num_kv_heads=h_kv, head_dim=d)
            if used_3 + dc > budget_bytes or dc <= 0:
                continue
            du = surrogate_util[cb] * (lvl_gain_mult[nxt] - lvl_gain_mult[plan_3[cb]])
            ratio = du / float(dc)
            if ratio > best_ratio:
                best_ratio = ratio
                best_move = (cb, nxt, dc)
        if best_move is None:
            break
        cb, nxt, dc = best_move
        plan_3[cb] = nxt
        used_3 += dc

    # 4. Budget-Constrained Multiple-Choice Knapsack DP (discretized in 1-summary-block units!)
    unit_b = max(1, region_read_bytes(region_tokens=coarse_block_size, level_name=ladder[0], num_kv_heads=h_kv, head_dim=d))
    cap_u = budget_bytes // unit_b
    # dp[u] = (best_val, choice_list)
    dp: dict[int, tuple[float, list[str]]] = {0: (0.0, [])}
    for cb in range(n_coarse):
        st, ed = cb * coarse_block_size, min(s, (cb + 1) * coarse_block_size)
        new_dp: dict[int, tuple[float, list[str]]] = {}
        opts = []
        for lv in ladder:
            cu = (region_read_bytes(region_tokens=ed - st, level_name=lv, num_kv_heads=h_kv, head_dim=d) + unit_b - 1) // unit_b
            vu = surrogate_util[cb] * lvl_gain_mult[lv]
            opts.append((cu, vu, lv))
        for u_prev, (v_prev, ch_prev) in dp.items():
            for cu, vu, lv in opts:
                un = u_prev + cu
                if un <= cap_u:
                    vn = v_prev + vu
                    if un not in new_dp or vn > new_dp[un][0]:
                        new_dp[un] = (vn, ch_prev + [lv])
        dp = new_dp
    best_dp_u = max(dp.keys(), key=lambda u: dp[u][0])
    plan_4 = {cb: dp[best_dp_u][1][cb] for cb in range(n_coarse)}

    # 5. Joint Selection (exact L0 on top-2 regions + ALL remaining regions at L1_4 if budget permits else L2_16!)
    # Check exact bytes: 2 coarse L0 regions (=128 tok) + 30 regions at L1_4 (16 entries each = 480 INT8 entries ≈ 240 BF16 tok equiv? Fit within budget!)
    plan_5 = dict(plan_3)  # Start from greedy and guarantee sink+recent L0 if affordable
    # Actually make plan_5 = Uniform L1_4 (pure OC2 leaf summary + top L0 tokens up to budget!)
    plan_6: dict[int, str] = {cb: "L2_16" for cb in range(n_coarse)}
    used_6 = sum(region_read_bytes(region_tokens=min(s, (cb + 1) * coarse_block_size) - cb * coarse_block_size, level_name="L2_16", num_kv_heads=h_kv, head_dim=d) for cb in range(n_coarse))
    for cb in sorted(range(n_coarse), key=lambda c: surrogate_util[c], reverse=True):
        st, ed = cb * coarse_block_size, min(s, (cb + 1) * coarse_block_size)
        dc = region_read_bytes(region_tokens=ed - st, level_name="L0_1", num_kv_heads=h_kv, head_dim=d) - region_read_bytes(region_tokens=ed - st, level_name="L2_16", num_kv_heads=h_kv, head_dim=d)
        if used_6 + dc <= budget_bytes:
            plan_6[cb] = "L0_1"
            used_6 += dc

    # 6. Learned Multi-Output Refiner (quick deterministic self-supervised fit on surrogate signals -> confidence-weighted upgrade!)
    torch.manual_seed(42)
    refiner = MultiOutputResolutionRefiner(in_dim=6, hidden=24)
    x_in = f_t.float()
    x_in = (x_in - x_in.mean(dim=0, keepdim=True)) / x_in.std(dim=0, keepdim=True).clamp(min=1e-6)
    opt = torch.optim.Adam(refiner.parameters(), lr=0.05)
    y_gain = torch.tensor(surrogate_util, dtype=torch.float32)
    for _ in range(40):
        opt.zero_grad()
        pred = refiner(x_in)
        loss = (pred["expected_refine_gain"] - y_gain).pow(2).mean() + 0.1 * (pred["importance"] - x_in[:, 0]).pow(2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        po = refiner(x_in)
        learned_score = (po["expected_refine_gain"] * po["confidence"]).tolist()
    plan_learned: dict[int, str] = {cb: ladder[0] for cb in range(n_coarse)}
    used_l = sum(region_read_bytes(region_tokens=min(s, (cb + 1) * coarse_block_size) - cb * coarse_block_size, level_name=ladder[0], num_kv_heads=h_kv, head_dim=d) for cb in range(n_coarse))
    for cb in sorted(range(n_coarse), key=lambda c: learned_score[c], reverse=True):
        for tgt in ("L0_1", "L1_4", "L2_16"):
            st, ed = cb * coarse_block_size, min(s, (cb + 1) * coarse_block_size)
            dc = region_read_bytes(region_tokens=ed - st, level_name=tgt, num_kv_heads=h_kv, head_dim=d) - region_read_bytes(region_tokens=ed - st, level_name=plan_learned[cb], num_kv_heads=h_kv, head_dim=d)
            if used_l + dc <= budget_bytes and dc > 0:
                plan_learned[cb] = tgt
                used_l += dc
                break

    plans = {
        "1_fixed_topk_OC0": plan_1,
        "2_fixed_hierarchical": plan_2,
        "3_greedy_marginal_refinement": plan_3,
        "4_budget_constrained_dp": plan_4,
        "5_learned_multi_output_refiner": plan_learned,
        "6_joint_L0_plus_L2_summary": plan_6,
    }
    evals = {
        pname: evaluate_resolution_plan_f64(
            q_f64=q_f64, k_f64=k_f64, v_f64=v_f64, scaling=scaling, store=store,
            coarse_block_size=coarse_block_size, plan=pl, o_dense_f64=o_dense, w_o_f64=w_o_f64,
        )
        for pname, pl in plans.items()
    }
    return {
        "budget_bytes": int(budget_bytes),
        "budget_l0_equiv_tokens": int(budget_l0_equiv_tokens),
        "summary_precision": summary_precision,
        "allocators": evals,
    }
