"""Request X Phase E6 — Query-Head-Aware Grouped HHSA (G1, G2, G4, G8, GH).

Model-independent grouped query-head candidate reranking & selection respecting native GQA/MQA KV ownership:
  - `G1`: Shared candidates across all Hq query heads (current baseline)
  - `G2`: 2 independent query-head groups
  - `G4`: 4 independent query-head groups
  - `G8`: 8 independent query-head groups
  - `GH`: Per-query-head independent selection (Hq groups)

Supports head aggregation modes: `mean`, `max`, `attn_mass_weighted`, and compares regimes at BOTH:
  A. Equal total unique KV read budget (`unique_kv_reads`)
  B. Equal attention score-operation budget (`total_qk_ops`)

Reports: `inter_head_candidate_overlap`, `lost_attention_mass_by_head`, `worst_head_rel_l2`,
`mean_attn_output_rel_l2`, and `actual_unique_kv_reads`. Zero model-name heuristics!
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F

from hhsa.kernels.accelerated_hierarchical_decode import lexicographic_topk_indices

HeadAggMode = Literal["mean", "max", "attn_mass_weighted"]


def grouped_head_rerank_and_attend(
    *,
    q: torch.Tensor,               # [1, Hq, 1, D]
    k_cand: torch.Tensor,          # [1, Hkv, C, D]
    v_cand: torch.Tensor,          # [1, Hkv, C, D]
    cand_pos: torch.Tensor,        # [C] int64
    valid_slot: torch.Tensor,      # [C] bool
    prot_slot: torch.Tensor,       # [C] bool
    scaling: float,
    k_per_group: int,
    num_groups: int = 1,
    agg_mode: HeadAggMode = "mean",
    k_full_dense: torch.Tensor | None = None,  # [1, Hkv, tk, D] optional for exact headwise diagnostic!
    v_full_dense: torch.Tensor | None = None,  # [1, Hkv, tk, D]
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Model-independent grouped query-head reranking & attention over shared candidate pool `[C]`."""
    _b, hq, _tq, d = q.shape
    hkv = int(k_cand.shape[1])
    c_len = int(cand_pos.numel())
    n_rep = hq // hkv
    g_eff = max(1, min(int(num_groups), hq))
    while hq % g_eff != 0 and g_eff > 1:
        g_eff -= 1
    heads_per_g = hq // g_eff
    k_g = min(int(k_per_group), c_len)

    # Compute per-head R1 scores `[Hq, C]` in FP32
    qf = q[0, :, 0, :].float().view(hkv, n_rep, d)
    kc_f = k_cand[0].float()
    vc_f = v_cand[0].float()
    head_r1 = (torch.einsum("hrd,hcd->hrc", qf, kc_f) * float(scaling)).reshape(hq, c_len)  # [Hq, C]

    out_heads = torch.empty((1, hq, 1, d), device=q.device, dtype=torch.float32)
    sel_sets: list[set[int]] = []
    union_slots: set[int] = set()
    total_qk_ops = 0

    for gi in range(g_eff):
        h0, h1 = gi * heads_per_g, (gi + 1) * heads_per_g
        grp_r1 = head_r1[h0:h1]  # [heads_per_g, C]
        if agg_mode == "mean":
            g_sc = grp_r1.mean(dim=0)
        elif agg_mode == "max":
            g_sc = grp_r1.amax(dim=0)
        elif agg_mode == "attn_mass_weighted":
            w = torch.softmax(grp_r1.masked_fill(~valid_slot.unsqueeze(0), -1e9), dim=-1)
            g_sc = (w * grp_r1).sum(dim=0) / w.sum(dim=0).clamp_min(1e-9)
        else:
            raise ValueError(f"Unsupported agg_mode={agg_mode!r}")

        sel_loc = lexicographic_topk_indices(g_sc, cand_pos, valid_slot, prot_slot, k=k_g)
        sel_pos_g = cand_pos[sel_loc]
        s_set = set(int(x) for x in sel_pos_g.detach().cpu().tolist())
        sel_sets.append(s_set)
        union_slots |= s_set
        total_qk_ops += heads_per_g * k_g

        # Attend each head in this group over its group's selected slots respecting native GQA KV owner!
        for hi in range(h0, h1):
            kv_h = hi // n_rep
            qh = q[0, hi, 0, :].float()          # [D]
            kh = kc_f[kv_h, sel_loc, :]          # [k_g, D]
            vh = vc_f[kv_h, sel_loc, :]          # [k_g, D]
            sc_h = torch.matmul(kh, qh) * float(scaling)
            pr_h = torch.softmax(sc_h, dim=-1)
            out_heads[0, hi, 0, :] = torch.matmul(pr_h, vh)

    # Inter-head group candidate Jaccard overlap
    if len(sel_sets) > 1:
        overlaps = []
        for i in range(len(sel_sets)):
            for j in range(i + 1, len(sel_sets)):
                overlaps.append(len(sel_sets[i] & sel_sets[j]) / max(1, len(sel_sets[i] | sel_sets[j])))
        mean_overlap = round(sum(overlaps) / len(overlaps), 5)
    else:
        mean_overlap = 1.0

    diag: dict[str, Any] = {
        "num_groups": g_eff,
        "heads_per_group": heads_per_g,
        "agg_mode": agg_mode,
        "k_per_group": k_g,
        "actual_unique_kv_reads": len(union_slots),
        "total_attn_score_ops": total_qk_ops,
        "inter_group_jaccard_overlap": mean_overlap,
    }

    if k_full_dense is not None and v_full_dense is not None:
        kd = k_full_dense[0].float()
        vd = v_full_dense[0].float()
        lg_d = torch.einsum("hrd,htd->hrt", qf, kd) * float(scaling)
        pr_d = torch.softmax(lg_d, dim=-1)  # [Hkv, N_REP, tk]
        out_d = torch.einsum("hrt,htd->hrd", pr_d, vd).reshape(1, hq, 1, d)
        per_head_l2 = []
        lost_mass = []
        for hi in range(hq):
            gi = hi // heads_per_g
            kv_h, r_i = hi // n_rep, hi % n_rep
            err_h = float((out_heads[0, hi] - out_d[0, hi]).norm().item() / max(1e-12, float(out_d[0, hi].norm().item())))
            per_head_l2.append(err_h)
            idx_t = torch.tensor(sorted(sel_sets[gi]), device=q.device, dtype=torch.long)
            lost_mass.append(max(0.0, 1.0 - float(pr_d[kv_h, r_i, idx_t].sum().item())))
        diag["mean_attn_output_rel_l2"] = round(sum(per_head_l2) / len(per_head_l2), 5)
        diag["worst_head_rel_l2"] = round(max(per_head_l2), 5)
        diag["mean_lost_attention_mass"] = round(sum(lost_mass) / len(lost_mass), 5)
        diag["worst_head_lost_attention_mass"] = round(max(lost_mass), 5)

    return out_heads.to(q.dtype), diag
