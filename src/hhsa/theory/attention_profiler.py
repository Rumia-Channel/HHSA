"""Request AA Research Track A — 16-Metric Attention Distribution Profiler & 6 Dataset Selection Strategies.

Measures model-, layer-, head-, language-, domain-, length-, and position-dependent attention
geometry on both synthetic and captured real-model activations without assuming any unvalidated
composite score. Compares 6 data-selection strategies (A..F) under matched doc/token/query budgets.
"""

from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

import torch


def _effective_rank_from_matrix(mat_f64: torch.Tensor) -> float:
    """Roy & Vetterli (2007) effective rank = exp(Shannon entropy of normalized squared singular values)."""
    if mat_f64.numel() == 0:
        return 0.0
    m = mat_f64.reshape(-1, int(mat_f64.shape[-1]))
    # Cap rows for fast exact SVD on long contexts while preserving covariance spectrum
    if int(m.shape[0]) > 1024:
        step = max(1, int(m.shape[0]) // 1024)
        m = m[::step]
    sv = torch.linalg.svdvals(m)
    e = sv.pow(2)
    tot = float(e.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = (e / tot).clamp_min(1e-18)
    ent = float(-(p * p.log()).sum().item())
    return float(math.exp(ent))


def profile_attention_window_f64(
    *,
    logits_f64: torch.Tensor,            # [H, S] float64
    k_f64: torch.Tensor,                 # [H_kv, S, D] float64
    v_f64: torch.Tensor,                 # [H_kv, S, D] float64
    query_abs_pos: int | None = None,
    block_size: int = 4,
    sink_tokens: int = 4,
    recent_tokens: int = 64,
    k_probe: int = 32,
    w_o_f64: torch.Tensor | None = None,  # optional [H*D, H*D]
    prev_step_topk_set: set[int] | None = None,
    prev_layer_topk_set: set[int] | None = None,
) -> dict[str, Any]:
    """Compute all 16 Track A attention distribution diagnostics on one query window."""
    h, s = int(logits_f64.shape[0]), int(logits_f64.shape[1])
    h_kv, _sk, d = int(k_f64.shape[0]), int(k_f64.shape[1]), int(k_f64.shape[2])
    n_rep = max(1, h // h_kv)
    v_exp = v_f64.repeat_interleave(n_rep, dim=0) if n_rep > 1 else v_f64  # [H, S, D]

    probs = torch.softmax(logits_f64, dim=-1)  # [H, S]
    p_mean = probs.mean(dim=0)                 # [S]
    q_pos = int(query_abs_pos) if query_abs_pos is not None else (s - 1)

    # 1-2. Attention entropy & effective support size exp(H)
    h_ent = -(probs * probs.clamp_min(1e-18).log()).sum(dim=-1)  # [H]
    mean_ent = float(h_ent.mean().item())
    eff_supp = float(h_ent.exp().mean().item())

    # 3. Top-K attention concentration
    k_eff = min(s, max(1, int(k_probe)))
    top_vals, top_idx = torch.topk(p_mean, k=k_eff)
    topk_conc = float(top_vals.sum().item())
    cur_topk_set = set(int(x) for x in top_idx.tolist())

    # 4. Head-to-head selection overlap (mean pairwise Jaccard over head Top-K sets)
    if h > 1:
        head_sets = [set(int(x) for x in torch.topk(probs[hi], k=k_eff).indices.tolist()) for hi in range(h)]
        j_sum, pairs = 0.0, 0
        for i in range(h):
            for j in range(i + 1, h):
                inter = len(head_sets[i] & head_sets[j])
                union = len(head_sets[i] | head_sets[j])
                j_sum += inter / max(1, union)
                pairs += 1
        h2h_overlap = j_sum / max(1, pairs)
    else:
        h2h_overlap = 1.0

    # 5. Layer-to-layer overlap (when prev_layer_topk_set provided)
    l2l_overlap = (
        len(cur_topk_set & prev_layer_topk_set) / max(1, len(cur_topk_set | prev_layer_topk_set))
        if prev_layer_topk_set is not None
        else None
    )

    # 6. Query-key distance distribution (attention-weighted quantiles)
    dists = torch.arange(s - 1, -1, -1, dtype=torch.float64, device=logits_f64.device)  # distance from query end
    cdf = torch.cumsum(p_mean.flip(0), dim=0)  # distance 0 -> s-1
    q_dist = {}
    for q_lbl, q_val in [("q25", 0.25), ("q50", 0.50), ("q75", 0.75), ("q90", 0.90)]:
        idx_q = int(torch.searchsorted(cdf, torch.tensor(q_val, dtype=torch.float64, device=logits_f64.device)).clamp(0, s - 1).item())
        q_dist[q_lbl] = idx_q
    mean_dist = float((p_mean * dists).sum().item())

    # 7-9. Sink mass, recent mass, long-range middle mass
    s_end = min(s, max(0, int(sink_tokens)))
    r_start = max(s_end, s - max(0, int(recent_tokens)))
    sink_mass = float(p_mean[:s_end].sum().item())
    recent_mass = float(p_mean[r_start:].sum().item())
    long_range_mass = float(p_mean[s_end:r_start].sum().item()) if r_start > s_end else 0.0

    # 10. Key & value effective rank
    k_erank = _effective_rank_from_matrix(k_f64[0])
    v_erank = _effective_rank_from_matrix(v_f64[0])

    # 11. Within-block key variation (ratio of intra-block variance to total variance)
    n_full_blk = s // block_size
    if n_full_blk > 0:
        kb = k_f64[0, : n_full_blk * block_size].view(n_full_blk, block_size, d)
        intra_var = float((kb - kb.mean(dim=1, keepdim=True)).pow(2).mean().item())
        tot_var = float((k_f64[0] - k_f64[0].mean(dim=0, keepdim=True)).pow(2).mean().item())
        within_blk_var_ratio = intra_var / max(tot_var, 1e-18)
    else:
        within_blk_var_ratio = 0.0

    # 12. Value directional cancellation: 1 - ||sum p_i v_i|| / (sum p_i ||v_i||)
    o_full = torch.einsum("hs,hsd->hd", probs, v_exp)  # [H, D]
    o_norms = o_full.norm(dim=-1)                       # [H]
    v_norms = v_exp.norm(dim=-1)                        # [H, S]
    weighted_v_norm = (probs * v_norms).sum(dim=-1).clamp_min(1e-18)
    val_cancel = float((1.0 - (o_norms / weighted_v_norm)).mean().item())

    # 13. Representational redundancy (mean off-diagonal cosine similarity among Top-K value vectors)
    v_top = v_exp[0, top_idx, :]  # [K, D]
    v_top_n = v_top / v_top.norm(dim=-1, keepdim=True).clamp_min(1e-18)
    if k_eff > 1:
        cos_m = v_top_n @ v_top_n.T
        redundancy = float(((cos_m.sum() - k_eff) / (k_eff * (k_eff - 1))).item())
    else:
        redundancy = 1.0

    # 14. Temporal selection stability (Jaccard vs previous decode step)
    temp_stab = (
        len(cur_topk_set & prev_step_topk_set) / max(1, len(cur_topk_set | prev_step_topk_set))
        if prev_step_topk_set is not None
        else None
    )

    # 15-16. Attention output sensitivity & post-W_O sensitivity at Top-K
    w_s = torch.softmax(logits_f64[:, top_idx], dim=-1)
    o_topk = torch.einsum("hk,hkd->hd", w_s, v_exp[:, top_idx, :])
    diff = o_topk - o_full
    attn_out_sens = float(diff.pow(2).sum().sqrt().item() / max(float(o_full.pow(2).sum().sqrt().item()), 1e-18))
    if w_o_f64 is not None:
        o_full_p = w_o_f64 @ o_full.reshape(-1)
        diff_p = w_o_f64 @ diff.reshape(-1)
        post_wo_sens = float(diff_p.norm().item() / max(float(o_full_p.norm().item()), 1e-18))
    else:
        post_wo_sens = None

    return {
        "seq_len": s,
        "query_abs_pos": q_pos,
        "num_q_heads": h,
        "num_kv_heads": h_kv,
        "attention_entropy": round(mean_ent, 6),
        "effective_support_size": round(eff_supp, 4),
        "topk_attention_concentration": round(topk_conc, 6),
        "head_to_head_selection_overlap": round(h2h_overlap, 6),
        "layer_to_layer_selection_overlap": None if l2l_overlap is None else round(l2l_overlap, 6),
        "query_key_distance_mean": round(mean_dist, 2),
        "query_key_distance_quantiles": q_dist,
        "sink_attention_mass": round(sink_mass, 6),
        "recent_token_mass": round(recent_mass, 6),
        "long_range_evidence_mass": round(long_range_mass, 6),
        "key_effective_rank": round(k_erank, 4),
        "value_effective_rank": round(v_erank, 4),
        "within_block_variation_ratio": round(within_blk_var_ratio, 6),
        "value_directional_cancellation": round(val_cancel, 6),
        "representational_redundancy": round(redundancy, 6),
        "temporal_selection_stability": None if temp_stab is None else round(temp_stab, 6),
        "attention_output_sensitivity_topk": round(attn_out_sens, 6),
        "post_wo_projection_sensitivity_topk": None if post_wo_sens is None else round(post_wo_sens, 6),
        "_topk_indices": sorted(cur_topk_set),
    }


def select_training_subset_by_strategy(
    records: Sequence[Mapping[str, Any]],
    *,
    budget_docs: int,
    strategy: str,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare all 6 Track A data-selection strategies (A..F) under matched document budget!

    Strategies:
      A_random                   : Uniform random draw without replacement.
      B_language_balanced        : Equal round-robin across `language`.
      C_domain_balanced          : Equal round-robin across `(language, domain)`.
      D_attention_pattern_cluster: Greedy k-center / farthest-point clustering in normalized attention-profile space.
      E_coverage_maximizing      : Maximizes unique `(family, attention_entropy_bin, cancellation_bin)` coverage.
      F_error_driven_hard_mining : Prioritizes highest observed Indexer approximation error (with diversity floor).
    """
    n = len(records)
    k = min(n, max(0, int(budget_docs)))
    if k == 0:
        return []
    rng = random.Random(int(seed))
    items = [dict(r) for r in records]

    if strategy == "A_random":
        rng.shuffle(items)
        return items[:k]

    if strategy in ("B_language_balanced", "C_domain_balanced"):
        buckets: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            key = str(it.get("language", "en")) if strategy == "B_language_balanced" else f"{it.get('language','en')}:{it.get('domain','gen')}"
            buckets.setdefault(key, []).append(it)
        for lst in buckets.values():
            rng.shuffle(lst)
        out: list[dict[str, Any]] = []
        keys = sorted(buckets.keys())
        pos = {bk: 0 for bk in keys}
        while len(out) < k:
            added = False
            for bk in keys:
                if len(out) >= k:
                    break
                if pos[bk] < len(buckets[bk]):
                    out.append(buckets[bk][pos[bk]])
                    pos[bk] += 1
                    added = True
            if not added:
                break
        return out

    # Extract normalized numeric attention-profile feature vectors for D, E, F
    feat_keys = (
        "attention_entropy",
        "long_range_evidence_mass",
        "value_directional_cancellation",
        "within_block_variation_ratio",
        "head_to_head_selection_overlap",
    )
    raw_vecs = torch.tensor([[float(it.get(fk, 0.0)) for fk in feat_keys] for it in items], dtype=torch.float64)
    mu = raw_vecs.mean(dim=0, keepdim=True)
    sd = raw_vecs.std(dim=0, keepdim=True).clamp_min(1e-6)
    z_vecs = (raw_vecs - mu) / sd

    if strategy == "D_attention_pattern_cluster":
        # Deterministic farthest-point k-center selection in attention-pattern space
        picked = [rng.randrange(n)]
        min_d = (z_vecs - z_vecs[picked[0]]).pow(2).sum(dim=-1)
        for _ in range(1, k):
            nxt = int(torch.argmax(min_d).item())
            picked.append(nxt)
            d_new = (z_vecs - z_vecs[nxt]).pow(2).sum(dim=-1)
            min_d = torch.minimum(min_d, d_new)
        return [items[i] for i in picked]

    if strategy == "E_coverage_maximizing":
        # Maximize distinct (group_id, entropy_tertile, cancellation_tertile) cells first
        seen_cells: set[tuple[str, int, int]] = set()
        seen_groups: set[str] = set()
        picked_idx: list[int] = []
        order = list(range(n))
        rng.shuffle(order)
        for i in order:
            if len(picked_idx) >= k:
                break
            gid = str(items[i].get("group_id", items[i].get("doc_id", i)))
            eb = 0 if z_vecs[i, 0] < -0.4 else (1 if z_vecs[i, 0] < 0.4 else 2)
            cb = 0 if z_vecs[i, 2] < -0.4 else (1 if z_vecs[i, 2] < 0.4 else 2)
            cell = (gid, eb, cb)
            if gid not in seen_groups and cell not in seen_cells:
                picked_idx.append(i)
                seen_groups.add(gid)
                seen_cells.add(cell)
        for i in order:
            if len(picked_idx) >= k:
                break
            if i not in picked_idx:
                picked_idx.append(i)
        return [items[i] for i in picked_idx]

    if strategy == "F_error_driven_hard_mining":
        # Sort by observed Indexer error descending (with soft group cap = 2 to avoid monoculture)
        ranked = sorted(range(n), key=lambda i: float(items[i].get("observed_indexer_error", 0.0)), reverse=True)
        picked_idx = []
        g_cnt: dict[str, int] = {}
        for i in ranked:
            if len(picked_idx) >= k:
                break
            gid = str(items[i].get("group_id", items[i].get("doc_id", i)))
            if g_cnt.get(gid, 0) < 2:
                picked_idx.append(i)
                g_cnt[gid] = g_cnt.get(gid, 0) + 1
        for i in ranked:
            if len(picked_idx) >= k:
                break
            if i not in picked_idx:
                picked_idx.append(i)
        return [items[i] for i in picked_idx]

    raise ValueError(f"Unknown selection strategy: {strategy!r}")
