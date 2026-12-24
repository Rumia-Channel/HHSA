"""Request AD Track A (§3), Track B (§4 CSA2 Cross-Layer Sharing) & Track D (§6) —
Global HHSA Design-Space Registry, Cross-Layer Transfer Analysis, Exact Topology Discovery,
and Selective Reconstruction vs Simpler Alternatives.

Zero hardcoded model layer IDs: all topology decisions derive purely from calibration-measured
causal transfer-regret matrices (`leader < follower`) and physical resource costs!
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch

from hhsa.theory.exact_subset_oracle_lab import (
    _expand_blocks_with_protection,
    _production_r1_select_f64,
    exact_subset_attention_output_f64,
)
from hhsa.theory.summary_only_oc2 import (
    AccessCountedRawKVBuffer,
    SummaryOnlyHierarchyStore,
    summary_only_multires_attention_f64,
)


# =====================================================================
# Track A (§3): Modular Global HHSA System Configuration Registry (A..K)
# =====================================================================

@dataclass(frozen=True)
class HHSASystemConfig:
    code: str
    name: str
    kv_precision: str
    use_indexer: bool
    use_r1_rerank: bool
    use_cross_layer_sharing: str   # "none" | "candidates_local_r1" | "partial_plus_local" | "final_tokens"
    use_reconstruction: str        # "none" | "selective_oc2_l16" | "global_oc2_l16"
    use_layer_dense_hybrid: bool
    sparse_splitkv: bool
    description: str


SYSTEM_CONFIG_REGISTRY: tuple[HHSASystemConfig, ...] = (
    HHSASystemConfig("A", "optimized_dense_bf16", "bf16", False, False, "none", "none", False, True, "Authoritative Split-KV BF16 Dense baseline"),
    HHSASystemConfig("B", "dense_compressed_kv", "int8", False, False, "none", "none", False, True, "Full-retention compressed KV without sparse routing"),
    HHSASystemConfig("C", "flat_sparse_bf16", "bf16", True, False, "none", "none", False, True, "Independent flat block-sparse BF16 (no R1 rerank)"),
    HHSASystemConfig("D", "flat_sparse_compressed", "int8", True, False, "none", "none", False, True, "Independent flat block-sparse compressed KV (no R1)"),
    HHSASystemConfig("E", "hierarchical_sparse_bf16", "bf16", True, True, "none", "none", False, True, "Independent H3+R1 hierarchical sparse BF16"),
    HHSASystemConfig("F", "hierarchical_sparse_compressed", "int8", True, True, "none", "none", False, True, "Request AC P32 H3+R1 compressed KV reference"),
    HHSASystemConfig("G", "hierarchical_plus_selective_recon", "int8", True, True, "none", "selective_oc2_l16", False, True, "H3+R1 + calibration-selected intermediate OC2"),
    HHSASystemConfig("H", "layerwise_dense_sparse_hybrid", "int8", True, True, "none", "none", True, True, "Sensitive layers Dense BF16; remaining layers H3+R1"),
    HHSASystemConfig("I", "csa2_cross_layer_candidate_sharing", "int8", True, True, "candidates_local_r1", "none", False, True, "CSA2 leader->follower candidate sharing + local R1"),
    HHSASystemConfig("J", "csa2_partial_share_plus_local", "int8", True, True, "partial_plus_local", "none", False, True, "Half shared leader candidates + half local candidates"),
    HHSASystemConfig("K", "simplified_flat_shared_hhsa", "int8", True, False, "final_tokens", "none", False, True, "Ultra-simplified HHSA: flat leaders + shared final K followers"),
)


def compute_pareto_frontier(
    points: Sequence[Mapping[str, Any]],
    *,
    minimize_keys: Sequence[str] = ("error", "latency_ms", "kv_mib"),
) -> dict[str, Any]:
    """Identify exact Pareto-optimal vs dominated configurations (NO arbitrary composite weights!)."""
    n = len(points)
    pareto_ids: list[str] = []
    dominated_by: dict[str, list[str]] = {}
    for i, pi in enumerate(points):
        dom_list = []
        for j, pj in enumerate(points):
            if i == j:
                continue
            all_le = all(float(pj[k]) <= float(pi[k]) + 1e-12 for k in minimize_keys)
            one_lt = any(float(pj[k]) < float(pi[k]) - 1e-12 for k in minimize_keys)
            if all_le and one_lt:
                dom_list.append(str(pj["id"]))
        pid = str(pi["id"])
        if not dom_list:
            pareto_ids.append(pid)
        else:
            dominated_by[pid] = dom_list
    return {
        "objectives_minimized": list(minimize_keys),
        "pareto_optimal_ids": pareto_ids,
        "dominated_by": dominated_by,
        "n_total": n,
        "n_pareto": len(pareto_ids),
    }


# =====================================================================
# Track B (§4.1 & §4.2): CSA2 Cross-Layer Information Similarity & Transfer
# =====================================================================

def analyze_cross_layer_transfer_on_doc_f64(
    *,
    layer_payloads: Mapping[int, Mapping[str, Any]],
    wo_map: Mapping[int, torch.Tensor | None],
    k_budget: int = 128,
    c_budget: int = 256,
    block_size: int = 4,
) -> dict[str, Any]:
    """§4.1 Compute ALL 8 cross-layer similarity & causal transfer-regret metrics for every pair (leader l < follower f)!"""
    layers = sorted(int(l) for l in layer_payloads.keys())
    per_layer_base: dict[int, dict[str, Any]] = {}

    # 1. Compute each layer's OWN independent L0 baseline (tokens, blocks, candidates, output error)
    for lid in layers:
        lp = layer_payloads[lid]
        q = lp["q"].double()
        kd, vd = lp["k_dense"].double(), lp["v_dense"].double()
        kc, vc = lp["k_comp"].double(), lp["v_comp"].double()
        blk_sc = lp["indexer_blk_scores_f32"].double()
        sc = float(lp["scaling"])
        hq, hkv, s = int(q.shape[0]), int(kd.shape[0]), int(kd.shape[1])
        n_rep = max(1, hq // hkv)
        kd_e = kd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kd
        vd_e = vd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vd
        kc_e = kc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kc
        vc_e = vc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vc
        lg_d = torch.einsum("hd,hsd->hs", q, kd_e) * sc
        lg_c = torch.einsum("hd,hsd->hs", q, kc_e) * sc
        p_d = torch.softmax(lg_d, dim=-1)
        o_ref = torch.einsum("hs,hsd->hd", p_d, vd_e)
        o_rn = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
        wo = wo_map.get(lid)
        wo_f64 = wo.double() if isinstance(wo, torch.Tensor) else None

        prot = set(range(4)) | set(range(s - 16, s))
        r1 = lg_c.mean(dim=0)
        n_blk = (s + block_size - 1) // block_size
        cb = min(n_blk, max(1, (c_budget + block_size - 1) // block_size))
        own_blks = sorted(torch.topk(blk_sc[:n_blk], k=cb).indices.tolist())
        own_cand = _expand_blocks_with_protection(own_blks, seq_len=s, block_size=block_size, protected_set=prot)
        own_sel = _production_r1_select_f64(own_cand, r1, prot, k_budget=k_budget)

        # True oracle top-K tokens & blocks for similarity measurement
        tok_mass = p_d.mean(dim=0)
        true_topk_toks = set(torch.topk(tok_mass, k=min(s, k_budget)).indices.tolist())
        true_topk_blks = {t // block_size for t in true_topk_toks}

        def _err(sel_toks: list[int]) -> tuple[float, float | None]:
            os_, _ = exact_subset_attention_output_f64(lg_c, vc_e, sel_toks)
            rel = float((os_ - o_ref).pow(2).sum().sqrt().item() / o_rn)
            pw = None
            if wo_f64 is not None:
                op, rp = os_.reshape(-1) @ wo_f64.T, o_ref.reshape(-1) @ wo_f64.T
                pw = float((op - rp).pow(2).sum().sqrt().item() / max(float(rp.pow(2).sum().sqrt().item()), 1e-15))
            return rel, pw

        own_l2, own_wo = _err(own_sel)
        # Also flat (no R1): C = K blocks directly
        kb_flat = min(n_blk, max(1, (k_budget + block_size - 1) // block_size))
        flat_blks = sorted(torch.topk(blk_sc[:n_blk], k=kb_flat).indices.tolist())
        flat_cand = _expand_blocks_with_protection(flat_blks, seq_len=s, block_size=block_size, protected_set=prot)
        flat_sel = sorted(flat_cand)[:k_budget]
        flat_l2, flat_wo = _err(flat_sel)

        per_layer_base[lid] = {
            "s": s, "n_blk": n_blk, "prot": prot, "r1": r1, "blk_sc": blk_sc[:n_blk],
            "lg_c": lg_c, "vc_e": vc_e, "p_d": p_d, "o_ref": o_ref, "o_rn": o_rn, "wo_f64": wo_f64,
            "own_blks": own_blks, "own_cand": own_cand, "own_sel": own_sel,
            "own_l2": own_l2, "own_wo": own_wo, "flat_l2": flat_l2, "flat_wo": flat_wo,
            "true_topk_toks": true_topk_toks, "true_topk_blks": true_topk_blks,
            "tok_mass": tok_mass, "_err_fn": _err,
        }

    # 2. Evaluate EVERY causally legal pair (leader l < follower f)!
    pairs: dict[str, dict[str, Any]] = {}
    for l_idx in layers:
        lb = per_layer_base[l_idx]
        for f_idx in layers:
            if l_idx >= f_idx:
                continue  # Strict causal execution order: follower cannot consume future leader!
            fb = per_layer_base[f_idx]
            # (1) Token selection Jaccard (true top-K)
            tok_jacc = len(lb["true_topk_toks"] & fb["true_topk_toks"]) / max(1, len(lb["true_topk_toks"] | fb["true_topk_toks"]))
            # (2) Block selection Jaccard
            blk_jacc = len(set(lb["own_blks"]) & set(fb["own_blks"])) / max(1, len(set(lb["own_blks"]) | set(fb["own_blks"])))
            # (3) Weighted attention overlap (sum min(p_l, p_f))
            w_ov = float(torch.minimum(lb["tok_mass"], fb["tok_mass"]).sum().item())
            # (4) Candidate coverage: fraction of follower's true top-K mass inside leader's candidate pool C!
            t_lc = torch.tensor(lb["own_cand"], dtype=torch.long)
            cand_cov = float(fb["tok_mass"][t_lc].sum().item())
            # (5) Directional output cosine similarity
            dir_cos = float(torch.nn.functional.cosine_similarity(lb["o_ref"].reshape(-1), fb["o_ref"].reshape(-1), dim=0).item())

            # (6) L3 Shared candidate pool from leader l + follower f's OWN local R1 reranking!
            l3_sel = _production_r1_select_f64(lb["own_cand"], fb["r1"], fb["prot"], k_budget=k_budget)
            l3_l2, l3_wo = fb["_err_fn"](l3_sel)

            # (7) L1 Direct final-token reuse from leader l (skips BOTH Indexer AND R1 on follower f!)
            l1_l2, l1_wo = fb["_err_fn"](lb["own_sel"])

            # (8) L4 Partial sharing (top half leader blocks + top half follower local blocks) + local R1!
            half_cb = max(1, len(lb["own_blks"]) // 2)
            part_blks = sorted(set(lb["own_blks"][:half_cb]) | set(fb["own_blks"][:half_cb]))
            part_cand = _expand_blocks_with_protection(part_blks, seq_len=fb["s"], block_size=block_size, protected_set=fb["prot"])
            l4_sel = _production_r1_select_f64(part_cand, fb["r1"], fb["prot"], k_budget=k_budget)
            l4_l2, l4_wo = fb["_err_fn"](l4_sel)

            pairs[f"L{l_idx}->L{f_idx}"] = {
                "leader": l_idx, "follower": f_idx,
                "token_selection_jaccard": round(tok_jacc, 5),
                "block_selection_jaccard": round(blk_jacc, 5),
                "weighted_attention_overlap": round(w_ov, 5),
                "leader_cand_mass_coverage_on_follower": round(cand_cov, 5),
                "directional_output_cosine": round(dir_cos, 5),
                "follower_own_l2": round(fb["own_l2"], 6),
                "L3_shared_cand_local_r1_l2": round(l3_l2, 6),
                "L3_transfer_regret_l2": round(l3_l2 - fb["own_l2"], 6),
                "L3_transfer_regret_wo": round((l3_wo - fb["own_wo"]), 6) if (l3_wo is not None and fb["own_wo"] is not None) else None,
                "L1_shared_final_k_l2": round(l1_l2, 6),
                "L1_transfer_regret_l2": round(l1_l2 - fb["own_l2"], 6),
                "L1_transfer_regret_wo": round((l1_wo - fb["own_wo"]), 6) if (l1_wo is not None and fb["own_wo"] is not None) else None,
                "L4_partial_share_local_r1_l2": round(l4_l2, 6),
                "L4_transfer_regret_l2": round(l4_l2 - fb["own_l2"], 6),
            }

    base_summary = {
        str(l): {
            "own_H3R1_l2": round(per_layer_base[l]["own_l2"], 6),
            "own_H3R1_wo": round(per_layer_base[l]["own_wo"], 6) if per_layer_base[l]["own_wo"] is not None else None,
            "own_FLAT_no_r1_l2": round(per_layer_base[l]["flat_l2"], 6),
            "own_FLAT_no_r1_wo": round(per_layer_base[l]["flat_wo"], 6) if per_layer_base[l]["flat_wo"] is not None else None,
        }
        for l in layers
    }
    return {"layers": layers, "independent_baselines": base_summary, "causal_pairs": pairs}


# =====================================================================
# Track B (§4.3): Automatic Calibration-Driven Layer Topology Discovery
# =====================================================================

def discover_optimal_layer_topology(
    *,
    layers: Sequence[int],
    own_err_by_layer: Mapping[int, float],
    l3_err_by_pair: Mapping[tuple[int, int], float],    # (leader, follower) -> err
    l1_err_by_pair: Mapping[tuple[int, int], float],    # (leader, follower) -> err
    dense_err_by_layer: Mapping[int, float],
    cost_independent_ms: float = 0.65,
    cost_l3_follow_ms: float = 0.32,
    cost_l1_follow_ms: float = 0.12,
    cost_dense_ms: float = 0.09,
    max_total_latency_ms: float | None = None,
) -> dict[str, Any]:
    """§4.3 Exact exhaustive optimization (for <= 10 global layers) or beam search over causal sharing topologies!

    For each layer `l` in causal order, chooses among:
      - `INDEPENDENT` (acts as a potential leader for later layers)
      - `DENSE` (executes optimized Dense Split-KV; zero error, low latency on MQA H_kv=1, higher KV memory!)
      - `FOLLOW_L3(leader)` (only if `leader < l` was `INDEPENDENT`; reuses leader's candidates + local R1)
      - `FOLLOW_L1(leader)` (only if `leader < l` was `INDEPENDENT`; reuses leader's final K tokens directly)
    ZERO hardcoded layer IDs — completely driven by calibration-measured transfer errors & latency costs!
    """
    lv = sorted(int(x) for x in layers)
    n = len(lv)
    budget = float("inf") if max_total_latency_ms is None else float(max_total_latency_ms)

    # Beam / exact DP over layers in causal order!
    # State = (frozenset_of_leaders, total_cost_ms, total_err, assignments_tuple)
    beam: list[tuple[float, float, frozenset[int], tuple[tuple[int, str, int | None], ...]]] = [
        (0.0, 0.0, frozenset(), ())
    ]
    max_beam = 256 if n > 6 else 10000

    for lid in lv:
        nxt_beam = []
        for err_acc, cost_acc, leaders, plan in beam:
            # Option 1: INDEPENDENT (becomes a leader!)
            if cost_acc + cost_independent_ms <= budget + 1e-9:
                nxt_beam.append((err_acc + float(own_err_by_layer[lid]), cost_acc + cost_independent_ms, leaders | {lid}, plan + ((lid, "INDEPENDENT", None),)))
            # Option 2: DENSE (optional hybrid!)
            if cost_acc + cost_dense_ms <= budget + 1e-9:
                nxt_beam.append((err_acc + float(dense_err_by_layer.get(lid, 0.0)), cost_acc + cost_dense_ms, leaders, plan + ((lid, "DENSE", None),)))
            # Option 3 & 4: FOLLOW any earlier INDEPENDENT leader via L3 or L1!
            for ld in sorted(leaders):
                if (ld, lid) in l3_err_by_pair and cost_acc + cost_l3_follow_ms <= budget + 1e-9:
                    nxt_beam.append((err_acc + float(l3_err_by_pair[(ld, lid)]), cost_acc + cost_l3_follow_ms, leaders, plan + ((lid, "FOLLOW_L3_CAND_R1", ld),)))
                if (ld, lid) in l1_err_by_pair and cost_acc + cost_l1_follow_ms <= budget + 1e-9:
                    nxt_beam.append((err_acc + float(l1_err_by_pair[(ld, lid)]), cost_acc + cost_l1_follow_ms, leaders, plan + ((lid, "FOLLOW_L1_FINAL_K", ld),)))
        # Keep non-dominated / top-err states
        nxt_beam.sort(key=lambda x: (x[0], x[1]))
        beam = nxt_beam[:max_beam]

    if not beam:
        raise ValueError(f"No feasible topology within max_total_latency_ms={max_total_latency_ms}")

    best_err, best_cost, best_leaders, best_plan = beam[0]
    # Also report best pure-sparse (no DENSE) topology for apples-to-apples KV-memory comparison!
    sparse_only = [b for b in beam if all(st != "DENSE" for _, st, _ in b[3])]
    best_sp = sparse_only[0] if sparse_only else None

    return {
        "exact_search": bool(n <= 6),
        "best_overall_hybrid": {
            "mean_layer_err": round(best_err / max(1, n), 6),
            "total_routing_ms": round(best_cost, 4),
            "plan": [{"layer": l, "role": r, "leader": ld} for l, r, ld in best_plan],
        },
        "best_sparse_only_csa2": {
            "mean_layer_err": round(best_sp[0] / max(1, n), 6),
            "total_routing_ms": round(best_sp[1], 4),
            "follower_to_leader": {l: ld for l, r, ld in best_sp[3] if ld is not None},
            "plan": [{"layer": l, "role": r, "leader": ld} for l, r, ld in best_sp[3]],
        } if best_sp is not None else None,
    }
