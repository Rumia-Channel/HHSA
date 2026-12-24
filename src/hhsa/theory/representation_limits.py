"""Section 8 (Indexer Representation & Information Limits) + Section 3 (Training-Time Causality Audit).

Implements:
1. Exact indistinguishable block collision pairs (B_1, B_2) with BIT-IDENTICAL r=4 mean-pooled
   key summaries (`max_abs_summary_diff == 0.0`) yet radically different downstream attention
   mass and output utility — proving failures where NO teacher or data increase can succeed
   under mean-only block summaries.
2. Matched-Physical-Byte-Budget comparison of all 6 required block representations (at exact
   matched bytes/block = 64 B INT8, plus derived storage & FLOPs/query formulas):
     - mean (d=64)
     - mean_plus_dispersion (mean d=32 + std d=32)
     - directional_extrema (min d=32 + max d=32, Quest-style bounding box)
     - multi_rep_keys (2 representative keys, d=32 each)
     - query_conditioned_sketch (rank-2 SVD basis, d=32 each)
     - value_aware_summary (key mean d=32 + value-weighted key/norm summary d=32)
3. Section 3 Future-Token Perturbation Invariance Audit on training features, valid scores,
   losses, and parameter gradients across non-aligned query positions (q_pos % r in {0,1,2,3})
   and partial final blocks, comparing legacy `<=` mask vs strict historical `<` mask.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from hhsa.core.indexer_curriculum import (
    UniversalBlockIndexer,
    hard_negative_ranking_loss,
    reduce_keys_with_partial_block,
    safe_causal_kl_loss,
)
from hhsa.theory.exact_subset_oracle_lab import (
    compute_individual_loo_scores_f64,
    exact_subset_attention_output_f64,
)


# ---------------------------------------------------------------------------
# 1. Section 3: Training-Time Future-Token Perturbation Invariance Audit
# ---------------------------------------------------------------------------
def audit_training_time_causality_perturbation(
    *,
    seq_len: int = 19,  # non-multiple of r=4 -> exercises partial final block [16,17,18]!
    block_size: int = 4,
    hidden_dim: int = 16,
    d_idx: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Perturb strictly future tokens (t > q_pos) inside query q_pos's own block & measure exact drift.

    Tests EVERY residue class `q_pos % r in {0, 1, 2, 3}` plus the partial final block!
    """
    torch.manual_seed(int(seed))
    h_base = torch.randn((seq_len, hidden_dim), dtype=torch.float64)
    # Test non-aligned query positions across full & partial blocks
    test_queries = [4, 5, 6, 7, 16, 17]  # residues 0,1,2,3 in full block 1, and 0,1 in partial block 4!
    n_blk = (seq_len + block_size - 1) // block_size

    def _run_mode(strict_less_than: bool) -> dict[str, Any]:
        max_feat_leak = 0.0
        max_score_leak = 0.0
        max_loss_leak = 0.0
        max_grad_leak = 0.0
        by_query: dict[str, dict[str, float]] = {}

        for q_pos in test_queries:
            q_blk = q_pos // block_size
            blk_end = min(seq_len, (q_blk + 1) * block_size)
            future_in_self = list(range(q_pos + 1, blk_end))

            h_pert = h_base.clone()
            # Perturb ALL strictly future tokens t > q_pos (both inside b_self AND in future blocks b > q_blk)
            if q_pos + 1 < seq_len:
                h_pert[q_pos + 1 :] = h_pert[q_pos + 1 :] + 5.0

            def _eval_once(h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
                torch.manual_seed(int(seed) + 100)
                idx = UniversalBlockIndexer((0,), hidden_dim, d_idx=d_idx, block_size=block_size, use_qk_norm=True).double()
                q_p = idx.project_q(0, h_in[q_pos : q_pos + 1, :])
                k_tok = idx.project_k(0, h_in)
                k_blk = reduce_keys_with_partial_block(k_tok, block_size)
                sc = torch.matmul(q_p, k_blk.transpose(0, 1)) / math.sqrt(d_idx)  # [1, n_blk]
                blk_ids = torch.arange(n_blk)
                valid = (blk_ids < q_blk).unsqueeze(0) if strict_less_than else (blk_ids <= q_blk).unsqueeze(0)
                # Fixed synthetic teacher target over valid blocks (independent of perturbation!)
                tgt = torch.where(valid, torch.ones_like(sc), torch.zeros_like(sc))
                tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                loss = safe_causal_kl_loss(sc, tgt, valid) + 0.15 * hard_negative_ranking_loss(sc, tgt, valid)
                loss.backward()
                grads = torch.cat([p.grad.detach().reshape(-1) for p in idx.parameters() if p.grad is not None])
                valid_feats = k_blk[valid[0]]
                valid_scores = sc[0, valid[0]]
                return valid_feats.detach(), valid_scores.detach(), float(loss.detach().item()), grads

            f0, s0, l0, g0 = _eval_once(h_base)
            f1, s1, l1, g1 = _eval_once(h_pert)
            df = float((f0 - f1).abs().max().item()) if f0.numel() > 0 else 0.0
            ds = float((s0 - s1).abs().max().item()) if s0.numel() > 0 else 0.0
            dl = abs(l0 - l1)
            dg = float((g0 - g1).abs().max().item())
            max_feat_leak = max(max_feat_leak, df)
            max_score_leak = max(max_score_leak, ds)
            max_loss_leak = max(max_loss_leak, dl)
            max_grad_leak = max(max_grad_leak, dg)
            by_query[f"q{q_pos}_mod{q_pos % block_size}"] = {
                "future_tokens_in_self_block": len(future_in_self),
                "feat_diff": round(df, 10),
                "score_diff": round(ds, 10),
                "loss_diff": round(dl, 10),
                "grad_diff": round(dg, 10),
            }

        return {
            "strict_causal_invariance_passed": bool(max_feat_leak < 1e-12 and max_score_leak < 1e-12 and max_loss_leak < 1e-12 and max_grad_leak < 1e-12),
            "max_feature_leak": round(max_feat_leak, 10),
            "max_score_leak": round(max_score_leak, 10),
            "max_loss_leak": round(max_loss_leak, 10),
            "max_grad_leak": round(max_grad_leak, 10),
            "by_query": by_query,
        }

    return {
        "schema": "hhsa_section3_training_causality_audit_v1",
        "seq_len": seq_len,
        "block_size": block_size,
        "legacy_le_mask_k_blk_le_q_blk": _run_mode(strict_less_than=False),
        "fixed_strict_lt_mask_k_blk_lt_q_blk": _run_mode(strict_less_than=True),
    }


# ---------------------------------------------------------------------------
# 2. Section 8: Exact Mean-Pool Indistinguishable Block Pairs
# ---------------------------------------------------------------------------
def construct_mean_pool_collision_pairs() -> dict[str, Any]:
    """Construct 4 exact block pairs (B1, B2) with IDENTICAL r=4 mean key summary yet radically different utility."""
    d = 8
    q = torch.zeros((d,), dtype=torch.float64); q[0] = 3.0  # query aligns with dim 0

    pairs: dict[str, Any] = {}

    # Pair 1: Opposite-sign key cancellation (B1 has +3,-3,+3,-3 -> huge positive peaks; B2 has 0,0,0,0 -> flat zero!)
    k1 = torch.zeros((4, d), dtype=torch.float64); k1[0, 0] = 3.0; k1[1, 0] = -3.0; k1[2, 0] = 3.0; k1[3, 0] = -3.0
    k2 = torch.zeros((4, d), dtype=torch.float64)
    v1 = torch.ones((4, d), dtype=torch.float64) * 2.0
    v2 = torch.ones((4, d), dtype=torch.float64) * -2.0
    pairs["opposite_sign_key_cancellation"] = (k1, v1, k2, v2)

    # Pair 2: Rare needle spike cancelled by 3 slight negatives (+3, -1, -1, -1 -> mean=0!) vs uniform zero (0,0,0,0)
    k1 = torch.zeros((4, d), dtype=torch.float64); k1[0, 0] = 3.0; k1[1, 0] = -1.0; k1[2, 0] = -1.0; k1[3, 0] = -1.0
    k2 = torch.zeros((4, d), dtype=torch.float64)
    v1 = torch.zeros((4, d), dtype=torch.float64); v1[0, 0] = 5.0
    v2 = torch.zeros((4, d), dtype=torch.float64); v2[:, 0] = -1.0
    pairs["rare_needle_spike_cancellation"] = (k1, v1, k2, v2)

    # Pair 3: Orthogonal bimodal keys (+e0+e1, -e0-e1, +e0-e1, -e0+e1 -> mean=0) vs zero keys
    k1 = torch.zeros((4, d), dtype=torch.float64)
    k1[0, 0], k1[0, 1] = 2.5, 2.5
    k1[1, 0], k1[1, 1] = -2.5, -2.5
    k1[2, 0], k1[2, 1] = 2.5, -2.5
    k1[3, 0], k1[3, 1] = -2.5, 2.5
    k2 = torch.zeros((4, d), dtype=torch.float64)
    v1 = torch.ones((4, d), dtype=torch.float64) * 2.0
    v2 = torch.ones((4, d), dtype=torch.float64) * -2.0
    pairs["orthogonal_bimodal_keys"] = (k1, v1, k2, v2)

    # Pair 4: Value-norm asymmetry (IDENTICAL keys k1 == k2, but B1 has 20x larger value vectors than B2!)
    k1 = torch.zeros((4, d), dtype=torch.float64); k1[:, 0] = 0.8
    k2 = k1.clone()
    v1 = torch.ones((4, d), dtype=torch.float64) * 20.0
    v2 = torch.ones((4, d), dtype=torch.float64) * 0.1
    pairs["value_norm_asymmetry_identical_keys"] = (k1, v1, k2, v2)

    report: dict[str, Any] = {}
    scale = 1.0 / math.sqrt(d)
    for name, (ka, va, kb, vb) in pairs.items():
        mean_diff = float((ka.mean(dim=0) - kb.mean(dim=0)).abs().max().item())
        # Embed B1 and B2 alongside a strong neutral 4-token anchor block B_bg (v=0) so LOO drop of B1 vs B2 is cleanly isolated!
        k_bg = torch.zeros((4, d), dtype=torch.float64)
        k_bg[:, 0] = 1.8 if name == "value_norm_asymmetry_identical_keys" else 0.0
        v_bg = torch.zeros((4, d), dtype=torch.float64)
        k_all = torch.cat([ka, kb, k_bg], dim=0)  # [12, d]
        v_all = torch.cat([va, vb, v_bg], dim=0)  # [12, d]
        logits = (k_all @ q) * scale              # [12]
        probs = torch.softmax(logits, dim=-1)
        mass_b1 = float(probs[:4].sum().item())
        mass_b2 = float(probs[4:8].sum().item())
        o_full = torch.einsum("s,sd->d", probs, v_all)
        o_drop_b1, _ = exact_subset_attention_output_f64(logits.unsqueeze(0), v_all.unsqueeze(0), [4, 5, 6, 7, 8, 9, 10, 11])
        o_drop_b2, _ = exact_subset_attention_output_f64(logits.unsqueeze(0), v_all.unsqueeze(0), [0, 1, 2, 3, 8, 9, 10, 11])
        loo_b1 = float((o_drop_b1[0] - o_full).norm().item())
        loo_b2 = float((o_drop_b2[0] - o_full).norm().item())
        report[name] = {
            "mean_key_summary_max_abs_diff": round(mean_diff, 12),
            "exact_mean_collision": bool(mean_diff < 1e-12),
            "attn_mass_B1": round(mass_b1, 6),
            "attn_mass_B2": round(mass_b2, 6),
            "loo_output_err_drop_B1": round(loo_b1, 6),
            "loo_output_err_drop_B2": round(loo_b2, 6),
            "utility_ratio_B1_over_B2": round(loo_b1 / max(loo_b2, 1e-9), 2),
        }
    return {"schema": "hhsa_section8_mean_pool_collisions_v1", "pairs": report}


# ---------------------------------------------------------------------------
# 3. Section 8: Matched Physical Byte-Budget Comparison of 6 Block Representations
# ---------------------------------------------------------------------------
def compare_six_representations_matched_bytes(
    *,
    byte_budget_per_block: int = 64,  # exact INT8 payload bytes/block (excluding 4B scale overhead accounted explicitly!)
    n_queries: int = 120,
    seq_len: int = 64,
    block_size: int = 4,
    k_budget: int = 8,
    head_dim: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare all 6 required block representations at EXACT matched physical byte budget per block!

    All representations store INT8 vectors with FP16 per-block scales.
    At `byte_budget_per_block = 64` payload bytes:
      1. mean                     : 1 x INT8[64] (+ 2B scale = 66 B)
      2. mean_plus_dispersion     : mean INT8[32] + std INT8[32] (+ 4B scales = 68 B)
      3. directional_extrema      : min INT8[32] + max INT8[32] (Quest-style box, + 4B scales = 68 B)
      4. multi_rep_keys           : 2 representative keys INT8[32] (max-norm + farthest-from-first, + 4B scales = 68 B)
      5. query_conditioned_sketch : rank-2 right singular vectors INT8[32] x 2 (+ 4B singular vals = 68 B)
      6. value_aware_summary      : key mean INT8[32] + value-norm-weighted key mean INT8[32] (+ 4B scales = 68 B)
    """
    gen = torch.Generator().manual_seed(int(seed))
    n_blk = seq_len // block_size
    k_blks = max(1, k_budget // block_size)
    d_full = int(byte_budget_per_block)
    d_half = d_full // 2
    assert d_full == head_dim and d_half * 2 == d_full

    # Fixed orthogonal projection from d_full -> d_half for 2-vector representations (fair matched-byte compression!)
    rand_m = torch.randn((d_full, d_half), generator=gen, dtype=torch.float64)
    proj_half, _ = torch.linalg.qr(rand_m)  # [64, 32] orthonormal columns

    def _quant_dequant_int8(x: torch.Tensor) -> torch.Tensor:
        sc = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q_i = torch.round(x / sc).clamp(-127, 127)
        return q_i * sc

    # Build challenging mixed queries: 1/3 aligned smooth, 1/3 opposite-sign cancellation needles, 1/3 high-value-norm blocks!
    reps = ("mean", "mean_plus_dispersion", "directional_extrema", "multi_rep_keys", "query_conditioned_sketch", "value_aware_summary")
    err_sums = {r: 0.0 for r in reps}
    mass_sums = {r: 0.0 for r in reps}
    oracle_top_recall = {r: 0.0 for r in reps}
    scale = 1.0 / math.sqrt(d_full)

    for qi in range(n_queries):
        q = torch.randn((d_full,), generator=gen, dtype=torch.float64)
        q = q / q.norm() * 3.0
        k = torch.randn((seq_len, d_full), generator=gen, dtype=torch.float64) * 0.45
        v = torch.randn((seq_len, d_full), generator=gen, dtype=torch.float64) * 0.4

        mode = qi % 3
        if mode == 1:
            # Inject opposite-sign cancellation needle in block 3 (+3.5*q, -3.5*q, 0, 0 -> mean=0!)
            u = q / q.norm()
            k[12] = 4.0 * u
            k[13] = -4.0 * u
            k[14] = 0.0
            k[15] = 0.0
            v[12] = 3.0 * u
        elif mode == 2:
            # Inject value-norm outlier block 5 (moderate key alignment, 12x value norm!)
            u = q / q.norm()
            k[20:24] = 1.2 * u + torch.randn((4, d_full), generator=gen, dtype=torch.float64) * 0.1
            v[20:24] *= 12.0

        logits = (k @ q) * scale  # [S]
        probs = torch.softmax(logits, dim=-1)
        o_ref = torch.einsum("s,sd->d", probs, v)
        o_rn = max(float(o_ref.norm().item()), 1e-12)
        # Reference true block-LOO top-k blocks
        loo_true = compute_individual_loo_scores_f64(logits.unsqueeze(0), v.unsqueeze(0), block_size=block_size)
        true_top = set(torch.topk(loo_true, k=k_blks).indices.tolist())

        k_b = k.view(n_blk, block_size, d_full)
        v_b = v.view(n_blk, block_size, d_full)
        q_half = q @ proj_half  # [d_half]
        k_b_half = k_b @ proj_half  # [n_blk, r, d_half]

        # Score each of the 6 matched-byte representations
        scores_by_rep: dict[str, torch.Tensor] = {}

        # 1. mean (d=64)
        m64 = _quant_dequant_int8(k_b.mean(dim=1))
        scores_by_rep["mean"] = m64 @ q

        # 2. mean_plus_dispersion (mean d=32 + std d=32 -> upper confidence score q·mean + |q|·std)
        m32 = _quant_dequant_int8(k_b_half.mean(dim=1))
        s32 = _quant_dequant_int8(k_b_half.std(dim=1, unbiased=False))
        scores_by_rep["mean_plus_dispersion"] = (m32 @ q_half) + (s32 @ q_half.abs())

        # 3. directional_extrema (Quest-style channel min/max d=32 -> exact upper bound sum max(q_i*min_i, q_i*max_i))
        lo32 = _quant_dequant_int8(k_b_half.amin(dim=1))
        hi32 = _quant_dequant_int8(k_b_half.amax(dim=1))
        scores_by_rep["directional_extrema"] = torch.maximum(lo32 * q_half, hi32 * q_half).sum(dim=-1)

        # 4. multi_rep_keys (2 representative keys per block: max-norm key + farthest key from it, score = max dot)
        norms = k_b_half.norm(dim=-1)  # [n_blk, r]
        i1 = norms.argmax(dim=-1)
        rep1 = k_b_half[torch.arange(n_blk), i1]  # [n_blk, d_half]
        dists = (k_b_half - rep1.unsqueeze(1)).norm(dim=-1)
        i2 = dists.argmax(dim=-1)
        rep2 = k_b_half[torch.arange(n_blk), i2]
        rep1_q, rep2_q = _quant_dequant_int8(rep1), _quant_dequant_int8(rep2)
        scores_by_rep["multi_rep_keys"] = torch.maximum(rep1_q @ q_half, rep2_q @ q_half)

        # 5. query_conditioned_sketch (rank-2 SVD energy projection ||Sigma_2 V_2^T q||_2 per block)
        sk_sc = torch.zeros((n_blk,), dtype=torch.float64)
        for bi in range(n_blk):
            _u, sv, vt = torch.linalg.svd(k_b_half[bi], full_matrices=False)
            b2 = _quant_dequant_int8(vt[:2] * sv[:2].unsqueeze(-1))  # [2, d_half]
            sk_sc[bi] = (b2 @ q_half).norm()
        scores_by_rep["query_conditioned_sketch"] = sk_sc

        # 6. value_aware_summary (key mean d=32 + value-norm-weighted key mean d=32)
        v_norms = v_b.norm(dim=-1)  # [n_blk, r]
        v_w = v_norms / v_norms.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        k_vw = (k_b_half * v_w.unsqueeze(-1)).sum(dim=1) * v_norms.mean(dim=-1, keepdim=True).log1p()
        k_vw_q = _quant_dequant_int8(k_vw)
        scores_by_rep["value_aware_summary"] = 0.5 * (m32 @ q_half) + 0.5 * (k_vw_q @ q_half)

        for rname, sc_vec in scores_by_rep.items():
            sel_blks = sorted(torch.topk(sc_vec, k=k_blks).indices.tolist())
            sel_toks = [b * block_size + t for b in sel_blks for t in range(block_size)]
            o_s, m_s = exact_subset_attention_output_f64(logits.unsqueeze(0), v.unsqueeze(0), sel_toks)
            err_sums[rname] += float((o_s[0] - o_ref).norm().item() / o_rn)
            mass_sums[rname] += float(m_s.item())
            oracle_top_recall[rname] += len(set(sel_blks) & true_top) / float(k_blks)

    complexity = {
        "mean": {"payload_bytes_per_block": d_full, "scale_bytes": 2, "total_bytes_per_block": d_full + 2, "flops_per_block_query": 2 * d_full},
        "mean_plus_dispersion": {"payload_bytes_per_block": d_full, "scale_bytes": 4, "total_bytes_per_block": d_full + 4, "flops_per_block_query": 2 * d_full + d_half},
        "directional_extrema": {"payload_bytes_per_block": d_full, "scale_bytes": 4, "total_bytes_per_block": d_full + 4, "flops_per_block_query": 3 * d_full},
        "multi_rep_keys": {"payload_bytes_per_block": d_full, "scale_bytes": 4, "total_bytes_per_block": d_full + 4, "flops_per_block_query": 2 * d_full + 1},
        "query_conditioned_sketch": {"payload_bytes_per_block": d_full, "scale_bytes": 4, "total_bytes_per_block": d_full + 4, "flops_per_block_query": 2 * d_full + 4},
        "value_aware_summary": {"payload_bytes_per_block": d_full, "scale_bytes": 4, "total_bytes_per_block": d_full + 4, "flops_per_block_query": 2 * d_full + 2},
    }

    summary = {}
    for rname in reps:
        summary[rname] = {
            **complexity[rname],
            "mean_output_rel_l2": round(err_sums[rname] / n_queries, 6),
            "mean_retained_attn_mass": round(mass_sums[rname] / n_queries, 6),
            "mean_block_loo_topk_recall": round(oracle_top_recall[rname] / n_queries, 4),
        }

    return {
        "schema": "hhsa_section8_matched_byte_representations_v1",
        "byte_budget_per_block": byte_budget_per_block,
        "n_queries": n_queries,
        "S": seq_len, "r": block_size, "K": k_budget,
        "representations": summary,
    }
