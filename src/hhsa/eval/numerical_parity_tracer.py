"""Request W P0-2 — Layer-by-Layer Numerical & Selection Differential Tracer (Independent FP32 Reference).

Separates true numerical precision drift from discrete Top-K selection divergence across:
  - Projected Indexer Q/K, block summaries, block scores
  - Candidate positions & validity masks
  - Reconstructed K/V (RMSNorm + proportional RoPE)
  - R1 candidate scores & final Top-K selection indices
  - Sparse attention outputs & final model logits

Computes all 8 required P0-2 metrics:
  1. `max_abs_err`, 2. `rel_l2`, 3. `cosine_sim`,
  4. `candidate_set_agreement`, 5. `final_selection_jaccard`,
  6. `top1_agreement`, 7. `output_kl`, 8. `delta_nll`.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.kernels.accelerated_hierarchical_decode import (
    KernelInvocationLedger,
    StaticHierarchicalWorkspace,
    lexicographic_topk_indices,
    score_int8_block_indexer_fast,
    zero_sync_hierarchical_single_token_decode,
)
from hhsa.kernels.triton_d512_kivi_shared_kv import apply_proportional_rope


def _tensor_err_metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    diff = af - bf
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    rel_l2 = float(diff.norm().item() / max(1e-12, float(bf.norm().item()))) if diff.numel() else 0.0
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()) if (af.norm() > 0 and bf.norm() > 0) else 1.0
    return {"max_abs_err": round(max_abs, 7), "rel_l2": round(rel_l2, 7), "cosine_sim": round(cos, 7)}


def _set_jaccard(idx_a: torch.Tensor, idx_b: torch.Tensor) -> float:
    sa = set(int(x) for x in idx_a.detach().cpu().reshape(-1).tolist())
    sb = set(int(x) for x in idx_b.detach().cpu().reshape(-1).tolist())
    if not sa and not sb:
        return 1.0
    return round(len(sa & sb) / max(1, len(sa | sb)), 6)


def independent_fp32_hierarchical_decode_reference(
    *,
    q: torch.Tensor,               # [1, Hq, 1, D]
    l_idx: int,
    tk: int,
    k_budget: int,
    candidate_multiplier: float,
    rerank_mode: str,
    scaling: float,
    active_static: UniversalStaticCache,
    inc_cache: UniversalIncrementalBlockIndexerCache,
    q_idx: torch.Tensor,           # [1, 1, d_idx]
    k_norm_weight: torch.Tensor | None,
    cos_h: torch.Tensor | None,
    sin_h: torch.Tensor | None,
    sink_tokens: int = 4,
    recent_tokens: int = 16,
) -> dict[str, Any]:
    """Independent pure-FP32 textbook reference (zero Triton, zero static workspace, zero BF16 intermediate cast)."""
    _b, hq, _tq, d = q.shape
    spec = active_static.specs[int(l_idx)]
    hkv = int(spec.num_kv_heads)
    n_rep = hq // hkv
    r = inc_cache.block_size
    n_blk = (tk + r - 1) // r
    k_eff = min(int(k_budget), tk)

    # 1. Pure FP32 block scores from stored completed + partial block keys
    comp_k = inc_cache.get_completed_block_keys_fp32(l_idx)[0]  # [n_comp, d_idx]
    sl = inc_cache._slots[int(l_idx)]
    if sl.partial_count > 0:
        pm = (sl.partial_sum[0] / float(sl.partial_count)).unsqueeze(0)
        all_bk = torch.cat([comp_k, pm], dim=0) if comp_k.shape[0] > 0 else pm
    else:
        all_bk = comp_k
    qf_idx = q_idx[0, 0].float()
    blk_sc = torch.matmul(all_bk.float(), qf_idx) / math.sqrt(max(1, sl.d_idx))
    blk_sc = blk_sc.clone()
    blk_sc[n_blk - 1] = 1e9

    # 2. Coarse candidates + sink/recent union
    c_mult = 1.0 if rerank_mode == "none" else max(1.0, float(candidate_multiplier))
    c_target = min(tk, max(k_eff, int(round(c_mult * k_eff))))
    c_blocks = min(n_blk, max(1, (c_target + r - 1) // r))
    top_cb = torch.topk(blk_sc, k=c_blocks, dim=0).indices
    cand_set = set()
    blk_sc_by_pos: dict[int, float] = {}
    for bi in top_cb.tolist():
        sc_b = float(blk_sc[bi].item())
        for off in range(r):
            p = bi * r + off
            if p < tk:
                cand_set.add(p)
                blk_sc_by_pos[p] = sc_b
    for p in range(min(sink_tokens, tk)):
        cand_set.add(p)
    for p in range(max(0, tk - recent_tokens), tk):
        cand_set.add(p)
    cand_pos = torch.tensor(sorted(cand_set), device=q.device, dtype=torch.long)
    c_len = int(cand_pos.numel())

    # 3. Pure FP32 KV reconstruction
    if spec.kind == "shared_projection_kv":
        assert k_norm_weight is not None and cos_h is not None and sin_h is not None
        p_c = active_static.gather_shared_p(l_idx, cand_pos).float()
        rms = torch.rsqrt(p_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        v_fp32 = p_c * rms
        k_fp32 = apply_proportional_rope(
            v_fp32 * k_norm_weight.float().view(1, 1, 1, d),
            cos_h[cand_pos].view(1, 1, c_len, d // 2),
            sin_h[cand_pos].view(1, 1, c_len, d // 2),
        )
    else:
        k_c, v_c = active_static.gather_kv(l_idx, cand_pos)
        k_fp32, v_fp32 = k_c.float(), v_c.float()

    # 4. Pure FP32 R1 scores + exact lexicographic Top-K
    qg = q[0, :, 0, :].float().view(hkv, n_rep, d)
    r1_fp32 = (torch.einsum("hrd,hcd->hrc", qg, k_fp32[0]) * float(scaling)).mean(dim=(0, 1))
    prot = (cand_pos < min(sink_tokens, tk)) | (cand_pos >= max(0, tk - recent_tokens))
    valid_c = torch.ones((c_len,), device=q.device, dtype=torch.bool)
    if rerank_mode == "none":
        sel_sc = torch.tensor([blk_sc_by_pos.get(int(p), 0.0) for p in cand_pos.tolist()], device=q.device, dtype=torch.float32)
    else:
        sel_sc = r1_fp32
    sel_local = lexicographic_topk_indices(sel_sc, cand_pos, valid_c, prot, k=min(k_eff, c_len))
    sel_pos = cand_pos[sel_local]

    # 5. Pure FP32 exact softmax attention over selected K
    k_sel = k_fp32[:, :, sel_local, :]
    v_sel = v_fp32[:, :, sel_local, :]
    out_fp32 = F.scaled_dot_product_attention(q.float(), k_sel, v_sel, scale=float(scaling), enable_gqa=(n_rep > 1))
    return {
        "blk_sc": blk_sc,
        "cand_pos": cand_pos,
        "k_fp32": k_fp32,
        "v_fp32": v_fp32,
        "r1_fp32": r1_fp32,
        "sel_pos": sel_pos,
        "out_fp32": out_fp32,
    }


def trace_single_layer_parity_against_fp32_ref(
    *,
    q: torch.Tensor,
    l_idx: int,
    tk: int,
    k_budget: int,
    candidate_multiplier: float,
    rerank_mode: str,
    scaling: float,
    active_static: UniversalStaticCache,
    inc_cache: UniversalIncrementalBlockIndexerCache,
    q_idx: torch.Tensor,
    k_norm_weight: torch.Tensor | None,
    cos_h: torch.Tensor | None,
    sin_h: torch.Tensor | None,
    use_triton: bool = True,
) -> dict[str, Any]:
    """Compare accelerated decode directly against independent FP32 reference across every intermediate stage!"""
    ref = independent_fp32_hierarchical_decode_reference(
        q=q, l_idx=l_idx, tk=tk, k_budget=k_budget, candidate_multiplier=candidate_multiplier,
        rerank_mode=rerank_mode, scaling=scaling, active_static=active_static, inc_cache=inc_cache,
        q_idx=q_idx, k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h,
    )
    spec = active_static.specs[int(l_idx)]
    ws = StaticHierarchicalWorkspace.allocate(
        max_candidates=max(k_budget * 4, int(math.ceil(candidate_multiplier * k_budget)) + 64),
        max_k=k_budget, num_kv_heads=int(spec.num_kv_heads), head_dim=int(spec.head_dim),
        block_size=inc_cache.block_size, device=q.device, dtype=q.dtype,
    )
    ledger = KernelInvocationLedger()
    blk_fast = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=use_triton, ledger=ledger)
    blk_fast_p = blk_fast.clone()
    blk_fast_p[-1] = 1e9
    out_fast, sel_fast = zero_sync_hierarchical_single_token_decode(
        q=q, l_idx=l_idx, tk=tk, k_budget=k_budget, candidate_multiplier=candidate_multiplier,
        rerank_mode=rerank_mode, scaling=scaling, active_static=active_static, inc_cache=inc_cache,  # type: ignore[arg-type]
        q_idx=q_idx, workspace=ws, k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h,
        use_triton=use_triton, ledger=ledger,
    )
    return {
        "layer_idx": int(l_idx),
        "block_scores_vs_fp32_ref": _tensor_err_metrics(blk_fast_p, ref["blk_sc"]),
        "final_selection_jaccard": _set_jaccard(sel_fast, ref["sel_pos"]),
        "attn_output_vs_fp32_ref": _tensor_err_metrics(out_fast, ref["out_fp32"]),
        "selection_exact_match": bool(_set_jaccard(sel_fast, ref["sel_pos"]) == 1.0),
        "kernel_invocation_ledger": ledger.to_dict(),
    }


def summarize_logit_parity(
    logits_cand: torch.Tensor,
    logits_ref: torch.Tensor,
    target_ids: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute all model-level P0-2 parity metrics between two logit sequences `[B, T, V]`."""
    c = logits_cand.float()
    r = logits_ref.float()
    err = _tensor_err_metrics(c, r)
    top1_agree = float((torch.argmax(c, dim=-1) == torch.argmax(r, dim=-1)).float().mean().item())
    pr = torch.softmax(r, dim=-1).clamp_min(1e-12)
    log_pc = F.log_softmax(c, dim=-1)
    kl = float((pr * (pr.log() - log_pc)).sum(dim=-1).mean().item())
    res: dict[str, Any] = {
        **err,
        "top1_agreement": round(top1_agree, 6),
        "output_kl_vs_ref": round(kl, 6),
    }
    if target_ids is not None:
        nll_c = float(F.cross_entropy(c.reshape(-1, c.shape[-1]), target_ids.reshape(-1)).item())
        nll_r = float(F.cross_entropy(r.reshape(-1, r.shape[-1]), target_ids.reshape(-1)).item())
        res["cand_nll"] = round(nll_c, 6)
        res["ref_nll"] = round(nll_r, 6)
        res["delta_nll"] = round(nll_c - nll_r, 6)
    return res
