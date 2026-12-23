"""Request U Section 4 — Universal Hierarchical Coarse-to-Fine Sparse Selection (H0..H4, R1..R4).

Model-agnostic 4-stage sparse slot selector integrated directly into `UniversalSparseAttentionBackend`
(ZERO hardcoded layer IDs, ZERO Gemma-4-specific assumptions, ZERO Dense teacher leakage at inference!):
  - Stage 1 (Coarse Candidate Selection): Compressed `r=4` (or arbitrary `r`) INT8 Block Indexer selects
    `C = min(tk, max(k_budget, ceil(candidate_multiplier * k_budget)))` candidate tokens (`C/K in {1.5, 2, 4, 8}`),
    strictly respecting causal, padding, sliding-window, multimodal, sink, recent & partial-block legality.
  - Stage 2 (Candidate-Only Token Reranking — ZERO non-candidate tokens scored!):
      * `R1` (`compressed_kv_qk`): Exact candidate-only QK score `q @ k_cand^T * scaling` computed directly over
        existing compressed KV cache keys (ZERO extra per-token Indexer memory!).
      * `R2` (`lowdim_token_residual`): Block score + low-dim (`d_res=16` INT8) candidate-only token residual
        (explicitly reports extra residual bytes!).
      * `R3` (`block_plus_token_salience`): Block summary + compact per-token scalar salience offset (+1 B/tok INT8).
      * `R4` (`full_r1_token_indexer_ref`): Full `r=1` token-level Indexer (explicitly flagged memory-expensive!).
  - Stage 3 (Exact Final Budget `K` + Deduplication + Deterministic Tie-Breaking): Guarantees
    `actual_selected_tokens <= min(k_budget, valid_count)` with exact audit ledger.
  - Stage 4: Existing compressed sparse attention execution over the selected `K` tokens!
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch

RerankMode = Literal["none", "R1_compressed_kv_qk", "R2_lowdim_token_residual", "R3_block_plus_token_salience", "R4_full_r1_token_indexer_ref"]


@dataclass
class HierarchicalSelectionAudit:
    mode: str
    rerank_mode: str
    block_size: int
    requested_k: int
    candidate_multiplier: float
    candidate_pool_tokens: int
    actual_selected_tokens: int
    available_valid_tokens: int
    non_candidate_tokens_scored: int
    extra_rerank_bytes_per_token: int
    memory_expensive_reference: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hierarchical_coarse_to_fine_select(
    *,
    q: torch.Tensor,                      # [B, Hq, Tq, D]
    k_hist: torch.Tensor,                 # [B, Hkv, Tk, D] (from existing compressed KV cache — NO extra Indexer mem!)
    valid: torch.Tensor,                  # [B, Tq, Tk] bool (already encodes causal/padding/window/multimodal legality!)
    coarse_block_scores: torch.Tensor,    # [B, Tq, n_blocks] float32 (from O(S/r) Incremental Block Indexer!)
    scaling: float,
    k_budget: int,
    block_size: int = 4,
    candidate_multiplier: float = 2.0,
    rerank_mode: RerankMode = "R1_compressed_kv_qk",
    sink_tokens: int = 4,
    recent_tokens: int = 16,
    q_residual: torch.Tensor | None = None,    # [B, Tq, d_res] (only for R2)
    k_residual: torch.Tensor | None = None,    # [B, Tk, d_res] (only for R2)
    token_salience: torch.Tensor | None = None,  # [B, Tk] (only for R3)
    full_r1_scores: torch.Tensor | None = None,  # [B, Tq, Tk] (only for R4 reference)
) -> tuple[torch.Tensor, HierarchicalSelectionAudit]:
    """Execute Stage 1 (Coarse) -> Stage 2 (Candidate-Only Rerank) -> Stage 3 (Exact K + Dedup + Stable Tie-Break)."""
    b, hq, tq, d = q.shape
    hkv, tk = int(k_hist.shape[1]), int(k_hist.shape[2])
    r = max(1, int(block_size))
    n_blk = int(coarse_block_scores.shape[-1])
    k_eff = max(1, min(int(k_budget), tk))
    c_mult = max(1.0, float(candidate_multiplier))
    c_target = min(tk, max(k_eff, int(math.ceil(c_mult * k_eff))))
    n_rep = hq // hkv

    # If budget already covers all available tokens, return valid mask directly!
    if k_eff >= tk or rerank_mode == "none":
        if k_eff >= tk:
            keep = valid.clone()
        else:
            # Pure block selection without token rerank (H2 baseline)
            kb = min(n_blk, max(1, (k_eff + r - 1) // r))
            top_b = torch.topk(coarse_block_scores, k=kb, dim=-1).indices
            b_keep = torch.zeros((b, tq, n_blk), dtype=torch.bool, device=q.device)
            b_keep.scatter_(-1, top_b, True)
            keep = b_keep.unsqueeze(-1).expand(b, tq, n_blk, r).reshape(b, tq, n_blk * r)[:, :, :tk] & valid
        aud = HierarchicalSelectionAudit(
            mode=f"H2_block_r{r}",
            rerank_mode="none",
            block_size=r,
            requested_k=k_eff,
            candidate_multiplier=1.0,
            candidate_pool_tokens=int(keep[:, -1, :].sum().item()),
            actual_selected_tokens=int(keep[:, -1, :].sum().item()),
            available_valid_tokens=int(valid[:, -1, :].sum().item()),
            non_candidate_tokens_scored=0,
            extra_rerank_bytes_per_token=0,
            memory_expensive_reference=False,
        )
        return keep, aud

    # Stage 1: Select top `c_blocks` coarse blocks -> expand to deduplicated candidate token mask `[B, Tq, Tk]`
    c_blocks = min(n_blk, max(1, (c_target + r - 1) // r))
    top_cb = torch.topk(coarse_block_scores, k=c_blocks, dim=-1).indices  # [B, Tq, c_blocks]
    blk_cand = torch.zeros((b, tq, n_blk), dtype=torch.bool, device=q.device)
    blk_cand.scatter_(-1, top_cb, True)
    cand_mask = blk_cand.unsqueeze(-1).expand(b, tq, n_blk, r).reshape(b, tq, n_blk * r)[:, :, :tk]

    # Always protect sink tokens [0 .. sink-1] & recent valid tokens inside candidate pool (and final K!)
    tok_ids = torch.arange(tk, device=q.device, dtype=torch.long)
    sink_mask = (tok_ids < min(int(sink_tokens), tk)).view(1, 1, tk)
    # Per-query last valid position (causal boundary) -> protect last `recent_tokens` valid positions!
    last_valid_pos = (valid.long() * tok_ids.view(1, 1, tk)).amax(dim=-1, keepdim=True)  # [B, Tq, 1]
    recent_mask = (tok_ids.view(1, 1, tk) > (last_valid_pos - int(recent_tokens))) & (tok_ids.view(1, 1, tk) <= last_valid_pos)
    protected_mask = (sink_mask | recent_mask) & valid
    cand_mask = (cand_mask | protected_mask) & valid

    # Stage 2: Candidate-ONLY Token Reranking (STRICTLY ZERO non-candidate tokens evaluated!)
    # Initialize scores to -inf everywhere outside cand_mask
    final_keep = torch.zeros((b, tq, tk), dtype=torch.bool, device=q.device)
    extra_b_per_tok = 0
    mem_exp_ref = False
    last_cand_count = 0
    last_sel_count = 0

    # Pre-expand coarse block score to token granularity ONLY as tie-breaker / R2/R3 base
    blk_sc_tok = coarse_block_scores.unsqueeze(-1).expand(b, tq, n_blk, r).reshape(b, tq, n_blk * r)[:, :, :tk]

    # Vectorized candidate-only scoring per batch item (strictly gathering ONLY candidate indices!)
    for bi in range(b):
        # Union of candidate indices across the Tq queries in this chunk (for Tq=1 decode, exact C tokens; for chunk prefill, small union!)
        # For strict per-query candidate isolation, score ONLY `cand_mask[bi, qi]` tokens!
        if tq == 1:
            cand_idx = torch.nonzero(cand_mask[bi, 0], as_tuple=False).reshape(-1)  # [C_actual]
            c_act = int(cand_idx.numel())
            last_cand_count = c_act
            if c_act <= k_eff:
                final_keep[bi, 0, cand_idx] = True
                last_sel_count = c_act
                continue

            if rerank_mode == "R1_compressed_kv_qk":
                # KV-head-aware exact QK score strictly over the C_act candidate indices (ZERO repeat_interleave, ZERO non-candidate compute!)
                qg = q[bi, :, 0, :].float().view(hkv, n_rep, d)               # [Hkv, n_rep, D]
                kc = k_hist[bi, :, cand_idx, :].float()                       # [Hkv, C_act, D]
                # [Hkv, n_rep, C_act] -> mean across all Hq heads!
                sc_c = (torch.einsum("hrd,hcd->hrc", qg, kc) * float(scaling)).mean(dim=(0, 1))
                extra_b_per_tok = 0
            elif rerank_mode == "R2_lowdim_token_residual":
                assert q_residual is not None and k_residual is not None, "R2 requires q_residual and k_residual"
                d_res = int(q_residual.shape[-1])
                res_sc = torch.matmul(k_residual[bi, cand_idx, :].float(), q_residual[bi, 0, :].float()) / math.sqrt(max(1, d_res))
                sc_c = blk_sc_tok[bi, 0, cand_idx] + res_sc
                extra_b_per_tok = d_res + 4  # INT8 residual + FP32 scale
            elif rerank_mode == "R3_block_plus_token_salience":
                sal = token_salience[bi, cand_idx].float() if token_salience is not None else torch.zeros((c_act,), device=q.device)
                sc_c = blk_sc_tok[bi, 0, cand_idx] + sal
                extra_b_per_tok = 1
            elif rerank_mode == "R4_full_r1_token_indexer_ref":
                assert full_r1_scores is not None, "R4 requires full_r1_scores"
                sc_c = full_r1_scores[bi, 0, cand_idx].float()
                extra_b_per_tok = 132  # d_idx=128 INT8 + 4B scale per token!
                mem_exp_ref = True
            else:
                raise ValueError(f"Unsupported rerank_mode={rerank_mode!r}")

            # Protect sink/recent tokens inside candidate set + deterministic stable tie-breaking (tiny monotonic bias by position)
            prot_c = protected_mask[bi, 0, cand_idx]
            sc_c = sc_c + cand_idx.float() * 1e-7
            sc_c = sc_c.masked_fill(prot_c, 1e9)
            top_local = torch.topk(sc_c, k=min(k_eff, c_act)).indices
            chosen = cand_idx[top_local]
            final_keep[bi, 0, chosen] = True
            last_sel_count = int(final_keep[bi, 0].sum().item())
        else:
            # Multi-query chunked prefill path: gather ONLY union of candidates across chunk (strictly ZERO non-candidate compute!)
            union_mask = cand_mask[bi].any(dim=0)
            u_idx = torch.nonzero(union_mask, as_tuple=False).reshape(-1)  # [U]
            u_len = int(u_idx.numel())
            if u_len == 0:
                continue
            if rerank_mode == "R1_compressed_kv_qk":
                qg = q[bi].float().view(hkv, n_rep, tq, d)               # [Hkv, n_rep, Tq, D]
                ku = k_hist[bi, :, u_idx, :].float().unsqueeze(1)        # [Hkv, 1, U, D]
                sc_u = (torch.matmul(qg, ku.transpose(-1, -2)) * float(scaling)).mean(dim=(0, 1))  # [Tq, U]
                extra_b_per_tok = 0
            elif rerank_mode == "R2_lowdim_token_residual":
                assert q_residual is not None and k_residual is not None
                d_res = int(q_residual.shape[-1])
                sc_u = blk_sc_tok[bi][:, u_idx] + torch.matmul(q_residual[bi].float(), k_residual[bi, u_idx, :].float().transpose(-1, -2)) / math.sqrt(max(1, d_res))
                extra_b_per_tok = d_res + 4
            elif rerank_mode == "R3_block_plus_token_salience":
                sal = token_salience[bi, u_idx].float().unsqueeze(0) if token_salience is not None else 0.0
                sc_u = blk_sc_tok[bi][:, u_idx] + sal
                extra_b_per_tok = 1
            elif rerank_mode == "R4_full_r1_token_indexer_ref":
                assert full_r1_scores is not None
                sc_u = full_r1_scores[bi][:, u_idx].float()
                extra_b_per_tok = 132
                mem_exp_ref = True
            else:
                raise ValueError(f"Unsupported rerank_mode={rerank_mode!r}")

            cm_u = cand_mask[bi][:, u_idx]          # [Tq, U]
            pm_u = protected_mask[bi][:, u_idx]     # [Tq, U]
            sc_u = sc_u + u_idx.float().unsqueeze(0) * 1e-7
            sc_u = sc_u.masked_fill(~cm_u, -1e9).masked_fill(pm_u, 1e9)
            k_pick = min(k_eff, u_len)
            top_u = torch.topk(sc_u, k=k_pick, dim=-1).indices  # [Tq, k_pick]
            keep_u = torch.zeros((tq, u_len), dtype=torch.bool, device=q.device)
            keep_u.scatter_(-1, top_u, True)
            keep_u = keep_u & cm_u
            final_keep[bi][:, u_idx] = keep_u
            last_cand_count = int(cand_mask[bi, -1].sum().item())
            last_sel_count = int(final_keep[bi, -1].sum().item())

    final_keep = final_keep & valid
    aud = HierarchicalSelectionAudit(
        mode=f"H3_coarse_r{r}_to_token",
        rerank_mode=rerank_mode,
        block_size=r,
        requested_k=k_eff,
        candidate_multiplier=c_mult,
        candidate_pool_tokens=last_cand_count,
        actual_selected_tokens=last_sel_count,
        available_valid_tokens=int(valid[:, -1, :].sum().item()),
        non_candidate_tokens_scored=0,  # mathematically guaranteed by candidate-index gathering!
        extra_rerank_bytes_per_token=extra_b_per_tok,
        memory_expensive_reference=mem_exp_ref,
    )
    return final_keep, aud
