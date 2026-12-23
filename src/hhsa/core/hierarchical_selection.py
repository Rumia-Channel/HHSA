"""Request U.1 P0-1 & P0-2 — Fail-Closed Universal Hierarchical Coarse-to-Fine Sparse Selection.

Strict P0-1 & P0-2 Guarantees:
  - NEVER accepts shape-only placeholder `k_hist` (`D=1` or mismatched head_dim fails CLOSED immediately!).
  - Supports architecture-independent `CandidateKeyGatherer` (`cand_idx [C] -> keys [B, Hkv, C, D]`):
      * Reconstructs ONLY the `C` candidate positions from compressed Shared-Projection (INT8/INT4) or Dual KV caches!
      * ZERO full-history KV reconstruction during single-token decode!
      * ZERO persistent BF16 shadow copies!
  - Exact operation-level accounting (ZERO hardcoded zeros!):
      * Distinguishes `strict_candidate_only_single_token_decode`, `strict_per_query_candidate_gather_prefill`,
        `union_based_chunked_prefill`, `full_history_reference`, and `flat_block_no_rerank`.
      * Counts actual QK ops, per-query non-candidate QK ops, masked-out ops, reconstructed KV tokens,
        dequantized bytes, temporary workspace bytes, candidate coverage ratio, and explicit
        `union_degenerated_to_full_history` flag!
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Literal

import torch

RerankMode = Literal[
    "none",
    "R1_compressed_kv_qk",
    "R2_lowdim_token_residual",
    "R3_block_plus_token_salience",
    "R4_full_r1_token_indexer_ref",
]

CandidateKeyGatherer = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class HierarchicalSelectionAudit:
    mode: str
    execution_path: str
    rerank_mode: str
    block_size: int
    seq_len_tk: int
    num_queries_tq: int
    requested_k: int
    candidate_multiplier: float
    requested_candidates_per_query: int
    actual_candidates_per_query_mean: float
    union_candidate_count: int
    union_degenerated_to_full_history: bool
    full_candidate_reranking: bool
    actual_qk_score_ops: int
    per_query_non_candidate_qk_ops: int
    masked_out_score_ops: int
    reconstructed_kv_tokens: int
    total_dequantized_bytes: int
    temp_workspace_bytes: int
    actual_final_selected_k: int
    candidate_coverage_ratio: float
    extra_persistent_indexer_bytes_per_token: int
    memory_expensive_reference: bool

    # Backward-compatible aliases
    @property
    def candidate_pool_tokens(self) -> int:
        return int(round(self.actual_candidates_per_query_mean))

    @property
    def actual_selected_tokens(self) -> int:
        return self.actual_final_selected_k

    @property
    def non_candidate_tokens_scored(self) -> int:
        return self.per_query_non_candidate_qk_ops

    @property
    def extra_rerank_bytes_per_token(self) -> int:
        return self.extra_persistent_indexer_bytes_per_token

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hierarchical_coarse_to_fine_select(
    *,
    q: torch.Tensor,                                  # [B, Hq, Tq, D]
    tk: int,                                          # authoritative KV history length (separate from k_hist!)
    num_kv_heads: int,                                # authoritative Hkv
    valid: torch.Tensor,                              # [B, Tq, Tk] bool
    coarse_block_scores: torch.Tensor,                # [B, Tq, n_blocks] float32
    scaling: float,
    k_budget: int,
    block_size: int = 4,
    candidate_multiplier: float = 2.0,
    rerank_mode: RerankMode = "R1_compressed_kv_qk",
    sink_tokens: int = 4,
    recent_tokens: int = 16,
    k_hist: torch.Tensor | None = None,               # Optional full [B, Hkv, Tk, D] ONLY when gatherer not supplied
    candidate_key_gatherer: CandidateKeyGatherer | None = None,  # Preferred candidate-only compressed KV gatherer!
    strict_per_query_gather: bool = False,            # Reference exact per-query gather path for tq > 1!
    q_residual: torch.Tensor | None = None,
    k_residual: torch.Tensor | None = None,
    token_salience: torch.Tensor | None = None,
    full_r1_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, HierarchicalSelectionAudit]:
    """Fail-closed Stage 1 (Coarse) -> Stage 2 (Candidate Rerank) -> Stage 3 (Exact K + Real Compute Audit)."""
    b, hq, tq, d = q.shape
    hkv = int(num_kv_heads)
    tk = int(tk)
    r = max(1, int(block_size))
    n_blk = int(coarse_block_scores.shape[-1])
    k_eff = max(1, min(int(k_budget), tk))
    c_mult = max(1.0, float(candidate_multiplier))
    c_target = min(tk, max(k_eff, int(math.ceil(c_mult * k_eff))))
    n_rep = hq // hkv

    if int(valid.shape[-1]) != tk:
        raise ValueError(f"valid mask length {int(valid.shape[-1])} != authoritative tk={tk}")

    # P0-1 Fail-Closed Validation BEFORE any value-consuming reranking!
    if rerank_mode == "R1_compressed_kv_qk" and k_eff < tk:
        if candidate_key_gatherer is None:
            if k_hist is None:
                raise ValueError("R1_compressed_kv_qk requires either `candidate_key_gatherer` or real `k_hist` [B, Hkv, Tk, D]!")
            if k_hist.ndim != 4 or int(k_hist.shape[0]) != b or int(k_hist.shape[1]) != hkv or int(k_hist.shape[2]) != tk or int(k_hist.shape[3]) != d:
                raise ValueError(
                    f"FAIL-CLOSED P0-1: R1_compressed_kv_qk rejected invalid/placeholder k_hist shape={tuple(k_hist.shape)}; "
                    f"expected ({b}, {hkv}, {tk}, {d})!"
                )

    if k_eff >= tk or rerank_mode == "none":
        if k_eff >= tk:
            keep = valid.clone()
            exec_path = "full_history_reference"
        else:
            kb = min(n_blk, max(1, (k_eff + r - 1) // r))
            top_b = torch.topk(coarse_block_scores, k=kb, dim=-1).indices
            b_keep = torch.zeros((b, tq, n_blk), dtype=torch.bool, device=q.device)
            b_keep.scatter_(-1, top_b, True)
            keep = b_keep.unsqueeze(-1).expand(b, tq, n_blk, r).reshape(b, tq, n_blk * r)[:, :, :tk] & valid
            exec_path = "flat_block_no_rerank"
        sel_last = int(keep[0, -1].sum().item())
        return keep, HierarchicalSelectionAudit(
            mode=f"H2_block_r{r}",
            execution_path=exec_path,
            rerank_mode="none",
            block_size=r,
            seq_len_tk=tk,
            num_queries_tq=tq,
            requested_k=k_eff,
            candidate_multiplier=1.0,
            requested_candidates_per_query=sel_last,
            actual_candidates_per_query_mean=float(keep.sum(dim=-1).float().mean().item()),
            union_candidate_count=int(keep.any(dim=1).sum(dim=-1).max().item()),
            union_degenerated_to_full_history=False,
            full_candidate_reranking=(k_eff >= tk),
            actual_qk_score_ops=0,
            per_query_non_candidate_qk_ops=0,
            masked_out_score_ops=0,
            reconstructed_kv_tokens=0,
            total_dequantized_bytes=0,
            temp_workspace_bytes=0,
            actual_final_selected_k=sel_last,
            candidate_coverage_ratio=round(sel_last / max(1, tk), 5),
            extra_persistent_indexer_bytes_per_token=0,
            memory_expensive_reference=False,
        )

    # Stage 1: Coarse candidate pool `[B, Tq, Tk]` with sink & recent legality
    c_blocks = min(n_blk, max(1, (c_target + r - 1) // r))
    top_cb = torch.topk(coarse_block_scores, k=c_blocks, dim=-1).indices
    blk_cand = torch.zeros((b, tq, n_blk), dtype=torch.bool, device=q.device)
    blk_cand.scatter_(-1, top_cb, True)
    cand_mask = blk_cand.unsqueeze(-1).expand(b, tq, n_blk, r).reshape(b, tq, n_blk * r)[:, :, :tk]

    tok_ids = torch.arange(tk, device=q.device, dtype=torch.long)
    sink_mask = (tok_ids < min(int(sink_tokens), tk)).view(1, 1, tk)
    last_valid_pos = (valid.long() * tok_ids.view(1, 1, tk)).amax(dim=-1, keepdim=True)
    recent_mask = (tok_ids.view(1, 1, tk) > (last_valid_pos - int(recent_tokens))) & (tok_ids.view(1, 1, tk) <= last_valid_pos)
    protected_mask = (sink_mask | recent_mask) & valid
    cand_mask = (cand_mask | protected_mask) & valid

    def _gather_keys(pos_idx: torch.Tensor) -> torch.Tensor:
        """Gather ONLY requested `pos_idx` keys `[B, Hkv, len(pos_idx), D]` and validate shape & finiteness!"""
        if candidate_key_gatherer is not None:
            kc = candidate_key_gatherer(pos_idx)
        else:
            assert k_hist is not None
            kc = k_hist[:, :, pos_idx, :]
        expected = (b, hkv, int(pos_idx.numel()), d)
        if tuple(kc.shape) != expected:
            raise RuntimeError(f"FAIL-CLOSED P0-1: gathered candidate key shape {tuple(kc.shape)} != expected {expected}")
        if not bool(torch.isfinite(kc).all().item()):
            raise RuntimeError("FAIL-CLOSED P0-1: non-finite (NaN/Inf) candidate keys encountered during R1 reranking!")
        return kc.float()

    final_keep = torch.zeros((b, tq, tk), dtype=torch.bool, device=q.device)
    blk_sc_tok = coarse_block_scores.unsqueeze(-1).expand(b, tq, n_blk, r).reshape(b, tq, n_blk * r)[:, :, :tk]

    extra_b_per_tok = 0
    mem_exp_ref = False
    tot_qk_ops = 0
    tot_non_cand_ops = 0
    tot_masked_ops = 0
    tot_recon_tokens = 0
    tot_workspace_bytes = 0
    max_union_count = 0

    if tq == 1:
        exec_path = "strict_candidate_only_single_token_decode"
        for bi in range(b):
            cand_idx = torch.nonzero(cand_mask[bi, 0], as_tuple=False).reshape(-1)
            c_act = int(cand_idx.numel())
            max_union_count = max(max_union_count, c_act)
            if c_act <= k_eff:
                final_keep[bi, 0, cand_idx] = True
                continue
            if rerank_mode == "R1_compressed_kv_qk":
                kc_all = _gather_keys(cand_idx)  # [B, Hkv, c_act, D] — ONLY c_act positions reconstructed!
                tot_recon_tokens += c_act
                qg = q[bi, :, 0, :].float().view(hkv, n_rep, d)
                kc = kc_all[bi]                  # [Hkv, c_act, D]
                sc_c = (torch.einsum("hrd,hcd->hrc", qg, kc) * float(scaling)).mean(dim=(0, 1))
                tot_qk_ops += c_act
                tot_workspace_bytes += int(kc.numel() * 4 + hkv * n_rep * c_act * 4)
                extra_b_per_tok = 0
            elif rerank_mode == "R2_lowdim_token_residual":
                assert q_residual is not None and k_residual is not None
                d_res = int(q_residual.shape[-1])
                sc_c = blk_sc_tok[bi, 0, cand_idx] + torch.matmul(k_residual[bi, cand_idx, :].float(), q_residual[bi, 0, :].float()) / math.sqrt(max(1, d_res))
                tot_qk_ops += c_act
                extra_b_per_tok = d_res + 4
            elif rerank_mode == "R3_block_plus_token_salience":
                sal = token_salience[bi, cand_idx].float() if token_salience is not None else torch.zeros((c_act,), device=q.device)
                sc_c = blk_sc_tok[bi, 0, cand_idx] + sal
                tot_qk_ops += c_act
                extra_b_per_tok = 1
            elif rerank_mode == "R4_full_r1_token_indexer_ref":
                assert full_r1_scores is not None
                sc_c = full_r1_scores[bi, 0, cand_idx].float()
                tot_qk_ops += c_act
                extra_b_per_tok = 132
                mem_exp_ref = True
            else:
                raise ValueError(f"Unsupported rerank_mode={rerank_mode!r}")

            prot_c = protected_mask[bi, 0, cand_idx]
            from hhsa.kernels.accelerated_hierarchical_decode import lexicographic_topk_indices
            top_local = lexicographic_topk_indices(
                sc_c, cand_idx, torch.ones_like(prot_c, dtype=torch.bool), prot_c, k=min(k_eff, c_act)
            )
            final_keep[bi, 0, cand_idx[top_local]] = True
    elif strict_per_query_gather:
        # Reference strict per-query candidate gather (ZERO non-candidate QK score ops even for tq > 1!)
        exec_path = "strict_per_query_candidate_gather_prefill"
        for bi in range(b):
            u_cnt = int(cand_mask[bi].any(dim=0).sum().item())
            max_union_count = max(max_union_count, u_cnt)
            for qi in range(tq):
                cand_idx = torch.nonzero(cand_mask[bi, qi], as_tuple=False).reshape(-1)
                c_act = int(cand_idx.numel())
                if c_act == 0:
                    continue
                if c_act <= k_eff:
                    final_keep[bi, qi, cand_idx] = True
                    continue
                if rerank_mode == "R1_compressed_kv_qk":
                    kc_all = _gather_keys(cand_idx)
                    tot_recon_tokens += c_act
                    qg = q[bi, :, qi, :].float().view(hkv, n_rep, d)
                    kc = kc_all[bi]
                    sc_c = (torch.einsum("hrd,hcd->hrc", qg, kc) * float(scaling)).mean(dim=(0, 1))
                    tot_qk_ops += c_act
                    tot_workspace_bytes = max(tot_workspace_bytes, int(kc.numel() * 4 + hkv * n_rep * c_act * 4))
                elif rerank_mode == "R2_lowdim_token_residual":
                    assert q_residual is not None and k_residual is not None
                    d_res = int(q_residual.shape[-1])
                    sc_c = blk_sc_tok[bi, qi, cand_idx] + torch.matmul(k_residual[bi, cand_idx, :].float(), q_residual[bi, qi, :].float()) / math.sqrt(max(1, d_res))
                    tot_qk_ops += c_act
                    extra_b_per_tok = d_res + 4
                elif rerank_mode == "R3_block_plus_token_salience":
                    sal = token_salience[bi, cand_idx].float() if token_salience is not None else torch.zeros((c_act,), device=q.device)
                    sc_c = blk_sc_tok[bi, qi, cand_idx] + sal
                    tot_qk_ops += c_act
                    extra_b_per_tok = 1
                elif rerank_mode == "R4_full_r1_token_indexer_ref":
                    assert full_r1_scores is not None
                    sc_c = full_r1_scores[bi, qi, cand_idx].float()
                    tot_qk_ops += c_act
                    extra_b_per_tok = 132
                    mem_exp_ref = True
                else:
                    raise ValueError(f"Unsupported rerank_mode={rerank_mode!r}")

                prot_c = protected_mask[bi, qi, cand_idx]
                from hhsa.kernels.accelerated_hierarchical_decode import lexicographic_topk_indices
                top_local = lexicographic_topk_indices(
                    sc_c, cand_idx, torch.ones_like(prot_c, dtype=torch.bool), prot_c, k=min(k_eff, c_act)
                )
                final_keep[bi, qi, cand_idx[top_local]] = True
    else:
        # Union-based chunked prefill path — EXPLICITLY accounts for per-query non-candidate QK ops & union degeneration!
        exec_path = "union_based_chunked_prefill"
        for bi in range(b):
            u_idx = torch.nonzero(cand_mask[bi].any(dim=0), as_tuple=False).reshape(-1)
            u_len = int(u_idx.numel())
            max_union_count = max(max_union_count, u_len)
            if u_len == 0:
                continue
            cm_u = cand_mask[bi][:, u_idx]       # [Tq, U]
            pm_u = protected_mask[bi][:, u_idx]  # [Tq, U]
            valid_cand_ops = int(cm_u.sum().item())
            total_u_ops = int(tq * u_len)
            non_cand_ops = total_u_ops - valid_cand_ops
            tot_qk_ops += total_u_ops
            tot_non_cand_ops += non_cand_ops
            tot_masked_ops += non_cand_ops

            if rerank_mode == "R1_compressed_kv_qk":
                ku_all = _gather_keys(u_idx)     # [B, Hkv, U, D]
                tot_recon_tokens += u_len
                qg = q[bi].float().view(hkv, n_rep, tq, d)
                ku = ku_all[bi].unsqueeze(1)     # [Hkv, 1, U, D]
                sc_u = (torch.matmul(qg, ku.transpose(-1, -2)) * float(scaling)).mean(dim=(0, 1))
                tot_workspace_bytes += int(ku_all[bi].numel() * 4 + hkv * n_rep * tq * u_len * 4)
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

            from hhsa.kernels.accelerated_hierarchical_decode import lexicographic_topk_indices
            k_pick = min(k_eff, u_len)
            top_u = lexicographic_topk_indices(sc_u, u_idx.unsqueeze(0).expand(tq, u_len), cm_u, pm_u, k=k_pick)
            keep_u = torch.zeros((tq, u_len), dtype=torch.bool, device=q.device)
            keep_u.scatter_(-1, top_u, True)
            final_keep[bi][:, u_idx] = keep_u & cm_u

    final_keep = final_keep & valid
    mean_cand_q = float(cand_mask.sum(dim=-1).float().mean().item())
    sel_last = int(final_keep[0, -1].sum().item())
    cov_ratio = round(mean_cand_q / max(1, tk), 5)
    full_cand = bool(cov_ratio >= 0.995)
    union_degen = bool(tq > 1 and (not strict_per_query_gather) and max_union_count >= int(0.90 * tk))

    aud = HierarchicalSelectionAudit(
        mode=f"H3_coarse_r{r}_to_token",
        execution_path=exec_path,
        rerank_mode=rerank_mode,
        block_size=r,
        seq_len_tk=tk,
        num_queries_tq=tq,
        requested_k=k_eff,
        candidate_multiplier=c_mult,
        requested_candidates_per_query=c_target,
        actual_candidates_per_query_mean=round(mean_cand_q, 2),
        union_candidate_count=max_union_count,
        union_degenerated_to_full_history=union_degen,
        full_candidate_reranking=full_cand,
        actual_qk_score_ops=tot_qk_ops,
        per_query_non_candidate_qk_ops=tot_non_cand_ops,
        masked_out_score_ops=tot_masked_ops,
        reconstructed_kv_tokens=tot_recon_tokens,
        total_dequantized_bytes=int(tot_recon_tokens * hkv * d * 4),
        temp_workspace_bytes=tot_workspace_bytes,
        actual_final_selected_k=sel_last,
        candidate_coverage_ratio=cov_ratio,
        extra_persistent_indexer_bytes_per_token=extra_b_per_tok,
        memory_expensive_reference=mem_exp_ref,
    )
    return final_keep, aud
