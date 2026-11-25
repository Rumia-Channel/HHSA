"""Learned Indexer Sparse Attention backend and evaluation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.indexer import IndexerBank, IndexerKVCache, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.core.selector import select_topk_tokens_from_scores
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv


@dataclass
class _SparseLayerStats:
    query_count: int = 0
    eligible_count: int = 0
    active_kl_count: int = 0
    mass_recall_sum: float = 0.0
    mass_recall_eligible_sum: float = 0.0
    candidate_recall_eligible_sum: float = 0.0
    kl_sum: float = 0.0
    effective_tokens_sum: float = 0.0
    effective_tokens_eligible_sum: float = 0.0
    effective_tokens_min: int | None = None
    effective_tokens_max: int | None = None
    elig_mass_chunks: list[np.ndarray] = field(default_factory=list)
    elig_cand_chunks: list[np.ndarray] = field(default_factory=list)


class SparseEvalDiagnostics:
    """Device-reduced accumulator for Mass Recall, Candidate Recall vs Oracle r=1, KL, and selection counts."""

    def __init__(self, token_budget: int, *, collect_quantiles: bool = True) -> None:
        self.token_budget = int(token_budget)
        self.collect_quantiles = collect_quantiles
        self._layers: dict[int, _SparseLayerStats] = {}

    def reset(self) -> None:
        self._layers.clear()

    @torch.no_grad()
    def record_chunk(
        self,
        layer_idx: int,
        indexer_scores: torch.Tensor,
        teacher_probs: torch.Tensor,
        effective_mask: torch.BoolTensor,
        sel_mask: torch.BoolTensor,
    ) -> None:
        b, tq_c, tk = effective_mask.shape
        valid_queries = effective_mask.any(dim=-1)
        num_valid = effective_mask.sum(dim=-1)
        eff_tok = sel_mask.sum(dim=-1)

        teacher_fp32 = teacher_probs.to(torch.float32)
        mass_rec = (teacher_fp32 * sel_mask.to(torch.float32)).sum(dim=-1)

        # Compute exact token Oracle (r=1, full attention causal teacher) overlap on device
        if self.token_budget > 0 and tk > 0:
            k_top = min(self.token_budget, tk)
            oracle_scores = teacher_fp32.masked_fill(~effective_mask, -1.0)
            _, oracle_idx = torch.topk(oracle_scores, k=k_top, dim=-1)
            oracle_mask = torch.zeros_like(effective_mask, dtype=torch.bool)
            oracle_mask.scatter_(dim=-1, index=oracle_idx, value=True)
            oracle_mask = oracle_mask & effective_mask
            oracle_mask = torch.where(
                (num_valid <= self.token_budget).unsqueeze(-1), effective_mask, oracle_mask
            )
            overlap = (sel_mask & oracle_mask).sum(dim=-1).to(torch.float32)
            oracle_cnt = oracle_mask.sum(dim=-1).clamp_min(1).to(torch.float32)
            cand_rec = overlap / oracle_cnt
        else:
            cand_rec = torch.zeros((b, tq_c), dtype=torch.float32, device=effective_mask.device)

        kl_sum_t, active_cnt = compute_indexer_kl_loss(indexer_scores, teacher_fp32, effective_mask)
        kl_sum_val = float(kl_sum_t.detach().item())

        # Move compact 2D [B, Tq_c] tensors off device before boolean indexing (XPU safety rule)
        if valid_queries.device.type != "cpu":
            valid_queries = valid_queries.detach().cpu()
            num_valid = num_valid.detach().cpu()
            eff_tok = eff_tok.detach().cpu()
            mass_rec = mass_rec.detach().cpu()
            cand_rec = cand_rec.detach().cpu()

        if not valid_queries.any():
            return

        vq = valid_queries
        m_all = mass_rec[vq]
        e_all = eff_tok[vq]
        nv_all = num_valid[vq]
        c_all = cand_rec[vq]

        stats = self._layers.setdefault(layer_idx, _SparseLayerStats())
        stats.query_count += int(m_all.numel())
        stats.active_kl_count += active_cnt
        stats.kl_sum += kl_sum_val
        stats.mass_recall_sum += float(m_all.sum().item())
        stats.effective_tokens_sum += float(e_all.sum().item())

        cur_min = int(e_all.min().item())
        cur_max = int(e_all.max().item())
        stats.effective_tokens_min = (
            cur_min if stats.effective_tokens_min is None else min(stats.effective_tokens_min, cur_min)
        )
        stats.effective_tokens_max = (
            cur_max if stats.effective_tokens_max is None else max(stats.effective_tokens_max, cur_max)
        )

        elig = nv_all >= self.token_budget
        if elig.any():
            m_el = m_all[elig]
            c_el = c_all[elig]
            e_el = e_all[elig]
            stats.eligible_count += int(m_el.numel())
            stats.mass_recall_eligible_sum += float(m_el.sum().item())
            stats.candidate_recall_eligible_sum += float(c_el.sum().item())
            stats.effective_tokens_eligible_sum += float(e_el.sum().item())
            if self.collect_quantiles:
                stats.elig_mass_chunks.append(m_el.numpy().astype(np.float32, copy=False))
                stats.elig_cand_chunks.append(c_el.numpy().astype(np.float32, copy=False))

    def summary(self) -> dict[str, Any]:
        per_layer: dict[str, Any] = {}
        tot_q = 0
        tot_el = 0
        tot_kl_cnt = 0
        tot_kl = 0.0
        tot_mr = 0.0
        tot_mr_el = 0.0
        tot_cr_el = 0.0
        tot_eff = 0.0
        tot_eff_el = 0.0
        g_min: int | None = None
        g_max: int | None = None
        all_mass_el: list[np.ndarray] = []
        all_cand_el: list[np.ndarray] = []

        for l_idx in sorted(self._layers):
            s = self._layers[l_idx]
            if s.query_count == 0:
                continue
            tot_q += s.query_count
            tot_el += s.eligible_count
            tot_kl_cnt += s.active_kl_count
            tot_kl += s.kl_sum
            tot_mr += s.mass_recall_sum
            tot_mr_el += s.mass_recall_eligible_sum
            tot_cr_el += s.candidate_recall_eligible_sum
            tot_eff += s.effective_tokens_sum
            tot_eff_el += s.effective_tokens_eligible_sum
            if s.effective_tokens_min is not None:
                g_min = s.effective_tokens_min if g_min is None else min(g_min, s.effective_tokens_min)
            if s.effective_tokens_max is not None:
                g_max = s.effective_tokens_max if g_max is None else max(g_max, s.effective_tokens_max)

            m_p05: float | None = None
            c_p05: float | None = None
            if self.collect_quantiles and s.elig_mass_chunks:
                m_vec = np.concatenate(s.elig_mass_chunks)
                c_vec = np.concatenate(s.elig_cand_chunks)
                m_p05 = float(np.percentile(m_vec, 5))
                c_p05 = float(np.percentile(c_vec, 5))
                all_mass_el.append(m_vec)
                all_cand_el.append(c_vec)

            per_layer[str(l_idx)] = {
                "query_count": s.query_count,
                "eligible_count": s.eligible_count,
                "active_kl_count": s.active_kl_count,
                "kl_mean": (s.kl_sum / s.active_kl_count) if s.active_kl_count > 0 else None,
                "mass_recall_all_mean": s.mass_recall_sum / s.query_count,
                "mass_recall_eligible_mean": (
                    s.mass_recall_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
                ),
                "mass_recall_eligible_p05": m_p05,
                "candidate_recall_eligible_mean": (
                    s.candidate_recall_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
                ),
                "candidate_recall_eligible_p05": c_p05,
                "effective_tokens_mean": s.effective_tokens_sum / s.query_count,
                "effective_tokens_eligible_mean": (
                    s.effective_tokens_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
                ),
                "effective_tokens_min": s.effective_tokens_min,
                "effective_tokens_max": s.effective_tokens_max,
            }

        global_dict: dict[str, Any] | None = None
        if tot_q > 0:
            gm_p05 = (
                float(np.percentile(np.concatenate(all_mass_el), 5))
                if self.collect_quantiles and all_mass_el
                else None
            )
            gc_p05 = (
                float(np.percentile(np.concatenate(all_cand_el), 5))
                if self.collect_quantiles and all_cand_el
                else None
            )
            global_dict = {
                "query_count": tot_q,
                "eligible_count": tot_el,
                "active_kl_count": tot_kl_cnt,
                "kl_mean": (tot_kl / tot_kl_cnt) if tot_kl_cnt > 0 else None,
                "mass_recall_all_mean": tot_mr / tot_q,
                "mass_recall_eligible_mean": (tot_mr_el / tot_el) if tot_el > 0 else None,
                "mass_recall_eligible_p05": gm_p05,
                "candidate_recall_eligible_mean": (tot_cr_el / tot_el) if tot_el > 0 else None,
                "candidate_recall_eligible_p05": gc_p05,
                "effective_tokens_mean": tot_eff / tot_q,
                "effective_tokens_eligible_mean": (tot_eff_el / tot_el) if tot_el > 0 else None,
                "effective_tokens_min": g_min,
                "effective_tokens_max": g_max,
            }
        return {"token_budget": self.token_budget, "global": global_dict, "layers": per_layer}


class IndexedSparseAttentionBackend:
    """Adapter backend executing causal r=1 Top-K attention using trained TokenIndexers.

    Uses PyTorch dense-mask sparse attention math (AGENTS.md Section 3.3 reference correctness;
    does NOT omit compute).
    """

    def __init__(
        self,
        indexer_bank: IndexerBank,
        token_budget: int,
        *,
        diagnostics: SparseEvalDiagnostics | None = None,
        return_selected_positions: bool = False,
        record_last_scores: bool = False,
    ) -> None:
        self.indexer_bank = indexer_bank
        self.token_budget = int(token_budget)
        self.diagnostics = diagnostics
        self.return_selected_positions = return_selected_positions
        self.record_last_scores = record_last_scores
        self.last_scores: dict[int, torch.Tensor] = {}
        self.last_selected_positions: dict[int, torch.LongTensor] = {}

    @torch.no_grad()
    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        if not self.indexer_bank.has_layer(inputs.layer_idx):
            return dense_attention_reference(
                inputs, query_chunk_size=query_chunk_size, observer=observer
            )
        if inputs.hidden_states is None:
            raise ValueError("IndexedSparseAttentionBackend requires inputs.hidden_states.")

        layer_idx = int(inputs.layer_idx)
        layer_indexer = self.indexer_bank.get_layer(layer_idx)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, tk, _dk = inputs.key.shape
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv

        logical_causal = (
            (inputs.query_positions[:, :, None] >= 0)
            & (inputs.key_positions[:, None, :] >= 0)
            & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        )
        effective_mask = inputs.valid_mask & logical_causal

        # Project new Indexer keys and resolve full [B, Hk, Tk, d_idx] sequence
        if inputs.indexer_state is not None:
            if not isinstance(inputs.indexer_state, IndexerKVCache):
                raise TypeError(f"Expected IndexerKVCache, got {type(inputs.indexer_state)}")
            if tq == tk:
                k_new = layer_indexer.project_k(inputs.hidden_states, inputs.key_positions)
            else:
                k_new = layer_indexer.project_k(inputs.hidden_states, inputs.query_positions)
            k_idx_all = inputs.indexer_state.update(layer_idx, k_new, expected_tk=tk)
        else:
            if inputs.hidden_states.shape[1] != tk:
                raise ValueError(
                    f"hidden_states length {inputs.hidden_states.shape[1]} != Tk {tk} without indexer_state"
                )
            k_idx_all = layer_indexer.project_k(inputs.hidden_states, inputs.key_positions)

        k_rep = repeat_kv(inputs.key, n_rep)
        v_rep = repeat_kv(inputs.value, n_rep)
        k_rep_t = k_rep.transpose(2, 3)

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (start, min(start + query_chunk_size, tq))
                for start in range(0, tq, query_chunk_size)
            ]

        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)
        attn_chunks: list[torch.Tensor] | None = [] if inputs.return_attn_probs else None
        score_chunks: list[torch.Tensor] | None = [] if self.record_last_scores else None
        pos_chunks: list[torch.Tensor] | None = [] if self.return_selected_positions else None

        for start, end in chunk_bounds:
            q_chunk = inputs.query[:, :, start:end, :]
            h_chunk = inputs.hidden_states[:, start:end, :]
            q_pos_chunk = inputs.query_positions[:, start:end]
            mask_chunk = effective_mask[:, start:end, :]

            idx_scores = layer_indexer.score_chunk(h_chunk, q_pos_chunk, k_idx_all)
            sel_mask, sel_pos = select_topk_tokens_from_scores(
                idx_scores,
                inputs.key_positions,
                mask_chunk,
                self.token_budget,
                return_positions=self.return_selected_positions,
            )

            scores = torch.matmul(q_chunk, k_rep_t) * inputs.scaling
            sparse_scores_fp32 = scores.to(torch.float32).masked_fill(
                ~sel_mask[:, None, :, :], float("-inf")
            )
            has_sel = sel_mask[:, None, :, :].any(dim=-1, keepdim=True)
            out_probs_fp32 = torch.softmax(sparse_scores_fp32, dim=-1)
            out_probs_fp32 = torch.where(has_sel, out_probs_fp32, torch.zeros_like(out_probs_fp32))

            if observer is not None:
                observer.on_attention_chunk(
                    layer_idx, q_pos_chunk, inputs.key_positions, out_probs_fp32, sel_mask
                )

            if self.diagnostics is not None:
                dense_scores_fp32 = scores.to(torch.float32).masked_fill(
                    ~mask_chunk[:, None, :, :], float("-inf")
                )
                has_valid = mask_chunk[:, None, :, :].any(dim=-1, keepdim=True)
                dense_probs_fp32 = torch.softmax(dense_scores_fp32, dim=-1)
                dense_probs_fp32 = torch.where(
                    has_valid, dense_probs_fp32, torch.zeros_like(dense_probs_fp32)
                )
                teacher_a = dense_probs_fp32.mean(dim=1)
                self.diagnostics.record_chunk(
                    layer_idx, idx_scores, teacher_a, mask_chunk, sel_mask
                )

            if score_chunks is not None:
                score_chunks.append(idx_scores.detach().cpu())
            if pos_chunks is not None and sel_pos is not None:
                pos_chunks.append(sel_pos)

            probs = out_probs_fp32.to(inputs.query.dtype)
            if inputs.training and inputs.dropout_p > 0.0:
                probs = F.dropout(probs, p=inputs.dropout_p, training=True)

            out_full[:, :, start:end, :] = torch.matmul(probs, v_rep)
            if attn_chunks is not None:
                attn_chunks.append(probs)

        if score_chunks is not None:
            self.last_scores[layer_idx] = torch.cat(score_chunks, dim=1)
        selected_positions = torch.cat(pos_chunks, dim=1) if pos_chunks is not None else None
        if selected_positions is not None and self.record_last_scores:
            self.last_selected_positions[layer_idx] = selected_positions.detach().cpu()

        return AttentionOutput(
            output=out_full,
            selected_positions=selected_positions,
            diagnostics={"attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks is not None else None},
        )
