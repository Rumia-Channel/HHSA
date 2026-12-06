"""Group-aware CSA2 hierarchical KL distillation trainer for deep candidate sharing."""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from hhsa.adapters.base import BaseModelAdapter
from hhsa.training.host_loading import load_host_backbone
from hhsa.cache.candidate_cache import CandidateCache, CandidatePoolEntry
from hhsa.core.compressor import aggregate_teacher_to_blocks, compress_keys_to_blocks
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalEvalDiagnostics,
    HierarchicalSparseAttentionBackend,
    apply_mandatory_sink_priority,
    build_layer_search_schedule,
    extract_candidate_pool_from_mask,
    map_candidate_pool_to_block_slots,
)
from hhsa.core.indexer import IndexerBank, TokenIndexer, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.core.selector import select_topk_blocks_from_scores
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_document_nll
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv
from hhsa.training.distillation import (
    CHECKPOINT_ARTIFACT_NAMES,
    TRAINER_STATE_FILENAME,
    _append_jsonl,
    _cosine_warmup_lr_multiplier,
    _select_screen_docs,
    build_train_token_windows,
    build_trainer_state,
    compute_backbone_fingerprint,
    fingerprint_token_windows,
    resolve_resume_inputs,
    restore_pending_gradients,
    restore_rng_state,
    save_trainer_state,
    strict_resume_batch_index,
    validate_strict_resume_state,
)
from hhsa.utils.batch_tuner import probe_optimal_batch_size
from hhsa.utils.device import (
    empty_cache,
    get_device,
    get_environment_info,
    is_wddm_display_gpu,
    max_memory_allocated,
    max_memory_reserved,
    parse_batch_size_arg,
    reset_peak_memory_stats,
    set_seed,
    synchronize,
)
from hhsa.utils.run_log import checkpoint_artifacts, make_run_record, save_json, save_run_manifest


@dataclass
class _GroupDistillState:
    leader_layer: int
    group_id: int
    leader_hidden: torch.Tensor
    leader_q_pos: torch.LongTensor
    leader_k_pos: torch.LongTensor
    leader_eff_mask: torch.BoolTensor
    leader_blk_elig: torch.BoolTensor
    leader_teacher: torch.Tensor
    group_agg: torch.Tensor
    leader_blk_pos: torch.LongTensor
    leader_token_to_block: torch.LongTensor | None
    leader_blk_seg_ids: torch.LongTensor | None
    leader_is_contig: bool
    group_count: int = 1


def _normalize_masked_teacher(raw: torch.Tensor, valid_mask: torch.BoolTensor) -> torch.Tensor:
    masked = raw.to(torch.float32).masked_fill(~valid_mask, 0.0)
    sums = masked.sum(dim=-1, keepdim=True)
    return torch.where(sums > 0.0, masked / sums.clamp_min(1e-12), torch.zeros_like(masked))


class HierarchicalDistillationBackend:
    """Frozen-backbone group-aware CSA2 distillation backend.

    Group leaders (`mode == "full"`) are distilled against a convex combination of their
    own layer teacher and the normalized group-envelope teacher pooled across all layers in
    their candidate-sharing group (`T_leader = alpha * T_self + (1 - alpha) * T_group_env`).
    Followers (`mode == "reindex"`) can optionally distill conditioned on the leader's
    actual `CandidatePool` (`follower_train_on_pool=True`).
    """

    def __init__(
        self,
        indexer_bank: IndexerBank,
        config: HierarchicalConfig,
        *,
        leader_self_weight: float = 0.25,
        group_teacher_reduce: str = "max",
        follower_train_on_pool: bool = False,
        grad_accum_steps: int = 1,
        backward_enabled: bool = True,
        teacher_pool: str | None = None,
    ) -> None:
        config.validate()
        alpha = float(leader_self_weight)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"leader_self_weight must be in [0, 1], got {leader_self_weight}")
        if group_teacher_reduce not in ("max", "mean"):
            raise ValueError(
                f"group_teacher_reduce must be 'max' or 'mean', got {group_teacher_reduce!r}"
            )
        self.indexer_bank = indexer_bank
        self.config = config
        self.leader_self_weight = alpha
        self.group_teacher_reduce = str(group_teacher_reduce)
        self.follower_train_on_pool = bool(follower_train_on_pool)
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.backward_enabled = backward_enabled
        self.teacher_pool = str(teacher_pool or indexer_bank.config.teacher_pool)
        self.schedule = build_layer_search_schedule(
            indexer_bank.layer_indices,
            group_size=config.group_size,
            warmup_full_layers=config.warmup_full_layers,
            follower_to_leader=config.follower_to_leader,
        )
        self._cand_cache = CandidateCache()
        self._group_states: dict[int, _GroupDistillState] = {}
        self.last_layer_kl: dict[int, float] = {}
        self.last_layer_active_counts: dict[int, int] = {}

    def reset_step_stats(self) -> None:
        self.last_layer_kl.clear()
        self.last_layer_active_counts.clear()
        self._group_states.clear()
        self._cand_cache.clear()

    def _distill_layer_full(
        self,
        *,
        layer_idx: int,
        layer_indexer: TokenIndexer,
        hidden: torch.Tensor,
        q_pos: torch.LongTensor,
        k_pos: torch.LongTensor,
        effective_mask: torch.BoolTensor,
        teacher_full: torch.Tensor,
        blk_elig_full: torch.BoolTensor,
        chunk_bounds: list[tuple[int, int]],
    ) -> None:
        r = int(self.indexer_bank.config.block_size)
        with torch.enable_grad():
            h_det = hidden.detach()
            if r == 1:
                k_full = layer_indexer.project_k(h_det, k_pos)
                total_active = int((effective_mask.sum(dim=-1) >= 2).sum().item())
                has_blocks = True
            else:
                raw_k = layer_indexer.project_k_raw(h_det)
                comp = compress_keys_to_blocks(
                    raw_k,
                    q_pos,
                    k_pos,
                    effective_mask,
                    r,
                    k_norm=layer_indexer.k_norm,
                    rope_theta=layer_indexer.config.rope_theta,
                    rotary_dim=layer_indexer.config.rotary_dim,
                    pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
                    rms_norm_eps=layer_indexer.config.rms_norm_eps,
                )
                k_full = comp.block_keys
                total_active = int((comp.block_eligible_mask.sum(dim=-1) >= 2).sum().item())
                has_blocks = comp.num_blocks > 0

            loss_scale = 1.0 / (max(1, total_active) * self.grad_accum_steps)
            if has_blocks and self.backward_enabled and k_full.requires_grad:
                k_leaf = k_full.detach().requires_grad_(True)
            else:
                k_leaf = k_full

            layer_kl_sum = 0.0
            layer_active_cnt = 0
            if has_blocks:
                for start, end in chunk_bounds:
                    q_pos_c = q_pos[:, start:end]
                    t_c = teacher_full[:, start:end, :]
                    mask_c = blk_elig_full[:, start:end, :]
                    idx_scores = layer_indexer.score_chunk(h_det[:, start:end, :], q_pos_c, k_leaf)
                    kl_sum, active_cnt = compute_indexer_kl_loss(idx_scores, t_c, mask_c)
                    layer_kl_sum += float(kl_sum.detach().item())
                    layer_active_cnt += active_cnt
                    if self.backward_enabled and active_cnt > 0:
                        (kl_sum * loss_scale).backward()

                if (
                    self.backward_enabled
                    and k_full.requires_grad
                    and k_leaf.grad is not None
                ):
                    k_full.backward(k_leaf.grad)

        self.last_layer_kl[layer_idx] = (
            layer_kl_sum / layer_active_cnt if layer_active_cnt > 0 else 0.0
        )
        self.last_layer_active_counts[layer_idx] = layer_active_cnt

    def _distill_layer_on_pool(
        self,
        *,
        layer_idx: int,
        layer_indexer: TokenIndexer,
        hidden: torch.Tensor,
        q_pos: torch.LongTensor,
        k_pos: torch.LongTensor,
        effective_mask: torch.BoolTensor,
        teacher_full: torch.Tensor,
        blk_elig_full: torch.BoolTensor,
        blk_pos: torch.LongTensor,
        blk_seg_ids: torch.LongTensor | None,
        is_contig: bool,
        q_doc_ids: torch.LongTensor | None,
        group_id: int,
        request_id: str,
        release_group: bool,
        chunk_bounds: list[tuple[int, int]],
    ) -> None:
        r = int(self.indexer_bank.config.block_size)
        chunk_plans: list[tuple[int, int, bool, torch.LongTensor | None, torch.BoolTensor]] = []
        total_active = 0
        for start, end in chunk_bounds:
            q_pos_c = q_pos[:, start:end]
            q_doc_c = q_doc_ids[:, start:end] if q_doc_ids is not None else None
            entry = self._cand_cache.get_chunk(
                request_id=request_id,
                group_id=group_id,
                chunk_start=start,
                chunk_end=end,
                query_positions=q_pos_c,
                query_doc_ids=q_doc_c,
                release=release_group,
            )
            elig_c = blk_elig_full[:, start:end, :]
            if entry.is_full_pool:
                total_active += int((elig_c.sum(dim=-1) >= 2).sum().item())
                chunk_plans.append((start, end, True, None, elig_c))
            else:
                cand_slot_idx, cand_elig, _ = map_candidate_pool_to_block_slots(
                    entry.block_positions,
                    entry.block_doc_ids,
                    blk_pos,
                    blk_seg_ids,
                    elig_c,
                    block_size=r,
                    is_contiguous_blocks=is_contig,
                )
                total_active += int((cand_elig.sum(dim=-1) >= 2).sum().item())
                chunk_plans.append((start, end, False, cand_slot_idx, cand_elig))

        with torch.enable_grad():
            h_det = hidden.detach()
            if r == 1:
                k_full = layer_indexer.project_k(h_det, k_pos)
                has_blocks = True
            else:
                raw_k = layer_indexer.project_k_raw(h_det)
                comp = compress_keys_to_blocks(
                    raw_k,
                    q_pos,
                    k_pos,
                    effective_mask,
                    r,
                    k_norm=layer_indexer.k_norm,
                    rope_theta=layer_indexer.config.rope_theta,
                    rotary_dim=layer_indexer.config.rotary_dim,
                    pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
                    rms_norm_eps=layer_indexer.config.rms_norm_eps,
                )
                k_full = comp.block_keys
                has_blocks = comp.num_blocks > 0

            loss_scale = 1.0 / (max(1, total_active) * self.grad_accum_steps)
            if has_blocks and self.backward_enabled and k_full.requires_grad:
                k_leaf = k_full.detach().requires_grad_(True)
            else:
                k_leaf = k_full

            layer_kl_sum = 0.0
            layer_active_cnt = 0
            if has_blocks:
                for start, end, is_full_pool, cand_slot_idx, mask_c in chunk_plans:
                    q_pos_c = q_pos[:, start:end]
                    t_c = teacher_full[:, start:end, :]
                    h_c = h_det[:, start:end, :]
                    if is_full_pool or cand_slot_idx is None:
                        idx_scores = layer_indexer.score_chunk(h_c, q_pos_c, k_leaf)
                        target_c = t_c
                    else:
                        idx_scores = layer_indexer.score_candidates(h_c, q_pos_c, k_leaf, cand_slot_idx)
                        target_c = torch.gather(t_c, dim=-1, index=cand_slot_idx.clamp_min(0))
                    kl_sum, active_cnt = compute_indexer_kl_loss(idx_scores, target_c, mask_c)
                    layer_kl_sum += float(kl_sum.detach().item())
                    layer_active_cnt += active_cnt
                    if self.backward_enabled and active_cnt > 0:
                        (kl_sum * loss_scale).backward()

                if (
                    self.backward_enabled
                    and k_full.requires_grad
                    and k_leaf.grad is not None
                ):
                    k_full.backward(k_leaf.grad)

        self.last_layer_kl[layer_idx] = (
            layer_kl_sum / layer_active_cnt if layer_active_cnt > 0 else 0.0
        )
        self.last_layer_active_counts[layer_idx] = layer_active_cnt

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        layer_idx = int(inputs.layer_idx)
        if not self.indexer_bank.has_layer(layer_idx):
            return dense_attention_reference(
                inputs, query_chunk_size=query_chunk_size, observer=observer
            )
        if inputs.hidden_states is None:
            raise ValueError("HierarchicalDistillationBackend requires inputs.hidden_states.")
        if inputs.hidden_states.shape[1] != inputs.key.shape[2]:
            raise ValueError(
                f"Hierarchical distillation requires Tq==Tk (hidden {inputs.hidden_states.shape[1]} != Tk {inputs.key.shape[2]})"
            )

        sparse_layers = self.indexer_bank.layer_indices
        if sparse_layers and layer_idx == sparse_layers[0]:
            self._group_states.clear()
            self._cand_cache.clear()

        plan = self.schedule[layer_idx]
        layer_indexer = self.indexer_bank.get_layer(layer_idx)
        r = int(self.indexer_bank.config.block_size)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, tk, _dk = inputs.key.shape
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv
        request_id = str(inputs.request_id) if inputs.request_id else "distill"

        logical_causal = (
            (inputs.query_positions[:, :, None] >= 0)
            & (inputs.key_positions[:, None, :] >= 0)
            & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        )
        effective_mask = inputs.valid_mask & logical_causal

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (start, min(start + query_chunk_size, tq))
                for start in range(0, tq, query_chunk_size)
            ]

        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)
        attn_chunks: list[torch.Tensor] | None = [] if inputs.return_attn_probs else None

        with torch.no_grad():
            k_rep = repeat_kv(inputs.key, n_rep)
            v_rep = repeat_kv(inputs.value, n_rep)
            k_rep_t = k_rep.transpose(2, 3)

            if r == 1:
                n_blk = tk
                blk_pos = inputs.key_positions
                blk_elig_full = effective_mask
                tok_to_blk: torch.LongTensor | None = None
                blk_seg_ids: torch.LongTensor | None = None
                is_contig = True
                blk_keys_ng = (
                    layer_indexer.project_k(inputs.hidden_states, inputs.key_positions)
                    if (self.follower_train_on_pool and plan.mode == "full" and not plan.is_last_in_group)
                    else None
                )
            else:
                raw_k_ng = layer_indexer.project_k_raw(inputs.hidden_states)
                comp_ng = compress_keys_to_blocks(
                    raw_k_ng,
                    inputs.query_positions,
                    inputs.key_positions,
                    effective_mask,
                    r,
                    k_norm=layer_indexer.k_norm,
                    rope_theta=layer_indexer.config.rope_theta,
                    rotary_dim=layer_indexer.config.rotary_dim,
                    pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
                    rms_norm_eps=layer_indexer.config.rms_norm_eps,
                )
                n_blk = comp_ng.num_blocks
                blk_pos = comp_ng.block_positions
                blk_elig_full = comp_ng.block_eligible_mask
                tok_to_blk = comp_ng.token_to_block
                blk_seg_ids = comp_ng.block_segment_ids
                is_contig = comp_ng.is_contiguous_blocks
                blk_keys_ng = (
                    comp_ng.block_keys
                    if (self.follower_train_on_pool and plan.mode == "full" and not plan.is_last_in_group)
                    else None
                )
                k_blk_all = torch.div(inputs.key_positions, r, rounding_mode="floor")

            teacher_full = torch.zeros(
                (b, tq, n_blk), dtype=torch.float32, device=inputs.query.device
            )
            for start, end in chunk_bounds:
                q_chunk = inputs.query[:, :, start:end, :]
                q_pos_c = inputs.query_positions[:, start:end]
                mask_c = effective_mask[:, start:end, :]

                scores = torch.matmul(q_chunk, k_rep_t) * inputs.scaling
                dense_scores_fp32 = scores.to(torch.float32).masked_fill(
                    ~mask_c[:, None, :, :], float("-inf")
                )
                has_valid = mask_c[:, None, :, :].any(dim=-1, keepdim=True)
                dense_probs_fp32 = torch.softmax(dense_scores_fp32, dim=-1)
                dense_probs_fp32 = torch.where(
                    has_valid, dense_probs_fp32, torch.zeros_like(dense_probs_fp32)
                )
                teacher_a = dense_probs_fp32.mean(dim=1)  # [B, Tq_c, Tk]

                if observer is not None:
                    observer.on_attention_chunk(
                        layer_idx, q_pos_c, inputs.key_positions, dense_probs_fp32, mask_c
                    )
                probs = dense_probs_fp32.to(inputs.query.dtype)
                out_full[:, :, start:end, :] = torch.matmul(probs, v_rep)
                if attn_chunks is not None:
                    attn_chunks.append(probs)

                if r == 1:
                    teacher_c = _normalize_masked_teacher(teacher_a, mask_c)
                else:
                    if n_blk > 0:
                        q_blk_c = torch.div(q_pos_c, r, rounding_mode="floor")
                        comp_valid_c = mask_c & (k_blk_all[:, None, :] < q_blk_c[:, :, None])
                        blk_elig_c = blk_elig_full[:, start:end, :]
                        assert tok_to_blk is not None
                        teacher_c = aggregate_teacher_to_blocks(
                            teacher_a,
                            comp_valid_c,
                            tok_to_blk,
                            n_blk,
                            blk_elig_c,
                            block_size=r,
                            is_contiguous=is_contig,
                            mode=self.teacher_pool,
                        )
                    else:
                        teacher_c = teacher_full[:, start:end, :]
                teacher_full[:, start:end, :] = teacher_c

                if self.follower_train_on_pool and plan.mode == "full" and not plan.is_last_in_group:
                    if start == 0:
                        self._cand_cache.release_group(request_id, plan.group_id)
                    assert blk_keys_ng is not None
                    blk_elig_c = blk_elig_full[:, start:end, :]
                    q_doc_c = inputs.doc_ids[:, start:end] if inputs.doc_ids is not None else None
                    if n_blk > 0:
                        idx_scores_ng = layer_indexer.score_chunk(
                            inputs.hidden_states[:, start:end, :], q_pos_c, blk_keys_ng
                        )
                    else:
                        idx_scores_ng = torch.empty(
                            (b, end - start, 0), dtype=torch.float32, device=inputs.query.device
                        )
                    pool_scores = apply_mandatory_sink_priority(
                        idx_scores_ng,
                        blk_pos,
                        blk_elig_c,
                        block_size=r,
                        mandatory_sink_blocks=self.config.mandatory_sink_blocks,
                    )
                    _, pool_blocks_mask, _ = select_topk_blocks_from_scores(
                        pool_scores,
                        blk_pos,
                        blk_elig_c,
                        q_pos_c,
                        inputs.key_positions,
                        mask_c,
                        tok_to_blk if tok_to_blk is not None else inputs.key_positions,
                        self.config.candidate_budget,
                        r,
                        is_contiguous_blocks=is_contig,
                        return_positions=False,
                    )
                    is_full_pool = bool(pool_blocks_mask.equal(blk_elig_c))
                    cand_pos_c, cand_seg_c = extract_candidate_pool_from_mask(
                        pool_blocks_mask, blk_pos, blk_seg_ids
                    )
                    self._cand_cache.put_chunk(
                        CandidatePoolEntry(
                            request_id=request_id,
                            group_id=plan.group_id,
                            leader_layer=plan.leader_layer,
                            chunk_start=start,
                            chunk_end=end,
                            block_size=r,
                            candidate_budget=self.config.candidate_budget,
                            is_full_pool=is_full_pool,
                            block_positions=cand_pos_c,
                            block_doc_ids=cand_seg_c,
                            query_positions=q_pos_c,
                            query_doc_ids=q_doc_c,
                        )
                    )

        if plan.mode == "full" and plan.is_last_in_group:
            self._distill_layer_full(
                layer_idx=layer_idx,
                layer_indexer=layer_indexer,
                hidden=inputs.hidden_states,
                q_pos=inputs.query_positions,
                k_pos=inputs.key_positions,
                effective_mask=effective_mask,
                teacher_full=teacher_full,
                blk_elig_full=blk_elig_full,
                chunk_bounds=chunk_bounds,
            )
        elif plan.mode == "full" and not plan.is_last_in_group:
            self._group_states[plan.group_id] = _GroupDistillState(
                leader_layer=layer_idx,
                group_id=plan.group_id,
                leader_hidden=inputs.hidden_states.detach(),
                leader_q_pos=inputs.query_positions.detach(),
                leader_k_pos=inputs.key_positions.detach(),
                leader_eff_mask=effective_mask.detach(),
                leader_blk_elig=blk_elig_full.detach(),
                leader_teacher=teacher_full.detach(),
                group_agg=teacher_full.detach().clone(),
                leader_blk_pos=blk_pos.detach(),
                leader_token_to_block=tok_to_blk.detach() if tok_to_blk is not None else None,
                leader_blk_seg_ids=blk_seg_ids.detach() if blk_seg_ids is not None else None,
                leader_is_contig=is_contig,
                group_count=1,
            )
        else:
            st = self._group_states.get(plan.group_id)
            if st is None:
                raise RuntimeError(
                    f"Missing group state for group_id={plan.group_id} at follower layer {layer_idx}"
                )
            with torch.no_grad():
                if teacher_full.shape == st.group_agg.shape:
                    if self.group_teacher_reduce == "max":
                        st.group_agg = torch.maximum(st.group_agg, teacher_full)
                    else:
                        st.group_agg = st.group_agg + teacher_full
                st.group_count += 1

            if self.follower_train_on_pool:
                self._distill_layer_on_pool(
                    layer_idx=layer_idx,
                    layer_indexer=layer_indexer,
                    hidden=inputs.hidden_states,
                    q_pos=inputs.query_positions,
                    k_pos=inputs.key_positions,
                    effective_mask=effective_mask,
                    teacher_full=teacher_full,
                    blk_elig_full=blk_elig_full,
                    blk_pos=blk_pos,
                    blk_seg_ids=blk_seg_ids,
                    is_contig=is_contig,
                    q_doc_ids=inputs.doc_ids,
                    group_id=plan.group_id,
                    request_id=request_id,
                    release_group=plan.is_last_in_group,
                    chunk_bounds=chunk_bounds,
                )
            else:
                self._distill_layer_full(
                    layer_idx=layer_idx,
                    layer_indexer=layer_indexer,
                    hidden=inputs.hidden_states,
                    q_pos=inputs.query_positions,
                    k_pos=inputs.key_positions,
                    effective_mask=effective_mask,
                    teacher_full=teacher_full,
                    blk_elig_full=blk_elig_full,
                    chunk_bounds=chunk_bounds,
                )

            if plan.is_last_in_group:
                st = self._group_states.pop(plan.group_id)
                self._cand_cache.release_group(request_id, plan.group_id)
                with torch.no_grad():
                    if self.leader_self_weight >= 1.0:
                        t_leader = st.leader_teacher
                    else:
                        t_env = _normalize_masked_teacher(st.group_agg, st.leader_blk_elig)
                        if self.leader_self_weight <= 0.0:
                            t_leader = t_env
                        else:
                            t_leader = (
                                self.leader_self_weight * st.leader_teacher
                                + (1.0 - self.leader_self_weight) * t_env
                            )
                lead_indexer = self.indexer_bank.get_layer(st.leader_layer)
                lead_tq = st.leader_hidden.shape[1]
                if query_chunk_size is None or query_chunk_size <= 0 or lead_tq <= query_chunk_size:
                    lead_chunks = [(0, lead_tq)]
                else:
                    lead_chunks = [
                        (s0, min(s0 + query_chunk_size, lead_tq))
                        for s0 in range(0, lead_tq, query_chunk_size)
                    ]
                self._distill_layer_full(
                    layer_idx=st.leader_layer,
                    layer_indexer=lead_indexer,
                    hidden=st.leader_hidden,
                    q_pos=st.leader_q_pos,
                    k_pos=st.leader_k_pos,
                    effective_mask=st.leader_eff_mask,
                    teacher_full=t_leader,
                    blk_elig_full=st.leader_blk_elig,
                    chunk_bounds=lead_chunks,
                )
                del st

        return AttentionOutput(
            output=out_full,
            selected_positions=None,
            diagnostics={
                "attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks is not None else None
            },
        )


@torch.no_grad()
def _evaluate_hierarchical_val_screen(
    *,
    model: torch.nn.Module,
    adapter: BaseModelAdapter,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    hcfg: HierarchicalConfig,
    val_docs: list[dict[str, Any]],
    seq_len: int,
    lm_head_chunk_size: int,
    query_chunk_size: int,
    cooldown_s: float,
    device: torch.device,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    prev_backend = adapter.attention_backend
    was_training = indexer_bank.training
    indexer_bank.eval()
    r = int(indexer_bank.config.block_size)
    pool = str(indexer_bank.config.teacher_pool)
    diag = HierarchicalEvalDiagnostics(
        token_budget=hcfg.token_budget,
        candidate_budget=hcfg.candidate_budget,
        group_size=hcfg.group_size,
        block_size=r,
        teacher_pool=pool,
        warmup_full_layers=hcfg.warmup_full_layers,
        mandatory_sink_blocks=hcfg.mandatory_sink_blocks,
        collect_quantiles=True,
    )
    eval_backend = HierarchicalSparseAttentionBackend(
        indexer_bank=indexer_bank, config=hcfg, diagnostics=diag
    )
    adapter.set_attention_backend(eval_backend)
    adapter.set_query_chunk_size(query_chunk_size)

    from hhsa.eval.nll import compute_batch_nll, prepare_nll_batch

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    if val_docs:
        sample_ids = tokenizer.encode(val_docs[0]["text"], add_special_tokens=False)[:seq_len]

        def _probe_val(cand_b: int, qc_probe: int) -> None:
            adapter.set_query_chunk_size(qc_probe)
            ids_t, mask_t = prepare_nll_batch([sample_ids] * cand_b, device, pad_token_id=pad_id)
            with adapter.request_context(request_id=f"val:probe_b{cand_b}"):
                _ = compute_batch_nll(
                    model, ids_t, attention_mask=mask_t, lm_head_chunk_size=lm_head_chunk_size
                )

        probe = probe_optimal_batch_size(
            device=device,
            mode=f"hier_val_g{hcfg.group_size}",
            seq_len=seq_len,
            probe_fn=_probe_val,
            requested_batch_size=batch_size,
            configured_query_chunk_size=query_chunk_size,
            configured_cooldown_s=cooldown_s,
            max_items=len(val_docs),
            profile_key=f"hval_g{hcfg.group_size}_c{hcfg.candidate_budget}_{type(model).__name__}",
            cleanup_fn=lambda: (adapter.reset_state(), diag.reset()),
        )
        eff_b = max(1, probe.batch_size)
        eff_cooldown = probe.cooldown_s
        adapter.set_query_chunk_size(probe.query_chunk_size)
        diag.reset()
    else:
        eff_b = 1
        eff_cooldown = cooldown_s

    total_loss_sum = 0.0
    total_tokens = 0
    try:
        for b_start in range(0, len(val_docs), eff_b):
            b_docs = val_docs[b_start : b_start + eff_b]
            toks_list = [
                tokenizer.encode(d["text"], add_special_tokens=False)[:seq_len] for d in b_docs
            ]
            input_ids, attn_mask = prepare_nll_batch(toks_list, device, pad_token_id=pad_id)
            with adapter.request_context(request_id=f"val:b{b_start}"):
                batch_res = compute_batch_nll(
                    model,
                    input_ids,
                    attention_mask=attn_mask,
                    lm_head_chunk_size=lm_head_chunk_size,
                )
            synchronize(device)
            for nll, n_tok in batch_res:
                total_loss_sum += nll * n_tok
                total_tokens += n_tok
            cc = adapter.get_candidate_cache()
            if cc is not None:
                assert cc.memory_bytes() == 0, f"CandidateCache leaked {cc.memory_bytes()} bytes"
            if eff_cooldown > 0.0:
                time.sleep(eff_cooldown)
    finally:
        adapter.set_attention_backend(prev_backend)
        adapter.set_query_chunk_size(query_chunk_size)
        if was_training:
            indexer_bank.train()

    ds = diag.summary()
    g = ds.get("global") or {}
    reidx = ds.get("reindex_layers") or {}
    val_nll = total_loss_sum / max(1, total_tokens)
    return {
        "val_nll": val_nll,
        "val_ppl": math.exp(val_nll),
        "val_kl": g.get("kl_mean"),
        "val_mass_recall_eligible": g.get("mass_recall_eligible_mean"),
        "val_mass_recall_p05": g.get("mass_recall_eligible_p05"),
        "val_candidate_recall_eligible": g.get("candidate_recall_eligible_mean"),
        "val_pool_cr": reidx.get("pool_candidate_recall_eligible_mean"),
        "val_pool_cr_p05": reidx.get("pool_candidate_recall_eligible_p05"),
        "val_pool_mr": reidx.get("pool_mass_recall_eligible_mean"),
        "val_pool_mr_p05": reidx.get("pool_mass_recall_eligible_p05"),
        "val_scored_candidates_eligible": g.get("scored_candidates_eligible_mean"),
        "val_score_target_reduction_vs_qsa": g.get("score_target_reduction_vs_qsa"),
    }


def run_hierarchical_distillation(
    *,
    config_path: Path,
    run_id: str,
    resume_checkpoint: Path | None = None,
    resume_state: Path | None = None,
    resume_dir: Path | None = None,
    expect_checkpoint_sha256: str | None = None,
    max_opt_steps: int | None = None,
    max_tokens: int,
    seed: int,
    group_size: int = 4,
    candidate_budget: int = 2048,
    warmup_full_layers: int = 0,
    mandatory_sink_blocks: int = 1,
    leader_self_weight: float = 0.25,
    group_teacher_reduce: str = "max",
    follower_train_on_pool: bool = False,
    seq_len: int = 4096,
    lr: float = 3e-4,
    grad_accum_steps: int = 1,
    eval_every_tokens: int = 1_000_000,
    out_dir: Path | None = None,
    no_val_during_train: bool = False,
    cooldown_ms: float | None = None,
    max_vram_fraction: float | None = None,
    max_step_seconds: float | None = None,
    query_chunk_size: int | None = None,
    batch_size: int | str = "auto",
    lr_scale: bool = True,
    prefer_device: str | None = None,
    host: str | None = None,
    model_root: Path | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if max_opt_steps is not None and int(max_opt_steps) < 1:
        raise ValueError(f"max_opt_steps must be >= 1 when provided, got {max_opt_steps}")
    resume = resolve_resume_inputs(
        resume_checkpoint=resume_checkpoint,
        resume_state=resume_state,
        resume_dir=resume_dir,
        expect_checkpoint_sha256=expect_checkpoint_sha256,
    )
    if resume["indexer_path"] is None:
        raise ValueError(
            "Hierarchical distillation requires a parent Indexer checkpoint: pass resume_checkpoint, "
            "resume_state, or resume_dir"
        )
    strict_state = resume["state"]
    resume_source_path = resume["indexer_path"]

    set_seed(seed)
    device = get_device(prefer_device)
    env_info = get_environment_info(device)
    run_dir = out_dir if out_dir is not None else Path("runs/phase4_hierarchical") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    curve_path = run_dir / "train_curve.jsonl"
    if curve_path.exists() and not resume["strict"]:
        curve_path.unlink()

    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    token_budget = int(cfg["indexer"]["token_budget"])
    safety = cfg.get("gpu_safety", {})
    lm_chunk = int(cfg["eval"]["lm_head_chunk_size"])

    step_cooldown_s = (
        float(cooldown_ms) / 1000.0
        if cooldown_ms is not None
        else float(safety.get("inter_step_cooldown_ms", 0)) / 1000.0
    )
    doc_cooldown_s = (
        float(cooldown_ms) / 1000.0
        if cooldown_ms is not None
        else float(safety.get("inter_doc_cooldown_ms", 0)) / 1000.0
    )
    max_vram_frac = (
        float(max_vram_fraction)
        if max_vram_fraction is not None
        else (
            float(safety.get("max_vram_fraction", 0.75))
            if is_wddm_display_gpu(device)
            else 0.90
        )
    )
    max_step_s = (
        float(max_step_seconds)
        if max_step_seconds is not None
        else (
            float(safety.get("max_safe_step_seconds", 15.0))
            if is_wddm_display_gpu(device)
            else 120.0
        )
    )
    chunk_map = {str(k): int(v) for k, v in safety.get("chunk_sizes", {}).items()}
    qc = int(query_chunk_size) if query_chunk_size is not None else chunk_map.get(str(seq_len), 128)
    vram_total = env_info.get("vram_total_bytes")

    raw_f2l = cfg.get("hierarchical", {}).get("follower_to_leader")
    follower_to_leader = (
        {int(k): int(v) for k, v in raw_f2l.items()} if raw_f2l is not None else None
    )
    hcfg = HierarchicalConfig(
        group_size=group_size,
        candidate_budget=candidate_budget,
        token_budget=token_budget,
        release_after_group=bool(cfg.get("hierarchical", {}).get("release_after_group", True)),
        warmup_full_layers=warmup_full_layers,
        mandatory_sink_blocks=mandatory_sink_blocks,
        follower_to_leader=follower_to_leader,
    )
    hcfg.validate()

    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    host_bb = load_host_backbone(
        host_key=host,
        model_repo=model_repo,
        model_rev=model_rev,
        model_root=model_root,
        device=device,
        dtype=dtype,
        query_chunk_size=qc,
    )
    tokenizer = host_bb.tokenizer
    model = host_bb.model
    model_sha = host_bb.model_sha
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    backbone_sha_before = compute_backbone_fingerprint(model)

    indexer_bank, prev_meta = IndexerBank.load_checkpoint(
        resume_source_path, map_location=device
    )
    indexer_bank = indexer_bank.to(device=device, dtype=torch.float32)
    prev_tokens_seen = int(prev_meta.get("tokens_seen", 0))
    indexer_bank.train()
    if strict_state is not None:
        validate_strict_resume_state(
            strict_state,
            trainer="hierarchical_distillation",
            seed=seed,
            run_config={
                "seq_len": int(seq_len),
                "block_size": int(indexer_bank.config.block_size),
                "group_size": int(group_size),
                "candidate_budget": int(candidate_budget),
                "model_sha": str(model_sha),
                "grad_accum_steps": int(grad_accum_steps),
            },
        )
        prev_tokens_seen = int(strict_state["tokens_seen"]) - int(
            strict_state.get("stage_tokens_seen", 0)
        )
        if prev_tokens_seen < 0:
            raise ValueError(
                "trainer_state.pt tokens_seen is smaller than stage_tokens_seen; cannot resume"
            )

    adapter = host_bb.adapter
    distill_backend = HierarchicalDistillationBackend(
        indexer_bank,
        hcfg,
        leader_self_weight=leader_self_weight,
        group_teacher_reduce=group_teacher_reduce,
        follower_train_on_pool=follower_train_on_pool,
        grad_accum_steps=grad_accum_steps,
        backward_enabled=True,
        teacher_pool=indexer_bank.config.teacher_pool,
    )
    adapter.set_attention_backend(distill_backend)
    adapter.install(model)

    train_dir = Path(cfg.get("train_corpus", {}).get("output_dir", "data/train_corpus_v1"))
    train_jsonl = train_dir / "train.jsonl"
    windows = build_train_token_windows(train_jsonl, tokenizer, seq_len=seq_len, seed=seed)
    need_seqs = max(1, math.ceil(max_tokens / seq_len))
    if len(windows) < need_seqs:
        mult = math.ceil(need_seqs / len(windows))
        expanded: list[list[int]] = []
        for ep in range(mult):
            ep_wins = list(windows)
            random.Random(seed + 1000 + ep).shuffle(ep_wins)
            expanded.extend(ep_wins)
        train_seqs = expanded[:need_seqs]
    else:
        train_seqs = windows[:need_seqs]

    val_docs: list[dict[str, Any]] = []
    if not no_val_during_train:
        eval_cfg = cfg["eval_corpus"]
        dev_docs = load_corpus_split(Path(eval_cfg["dir"]), eval_cfg["split"])
        val_docs = _select_screen_docs(dev_docs, int(eval_cfg["screen_docs_per_domain"]), seq_len)

    optimizer = torch.optim.AdamW(
        indexer_bank.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01
    )
    optimizer.zero_grad(set_to_none=True)
    backbone_mod = model.model if hasattr(model, "model") else model

    max_train_batch = max(1, min(8, len(train_seqs) // max(1, 120 * grad_accum_steps)))
    sample_train_seq = train_seqs[0]

    def _probe_train(cand_b: int, qc_probe: int) -> None:
        adapter.set_query_chunk_size(qc_probe)
        distill_backend.reset_step_stats()
        p_ids = torch.tensor([sample_train_seq], dtype=torch.long, device=device).expand(
            cand_b, -1
        ).contiguous()
        with torch.no_grad():
            _ = backbone_mod(input_ids=p_ids, use_cache=False)
        optimizer.zero_grad(set_to_none=True)
        distill_backend.reset_step_stats()

    probe = probe_optimal_batch_size(
        device=device,
        mode=f"hier_train_g{group_size}",
        seq_len=seq_len,
        probe_fn=_probe_train,
        requested_batch_size=batch_size,
        requested_query_chunk_size=query_chunk_size,
        configured_query_chunk_size=qc,
        requested_cooldown_ms=cooldown_ms,
        configured_cooldown_s=step_cooldown_s,
        max_items=max_train_batch,
        max_batch_cap=max_train_batch,
        target_vram_fraction=min(0.80, max(0.55, max_vram_frac - 0.08)),
        max_step_seconds=max_step_s,
        profile_key=f"htrain_g{group_size}_{type(model).__name__}",
        cleanup_fn=lambda: (optimizer.zero_grad(set_to_none=True), distill_backend.reset_step_stats()),
    )
    eff_b = max(1, probe.batch_size)
    qc = probe.query_chunk_size
    step_cooldown_s = probe.cooldown_s
    if cooldown_ms is None and not is_wddm_display_gpu(device):
        doc_cooldown_s = 0.0
    adapter.set_query_chunk_size(qc)

    eff_lr = lr * min(2.0, math.sqrt(float(eff_b))) if (lr_scale and eff_b > 1) else lr
    train_batches = [
        train_seqs[i : i + eff_b] for i in range(0, len(train_seqs), eff_b)
    ]
    total_opt_steps = math.ceil(len(train_batches) / grad_accum_steps)
    warmup_steps = max(1, int(round(total_opt_steps * 0.05)))
    data_fingerprint = fingerprint_token_windows(train_seqs)

    scheduler_state = {
        "total_opt_steps": int(total_opt_steps),
        "warmup_steps": int(warmup_steps),
        "min_lr_ratio": 0.1,
        "base_lr": float(eff_lr),
    }
    if strict_state is not None:
        validate_strict_resume_state(
            strict_state,
            trainer="hierarchical_distillation",
            seed=seed,
            run_config={"batch_size": int(eff_b)},
        )
        stored_scheduler = dict(strict_state.get("scheduler") or {})
        if stored_scheduler:
            scheduler_state = {
                "total_opt_steps": int(stored_scheduler.get("total_opt_steps", total_opt_steps)),
                "warmup_steps": int(stored_scheduler.get("warmup_steps", warmup_steps)),
                "min_lr_ratio": float(stored_scheduler.get("min_lr_ratio", 0.1)),
                "base_lr": float(stored_scheduler.get("base_lr", eff_lr)),
            }
    sched_total = scheduler_state["total_opt_steps"]
    sched_warmup = scheduler_state["warmup_steps"]
    sched_min_ratio = scheduler_state["min_lr_ratio"]
    sched_base_lr = scheduler_state["base_lr"]

    batch_sizes = [len(batch) for batch in train_batches]
    if strict_state is not None:
        start_batch_index, start_sample_index = strict_resume_batch_index(strict_state, batch_sizes)
        validate_strict_resume_state(
            strict_state,
            trainer="hierarchical_distillation",
            seed=seed,
            run_config={},
            extra={"data_fingerprint": data_fingerprint},
        )
        stage_tokens_seen = int(strict_state.get("stage_tokens_seen", 0))
        opt_step = int(strict_state["opt_step"])
        tokens_seen = int(strict_state["tokens_seen"])
        if tokens_seen != prev_tokens_seen + stage_tokens_seen:
            raise ValueError(
                f"trainer_state.pt token accounting is inconsistent: tokens_seen={tokens_seen}, "
                f"parent={prev_tokens_seen}, stage={stage_tokens_seen}"
            )
        stored_extra = dict(strict_state.get("extra") or {})
        next_val_tokens = int(stored_extra.get("next_val_tokens", eval_every_tokens))
        accum_kl_vals = [float(value) for value in stored_extra.get("accum_kl_vals", [])]
        stored_best = strict_state.get("best_metric")
        best_pool_mr = float(stored_best) if stored_best is not None else -1.0
        try:
            optimizer.load_state_dict(strict_state["optimizer"])
        except (KeyError, ValueError) as exc:
            raise ValueError(
                "trainer_state.pt optimizer state is incompatible with the current IndexerBank"
            ) from exc
        optimizer.zero_grad(set_to_none=True)
        restore_pending_gradients(
            indexer_bank.named_parameters(),
            strict_state.get("pending_gradients"),
            device=device,
        )
    else:
        start_batch_index, start_sample_index = 0, 0
        stage_tokens_seen = 0
        tokens_seen = prev_tokens_seen
        opt_step = 0
        next_val_tokens = eval_every_tokens
        accum_kl_vals = []
        best_pool_mr = -1.0

    if max_opt_steps is not None and opt_step >= int(max_opt_steps):
        raise ValueError(
            f"max_opt_steps={max_opt_steps} is not greater than the resumed opt_step={opt_step}"
        )

    reset_peak_memory_stats(device)
    step_times: list[float] = []
    status = "ok"
    abort_reason: str | None = None
    last_val_metrics: dict[str, Any] | None = None

    train_manifest_path = train_dir / "manifest.yaml"
    train_dataset_sha: str | None = None
    if train_manifest_path.exists():
        with train_manifest_path.open("r", encoding="utf-8") as f:
            train_dataset_sha = yaml.safe_load(f).get("train_dataset_sha")

    run_config = {
        "model_repo": model_repo,
        "model_revision": model_rev,
        "model_sha": str(model_sha),
        "seq_len": int(seq_len),
        "grad_accum_steps": int(grad_accum_steps),
        "batch_size": int(eff_b),
        "block_size": int(indexer_bank.config.block_size),
        "group_size": int(group_size),
        "candidate_budget": int(candidate_budget),
        "warmup_full_layers": int(warmup_full_layers),
        "mandatory_sink_blocks": int(mandatory_sink_blocks),
        "leader_self_weight": float(leader_self_weight),
        "group_teacher_reduce": group_teacher_reduce,
        "follower_train_on_pool": bool(follower_train_on_pool),
        "max_tokens": int(max_tokens),
        "parent_tokens_seen": int(prev_tokens_seen),
    }

    def _cursor(batch_index: int) -> dict[str, Any]:
        clamped = max(0, min(int(batch_index), len(train_batches)))
        return {
            "kind": "batch",
            "next_batch_index": clamped,
            "next_sample_index": int(sum(batch_sizes[:clamped])),
        }

    current_lr: list[float] = [float(sched_base_lr)]
    next_batch_index = start_batch_index

    def _save_state(next_index: int) -> Path:
        state = build_trainer_state(
            trainer="hierarchical_distillation",
            run_id=run_id,
            seed=seed,
            config=run_config,
            optimizer=optimizer,
            lr=float(current_lr[0]),
            opt_step=opt_step,
            tokens_seen=tokens_seen,
            stage_tokens_seen=stage_tokens_seen,
            data_cursor=_cursor(next_index),
            indexer_checkpoint=run_dir / "indexer.pt",
            scheduler=scheduler_state,
            best_metric=best_pool_mr,
            best_metric_name="val_pool_mr",
            extra={
                "data_fingerprint": data_fingerprint,
                "next_val_tokens": int(next_val_tokens),
                "accum_kl_vals": list(accum_kl_vals),
            },
            named_parameters=indexer_bank.named_parameters(),
        )
        return save_trainer_state(run_dir / TRAINER_STATE_FILENAME, state)

    if strict_state is not None:
        restore_rng_state(strict_state["rng"])
        current_lr[0] = float(strict_state.get("lr", sched_base_lr))

    try:
        t_run_start = time.perf_counter()
        for batch_idx, batch_seqs in enumerate(train_batches):
            if batch_idx < start_batch_index:
                continue
            t_seq0 = time.perf_counter()
            input_ids = torch.tensor(batch_seqs, dtype=torch.long, device=device)
            distill_backend.reset_step_stats()

            with torch.no_grad():
                _ = backbone_mod(input_ids=input_ids, use_cache=False)

            synchronize(device)
            dt_seq = time.perf_counter() - t_seq0
            step_times.append(dt_seq)
            stage_tokens_seen += sum(len(s) for s in batch_seqs)
            tokens_seen = prev_tokens_seen + stage_tokens_seen
            next_batch_index = batch_idx + 1

            layer_kls = list(distill_backend.last_layer_kl.values())
            mean_seq_kl = float(sum(layer_kls) / max(1, len(layer_kls)))
            accum_kl_vals.append(mean_seq_kl)

            cur_alloc = max_memory_allocated(device)
            cur_resv = max_memory_reserved(device)
            if vram_total is not None and cur_alloc is not None and (cur_alloc / vram_total) > max_vram_frac:
                status = "blocked"
                abort_reason = (
                    f"VRAM guard triggered at batch {batch_idx}: {cur_alloc}/{vram_total} "
                    f"({cur_alloc / vram_total:.3f} > {max_vram_frac:.2f})"
                )
                break
            if dt_seq > max_step_s:
                status = "blocked"
                abort_reason = f"Step time guard triggered at batch {batch_idx}: {dt_seq:.2f}s > {max_step_s:.2f}s"
                break

            is_step_boundary = ((batch_idx + 1) % grad_accum_steps == 0) or (batch_idx + 1 == len(train_batches))
            if is_step_boundary:
                grad_norms: list[float] = []
                for l_idx in indexer_bank.layer_indices:
                    gn = torch.nn.utils.clip_grad_norm_(
                        indexer_bank.get_layer(l_idx).parameters(), 1.0
                    )
                    grad_norms.append(float(gn.detach().item()))

                lr_mult = _cosine_warmup_lr_multiplier(
                    opt_step, sched_total, sched_warmup, sched_min_ratio
                )
                cur_lr = sched_base_lr * lr_mult
                current_lr[0] = float(cur_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 10 == 0 or opt_step == 1 or batch_idx + 1 == len(train_batches):
                    log_row = {
                        "type": "train",
                        "step": opt_step,
                        "seqs_seen": min(len(train_seqs), (batch_idx + 1) * eff_b),
                        "batch_size": eff_b,
                        "stage_tokens_seen": stage_tokens_seen,
                        "tokens_seen": tokens_seen,
                        "train_kl_mean": float(sum(accum_kl_vals) / max(1, len(accum_kl_vals))),
                        "grad_norm_mean": float(sum(grad_norms) / max(1, len(grad_norms))),
                        "lr": cur_lr,
                        "seq_seconds": dt_seq,
                        "elapsed_seconds": time.perf_counter() - t_run_start,
                        "peak_vram_allocated_bytes": cur_alloc,
                    }
                    _append_jsonl(curve_path, log_row)
                    print(
                        f"[{run_id} B={eff_b}] step={opt_step}/{sched_total} tok={tokens_seen:,} "
                        f"(stage={stage_tokens_seen:,}) kl={log_row['train_kl_mean']:.4f} "
                        f"gn={log_row['grad_norm_mean']:.3f} lr={cur_lr:.2e} ({dt_seq:.2f}s/batch)",
                        flush=True,
                    )
                accum_kl_vals.clear()

                if max_opt_steps is not None and opt_step >= int(max_opt_steps):
                    break

            if step_cooldown_s > 0.0:
                time.sleep(step_cooldown_s)

            if val_docs and (stage_tokens_seen >= next_val_tokens or batch_idx + 1 == len(train_batches)):
                val_res = _evaluate_hierarchical_val_screen(
                    model=model,
                    adapter=adapter,
                    tokenizer=tokenizer,
                    indexer_bank=indexer_bank,
                    hcfg=hcfg,
                    val_docs=val_docs,
                    seq_len=seq_len,
                    lm_head_chunk_size=lm_chunk,
                    query_chunk_size=qc,
                    cooldown_s=doc_cooldown_s,
                    device=device,
                    batch_size=batch_size,
                )
                last_val_metrics = val_res
                _append_jsonl(
                    curve_path,
                    {
                        "type": "val",
                        "step": opt_step,
                        "stage_tokens_seen": stage_tokens_seen,
                        "tokens_seen": tokens_seen,
                        **val_res,
                    },
                )
                pcr_s = f"{val_res['val_pool_cr']:.4f}" if val_res.get("val_pool_cr") is not None else "n/a"
                pmr_s = f"{val_res['val_pool_mr']:.4f}" if val_res.get("val_pool_mr") is not None else "n/a"
                print(
                    f"[{run_id} VAL @ {tokens_seen:,}] nll={val_res['val_nll']:.4f} "
                    f"mass_rec={val_res['val_mass_recall_eligible']:.4f} "
                    f"pool_cr={pcr_s} pool_mr={pmr_s}",
                    flush=True,
                )
                val_ckpt_meta = {
                    "run_id": run_id,
                    "seed": seed,
                    "group_size": group_size,
                    "candidate_budget": candidate_budget,
                    "warmup_full_layers": warmup_full_layers,
                    "mandatory_sink_blocks": mandatory_sink_blocks,
                    "leader_self_weight": leader_self_weight,
                    "group_teacher_reduce": group_teacher_reduce,
                    "follower_train_on_pool": follower_train_on_pool,
                    "tokens_seen": tokens_seen,
                    "stage_tokens_seen": stage_tokens_seen,
                    "opt_steps": opt_step,
                    "status": "ok",
                    "backbone_sha": backbone_sha_before,
                    **val_res,
                }
                indexer_bank.save_checkpoint(run_dir / "indexer.pt", metadata=val_ckpt_meta)
                pmr = float(val_res.get("val_pool_mr") or val_res.get("val_mass_recall_eligible") or -1.0)
                if pmr > best_pool_mr:
                    best_pool_mr = pmr
                    indexer_bank.save_checkpoint(run_dir / "indexer_best.pt", metadata=val_ckpt_meta)
                _save_state(next_batch_index)
                while next_val_tokens <= stage_tokens_seen:
                    next_val_tokens += eval_every_tokens
    finally:
        distill_backend.reset_step_stats()
        adapter.uninstall(model)

    backbone_sha_after = compute_backbone_fingerprint(model)
    backbone_preserved = backbone_sha_before == backbone_sha_after
    if not backbone_preserved:
        status = "failed"
        abort_reason = "Backbone parameters changed during frozen hierarchical distillation!"

    peak_alloc = max_memory_allocated(device)
    peak_resv = max_memory_reserved(device)
    ckpt_meta = {
        "run_id": run_id,
        "seed": seed,
        "block_size": int(indexer_bank.config.block_size),
        "head_dim": int(indexer_bank.config.head_dim),
        "partial_rotary_factor": float(indexer_bank.config.partial_rotary_factor),
        "rotary_dim": indexer_bank.config.rotary_dim,
        "pre_pool_k_norm": bool(indexer_bank.config.pre_pool_k_norm),
        "teacher_pool": indexer_bank.config.teacher_pool,
        "group_size": group_size,
        "candidate_budget": candidate_budget,
        "warmup_full_layers": warmup_full_layers,
        "mandatory_sink_blocks": mandatory_sink_blocks,
        "leader_self_weight": leader_self_weight,
        "group_teacher_reduce": group_teacher_reduce,
        "follower_train_on_pool": follower_train_on_pool,
        "tokens_seen": tokens_seen,
        "stage_tokens_seen": stage_tokens_seen,
        "prev_tokens_seen": prev_tokens_seen,
        "opt_steps": opt_step,
        "status": status,
        "backbone_sha": backbone_sha_after,
    }
    indexer_bank.save_checkpoint(run_dir / "indexer.pt", metadata=ckpt_meta)
    trainer_state_path = _save_state(next_batch_index)
    ckpt_artifacts = checkpoint_artifacts(run_dir, CHECKPOINT_ARTIFACT_NAMES)
    artifact_paths = [
        str(curve_path.as_posix()),
        str((run_dir / "train_summary.json").as_posix()),
        *[entry["path"] for entry in ckpt_artifacts],
    ]

    summary = {
        "run_id": run_id,
        "checkpoint_artifacts": ckpt_artifacts,
        "checkpoint_files": ckpt_artifacts,
        "artifact_paths": artifact_paths,
        "trainer_state_path": str(trainer_state_path.as_posix()),
        "resumed_from": str(resume_source_path.as_posix()) if resume_source_path else None,
        "resumed_from_sha256": resume["resumed_from_sha256"],
        "strict_resume": bool(resume["strict"]),
        "phase": 4,
        "status": status,
        "failure_reason": abort_reason,
        "seed": seed,
        "seq_len": seq_len,
        "group_size": group_size,
        "candidate_budget": candidate_budget,
        "warmup_full_layers": warmup_full_layers,
        "mandatory_sink_blocks": mandatory_sink_blocks,
        "leader_self_weight": leader_self_weight,
        "group_teacher_reduce": group_teacher_reduce,
        "follower_train_on_pool": follower_train_on_pool,
        "lr": lr,
        "effective_lr": eff_lr,
        "batch_size": eff_b,
        "query_chunk_size": qc,
        "target_tokens": max_tokens,
        "prev_tokens_seen": prev_tokens_seen,
        "stage_tokens_seen": stage_tokens_seen,
        "tokens_seen": tokens_seen,
        "seqs_seen": len(step_times),
        "opt_steps": opt_step,
        "backbone_sha_before": backbone_sha_before,
        "backbone_sha_after": backbone_sha_after,
        "backbone_preserved": backbone_preserved,
        "avg_seq_seconds": float(sum(step_times) / max(1, len(step_times))),
        "total_train_seconds": float(sum(step_times)),
        "peak_vram_allocated_bytes": peak_alloc,
        "peak_vram_reserved_bytes": peak_resv,
        "last_val_metrics": last_val_metrics,
    }
    save_json(run_dir / "train_summary.json", summary)

    manifest = make_run_record(
        run_id=run_id,
        phase=4,
        parent_run=resume_source_path.parent.name if resume_source_path else None,
        status="passed" if status == "ok" and backbone_preserved else status,
        seed=seed,
        environment=env_info,
        model_sha=model_sha,
        tokenizer_sha=model_sha,
        dataset_sha=train_dataset_sha,
        config={
            "dtype": "bf16_backbone_fp32_indexer" if device.type in ("xpu", "cuda") else "fp32",
            "sequence_length": seq_len,
            "block_size": int(indexer_bank.config.block_size),
            "token_budget": token_budget,
            "candidate_budget": candidate_budget,
            "group_size": group_size,
            "warmup_full_layers": warmup_full_layers,
            "mandatory_sink_blocks": mandatory_sink_blocks,
            "leader_self_weight": leader_self_weight,
            "group_teacher_reduce": group_teacher_reduce,
            "follower_train_on_pool": follower_train_on_pool,
            "sparse_layers": indexer_bank.layer_indices,
            "kv_mode": "independent",
            "train_tokens": tokens_seen,
        },
        metrics={
            "nll": last_val_metrics.get("val_nll") if last_val_metrics else None,
            "ppl": last_val_metrics.get("val_ppl") if last_val_metrics else None,
            "retrieval_em": None,
            "mass_recall": last_val_metrics.get("val_mass_recall_eligible") if last_val_metrics else None,
            "candidate_recall": last_val_metrics.get("val_pool_cr") if last_val_metrics else None,
            "prefill_ms": None,
            "decode_ms_per_token": None,
            "peak_vram_bytes": peak_alloc,
            "kv_bytes_per_token": None,
        },
        failure_reason=abort_reason,
        artifact_paths=artifact_paths,
        checkpoint_files=ckpt_artifacts,
    )
    manifest["resumed_from_sha256"] = resume["resumed_from_sha256"]
    manifest["strict_resume"] = bool(resume["strict"])
    save_run_manifest(run_dir, manifest, "train_manifest.yaml")

    del model, indexer_bank
    empty_cache(device)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Group-aware CSA2 hierarchical distillation.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase4.yaml"))
    parser.add_argument("--run-id", type=str, required=True)
    resume_group = parser.add_mutually_exclusive_group(required=True)
    resume_group.add_argument(
        "--resume-checkpoint", type=Path, default=None,
        help="Weights-only warm start (legacy behaviour)",
    )
    resume_group.add_argument(
        "--resume-state", type=Path, default=None,
        help="Strict training resume from a trainer_state.pt",
    )
    resume_group.add_argument(
        "--resume-dir", type=Path, default=None,
        help="Strict resume from DIR/trainer_state.pt, or weights-only if only indexer.pt exists",
    )
    parser.add_argument("--expect-checkpoint-sha256", type=str, default=None)
    parser.add_argument("--max-opt-steps", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=2_000_000)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--eval-every-tokens", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--candidate-budget", type=int, default=2048)
    parser.add_argument("--warmup-full-layers", type=int, default=0)
    parser.add_argument("--mandatory-sink-blocks", type=int, default=1)
    parser.add_argument("--leader-self-weight", type=float, default=0.25)
    parser.add_argument("--group-teacher-reduce", choices=["max", "mean"], default="max")
    parser.add_argument("--follower-train-on-pool", action="store_true")
    parser.add_argument("--no-val-during-train", action="store_true")
    parser.add_argument("--cooldown-ms", type=float, default=None)
    parser.add_argument("--max-vram-fraction", type=float, default=None)
    parser.add_argument("--max-step-seconds", type=float, default=None)
    parser.add_argument("--query-chunk-size", type=int, default=None)
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--no-lr-scale", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--host", type=str, default=None, choices=["qwen35", "qwen35-9b", "lfm3"],
                        help="Registered pinned host; requires --model-root. Omit for legacy Qwen3 hub loading")
    parser.add_argument("--model-root", type=Path, default=None,
                        help="Root of local org/model/revision folders (required with --host)")
    args = parser.parse_args()

    run_hierarchical_distillation(
        config_path=args.config,
        run_id=args.run_id,
        resume_checkpoint=args.resume_checkpoint,
        resume_state=args.resume_state,
        resume_dir=args.resume_dir,
        expect_checkpoint_sha256=args.expect_checkpoint_sha256,
        max_opt_steps=args.max_opt_steps,
        out_dir=args.out_dir,
        max_tokens=args.max_tokens,
        seed=args.seed,
        group_size=args.group_size,
        candidate_budget=args.candidate_budget,
        warmup_full_layers=args.warmup_full_layers,
        mandatory_sink_blocks=args.mandatory_sink_blocks,
        leader_self_weight=args.leader_self_weight,
        group_teacher_reduce=args.group_teacher_reduce,
        follower_train_on_pool=args.follower_train_on_pool,
        seq_len=args.seq_len,
        lr=args.lr,
        grad_accum_steps=args.grad_accum_steps,
        eval_every_tokens=args.eval_every_tokens,
        no_val_during_train=args.no_val_during_train,
        cooldown_ms=args.cooldown_ms,
        max_vram_fraction=args.max_vram_fraction,
        max_step_seconds=args.max_step_seconds,
        query_chunk_size=args.query_chunk_size,
        batch_size=parse_batch_size_arg(args.batch_size),
        lr_scale=not args.no_lr_scale,
        prefer_device=args.device,
        host=args.host,
        model_root=args.model_root,
    )


if __name__ == "__main__":
    main()
