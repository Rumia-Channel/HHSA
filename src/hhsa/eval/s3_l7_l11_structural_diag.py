"""Phase 8C Structural Diagnosis for L7/L11 Bottleneck & Indexer Capacity.

Combines two targeted diagnostics in a single A100-80GB container (reusing the loaded
Qwen3.5-9B-Base model and shared 128K BF16 prefill):

1. 128K Local Oracle Interventions (K2048/C8192 & K4096/C16384) on PG-19 dev 4 books:
   - l7_only_full_oracle:
       L7 uses L7's Full Oracle Top-K; L7 STILL runs its trained Indexer so L11 receives
       L7's unmodified Indexer tok_slots/pool. Isolates L7's own attention output &
       downstream hidden-state propagation.
   - l11_oracle_in_l7_idx_pool:
       L7 uses Indexer; L11 uses L11's Oracle Top-K strictly restricted to L7's Indexer
       Candidate Pool C_7 (+ sink block 0). Isolates L11 Final Selection / sharing error
       inside existing C_7.
   - l11_oracle_pool_idx_sel:
       L7 uses Indexer; L11 receives L11's Oracle Candidate Pool C_11, and L11's OWN
       trained Indexer selects Final Top-K from C_11. Isolates L11 Candidate Pool
       improvement alone (without an Oracle final selector).
   - l11_only_full_oracle:
       L7 uses Indexer; L11 uses L11's Full Oracle Top-K over all blocks (total L11
       Candidate Pool + Final Selection ceiling).
   - l7_l11_both_full_oracle:
       Both L7 and L11 use Full Oracle Top-K; remaining 6 sparse layers stay Selective g4.
   Records per-layer AMR, Oracle AMR, Candidate Recall, and Final Selection Recall across
   ALL 8 sparse layers (L3, L7, L11, L15, L19, L23, L27, L31) to quantify downstream impact.

2. Fixed-Hidden-State Overfit Probe on Training Data (train_corpus_v2, L=16384):
   Captures fixed (hidden_states, Q, K) + exact Streaming Teacher block probs for L7
   (worst Leader), L11 (worst Follower), and L15 (healthy Leader control), then overfits
   5 Indexer configs (current 4H/1K/d128 from ckpt & scratch, 8H/1K/d128, 4H/1K/d256,
   8H/2K/d256) for 300 AdamW steps to separate optimization vs expressive capacity limits.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, StaticCache

from hhsa.adapters.base import AttentionInputs, AttentionOutput
from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.cache.hybrid_static_graph import (
    StaticFusedSparseBackend,
    _sparse_decode_core_reference,
    snapshot_gdn_states,
)
from hhsa.cache.static_candidate_cache import StaticIndexerKVCache
from hhsa.core.indexer import IndexerBank, IndexerConfig, TokenIndexer
from hhsa.eval.e2e_benchmark import HOSTS
from hhsa.eval.s1_stage_b_optimized import (
    DEFAULT_F2L,
    StaticDenseTritonGraphBackend,
    _log,
)
from hhsa.eval.s2_long_quality_ablation import (
    LayerDiagnosticsTracker,
    compute_book_level_paired_delta_stats,
    compute_kv_prefix_checksum,
    restore_shared_prefill_state,
    snapshot_indexer_cache_tail,
    streaming_block_attention_mass,
)
from hhsa.eval.s2_long_quality_eval import (
    A100_80GB_USD_PER_SEC,
    QualitySample,
    load_split_documents,
)
from hhsa.kernels.triton_fused_selection import (
    direct_expand_block_slots_to_tokens,
    fused_leader_score_select_expand,
)
from hhsa.training.gad_recall_distillation import compute_streaming_block_teacher_probs
from hhsa.utils.device import synchronize


INTERVENTION_MODES: tuple[str, ...] = (
    "l7_only_full_oracle",
    "l11_oracle_in_l7_idx_pool",
    "l11_oracle_pool_idx_sel",
    "l11_only_full_oracle",
    "l7_l11_both_full_oracle",
)


@dataclass(frozen=True)
class InterventionArmSpec:
    name: str
    mode: str  # "dense" | one of INTERVENTION_MODES
    k_tokens: int | None
    c_tokens: int | None
    block_size: int = 4


def build_intervention_arms(
    budgets: Sequence[int] = (2048, 4096),
    block_size: int = 4,
) -> tuple[InterventionArmSpec, ...]:
    arms: list[InterventionArmSpec] = [
        InterventionArmSpec("dense_bf16", "dense", None, None, int(block_size))
    ]
    for k_tok in budgets:
        c_tok = int(k_tok) * 4
        for mode in INTERVENTION_MODES:
            arms.append(
                InterventionArmSpec(
                    name=f"{mode}_k{k_tok}_c{c_tok}",
                    mode=mode,
                    k_tokens=int(k_tok),
                    c_tokens=c_tok,
                    block_size=int(block_size),
                )
            )
    return tuple(arms)


def _pad_and_expand_blocks(
    sel_blks: torch.Tensor,
    q_pos_t: torch.Tensor,
    *,
    token_budget: int,
    block_size: int,
) -> torch.Tensor:
    k_blks_fixed = max(1, int(token_budget) // int(block_size))
    b32 = sel_blks.to(torch.int32).reshape(-1)
    if b32.numel() < k_blks_fixed:
        pad = torch.full(
            (k_blks_fixed - b32.numel(),), -1, dtype=torch.int32, device=b32.device
        )
        b32 = torch.cat([b32, pad], dim=0)
    else:
        b32 = b32[:k_blks_fixed]
    return direct_expand_block_slots_to_tokens(
        b32, q_pos_t, token_budget=int(token_budget), block_size=int(block_size)
    ).view(1, 1, int(token_budget))


class LocalOracleInterventionBackend:
    """Selective g4 backend with targeted local Oracle interventions on L7 and/or L11.

    Records strided per-layer AMR, Oracle AMR, Candidate Recall, and Final Selection Recall
    across ALL 8 sparse layers to measure both direct and downstream hidden-state effects.
    """

    def __init__(
        self,
        inner: StaticFusedSparseBackend,
        *,
        shared_indexer_cache: StaticIndexerKVCache,
        mode: str,
        target_leader: int = 7,
        target_follower: int = 11,
        measure_amr: bool = True,
        amr_stride: int = 8,
        chunk_blocks: int = 1024,
    ) -> None:
        if mode not in INTERVENTION_MODES:
            raise ValueError(f"Unknown intervention mode: {mode!r}")
        self.inner = inner
        self.inner.indexer_cache = shared_indexer_cache
        self.shared_indexer_cache = shared_indexer_cache
        self.mode = mode
        self.target_leader = int(target_leader)
        self.target_follower = int(target_follower)
        self.measure_amr = bool(measure_amr)
        self.amr_stride = max(1, int(amr_stride))
        self.chunk_blocks = int(chunk_blocks)
        self.tracker = LayerDiagnosticsTracker(
            inner.full_attention_layers, inner.leader_layers
        )
        self._layer_step_counts: dict[int, int] = {
            lid: 0 for lid in inner.full_attention_layers
        }
        # Exposed for unit tests to verify exact selected slots / pools per layer
        self.last_selected_blocks: dict[int, list[int]] = {}
        self.last_pool_blocks: dict[int, list[int]] = {}

    def reset_arm_state(self) -> None:
        self.inner.candidate_buf.reset()
        self.inner.gpu_q_pos.zero_()
        self.tracker.reset()
        self.last_selected_blocks.clear()
        self.last_pool_blocks.clear()
        for lid in self.inner.full_attention_layers:
            self._layer_step_counts[lid] = 0

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: Any = None,
    ) -> AttentionOutput:
        return self.forward(inputs)

    def _record_diag(
        self,
        *,
        lid: int,
        q: torch.Tensor,
        k: torch.Tensor,
        q_pos: int,
        scaling: float,
        tok_slots: torch.Tensor,
        pool_blks_valid: torch.Tensor | None,
        precomputed_mass: tuple[torch.Tensor, float] | None = None,
    ) -> None:
        r = self.inner.block_size
        q_blk = q_pos // r
        tail_start = q_blk * r
        if precomputed_mass is None:
            block_mass, tail_mass = streaming_block_attention_mass(
                q, k, q_pos, scaling=scaling, block_size=r, chunk_blocks=self.chunk_blocks
            )
        else:
            block_mass, tail_mass = precomputed_mass

        oracle_amr: float | None = None
        candidate_amr: float | None = None
        candidate_recall: float | None = None
        final_selection_recall: float | None = None

        if q_blk > 0:
            tail_len = q_pos - q_blk * r + 1
            eff_k_blks = max(0, (self.inner.token_budget - tail_len) // r)
            k_sel = min(eff_k_blks, q_blk)
            flat_slots = tok_slots.view(-1)
            valid_past = flat_slots[(flat_slots >= 0) & (flat_slots < tail_start)]
            if valid_past.numel() > 0:
                past_blks = torch.unique(
                    torch.div(valid_past.to(torch.long), r, rounding_mode="floor")
                )
                past_blks = past_blks[past_blks < q_blk]
                amr = tail_mass + float(block_mass.index_select(0, past_blks).sum().item())
                sink0 = bool((past_blks == 0).any().item())
                n_blks = int(past_blks.numel())
            else:
                past_blks = torch.empty((0,), dtype=torch.long, device=block_mass.device)
                amr = tail_mass
                sink0 = False
                n_blks = 0

            if k_sel > 0:
                scores_for_topk = block_mass.clone()
                if self.inner.enforce_sink_in_sel and self.inner.mandatory_sink_blocks > 0:
                    sink_n = min(self.inner.mandatory_sink_blocks, k_sel, q_blk)
                    scores_for_topk[:sink_n] = 2.0
                oracle_blks = torch.topk(
                    scores_for_topk, k=k_sel, largest=True, sorted=False
                ).indices
                oracle_amr = min(
                    1.0,
                    tail_mass + float(block_mass.index_select(0, oracle_blks).sum().item()),
                )
                if pool_blks_valid is not None and pool_blks_valid.numel() > 0:
                    candidate_amr = min(
                        1.0,
                        tail_mass
                        + float(block_mass.index_select(0, pool_blks_valid).sum().item()),
                    )
                    candidate_recall = float(
                        torch.isin(oracle_blks, pool_blks_valid).float().mean().item()
                    )
                else:
                    candidate_amr = min(1.0, tail_mass)
                    candidate_recall = 0.0
                final_selection_recall = (
                    float(torch.isin(oracle_blks, past_blks).float().mean().item())
                    if past_blks.numel() > 0
                    else 0.0
                )
        else:
            amr = 1.0
            sink0 = True
            n_blks = 0

        self.tracker.record(
            lid,
            min(1.0, amr),
            sink0,
            n_blks,
            oracle_amr=oracle_amr,
            candidate_amr=candidate_amr,
            candidate_recall=candidate_recall,
            final_selection_recall=final_selection_recall,
        )

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        q = inputs.query
        k = inputs.key
        v = inputs.value
        lid = int(inputs.layer_idx)
        tq = int(q.shape[2])
        scaling = float(inputs.scaling)

        if tq > 1:
            return self.inner.forward(inputs)

        step_n = self._layer_step_counts.get(lid, 0)
        self._layer_step_counts[lid] = step_n + 1
        do_diag = self.measure_amr and ((step_n % self.amr_stride) == 0)

        q_pos_t = inputs.query_positions.reshape(1).to(torch.long)
        q_pos = int(q_pos_t.item())
        r = self.inner.block_size
        q_blk = q_pos // r
        tail_len = q_pos - q_blk * r + 1
        eff_k_blks = max(0, (self.inner.token_budget - tail_len) // r)
        k_sel = min(eff_k_blks, q_blk)

        # Case A: L7 intervened with Full Oracle
        if lid == self.target_leader and self.mode in (
            "l7_only_full_oracle",
            "l7_l11_both_full_oracle",
        ):
            # Still update L7's Indexer cache & candidate_buf so L11 gets unmodified L7 Indexer
            # pool/tokens when mode == "l7_only_full_oracle".
            layer_idx_mod = self.inner.indexer_bank.get_layer(lid)
            h_tok = inputs.hidden_states[:, :1, :]
            q_idx = layer_idx_mod.project_q(h_tok, q_pos_t.view(1, 1))
            w_idx = layer_idx_mod.project_w(h_tok)
            raw_k = layer_idx_mod.project_k_raw(h_tok)
            blk_keys = self.shared_indexer_cache.decode_update_inplace(
                lid,
                raw_k,
                q_pos_t,
                k_norm=layer_idx_mod.k_norm,
                rope_theta=float(layer_idx_mod.config.rope_theta),
                rotary_dim=int(layer_idx_mod.config.rotary_dim),
                pre_pool_k_norm=bool(layer_idx_mod.config.pre_pool_k_norm),
                rms_norm_eps=float(layer_idx_mod.config.rms_norm_eps),
            )
            sel = fused_leader_score_select_expand(
                q_idx,
                blk_keys,
                w_idx,
                q_pos_t,
                block_size=r,
                token_budget=self.inner.token_budget,
                candidate_budget=self.inner.candidate_budget,
                mandatory_sink_blocks=self.inner.mandatory_sink_blocks,
                enforce_sink_in_sel=self.inner.enforce_sink_in_sel,
                score_buf=self.inner.candidate_buf.score_scratch_buf(lid),
                packed_buf=self.inner.candidate_buf.packed_scratch_buf(lid),
                token_buf=self.inner.candidate_buf.token_slots_buf(lid).view(-1),
            )
            self.inner.candidate_buf.pool_slots_buf(lid).copy_(sel.pool_block_slots)

            # Now compute L7's Full Oracle Top-K and use it for L7's attention output
            block_mass, tail_mass = streaming_block_attention_mass(
                q, k, q_pos, scaling=scaling, block_size=r, chunk_blocks=self.chunk_blocks
            )
            if k_sel > 0:
                scores = block_mass.clone()
                if self.inner.enforce_sink_in_sel and self.inner.mandatory_sink_blocks > 0:
                    sink_n = min(self.inner.mandatory_sink_blocks, k_sel, q_blk)
                    scores[:sink_n] = 2.0
                oracle_blks = torch.topk(scores, k=k_sel, largest=True, sorted=True).indices
            else:
                oracle_blks = torch.empty((0,), dtype=torch.long, device=q.device)
            tok_slots = _pad_and_expand_blocks(
                oracle_blks, q_pos_t, token_budget=self.inner.token_budget, block_size=r
            )
            self.last_selected_blocks[lid] = oracle_blks.detach().cpu().tolist()
            self.last_pool_blocks[lid] = oracle_blks.detach().cpu().tolist()
            if do_diag:
                all_blks = torch.arange(q_blk, dtype=torch.long, device=q.device)
                self._record_diag(
                    lid=lid,
                    q=q,
                    k=k,
                    q_pos=q_pos,
                    scaling=scaling,
                    tok_slots=tok_slots,
                    pool_blks_valid=all_blks,
                    precomputed_mass=(block_mass, tail_mass),
                )
            attn_out = _sparse_decode_core_reference(q, k, v, tok_slots, scaling=scaling)
            return AttentionOutput(
                output=attn_out, selected_positions=None, diagnostics={"attn_weights": None}
            )

        # Case B: L11 intervened
        if lid == self.target_follower and self.mode in (
            "l11_oracle_in_l7_idx_pool",
            "l11_oracle_pool_idx_sel",
            "l11_only_full_oracle",
            "l7_l11_both_full_oracle",
        ):
            block_mass, tail_mass = streaming_block_attention_mass(
                q, k, q_pos, scaling=scaling, block_size=r, chunk_blocks=self.chunk_blocks
            )
            if self.mode == "l11_oracle_in_l7_idx_pool":
                # Restrict L11 Oracle strictly to L7's Indexer Candidate Pool C_7 (+ sink 0)
                l7_pool_raw = self.inner.candidate_buf.pool_slots_buf(
                    self.target_leader
                ).view(-1)
                valid_pool = torch.unique(
                    l7_pool_raw[(l7_pool_raw >= 0) & (l7_pool_raw < q_blk)].to(torch.long)
                )
                if q_blk > 0 and self.inner.enforce_sink_in_sel and not bool((valid_pool == 0).any().item()):
                    valid_pool = torch.cat(
                        [torch.zeros((1,), dtype=torch.long, device=q.device), valid_pool]
                    )
                k_eff = min(k_sel, int(valid_pool.numel()))
                if k_eff > 0:
                    pool_scores = block_mass.index_select(0, valid_pool).clone()
                    if self.inner.enforce_sink_in_sel and self.inner.mandatory_sink_blocks > 0:
                        sink_mask = valid_pool < self.inner.mandatory_sink_blocks
                        pool_scores = pool_scores.masked_fill(sink_mask, 2.0)
                    top_local = torch.topk(
                        pool_scores, k=k_eff, largest=True, sorted=True
                    ).indices
                    sel_blks = valid_pool.index_select(0, top_local)
                else:
                    sel_blks = torch.empty((0,), dtype=torch.long, device=q.device)
                pool_for_diag = valid_pool

            elif self.mode == "l11_oracle_pool_idx_sel":
                # Give L11 its own Oracle Candidate Pool C_11, then let L11's trained Indexer
                # pick Final Top-K strictly inside C_11.
                layer_idx_mod = self.inner.indexer_bank.get_layer(lid)
                h_tok = inputs.hidden_states[:, :1, :]
                raw_k = layer_idx_mod.project_k_raw(h_tok)
                blk_keys = self.shared_indexer_cache.decode_update_inplace(
                    lid,
                    raw_k,
                    q_pos_t,
                    k_norm=layer_idx_mod.k_norm,
                    rope_theta=float(layer_idx_mod.config.rope_theta),
                    rotary_dim=int(layer_idx_mod.config.rotary_dim),
                    pre_pool_k_norm=bool(layer_idx_mod.config.pre_pool_k_norm),
                    rms_norm_eps=float(layer_idx_mod.config.rms_norm_eps),
                )
                c_blks_budget = max(1, int(self.inner.candidate_budget) // r)
                c_sel = min(c_blks_budget, q_blk)
                if c_sel > 0:
                    pool_scores_oracle = block_mass.clone()
                    if self.inner.enforce_sink_in_sel and self.inner.mandatory_sink_blocks > 0:
                        sink_n = min(self.inner.mandatory_sink_blocks, c_sel, q_blk)
                        pool_scores_oracle[:sink_n] = 2.0
                    c_pool_blks = torch.topk(
                        pool_scores_oracle, k=c_sel, largest=True, sorted=True
                    ).indices
                    q_idx = layer_idx_mod.project_q(h_tok, q_pos_t.view(1, 1))
                    w_idx = layer_idx_mod.project_w(h_tok)
                    k_pool = blk_keys.index_select(2, c_pool_blks)
                    idx_scores = layer_idx_mod.score_from_qk(q_idx, k_pool, w_idx).view(-1)
                    k_eff = min(k_sel, c_sel)
                    if k_eff > 0:
                        if self.inner.enforce_sink_in_sel and self.inner.mandatory_sink_blocks > 0:
                            sink_mask = c_pool_blks < self.inner.mandatory_sink_blocks
                            idx_scores = idx_scores.masked_fill(sink_mask, 1e9)
                        top_local = torch.topk(
                            idx_scores, k=k_eff, largest=True, sorted=True
                        ).indices
                        sel_blks = c_pool_blks.index_select(0, top_local)
                    else:
                        sel_blks = torch.empty((0,), dtype=torch.long, device=q.device)
                else:
                    c_pool_blks = torch.empty((0,), dtype=torch.long, device=q.device)
                    sel_blks = c_pool_blks
                pool_for_diag = c_pool_blks

            else:
                # l11_only_full_oracle or l7_l11_both_full_oracle
                if k_sel > 0:
                    scores = block_mass.clone()
                    if self.inner.enforce_sink_in_sel and self.inner.mandatory_sink_blocks > 0:
                        sink_n = min(self.inner.mandatory_sink_blocks, k_sel, q_blk)
                        scores[:sink_n] = 2.0
                    sel_blks = torch.topk(scores, k=k_sel, largest=True, sorted=True).indices
                else:
                    sel_blks = torch.empty((0,), dtype=torch.long, device=q.device)
                pool_for_diag = torch.arange(q_blk, dtype=torch.long, device=q.device)

            tok_slots = _pad_and_expand_blocks(
                sel_blks, q_pos_t, token_budget=self.inner.token_budget, block_size=r
            )
            self.last_selected_blocks[lid] = sel_blks.detach().cpu().tolist()
            self.last_pool_blocks[lid] = pool_for_diag.detach().cpu().tolist()
            if do_diag:
                self._record_diag(
                    lid=lid,
                    q=q,
                    k=k,
                    q_pos=q_pos,
                    scaling=scaling,
                    tok_slots=tok_slots,
                    pool_blks_valid=pool_for_diag,
                    precomputed_mass=(block_mass, tail_mass),
                )
            attn_out = _sparse_decode_core_reference(q, k, v, tok_slots, scaling=scaling)
            return AttentionOutput(
                output=attn_out, selected_positions=None, diagnostics={"attn_weights": None}
            )

        # Case C: All non-intervened layers run standard Selective g4 Indexer
        out = self.inner.forward(inputs)
        if do_diag:
            leader_id = self.inner.follower_to_leader.get(lid, lid)
            tok_slots = self.inner.candidate_buf.token_slots_buf(leader_id).view(-1)
            pool_raw = self.inner.candidate_buf.pool_slots_buf(leader_id).view(-1)
            valid_pool = torch.unique(
                pool_raw[(pool_raw >= 0) & (pool_raw < q_blk)].to(torch.long)
            )
            self._record_diag(
                lid=lid,
                q=q,
                k=k,
                q_pos=q_pos,
                scaling=scaling,
                tok_slots=tok_slots,
                pool_blks_valid=valid_pool,
            )
        return out


def _load_train_window_tokens(
    tokenizer: Any,
    train_corpus_dir: Path | None,
    fallback_tokens: Sequence[int],
    *,
    seq_len: int = 16384,
) -> tuple[list[int], dict[str, Any]]:
    """Load one real training-corpus window of length `seq_len` (no dev/test leakage)."""
    if train_corpus_dir is not None and train_corpus_dir.exists():
        for cand in sorted(train_corpus_dir.glob("*.jsonl")):
            try:
                with cand.open("r", encoding="utf-8") as fh:
                    for line_idx, line in enumerate(fh):
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        text = obj.get("text") or obj.get("content") or ""
                        if len(text) < seq_len * 3:
                            continue
                        toks = tokenizer.encode(text, add_special_tokens=False)
                        if len(toks) >= seq_len:
                            return toks[:seq_len], {
                                "source": "train_corpus_v2",
                                "file": cand.name,
                                "line_idx": line_idx,
                                "doc_id": str(obj.get("doc_id", obj.get("id", f"line_{line_idx}"))),
                                "seq_len": seq_len,
                            }
            except Exception:
                continue
    return list(fallback_tokens[:seq_len]), {
        "source": "fallback_tokens",
        "seq_len": min(seq_len, len(fallback_tokens)),
    }


def _score_indexer_blocks_diff(
    indexer: TokenIndexer,
    h_full: torch.Tensor,
    h_q: torch.Tensor,
    q_pos: torch.LongTensor,
    block_pos: torch.LongTensor,
    *,
    block_size: int,
) -> torch.Tensor:
    """Differentiable block-key pooling + Indexer relevance scoring [1, M, num_blocks]."""
    from hhsa.core.indexer import apply_rope_from_positions

    b, seq_len, _ = h_full.shape
    r = int(block_size)
    num_blocks = seq_len // r
    raw_k = indexer.project_k_raw(h_full[:, : num_blocks * r, :])
    if indexer.config.pre_pool_k_norm and indexer.k_norm is not None:
        raw_k = indexer.k_norm(raw_k)
    k_blk = raw_k.view(b, indexer.num_k_heads, num_blocks, r, indexer.head_dim).mean(dim=3)
    if (not indexer.config.pre_pool_k_norm) and indexer.k_norm is not None:
        k_blk = indexer.k_norm(k_blk)
    k_blk = apply_rope_from_positions(
        k_blk, block_pos, indexer.config.rope_theta, rotary_dim=indexer.config.rotary_dim
    )
    q_idx = indexer.project_q(h_q, q_pos)
    w_idx = indexer.project_w(h_q)
    return indexer.score_from_qk(q_idx, k_blk, w_idx)


@torch.no_grad()
def _eval_overfit_metrics(
    scores: torch.Tensor,
    p_teacher: torch.Tensor,
    causal_blk_mask: torch.BoolTensor,
    topk_list: Sequence[int] = (64, 128, 512),
) -> dict[str, Any]:
    """Compute exact causal KL, Hard Top-K Recall, and Hard AMR / Oracle AMR ratio."""
    masked = scores.to(torch.float32).masked_fill(~causal_blk_mask, float("-inf"))
    log_q = F.log_softmax(masked, dim=-1)
    p_safe = p_teacher.clamp_min(1e-12)
    kl_per_row = torch.where(
        causal_blk_mask & (p_teacher > 0.0),
        p_teacher * (torch.log(p_safe) - log_q),
        torch.zeros_like(p_teacher),
    ).sum(dim=-1)
    kl_mean = float(kl_per_row.mean().item())

    out: dict[str, Any] = {"kl": round(kl_mean, 6)}
    for k_blk in topk_list:
        k_eff = min(int(k_blk), int(scores.shape[-1]))
        t_scores = p_teacher.masked_fill(~causal_blk_mask, -1.0)
        s_scores = masked
        t_topk = torch.topk(t_scores, k=k_eff, dim=-1, largest=True, sorted=False).indices
        s_topk = torch.topk(s_scores, k=k_eff, dim=-1, largest=True, sorted=False).indices
        oracle_mass = p_teacher.gather(-1, t_topk).sum(dim=-1)
        student_mass = p_teacher.gather(-1, s_topk).sum(dim=-1)
        # Exact set recall per row
        hits = (s_topk.unsqueeze(-1) == t_topk.unsqueeze(-2)).any(dim=-1).float().mean(dim=-1)
        amr_ratio = (student_mass / oracle_mass.clamp_min(1e-8)).mean()
        out[f"top{k_blk}_recall"] = round(float(hits.mean().item()), 6)
        out[f"top{k_blk}_amr"] = round(float(student_mass.mean().item()), 6)
        out[f"top{k_blk}_oracle_amr"] = round(float(oracle_mass.mean().item()), 6)
        out[f"top{k_blk}_amr_ratio"] = round(float(amr_ratio.item()), 6)
    return out


def overfit_single_layer_configs(
    *,
    h_full: torch.Tensor,
    p_teacher: torch.Tensor,
    q_indices: torch.LongTensor,
    base_config: IndexerConfig,
    ckpt_indexer: TokenIndexer | None,
    steps: int = 300,
    lr: float = 1e-3,
    topk_list: Sequence[int] = (64, 128, 512),
    seed: int = 42,
) -> dict[str, Any]:
    """Overfit 5 Indexer capacity configs on fixed (h_full, p_teacher) for one layer."""
    device = h_full.device
    hidden_size = int(h_full.shape[-1])
    seq_len = int(h_full.shape[1])
    r = int(base_config.block_size)
    num_blocks = seq_len // r
    h_q = h_full.index_select(1, q_indices)  # [1, M, H]
    q_pos = q_indices.unsqueeze(0)  # [1, M]
    block_pos = (torch.arange(num_blocks, device=device, dtype=torch.long) * r).unsqueeze(0)
    q_blk = torch.div(q_pos, r, rounding_mode="floor")  # [1, M]
    k_blk_idx = torch.arange(num_blocks, device=device, dtype=torch.long).view(1, 1, num_blocks)
    causal_blk_mask = k_blk_idx < q_blk.unsqueeze(-1)  # [1, M, num_blocks]

    specs: list[tuple[str, IndexerConfig, bool]] = [
        ("current_4h_1k_d128_from_ckpt", base_config, True),
        ("current_4h_1k_d128_scratch", base_config, False),
        (
            "expand_8h_1k_d128_scratch",
            IndexerConfig(
                num_q_heads=8,
                num_k_heads=1,
                head_dim=128,
                use_head_weights=base_config.use_head_weights,
                positive_head_weights=base_config.positive_head_weights,
                use_qk_norm=base_config.use_qk_norm,
                rope_theta=base_config.rope_theta,
                rms_norm_eps=base_config.rms_norm_eps,
                block_size=r,
                teacher_pool=base_config.teacher_pool,
                block_rope_position=base_config.block_rope_position,
                partial_rotary_factor=base_config.partial_rotary_factor,
                pre_pool_k_norm=base_config.pre_pool_k_norm,
            ),
            False,
        ),
        (
            "expand_4h_1k_d256_scratch",
            IndexerConfig(
                num_q_heads=4,
                num_k_heads=1,
                head_dim=256,
                use_head_weights=base_config.use_head_weights,
                positive_head_weights=base_config.positive_head_weights,
                use_qk_norm=base_config.use_qk_norm,
                rope_theta=base_config.rope_theta,
                rms_norm_eps=base_config.rms_norm_eps,
                block_size=r,
                teacher_pool=base_config.teacher_pool,
                block_rope_position=base_config.block_rope_position,
                partial_rotary_factor=base_config.partial_rotary_factor,
                pre_pool_k_norm=base_config.pre_pool_k_norm,
            ),
            False,
        ),
        (
            "expand_8h_2k_d256_scratch",
            IndexerConfig(
                num_q_heads=8,
                num_k_heads=2,
                head_dim=256,
                use_head_weights=base_config.use_head_weights,
                positive_head_weights=base_config.positive_head_weights,
                use_qk_norm=base_config.use_qk_norm,
                rope_theta=base_config.rope_theta,
                rms_norm_eps=base_config.rms_norm_eps,
                block_size=r,
                teacher_pool=base_config.teacher_pool,
                block_rope_position=base_config.block_rope_position,
                partial_rotary_factor=base_config.partial_rotary_factor,
                pre_pool_k_norm=base_config.pre_pool_k_norm,
            ),
            False,
        ),
    ]

    checkpoints = sorted({0, min(50, steps), min(150, steps), steps})
    results: dict[str, Any] = {}
    for cfg_name, cfg, use_ckpt in specs:
        torch.manual_seed(seed)
        mod = TokenIndexer(hidden_size, cfg).to(device=device, dtype=torch.float32)
        if use_ckpt and ckpt_indexer is not None:
            mod.load_state_dict(
                {k: v.detach().to(device=device, dtype=torch.float32) for k, v in ckpt_indexer.state_dict().items()}
            )
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
        history: dict[str, Any] = {}

        t_cfg0 = time.perf_counter()
        with torch.no_grad():
            s0 = _score_indexer_blocks_diff(mod, h_full, h_q, q_pos, block_pos, block_size=r)
            history["step_0"] = _eval_overfit_metrics(s0, p_teacher, causal_blk_mask, topk_list)

        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            scores = _score_indexer_blocks_diff(mod, h_full, h_q, q_pos, block_pos, block_size=r)
            masked = scores.to(torch.float32).masked_fill(~causal_blk_mask, float("-inf"))
            log_q = F.log_softmax(masked, dim=-1)
            loss = -(p_teacher * torch.where(causal_blk_mask, log_q, torch.zeros_like(log_q))).sum(dim=-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()
            if step in checkpoints:
                with torch.no_grad():
                    s_cur = _score_indexer_blocks_diff(mod, h_full, h_q, q_pos, block_pos, block_size=r)
                    history[f"step_{step}"] = _eval_overfit_metrics(
                        s_cur, p_teacher, causal_blk_mask, topk_list
                    )

        results[cfg_name] = {
            "num_q_heads": cfg.num_q_heads,
            "num_k_heads": cfg.num_k_heads,
            "head_dim": cfg.head_dim,
            "param_count": sum(p.numel() for p in mod.parameters()),
            "wall_s": round(time.perf_counter() - t_cfg0, 3),
            "history": history,
            "final": history[f"step_{steps}"],
        }
        del mod, opt, sched
    return results


class _CaptureLayerInputsBackend:
    """One-shot dense prefill backend capturing (hidden_states, Q, K, scaling) for selected layers."""

    def __init__(self, target_layers: Sequence[int]) -> None:
        self.target_layers = set(int(x) for x in target_layers)
        self.captured: dict[int, dict[str, Any]] = {}

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: Any = None,
    ) -> AttentionOutput:
        return self.forward(inputs)

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        q, k, v = inputs.query, inputs.key, inputs.value
        lid = int(inputs.layer_idx)
        scaling = float(inputs.scaling)
        if lid in self.target_layers:
            self.captured[lid] = {
                "hidden_states": inputs.hidden_states.detach().clone(),
                "q": q.detach().clone(),
                "k": k.detach().clone(),
                "scaling": scaling,
            }
        n_rep = int(q.shape[1]) // int(k.shape[1])
        k_act = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
        v_act = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
        attn_out = F.scaled_dot_product_attention(
            q, k_act, v_act, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scaling
        )
        return AttentionOutput(output=attn_out, selected_positions=None, diagnostics={"attn_weights": None})


def run_fixed_hs_overfit_probe(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    adapter: Qwen35Adapter,
    bank: IndexerBank,
    train_corpus_dir: Path | None,
    fallback_tokens: Sequence[int],
    target_layers: Sequence[int] = (7, 11, 15),
    seq_len: int = 16384,
    num_query_rows: int = 1024,
    steps: int = 300,
    lr: float = 1e-3,
    device: torch.device,
    t0: float,
) -> dict[str, Any]:
    """Capture fixed (hidden_states, Q, K) at L=16384 and run capacity overfit probe."""
    _log(t0, f"Starting Fixed-HS Overfit Probe on layers={list(target_layers)}, L={seq_len}, M={num_query_rows}, steps={steps}")
    tokens, source_meta = _load_train_window_tokens(
        tokenizer, train_corpus_dir, fallback_tokens, seq_len=seq_len
    )
    eff_len = (len(tokens) // bank.config.block_size) * bank.config.block_size
    tokens = tokens[:eff_len]
    r = int(bank.config.block_size)
    num_blocks = eff_len // r

    cap_backend = _CaptureLayerInputsBackend(target_layers)
    adapter.set_attention_backend(cap_backend)
    with torch.inference_mode():
        inp = torch.tensor([tokens], dtype=torch.long, device=device)
        _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
        synchronize(device)
        del inp

    # Stratified query positions in [eff_len // 4, eff_len - 1] so every row has >= 1024 blocks
    q_min = max(r * 64, eff_len // 4)
    q_indices = torch.linspace(q_min, eff_len - 1, steps=num_query_rows, device=device).long().unique()
    q_pos = q_indices.unsqueeze(0)

    layer_results: dict[str, Any] = {}
    for lid in target_layers:
        rec = cap_backend.captured[int(lid)]
        h_full = rec["hidden_states"].to(device=device, dtype=torch.float32)
        q_chunk = rec["q"].index_select(2, q_indices).to(device=device)
        k_full = rec["k"].to(device=device)
        scaling = float(rec["scaling"])
        p_teacher = compute_streaming_block_teacher_probs(
            q_chunk,
            k_full,
            q_pos,
            scaling=scaling,
            block_size=r,
            num_blocks=num_blocks,
            mode="sum",
            k_chunk_blocks=1024,
        )
        # Free Q/K before optimization loop
        del q_chunk, k_full
        cap_backend.captured[int(lid)].clear()
        torch.cuda.empty_cache()

        _log(t0, f"Overfit probe L{lid}: running 5 configs x {steps} steps...")
        layer_results[f"L{lid}"] = overfit_single_layer_configs(
            h_full=h_full,
            p_teacher=p_teacher,
            q_indices=q_indices,
            base_config=bank.config,
            ckpt_indexer=bank.get_layer(int(lid)),
            steps=steps,
            lr=lr,
            topk_list=(64, 128, 512),
            seed=42,
        )
        del h_full, p_teacher
        torch.cuda.empty_cache()

    return {
        "source_meta": source_meta,
        "seq_len": eff_len,
        "num_blocks": num_blocks,
        "num_query_rows": int(q_indices.numel()),
        "steps": steps,
        "lr": lr,
        "layers": layer_results,
    }


@torch.inference_mode()
def evaluate_sample_local_oracle_interventions(
    *,
    model: torch.nn.Module,
    adapter: Qwen35Adapter,
    bank: IndexerBank,
    arms: Sequence[InterventionArmSpec],
    cache_argument: str,
    full_attn_layers: list[int],
    num_q_heads: int,
    head_dim: int,
    block_size: int,
    sample: QualitySample,
    device: torch.device,
    records_jsonl: Path,
    t0: float,
    max_wall_s: float,
    amr_stride: int = 8,
) -> dict[str, dict[str, Any]]:
    """Run ONE shared BF16 prefill at 128K, then evaluate Dense + all 5 Local Oracle interventions."""
    seq_len = len(sample.prompt_ids)
    eval_steps = len(sample.eval_continuation_ids)
    max_cache_len = seq_len + eval_steps + 24
    prompt_t = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)

    prefill_backend = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=full_attn_layers,
        follower_to_leader={},
        max_cache_len=max_cache_len,
        token_budget=512,
        candidate_budget=2048,
        mandatory_sink_blocks=1,
        dtype=torch.bfloat16,
        device=device,
        enable_partial_graph=False,
        kivi_num_splits=1,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
    )
    shared_indexer_cache = prefill_backend.indexer_cache
    cache = StaticCache(config=model.config, max_cache_len=max_cache_len)

    t_pre0 = time.perf_counter()
    adapter.set_attention_backend(prefill_backend)
    out_pre = model(
        input_ids=prompt_t,
        cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
        use_cache=True,
        logits_to_keep=1,
        **{cache_argument: cache},
    )
    synchronize(device)
    prefill_s = round(time.perf_counter() - t_pre0, 3)
    logits_pre_fp32 = out_pre.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32).clone()
    del out_pre, prompt_t

    start_blk = seq_len // block_size
    gdn_post = snapshot_gdn_states(cache)
    idx_tail_post = snapshot_indexer_cache_tail(shared_indexer_cache, start_blk)
    kv_checksum = compute_kv_prefix_checksum(cache, full_attn_layers, seq_len)

    results_by_arm: dict[str, dict[str, Any]] = {}
    for spec in arms:
        if time.perf_counter() - t0 > max_wall_s:
            _log(t0, f"Hit max_wall_s before {sample.sample_id} / {spec.name}; stopping cleanly.")
            break

        restore_shared_prefill_state(
            cache=cache,
            seq_len=seq_len,
            gdn_post=gdn_post,
            idx_tail_post=idx_tail_post,
            expected_kv_checksum=kv_checksum,
            full_attn_layers=full_attn_layers,
        )

        if spec.mode == "dense":
            arm_backend: Any = StaticDenseTritonGraphBackend(
                num_q_heads=num_q_heads, head_dim=head_dim, device=device
            )
        else:
            assert spec.k_tokens is not None and spec.c_tokens is not None
            inner = StaticFusedSparseBackend(
                indexer_bank=bank,
                full_attention_layers=full_attn_layers,
                follower_to_leader=dict(DEFAULT_F2L),
                max_cache_len=max_cache_len,
                token_budget=spec.k_tokens,
                candidate_budget=spec.c_tokens,
                mandatory_sink_blocks=1,
                enforce_sink_in_sel=True,
                dtype=torch.bfloat16,
                device=device,
                enable_partial_graph=False,
                kivi_num_splits=1,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
            )
            arm_backend = LocalOracleInterventionBackend(
                inner,
                shared_indexer_cache=shared_indexer_cache,
                mode=spec.mode,
                target_leader=7,
                target_follower=11,
                measure_amr=True,
                amr_stride=amr_stride,
                chunk_blocks=max(32, 4096 // max(1, spec.block_size)),
            )
            arm_backend.reset_arm_state()

        adapter.set_attention_backend(arm_backend)
        t_a0 = time.perf_counter()
        cont = sample.eval_continuation_ids
        nlls: list[float] = [
            float(F.cross_entropy(logits_pre_fp32, torch.tensor([cont[0]], dtype=torch.long)).item())
        ]
        for step_idx in range(1, len(cont)):
            prev_tok = torch.tensor([[cont[step_idx - 1]]], dtype=torch.long, device=device)
            cp = torch.tensor([seq_len + step_idx - 1], dtype=torch.long, device=device)
            step_out = model(
                input_ids=prev_tok,
                cache_position=cp,
                use_cache=True,
                logits_to_keep=1,
                **{cache_argument: cache},
            )
            step_logits = step_out.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
            tgt = torch.tensor([cont[step_idx]], dtype=torch.long)
            nlls.append(float(F.cross_entropy(step_logits, tgt).item()))
        synchronize(device)
        arm_wall_s = round(time.perf_counter() - t_a0, 3)

        amr_summary = arm_backend.tracker.summary() if hasattr(arm_backend, "tracker") else {}
        rec: dict[str, Any] = {
            "record_type": "local_oracle_intervention",
            "seq_len": seq_len,
            "sample_id": sample.sample_id,
            "doc_id": sample.metadata.get("doc_id"),
            "title": sample.metadata.get("title", ""),
            "arm": spec.name,
            "mode": spec.mode,
            "k_tokens": spec.k_tokens,
            "c_tokens": spec.c_tokens,
            "shared_prefill_s": prefill_s,
            "arm_decode_s": arm_wall_s,
            "mean_nll": round(statistics.fmean(nlls), 6),
            "per_token_nll": [round(x, 6) for x in nlls],
            "amr_summary": amr_summary,
            "state_restore_verified": True,
        }
        results_by_arm[spec.name] = rec
        with records_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        _log(
            t0,
            f"  [{sample.sample_id}] {spec.name}: mean_nll={rec['mean_nll']:.4f} "
            f"amr={amr_summary.get('amr_all_layers_mean')} decode={arm_wall_s:.2f}s",
        )
        del arm_backend

    del cache, prefill_backend, shared_indexer_cache, gdn_post, idx_tail_post
    gc.collect()
    torch.cuda.empty_cache()
    return results_by_arm


def aggregate_intervention_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate 4-book Paired delta-NLL and per-layer AMR/Recall across all 8 sparse layers."""
    by_arm_book_nll: dict[str, dict[str, list[float]]] = {}
    by_arm_layer_metrics: dict[str, dict[str, dict[str, list[float]]]] = {}
    for rec in records:
        arm = str(rec["arm"])
        bid = str(rec.get("doc_id") or rec["sample_id"])
        by_arm_book_nll.setdefault(arm, {})[bid] = list(rec["per_token_nll"])
        per_layer = (rec.get("amr_summary") or {}).get("per_layer") or {}
        for lname, lvals in per_layer.items():
            for mk in (
                "amr_mean",
                "oracle_amr_mean",
                "candidate_amr_mean",
                "candidate_recall_mean",
                "final_selection_recall_mean",
                "sink_block0_rate",
            ):
                if mk in lvals and lvals[mk] is not None:
                    by_arm_layer_metrics.setdefault(arm, {}).setdefault(lname, {}).setdefault(mk, []).append(
                        float(lvals[mk])
                    )

    ref_by_book = by_arm_book_nll.get("dense_bf16", {})
    summary: dict[str, Any] = {}
    for arm, cand_by_book in by_arm_book_nll.items():
        if arm == "dense_bf16":
            continue
        paired = compute_book_level_paired_delta_stats(cand_by_book, ref_by_book)
        per_layer_agg: dict[str, dict[str, float]] = {}
        all_amr: list[float] = []
        for lname, mdict in sorted(by_arm_layer_metrics.get(arm, {}).items()):
            per_layer_agg[lname] = {
                mk: round(statistics.fmean(vals), 6) for mk, vals in mdict.items() if vals
            }
            if "amr_mean" in per_layer_agg[lname]:
                all_amr.append(per_layer_agg[lname]["amr_mean"])
        summary[arm] = {
            "paired_delta_nll_vs_dense": paired,
            "amr_all_layers_mean": round(statistics.fmean(all_amr), 6) if all_amr else None,
            "per_layer": per_layer_agg,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8C L7/L11 Structural Diagnosis + Overfit Probe.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--train-corpus-dir", type=Path, default=Path("/vol/data/train_corpus_v2"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="dev")
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--nll-eval-tokens", type=int, default=32)
    parser.add_argument("--amr-stride", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument(
        "--doc-ids",
        type=str,
        nargs="+",
        default=[
            "pg19_validation_004_bc2797f46e",
            "pg19_validation_006_de32b3713d",
            "pg19_validation_001_bfb98bc955",
            "pg19_validation_002_03927e9d14",
        ],
    )
    parser.add_argument("--overfit-seq-len", type=int, default=16384)
    parser.add_argument("--overfit-query-rows", type=int, default=1024)
    parser.add_argument("--overfit-steps", type=int, default=300)
    parser.add_argument("--overfit-lr", type=float, default=1e-3)
    parser.add_argument("--overfit-layers", type=int, nargs="+", default=[7, 11, 15])
    parser.add_argument("--max-wall-s", type=float, default=420.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_jsonl = out_dir / "intervention_records.jsonl"
    if records_jsonl.exists():
        records_jsonl.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    host = HOSTS["qwen35-9b"]
    model_dir = Path(args.model_root) / host.repo / host.revision
    _log(t0, f"Loading Qwen3.5-9B-Base from {model_dir} and Indexer checkpoint {args.checkpoint}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    text_cfg = model.config.get_text_config(decoder=True)
    num_q_heads = int(text_cfg.num_attention_heads)
    head_dim = int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // num_q_heads))
    full_attn_layers = [
        i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"
    ]
    cache_argument = host.cache_argument

    bank, _meta = IndexerBank.load_checkpoint(args.checkpoint, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()
    block_size = int(bank.config.block_size)

    adapter = Qwen35Adapter()
    adapter.install(model)

    # Load target PG-19 dev books
    docs, _split_meta = load_split_documents(args.corpus_dir, args.split)
    docs_by_id = {str(d.get("doc_id")): d for d in docs}
    samples: list[QualitySample] = []
    fallback_tokens: list[int] = []
    for idx, doc_id in enumerate(args.doc_ids):
        if doc_id not in docs_by_id:
            raise ValueError(f"Requested doc_id {doc_id!r} not found in {args.corpus_dir}/{args.split}")
        doc = docs_by_id[doc_id]
        toks = tokenizer.encode(doc["text"], add_special_tokens=False)
        if not fallback_tokens:
            fallback_tokens = toks
        need = args.seq_len + args.nll_eval_tokens
        if len(toks) < need:
            raise ValueError(f"Book {doc_id} has {len(toks)} tokens < required {need}")
        samples.append(
            QualitySample(
                sample_id=f"pg19_{args.split}_{doc_id}_L{args.seq_len}",
                task="paired_nll",
                seq_len=args.seq_len,
                split=args.split,
                seed=20_000 + args.seq_len + idx,
                prompt_ids=toks[: args.seq_len],
                eval_continuation_ids=toks[args.seq_len : need],
                metadata={"doc_id": doc_id, "title": str(doc.get("title", ""))},
            )
        )

    arms = build_intervention_arms(budgets=args.budgets, block_size=block_size)
    all_records: list[dict[str, Any]] = []
    # Reserve ~55s at the end for the Fixed-HS Overfit Probe
    oracle_wall_limit = max(60.0, args.max_wall_s - 55.0)
    for sample in samples:
        if time.perf_counter() - t0 > oracle_wall_limit:
            _log(t0, f"Reached oracle_wall_limit before {sample.sample_id}; moving to Overfit Probe.")
            break
        _log(t0, f"Evaluating {sample.sample_id} across {len(arms)} arms...")
        res_map = evaluate_sample_local_oracle_interventions(
            model=model,
            adapter=adapter,
            bank=bank,
            arms=arms,
            cache_argument=cache_argument,
            full_attn_layers=full_attn_layers,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
            block_size=block_size,
            sample=sample,
            device=device,
            records_jsonl=records_jsonl,
            t0=t0,
            max_wall_s=oracle_wall_limit,
            amr_stride=args.amr_stride,
        )
        all_records.extend(res_map.values())

    intervention_summary = aggregate_intervention_records(all_records)

    # Part 2: Fixed-HS Overfit Probe on train_corpus_v2
    overfit_results = run_fixed_hs_overfit_probe(
        model=model,
        tokenizer=tokenizer,
        adapter=adapter,
        bank=bank,
        train_corpus_dir=args.train_corpus_dir,
        fallback_tokens=fallback_tokens,
        target_layers=args.overfit_layers,
        seq_len=args.overfit_seq_len,
        num_query_rows=args.overfit_query_rows,
        steps=args.overfit_steps,
        lr=args.overfit_lr,
        device=device,
        t0=t0,
    )

    total_wall_s = round(time.perf_counter() - t0, 3)
    est_cost_usd = round(total_wall_s * A100_80GB_USD_PER_SEC, 4)
    report = {
        "experiment": "s3_diag_l7_l11_oracle_overfit",
        "checkpoint": str(args.checkpoint),
        "seq_len": args.seq_len,
        "doc_ids": list(args.doc_ids),
        "budgets": list(args.budgets),
        "wall_s": total_wall_s,
        "est_function_cost_usd": est_cost_usd,
        "local_oracle_interventions": intervention_summary,
        "fixed_hs_overfit_probe": overfit_results,
    }
    report_path = out_dir / "l7_l11_structural_diag_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    adapter.uninstall(model)
    _log(t0, f"DONE wall_s={total_wall_s:.2f}s est_function_cost=${est_cost_usd:.4f} -> {report_path}")


if __name__ == "__main__":
    main()
