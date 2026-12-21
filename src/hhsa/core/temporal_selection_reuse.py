"""R5 — Feature-Flagged Temporal Selection Reuse Reference Prototype & Telemetry Recorder.

Default-OFF (`TemporalReuseConfig(enabled=False)`) so existing HHSA behavior has ZERO regression.

Implements:
1. `SelectionHistoryRecorder`: lightweight per-decode-step telemetry recorder computing:
   - consecutive Jaccard similarity J(S_t, S_{t-1})
   - Top-K overlap |S_t ∩ S_oracle_t| / K
   - Spearman & Kendall rank correlation vs fresh Indexer scores
   - retained attention mass (AMR)
   - selection drift (1 - J(S_t, S_ref))
   - attention distribution JS divergence & output Relative L2 vs full Indexer & Dense
   - refresh interval / refresh rate & cache staleness
2. All 8 R5 candidate temporal reuse policies with EXPLICIT FLOP & byte accounting for
   BOTH selection work AND trigger/decision overhead (so policies whose check costs as much
   as a full scan are never credited with phantom savings):
   (1) `previous_reuse`
   (2) `periodic_full`
   (3) `partial_candidate_refresh`
   (4) `confidence_refresh_pool` (and `confidence_refresh_full_scan` negative control)
   (5) `query_drift_refresh`
   (6) `adaptive_interval`
   (7) `layer_dependent_refresh`
   (8) `leader_follower_temporal_ema`
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr


VALID_POLICIES = (
    "fresh_baseline",
    "previous_reuse",
    "periodic_full",
    "partial_candidate_refresh",
    "confidence_refresh_pool",
    "confidence_refresh_full_scan",
    "query_drift_refresh",
    "adaptive_interval",
    "layer_dependent_refresh",
    "leader_follower_temporal_ema",
)


@dataclass(frozen=True)
class TemporalReuseConfig:
    """Feature-flagged configuration; `enabled=False` guarantees zero impact on standard HHSA."""

    enabled: bool = False
    policy: str = "fresh_baseline"
    refresh_interval: int = 4
    min_interval: int = 1
    max_interval: int = 8
    query_drift_threshold: float = 0.08
    confidence_drop_ratio: float = 0.80
    ema_alpha: float = 0.65
    include_newly_completed_blocks: bool = True
    mandatory_sink_blocks: int = 2
    layer_is_volatile: bool = False

    def __post_init__(self) -> None:
        if self.policy not in VALID_POLICIES:
            raise ValueError(f"Unknown temporal policy {self.policy!r}; expected one of {VALID_POLICIES}")
        if self.refresh_interval < 1:
            raise ValueError(f"refresh_interval must be >= 1, got {self.refresh_interval}")


@dataclass(frozen=True)
class StepCostAccounting:
    """Explicit per-step work accounting (never assumes trigger checks are free)."""

    full_scan_blocks: int
    pool_rescore_blocks: int
    trigger_check_flops: int
    selection_flops: int
    indexer_read_bytes: int
    trigger_read_bytes: int
    did_full_refresh: bool
    trigger_reason: str
    staleness_steps: int

    @property
    def total_selection_and_trigger_flops(self) -> int:
        return int(self.selection_flops + self.trigger_check_flops)

    @property
    def total_selection_and_trigger_bytes(self) -> int:
        return int(self.indexer_read_bytes + self.trigger_read_bytes)


@dataclass
class StepTelemetry:
    step_idx: int
    seq_len_blocks: int
    did_full_refresh: bool
    trigger_reason: str
    staleness_steps: int
    jaccard_vs_prev: float
    jaccard_vs_fresh: float
    topk_overlap_vs_fresh: float
    selection_drift_vs_ref: float
    spearman_rank_vs_fresh: float
    kendall_rank_vs_fresh: float
    retained_attention_mass: float
    fresh_retained_attention_mass: float
    js_divergence_vs_dense: float
    output_rel_l2_vs_dense: float
    output_rel_l2_vs_fresh: float
    cost: StepCostAccounting


class SelectionHistoryRecorder:
    """Lightweight opt-in telemetry recorder for decode-step selection stability & staleness."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.records: list[StepTelemetry] = []
        self._prev_selected: set[int] | None = None
        self._ref_selected: set[int] | None = None

    def reset(self) -> None:
        self.records.clear()
        self._prev_selected = None
        self._ref_selected = None

    @staticmethod
    def _jaccard(a: set[int], b: set[int]) -> float:
        if not a and not b:
            return 1.0
        return float(len(a & b)) / float(max(1, len(a | b)))

    @staticmethod
    def _js_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
        eps = 1e-10
        pm = p.detach().to(torch.float32).clamp_min(eps)
        qm = q.detach().to(torch.float32).clamp_min(eps)
        m = 0.5 * (pm + qm)
        kl1 = (pm * (pm.log() - m.log())).sum(dim=-1)
        kl2 = (qm * (qm.log() - m.log())).sum(dim=-1)
        return float((0.5 * (kl1 + kl2)).mean().item())

    def record_step(
        self,
        *,
        step_idx: int,
        seq_len_blocks: int,
        selected_blocks: torch.LongTensor,
        fresh_selected_blocks: torch.LongTensor,
        used_scores: torch.Tensor,
        fresh_scores: torch.Tensor,
        p_dense: torch.Tensor,
        p_used: torch.Tensor,
        out_dense: torch.Tensor,
        out_fresh: torch.Tensor,
        out_used: torch.Tensor,
        block_size: int,
        cost: StepCostAccounting,
    ) -> StepTelemetry | None:
        if not self.enabled:
            return None
        sel_set = set(int(x) for x in selected_blocks.tolist())
        fresh_set = set(int(x) for x in fresh_selected_blocks.tolist())
        if self._prev_selected is None:
            j_prev = 1.0
        else:
            j_prev = self._jaccard(sel_set, self._prev_selected)
        if cost.did_full_refresh or self._ref_selected is None:
            self._ref_selected = set(sel_set)
        j_ref = self._jaccard(sel_set, self._ref_selected)
        j_fresh = self._jaccard(sel_set, fresh_set)
        overlap = float(len(sel_set & fresh_set)) / float(max(1, len(fresh_set)))

        # Rank correlations on active block range
        u_np = used_scores[:seq_len_blocks].detach().cpu().numpy()
        f_np = fresh_scores[:seq_len_blocks].detach().cpu().numpy()
        if np.std(u_np) < 1e-12 or np.std(f_np) < 1e-12:
            rho, tau = (1.0 if np.allclose(u_np, f_np) else 0.0), (1.0 if np.allclose(u_np, f_np) else 0.0)
        else:
            rho_v = spearmanr(u_np, f_np).statistic
            tau_v = kendalltau(u_np, f_np).statistic
            rho = 0.0 if (rho_v is None or math.isnan(float(rho_v))) else float(rho_v)
            tau = 0.0 if (tau_v is None or math.isnan(float(tau_v))) else float(tau_v)

        # Retained attention mass on selected & fresh masks
        S = int(p_dense.shape[-1])
        m_used = torch.zeros(S, dtype=torch.bool, device=p_dense.device)
        for b in sel_set:
            lo = b * block_size
            hi = min(S, (b + 1) * block_size)
            if lo < hi:
                m_used[lo:hi] = True
        m_fresh = torch.zeros(S, dtype=torch.bool, device=p_dense.device)
        for b in fresh_set:
            lo = b * block_size
            hi = min(S, (b + 1) * block_size)
            if lo < hi:
                m_fresh[lo:hi] = True

        amr_used = float((p_dense * m_used.float()).sum(dim=-1).mean().item())
        amr_fresh = float((p_dense * m_fresh.float()).sum(dim=-1).mean().item())
        js = self._js_divergence(p_dense, p_used)
        rel_dense = float(((out_used - out_dense).norm() / out_dense.norm().clamp_min(1e-8)).item())
        rel_fresh = float(((out_used - out_fresh).norm() / out_fresh.norm().clamp_min(1e-8)).item())

        rec = StepTelemetry(
            step_idx=step_idx,
            seq_len_blocks=seq_len_blocks,
            did_full_refresh=cost.did_full_refresh,
            trigger_reason=cost.trigger_reason,
            staleness_steps=cost.staleness_steps,
            jaccard_vs_prev=j_prev,
            jaccard_vs_fresh=j_fresh,
            topk_overlap_vs_fresh=overlap,
            selection_drift_vs_ref=1.0 - j_ref,
            spearman_rank_vs_fresh=rho,
            kendall_rank_vs_fresh=tau,
            retained_attention_mass=amr_used,
            fresh_retained_attention_mass=amr_fresh,
            js_divergence_vs_dense=js,
            output_rel_l2_vs_dense=rel_dense,
            output_rel_l2_vs_fresh=rel_fresh,
            cost=cost,
        )
        self.records.append(rec)
        self._prev_selected = sel_set
        return rec

    def summary(self) -> dict[str, Any]:
        if not self.records:
            return {"n_steps": 0}
        n = len(self.records)
        refreshes = sum(1 for r in self.records if r.did_full_refresh)
        return {
            "n_steps": n,
            "full_refresh_rate": round(refreshes / n, 4),
            "mean_staleness_steps": round(float(np.mean([r.staleness_steps for r in self.records])), 3),
            "mean_jaccard_vs_prev": round(float(np.mean([r.jaccard_vs_prev for r in self.records])), 4),
            "mean_jaccard_vs_fresh": round(float(np.mean([r.jaccard_vs_fresh for r in self.records])), 4),
            "min_jaccard_vs_fresh": round(float(np.min([r.jaccard_vs_fresh for r in self.records])), 4),
            "mean_topk_overlap_vs_fresh": round(float(np.mean([r.topk_overlap_vs_fresh for r in self.records])), 4),
            "mean_retained_mass": round(float(np.mean([r.retained_attention_mass for r in self.records])), 4),
            "min_retained_mass": round(float(np.min([r.retained_attention_mass for r in self.records])), 4),
            "mean_fresh_retained_mass": round(float(np.mean([r.fresh_retained_attention_mass for r in self.records])), 4),
            "mean_amr_loss_vs_fresh": round(
                float(np.mean([r.fresh_retained_attention_mass - r.retained_attention_mass for r in self.records])), 5
            ),
            "max_amr_loss_vs_fresh": round(
                float(np.max([r.fresh_retained_attention_mass - r.retained_attention_mass for r in self.records])), 5
            ),
            "mean_js_divergence_vs_dense": round(float(np.mean([r.js_divergence_vs_dense for r in self.records])), 5),
            "mean_output_rel_l2_vs_dense": round(float(np.mean([r.output_rel_l2_vs_dense for r in self.records])), 5),
            "max_output_rel_l2_vs_dense": round(float(np.max([r.output_rel_l2_vs_dense for r in self.records])), 5),
            "mean_output_rel_l2_vs_fresh": round(float(np.mean([r.output_rel_l2_vs_fresh for r in self.records])), 5),
            "max_output_rel_l2_vs_fresh": round(float(np.max([r.output_rel_l2_vs_fresh for r in self.records])), 5),
            "total_selection_and_trigger_flops": int(sum(r.cost.total_selection_and_trigger_flops for r in self.records)),
            "total_selection_and_trigger_bytes": int(sum(r.cost.total_selection_and_trigger_bytes for r in self.records)),
        }


class TemporalSelectionReuser:
    """CPU reference implementation of all 8 R5 temporal selection reuse policies."""

    def __init__(
        self,
        config: TemporalReuseConfig,
        *,
        h_idx: int = 4,
        d_idx: int = 64,
        bytes_per_idx_elem: int = 1,  # INT8 Indexer default (2 for BF16)
    ) -> None:
        self.config = config
        self.h_idx = int(h_idx)
        self.d_idx = int(d_idx)
        self.bytes_per_idx_elem = int(bytes_per_idx_elem)
        self.reset()

    def reset(self) -> None:
        self._ref_step: int = -1
        self._ref_q: torch.Tensor | None = None
        self._ref_topk: torch.LongTensor | None = None
        self._ref_pool: torch.LongTensor | None = None
        self._ref_scores: torch.Tensor | None = None
        self._ref_confidence: float | None = None
        self._ema_scores: torch.Tensor | None = None
        self._cur_interval: int = int(self.config.refresh_interval)
        self._ref_n_blocks: int = 0

    def _score_subset(self, q_idx: torch.Tensor, k_blk: torch.Tensor, subset: torch.LongTensor) -> torch.Tensor:
        # q_idx: [H_idx, D_idx], k_blk: [N_blk, D_idx]
        ks = k_blk.index_select(0, subset)
        return F.relu(torch.matmul(q_idx, ks.transpose(0, 1))).sum(dim=0)

    def _score_all(self, q_idx: torch.Tensor, k_blk: torch.Tensor, n_blocks: int) -> torch.Tensor:
        return F.relu(torch.matmul(q_idx, k_blk[:n_blocks].transpose(0, 1))).sum(dim=0)

    def _topk_with_sinks(self, scores: torch.Tensor, k_blocks: int) -> torch.LongTensor:
        n_blk = int(scores.numel())
        k_eff = min(k_blocks, n_blk)
        s = min(self.config.mandatory_sink_blocks, k_eff)
        sc = scores.clone()
        if s > 0:
            sc[:s] = float("inf")
        return torch.topk(sc, k=k_eff, dim=0).indices.to(torch.long)

    def _topk_from_pool_with_sinks(
        self, union_pool: torch.LongTensor, pool_scores: torch.Tensor, k_blocks: int
    ) -> torch.LongTensor:
        n_u = int(union_pool.numel())
        k_eff = min(k_blocks, n_u)
        sc = pool_scores.clone()
        if self.config.mandatory_sink_blocks > 0:
            is_sink = union_pool < self.config.mandatory_sink_blocks
            sc = torch.where(is_sink, torch.full_like(sc, float("inf")), sc)
        loc_top = torch.topk(sc, k=k_eff, dim=0).indices
        return union_pool.index_select(0, loc_top)

    def _pool_union_with_new(self, base_pool: torch.LongTensor, n_blocks: int) -> torch.LongTensor:
        parts = [base_pool]
        if self.config.mandatory_sink_blocks > 0:
            parts.append(torch.arange(min(self.config.mandatory_sink_blocks, n_blocks), dtype=torch.long))
        if self.config.include_newly_completed_blocks and n_blocks > self._ref_n_blocks:
            parts.append(torch.arange(self._ref_n_blocks, n_blocks, dtype=torch.long))
        # Always include the most recent completed block (causal tail protection)
        if n_blocks > 0:
            parts.append(torch.tensor([n_blocks - 1], dtype=torch.long))
        return torch.unique(torch.cat(parts, dim=0))

    @staticmethod
    def _query_cosine_drift(q_a: torch.Tensor, q_b: torch.Tensor) -> float:
        a = q_a.reshape(-1).to(torch.float32)
        b = q_b.reshape(-1).to(torch.float32)
        return float((1.0 - F.cosine_similarity(a, b, dim=0, eps=1e-8)).clamp(0.0, 2.0).item())

    def select_step(
        self,
        *,
        step_idx: int,
        q_idx: torch.Tensor,
        k_blk: torch.Tensor,
        n_blocks: int,
        k_blocks: int,
        c_blocks: int,
    ) -> tuple[torch.LongTensor, torch.LongTensor, torch.Tensor, StepCostAccounting]:
        """Return (selected_k_blocks, candidate_c_blocks, effective_scores [n_blocks], cost)."""
        c_eff = min(max(c_blocks, k_blocks), n_blocks)
        k_eff = min(k_blocks, n_blocks)
        flops_per_block = 2 * self.h_idx * self.d_idx
        bytes_per_block = self.d_idx * self.bytes_per_idx_elem
        drift_flops = 4 * self.h_idx * self.d_idx
        drift_bytes = 2 * self.h_idx * self.d_idx * 2  # ref + cur q_idx BF16

        # Inert feature flag OR fresh baseline -> exact standard HHSA full leader scan
        if (not self.config.enabled) or self.config.policy == "fresh_baseline":
            scores = self._score_all(q_idx, k_blk, n_blocks)
            pool = self._topk_with_sinks(scores, c_eff)
            topk = self._topk_with_sinks(scores, k_eff)
            cost = StepCostAccounting(
                full_scan_blocks=n_blocks,
                pool_rescore_blocks=0,
                trigger_check_flops=0,
                selection_flops=n_blocks * flops_per_block,
                indexer_read_bytes=n_blocks * bytes_per_block,
                trigger_read_bytes=0,
                did_full_refresh=True,
                trigger_reason="disabled_or_fresh",
                staleness_steps=0,
            )
            return topk, pool, scores, cost

        pol = self.config.policy
        # Layer-dependent policy forces fresh scan on volatile/critical layers
        if pol == "layer_dependent_refresh" and self.config.layer_is_volatile:
            scores = self._score_all(q_idx, k_blk, n_blocks)
            pool = self._topk_with_sinks(scores, c_eff)
            topk = self._topk_with_sinks(scores, k_eff)
            self._store_ref(step_idx, q_idx, topk, pool, scores, n_blocks)
            return (
                topk,
                pool,
                scores,
                StepCostAccounting(
                    full_scan_blocks=n_blocks,
                    pool_rescore_blocks=0,
                    trigger_check_flops=0,
                    selection_flops=n_blocks * flops_per_block,
                    indexer_read_bytes=n_blocks * bytes_per_block,
                    trigger_read_bytes=0,
                    did_full_refresh=True,
                    trigger_reason="volatile_layer_always_fresh",
                    staleness_steps=0,
                ),
            )

        # First step always initializes reference state
        if self._ref_pool is None or self._ref_topk is None or self._ref_q is None:
            scores = self._score_all(q_idx, k_blk, n_blocks)
            pool = self._topk_with_sinks(scores, c_eff)
            topk = self._topk_with_sinks(scores, k_eff)
            self._store_ref(step_idx, q_idx, topk, pool, scores, n_blocks)
            return (
                topk,
                pool,
                scores,
                StepCostAccounting(
                    full_scan_blocks=n_blocks,
                    pool_rescore_blocks=0,
                    trigger_check_flops=0,
                    selection_flops=n_blocks * flops_per_block,
                    indexer_read_bytes=n_blocks * bytes_per_block,
                    trigger_read_bytes=0,
                    did_full_refresh=True,
                    trigger_reason="init",
                    staleness_steps=0,
                ),
            )

        staleness = step_idx - self._ref_step
        trigger_flops = 0
        trigger_bytes = 0
        need_full = False
        reason = "reuse"

        # Policy 1: previous_reuse (reuses ref_topk + mandatory sinks + newly completed blocks, never truncating sinks/new!)
        if pol == "previous_reuse":
            sinks = list(range(min(self.config.mandatory_sink_blocks, n_blocks)))
            new_blks = list(range(self._ref_n_blocks, n_blocks)) if (self.config.include_newly_completed_blocks and n_blocks > self._ref_n_blocks) else []
            if n_blocks > 0 and (n_blocks - 1) not in new_blks:
                new_blks.append(n_blocks - 1)
            protected = list(dict.fromkeys(sinks + new_blks))[:k_eff]
            prot_set = set(protected)
            rest = [int(x) for x in self._ref_topk.tolist() if int(x) not in prot_set and int(x) < n_blocks]
            chosen = (protected + rest)[:k_eff]
            topk = torch.tensor(chosen, dtype=torch.long)
            eff_scores = torch.zeros(n_blocks, dtype=torch.float32)
            eff_scores[: min(n_blocks, self._ref_scores.numel())] = self._ref_scores[: min(n_blocks, self._ref_scores.numel())]
            return (
                topk,
                self._ref_pool,
                eff_scores,
                StepCostAccounting(
                    full_scan_blocks=0,
                    pool_rescore_blocks=0,
                    trigger_check_flops=0,
                    selection_flops=0,
                    indexer_read_bytes=0,
                    trigger_read_bytes=0,
                    did_full_refresh=False,
                    trigger_reason="previous_reuse",
                    staleness_steps=staleness,
                ),
            )

        # Policy 2: periodic_full (pure fixed-interval reuse of ref_topk + new tail, ZERO pool rerank between refreshes!)
        if pol == "periodic_full":
            if staleness >= self.config.refresh_interval:
                need_full, reason = True, "periodic_interval"
            else:
                sinks = list(range(min(self.config.mandatory_sink_blocks, n_blocks)))
                new_blks = list(range(self._ref_n_blocks, n_blocks)) if (self.config.include_newly_completed_blocks and n_blocks > self._ref_n_blocks) else []
                if n_blocks > 0 and (n_blocks - 1) not in new_blks:
                    new_blks.append(n_blocks - 1)
                protected = list(dict.fromkeys(sinks + new_blks))[:k_eff]
                prot_set = set(protected)
                rest = [int(x) for x in self._ref_topk.tolist() if int(x) not in prot_set and int(x) < n_blocks]
                topk = torch.tensor((protected + rest)[:k_eff], dtype=torch.long)
                eff_scores = torch.zeros(n_blocks, dtype=torch.float32)
                eff_scores[: min(n_blocks, self._ref_scores.numel())] = self._ref_scores[: min(n_blocks, self._ref_scores.numel())]
                return (
                    topk,
                    self._ref_pool,
                    eff_scores,
                    StepCostAccounting(
                        full_scan_blocks=0,
                        pool_rescore_blocks=0,
                        trigger_check_flops=0,
                        selection_flops=0,
                        indexer_read_bytes=0,
                        trigger_read_bytes=0,
                        did_full_refresh=False,
                        trigger_reason="periodic_zero_rerank_reuse",
                        staleness_steps=staleness,
                    ),
                )

        # Policy 7 (non-volatile): layer_dependent_refresh (shorter refresh interval tau//2 with pool rerank on stable layers)
        if pol == "layer_dependent_refresh":
            eff_tau = max(2, self.config.refresh_interval // 2)
            if staleness >= eff_tau:
                need_full, reason = True, "layer_dependent_interval"

        # Policy 3: partial_candidate_refresh (reranks cached pool C + new blocks every step, full scan every tau)
        elif pol == "partial_candidate_refresh":
            if staleness >= self.config.refresh_interval:
                need_full, reason = True, "periodic_interval"

        # Policy 4a: confidence_refresh_pool (check confidence ONLY on cached pool in O(C/r)!)
        elif pol == "confidence_refresh_pool":
            union_pool = self._pool_union_with_new(self._ref_pool, n_blocks)
            n_u = int(union_pool.numel())
            pool_sc = self._score_subset(q_idx, k_blk, union_pool)
            trigger_flops += n_u * flops_per_block
            trigger_bytes += n_u * bytes_per_block
            cur_conf = float(torch.topk(pool_sc, k=min(k_eff, n_u)).values.mean().item())
            ref_conf = max(1e-6, float(self._ref_confidence or cur_conf))
            if cur_conf < self.config.confidence_drop_ratio * ref_conf or staleness >= self.config.max_interval:
                need_full = True
                reason = "pool_confidence_drop" if cur_conf < self.config.confidence_drop_ratio * ref_conf else "max_interval"
            else:
                topk = self._topk_from_pool_with_sinks(union_pool, pool_sc, k_eff)
                eff_scores = torch.zeros(n_blocks, dtype=torch.float32)
                eff_scores.index_copy_(0, union_pool, pool_sc)
                return (
                    topk,
                    union_pool,
                    eff_scores,
                    StepCostAccounting(
                        full_scan_blocks=0,
                        pool_rescore_blocks=n_u,
                        trigger_check_flops=trigger_flops,
                        selection_flops=0,
                        indexer_read_bytes=0,
                        trigger_read_bytes=trigger_bytes,
                        did_full_refresh=False,
                        trigger_reason="pool_confidence_ok",
                        staleness_steps=staleness,
                    ),
                )

        # Policy 4b (Negative Control): confidence_refresh_full_scan (checks full S blocks -> zero savings!)
        elif pol == "confidence_refresh_full_scan":
            full_sc = self._score_all(q_idx, k_blk, n_blocks)
            trigger_flops += n_blocks * flops_per_block
            trigger_bytes += n_blocks * bytes_per_block
            # Even if it "reuses", it ALREADY paid full O(S) scan!
            pool = self._topk_with_sinks(full_sc, c_eff)
            topk = self._topk_with_sinks(full_sc, k_eff)
            self._store_ref(step_idx, q_idx, topk, pool, full_sc, n_blocks)
            return (
                topk,
                pool,
                full_sc,
                StepCostAccounting(
                    full_scan_blocks=n_blocks,
                    pool_rescore_blocks=0,
                    trigger_check_flops=trigger_flops,
                    selection_flops=0,
                    indexer_read_bytes=0,
                    trigger_read_bytes=trigger_bytes,
                    did_full_refresh=True,
                    trigger_reason="full_scan_check_no_savings",
                    staleness_steps=0,
                ),
            )

        # Policy 5: query_drift_refresh (O(D) cosine drift check against ref query)
        elif pol == "query_drift_refresh":
            drift = self._query_cosine_drift(self._ref_q, q_idx)
            trigger_flops += drift_flops
            trigger_bytes += drift_bytes
            if drift > self.config.query_drift_threshold or staleness >= self.config.max_interval:
                need_full = True
                reason = "query_drift" if drift > self.config.query_drift_threshold else "max_interval"

        # Policy 6: adaptive_interval (AIMD backoff on low drift, reset to min_interval on drift/drop)
        elif pol == "adaptive_interval":
            drift = self._query_cosine_drift(self._ref_q, q_idx)
            trigger_flops += drift_flops
            trigger_bytes += drift_bytes
            if drift > self.config.query_drift_threshold:
                need_full, reason = True, "adaptive_drift_reset"
                self._cur_interval = max(self.config.min_interval, self._cur_interval // 2)
            elif staleness >= self._cur_interval:
                need_full, reason = True, "adaptive_interval_reached"
                self._cur_interval = min(self.config.max_interval, self._cur_interval + 1)

        # Policy 8: leader_follower_temporal_ema (O(D) query drift + pool-margin dual guard + EMA smoothed scores!)
        elif pol == "leader_follower_temporal_ema":
            drift = self._query_cosine_drift(self._ref_q, q_idx)
            trigger_flops += drift_flops
            trigger_bytes += drift_bytes
            if drift > self.config.query_drift_threshold:
                need_full, reason = True, "dual_guard_query_drift"
            elif staleness >= self.config.max_interval:
                need_full, reason = True, "dual_guard_max_interval"
            else:
                union_pool = self._pool_union_with_new(self._ref_pool, n_blocks)
                n_u = int(union_pool.numel())
                pool_sc = self._score_subset(q_idx, k_blk, union_pool)
                trigger_flops += n_u * flops_per_block
                trigger_bytes += n_u * bytes_per_block
                cur_conf = float(torch.topk(pool_sc, k=min(k_eff, n_u)).values.mean().item())
                ref_conf = max(1e-6, float(self._ref_confidence or cur_conf))
                if cur_conf < self.config.confidence_drop_ratio * ref_conf:
                    need_full, reason = True, "dual_guard_pool_confidence_drop"
                else:
                    # Blend EMA historical score with live pool score for anticipation & stability
                    ema_prev = torch.zeros(n_u, dtype=torch.float32)
                    valid_old = union_pool < self._ema_scores.numel()
                    if bool(valid_old.any()):
                        ema_prev[valid_old] = self._ema_scores.index_select(0, union_pool[valid_old])
                    blended = self.config.ema_alpha * pool_sc + (1.0 - self.config.ema_alpha) * ema_prev
                    # Give newly completed blocks full live weight (no zero-EMA drag!)
                    blended = torch.where(valid_old, blended, pool_sc)
                    topk = self._topk_from_pool_with_sinks(union_pool, blended, k_eff)
                    eff_scores = torch.zeros(n_blocks, dtype=torch.float32)
                    eff_scores.index_copy_(0, union_pool, blended)
                    return (
                        topk,
                        union_pool,
                        eff_scores,
                        StepCostAccounting(
                            full_scan_blocks=0,
                            pool_rescore_blocks=n_u,
                            trigger_check_flops=trigger_flops,
                            selection_flops=0,
                            indexer_read_bytes=0,
                            trigger_read_bytes=trigger_bytes,
                            did_full_refresh=False,
                            trigger_reason="dual_guard_pool_ema_reuse",
                            staleness_steps=staleness,
                        ),
                    )

        if need_full:
            scores = self._score_all(q_idx, k_blk, n_blocks)
            pool = self._topk_with_sinks(scores, c_eff)
            topk = self._topk_with_sinks(scores, k_eff)
            self._store_ref(step_idx, q_idx, topk, pool, scores, n_blocks)
            return (
                topk,
                pool,
                scores,
                StepCostAccounting(
                    full_scan_blocks=n_blocks,
                    pool_rescore_blocks=0,
                    trigger_check_flops=trigger_flops,
                    selection_flops=n_blocks * flops_per_block,
                    indexer_read_bytes=n_blocks * bytes_per_block,
                    trigger_read_bytes=trigger_bytes,
                    did_full_refresh=True,
                    trigger_reason=reason,
                    staleness_steps=0,
                ),
            )

        # Reuse path for periodic_full / partial_candidate_refresh / query_drift_refresh / adaptive_interval / layer_dependent:
        # Union cached pool C with newly completed blocks & rerank Top-K inside the union (exact Candidate I semantics!)
        union_pool = self._pool_union_with_new(self._ref_pool, n_blocks)
        n_u = int(union_pool.numel())
        pool_sc = self._score_subset(q_idx, k_blk, union_pool)
        topk = self._topk_from_pool_with_sinks(union_pool, pool_sc, k_eff)
        eff_scores = torch.zeros(n_blocks, dtype=torch.float32)
        eff_scores.index_copy_(0, union_pool, pool_sc)
        return (
            topk,
            union_pool,
            eff_scores,
            StepCostAccounting(
                full_scan_blocks=0,
                pool_rescore_blocks=n_u,
                trigger_check_flops=trigger_flops,
                selection_flops=n_u * flops_per_block,
                indexer_read_bytes=n_u * bytes_per_block,
                trigger_read_bytes=trigger_bytes,
                did_full_refresh=False,
                trigger_reason="pool_union_rerank_reuse",
                staleness_steps=staleness,
            ),
        )

    def _store_ref(
        self,
        step_idx: int,
        q_idx: torch.Tensor,
        topk: torch.LongTensor,
        pool: torch.LongTensor,
        scores: torch.Tensor,
        n_blocks: int,
    ) -> None:
        self._ref_step = int(step_idx)
        self._ref_q = q_idx.detach().clone()
        self._ref_topk = topk.detach().clone()
        self._ref_pool = pool.detach().clone()
        self._ref_scores = scores.detach().clone()
        self._ref_confidence = float(scores.index_select(0, topk).mean().item()) if topk.numel() else 0.0
        self._ref_n_blocks = int(n_blocks)
        if self._ema_scores is None or self._ema_scores.numel() < n_blocks:
            new_ema = scores.detach().clone()
            if self._ema_scores is not None:
                m = self._ema_scores.numel()
                new_ema[:m] = self.config.ema_alpha * scores[:m] + (1.0 - self.config.ema_alpha) * self._ema_scores
            self._ema_scores = new_ema
        else:
            self._ema_scores[:n_blocks] = (
                self.config.ema_alpha * scores + (1.0 - self.config.ema_alpha) * self._ema_scores[:n_blocks]
            )
