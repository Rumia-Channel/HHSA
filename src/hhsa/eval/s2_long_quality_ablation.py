"""BF16 long-context sparsity root-cause ablation (dev split only, sealed_test untouched).

Isolates the cause of 32K/128K sparsity delta-NLL degradation on identical PG-19 dev books
and custom RULER-style dev retrieval samples via:
  1. K/C budget ablation (Selective g4 4L):
       - K512/C2048  (8/32 blocks, block_size=64 tokens)
       - K1024/C2048 (16/32 blocks)
       - K1024/C4096 (16/64 blocks)
       - K2048/C8192 (32/128 blocks)
  2. Sharing structure ablation:
       - Independent QSA 8L vs Selective g4 4L (at K512/C2048 and K1024/C4096)
  3. Streaming Block Oracle Top-K (zero O(L^2) attention matrix materialization):
       - Oracle 8L K512 / K1024 / K2048 matched to HHSA block granularity (64 tokens),
         GQA head-mean block mass, and active current-block recent tail.
  4. Metrics:
       - Teacher-forced Paired delta-NLL with book-level Paired-t & cluster bootstrap 95% CIs
         (exploratory diagnostic only; never token-independence assumption)
       - Exact Streaming Attention Mass Recall (AMR) per layer (leader vs follower)
       - Sink block-0 selection rate
       - Evidence Recall on custom RULER-style dev tasks
       - Full-Model CUDA Graph steady-state Decode latency (ms/tok)
  5. Shared Prefill with strict per-arm state restoration (Main KV tail zeroing & prefix
     checksum verification, GDN conv/recurrent state restoration, 8L Indexer cache tail
     restoration, cache_position reset) and incremental JSONL persistence per (sample, arm).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import time
from dataclasses import dataclass, field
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
from hhsa.core.indexer import IndexerBank
from hhsa.eval.e2e_benchmark import HOSTS
from hhsa.eval.s1_stage_b_optimized import (
    DEFAULT_F2L,
    AuditedFullModelGraphRunner,
    StaticDenseTritonGraphBackend,
    _log,
    _restore_gdn_states_inplace,
    _restore_inplace_pairs,
    _restore_static_cache_lengths_inplace,
    _summarize_samples,
)
from hhsa.eval.s2_long_quality_eval import (
    A100_80GB_USD_PER_SEC,
    QualitySample,
    build_decoy_resistance_sample,
    build_mk_niah_sample,
    compute_indexer_attribution,
    load_split_documents,
    score_retrieval_sample,
)
from hhsa.kernels.triton_fused_selection import (
    direct_expand_block_slots_to_tokens,
    fused_leader_score_select_expand,
)
from hhsa.utils.device import synchronize


# Exact two-sided Student's t critical values for 95% CI (alpha=0.05) by df
_T_CRIT_95: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    15: 2.131450,
    20: 2.085963,
}


def _t_crit_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 20:
        return 1.959964
    # Linear interpolation between nearest tabulated dfs
    keys = sorted(_T_CRIT_95.keys())
    for lo, hi in zip(keys[:-1], keys[1:]):
        if lo < df < hi:
            frac = (df - lo) / (hi - lo)
            return _T_CRIT_95[lo] + frac * (_T_CRIT_95[hi] - _T_CRIT_95[lo])
    return 1.959964


@dataclass(frozen=True)
class AblationArmSpec:
    name: str
    kind: str  # "dense" | "hhsa" | "oracle"
    sharing_mode: str  # "dense" | "selective_g4_4L" | "independent_qsa_8L" | "oracle_8L"
    k_tokens: int | None
    c_tokens: int | None
    block_size: int = 4
    enforce_sink_in_sel: bool = True
    benchmark_graph_speed: bool = False

    def budget_dict(self) -> dict[str, Any]:
        if self.k_tokens is None:
            return {
                "unit_policy": "dense_full_context",
                "block_size_tokens": self.block_size,
                "k_tokens": None,
                "k_blocks": None,
                "c_tokens": None,
                "c_blocks": None,
                "enforce_sink_in_sel": None,
            }
        r = self.block_size
        return {
            "unit_policy": "K_and_C_specified_in_tokens_and_blocks",
            "block_size_tokens": r,
            "k_tokens": self.k_tokens,
            "k_blocks": self.k_tokens // r,
            "c_tokens": self.c_tokens,
            "c_blocks": (self.c_tokens // r) if self.c_tokens is not None else None,
            "mandatory_sink_blocks": 1,
            "enforce_sink_in_sel": self.enforce_sink_in_sel,
            "effective_past_blocks_formula": f"floor((k_tokens - active_tail_len) / {r}) + active_tail_block(1..{r} tok)",
        }


def build_ablation_arms(block_size: int, arm_set: str = "full") -> tuple[AblationArmSpec, ...]:
    """Build granularity-unified AblationArmSpecs using the actual Indexer `block_size`."""
    r = int(block_size)
    if arm_set == "structural_128k":
        return (
            AblationArmSpec("dense_bf16", "dense", "dense", None, None, r, True, False),
            AblationArmSpec("hhsa_g4_k2048_c8192", "hhsa", "selective_g4_4L", 2048, 8192, r, True, False),
            AblationArmSpec("hhsa_indep8l_k2048_c8192", "hhsa", "independent_qsa_8L", 2048, 8192, r, True, False),
            AblationArmSpec(f"oracle_8l_blk{r}_k2048", "oracle", "oracle_8L", 2048, None, r, True, False),
            AblationArmSpec("hhsa_g4_k4096_c16384", "hhsa", "selective_g4_4L", 4096, 16384, r, True, False),
            AblationArmSpec("hhsa_indep8l_k4096_c16384", "hhsa", "independent_qsa_8L", 4096, 16384, r, True, False),
            AblationArmSpec(f"oracle_8l_blk{r}_k4096", "oracle", "oracle_8L", 4096, None, r, True, False),
        )
    if arm_set == "distill_screen_k2k4":
        return (
            AblationArmSpec("dense_bf16", "dense", "dense", None, None, r, True, False),
            AblationArmSpec("hhsa_g4_k2048_c8192", "hhsa", "selective_g4_4L", 2048, 8192, r, True, False),
            AblationArmSpec("hhsa_g4_k4096_c16384", "hhsa", "selective_g4_4L", 4096, 16384, r, True, False),
        )
    if arm_set == "distill_screen":
        return (
            AblationArmSpec("dense_bf16", "dense", "dense", None, None, r, True, False),
            AblationArmSpec("hhsa_g4_k512_c2048", "hhsa", "selective_g4_4L", 512, 2048, r, True, False),
            AblationArmSpec("hhsa_g4_k2048_c8192", "hhsa", "selective_g4_4L", 2048, 8192, r, True, False),
        )
    if arm_set == "k_sweep_speed":
        return (
            AblationArmSpec("dense_bf16", "dense", "dense", None, None, r, True, True),
            AblationArmSpec("hhsa_g4_k512_c2048", "hhsa", "selective_g4_4L", 512, 2048, r, True, True),
            AblationArmSpec("hhsa_g4_k1024_c4096", "hhsa", "selective_g4_4L", 1024, 4096, r, True, True),
            AblationArmSpec("hhsa_g4_k2048_c8192", "hhsa", "selective_g4_4L", 2048, 8192, r, True, True),
        )
    if arm_set == "128k_followup":
        return (
            AblationArmSpec("dense_bf16", "dense", "dense", None, None, r, True, False),
            AblationArmSpec("hhsa_g4_k512_c2048_oldsink", "hhsa", "selective_g4_4L", 512, 2048, r, False, False),
            AblationArmSpec("hhsa_g4_k512_c2048_sinkfix", "hhsa", "selective_g4_4L", 512, 2048, r, True, False),
            AblationArmSpec("hhsa_g4_k1024_c4096_sinkfix", "hhsa", "selective_g4_4L", 1024, 4096, r, True, False),
            AblationArmSpec("hhsa_g4_k2048_c8192_sinkfix", "hhsa", "selective_g4_4L", 2048, 8192, r, True, False),
            AblationArmSpec(f"oracle_8l_blk{r}_k512_sinkfix", "oracle", "oracle_8L", 512, None, r, True, False),
            AblationArmSpec(f"oracle_8l_blk{r}_k2048_sinkfix", "oracle", "oracle_8L", 2048, None, r, True, False),
        )
    return (
        AblationArmSpec("dense_bf16", "dense", "dense", None, None, r, True, True),
        AblationArmSpec("hhsa_g4_k512_c2048", "hhsa", "selective_g4_4L", 512, 2048, r, True, True),
        AblationArmSpec("hhsa_g4_k1024_c2048", "hhsa", "selective_g4_4L", 1024, 2048, r, True, True),
        AblationArmSpec("hhsa_g4_k1024_c4096", "hhsa", "selective_g4_4L", 1024, 4096, r, True, True),
        AblationArmSpec("hhsa_g4_k2048_c8192", "hhsa", "selective_g4_4L", 2048, 8192, r, True, True),
        AblationArmSpec("hhsa_indep8l_k512_c2048", "hhsa", "independent_qsa_8L", 512, 2048, r, True, True),
        AblationArmSpec("hhsa_indep8l_k1024_c4096", "hhsa", "independent_qsa_8L", 1024, 4096, r, True, True),
        AblationArmSpec(f"oracle_8l_blk{r}_k512", "oracle", "oracle_8L", 512, None, r, True, False),
        AblationArmSpec(f"oracle_8l_blk{r}_k1024", "oracle", "oracle_8L", 1024, None, r, True, False),
        AblationArmSpec(f"oracle_8l_blk{r}_k2048", "oracle", "oracle_8L", 2048, None, r, True, False),
    )


ABLATION_ARMS: tuple[AblationArmSpec, ...] = build_ablation_arms(block_size=4, arm_set="full")


def compute_book_level_paired_delta_stats(
    cand_by_book: Mapping[str, list[float]],
    ref_by_book: Mapping[str, list[float]],
    *,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 20261212,
) -> dict[str, Any]:
    """Compute book-level Paired delta-NLL stats respecting within-book token dependence.

    Each book is treated as one cluster observation (mean delta across its evaluated tokens).
    Reports exact Student's t 95% CI (df = n_books - 1) and book-level cluster bootstrap 95% CI.
    """
    common_ids = sorted(set(cand_by_book.keys()) & set(ref_by_book.keys()))
    if not common_ids:
        return {
            "n_books": 0,
            "total_tokens": 0,
            "mean_delta": None,
            "ci_interpretation": "exploratory_diagnostic_only_small_book_count_NOT_statistical_non_inferiority_proof",
        }

    book_deltas: dict[str, float] = {}
    book_cand_means: list[float] = []
    book_ref_means: list[float] = []
    total_tokens = 0
    for bid in common_ids:
        c_toks = cand_by_book[bid]
        r_toks = ref_by_book[bid]
        if len(c_toks) != len(r_toks) or not c_toks:
            continue
        deltas = [c - r for c, r in zip(c_toks, r_toks)]
        book_deltas[bid] = statistics.fmean(deltas)
        book_cand_means.append(statistics.fmean(c_toks))
        book_ref_means.append(statistics.fmean(r_toks))
        total_tokens += len(deltas)

    vals = [book_deltas[bid] for bid in sorted(book_deltas.keys())]
    n_books = len(vals)
    if n_books == 0:
        return {
            "n_books": 0,
            "total_tokens": 0,
            "mean_delta": None,
            "ci_interpretation": "exploratory_diagnostic_only_small_book_count_NOT_statistical_non_inferiority_proof",
        }

    mean_d = statistics.fmean(vals)
    med_d = statistics.median(vals)
    if n_books > 1:
        std_b = statistics.stdev(vals)
        se_b = std_b / math.sqrt(n_books)
        t_val = _t_crit_95(n_books - 1)
        t_ci95 = [round(mean_d - t_val * se_b, 6), round(mean_d + t_val * se_b, 6)]
        rng = random.Random(bootstrap_seed)
        boot_means: list[float] = []
        for _ in range(n_bootstrap):
            sample = [vals[rng.randrange(n_books)] for _ in range(n_books)]
            boot_means.append(sum(sample) / n_books)
        boot_means.sort()
        lo_idx = int(0.025 * (n_bootstrap - 1))
        hi_idx = int(0.975 * (n_bootstrap - 1))
        boot_ci95 = [round(boot_means[lo_idx], 6), round(boot_means[hi_idx], 6)]
    else:
        std_b = 0.0
        se_b = 0.0
        t_ci95 = None
        boot_ci95 = None

    return {
        "n_books": n_books,
        "total_tokens": total_tokens,
        "mean_delta": round(mean_d, 6),
        "median_book_delta": round(med_d, 6),
        "std_across_books": round(std_b, 6),
        "se_across_books": round(se_b, 6),
        "min_book_delta": round(min(vals), 6),
        "max_book_delta": round(max(vals), 6),
        "book_paired_t_ci95": t_ci95,
        "book_cluster_bootstrap_ci95": boot_ci95,
        "cand_mean_nll": round(statistics.fmean(book_cand_means), 6),
        "ref_mean_nll": round(statistics.fmean(book_ref_means), 6),
        "per_book_delta": {k: round(v, 6) for k, v in sorted(book_deltas.items())},
        "ci_interpretation": "exploratory_diagnostic_only_small_book_count_NOT_statistical_non_inferiority_proof",
    }


@torch.no_grad()
def streaming_block_attention_mass(
    q: torch.Tensor,
    k: torch.Tensor,
    q_pos: int,
    *,
    scaling: float,
    block_size: int = 64,
    chunk_blocks: int = 32,
) -> tuple[torch.Tensor, float]:
    """Compute exact per-block attention mass [q_blk] (GQA head-mean) and active tail mass.

    Streams over past KV blocks in fixed chunks (`chunk_blocks * block_size` tokens) so peak
    scratch memory is O(Hq * chunk_blocks * block_size) regardless of sequence length L.
    Never materializes the full O(L) or O(L^2) attention matrix.
    """
    hq = int(q.shape[1])
    hkv = int(k.shape[1])
    d = int(q.shape[3])
    n_rep = hq // hkv
    r = int(block_size)

    q_blk = int(q_pos) // r
    tail_start = q_blk * r
    tail_end = int(q_pos) + 1
    q_gqa = q[0, :, 0, :].reshape(hkv, n_rep, d).to(torch.float32)

    k_tail = k[0, :, tail_start:tail_end, :].to(torch.float32)
    tail_logits = torch.bmm(q_gqa, k_tail.transpose(1, 2)).reshape(hq, tail_end - tail_start) * float(scaling)
    tail_lse = torch.logsumexp(tail_logits, dim=-1)  # [Hq]

    if q_blk <= 0:
        return torch.empty((0,), dtype=torch.float32, device=q.device), 1.0

    block_lse = torch.empty((hq, q_blk), dtype=torch.float32, device=q.device)
    cb = max(1, int(chunk_blocks))
    for b0 in range(0, q_blk, cb):
        b1 = min(q_blk, b0 + cb)
        t0, t1 = b0 * r, b1 * r
        k_chunk = k[0, :, t0:t1, :].to(torch.float32)
        logits = torch.bmm(q_gqa, k_chunk.transpose(1, 2)) * float(scaling)
        logits = logits.reshape(hq, b1 - b0, r)
        block_lse[:, b0:b1] = torch.logsumexp(logits, dim=-1)

    all_lse = torch.cat([block_lse, tail_lse.unsqueeze(-1)], dim=-1)  # [Hq, q_blk + 1]
    global_lse = torch.logsumexp(all_lse, dim=-1, keepdim=True)  # [Hq, 1]
    block_mass = torch.exp(block_lse - global_lse).mean(dim=0)  # [q_blk]
    tail_mass = float(torch.exp(tail_lse - global_lse.squeeze(-1)).mean().item())
    return block_mass, tail_mass


@dataclass
class _LayerDiagAccum:
    steps: int = 0
    amr_sum: float = 0.0
    sink0_hits: int = 0
    selected_past_blocks_sum: int = 0
    oracle_amr_sum: float = 0.0
    candidate_amr_sum: float = 0.0
    candidate_recall_sum: float = 0.0
    final_selection_recall_sum: float = 0.0
    recall_steps: int = 0


class LayerDiagnosticsTracker:
    """Tracks per-layer Attention Mass Recall (AMR), Sink0 rate, Candidate Recall, and Final Selection Recall."""

    def __init__(self, full_attention_layers: Sequence[int], leader_layers: Sequence[int]) -> None:
        self.full_attention_layers = tuple(int(x) for x in full_attention_layers)
        self.leader_set = set(int(x) for x in leader_layers)
        self._layers: dict[int, _LayerDiagAccum] = {
            lid: _LayerDiagAccum() for lid in self.full_attention_layers
        }

    def reset(self) -> None:
        for lid in self.full_attention_layers:
            self._layers[lid] = _LayerDiagAccum()

    def record(
        self,
        layer_idx: int,
        amr: float,
        sink0_selected: bool,
        num_past_blocks: int,
        *,
        oracle_amr: float | None = None,
        candidate_amr: float | None = None,
        candidate_recall: float | None = None,
        final_selection_recall: float | None = None,
    ) -> None:
        acc = self._layers.setdefault(int(layer_idx), _LayerDiagAccum())
        acc.steps += 1
        acc.amr_sum += float(amr)
        acc.sink0_hits += 1 if sink0_selected else 0
        acc.selected_past_blocks_sum += int(num_past_blocks)
        if oracle_amr is not None and candidate_amr is not None and candidate_recall is not None and final_selection_recall is not None:
            acc.recall_steps += 1
            acc.oracle_amr_sum += float(oracle_amr)
            acc.candidate_amr_sum += float(candidate_amr)
            acc.candidate_recall_sum += float(candidate_recall)
            acc.final_selection_recall_sum += float(final_selection_recall)

    def summary(self) -> dict[str, Any]:
        per_layer: dict[str, dict[str, Any]] = {}
        all_amr: list[float] = []
        leader_amr: list[float] = []
        follower_amr: list[float] = []
        all_sink: list[float] = []
        leader_sink: list[float] = []
        follower_sink: list[float] = []
        all_oamr: list[float] = []
        leader_oamr: list[float] = []
        follower_oamr: list[float] = []
        all_camr: list[float] = []
        leader_camr: list[float] = []
        follower_camr: list[float] = []
        all_crec: list[float] = []
        leader_crec: list[float] = []
        follower_crec: list[float] = []
        all_frec: list[float] = []
        leader_frec: list[float] = []
        follower_frec: list[float] = []
        for lid in self.full_attention_layers:
            acc = self._layers[lid]
            if acc.steps == 0:
                continue
            role = "leader" if lid in self.leader_set else "follower"
            amr_m = acc.amr_sum / acc.steps
            sink_m = acc.sink0_hits / acc.steps
            blks_m = acc.selected_past_blocks_sum / acc.steps
            entry: dict[str, Any] = {
                "role": role,
                "steps": acc.steps,
                "amr_mean": round(amr_m, 6),
                "sink_block0_rate": round(sink_m, 4),
                "selected_past_blocks_mean": round(blks_m, 2),
            }
            all_amr.append(amr_m)
            all_sink.append(sink_m)
            if role == "leader":
                leader_amr.append(amr_m)
                leader_sink.append(sink_m)
            else:
                follower_amr.append(amr_m)
                follower_sink.append(sink_m)
            if acc.recall_steps > 0:
                oamr_m = acc.oracle_amr_sum / acc.recall_steps
                camr_m = acc.candidate_amr_sum / acc.recall_steps
                crec_m = acc.candidate_recall_sum / acc.recall_steps
                frec_m = acc.final_selection_recall_sum / acc.recall_steps
                entry["oracle_amr_mean"] = round(oamr_m, 6)
                entry["candidate_amr_mean"] = round(camr_m, 6)
                entry["candidate_recall_mean"] = round(crec_m, 6)
                entry["final_selection_recall_mean"] = round(frec_m, 6)
                all_oamr.append(oamr_m)
                all_camr.append(camr_m)
                all_crec.append(crec_m)
                all_frec.append(frec_m)
                if role == "leader":
                    leader_oamr.append(oamr_m)
                    leader_camr.append(camr_m)
                    leader_crec.append(crec_m)
                    leader_frec.append(frec_m)
                else:
                    follower_oamr.append(oamr_m)
                    follower_camr.append(camr_m)
                    follower_crec.append(crec_m)
                    follower_frec.append(frec_m)
            per_layer[f"L{lid}"] = entry
        out: dict[str, Any] = {
            "amr_all_layers_mean": round(statistics.fmean(all_amr), 6) if all_amr else None,
            "amr_leader_layers_mean": round(statistics.fmean(leader_amr), 6) if leader_amr else None,
            "amr_follower_layers_mean": round(statistics.fmean(follower_amr), 6) if follower_amr else None,
            "sink_block0_rate_all_mean": round(statistics.fmean(all_sink), 4) if all_sink else None,
            "sink_block0_rate_leader_mean": round(statistics.fmean(leader_sink), 4) if leader_sink else None,
            "sink_block0_rate_follower_mean": round(statistics.fmean(follower_sink), 4) if follower_sink else None,
            "per_layer": per_layer,
        }
        if all_oamr:
            out.update(
                {
                    "oracle_amr_all_layers_mean": round(statistics.fmean(all_oamr), 6),
                    "oracle_amr_leader_layers_mean": round(statistics.fmean(leader_oamr), 6) if leader_oamr else None,
                    "oracle_amr_follower_layers_mean": round(statistics.fmean(follower_oamr), 6) if follower_oamr else None,
                    "candidate_amr_all_layers_mean": round(statistics.fmean(all_camr), 6),
                    "candidate_amr_leader_layers_mean": round(statistics.fmean(leader_camr), 6) if leader_camr else None,
                    "candidate_amr_follower_layers_mean": round(statistics.fmean(follower_camr), 6) if follower_camr else None,
                    "candidate_recall_all_layers_mean": round(statistics.fmean(all_crec), 6),
                    "candidate_recall_leader_layers_mean": round(statistics.fmean(leader_crec), 6) if leader_crec else None,
                    "candidate_recall_follower_layers_mean": round(statistics.fmean(follower_crec), 6) if follower_crec else None,
                    "final_selection_recall_all_layers_mean": round(statistics.fmean(all_frec), 6),
                    "final_selection_recall_leader_layers_mean": round(statistics.fmean(leader_frec), 6) if leader_frec else None,
                    "final_selection_recall_follower_layers_mean": round(statistics.fmean(follower_frec), 6) if follower_frec else None,
                }
            )
        return out


class DiagnosticSparseBackend:
    """Wraps StaticFusedSparseBackend with shared 8L IndexerCache and strided Streaming AMR tracking."""

    def __init__(
        self,
        inner: StaticFusedSparseBackend,
        *,
        shared_indexer_cache: StaticIndexerKVCache,
        measure_amr: bool = True,
        amr_stride: int = 8,
        chunk_blocks: int = 1024,
    ) -> None:
        self.inner = inner
        self.inner.indexer_cache = shared_indexer_cache
        self.measure_amr = bool(measure_amr)
        self.amr_stride = max(1, int(amr_stride))
        self.chunk_blocks = int(chunk_blocks)
        self.tracker = LayerDiagnosticsTracker(inner.full_attention_layers, inner.leader_layers)
        self._layer_step_counts: dict[int, int] = {lid: 0 for lid in inner.full_attention_layers}

    def reset_arm_state(self) -> None:
        """Reset candidate buffers and diagnostics without wiping shared_indexer_cache."""
        self.inner.candidate_buf.reset()
        self.inner.gpu_q_pos.zero_()
        self.tracker.reset()
        for lid in self.inner.full_attention_layers:
            self._layer_step_counts[lid] = 0

    def snapshot_leader_diagnostics(self) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
        tok_slots: dict[int, list[int]] = {}
        pool_blocks: dict[int, list[int]] = {}
        for lid in self.inner.leader_layers:
            tok_slots[lid] = self.inner.candidate_buf.token_slots_buf(lid).view(-1).detach().to("cpu").tolist()
            pool_blocks[lid] = self.inner.candidate_buf.pool_slots_buf(lid).view(-1).detach().to("cpu").tolist()
        return tok_slots, pool_blocks

    def __call__(self, inputs: AttentionInputs, query_chunk_size: int | None = None, observer: Any = None) -> AttentionOutput:
        return self.forward(inputs)

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        out = self.inner.forward(inputs)
        if int(inputs.query.shape[2]) == 1 and self.measure_amr:
            lid = int(inputs.layer_idx)
            step_n = self._layer_step_counts.get(lid, 0)
            self._layer_step_counts[lid] = step_n + 1
            if (step_n % self.amr_stride) != 0:
                return out
            q_pos = int(inputs.query_positions.reshape(1).item())
            r = self.inner.block_size
            q_blk = q_pos // r
            tail_start = q_blk * r
            leader_id = self.inner.follower_to_leader.get(lid, lid)
            tok_slots = self.inner.candidate_buf.token_slots_buf(leader_id).view(-1)
            block_mass, tail_mass = streaming_block_attention_mass(
                inputs.query,
                inputs.key,
                q_pos,
                scaling=float(inputs.scaling),
                block_size=r,
                chunk_blocks=self.chunk_blocks,
            )
            oracle_amr: float | None = None
            candidate_amr: float | None = None
            candidate_recall: float | None = None
            final_selection_recall: float | None = None
            if q_blk > 0:
                tail_len = q_pos - q_blk * r + 1
                eff_k_blks = max(0, (self.inner.token_budget - tail_len) // r)
                k_sel = min(eff_k_blks, q_blk)
                valid_past = tok_slots[(tok_slots >= 0) & (tok_slots < tail_start)]
                if valid_past.numel() > 0:
                    past_blks = torch.unique(torch.div(valid_past.to(torch.long), r, rounding_mode="floor"))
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
                    oracle_blks = torch.topk(scores_for_topk, k=k_sel, largest=True, sorted=False).indices
                    oracle_amr = min(1.0, tail_mass + float(block_mass.index_select(0, oracle_blks).sum().item()))
                    pool_slots = self.inner.candidate_buf.pool_slots_buf(leader_id).view(-1)
                    valid_pool = torch.unique(pool_slots[(pool_slots >= 0) & (pool_slots < q_blk)].to(torch.long))
                    if valid_pool.numel() > 0:
                        candidate_amr = min(1.0, tail_mass + float(block_mass.index_select(0, valid_pool).sum().item()))
                        candidate_recall = float(torch.isin(oracle_blks, valid_pool).float().mean().item())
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
        return out


class SameHiddenStateProbeBackend:
    """Wraps Dense decode to measure Oracle vs Independent 8L vs Selective g4 on IDENTICAL (h, Q, K, V)."""

    def __init__(
        self,
        dense_inner: StaticDenseTritonGraphBackend,
        *,
        bank: IndexerBank,
        shared_indexer_cache: StaticIndexerKVCache,
        full_attention_layers: Sequence[int],
        follower_to_leader: Mapping[int, int],
        budgets: Sequence[int],
        block_size: int = 4,
        amr_stride: int = 8,
        chunk_blocks: int = 1024,
        device: torch.device,
    ) -> None:
        self.dense_inner = dense_inner
        self.bank = bank
        self.indexer_cache = shared_indexer_cache
        self.full_attention_layers = tuple(int(x) for x in full_attention_layers)
        self.follower_to_leader = {int(k): int(v) for k, v in follower_to_leader.items()}
        self.leader_set = set(self.full_attention_layers) - set(self.follower_to_leader.keys())
        self.budgets = tuple(int(b) for b in budgets)
        self.block_size = int(block_size)
        self.amr_stride = max(1, int(amr_stride))
        self.chunk_blocks = int(chunk_blocks)
        self.device = device
        self._layer_step_counts: dict[int, int] = {lid: 0 for lid in self.full_attention_layers}
        # Cache leader selections for the current decode token so follower layers evaluate exact g4 sharing
        self._step_leader_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._accum: dict[int, dict[int, dict[str, list[float]]]] = {
            b: {lid: {} for lid in self.full_attention_layers} for b in self.budgets
        }

    def reset_arm_state(self) -> None:
        self._step_leader_cache.clear()
        for lid in self.full_attention_layers:
            self._layer_step_counts[lid] = 0
        self._accum = {b: {lid: {} for lid in self.full_attention_layers} for b in self.budgets}

    def _rec(self, budget: int, lid: int, key: str, val: float) -> None:
        self._accum[budget][lid].setdefault(key, []).append(float(val))

    def __call__(self, inputs: AttentionInputs, query_chunk_size: int | None = None, observer: Any = None) -> AttentionOutput:
        return self.forward(inputs)

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        out = self.dense_inner.forward(inputs)
        if int(inputs.query.shape[2]) != 1:
            return out
        lid = int(inputs.layer_idx)
        step_n = self._layer_step_counts.get(lid, 0)
        self._layer_step_counts[lid] = step_n + 1
        q_pos_t = inputs.query_positions.reshape(1).to(torch.long)
        q_pos = int(q_pos_t.item())
        r = self.block_size

        # Always keep 8L indexer cache updated in lockstep with decode steps (restored after dense arm)
        layer_idx_mod = self.bank.get_layer(lid)
        h_tok = inputs.hidden_states[:, :1, :]
        raw_k = layer_idx_mod.project_k_raw(h_tok)
        blk_keys = self.indexer_cache.decode_update_inplace(
            lid,
            raw_k,
            q_pos_t,
            k_norm=layer_idx_mod.k_norm,
            rope_theta=float(layer_idx_mod.config.rope_theta),
            rotary_dim=int(layer_idx_mod.config.rotary_dim),
            pre_pool_k_norm=bool(layer_idx_mod.config.pre_pool_k_norm),
            rms_norm_eps=float(layer_idx_mod.config.rms_norm_eps),
        )
        if (step_n % self.amr_stride) != 0:
            return out

        q_blk = q_pos // r
        if q_blk <= 0:
            return out
        if lid == self.full_attention_layers[0]:
            self._step_leader_cache.clear()

        q, k, v = inputs.query, inputs.key, inputs.value
        scaling = float(inputs.scaling)
        o_dense = out.output.to(torch.float32)
        o_dense_norm = float(o_dense.norm().item()) + 1e-8

        block_mass, tail_mass = streaming_block_attention_mass(
            q, k, q_pos, scaling=scaling, block_size=r, chunk_blocks=self.chunk_blocks
        )
        q_idx = layer_idx_mod.project_q(h_tok, q_pos_t.view(1, 1))
        w_idx = layer_idx_mod.project_w(h_tok)
        tail_len = q_pos - q_blk * r + 1

        for k_tok in self.budgets:
            c_tok = k_tok * 4
            eff_k_blks = max(0, (k_tok - tail_len) // r)
            k_sel = min(eff_k_blks, q_blk)
            if k_sel <= 0:
                continue

            # 1. Exact Block-4 Oracle on the exact same (q, k, v)
            scores_for_topk = block_mass.clone()
            scores_for_topk[0] = 2.0
            oracle_blks = torch.topk(scores_for_topk, k=k_sel, largest=True, sorted=True).indices
            oracle_amr = min(1.0, tail_mass + float(block_mass.index_select(0, oracle_blks).sum().item()))
            k_blks_fixed = max(1, k_tok // r)
            o_blks_i32 = oracle_blks.to(torch.int32)
            if o_blks_i32.numel() < k_blks_fixed:
                pad = torch.full((k_blks_fixed - o_blks_i32.numel(),), -1, dtype=torch.int32, device=q.device)
                o_blks_fixed = torch.cat([o_blks_i32, pad], dim=0)
            else:
                o_blks_fixed = o_blks_i32[:k_blks_fixed]
            o_tok_slots = direct_expand_block_slots_to_tokens(
                o_blks_fixed, q_pos_t, token_budget=k_tok, block_size=r
            ).view(1, 1, k_tok)
            o_oracle = _sparse_decode_core_reference(q, k, v, o_tok_slots, scaling=scaling).to(torch.float32)
            oracle_rel_l2 = float((o_oracle - o_dense).norm().item()) / o_dense_norm

            # 2. Independent 8L Indexer selection on the exact same (h, q, k, v)
            sel = fused_leader_score_select_expand(
                q_idx,
                blk_keys,
                w_idx,
                q_pos_t,
                block_size=r,
                token_budget=k_tok,
                candidate_budget=c_tok,
                mandatory_sink_blocks=1,
                enforce_sink_in_sel=True,
            )
            indep_tok_slots = sel.token_slots.view(1, 1, k_tok)
            indep_pool_blks = torch.unique(
                sel.pool_block_slots[(sel.pool_block_slots >= 0) & (sel.pool_block_slots < q_blk)].to(torch.long)
            )
            tail_start = q_blk * r
            vp = indep_tok_slots.view(-1)
            vp = vp[(vp >= 0) & (vp < tail_start)]
            indep_sel_blks = (
                torch.unique(torch.div(vp.to(torch.long), r, rounding_mode="floor"))
                if vp.numel() > 0
                else torch.empty((0,), dtype=torch.long, device=q.device)
            )
            indep_sel_blks = indep_sel_blks[indep_sel_blks < q_blk]
            indep_amr = min(1.0, tail_mass + float(block_mass.index_select(0, indep_sel_blks).sum().item())) if indep_sel_blks.numel() > 0 else tail_mass
            indep_cand_amr = min(1.0, tail_mass + float(block_mass.index_select(0, indep_pool_blks).sum().item())) if indep_pool_blks.numel() > 0 else tail_mass
            indep_cand_rec = float(torch.isin(oracle_blks, indep_pool_blks).float().mean().item()) if indep_pool_blks.numel() > 0 else 0.0
            indep_sel_rec = float(torch.isin(oracle_blks, indep_sel_blks).float().mean().item()) if indep_sel_blks.numel() > 0 else 0.0
            o_indep = _sparse_decode_core_reference(q, k, v, indep_tok_slots, scaling=scaling).to(torch.float32)
            indep_rel_l2 = float((o_indep - o_dense).norm().item()) / o_dense_norm

            if lid in self.leader_set:
                self._step_leader_cache[(k_tok, lid)] = (indep_tok_slots, indep_sel_blks, indep_pool_blks)
                g4_amr, g4_cand_amr, g4_cand_rec, g4_sel_rec, g4_rel_l2 = (
                    indep_amr,
                    indep_cand_amr,
                    indep_cand_rec,
                    indep_sel_rec,
                    indep_rel_l2,
                )
            else:
                leader_id = self.follower_to_leader[lid]
                g4_tok_slots, g4_sel_blks, g4_pool_blks = self._step_leader_cache[(k_tok, leader_id)]
                g4_amr = min(1.0, tail_mass + float(block_mass.index_select(0, g4_sel_blks).sum().item())) if g4_sel_blks.numel() > 0 else tail_mass
                g4_cand_amr = min(1.0, tail_mass + float(block_mass.index_select(0, g4_pool_blks).sum().item())) if g4_pool_blks.numel() > 0 else tail_mass
                g4_cand_rec = float(torch.isin(oracle_blks, g4_pool_blks).float().mean().item()) if g4_pool_blks.numel() > 0 else 0.0
                g4_sel_rec = float(torch.isin(oracle_blks, g4_sel_blks).float().mean().item()) if g4_sel_blks.numel() > 0 else 0.0
                o_g4 = _sparse_decode_core_reference(q, k, v, g4_tok_slots, scaling=scaling).to(torch.float32)
                g4_rel_l2 = float((o_g4 - o_dense).norm().item()) / o_dense_norm

            self._rec(k_tok, lid, "oracle_amr", oracle_amr)
            self._rec(k_tok, lid, "indep_amr", indep_amr)
            self._rec(k_tok, lid, "g4_amr", g4_amr)
            self._rec(k_tok, lid, "indep_cand_amr", indep_cand_amr)
            self._rec(k_tok, lid, "g4_cand_amr", g4_cand_amr)
            self._rec(k_tok, lid, "indep_cand_recall", indep_cand_rec)
            self._rec(k_tok, lid, "indep_sel_recall", indep_sel_rec)
            self._rec(k_tok, lid, "g4_cand_recall", g4_cand_rec)
            self._rec(k_tok, lid, "g4_sel_recall", g4_sel_rec)
            self._rec(k_tok, lid, "oracle_rel_l2", oracle_rel_l2)
            self._rec(k_tok, lid, "indep_rel_l2", indep_rel_l2)
            self._rec(k_tok, lid, "g4_rel_l2", g4_rel_l2)
            self._rec(k_tok, lid, "selection_err_amr", oracle_amr - indep_amr)
            self._rec(k_tok, lid, "sharing_err_amr", indep_amr - g4_amr)
            self._rec(k_tok, lid, "selection_err_l2", indep_rel_l2 - oracle_rel_l2)
            self._rec(k_tok, lid, "sharing_err_l2", g4_rel_l2 - indep_rel_l2)

        return out

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k_tok in self.budgets:
            per_layer: dict[str, dict[str, Any]] = {}
            all_m: dict[str, list[float]] = {}
            leader_m: dict[str, list[float]] = {}
            follower_m: dict[str, list[float]] = {}
            for lid in self.full_attention_layers:
                role = "leader" if lid in self.leader_set else "follower"
                ldat = self._accum[k_tok][lid]
                if not ldat:
                    continue
                l_entry: dict[str, Any] = {"role": role}
                for mkey, vals in ldat.items():
                    mv = statistics.fmean(vals)
                    l_entry[mkey] = round(mv, 6)
                    all_m.setdefault(mkey, []).append(mv)
                    if role == "leader":
                        leader_m.setdefault(mkey, []).append(mv)
                    else:
                        follower_m.setdefault(mkey, []).append(mv)
                per_layer[f"L{lid}"] = l_entry
            out[f"K{k_tok}_C{k_tok * 4}"] = {
                "all_layers_mean": {k: round(statistics.fmean(v), 6) for k, v in all_m.items()},
                "leader_layers_mean": {k: round(statistics.fmean(v), 6) for k, v in leader_m.items()},
                "follower_layers_mean": {k: round(statistics.fmean(v), 6) for k, v in follower_m.items()},
                "per_layer": per_layer,
            }
        return out


class StreamingBlockOracleBackend:
    """Streaming Block Oracle Top-K matched to HHSA granularity, GQA head-mean, active tail, and mandatory Sink."""

    def __init__(
        self,
        *,
        full_attention_layers: Sequence[int],
        token_budget: int,
        block_size: int = 4,
        mandatory_sink_blocks: int = 1,
        enforce_sink_in_sel: bool = True,
        chunk_blocks: int = 1024,
        device: torch.device,
    ) -> None:
        self.full_attention_layers = tuple(int(x) for x in full_attention_layers)
        self.leader_layers = self.full_attention_layers
        self.token_budget = int(token_budget)
        self.block_size = int(block_size)
        self.mandatory_sink_blocks = int(mandatory_sink_blocks)
        self.enforce_sink_in_sel = bool(enforce_sink_in_sel)
        self.chunk_blocks = int(chunk_blocks)
        self.device = device
        self.tracker = LayerDiagnosticsTracker(self.full_attention_layers, self.leader_layers)
        self._last_tok_slots: dict[int, torch.Tensor] = {}

    def reset_arm_state(self) -> None:
        self.tracker.reset()
        self._last_tok_slots.clear()

    def snapshot_leader_diagnostics(self) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
        tok_slots: dict[int, list[int]] = {}
        pool_blocks: dict[int, list[int]] = {}
        for lid, ts in self._last_tok_slots.items():
            tok_slots[lid] = ts.view(-1).detach().to("cpu").tolist()
            pool_blocks[lid] = []
        return tok_slots, pool_blocks

    def __call__(self, inputs: AttentionInputs, query_chunk_size: int | None = None, observer: Any = None) -> AttentionOutput:
        return self.forward(inputs)

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        q, k, v = inputs.query, inputs.key, inputs.value
        lid = int(inputs.layer_idx)
        tq = int(q.shape[2])
        scaling = float(inputs.scaling)

        if tq > 1:
            k_act = k[:, :, :tq, :]
            v_act = v[:, :, :tq, :]
            n_rep = int(q.shape[1]) // int(k_act.shape[1])
            if n_rep > 1:
                k_act = k_act.repeat_interleave(n_rep, dim=1)
                v_act = v_act.repeat_interleave(n_rep, dim=1)
            out = F.scaled_dot_product_attention(
                q, k_act, v_act, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scaling
            )
            return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})

        q_pos_t = inputs.query_positions.reshape(1).to(torch.long)
        q_pos = int(q_pos_t.item())
        r = self.block_size
        q_blk = q_pos // r
        tail_len = q_pos - q_blk * r + 1
        eff_k_blks = max(0, (self.token_budget - tail_len) // r)

        block_mass, tail_mass = streaming_block_attention_mass(
            q, k, q_pos, scaling=scaling, block_size=r, chunk_blocks=self.chunk_blocks
        )
        k_sel = min(eff_k_blks, q_blk)
        if k_sel > 0:
            scores_for_topk = block_mass
            if self.enforce_sink_in_sel and self.mandatory_sink_blocks > 0:
                sink_n = min(self.mandatory_sink_blocks, k_sel, q_blk)
                scores_for_topk = block_mass.clone()
                scores_for_topk[:sink_n] = 2.0  # strictly > 1.0 (max possible probability mass), zero dupes
            sel_blks = torch.topk(scores_for_topk, k=k_sel, largest=True, sorted=True).indices.to(torch.int32)
            amr = tail_mass + float(block_mass.index_select(0, sel_blks.long()).sum().item())
            sink0 = bool((sel_blks == 0).any().item())
        else:
            sel_blks = torch.empty((0,), dtype=torch.int32, device=q.device)
            amr = 1.0 if q_blk == 0 else tail_mass
            sink0 = q_blk == 0

        # Pad sel_blks to k_blks = token_budget // block_size for exact parity with direct_expand
        k_blks_fixed = max(1, self.token_budget // r)
        if sel_blks.numel() < k_blks_fixed:
            pad = torch.full((k_blks_fixed - sel_blks.numel(),), -1, dtype=torch.int32, device=q.device)
            sel_blks_fixed = torch.cat([sel_blks, pad], dim=0)
        else:
            sel_blks_fixed = sel_blks[:k_blks_fixed]

        tok_slots = direct_expand_block_slots_to_tokens(
            sel_blks_fixed,
            q_pos_t,
            token_budget=self.token_budget,
            block_size=r,
        ).view(1, 1, self.token_budget)
        self._last_tok_slots[lid] = tok_slots
        self.tracker.record(lid, min(1.0, amr), sink0, k_sel)

        out = _sparse_decode_core_reference(q, k, v, tok_slots, scaling=scaling)
        return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})


def snapshot_indexer_cache_tail(
    indexer_cache: StaticIndexerKVCache,
    start_blk: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Capture live views + clones for post-prefill Indexer cache tail restoration."""
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for lid in indexer_cache.active_layers:
        bk_tail = indexer_cache.block_keys(lid)[:, :, start_blk:, :]
        pr = indexer_cache.pending_raw(lid)
        pairs.append((bk_tail, bk_tail.detach().clone()))
        pairs.append((pr, pr.detach().clone()))
        if indexer_cache.has_unrot_layer(lid):
            uk_tail = indexer_cache.unrot_block_keys(lid)[:, :, start_blk:, :]
            pairs.append((uk_tail, uk_tail.detach().clone()))
    return pairs


def compute_kv_prefix_checksum(
    cache: Any,
    full_attn_layers: Sequence[int],
    seq_len: int,
) -> dict[int, tuple[float, float]]:
    """Fast deterministic prefix checksum of Main KV [0:seq_len] (head/mid/tail tokens) to verify zero contamination."""
    out: dict[int, tuple[float, float]] = {}
    layers = getattr(cache, "layers", None)
    if not layers:
        return out
    probes = sorted({0, max(0, seq_len // 2), max(0, seq_len - 1)})
    for lid in full_attn_layers:
        layer = layers[int(lid)]
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
            ks = sum(float(k[0, :, p, :].float().sum().item()) for p in probes)
            vs = sum(float(v[0, :, p, :].float().sum().item()) for p in probes)
            out[int(lid)] = (ks, vs)
    return out


def restore_shared_prefill_state(
    *,
    cache: Any,
    seq_len: int,
    gdn_post: Mapping[str, torch.Tensor],
    idx_tail_post: list[tuple[torch.Tensor, torch.Tensor]],
    expected_kv_checksum: Mapping[int, tuple[float, float]],
    full_attn_layers: Sequence[int],
) -> None:
    """Strictly restore Main KV tail, GDN states, and 8L Indexer cache before each arm."""
    _restore_gdn_states_inplace(cache, gdn_post)
    _restore_static_cache_lengths_inplace(cache, seq_len)
    _restore_inplace_pairs(idx_tail_post)
    cur_chk = compute_kv_prefix_checksum(cache, full_attn_layers, seq_len)
    if cur_chk != dict(expected_kv_checksum):
        raise RuntimeError(
            f"Main KV prefix contamination detected before arm start! "
            f"expected={expected_kv_checksum} got={cur_chk}"
        )


def select_common_long_books(
    tokenizer: Any,
    docs: list[dict[str, Any]],
    *,
    min_required_tokens: int,
    n_books: int,
) -> list[dict[str, Any]]:
    """Select `n_books` distinct single non-repeating books each with >= `min_required_tokens`."""
    selected: list[dict[str, Any]] = []
    for doc in docs:
        txt = doc.get("text", "")
        if not txt:
            continue
        enc = tokenizer.encode(txt, add_special_tokens=False)
        if len(enc) >= min_required_tokens:
            selected.append(
                {
                    "doc_id": str(doc.get("doc_id", f"doc_{len(selected)}")),
                    "title": str(doc.get("title", "")),
                    "source_repo": str(doc.get("source_repo", "emozilla/pg19")),
                    "token_count": len(enc),
                    "tokens": enc,
                }
            )
            if len(selected) >= n_books:
                break
    if len(selected) < n_books:
        raise RuntimeError(
            f"Only {len(selected)} single non-repeating books have >= {min_required_tokens} tokens "
            f"(requested {n_books}). Repeating short texts is strictly prohibited."
        )
    return selected


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def _build_arm_backend(
    spec: AblationArmSpec,
    *,
    bank: IndexerBank,
    shared_indexer_cache: StaticIndexerKVCache,
    full_attn_layers: list[int],
    max_cache_len: int,
    num_q_heads: int,
    head_dim: int,
    device: torch.device,
    measure_amr: bool,
    amr_stride: int = 8,
    chunk_blocks: int = 1024,
    same_hs_probe_budgets: Sequence[int] = (),
) -> Any:
    if spec.kind == "dense":
        dense_inner = StaticDenseTritonGraphBackend(num_q_heads=num_q_heads, head_dim=head_dim, device=device)
        if same_hs_probe_budgets and measure_amr:
            return SameHiddenStateProbeBackend(
                dense_inner,
                bank=bank,
                shared_indexer_cache=shared_indexer_cache,
                full_attention_layers=full_attn_layers,
                follower_to_leader=DEFAULT_F2L,
                budgets=same_hs_probe_budgets,
                block_size=spec.block_size,
                amr_stride=amr_stride,
                chunk_blocks=chunk_blocks,
                device=device,
            )
        return dense_inner
    if spec.kind == "oracle":
        assert spec.k_tokens is not None
        return StreamingBlockOracleBackend(
            full_attention_layers=full_attn_layers,
            token_budget=spec.k_tokens,
            block_size=spec.block_size,
            mandatory_sink_blocks=1,
            enforce_sink_in_sel=spec.enforce_sink_in_sel,
            chunk_blocks=chunk_blocks,
            device=device,
        )
    assert spec.k_tokens is not None and spec.c_tokens is not None
    f2l = dict(DEFAULT_F2L) if spec.sharing_mode == "selective_g4_4L" else {}
    inner = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=full_attn_layers,
        follower_to_leader=f2l,
        max_cache_len=max_cache_len,
        token_budget=spec.k_tokens,
        candidate_budget=spec.c_tokens,
        mandatory_sink_blocks=1,
        enforce_sink_in_sel=spec.enforce_sink_in_sel,
        dtype=torch.bfloat16,
        device=device,
        enable_partial_graph=False,
        kivi_num_splits=1,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
    )
    return DiagnosticSparseBackend(
        inner,
        shared_indexer_cache=shared_indexer_cache,
        measure_amr=measure_amr,
        amr_stride=amr_stride,
        chunk_blocks=chunk_blocks,
    )


@torch.inference_mode()
def evaluate_sample_across_arms_shared_prefill(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    adapter: Qwen35Adapter,
    bank: IndexerBank,
    arms: Sequence[AblationArmSpec],
    cache_argument: str,
    full_attn_layers: list[int],
    num_q_heads: int,
    head_dim: int,
    block_size: int,
    sample: QualitySample,
    max_new_tokens: int,
    device: torch.device,
    records_jsonl: Path,
    t0: float,
    max_wall_s: float,
    amr_stride: int = 8,
    same_hs_probe_budgets: Sequence[int] = (),
) -> dict[str, dict[str, Any]]:
    """Run ONE shared BF16 prefill (populating Main KV, GDN, and 8L Indexer cache), then evaluate all arms."""
    seq_len = len(sample.prompt_ids)
    eval_steps = len(sample.eval_continuation_ids) if sample.task == "paired_nll" else max_new_tokens
    max_cache_len = seq_len + eval_steps + 24
    prompt_t = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)

    # 1. Shared Prefill with 8L Independent Indexer so ALL 8 full-attention layers are prefilled once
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
    first_tok = out_pre.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()
    del out_pre, prompt_t

    # 2. Capture exact post-prefill state snapshots for zero-contamination per-arm restoration
    start_blk = seq_len // block_size
    gdn_post = snapshot_gdn_states(cache)
    idx_tail_post = snapshot_indexer_cache_tail(shared_indexer_cache, start_blk)
    kv_checksum = compute_kv_prefix_checksum(cache, full_attn_layers, seq_len)

    results_by_arm: dict[str, dict[str, Any]] = {}
    for spec in arms:
        if time.perf_counter() - t0 > max_wall_s:
            _log(t0, f"Hit max_wall_s before {sample.sample_id} / {spec.name}; stopping cleanly.")
            break

        # Strictly restore Main KV tail, GDN states, 8L Indexer cache tail, and verify prefix checksum
        restore_shared_prefill_state(
            cache=cache,
            seq_len=seq_len,
            gdn_post=gdn_post,
            idx_tail_post=idx_tail_post,
            expected_kv_checksum=kv_checksum,
            full_attn_layers=full_attn_layers,
        )
        arm_backend = _build_arm_backend(
            spec,
            bank=bank,
            shared_indexer_cache=shared_indexer_cache,
            full_attn_layers=full_attn_layers,
            max_cache_len=max_cache_len,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
            device=device,
            measure_amr=(spec.kind in ("hhsa", "dense")),
            amr_stride=amr_stride,
            chunk_blocks=max(32, 4096 // max(1, spec.block_size)),
            same_hs_probe_budgets=(same_hs_probe_budgets if sample.task == "paired_nll" else ()),
        )
        if hasattr(arm_backend, "reset_arm_state"):
            arm_backend.reset_arm_state()
        adapter.set_attention_backend(arm_backend)

        t_a0 = time.perf_counter()
        if sample.task == "paired_nll":
            cont = sample.eval_continuation_ids
            nlls: list[float] = [
                float(F.cross_entropy(logits_pre_fp32, torch.tensor([cont[0]], dtype=torch.long)).item())
            ]
            # Identical ground-truth Teacher Forcing for tokens 1..T-1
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
            same_hs_summary = (
                arm_backend.summary() if isinstance(arm_backend, SameHiddenStateProbeBackend) else {}
            )
            rec: dict[str, Any] = {
                "record_type": "paired_nll",
                "seq_len": seq_len,
                "sample_id": sample.sample_id,
                "doc_id": sample.metadata.get("doc_id"),
                "title": sample.metadata.get("title", ""),
                "arm": spec.name,
                "kind": spec.kind,
                "sharing_mode": spec.sharing_mode,
                "budget_spec": spec.budget_dict(),
                "shared_prefill_s": prefill_s,
                "arm_decode_s": arm_wall_s,
                "mean_nll": round(statistics.fmean(nlls), 6),
                "per_token_nll": [round(x, 6) for x in nlls],
                "amr_summary": amr_summary,
                "same_hs_decomposition": same_hs_summary,
                "state_restore_verified": True,
            }
        else:
            # Greedy decode for custom RULER-style Evidence Recall
            cur_tok = first_tok.clone()
            gen_ids: list[int] = [int(cur_tok.item())]
            leader_tok_slots: dict[int, list[int]] = {}
            leader_pool_blocks: dict[int, list[int]] = {}
            for step_idx in range(max_new_tokens - 1):
                cp = torch.tensor([seq_len + step_idx], dtype=torch.long, device=device)
                step_out = model(
                    input_ids=cur_tok,
                    cache_position=cp,
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache},
                )
                cur_tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                if step_idx == 0 and hasattr(arm_backend, "snapshot_leader_diagnostics"):
                    leader_tok_slots, leader_pool_blocks = arm_backend.snapshot_leader_diagnostics()
                gen_ids.append(int(cur_tok.item()))
            synchronize(device)
            arm_wall_s = round(time.perf_counter() - t_a0, 3)
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            score = score_retrieval_sample(gen_text, sample.expected_values, sample.decoy_values)
            attr = (
                compute_indexer_attribution(
                    leader_token_slots=leader_tok_slots,
                    leader_pool_blocks=leader_pool_blocks,
                    evidence_spans=sample.evidence_spans,
                    decoy_spans=sample.decoy_spans,
                    block_size=block_size,
                )
                if leader_tok_slots
                else {}
            )
            amr_summary = arm_backend.tracker.summary() if hasattr(arm_backend, "tracker") else {}
            rec = {
                "record_type": "retrieval",
                "task": sample.task,
                "seq_len": seq_len,
                "sample_id": sample.sample_id,
                "arm": spec.name,
                "kind": spec.kind,
                "sharing_mode": spec.sharing_mode,
                "budget_spec": spec.budget_dict(),
                "shared_prefill_s": prefill_s,
                "arm_decode_s": arm_wall_s,
                "generated_text": gen_text,
                "score": score,
                "evidence_attribution": attr,
                "amr_summary": amr_summary,
                "state_restore_verified": True,
            }

        results_by_arm[spec.name] = rec
        _append_jsonl(records_jsonl, rec)
        amr_v = rec["amr_summary"].get("amr_all_layers_mean") if rec.get("amr_summary") else None
        sink_v = rec["amr_summary"].get("sink_block0_rate_all_mean") if rec.get("amr_summary") else None
        if sample.task == "paired_nll":
            _log(
                t0,
                f"L={seq_len} {sample.sample_id} {spec.name:24s}: nll={rec['mean_nll']:.4f} "
                f"amr={amr_v if amr_v is not None else 'n/a'} sink0={sink_v if sink_v is not None else 'n/a'} "
                f"({arm_wall_s:.2f}s)",
            )
        else:
            ev_rec = rec["evidence_attribution"].get("evidence_recall_k512_mean")
            _log(
                t0,
                f"L={seq_len} {sample.sample_id} {spec.name:24s}: em={rec['score']['exact_match']} "
                f"ev_rec={ev_rec if ev_rec is not None else 'n/a'} amr={amr_v if amr_v is not None else 'n/a'} "
                f"({arm_wall_s:.2f}s)",
            )
        del arm_backend

    del prefill_backend, shared_indexer_cache, cache, gdn_post, idx_tail_post
    gc.collect()
    torch.cuda.empty_cache()
    return results_by_arm


@torch.inference_mode()
def benchmark_graph_decode_speed(
    *,
    model: torch.nn.Module,
    adapter: Qwen35Adapter,
    bank: IndexerBank,
    arms: Sequence[AblationArmSpec],
    cache_argument: str,
    vocab_size: int,
    full_attn_layers: list[int],
    num_q_heads: int,
    head_dim: int,
    block_size: int,
    prompt_ids: list[int],
    gen_tokens: int,
    repeats: int,
    device: torch.device,
    t0: float,
    max_wall_s: float,
) -> dict[str, Any]:
    """Measure steady-state Full-Model CUDA Graph decode ms/tok for all runtime arms sharing one Prefill."""
    seq_len = len(prompt_ids)
    max_cache_len = seq_len + gen_tokens + 24
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)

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

    adapter.set_attention_backend(prefill_backend)
    out_pre = model(
        input_ids=prompt_t,
        cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
        use_cache=True,
        logits_to_keep=1,
        **{cache_argument: cache},
    )
    first_tok = out_pre.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()
    del out_pre, prompt_t

    start_blk = seq_len // block_size
    gdn_post = snapshot_gdn_states(cache)
    idx_tail_post = snapshot_indexer_cache_tail(shared_indexer_cache, start_blk)
    kv_checksum = compute_kv_prefix_checksum(cache, full_attn_layers, seq_len)

    speed_results: dict[str, Any] = {}
    for spec in arms:
        if not spec.benchmark_graph_speed:
            continue
        if time.perf_counter() - t0 > max_wall_s:
            _log(t0, f"Hit max_wall_s before speed bench {spec.name}; stopping cleanly.")
            break

        restore_shared_prefill_state(
            cache=cache,
            seq_len=seq_len,
            gdn_post=gdn_post,
            idx_tail_post=idx_tail_post,
            expected_kv_checksum=kv_checksum,
            full_attn_layers=full_attn_layers,
        )
        if spec.kind == "dense":
            arm_backend: Any = StaticDenseTritonGraphBackend(
                num_q_heads=num_q_heads, head_dim=head_dim, device=device
            )
        else:
            assert spec.k_tokens is not None and spec.c_tokens is not None
            f2l = dict(DEFAULT_F2L) if spec.sharing_mode == "selective_g4_4L" else {}
            arm_backend = StaticFusedSparseBackend(
                indexer_bank=bank,
                full_attention_layers=full_attn_layers,
                follower_to_leader=f2l,
                max_cache_len=max_cache_len,
                token_budget=spec.k_tokens,
                candidate_budget=spec.c_tokens,
                mandatory_sink_blocks=1,
                enforce_sink_in_sel=spec.enforce_sink_in_sel,
                dtype=torch.bfloat16,
                device=device,
                enable_partial_graph=False,
                kivi_num_splits=1,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
            )
            arm_backend.indexer_cache = shared_indexer_cache
            arm_backend.candidate_buf.reset()
            arm_backend.gpu_q_pos.zero_()

        adapter.set_attention_backend(arm_backend)
        runner = AuditedFullModelGraphRunner(
            model,
            cache=cache,
            cache_argument=cache_argument,
            device=device,
            vocab_size=vocab_size,
            capture_logits=False,
        )
        audit = runner.capture(first_tok, start_pos=seq_len, warmup_steps=2)
        if not audit.captured or audit.fallback_to_eager:
            raise RuntimeError(f"Speed graph capture failed for {spec.name} at L={seq_len}: {audit}")

        ms_per_tok_runs: list[float] = []
        for _ in range(repeats):
            restore_shared_prefill_state(
                cache=cache,
                seq_len=seq_len,
                gdn_post=gdn_post,
                idx_tail_post=idx_tail_post,
                expected_kv_checksum=kv_checksum,
                full_attn_layers=full_attn_layers,
            )
            runner.reset_cursor(first_tok, seq_len)
            synchronize(device)
            t_r0 = time.perf_counter()
            for _ in range(gen_tokens):
                _ = runner.replay()
            synchronize(device)
            elapsed_ms = (time.perf_counter() - t_r0) * 1000.0
            ms_per_tok_runs.append(elapsed_ms / gen_tokens)

        stat = _summarize_samples(ms_per_tok_runs)
        speed_results[spec.name] = {
            "graph_captured": True,
            "gen_tokens": gen_tokens,
            "repeats": repeats,
            "budget_spec": spec.budget_dict(),
            "decode_ms_per_tok": stat,
        }
        _log(
            t0,
            f"L={seq_len} SPEED {spec.name:24s}: median={stat['median']:.3f} ms/tok "
            f"(std={stat['std']:.3f}, graph=True)",
        )
        del runner, arm_backend
        gc.collect()
        torch.cuda.empty_cache()

    dense_med = (
        speed_results.get("dense_bf16", {}).get("decode_ms_per_tok", {}).get("median")
    )
    if dense_med:
        for name, entry in speed_results.items():
            med = entry["decode_ms_per_tok"]["median"]
            if med:
                entry["speedup_vs_dense"] = round(dense_med / med, 4)

    del prefill_backend, shared_indexer_cache, cache, gdn_post, idx_tail_post
    gc.collect()
    torch.cuda.empty_cache()
    return speed_results


def _aggregate_length_results(
    *,
    seq_len: int,
    arms: Sequence[AblationArmSpec],
    nll_records: list[dict[str, dict[str, Any]]],
    retrieval_records: list[dict[str, dict[str, Any]]],
    speed_results: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate book-level Paired delta-NLL, AMR, Sink0 rate, Evidence Recall, and Decode speed."""
    by_arm_nll: dict[str, dict[str, list[float]]] = {a.name: {} for a in arms}
    by_arm_amr: dict[str, list[dict[str, Any]]] = {a.name: [] for a in arms}
    for sample_map in nll_records:
        for arm_name, rec in sample_map.items():
            bid = str(rec.get("doc_id") or rec["sample_id"])
            by_arm_nll[arm_name][bid] = rec["per_token_nll"]
            if rec.get("amr_summary"):
                by_arm_amr[arm_name].append(rec["amr_summary"])

    def _agg_amr(summaries: list[dict[str, Any]]) -> dict[str, Any]:
        if not summaries:
            return {}
        keys = (
            "amr_all_layers_mean",
            "amr_leader_layers_mean",
            "amr_follower_layers_mean",
            "sink_block0_rate_all_mean",
            "sink_block0_rate_leader_mean",
            "sink_block0_rate_follower_mean",
            "oracle_amr_all_layers_mean",
            "oracle_amr_leader_layers_mean",
            "oracle_amr_follower_layers_mean",
            "candidate_amr_all_layers_mean",
            "candidate_amr_leader_layers_mean",
            "candidate_amr_follower_layers_mean",
            "candidate_recall_all_layers_mean",
            "candidate_recall_leader_layers_mean",
            "candidate_recall_follower_layers_mean",
            "final_selection_recall_all_layers_mean",
            "final_selection_recall_leader_layers_mean",
            "final_selection_recall_follower_layers_mean",
        )
        out: dict[str, Any] = {}
        for k in keys:
            vals = [s[k] for s in summaries if s.get(k) is not None]
            if vals:
                out[k] = round(statistics.fmean(vals), 6)
            elif k in ("amr_all_layers_mean", "amr_leader_layers_mean", "amr_follower_layers_mean", "sink_block0_rate_all_mean", "sink_block0_rate_leader_mean", "sink_block0_rate_follower_mean"):
                out[k] = None
        per_layer_acc: dict[str, list[float]] = {}
        per_layer_role: dict[str, str] = {}
        per_layer_sink: dict[str, list[float]] = {}
        per_layer_extra: dict[str, dict[str, list[float]]] = {}
        for s in summaries:
            for lname, ldat in (s.get("per_layer") or {}).items():
                per_layer_role[lname] = ldat["role"]
                per_layer_acc.setdefault(lname, []).append(ldat["amr_mean"])
                per_layer_sink.setdefault(lname, []).append(ldat["sink_block0_rate"])
                for ek in ("oracle_amr_mean", "candidate_amr_mean", "candidate_recall_mean", "final_selection_recall_mean"):
                    if ldat.get(ek) is not None:
                        per_layer_extra.setdefault(lname, {}).setdefault(ek, []).append(ldat[ek])
        out["per_layer"] = {}
        for lname in sorted(per_layer_acc.keys(), key=lambda x: int(x[1:])):
            le: dict[str, Any] = {
                "role": per_layer_role[lname],
                "amr_mean": round(statistics.fmean(per_layer_acc[lname]), 6),
                "sink_block0_rate": round(statistics.fmean(per_layer_sink[lname]), 4),
            }
            for ek, evals in per_layer_extra.get(lname, {}).items():
                le[ek] = round(statistics.fmean(evals), 6)
            out["per_layer"][lname] = le
        return out

    arm_summary: dict[str, Any] = {}
    for spec in arms:
        nll_vs_dense = (
            compute_book_level_paired_delta_stats(by_arm_nll[spec.name], by_arm_nll["dense_bf16"])
            if spec.name != "dense_bf16"
            else {
                "n_books": len(by_arm_nll["dense_bf16"]),
                "mean_nll": round(
                    statistics.fmean(
                        statistics.fmean(v) for v in by_arm_nll["dense_bf16"].values()
                    ),
                    6,
                )
                if by_arm_nll["dense_bf16"]
                else None,
            }
        )
        ret_ems: list[float] = []
        ret_ev_recalls: list[float] = []
        for rmap in retrieval_records:
            rec = rmap.get(spec.name)
            if not rec:
                continue
            ret_ems.append(1.0 if rec["score"]["exact_match"] else 0.0)
            ev_r = (rec.get("evidence_attribution") or {}).get("evidence_recall_k512_mean")
            if ev_r is not None:
                ret_ev_recalls.append(ev_r)
        arm_summary[spec.name] = {
            "kind": spec.kind,
            "sharing_mode": spec.sharing_mode,
            "budget_spec": spec.budget_dict(),
            "paired_nll_vs_dense": nll_vs_dense,
            "amr_on_pg19": _agg_amr(by_arm_amr[spec.name]),
            "retrieval_summary": {
                "num_samples": len(ret_ems),
                "exact_match_rate": round(statistics.fmean(ret_ems), 4) if ret_ems else None,
                "evidence_recall_mean": round(statistics.fmean(ret_ev_recalls), 4) if ret_ev_recalls else None,
            },
            "graph_decode_speed": speed_results.get(spec.name),
        }

    # Orthogonal pairwise decompositions (filtered to arms present in this run)
    r_tag = arms[1].block_size if len(arms) > 1 else 4
    pairwise_pairs = [
        ("sinkfix_vs_oldsink_at_k512", "hhsa_g4_k512_c2048_sinkfix", "hhsa_g4_k512_c2048_oldsink"),
        ("k1024_vs_k512_sinkfix", "hhsa_g4_k1024_c4096_sinkfix", "hhsa_g4_k512_c2048_sinkfix"),
        ("k2048_vs_k512_sinkfix", "hhsa_g4_k2048_c8192_sinkfix", "hhsa_g4_k512_c2048_sinkfix"),
        (f"indexer_gap_g4_vs_oracle_blk{r_tag}_k512", "hhsa_g4_k512_c2048_sinkfix", f"oracle_8l_blk{r_tag}_k512_sinkfix"),
        (f"indexer_gap_g4_vs_oracle_blk{r_tag}_k2048", "hhsa_g4_k2048_c8192_sinkfix", f"oracle_8l_blk{r_tag}_k2048_sinkfix"),
        (f"oracle_blk{r_tag}_k2048_vs_k512", f"oracle_8l_blk{r_tag}_k2048_sinkfix", f"oracle_8l_blk{r_tag}_k512_sinkfix"),
        ("k_scaling_g4_k1024c2048_vs_k512c2048", "hhsa_g4_k1024_c2048", "hhsa_g4_k512_c2048"),
        ("c_scaling_g4_k1024c4096_vs_k1024c2048", "hhsa_g4_k1024_c4096", "hhsa_g4_k1024_c2048"),
        ("high_budget_g4_k2048c8192_vs_k512c2048", "hhsa_g4_k2048_c8192", "hhsa_g4_k512_c2048"),
        ("sharing_indep8l_vs_g4_at_k512c2048", "hhsa_indep8l_k512_c2048", "hhsa_g4_k512_c2048"),
        ("sharing_indep8l_vs_g4_at_k1024c4096", "hhsa_indep8l_k1024_c4096", "hhsa_g4_k1024_c4096"),
        (f"indexer_gap_indep8l_vs_oracle_blk{r_tag}_k512", "hhsa_indep8l_k512_c2048", f"oracle_8l_blk{r_tag}_k512"),
        (f"indexer_gap_indep8l_vs_oracle_blk{r_tag}_k1024", "hhsa_indep8l_k1024_c4096", f"oracle_8l_blk{r_tag}_k1024"),
        (f"oracle_blk{r_tag}_k1024_vs_k512", f"oracle_8l_blk{r_tag}_k1024", f"oracle_8l_blk{r_tag}_k512"),
        (f"oracle_blk{r_tag}_k2048_vs_k512", f"oracle_8l_blk{r_tag}_k2048", f"oracle_8l_blk{r_tag}_k512"),
    ]
    pairwise_decompositions = {
        label: compute_book_level_paired_delta_stats(by_arm_nll[cand], by_arm_nll[ref])
        for label, cand, ref in pairwise_pairs
        if cand in by_arm_nll and ref in by_arm_nll
    }
    return {
        "seq_len": seq_len,
        "arm_summary": arm_summary,
        "pairwise_decompositions": pairwise_decompositions,
        "speed_results": speed_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/vol/models"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/vol/data/pg19_long_v1"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/vol/checkpoints/runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt"),
    )
    parser.add_argument("--split", choices=["dev"], default="dev")
    parser.add_argument(
        "--arm-set",
        choices=["full", "128k_followup", "distill_screen", "distill_screen_k2k4", "k_sweep_speed", "structural_128k"],
        default="full",
    )
    parser.add_argument("--doc-ids", type=str, nargs="*", default=None)
    parser.add_argument("--same-hs-probe-budgets", type=int, nargs="*", default=[])
    parser.add_argument(
        "--unseen-128k-base-checkpoint",
        type=str,
        default=None,
        help="Optional label=path checkpoint to evaluate on strictly unseen 128K books (doc_ids beyond 001/002) at Selective g4 K2048/K4096.",
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[32768, 131072])
    parser.add_argument("--optional-64k", action="store_true", default=False)
    parser.add_argument("--optional-64k-max-elapsed-s", type=float, default=500.0)
    parser.add_argument("--n-books", type=int, default=5)
    parser.add_argument("--nll-eval-tokens", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--amr-stride", type=int, default=8)
    parser.add_argument("--skip-retrieval", action="store_true", default=False)
    parser.add_argument("--skip-128k-retrieval", action="store_true", default=False)
    parser.add_argument("--skip-speed", action="store_true", default=False)
    parser.add_argument("--speed-gen-tokens", type=int, default=64)
    parser.add_argument("--speed-repeats", type=int, default=3)
    parser.add_argument("--max-wall-s", type=float, default=780.0)
    parser.add_argument(
        "--extra-128k-checkpoint",
        action="append",
        default=[],
        help="Optional label=path extra Indexer checkpoints to evaluate on L=131072 PG-19 NLL/AMR in the same container.",
    )
    parser.add_argument(
        "--extra-32k-checkpoint",
        action="append",
        default=[],
        help="Optional label=path extra Indexer checkpoints to evaluate on L=32768 PG-19 NLL/AMR + retrieval in the same container.",
    )
    parser.add_argument(
        "--unseen-32k-checkpoint",
        action="append",
        default=[],
        help="Optional label=path checkpoints to evaluate on 2 previously unused PG-19 dev books at L=32768 (NLL/AMR only).",
    )
    args = parser.parse_args()

    if args.split != "dev":
        raise ValueError("Ablation must ONLY run on 'dev'; sealed_test must remain untouched.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records_jsonl = args.out_dir / "s2_ablation_records.jsonl"
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    docs, split_meta = load_split_documents(args.corpus_dir, "dev")
    _log(t0, f"Loaded dev corpus ({split_meta['doc_count']} books, sha256={split_meta['sha256'][:12]})")

    host = HOSTS["qwen35-9b"]
    model_dir = args.model_root / host.repo / host.revision
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    text_cfg = model.config.get_text_config(decoder=True)
    vocab_size = int(text_cfg.vocab_size)
    num_q_heads = int(text_cfg.num_attention_heads)
    head_dim = int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // num_q_heads))
    full_attn_layers = [i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"]
    bank, _meta = IndexerBank.load_checkpoint(args.checkpoint, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()
    block_size = int(bank.config.block_size)
    arms = build_ablation_arms(block_size=block_size, arm_set=args.arm_set)
    _log(t0, f"Unified block_size={block_size} (from bank.config.block_size), arm_set={args.arm_set} ({len(arms)} arms), amr_stride={args.amr_stride}")

    max_len_needed = max(list(args.lengths) + ([65536] if args.optional_64k else [])) + args.nll_eval_tokens
    if args.doc_ids:
        doc_map = {str(d.get("doc_id")): d for d in docs}
        common_books = []
        for did in args.doc_ids:
            if did not in doc_map:
                raise ValueError(f"Requested --doc-ids {did!r} not found in dev split.")
            doc = doc_map[did]
            toks = tokenizer.encode(doc["text"], add_special_tokens=False)
            if len(toks) < max_len_needed:
                raise ValueError(f"Requested --doc-ids {did!r} has only {len(toks)} < {max_len_needed} tokens.")
            common_books.append(
                {
                    "doc_id": did,
                    "title": str(doc.get("title", "")),
                    "tokens": toks,
                    "token_count": len(toks),
                }
            )
    else:
        common_books = select_common_long_books(
            tokenizer, docs, min_required_tokens=max_len_needed, n_books=args.n_books
        )
    _log(
        t0,
        f"Selected {len(common_books)} common non-repeating PG-19 dev books (>= {max_len_needed} tok): "
        + ", ".join(f"{b['doc_id']}({b['token_count']})" for b in common_books),
    )

    # One-time global model JIT warmup
    _log(t0, "Running one-time global model JIT warmup (L=512)...")
    t_jit0 = time.perf_counter()
    with torch.inference_mode():
        warm_prompt = torch.tensor([common_books[0]["tokens"][:512]], dtype=torch.long, device=device)
        warm_cache = StaticCache(config=model.config, max_cache_len=528)
        w_out = model(
            input_ids=warm_prompt,
            cache_position=torch.arange(512, device=device, dtype=torch.long),
            use_cache=True, logits_to_keep=1, **{host.cache_argument: warm_cache},
        )
        w_tok = w_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for s in range(2):
            w_out = model(
                input_ids=w_tok,
                cache_position=torch.tensor([512 + s], device=device, dtype=torch.long),
                use_cache=True, logits_to_keep=1, **{host.cache_argument: warm_cache},
            )
            w_tok = w_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        synchronize(device)
        del warm_cache, warm_prompt, w_out, w_tok
        gc.collect()
        torch.cuda.empty_cache()
    global_jit_s = round(time.perf_counter() - t_jit0, 2)
    _log(t0, f"Global JIT warmup done in {global_jit_s:.2f}s")

    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "purpose": "bf16_sparsity_root_cause_ablation_dev_only",
        "sealed_test_untouched": True,
        "additional_distillation_applied": False,
        "official_ruler_benchmark": False,
        "retrieval_task_origin": "custom_ruler_style_synthetic_NOT_official_ruler",
        "paired_nll_corpus_policy": "single_coherent_non_repeating_pg19_dev_books_teacher_forced",
        "indexer_training_regime": "4k_distilled_fixed_zero_shot_long_generalization",
        "ci_policy": "book_level_cluster_paired_t_and_bootstrap_exploratory_diagnostic_only",
        "mode_e_c_budget_note": (
            "In StaticFusedSparseBackend Mode E (fused_leader_score_select_expand), sel_blks is "
            "top_c_ids[:k_blks] from a single Top-C pass, so C changes pool_blks & Top-C sort cost "
            "while sel_blks is invariant to C >= K; mandatory_sink_blocks=1 is inserted into "
            "pool_blks (not sel_blks), so sink_block0_rate is explicitly tracked."
        ),
        "oracle_alignment": {
            "granularity": f"block_{block_size}_tokens_layer_shared_matching_hhsa",
            "block_size_tokens": block_size,
            "gqa_aggregation": "mean_attention_mass_over_all_q_heads",
            "recent_window": "active_current_block_tail_matching_direct_expand_block_slots_to_tokens",
            "sink_handling": "mandatory_sink_blocks_1_enforced_in_sel_blks_matching_fixed_hhsa",
            "layer_sharing": "independent_8_full_attn_layers",
            "full_attention_matrix_materialized": False,
            "streaming_chunk_blocks": max(32, 4096 // max(1, block_size)),
            "amr_stride": int(args.amr_stride),
        },
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "corpus_split": split_meta,
        "common_books": [
            {"doc_id": b["doc_id"], "title": b["title"], "token_count": b["token_count"]}
            for b in common_books
        ],
        "global_jit_s": global_jit_s,
        "lengths_completed": [],
        "results_by_length": {},
    }

    planned_lengths = list(args.lengths)
    if args.optional_64k and 65536 not in planned_lengths:
        planned_lengths.append(65536)

    adapter = Qwen35Adapter()
    adapter.install(model)
    try:
        for seq_len in planned_lengths:
            elapsed_s = time.perf_counter() - t0
            if seq_len == 65536 and seq_len not in args.lengths:
                if elapsed_s > args.optional_64k_max_elapsed_s:
                    _log(
                        t0,
                        f"Skipping optional L=65536 (elapsed={elapsed_s:.1f}s > guard={args.optional_64k_max_elapsed_s:.1f}s)",
                    )
                    continue
            if elapsed_s > args.max_wall_s - 20.0:
                _log(t0, f"Stopping before L={seq_len} due to max_wall_s guard (elapsed={elapsed_s:.1f}s)")
                break

            _log(t0, f"================ ABLATION L={seq_len} ({len(common_books)} books x {len(arms)} arms, block_size={block_size}) ================")
            t_len0 = time.perf_counter()

            # Build paired_nll samples from the exact same common books
            nll_samples = [
                QualitySample(
                    sample_id=f"dev_ablation_pg19_L{seq_len}_{idx:02d}",
                    task="paired_nll",
                    seq_len=seq_len,
                    split="dev",
                    seed=10_000 + seq_len + idx,
                    prompt_ids=book["tokens"][:seq_len],
                    eval_continuation_ids=book["tokens"][seq_len : seq_len + args.nll_eval_tokens],
                    metadata={
                        "doc_id": book["doc_id"],
                        "title": book["title"],
                        "eval_tokens": args.nll_eval_tokens,
                        "single_coherent_document": True,
                        "repetition_used": False,
                    },
                )
                for idx, book in enumerate(common_books)
            ]

            nll_records: list[dict[str, dict[str, Any]]] = []
            for samp in nll_samples:
                if time.perf_counter() - t0 > args.max_wall_s:
                    break
                nll_records.append(
                    evaluate_sample_across_arms_shared_prefill(
                        model=model,
                        tokenizer=tokenizer,
                        adapter=adapter,
                        bank=bank,
                        arms=arms,
                        cache_argument=host.cache_argument,
                        full_attn_layers=full_attn_layers,
                        num_q_heads=num_q_heads,
                        head_dim=head_dim,
                        block_size=block_size,
                        sample=samp,
                        max_new_tokens=args.max_new_tokens,
                        device=device,
                        records_jsonl=records_jsonl,
                        t0=t0,
                        max_wall_s=args.max_wall_s,
                        amr_stride=args.amr_stride,
                        same_hs_probe_budgets=tuple(args.same_hs_probe_budgets or ()),
                    )
                )

            ret_records: list[dict[str, dict[str, Any]]] = []
            if not args.skip_retrieval and not (args.skip_128k_retrieval and seq_len >= 131072):
                base_seed = 10_000 + seq_len * 17
                ret_samples = [
                    build_mk_niah_sample(
                        tokenizer, docs, seq_len=seq_len, split="dev", sample_idx=0, seed=base_seed + 100
                    ),
                    build_decoy_resistance_sample(
                        tokenizer, docs, seq_len=seq_len, split="dev", sample_idx=0, seed=base_seed + 500
                    ),
                ]
                for samp in ret_samples:
                    if time.perf_counter() - t0 > args.max_wall_s:
                        break
                    ret_records.append(
                        evaluate_sample_across_arms_shared_prefill(
                            model=model,
                            tokenizer=tokenizer,
                            adapter=adapter,
                            bank=bank,
                            arms=arms,
                            cache_argument=host.cache_argument,
                            full_attn_layers=full_attn_layers,
                            num_q_heads=num_q_heads,
                            head_dim=head_dim,
                            block_size=block_size,
                            sample=samp,
                            max_new_tokens=args.max_new_tokens,
                            device=device,
                            records_jsonl=records_jsonl,
                            t0=t0,
                            max_wall_s=args.max_wall_s,
                            amr_stride=args.amr_stride,
                        )
                    )

            speed_results: dict[str, Any] = {}
            if not args.skip_speed:
                speed_results = benchmark_graph_decode_speed(
                    model=model,
                    adapter=adapter,
                    bank=bank,
                    arms=arms,
                    cache_argument=host.cache_argument,
                    vocab_size=vocab_size,
                    full_attn_layers=full_attn_layers,
                    num_q_heads=num_q_heads,
                    head_dim=head_dim,
                    block_size=block_size,
                    prompt_ids=common_books[0]["tokens"][:seq_len],
                    gen_tokens=args.speed_gen_tokens,
                    repeats=args.speed_repeats,
                    device=device,
                    t0=t0,
                    max_wall_s=args.max_wall_s,
                )

            len_agg = _aggregate_length_results(
                seq_len=seq_len,
                arms=arms,
                nll_records=nll_records,
                retrieval_records=ret_records,
                speed_results=speed_results,
            )
            same_hs_per_book = {
                str(rmap["dense_bf16"].get("doc_id") or rmap["dense_bf16"]["sample_id"]): rmap["dense_bf16"]["same_hs_decomposition"]
                for rmap in nll_records
                if rmap.get("dense_bf16") and rmap["dense_bf16"].get("same_hs_decomposition")
            }
            if same_hs_per_book:
                agg_shs: dict[str, Any] = {}
                first_b = next(iter(same_hs_per_book.values()))
                for bkey in first_b.keys():
                    agg_shs[bkey] = {}
                    for grp in ("all_layers_mean", "leader_layers_mean", "follower_layers_mean"):
                        mkeys = first_b[bkey][grp].keys()
                        agg_shs[bkey][grp] = {
                            mk: round(
                                statistics.fmean(
                                    bdata[bkey][grp][mk] for bdata in same_hs_per_book.values() if mk in bdata.get(bkey, {}).get(grp, {})
                                ),
                                6,
                            )
                            for mk in mkeys
                        }
                    per_l: dict[str, dict[str, Any]] = {}
                    for lname, ldat in first_b[bkey]["per_layer"].items():
                        le: dict[str, Any] = {"role": ldat["role"]}
                        for mk in ldat.keys():
                            if mk == "role":
                                continue
                            le[mk] = round(
                                statistics.fmean(
                                    bdata[bkey]["per_layer"][lname][mk]
                                    for bdata in same_hs_per_book.values()
                                    if lname in bdata.get(bkey, {}).get("per_layer", {})
                                ),
                                6,
                            )
                        per_l[lname] = le
                    agg_shs[bkey]["per_layer"] = per_l
                len_agg["same_hs_decomposition"] = agg_shs
                len_agg["same_hs_decomposition_per_book"] = same_hs_per_book
            len_agg["length_wall_s"] = round(time.perf_counter() - t_len0, 2)
            len_agg["estimated_usd"] = round(len_agg["length_wall_s"] * A100_80GB_USD_PER_SEC, 4)

            (args.out_dir / f"s2_ablation_L{seq_len}.json").write_text(
                json.dumps(len_agg, indent=2), encoding="utf-8"
            )
            summary["lengths_completed"].append(seq_len)
            summary["results_by_length"][str(seq_len)] = len_agg
            summary["elapsed_wall_s"] = round(time.perf_counter() - t0, 2)
            summary["estimated_total_function_usd"] = round(
                summary["elapsed_wall_s"] * A100_80GB_USD_PER_SEC, 4
            )
            (args.out_dir / "s2_ablation_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            _log(
                t0,
                f"Persisted ablation L={seq_len} in {len_agg['length_wall_s']:.1f}s "
                f"(cum wall={summary['elapsed_wall_s']:.1f}s, est=${summary['estimated_total_function_usd']:.4f})",
            )

        if args.extra_128k_checkpoint:
            summary["extra_128k_checkpoints"] = {}
            diag_seq_len = 131072
            diag_nll_samples = [
                QualitySample(
                    sample_id=f"dev_ablation_pg19_L{diag_seq_len}_{idx:02d}",
                    task="paired_nll",
                    seq_len=diag_seq_len,
                    split="dev",
                    seed=10_000 + diag_seq_len + idx,
                    prompt_ids=book["tokens"][:diag_seq_len],
                    eval_continuation_ids=book["tokens"][diag_seq_len : diag_seq_len + args.nll_eval_tokens],
                    metadata={
                        "doc_id": book["doc_id"],
                        "title": book["title"],
                        "eval_tokens": args.nll_eval_tokens,
                        "single_coherent_document": True,
                        "repetition_used": False,
                    },
                )
                for idx, book in enumerate(common_books)
            ]
            for spec_str in args.extra_128k_checkpoint:
                if "=" not in spec_str:
                    raise ValueError(f"--extra-128k-checkpoint must be 'label=path', got {spec_str!r}")
                label, ckpt_str = spec_str.split("=", 1)
                label = label.strip()
                ckpt_path = Path(ckpt_str.strip())
                if time.perf_counter() - t0 > args.max_wall_s - 25.0:
                    _log(t0, f"Stopping before extra 128K checkpoint {label!r} due to max_wall_s guard")
                    break
                _log(t0, f"================ EXTRA 128K DIAG checkpoint={label} ({ckpt_path.name}) ================")
                t_ex0 = time.perf_counter()
                ex_bank, _ex_meta = IndexerBank.load_checkpoint(ckpt_path, map_location=device)
                ex_bank = ex_bank.to(device=device, dtype=torch.bfloat16).eval()
                ex_records: list[dict[str, dict[str, Any]]] = []
                ex_jsonl = args.out_dir / f"s2_ablation_extra_128k_{label}_records.jsonl"
                for samp in diag_nll_samples:
                    if time.perf_counter() - t0 > args.max_wall_s:
                        break
                    ex_records.append(
                        evaluate_sample_across_arms_shared_prefill(
                            model=model,
                            tokenizer=tokenizer,
                            adapter=adapter,
                            bank=ex_bank,
                            arms=arms,
                            cache_argument=host.cache_argument,
                            full_attn_layers=full_attn_layers,
                            num_q_heads=num_q_heads,
                            head_dim=head_dim,
                            block_size=int(ex_bank.config.block_size),
                            sample=samp,
                            max_new_tokens=args.max_new_tokens,
                            device=device,
                            records_jsonl=ex_jsonl,
                            t0=t0,
                            max_wall_s=args.max_wall_s,
                            amr_stride=args.amr_stride,
                            same_hs_probe_budgets=tuple(int(x) for x in args.same_hs_probe_budgets),
                        )
                    )
                ex_agg = _aggregate_length_results(
                    seq_len=diag_seq_len,
                    arms=arms,
                    nll_records=ex_records,
                    retrieval_records=[],
                    speed_results={},
                )
                ex_agg["checkpoint_label"] = label
                ex_agg["checkpoint_path"] = str(ckpt_path)
                ex_agg["wall_s"] = round(time.perf_counter() - t_ex0, 2)
                (args.out_dir / f"s2_ablation_extra_128k_{label}.json").write_text(
                    json.dumps(ex_agg, indent=2), encoding="utf-8"
                )
                summary["extra_128k_checkpoints"][label] = ex_agg
                del ex_bank
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _log(t0, f"Persisted extra 128K diag {label} in {ex_agg['wall_s']:.1f}s")

        if args.extra_32k_checkpoint:
            summary["extra_32k_checkpoints"] = {}
            diag32_len = 32768
            diag32_nll_samples = [
                QualitySample(
                    sample_id=f"dev_ablation_pg19_L{diag32_len}_{idx:02d}",
                    task="paired_nll",
                    seq_len=diag32_len,
                    split="dev",
                    seed=10_000 + diag32_len + idx,
                    prompt_ids=book["tokens"][:diag32_len],
                    eval_continuation_ids=book["tokens"][diag32_len : diag32_len + args.nll_eval_tokens],
                    metadata={
                        "doc_id": book["doc_id"],
                        "title": book["title"],
                        "eval_tokens": args.nll_eval_tokens,
                        "single_coherent_document": True,
                        "repetition_used": False,
                    },
                )
                for idx, book in enumerate(common_books)
            ]
            base_seed32 = 10_000 + diag32_len * 17
            diag32_ret_samples = [
                build_mk_niah_sample(
                    tokenizer, docs, seq_len=diag32_len, split="dev", sample_idx=0, seed=base_seed32 + 100
                ),
                build_decoy_resistance_sample(
                    tokenizer, docs, seq_len=diag32_len, split="dev", sample_idx=0, seed=base_seed32 + 500
                ),
            ]
            for spec_str in args.extra_32k_checkpoint:
                if "=" not in spec_str:
                    raise ValueError(f"--extra-32k-checkpoint must be 'label=path', got {spec_str!r}")
                label, ckpt_str = spec_str.split("=", 1)
                label = label.strip()
                ckpt_path = Path(ckpt_str.strip())
                if time.perf_counter() - t0 > args.max_wall_s - 20.0:
                    _log(t0, f"Stopping before extra 32K checkpoint {label!r} due to max_wall_s guard")
                    break
                _log(t0, f"================ EXTRA 32K DIAG checkpoint={label} ({ckpt_path.name}) ================")
                t_ex0 = time.perf_counter()
                ex_bank, _ex_meta = IndexerBank.load_checkpoint(ckpt_path, map_location=device)
                ex_bank = ex_bank.to(device=device, dtype=torch.bfloat16).eval()
                ex_nll_recs: list[dict[str, dict[str, Any]]] = []
                ex_ret_recs: list[dict[str, dict[str, Any]]] = []
                ex_jsonl = args.out_dir / f"s2_ablation_extra_32k_{label}_records.jsonl"
                for samp in diag32_nll_samples:
                    if time.perf_counter() - t0 > args.max_wall_s:
                        break
                    ex_nll_recs.append(
                        evaluate_sample_across_arms_shared_prefill(
                            model=model,
                            tokenizer=tokenizer,
                            adapter=adapter,
                            bank=ex_bank,
                            arms=arms,
                            cache_argument=host.cache_argument,
                            full_attn_layers=full_attn_layers,
                            num_q_heads=num_q_heads,
                            head_dim=head_dim,
                            block_size=int(ex_bank.config.block_size),
                            sample=samp,
                            max_new_tokens=args.max_new_tokens,
                            device=device,
                            records_jsonl=ex_jsonl,
                            t0=t0,
                            max_wall_s=args.max_wall_s,
                            amr_stride=args.amr_stride,
                        )
                    )
                for samp in diag32_ret_samples:
                    if time.perf_counter() - t0 > args.max_wall_s:
                        break
                    ex_ret_recs.append(
                        evaluate_sample_across_arms_shared_prefill(
                            model=model,
                            tokenizer=tokenizer,
                            adapter=adapter,
                            bank=ex_bank,
                            arms=arms,
                            cache_argument=host.cache_argument,
                            full_attn_layers=full_attn_layers,
                            num_q_heads=num_q_heads,
                            head_dim=head_dim,
                            block_size=int(ex_bank.config.block_size),
                            sample=samp,
                            max_new_tokens=args.max_new_tokens,
                            device=device,
                            records_jsonl=ex_jsonl,
                            t0=t0,
                            max_wall_s=args.max_wall_s,
                            amr_stride=args.amr_stride,
                        )
                    )
                ex_agg = _aggregate_length_results(
                    seq_len=diag32_len,
                    arms=arms,
                    nll_records=ex_nll_recs,
                    retrieval_records=ex_ret_recs,
                    speed_results={},
                )
                ex_agg["checkpoint_label"] = label
                ex_agg["checkpoint_path"] = str(ckpt_path)
                ex_agg["wall_s"] = round(time.perf_counter() - t_ex0, 2)
                (args.out_dir / f"s2_ablation_extra_32k_{label}.json").write_text(
                    json.dumps(ex_agg, indent=2), encoding="utf-8"
                )
                summary["extra_32k_checkpoints"][label] = ex_agg
                del ex_bank
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _log(t0, f"Persisted extra 32K diag {label} in {ex_agg['wall_s']:.1f}s")

        if args.unseen_32k_checkpoint:
            summary["unseen_32k_checkpoints"] = {}
            unseen_len = 32768
            used_doc_ids = {str(b["doc_id"]) for b in common_books}
            all_long_32k = select_common_long_books(
                tokenizer,
                docs,
                min_required_tokens=unseen_len + args.nll_eval_tokens,
                n_books=len(docs),
            )
            unseen_books = [b for b in all_long_32k if str(b["doc_id"]) not in used_doc_ids][:2]
            summary["unseen_32k_books"] = [
                {"doc_id": b["doc_id"], "title": b["title"], "token_count": b["token_count"]}
                for b in unseen_books
            ]
            unseen_nll_samples = [
                QualitySample(
                    sample_id=f"dev_unseen_pg19_L{unseen_len}_{idx + args.n_books:02d}",
                    task="paired_nll",
                    seq_len=unseen_len,
                    split="dev",
                    seed=20_000 + unseen_len + idx,
                    prompt_ids=book["tokens"][:unseen_len],
                    eval_continuation_ids=book["tokens"][unseen_len : unseen_len + args.nll_eval_tokens],
                    metadata={
                        "doc_id": book["doc_id"],
                        "title": book["title"],
                        "eval_tokens": args.nll_eval_tokens,
                        "single_coherent_document": True,
                        "repetition_used": False,
                    },
                )
                for idx, book in enumerate(unseen_books)
            ]
            for spec_str in args.unseen_32k_checkpoint:
                if "=" not in spec_str:
                    raise ValueError(f"--unseen-32k-checkpoint must be 'label=path', got {spec_str!r}")
                label, ckpt_str = spec_str.split("=", 1)
                label = label.strip()
                ckpt_path = Path(ckpt_str.strip())
                if time.perf_counter() - t0 > args.max_wall_s - 15.0:
                    _log(t0, f"Stopping before unseen 32K checkpoint {label!r} due to max_wall_s guard")
                    break
                _log(t0, f"================ UNSEEN 32K BOOKS checkpoint={label} ({ckpt_path.name}) ================")
                t_ex0 = time.perf_counter()
                ex_bank, _ex_meta = IndexerBank.load_checkpoint(ckpt_path, map_location=device)
                ex_bank = ex_bank.to(device=device, dtype=torch.bfloat16).eval()
                ex_nll_recs: list[dict[str, dict[str, Any]]] = []
                ex_jsonl = args.out_dir / f"s2_ablation_unseen_32k_{label}_records.jsonl"
                for samp in unseen_nll_samples:
                    if time.perf_counter() - t0 > args.max_wall_s:
                        break
                    ex_nll_recs.append(
                        evaluate_sample_across_arms_shared_prefill(
                            model=model,
                            tokenizer=tokenizer,
                            adapter=adapter,
                            bank=ex_bank,
                            arms=arms,
                            cache_argument=host.cache_argument,
                            full_attn_layers=full_attn_layers,
                            num_q_heads=num_q_heads,
                            head_dim=head_dim,
                            block_size=int(ex_bank.config.block_size),
                            sample=samp,
                            max_new_tokens=args.max_new_tokens,
                            device=device,
                            records_jsonl=ex_jsonl,
                            t0=t0,
                            max_wall_s=args.max_wall_s,
                            amr_stride=args.amr_stride,
                        )
                    )
                ex_agg = _aggregate_length_results(
                    seq_len=unseen_len,
                    arms=arms,
                    nll_records=ex_nll_recs,
                    retrieval_records=[],
                    speed_results={},
                )
                ex_agg["checkpoint_label"] = label
                ex_agg["checkpoint_path"] = str(ckpt_path)
                ex_agg["wall_s"] = round(time.perf_counter() - t_ex0, 2)
                (args.out_dir / f"s2_ablation_unseen_32k_{label}.json").write_text(
                    json.dumps(ex_agg, indent=2), encoding="utf-8"
                )
                summary["unseen_32k_checkpoints"][label] = ex_agg
                del ex_bank
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _log(t0, f"Persisted unseen 32K diag {label} in {ex_agg['wall_s']:.1f}s")
        if args.unseen_128k_base_checkpoint:
            if "=" not in args.unseen_128k_base_checkpoint:
                raise ValueError("--unseen-128k-base-checkpoint must be 'label=path'")
            b_label, b_ckpt_str = args.unseen_128k_base_checkpoint.split("=", 1)
            b_label = b_label.strip()
            b_ckpt_path = Path(b_ckpt_str.strip())
            unseen_128k_books = [
                b for b in common_books if b["doc_id"] not in ("pg19_validation_001_bfb98bc955", "pg19_validation_002_03927e9d14")
            ]
            if unseen_128k_books and (time.perf_counter() - t0) < args.max_wall_s - 25.0:
                _log(t0, f"================ UNSEEN 128K BASELINE {b_label} ({len(unseen_128k_books)} books) ================")
                t_b0 = time.perf_counter()
                b_bank, _ = IndexerBank.load_checkpoint(b_ckpt_path, map_location=device)
                b_bank = b_bank.to(device=device, dtype=torch.bfloat16).eval()
                r_b = int(b_bank.config.block_size)
                b_arms = (
                    AblationArmSpec("dense_bf16", "dense", "dense", None, None, r_b, True, False),
                    AblationArmSpec("hhsa_g4_k2048_c8192", "hhsa", "selective_g4_4L", 2048, 8192, r_b, True, False),
                    AblationArmSpec("hhsa_g4_k4096_c16384", "hhsa", "selective_g4_4L", 4096, 16384, r_b, True, False),
                )
                b_nll_recs: list[dict[str, dict[str, Any]]] = []
                b_jsonl = args.out_dir / f"s2_ablation_unseen_128k_{b_label}_records.jsonl"
                for idx, book in enumerate(unseen_128k_books):
                    if time.perf_counter() - t0 > args.max_wall_s:
                        break
                    samp = QualitySample(
                        sample_id=f"dev_unseen128k_pg19_L131072_{idx:02d}",
                        task="paired_nll",
                        seq_len=131072,
                        split="dev",
                        seed=20_000 + idx,
                        prompt_ids=book["tokens"][:131072],
                        eval_continuation_ids=book["tokens"][131072 : 131072 + args.nll_eval_tokens],
                        metadata={
                            "doc_id": book["doc_id"],
                            "title": book["title"],
                            "eval_tokens": args.nll_eval_tokens,
                            "single_coherent_document": True,
                            "repetition_used": False,
                        },
                    )
                    b_nll_recs.append(
                        evaluate_sample_across_arms_shared_prefill(
                            model=model,
                            tokenizer=tokenizer,
                            adapter=adapter,
                            bank=b_bank,
                            arms=b_arms,
                            cache_argument=host.cache_argument,
                            full_attn_layers=full_attn_layers,
                            num_q_heads=num_q_heads,
                            head_dim=head_dim,
                            block_size=r_b,
                            sample=samp,
                            max_new_tokens=args.max_new_tokens,
                            device=device,
                            records_jsonl=b_jsonl,
                            t0=t0,
                            max_wall_s=args.max_wall_s,
                            amr_stride=args.amr_stride,
                        )
                    )
                b_agg = _aggregate_length_results(
                    seq_len=131072,
                    arms=b_arms,
                    nll_records=b_nll_recs,
                    retrieval_records=[],
                    speed_results={},
                )
                b_agg["checkpoint_label"] = b_label
                b_agg["checkpoint_path"] = str(b_ckpt_path)
                b_agg["wall_s"] = round(time.perf_counter() - t_b0, 2)
                (args.out_dir / f"s2_ablation_unseen_128k_{b_label}.json").write_text(
                    json.dumps(b_agg, indent=2), encoding="utf-8"
                )
                summary["unseen_128k_baseline"] = b_agg
                del b_bank
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _log(t0, f"Persisted unseen 128K baseline {b_label} in {b_agg['wall_s']:.1f}s")
    finally:
        adapter.uninstall(model)

    summary["process_status"] = "ok"
    summary["elapsed_wall_s"] = round(time.perf_counter() - t0, 2)
    summary["estimated_total_function_usd"] = round(
        summary["elapsed_wall_s"] * A100_80GB_USD_PER_SEC, 4
    )
    (args.out_dir / "s2_ablation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _log(
        t0,
        f"Done: lengths={summary['lengths_completed']} wall={summary['elapsed_wall_s']:.1f}s "
        f"est=${summary['estimated_total_function_usd']:.4f}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
