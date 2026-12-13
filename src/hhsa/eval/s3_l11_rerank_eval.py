"""Phase 8C L11-Only Follower Re-ranking Evaluation & CUDA Graph Decode Micro-Benchmark.

Evaluates Mode E + L11-only Follower Re-ranking (and 5-Leader L11-independent comparison)
on Qwen3.5-9B-Base at 128K (K2048/C8192 & K4096/C16384) for BOTH `arm3_stage0` and
`arm6e_stage1` in a single A100-80GB container:

1. Quality (4 PG-19 dev books: 004, 006, 001, 002):
   - Single shared 128K Main KV + GDN prefill per book, simultaneously prefilling
     8L Indexer caches for both checkpoints.
   - Measures Paired delta-NLL vs Dense, All/Leader/Follower/L7/L11 AMR,
     Candidate Recall, and Final Selection Recall.
2. Full-Model CUDA Graph Decode Speed (L=131072, K2048/C8192 & K4096/C16384):
   - Compares `mode_e_g4` (4 Leaders), `mode_e_l11_rerank` (4 Leaders + L11 Re-ranking),
     and `mode_e_5leader` (5 Leaders: L11 independent) using `AuditedFullModelGraphRunner`.
3. L11 Individual Cost Breakdown (CUDA-Event micro-benchmark at L=131072):
   - Exact L11 Indexer Key Cache memory overhead (bytes & MiB)
   - L11 projection + Key Cache update latency (ms)
   - Unfused Candidate Gather, Re-score, and Top-K + Expand individual latencies (ms)
   - Fused Triton Gather+Re-score+Pack + Top-K + Expand latency vs Full 5th-Leader latency (ms)
"""

from __future__ import annotations

import argparse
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
    _summarize_samples,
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
    TRITON_AVAILABLE,
    _fused_rerank_pool_and_pack_decode_kernel,
    direct_expand_block_slots_to_tokens,
    fused_follower_rerank_select_expand,
    fused_leader_score_select_expand,
)
from hhsa.utils.device import synchronize


F2L_5LEADER: dict[int, int] = {19: 15, 23: 15, 31: 27}


@dataclass(frozen=True)
class RerankArmSpec:
    name: str
    ckpt_label: str  # "dense" | "arm3_stage0" | "arm6e_stage1"
    variant: str  # "dense" | "l11_rerank" | "indep_5l" | "mode_e_g4"
    k_tokens: int | None
    c_tokens: int | None
    block_size: int = 4


class _DualBankPrefillBackend:
    """Runs one BF16 dense prefill while populating 8L Indexer caches for multiple checkpoints."""

    def __init__(
        self,
        banks: Mapping[str, IndexerBank],
        caches: Mapping[str, StaticIndexerKVCache],
    ) -> None:
        self.banks = banks
        self.caches = caches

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
        tq = int(q.shape[2])
        scaling = float(inputs.scaling)
        for label, bank in self.banks.items():
            idx_cache = self.caches[label]
            if lid in idx_cache.active_layers:
                layer_mod = bank.get_layer(lid)
                raw_k = layer_mod.project_k_raw(inputs.hidden_states)
                idx_cache.prefill_layer(
                    lid,
                    raw_k,
                    k_norm=layer_mod.k_norm,
                    rope_theta=float(layer_mod.config.rope_theta),
                    rotary_dim=int(layer_mod.config.rotary_dim),
                    pre_pool_k_norm=bool(layer_mod.config.pre_pool_k_norm),
                    rms_norm_eps=float(layer_mod.config.rms_norm_eps),
                )
        k_act = k[:, :, :tq, :]
        v_act = v[:, :, :tq, :]
        n_rep = int(q.shape[1]) // int(k_act.shape[1])
        if n_rep > 1:
            k_act = k_act.repeat_interleave(n_rep, dim=1)
            v_act = v_act.repeat_interleave(n_rep, dim=1)
        attn_out = F.scaled_dot_product_attention(
            q, k_act, v_act, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scaling
        )
        return AttentionOutput(output=attn_out, selected_positions=None, diagnostics={"attn_weights": None})


class RerankDiagnosticBackend:
    """Wraps StaticFusedSparseBackend (including rerank_followers) with strided AMR/Recall tracking."""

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
        self.inner.candidate_buf.reset()
        self.inner.gpu_q_pos.zero_()
        self.tracker.reset()
        for lid in self.inner.full_attention_layers:
            self._layer_step_counts[lid] = 0

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: Any = None,
    ) -> AttentionOutput:
        return self.forward(inputs)

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        out = self.inner.forward(inputs)
        if int(inputs.query.shape[2]) != 1 or not self.measure_amr:
            return out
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
        # Rerank followers have their OWN token_slots buffer while sharing leader's pool_slots
        if lid in self.inner.rerank_followers:
            tok_slots = self.inner.candidate_buf.token_slots_buf(lid).view(-1)
        else:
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


def _time_cuda_op(fn, *, warmup: int = 20, iters: int = 200) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))
    return {
        "median_ms": round(statistics.median(times_ms), 5),
        "mean_ms": round(statistics.fmean(times_ms), 5),
        "p90_ms": round(sorted(times_ms)[int(0.9 * (len(times_ms) - 1))], 5),
    }


@torch.no_grad()
def benchmark_l11_rerank_micro_costs(
    *,
    bank: IndexerBank,
    full_attn_layers: Sequence[int],
    seq_len: int,
    budgets: Sequence[int],
    device: torch.device,
) -> dict[str, Any]:
    """Measure exact L11 Indexer Key Cache memory + Gather / Re-score / Top-K individual latencies."""
    r = int(bank.config.block_size)
    max_cache_len = seq_len + 96
    max_blocks = max_cache_len // r
    hq = int(bank.config.num_q_heads)
    hk = int(bank.config.num_k_heads)
    d = int(bank.config.head_dim)
    scale = 1.0 / math.sqrt(d)

    # Exact memory accounting for 4-Leader g4 vs 4-Leader + L11 Re-rank vs 5-Leader
    cache_g4 = StaticIndexerKVCache(
        active_layers=[3, 7, 15, 27],
        max_cache_len=max_cache_len,
        block_size=r,
        num_k_heads=hk,
        head_dim=d,
        dtype=torch.bfloat16,
        device=device,
    )
    cache_l11 = StaticIndexerKVCache(
        active_layers=[3, 7, 11, 15, 27],
        max_cache_len=max_cache_len,
        block_size=r,
        num_k_heads=hk,
        head_dim=d,
        dtype=torch.bfloat16,
        device=device,
    )
    g4_bytes = cache_g4.allocated_bytes()
    l11_total_bytes = cache_l11.allocated_bytes()
    l11_delta_bytes = l11_total_bytes - g4_bytes
    del cache_g4

    layer11 = bank.get_layer(11)
    h_tok = torch.randn((1, 1, bank.hidden_size), dtype=torch.bfloat16, device=device)
    q_pos = torch.tensor([seq_len], dtype=torch.long, device=device)
    q_idx = layer11.project_q(h_tok, q_pos.view(1, 1))
    w_idx = layer11.project_w(h_tok)
    blk_keys = cache_l11.block_keys(11)
    blk_keys.normal_(0.0, 0.02)

    def _op_proj_and_cache_update() -> None:
        _q = layer11.project_q(h_tok, q_pos.view(1, 1))
        _w = layer11.project_w(h_tok)
        _rk = layer11.project_k_raw(h_tok)
        cache_l11.decode_update_inplace(
            11,
            _rk,
            q_pos,
            k_norm=layer11.k_norm,
            rope_theta=float(layer11.config.rope_theta),
            rotary_dim=int(layer11.config.rotary_dim),
            pre_pool_k_norm=bool(layer11.config.pre_pool_k_norm),
            rms_norm_eps=float(layer11.config.rms_norm_eps),
        )

    proj_update_ms = _time_cuda_op(_op_proj_and_cache_update)

    by_budget: dict[str, Any] = {}
    for k_tok in budgets:
        c_tok = int(k_tok) * 4
        k_blks = int(k_tok) // r
        c_blks = c_tok // r
        pool_flat = torch.randperm(seq_len // r, device=device)[:c_blks].to(torch.int32)
        pool_flat[0] = 0
        pool_i64 = pool_flat.to(torch.long)
        packed_cand = torch.empty((c_blks,), dtype=torch.int64, device=device)
        packed_full = torch.empty((max_blocks,), dtype=torch.int64, device=device)
        tok_buf = torch.empty((int(k_tok),), dtype=torch.int32, device=device)

        # Unfused individual stage timings (Candidate Gather / Re-score / Top-K+Expand)
        k_gathered = blk_keys.index_select(2, pool_i64)
        gather_ms = _time_cuda_op(lambda: blk_keys.index_select(2, pool_i64))

        def _op_rescore_unfused() -> torch.Tensor:
            k_exp = k_gathered.repeat_interleave(hq // hk, dim=1) if (hq // hk) > 1 else k_gathered
            dots = torch.matmul(q_idx.to(torch.float32), k_exp.to(torch.float32).transpose(-1, -2))
            relu_dots = torch.relu(dots * scale)
            return (relu_dots * w_idx.to(torch.float32).unsqueeze(-1)).sum(dim=1).view(-1)

        scores_ref = _op_rescore_unfused()
        rescore_unfused_ms = _time_cuda_op(_op_rescore_unfused)

        def _op_topk_expand() -> None:
            top_idx = torch.topk(scores_ref, k=k_blks, dim=0, largest=True, sorted=True).indices
            sel_b = pool_flat.index_select(0, top_idx)
            direct_expand_block_slots_to_tokens(
                sel_b, q_pos, token_budget=int(k_tok), block_size=r, out_tokens=tok_buf
            )

        topk_expand_ms = _time_cuda_op(_op_topk_expand)

        # Fused Triton kernel timing (production CUDA Graph path)
        block_d = 1 << (d - 1).bit_length()
        import triton

        grid = (triton.cdiv(c_blks, 64),)

        def _op_triton_gather_rescore_pack() -> None:
            _fused_rerank_pool_and_pack_decode_kernel[grid](
                q_idx,
                blk_keys,
                w_idx,
                pool_flat,
                q_pos,
                packed_cand,
                q_idx.stride(1),
                q_idx.stride(3),
                blk_keys.stride(2),
                blk_keys.stride(3),
                w_idx.stride(1),
                c_blks,
                max_blocks,
                r,
                scale,
                1,
                enforce_sink_in_sel=True,
                HQ=hq,
                D=d,
                HAS_W=True,
                BLOCK_C=64,
                BLOCK_D=block_d,
            )

        triton_gather_rescore_ms = (
            _time_cuda_op(_op_triton_gather_rescore_pack) if TRITON_AVAILABLE else None
        )
        fused_rerank_total_ms = _time_cuda_op(
            lambda: fused_follower_rerank_select_expand(
                q_idx,
                blk_keys,
                w_idx,
                pool_flat,
                q_pos,
                block_size=r,
                token_budget=int(k_tok),
                mandatory_sink_blocks=1,
                enforce_sink_in_sel=True,
                packed_buf=packed_cand,
                token_buf=tok_buf,
            )
        )
        full_5th_leader_total_ms = _time_cuda_op(
            lambda: fused_leader_score_select_expand(
                q_idx,
                blk_keys,
                w_idx,
                q_pos,
                block_size=r,
                token_budget=int(k_tok),
                candidate_budget=c_tok,
                mandatory_sink_blocks=1,
                enforce_sink_in_sel=True,
                packed_buf=packed_full,
                token_buf=tok_buf,
            )
        )

        # CandidateBuffer additional static bytes for L11
        cand_buf_extra_bytes = int(k_tok) * 4 + c_blks * 8  # token_slots(i32) + rerank_packed(i64)
        by_budget[f"k{k_tok}_c{c_tok}"] = {
            "k_tokens": int(k_tok),
            "c_tokens": c_tok,
            "k_blocks": k_blks,
            "c_blocks": c_blks,
            "l11_cand_buf_extra_bytes": cand_buf_extra_bytes,
            "proj_and_key_cache_update_ms": proj_update_ms,
            "unfused_candidate_gather_ms": gather_ms,
            "unfused_rescore_ms": rescore_unfused_ms,
            "topk_and_expand_ms": topk_expand_ms,
            "triton_fused_gather_rescore_pack_ms": triton_gather_rescore_ms,
            "fused_l11_rerank_select_expand_ms": fused_rerank_total_ms,
            "fused_l11_full_5th_leader_select_expand_ms": full_5th_leader_total_ms,
        }

    del cache_l11
    return {
        "seq_len": seq_len,
        "l11_indexer_kv_cache_delta_bytes": l11_delta_bytes,
        "l11_indexer_kv_cache_delta_mib": round(l11_delta_bytes / (1024 * 1024), 4),
        "g4_4leader_indexer_kv_cache_mib": round(g4_bytes / (1024 * 1024), 4),
        "g4_plus_l11_indexer_kv_cache_mib": round(l11_total_bytes / (1024 * 1024), 4),
        "by_budget": by_budget,
    }


@torch.no_grad()
def benchmark_graph_decode_variants(
    *,
    model: torch.nn.Module,
    adapter: Qwen35Adapter,
    bank: IndexerBank,
    cache: StaticCache,
    shared_indexer_cache: StaticIndexerKVCache,
    first_tok: torch.Tensor,
    seq_len: int,
    gdn_post: Mapping[str, torch.Tensor],
    idx_tail_post: list[tuple[torch.Tensor, torch.Tensor]],
    kv_checksum: Mapping[int, tuple[float, float]],
    full_attn_layers: list[int],
    cache_argument: str,
    vocab_size: int,
    num_q_heads: int,
    head_dim: int,
    budgets: Sequence[int],
    gen_tokens: int,
    repeats: int,
    device: torch.device,
    t0: float,
) -> dict[str, Any]:
    """Benchmark Full-Model CUDA Graph Decode across Mode E g4 vs L11 Re-ranking vs 5-Leader."""
    max_cache_len = seq_len + gen_tokens + 24
    results: dict[str, Any] = {}
    for k_tok in budgets:
        c_tok = int(k_tok) * 4
        variants = (
            (f"mode_e_g4_k{k_tok}_c{c_tok}", dict(DEFAULT_F2L), ()),
            (f"mode_e_l11_rerank_k{k_tok}_c{c_tok}", dict(DEFAULT_F2L), (11,)),
            (f"mode_e_5leader_k{k_tok}_c{c_tok}", dict(F2L_5LEADER), ()),
        )
        for vname, f2l, rerank_f in variants:
            restore_shared_prefill_state(
                cache=cache,
                seq_len=seq_len,
                gdn_post=gdn_post,
                idx_tail_post=idx_tail_post,
                expected_kv_checksum=kv_checksum,
                full_attn_layers=full_attn_layers,
            )
            backend = StaticFusedSparseBackend(
                indexer_bank=bank,
                full_attention_layers=full_attn_layers,
                follower_to_leader=f2l,
                rerank_followers=rerank_f,
                max_cache_len=max_cache_len,
                token_budget=int(k_tok),
                candidate_budget=c_tok,
                mandatory_sink_blocks=1,
                enforce_sink_in_sel=True,
                dtype=torch.bfloat16,
                device=device,
                enable_partial_graph=False,
                kivi_num_splits=1,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
            )
            backend.indexer_cache = shared_indexer_cache
            backend.candidate_buf.reset()
            backend.gpu_q_pos.zero_()
            adapter.set_attention_backend(backend)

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
                raise RuntimeError(f"CUDA Graph capture failed for {vname}: {audit}")

            ms_runs: list[float] = []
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
                ms_runs.append(((time.perf_counter() - t_r0) * 1000.0) / gen_tokens)

            stat = _summarize_samples(ms_runs)
            results[vname] = {
                "graph_captured": True,
                "k_tokens": int(k_tok),
                "c_tokens": c_tok,
                "gen_tokens": gen_tokens,
                "repeats": repeats,
                "decode_ms_per_tok": stat,
            }
            _log(
                t0,
                f"SPEED L={seq_len} {vname:30s}: median={stat['median']:.3f} ms/tok "
                f"(std={stat['std']:.3f}, graph=True)",
            )
            del runner, backend
            gc.collect()
            torch.cuda.empty_cache()
    return results


def aggregate_rerank_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_arm_book: dict[str, dict[str, list[float]]] = {}
    by_arm_layer: dict[str, dict[str, dict[str, list[float]]]] = {}
    for rec in records:
        arm = str(rec["arm"])
        bid = str(rec.get("doc_id") or rec["sample_id"])
        by_arm_book.setdefault(arm, {})[bid] = list(rec["per_token_nll"])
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
                    by_arm_layer.setdefault(arm, {}).setdefault(lname, {}).setdefault(mk, []).append(
                        float(lvals[mk])
                    )

    ref_by_book = by_arm_book.get("dense_bf16", {})
    out: dict[str, Any] = {}
    for arm, cand_by_book in by_arm_book.items():
        if arm == "dense_bf16":
            continue
        paired = compute_book_level_paired_delta_stats(cand_by_book, ref_by_book)
        per_layer_agg: dict[str, dict[str, float]] = {}
        all_amr: list[float] = []
        for lname, mdict in sorted(by_arm_layer.get(arm, {}).items()):
            per_layer_agg[lname] = {
                mk: round(statistics.fmean(vals), 6) for mk, vals in mdict.items() if vals
            }
            if "amr_mean" in per_layer_agg[lname]:
                all_amr.append(per_layer_agg[lname]["amr_mean"])
        out[arm] = {
            "paired_delta_nll_vs_dense": paired,
            "amr_all_layers_mean": round(statistics.fmean(all_amr), 6) if all_amr else None,
            "per_layer": per_layer_agg,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8C L11 Follower Re-ranking 128K Quality + Speed Eval.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--arm3-checkpoint", type=Path, required=True)
    parser.add_argument("--arm6e-checkpoint", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--nll-eval-tokens", type=int, default=32)
    parser.add_argument("--amr-stride", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--speed-gen-tokens", type=int, default=64)
    parser.add_argument("--speed-repeats", type=int, default=3)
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
    parser.add_argument("--max-wall-s", type=float, default=300.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_jsonl = out_dir / "l11_rerank_records.jsonl"
    if records_jsonl.exists():
        records_jsonl.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    host = HOSTS["qwen35-9b"]
    model_dir = Path(args.model_root) / host.repo / host.revision
    _log(t0, f"Loading Qwen3.5-9B-Base from {model_dir} and arm3_stage0 + arm6e_stage1 checkpoints")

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
    full_attn_layers = [
        i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"
    ]
    cache_argument = host.cache_argument

    bank_arm3, _ = IndexerBank.load_checkpoint(args.arm3_checkpoint, map_location=device)
    bank_arm3 = bank_arm3.to(device=device, dtype=torch.bfloat16).eval()
    bank_arm6e, _ = IndexerBank.load_checkpoint(args.arm6e_checkpoint, map_location=device)
    bank_arm6e = bank_arm6e.to(device=device, dtype=torch.bfloat16).eval()
    banks = {"arm3_stage0": bank_arm3, "arm6e_stage1": bank_arm6e}
    block_size = int(bank_arm3.config.block_size)

    adapter = Qwen35Adapter()
    adapter.install(model)

    docs, _ = load_split_documents(args.corpus_dir, "dev")
    docs_by_id = {str(d.get("doc_id")): d for d in docs}
    samples: list[QualitySample] = []
    for idx, doc_id in enumerate(args.doc_ids):
        doc = docs_by_id[doc_id]
        # Cap raw text to ~900K chars (~200K+ tokens) to avoid tokenizing 450K+ tokens unnecessarily
        toks = tokenizer.encode(doc["text"][:900_000], add_special_tokens=False)
        need = args.seq_len + args.nll_eval_tokens
        if len(toks) < need:
            toks = tokenizer.encode(doc["text"], add_special_tokens=False)
        samples.append(
            QualitySample(
                sample_id=f"pg19_dev_{doc_id}_L{args.seq_len}",
                task="paired_nll",
                seq_len=args.seq_len,
                split="dev",
                seed=30_000 + args.seq_len + idx,
                prompt_ids=toks[: args.seq_len],
                eval_continuation_ids=toks[args.seq_len : need],
                metadata={"doc_id": doc_id, "title": str(doc.get("title", ""))},
            )
        )

    arms: list[RerankArmSpec] = [RerankArmSpec("dense_bf16", "dense", "dense", None, None, block_size)]
    for ckpt_label in ("arm3_stage0", "arm6e_stage1"):
        for k_tok in args.budgets:
            c_tok = int(k_tok) * 4
            arms.append(
                RerankArmSpec(f"{ckpt_label}_l11_rerank_k{k_tok}_c{c_tok}", ckpt_label, "l11_rerank", int(k_tok), c_tok, block_size)
            )

    all_records: list[dict[str, Any]] = []
    speed_results: dict[str, Any] = {}
    max_cache_len = args.seq_len + max(args.nll_eval_tokens, args.speed_gen_tokens) + 24

    for s_idx, sample in enumerate(samples):
        if s_idx > 0 and time.perf_counter() - t0 > args.max_wall_s - 25.0:
            _log(t0, f"Hit wall guard before {sample.sample_id}; stopping quality loop cleanly.")
            break
        seq_len = len(sample.prompt_ids)
        prompt_t = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)

        idx_caches = {
            label: StaticIndexerKVCache(
                active_layers=full_attn_layers,
                max_cache_len=max_cache_len,
                block_size=block_size,
                num_k_heads=int(b.config.num_k_heads),
                head_dim=int(b.config.head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            for label, b in banks.items()
        }
        cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        t_pre0 = time.perf_counter()
        adapter.set_attention_backend(_DualBankPrefillBackend(banks, idx_caches))
        with torch.no_grad():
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

        start_blk = seq_len // block_size
        gdn_post = snapshot_gdn_states(cache)
        idx_tails = {label: snapshot_indexer_cache_tail(c, start_blk) for label, c in idx_caches.items()}
        kv_checksum = compute_kv_prefix_checksum(cache, full_attn_layers, seq_len)

        for spec in arms:
            tail_pairs = idx_tails[spec.ckpt_label] if spec.ckpt_label in idx_tails else []
            restore_shared_prefill_state(
                cache=cache,
                seq_len=seq_len,
                gdn_post=gdn_post,
                idx_tail_post=tail_pairs,
                expected_kv_checksum=kv_checksum,
                full_attn_layers=full_attn_layers,
            )
            if spec.variant == "dense":
                arm_backend: Any = StaticDenseTritonGraphBackend(
                    num_q_heads=num_q_heads, head_dim=head_dim, device=device
                )
            else:
                assert spec.k_tokens is not None and spec.c_tokens is not None
                f2l = dict(DEFAULT_F2L) if spec.variant == "l11_rerank" else dict(F2L_5LEADER)
                rerank_f = (11,) if spec.variant == "l11_rerank" else ()
                inner = StaticFusedSparseBackend(
                    indexer_bank=banks[spec.ckpt_label],
                    full_attention_layers=full_attn_layers,
                    follower_to_leader=f2l,
                    rerank_followers=rerank_f,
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
                arm_backend = RerankDiagnosticBackend(
                    inner,
                    shared_indexer_cache=idx_caches[spec.ckpt_label],
                    measure_amr=True,
                    amr_stride=args.amr_stride,
                    chunk_blocks=max(32, 4096 // max(1, spec.block_size)),
                )
                arm_backend.reset_arm_state()

            adapter.set_attention_backend(arm_backend)
            t_a0 = time.perf_counter()
            cont = sample.eval_continuation_ids
            with torch.no_grad():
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
                    nlls.append(
                        float(F.cross_entropy(step_logits, torch.tensor([cont[step_idx]], dtype=torch.long)).item())
                    )
                synchronize(device)
            arm_wall_s = round(time.perf_counter() - t_a0, 3)
            amr_summary = arm_backend.tracker.summary() if hasattr(arm_backend, "tracker") else {}
            rec = {
                "sample_id": sample.sample_id,
                "doc_id": sample.metadata.get("doc_id"),
                "arm": spec.name,
                "ckpt_label": spec.ckpt_label,
                "variant": spec.variant,
                "k_tokens": spec.k_tokens,
                "c_tokens": spec.c_tokens,
                "shared_prefill_s": prefill_s,
                "arm_decode_s": arm_wall_s,
                "mean_nll": round(statistics.fmean(nlls), 6),
                "per_token_nll": [round(x, 6) for x in nlls],
                "amr_summary": amr_summary,
            }
            all_records.append(rec)
            with records_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _log(
                t0,
                f"  [{sample.sample_id}] {spec.name:34s}: nll={rec['mean_nll']:.4f} "
                f"amr={amr_summary.get('amr_all_layers_mean')} ({arm_wall_s:.2f}s)",
            )
            del arm_backend

        # Reuse the ALREADY-prefilled 128K cache on Book 1 for CUDA Graph Decode speed!
        if s_idx == 0:
            _log(t0, "Running 128K Full-Model CUDA Graph Decode speed comparison on prefilled cache...")
            speed_results = benchmark_graph_decode_variants(
                model=model,
                adapter=adapter,
                bank=bank_arm3,
                cache=cache,
                shared_indexer_cache=idx_caches["arm3_stage0"],
                first_tok=first_tok,
                seq_len=seq_len,
                gdn_post=gdn_post,
                idx_tail_post=idx_tails["arm3_stage0"],
                kv_checksum=kv_checksum,
                full_attn_layers=full_attn_layers,
                cache_argument=cache_argument,
                vocab_size=vocab_size,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
                budgets=args.budgets,
                gen_tokens=args.speed_gen_tokens,
                repeats=args.speed_repeats,
                device=device,
                t0=t0,
            )

        del cache, idx_caches, gdn_post, idx_tails
        gc.collect()
        torch.cuda.empty_cache()

    _log(t0, "Running L11 per-component micro-cost benchmark at L=131072...")
    micro_costs = benchmark_l11_rerank_micro_costs(
        bank=bank_arm3,
        full_attn_layers=full_attn_layers,
        seq_len=args.seq_len,
        budgets=args.budgets,
        device=device,
    )

    total_wall_s = round(time.perf_counter() - t0, 3)
    est_cost_usd = round(total_wall_s * A100_80GB_USD_PER_SEC, 4)
    report = {
        "experiment": "s3_eval_l11_rerank_128k",
        "seq_len": args.seq_len,
        "doc_ids": list(args.doc_ids),
        "budgets": list(args.budgets),
        "wall_s": total_wall_s,
        "est_function_cost_usd": est_cost_usd,
        "quality_summary": aggregate_rerank_records(all_records),
        "cuda_graph_decode_speed": speed_results,
        "l11_micro_costs": micro_costs,
    }
    report_path = out_dir / "l11_rerank_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    adapter.uninstall(model)
    _log(t0, f"DONE wall_s={total_wall_s:.2f}s est_function_cost=${est_cost_usd:.4f} -> {report_path}")


if __name__ == "__main__":
    main()
