"""Gate 8B-Teacher benchmark: Streaming / Query-Sampled / Candidate-Restricted Teacher comparison.

Purpose
-------
Before any 256K distillation, compare the three memory-efficient Teacher attention-mass
estimators on real Qwen3.5-9B-Base (Q/K captured from a frozen full-attention layer):

  1. streaming: 2-pass Online LSE over KV chunks. Exact for the selected query rows,
     O(H_q * Q_eval * chunk) peak logits, independent of L for memory.
  2. query_sampled: exact/streaming teacher computed on a random subset of query rows
     (reduces FLOPs by Q_sub / L).
  3. candidate_restricted: teacher softmax restricted to a real Indexer Top-C candidate
     pool, measuring outside-pool mass leakage and gradient cosine vs exact.

The benchmark records fidelity vs exact-on-same-rows, peak VRAM, wall time, peak logit
elements and (when Indexer candidate pool is available) student-gradient cosine for each
mode. 64K/128K use real model Q/K; 256K is reported analytically and optionally with a
synthetic-tensor streaming sanity check explicitly labeled as synthetic.

This module is runnable as a CPU unit-test/target for pure helpers; GPU paths require
torch + transformers and a CUDA device.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from hhsa.training.teacher_mode_comparison import (
    TeacherModeConfig,
    compute_candidate_restricted_teacher_block_mass,
    compute_exact_full_teacher_block_mass,
    compute_query_sampled_teacher_block_mass,
    compute_streaming_teacher_block_mass,
    estimate_teacher_memory_and_flops,
)

DEFAULT_CHECKPOINT = (
    "/vol/runs/phase8_modal/s3_gad_9b_arm3_32k_screen/"
    "s3_gad_9b_arm3_32k_screen_20261212T094405Z/stage_checkpoints/stage0_L8192_indexer.pt"
)
DEFAULT_MODEL_ROOT = "/vol/models"
DEFAULT_CORPUS_FILE = "/vol/data/train_corpus_v2/train.jsonl"
DEFAULT_LENGTHS = (65536, 131072)
DEFAULT_QUERY_ROWS = 32
DEFAULT_STREAMING_ROWS = 128
DEFAULT_KV_CHUNK = 4096
DEFAULT_CANDIDATE_POOL_BLOCKS = 2048
BLOCK_SIZE = 4


@dataclass
class BenchmarkConfig:
    lengths: tuple[int, ...] = DEFAULT_LENGTHS
    query_rows: int = DEFAULT_QUERY_ROWS
    streaming_rows: int = DEFAULT_STREAMING_ROWS
    kv_chunk: int = DEFAULT_KV_CHUNK
    candidate_pool_blocks: int = DEFAULT_CANDIDATE_POOL_BLOCKS
    target_layer: int | None = None
    include_synthetic_256k: bool = False
    repeats: int = 1
    block_size: int = BLOCK_SIZE


def _log(t0: float, msg: str) -> None:
    print(f"[teacher-bench +{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


def select_query_rows(seq_len: int, n_rows: int) -> torch.Tensor:
    """Deterministic query-row selection from the latter half of the sequence."""
    n = max(1, min(int(n_rows), max(1, int(seq_len) - 1)))
    lo = max(1, int(seq_len) // 2)
    if n == 1:
        return torch.tensor([int(seq_len) - 1], dtype=torch.long)
    vals = torch.linspace(lo, int(seq_len) - 1, steps=n)
    return vals.round().long().unique(sorted=True)


def block_mass_kl(p: torch.Tensor, q: torch.Tensor) -> float:
    p = p.to(torch.float32)
    q = q.to(torch.float32)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    kl = (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(dim=-1)
    return float(kl.mean().item())


def block_mass_max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.to(torch.float32) - b.to(torch.float32)).abs().max().item())


def _grad_cosine_vs_exact(
    target_mass: torch.Tensor,
    exact_mass: torch.Tensor,
    student_scores: torch.Tensor,
    query_indices: torch.Tensor,
    *,
    block_size: int = BLOCK_SIZE,
) -> float | None:
    if student_scores is None or student_scores.numel() == 0:
        return None
    q_blk = (query_indices // int(block_size)).unsqueeze(1)
    blk_ids = torch.arange(target_mass.shape[1], device=query_indices.device).unsqueeze(0)
    valid = blk_ids < q_blk

    def _grad(target: torch.Tensor) -> torch.Tensor:
        logits = student_scores.detach().to(torch.float32).clone().requires_grad_(True)
        masked = logits.masked_fill(~valid, -1e9)
        logp = F.log_softmax(masked, dim=-1)
        loss = -(target.to(torch.float32) * logp).sum(dim=-1).mean()
        loss.backward()
        return logits.grad.detach().reshape(-1)

    g_exact = _grad(exact_mass)
    g_target = _grad(target_mass)
    denom = float(g_exact.norm().item()) * float(g_target.norm().item())
    if denom <= 1e-12:
        return None
    return round(float(torch.dot(g_exact, g_target).item()) / denom, 6)


class _CaptureDone(Exception):
    pass


class _TeacherCaptureBackend:
    """Adapter backend capturing post-RoPE Q/K + hidden states at one Full-Attention layer.

    Earlier full-attention layers (only possible when target_layer is not the first one)
    are evaluated with dense causal SDPA so subsequent layer inputs remain exact.
    """

    def __init__(self, target_layer: int) -> None:
        self.target_layer = int(target_layer)
        self.query: torch.Tensor | None = None
        self.key: torch.Tensor | None = None
        self.hidden: torch.Tensor | None = None
        self.query_positions: torch.Tensor | None = None
        self.captured_layer: int | None = None

    def __call__(self, inputs: Any, query_chunk_size: int | None = None, observer: Any = None) -> Any:
        from hhsa.core.contracts import AttentionOutput

        lid = int(inputs.layer_idx)
        if lid == self.target_layer:
            self.query = inputs.query.detach().clone()
            self.key = inputs.key.detach().clone()
            self.hidden = inputs.hidden_states.detach().clone()
            self.query_positions = inputs.query_positions.detach().clone()
            self.captured_layer = lid
            raise _CaptureDone()
        q, k, v = inputs.query, inputs.key, inputs.value
        n_rep = int(q.shape[1]) // int(k.shape[1])
        k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
        v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
        out = F.scaled_dot_product_attention(
            q, k_exp, v_exp, is_causal=True, scale=float(inputs.scaling)
        )
        return AttentionOutput(output=out, selected_positions=None, diagnostics={"mode": "capture_dense"})


def capture_model_qk(
    *,
    model: Any,
    tokens: Sequence[int],
    target_layer: int,
    device: torch.device,
    cache_argument: str = "cache",
) -> dict[str, torch.Tensor]:
    """Run the frozen model only up to the target layer and capture Q/K/hidden states."""
    from transformers import DynamicCache

    from hhsa.adapters.hybrid import Qwen35Adapter

    adapter = Qwen35Adapter()
    backend = _TeacherCaptureBackend(target_layer)
    adapter.install(model)
    adapter.set_attention_backend(backend)
    try:
        with torch.inference_mode():
            inp = torch.tensor([list(tokens)], dtype=torch.long, device=device)
            cache = DynamicCache(config=model.config)
            try:
                model(
                    input_ids=inp,
                    cache_position=torch.arange(inp.shape[1], device=device, dtype=torch.long),
                    use_cache=True,
                    **{cache_argument: cache},
                )
            except _CaptureDone:
                pass
            except Exception as exc:
                if not isinstance(exc, _CaptureDone):
                    raise
            finally:
                del cache
    finally:
        adapter.uninstall(model)
    if backend.query is None or backend.key is None or backend.hidden is None:
        raise RuntimeError(
            f"Failed to capture layer {target_layer}; captured={backend.captured_layer}"
        )
    return {
        # Adapter Q/K carry a leading batch axis [1, H, L, D]; teacher-mode helpers
        # expect [H, L, D] and [H_kv, L, D].
        "query": backend.query.squeeze(0),
        "key": backend.key.squeeze(0),
        "hidden": backend.hidden,
        "query_positions": backend.query_positions,
    }


def _load_corpus_tokens(
    tokenizer: Any, corpus_file: Path, max_len: int, *, device: torch.device | None = None
) -> tuple[list[int], dict[str, Any]]:
    """Pick the longest available train-corpus document and return its first max_len tokens."""
    candidates: list[tuple[int, str, str]] = []
    if not corpus_file.is_file():
        raise FileNotFoundError(f"Teacher benchmark corpus not found: {corpus_file}")
    with corpus_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except Exception:
                continue
            text = str(doc.get("text", ""))
            if len(text) >= int(max_len) * 2:
                candidates.append((len(text), str(doc.get("doc_id", "")), text))
    if not candidates:
        # Fallback: concatenate documents until max_len tokens are accumulated.
        toks: list[int] = []
        ids: list[str] = []
        with corpus_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except Exception:
                    continue
                ids.append(str(doc.get("doc_id", "")))
                toks.extend(int(x) for x in tokenizer.encode(str(doc.get("text", "")), add_special_tokens=False))
                if len(toks) >= int(max_len):
                    return toks[: int(max_len)], {
                        "corpus_file": str(corpus_file),
                        "doc_ids": ids,
                        "tokens_available": len(toks),
                        "truncated": True,
                        "selection": "concatenated_documents",
                    }
        raise RuntimeError(f"Corpus {corpus_file} has insufficient tokens for {max_len}")
    candidates.sort(key=lambda x: x[0], reverse=True)
    char_count, doc_id, text = candidates[0]
    enc = tokenizer.encode(text, add_special_tokens=False)
    if len(enc) < int(max_len):
        raise RuntimeError(
            f"Longest candidate document {doc_id} has only {len(enc)} tokens < {max_len}"
        )
    return enc[: int(max_len)], {
        "corpus_file": str(corpus_file),
        "doc_ids": [doc_id],
        "tokens_available": len(enc),
        "char_count": char_count,
        "truncated": True,
        "selection": "single_longest_non_evaluated_train_document",
    }


def _extract_block_keys_from_indexer(
    idx_mod: Any, hidden: torch.Tensor, positions: torch.Tensor, block_size: int = BLOCK_SIZE
) -> torch.Tensor:
    from hhsa.core.indexer import apply_rope_from_positions, rms_normalize_no_weight

    seq_len = int(hidden.shape[1])
    n_blocks = seq_len // int(block_size)
    raw_k = idx_mod.project_k_raw(hidden)  # [1, 1, L, D]
    used = n_blocks * int(block_size)
    blk = raw_k[:, :, :used, :].to(torch.float32).view(1, 1, n_blocks, int(block_size), -1)
    if bool(getattr(idx_mod.config, "pre_pool_k_norm", False)):
        blk = rms_normalize_no_weight(blk, eps=float(idx_mod.config.rms_norm_eps))
    pooled = blk.mean(dim=3)
    if idx_mod.k_norm is not None:
        pooled = idx_mod.k_norm(pooled)
    block_pos = positions[:, 0:used:block_size].to(torch.long)
    roped = apply_rope_from_positions(
        pooled,
        block_pos,
        float(idx_mod.config.rope_theta),
        rotary_dim=int(idx_mod.config.rotary_dim),
    )
    return roped.squeeze(0).squeeze(0)  # [N_blk, D]


def _compute_indexer_scores_and_pool(
    *,
    bank: Any,
    target_layer: int,
    hidden: torch.Tensor,
    query_positions: torch.Tensor,
    query_indices: torch.Tensor,
    candidate_pool_blocks: int,
    block_size: int = BLOCK_SIZE,
) -> tuple[torch.Tensor | None, torch.Tensor | None, str]:
    """Return differentiable-style student block scores [Q, N_blk] and top-C pool [Q, C_blks]."""
    try:
        idx_mod = bank.get_layer(target_layer) if hasattr(bank, "get_layer") else bank.layers[str(target_layer)]
    except Exception:
        return None, None, "indexer_layer_unavailable"
    with torch.no_grad():
        positions = torch.arange(hidden.shape[1], device=hidden.device, dtype=torch.long).unsqueeze(0)
        q_idx = idx_mod.project_q(hidden, positions)  # [1, H, L, D]
        w = idx_mod.project_w(hidden)  # [1, H, L] or None
        blk_keys = _extract_block_keys_from_indexer(idx_mod, hidden, positions, block_size=block_size)
        n_blocks = int(blk_keys.shape[0])
        if n_blocks == 0:
            return None, None, "empty_block_keys"
        q_pos = query_indices.to(hidden.device).to(torch.long)
        q_sel = q_idx[0, :, q_pos, :].to(torch.float32)  # [H, Q, D]
        if w is None:
            w_sel = torch.ones((q_sel.shape[0], q_sel.shape[1]), device=q_sel.device, dtype=torch.float32)
        else:
            w_sel = w[0, :, q_pos].to(torch.float32)  # [H, Q]
        scale = 1.0 / math.sqrt(float(q_sel.shape[-1]))
        raw = torch.einsum("hqd,nd->hqn", q_sel, blk_keys.to(torch.float32)) * scale
        scores = (F.relu(raw) * w_sel[:, :, None]).sum(dim=0)  # [Q, N_blk]
        q_blk = (q_pos // int(block_size)).unsqueeze(1)
        blk_ids = torch.arange(n_blocks, device=scores.device).unsqueeze(0)
        valid = blk_ids < q_blk
        masked_scores = scores.masked_fill(~valid, float("-inf"))
        c_blocks = max(1, min(int(candidate_pool_blocks), n_blocks))
        top = torch.topk(masked_scores, k=c_blocks, dim=-1).indices.to(torch.int64)
        # Fill invalid entries with -1; candidate function filters them.
        valid_top = torch.gather(valid, 1, top)
        pool = torch.where(valid_top, top, torch.full_like(top, -1))
        return scores.detach(), pool.detach(), "real_indexer_topc"


def _pool_from_oracle(exact_mass: torch.Tensor, candidate_pool_blocks: int) -> torch.Tensor:
    c = max(1, min(int(candidate_pool_blocks), int(exact_mass.shape[1])))
    top = torch.topk(exact_mass.to(torch.float32), k=c, dim=-1).indices.to(torch.int64)
    return top


def _measure_mode(fn: Any, *, device: torch.device, repeats: int = 1) -> tuple[Any, dict[str, Any]]:
    """Time one mode after an untimed warmup call (avoids first-call allocator/cuBLAS bias)."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    _ = fn()  # warmup: same shape/code path, excluded from timing
    torch.cuda.synchronize(device)
    del _
    times_ms: list[float] = []
    peaks: list[float] = []
    result = None
    for _ in range(max(1, int(repeats))):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        result = fn()
        torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        peaks.append(float(torch.cuda.max_memory_allocated(device)) / (1024.0**2))
    return result, {
        "wall_ms_median": round(statistics.median(times_ms), 3),
        "wall_ms_all": [round(x, 3) for x in times_ms],
        "peak_vram_mib": round(max(peaks), 2),
        "repeats": max(1, int(repeats)),
    }


def _result_metrics(res: Any, exact_mass: torch.Tensor | None, query_indices: torch.Tensor) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mode": res.mode,
        "query_count": int(query_indices.numel()),
        "outside_pool_mass_ratio": round(float(res.outside_pool_mass_ratio), 6),
        "peak_logit_elements": int(res.peak_logit_elements),
    }
    if exact_mass is not None:
        out["max_abs_diff_vs_exact"] = round(block_mass_max_abs_diff(res.block_mass, exact_mass), 8)
        out["kl_from_exact"] = round(block_mass_kl(exact_mass, res.block_mass), 8)
    return out


def run_length_benchmark(
    *,
    length: int,
    q_full: torch.Tensor,
    k_full: torch.Tensor,
    hidden_full: torch.Tensor | None,
    bank: Any,
    target_layer: int,
    cfg: BenchmarkConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Run all Teacher modes at one context length using the captured layer Q/K."""
    n = int(length)
    q = q_full[:, :n, :].contiguous()
    k = k_full[:, :n, :].contiguous()
    hidden = hidden_full[:, :n, :].contiguous() if hidden_full is not None else None

    stream_idx = select_query_rows(n, cfg.streaming_rows).to(device)
    sample_idx = select_query_rows(n, cfg.query_rows).to(device)
    h_q, _, d = q.shape
    h_kv = k.shape[0]
    out: dict[str, Any] = {
        "length": n,
        "q_heads": int(h_q),
        "kv_heads": int(h_kv),
        "head_dim": int(d),
        "streaming_query_rows": int(stream_idx.numel()),
        "query_sampled_rows": int(sample_idx.numel()),
        "query_indices_streaming": [int(x) for x in stream_idx.tolist()],
        "query_indices_query_sampled": [int(x) for x in sample_idx.tolist()],
        "modes": {},
    }

    # 1) Streaming exact on streaming_rows
    streaming, timing = _measure_mode(
        lambda: compute_streaming_teacher_block_mass(
            q, k, query_indices=stream_idx, block_size=cfg.block_size, kv_chunk_tokens=cfg.kv_chunk
        ),
        device=device,
        repeats=cfg.repeats,
    )
    out["modes"]["streaming"] = {**timing, **_result_metrics(streaming, None, stream_idx)}

    # 2) Exact reference on streaming_rows (for streaming fidelity)
    exact_stream, timing_exact = _measure_mode(
        lambda: compute_exact_full_teacher_block_mass(
            q, k, query_indices=stream_idx, block_size=cfg.block_size
        ),
        device=device,
        repeats=cfg.repeats,
    )
    out["modes"]["exact_full_sampled_rows"] = {
        **timing_exact,
        **_result_metrics(exact_stream, None, stream_idx),
    }
    out["modes"]["streaming"].update(
        _result_metrics(streaming, exact_stream.block_mass, stream_idx)
    )

    # 3) Query-sampled mode (random subset via existing helper) + exact on its rows
    sampled, timing_sample = _measure_mode(
        lambda: compute_query_sampled_teacher_block_mass(
            q,
            k,
            sample_count=cfg.query_rows,
            block_size=cfg.block_size,
            kv_chunk_tokens=cfg.kv_chunk,
            seed=42,
        ),
        device=device,
        repeats=cfg.repeats,
    )
    exact_on_sampled, timing_exact2 = _measure_mode(
        lambda: compute_exact_full_teacher_block_mass(
            q, k, query_indices=sampled.query_indices, block_size=cfg.block_size
        ),
        device=device,
        repeats=cfg.repeats,
    )
    out["modes"]["query_sampled"] = {
        **timing_sample,
        **_result_metrics(sampled, exact_on_sampled.block_mass, sampled.query_indices),
        "exact_reference_wall_ms": timing_exact2["wall_ms_median"],
        "exact_reference_peak_vram_mib": timing_exact2["peak_vram_mib"],
    }

    # 4) Indexer candidate pool for candidate-restricted mode (evaluated on sample_idx)
    exact_query, timing_exact_q = _measure_mode(
        lambda: compute_exact_full_teacher_block_mass(
            q, k, query_indices=sample_idx, block_size=cfg.block_size
        ),
        device=device,
        repeats=cfg.repeats,
    )
    student_scores = None
    pool = None
    pool_source = "unavailable"
    if hidden is not None and bank is not None:
        try:
            scores, pool, pool_source = _compute_indexer_scores_and_pool(
                bank=bank,
                target_layer=target_layer,
                hidden=hidden,
                query_positions=None,
                query_indices=sample_idx,
                candidate_pool_blocks=cfg.candidate_pool_blocks,
                block_size=cfg.block_size,
            )
            if scores is not None:
                # scores computed on sample_idx; align with exact_query rows (same order).
                student_scores = scores
        except Exception as exc:
            pool_source = f"indexer_failed:{type(exc).__name__}: {exc}"
            pool = None
    if pool is None:
        pool = _pool_from_oracle(exact_query.block_mass, cfg.candidate_pool_blocks)
        pool_source = "oracle_topc_fallback" if pool_source == "unavailable" else pool_source
    restricted, timing_restricted = _measure_mode(
        lambda: compute_candidate_restricted_teacher_block_mass(
            q,
            k,
            pool,
            query_indices=sample_idx,
            block_size=cfg.block_size,
            sink_blocks=4,
            random_negative_blocks=8,
            exact_ref_mass=exact_query.block_mass,
            seed=42,
        ),
        device=device,
        repeats=cfg.repeats,
    )
    restricted_metrics = {
        **timing_restricted,
        **_result_metrics(restricted, exact_query.block_mass, sample_idx),
        "pool_source": pool_source,
        "candidate_pool_blocks": int(pool.shape[1]),
        "grad_cosine_vs_exact": _grad_cosine_vs_exact(
            restricted.block_mass,
            exact_query.block_mass,
            student_scores,
            sample_idx,
            block_size=cfg.block_size,
        ),
    }
    out["modes"]["candidate_restricted"] = restricted_metrics
    out["modes"]["exact_full_query_rows"] = {
        **timing_exact_q,
        **_result_metrics(exact_query, None, sample_idx),
    }
    # streaming fidelity on the query rows too (same-row comparison with candidate restricted)
    stream_q, timing_stream_q = _measure_mode(
        lambda: compute_streaming_teacher_block_mass(
            q, k, query_indices=sample_idx, block_size=cfg.block_size, kv_chunk_tokens=cfg.kv_chunk
        ),
        device=device,
        repeats=cfg.repeats,
    )
    out["modes"]["streaming_on_query_rows"] = {
        **timing_stream_q,
        **_result_metrics(stream_q, exact_query.block_mass, sample_idx),
    }

    # Simple cost ratios (measured, not extrapolated beyond measured row counts)
    st_ms = float(out["modes"]["streaming"]["wall_ms_median"])
    qs_ms = float(out["modes"]["query_sampled"]["wall_ms_median"])
    out["cost_summary"] = {
        "streaming_rows": int(stream_idx.numel()),
        "query_sampled_rows": int(sampled.query_indices.numel()),
        "streaming_wall_ms": st_ms,
        "query_sampled_wall_ms": qs_ms,
        "measured_row_count_ratio": (
            round(float(stream_idx.numel()) / max(1, int(sampled.query_indices.numel())), 3)
        ),
        "measured_time_ratio_streaming_over_query_sampled": round(
            st_ms / max(1e-6, qs_ms), 3
        ),
        "note": (
            "Wall time includes Python/PyTorch overhead and is for the measured row counts; "
            "row-count scaling is not linear at small Q because of fixed overhead."
        ),
    }
    return out


def _synthetic_256k(cfg: BenchmarkConfig, device: torch.device, *, h_q: int = 16, h_kv: int = 4, head_dim: int = 256) -> dict[str, Any]:
    """Synthetic-tensor 256K streaming/query-sampled sanity (explicitly NOT real-model data)."""
    n = 262144
    torch.manual_seed(42)
    q = torch.randn((h_q, n, head_dim), device=device, dtype=torch.bfloat16)
    k = torch.randn((h_kv, n, head_dim), device=device, dtype=torch.bfloat16)
    q_idx = select_query_rows(n, min(32, cfg.query_rows)).to(device)
    stream, timing = _measure_mode(
        lambda: compute_streaming_teacher_block_mass(
            q, k, query_indices=q_idx, block_size=cfg.block_size, kv_chunk_tokens=cfg.kv_chunk
        ),
        device=device,
        repeats=1,
    )
    sampled, timing_s = _measure_mode(
        lambda: compute_query_sampled_teacher_block_mass(
            q, k, sample_count=min(32, cfg.query_rows), block_size=cfg.block_size,
            kv_chunk_tokens=cfg.kv_chunk, seed=42,
        ),
        device=device,
        repeats=1,
    )
    return {
        "provenance": "synthetic_random_bf16_tensors_NOT_real_model",
        "seq_len": n,
        "h_q": h_q,
        "h_kv": h_kv,
        "head_dim": head_dim,
        "streaming_32rows": {**timing, "peak_logit_elements": int(stream.peak_logit_elements)},
        "query_sampled_32rows": {**timing_s, "peak_logit_elements": int(sampled.peak_logit_elements)},
    }


def run_benchmark(
    *,
    out_dir: Path,
    model_root: Path,
    corpus_file: Path,
    indexer_checkpoint: Path | None,
    cfg: BenchmarkConfig,
    max_wall_s: float,
    resume: bool = True,
) -> dict[str, Any]:
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from hhsa.core.indexer import IndexerBank
    from hhsa.eval.phase7_portability import HOSTS

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("p8c_teacher_modes_bench requires a CUDA device")
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "teacher_modes_bench.json"
    existing: dict[str, Any] = {}
    if resume and result_path.is_file():
        try:
            existing = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    host = HOSTS["qwen35-9b"]
    model_dir = Path(model_root) / host.repo / host.revision
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Pinned Qwen3.5-9B weights missing: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    text_cfg = model.config.get_text_config(decoder=True)
    full_attn_layers = [i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"]
    if not full_attn_layers:
        raise RuntimeError("Qwen3.5-9B has no full_attention layers")
    target_layer = int(cfg.target_layer) if cfg.target_layer is not None else int(full_attn_layers[0])
    if target_layer not in full_attn_layers:
        raise ValueError(f"target_layer {target_layer} is not a full-attention layer {full_attn_layers}")
    h_q = int(text_cfg.num_attention_heads)
    h_kv = int(text_cfg.num_key_value_heads)
    head_dim = int(getattr(text_cfg, "head_dim", int(text_cfg.hidden_size) // h_q))
    hidden_size = int(text_cfg.hidden_size)
    lengths = [int(x) for x in cfg.lengths]
    max_len = max(lengths)
    _log(t0, f"Loading tokens from {corpus_file} (max_len={max_len})")
    tokens, corpus_meta = _load_corpus_tokens(tokenizer, corpus_file, max_len)
    _log(t0, f"Tokens ready: {len(tokens)} from {corpus_meta.get('doc_ids')}")

    _log(t0, f"Capturing Q/K/hidden from layer {target_layer} via {model_dir.name} forward")
    t_cap = time.perf_counter()
    captured = capture_model_qk(
        model=model, tokens=tokens, target_layer=target_layer, device=device,
        cache_argument=host.cache_argument,
    )
    capture_wall = time.perf_counter() - t_cap
    q_full = captured["query"]
    k_full = captured["key"]
    hidden_full = captured["hidden"]
    _log(
        t0,
        f"Captured Q={tuple(q_full.shape)} K={tuple(k_full.shape)} H={tuple(hidden_full.shape)} "
        f"in {capture_wall:.1f}s",
    )

    # Free the main model before loading Indexer / running teacher modes.
    del model
    gc.collect()
    torch.cuda.empty_cache()

    bank = None
    bank_source = "unavailable"
    if indexer_checkpoint is not None and Path(indexer_checkpoint).is_file():
        try:
            bank, _meta = IndexerBank.load_checkpoint(Path(indexer_checkpoint), map_location=device)
            bank = bank.to(device=device, dtype=torch.bfloat16).eval()
            bank_source = str(indexer_checkpoint)
        except Exception as exc:
            bank_source = f"load_failed:{type(exc).__name__}: {exc}"
            bank = None
    else:
        bank_source = "checkpoint_missing"

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "p8c_teacher_modes_bench",
        "gate": "Gate 8B-Teacher",
        "gpu_name": torch.cuda.get_device_name(device),
        "model": {
            "repo": host.repo,
            "revision": host.revision,
            "model_dir": str(model_dir),
            "num_q_heads": h_q,
            "num_kv_heads": h_kv,
            "head_dim": head_dim,
            "hidden_size": hidden_size,
            "full_attention_layers": full_attn_layers,
        },
        "target_layer": target_layer,
        "provenance": {
            "qk_source": "real_frozen_qwen35_9b_forward_layer",
            "qk_capture_wall_s": round(capture_wall, 3),
            "corpus": corpus_meta,
            "indexer_checkpoint": bank_source,
            "note": (
                "64K/128K Q/K are real post-RoPE Q/K captured from the frozen model's target layer via "
                "causal prefix slicing from the max-length forward. 256K synthetic is explicitly labeled "
                "synthetic and is not a real-model result."
            ),
        },
        "config": asdict(cfg),
        "lengths": {},
        "analytical_256k": {},
        "synthetic_256k": None,
    }
    if existing.get("lengths"):
        payload["lengths"] = dict(existing["lengths"])
    if existing.get("synthetic_256k"):
        payload["synthetic_256k"] = existing["synthetic_256k"]

    def _save() -> None:
        tmp = result_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(result_path)

    # Analytical estimate table for 32K..256K (pure arithmetic, no model).
    for L in (32768, 65536, 131072, 262144):
        payload["analytical_256k"][str(L)] = estimate_teacher_memory_and_flops(
            seq_len=L,
            h_q=h_q,
            head_dim=head_dim,
            block_size=cfg.block_size,
            query_sample_count=cfg.query_rows,
            stream_kv_chunk=cfg.kv_chunk,
            candidate_pool_tokens=cfg.candidate_pool_blocks * cfg.block_size,
        )
    _save()

    # One-time tiny warmup so the first measured streaming call does not include cuBLAS /
    # allocator cold-start cost (the previous smoke showed ~364ms first-call overhead).
    if max_len >= 1024:
        try:
            with torch.no_grad():
                warm_idx = torch.tensor([1023], device=device, dtype=torch.long)
                _ = compute_streaming_teacher_block_mass(
                    q_full[:, :1024, :].contiguous(),
                    k_full[:, :1024, :].contiguous(),
                    query_indices=warm_idx,
                    block_size=cfg.block_size,
                    kv_chunk_tokens=min(int(cfg.kv_chunk), 256),
                )
                _ = compute_exact_full_teacher_block_mass(
                    q_full[:, :1024, :].contiguous(),
                    k_full[:, :1024, :].contiguous(),
                    query_indices=warm_idx,
                    block_size=cfg.block_size,
                )
            torch.cuda.synchronize(device)
            _log(t0, "Teacher-mode warmup completed (1024 tokens, 1 query row)")
        except Exception as exc:
            _log(t0, f"Teacher-mode warmup skipped/failed: {type(exc).__name__}: {exc}")

    try:
        for length in lengths:
            lkey = str(length)
            if resume and lkey in payload["lengths"]:
                _log(t0, f"Skip existing length {length}")
                continue
            if (time.perf_counter() - t0) >= float(max_wall_s):
                _log(t0, f"max_wall_s={max_wall_s} reached before L={length}; partial saved")
                break
            _log(t0, f"Running length {length}")
            payload["lengths"][lkey] = run_length_benchmark(
                length=length,
                q_full=q_full,
                k_full=k_full,
                hidden_full=hidden_full,
                bank=bank,
                target_layer=target_layer,
                cfg=cfg,
                device=device,
            )
            _save()
            m = payload["lengths"][lkey]["modes"]
            _log(
                t0,
                f"L={length}: streaming={m['streaming']['wall_ms_median']}ms "
                f"kl={m['streaming'].get('kl_from_exact')} "
                f"query_sampled={m['query_sampled']['wall_ms_median']}ms "
                f"restricted_outside={m['candidate_restricted']['outside_pool_mass_ratio']} "
                f"grad_cos={m['candidate_restricted']['grad_cosine_vs_exact']}",
            )
    finally:
        pass

    if cfg.include_synthetic_256k and not payload.get("synthetic_256k"):
        if (time.perf_counter() - t0) < float(max_wall_s):
            _log(t0, "Running synthetic 256K sanity (NOT real-model)")
            payload["synthetic_256k"] = _synthetic_256k(cfg, device)
            _save()
        else:
            _log(t0, "Skipping synthetic 256K due to max_wall_s")
    payload["elapsed_wall_s"] = round(time.perf_counter() - t0, 3)
    _save()
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-root", type=Path, default=Path(DEFAULT_MODEL_ROOT))
    p.add_argument("--corpus-file", type=Path, default=Path(DEFAULT_CORPUS_FILE))
    p.add_argument("--indexer-checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    p.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    p.add_argument("--query-rows", type=int, default=DEFAULT_QUERY_ROWS)
    p.add_argument("--streaming-rows", type=int, default=DEFAULT_STREAMING_ROWS)
    p.add_argument("--kv-chunk", type=int, default=DEFAULT_KV_CHUNK)
    p.add_argument("--candidate-pool-blocks", type=int, default=DEFAULT_CANDIDATE_POOL_BLOCKS)
    p.add_argument("--target-layer", type=int, default=None)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--include-synthetic-256k", action="store_true", default=False)
    p.add_argument("--max-wall-s", type=float, default=780.0)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--smoke", action="store_true", help="Tiny 8K smoke with few rows")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.smoke:
        args.lengths = [8192]
        args.query_rows = min(int(args.query_rows), 8)
        args.streaming_rows = min(int(args.streaming_rows), 16)
        args.include_synthetic_256k = False
        args.max_wall_s = min(float(args.max_wall_s), 240.0)
    cfg = BenchmarkConfig(
        lengths=tuple(int(x) for x in args.lengths),
        query_rows=int(args.query_rows),
        streaming_rows=int(args.streaming_rows),
        kv_chunk=int(args.kv_chunk),
        candidate_pool_blocks=int(args.candidate_pool_blocks),
        target_layer=args.target_layer,
        include_synthetic_256k=bool(args.include_synthetic_256k),
        repeats=int(args.repeats),
    )
    run_benchmark(
        out_dir=Path(args.out_dir),
        model_root=Path(args.model_root),
        corpus_file=Path(args.corpus_file),
        indexer_checkpoint=Path(args.indexer_checkpoint) if args.indexer_checkpoint else None,
        cfg=cfg,
        max_wall_s=float(args.max_wall_s),
        resume=bool(args.resume),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
