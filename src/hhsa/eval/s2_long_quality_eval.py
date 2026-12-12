"""Staged long-context quality evaluation (32K / 64K / 128K) for HHSA + KIVI + Full-Model CUDA Graph.

Evaluates 4 arms on identical inputs and identical Full-Model CUDA Graph execution:
  1. dense_bf16_triton_splitk_graph (Fair Dense BF16 reference)
  2. hhsa_bf16_g4_mode_e            (isolates sparsity degradation vs Dense)
  3. hhsa_k8v4_g4_mode_e            (isolates K8V4 quantization degradation vs HHSA BF16)
  4. hhsa_k4v4_g4_mode_e            (isolates K4V4 quantization degradation vs HHSA BF16)

Task suite (beyond single passkey):
  - mk_niah           : Multi-Needle / Multi-Value retrieval (RULER MK/MV-NIAH)
  - multi_evidence_vt : 3-hop Variable Tracking across separated depths + distractor chain
  - depth_sensitivity : Position-sensitivity sweep across context depths
  - decoy_resistance  : Near-miss decoy resistance under recency-bias trap
  - paired_nll        : Teacher-forced paired per-token delta-NLL on real corpus text

Attribution diagnostics recorded for sparse arms:
  - Indexer Recall (K=512 token hit rate on evidence spans)
  - K=512 truncation drop (C=2048 candidate block hit rate minus K=512 hit rate)
  - Selective Sharing (per-leader-layer recall breakdown)
  - KIVI quantization error (HHSA_BF16 vs K8V4 / K4V4 logits KL, cosine, delta-NLL, EM delta)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, StaticCache

from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.cache.hybrid_kivi_static_cache import (
    HybridKiviStaticCache,
    make_hybrid_kivi_static_cache_for_mode,
)
from hhsa.cache.hybrid_static_graph import (
    StaticFusedSparseBackend,
    snapshot_gdn_states,
)
from hhsa.core.indexer import IndexerBank
from hhsa.eval.e2e_benchmark import HOSTS
from hhsa.eval.s1_kivi_graph_bench import (
    _build_cache,
    _compare_logits_quality_vs_dense,
    _measure_bf16_static_cache_breakdown,
)
from hhsa.eval.s1_stage_b_optimized import (
    DEFAULT_F2L,
    AuditedFullModelGraphRunner,
    StaticDenseTritonGraphBackend,
    _log,
    _restore_gdn_states_inplace,
    _restore_inplace_pairs,
    _restore_static_cache_lengths_inplace,
    _snapshot_indexer_tail,
)
from hhsa.utils.device import synchronize


A100_80GB_USD_PER_SEC = 0.000994  # Modal A100-80GB function rate (~$3.5784/hr)

SPLIT_SEED_OFFSETS = {
    "dev": 10_000,
    "sealed_test": 90_000,
}

ARM_SPECS: list[tuple[str, str, str]] = [
    ("dense_bf16_triton_splitk_graph", "dense", "bf16_static"),
    ("hhsa_bf16_g4_mode_e", "sparse", "bf16_static"),
    ("hhsa_k8v4_g4_mode_e", "sparse", "kivi_k8v4"),
    ("hhsa_k4v4_g4_mode_e", "sparse", "kivi_k4v4"),
]


@dataclass
class QualitySample:
    sample_id: str
    task: str
    seq_len: int
    split: str
    seed: int
    prompt_ids: list[int]
    expected_values: list[str] = field(default_factory=list)
    decoy_values: list[str] = field(default_factory=list)
    evidence_spans: list[tuple[int, int]] = field(default_factory=list)
    decoy_spans: list[tuple[int, int]] = field(default_factory=list)
    eval_continuation_ids: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def load_split_documents(corpus_dir: Path, split: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load frozen dev or sealed_test JSONL corpus with SHA-256 verification."""
    if split not in SPLIT_SEED_OFFSETS:
        raise ValueError(f"Unsupported split '{split}'; expected one of {sorted(SPLIT_SEED_OFFSETS)}")
    fname = "dev.jsonl" if split == "dev" else "test.jsonl"
    path = corpus_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"Corpus split file not found: {path}")
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    docs: list[dict[str, Any]] = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            docs.append(json.loads(line))
    meta = {
        "split": split,
        "file": str(path),
        "sha256": sha256,
        "doc_count": len(docs),
        "seed_offset": SPLIT_SEED_OFFSETS[split],
    }
    return docs, meta


def _build_haystack_tokens(
    tokenizer: Any,
    docs: list[dict[str, Any]],
    *,
    budget_tokens: int,
    rng: random.Random,
) -> list[int]:
    """Assemble strictly NON-REPEATING real-corpus filler tokens of exact length `budget_tokens`."""
    pool = [d for d in docs if d.get("text")]
    if not pool:
        raise ValueError("No text documents available in corpus split")
    order = list(range(len(pool)))
    rng.shuffle(order)
    toks: list[int] = []
    for idx in order:
        if len(toks) >= budget_tokens:
            break
        txt = pool[idx]["text"]
        toks.extend(tokenizer.encode(txt + "\n", add_special_tokens=False))
    if len(toks) < budget_tokens:
        raise RuntimeError(
            f"Corpus split lacks sufficient non-repeating tokens: got {len(toks)} < {budget_tokens}. "
            "Repeating short texts is strictly prohibited."
        )
    return toks[:budget_tokens]


def _insert_snippets_with_spans(
    filler_ids: list[int],
    inserts: list[tuple[float, list[int], str]],
    question_ids: list[int],
) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """Insert `(depth, token_ids, role)` into `filler_ids` and return exact `(start, end)` spans."""
    sorted_ins = sorted(inserts, key=lambda x: x[0])
    total_filler = len(filler_ids)
    out: list[int] = []
    ev_spans: list[tuple[int, int]] = []
    dec_spans: list[tuple[int, int]] = []
    cursor = 0
    for depth, snip_ids, role in sorted_ins:
        target = max(cursor, min(total_filler, int(round(depth * total_filler))))
        out.extend(filler_ids[cursor:target])
        start_pos = len(out)
        out.extend(snip_ids)
        end_pos = len(out)
        if role == "evidence":
            ev_spans.append((start_pos, end_pos))
        elif role == "decoy":
            dec_spans.append((start_pos, end_pos))
        cursor = target
    out.extend(filler_ids[cursor:])
    out.extend(question_ids)
    return out, ev_spans, dec_spans


def build_mk_niah_sample(
    tokenizer: Any,
    docs: list[dict[str, Any]],
    *,
    seq_len: int,
    split: str,
    sample_idx: int,
    seed: int,
) -> QualitySample:
    """Multi-Needle / Multi-Value NIAH (2 target values + 2 non-target values across 4 depths)."""
    rng = random.Random(seed)
    tags = ["AMBER", "COBALT", "QUARTZ", "ONYX", "TOPAZ", "BERYL", "GARNET", "JASPER"]
    chosen = rng.sample(tags, 3)
    target_tag, other_a, other_b = f"{chosen[0]}-{rng.randint(10, 99)}", f"{chosen[1]}-{rng.randint(10, 99)}", f"{chosen[2]}-{rng.randint(10, 99)}"
    vals = [str(rng.randint(100000, 999999)) for _ in range(4)]
    v1, v2, d1, d2 = vals[0], vals[1], vals[2], vals[3]

    snippets = [
        (0.15, f"\n[LOG] Vault {target_tag} passcode part 1 is {v1}.\n", "evidence"),
        (0.38, f"\n[LOG] Vault {other_a} passcode part 1 is {d1}.\n", "decoy"),
        (0.62, f"\n[LOG] Vault {target_tag} passcode part 2 is {v2}.\n", "evidence"),
        (0.85, f"\n[LOG] Vault {other_b} passcode part 2 is {d2}.\n", "decoy"),
    ]
    question = (
        f"\nQuestion: What are the two 6-digit passcodes (part 1 and part 2) for Vault {target_tag}?\n"
        f"Answer: The passcodes for Vault {target_tag} are "
    )
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    enc_ins = [(d, tokenizer.encode(s, add_special_tokens=False), r) for d, s, r in snippets]
    budget = seq_len - len(q_ids) - sum(len(x[1]) for x in enc_ins)
    if budget < 64:
        raise ValueError(f"seq_len={seq_len} too small for mk_niah")
    filler = _build_haystack_tokens(tokenizer, docs, budget_tokens=budget, rng=rng)
    prompt_ids, ev_spans, dec_spans = _insert_snippets_with_spans(filler, enc_ins, q_ids)
    return QualitySample(
        sample_id=f"{split}_mk_niah_L{seq_len}_{sample_idx:03d}",
        task="mk_niah",
        seq_len=len(prompt_ids),
        split=split,
        seed=seed,
        prompt_ids=prompt_ids,
        expected_values=[v1, v2],
        decoy_values=[d1, d2],
        evidence_spans=ev_spans,
        decoy_spans=dec_spans,
        metadata={"target_tag": target_tag, "depths": [0.15, 0.62]},
    )


def build_multi_evidence_vt_sample(
    tokenizer: Any,
    docs: list[dict[str, Any]],
    *,
    seq_len: int,
    split: str,
    sample_idx: int,
    seed: int,
) -> QualitySample:
    """Multi-Evidence 3-Hop Variable Tracking across separated depths + distractor chain."""
    rng = random.Random(seed)
    idx = rng.randint(10, 89)
    x0, x1, x2 = f"X{idx}A", f"X{idx}B", f"X{idx}C"
    y0, y1 = f"Y{idx}A", f"Y{idx}B"
    true_val = str(rng.randint(100000, 999999))
    decoy_val = str(rng.randint(100000, 999999))
    while decoy_val == true_val:
        decoy_val = str(rng.randint(100000, 999999))

    snippets = [
        (0.18, f"\n[VAR] Assign variable {x0} = {true_val}.\n", "evidence"),
        (0.34, f"\n[VAR] Assign variable {y0} = {decoy_val}.\n", "decoy"),
        (0.50, f"\n[VAR] Assign variable {x1} = {x0}.\n", "evidence"),
        (0.66, f"\n[VAR] Assign variable {y1} = {y0}.\n", "decoy"),
        (0.82, f"\n[VAR] Assign variable {x2} = {x1}.\n", "evidence"),
    ]
    question = (
        f"\nQuestion: Following the variable assignments above, what is the 6-digit numeric value of variable {x2}?\n"
        f"Answer: The numeric value of variable {x2} is "
    )
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    enc_ins = [(d, tokenizer.encode(s, add_special_tokens=False), r) for d, s, r in snippets]
    budget = seq_len - len(q_ids) - sum(len(x[1]) for x in enc_ins)
    if budget < 64:
        raise ValueError(f"seq_len={seq_len} too small for multi_evidence_vt")
    filler = _build_haystack_tokens(tokenizer, docs, budget_tokens=budget, rng=rng)
    prompt_ids, ev_spans, dec_spans = _insert_snippets_with_spans(filler, enc_ins, q_ids)
    return QualitySample(
        sample_id=f"{split}_multi_evidence_vt_L{seq_len}_{sample_idx:03d}",
        task="multi_evidence_vt",
        seq_len=len(prompt_ids),
        split=split,
        seed=seed,
        prompt_ids=prompt_ids,
        expected_values=[true_val],
        decoy_values=[decoy_val],
        evidence_spans=ev_spans,
        decoy_spans=dec_spans,
        metadata={"chain": [x0, x1, x2], "depths": [0.18, 0.50, 0.82]},
    )


def build_depth_sensitivity_sample(
    tokenizer: Any,
    docs: list[dict[str, Any]],
    *,
    seq_len: int,
    split: str,
    sample_idx: int,
    seed: int,
    depth: float,
) -> QualitySample:
    """Position-sensitivity needle retrieval at explicit depth in [0.0, 1.0]."""
    rng = random.Random(seed)
    key_id = f"POS-{rng.randint(100, 999)}"
    magic = str(rng.randint(100000, 999999))
    snip = f"\nThe special magic number for key {key_id} is {magic}.\n"
    question = (
        f"\nQuestion: What is the special magic number for key {key_id}?\n"
        f"Answer: The special magic number for key {key_id} is "
    )
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    s_ids = tokenizer.encode(snip, add_special_tokens=False)
    budget = seq_len - len(q_ids) - len(s_ids)
    if budget < 64:
        raise ValueError(f"seq_len={seq_len} too small for depth_sensitivity")
    filler = _build_haystack_tokens(tokenizer, docs, budget_tokens=budget, rng=rng)
    prompt_ids, ev_spans, dec_spans = _insert_snippets_with_spans(filler, [(depth, s_ids, "evidence")], q_ids)
    return QualitySample(
        sample_id=f"{split}_depth_{int(round(depth * 100)):02d}_L{seq_len}_{sample_idx:03d}",
        task="depth_sensitivity",
        seq_len=len(prompt_ids),
        split=split,
        seed=seed,
        prompt_ids=prompt_ids,
        expected_values=[magic],
        decoy_values=[],
        evidence_spans=ev_spans,
        decoy_spans=dec_spans,
        metadata={"key_id": key_id, "depth": round(depth, 2)},
    )


def build_decoy_resistance_sample(
    tokenizer: Any,
    docs: list[dict[str, Any]],
    *,
    seq_len: int,
    split: str,
    sample_idx: int,
    seed: int,
) -> QualitySample:
    """Near-miss decoy resistance: 1 early true key + 4 later near-miss decoy keys."""
    rng = random.Random(seed)
    prefix = rng.choice(["VERIDIAN", "SOLSTICE", "MERIDIAN", "CATALYST", "OBSIDIAN"])
    base_num = rng.randint(20, 89)
    true_key = f"{prefix}-{base_num}"
    decoy_keys = [f"{prefix}-{base_num + d}" for d in (-1, 1, 2, 3)]
    all_vals: list[str] = []
    while len(all_vals) < 5:
        v = str(rng.randint(100000, 999999))
        if v not in all_vals:
            all_vals.append(v)
    true_val, decoy_vals = all_vals[0], all_vals[1:]

    snippets = [(0.22, f"\n[AUTH] Access code for badge {true_key} is {true_val}.\n", "evidence")]
    for d_depth, dk, dv in zip((0.45, 0.60, 0.75, 0.90), decoy_keys, decoy_vals):
        snippets.append((d_depth, f"\n[AUTH] Access code for badge {dk} is {dv}.\n", "decoy"))

    question = (
        f"\nQuestion: What is the exact 6-digit access code for badge {true_key} (do not confuse with similar badge numbers)?\n"
        f"Answer: The access code for badge {true_key} is "
    )
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    enc_ins = [(d, tokenizer.encode(s, add_special_tokens=False), r) for d, s, r in snippets]
    budget = seq_len - len(q_ids) - sum(len(x[1]) for x in enc_ins)
    if budget < 64:
        raise ValueError(f"seq_len={seq_len} too small for decoy_resistance")
    filler = _build_haystack_tokens(tokenizer, docs, budget_tokens=budget, rng=rng)
    prompt_ids, ev_spans, dec_spans = _insert_snippets_with_spans(filler, enc_ins, q_ids)
    return QualitySample(
        sample_id=f"{split}_decoy_L{seq_len}_{sample_idx:03d}",
        task="decoy_resistance",
        seq_len=len(prompt_ids),
        split=split,
        seed=seed,
        prompt_ids=prompt_ids,
        expected_values=[true_val],
        decoy_values=decoy_vals,
        evidence_spans=ev_spans,
        decoy_spans=dec_spans,
        metadata={"true_key": true_key, "decoy_keys": decoy_keys, "true_depth": 0.22},
    )


def build_paired_nll_sample(
    tokenizer: Any,
    docs: list[dict[str, Any]],
    *,
    seq_len: int,
    eval_tokens: int,
    split: str,
    sample_idx: int,
    seed: int,
) -> QualitySample:
    """Single-book non-repeating natural long-text continuation sample (PG-19) for paired delta-NLL."""
    needed = seq_len + eval_tokens
    pool = [d for d in docs if d.get("text")]
    if not pool:
        raise ValueError("No text documents available for paired_nll")
    rng = random.Random(seed)
    order = list(range(len(pool)))
    rng.shuffle(order)
    chosen_doc: dict[str, Any] | None = None
    chosen_ids: list[int] | None = None
    # Prefer a SINGLE coherent book/document >= needed tokens (no concatenation, zero repetition)
    rotated = order[sample_idx % len(order) :] + order[: sample_idx % len(order)]
    for idx in rotated:
        doc = pool[idx]
        enc = tokenizer.encode(doc["text"], add_special_tokens=False)
        if len(enc) >= needed:
            chosen_doc = doc
            chosen_ids = enc[:needed]
            break
    if chosen_doc is None or chosen_ids is None:
        raise RuntimeError(
            f"No single non-repeating natural long document has >= {needed} tokens in split '{split}'. "
            "Repeating short texts to reach seq_len is strictly prohibited."
        )
    return QualitySample(
        sample_id=f"{split}_paired_nll_L{seq_len}_{sample_idx:03d}",
        task="paired_nll",
        seq_len=seq_len,
        split=split,
        seed=seed,
        prompt_ids=chosen_ids[:seq_len],
        eval_continuation_ids=chosen_ids[seq_len:needed],
        metadata={
            "eval_tokens": eval_tokens,
            "doc_id": chosen_doc.get("doc_id"),
            "title": chosen_doc.get("title", ""),
            "source_repo": chosen_doc.get("source_repo", "unknown"),
            "single_coherent_document": True,
            "repetition_used": False,
            "task_origin": "pg19_natural_long_book_paired_nll",
        },
    )


def score_retrieval_sample(
    generated_text: str,
    expected_values: list[str],
    decoy_values: list[str],
) -> dict[str, Any]:
    """Score multi-needle / single-needle exact match, per-needle recall, and decoy confusion."""
    found_digits = re.findall(r"\d{6}", generated_text)
    found_set = set(found_digits)
    hits = [v for v in expected_values if v in found_set or v in generated_text]
    recall = len(hits) / max(1, len(expected_values))
    exact_all = len(hits) == len(expected_values) and len(expected_values) > 0
    decoy_hits = [d for d in decoy_values if d in found_set]
    decoy_confused = bool(decoy_hits) and not exact_all
    return {
        "exact_match": exact_all,
        "per_needle_recall": round(recall, 4),
        "expected_hits": hits,
        "decoy_hits": decoy_hits,
        "decoy_confused": decoy_confused,
        "extracted_digits": found_digits[:8],
    }


def compute_paired_delta_stats(
    cand_nlls: list[float],
    ref_nlls: list[float],
) -> dict[str, Any]:
    """Compute paired delta (cand - ref) mean, std, median, and normal-approx 95% CI."""
    if len(cand_nlls) != len(ref_nlls) or not cand_nlls:
        return {"count": 0, "mean_delta": None, "std_delta": None, "median_delta": None, "ci95": None}
    deltas = [c - r for c, r in zip(cand_nlls, ref_nlls)]
    n = len(deltas)
    mean_d = statistics.fmean(deltas)
    std_d = statistics.stdev(deltas) if n > 1 else 0.0
    se = std_d / math.sqrt(n) if n > 1 else 0.0
    half_ci = 1.96 * se
    return {
        "count": n,
        "mean_delta": round(mean_d, 6),
        "std_delta": round(std_d, 6),
        "median_delta": round(statistics.median(deltas), 6),
        "ci95": [round(mean_d - half_ci, 6), round(mean_d + half_ci, 6)],
        "cand_mean_nll": round(statistics.fmean(cand_nlls), 6),
        "ref_mean_nll": round(statistics.fmean(ref_nlls), 6),
    }


def compute_indexer_attribution(
    *,
    leader_token_slots: dict[int, list[int]],
    leader_pool_blocks: dict[int, list[int]],
    evidence_spans: list[tuple[int, int]],
    decoy_spans: list[tuple[int, int]],
    block_size: int = 64,
) -> dict[str, Any]:
    """Attribute recall to Indexer (C=2048), K=512 budget truncation, and Selective Sharing (per-leader)."""
    if not evidence_spans or not leader_token_slots:
        return {}

    per_leader: dict[str, dict[str, float]] = {}
    ev_hit_any_k512 = [False] * len(evidence_spans)
    ev_hit_any_c2048 = [False] * len(evidence_spans)
    k512_recalls: list[float] = []
    c2048_recalls: list[float] = []
    decoy_k512_rates: list[float] = []

    for lid in sorted(leader_token_slots):
        slot_set = {int(p) for p in leader_token_slots[lid] if int(p) >= 0}
        pool_set = {int(b) for b in leader_pool_blocks.get(lid, []) if int(b) >= 0}

        k_hits = 0
        c_hits = 0
        for i, (s, e) in enumerate(evidence_spans):
            hit_k = any(pos in slot_set for pos in range(s, e))
            span_blocks = range(s // block_size, (max(s, e - 1) // block_size) + 1)
            hit_c = any(b in pool_set for b in span_blocks) or hit_k
            if hit_k:
                k_hits += 1
                ev_hit_any_k512[i] = True
            if hit_c:
                c_hits += 1
                ev_hit_any_c2048[i] = True

        rk = k_hits / len(evidence_spans)
        rc = c_hits / len(evidence_spans)
        k512_recalls.append(rk)
        c2048_recalls.append(rc)

        d_rate = 0.0
        if decoy_spans:
            d_hits = sum(1 for (s, e) in decoy_spans if any(pos in slot_set for pos in range(s, e)))
            d_rate = d_hits / len(decoy_spans)
            decoy_k512_rates.append(d_rate)

        per_leader[f"L{lid}"] = {
            "recall_k512": round(rk, 4),
            "recall_c2048": round(rc, 4),
            "k512_truncation_drop": round(max(0.0, rc - rk), 4),
            "decoy_hit_rate_k512": round(d_rate, 4),
        }

    mean_k = statistics.fmean(k512_recalls)
    mean_c = statistics.fmean(c2048_recalls)
    return {
        "evidence_recall_k512_mean": round(mean_k, 4),
        "evidence_recall_k512_any_leader": round(sum(ev_hit_any_k512) / len(evidence_spans), 4),
        "evidence_recall_c2048_mean": round(mean_c, 4),
        "evidence_recall_c2048_any_leader": round(sum(ev_hit_any_c2048) / len(evidence_spans), 4),
        "k512_truncation_drop_mean": round(max(0.0, mean_c - mean_k), 4),
        "leader_recall_spread": round(max(k512_recalls) - min(k512_recalls), 4),
        "decoy_hit_rate_k512_mean": round(statistics.fmean(decoy_k512_rates), 4) if decoy_k512_rates else 0.0,
        "per_leader": per_leader,
    }


def build_eval_suite(
    tokenizer: Any,
    docs: list[dict[str, Any]],
    *,
    seq_len: int,
    split: str,
    mode: str,
    n_mk_niah: int,
    n_multi_evidence: int,
    depth_points: list[float],
    n_depth_per_point: int,
    n_decoy: int,
    n_paired_nll: int,
    nll_eval_tokens: int,
) -> list[QualitySample]:
    """Build deterministic non-overlapping evaluation samples for one context length."""
    base_seed = SPLIT_SEED_OFFSETS[split] + seq_len * 17
    samples: list[QualitySample] = []

    for i in range(n_mk_niah):
        samples.append(
            build_mk_niah_sample(
                tokenizer, docs, seq_len=seq_len, split=split, sample_idx=i, seed=base_seed + 100 + i
            )
        )
    for i in range(n_multi_evidence):
        samples.append(
            build_multi_evidence_vt_sample(
                tokenizer, docs, seq_len=seq_len, split=split, sample_idx=i, seed=base_seed + 200 + i
            )
        )
    for d_idx, depth in enumerate(depth_points):
        for i in range(n_depth_per_point):
            samples.append(
                build_depth_sensitivity_sample(
                    tokenizer,
                    docs,
                    seq_len=seq_len,
                    split=split,
                    sample_idx=d_idx * 10 + i,
                    seed=base_seed + 300 + d_idx * 31 + i,
                    depth=depth,
                )
            )
    for i in range(n_decoy):
        samples.append(
            build_decoy_resistance_sample(
                tokenizer, docs, seq_len=seq_len, split=split, sample_idx=i, seed=base_seed + 500 + i
            )
        )
    for i in range(n_paired_nll):
        samples.append(
            build_paired_nll_sample(
                tokenizer,
                docs,
                seq_len=seq_len,
                eval_tokens=nll_eval_tokens,
                split=split,
                sample_idx=i,
                seed=base_seed + 700 + i,
            )
        )
    return samples


def _snapshot_leader_diagnostics(backend: StaticFusedSparseBackend) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    tok_slots: dict[int, list[int]] = {}
    pool_blocks: dict[int, list[int]] = {}
    for lid in backend.leader_layers:
        tok_slots[lid] = backend.candidate_buf.token_slots_buf(lid).view(-1).detach().to("cpu").tolist()
        pool_blocks[lid] = backend.candidate_buf.pool_slots_buf(lid).view(-1).detach().to("cpu").tolist()
    return tok_slots, pool_blocks


@torch.inference_mode()
def evaluate_sample_on_arm(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    backend: Any,
    kind: str,
    cache_mode: str,
    cache_argument: str,
    vocab_size: int,
    full_attn_layers: list[int],
    block_size: int,
    sample: QualitySample,
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate one QualitySample on one arm using AuditedFullModelGraphRunner."""
    seq_len = len(sample.prompt_ids)
    eval_steps = len(sample.eval_continuation_ids) if sample.task == "paired_nll" else max_new_tokens
    max_cache_len = seq_len + eval_steps + 24
    prompt_t = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)

    t_s0 = time.perf_counter()
    if hasattr(backend, "reset_state"):
        backend.reset_state()

    cache = _build_cache(cache_mode, model_config=model.config, max_cache_len=max_cache_len)
    out_pre = model(
        input_ids=prompt_t,
        cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
        use_cache=True,
        logits_to_keep=1,
        **{cache_argument: cache},
    )
    logits_pre_fp32 = out_pre.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32).clone()
    first_tok = out_pre.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()

    # Capture & restore post-prefill state for bit-exact Graph replay from seq_len
    start_blk = seq_len // block_size
    gdn_post = snapshot_gdn_states(cache)
    kivi_post = cache.snapshot_kivi_states() if isinstance(cache, HybridKiviStaticCache) else None
    idx_backup = _snapshot_indexer_tail(backend, start_blk) if kind == "sparse" else []

    runner = AuditedFullModelGraphRunner(
        model,
        cache=cache,
        cache_argument=cache_argument,
        device=device,
        vocab_size=vocab_size,
        capture_logits=True,
    )
    audit = runner.capture(first_tok, start_pos=seq_len, warmup_steps=2)
    if not audit.captured or audit.fallback_to_eager:
        raise RuntimeError(f"Graph capture failed on {sample.sample_id} ({cache_mode}): {audit}")

    _restore_gdn_states_inplace(cache, gdn_post)
    if isinstance(cache, HybridKiviStaticCache) and kivi_post is not None:
        cache.restore_kivi_states_inplace(kivi_post)
    else:
        _restore_static_cache_lengths_inplace(cache, seq_len)
    _restore_inplace_pairs(idx_backup)

    # Unified KV-only vs GDN memory breakdown (Item 6)
    if isinstance(cache, HybridKiviStaticCache):
        mem_bd = cache.detailed_memory_breakdown()
    else:
        mem_bd = _measure_bf16_static_cache_breakdown(cache, active_seq_len=seq_len)

    if sample.task == "paired_nll":
        cont = sample.eval_continuation_ids
        nlls: list[float] = []
        # Token 0 predicted from prefill logits
        tgt0 = torch.tensor([cont[0]], dtype=torch.long)
        nlls.append(float(F.cross_entropy(logits_pre_fp32, tgt0).item()))
        # Teacher-forced Graph replay for tokens 1..T-1
        for step_idx in range(1, len(cont)):
            prev_tok = torch.tensor([[cont[step_idx - 1]]], dtype=torch.long, device=device)
            runner.reset_cursor(prev_tok, seq_len + step_idx - 1)
            _ = runner.replay()
            step_logits = runner.last_logits_fp32_cpu()
            tgt = torch.tensor([cont[step_idx]], dtype=torch.long)
            nlls.append(float(F.cross_entropy(step_logits, tgt).item()))

        synchronize(device)
        wall_s = round(time.perf_counter() - t_s0, 3)
        del runner, cache, out_pre, prompt_t
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "sample_id": sample.sample_id,
            "task": sample.task,
            "wall_s": wall_s,
            "graph_captured": bool(audit.captured and not audit.fallback_to_eager),
            "mean_nll": round(statistics.fmean(nlls), 6),
            "per_token_nll": [round(x, 6) for x in nlls],
            "memory_breakdown": mem_bd,
        }

    # Retrieval task: greedy decode via Graph replay
    runner.reset_cursor(first_tok, seq_len)
    gen_ids: list[int] = [int(first_tok.item())]
    step0_logits_fp32: torch.Tensor | None = None
    leader_tok_slots: dict[int, list[int]] = {}
    leader_pool_blocks: dict[int, list[int]] = {}

    for step_idx in range(max_new_tokens - 1):
        out_tok = runner.replay()
        if step_idx == 0:
            step0_logits_fp32 = runner.last_logits_fp32_cpu()
            if kind == "sparse":
                leader_tok_slots, leader_pool_blocks = _snapshot_leader_diagnostics(backend)
        gen_ids.append(int(out_tok.item()))

    synchronize(device)
    wall_s = round(time.perf_counter() - t_s0, 3)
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
        if kind == "sparse"
        else {}
    )

    del runner, cache, out_pre, prompt_t
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "sample_id": sample.sample_id,
        "task": sample.task,
        "wall_s": wall_s,
        "graph_captured": bool(audit.captured and not audit.fallback_to_eager),
        "generated_text": gen_text,
        "score": score,
        "indexer_attribution": attr,
        "memory_breakdown": mem_bd,
        "_step0_logits_fp32": step0_logits_fp32 if step0_logits_fp32 is not None else logits_pre_fp32,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/vol/models"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/vol/data/eval_corpus_v1"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/vol/checkpoints/runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt"),
    )
    parser.add_argument("--split", choices=["dev", "sealed_test"], default="dev")
    parser.add_argument("--mode", choices=["probe", "formal"], default="probe")
    parser.add_argument("--lengths", type=int, nargs="+", default=[32768, 65536, 131072])
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--nll-eval-tokens", type=int, default=64)
    parser.add_argument("--n-mk-niah", type=int, default=1)
    parser.add_argument("--n-multi-evidence", type=int, default=1)
    parser.add_argument("--depth-points", type=float, nargs="+", default=[0.50])
    parser.add_argument("--n-depth-per-point", type=int, default=1)
    parser.add_argument("--n-decoy", type=int, default=1)
    parser.add_argument("--n-paired-nll", type=int, default=1)
    parser.add_argument("--k8v4-splits", type=int, default=8)
    parser.add_argument("--k4v4-splits", type=int, default=8)
    parser.add_argument("--max-wall-s", type=float, default=440.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    docs, split_meta = load_split_documents(args.corpus_dir, args.split)
    _log(t0, f"Loaded split={args.split} ({split_meta['doc_count']} docs, sha256={split_meta['sha256'][:12]})")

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
    follower_to_leader_g4 = dict(DEFAULT_F2L)
    bank, _meta = IndexerBank.load_checkpoint(args.checkpoint, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()
    block_size = int(bank.config.block_size)

    # One-time global model JIT warmup
    _log(t0, "Running one-time global model JIT warmup (L=512)...")
    t_jit0 = time.perf_counter()
    with torch.inference_mode():
        warm_ids = _build_haystack_tokens(tokenizer, docs, budget_tokens=512, rng=random.Random(1234))
        warm_prompt = torch.tensor([warm_ids], dtype=torch.long, device=device)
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
        "mode": args.mode,
        "evaluation_scope": (
            "small_sample_cost_and_diagnostic_probe_NOT_statistical_non_inferiority_proof"
            if args.mode == "probe"
            else "staged_long_context_quality_evaluation"
        ),
        "official_ruler_benchmark": False,
        "retrieval_task_origin": "custom_ruler_style_synthetic_NOT_official_ruler",
        "paired_nll_corpus_policy": "single_coherent_non_repeating_pg19_book_no_text_repetition",
        "indexer_training_regime": "4k_distilled_fixed_zero_shot_long_generalization",
        "additional_distillation_applied": False,
        "statistical_non_inferiority_proven": False,
        "gpu_name": torch.cuda.get_device_name(device),
        "corpus_split": split_meta,
        "global_jit_s": global_jit_s,
        "protocol": {
            "lengths": list(args.lengths),
            "max_new_tokens": int(args.max_new_tokens),
            "nll_eval_tokens": int(args.nll_eval_tokens),
            "kivi_splits": {"k8v4": int(args.k8v4_splits), "k4v4": int(args.k4v4_splits)},
            "max_wall_s": float(args.max_wall_s),
        },
        "lengths_completed": [],
        "cost_per_sample_by_length": {},
        "results_by_length": {},
    }

    adapter = Qwen35Adapter()
    adapter.install(model)
    all_graphs_ok = True
    try:
        for seq_len in args.lengths:
            elapsed_s = time.perf_counter() - t0
            if elapsed_s > args.max_wall_s - 45.0:
                _log(t0, f"Stopping before L={seq_len} due to max_wall_s guard (elapsed={elapsed_s:.1f}s)")
                break

            # Probe mode uses compact sample counts at 64K/128K to stay strictly inside $0.50
            if args.mode == "probe" and seq_len == 65536:
                suite = build_eval_suite(
                    tokenizer, docs, seq_len=seq_len, split=args.split, mode=args.mode,
                    n_mk_niah=1, n_multi_evidence=1, depth_points=[], n_depth_per_point=0,
                    n_decoy=0, n_paired_nll=1, nll_eval_tokens=args.nll_eval_tokens,
                )
            elif args.mode == "probe" and seq_len >= 131072:
                suite = build_eval_suite(
                    tokenizer, docs, seq_len=seq_len, split=args.split, mode=args.mode,
                    n_mk_niah=1, n_multi_evidence=0, depth_points=[], n_depth_per_point=0,
                    n_decoy=0, n_paired_nll=1, nll_eval_tokens=args.nll_eval_tokens,
                )
            else:
                suite = build_eval_suite(
                    tokenizer, docs, seq_len=seq_len, split=args.split, mode=args.mode,
                    n_mk_niah=args.n_mk_niah, n_multi_evidence=args.n_multi_evidence,
                    depth_points=args.depth_points, n_depth_per_point=args.n_depth_per_point,
                    n_decoy=args.n_decoy, n_paired_nll=args.n_paired_nll,
                    nll_eval_tokens=args.nll_eval_tokens,
                )

            _log(t0, f"================ L={seq_len} ({len(suite)} samples x 4 arms) ================")
            t_len0 = time.perf_counter()
            max_cache_len = seq_len + max(args.max_new_tokens, args.nll_eval_tokens) + 24

            per_arm_results: dict[str, dict[str, Any]] = {a: {} for a, _, _ in ARM_SPECS}
            logits_store: dict[str, dict[str, torch.Tensor]] = {a: {} for a, _, _ in ARM_SPECS}

            for arm_name, kind, cache_mode in ARM_SPECS:
                if kind == "dense":
                    backend: Any = StaticDenseTritonGraphBackend(
                        num_q_heads=num_q_heads, head_dim=head_dim, device=device
                    )
                else:
                    ks = args.k8v4_splits if cache_mode == "kivi_k8v4" else (args.k4v4_splits if cache_mode == "kivi_k4v4" else 1)
                    backend = StaticFusedSparseBackend(
                        indexer_bank=bank,
                        full_attention_layers=full_attn_layers,
                        follower_to_leader=follower_to_leader_g4,
                        max_cache_len=max_cache_len,
                        token_budget=512,
                        candidate_budget=2048,
                        mandatory_sink_blocks=1,
                        dtype=torch.bfloat16,
                        device=device,
                        enable_partial_graph=False,
                        kivi_num_splits=ks,
                        num_q_heads=num_q_heads,
                        head_dim=head_dim,
                    )
                adapter.set_attention_backend(backend)
                for samp in suite:
                    if time.perf_counter() - t0 > args.max_wall_s:
                        _log(t0, f"Hit max_wall_s during L={seq_len} {arm_name} {samp.sample_id}; stopping early.")
                        break
                    res = evaluate_sample_on_arm(
                        model=model,
                        tokenizer=tokenizer,
                        backend=backend,
                        kind=kind,
                        cache_mode=cache_mode,
                        cache_argument=host.cache_argument,
                        vocab_size=vocab_size,
                        full_attn_layers=full_attn_layers,
                        block_size=block_size,
                        sample=samp,
                        max_new_tokens=args.max_new_tokens,
                        device=device,
                    )
                    if not res["graph_captured"]:
                        all_graphs_ok = False
                    if "_step0_logits_fp32" in res:
                        logits_store[arm_name][samp.sample_id] = res.pop("_step0_logits_fp32")
                    per_arm_results[arm_name][samp.sample_id] = res
                    _log(
                        t0,
                        f"L={seq_len} {arm_name:30s} {samp.sample_id}: wall={res['wall_s']:.2f}s "
                        + (
                            f"mean_nll={res['mean_nll']:.4f}"
                            if samp.task == "paired_nll"
                            else f"em={res['score']['exact_match']} rec={res['score']['per_needle_recall']} decoy={res['score']['decoy_confused']}"
                        ),
                    )
                del backend
                gc.collect()
                torch.cuda.empty_cache()

            # Aggregate per-task accuracy, logits parity (vs Dense & vs HHSA BF16), and Paired delta-NLL
            task_summary: dict[str, dict[str, Any]] = {}
            for arm_name, _, _ in ARM_SPECS:
                by_task: dict[str, list[dict[str, Any]]] = {}
                for sid, rec in per_arm_results[arm_name].items():
                    by_task.setdefault(rec["task"], []).append(rec)
                arm_sum: dict[str, Any] = {}
                for tname, recs in by_task.items():
                    if tname == "paired_nll":
                        all_toks = [x for r in recs for x in r["per_token_nll"]]
                        arm_sum[tname] = {
                            "num_samples": len(recs),
                            "num_tokens": len(all_toks),
                            "mean_nll": round(statistics.fmean(all_toks), 6) if all_toks else None,
                        }
                    else:
                        ems = [1.0 if r["score"]["exact_match"] else 0.0 for r in recs]
                        ne_recs = [r["score"]["per_needle_recall"] for r in recs]
                        decs = [1.0 if r["score"]["decoy_confused"] else 0.0 for r in recs]
                        attrs = [r["indexer_attribution"] for r in recs if r.get("indexer_attribution")]
                        arm_sum[tname] = {
                            "num_samples": len(recs),
                            "exact_match_rate": round(statistics.fmean(ems), 4),
                            "per_needle_recall_mean": round(statistics.fmean(ne_recs), 4),
                            "decoy_confusion_rate": round(statistics.fmean(decs), 4),
                            "indexer_recall_k512_mean": (
                                round(statistics.fmean(a["evidence_recall_k512_mean"] for a in attrs), 4)
                                if attrs else None
                            ),
                            "indexer_recall_c2048_mean": (
                                round(statistics.fmean(a["evidence_recall_c2048_mean"] for a in attrs), 4)
                                if attrs else None
                            ),
                            "k512_truncation_drop_mean": (
                                round(statistics.fmean(a["k512_truncation_drop_mean"] for a in attrs), 4)
                                if attrs else None
                            ),
                        }
                task_summary[arm_name] = arm_sum

            # Paired delta-NLL decomposition: sparsity vs quantization
            def _collect_nlls(arm: str) -> list[float]:
                vals: list[float] = []
                for s in suite:
                    if s.task == "paired_nll" and s.sample_id in per_arm_results[arm]:
                        vals.extend(per_arm_results[arm][s.sample_id]["per_token_nll"])
                return vals

            nll_dense = _collect_nlls("dense_bf16_triton_splitk_graph")
            nll_bf16 = _collect_nlls("hhsa_bf16_g4_mode_e")
            nll_k8 = _collect_nlls("hhsa_k8v4_g4_mode_e")
            nll_k4 = _collect_nlls("hhsa_k4v4_g4_mode_e")
            paired_nll_decomp = {
                "sparse_vs_dense": compute_paired_delta_stats(nll_bf16, nll_dense),
                "k8v4_vs_hhsa_bf16": compute_paired_delta_stats(nll_k8, nll_bf16),
                "k4v4_vs_hhsa_bf16": compute_paired_delta_stats(nll_k4, nll_bf16),
                "k8v4_vs_dense": compute_paired_delta_stats(nll_k8, nll_dense),
                "k4v4_vs_dense": compute_paired_delta_stats(nll_k4, nll_dense),
            }

            # Logits attribution decomposition on retrieval samples (vs Dense and vs HHSA BF16)
            logits_decomp: dict[str, Any] = {}
            for s in suite:
                if s.task == "paired_nll":
                    continue
                d_l = logits_store["dense_bf16_triton_splitk_graph"].get(s.sample_id)
                b_l = logits_store["hhsa_bf16_g4_mode_e"].get(s.sample_id)
                k8_l = logits_store["hhsa_k8v4_g4_mode_e"].get(s.sample_id)
                k4_l = logits_store["hhsa_k4v4_g4_mode_e"].get(s.sample_id)
                entry_l: dict[str, Any] = {}
                if d_l is not None and b_l is not None:
                    entry_l["hhsa_bf16_vs_dense"] = _compare_logits_quality_vs_dense(d_l, b_l)
                if b_l is not None and k8_l is not None:
                    entry_l["k8v4_vs_hhsa_bf16"] = _compare_logits_quality_vs_dense(b_l, k8_l)
                if b_l is not None and k4_l is not None:
                    entry_l["k4v4_vs_hhsa_bf16"] = _compare_logits_quality_vs_dense(b_l, k4_l)
                logits_decomp[s.sample_id] = entry_l

            len_wall_s = round(time.perf_counter() - t_len0, 2)
            n_done = len(per_arm_results["dense_bf16_triton_splitk_graph"])
            wall_per_sample = round(len_wall_s / max(1, n_done), 2)
            cost_per_sample = round(wall_per_sample * A100_80GB_USD_PER_SEC, 5)

            len_entry = {
                "seq_len": seq_len,
                "num_samples_planned": len(suite),
                "num_samples_completed_dense": n_done,
                "length_wall_s": len_wall_s,
                "wall_s_per_sample_4arms": wall_per_sample,
                "estimated_usd_per_sample_4arms": cost_per_sample,
                "task_summary": task_summary,
                "paired_nll_decomposition": paired_nll_decomp,
                "step0_logits_decomposition": logits_decomp,
                "per_arm_samples": per_arm_results,
            }
            (args.out_dir / f"s2_long_quality_L{seq_len}.json").write_text(
                json.dumps(len_entry, indent=2), encoding="utf-8"
            )
            summary["lengths_completed"].append(seq_len)
            summary["cost_per_sample_by_length"][str(seq_len)] = {
                "samples_completed": n_done,
                "wall_s_total": len_wall_s,
                "wall_s_per_sample_4arms": wall_per_sample,
                "estimated_usd_per_sample_4arms": cost_per_sample,
            }
            summary["results_by_length"][str(seq_len)] = {
                "task_summary": task_summary,
                "paired_nll_decomposition": paired_nll_decomp,
                "cost_per_sample": summary["cost_per_sample_by_length"][str(seq_len)],
            }
            (args.out_dir / "s2_long_quality_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            _log(
                t0,
                f"Persisted L={seq_len}: wall={len_wall_s:.1f}s ({wall_per_sample:.1f}s/sample, ${cost_per_sample:.4f}/sample)",
            )
    finally:
        adapter.uninstall(model)

    summary["process_status"] = "ok"
    summary["quality_gate"] = {
        "passed": bool(all_graphs_ok and len(summary["lengths_completed"]) > 0),
        "checks": {
            "all_graphs_captured_no_fallback": all_graphs_ok,
            "at_least_one_length_completed": len(summary["lengths_completed"]) > 0,
        },
        "failed_checks": [
            k for k, v in {
                "all_graphs_captured_no_fallback": all_graphs_ok,
                "at_least_one_length_completed": len(summary["lengths_completed"]) > 0,
            }.items() if not v
        ],
    }
    (args.out_dir / "s2_long_quality_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _log(t0, f"Done: lengths={summary['lengths_completed']} gate={summary['quality_gate']['passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
