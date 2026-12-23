"""Request X Phase E5 — Memory-Bounded Long-Context Indexer Curriculum Trainer (4K -> 8K -> 16K -> 32K).

Trains `UniversalBlockIndexer` (`N2a QK-RMSNorm + T2 Block-LOO r=4`) across long balanced multilingual
documents from `train_corpus_v3` & `train_corpus_v3_1` (strictly selecting on `cal_val`, zero `dev_long_v3`
or sealed `test.jsonl` contamination!) using chunked streaming teacher extraction (ZERO O(S^2) VRAM!).

Records full training efficiency accounting:
  - `unique_docs`, `unique_tokens`, `processed_examples`, `teacher_queries`,
    `optimizer_steps`, `effective_epochs`, `gpu_peak_mib`, `train_time_s`, `est_cost_usd`.
"""

from __future__ import annotations

import gzip
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.indexer_curriculum import (
    CurriculumExample,
    DiskBackedSupervisionCache,
    UniversalBlockIndexer,
)
from hhsa.research.run_phase_b1_campaign import _train_indexer_from_disk_cache


@dataclass(frozen=True)
class CurriculumStageSpec:
    stage_name: str
    seq_len: int
    max_docs: int
    num_sampled_queries: int
    steps: int
    lr: float


DEFAULT_PROGRESSIVE_LONG_CURRICULUM: tuple[CurriculumStageSpec, ...] = (
    CurriculumStageSpec("stage1_4k", seq_len=4096, max_docs=24, num_sampled_queries=32, steps=120, lr=6e-4),
    CurriculumStageSpec("stage2_8k", seq_len=8192, max_docs=20, num_sampled_queries=32, steps=140, lr=4e-4),
    CurriculumStageSpec("stage3_16k", seq_len=16384, max_docs=16, num_sampled_queries=32, steps=160, lr=2.5e-4),
    CurriculumStageSpec("stage4_32k", seq_len=32768, max_docs=12, num_sampled_queries=32, steps=140, lr=1.5e-4),
)


def load_balanced_long_curriculum_examples(
    corpus_paths: Sequence[Path],
    tokenizer: Any,
    *,
    seq_len: int,
    max_docs: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load strictly balanced EN / JA / Code long-context documents (`>= seq_len` tokens) with round-robin interleave."""
    by_lang: dict[str, list[dict[str, Any]]] = {"en": [], "ja": [], "code": []}
    seen_ids: set[str] = set()
    for cp in corpus_paths:
        if not cp.is_file():
            continue
        with gzip.open(cp, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                did = str(r.get("doc_id", ""))
                if did in seen_ids:
                    continue
                gt = int(r.get("gemma4_tokens") or r.get("token_count") or len(r.get("text", "")) // 3)
                if gt < seq_len:
                    continue
                lang = str(r.get("language", "en"))
                if lang in by_lang:
                    seen_ids.add(did)
                    by_lang[lang].append(r)

    rng = random.Random(seed + seq_len)
    for lst in by_lang.values():
        rng.shuffle(lst)

    # Balanced round-robin interleave (45% EN, 45% JA, up to 10% Code when available)
    picked: list[dict[str, Any]] = []
    idx_map = {"en": 0, "ja": 0, "code": 0}
    order = ["en", "ja", "en", "ja", "en", "ja", "en", "ja", "code"]
    while len(picked) < max_docs:
        added = False
        for lg in order:
            if len(picked) >= max_docs:
                break
            if idx_map[lg] < len(by_lang[lg]):
                r = by_lang[lg][idx_map[lg]]
                idx_map[lg] += 1
                ids = tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=seq_len, return_tensors="pt").input_ids
                if int(ids.shape[1]) >= max(512, seq_len // 2):
                    picked.append(CurriculumExample(
                        input_ids=ids,
                        domain=lg,
                        weight=1.0,
                        doc_id=str(r["doc_id"]),
                    ))
                    added = True
        if not added:
            break
    return picked


def run_progressive_long_context_curriculum(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: ArchitectureProfile,
    tokenizer: Any,
    indexer: UniversalBlockIndexer,
    train_corpus_paths: Sequence[Path],
    cal_val_path: Path,
    work_dir: Path,
    stages: Sequence[CurriculumStageSpec] = DEFAULT_PROGRESSIVE_LONG_CURRICULUM,
    usd_per_hour: float = 4.734,
    seed: int = 42,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Execute memory-bounded progressive long-context curriculum training & return exact efficiency accounting."""
    dev = torch.device(device)
    work_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Build fixed long-context validation cache (strictly from cal_val — NEVER dev_long_v3!)
    va_len = min(16384, max(s.seq_len for s in stages))
    va_exs = load_balanced_long_curriculum_examples([cal_val_path], tokenizer, seq_len=va_len, max_docs=6, seed=seed + 999)
    if not va_exs:
        va_exs = load_balanced_long_curriculum_examples([cal_val_path], tokenizer, seq_len=2048, max_docs=6, seed=seed + 999)
    dc_va = DiskBackedSupervisionCache(work_dir / "dc_cal_val", max_ram_docs=8)
    dc_va.extract_and_store(
        model, adapter, profile, va_exs, max_seq_len=va_len, block_size=indexer.block_size,
        num_sampled_queries=32, kv_chunk_size=1024, device=dev,
    )

    unique_doc_ids: set[str] = set()
    total_unique_tokens = 0
    total_teacher_queries = 0
    total_opt_steps = 0
    stage_reports: list[dict[str, Any]] = []

    for st_i, st in enumerate(stages):
        ts = time.perf_counter()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        tr_exs = load_balanced_long_curriculum_examples(train_corpus_paths, tokenizer, seq_len=st.seq_len, max_docs=st.max_docs, seed=seed + st_i * 17)
        if not tr_exs:
            stage_reports.append({"stage": st.stage_name, "status": "SKIPPED_NO_DOCS"})
            continue
        for ex in tr_exs:
            if ex.doc_id not in unique_doc_ids:
                unique_doc_ids.add(ex.doc_id)
                total_unique_tokens += int(ex.input_ids.shape[1])
        dc_tr = DiskBackedSupervisionCache(work_dir / f"dc_{st.stage_name}", max_ram_docs=12)
        dc_tr.extract_and_store(
            model, adapter, profile, tr_exs, max_seq_len=st.seq_len, block_size=indexer.block_size,
            num_sampled_queries=st.num_sampled_queries, kv_chunk_size=1024, device=dev,
        )
        tr_m = _train_indexer_from_disk_cache(
            indexer=indexer, train_cache=dc_tr, val_cache=dc_va, doc_ids=dc_tr.doc_ids(),
            teacher_key="T2_block_loo", steps=st.steps, lr=st.lr, grad_accum=4,
            ranking_weight=0.15, seed=seed + st_i, device=dev,
        )
        dur = time.perf_counter() - ts
        pk_mib = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1) if dev.type == "cuda" else 0.0
        total_teacher_queries += len(tr_exs) * st.num_sampled_queries
        total_opt_steps += st.steps
        stage_reports.append({
            "stage": st.stage_name,
            "seq_len": st.seq_len,
            "docs_used": len(tr_exs),
            "lang_counts": {lg: sum(1 for e in tr_exs if e.domain == lg) for lg in ("en", "ja", "code")},
            "teacher_queries": len(tr_exs) * st.num_sampled_queries,
            "optimizer_steps": st.steps,
            "effective_epochs": round((st.steps * 4) / max(1, len(tr_exs)), 2),
            "cal_val_kl": round(float(tr_m["val_stats"]["kl"]), 5),
            "gpu_peak_alloc_mib": pk_mib,
            "duration_s": round(dur, 2),
        })
        print(f"  [E5 CURR] {st.stage_name} (S={st.seq_len}, docs={len(tr_exs)}): cal_val_kl={tr_m['val_stats']['kl']:.4f}, dur={dur:.1f}s, peak={pk_mib} MiB", flush=True)

    tot_s = time.perf_counter() - t_all
    return {
        "schema": "hhsa_phase_e5_long_context_curriculum_v1",
        "unique_docs": len(unique_doc_ids),
        "unique_tokens": total_unique_tokens,
        "total_teacher_queries": total_teacher_queries,
        "total_optimizer_steps": total_opt_steps,
        "train_time_s": round(tot_s, 2),
        "est_cost_usd": round((tot_s / 3600.0) * usd_per_hour, 4),
        "stages": stage_reports,
    }
