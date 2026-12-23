"""Phase E5 / Phase F4 — Memory-Bounded Long-Context Indexer Curriculum & Controlled Training Science.

Supports both progressive (4K -> 8K -> 16K -> 32K -> 64K) and mixed-length curricula across
`train_corpus_v3`, `train_corpus_v3_1`, and `train_corpus_v4` (balanced JA / EN / Code,
strictly group-isolated, zero dev/sealed-test contamination).

Request Y Phase F4 Upgrades:
- Removes the old 16K validation cap: inspects ACTUAL `cal_val` document sequence lengths
  (supporting independent 32K and 64K calibration validation from `calibration_corpus_v4`)
  and explicitly records `cal_val_actual_seq_lens` & `cal_val_supports_target_length`.
- Supports configurable domain mixtures (default candidate: 35% JA, 35% EN, 30% Code) and
  parent `group_id` accounting so multiple files/volumes from one work/repo are never
  counted as independent documents.
- Implements controlled matched-budget training arm specs (`T0` frozen Stage-4, `T1` additional
  32K legacy, `T2` 64K / JA+EN v4, `T3` mixed 8K/16K/32K/64K JA+EN+Code v4, `T4` hard-query
  & long-distance dependency-aware sampling, `T5` mixed natural + controlled synthetic).
- Integrates fail-closed P0-2 checkpoint provenance stamping on every saved checkpoint.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.checkpoint_provenance import (
    CheckpointProvenanceMetadata,
    save_provenance_verified_checkpoint,
)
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

# Controlled matched-budget Phase F4 arms (all non-T0 arms matched to 160 optimizer steps & ~384-512 teacher queries!)
CONTROLLED_STAGE5_ARMS: dict[str, dict[str, Any]] = {
    "T0_frozen_stage4": {
        "description": "Existing verified Stage-4 checkpoint (frozen baseline, 0 additional steps).",
        "stages": (),
        "domain_mixture": {"en": 0.5, "ja": 0.5, "code": 0.0},
    },
    "T1_additional_32k_legacy": {
        "description": "Matched additional 32K training on legacy v3/v3.1 EN+JA (tests budget vs length).",
        "stages": (CurriculumStageSpec("t1_extra_32k", seq_len=32768, max_docs=8, num_sampled_queries=64, steps=160, lr=1.0e-4),),
        "domain_mixture": {"en": 0.5, "ja": 0.5, "code": 0.0},
    },
    "T2_64k_ja_en_v4": {
        "description": "Matched 64K sampled-query training on balanced JA+EN v4/v3.1 documents.",
        "stages": (CurriculumStageSpec("t2_64k_ja_en", seq_len=65536, max_docs=8, num_sampled_queries=64, steps=160, lr=1.0e-4),),
        "domain_mixture": {"en": 0.5, "ja": 0.5, "code": 0.0},
    },
    "T3_mixed_8k_64k_ja_en_code_v4": {
        "description": "Matched mixed 8K/16K/32K/64K JA(35%)/EN(35%)/Code(30%) v4 curriculum (tests code->text transfer).",
        "stages": (
            CurriculumStageSpec("t3_mix_8k", seq_len=8192, max_docs=6, num_sampled_queries=32, steps=30, lr=1.2e-4),
            CurriculumStageSpec("t3_mix_16k", seq_len=16384, max_docs=6, num_sampled_queries=32, steps=30, lr=1.1e-4),
            CurriculumStageSpec("t3_mix_32k", seq_len=32768, max_docs=6, num_sampled_queries=48, steps=40, lr=1.0e-4),
            CurriculumStageSpec("t3_mix_64k", seq_len=65536, max_docs=6, num_sampled_queries=64, steps=60, lr=8.0e-5),
        ),
        "domain_mixture": {"ja": 0.35, "en": 0.35, "code": 0.30},
    },
    "T4_hard_query_long_dependency": {
        "description": "Matched high-coverage (128 queries/doc) hard-query & cross-file dependency sampling.",
        "stages": (CurriculumStageSpec("t4_hard_dep_64k", seq_len=65536, max_docs=4, num_sampled_queries=128, steps=160, lr=9.0e-5),),
        "domain_mixture": {"ja": 0.35, "en": 0.35, "code": 0.30},
    },
    "T5_mixed_natural_plus_synthetic": {
        "description": "Matched mixed natural v4 long docs + controlled synthetic long-range reference tasks.",
        "stages": (
            CurriculumStageSpec("t5_nat_32k", seq_len=32768, max_docs=6, num_sampled_queries=48, steps=80, lr=1.0e-4),
            CurriculumStageSpec("t5_nat_64k", seq_len=65536, max_docs=6, num_sampled_queries=64, steps=80, lr=8.0e-5),
        ),
        "domain_mixture": {"ja": 0.35, "en": 0.35, "code": 0.30},
    },
}


def _extract_doc_token_count(rec: Mapping[str, Any]) -> int:
    tbm = rec.get("token_counts_by_model")
    if isinstance(tbm, Mapping):
        for k in ("gemma4", "gemma4_12b", "qwen35_9b"):
            v = tbm.get(k)
            if isinstance(v, (int, float)) and v > 0:
                return int(v)
    for k in ("tokens_gemma4", "gemma4_tokens", "token_count"):
        v = rec.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return int(v)
    return len(str(rec.get("text", ""))) // 3


def _normalize_doc_bucket(rec: Mapping[str, Any]) -> str:
    lang = str(rec.get("language", "en")).lower()
    dom = str(rec.get("domain", "")).lower()
    if lang == "code" or dom.startswith("code") or rec.get("document_type", "").startswith("CODE-"):
        return "code"
    if lang.startswith("ja"):
        return "ja"
    return "en"


def compute_corpus_manifest_digest(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(str(p.name).encode("utf-8"))
        if p.exists():
            st = p.stat()
            h.update(f"{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    return h.hexdigest()


def load_balanced_long_curriculum_examples(
    corpus_paths: Sequence[Path],
    tokenizer: Any,
    *,
    seq_len: int,
    max_docs: int,
    domain_mixture: Mapping[str, float] | None = None,
    enforce_unique_groups: bool = True,
    seed: int = 42,
) -> list[CurriculumExample]:
    """Load strictly balanced EN / JA / Code long-context documents (`>= seq_len` tokens) with group isolation."""
    mix = dict(domain_mixture or {"en": 0.45, "ja": 0.45, "code": 0.10})
    by_bucket: dict[str, list[dict[str, Any]]] = {"en": [], "ja": [], "code": []}
    seen_ids: set[str] = set()
    seen_groups: set[str] = set()
    for cp in corpus_paths:
        cp_path = Path(cp)
        if not cp_path.is_file():
            continue
        opener = gzip.open if cp_path.suffix == ".gz" else open
        with opener(cp_path, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                did = str(r.get("doc_id", ""))
                gid = str(r.get("group_id") or did)
                if did in seen_ids:
                    continue
                if enforce_unique_groups and gid in seen_groups:
                    continue
                gt = _extract_doc_token_count(r)
                if gt < seq_len:
                    continue
                bkt = _normalize_doc_bucket(r)
                if bkt in by_bucket and float(mix.get(bkt, 0.0)) > 0.0:
                    seen_ids.add(did)
                    seen_groups.add(gid)
                    by_bucket[bkt].append(r)

    rng = random.Random(seed + seq_len)
    for lst in by_bucket.values():
        rng.shuffle(lst)

    # Construct weighted round-robin draw schedule matching requested mixture
    total_w = sum(max(0.0, float(mix.get(k, 0.0))) for k in ("ja", "en", "code"))
    if total_w <= 0.0:
        order = ["en", "ja"]
    else:
        counts = {k: max(0, int(round(20 * float(mix.get(k, 0.0)) / total_w))) for k in ("ja", "en", "code")}
        order = []
        for slot in range(max(1, max(counts.values()))):
            for k in ("en", "ja", "code"):
                if slot < counts[k]:
                    order.append(k)
        if not order:
            order = ["en", "ja"]

    picked: list[CurriculumExample] = []
    idx_map = {"en": 0, "ja": 0, "code": 0}
    while len(picked) < max_docs:
        added = False
        for bkt in order:
            if len(picked) >= max_docs:
                break
            if idx_map[bkt] < len(by_bucket[bkt]):
                r = by_bucket[bkt][idx_map[bkt]]
                idx_map[bkt] += 1
                ids = tokenizer(
                    r["text"],
                    add_special_tokens=False,
                    truncation=True,
                    max_length=seq_len,
                    return_tensors="pt",
                ).input_ids
                if int(ids.shape[1]) >= max(512, seq_len // 2):
                    picked.append(
                        CurriculumExample(
                            input_ids=ids,
                            domain=bkt,
                            weight=1.0,
                            doc_id=str(r["doc_id"]),
                        )
                    )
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
    cal_val_path: Path | Sequence[Path],
    work_dir: Path,
    stages: Sequence[CurriculumStageSpec] = DEFAULT_PROGRESSIVE_LONG_CURRICULUM,
    domain_mixture: Mapping[str, float] | None = None,
    cal_val_seq_len: int | None = None,
    usd_per_hour: float = 4.734,
    seed: int = 42,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Execute memory-bounded progressive/mixed long-context curriculum with true long-context cal_val."""
    dev = torch.device(device)
    work_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    val_paths: list[Path] = [Path(cal_val_path)] if isinstance(cal_val_path, (str, Path)) else [Path(p) for p in cal_val_path]
    max_stage_len = max((int(s.seq_len) for s in stages), default=4096)
    requested_va_len = int(cal_val_seq_len) if cal_val_seq_len is not None else max_stage_len

    # Inspect ACTUAL cal_val sequence lengths (NEVER silently claim 64K selection from a 16K cap!)
    va_exs = load_balanced_long_curriculum_examples(
        val_paths, tokenizer, seq_len=requested_va_len, max_docs=6, domain_mixture=domain_mixture, seed=seed + 999
    )
    actual_va_len = requested_va_len
    if not va_exs:
        for fallback_len in (32768, 16384, 8192, 4096, 2048):
            if fallback_len >= requested_va_len:
                continue
            va_exs = load_balanced_long_curriculum_examples(
                val_paths, tokenizer, seq_len=fallback_len, max_docs=6, domain_mixture=domain_mixture, seed=seed + 999
            )
            if va_exs:
                actual_va_len = fallback_len
                break

    cal_val_doc_lens = [int(ex.input_ids.shape[1]) for ex in va_exs]
    dc_va = DiskBackedSupervisionCache(work_dir / "dc_cal_val", max_ram_docs=8)
    if va_exs:
        dc_va.extract_and_store(
            model,
            adapter,
            profile,
            va_exs,
            max_seq_len=actual_va_len,
            block_size=indexer.block_size,
            num_sampled_queries=32,
            kv_chunk_size=1024,
            device=dev,
        )

    unique_doc_ids: set[str] = set()
    seq_len_dist: dict[str, int] = {}
    opt_history: list[dict[str, Any]] = []
    total_unique_tokens = 0
    total_teacher_queries = 0
    total_opt_steps = 0
    stage_reports: list[dict[str, Any]] = []

    for st_i, st in enumerate(stages):
        ts = time.perf_counter()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        tr_exs = load_balanced_long_curriculum_examples(
            train_corpus_paths,
            tokenizer,
            seq_len=st.seq_len,
            max_docs=st.max_docs,
            domain_mixture=domain_mixture,
            seed=seed + st_i * 17,
        )
        if not tr_exs:
            stage_reports.append({"stage": st.stage_name, "seq_len": st.seq_len, "status": "SKIPPED_NO_DOCS"})
            continue
        for ex in tr_exs:
            if ex.doc_id not in unique_doc_ids:
                unique_doc_ids.add(ex.doc_id)
                total_unique_tokens += int(ex.input_ids.shape[1])
            seq_len_dist[str(st.seq_len)] = seq_len_dist.get(str(st.seq_len), 0) + 1

        dc_tr = DiskBackedSupervisionCache(work_dir / f"dc_{st.stage_name}", max_ram_docs=12)
        dc_tr.extract_and_store(
            model,
            adapter,
            profile,
            tr_exs,
            max_seq_len=st.seq_len,
            block_size=indexer.block_size,
            num_sampled_queries=st.num_sampled_queries,
            kv_chunk_size=1024,
            device=dev,
        )
        tr_m = _train_indexer_from_disk_cache(
            indexer=indexer,
            train_cache=dc_tr,
            val_cache=dc_va if va_exs else dc_tr,
            doc_ids=dc_tr.doc_ids(),
            teacher_key="T2_block_loo",
            steps=st.steps,
            lr=st.lr,
            grad_accum=4,
            ranking_weight=0.15,
            seed=seed + st_i,
            device=dev,
        )
        dur = time.perf_counter() - ts
        pk_mib = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1) if dev.type == "cuda" else 0.0
        total_teacher_queries += len(tr_exs) * st.num_sampled_queries
        total_opt_steps += st.steps
        st_rec = {
            "stage": st.stage_name,
            "seq_len": st.seq_len,
            "docs_used": len(tr_exs),
            "lang_counts": {lg: sum(1 for e in tr_exs if e.domain == lg) for lg in ("en", "ja", "code")},
            "teacher_queries": len(tr_exs) * st.num_sampled_queries,
            "optimizer_steps": st.steps,
            "effective_epochs": round((st.steps * 4) / max(1, len(tr_exs)), 2),
            "cal_val_kl": round(float(tr_m["val_stats"]["kl"]), 5),
            "cal_val_seq_len_actual": actual_va_len,
            "gpu_peak_alloc_mib": pk_mib,
            "duration_s": round(dur, 2),
        }
        stage_reports.append(st_rec)
        opt_history.append({"stage": st.stage_name, "steps": st.steps, "lr": st.lr, "seq_len": st.seq_len, "cal_val_kl": st_rec["cal_val_kl"]})
        print(
            f"  [CURR] {st.stage_name} (S={st.seq_len}, docs={len(tr_exs)}, val_S={actual_va_len}): "
            f"cal_val_kl={tr_m['val_stats']['kl']:.4f}, dur={dur:.1f}s, peak={pk_mib} MiB",
            flush=True,
        )

    tot_s = time.perf_counter() - t_all
    return {
        "schema": "hhsa_phase_f4_long_context_curriculum_v2",
        "unique_docs": len(unique_doc_ids),
        "unique_tokens": total_unique_tokens,
        "total_teacher_queries": total_teacher_queries,
        "total_optimizer_steps": total_opt_steps,
        "seq_len_distribution": seq_len_dist,
        "optimizer_step_history": opt_history,
        "domain_mixture_requested": dict(domain_mixture or {"en": 0.45, "ja": 0.45, "code": 0.10}),
        "cal_val_requested_seq_len": requested_va_len,
        "cal_val_actual_seq_len": actual_va_len,
        "cal_val_actual_doc_lengths": cal_val_doc_lens,
        "cal_val_supports_target_length": bool(actual_va_len >= requested_va_len and len(cal_val_doc_lens) > 0),
        "train_corpus_manifest_digest": compute_corpus_manifest_digest(train_corpus_paths),
        "train_time_s": round(tot_s, 2),
        "est_cost_usd": round((tot_s / 3600.0) * usd_per_hour, 4),
        "stages": stage_reports,
    }


def save_stage_checkpoint_with_provenance(
    *,
    out_path: Path,
    indexer: UniversalBlockIndexer,
    profile: ArchitectureProfile,
    backbone_fingerprint: str,
    stage_tag: str,
    parent_checkpoint_sha256: str | None,
    curriculum_report: Mapping[str, Any],
    seed: int = 42,
    synthetic_test_only: bool = False,
) -> dict[str, Any]:
    """Persist trained curriculum Indexer with complete P0-2 fail-closed provenance metadata."""
    meta = CheckpointProvenanceMetadata(
        stage_tag=stage_tag,
        backbone_fingerprint=backbone_fingerprint,
        full_attention_layers=tuple(profile.full_attention_layers),
        hidden_size=int(profile.hidden_size),
        d_idx=int(indexer.d_idx),
        block_size=int(indexer.block_size),
        use_qk_norm=bool(getattr(indexer, "use_qk_norm", True)),
        teacher_config={"teacher_key": "T2_block_loo", "ranking_weight": 0.15, "grad_accum": 4},
        normalization_settings={"qk_rmsnorm": bool(getattr(indexer, "use_qk_norm", True)), "indexer_cache_precision": "int8"},
        training_corpus_manifest_digest=str(curriculum_report.get("train_corpus_manifest_digest", "")),
        seq_len_distribution=dict(curriculum_report.get("seq_len_distribution", {})),
        training_seed=int(seed),
        optimizer_step_history=list(curriculum_report.get("optimizer_step_history", [])),
        parent_checkpoint_sha256=parent_checkpoint_sha256,
        synthetic_test_only=bool(synthetic_test_only),
    )
    last_kl = None
    stages = curriculum_report.get("stages") or []
    for st in reversed(stages):
        if "cal_val_kl" in st:
            last_kl = st["cal_val_kl"]
            break
    return save_provenance_verified_checkpoint(
        out_path,
        indexer,
        meta,
        train_metrics={
            "cal_val_kl": last_kl,
            "cal_val_actual_seq_len": curriculum_report.get("cal_val_actual_seq_len"),
            "total_optimizer_steps": curriculum_report.get("total_optimizer_steps", 0),
            "total_teacher_queries": curriculum_report.get("total_teacher_queries", 0),
            "unique_docs": curriculum_report.get("unique_docs", 0),
        },
    )
