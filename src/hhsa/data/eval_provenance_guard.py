"""Request AF P0-2.1 — Fail-Closed Single-Natural-Document Evaluation Provenance Guard.

Strictly prevents Request AE's `dv_en_32k_1` train_fit contamination defect:
  - REFUSES any record from `train_fit`, `cal_train`, `cal_val`, or sealed `test.jsonl`.
  - REFUSES train/dev concatenation for natural quality evaluation.
  - Verifies every selected document is a SINGLE natural `dev` document of length >= `min_tokens`.
  - Verifies zero `group_id` / family overlap with `train_fit` and among selected documents.
  - Stores complete provenance: `doc_id, group_id, split, source_path, exact_token_count,
    context_span, target_span, text_sha256`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

FORBIDDEN_EVAL_PATH_MARKERS: tuple[str, ...] = (
    "train_fit",
    "train_corpus",
    "cal_train",
    "cal_val",
    "calibration_corpus",
    "test.jsonl",
)


def collect_forbidden_train_families(train_paths: Sequence[Path]) -> set[str]:
    fams: set[str] = set()
    for p in train_paths:
        if not p.is_file():
            continue
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                for k in ("group_id", "family", "doc_id"):
                    v = r.get(k)
                    if v:
                        fams.add(str(v))
    return fams


def select_clean_single_natural_eval_docs(
    *,
    dev_paths: Sequence[Path],
    forbidden_families: set[str],
    tokenize_fn: Callable[[str], list[int]],
    per_language_counts: dict[str, int],
    context_len: int,
    target_len: int,
) -> list[dict[str, Any]]:
    """Fail-closed selector returning strictly single-document natural dev records with full provenance."""
    need_total = int(context_len) + int(target_len)
    for p in dev_paths:
        sp = str(p).lower()
        for bad in FORBIDDEN_EVAL_PATH_MARKERS:
            if bad in sp:
                raise PermissionError(f"P0-2.1 FAIL-CLOSED: forbidden evaluation source path {p} (matched {bad!r})")

    picked: dict[str, list[dict[str, Any]]] = {lg.lower(): [] for lg in per_language_counts}
    used_families: set[str] = set()

    for p in dev_paths:
        if not p.is_file():
            continue
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                split_tag = str(r.get("split", "dev")).lower()
                if split_tag in ("train", "train_fit", "cal_train", "cal_val", "test"):
                    raise ValueError(f"P0-2.1 FAIL-CLOSED: non-dev split={split_tag!r} inside {p}")
                lg = str(r.get("language", "")).lower()
                if lg not in picked or len(picked[lg]) >= int(per_language_counts[lg]):
                    continue
                gid = str(r.get("group_id", r.get("family", r.get("doc_id", ""))))
                did = str(r.get("doc_id", gid))
                if not gid or gid in forbidden_families or did in forbidden_families or gid in used_families:
                    continue
                txt = str(r.get("text", ""))
                if len(txt) < need_total * 2:  # Fast lower-bound char prefilter
                    continue
                ids = tokenize_fn(txt)
                if len(ids) < need_total:
                    continue
                used_families.add(gid)
                picked[lg].append({
                    "doc_id": did,
                    "group_id": gid,
                    "language": lg,
                    "domain": str(r.get("domain", "natural")),
                    "split": "dev",
                    "source_path": str(p),
                    "is_single_natural_doc": True,
                    "full_doc_tokens": len(ids),
                    "context_span": [0, int(context_len)],
                    "target_span": [int(context_len), need_total],
                    "text_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16],
                    "input_ids": ids[:need_total],
                })

    # Fail closed if any language failed to meet exact requested single-doc count!
    for lg, req_n in per_language_counts.items():
        got_n = len(picked[lg.lower()])
        if got_n < int(req_n):
            raise RuntimeError(
                f"P0-2.1 FAIL-CLOSED: found only {got_n}/{req_n} clean single natural dev docs for language={lg!r} "
                f"with >= {need_total} tokens (refusing train_fit fallback or concatenation!)."
            )

    out: list[dict[str, Any]] = []
    for lg in sorted(picked.keys()):
        out.extend(picked[lg])
    return out
