"""Deterministic Train/E/V/F1/F2 filler-document splits.

HHSA-specific component. The reference split PG-19 books manually by title hash; HHSA instead
derives the assignment purely from a document id and a salt, so it is stable, reproducible, and
corpus-agnostic. Properties:

- disjointness is structural: every document id maps to exactly one split;
- train filler never overlaps evaluation filler (E/V/F1/F2), so a retrieval-specialized indexer
  cannot have learned the evaluation background text;
- F1/F2 are sealed final-test partitions: nothing in the training or tuning path may read them
  beyond aggregate reporting after a frozen decision;
- generator seeds are namespaced per split so train and eval items never share key streams.
"""

from __future__ import annotations

import hashlib

SPLITS = ("train", "E", "V", "F1", "F2")

# Cumulative proportions over the unit interval, in SPLITS order.
# F1/F2 stay sealed; E is the exploration split, V the validation split.
DEFAULT_PROPORTIONS = {"train": 0.40, "E": 0.15, "V": 0.15, "F1": 0.15, "F2": 0.15}

# Per-split seed namespaces (large, distinct). Generator seeds are split_seed(split, base)
# so identical base seeds never collide across splits.
_SEED_OFFSETS = {"train": 0, "E": 1 << 40, "V": 2 << 40, "F1": 3 << 40, "F2": 4 << 40}


def assign_split(doc_id: str, salt: str = "hhsa-recall-grid-v1", proportions: dict[str, float] | None = None) -> str:
    """Map a document id deterministically to one of Train/E/V/F1/F2."""
    props = proportions or DEFAULT_PROPORTIONS
    if set(props) != set(SPLITS):
        raise ValueError(f"proportions must cover exactly {SPLITS}")
    total = sum(props.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"proportions must sum to 1.0, got {total}")
    digest = hashlib.sha256(f"{salt}:{doc_id}".encode("utf-8")).digest()
    unit = int.from_bytes(digest[:8], "big") / float(1 << 64)
    acc = 0.0
    for split in SPLITS:
        acc += props[split]
        if unit < acc:
            return split
    return SPLITS[-1]  # floating-point edge at exactly 1.0


def split_seed(split: str, base_seed: int) -> int:
    """Per-split generator seed namespace; eval seeds can never collide with train seeds."""
    if split not in _SEED_OFFSETS:
        raise ValueError(f"unknown split {split!r}")
    return base_seed + _SEED_OFFSETS[split]


def partition_documents(doc_ids: list[str], salt: str = "hhsa-recall-grid-v1", proportions: dict[str, float] | None = None) -> dict[str, list[str]]:
    """Group document ids by split; every id appears exactly once, order preserved."""
    out: dict[str, list[str]] = {split: [] for split in SPLITS}
    for doc_id in doc_ids:
        out[assign_split(doc_id, salt, proportions)].append(doc_id)
    return out
