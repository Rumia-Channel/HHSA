"""Dataset file IO: gzip-aware JSONL with a meta first line, plus the generation CLI.

File format (hhsa-recall-grid/1):
  line 1: {"meta": {...provenance, seed, lengths, filler hashes...}}
  lines 2+: one document object per line {L, hid, doc, doc_tokens, rec_tokens, items:[...]}

The CLI composes everything: filler loading from the frozen corpora restricted to a split,
grid generation per language, solver verification (mandatory before writing), and writing.
"""

from __future__ import annotations

import gzip
import json


def open_text(path, mode="rt"):
    return gzip.open(path, mode, encoding="utf-8") if str(path).endswith(".gz") else open(path, mode, encoding="utf-8")


def write_dataset(path, meta: dict, documents: list[dict]) -> None:
    with open_text(path, "wt") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def read_dataset(path) -> tuple[dict, list[dict]]:
    """Returns (meta, documents). Validates the format marker."""
    with open_text(path) as f:
        first = json.loads(f.readline())
        meta = first.get("meta", {})
        if not str(meta.get("format", "")).startswith("hhsa-recall-grid/"):
            raise ValueError(f"{path}: not an hhsa recall-grid dataset (format={meta.get('format')!r})")
        documents = [json.loads(line) for line in f if line.strip()]
    return meta, documents


def iter_items(documents: list[dict]):
    """Yields (document, item) pairs in file order."""
    for doc in documents:
        for item in doc["items"]:
            yield doc, item
