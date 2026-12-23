"""Deterministic group formation and exclusion index. Only non-sealed inputs."""

import ast
import gzip
import hashlib
import json
import re
import unicodedata
from collections import defaultdict

import numpy as np

CORPORA = [
    "train_corpus_v2",
    "train_corpus_v3",
    "train_corpus_v3_1",
    "dev_long_v2",
    "dev_long_v3",
    "recall_grid",
    "eval_corpus_v1",
    "pg19_long_v1",
]
VERDICT = "unverified_sealed_test_unopened"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalize(text):
    return " ".join(text.lower().split())


def canonical(title, author):
    title = unicodedata.normalize("NFKC", title).casefold()
    title = re.split(
        r"\b(?:vol(?:ume)?|book|part)\.?\s+[\divx]+\b|第[一二三四五六七八九十\d]+[巻編章部]",
        title,
    )[0]
    return (
        re.sub(r"[\W_]+", "", author.casefold())
        + "::"
        + re.sub(r"[\W_\d一二三四五六七八九十上下中前後巻編章]+", "", title)
    )


def family_key(row):
    if row.get("translation_family"):
        return "translation:" + row["translation_family"]
    if row.get("fork_parent"):
        return "repo:" + row["fork_parent"].casefold()
    if row.get("family"):
        return row["family"]
    return "work:" + canonical(row["title"], row["author_or_repository"])


def signature(text):
    """One-permutation binned MinHash on all sliding eight-byte windows."""
    buf = text.encode() + b"\0" * 7
    x = np.ndarray((len(buf) - 7,), dtype="<u8", buffer=buf, strides=(1,))
    h = x * np.uint64(0x9E3779B185EBCA87)
    h ^= h >> 31
    h *= np.uint64(0xC2B2AE3D27D4EB4F)
    result = np.full(64, 2**64 - 1, dtype=np.uint64)
    np.minimum.at(result, (h >> 58).astype(np.intp), h)
    return result


def structural_digest(body, python=False):
    if python:
        try:
            return sha(" ".join(type(n).__name__ for n in ast.walk(ast.parse(body))))
        except (SyntaxError, RecursionError, ValueError):
            pass
    return sha(re.sub(r"\s+", "", re.sub(r"\b\w+\b", "x", body)))


def permitted(root):
    for name in CORPORA:
        for path in sorted((root / name).glob("*")):
            if "test" in path.name.casefold() or path.is_symlink():
                continue
            if path.name.endswith((".jsonl.gz", ".jsonl")) or path.name in (
                "manifest.json",
                "manifest.yaml",
            ):
                yield path


def rows(path):
    if "test" in path.name.casefold():
        raise ValueError("sealed input")
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "rt", encoding="utf8"
    ) as f:
        for line in f:
            yield json.loads(line)


class Index:
    def __init__(self):
        self.hashes = set()
        self.parents = set()
        self.urls = set()
        self.works = set()
        self.paragraphs = set()
        self.bands = defaultdict(list)
        self.shapes = set()
        self.scanned = {}
        self.file_ids = set()

    def scan(self, root):
        for path in permitted(root):
            name = str(path.relative_to(root))
            self.scanned[name] = 0
            if path.name.startswith("manifest."):
                self.hashes.update(re.findall("[0-9a-f]{64}", path.read_text()))
                continue
            for row in rows(path):
                text = row.get("text") or row.get("doc")
                if not isinstance(text, str) or not text:
                    continue
                self.scanned[name] += 1
                self.urls.add(row.get("source_url"))
                self.works.add(
                    canonical(row.get("title") or "", row.get("author") or "")
                )
                group = row.get("group_id", "")
                self.parents.add(group)
                if group.startswith("code_repo_"):
                    self.parents.add("repo:" + group[10:].casefold())
                self.check(row | {"text": text}, reference=True)
        return self

    def check(self, row, reference=False):
        text = row["text"]
        norm = normalize(text)
        raw = sha(text)
        digest = sha(norm)
        files = row.get("file_boundaries_where_applicable", [])
        parts = [sha(normalize(p))[:24] for p in text.splitlines() if len(p) > 110]
        unique = set(parts)
        if not reference:
            if row["source_url"] in self.urls:
                return "prior_url"
            if family_key(row) in self.parents or row["group_id"] in self.parents:
                return "prior_family"
            if canonical(row["title"], row["author_or_repository"]) in self.works:
                return "prior_work"
            if raw in self.hashes or digest in self.hashes:
                return "exact"
            if len(parts) > 5 and len(unique - self.paragraphs) < 0.74 * len(parts):
                return "paragraph_overlap"
            if any(
                f["sha256"] in self.hashes or f["file_id"] in self.file_ids
                for f in files
            ):
                return "shared_file"
        sig = signature(norm)
        keys = [(i, sig[i : i + 4].tobytes()) for i in range(0, 64, 4)]
        if not reference and any(
            np.count_nonzero(other == sig) >= 48
            for key in keys
            for other in self.bands[key]
        ):
            return "near_duplicate"
        shapes = {
            structural_digest(text[f["start"] : f["end"]], f["language"] == "Python")
            for f in files
            if f["end"] - f["start"] > 5000
        }
        if not reference and shapes and len(shapes & self.shapes) >= 0.75 * len(shapes):
            return "code_structure"
        self.shapes.update(shapes)
        self.hashes.update((raw, digest))
        self.hashes.update(f["sha256"] for f in files)
        self.file_ids.update(f["file_id"] for f in files)
        self.paragraphs.update(unique)
        for key in keys:
            self.bands[key].append(sig)
        row.update(raw_sha256=raw, normalized_sha256=digest, doc_id="v4_" + raw[:24])
        return None
