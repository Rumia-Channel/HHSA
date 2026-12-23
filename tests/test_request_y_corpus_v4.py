"""Local CPU-only V4 acceptance checks. Never consume a sealed evaluation file."""

import hashlib
import json
import re
from collections import Counter, defaultdict

import pytest

from hhsa.data.build_corpus_v4 import CAL, CODE, DEV, GEN, OUT, PATHS, PINS, ROOT
from hhsa.data.document_family_dedup import (
    VERDICT,
    canonical,
    family_key,
    normalize,
    permitted,
    rows,
    sha,
)
from hhsa.data.long_dependency_sampler import sampled_queries
from hhsa.eval import code_long_context as code
from hhsa.eval import long_document_generation as gen

REQUIRED = {
    "doc_id",
    "group_id",
    "source_family",
    "source_url",
    "source_revision",
    "retrieval_timestamp",
    "language",
    "domain",
    "document_type",
    "license",
    "license_evidence",
    "author_or_repository",
    "edition_or_commit",
    "raw_sha256",
    "normalized_sha256",
    "token_counts_by_model",
    "quality_flags",
    "duplication_flags",
    "split",
    "parent_document_ids",
    "section_boundaries",
    "file_boundaries_where_applicable",
    "text",
}


@pytest.fixture(scope="module")
def docs():
    return [
        r for split, path in PATHS.items() for r in rows(path) if check_split(r, split)
    ]


def check_split(row, split):
    assert row["split"] == split
    return True


def test_integrity_and_limits(docs):
    unique = set()
    files = set()
    counts = defaultdict(Counter)
    kinds = set()
    for r in docs:
        assert REQUIRED <= r.keys()
        assert all(
            r[k]
            for k in (
                "license",
                "license_evidence",
                "source_url",
                "source_revision",
                "author_or_repository",
            )
        )
        assert r["raw_sha256"] == sha(r["text"]) and r["normalized_sha256"] == sha(
            normalize(r["text"])
        )
        assert r["normalized_sha256"] not in unique
        unique.add(r["normalized_sha256"])
        counts[r["language"]].update(r["token_counts_by_model"])
        if r["language"] == "code":
            assert re.fullmatch("[a-f0-9]{40}", r["source_revision"])
            assert (
                r["source_revision"] in r["license_evidence"]
                and len(r["license_sha256"]) == 64
            )
            kinds.add(r["document_type"])
            for file in r["file_boundaries_where_applicable"]:
                digest = sha(r["text"][file["start"] : file["end"]])
                assert digest == file["sha256"] and digest not in files
                files.add(digest)
    assert kinds == {"CODE-" + letter for letter in "ABCDEFGH"}
    for lang, minimum in [("ja", 12000000), ("en", 12000000), ("code", 10000000)]:
        for model in PINS:
            assert counts[lang][model] >= minimum
        for split in ("cal_val", "dev_long"):
            assert any(
                min(r["token_counts_by_model"].values()) >= 65536
                for r in docs
                if r["language"] == lang and r["split"] == split
            )


def test_isolation(docs):
    groups = defaultdict(set)
    pairs = defaultdict(set)
    for r in docs:
        groups[r["group_id"]].add(r["split"])
        assert r["group_id"] == "v4_family_" + sha(family_key(r))[:24]
        if "pair_id" in r:
            assert all(r["alignment"].values())
            pairs[r["pair_id"]].add((r["language"], r["group_id"]))
    assert set.union(*groups.values()) == set(PATHS) and all(
        len(v) == 1 for v in groups.values()
    )
    assert pairs and all(
        {x[0] for x in v} == {"ja", "en"} and len({x[1] for x in v}) == 1
        for v in pairs.values()
    )


def test_prior_corpora(docs):
    digests = {r["normalized_sha256"] for r in docs}
    urls = {r["source_url"] for r in docs}
    works = {canonical(r["title"], r["author_or_repository"]) for r in docs}
    seen = Counter()
    for path in permitted(ROOT):
        if path.name.startswith("manifest"):
            continue
        for r in rows(path):
            text = r.get("text") or r.get("doc")
            if not text:
                continue
            seen[path.parent.name] += 1
            assert (
                sha(normalize(text)) not in digests and r.get("source_url") not in urls
            )
            assert canonical(r.get("title") or "", r.get("author") or "") not in works
    assert all(
        seen[n]
        for n in [
            "train_corpus_v3",
            "train_corpus_v3_1",
            "dev_long_v2",
            "dev_long_v3",
            "recall_grid",
        ]
    )


@pytest.mark.parametrize("folder", [OUT, CAL, DEV, CODE, GEN])
def test_manifests(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    assert (
        meta["sealed_test_accessed"] is False
        and meta["sealed_test_overlap_verdict"] == VERDICT
    )
    for name, file in meta["files"].items():
        path = (ROOT if folder in (OUT, CAL, DEV) else folder) / name
        assert (
            "test" not in path.name
            and hashlib.sha256(path.read_bytes()).hexdigest() == file["sha256"]
        )


@pytest.mark.parametrize(("module", "folder"), [(code, CODE), (gen, GEN)])
def test_probes(docs, module, folder):
    parents = {r["doc_id"]: r for r in docs if r["split"] == "dev_long"}
    tasks = list(rows(folder / "tasks.jsonl.gz"))
    assert len({t["task_id"] for t in tasks}) == len(tasks)
    assert (
        set(module.FAMILIES) == {t["family"] for t in tasks}
        and len(module.FAMILIES) == 10
    )
    for t in tasks:
        assert parents[t["parent_document_ids"][0]]["group_id"] == t["group_id"]
        metrics = module.score(t["answer"], t, "WRONG")
        assert (
            metrics["exact_match"] == metrics["dense_relative_delta"] == 1
            and not metrics["unsupported_additions"]
        )
        assert module.score("WRONG", t)["exact_match"] == 0
    if folder == CODE:
        assert {t["distance_tokens"] for t in tasks if "distance_tokens" in t} == set(
            code.DISTANCES
        )
    else:
        assert all(
            t["answer"] in parents[t["parent_document_ids"][0]]["text"]
            for t in rows(folder / "terminology.jsonl.gz")
        )


def test_query_sampler():
    row = {"text": "Quartz" + ("." * 1500) + "Quartz"}
    offsets = [(i, i + 1) for i in range(len(row["text"]))]
    for n in (32, 64, 128):
        q = sampled_queries(row, offsets, n)
        assert len(set(q)) == n and 1506 in q
