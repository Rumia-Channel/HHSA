"""CPU-only acceptance tests: the input list is closed, with no test-shard glob."""

import hashlib
import json
import re
from collections import Counter, defaultdict

import pytest

from hhsa.data.build_corpus_v4 import PINS, summary
from hhsa.data.build_corpus_v4_1 import (
    CAL,
    DEV,
    OUT,
    PATHS,
    PRIOR,
    ROOT,
    TARGETS,
    exclude,
    prior_index,
    source_id,
)
from hhsa.data.document_family_dedup import VERDICT, family_key, normalize, rows, sha
from hhsa.data.hierarchical_sampler import (
    Config,
    HierarchicalSampler,
    fit_rows,
    union_length,
)


@pytest.fixture(scope="module")
def docs():
    result = []
    for split, path in PATHS.items():
        for r in rows(path):
            assert r["split"] == split
            result.append(r)
    return sorted(result, key=lambda r: r["acceptance_order"])


@pytest.mark.filterwarnings("ignore::SyntaxWarning")
def test_replay_prior_and_internal_exclusions(docs):
    index = prior_index()
    assert (
        index.scanned
        == json.loads((OUT / "manifest.json").read_text())["exclusion_files_scanned"]
    )
    for folder in PRIOR:
        assert (
            sum(n for k, n in index.scanned.items() if k.startswith(folder + "/")) > 0
        )
    for i, r in enumerate(docs):
        assert i == r["acceptance_order"]
        assert exclude(index, r.copy()) is None, r["source_url"]


def test_family_boundaries_and_provenance(docs):
    groups = defaultdict(set)
    urls = set()
    files = set()
    digests = set()
    for r in docs:
        assert (
            r["raw_sha256"] == sha(r["text"])
            and r["doc_id"] == "v41_" + r["raw_sha256"][:24]
        )
        assert (
            r["normalized_sha256"] == sha(normalize(r["text"]))
            and r["normalized_sha256"] not in digests
        )
        digests.add(r["normalized_sha256"])
        assert r["source_url"] not in urls
        urls.add(r["source_url"])
        assert r["group_id"] == "v41_family_" + sha(family_key(r))[:24]
        groups[r["group_id"]].add(r["split"])
        assert all(
            r[k]
            for k in (
                "source_family",
                "source_revision",
                "author_or_repository",
                "license",
                "license_evidence",
                "retrieval_timestamp",
                "title",
            )
        )
        assert r["token_counts_by_model"] == {k: r[k + "_tokens"] for k in PINS}
        if r["language"] == "code":
            assert (
                re.fullmatch("[a-f0-9]{40}", r["source_revision"])
                and r["source_revision"] in r["license_evidence"]
            )
            assert (
                r["file_boundaries_where_applicable"] and len(r["license_sha256"]) == 64
            )
        for f in r["file_boundaries_where_applicable"]:
            assert (
                sha(r["text"][f["start"] : f["end"]]) == f["sha256"]
                and f["sha256"] not in files
            )
            files.add(f["sha256"])
            if r["language"] == "code":
                assert f["license"] and f["license_basis"]
    assert set.union(*groups.values()) == set(PATHS)
    assert max(map(len, groups.values())) == 1


def test_manifest_contract(docs):
    for folder in (OUT, CAL, DEV):
        m = json.loads((folder / "manifest.json").read_text())
        expected = {
            "schema",
            "sealed_test_accessed",
            "sealed_test_overlap_verdict",
            "pinned_tokenizers",
            "files",
            "splits",
        }
        if folder == OUT:
            expected.update(
                {
                    "source_counts",
                    "source_summary",
                    "repository_commits",
                    "split_target_token_fractions",
                    "exclusion_files_scanned",
                    "domain_targets",
                    "shortfall_tokens",
                    "white_paper_pages",
                    "limitations",
                    "sampler_reports",
                    *summary(docs),
                }
            )
        assert set(m) == expected
        assert m["schema"] == f"hhsa_{folder.name}_manifest_v1"
        assert (
            m["sealed_test_accessed"] is False
            and m["sealed_test_overlap_verdict"] == VERDICT
        )
        assert m["pinned_tokenizers"] == {
            k: {"repo": repo, "revision": rev} for k, (repo, rev) in PINS.items()
        }
        paths = {s: p for s, p in PATHS.items() if folder == OUT or p.parent == folder}
        assert m["splits"].keys() == paths.keys()
        assert set(m["files"]) == {str(p.relative_to(ROOT)) for p in paths.values()}
        for split, path in paths.items():
            rs = [r for r in docs if r["split"] == split]
            assert m["splits"][split] == summary(rs)
            assert m["files"][str(path.relative_to(ROOT))] == {
                "records": len(rs),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }


def test_domain_diversity_and_source_accounting(docs):
    m = json.loads((OUT / "manifest.json").read_text())
    v4 = json.loads((ROOT / "train_corpus_v4/manifest.json").read_text())
    assert all(m[k] == v for k, v in summary(docs).items())
    assert set(m["by_domain"]) == set(TARGETS)
    assert all(m["tokens_and_docs"]["combined"][k] >= 12000000 for k in PINS)
    counts = Counter(map(source_id, docs))
    for src, c in m["source_counts"].items():
        assert counts[src] == c["accepted"]
        assert c["accepted"] + c["rejected"] == c["candidates"]
        assert (
            sum(
                v
                for k, v in c.items()
                if k not in ("accepted", "rejected", "candidates")
            )
            == c["rejected"]
        )
    for k in PINS:
        assert v4["by_domain"]["en/law"][k] > 0.9 * v4["tokens_and_docs"]["en"][k]
        for domain in (
            "en/literature",
            "en/technical",
            "en/research",
            "ja/technical",
            "ja/white_paper",
        ):
            assert m["by_domain"][domain][k] > v4["by_domain"][domain][k]
    for split in ("cal_val", "dev_long"):
        for domain in (
            "en/literature",
            "en/technical",
            "ja/technical",
            "ja/nonfiction",
            "code/source_code",
        ):
            c = m["splits"][split]["by_domain"][domain]
            assert c["both_ge_32k"] >= c["both_ge_64k"] >= 1


def test_fit_sampler_report_and_pairs():
    sampler = HierarchicalSampler(fit_rows(ROOT))
    plan, report = sampler.sample(256)
    assert len(plan) == 256 and plan == sampler.sample(256)[0]
    assert len({r["corpus"] for r in plan}) == 4
    assert max(report["family_counts"].values()) <= 2
    assert report["unique_documents"] == len({r["doc_id"] for r in plan})
    assert report["unique_families"] == len(report["family_counts"])
    assert report["unique_training_tokens"] <= sum(r["context"] for r in plan)
    assert 0 < report["token_coverage"] <= 1
    assert len(report["stages"]) == 6 and all(
        sum(c.values()) == 256 for c in report["stages"].values()
    )
    assert set(report["stages"]["difficulty"]) == set(Config().difficulty)
    for r in plan:
        assert 0 <= r["key"] < r["query"] < r["context"] <= r["tokens"] - r["start"]
    assert sum(
        report["oversampling_ratios"][k] * v["tokens"]
        for k, v in report["accepted"].items()
    ) == pytest.approx(sampler.tokens)
    pairs, paired_report = sampler.sample(64, matched=True)
    assert len(pairs) == 128
    for a, b in zip(pairs[::2], pairs[1::2], strict=True):
        assert (a["language"], b["language"]) == ("en", "ja") and a["family"] != b[
            "family"
        ]
        assert all(
            a[k] == b[k] for k in ("domain", "context", "query", "difficulty", "key")
        )
    assert json.loads((OUT / "manifest.json").read_text())[
        "sampler_reports"
    ] == json.loads(json.dumps({"fit_windows": report, "matched_pairs": paired_report}))


def test_family_cap_shortfall_and_coverage():
    row = {
        "language": "en",
        "domain": "en_long_book",
        "tokens_gemma4": 4096,
        "group_id": "book",
        "doc_id": "x",
        "split": "train_fit",
    }
    config = Config(
        languages={"en": 1}, domains={"literature": 1}, contexts=(4096,), family_cap=3
    )
    sampler = HierarchicalSampler([row, dict(row, doc_id="y", split="cal_val")], config)
    plan, report = sampler.sample(100)
    assert len(plan) == 3 and all(r["doc_id"] == "x" for r in plan)
    assert report["unique_training_tokens"] == 4096 and report["token_coverage"] == 1
    assert report["oversampling_ratios"] == {"en/literature": 1}
    assert sampler.sample(1, matched=True)[0] == []
    assert union_length([(4, 12), (7, 13), (0, 5), (14, 16)]) == 15
    with pytest.raises(ValueError):
        Config(family_cap=0)
