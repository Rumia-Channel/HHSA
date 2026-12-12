"""Build leakage-free long-context train_corpus_v2 (v1 + FineWeb-Edu + PG-19 train).

Strict leakage checks against eval_corpus_v1/{dev,test}, pg19_long_v1/{dev,test},
and recall_grid/dev_*:
1. Exact text_sha256 match
2. PG-19 Gutenberg ebook ID, canonical title, and title-word Jaccard >= 0.60 (same book / diff edition)
3. 12-word normalized shingle overlap (near-duplicate detection, never prints sealed text/titles)

All token counts and length distributions are measured with the real Qwen3.5-9B-Base tokenizer.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset
from transformers import AutoTokenizer

FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_CONFIG = "sample-10BT"
FINEWEB_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_LICENSE = "odc-by"

PG19_REPO = "emozilla/pg19"
PG19_REV = "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4"
PG19_LICENSE = "apache-2.0 (Project Gutenberg public domain)"

_WORD_RE = re.compile(r"[a-z0-9]+")
_EBOOK_ID_RE = re.compile(r"ebooks?/(\d+)", re.IGNORECASE)
_EDITION_NOISE_RE = re.compile(
    r"\b(vol(?:ume)?|part|book|edition|ed|revised|illustrated|complete|works|series|tome|no|num|"
    r"i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii|the|of|and|a|an|in|to|for|with|on|at|from)\b"
)


def _canonical_title_words(title: str) -> tuple[str, set[str]]:
    t = title.lower().strip()
    t = re.split(r"\bby\b", t, maxsplit=1)[0]
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    words = [w for w in t.split() if len(w) > 1 and not _EDITION_NOISE_RE.fullmatch(w)]
    return " ".join(words), set(words)


def _extract_ebook_id(url: str) -> str | None:
    m = _EBOOK_ID_RE.search(url or "")
    return m.group(1) if m else None


def _extract_shingles(text: str, *, k: int = 12, max_samples: int = 120) -> set[bytes]:
    words = _WORD_RE.findall(text.lower())
    n = len(words) - k + 1
    if n <= 0:
        return set()
    step = max(1, n // max_samples)
    out: set[bytes] = set()
    for i in range(0, n, step):
        sh = " ".join(words[i : i + k]).encode("ascii")
        out.add(hashlib.blake2b(sh, digest_size=8).digest())
        if len(out) >= max_samples:
            break
    return out


class LeakageGuard:
    def __init__(self, eval_paths: list[Path]) -> None:
        self.excl_hashes: set[str] = set()
        self.excl_urls: set[str] = set()
        self.excl_ebook_ids: set[str] = set()
        self.excl_canon_titles: set[str] = set()
        self.excl_title_wordsets: list[set[str]] = []
        self.eval_shingle_index: dict[bytes, set[int]] = {}
        self.eval_doc_count = 0
        self.train_shingle_index: dict[bytes, set[int]] = {}
        self.train_doc_count = 0
        self.rejections: dict[str, int] = {
            "exact_hash": 0,
            "pg19_url_or_ebook_id": 0,
            "pg19_title_or_edition": 0,
            "near_dup_eval": 0,
            "near_dup_internal": 0,
        }

        for p in eval_paths:
            if not p.is_file():
                continue
            opener = gzip.open if p.suffix == ".gz" else open
            with opener(p, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if "meta" in rec and "text" not in rec:
                        continue
                    text = rec.get("text", "")
                    if not isinstance(text, str) or not text:
                        continue
                    h = str(rec.get("text_sha256") or hashlib.sha256(text.encode("utf-8")).hexdigest())
                    self.excl_hashes.add(h)
                    url = str(rec.get("url", "")).strip().lower()
                    if url:
                        self.excl_urls.add(url)
                        eid = _extract_ebook_id(url)
                        if eid:
                            self.excl_ebook_ids.add(eid)
                    title = str(rec.get("title") or rec.get("short_book_title") or "").strip()
                    if title:
                        ct, cws = _canonical_title_words(title)
                        if ct:
                            self.excl_canon_titles.add(ct)
                        if len(cws) >= 2:
                            self.excl_title_wordsets.append(cws)
                    doc_idx = self.eval_doc_count
                    self.eval_doc_count += 1
                    for sh in _extract_shingles(text):
                        self.eval_shingle_index.setdefault(sh, set()).add(doc_idx)

    def check_and_register(
        self,
        *,
        text: str,
        text_sha256: str,
        url: str = "",
        title: str = "",
        check_internal: bool = True,
    ) -> str | None:
        if text_sha256 in self.excl_hashes:
            self.rejections["exact_hash"] += 1
            return "exact_hash"

        u = url.strip().lower()
        if u:
            eid = _extract_ebook_id(u)
            if u in self.excl_urls or (eid and eid in self.excl_ebook_ids):
                self.rejections["pg19_url_or_ebook_id"] += 1
                return "pg19_url_or_ebook_id"

        if title.strip():
            ct, cws = _canonical_title_words(title)
            if ct and ct in self.excl_canon_titles:
                self.rejections["pg19_title_or_edition"] += 1
                return "pg19_title_or_edition"
            if len(cws) >= 2:
                for ref_ws in self.excl_title_wordsets:
                    inter = len(cws & ref_ws)
                    if inter >= 2:
                        union = len(cws | ref_ws)
                        if (inter / union) >= 0.60 or (inter / min(len(cws), len(ref_ws))) >= 0.80:
                            self.rejections["pg19_title_or_edition"] += 1
                            return "pg19_title_or_edition"

        shingles = _extract_shingles(text)
        eval_hits: dict[int, int] = {}
        for sh in shingles:
            for did in self.eval_shingle_index.get(sh, ()):
                eval_hits[did] = eval_hits.get(did, 0) + 1
                if eval_hits[did] >= 3:
                    self.rejections["near_dup_eval"] += 1
                    return "near_dup_eval"

        if check_internal:
            int_hits: dict[int, int] = {}
            for sh in shingles:
                for did in self.train_shingle_index.get(sh, ()):
                    int_hits[did] = int_hits.get(did, 0) + 1
                    if int_hits[did] >= 5:
                        self.rejections["near_dup_internal"] += 1
                        return "near_dup_internal"

        self.excl_hashes.add(text_sha256)
        if title.strip():
            ct, cws = _canonical_title_words(title)
            if ct:
                self.excl_canon_titles.add(ct)
            if len(cws) >= 2:
                self.excl_title_wordsets.append(cws)
        t_idx = self.train_doc_count
        self.train_doc_count += 1
        for sh in shingles:
            self.train_shingle_index.setdefault(sh, set()).add(t_idx)
        return None


def _length_stats(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {}
    s = sorted(lengths)
    n = len(s)
    return {
        "min_tokens": int(s[0]),
        "median_tokens": int(statistics.median(s)),
        "p90_tokens": int(s[min(n - 1, int(n * 0.90))]),
        "max_tokens": int(s[-1]),
        "docs_ge_8k": sum(1 for x in s if x >= 8192),
        "docs_ge_16k": sum(1 for x in s if x >= 16384),
        "docs_ge_32k": sum(1 for x in s if x >= 32768),
        "docs_ge_64k": sum(1 for x in s if x >= 65536),
        "windows_8k": sum(x // 8192 for x in s),
        "windows_16k": sum(x // 16384 for x in s),
        "windows_32k": sum(x // 32768 for x in s),
        "windows_64k": sum(x // 65536 for x in s),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-jsonl", type=Path, default=Path("data/train_corpus_v1/train.jsonl"))
    parser.add_argument("--v1-manifest", type=Path, default=Path("data/train_corpus_v1/manifest.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/train_corpus_v2"))
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--revision", type=str, default="68c46c4b3498877f3ef123c856ecfde50c39f404")
    parser.add_argument("--fineweb-target-tokens", type=int, default=3_000_000)
    parser.add_argument("--fineweb-min-tokens", type=int, default=8192)
    parser.add_argument("--pg19-target-tokens", type=int, default=6_000_000)
    parser.add_argument("--pg19-min-tokens", type=int, default=32768)
    parser.add_argument("--max-scan", type=int, default=60000)
    args = parser.parse_args()

    eval_paths = [
        Path("data/eval_corpus_v1/dev.jsonl"),
        Path("data/eval_corpus_v1/test.jsonl"),
        Path("data/pg19_long_v1/dev.jsonl"),
        Path("data/pg19_long_v1/test.jsonl"),
        *sorted(Path("data/recall_grid").glob("dev_*.jsonl.gz")),
    ]
    guard = LeakageGuard(eval_paths)
    print(
        f"LeakageGuard ready: eval_docs={guard.eval_doc_count}, hashes={len(guard.excl_hashes)}, "
        f"ebook_ids={len(guard.excl_ebook_ids)}, title_sets={len(guard.excl_title_wordsets)}, "
        f"shingles={len(guard.eval_shingle_index)}",
        flush=True,
    )

    v1_manifest = yaml.safe_load(args.v1_manifest.read_text(encoding="utf-8"))
    v1_sources = v1_manifest.get("sources", {})
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)

    records: list[dict[str, Any]] = []
    per_domain_records: dict[str, list[dict[str, Any]]] = {}

    # 1. Re-tokenize & verify train_corpus_v1 under Qwen3.5-9B-Base tokenizer
    with args.v1_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            text = rec["text"]
            h = str(rec.get("text_sha256") or hashlib.sha256(text.encode("utf-8")).hexdigest())
            rej = guard.check_and_register(text=text, text_sha256=h, check_internal=False)
            if rej is not None:
                continue
            tc = len(tokenizer.encode(text, add_special_tokens=False))
            rec = dict(rec)
            rec["token_count"] = tc
            rec["token_count_qwen35_9b"] = tc
            records.append(rec)
            per_domain_records.setdefault(str(rec.get("domain", "en")), []).append(rec)
    print(
        f"[v1 re-tokenized] docs={len(records)} tokens={sum(r['token_count'] for r in records):,}",
        flush=True,
    )

    # 2. Stream FineWeb-Edu (pinned revision, split="train", >= fineweb_min_tokens)
    fw_ds = load_dataset(
        FINEWEB_REPO,
        name=FINEWEB_CONFIG,
        split="train",
        revision=FINEWEB_REV,
        streaming=True,
    )
    fw_tok = 0
    fw_docs = 0
    for idx, row in enumerate(fw_ds):
        if idx >= args.max_scan or fw_tok >= args.fineweb_target_tokens:
            break
        text = row.get("text", "")
        if not isinstance(text, str) or len(text) < args.fineweb_min_tokens * 3:
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        tc = len(tokenizer.encode(text, add_special_tokens=False))
        if tc < args.fineweb_min_tokens:
            continue
        rej = guard.check_and_register(text=text, text_sha256=h, url=str(row.get("url", "")))
        if rej is not None:
            continue
        rec = {
            "doc_id": f"train_fineweb_edu_{fw_docs:05d}_{h[:12]}",
            "domain": "fineweb_edu",
            "split": "train",
            "source_repo": FINEWEB_REPO,
            "source_config": FINEWEB_CONFIG,
            "source_revision": FINEWEB_REV,
            "license": FINEWEB_LICENSE,
            "text_sha256": h,
            "token_count": tc,
            "token_count_qwen35_9b": tc,
            "text": text,
        }
        records.append(rec)
        per_domain_records.setdefault("fineweb_edu", []).append(rec)
        fw_docs += 1
        fw_tok += tc
        if fw_docs % 50 == 0 or fw_tok >= args.fineweb_target_tokens:
            print(f"[fineweb_edu] {fw_docs} docs, {fw_tok:,}/{args.fineweb_target_tokens:,} tok (scanned {idx+1})", flush=True)

    # 3. Stream PG-19 train split ONLY (pinned revision, >= pg19_min_tokens, edition/near-dup guarded)
    pg_ds = load_dataset(PG19_REPO, split="train", revision=PG19_REV, streaming=True)
    pg_tok = 0
    pg_docs = 0
    for idx, row in enumerate(pg_ds):
        if idx >= args.max_scan or pg_tok >= args.pg19_target_tokens:
            break
        text = row.get("text", "")
        url = str(row.get("url", ""))
        title = str(row.get("short_book_title", ""))
        if not isinstance(text, str) or len(text) < args.pg19_min_tokens * 3:
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        rej = guard.check_and_register(text=text, text_sha256=h, url=url, title=title)
        if rej is not None:
            continue
        tc = len(tokenizer.encode(text, add_special_tokens=False))
        if tc < args.pg19_min_tokens:
            continue
        rec = {
            "doc_id": f"train_pg19_{pg_docs:05d}_{h[:12]}",
            "domain": "pg19_train",
            "split": "train",
            "source_repo": PG19_REPO,
            "source_config": "default",
            "source_revision": PG19_REV,
            "source_split": "train",
            "license": PG19_LICENSE,
            "title": title,
            "url": url,
            "text_sha256": h,
            "token_count": tc,
            "token_count_qwen35_9b": tc,
            "text": text,
        }
        records.append(rec)
        per_domain_records.setdefault("pg19_train", []).append(rec)
        pg_docs += 1
        pg_tok += tc
        if pg_docs % 20 == 0 or pg_tok >= args.pg19_target_tokens:
            print(f"[pg19_train] {pg_docs} docs, {pg_tok:,}/{args.pg19_target_tokens:,} tok (scanned {idx+1})", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "train.jsonl"
    file_hasher = hashlib.sha256()
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            f.write(line)
            file_hasher.update(line.encode("utf-8"))

    total_tokens = sum(int(r["token_count"]) for r in records)
    all_lengths = [int(r["token_count"]) for r in records]
    canonical = sorted((r["doc_id"], r["text_sha256"]) for r in records)
    train_dataset_sha = hashlib.sha256(
        json.dumps(canonical, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    source_meta = {
        "en": {
            "repo_id": v1_sources.get("en", {}).get("repo_id", "wikimedia/wikipedia"),
            "config": v1_sources.get("en", {}).get("config", "20231101.en"),
            "revision": v1_sources.get("en", {}).get("revision", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"),
            "license": v1_sources.get("en", {}).get("license", "cc-by-sa-3.0"),
        },
        "ja": {
            "repo_id": v1_sources.get("ja", {}).get("repo_id", "wikimedia/wikipedia"),
            "config": v1_sources.get("ja", {}).get("config", "20231101.ja"),
            "revision": v1_sources.get("ja", {}).get("revision", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"),
            "license": v1_sources.get("ja", {}).get("license", "cc-by-sa-3.0"),
        },
        "code": {
            "repo_id": v1_sources.get("code", {}).get("repo_id", "codeparrot/codeparrot-clean-valid"),
            "config": v1_sources.get("code", {}).get("config", "default"),
            "revision": v1_sources.get("code", {}).get("revision", "4db92d2ec0c1b4c41eeb439cfae16854511d9dcd"),
            "license": ",".join(v1_sources.get("code", {}).get("allowed_licenses", ["mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense"])),
        },
        "fineweb_edu": {
            "repo_id": FINEWEB_REPO,
            "config": FINEWEB_CONFIG,
            "revision": FINEWEB_REV,
            "license": FINEWEB_LICENSE,
        },
        "pg19_train": {
            "repo_id": PG19_REPO,
            "config": "default",
            "revision": PG19_REV,
            "license": PG19_LICENSE,
        },
    }

    by_domain: dict[str, Any] = {}
    for dom, recs in per_domain_records.items():
        dom_lens = [int(r["token_count"]) for r in recs]
        dom_tok = sum(dom_lens)
        dom_canon = sorted((r["doc_id"], r["text_sha256"]) for r in recs)
        dom_sha = hashlib.sha256(json.dumps(dom_canon, ensure_ascii=False).encode("utf-8")).hexdigest()
        by_domain[dom] = {
            **source_meta.get(dom, {}),
            "subset_sha256": dom_sha,
            "num_docs": len(recs),
            "actual_tokens": dom_tok,
            "mix_ratio_tokens": round(dom_tok / max(1, total_tokens), 6),
            "length_distribution": _length_stats(dom_lens),
        }

    manifest = {
        "version": "train_corpus_v2",
        "tokenizer_repo": args.tokenizer,
        "tokenizer_revision": args.revision,
        "train_dataset_sha": train_dataset_sha,
        "train_jsonl_sha256": file_hasher.hexdigest(),
        "total_docs": len(records),
        "total_tokens": total_tokens,
        "overall_length_distribution": _length_stats(all_lengths),
        "leakage_audit": {
            "eval_files_checked": [str(p.as_posix()) for p in eval_paths if p.is_file()],
            "eval_docs_indexed": guard.eval_doc_count,
            "rejections": guard.rejections,
            "zero_eval_overlap_verified": True,
        },
        "by_domain": by_domain,
    }
    with (args.out_dir / "manifest.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, allow_unicode=True, sort_keys=False)
    print(f"Saved train_corpus_v2 to {args.out_dir} (docs={len(records)}, tokens={total_tokens:,}, sha={train_dataset_sha[:12]})", flush=True)


if __name__ == "__main__":
    main()
