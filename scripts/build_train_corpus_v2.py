"""Build leakage-free long-context train_corpus_v2 (v1 + FineWeb-Edu + PG-19 train).

Strictly excludes all text_sha256, doc_id, url, and normalized title from:
- data/eval_corpus_v1/{dev,test}.jsonl
- data/pg19_long_v1/{dev,test}.jsonl
Never prints or exposes sealed test text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset
from transformers import AutoTokenizer


def _load_exclusions(paths: list[Path]) -> tuple[set[str], set[str], set[str]]:
    hashes: set[str] = set()
    urls: set[str] = set()
    titles: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("text_sha256"):
                    hashes.add(str(rec["text_sha256"]))
                elif rec.get("text"):
                    hashes.add(hashlib.sha256(str(rec["text"]).encode("utf-8")).hexdigest())
                if rec.get("url"):
                    urls.add(str(rec["url"]).strip().lower())
                if rec.get("title"):
                    titles.add(str(rec["title"]).strip().lower())
    return hashes, urls, titles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-jsonl", type=Path, default=Path("data/train_corpus_v1/train.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/train_corpus_v2"))
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--revision", type=str, default="68c46c4b3498877f3ef123c856ecfde50c39f404")
    parser.add_argument("--fineweb-target-tokens", type=int, default=2_500_000)
    parser.add_argument("--fineweb-min-tokens", type=int, default=8192)
    parser.add_argument("--pg19-target-tokens", type=int, default=4_000_000)
    parser.add_argument("--pg19-min-tokens", type=int, default=32768)
    parser.add_argument("--max-scan", type=int, default=50000)
    args = parser.parse_args()

    excl_paths = [
        Path("data/eval_corpus_v1/dev.jsonl"),
        Path("data/eval_corpus_v1/test.jsonl"),
        Path("data/pg19_long_v1/dev.jsonl"),
        Path("data/pg19_long_v1/test.jsonl"),
    ]
    excl_hashes, excl_urls, excl_titles = _load_exclusions(excl_paths)
    print(
        f"Loaded exclusion guards: {len(excl_hashes)} hashes, "
        f"{len(excl_urls)} urls, {len(excl_titles)} titles",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    records: list[dict[str, Any]] = []
    seen_hashes = set(excl_hashes)
    by_domain: dict[str, dict[str, int]] = {}

    # 1. Copy train_corpus_v1 (already leakage-checked, re-verify against all exclusions)
    with args.v1_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            h = str(rec.get("text_sha256") or hashlib.sha256(rec["text"].encode("utf-8")).hexdigest())
            if h in excl_hashes:
                continue
            seen_hashes.add(h)
            records.append(rec)
            dom = str(rec.get("domain", "en"))
            st = by_domain.setdefault(dom, {"num_docs": 0, "total_tokens": 0, "ge_32k": 0, "ge_64k": 0})
            tc = int(rec.get("token_count", 0))
            st["num_docs"] += 1
            st["total_tokens"] += tc
            if tc >= 32768:
                st["ge_32k"] += 1
            if tc >= 65536:
                st["ge_64k"] += 1

    # 2. Stream FineWeb-Edu (sample-10BT, train split only, >= fineweb_min_tokens)
    fw_ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    fw_tok = 0
    fw_docs = 0
    for idx, row in enumerate(fw_ds):
        if idx >= args.max_scan or fw_tok >= args.fineweb_target_tokens:
            break
        text = row.get("text", "")
        if not isinstance(text, str) or len(text) < args.fineweb_min_tokens * 2:
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        tc = len(tokenizer.encode(text, add_special_tokens=False))
        if tc < args.fineweb_min_tokens:
            continue
        seen_hashes.add(h)
        records.append({
            "doc_id": f"train_fineweb_edu_{fw_docs:05d}_{h[:12]}",
            "domain": "fineweb_edu",
            "split": "train",
            "source_repo": "HuggingFaceFW/fineweb-edu",
            "source_config": "sample-10BT",
            "text_sha256": h,
            "token_count": tc,
            "text": text,
        })
        fw_docs += 1
        fw_tok += tc
        st = by_domain.setdefault("fineweb_edu", {"num_docs": 0, "total_tokens": 0, "ge_32k": 0, "ge_64k": 0})
        st["num_docs"] += 1
        st["total_tokens"] += tc
        if tc >= 32768:
            st["ge_32k"] += 1
        if tc >= 65536:
            st["ge_64k"] += 1
    print(f"[fineweb_edu] {fw_docs} docs, {fw_tok:,} tokens", flush=True)

    # 3. Stream PG-19 train split ONLY (strictly disjoint from dev/test by hash, url, title)
    pg_ds = load_dataset("emozilla/pg19", split="train", streaming=True)
    pg_tok = 0
    pg_docs = 0
    for idx, row in enumerate(pg_ds):
        if idx >= args.max_scan or pg_tok >= args.pg19_target_tokens:
            break
        text = row.get("text", "")
        url = str(row.get("url", "")).strip().lower()
        title = str(row.get("short_book_title", "")).strip().lower()
        if not isinstance(text, str) or len(text) < args.pg19_min_tokens * 2:
            continue
        if (url and url in excl_urls) or (title and title in excl_titles):
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        tc = len(tokenizer.encode(text, add_special_tokens=False))
        if tc < args.pg19_min_tokens:
            continue
        seen_hashes.add(h)
        records.append({
            "doc_id": f"train_pg19_{pg_docs:05d}_{h[:12]}",
            "domain": "pg19_train",
            "split": "train",
            "source_repo": "emozilla/pg19",
            "source_split": "train",
            "title": row.get("short_book_title", ""),
            "url": row.get("url", ""),
            "text_sha256": h,
            "token_count": tc,
            "text": text,
        })
        pg_docs += 1
        pg_tok += tc
        st = by_domain.setdefault("pg19_train", {"num_docs": 0, "total_tokens": 0, "ge_32k": 0, "ge_64k": 0})
        st["num_docs"] += 1
        st["total_tokens"] += tc
        if tc >= 32768:
            st["ge_32k"] += 1
        if tc >= 65536:
            st["ge_64k"] += 1
    print(f"[pg19_train] {pg_docs} docs, {pg_tok:,} tokens", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "train.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    canonical = sorted((r["doc_id"], r["text_sha256"]) for r in records)
    sha = hashlib.sha256(json.dumps(canonical, ensure_ascii=False).encode("utf-8")).hexdigest()
    manifest = {
        "train_dataset_sha": sha,
        "total_docs": len(records),
        "total_tokens": sum(v["total_tokens"] for v in by_domain.values()),
        "excluded_hashes_count": len(excl_hashes),
        "excluded_urls_count": len(excl_urls),
        "excluded_titles_count": len(excl_titles),
        "by_domain": by_domain,
    }
    with (args.out_dir / "manifest.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, allow_unicode=True, sort_keys=False)
    print(f"Saved train_corpus_v2 to {args.out_dir}: {manifest}", flush=True)


if __name__ == "__main__":
    main()
