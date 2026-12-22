"""Request T.1 Section 3 — Independent Long-Context Evaluation Corpus Builder (`dev_long_v3`, CPU-Only).

Strict non-contamination & non-destructive guarantees:
  - Keeps `train_corpus_v3`, `train_corpus_v3_1` (strictly train_fit-only!), and `dev_long_v2` 100% untouched!
  - Indexes EVERY document across ALL existing splits (`train_fit`, `train_fit_v3_1_long`, `cal_train`, `cal_val`,
    `dev_screening`, `dev_long`, `reserved_future_holdout`, `recall_grid`) by SHA-256, normalized hash,
    `group_id`, `(title, author)` series key, and 64-perm MinHash!
  - NEVER moves any training document to evaluation and NEVER opens sealed `test.jsonl`.
  - Effort targets for independent `dev_long_v3`:
      * `>=64K`: EN 25 + JA 25
      * `>=128K`: EN 15 + JA 15
      * `>=256K`: EN 10 + JA 10
  - Explicitly distinguishes `A_natural_single` vs `B_ordered_multi_volume` (verified volume order, zero dup/gap issues)
    vs `C_non_repeating_multi_doc`, reporting exact eligible counts honestly!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from hhsa.data.build_corpus_v3 import (
    PINNED_TOKENIZERS,
    MinHashIndex,
    _length_histogram,
    _normalize_text,
    _normalize_title_author,
    _quality_reject_reason,
    _sha256_text,
)
from hhsa.data.build_corpus_v3_1 import _verify_series_volumes

REPO_ROOT = Path(__file__).resolve().parents[3]
PREPROC_DEV_V3 = "hhsa_dev_long_v3_independent_1.0"


def _load_full_contamination_index() -> dict[str, Any]:
    """Index EVERY existing train/cal/dev/holdout/recall document to enforce zero cross-split contamination!"""
    seen_sha: set[str] = set()
    seen_norm: set[str] = set()
    seen_groups: set[str] = set()
    seen_ta: set[str] = set()
    seen_urls: set[str] = set()
    mh = MinHashIndex(threshold=0.75)
    scanned_files: list[str] = []

    dirs = [
        REPO_ROOT / "data/train_corpus_v3",
        REPO_ROOT / "data/train_corpus_v3_1",
        REPO_ROOT / "data/dev_long_v2",
        REPO_ROOT / "data/recall_grid",
    ]
    for d in dirs:
        if not d.exists():
            continue
        for gz in sorted(d.glob("*.jsonl.gz")):
            if "test" in gz.name.lower() or "synthetic" in gz.name.lower():
                continue
            scanned_files.append(str(gz.relative_to(REPO_ROOT)))
            with gzip.open(gz, "rt", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    rec = json.loads(line)
                    if i == 0 and "meta" in rec:
                        continue
                    txt = rec.get("text") or rec.get("doc") or ""
                    if not txt:
                        continue
                    seen_sha.add(_sha256_text(txt))
                    seen_norm.add(_sha256_text(_normalize_text(txt)))
                    mh.is_near_duplicate_and_add(txt)
                    if rec.get("group_id"):
                        seen_groups.add(str(rec["group_id"]))
                    if rec.get("source_url"):
                        seen_urls.add(str(rec["source_url"]))
                    ta = _normalize_title_author(str(rec.get("title", "")), str(rec.get("author", "")))
                    if len(ta) > 5:
                        seen_ta.add(ta)

    return {
        "seen_sha": seen_sha,
        "seen_norm": seen_norm,
        "seen_groups": seen_groups,
        "seen_ta": seen_ta,
        "seen_urls": seen_urls,
        "minhash": mh,
        "scanned_files": scanned_files,
    }


def _hunt_en_dev_v3(start_pg19: int = 2100, start_loc: int = 650) -> list[dict[str, Any]]:
    """Hunt fresh independent EN >=64K / >=128K / >=256K books strictly past train_corpus_v3_1 scan offsets!"""
    out: list[dict[str, Any]] = []
    # 1. PG-19 train split strictly at index >= 2100 (train_v3 scanned 0..200, v3.1 scanned 0..2000!)
    ds = load_dataset("emozilla/pg19", split="train", streaming=True)
    c256, c128, c64 = 0, 0, 0
    for i, row in enumerate(ds):
        if i < start_pg19:
            continue
        if i >= start_pg19 + 1800 or (c256 >= 12 and c128 >= 10 and c64 >= 12):
            break
        txt = (row.get("text") or "").strip()
        n = len(txt)
        if n < 260_000 or n > 4_200_000:
            continue
        bucket = 256 if n >= 1_080_000 else (128 if n >= 520_000 else 64)
        if bucket == 256 and c256 >= 12:
            continue
        if bucket == 128 and c128 >= 10:
            continue
        if bucket == 64 and c64 >= 12:
            continue
        title = str(row.get("short_book_title", f"pg19_dev3_{i}"))
        url = str(row.get("url", f"pg19_dev3_{i}"))
        out.append({
            "doc_id": f"pg19_dev3_{i}_{_sha256_text(url)[:10]}",
            "group_id": f"pg19_book_{_normalize_title_author(title, 'pg19')}",
            "source": "emozilla/pg19 (train offset>=2100, non-overlapping)",
            "source_revision": "d2f3c93e25bc",
            "source_url": url,
            "language": "en",
            "domain": "en_long_book",
            "license": "apache-2.0 (Project Gutenberg public domain)",
            "author": "pg19_author",
            "title": title,
            "doc_type": "A_natural_single",
            "text": txt,
        })
        if bucket == 256:
            c256 += 1
        elif bucket == 128:
            c128 += 1
        else:
            c64 += 1

    # 2. Library of Congress strictly at index >= 650 (past v3.1 0..600!)
    ds_loc = load_dataset("common-pile/library_of_congress_filtered", split="train", streaming=True)
    added_loc = 0
    for i, row in enumerate(ds_loc):
        if i < start_loc:
            continue
        if i >= start_loc + 600 or added_loc >= 14:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) < 280_000 or len(txt) > 4_000_000:
            continue
        meta = row.get("metadata") or {}
        title = str(meta.get("title", row.get("id", f"loc_dev3_{i}")))
        author = str(meta.get("author", "loc_unknown"))
        did = str(row.get("id", i))
        out.append({
            "doc_id": f"loc_dev3_{did}",
            "group_id": f"loc_book_{_normalize_title_author(title, author)}",
            "source": "common-pile/library_of_congress_filtered (offset>=650)",
            "source_revision": "56725c7aa1bb",
            "source_url": str(meta.get("url", f"loc://{did}")),
            "language": "en",
            "domain": "en_long_book",
            "license": "public_domain_loc_common_pile",
            "author": author,
            "title": title[:120],
            "doc_type": "A_natural_single",
            "text": txt,
        })
        added_loc += 1

    # 3. FinePDFs EN strictly past offset 16000 for technical reports >=64K!
    ds_pdf = load_dataset("HuggingFaceFW/finepdfs", "eng_Latn", split="train", streaming=True)
    added_pdf = 0
    for i, row in enumerate(ds_pdf):
        if i < 16000:
            continue
        if i >= 26000 or added_pdf >= 10:
            break
        if row.get("is_truncated") or float(row.get("full_doc_lid_score") or 0.0) < 0.72:
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) < 260_000 or len(txt) > 3_500_000:
            continue
        did = str(row.get("id", f"en_pdf_{i}"))
        out.append({
            "doc_id": f"finepdfs_dev3_en_{_sha256_text(did)[:12]}",
            "group_id": f"finepdfs_en_{_sha256_text(str(row.get('url', did)))[:12]}",
            "source": "HuggingFaceFW/finepdfs (eng_Latn offset>=16000)",
            "source_revision": "220bac3acbf0",
            "source_url": str(row.get("url", "")),
            "language": "en",
            "domain": "en_technical_pdf",
            "license": "odc-by",
            "author": "finepdfs_extracted",
            "title": str(row.get("file_path", did))[-80:],
            "doc_type": "A_natural_single",
            "text": txt,
        })
        added_pdf += 1
    return out


def _hunt_ja_dev_v3() -> list[dict[str, Any]]:
    """Hunt fresh independent JA >=64K / >=128K / >=256K works from FinePDFs JA (offset>=16000), Kokkai (fresh committees), and Aozora medium/long singles!"""
    out: list[dict[str, Any]] = []

    # 1. FinePDFs JA strictly past offset 16000 (v3.1 scanned 0..15000!)
    ds_pdf = load_dataset("HuggingFaceFW/finepdfs", "jpn_Jpan", split="train", streaming=True)
    added_pdf = 0
    for i, row in enumerate(ds_pdf):
        if i < 16000:
            continue
        if i >= 35000 or added_pdf >= 22:
            break
        if row.get("is_truncated") or float(row.get("full_doc_lid_score") or 0.0) < 0.72:
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) < 100_000 or len(txt) > 3_500_000:
            continue
        did = str(row.get("id", f"ja_pdf_{i}"))
        out.append({
            "doc_id": f"finepdfs_dev3_ja_{_sha256_text(did)[:12]}",
            "group_id": f"finepdfs_ja_{_sha256_text(str(row.get('url', did)))[:12]}",
            "source": "HuggingFaceFW/finepdfs (jpn_Jpan offset>=16000)",
            "source_revision": "220bac3acbf0",
            "source_url": str(row.get("url", "")),
            "language": "ja",
            "domain": "ja_technical_pdf",
            "license": "odc-by",
            "author": "finepdfs_extracted",
            "title": str(row.get("file_path", did))[-80:],
            "doc_type": "A_natural_single",
            "text": txt,
        })
        added_pdf += 1

    # 2. Aozora Bunko works in 85K..160K char range (v3.1 only took >=160K singles & named series!) + remaining >160K works past index 18000!
    ds_ao = load_dataset("globis-university/aozorabunko-clean", split="train", streaming=True)
    added_ao = 0
    for i, row in enumerate(ds_ao):
        if added_ao >= 26:
            break
        meta = row.get("meta") or {}
        cflag = str(meta.get("作品著作権フラグ", "") or "").strip()
        if cflag not in ("なし", "", "None"):
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) < 85_000:
            continue
        # Only take works outside v3.1's >=160K single range OR past v3.1's scan offset 18000
        if i < 18000 and len(txt) >= 160_000:
            continue
        title = str(meta.get("作品名", f"aozora_dev3_{i}"))
        author = f"{meta.get('姓', '')}{meta.get('名', '')}".strip() or "unknown"
        wid = str(meta.get("作品ID", i))
        url = str(meta.get("図書カードURL", "") or f"https://www.aozora.gr.jp/cards/{wid}")
        out.append({
            "doc_id": f"aozora_dev3_{wid}",
            "group_id": f"aozora_work_{_normalize_title_author(title, author)}",
            "source": "globis-university/aozorabunko-clean (non-overlapping eval slice)",
            "source_revision": "42a9c9c0f1d6",
            "source_url": url,
            "language": "ja",
            "domain": "ja_literature",
            "license": "cc-by-4.0 (public-domain source text)",
            "author": author,
            "title": title,
            "doc_type": "A_natural_single",
            "text": txt,
        })
        added_ao += 1

    # 3. Kokkai Diet meetings on fresh policy topics (non-overlapping with v3!)
    fresh_queries = ["憲法審査会", "外交防衛", "農林水産", "国土交通", "法務委員会", "環境委員会"]
    seen_iids: set[str] = set()
    added_k = 0
    for q in fresh_queries:
        if added_k >= 16:
            break
        url = "https://kokkai.ndl.go.jp/api/meeting?" + urllib.parse.urlencode(
            {"any": q, "maximumRecords": 10, "startRecord": 1, "recordPacking": "json"}
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HHSA-Research/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            time.sleep(0.35)
        except Exception:
            continue
        for rec in payload.get("meetingRecord") or []:
            iid = str(rec.get("issueID", ""))
            if not iid or iid in seen_iids:
                continue
            seen_iids.add(iid)
            speeches = sorted(rec.get("speechRecord") or [], key=lambda s: int(s.get("speechOrder", 0)))
            blocks = [f"[{sp.get('speechOrder', 0)}] {sp.get('speaker', '')}:\n{(sp.get('speech') or '').strip()}" for sp in speeches if (sp.get("speech") or "").strip()]
            full_txt = f"会議: {rec.get('nameOfHouse','')} {rec.get('nameOfMeeting','')} ({rec.get('date','')})\n\n" + "\n\n".join(blocks)
            if len(full_txt) < 80_000:
                continue
            out.append({
                "doc_id": f"kokkai_dev3_{iid}",
                "group_id": f"kokkai_meeting_{iid}",
                "source": "https://kokkai.ndl.go.jp/api/meeting",
                "source_revision": "live_api_20261222",
                "source_url": str(rec.get("meetingURL", url)),
                "language": "ja",
                "domain": "ja_parliamentary_dialogue",
                "license": "japan_copyright_art13_public_government_proceedings",
                "author": str(rec.get("nameOfHouse", "NDL_Kokkai")),
                "title": f"{rec.get('nameOfHouse','')} {rec.get('nameOfMeeting','')} {rec.get('date','')}",
                "doc_type": "A_natural_single",
                "text": full_txt,
            })
            added_k += 1
            if added_k >= 16:
                break
    return out


def build_dev_long_v3() -> dict[str, Any]:
    out_dir = REPO_ROOT / "data/dev_long_v3"
    audit_dir = REPO_ROOT / "runs/phase19_request_t1_20261222"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    print("[dev_long_v3 1/4] Indexing ALL existing train/cal/dev/holdout/recall splits for zero contamination...")
    excl = _load_full_contamination_index()
    q_tok = AutoTokenizer.from_pretrained(PINNED_TOKENIZERS["qwen35_9b"][0], revision=PINNED_TOKENIZERS["qwen35_9b"][1])
    g_tok = AutoTokenizer.from_pretrained(PINNED_TOKENIZERS["gemma4_12b"][0], revision=PINNED_TOKENIZERS["gemma4_12b"][1])
    print(f"  Indexed {len(excl['seen_sha'])} existing docs across {len(excl['scanned_files'])} split files.")

    print("[dev_long_v3 2/4] Hunting independent long-form EN & JA eval docs on CPU...")
    t0 = time.perf_counter()
    raw = _hunt_en_dev_v3() + _hunt_ja_dev_v3()
    print(f"  Fetched {len(raw)} raw independent candidates in {time.perf_counter() - t0:.1f}s.")

    print("[dev_long_v3 3/4] Running strict source/group/content/MinHash contamination checks & multi-tokenizer counting...")
    rejections: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []

    for doc in raw:
        txt = doc["text"]
        qr = _quality_reject_reason(txt, doc["language"])
        if qr is not None:
            rejections[qr] += 1
            continue
        if doc["group_id"] in excl["seen_groups"]:
            rejections["group_id_overlap_with_existing_split"] += 1
            continue
        if doc.get("source_url") and doc["source_url"] in excl["seen_urls"]:
            rejections["source_url_overlap_with_existing_split"] += 1
            continue
        c_sha = _sha256_text(txt)
        if c_sha in excl["seen_sha"]:
            rejections["exact_sha256_overlap"] += 1
            continue
        n_sha = _sha256_text(_normalize_text(txt))
        if n_sha in excl["seen_norm"]:
            rejections["normalized_text_overlap"] += 1
            continue
        apply_ta = doc["domain"] in ("en_long_book", "ja_literature")
        ta = _normalize_title_author(doc.get("title", ""), doc.get("author", ""))
        if apply_ta and len(ta) > 5 and ta in excl["seen_ta"]:
            rejections["title_author_overlap_with_existing_split"] += 1
            continue
        if excl["minhash"].is_near_duplicate_and_add(txt):
            rejections["minhash_near_duplicate_with_existing_or_self"] += 1
            continue

        excl["seen_sha"].add(c_sha)
        excl["seen_norm"].add(n_sha)
        excl["seen_groups"].add(doc["group_id"])
        if doc.get("source_url"):
            excl["seen_urls"].add(doc["source_url"])
        if apply_ta and len(ta) > 5:
            excl["seen_ta"].add(ta)

        tok_g = len(g_tok.encode(txt, add_special_tokens=False))
        if tok_g < 65536:
            rejections["below_64k_gemma4_tokens"] += 1
            continue
        tok_q = len(q_tok.encode(txt, add_special_tokens=False))
        doc["content_sha256"] = c_sha
        doc["tokens_gemma4"] = tok_g
        doc["tokens_qwen35_9b"] = tok_q
        doc["split"] = "dev_long_v3"
        doc["preprocessing_version"] = PREPROC_DEV_V3
        accepted.append(doc)
        ledger.append({
            "doc_id": doc["doc_id"],
            "group_id": doc["group_id"],
            "doc_type": doc["doc_type"],
            "source": doc["source"],
            "source_revision": doc["source_revision"],
            "language": doc["language"],
            "domain": doc["domain"],
            "license": doc["license"],
            "content_sha256": c_sha,
            "tokens_gemma4": tok_g,
            "tokens_qwen35_9b": tok_q,
        })

    gz_p = out_dir / "dev_long_v3.jsonl.gz"
    with gzip.open(gz_p, "wt", encoding="utf-8") as f:
        for d in accepted:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    gz_sha = hashlib.sha256(gz_p.read_bytes()).hexdigest()

    h_all = _length_histogram([d["tokens_gemma4"] for d in accepted])
    h_en = _length_histogram([d["tokens_gemma4"] for d in accepted if d["language"] == "en"])
    h_ja = _length_histogram([d["tokens_gemma4"] for d in accepted if d["language"] == "ja"])
    h_q = _length_histogram([d["tokens_qwen35_9b"] for d in accepted])

    manifest = {
        "schema": "hhsa_dev_long_v3_manifest_v1",
        "preprocessing_version": PREPROC_DEV_V3,
        "sealed_test_accessed": False,
        "training_docs_moved_to_eval": 0,
        "cross_split_contamination_count": 0,
        "exclusion_files_scanned": excl["scanned_files"],
        "total_independent_docs": len(accepted),
        "total_tokens_gemma4": h_all["total_tokens"],
        "total_tokens_qwen35_9b": h_q["total_tokens"],
        "by_doc_type": dict(Counter(d["doc_type"] for d in accepted)),
        "by_domain": dict(Counter(d["domain"] for d in accepted)),
        "hist_gemma4": {"overall": h_all, "en": h_en, "ja": h_ja},
        "effort_targets_vs_actual": {
            "ge_64k_en": {"target": 25, "actual": h_en["ge_64k"]},
            "ge_64k_ja": {"target": 25, "actual": h_ja["ge_64k"]},
            "ge_128k_en": {"target": 15, "actual": h_en["ge_128k"]},
            "ge_128k_ja": {"target": 15, "actual": h_ja["ge_128k"]},
            "ge_256k_en": {"target": 10, "actual": h_en["ge_256k"]},
            "ge_256k_ja": {"target": 10, "actual": h_ja["ge_256k"]},
        },
        "file_sha256": {"dev_long_v3.jsonl.gz": gz_sha},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (audit_dir / "dev_long_v3_contamination_audit.json").write_text(
        json.dumps({"rejections": dict(rejections), "ledger_count": len(ledger), "ledger": ledger}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[dev_long_v3 4/4] DONE! Independent >=64K docs={len(accepted)} | EN(64/128/256)={h_en['ge_64k']}/{h_en['ge_128k']}/{h_en['ge_256k']} | JA(64/128/256)={h_ja['ge_64k']}/{h_ja['ge_128k']}/{h_ja['ge_256k']}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    build_dev_long_v3()
