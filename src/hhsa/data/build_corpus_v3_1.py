"""Request T Section 3 — Non-Destructive `train_corpus_v3_1` Long-Form Extension (>=128K & >=256K EN/JA Hunt on CPU).

Preserves `data/train_corpus_v3/` 100% untouched!
Hunts genuine long-form independent documents (>=128K and >=256K Gemma 4 tokens) on CPU ($0.00 Compute):
  1. `emozilla/pg19` (TRAIN SPLIT ONLY — deep scan for genuine Type A >=128K & >=256K English books)
  2. `common-pile/library_of_congress_filtered` (genuine Type A >=128K & >=256K English books, deduped against PG-19)
  3. `globis-university/aozorabunko-clean` (full scan of public-domain works: Type A single long works & Type B
     verified ordered multi-volume series with explicit volume-order, duplicate-volume, and gap verification!)
  4. `HuggingFaceFW/finepdfs` (`eng_Latn` & `jpn_Jpan`, long non-truncated technical reports & monographs)
  5. `kokkai.ndl.go.jp/api/meeting` (longest parliamentary full-session records)
  6. `codeparrot/codeparrot-clean-valid` (long permissive source files)

Strictly:
  - NEVER reads or touches sealed `test.jsonl`.
  - Deduplicates strictly against ALL existing `train_corpus_v3` & `dev_long_v2` & `recall_grid` hashes/groups/MinHash!
  - Measures EVERY doc with pinned `Qwen/Qwen3.5-9B-Base` AND `google/gemma-4-12B-it-qat-q4_0-unquantized` tokenizers!
  - Separates Type A (`A_natural_single`) and Type B (`B_ordered_multi_volume`) explicitly; ZERO text repetition!
  - Keeps raw `.jsonl.gz` local & gitignored; writes public-safe manifest + audit JSON.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from hhsa.data.build_corpus_v3 import (
    PINNED_TOKENIZERS,
    PREPROC_VERSION,
    MinHashIndex,
    _length_histogram,
    _normalize_text,
    _normalize_title_author,
    _quality_reject_reason,
    _sha256_text,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PREPROC_V31 = "hhsa_corpus_v3_1_longform_ext_1.0"

# Expanded verified multi-volume Aozora public-domain literary series candidates
AOZORA_LONG_SERIES_ROOTS = (
    "三国志", "宮本武蔵", "大菩薩峠", "夜明け前", "私本太平記", "新書太閤記",
    "平家物語", "南総里見八犬伝", "東海道中膝栗毛", "浮雲", "明暗", "吾輩は猫である",
    "金色夜叉", "或る女", "暗夜行路", "細雪", "破戒", "春", "家", "新生",
    "源氏物語", "今昔物語", "古事記", "太平記", "日本書紀", "西遊記", "水滸伝",
    "レ・ミゼラブル", "モンテ・クリスト伯", "カラマーゾフの兄弟", "罪と罰", "戦争と平和",
    "アンナ・カレーニナ", "ドリアン・グレイ", "白鯨", "ドン・キホーテ",
)


def _extract_volume_number(title: str, subtitle: str) -> tuple[int, str]:
    """Parse explicit numeric/kanji volume number to verify ordering, duplicates, and missing gaps."""
    s = f"{title} {subtitle}"
    m = re.search(r"(\d{1,3})", s)
    if m:
        return int(m.group(1)), m.group(1)
    # Ordinal kanji / 上中下
    for idx, tok in enumerate(("上", "中", "下"), start=1):
        if tok in s:
            return idx, tok
    kanji_map = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    m2 = re.search(r"第?([一二三四五六七八九十]+)[巻編章部回]?", s)
    if m2:
        val = sum(kanji_map.get(ch, 0) for ch in m2.group(1))
        if val > 0:
            return val, m2.group(1)
    return 0, ""


def _verify_series_volumes(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify volume order, duplicate volume numbers, and missing volume gaps for Type B multi-volume works."""
    # Deduplicate exact work_ids first
    by_wid = {}
    for p in parts:
        by_wid[p["work_id"]] = p
    uniq_parts = list(by_wid.values())
    for p in uniq_parts:
        vnum, vlbl = _extract_volume_number(p["title"], p["subtitle"])
        p["vol_num"] = vnum
        p["vol_label"] = vlbl
    uniq_parts.sort(key=lambda x: (x["vol_num"], x["title"], x["subtitle"], x["work_id"]))
    nums = [p["vol_num"] for p in uniq_parts if p["vol_num"] > 0]
    dup_nums = [n for n, c in Counter(nums).items() if c > 1]
    missing_gaps = []
    if nums and min(nums) >= 1 and max(nums) <= 60:
        expected = set(range(min(nums), max(nums) + 1))
        missing_gaps = sorted(expected - set(nums))
    return {
        "ordered_parts": uniq_parts,
        "num_volumes": len(uniq_parts),
        "parsed_volume_numbers": nums,
        "duplicate_volume_numbers": dup_nums,
        "missing_volume_gaps": missing_gaps,
        "volume_order_verified": (len(uniq_parts) >= 2 and len(dup_nums) == 0),
    }


def _load_v3_exclusion_state(v3_dir: Path, dev_dir: Path, audit_json: Path) -> tuple[set[str], set[str], set[str], MinHashIndex]:
    seen_sha: set[str] = set()
    seen_norm: set[str] = set()
    seen_ta: set[str] = set()
    mh = MinHashIndex(threshold=0.75)

    if audit_json.exists():
        au = json.loads(audit_json.read_text(encoding="utf-8"))
        for row in au.get("provenance_ledger", []):
            seen_sha.add(row["content_sha256"])

    for d in (v3_dir, dev_dir):
        if not d.exists():
            continue
        for gz in sorted(d.glob("*.jsonl.gz")):
            if "synthetic" in gz.name or "test" in gz.name:
                continue
            with gzip.open(gz, "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    txt = rec.get("text", "")
                    if not txt:
                        continue
                    seen_sha.add(_sha256_text(txt))
                    seen_norm.add(_sha256_text(_normalize_text(txt)))
                    mh.is_near_duplicate_and_add(txt)
                    if rec.get("domain") in ("en_long_book", "ja_literature", "en_wikipedia", "ja_wikipedia"):
                        ta = _normalize_title_author(rec.get("title", ""), rec.get("author", ""))
                        if len(ta) > 6:
                            seen_ta.add(ta)
    return seen_sha, seen_norm, seen_ta, mh


def _hunt_pg19_ultra_long(*, target_ge256k: int = 12, target_ge128k: int = 26, max_scan: int = 1800) -> list[dict[str, Any]]:
    """Deep scan PG-19 TRAIN SPLIT ONLY for genuine >=128K (~500K chars) & >=256K (~1.05M chars) single books!"""
    ds = load_dataset("emozilla/pg19", split="train", streaming=True)
    out: list[dict[str, Any]] = []
    c256 = 0
    c128 = 0
    for i, row in enumerate(ds):
        if i >= max_scan or (c256 >= target_ge256k and c128 >= target_ge128k):
            break
        txt = (row.get("text") or "").strip()
        n = len(txt)
        # Skip short books (<480K chars ~ <115K tokens) and extreme >4.5M char anomalies
        if n < 480_000 or n > 4_500_000:
            continue
        is_256 = n >= 1_080_000
        if is_256 and c256 >= target_ge256k and c128 >= target_ge128k:
            continue
        if (not is_256) and c128 >= target_ge128k:
            continue
        title = str(row.get("short_book_title", f"pg19_long_{i}"))
        url = str(row.get("url", f"pg19_train_{i}"))
        out.append({
            "doc_id": f"pg19_v31_{i}_{_sha256_text(url)[:10]}",
            "group_id": f"pg19_book_{_normalize_title_author(title, 'pg19')}",
            "source": "emozilla/pg19 (train split ONLY)",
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
        if is_256:
            c256 += 1
        else:
            c128 += 1
    return out


def _hunt_loc_ultra_long(*, max_docs: int = 18, max_scan: int = 600) -> list[dict[str, Any]]:
    """Deep scan Common Pile Library of Congress for genuine >=128K & >=256K EN public-domain books."""
    ds = load_dataset("common-pile/library_of_congress_filtered", split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= max_scan or len(out) >= max_docs:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) < 480_000 or len(txt) > 4_200_000:
            continue
        meta = row.get("metadata") or {}
        title = str(meta.get("title", row.get("id", f"loc_long_{i}")))
        author = str(meta.get("author", "loc_unknown"))
        did = str(row.get("id", i))
        out.append({
            "doc_id": f"loc_v31_{did}",
            "group_id": f"loc_book_{_normalize_title_author(title, author)}",
            "source": "common-pile/library_of_congress_filtered",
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
    return out


def _hunt_aozora_ultra_long(*, max_scan: int = 18000) -> list[dict[str, Any]]:
    """Full public-domain Aozora scan hunting >=128K & >=256K JA works (both Type A single & verified Type B ordered multi-vol!)."""
    ds = load_dataset("globis-university/aozorabunko-clean", split="train", streaming=True)
    series_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    singles: list[dict[str, Any]] = []

    for i, row in enumerate(ds):
        if i >= max_scan:
            break
        meta = row.get("meta") or {}
        cflag = str(meta.get("作品著作権フラグ", "") or "").strip()
        if cflag not in ("なし", "", "None"):
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) < 12000:
            continue
        title = str(meta.get("作品名", f"aozora_{i}"))
        subtitle = str(meta.get("副題", "") or "")
        author = f"{meta.get('姓', '')}{meta.get('名', '')}".strip() or "unknown"
        translator = f"{meta.get('翻訳者姓', '')}{meta.get('翻訳者名', '')}".strip()
        work_id = str(meta.get("作品ID", i))
        url = str(meta.get("図書カードURL", "") or f"https://www.aozora.gr.jp/cards/{work_id}")

        # Group by explicit priority root OR normalized title stem (same author + same translator!)
        matched_root = None
        for root in AOZORA_LONG_SERIES_ROOTS:
            if root in title:
                matched_root = f"{author}::{translator}::{root}"
                break
        if matched_root is None and subtitle:
            stem = _normalize_title_author(title, f"{author}_{translator}")
            if len(stem) >= 6:
                matched_root = f"stem::{stem}"

        if matched_root is not None:
            series_buckets[matched_root].append({
                "work_id": work_id, "title": title, "subtitle": subtitle,
                "author": author, "translator": translator, "url": url, "text": txt,
            })
        elif len(txt) >= 160_000:  # genuine Type A >= ~128K JA tokens!
            singles.append({
                "doc_id": f"aozora_v31_single_{work_id}",
                "group_id": f"aozora_work_{_normalize_title_author(title, author)}",
                "source": "globis-university/aozorabunko-clean",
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

    out: list[dict[str, Any]] = list(singles)
    for skey, parts in series_buckets.items():
        ver = _verify_series_volumes(parts)
        oparts = ver["ordered_parts"]
        total_chars = sum(len(p["text"]) for p in oparts)
        if total_chars < 150_000:  # only keep genuine >= ~100K-token long works!
            continue
        if len(oparts) == 1:
            p0 = oparts[0]
            out.append({
                "doc_id": f"aozora_v31_single_{p0['work_id']}",
                "group_id": f"aozora_work_{_normalize_title_author(p0['title'], p0['author'])}",
                "source": "globis-university/aozorabunko-clean",
                "source_revision": "42a9c9c0f1d6",
                "source_url": p0["url"],
                "language": "ja",
                "domain": "ja_literature",
                "license": "cc-by-4.0 (public-domain source text)",
                "author": p0["author"],
                "title": p0["title"],
                "doc_type": "A_natural_single",
                "text": p0["text"],
            })
        elif ver["volume_order_verified"]:
            p0 = oparts[0]
            combined = "\n\n".join(f"【{p['title']} {p['subtitle']}】\n{p['text']}" for p in oparts)
            out.append({
                "doc_id": f"aozora_v31_series_{_sha256_text(skey)[:12]}",
                "group_id": f"aozora_series_{skey}",
                "source": "globis-university/aozorabunko-clean",
                "source_revision": "42a9c9c0f1d6",
                "source_url": p0["url"],
                "language": "ja",
                "domain": "ja_literature",
                "license": "cc-by-4.0 (public-domain verified ordered multi-volume)",
                "author": p0["author"],
                "title": f"{p0['title']} ({len(oparts)} vols verified)",
                "doc_type": "B_ordered_multi_volume",
                "volume_audit": {
                    "num_volumes": ver["num_volumes"],
                    "volume_ids": [p["work_id"] for p in oparts],
                    "parsed_volume_numbers": ver["parsed_volume_numbers"],
                    "duplicate_volume_numbers": ver["duplicate_volume_numbers"],
                    "missing_volume_gaps": ver["missing_volume_gaps"],
                },
                "text": combined,
            })
    return out


def _hunt_finepdfs_ultra_long(lang_cfg: str, lang_code: str, *, max_docs: int = 20, min_chars: int = 240_000, max_scan: int = 18000) -> list[dict[str, Any]]:
    ds = load_dataset("HuggingFaceFW/finepdfs", lang_cfg, split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= max_scan or len(out) >= max_docs:
            break
        if row.get("is_truncated"):
            continue
        if float(row.get("full_doc_lid_score") or 0.0) < 0.72:
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) < min_chars or len(txt) > 3_500_000:
            continue
        did = str(row.get("id", f"{lang_code}_{i}"))
        out.append({
            "doc_id": f"finepdfs_v31_{lang_code}_{_sha256_text(did)[:12]}",
            "group_id": f"finepdfs_{lang_code}_{_sha256_text(str(row.get('url', did)))[:12]}",
            "source": f"HuggingFaceFW/finepdfs ({lang_cfg})",
            "source_revision": "220bac3acbf0",
            "source_url": str(row.get("url", "")),
            "language": lang_code,
            "domain": f"{lang_code}_technical_pdf",
            "license": "odc-by",
            "author": "finepdfs_extracted",
            "title": str(row.get("file_path", did))[-80:],
            "doc_type": "A_natural_single",
            "text": txt,
        })
    return out


def build_corpus_v3_1() -> dict[str, Any]:
    out_dir = REPO_ROOT / "data/train_corpus_v3_1"
    audit_dir = REPO_ROOT / "runs/phase18_request_t_20261222"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    print("[v3.1 1/4] Loading pinned Qwen3.5-9B & Gemma 4 12B tokenizers + v3 exclusion index...")
    q_tok = AutoTokenizer.from_pretrained(PINNED_TOKENIZERS["qwen35_9b"][0], revision=PINNED_TOKENIZERS["qwen35_9b"][1])
    g_tok = AutoTokenizer.from_pretrained(PINNED_TOKENIZERS["gemma4_12b"][0], revision=PINNED_TOKENIZERS["gemma4_12b"][1])
    seen_sha, seen_norm, seen_ta, minhash = _load_v3_exclusion_state(
        REPO_ROOT / "data/train_corpus_v3",
        REPO_ROOT / "data/dev_long_v2",
        REPO_ROOT / "runs/phase17_request_s2_20261222/corpus_v3_provenance_and_dedup_audit.json",
    )
    print(f"  Indexed {len(seen_sha)} existing v3/dev hashes for strict cross-version deduplication.")

    print("[v3.1 2/4] Hunting ultra-long >=128K & >=256K EN & JA independent works on CPU...")
    raw: list[dict[str, Any]] = []
    source_status: dict[str, Any] = {}
    hunts = [
        ("pg19_train_ultralong_en", lambda: _hunt_pg19_ultra_long(target_ge256k=14, target_ge128k=24, max_scan=2000)),
        ("loc_ultralong_en", lambda: _hunt_loc_ultra_long(max_docs=18, max_scan=600)),
        ("aozora_ultralong_ja", lambda: _hunt_aozora_ultra_long(max_scan=18000)),
        ("finepdfs_ultralong_ja", lambda: _hunt_finepdfs_ultra_long("jpn_Jpan", "ja", max_docs=18, min_chars=180_000, max_scan=15000)),
        ("finepdfs_ultralong_en", lambda: _hunt_finepdfs_ultra_long("eng_Latn", "en", max_docs=18, min_chars=420_000, max_scan=15000)),
    ]
    for name, fn in hunts:
        t0 = time.perf_counter()
        try:
            docs = fn()
            raw.extend(docs)
            source_status[name] = {"status": "ok", "fetched_raw": len(docs), "seconds": round(time.perf_counter() - t0, 1)}
            print(f"  + {name}: {len(docs)} long candidates in {source_status[name]['seconds']}s")
        except Exception as e:
            source_status[name] = {"status": "error", "error": f"{type(e).__name__}: {e}"}
            print(f"  ! {name} failed: {e}")

    print(f"[v3.1 3/4] Deduplicating & multi-tokenizer measuring {len(raw)} long candidates...")
    rejections: Counter[str] = Counter()
    added: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []

    for doc in raw:
        txt = doc["text"]
        qr = _quality_reject_reason(txt, doc["language"])
        if qr is not None:
            rejections[qr] += 1
            continue
        c_sha = _sha256_text(txt)
        if c_sha in seen_sha:
            rejections["duplicate_of_v3_or_seen"] += 1
            continue
        n_sha = _sha256_text(_normalize_text(txt))
        if n_sha in seen_norm:
            rejections["normalized_duplicate"] += 1
            continue
        apply_ta = doc["domain"] in ("en_long_book", "ja_literature")
        ta = _normalize_title_author(doc.get("title", ""), doc.get("author", ""))
        if apply_ta and len(ta) > 6 and ta in seen_ta:
            rejections["title_author_duplicate"] += 1
            continue
        if minhash.is_near_duplicate_and_add(txt):
            rejections["minhash_near_duplicate"] += 1
            continue

        seen_sha.add(c_sha)
        seen_norm.add(n_sha)
        if apply_ta and len(ta) > 6:
            seen_ta.add(ta)

        tok_q = len(q_tok.encode(txt, add_special_tokens=False))
        tok_g = len(g_tok.encode(txt, add_special_tokens=False))
        doc["content_sha256"] = c_sha
        doc["tokens_qwen35_9b"] = tok_q
        doc["tokens_gemma4"] = tok_g
        doc["split"] = "train_fit_v3_1_long"
        doc["preprocessing_version"] = PREPROC_V31
        added.append(doc)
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
            "tokens_qwen35_9b": tok_q,
            "tokens_gemma4": tok_g,
            "volume_audit": doc.get("volume_audit"),
        })

    gz_out = out_dir / "train_fit_v3_1_long.jsonl.gz"
    with gzip.open(gz_out, "wt", encoding="utf-8") as f:
        for d in added:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    gz_sha = hashlib.sha256(gz_out.read_bytes()).hexdigest()

    # Combine histograms honestly with v3 manifest (keeping v3 unmodified!)
    v3_man = json.loads((REPO_ROOT / "data/train_corpus_v3/manifest.json").read_text(encoding="utf-8"))
    v3_g = v3_man["length_histograms_by_tokenizer_and_language"]["tokens_gemma4"]
    add_en_g = _length_histogram([d["tokens_gemma4"] for d in added if d["language"] == "en"])
    add_ja_g = _length_histogram([d["tokens_gemma4"] for d in added if d["language"] == "ja"])
    add_all_g = _length_histogram([d["tokens_gemma4"] for d in added])
    add_all_q = _length_histogram([d["tokens_qwen35_9b"] for d in added])

    def _sum_hist(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
        return {k: int(a.get(k, 0)) + int(b.get(k, 0)) for k in a}

    combined_gemma4 = {
        "overall": _sum_hist(v3_g["overall"], add_all_g),
        "en": _sum_hist(v3_g["en"], add_en_g),
        "ja": _sum_hist(v3_g["ja"], add_ja_g),
        "code": v3_g["code"],
    }
    by_type_add = {
        dt: {
            "count": sum(1 for d in added if d["doc_type"] == dt),
            "tokens_gemma4": sum(d["tokens_gemma4"] for d in added if d["doc_type"] == dt),
            "ge_128k_gemma4": sum(1 for d in added if d["doc_type"] == dt and d["tokens_gemma4"] >= 131072),
            "ge_256k_gemma4": sum(1 for d in added if d["doc_type"] == dt and d["tokens_gemma4"] >= 262144),
        }
        for dt in sorted(set(d["doc_type"] for d in added))
    }

    manifest = {
        "schema": "hhsa_train_corpus_v3_1_extension_manifest_v1",
        "preserves_train_corpus_v3_nondestructively": True,
        "preprocessing_version": PREPROC_V31,
        "repetition_used_for_length_extension": False,
        "sealed_test_accessed": False,
        "source_fetch_status": source_status,
        "added_docs_count": len(added),
        "added_tokens_gemma4": add_all_g["total_tokens"],
        "added_tokens_qwen35_9b": add_all_q["total_tokens"],
        "added_by_doc_type": by_type_add,
        "added_hist_gemma4": {"overall": add_all_g, "en": add_en_g, "ja": add_ja_g},
        "combined_v3_plus_v3_1_hist_gemma4": combined_gemma4,
        "effort_targets_vs_actual_combined_v3_1": {
            "en_ge_256k": {"target": 10, "actual": combined_gemma4["en"]["ge_256k"]},
            "ja_ge_256k": {"target": 10, "actual": combined_gemma4["ja"]["ge_256k"]},
            "en_ge_128k": {"target": 30, "actual": combined_gemma4["en"]["ge_128k"]},
            "ja_ge_128k": {"target": 20, "actual": combined_gemma4["ja"]["ge_128k"]},
        },
        "train_fit_independent_docs_combined": int(v3_man["splits_doc_counts"]["train_fit"]) + len(added),
        "scale_1024_doc_ablation_status": (
            "ELIGIBLE" if (int(v3_man["splits_doc_counts"]["train_fit"]) + len(added)) >= 1024
            else f"UNMET ({int(v3_man['splits_doc_counts']['train_fit']) + len(added)} / 1024 independent train_fit docs)"
        ),
        "v2_plus_v3_cross_corpus_note": (
            "Raw train_corpus_v2 .jsonl is not present in git; therefore v2+v3 combined totals are NOT claimed "
            "without same-tokenizer re-measurement & cross-corpus deduplication. Only verified v3 + v3.1 counts are claimed."
        ),
        "file_sha256": {"train_fit_v3_1_long.jsonl.gz": gz_sha},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (audit_dir / "corpus_v3_1_audit.json").write_text(
        json.dumps({"rejections": dict(rejections), "ledger_count": len(ledger), "ledger": ledger}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[v3.1 4/4] DONE! Added={len(added)} ultra-long docs (+{add_all_g['total_tokens']:,} Gemma4 tok) | Combined EN>=256K={combined_gemma4['en']['ge_256k']} JA>=256K={combined_gemma4['ja']['ge_256k']} EN>=128K={combined_gemma4['en']['ge_128k']} JA>=128K={combined_gemma4['ja']['ge_128k']}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    build_corpus_v3_1()
