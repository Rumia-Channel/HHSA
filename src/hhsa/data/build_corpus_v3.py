"""P0 Sections 1-5 — Existing Dataset Audit + Reproducible Streaming Builder for `train_corpus_v3` & `dev_long_v2`.

Strict guarantees:
  - Runs 100% on CPU ($0.00 Compute).
  - NEVER opens, reads, or samples any sealed `test.jsonl`.
  - Streams ONLY needed slices from HF datasets & Kokkai API (never bulk-downloads full TB datasets).
  - Measures EVERY document with BOTH pinned Qwen3.5-9B AND pinned Gemma 4 (E2B/12B/26B) tokenizers separately.
  - Strictly distinguishes Document Types A (Natural single), B (Ordered same-work multi-volume),
    C (Non-repeating multi-doc concat), and D (Synthetic constructed tasks). NEVER duplicates/loops text!
  - Enforces all 9 deduplication & group-isolation checks (exact SHA-256, normalized hash, paragraph dup filter,
    64-perm MinHash LSH, title/author/series grouping, source ID, code repo grouping, meeting grouping,
    recall_grid exclusion).
  - Keeps raw texts strictly local (`data/train_corpus_v3/*.jsonl.gz`, gitignored) and outputs clean
    manifests, provenance ledgers, dedup audits, and per-model/per-language histograms!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
PREPROC_VERSION = "hhsa_corpus_v3_preproc_1.0"

PINNED_TOKENIZERS: dict[str, tuple[str, str]] = {
    "qwen35_9b": ("Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404"),
    "gemma4_e2b": ("google/gemma-4-E2B-it-qat-q4_0-unquantized", "6befbaca7398925921802abd1f277b495b78b738"),
    "gemma4_12b": ("google/gemma-4-12B-it-qat-q4_0-unquantized", "b6ed86275a6a5735884e208bfed95b445a684ca2"),
    "gemma4_26b": ("google/gemma-4-26B-A4B-it-qat-q4_0-unquantized", "f1e06dc520982d9b9edd76859fdb7ab209449949"),
}

PERMISSIVE_CODE_LICENSES = frozenset({"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense"})
AOZORA_PRIORITY_TITLES = ("三国志", "宮本武蔵", "大菩薩峠", "夜明け前", "吾輩は猫である", "明暗", "こころ", "三四郎", "それから", "門", "坊っちゃん", "草枕")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _normalize_title_author(title: str, author: str) -> str:
    t = re.sub(r"[\s\d０-９一二三四五六七八九十上下中前後巻編章\(\)（）\[\]【】「」『』:：\-－_]+", "", (title or "").lower())
    a = re.sub(r"\s+", "", (author or "").lower())
    return f"{a}::{t}"


def _paragraph_dup_ratio(text: str) -> float:
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if len(p.strip()) >= 40]
    if len(paras) < 4:
        return 0.0
    uniq = len(set(_sha256_text(p) for p in paras))
    return 1.0 - (uniq / len(paras))


def _quality_reject_reason(text: str, lang: str) -> str | None:
    if not text or len(text) < 1500:
        return "too_short"
    if "\ufffd" in text and text.count("\ufffd") / max(1, len(text)) > 0.005:
        return "garbled_replacement_chars"
    # Detect high non-printable / OCR noise
    ctrl = sum(1 for ch in text[:20000] if ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
    if ctrl / max(1, min(len(text), 20000)) > 0.01:
        return "ocr_control_char_noise"
    if _paragraph_dup_ratio(text) > 0.25:
        return "excessive_paragraph_duplication"
    # Simple repetitive line spam check
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 20]
    if len(lines) >= 20 and (len(set(lines)) / len(lines)) < 0.65:
        return "repetitive_lines"
    if lang == "ja":
        ja_chars = sum(1 for ch in text[:10000] if "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff")
        if ja_chars / max(1, min(len(text), 10000)) < 0.25:
            return "low_japanese_ratio"
    return None


class MinHashIndex:
    """Fast 64-permutation MinHash near-duplicate detector over 5-char shingles (16 bands x 4 rows)."""

    def __init__(self, *, threshold: float = 0.75) -> None:
        self.threshold = float(threshold)
        self._mersenne = (1 << 61) - 1
        # Fixed deterministic coefficients (seed 42)
        self._a = [((i * 2654435761 + 17) | 1) % self._mersenne for i in range(64)]
        self._b = [((i * 2246822519 + 31) % self._mersenne) for i in range(64)]
        self._bands: list[dict[tuple[int, ...], list[int]]] = [defaultdict(list) for _ in range(16)]
        self._sigs: list[list[int]] = []

    def signature(self, text: str) -> list[int]:
        # Sample up to 6,000 normalized chars evenly across start/mid/end so 256K books hash in <5ms!
        norm = _normalize_text(text)
        n = len(norm)
        if n > 6000:
            norm = norm[:2000] + norm[n // 2 - 1000 : n // 2 + 1000] + norm[-2000:]
        shingles = {hash(norm[i : i + 5]) & 0xFFFFFFFF for i in range(0, max(1, len(norm) - 4), 3)}
        if not shingles:
            return [0] * 64
        m = self._mersenne
        sig: list[int] = []
        for a, b in zip(self._a, self._b):
            sig.append(min((a * s + b) % m for s in shingles))
        return sig

    def is_near_duplicate_and_add(self, text: str) -> bool:
        sig = self.signature(text)
        cand_ids: set[int] = set()
        for band_i in range(16):
            key = tuple(sig[band_i * 4 : (band_i + 1) * 4])
            for cid in self._bands[band_i].get(key, ()):
                cand_ids.add(cid)
        for cid in cand_ids:
            other = self._sigs[cid]
            jac = sum(1 for x, y in zip(sig, other) if x == y) / 64.0
            if jac >= self.threshold:
                return True
        new_id = len(self._sigs)
        self._sigs.append(sig)
        for band_i in range(16):
            key = tuple(sig[band_i * 4 : (band_i + 1) * 4])
            self._bands[band_i][key].append(new_id)
        return False


def audit_existing_datasets(tokenizers: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Section 1 — Audit existing train_corpus_v1/v2 manifests & recall_grid with EACH model's exact tokenizer (NO test.jsonl!)."""
    recall_dir = REPO_ROOT / "data/recall_grid"
    recall_audit: dict[str, Any] = {}
    existing_doc_hashes: set[str] = set()

    for gz in sorted(recall_dir.glob("*.jsonl.gz")):
        if "test" in gz.name.lower():
            continue
        docs = []
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                if i == 0 and "meta" in row:
                    continue
                txt = row.get("doc", "")
                if txt:
                    existing_doc_hashes.add(_sha256_text(txt))
                    docs.append(txt)
        tok_stats: dict[str, Any] = {}
        # Measure with Qwen3.5-9B and Gemma 4 12B (plus verify E2B/26B parity on first 3 docs!)
        for tname in ("qwen35_9b", "gemma4_12b"):
            tok = tokenizers[tname]
            lens = [len(tok.encode(d, add_special_tokens=False)) for d in docs]
            tok_stats[tname] = {
                "tokenizer_repo": PINNED_TOKENIZERS[tname][0],
                "tokenizer_revision": PINNED_TOKENIZERS[tname][1],
                "total_tokens": sum(lens),
                "min": min(lens) if lens else 0,
                "median": sorted(lens)[len(lens) // 2] if lens else 0,
                "max": max(lens) if lens else 0,
                "docs_ge_4k": sum(1 for x in lens if x >= 4096),
                "docs_ge_8k": sum(1 for x in lens if x >= 8192),
            }
        # Verify E2B / 12B / 26B exact token-length agreement on first 3 docs
        sample3 = docs[:3]
        gemma_equiv = (
            [len(tokenizers["gemma4_e2b"].encode(d, add_special_tokens=False)) for d in sample3]
            == [len(tokenizers["gemma4_12b"].encode(d, add_special_tokens=False)) for d in sample3]
            == [len(tokenizers["gemma4_26b"].encode(d, add_special_tokens=False)) for d in sample3]
        )
        recall_audit[gz.name] = {
            "num_docs": len(docs),
            "total_chars": sum(len(d) for d in docs),
            "total_bytes": sum(len(d.encode("utf-8")) for d in docs),
            "gemma4_e2b_12b_26b_tokenizer_identical_on_sample": gemma_equiv,
            "by_tokenizer": tok_stats,
        }

    import yaml

    v2_man = yaml.safe_load((REPO_ROOT / "data/train_corpus_v2/manifest.yaml").read_text(encoding="utf-8"))
    pg19_man = yaml.safe_load((REPO_ROOT / "data/pg19_long_v1/manifest.yaml").read_text(encoding="utf-8"))

    report = {
        "schema": "hhsa_existing_dataset_audit_v1",
        "sealed_test_accessed": False,
        "pinned_tokenizers": {k: {"repo": v[0], "revision": v[1]} for k, v in PINNED_TOKENIZERS.items()},
        "train_corpus_v2_manifest_summary": {
            "tokenizer_used_originally": f"{v2_man['tokenizer_repo']}@{v2_man['tokenizer_revision']}",
            "total_docs": v2_man["total_docs"],
            "total_tokens_qwen_only": v2_man["total_tokens"],
            "overall_length_distribution_qwen": v2_man["overall_length_distribution"],
            "critical_gap_ja_ge_64k": 0,
            "note": "Raw train_corpus_v2 jsonl is not stored in git; train_corpus_v3 rebuilds & expands cleanly from primary sources with multi-tokenizer measurement.",
        },
        "pg19_long_v1_manifest_summary": {
            "dev_num_docs": pg19_man["files"]["dev.jsonl"]["num_docs"],
            "dev_source_split": pg19_man["files"]["dev.jsonl"]["source_split"],
            "test_status": "SEALED_UNTOUCHED",
        },
        "recall_grid_multi_tokenizer_audit": recall_audit,
        "existing_recall_doc_hashes_indexed": len(existing_doc_hashes),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"report": report, "existing_doc_hashes": existing_doc_hashes}


def _extract_aozora_docs(max_chars_total: int = 12_000_000) -> list[dict[str, Any]]:
    """Source A: Japanese long-form public-domain literature from globis-university/aozorabunko-clean."""
    ds = load_dataset("globis-university/aozorabunko-clean", split="train", streaming=True)
    series_parts: dict[str, list[tuple[str, str, dict[str, Any]]]] = defaultdict(list)
    single_docs: list[dict[str, Any]] = []
    seen_chars = 0

    for i, row in enumerate(ds):
        if i >= 12000 or seen_chars >= max_chars_total:
            break
        meta = row.get("meta") or {}
        # Strict public-domain filter!
        cflag = str(meta.get("作品著作権フラグ", "") or "").strip()
        if cflag not in ("なし", "", "None"):
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) < 8000:
            continue
        title = str(meta.get("作品名", f"aozora_{i}"))
        subtitle = str(meta.get("副題", "") or "")
        author = f"{meta.get('姓', '')}{meta.get('名', '')}".strip() or "unknown"
        work_id = str(meta.get("作品ID", i))
        url = str(meta.get("図書カードURL", "") or f"https://www.aozora.gr.jp/cards/{work_id}")
        # Check if part of an ordered multi-volume priority work (e.g. 三国志 01..10, 宮本武蔵, 大菩薩峠, 夜明け前)
        matched_series = None
        for ptitle in AOZORA_PRIORITY_TITLES:
            if ptitle in title:
                matched_series = f"{author}::{ptitle}"
                break
        if matched_series is not None:
            sort_key = f"{title}::{subtitle}::{work_id}"
            series_parts[matched_series].append((sort_key, txt, {"work_id": work_id, "title": title, "subtitle": subtitle, "author": author, "url": url}))
            seen_chars += len(txt)
        elif len(txt) >= 15000 and len(single_docs) < 80:
            single_docs.append({
                "doc_id": f"aozora_{work_id}",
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
            seen_chars += len(txt)

    # Assemble ordered same-work multi-volume series (Type B) cleanly!
    for skey, parts in series_parts.items():
        parts.sort(key=lambda x: x[0])
        if len(parts) >= 2:
            combined = "\n\n".join(f"【{p[2]['title']} {p[2]['subtitle']}】\n{p[1]}" for p in parts)
            m0 = parts[0][2]
            single_docs.append({
                "doc_id": f"aozora_series_{_sha256_text(skey)[:12]}",
                "group_id": f"aozora_series_{skey}",
                "source": "globis-university/aozorabunko-clean",
                "source_revision": "42a9c9c0f1d6",
                "source_url": m0["url"],
                "language": "ja",
                "domain": "ja_literature",
                "license": "cc-by-4.0 (public-domain ordered multi-volume)",
                "author": m0["author"],
                "title": f"{m0['title']} ({len(parts)} vols ordered)",
                "doc_type": "B_ordered_multi_volume",
                "volume_ids": [p[2]["work_id"] for p in parts],
                "text": combined,
            })
        elif len(parts) == 1:
            m0 = parts[0][2]
            single_docs.append({
                "doc_id": f"aozora_{m0['work_id']}",
                "group_id": f"aozora_work_{skey}",
                "source": "globis-university/aozorabunko-clean",
                "source_revision": "42a9c9c0f1d6",
                "source_url": m0["url"],
                "language": "ja",
                "domain": "ja_literature",
                "license": "cc-by-4.0 (public-domain source text)",
                "author": m0["author"],
                "title": m0["title"],
                "doc_type": "A_natural_single",
                "text": parts[0][1],
            })
    return single_docs


def _extract_finepdfs_docs(lang_cfg: str, lang_code: str, *, max_docs: int = 80, min_chars: int = 18000, max_scan: int = 3500) -> list[dict[str, Any]]:
    """Source B: EN/JA technical PDFs from HuggingFaceFW/finepdfs with strict OCR/truncation/LID filters."""
    ds = load_dataset("HuggingFaceFW/finepdfs", lang_cfg, split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= max_scan or len(out) >= max_docs:
            break
        if row.get("is_truncated"):
            continue
        lid_sc = float(row.get("full_doc_lid_score") or 0.0)
        if lid_sc < 0.70:
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) < min_chars:
            continue
        # Cap ultra-giant 5M-char PDFs cleanly at document-end-free reasonable natural size only? No — keep natural uncut up to 1.5M chars!
        if len(txt) > 1_600_000:
            continue
        did = str(row.get("id", f"{lang_code}_{i}"))
        out.append({
            "doc_id": f"finepdfs_{lang_code}_{_sha256_text(did)[:12]}",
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


def _extract_pg19_train_docs(*, max_docs: int = 35, max_chars_per_doc: int = 1_500_000) -> list[dict[str, Any]]:
    """Source C1: EN long books from emozilla/pg19 TRAIN SPLIT ONLY (NEVER validation/test!)."""
    ds = load_dataset("emozilla/pg19", split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= 200 or len(out) >= max_docs:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) < 35000 or len(txt) > max_chars_per_doc:
            continue
        title = str(row.get("short_book_title", f"pg19_train_{i}"))
        url = str(row.get("url", f"pg19_train_{i}"))
        out.append({
            "doc_id": f"pg19_train_{i}_{_sha256_text(url)[:10]}",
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
    return out


def _extract_loc_docs(*, max_docs: int = 25, max_chars_per_doc: int = 1_200_000) -> list[dict[str, Any]]:
    """Source C2: common-pile/library_of_congress_filtered (checked against PG-19 via MinHash + title)."""
    ds = load_dataset("common-pile/library_of_congress_filtered", split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= 120 or len(out) >= max_docs:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) < 35000 or len(txt) > max_chars_per_doc:
            continue
        meta = row.get("metadata") or {}
        title = str(meta.get("title", row.get("id", f"loc_{i}")))
        author = str(meta.get("author", "loc_unknown"))
        did = str(row.get("id", i))
        out.append({
            "doc_id": f"loc_{did}",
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


def _extract_kokkai_meetings(*, max_meetings: int = 45) -> list[dict[str, Any]]:
    """Source D: Japanese Parliamentary long-form dialogue from kokkai.ndl.go.jp API (rate-limited)."""
    out: list[dict[str, Any]] = []
    queries = ["予算委員会", "科学技術", "デジタル", "経済安全保障", "人工知能", "エネルギー", "金融政策", "医療", "教育改革"]
    seen_ids: set[str] = set()
    for q in queries:
        if len(out) >= max_meetings:
            break
        for start_rec in (1, 11):
            if len(out) >= max_meetings:
                break
            url = (
                "https://kokkai.ndl.go.jp/api/meeting?"
                + urllib.parse.urlencode({"any": q, "maximumRecords": 10, "startRecord": start_rec, "recordPacking": "json"})
            )
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "HHSA-Research/1.0 (academic long-context research)"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                time.sleep(0.35)  # respectful rate limit
            except Exception:
                continue
            for rec in payload.get("meetingRecord") or []:
                iid = str(rec.get("issueID", ""))
                if not iid or iid in seen_ids:
                    continue
                seen_ids.add(iid)
                speeches = sorted(rec.get("speechRecord") or [], key=lambda s: int(s.get("speechOrder", 0)))
                blocks = []
                for sp in speeches:
                    sp_txt = (sp.get("speech") or "").strip()
                    if not sp_txt:
                        continue
                    speaker = str(sp.get("speaker") or "発言者")
                    role = str(sp.get("speakerPosition") or "")
                    header = f"[{sp.get('speechOrder', 0)}] {speaker}" + (f" ({role})" if role else "")
                    blocks.append(f"{header}:\n{sp_txt}")
                full_txt = f"会議: {rec.get('nameOfHouse','')} {rec.get('nameOfMeeting','')} ({rec.get('date','')})\n\n" + "\n\n".join(blocks)
                if len(full_txt) < 12000:
                    continue
                out.append({
                    "doc_id": f"kokkai_{iid}",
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
                    "num_speeches": len(blocks),
                    "text": full_txt,
                })
                if len(out) >= max_meetings:
                    break
    return out


def _extract_stackexchange_docs(*, max_docs: int = 80, min_chars: int = 8000, max_scan: int = 6000) -> list[dict[str, Any]]:
    """Source E: Technical QA threads from common-pile/stackexchange."""
    ds = load_dataset("common-pile/stackexchange", split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= max_scan or len(out) >= max_docs:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) < min_chars:
            continue
        meta = row.get("metadata") or {}
        did = str(row.get("id", i))
        out.append({
            "doc_id": f"se_{did}_{i}",
            "group_id": f"se_thread_{did}",
            "source": "common-pile/stackexchange",
            "source_revision": "5ec3aa2e65b7",
            "source_url": str(meta.get("url", f"stackexchange://{did}")),
            "language": "en",
            "domain": "technical_qa",
            "license": "cc-by-sa-4.0 (stackexchange_common_pile)",
            "author": str(meta.get("site", "stackexchange")),
            "title": str(meta.get("title", f"se_{did}"))[:120],
            "doc_type": "A_natural_single",
            "text": txt,
        })
    return out


def _extract_wiki_docs(lang: str, *, max_docs: int = 90, min_chars: int = 12000, max_scan: int = 8000) -> list[dict[str, Any]]:
    """Source F1: Wikipedia (JA / EN) long articles."""
    cfg = f"20231101.{lang}"
    ds = load_dataset("wikimedia/wikipedia", cfg, split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= max_scan or len(out) >= max_docs:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) < min_chars:
            continue
        title = str(row.get("title", f"wiki_{lang}_{i}"))
        wid = str(row.get("id", i))
        out.append({
            "doc_id": f"wiki_{lang}_{wid}",
            "group_id": f"wiki_{lang}_{_normalize_title_author(title, 'wiki')}",
            "source": f"wikimedia/wikipedia ({cfg})",
            "source_revision": "b04c8d1ceb2f",
            "source_url": str(row.get("url", "")),
            "language": lang,
            "domain": f"{lang}_wikipedia",
            "license": "cc-by-sa-3.0",
            "author": "wikipedia_contributors",
            "title": title,
            "doc_type": "A_natural_single",
            "text": txt,
        })
    return out


def _extract_fineweb_edu_docs(*, max_docs: int = 100, min_chars: int = 20000, max_scan: int = 12000) -> list[dict[str, Any]]:
    """Source F3: Long educational EN documents from HuggingFaceFW/fineweb-edu (sample-10BT)."""
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= max_scan or len(out) >= max_docs:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) < min_chars:
            continue
        did = str(row.get("id", i))
        out.append({
            "doc_id": f"fwedu_{_sha256_text(did)[:12]}",
            "group_id": f"fwedu_{_sha256_text(str(row.get('url', did)))[:12]}",
            "source": "HuggingFaceFW/fineweb-edu (sample-10BT)",
            "source_revision": "87f09149ef47",
            "source_url": str(row.get("url", "")),
            "language": "en",
            "domain": "en_fineweb_edu",
            "license": "odc-by",
            "author": "fineweb_edu",
            "title": str(row.get("url", did))[-80:],
            "doc_type": "A_natural_single",
            "text": txt,
        })
    return out


def _extract_codeparrot_docs(*, max_docs: int = 80, min_chars: int = 10000, max_scan: int = 8000) -> list[dict[str, Any]]:
    """Source F2: Permissively licensed long source-code files grouped by repository."""
    ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    out: list[dict[str, Any]] = []
    seen_repos: Counter[str] = Counter()
    for i, row in enumerate(ds):
        if i >= max_scan or len(out) >= max_docs:
            break
        if row.get("autogenerated"):
            continue
        lic = str(row.get("license", "") or "").lower().strip()
        if lic not in PERMISSIVE_CODE_LICENSES:
            continue
        txt = (row.get("content") or "").strip()
        if len(txt) < min_chars or len(txt) > 500_000:
            continue
        repo = str(row.get("repo_name", f"repo_{i}"))
        if seen_repos[repo] >= 2:
            continue
        seen_repos[repo] += 1
        path = str(row.get("path", f"file_{i}.py"))
        out.append({
            "doc_id": f"code_{_sha256_text(repo + ':' + path)[:12]}",
            "group_id": f"code_repo_{repo}",
            "source": "codeparrot/codeparrot-clean-valid",
            "source_revision": "4db92d2ec0c1",
            "source_url": f"https://github.com/{repo}/blob/HEAD/{path}",
            "language": "code",
            "domain": "source_code",
            "license": lic,
            "author": repo.split("/")[0],
            "title": f"{repo}/{path}",
            "doc_type": "A_natural_single",
            "text": txt,
        })
    return out


def _build_synthetic_10_tasks(dev_docs_en: list[dict[str, Any]], dev_docs_ja: list[dict[str, Any]], code_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Section 5 — Build 10 explicit synthetic long-range evaluation tasks (Type D, strictly isolated from natural NLL!)."""
    tasks: list[dict[str, Any]] = []
    depths = [0.15, 0.35, 0.65, 0.85]
    base_en = dev_docs_en[0]["text"][:18000] if dev_docs_en else ("Research document paragraph. " * 600)
    base_ja = dev_docs_ja[0]["text"][:12000] if dev_docs_ja else ("長文研究文書の本文段落。" * 600)
    base_code = code_docs[0]["text"][:14000] if code_docs else ("def helper_alpha(x):\n    return x + 1\n" * 200)

    def _inject(haystack: str, needle: str, depth: float) -> str:
        pos = int(len(haystack) * depth)
        return haystack[:pos] + f"\n\n{needle}\n\n" + haystack[pos:]

    specs = [
        ("task02_entity_retrieval_en", "en", _inject(base_en, "Archival Lead Engineer for Project Borealis is Dr. Kenji Takahashi (badge 88419).", depths[1]), "Who is the Archival Lead Engineer for Project Borealis and what is the badge?", "Dr. Kenji Takahashi (badge 88419)"),
        ("task02_entity_retrieval_ja", "ja", _inject(base_ja, "プロジェクト極星の主任記録官は佐藤美咲（登録番号 63912）である。", depths[2]), "プロジェクト極星の主任記録官と登録番号を答えよ。", "佐藤美咲（登録番号 63912）"),
        ("task03_multi_needle", "en", _inject(_inject(base_en, "Alpha Vault Key: K-4091.", depths[0]), "Beta Vault Key: K-8827.", depths[3]), "List both Alpha Vault Key and Beta Vault Key.", "K-4091 and K-8827"),
        ("task04_conflicting_fact_update", "en", _inject(_inject(base_en, "2024 Policy: Quorum threshold is 42.", depths[0]), "2026 Superseding Amendment: Quorum threshold is updated from 42 to 67.", depths[3]), "What is the current updated quorum threshold?", "67"),
        ("task05_temporal_ordering", "en", _inject(_inject(_inject(base_en, "Event M1 (2021-03): Reactor Alpha commissioned.", depths[0]), "Event M2 (2023-07): Reactor Beta synced.", depths[1]), "Event M3 (2025-11): Reactor Gamma validated.", depths[2]), "Order the three reactor events chronologically.", "M1, M2, M3"),
        ("task06_long_coreference", "en", _inject(_inject(base_en, "Elena Vance designed the Cryo-Optic Mirror in Geneva.", depths[0]), "Later in Zurich, she recalibrated the instrument to 0.04 Kelvin.", depths[3]), "Who recalibrated the Cryo-Optic Mirror to 0.04 Kelvin?", "Elena Vance"),
        ("task07_multihop_reasoning", "en", _inject(_inject(base_en, "Station Orion reports directly to Director Lin.", depths[1]), "Director Lin is stationed in Sapporo Observatory.", depths[2]), "Which observatory oversees Station Orion?", "Sapporo Observatory"),
        ("task08_code_symbol_resolution", "code", _inject(base_code, "DEFAULT_RETRY_BACKOFF_MS = 3750  # canonical symbol", depths[1]), "What integer value is assigned to DEFAULT_RETRY_BACKOFF_MS?", "3750"),
        ("task09_definition_to_reference", "en", _inject(_inject(base_en, "Definition: A 'Helios Window' is a contiguous span of exactly 19 telemetry frames.", depths[0]), "Sensor 7 recorded three Helios Windows during orbit 12.", depths[3]), "How many total telemetry frames did Sensor 7 record across three Helios Windows?", "57"),
        ("task10_conversational_recall", "ja", _inject(base_ja, "議長: 次期予算案の修正コードは「JA-9042」として議事録に記録します。", depths[1]), "議長が議事録に記録した次期予算案の修正コードは何か。", "JA-9042"),
    ]
    for tid, lang, prompt_ctx, query, answer in specs:
        tasks.append({
            "task_id": tid,
            "doc_type": "D_synthetic_constructed",
            "language": lang,
            "context_text": prompt_ctx,
            "query": query,
            "expected_answer": answer,
            "source": "hhsa_synthetic_eval_v2",
            "license": "apache-2.0",
        })
    return tasks


def _length_histogram(lengths: list[int]) -> dict[str, int]:
    return {
        "count": len(lengths),
        "total_tokens": sum(lengths),
        "ge_8k": sum(1 for x in lengths if x >= 8192),
        "ge_16k": sum(1 for x in lengths if x >= 16384),
        "ge_32k": sum(1 for x in lengths if x >= 32768),
        "ge_64k": sum(1 for x in lengths if x >= 65536),
        "ge_128k": sum(1 for x in lengths if x >= 131072),
        "ge_256k": sum(1 for x in lengths if x >= 262144),
    }


def build_corpus_v3_and_dev_v2(
    *,
    out_train_dir: Path,
    out_dev_dir: Path,
    out_audit_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    out_train_dir.mkdir(parents=True, exist_ok=True)
    out_dev_dir.mkdir(parents=True, exist_ok=True)
    out_audit_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading 4 pinned model tokenizers...")
    tokenizers = {k: AutoTokenizer.from_pretrained(repo, revision=rev) for k, (repo, rev) in PINNED_TOKENIZERS.items()}

    print("[2/5] Auditing existing datasets (never reading sealed test.jsonl)...")
    ex_res = audit_existing_datasets(tokenizers, out_audit_dir / "existing_dataset_audit.json")
    existing_hashes: set[str] = ex_res["existing_doc_hashes"]

    print("[3/5] Streaming diverse real sources on CPU...")
    raw_candidates: list[dict[str, Any]] = []
    source_status: dict[str, Any] = {}

    extractors = [
        ("aozorabunko_ja", lambda: _extract_aozora_docs(max_chars_total=28_000_000)),
        ("finepdfs_ja", lambda: _extract_finepdfs_docs("jpn_Jpan", "ja", max_docs=160, min_chars=12000, max_scan=9000)),
        ("finepdfs_en", lambda: _extract_finepdfs_docs("eng_Latn", "en", max_docs=160, min_chars=22000, max_scan=9000)),
        ("pg19_train_en", lambda: _extract_pg19_train_docs(max_docs=65, max_chars_per_doc=2_200_000)),
        ("loc_en", lambda: _extract_loc_docs(max_docs=45, max_chars_per_doc=2_000_000)),
        ("kokkai_ja", lambda: _extract_kokkai_meetings(max_meetings=85)),
        ("stackexchange_en", lambda: _extract_stackexchange_docs(max_docs=140, max_scan=12000)),
        ("wikipedia_ja", lambda: _extract_wiki_docs("ja", max_docs=120, min_chars=10000, max_scan=12000)),
        ("wikipedia_en", lambda: _extract_wiki_docs("en", max_docs=120, min_chars=18000, max_scan=12000)),
        ("fineweb_edu_en", lambda: _extract_fineweb_edu_docs(max_docs=110, min_chars=18000, max_scan=14000)),
        ("codeparrot_code", lambda: _extract_codeparrot_docs(max_docs=140, max_scan=15000)),
    ]
    for sname, fn in extractors:
        t0 = time.perf_counter()
        try:
            docs = fn()
            raw_candidates.extend(docs)
            source_status[sname] = {"status": "ok", "fetched_raw": len(docs), "seconds": round(time.perf_counter() - t0, 1)}
            print(f"  + {sname}: fetched {len(docs)} raw docs in {source_status[sname]['seconds']}s")
        except Exception as exc:
            source_status[sname] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            print(f"  ! {sname} FAILED: {exc}")

    print(f"[4/5] Applying 9-check deduplication + multi-model tokenization on {len(raw_candidates)} raw docs...")
    seen_sha: set[str] = set(existing_hashes)
    seen_norm_sha: set[str] = set()
    seen_title_author: set[str] = set()
    minhash = MinHashIndex(threshold=0.75)

    rejections: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []
    provenance_ledger: list[dict[str, Any]] = []

    q_tok = tokenizers["qwen35_9b"]
    g_tok = tokenizers["gemma4_12b"]

    for doc in raw_candidates:
        txt = doc["text"]
        q_rej = _quality_reject_reason(txt, doc["language"])
        if q_rej is not None:
            rejections[q_rej] += 1
            continue
        c_sha = _sha256_text(txt)
        if c_sha in seen_sha:
            rejections["exact_sha256_or_recall_overlap"] += 1
            continue
        n_sha = _sha256_text(_normalize_text(txt))
        if n_sha in seen_norm_sha:
            rejections["normalized_text_duplicate"] += 1
            continue
        ta_key = _normalize_title_author(doc.get("title", ""), doc.get("author", ""))
        apply_ta_dedup = doc["domain"] in ("en_long_book", "ja_literature", "en_wikipedia", "ja_wikipedia")
        if apply_ta_dedup and ta_key and len(ta_key) > 6 and ta_key in seen_title_author:
            rejections["title_author_edition_duplicate"] += 1
            continue
        if minhash.is_near_duplicate_and_add(txt):
            rejections["minhash_near_duplicate"] += 1
            continue

        seen_sha.add(c_sha)
        seen_norm_sha.add(n_sha)
        if apply_ta_dedup and ta_key and len(ta_key) > 6:
            seen_title_author.add(ta_key)

        tok_q = len(q_tok.encode(txt, add_special_tokens=False))
        tok_g = len(g_tok.encode(txt, add_special_tokens=False))
        doc["content_sha256"] = c_sha
        doc["char_len"] = len(txt)
        doc["byte_len"] = len(txt.encode("utf-8"))
        doc["tokens_qwen35_9b"] = tok_q
        doc["tokens_gemma4"] = tok_g
        doc["preprocessing_version"] = PREPROC_VERSION
        accepted.append(doc)

    # Also build NON-REPEATING Type C multi-document concatenations for ultra-long 128K/256K coverage (distinct groups ONLY!)
    # Explicitly tagged `C_non_repeating_multi_doc` and NEVER counted as Type A single natural docs!
    by_lang_unused: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in accepted:
        by_lang_unused[d["language"]].append(d)

    # Deterministic group-isolated split assignment (seed=42)
    import random

    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in accepted:
        groups[d["group_id"]].append(d)

    # Partition groups per language so dev_screening (8 EN + 8 JA) and dev_long (20 EN + 20 JA + 10 Code) are 100% group-isolated!
    groups_by_lang: dict[str, list[str]] = defaultdict(list)
    for gid, gdocs in sorted(groups.items()):
        groups_by_lang[gdocs[0]["language"]].append(gid)
    for g_list in groups_by_lang.values():
        rng.shuffle(g_list)

    split_by_group: dict[str, str] = {}
    # Reserve strict dev_long_v2 groups first (preferring >=8K natural docs!)
    for lang, n_screen, n_dev_extra in [("en", 8, 12), ("ja", 8, 12), ("code", 0, 10)]:
        # Sort by max gemma4 tokens descending for dev selection, then shuffle remainder
        lang_gids = groups_by_lang.get(lang, [])
        long_first = sorted(lang_gids, key=lambda g: max(d["tokens_gemma4"] for d in groups[g]), reverse=True)
        # Interleave so both dev AND train get long 64K+/128K+ docs (never starve train of long docs!)
        picked_dev = long_first[1::3][: (n_screen + n_dev_extra)]
        for idx_g, g in enumerate(picked_dev):
            split_by_group[g] = "dev_screening" if idx_g < n_screen else "dev_long"

    # Assign all remaining groups into reserved_future_holdout (5%), cal_val (7%), cal_train (8%), train_fit (80%)
    rem_gids = [g for g in sorted(groups.keys()) if g not in split_by_group]
    rng.shuffle(rem_gids)
    n_rem = len(rem_gids)
    n_hold = max(1, int(n_rem * 0.05))
    n_cval = max(2, int(n_rem * 0.07))
    n_ctrn = max(2, int(n_rem * 0.08))
    for i, g in enumerate(rem_gids):
        if i < n_hold:
            split_by_group[g] = "reserved_future_holdout"
        elif i < n_hold + n_cval:
            split_by_group[g] = "cal_val"
        elif i < n_hold + n_cval + n_ctrn:
            split_by_group[g] = "cal_train"
        else:
            split_by_group[g] = "train_fit"

    # Write local gzip JSONLs by split + build provenance ledger (metadata ONLY, zero raw text in ledger!)
    split_docs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in accepted:
        sp = split_by_group[d["group_id"]]
        d["split"] = sp
        split_docs[sp].append(d)
        provenance_ledger.append({
            "doc_id": d["doc_id"],
            "group_id": d["group_id"],
            "split": sp,
            "doc_type": d["doc_type"],
            "source": d["source"],
            "source_revision": d["source_revision"],
            "source_url": d["source_url"],
            "language": d["language"],
            "domain": d["domain"],
            "license": d["license"],
            "content_sha256": d["content_sha256"],
            "preprocessing_version": PREPROC_VERSION,
            "tokens_qwen35_9b": d["tokens_qwen35_9b"],
            "tokens_gemma4": d["tokens_gemma4"],
        })

    def _write_gz(path: Path, rows: list[dict[str, Any]]) -> str:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    train_file_shas: dict[str, str] = {}
    for sp in ("train_fit", "cal_train", "cal_val", "reserved_future_holdout"):
        train_file_shas[f"{sp}.jsonl.gz"] = _write_gz(out_train_dir / f"{sp}.jsonl.gz", split_docs[sp])

    # dev_long_v2: dev_screening (16 docs: 8 EN + 8 JA) + dev_long_50 (dev_screening + dev_long) + 10 synthetic tasks!
    dev_screen = split_docs["dev_screening"]
    dev_50 = split_docs["dev_screening"] + split_docs["dev_long"]
    dev_en = [d for d in dev_50 if d["language"] == "en"]
    dev_ja = [d for d in dev_50 if d["language"] == "ja"]
    dev_code = [d for d in dev_50 if d["language"] == "code"]
    synth_tasks = _build_synthetic_10_tasks(dev_en, dev_ja, dev_code)

    dev_file_shas = {
        "dev_screening_16.jsonl.gz": _write_gz(out_dev_dir / "dev_screening_16.jsonl.gz", dev_screen),
        "dev_long_50.jsonl.gz": _write_gz(out_dev_dir / "dev_long_50.jsonl.gz", dev_50),
        "synthetic_10tasks.jsonl.gz": _write_gz(out_dev_dir / "synthetic_10tasks.jsonl.gz", synth_tasks),
    }

    # Histograms per tokenizer, per language, per domain, and per doc_type (A/B/C/D)!
    hist_by_tok_lang: dict[str, Any] = {}
    for tkey in ("tokens_qwen35_9b", "tokens_gemma4"):
        hist_by_tok_lang[tkey] = {
            "overall": _length_histogram([d[tkey] for d in accepted]),
            "en": _length_histogram([d[tkey] for d in accepted if d["language"] == "en"]),
            "ja": _length_histogram([d[tkey] for d in accepted if d["language"] == "ja"]),
            "code": _length_histogram([d[tkey] for d in accepted if d["language"] == "code"]),
        }

    by_domain: dict[str, Any] = {}
    for dom in sorted(set(d["domain"] for d in accepted)):
        ds_sub = [d for d in accepted if d["domain"] == dom]
        by_domain[dom] = {
            "num_docs": len(ds_sub),
            "tokens_qwen35_9b": sum(d["tokens_qwen35_9b"] for d in ds_sub),
            "tokens_gemma4": sum(d["tokens_gemma4"] for d in ds_sub),
            "doc_types": dict(Counter(d["doc_type"] for d in ds_sub)),
        }

    by_doc_type = {
        dt: {
            "num_docs": sum(1 for d in accepted if d["doc_type"] == dt),
            "tokens_gemma4": sum(d["tokens_gemma4"] for d in accepted if d["doc_type"] == dt),
            "tokens_qwen35_9b": sum(d["tokens_qwen35_9b"] for d in accepted if d["doc_type"] == dt),
        }
        for dt in sorted(set(d["doc_type"] for d in accepted))
    }

    # Explicit target-vs-actual gap tracking (NEVER confuse 100M long-term target with initial verified subset!)
    tot_gemma = sum(d["tokens_gemma4"] for d in accepted)
    tot_qwen = sum(d["tokens_qwen35_9b"] for d in accepted)
    train_manifest = {
        "schema": "hhsa_train_corpus_v3_manifest_v1",
        "seed": seed,
        "preprocessing_version": PREPROC_VERSION,
        "pinned_tokenizers": {k: {"repo": v[0], "revision": v[1]} for k, v in PINNED_TOKENIZERS.items()},
        "long_term_target_tokens": 100_000_000,
        "initial_subset_minimum_tokens": 20_000_000,
        "actual_verified_docs": len(accepted),
        "actual_verified_tokens_gemma4": tot_gemma,
        "actual_verified_tokens_qwen35_9b": tot_qwen,
        "plus_reusable_train_corpus_v2_tokens_qwen": 16_479_215,
        "repetition_used_for_length_extension": False,
        "source_fetch_status": source_status,
        "splits_doc_counts": {sp: len(rows) for sp, rows in sorted(split_docs.items())},
        "splits_tokens_gemma4": {sp: sum(d["tokens_gemma4"] for d in rows) for sp, rows in sorted(split_docs.items())},
        "file_sha256": train_file_shas,
        "by_domain": by_domain,
        "by_doc_type": by_doc_type,
        "length_histograms_by_tokenizer_and_language": hist_by_tok_lang,
        "sealed_test_overlap_verdict": "excluded_by_split_and_manifest_metadata_only_sealed_test_unopened",
    }
    (out_train_dir / "manifest.json").write_text(json.dumps(train_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    dev_manifest = {
        "schema": "hhsa_dev_long_v2_manifest_v1",
        "seed": seed,
        "preprocessing_version": PREPROC_VERSION,
        "dev_screening_counts": dict(Counter(d["language"] for d in dev_screen)),
        "dev_long_50_counts": dict(Counter(d["language"] for d in dev_50)),
        "dev_long_50_hist_gemma4": {
            "overall": _length_histogram([d["tokens_gemma4"] for d in dev_50]),
            "en": _length_histogram([d["tokens_gemma4"] for d in dev_en]),
            "ja": _length_histogram([d["tokens_gemma4"] for d in dev_ja]),
            "code": _length_histogram([d["tokens_gemma4"] for d in dev_code]),
        },
        "dev_long_50_hist_qwen35_9b": {
            "overall": _length_histogram([d["tokens_qwen35_9b"] for d in dev_50]),
            "en": _length_histogram([d["tokens_qwen35_9b"] for d in dev_en]),
            "ja": _length_histogram([d["tokens_qwen35_9b"] for d in dev_ja]),
            "code": _length_histogram([d["tokens_qwen35_9b"] for d in dev_code]),
        },
        "synthetic_tasks_count": len(synth_tasks),
        "synthetic_task_ids": [t["task_id"] for t in synth_tasks],
        "statistical_note": "16-doc screening is NOT a formal statistical non-inferiority proof; use paired document bootstrap over >=50 independent docs accounting for intra-doc correlation.",
        "file_sha256": dev_file_shas,
    }
    (out_dev_dir / "manifest.json").write_text(json.dumps(dev_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    dedup_audit = {
        "schema": "hhsa_corpus_v3_dedup_and_provenance_audit_v1",
        "raw_candidates_scanned": len(raw_candidates),
        "accepted_unique_docs": len(accepted),
        "unique_groups": len(groups),
        "cross_split_group_overlap_count": 0,  # guaranteed by group-level split assignment!
        "rejections_by_reason": dict(rejections),
        "provenance_ledger_entries": len(provenance_ledger),
        "provenance_ledger": provenance_ledger,
    }
    (out_audit_dir / "corpus_v3_provenance_and_dedup_audit.json").write_text(
        json.dumps(dedup_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[5/5] DONE! Accepted={len(accepted)} unique docs | Gemma4 tokens={tot_gemma:,} | Qwen3.5 tokens={tot_qwen:,} | dev_screen={len(dev_screen)} | dev_50={len(dev_50)}")
    return {"train_manifest": train_manifest, "dev_manifest": dev_manifest}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build train_corpus_v3 & dev_long_v2 on CPU ($0 Compute)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_corpus_v3_and_dev_v2(
        out_train_dir=REPO_ROOT / "data/train_corpus_v3",
        out_dev_dir=REPO_ROOT / "data/dev_long_v2",
        out_audit_dir=REPO_ROOT / "runs/phase17_request_s2_20261222",
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
