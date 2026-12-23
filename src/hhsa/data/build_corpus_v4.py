"""CPU-only acquisition, family filtering and split materialization for corpus v4."""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import http.client
import json
import re
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from hhsa.data.document_family_dedup import VERDICT, Index, family_key, rows, sha

ROOT = Path(__file__).resolve().parents[3] / "data"
OUT = ROOT / "train_corpus_v4"
AO = "42a9c9c0f1d67e6a5554d9bea4201973dc9b049c"
EGOV = "https://laws.e-gov.go.jp/api/2/"


SOURCE_ERRORS = (
    OSError,
    http.client.HTTPException,
    tarfile.TarError,
    ValueError,
    LookupError,
    ET.ParseError,
)


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def laws():
    wanted = [
        "民法",
        "会社法",
        "民事訴訟法",
        "商法",
        "地方自治法",
        "労働基準法",
        "行政手続法",
        "所得税法",
        "法人税法",
        "刑法",
        "刑事訴訟法",
        "道路交通法",
        "建築基準法",
        "金融商品取引法",
        "銀行法",
        "保険業法",
        "消費税法",
        "国税通則法",
        "地方税法",
        "健康保険法",
        "国民年金法",
        "厚生年金保険法",
        "著作権法",
        "特許法",
        "破産法",
        "民事執行法",
        "航空法",
        "電気通信事業法",
        "公職選挙法",
        "学校教育法",
        "国家公務員法",
        "介護保険法",
        "都市計画法",
        "裁判所法",
        "農業協同組合法",
        "中小企業等協同組合法",
        "児童福祉法",
        "道路法",
        "医療法",
        "薬剤師法",
        "弁護士法",
        "行政不服審査法",
        "商業登記法",
        "不動産登記法",
        "生活保護法",
        "電波法",
        "労働安全衛生法",
        "放送法",
        "自衛隊法",
        "災害対策基本法",
        "出入国管理及び難民認定法",
        "預金保険法",
        "国税徴収法",
        "著作権等管理事業法",
        "信託法",
        "鉄道事業法",
        "雇用保険法",
        "消防法",
        "水道法",
        "漁業法",
        "土地改良法",
        "住民基本台帳法",
        "地方公務員法",
        "著作権法",
        "租税特別措置法",
        "関税法",
        "国民健康保険法",
        "会社更生法",
        "民事再生法",
        "社会福祉法",
        "裁判員の参加する刑事裁判に関する法律",
    ]
    for offset in (0, 1000, 2000):
        page = json.loads(fetch(EGOV + f"laws?law_type=Act&limit=1000&offset={offset}"))
        for law in page["laws"]:
            if law["revision_info"]["law_title"] in wanted:
                yield EGOV + "law_data/" + law["law_info"]["law_id"]


def law_lines(node):
    if isinstance(node, str):
        yield node
    elif node["tag"] not in ("SupplProvision", "TOC", "Rt"):
        for child in node["children"]:
            yield from law_lines(child)
        if node["tag"] not in ("Ruby", "Sub", "Sup", "Line"):
            yield "\n"


def government(url):
    body = fetch(url)
    if url.startswith(EGOV):
        data = json.loads(body)
        rev = data["revision_info"]
        text = re.sub(r"\n+", "\n", "".join(law_lines(data["law_full_text"]))).strip()
        yield {
            "text": text,
            "title": rev["law_title"],
            "language": "ja",
            "source_family": "egov",
            "domain": "law",
            "source_revision": rev["law_revision_id"],
            "source_url": url,
            "author_or_repository": "Japan",
            "license": "Japan Copyright Act Article 13(i)",
            "license_evidence": EGOV + "law_data/345AC0000000048",
            "family": "statute:" + url.rsplit("/", 1)[-1],
        }
    else:
        root = ET.fromstring(body)
        for i, part in enumerate(root.iter("PART")):
            text = "\n".join(
                " ".join("".join(e.itertext()).split())
                for e in part.iter()
                if e.tag in ("HD", "SECTNO", "SUBJECT", "P", "FP", "AUTH", "SOURCE")
            )
            if len(text) < 50000:
                continue
            yield {
                "text": text,
                "title": text.split("\n")[0],
                "language": "en",
                "source_family": "govinfo",
                "domain": "law",
                "source_revision": "CFR-2024:" + hashlib.sha256(body).hexdigest(),
                "source_url": url + f"#PART-{i}",
                "author_or_repository": "US Federal Register",
                "license": "US government work (17 USC 105)",
                "license_evidence": "https://www.govinfo.gov/help/cfr",
                "family": "CFR:" + url.split("/")[-2],
            }


def dump(f, row):
    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def stage(name, rows):
    count = 0
    path = OUT / (name + ".stage.gz")
    with gzip.open(path, "wt", compresslevel=1) as f:
        for row in rows:
            row["retrieval_timestamp"] = datetime.datetime.now(datetime.UTC).isoformat()
            dump(f, row)
            count += 1
    print(name, count, flush=True)


def acquire_gov():
    urls = [
        f"https://www.govinfo.gov/bulkdata/CFR/2024/title-{i}/CFR-2024-title{i}-vol1.xml"
        for i in range(1, 51)
    ]
    urls.extend(laws())

    def one(url):
        try:
            return list(government(url))
        except SOURCE_ERRORS as exc:
            print(url, repr(exc), flush=True)
            return []

    with ThreadPoolExecutor(4) as pool:
        stage("government", (d for batch in pool.map(one, urls) for d in batch))


def acquire_code(refs=None):
    from hhsa.data.code_repository_corpus import REPOS, repository

    def one(repo):
        try:
            rows = list(repository(repo, (refs or {}).get(repo, "HEAD")))
            print(repo, len(rows), sum(len(r["text"]) for r in rows), flush=True)
            return rows
        except SOURCE_ERRORS as exc:
            print(repo, repr(exc), flush=True)
            return []

    with ThreadPoolExecutor(3) as pool:
        stage(
            "github",
            (
                d
                for batch in pool.map(
                    one, [repo for repo in REPOS if refs is None or repo in refs]
                )
                for d in batch
            ),
        )


PINS = {
    "gemma4": (
        "google/gemma-4-12B-it-qat-q4_0-unquantized",
        "b6ed86275a6a5735884e208bfed95b445a684ca2",
    ),
    "qwen35_9b": ("Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404"),
}


def tokenizers():
    from tokenizers import Tokenizer

    cache = Path.home() / ".cache/huggingface/hub"
    return {
        k: Tokenizer.from_file(
            str(
                cache
                / ("models--" + repo.replace("/", "--"))
                / "snapshots"
                / rev
                / "tokenizer.json"
            )
        )
        for k, (repo, rev) in PINS.items()
    }


def literature():
    path = OUT / "aozora.jsonl.gz"
    if not path.exists():
        urllib.request.urlretrieve(
            f"https://huggingface.co/datasets/globis-university/aozorabunko-clean/resolve/{AO}/aozorabunko-dedupe-clean.jsonl.gz",
            path,
        )
    for item in rows(path):
        m = item["meta"]
        text = item["text"]
        if (
            m["作品著作権フラグ"] != "なし"
            or m["人物著作権フラグ"] != "なし"
            or len(text) < 45000
        ):
            continue
        if not m["分類番号"].startswith("NDC 91"):
            continue
        yield {
            "text": text,
            "title": m["作品名"],
            "language": "ja",
            "domain": "literature",
            "source_family": "aozora",
            "source_revision": AO,
            "source_url": m["図書カードURL"],
            "license": "CC-BY-4.0",
            "license_evidence": "https://huggingface.co/datasets/globis-university/aozorabunko-clean/tree/"
            + AO,
            "author_or_repository": m["姓"] + m["名"],
            "orthography": m["文字遣い種別"],
            "dialogue_count": text.count("「"),
            "retrieval_timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        }


def candidates(inputs):
    for name in inputs:
        if name == "aozora":
            yield from literature()
        else:
            yield from rows(OUT / (name + ".stage.gz"))


def count_batch(batch):
    for name, tokenizer in tokenizers_cached().items():
        for row in batch:
            row["token_counts_by_model"][name] = len(
                tokenizer.encode(row["text"], add_special_tokens=False)
            )
    return batch


tokenizers_cached = lru_cache()(tokenizers)


def filter_rows(inputs, tag="filtered", prior=(), workers=2):
    from concurrent.futures import ProcessPoolExecutor

    index = Index().scan(ROOT)
    for path in prior:
        for row in rows(OUT / (path + ".gz")):
            index.check(row, reference=True)
    print("indexed", index.scanned, flush=True)
    counts = defaultdict(Counter)
    size = Counter()
    queue = []
    limits = {"govinfo": 70_000_000, "aozora": 20_000_000, "github": 85_000_000}
    with (
        ProcessPoolExecutor(workers) as pool,
        gzip.open(OUT / (tag + ".gz"), "wt", compresslevel=1) as f,
    ):
        for row in candidates(inputs):
            src = row["source_family"]
            text = row["text"]
            c = counts[src]
            c["acquired"] += 1
            if src == "github":
                docs = sum(
                    x["end"] - x["start"]
                    for x in row["file_boundaries_where_applicable"]
                    if x["language"] in {"Markdown", "reStructuredText", "TOML", "YAML"}
                )
                if docs > len(text) * 0.45:
                    c["documentation_dominant"] += 1
                    continue
                if size[row["family"]] >= 3_200_000:
                    c["repository_cap"] += 1
                    continue
                size[row["family"]] += len(text)
            if (
                size[src] >= limits.get(src, 10**10)
                or len(text) > 1450000
                or len(text) < 1500
            ):
                c["outside_budget_or_length"] += 1
                continue
            row["group_id"] = "v4_family_" + sha(family_key(row))[:24]
            reason = index.check(row)
            if reason:
                c[reason] += 1
                continue
            c["accepted"] += 1
            size[src] += len(text)
            row.setdefault("document_type", "A_natural_single")
            row.setdefault("file_boundaries_where_applicable", [])
            row.update(
                edition_or_commit=row["source_revision"],
                quality_flags=["utf8"],
                duplication_flags=[],
                parent_document_ids=[
                    x["file_id"] for x in row["file_boundaries_where_applicable"]
                ],
                token_counts_by_model={},
                section_boundaries=[0]
                + [
                    m.start()
                    for m in re.finditer(
                        r"(?m)^(?:第[一二三四五六七八九十百千]+[章編部]|§ |#{1,4} |CHAPTER |[一二三四五六七八九十]+$)",
                        text,
                    )
                    if m.start() > 0
                ],
            )
            queue.append(pool.submit(count_batch, [row]))
            if len(queue) >= workers * 3:
                dump(f, queue.pop(0).result()[0])
            if c["accepted"] % 50 == 0:
                print(counts, size, flush=True)
        for future in queue:
            dump(f, future.result()[0])
    (OUT / (tag + ".json")).write_text(
        json.dumps({"counts": counts, "scanned": index.scanned}, indent=2)
    )


def supplements():
    import html

    from hhsa.data.multilingual_alignment import parallel_rows

    yield from parallel_rows()
    for i in (64317, 69087, 69130, 73108, 73340, 68283, 67138, 69858):
        url = f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"
        try:
            body = fetch(url).decode("utf-8-sig").replace("\r", "")
            if (
                "Language: English" not in body[:4000]
                or "copyrighted" in body[:4000].lower()
            ):
                continue
            text = (
                re.split(r"\*\*\* START OF [^\n]+", body)[1]
                .split("*** END OF ")[0]
                .strip()
            )
            if len(text) < 90000:
                continue
            title = re.search("Title: (.+)", body)[1]
            author = re.search("Author: (.+)", body)[1]
            yield {
                "text": text,
                "language": "en",
                "domain": "literature",
                "source_family": "gutenberg",
                "source_revision": sha(body),
                "title": title,
                "author_or_repository": author,
                "source_url": url,
                "license": "Public domain (US)",
                "license_evidence": f"https://www.gutenberg.org/ebooks/{i}",
            }
        except SOURCE_ERRORS as exc:
            print(url, repr(exc), flush=True)
    for i in range(1, 6):
        url = f"https://www.env.go.jp/policy/hakusyo/r06/html/hj2401010{i}.html"
        try:
            body = fetch(url).decode("utf8")
            text = "\n".join(
                html.unescape(re.sub("<[^>]*>", "", p))
                for p in re.findall("<p>(.*?)</p>", body, re.DOTALL)
            )
            yield {
                "text": text,
                "language": "ja",
                "domain": "white_paper",
                "family": "MOE:white-paper",
                "source_family": "env",
                "source_revision": sha(body),
                "title": re.search("<title>(.*?)</title>", body)[1],
                "author_or_repository": "環境省",
                "source_url": url,
                "license": "PDL-1.0",
                "license_evidence": "https://www.env.go.jp/mail.html",
            }
        except SOURCE_ERRORS as exc:
            print(url, repr(exc), flush=True)
    yield from pmc()


def pmc():
    base = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
    search = (
        base
        + "search?query=OPEN_ACCESS:y%20AND%20LICENSE:cc-by%20AND%20TITLE:%22climate%20change%22%20AND%20PUB_YEAR:2025&format=json&pageSize=12"
    )
    for article in json.loads(fetch(search))["resultList"]["result"]:
        if "pmcid" not in article:
            continue
        url = base + article["pmcid"] + "/fullTextXML"
        try:
            body = fetch(url)
            root = ET.fromstring(body)
            evidence = root.find(".//permissions/license")
            if evidence is None:
                continue
            license_url = evidence.get("{http://www.w3.org/1999/xlink}href", "")
            terms = " ".join(evidence.itertext())
            if (
                "creativecommons.org/licenses/by/4.0" not in license_url
                and not re.search(
                    r"Creative Commons Attribution (?:4[.]0 International |License [(]CC BY[)])",
                    terms,
                )
            ):
                continue
            text = "\n".join("".join(p.itertext()) for p in root.findall("./body//p"))
            if len(text) < 20000:
                continue
            yield {
                "text": text,
                "language": "en",
                "domain": "research",
                "source_family": "pmc",
                "source_revision": hashlib.sha256(body).hexdigest(),
                "title": article["title"],
                "author_or_repository": article["authorString"],
                "source_url": url,
                "license": "CC-BY",
                "license_evidence": url + "#permissions",
                "license_note": terms,
            }
        except SOURCE_ERRORS as exc:
            print(url, repr(exc), flush=True)


RATIOS = {
    "train_fit": 0.70,
    "cal_train": 0.08,
    "cal_val": 0.07,
    "dev_screening": 0.05,
    "dev_long": 0.07,
    "reserved_future_holdout": 0.03,
}
CAL = ROOT / "calibration_corpus_v4"
DEV = ROOT / "dev_long_v4"
CODE = ROOT / "code_long_v1"
GEN = ROOT / "multilingual_generation_v1"
PATHS = {
    s: (CAL if s.startswith("cal_") else DEV if s.startswith("dev_") else OUT)
    / (("dev_long_v4" if s == "dev_long" else s) + ".jsonl.gz")
    for s in RATIOS
}


def assign(records):
    """Balance Gemma token mass, never partition a group to fill a quota."""
    mapping = {}
    for lang in ["code", "en", "ja"]:
        sizes = Counter()
        taken = Counter()
        for r in records:
            if r["language"] != lang:
                continue
            key = r["group_id"]
            sizes[key] += r["token_counts_by_model"]["gemma4"]
            if (
                r["source_family"] == "rust_book"
                or r["author_or_repository"] in ("pytorch/vision", "triton-lang/triton")
                or r["title"] == "The Great Gatsby"
            ):
                mapping[key] = "dev_long"
        for key, n in sizes.items():
            if key in mapping:
                taken[mapping[key]] += n
        total = sum(sizes.values())
        for key, n in sizes.most_common():
            if key in mapping:
                continue
            # Incremental squared error scaled by target size.
            s = min(RATIOS, key=lambda s: (2 * taken[s] + n) / (RATIOS[s] * total))
            mapping[key] = s
            taken[s] += n
    for r in records:
        r["split"] = mapping[r["group_id"]]
        r["gemma4_tokens"] = r["token_counts_by_model"]["gemma4"]
        r["qwen35_9b_tokens"] = r["token_counts_by_model"]["qwen35_9b"]


def summary(records):
    counts = defaultdict(Counter)
    by_domain = defaultdict(Counter)
    types = Counter()
    repos = set()
    files = Counter()
    for r in records:
        model_counts = r["token_counts_by_model"]
        lang = r["language"]
        types.update(r.get("structural_types", []))
        if lang == "code":
            repos.add(r["author_or_repository"])
        files.update(x["language"] for x in r["file_boundaries_where_applicable"])
        for bucket in [
            counts[lang],
            counts["combined"],
            by_domain[lang + "/" + r["domain"]],
        ]:
            bucket.update(model_counts)
            bucket["docs"] += 1
            for name, n in list(model_counts.items()) + [
                ("both", min(model_counts.values()))
            ]:
                for k in (32, 64):
                    bucket[f"{name}_ge_{k}k"] += int(n >= k * 1024)
    return {
        "tokens_and_docs": counts,
        "by_domain": by_domain,
        "structural_types": types,
        "parent_repositories": len(repos),
        "file_languages": files,
        "groups": len({r["group_id"] for r in records}),
    }


def write_rows(path, records):
    import io

    count = 0
    with (
        gzip.GzipFile(str(path), "wb", mtime=0, compresslevel=3) as gz,
        io.TextIOWrapper(gz, encoding="utf-8") as f,
    ):
        for row in records:
            dump(f, row)
            count += 1
    return {"records": count, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def manifest(path, **info):
    record = dict(
        schema="hhsa_" + path.name + "_manifest_v1",
        sealed_test_accessed=False,
        sealed_test_overlap_verdict=VERDICT,
        pinned_tokenizers={k: {"repo": r, "revision": v} for k, (r, v) in PINS.items()},
        **info,
    )
    (path / "manifest.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def audits():
    from transformers import AutoTokenizer

    from hhsa.eval.long_document_generation import prompt_ids

    result = {}
    for name, (repo, rev) in PINS.items():
        path = (
            Path.home()
            / ".cache/huggingface/hub"
            / ("models--" + repo.replace("/", "--"))
            / "snapshots"
            / rev
        )
        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        result[name] = prompt_ids(tok, "Test. 名前は？", name == "gemma4")[1]
    return result


def evaluate(dev):
    from hhsa.data.multilingual_alignment import terminology_tasks
    from hhsa.eval import code_long_context as code
    from hhsa.eval import long_document_generation as gen

    parents = [r for r in dev if r["language"] == "code"]
    selected = sorted(parents, key=lambda r: -len(r["text"]))[:4]
    toks = tokenizers()
    selected_ids = {r["doc_id"] for r in selected}
    probes = [
        t
        for r in parents
        for t in code.tasks(r, toks if r["doc_id"] in selected_ids else {})
    ]
    files = {
        "code_long_v1.jsonl.gz": write_rows(CODE / "code_long_v1.jsonl.gz", parents),
        "tasks.jsonl.gz": write_rows(CODE / "tasks.jsonl.gz", probes),
    }
    manifest(
        CODE,
        files=files,
        task_counts=Counter(t["family"] for t in probes),
        construction_counts=Counter(t["construction"] for t in probes),
        distances=code.DISTANCES,
        distance_unit="intervening parent tokens, independently encoded per pinned tokenizer",
        **summary(parents),
    )
    texts = [r for r in dev if r["language"] != "code"]
    translations = [t for r in texts if r.get("pair_id") for t in terminology_tasks(r)]
    probes = [
        t
        for r in texts
        if min(r["token_counts_by_model"].values()) >= 32768
        for t in gen.tasks(r)
    ]
    files = {
        "tasks.jsonl.gz": write_rows(GEN / "tasks.jsonl.gz", probes),
        "terminology.jsonl.gz": write_rows(GEN / "terminology.jsonl.gz", translations),
    }
    manifest(
        GEN,
        files=files,
        task_counts=Counter(t["family"] for t in probes),
        parent_file="data/dev_long_v4/dev_long_v4.jsonl.gz",
        prompt_audit=audits(),
        construction="controlled overlays on held-out documents; terminology from aligned Rust Book",
    )


def materialize(tags=("filtered", "additional", "extras")):
    for d in (OUT, CAL, DEV, CODE, GEN):
        d.mkdir(exist_ok=True)
    records = []
    counts = {}
    hashes = set()
    refs = {}
    for tag in tags:
        status = json.loads((OUT / (tag + ".json")).read_text())
        counts.update(status["counts"])
        for r in rows(OUT / (tag + ".gz")):
            if r["normalized_sha256"] in hashes:
                raise ValueError("overlapping input")
            hashes.add(r["normalized_sha256"])
            records.append(r)
            if r["source_family"] == "github":
                refs[r["author_or_repository"]] = r["source_revision"]
    assign(records)
    splits = {s: [r for r in records if r["split"] == s] for s in RATIOS}
    files = {
        str(p.relative_to(ROOT)): write_rows(p, splits[s]) for s, p in PATHS.items()
    }
    for folder in (CAL, DEV):
        manifest(
            folder,
            files={k: v for k, v in files.items() if k.startswith(folder.name + "/")},
            splits={
                s: summary(splits[s]) for s, p in PATHS.items() if p.parent == folder
            },
        )
    info = summary(records)
    print(info["tokens_and_docs"], flush=True)
    for s in ("cal_val", "dev_long"):
        print(s, summary(splits[s])["tokens_and_docs"], flush=True)
    errors = {
        p.stem: [
            x
            for x in p.read_text().splitlines()
            if re.search(
                r"HTTPError|ValueError|IncompleteRead|TimeoutError|URLError", x
            )
        ]
        for p in OUT.glob("*.log")
    }
    manifest(
        OUT,
        **info,
        files=files,
        split_target_token_fractions=RATIOS,
        splits={s: summary(rs) for s, rs in splits.items()},
        exclusion_files_scanned=status["scanned"],
        source_counts=counts,
        source_errors={k: v for k, v in errors.items() if v},
        repository_commits=refs,
        source_summary={
            src: summary([r for r in records if r["source_family"] == src])[
                "tokens_and_docs"
            ]["combined"]
            for src in counts
            if any(r["source_family"] == src for r in records)
        },
        limitations=[
            "Aggregate-only manifests cannot verify per-document overlap for missing shards.",
            "MinHash, title and structural labels are heuristic, not a proof of uniqueness.",
            "Candidate counts start after source parser selection; tokens refer to accepted documents only.",
        ],
    )
    evaluate(splits["dev_long"])


def clean_staging():
    """Remove only intermediates owned by the v4 builder after a successful run."""
    for name in (
        "aozora.jsonl.gz",
        "github.stage.gz",
        "government.stage.gz",
        "supplements.stage.gz",
        "pmc.stage.gz",
        "filtered.gz",
        "additional.gz",
        "extras.gz",
        "filtered.json",
        "additional.json",
        "extras.json",
    ):
        (OUT / name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--step", choices=["acquire", "filter", "materialize", "all"], default="all"
    )
    parser.add_argument(
        "--revisions", type=Path, help="prior v4 manifest for repository commit pins"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.step in ("acquire", "all"):
        acquire_gov()
        acquire_code(
            json.loads(args.revisions.read_text())["repository_commits"]
            if args.revisions
            else None
        )
        stage("supplements", supplements())
    if args.step in ("filter", "all"):
        filter_rows(["government", "aozora"])
        filter_rows(["github"], "additional", ["filtered"])
        filter_rows(["supplements"], "extras", ["filtered", "additional"])
    if args.step in ("materialize", "all"):
        materialize()
        if args.step == "all":
            clean_staging()


if __name__ == "__main__":
    main()
