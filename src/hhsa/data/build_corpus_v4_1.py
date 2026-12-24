"""CPU-only v4.1 acquisition, conservative exclusions and family-stratified splits.

Run with python -m hhsa.data.build_corpus_v4_1. Archives are read as data only.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import re
import tarfile
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, datetime

from hhsa.data import code_repository_corpus as code
from hhsa.data.build_corpus_v4 import (
    AO,
    RATIOS,
    ROOT,
    SOURCE_ERRORS,
    count_batch,
    dump,
    fetch,
    manifest,
    summary,
    write_rows,
)
from hhsa.data.document_family_dedup import Index, canonical, family_key, rows, sha

OUT = ROOT / "train_corpus_v4_1"
DEV = ROOT / "dev_long_v4_1"
CAL = ROOT / "calibration_corpus_v4_1"
STAGE = OUT / "stage"
PATHS = {
    s: (CAL if s.startswith("cal_") else DEV if s.startswith("dev_") else OUT)
    / (("dev_long_v4_1" if s == "dev_long" else s) + ".jsonl.gz")
    for s in RATIOS
}
PG = [
    1400,
    98,
    766,
    1023,
    730,
    883,
    967,
    1342,
    158,
    161,
    105,
    141,
    121,
    145,
    550,
    6688,
    821,
    759,
    1661,
    2852,
    244,
    2097,
    1257,
    1184,
    1259,
    1258,
    2701,
    34970,
    2600,
    1399,
    7170,
    135,
    2610,
    1260,
    768,
    1322,
    84,
    345,
    219,
    120,
    1268,
    4300,
    3207,
    2814,
    174,
    74,
    76,
    3176,
    514,
    215,
    36,
    35,
    159,
    5230,
    55,
    863,
    1155,
    1727,
    6130,
    100,
    16328,
    203,
    25344,
    45,
    514,
    996,
    2554,
    28054,
    2638,
    430,
    103,
    5140,
    2500,
]
PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
TOPICS = [
    "machine learning",
    "natural language processing",
    "statistical methods",
    "data science",
    "deep learning",
    "time series",
    "artificial intelligence",
    "computer vision",
]


def staged(name, url):
    path = STAGE / name
    if not path.exists():
        path.write_bytes(fetch(url))
    return path


def pmc_ids():
    ids = {}
    for i, topic in enumerate(TOPICS):
        query = f'OPEN_ACCESS:Y AND LICENSE:cc-by AND TITLE_ABS:"{topic}" AND PUB_TYPE:review AND PUB_YEAR:2025'
        url = (
            PMC
            + "search?query="
            + urllib.parse.quote(query)
            + "&format=json&pageSize=65"
        )
        try:
            results = json.loads(staged(f"search{i}", url).read_bytes())["resultList"][
                "result"
            ]
        except SOURCE_ERRORS:
            yield f"search{i}", url
            continue
        for r in results:
            if r.get("pmcid"):
                ids[r["pmcid"]] = PMC + r["pmcid"] + "/fullTextXML"
    yield from ids.items()


def pg_ids():
    for n in dict.fromkeys(PG):
        yield f"pg{n}", f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt"


def acquire(items):
    def one(pair):
        name, url = pair
        try:
            staged(name, url)
        except SOURCE_ERRORS as e:
            print(name, str(e), flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, items))


def gov_ids():
    for y in range(7, 2, -1):
        for org, index in [
            (
                "mlit",
                f"https://www.mlit.go.jp/hakusyo/mlit/r0{y - 1}/hakusho/r0{y}/index.html",
            ),
            (
                "soumu",
                f"https://www.soumu.go.jp/johotsusintokei/whitepaper/ja/r0{y}/html/nb000000.html",
            ),
        ]:
            prefix = f"{org}{y}"
            try:
                body = staged(prefix, index).read_bytes().decode("ascii", "ignore")
            except SOURCE_ERRORS:
                yield prefix, index
                continue
            links = dict.fromkeys(
                re.findall('href="((?:html/)?n[d1-9][0-9a-z]+.html)"', body)
            )
            for link in links:
                yield (
                    prefix + "_" + link.split("/")[-1],
                    urllib.parse.urljoin(index, link),
                )


DOCS = {
    "mdn/content": ("mdn", "en", "files/en-us/web/"),
    "mdn/translated-content": ("mdn", "ja", "files/ja/web/"),
    "kubernetes/website": ("kubernetes", "both", "content/{lang}/docs/"),
    "js-primer/js-primer": ("js-primer", "ja", "source/"),
    "vuejs/docs": ("vue", "en", "src/"),
    "vuejs-translations/docs-ja": ("vue", "ja", "src/"),
    "reactjs/react.dev": ("react", "en", "src/content/"),
    "reactjs/ja.react.dev": ("react", "ja", "src/content/"),
    "rust-lang/reference": ("rust-reference", "en", "src/"),
    "rust-lang/nomicon": ("rust-nomicon", "en", "src/"),
}
REPOS = [
    "microsoft/TypeScript",
    "vitejs/vite",
    "webpack/webpack",
    "redis/redis-py",
    "sqlalchemy/sqlalchemy",
    "tiangolo/fastapi",
    "pola-rs/polars",
    "BurntSushi/ripgrep",
    "sharkdp/bat",
    "rustls/rustls",
    "apache/datafusion",
    "apache/flink",
    "apache/commons-math",
    "apache/lucene",
    "apache/pekko",
    "scikit-learn/scikit-learn",
    "dmlc/xgboost",
    "microsoft/LightGBM",
    "duckdb/duckdb",
    "apache/parquet-java",
]


def read_repo(repo, ref):
    path = staged(
        repo.replace("/", "_") + ".tgz",
        f"https://codeload.github.com/{repo}/tar.gz/{ref}",
    )
    sources = defaultdict(dict)
    licenses = {}
    with (
        gzip.open(path, "rb") as stream,
        tarfile.open(fileobj=stream, mode="r|", bufsize=65536) as tar,
    ):
        for entry in tar:
            if not entry.isfile() or entry.size > 400000:
                continue
            p = entry.name.partition("/")[2]
            if re.fullmatch(r"LICEN[SC]E[-.\w]*", p, re.IGNORECASE):
                licenses[p] = tar.extractfile(entry).read().decode("utf8", "replace")
                continue
            if entry.size < 650 or code.DENY.search(p):
                continue
            lang = "code"
            if repo in DOCS:
                _family, lang, prefix = DOCS[repo]
                if lang == "both":
                    lang = "ja" if p.startswith("content/ja/") else "en"
                if not p.startswith(prefix.format(lang=lang)) or not p.endswith(".md"):
                    continue
            elif p.split(".")[-1] not in code.EXT.keys() - {
                "md",
                "rst",
                "yaml",
                "toml",
            } or code.is_check(p):
                continue
            try:
                text = tar.extractfile(entry).read().decode("utf8")
            except UnicodeDecodeError:
                continue
            if (
                "\0" in text
                or code.SECRET.search(text)
                or max(map(len, text.splitlines()), default=0) > 1500
            ):
                continue
            if lang == "code" and re.search(
                r"auto[- ]?generated|generated (?:file|by)|do not edit|SPDX-License-Identifier: (?:[AL]?GPL|MPL)|GNU (?:Lesser )?General Public",
                text[:3000],
                re.IGNORECASE,
            ):
                continue
            if (
                lang == "ja"
                and len(re.findall("[ぁ-んァ-ヶ一-龥]", text)) < len(text) * 0.12
            ):
                continue
            sources[lang][p] = text
        rev = tar.pax_headers["comment"].strip()
    if not re.fullmatch("[a-f0-9]{40}", rev) or ref not in ("HEAD", rev):
        raise ValueError("revision mismatch")
    terms = {
        "CC-BY-SA-2.5": "creativecommons.org/licenses/by-sa/2.5",
        "CC-BY-4.0": "attribution 4.0 international",
        **code.LICENSES,
    }
    for lic, needle in terms.items():
        for name, body in sorted(licenses.items()):
            norm = " ".join(body.lower().split())
            if needle in norm:
                if (
                    lic == "BSD-3-Clause"
                    and "neither the name" not in norm
                    and "may not be used to endorse" not in norm
                ):
                    lic = "BSD-2-Clause"
                return sources, {
                    "author_or_repository": repo,
                    "source_revision": rev,
                    "license": lic,
                    "license_evidence": f"https://github.com/{repo}/blob/{rev}/{name}",
                    "license_sha256": sha(body),
                }
    raise ValueError("no approved root license")


def chunks(files, limit):
    batch = []
    size = 0
    seen = set()
    for path, text in sorted(files.items()):
        digest = sha(text)
        if digest in seen:
            continue
        seen.add(digest)
        batch.append((path, text))
        size += len(text)
        if size >= limit:
            yield batch
            batch = []
            size = 0
    if batch:
        yield batch


def technical(files, metadata, lang, family, base):
    for batch in chunks(files, 160000 if lang == "ja" else 320000):
        blocks = []
        bounds = []
        pos = 0
        for path, text in batch:
            header = f"\n# {path}\n\n"
            start = pos + len(header)
            pos = start + len(text)
            bounds.append(
                {
                    "file_id": sha(base + path),
                    "path": path,
                    "start": start,
                    "end": pos,
                    "sha256": sha(text),
                    "language": "text",
                }
            )
            blocks.extend((header, text))
        yield dict(
            **metadata,
            text="".join(blocks),
            source_url=base + batch[0][0],
            title=family + " " + lang + " " + batch[0][0],
            family="manual:" + family,
            language=lang,
            domain="technical",
            source_family=family,
            document_type="B_manual_sections",
            file_boundaries_where_applicable=bounds,
        )


def github(repo, ref):
    sources, metadata = read_repo(repo, ref)
    for lang, files in sorted(sources.items()):
        if lang == "code":
            for batch in chunks(files, 265000):
                yield code.bundle(batch, metadata)
        else:
            yield from technical(
                files,
                metadata,
                lang,
                DOCS[repo][0],
                f"https://github.com/{repo}/blob/{metadata['source_revision']}/",
            )


def stage_repos(refs):
    for repo in [*REPOS, *DOCS]:
        out = STAGE / (repo.replace("/", "_") + ".jsonl.gz")
        if out.exists():
            continue
        try:
            with gzip.open(out, "wt", compresslevel=1) as f:
                n = 0
                for row in github(repo, refs.get(repo, "HEAD")):
                    dump(f, row)
                    n += 1
            print(repo, n, flush=True)
        except SOURCE_ERRORS as exc:
            out.unlink(missing_ok=True)
            print(repo, str(exc), flush=True)


PRIOR = {
    "train_corpus_v3": ["train_fit", "cal_train", "cal_val", "reserved_future_holdout"],
    "train_corpus_v3_1": ["train_fit_v3_1_long"],
    "train_corpus_v4": ["train_fit", "reserved_future_holdout"],
    "calibration_corpus_v4": ["cal_train", "cal_val"],
    "dev_long_v2": ["dev_long_50", "dev_screening_16", "synthetic_10tasks"],
    "dev_long_v3": ["dev_long_v3"],
    "dev_long_v4": ["dev_long_v4", "dev_screening"],
}


def url_key(url):
    pg = re.search(r"gutenberg.org/(?:ebooks/|cache/epub/|files/)(\d+)", url)
    if pg:
        return "pg:" + pg[1]
    return re.sub(r"^https?://(www\.)?", "", url).rstrip("/")


def work_title(title):
    return canonical(re.split(r" by |[:;]", title, flags=re.IGNORECASE)[0], "")


def prior_index():
    index = Index()
    for folder, names in PRIOR.items():
        for name in names:
            path = ROOT / folder / (name + ".jsonl.gz")
            key = str(path.relative_to(ROOT))
            index.scanned[key] = 0
            for r in rows(path):
                text = r.get("text") or r.get("doc")
                if not isinstance(text, str) or not text:
                    continue
                index.scanned[key] += 1
                url = r.get("source_url") or ""
                index.urls.update([url, url_key(url)])
                title = r.get("title") or ""
                author = r.get("author_or_repository") or r.get("author") or ""
                index.works.add(canonical(title, author))
                if "gutenberg" in url:
                    index.works.add(work_title(title))
                group = r.get("group_id", "")
                index.parents.update(
                    [
                        group,
                        r.get("family"),
                        family_key(dict(r, title=title, author_or_repository=author)),
                    ]
                )
                if group.startswith("code_repo_"):
                    index.parents.add("repo:" + group[10:].casefold())
                index.check(r | {"text": text}, reference=True)
    return index


def exclude(index, r):
    if url_key(r["source_url"]) in index.urls:
        return "prior_url"
    if r["source_family"] == "gutenberg" and work_title(r["title"]) in index.works:
        return "prior_work"
    reason = index.check(r)
    if not reason:
        index.urls.update([r["source_url"], url_key(r["source_url"])])
        if r["source_family"] == "gutenberg":
            index.works.add(work_title(r["title"]))
    return reason


def books():
    for name, url in pg_ids():
        path = STAGE / name
        if not path.exists():
            yield "gutenberg", "unavailable"
            continue
        body = path.read_text(encoding="utf-8-sig")
        match = re.search(
            r"\*\*\* START OF [^\n]+\n(.*?)\*\*\* END OF ", body, re.DOTALL
        )
        title = re.search("Title: (.+)", body)
        author = re.search("Author: (.+)", body)
        if (
            not (title and author and match and "Language: English" in body[:4000])
            or "copyrighted" in body[:4000].lower()
        ):
            yield "gutenberg", "metadata_or_language"
            continue
        yield (
            "gutenberg",
            {
                "text": match[1].strip(),
                "title": title[1],
                "author_or_repository": author[1],
                "source_url": url,
                "language": "en",
                "domain": "literature",
                "source_family": "gutenberg",
                "source_revision": sha(body),
                "license": "Public domain (US)",
                "license_evidence": "https://www.gutenberg.org/ebooks/" + name[2:],
            },
        )


def essays():
    dataset = "https://huggingface.co/datasets/globis-university/aozorabunko-clean/"
    path = staged("ao.gz", dataset + f"resolve/{AO}/aozorabunko-dedupe-clean.jsonl.gz")
    pool = []
    for item in rows(path):
        m = item["meta"]
        if not re.match(r"NDC (?:91[0456]|[0123567]\d\d)", m["分類番号"]):
            continue
        if m["作品著作権フラグ"] != "なし" or m["人物著作権フラグ"] != "なし":
            yield "aozora", "rights"
            continue
        pool.append(
            {
                "text": item["text"],
                "title": m["作品名"],
                "author_or_repository": m["姓"] + m["名"],
                "source_url": m["図書カードURL"],
                "language": "ja",
                "domain": "nonfiction",
                "source_family": "aozora",
                "source_revision": AO,
                "license": "CC-BY-4.0",
                "license_evidence": dataset + "tree/" + AO,
                "ndc": m["分類番号"],
            }
        )
    yield from (("aozora", r) for r in sorted(pool, key=lambda r: -len(r["text"])))


def python_docs():
    for lang, suffix in [("ja", "ja"), ("en", "")]:
        base = "https://docs.python.org/" + ("ja/" if suffix else "") + "3/"
        url = base + "archives/python-3.15-docs-text.zip"
        path = staged("py" + suffix + ".zip", url)
        metadata = {
            "author_or_repository": "Python Software Foundation",
            "source_revision": hashlib.sha256(path.read_bytes()).hexdigest(),
            "license": "PSF-2.0",
            "license_evidence": base + "license.html",
        }
        files = {}
        with zipfile.ZipFile(path) as z:
            for p in z.namelist():
                if not re.search(
                    r"/(tutorial|library|reference|howto|c-api|faq|using|extending)/.+\.txt$",
                    p,
                ):
                    continue
                text = z.read(p).decode()
                if lang == "ja" and len(
                    re.findall("[ぁ-んァ-ヶ一-龥]", text)
                ) < 0.12 * len(text):
                    continue
                files[p] = text
        for r in technical(files, metadata, lang, "python-docs", url + "#"):
            yield "python-docs/" + lang, r


def repos():
    for repo in [*REPOS, *DOCS]:
        path = STAGE / (repo.replace("/", "_") + ".jsonl.gz")
        if not path.exists():
            yield repo, "archive_or_license_unavailable"
            continue
        for r in rows(path):
            yield repo, r


CAPS = {
    "literature": 23500000,
    "nonfiction": 6000000,
    "source_code": 1450000,
    "research": 16000000,
}


def process(stream, index, tag):
    counts = defaultdict(Counter)
    sizes = Counter()
    queue = []
    with (
        ProcessPoolExecutor(2) as pool,
        gzip.open(STAGE / (tag + ".gz"), "wt", compresslevel=1) as f,
    ):
        for src, r in stream:
            c = counts[src]
            c["candidates"] += 1
            if isinstance(r, str):
                c[r] += 1
                continue
            text = r["text"]
            k = src, r["language"]
            cap = CAPS.get(
                r["domain"],
                {
                    "mdn": 14000000 if r["language"] == "en" else 7700000,
                    "python-docs": 7000000 if r["language"] == "en" else 3500000,
                }.get(r["source_family"], 6000000),
            )
            if len(text) < 4500 or len(text) > 1650000:
                c["length"] += 1
                continue
            if sizes[k] >= cap:
                c["source_budget"] += 1
                continue
            r["group_id"] = "v41_family_" + sha(family_key(r))[:24]
            reason = exclude(index, r)
            if reason:
                c[reason] += 1
                continue
            c["accepted"] += 1
            sizes[k] += len(text)
            bounds = r.setdefault("file_boundaries_where_applicable", [])
            r.setdefault("document_type", "A_natural_single")
            r.update(
                doc_id="v41_" + r["raw_sha256"][:24],
                retrieval_timestamp=datetime.now(UTC).isoformat(),
                edition_or_commit=r["source_revision"],
                quality_flags=["utf8"],
                duplication_flags=[],
                parent_document_ids=[b["file_id"] for b in bounds],
                token_counts_by_model={},
                section_boundaries=[0]
                + [
                    m.start()
                    for m in re.finditer(
                        r"(?m)^(?:第[一二三四五六七八九十百千]+[章編部]|#{1,4} |CHAPTER |[一二三四五六七八九十]+$)",
                        text,
                    )
                    if m.start() > 0
                ],
            )
            queue.append(pool.submit(count_batch, [r]))
            if len(queue) >= 6:
                dump(f, queue.pop(0).result()[0])
            if c["accepted"] % 25 == 0:
                print(src, c, flush=True)
        for future in queue:
            dump(f, future.result()[0])
    (STAGE / (tag + ".json")).write_text(
        json.dumps({"counts": counts, "scanned": index.scanned})
    )
    print(tag, counts, flush=True)


def mlit_extra():
    for p in sorted(STAGE.glob("mlit*_*.html")):
        y = int(p.name[4])
        base = f"https://www.mlit.go.jp/hakusyo/mlit/r0{y - 1}/hakusho/r0{y}/html/"
        for link in re.findall(
            r'href="(n[12][0-9a-z]{6}\.html)"', p.read_text(errors="ignore")
        ):
            yield f"mlit{y}_" + link, base + link


def chapters():
    seen = set()
    for i in range(12):
        pending = {
            k: v for k, v in mlit_extra() if k not in seen and not (STAGE / k).exists()
        }
        if not pending:
            break
        seen.update(pending)
        print("MLIT linked chapters", len(pending), flush=True)
        acquire(pending.items())


def research():
    for name, url in pmc_ids():
        try:
            raw = (STAGE / name).read_bytes()
            article = ET.fromstring(raw)
        except SOURCE_ERRORS:
            yield "pmc", "unavailable_or_invalid"
            continue
        license_node = article.find(".//permissions/license")
        notice = (
            ET.tostring(license_node, encoding="unicode")
            if license_node is not None
            else ""
        )
        if not re.search(
            r"creativecommons.org/licenses/by/4\.0|Creative Commons Attribution (4\.0 International|License \(CC BY\)|License CC-BY 4\.0)",
            notice,
        ) or re.search(
            "NonCommercial|NoDerivatives|by-nc|by-nd", notice, re.IGNORECASE
        ):
            yield "pmc", "unverified_cc_by"
            continue
        title = (
            "".join(article.find(".//article-title").itertext())
            if article.find(".//article-title") is not None
            else ""
        )
        authors = ", ".join(
            " ".join(n.itertext())
            for n in article.findall(".//article-meta/contrib-group/contrib/name")
        )
        if (
            article.get("{http://www.w3.org/XML/1998/namespace}lang", "en") != "en"
            or not title
            or not authors
        ):
            yield "pmc", "language_or_metadata"
            continue
        if re.search(
            "microbial|virus|pathogen|genom|protein|vaccine|bacteri|synthesis of|virolog|pathogenic|antimicrobial",
            title,
            re.IGNORECASE,
        ):
            yield "pmc", "outside_topic"
            continue
        paragraphs = [
            "".join(p.itertext()).strip() for p in article.findall("./body//p")
        ]
        text = "\n".join(p for p in paragraphs if len(p) > 50)
        yield (
            "pmc",
            {
                "text": text,
                "title": title,
                "author_or_repository": authors,
                "language": "en",
                "domain": "research",
                "source_family": "pmc",
                "source_url": url,
                "source_revision": hashlib.sha256(raw).hexdigest(),
                "license": "CC-BY",
                "license_evidence": url + "#permissions",
                "license_note": " ".join(license_node.itertext()),
            },
        )


def white_papers(stats):
    seen = set()
    by_edition = defaultdict(dict)
    for key, url in sorted(dict([*gov_ids(), *mlit_extra()]).items(), reverse=True):
        edition = key.split("_")[0]
        tally = stats[edition]
        tally["links"] += 1
        path = STAGE / key
        if not path.exists():
            tally["unavailable"] += 1
            continue
        data = path.read_bytes()
        body = data.decode(
            "utf8" if b"utf-8" in data[:700].lower() else "cp932", "replace"
        )
        paragraphs = []
        for p in re.findall(r'<p class="(?:honbun|ind1)">(.*?)</p>', body, re.DOTALL):
            line = html.unescape(re.sub("<[^>]+>", "", p)).strip()
            if len(line) < 40 or "\ufffd" in line or sha(line) in seen:
                continue
            seen.add(sha(line))
            paragraphs.append(line)
        if not paragraphs:
            tally["no_new_prose"] += 1
            continue
        tally["pages_with_new_prose"] += 1
        by_edition[edition][url] = "\n".join(paragraphs)
    for edition, files in sorted(by_edition.items()):
        org = edition[:-1]
        author, terms = (
            ("総務省", "https://www.soumu.go.jp/menu_kyotsuu/policy/tyosaku.html")
            if org == "soumu"
            else ("国土交通省", "https://www.mlit.go.jp/link.html")
        )
        for i, batch in enumerate(chunks(files, 135000)):
            text = "\n\n".join(body for url, body in batch)
            urls = [url for url, body in batch]
            yield (
                org,
                {
                    "text": text,
                    "title": f"{author} 白書 令和{edition[-1]}年 {i + 1}",
                    "language": "ja",
                    "domain": "white_paper",
                    "source_family": org,
                    "family": "white-paper:" + org,
                    "author_or_repository": author,
                    "source_url": urls[0],
                    "section_urls": urls,
                    "source_revision": edition + ":" + sha(text),
                    "license": "PDL-1.0",
                    "license_evidence": terms,
                    "document_type": "B_white_paper_sections",
                },
            )


def references(index):
    from itertools import chain

    stats = defaultdict(Counter)
    process(chain(research(), white_papers(stats)), index, "references")
    (STAGE / "pages.json").write_text(json.dumps(stats))


TARGETS = {
    "en/literature": 5000000,
    "en/technical": 5000000,
    "en/research": 3000000,
    "ja/technical": 5000000,
    "ja/nonfiction": 3000000,
    "ja/white_paper": 3000000,
    "code/source_code": 5000000,
}


def source_id(r):
    src = r["source_family"]
    if src == "python-docs":
        return src + "/" + r["language"]
    return (
        r["author_or_repository"]
        if r["author_or_repository"] in [*REPOS, *DOCS]
        else src
    )


def review(r):
    if re.search("91[23]|766", r.get("ndc", "")):
        return "mixed_fiction_or_drama"
    if r["source_family"] == "gutenberg" and r["author_or_repository"] in (
        "Arthur Conan Doyle",
        "Alexandre Dumas",
    ):
        r["family"] = "series:" + r["author_or_repository"]
        r["group_id"] = "v41_family_" + sha(family_key(r))[:24]
    if r["language"] == "code":
        for file in r["file_boundaries_where_applicable"]:
            body = r["text"][file["start"] : file["end"]]
            spdx = re.findall(r"SPDX-License-Identifier:\s*([^\n]+)", body)
            if any(
                term.strip()
                not in {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"}
                for term in spdx
            ):
                return "unapproved_spdx"
            file["license"] = spdx[0].strip() if spdx else r["license"]
            file["license_basis"] = (
                "SPDX" if spdx else "repository_default_after_header_screen"
            )
    return None


def combine(index):
    """Recheck independently processed batches together in stable order."""
    counts = {}
    with gzip.open(STAGE / "combined.gz", "wt", compresslevel=1) as out:
        for tag in ["natural", "repo"]:
            counts.update(json.loads((STAGE / (tag + ".json")).read_text())["counts"])
            for row in rows(STAGE / (tag + ".gz")):
                reason = review(row) or exclude(index, row)
                if reason:
                    c = counts[source_id(row)]
                    c["accepted"] -= 1
                    c[reason] = c.get(reason, 0) + 1
                    continue
                row["doc_id"] = "v41_" + row["raw_sha256"][:24]
                dump(out, row)
    (STAGE / "combined.json").write_text(json.dumps(counts))
    print("combined", sum(c.get("accepted", 0) for c in counts.values()), flush=True)


def split_rows(records):
    """Manual translations stay together. Balance each remaining domain by token mass."""
    manual = {
        "python-docs": "dev_long",
        "vue": "cal_val",
        "rust-reference": "cal_train",
        "js-primer": "cal_train",
        "rust-nomicon": "dev_screening",
    }
    sizes = defaultdict(Counter)
    mapping = {}
    for r in records:
        key = r["group_id"]
        if r["domain"] == "technical":
            mapping[key] = manual.get(r["source_family"], "train_fit")
        else:
            sizes[r["language"], r["domain"]][key] += r["token_counts_by_model"][
                "gemma4"
            ]
    for (_, domain), groups in sizes.items():
        taken = Counter()
        ordered = groups.most_common()
        if len(groups) >= 12:
            # Hold out genuinely long examples, not merely leftover short groups.
            for split in ("cal_val", "dev_long"):
                i = 0 if domain == "research" else 2
                key, n = ordered.pop(i)
                mapping[key] = split
                taken[split] += n
        for key, n in ordered:
            split = min(RATIOS, key=lambda s: (2 * taken[s] + n) / RATIOS[s])
            mapping[key] = split
            taken[split] += n
    for i, r in enumerate(records):
        r["acceptance_order"] = i
        r["split"] = mapping[r["group_id"]]
        r.update({k + "_tokens": v for k, v in r["token_counts_by_model"].items()})


def annotate_subtree_terms(r):
    """Additional notices for selected subtrees in the inspected snapshots."""
    repo = r["author_or_repository"]
    for f in r["file_boundaries_where_applicable"]:
        p = f["path"]
        if repo == "vitejs/vite" and p.startswith("packages/create-vite/template-"):
            terms, notice = "CC0-1.0", "packages/create-vite/LICENSE"
        elif repo == "pola-rs/polars" and p.startswith("crates/polars-arrow/"):
            terms, notice = "MIT AND Apache-2.0", "crates/polars-arrow/LICENSE"
        else:
            continue
        f.update(
            license=terms,
            license_basis="subtree_notice",
            license_evidence=f"https://github.com/{repo}/blob/{r['source_revision']}/{notice}",
        )


def materialize():
    records = [
        r for tag in ("combined", "references") for r in rows(STAGE / (tag + ".gz"))
    ]
    summary_refs = json.loads((STAGE / "references.json").read_text())
    counts = json.loads((STAGE / "combined.json").read_text()) | summary_refs["counts"]
    split_rows(records)
    grouped = defaultdict(list)
    refs = {}
    for r in records:
        if r["language"] == "code":
            annotate_subtree_terms(r)
        grouped[source_id(r)].append(r)
        if source_id(r) in REPOS or source_id(r) in DOCS:
            refs[source_id(r)] = r["source_revision"]
    for name, c in counts.items():
        c.setdefault("accepted", 0)
        assert (
            c["accepted"] == len(grouped[name])
            and sum(c.values()) == 2 * c["candidates"]
        )
        c["rejected"] = c["candidates"] - c["accepted"]
    for folder in (OUT, CAL, DEV):
        folder.mkdir(exist_ok=True)
    splits = {s: [r for r in records if r["split"] == s] for s in PATHS}
    files = {
        str(path.relative_to(ROOT)): write_rows(path, splits[s])
        for s, path in PATHS.items()
    }
    for folder in (CAL, DEV):
        manifest(
            folder,
            files={k: v for k, v in files.items() if k.startswith(folder.name + "/")},
            splits={
                s: summary(splits[s]) for s, p in PATHS.items() if p.parent == folder
            },
        )
    from hhsa.data.hierarchical_sampler import HierarchicalSampler, fit_rows

    sampler = HierarchicalSampler(fit_rows(ROOT))
    info = summary(records)
    shortfalls = {
        domain: {
            model: max(0, goal - info["by_domain"][domain][model])
            for model in ("gemma4", "qwen35_9b")
        }
        for domain, goal in TARGETS.items()
    }
    manifest(
        OUT,
        **info,
        files=files,
        splits={s: summary(rs) for s, rs in splits.items()},
        source_counts=counts,
        sampler_reports={
            "fit_windows": sampler.sample(256)[1],
            "matched_pairs": sampler.sample(64, matched=True)[1],
        },
        source_summary={
            name: summary(rs)["tokens_and_docs"] for name, rs in grouped.items()
        },
        repository_commits=refs,
        split_target_token_fractions=RATIOS,
        exclusion_files_scanned=summary_refs["scanned"],
        domain_targets=TARGETS,
        shortfall_tokens=shortfalls,
        white_paper_pages=json.loads((STAGE / "pages.json").read_text()),
        limitations=[
            "Candidates are selected books, NDC-matched works, articles, manual/code batches and annual report sections, not entire upstream catalogs. Unavailable includes missing responses at acquisition cutoff.",
            "ENV and Rust Book families already represented in V4 were not reused. METI trade/energy HTML probes returned not-found pages. Standard Ebooks and the Rust edition guide were not sampled.",
            "Root license checks, file header screens and explicit SPDX overrides are not a legal audit. No images; white papers use body paragraphs only. Gutenberg public-domain assessment is US-specific.",
            "Prior comparison uses non-sealed text rows only. Work aliases, normalized paragraph and MinHash matches are heuristics, not proof of uniqueness.",
            "Target fractions are soft. Manual families are isolated across translations; both government series are kept intact. Context counts refer to full documents, not prompt budgets.",
        ],
    )
    print(json.dumps(info["by_domain"], indent=2))


def main():
    import shutil
    from itertools import chain

    STAGE.mkdir(parents=True, exist_ok=True)
    previous = OUT / "manifest.json"
    refs = (
        json.loads(previous.read_text())["repository_commits"]
        if previous.exists()
        else {}
    )
    acquire(pg_ids())
    acquire(pmc_ids())
    acquire(gov_ids())
    chapters()
    stage_repos(refs)
    process(chain(books(), essays(), python_docs()), prior_index(), "natural")
    process(repos(), prior_index(), "repo")
    index = prior_index()
    combine(index)
    references(index)
    materialize()
    shutil.rmtree(STAGE)


if __name__ == "__main__":
    main()
