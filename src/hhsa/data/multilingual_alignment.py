"""Recover the exact English source embedded by Rust Book Japanese translators.

Using today's English HEAD instead would pair different editions. Shared fenced
listings remain at their original positions; no program or include is executed.
"""

import re
from collections import Counter

from hhsa.data.code_repository_corpus import archive
from hhsa.data.document_family_dedup import sha

BOOK_REV = "5092e5395bf32a65b277c3b1cc1a81ba288c7d46"
FENCE = re.compile(r"^```[^\n]*\n.*?^```[ \t]*$", re.DOTALL | re.MULTILINE)
COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)
TERMS = {
    "ownership": "所有権",
    "borrow": "借用",
    "reference": "参照",
    "variable": "変数",
    "function": "関数",
    "trait": "トレイト",
    "type": "型",
    "struct": "構造体",
    "lifetime": "ライフタイム",
    "thread": "スレッド",
    "iterator": "イテレータ",
    "closure": "クロージャ",
    "pattern": "パターン",
    "module": "モジュール",
    "vector": "ベクタ",
    "compiler": "コンパイラ",
    "method": "メソッド",
}


def align(markdown):
    en = "\n\n".join(
        m.group(1).strip() if m.group(1) is not None else m.group()
        for m in re.finditer(
            COMMENT.pattern + "|" + FENCE.pattern, markdown, re.MULTILINE | re.DOTALL
        )
    )
    ja = COMMENT.sub("", markdown).strip()

    def headings(text):
        return re.findall("^(#+) ", text, re.MULTILINE)

    def numbers(text):
        return Counter(re.findall(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])", text))

    terms = {a: b for a, b in TERMS.items() if a in en.lower() and b in ja}
    checks = {
        "section_match": headings(en) == headings(ja) and bool(headings(en)),
        "code_match": FENCE.findall(en) == FENCE.findall(ja),
        "numbers_match": numbers(en) == numbers(ja),
        "terms": terms,
    }
    if not all(checks.values()):
        return None
    return {"en": en, "ja": ja}, checks


def parallel_rows():
    files, meta = archive("rust-lang-ja/book-ja", BOOK_REV, docs=True)
    for path, body in sorted(files.items()):
        if not path.startswith("src/ch"):
            continue
        result = align(body)
        if not result:
            continue
        pair, checks = result
        if min(map(len, pair.values())) < 1500:
            continue
        for language, text in pair.items():
            yield dict(
                **meta,
                text=text,
                language=language,
                source_family="rust_book",
                translation_family="rust-book",
                domain="technical",
                title=path,
                source_url=f"https://github.com/rust-lang-ja/book-ja/blob/{BOOK_REV}/{path}#{language}",
                pair_id=sha(path),
                alignment=checks,
            )


def terminology_tasks(row):
    if row["language"] != "ja" or row["split"] not in ("dev_long", "dev_screening"):
        return
    for term, answer in row["alignment"]["terms"].items():
        yield {
            "parent_document_ids": [row["doc_id"]],
            "group_id": row["group_id"],
            "pair_id": row["pair_id"],
            "question": f"この文書で使用する「{term}」の日本語訳は？",
            "answer": answer,
        }
