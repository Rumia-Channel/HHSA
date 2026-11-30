"""Automatic grader and failure classifier for recall-grid answers.

Ported from kuraneko1/qsa-indexer-forge scripts/recall_grid/recall_grid.py at pinned commit
9eb7192828ebc6234a892d718fc775b3df648596 (Apache-2.0).

Grading is exact: the answer line must hold exactly the right value (or null), the exact
ingredient set, or every ingredient with the right amount. Answers cut off at the token cap
count as wrong, handled by the caller passing finish_reason.
"""

from __future__ import annotations

import re

from .core import VSET

PAT = {
    "guid": r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    "pointer": r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    "revision": r"(?<![\w-])[0-9a-f]{8}(?![\w-])",
    "code": r"(?<![\w-])[0-9a-f]{8}(?![\w-])",
    "join": r"\bk_[0-9a-f]{6}\b",
    "binding": r"host-[0-9a-f]{6}",
}

KEYPAT = r"(?:node|item|asset|f|k|rcp)_[0-9a-f]+"


def answer_part(text: str) -> tuple[str, bool]:
    """Extract the answer portion: text after the last ANSWER: line, or the last line."""
    m = list(re.finditer(r"ANSWER\s*:", text, re.I))
    if m:
        return text[m[-1].end() :].strip(), True
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return (lines[-1].strip() if lines else ""), False


def ingr(x: str) -> str:
    """Normalize an ingredient mention: strip amounts/noise, singularize by vocabulary."""
    x = re.sub(r"\b\d+\b|\bx\b|\bunits?\b|\bof\b|[^a-z ]", " ", x.lower())
    x = " ".join(x.split())
    return x[:-1] if x.endswith("s") and x[:-1] in VSET else x


def score(it: dict, text: str) -> tuple[bool, float, str, bool]:
    """Returns (correct, partial credit, answer text, had an ANSWER line)."""
    ans, tagged = answer_part(text)
    a = ans.lower().replace("*", "").replace("`", "")
    t, want = it["type"], it["want"]
    if t in PAT:
        found = set(re.findall(PAT[t], a))
        ok = (bool(re.search(r"\bnull\b|\bnone\b", a)) and not found) if want is None else found == {want}
        return ok, float(ok), ans, tagged
    if t == "ingredients":
        got = {ingr(x) for x in re.split(r",|;|\n|\band\b", a)} - {""}
        w = set(want)
        return got == w, len(got & w) / len(got | w), ans, tagged
    got = {}
    for name, v in re.findall(r"([a-z][a-z ]*?)\s*[=:]\s*(\d+)", a):
        got[ingr(name)] = int(v)
    right = sum(got.get(k) == v for k, v in want.items())
    return got == want, right / max(len(want), len(got)), ans, tagged


# ================================================================ miss classification
def _edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def classify(r: dict, doc: str, item: dict) -> str | None:
    """Why an answer was wrong, checked against the document the model read."""
    if r["ok"]:
        return None
    if r.get("finish") == "length":
        return "cut off: listing records" if len(set(re.findall(KEYPAT, r["out"]))) >= 12 else "cut off: long working"
    t, a = r["type"], r["got"].lower().replace("*", "").replace("`", "")
    if t in ("ingredients", "quantities"):
        names = {ingr(x) for x in re.split(r",|;|\n|\band\b", re.sub(r"\s*[=:]\s*\d+", "", a))} - {""}
        return "wrong ingredient set" if names != set(r["want"]) else "right set, wrong amounts"
    found = set(re.findall(PAT[t], a))
    if r["want"] is None:
        return "value instead of null" if found else "no clear answer"
    if r["want"] not in found and any(
        0 < _edits(x, r["want"]) <= 2 for x in re.findall(r"[\w-]+", a) if abs(len(x) - len(r["want"])) <= 2
    ):
        return "right value, miscopied"
    if not found:
        if re.search(
            r"not (?:defined|found|present|listed|given|exist|in the)|does not (?:appear|exist)|no such|cannot be determined|undefined|no (?:record|entry|definition)",
            a,
        ):
            return "says it is not in the document"
        return "null instead of value" if re.search(r"\bnull\b|\bnone\b", a) else "no clear answer"
    if len(found) > 1:
        return "several values"
    v = found.pop()
    lines = [line for line in doc.splitlines() if v in line]
    if not lines:
        return "invented (not in document)"
    keys = set(re.findall(KEYPAT, " ".join(lines)))
    for blk in re.split(r"\n\n+", doc):
        if v in blk:
            keys |= set(re.findall(KEYPAT, blk.split("\n")[0]))
    asked = set(re.findall(KEYPAT, item["q"])) | {item["args"]["start"]}
    one_off = lambda x, y: len(x) == len(y) and sum(p != q for p, q in zip(x, y)) == 1  # noqa: E731
    if any(one_off(k, s) for k in keys for s in asked):
        return "decoy (key one character off)"
    return "value of another record"


def analysis(rows: list[dict], documents: dict[str, tuple[str, dict]]) -> dict:
    """Aggregate miss classes per task type. `documents` maps hid -> (doc, items by id)."""
    import collections

    by_type: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    examples: dict[str, list] = collections.defaultdict(list)
    for r in rows:
        if r["ok"] or r["hid"] not in documents:
            continue
        doc, items = documents[r["hid"]]
        c = classify(r, doc, items[r["id"]])
        by_type[r["type"]][c] += 1
        if len(examples[c]) < 4:
            examples[c].append({"L": r["L"], "id": r["id"], "case": r["case"], "want": r["want"], "got": r["got"][:120]})
    classes = sorted({c for v in by_type.values() for c in v}, key=lambda c: -sum(v[c] for v in by_type.values()))
    return {"classes": classes, "by_type": {t: dict(v) for t, v in by_type.items()}, "examples": dict(examples)}
