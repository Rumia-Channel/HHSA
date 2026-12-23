"""CPU sampling helpers: token positions address causal, zero-based queries."""

import random
import re
from bisect import bisect_right
from collections import defaultdict


def balanced(rows, count, seed=42, split="train_fit"):
    rng = random.Random(seed)
    buckets = {lang: [] for lang in ("ja", "en", "code")}
    for row in rows:
        if row["split"] == split:
            buckets[row["language"]].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    picked = []
    while len(picked) < count and any(buckets.values()):
        for bucket in buckets.values():
            if bucket and len(picked) < count:
                picked.append(bucket.pop())
    return picked


def dependency_edges(row, min_chars=1024):
    """Lexical candidates; matching identifiers do not imply dynamic dispatch."""
    text = row["text"]
    files = row.get("file_boundaries_where_applicable", [])
    if files:
        defined = {}
        for f in files:
            body = text[f["start"] : f["end"]]
            for m in re.finditer(r"\b([A-Za-z_]\w{3,})\s*\(", body):
                name = m[1]
                p = f["start"] + m.start()
                if re.search(
                    r"(?:def|func|fn|function|class)\s+$",
                    body[max(0, m.start() - 20) : m.start()],
                ):
                    defined[name] = (p, f["file_id"])
                elif name in defined:
                    origin, file_id = defined[name]
                    if file_id != f["file_id"] and p - origin >= min_chars:
                        yield origin, p, name
    else:
        occurrences = defaultdict(list)
        for m in re.finditer(r"\b[A-Z][a-zA-Z]{3,}\b|[ァ-ヶー]{3,}|[一-龯]{2,6}", text):
            occurrences[m[0]].append(m.start())
        for name, pos in occurrences.items():
            if 2 <= len(pos) <= 5 and pos[-1] - pos[0] >= min_chars:
                yield pos[0], pos[-1], name


def sampled_queries(row, offsets, num_sampled_queries=32, seed=42):
    if num_sampled_queries not in (32, 64, 128) or len(offsets) < num_sampled_queries:
        raise ValueError("invalid query count or context length")
    rng = random.Random(seed)
    starts = [p[0] for p in offsets]
    targets = {
        bisect_right(starts, q) - 1
        for _, q, _ in dependency_edges(row)
        if starts[0] <= q < offsets[-1][1]
    }
    selected = set(rng.sample(sorted(targets), min(len(targets), num_sampled_queries)))
    selected.update(
        rng.sample(
            sorted(set(range(len(starts))) - selected),
            num_sampled_queries - len(selected),
        )
    )
    return sorted(selected)
