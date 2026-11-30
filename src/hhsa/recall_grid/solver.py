"""Reference solver: verifies every generated item is answerable from the document text alone.

Ported from kuraneko1/qsa-indexer-forge scripts/recall_grid/recall_grid.py at pinned commit
9eb7192828ebc6234a892d718fc775b3df648596 (Apache-2.0). No code execution: the code-trace
solver pattern-matches the tiny generated grammar instead of eval().
"""

from __future__ import annotations

import re

from .core import VOCAB  # noqa: F401  (kept for symmetry with scoring)


def solve_code(doc: str, start: str) -> str:
    funcs = {}
    for m in re.finditer(r"^def (f_[0-9a-f]{8})\(\):\n((?:    .*\n?)+)", doc, re.M):
        if m.group(1) in funcs:
            raise ValueError(f"duplicate function {m.group(1)}")
        funcs[m.group(1)] = m.group(2).strip()

    def ev(name, depth=0):
        if depth > 16:
            raise ValueError("call depth")
        b = funcs[name]
        m = re.fullmatch(r"return '([0-9a-f]{8})'", b)
        if m:
            return m.group(1)
        m = re.fullmatch(r"return (f_[0-9a-f]{8})\(\)", b) or re.fullmatch(r"result = (f_[0-9a-f]{8})\(\)\n\s*return result", b)
        if m:
            return ev(m.group(1), depth + 1)
        m = re.fullmatch(
            r"options = \{'primary': (?:'([0-9a-f]{8})'|(f_[0-9a-f]{8})\(\)), 'fallback': '[0-9a-f]{8}'\}\n\s*return options\['primary'\]",
            b,
        )
        if m:
            return m.group(1) or ev(m.group(2), depth + 1)
        raise ValueError(f"unknown function form in {name}")

    return ev(start)


def solve(doc: str, it: dict):
    """Compute the ground-truth answer for one item from document text only."""
    t, a = it["type"], it["args"]
    if t in ("guid", "pointer"):
        nodes = {}
        for k, kind, v in re.findall(r"^\[node\] (node_[0-9a-f]{12}) (value|next)=(\S+)$", doc, re.M):
            if k in nodes:
                raise ValueError(f"duplicate node {k}")
            nodes[k] = (kind, v)
        k, hops = a["start"], 0
        while nodes[k][0] == "next":
            k = nodes[k][1]
            hops += 1
            if hops > 64:
                raise ValueError("pointer loop")
        return nodes[k][1]
    if t in ("ingredients", "quantities"):
        R = {}
        for rid, body in re.findall(r"^\[recipe\] (rcp_[0-9a-f]{6}) = (.*)$", doc, re.M):
            if rid in R:
                raise ValueError(f"duplicate recipe {rid}")
            R[rid] = [(int(x), y) for x, y in re.findall(r"(\d+) (?:batch(?:es)? of )?(\S+)", body)]
        tot: dict[str, int] = {}

        def ex(rid, m, depth=0):
            if depth > 16:
                raise ValueError("recipe depth")
            for x, y in R[rid]:
                if y in R:
                    ex(y, m * x, depth + 1)
                else:
                    tot[y] = tot.get(y, 0) + m * x

        ex(a["start"], 1)
        return sorted(tot) if t == "ingredients" else dict(sorted(tot.items()))
    if t == "revision":
        rs = [
            (int(r), v or None)
            for r, v in re.findall(
                rf"^\[rev\] {re.escape(a['start'])} rev (\d+) (?:value=([0-9a-f]{{8}})|deleted)$", doc, re.M
            )
        ]
        return max(rs)[1]
    if t == "join":
        tabs = {}
        for name, body in re.findall(r"^\[table (tbl_[0-9a-f]{5})\] key -> value\n((?:k_[0-9a-f]{6} -> k_[0-9a-f]{6}\n?)+)", doc, re.M):
            if name in tabs:
                raise ValueError(f"duplicate table {name}")
            tabs[name] = dict(re.findall(r"(k_[0-9a-f]{6}) -> (k_[0-9a-f]{6})", body))
        k = a["start"]
        for name in a["tables"]:
            k = tabs[name][k]
        return k
    if t == "code":
        return solve_code(doc, a["start"])
    if t == "binding":
        v = [
            h
            for x, h, s in re.findall(
                r"^\[binding\] (asset_[0-9a-f]{12}) -> (host-[0-9a-f]{6}) \((verified|unverified)\)$", doc, re.M
            )
            if x == a["start"] and s == "verified"
        ]
        if len(v) > 1:
            raise ValueError("two verified bindings")
        return v[0] if v else None
    raise ValueError(f"unknown task type {t}")


def check_dataset(documents: list[dict]) -> tuple[int, int, list[str]]:
    """Verify every item in generated documents is solvable from text alone.

    Returns (solved, total, problems); any mismatch or off-bin placement is a problem.
    """
    from .core import NBIN

    bad = n = 0
    problems: list[str] = []
    for h in documents:
        for it in h["items"]:
            n += 1
            try:
                got = solve(h["doc"], it)
            except Exception as e:  # noqa: BLE001 - report all solver failures
                got = f"error {e!r}"
            if got != it["want"]:
                bad += 1
                problems.append(f"MISMATCH {h['hid']} {it['id']} want={it['want']!r} got={got!r}")
            if it.get("evidence_spans"):
                # Reference semantics: every record START must land inside the item's depth bin
                # (multi-line record ends may extend past the bin edge; starts define depth).
                starts = [s[0] / max(1, len(h["doc"])) for s in it["evidence_spans"]]
                lo, hi = min(starts), max(starts)
                if lo < it["bin"] / NBIN - 0.02 or hi > (it["bin"] + 1) / NBIN + 0.02:
                    problems.append(f"off-bin {h['hid']} {it['id']} {lo:.3f}-{hi:.3f}")
    return n - bad, n, problems
