"""Recall-grid dataset assembly: plants item records into filler text with character-span evidence labels.

Ported from kuraneko1/qsa-indexer-forge scripts/recall_grid/recall_grid.py (cmd_gen) at pinned
commit 9eb7192828ebc6234a892d718fc775b3df648596 (Apache-2.0), with HHSA adaptations:

- evidence labels are half-open character spans on the final document (never token positions);
- filler excerpt selection depends on the generator seed (the reference derived it from document
  index and length only, making every seed produce the same excerpt - recorded upstream flaw);
- the same 240 items (8 types x 10 depth bins x 3 replicates) are planted at every length so
  columns differ only in length;
- record density is uniform across lengths: unasked look-alike records top every document up
  to `density` fraction of the document token budget (measured with the generation-time
  tokenizer, exact counts are recomputed per host at evaluation);
- bilingual question/instruction templates (en/ja).
"""

from __future__ import annotations

import bisect
import hashlib
import math
import random
import time

from .core import DENSITY, NBIN, OVERHEAD, REPS, TYPES, Keys, background, make_item


def load_filler_texts(texts: dict[str, str]) -> tuple[str, dict]:
    """Concatenate filler documents largest-first under '--- doc_id ---' headers.

    Returns (filler_text, provenance). Inputs must already be restricted to the intended split;
    this function never decides split membership itself.
    """
    parts = []
    order = sorted(texts.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    for doc_id, text in order:
        parts.append(f"\n--- {doc_id} ---\n{text}")
    filler = "".join(parts)
    provenance = {
        "doc_ids": [d for d, _ in order],
        "n_documents": len(order),
        "sha256": hashlib.sha256(filler.encode()).hexdigest(),
        "characters": len(filler),
    }
    return filler, provenance


def generate_grid(
    *,
    filler: str,
    lengths: list[int],
    seed: int,
    tok,
    density: float = DENSITY,
    lang: str = "en",
) -> tuple[dict, list[dict]]:
    """Generate one grid over the given filler text.

    `tok` provides count()/offsets() (estimate or exact tokenizer); it sizes the layout only.
    Returns (meta, documents). Each document: hid, doc, doc_tokens (generation tokenizer),
    items with id/type/bin/rep/case/q/fmt/want/args/evidence_spans/decoy_spans (character spans).
    """
    if lang not in ("en", "ja"):
        raise ValueError(f"unsupported lang {lang!r}")
    if not lengths or min(lengths) < 2048:
        raise ValueError("lengths must be >= 2048 for meaningful depth binning")
    if not 0.0 < density < 0.5:
        raise ValueError("density must be in (0, 0.5)")

    rng = random.Random(seed)
    K = Keys(rng)
    items = [make_item(t, b, r, rng, K, lang) for t in TYPES for b in range(NBIN) for r in range(REPS)]
    for it in items:
        it["btok"] = [tok.count("\n" + s + "\n\n") for s in it["blocks"]]
        it["dtok"] = [tok.count("\n" + s + "\n\n") for s in it["decoys"]]

    fo = [a for a, _ in tok.offsets(filler)]
    N = len(fo)
    total_rec = sum(sum(it["btok"]) + sum(it["dtok"]) for it in items)
    if N < max(lengths) * 1.2:
        raise ValueError(f"filler has {N} generation-tokens, need well over {max(lengths)}: add more filler")

    meta = {
        "format": "hhsa-recall-grid/1",
        "based_on": "kuraneko1/qsa-indexer-forge@9eb7192828ebc6234a892d718fc775b3df648596 scripts/recall_grid/recall_grid.py (Apache-2.0)",
        "seed": seed,
        "lengths": list(lengths),
        "bins": NBIN,
        "reps": REPS,
        "density": density,
        "lang": lang,
        "tokenizer": getattr(tok, "desc", "unknown"),
        "filler_sha256": hashlib.sha256(filler.encode()).hexdigest(),
        "filler_tokens": N,
        "created": time.strftime("%Y-%m-%d"),
    }

    documents: list[dict] = []
    for L in lengths:
        Ldoc = L - OVERHEAD
        H = max(1, math.ceil(total_rec / ((density - 0.01) * Ldoc)))
        groups, load = [[] for _ in range(H)], [0] * H
        for it in sorted(items, key=lambda it: (-sum(it["btok"]) - sum(it["dtok"]), it["id"])):
            h = min(range(H), key=lambda h: (load[h], len(groups[h]), h))
            groups[h].append(it)
            load[h] += sum(it["btok"]) + sum(it["dtok"])

        rl = random.Random(seed + L)
        for h, grp in enumerate(groups):
            rec_tok = sum(sum(it["btok"]) + sum(it["dtok"]) for it in grp)
            KB = Keys(rl)
            KB.used = set(K.used)
            bg, bg_tok = [], 0
            while rec_tok + bg_tok < density * Ldoc:
                blk = background(len(bg), rl, KB)
                bg.append((blk, tok.count("\n" + blk + "\n\n")))
                bg_tok += bg[-1][1]
            K.used |= KB.used
            F = Ldoc - rec_tok - bg_tok
            if F < 1024:
                raise ValueError(f"L={L}: filler window F={F} too small after records; increase length or lower density")
            # HHSA fix: the excerpt depends on the seed too, so distinct seeds produce distinct documents.
            s = (h * 104729 * 37 + L * 13 + seed * 7919) % (N - F - 2)
            c0 = filler.find("\n", fo[s]) + 1
            s = bisect.bisect_left(fo, c0)
            ce = fo[s + F] if s + F < N else len(filler)

            place = []
            for i, it in enumerate(grp):
                for j, blk in enumerate(it["blocks"]):
                    place.append((rl.uniform(it["bin"] / NBIN, (it["bin"] + 1) / NBIN), blk, i, "b", it["btok"][j]))
                for j, blk in enumerate(it["decoys"]):
                    place.append((rl.uniform(0, 1), blk, i, "d", it["dtok"][j]))
            for blk, bt in bg:
                place.append((rl.uniform(0, 1), blk, -1, "g", bt))
            rec_tok += bg_tok
            place.sort(key=lambda p: p[0])

            pieces, cum, prev_f, cprev, doc_len, spans = [], 0, 0, fo[s], 0, []
            for frac, blk, i, role, bt in place:
                # Placement must target the record's position IN THE FINAL DOCUMENT.
                # Reference formula frac*Ldoc - cum used filler budget directly and drifted
                # forward by the record share of the document (visible at <=4K lengths).
                # Correct inversion: record at final fraction frac sits after
                # frac*(F+rec_tok) characters/tokens of document, of which cum are records.
                f = max(prev_f, min(F, int(round(frac * (F + rec_tok) - cum))))
                c = fo[s + f] if s + f < N else ce
                # HHSA change: no newline alignment of the insertion point. The record wrapper
                # ("\n"+blk) already starts the record on its own line, and Wikipedia-style
                # filler has very long lines, so alignment caused placement jumps of 5-15% of
                # small documents. Exact positions also keep depth bins meaningful at 4K.
                c = max(c, cprev)
                pieces.append(filler[cprev:c])
                doc_len += c - cprev
                start = doc_len + 1  # span covers the record body itself, excluding the leading newline
                pieces.append("\n" + blk + "\n\n")
                doc_len += len(blk) + 3
                spans.append((start, start + len(blk), i, role, blk))
                cprev, prev_f, cum = c, f, cum + bt
            pieces.append(filler[cprev:ce])
            doc = "".join(pieces)

            # Every span must exactly reproduce its record text in the final document.
            pos: dict[tuple, list] = {}
            for start, end, i, role, blk in spans:
                if doc[start:end] != blk:
                    raise RuntimeError(f"evidence span mismatch in L{L}-h{h}: span does not reproduce its record")
                pos.setdefault((i, role), []).append((start, end))

            recs = []
            for i, it in enumerate(grp):
                r = {k: it[k] for k in ("id", "type", "bin", "rep", "case", "q", "fmt", "want", "args")}
                r["evidence_spans"] = [list(x) for x in sorted(pos.get((i, "b"), []))]
                r["decoy_spans"] = [list(x) for x in sorted(pos.get((i, "d"), []))]
                recs.append(r)
            rl.shuffle(recs)
            documents.append(
                {
                    "L": L,
                    "hid": f"L{L}-h{h}",
                    "doc_tokens": tok.count(doc),
                    "rec_tokens": rec_tok,
                    "doc": doc,
                    "items": recs,
                }
            )
    return meta, documents
