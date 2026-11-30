"""Torch-free evaluation logic for recall-grid harnesses: selection capture, evidence recall,
accuracy aggregation, and pairing. Kept GPU/torch-independent so CPU tests can exercise the
selection-capture path with plain lists (duck-typed tensors).
"""

from __future__ import annotations

from collections import defaultdict

from hhsa.recall_grid.tokenize import span_blocks_with_overlap, validate_spans

POSITIONAL_CAVEAT = (
    "evidence blocks derive from standalone document tokenization; prompt junction BPE merges "
    "can shift positions near the document end by a few tokens (r=4 block granularity)"
)


def _tolist(value):
    """Duck-typed conversion of torch tensors or nested lists to Python lists."""
    return value.tolist() if hasattr(value, "tolist") else value


def _batch0(rows):
    """Extract batch-0 from [B, ...] nested sequences, or pass through 1-D input."""
    rows = _tolist(rows)
    if rows and isinstance(rows[0], list):
        return rows[0]
    return rows


def _positions_int_list(pos) -> list[int]:
    flat = pos.flatten() if hasattr(pos, "flatten") else pos
    return [int(x) for x in _tolist(flat)]


class SelectionObserver:
    """Per-query-row selection capture for Oracle backends (which do not expose positions).

    Only rows with query position >= cutoff are recorded. The intended cutoff is the standalone
    document token count, i.e. the question/instruction region, because rows inside the document
    are causally unable to search for the answer: they precede the question. Unrestricted unions
    over all rows saturate (T*K >> N) and carry no information about search quality.
    """

    def __init__(self, cutoff: int) -> None:
        self.cutoff = cutoff
        self.rows: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        self.max_row: dict[int, int] = defaultdict(lambda: -1)

    def on_attention_chunk(self, layer_idx, q_pos, key_pos, probs, sel_mask) -> None:
        sel = sel_mask.tolist() if hasattr(sel_mask, "tolist") else sel_mask
        if sel and isinstance(sel[0][0], list):
            sel = sel[0]  # [B, Tqc, Tk] -> [Tqc, Tk]
        qp = _batch0(q_pos)
        kp = _batch0(key_pos)
        layer = int(layer_idx)
        for row, row_sel in enumerate(sel):
            q = int(qp[row])
            if q < self.cutoff:
                continue
            self.max_row[layer] = max(self.max_row[layer], q)
            bucket = self.rows[layer][q]
            for j, flag in enumerate(row_sel):
                if flag:
                    bucket.add(int(kp[j]))

    def final_row_positions(self, layer: int) -> set[int]:
        row = self.max_row.get(layer, -1)
        return set(self.rows.get(layer, {}).get(row, set()))



def _evidence_recall_from_captures(captures, conv_map, block_size) -> dict:
    """Per-layer evidence-block recall aggregated over per-item selection captures.

    Metrics per layer:
      evidence_recall_final_row: recall of the last prefill question row (Oracle) or the
          final decode step selection (learned backends) -- closest proxy to answer-time state.
      evidence_recall_row_mean: mean recall across all captured question rows (Oracle);
          for learned backends this equals final_row because only one decode row is captured.
      decoy_capture_final: fraction of decoy-only blocks wrongly selected (lower is better).

    conv_map: (hid, item_id) -> conv dict with evidence/decoy/overlap blocks (r=4 windows).
    """
    per_layer: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for key, capture in captures.items():
        conv = conv_map[key]
        ev = set(conv["evidence_blocks"])
        decoy = set(conv["decoy_blocks"]) - set(conv["overlap_blocks"])
        final_by_layer: dict[int, set[int]] = defaultdict(set)
        rows_by_layer: dict[int, list[set[int]]] = defaultdict(list)
        observer = capture.get("observer")
        if observer is not None:
            for layer, row_map in observer.rows.items():
                for positions in row_map.values():
                    rows_by_layer[layer].append(positions)
                final_by_layer[layer] |= observer.final_row_positions(layer)
        for layer, pos in (capture.get("last_selected") or {}).items():
            positions = set(_positions_int_list(pos))
            final_by_layer[layer] |= positions
            rows_by_layer[layer].append(positions)
        for layer in sorted(set(rows_by_layer) | set(final_by_layer)):
            stats = per_layer[layer]
            stats["n"] += 1
            stats["ev_total"] += len(ev)
            stats["overlap_items"] += float(bool(conv["overlap_blocks"]))
            stats["decoy_total"] += len(decoy)
            final_blocks = {p // block_size for p in final_by_layer.get(layer, set())}
            hit = len(ev & final_blocks)
            stats["final_ev_hit"] += hit
            stats["final_full"] += float(hit == len(ev) and len(ev) > 0)
            stats["final_decoy_hit"] += len(decoy & final_blocks)
            row_count, row_hit = 0, 0
            for positions in rows_by_layer.get(layer, []):
                blocks = {p // block_size for p in positions}
                row_hit += len(ev & blocks)
                row_count += 1
            stats["row_hits"] += row_hit
            stats["row_count"] += row_count
    layers_summary = {}
    for layer, st in sorted(per_layer.items()):
        n = max(1.0, st["n"])
        row_denom = max(1.0, st["row_count"] * (st["ev_total"] / n)) if st["ev_total"] else 1.0
        layers_summary[str(layer)] = {
            "evidence_recall_final_row": st["final_ev_hit"] / max(1.0, st["ev_total"]),
            "evidence_recall_row_mean": st["row_hits"] / row_denom if st["row_count"] else None,
            "all_evidence_capture_final": st["final_full"] / n,
            "decoy_capture_final": st["final_decoy_hit"] / max(1.0, st["decoy_total"]) if st["decoy_total"] else None,
            "overlap_item_rate": st["overlap_items"] / n,
            "items": int(st["n"]),
        }
    return {
        "layers": layers_summary,
        "note": "final_row = last prefill question row (Oracle) or final decode step (learned); "
        "rows restricted to question region (doc-token cutoff); " + POSITIONAL_CAVEAT,
    }




def aggregate_rows(rows: list[dict]) -> dict:
    """Length x depth-bin accuracy grid plus per-type breakdowns (reference-compatible)."""
    Ls = sorted({r["L"] for r in rows})
    types = sorted({r["type"] for r in rows})
    bins = sorted({r["bin"] for r in rows})

    def cell(pred):
        sel = [r for r in rows if pred(r)]
        return [sum(r["ok"] for r in sel), len(sel)]

    return {
        "lengths": Ls,
        "n": len(rows),
        "ok": sum(r["ok"] for r in rows),
        "em": sum(r["ok"] for r in rows) / max(1, len(rows)),
        "partial_mean": sum(r["partial"] for r in rows) / max(1, len(rows)),
        "grid": {str(b): {str(L): cell(lambda r, b=b, L=L: r["bin"] == b and r["L"] == L) for L in Ls} for b in bins},
        "types": {t: {str(L): cell(lambda r, t=t, L=L: r["type"] == t and r["L"] == L) for L in Ls} for t in types},
    }


def _pair_counts(dense_rows: list[dict], sparse_rows: list[dict]) -> dict:
    """Pair rows by (L, id): dense/sparse correctness cross-tab."""
    dense_by_key = {(r["L"], r["id"]): r for r in dense_rows}
    counts = dict(both_correct=0, dense_only=0, sparse_only=0, both_wrong=0)
    n_pairs = 0
    for sr in sparse_rows:
        dr = dense_by_key.get((sr["L"], sr["id"]))
        if dr is None:
            continue
        n_pairs += 1
        x, y = dr["ok"], sr["ok"]
        counts["both_correct" if x and y else "dense_only" if x else "sparse_only" if y else "both_wrong"] += 1
    dense_correct = counts["both_correct"] + counts["dense_only"]
    sparse_correct = counts["both_correct"] + counts["sparse_only"]
    return {
        **counts,
        "pairs": n_pairs,
        "dense_em": dense_correct / max(1, n_pairs),
        "sparse_em": sparse_correct / max(1, n_pairs),
        "delta_em_pp": 100 * (sparse_correct - dense_correct) / max(1, n_pairs),
        "dense_correct_retention": counts["both_correct"] / dense_correct if dense_correct else None,
        "status": "measured" if dense_correct else "unidentifiable_dense_zero",
    }


def _build_docs_lookup(docs: list[dict]) -> dict:
    """hid -> (document text, items by id). Accumulates every item of each document exactly once;
    keyed by the document's own item list so no item can be overwritten or lost."""
    return {d["hid"]: (d["doc"], {it["id"]: it for it in d["items"]}) for d in docs}


def _evidence_for_item(tok, doc: str, item: dict, r: int) -> dict:
    """Per-tokenizer evidence/decoy block conversion for one item."""
    validate_spans(item["evidence_spans"], doc)
    validate_spans(item["decoy_spans"], doc)
    offsets = tok.offsets(doc)
    return span_blocks_with_overlap(offsets, item["evidence_spans"], item["decoy_spans"], r)


