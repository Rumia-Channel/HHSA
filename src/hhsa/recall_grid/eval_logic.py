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


def _mask_positions(mask_row, key_pos):
    """Positions of truthy entries in one selection row, mapped through key positions."""
    return {int(key_pos[j]) for j, flag in enumerate(mask_row) if flag}


class SelectionObserver:
    """Per-query-row selection capture for Oracle backends (which do not expose positions).

    Only rows with query position >= cutoff are recorded. The intended cutoff is the standalone
    document token count, i.e. the question/instruction region, because rows inside the document
    are causally unable to search for the answer: they precede the question. Unrestricted unions
    over all rows saturate (T*K >> N) and carry no information about search quality.

    Row selections are stored as bitmasks over key-position indices (Python bigint, bit j set
    means key position index j was selected). Chunks are converted once per hook call with a
    vectorized transfer (numpy when available) instead of per-row GPU syncs, which is essential
    at 8K+ lengths where per-row .tolist() costs one device synchronization each.
    """

    def __init__(self, cutoff: int) -> None:
        self.cutoff = cutoff
        self.rows: dict[int, dict[int, int]] = defaultdict(dict)  # layer -> query pos -> key-index bitmask
        self.max_row: dict[int, int] = defaultdict(lambda: -1)
        self._key_pos: dict[int, list[int]] = {}  # layer -> key positions of the (single) document

    def _rows_np(self, sel_mask, q_pos):
        """Vectorized extraction of (query pos, packed row bytes) for rows at/after cutoff."""
        import numpy as np

        sel = sel_mask
        if hasattr(sel, "detach"):
            sel = sel.detach()
        arr = np.asarray(sel.cpu().numpy() if hasattr(sel, "cpu") else sel, dtype=bool)
        if arr.ndim == 3:
            arr = arr[0]
        qp = np.asarray(q_pos.detach().cpu().numpy() if hasattr(q_pos, "detach") else q_pos)
        if qp.ndim == 2:
            qp = qp[0]
        keep = qp >= self.cutoff
        arr, qp = arr[keep], qp[keep]
        if arr.shape[0] == 0:
            return []
        packed = np.packbits(arr, axis=1)
        return [(int(q), bytes(row)) for q, row in zip(qp.tolist(), packed.tolist())]

    def _rows_py(self, sel_mask, q_pos):
        """Pure-Python fallback for list inputs (CPU tests)."""
        sel = sel_mask.tolist() if hasattr(sel_mask, "tolist") else sel_mask
        if sel and isinstance(sel[0][0], list):
            sel = sel[0]
        qp = _batch0(q_pos)
        out = []
        for row_sel, q in zip(sel, qp):
            if int(q) < self.cutoff:
                continue
            bits = 0
            for j, flag in enumerate(row_sel):
                if flag:
                    bits |= 1 << j
            out.append((int(q), bits))
        return out

    @staticmethod
    def _bytes_to_int(row_bytes: bytes) -> int:
        # np.packbits is big-endian bit order per byte; bit j (column j) is bit (7 - j%8) of byte j//8.
        # We instead interpret consistent bit positions by reversing bit order per byte at write time
        # would cost more; simpler: unpack bits in the same order numpy packed them.
        bits = 0
        for byte_i, byte in enumerate(row_bytes):
            for bit_i in range(8):
                if byte & (0x80 >> bit_i):
                    bits |= 1 << (byte_i * 8 + bit_i)
        return bits

    def on_attention_chunk(self, layer_idx, q_pos, key_pos, probs, sel_mask) -> None:
        layer = int(layer_idx)
        kp = _batch0(key_pos)
        self._key_pos[layer] = [int(x) for x in kp]
        try:
            rows = self._rows_np(sel_mask, q_pos)
            converted = ((q, self._bytes_to_int(rb)) for q, rb in rows)
        except Exception:
            converted = iter(self._rows_py(sel_mask, q_pos))
        bucket = self.rows[layer]
        for q, bits in converted:
            self.max_row[layer] = max(self.max_row[layer], q)
            bucket[q] = bucket.get(q, 0) | bits

    def _positions(self, layer: int, bits: int) -> set[int]:
        kp = self._key_pos.get(layer, [])
        out = set()
        j = 0
        while bits:
            if bits & 1:
                if j < len(kp):
                    out.add(kp[j])
            bits >>= 1
            j += 1
        return out

    def row_positions(self, layer: int) -> list[set[int]]:
        return [self._positions(layer, bits) for bits in self.rows.get(layer, {}).values()]

    def final_row_positions(self, layer: int) -> set[int]:
        row = self.max_row.get(layer, -1)
        bits = self.rows.get(layer, {}).get(row, 0)
        return self._positions(layer, bits)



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
            for layer in observer.rows:
                rows_by_layer[layer].extend(observer.row_positions(layer))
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


