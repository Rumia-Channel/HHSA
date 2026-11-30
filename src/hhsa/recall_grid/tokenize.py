"""Per-tokenizer conversion of character evidence spans to token positions and r-sized blocks.

HHSA-specific component with no counterpart in the reference implementation: the recall-grid
canonical evidence labels are half-open character spans on the final document string, and each
host tokenizer derives its own token positions at evaluation time (docs spec section 3.1).

Contracts:
- spans are half-open [start, end) character offsets, 0 <= start < end <= len(text);
- a token belongs to a span when their character ranges overlap;
- a block b (size r) covers tokens [b*r, (b+1)*r); partial trailing blocks count as their own id;
- span -> block conversion marks every block overlapping any token of the span;
- conversion never invents positions: outputs are indices strictly below the encoded length.
"""

from __future__ import annotations

import math


class CharCountTokenizer:
    """Deterministic fallback: fixed characters-per-token positions.

    NOT a stand-in for real tokenization in evaluations; it exists so generation can size
    documents approximately and CPU tests can pin conversion logic exactly.
    """

    def __init__(self, chars_per_token: float = 3.5) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self.cpt = float(chars_per_token)
        self.desc = f"estimate, {chars_per_token} characters per token"

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Half-open char range per token, covering the whole string."""
        n = max(1, math.ceil(len(text) / self.cpt))
        out = []
        for i in range(n):
            start = int(i * self.cpt)
            end = min(len(text), int((i + 1) * self.cpt))
            if end <= start:
                end = min(len(text), start + 1)
            out.append((start, end))
        return out

    def count(self, text: str) -> int:
        return max(1, math.ceil(len(text) / self.cpt))


class HFTokenizerAdapter:
    """Exact offsets from a Hugging Face fast tokenizer (transformers or tokenizers object)."""

    def __init__(self, tokenizer, desc: str = "hf") -> None:
        # Capability probe at setup: a slow or exotic tokenizer must fail HERE, loudly, rather
        # than mid-evaluation. All four HHSA hosts use fast tokenizers with exact offsets.
        self.tk = tokenizer
        self.desc = desc
        try:
            probe = self.offsets("probe")
        except Exception as exc:
            raise ValueError(f"{desc}: tokenizer cannot produce offset mappings ({type(exc).__name__}: {exc})") from exc
        if not probe or not all(isinstance(ab, tuple) and len(ab) == 2 for ab in [tuple(x) for x in probe]):
            raise ValueError(f"{desc}: tokenizer offset probe returned malformed mappings")

    def offsets(self, text: str) -> list[tuple[int, int]]:
        if hasattr(self.tk, "__call__") and not hasattr(self.tk, "encode"):
            raise TypeError("unsupported tokenizer object")
        try:
            enc = self.tk(text, add_special_tokens=False, return_offsets_mapping=True)
            mapping = enc["offset_mapping"]
        except (TypeError, ValueError):
            # tokenizers-library style objects
            enc = self.tk.encode(text, add_special_tokens=False)
            mapping = enc.offsets
        return [(int(a), int(b)) for a, b in mapping]

    def count(self, text: str) -> int:
        return len(self.offsets(text))


def validate_spans(spans: list[list[int]] | list[tuple[int, int]], text: str) -> None:
    for span in spans:
        start, end = int(span[0]), int(span[1])
        if not (0 <= start < end <= len(text)):
            raise ValueError(f"evidence span [{start}, {end}) out of bounds for text of {len(text)} characters")


def span_token_positions(offsets: list[tuple[int, int]], span: tuple[int, int]) -> list[int]:
    """Token indices whose character range overlaps the half-open span [start, end)."""
    start, end = int(span[0]), int(span[1])
    if end <= start:
        raise ValueError(f"empty span [{start}, {end})")
    out = []
    for i, (a, b) in enumerate(offsets):
        if b <= a:
            continue  # zero-width tokens (can occur at unicode boundaries) carry no evidence
        if a < end and start < b:
            out.append(i)
    if not out:
        raise ValueError(f"span [{start}, {end}) maps to no token; offsets cover {len(offsets)} tokens")
    return out


def tokens_to_blocks(token_positions: list[int], r: int) -> list[int]:
    """Block ids (size r) covering the given token positions; sorted, deduplicated."""
    if r < 1:
        raise ValueError("block size r must be positive")
    return sorted({int(t) // r for t in token_positions})


def spans_to_blocks(
    offsets: list[tuple[int, int]],
    spans: list[list[int]] | list[tuple[int, int]],
    r: int,
) -> list[int]:
    """All block ids overlapping any evidence span. Union across spans, sorted, deduplicated."""
    blocks: set[int] = set()
    for span in spans:
        for tok in span_token_positions(offsets, (int(span[0]), int(span[1]))):
            blocks.add(tok // r)
    return sorted(blocks)


def span_blocks_with_overlap(
    offsets: list[tuple[int, int]],
    evidence_spans: list[list[int]] | list[tuple[int, int]],
    decoy_spans: list[list[int]] | list[tuple[int, int]],
    r: int,
) -> dict:
    """Evidence/decoy block ids plus the overlap set (same block holding both).

    Overlapping evidence/decoy blocks are recorded, never silently merged: loss and recall
    computation must decide how to treat them (spec: exclude conflicting margins, report rate).
    """
    evidence = spans_to_blocks(offsets, evidence_spans, r) if evidence_spans else []
    decoy = spans_to_blocks(offsets, decoy_spans, r) if decoy_spans else []
    overlap = sorted(set(evidence) & set(decoy))
    return {
        "evidence_blocks": evidence,
        "decoy_blocks": decoy,
        "overlap_blocks": overlap,
        "n_tokens": len(offsets),
    }
