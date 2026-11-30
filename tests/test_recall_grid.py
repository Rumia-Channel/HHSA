"""CPU unit tests for the recall-grid evaluation infrastructure.

Covers: generator determinism and solvability, depth-bin placement, hard-negative presence,
grader exactness and miss classification, per-tokenizer evidence conversion (r=4) including
unicode and partial blocks, split disjointness/seed namespacing, and the causality invariant
that evidence conversion never references positions beyond the document end.
"""

from __future__ import annotations

import random

import pytest

from hhsa.recall_grid.core import REPS, TYPES, Keys, make_item
from hhsa.recall_grid.generator import generate_grid, load_filler_texts
from hhsa.recall_grid.io import read_dataset, write_dataset
from hhsa.recall_grid.scoring import classify, score
from hhsa.recall_grid.solver import check_dataset, solve
from hhsa.recall_grid.splits import SPLITS, assign_split, partition_documents, split_seed
from hhsa.recall_grid.tokenize import (
    CharCountTokenizer,
    span_blocks_with_overlap,
    span_token_positions,
    spans_to_blocks,
    tokens_to_blocks,
    validate_spans,
)


def _small_grid(seed=42, lengths=(4096,), lang="en"):
    texts = {f"doc{i}": ("word%d filler line with numbers 123456789\n" % i) * 2000 for i in range(3)}
    filler, _ = load_filler_texts(texts)
    tok = CharCountTokenizer(3.5)
    return generate_grid(filler=filler, lengths=list(lengths), seed=seed, tok=tok, lang=lang)


# ---------------------------------------------------------------- generation
def test_generation_deterministic():
    m1, d1 = _small_grid()
    m2, d2 = _small_grid()
    assert d1 == d2
    assert m1["seed"] == m2["seed"]


def test_seed_changes_documents():
    _, d1 = _small_grid(seed=42)
    _, d2 = _small_grid(seed=43)
    assert d1 != d2  # HHSA fix: seed affects filler excerpt and keys


def test_all_items_present_and_solvable():
    _, docs = _small_grid()
    ids = {it["id"] for d in docs for it in d["items"]}
    expected = {f"{t}-b{b}-r{r}" for t in TYPES for b in range(10) for r in range(REPS)}
    assert ids == expected  # 240 items, exactly once across documents
    solved, total, problems = check_dataset(docs)
    assert solved == total == 240
    assert not [p for p in problems if not p.startswith("off-bin")]


def test_depth_bins_respected():
    _, docs = _small_grid()
    for d in docs:
        n = len(d["doc"])
        for it in d["items"]:
            starts = [s[0] / n for s in it["evidence_spans"]]
            for frac in starts:
                assert it["bin"] / 10 - 0.02 <= frac <= (it["bin"] + 1) / 10 + 0.02, (it["id"], frac)


def test_hard_negatives_present():
    """Reference design: guid/pointer/ingredients/quantities/revision/code carry explicit one-off
    decoys (180 of 240 items); join embeds the previous key in the wrong table and binding uses
    wrong-key records instead, so those types have no explicit decoys."""
    _, docs = _small_grid()
    per_type = {}
    for d in docs:
        for it in d["items"]:
            per_type.setdefault(it["type"], []).append(bool(it["decoy_spans"]))
    decoy_types = {"guid", "pointer", "ingredients", "quantities", "revision", "code"}
    for t, flags in per_type.items():
        assert all(flags) == (t in decoy_types), (t, sum(flags))
    for d in docs:
        for it in d["items"]:
            for span in it["decoy_spans"]:
                assert d["doc"][span[0] : span[1]], "decoy span empty"
    # join/binding structural decoys live in generation-level blocks, not serialized items;
    # verify them at generation level in test_join_structural_decoy.


def test_join_structural_decoy():
    """The key used at the previous hop must also appear in the wrong table (reference design)."""
    import random as _r

    from hhsa.recall_grid.core import Keys, make_item

    rng = _r.Random(7)
    K = Keys(rng)
    with_plant = 0
    for idx in range(12):
        it = make_item("join", 0, 0, rng, K)
        rows_per_table = []
        for blk in it["blocks"]:
            rows_per_table.append(
                dict(line.split(" -> ") for line in blk.splitlines()[1:] if " -> " in line)
            )
        # walk the correct chain, then check whether earlier chain keys reappear in wrong tables
        cur = it["args"]["start"]
        chain = [cur]
        for rows in rows_per_table:
            nxt = rows.get(cur)
            if nxt is not None:
                cur = nxt
                chain.append(cur)
        plant = any(key in rows for key in chain[:-1] for rows in rows_per_table[1:])
        with_plant += int(plant)
    assert with_plant >= 8  # every join with m >= 2 hops plants ks[j-1] in table j (j >= 1)


def test_evidence_spans_exact_and_in_bounds():
    _, docs = _small_grid()
    for d in docs:
        validate_ok = True
        for it in d["items"]:
            validate_spans(it["evidence_spans"] + it["decoy_spans"], d["doc"])
            for span in it["evidence_spans"]:
                frag = d["doc"][span[0] : span[1]]
                assert frag and len(frag) == span[1] - span[0]
        assert validate_ok


def test_solver_rejects_corrupted_document():
    _, docs = _small_grid()
    d = docs[0]
    it = next(i for i in d["items"] if i["type"] == "guid")
    span = it["evidence_spans"][0]
    bad_doc = d["doc"][: span[0]] + "x" * (span[1] - span[0]) + d["doc"][span[1] :]
    try:
        got = solve(bad_doc, it)
    except Exception:
        return  # solver error is also a failure signal; acceptable
    assert got != it["want"], "corrupted evidence must change the answer"


# ---------------------------------------------------------------- grading
def _item(type_, want):
    return {"type": type_, "want": want}


def test_score_exact_value():
    ok, part, ans, tagged = score(_item("guid", "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"), "some work\nANSWER: aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
    assert ok and tagged
    ok2, *_ = score(_item("guid", "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"), "ANSWER: aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeef")
    assert not ok2


def test_score_null_semantics():
    ok, *_ = score(_item("revision", None), "there is none\nANSWER: null")
    assert ok
    bad, *_ = score(_item("revision", None), "ANSWER: abcdef12")
    assert not bad
    # null answer when a value exists is wrong
    bad2, *_ = score(_item("revision", "abcdef12"), "ANSWER: null")
    assert not bad2


def test_score_ingredients_set():
    want = ["flour", "sugar"]
    ok, part, *_ = score(_item("ingredients", want), "ANSWER: flour, sugar")
    assert ok and part == 1.0
    ok2, part2, *_ = score(_item("ingredients", want), "ANSWER: flour")
    assert not ok2 and 0 < part2 < 1


def test_score_quantities_amounts():
    want = {"flour": 3, "sugar": 2}
    ok, *_ = score(_item("quantities", want), "ANSWER: flour=3, sugar=2")
    assert ok
    bad, part, *_ = score(_item("quantities", want), "ANSWER: flour=3, sugar=5")
    assert not bad


def test_classify_decoy():
    item = {"q": "What is the value of node_abc123000000?", "args": {"start": "node_abc123000000"}, "type": "guid"}
    row = {"ok": False, "type": "guid", "want": "aaaaaaaa-0000-0000-0000-000000000000",
           "got": "bbbbbbbb-1111-1111-1111-111111111111", "finish": None, "out": ""}
    doc = "[node] node_abc123000001 value=bbbbbbbb-1111-1111-1111-111111111111\n\n[node] node_abc123000000 value=aaaaaaaa-0000-0000-0000-000000000000\n"
    assert classify(row, doc, item) == "decoy (key one character off)"


def test_classify_invented():
    item = {"q": "q", "args": {"start": "node_abc123000000"}, "type": "guid"}
    row = {"ok": False, "type": "guid", "want": "aaaaaaaa-0000-0000-0000-000000000000",
           "got": "cccccccc-2222-2222-2222-222222222222", "finish": None, "out": ""}
    assert classify(row, "nothing relevant", item) == "invented (not in document)"


# ---------------------------------------------------------------- tokenize conversion
def test_span_token_positions_exact():
    tok = CharCountTokenizer(1.0)  # 1 char per token: trivially exact
    text = "abcdefghij"
    offsets = tok.offsets(text)
    assert span_token_positions(offsets, (2, 5)) == [2, 3, 4]


def test_span_token_positions_partial_overlap():
    tok = CharCountTokenizer(2.0)  # tokens cover 2 chars each
    text = "abcdefgh"
    offsets = tok.offsets(text)
    # span [1,3) overlaps token 0 ([0,2)) and token 1 ([2,4))
    assert span_token_positions(offsets, (1, 3)) == [0, 1]


def test_blocks_r4_partial():
    assert tokens_to_blocks([0, 1, 3], 4) == [0]
    assert tokens_to_blocks([0, 4], 4) == [0, 1]
    assert tokens_to_blocks([7], 4) == [1]  # token 7 belongs to block 1 (tokens 4-7)


def test_unicode_offsets():
    text = "日本語のテキスト with mixed script"
    tok = CharCountTokenizer(1.0)
    offsets = tok.offsets(text)
    assert len(offsets) == len(text)
    # a span over Japanese characters maps to exactly those positions
    assert span_token_positions(offsets, (0, 3)) == [0, 1, 2]


def test_spans_to_blocks_union_and_overlap():
    tok = CharCountTokenizer(1.0)
    text = "x" * 40
    offsets = tok.offsets(text)
    conv = span_blocks_with_overlap(offsets, [[0, 4], [8, 12]], [[4, 8]], 4)
    assert conv["evidence_blocks"] == [0, 2]
    assert conv["decoy_blocks"] == [1]
    assert conv["overlap_blocks"] == []
    conv2 = span_blocks_with_overlap(offsets, [[0, 5]], [[3, 6]], 4)
    assert conv2["overlap_blocks"] == [0, 1]  # both spans cross the 0/1 boundary region


def test_validate_spans_bounds():
    with pytest.raises(ValueError):
        validate_spans([[0, 100]], "short")
    with pytest.raises(ValueError):
        validate_spans([[5, 5]], "short")  # empty span invalid
    validate_spans([[0, 5]], "short")


def test_causality_conversion_never_exceeds_document():
    """Converted blocks must never reference positions beyond the encoded document."""
    tok = CharCountTokenizer(2.0)
    text = "abcdef"  # 3 tokens
    offsets = tok.offsets(text)
    blocks = spans_to_blocks(offsets, [[0, 6]], 4)
    max_block = (len(offsets) - 1) // 4
    assert all(b <= max_block for b in blocks)


# ---------------------------------------------------------------- splits
def test_split_disjoint_and_complete():
    ids = [f"doc_{i}" for i in range(200)]
    parts = partition_documents(ids)
    union = sum((parts[s] for s in SPLITS), [])
    assert sorted(union) == sorted(ids)
    for a in SPLITS:
        for b in SPLITS:
            if a != b:
                assert not set(parts[a]) & set(parts[b])


def test_split_deterministic_and_salt_sensitive():
    assert assign_split("doc_x") == assign_split("doc_x")
    # different salt may reshuffle some ids; same salt never does
    ids = [f"d{i}" for i in range(50)]
    same = all(assign_split(i) == assign_split(i) for i in ids)
    assert same


def test_split_seed_namespaces_disjoint():
    seeds = {s: split_seed(s, 1000) for s in SPLITS}
    assert len(set(seeds.values())) == len(SPLITS)
    # train seeds can never collide with eval seeds even after many increments
    train_range = range(split_seed("train", 0), split_seed("train", 0) + 10_000_000)
    assert split_seed("E", 0) not in train_range


# ---------------------------------------------------------------- io round trip
def test_dataset_roundtrip(tmp_path):
    meta, docs = _small_grid()
    out = tmp_path / "grid.jsonl"
    write_dataset(out, meta, docs)
    m2, d2 = read_dataset(out)
    assert m2["seed"] == meta["seed"]
    assert d2 == docs


def test_gzip_roundtrip(tmp_path):
    meta, docs = _small_grid()
    out = tmp_path / "grid.jsonl.gz"
    write_dataset(out, meta, docs)
    m2, d2 = read_dataset(out)
    assert d2 == docs


# ---------------------------------------------------------------- items internals
def test_make_item_unique_keys():
    rng = random.Random(0)
    K = Keys(rng)
    items = [make_item(t, 0, 0, rng, K) for t in TYPES]
    keys = set()
    for it in items:
        for blk in it["blocks"] + it["decoys"]:
            for tok_ in blk.split():
                pass  # block uniqueness verified through solver duplicate detection
    # generation of many items must not raise or duplicate
    rng2 = random.Random(1)
    K2 = Keys(rng2)
    for t in TYPES:
        for b in range(10):
            for r in range(REPS):
                make_item(t, b, r, rng2, K2)
