"""CPU mock tests for hybrid_recall logic: observer cutoff semantics, capture aggregation,
docs-lookup integrity, and core-backend recording-flag contracts.

These tests deliberately avoid importing torch-dependent modules at module level: the observer
and aggregation logic is duck-typed (plain lists), so the selection-capture path is testable
without a GPU or torch installation.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

# The torch-free evaluation logic lives in hhsa.recall_grid.eval_logic by design: the capture
# and aggregation path is duck-typed on plain lists, so CPU tests need neither torch nor a GPU.

import hhsa.recall_grid.eval_logic as hr


# ---------------------------------------------------------------- observer
def test_observer_filters_rows_below_cutoff():
    obs = hr.SelectionObserver(cutoff=100)
    # rows at positions 50 (doc, filtered) and 101 (question, kept)
    obs.on_attention_chunk(
        layer_idx=3,
        q_pos=[50, 101],
        key_pos=[0, 1, 2, 3],
        probs=None,
        sel_mask=[[True, True, False, False], [False, True, True, False]],
    )
    assert 3 in obs.rows
    assert 50 not in obs.rows[3], "rows below the question cutoff must not be recorded"
    assert obs.final_row_positions(3) == {1, 2}
    assert obs.row_positions(3) == [{1, 2}]


def test_observer_batch_dimension_unwrapping():
    obs = hr.SelectionObserver(cutoff=0)
    obs.on_attention_chunk(
        layer_idx=7,
        q_pos=[[5]],
        key_pos=[[10, 11, 12]],
        probs=None,
        sel_mask=[[[True, False, True]]],  # [B=1, Tqc=1, Tk=3]
    )
    assert obs.final_row_positions(7) == {10, 12}


def test_observer_final_row_is_highest_query_position():
    obs = hr.SelectionObserver(cutoff=0)
    obs.on_attention_chunk(0, [10, 20], [0, 1], None, [[True, False], [False, True]])
    obs.on_attention_chunk(0, [15], [0, 1], None, [[True, True]])
    assert obs.final_row_positions(0) == {1}  # row 20 is the final prefill row
    rows = sorted(obs.rows[0])
    assert rows == [10, 15, 20]
    assert [obs._positions(0, obs.rows[0][q]) for q in rows] == [{0}, {0, 1}, {1}]


def test_observer_union_not_exposed():
    """The saturated all-rows union metric must not exist; only per-row and final-row data."""
    obs = hr.SelectionObserver(cutoff=0)
    assert not hasattr(obs, "union_positions")


# ---------------------------------------------------------------- aggregation
def _capture(observer=None, last_selected=None):
    return {"observer": observer, "last_selected": last_selected or {}}


def test_recall_aggregation_exact():
    obs = hr.SelectionObserver(cutoff=0)
    # evidence blocks {1, 2} (tokens 4-7, 8-11); positions 4,5,8 hit both; 100 misses
    obs.on_attention_chunk(3, [200], list(range(120)), None, [[j in (4, 5, 8, 100) for j in range(120)]])
    captures = {("h0", "guid-b0-r0"): _capture(observer=obs)}
    conv_map = {
        ("h0", "guid-b0-r0"): {"evidence_blocks": [1, 2], "decoy_blocks": [3], "overlap_blocks": [], "n_tokens": 120}
    }
    out = hr._evidence_recall_from_captures(captures, conv_map, 4)
    layer = out["layers"]["3"]
    # positions 4,5 (block1) and 8 (block2): both evidence blocks hit => recall 1.0
    assert layer["evidence_recall_final_row"] == 1.0
    assert layer["all_evidence_capture_final"] == 1.0
    # position 100 is block 25, not a decoy block (3 = tokens 12-15)
    assert layer["decoy_capture_final"] == 0.0


def test_recall_partial_and_decoy():
    obs = hr.SelectionObserver(cutoff=0)
    # hit only block 1 (position 4), and decoy block 3 (position 12)
    obs.on_attention_chunk(5, [200], list(range(120)), None, [[j in (4, 12) for j in range(120)]])
    captures = {("h0", "it"): _capture(observer=obs)}
    conv_map = {("h0", "it"): {"evidence_blocks": [1, 2], "decoy_blocks": [3], "overlap_blocks": [], "n_tokens": 120}}
    out = hr._evidence_recall_from_captures(captures, conv_map, 4)
    layer = out["layers"]["5"]
    assert layer["evidence_recall_final_row"] == 0.5
    assert layer["all_evidence_capture_final"] == 0.0
    assert layer["decoy_capture_final"] == 1.0  # the one decoy block was wrongly selected


def test_overlap_blocks_excluded_from_decoys():
    """Evidence/decoy overlap blocks must not count as decoy capture (they carry the answer)."""
    obs = hr.SelectionObserver(cutoff=0)
    obs.on_attention_chunk(3, [200], list(range(120)), None, [[j == 12 for j in range(120)]])
    captures = {("h0", "it"): _capture(observer=obs)}
    conv_map = {
        ("h0", "it"): {"evidence_blocks": [1], "decoy_blocks": [3], "overlap_blocks": [3], "n_tokens": 120}
    }
    out = hr._evidence_recall_from_captures(captures, conv_map, 4)
    layer = out["layers"]["3"]
    assert layer["decoy_capture_final"] is None  # no non-overlap decoys exist
    assert layer["overlap_item_rate"] == 1.0


def test_learned_backend_positions_duck_typed():
    """last_selected positions flow through as the final-row capture without torch tensors."""
    captures = {("h0", "it"): _capture(last_selected={11: [4, 5, 8]})}
    conv_map = {("h0", "it"): {"evidence_blocks": [1, 2], "decoy_blocks": [9], "overlap_blocks": [], "n_tokens": 120}}
    out = hr._evidence_recall_from_captures(captures, conv_map, 4)
    layer = out["layers"]["11"]
    assert layer["evidence_recall_final_row"] == 1.0
    assert layer["evidence_recall_row_mean"] == 1.0


# ---------------------------------------------------------------- docs lookup integrity
def test_docs_lookup_keeps_every_item():
    """Documents carry multiple items; lookup must not overwrite earlier items (KeyError crash)."""
    docs = [
        {
            "hid": "h0",
            "doc": "body",
            "items": [{"id": "a", "q": "1"}, {"id": "b", "q": "2"}, {"id": "c", "q": "3"}],
        }
    ]
    lookup = hr._build_docs_lookup(docs)
    assert sorted(lookup["h0"][1]) == ["a", "b", "c"]


def test_analysis_multi_item_same_doc_no_keyerror():
    """Miss classification must work when several items share one document."""
    from hhsa.recall_grid.scoring import analysis

    docs = {
        "h0": (
            "[node] node_abc123000000 value=aaaaaaaa-0000-0000-0000-000000000000\n",
            {
                "it1": {"q": "v of node_abc123000000?", "args": {"start": "node_abc123000000"}, "type": "guid"},
                "it2": {"q": "v of node_abc123000000 again?", "args": {"start": "node_abc123000000"}, "type": "guid"},
            },
        )
    }
    rows = [
        {"ok": False, "type": "guid", "L": 4096, "hid": "h0", "id": "it1", "case": "x",
         "want": "aaaaaaaa-0000-0000-0000-000000000000", "got": "cccccccc-2222-2222-2222-222222222222",
         "finish": None, "out": ""},
        {"ok": False, "type": "guid", "L": 4096, "hid": "h0", "id": "it2", "case": "x",
         "want": "aaaaaaaa-0000-0000-0000-000000000000", "got": "cccccccc-2222-2222-2222-222222222222",
         "finish": None, "out": ""},
    ]
    out = analysis(rows, docs)
    assert sum(out["by_type"]["guid"].values()) == 2


# ---------------------------------------------------------------- recording-flag contract
def test_learned_backends_gate_positions_on_record_last_scores():
    """Regression pin: harness sets BOTH flags because core gates position recording on
    record_last_scores. If core decouples them, this test documents the contract."""
    root = Path(__file__).resolve().parent.parent / "src" / "hhsa" / "core"
    for fname in ("sparse_attention.py", "hierarchical_indexer.py", "phase5_reuse.py"):
        tree = ast.parse((root / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name.endswith("Backend"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.FunctionDef) and sub.name == "__init__":
                        args = [a.arg for a in sub.args.kwonlyargs] + [a.arg for a in sub.args.args]
                        assert "record_last_scores" in args, f"{fname}: record_last_scores missing"
                        assert "return_selected_positions" in args, f"{fname}: return_selected_positions missing"
                        break
                break


def test_harness_sets_both_flags():
    """The mode loop must set record_last_scores alongside return_selected_positions."""
    src = (Path(__file__).resolve().parent.parent / "src" / "hhsa" / "eval" / "hybrid_recall.py").read_text(encoding="utf-8")
    assert "backend.record_last_scores = True" in src
    assert "backend.return_selected_positions = True" in src


def test_observer_cutoff_uses_doc_token_count():
    """Cutoff semantics: rows below the standalone doc token count (document rows) never recorded."""
    src = (Path(__file__).resolve().parent.parent / "src" / "hhsa" / "eval" / "hybrid_recall.py").read_text(encoding="utf-8")
    assert 'cutoffs[key] = conv["n_tokens"]' in src


# ---------------------------------------------------------------- pure functions
def test_pair_counts_unidentifiable():
    dense = [{"L": 1, "id": "x", "ok": False}]
    sparse = [{"L": 1, "id": "x", "ok": True}]
    pair = hr._pair_counts(dense, sparse)
    assert pair["status"] == "unidentifiable_dense_zero"
    assert pair["dense_correct_retention"] is None


def test_pair_counts_cross_tab():
    dense = [
        {"L": 1, "id": "a", "ok": True},
        {"L": 1, "id": "b", "ok": True},
        {"L": 1, "id": "c", "ok": False},
        {"L": 1, "id": "d", "ok": False},
    ]
    sparse = [
        {"L": 1, "id": "a", "ok": True},
        {"L": 1, "id": "b", "ok": False},
        {"L": 1, "id": "c", "ok": True},
        {"L": 1, "id": "d", "ok": False},
    ]
    pair = hr._pair_counts(dense, sparse)
    assert (pair["both_correct"], pair["dense_only"], pair["sparse_only"], pair["both_wrong"]) == (1, 1, 1, 1)
    assert pair["dense_correct_retention"] == 0.5
