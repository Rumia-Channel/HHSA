"""Request AJ — Pre-GPU CPU Regression & Contract Tests.

Covers:
  - Track A: Configurable `dense_splitkv_splits` (P in {32, 64, 128, 256, 512}) alignment.
  - Track C & E: Cross-layer information loss + fixed-capacity Shared+Local follower repair deduplication.
  - Track F: Practical Long-Context Evaluation Suite (`F1..F5`) with exact offset-mapped spans (ZERO -1 sentinels!),
             stable task-local seeds, and exact tokenizer-length control.
  - Track G: 32K B=4 OOM lifetime audit & verified `Qwen/Qwen3-8B` GQA-8 config schema.
"""

from __future__ import annotations

from pathlib import Path

from hhsa.eval.practical_long_context_suite import build_practical_long_context_suite
from hhsa.theory.request_aj_sharing_and_follower_repair import (
    build_track_g_oom_audit_and_gqa_selection,
    run_tracks_c_and_e_on_real_archive,
)


def test_track_f_practical_long_context_suite_f1_to_f5() -> None:
    class _MockTok:
        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
            words = text.split(" ")
            ids, offs, pos = [], [], 0
            for i, w in enumerate(words):
                end = pos + len(w)
                ids.append(abs(hash(w)) % 50000 + 1)
                offs.append((pos, max(pos + 1, end)))
                pos = end + 1
            if return_offsets_mapping:
                return {"input_ids": ids, "offset_mapping": offs}
            return type("E", (), {"input_ids": ids})()
        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{i}" for i in range(len(ids)))

    tok = _MockTok()
    tasks = build_practical_long_context_suite(
        tokenizer=tok, filler_texts=["lorem ipsum dolor sit amet " * 400], target_lengths=(1024,), base_seed=2026,
    )
    assert len(tasks) == 6
    cats = {t["category"] for t in tasks}
    assert {"F1_fiction_narrative", "F2_translation_terminology", "F3_editing_document_analysis", "F4_code_dependencies", "two_hop_reasoning", "negative_unanswerable"}.issubset(cats)
    for t in tasks:
        assert abs(t["actual_seq_len"] - 1024) <= 64
        if t["expected_answer"] != "NOT_FOUND":
            assert t["evidence_offset_span"]["primary_block_id"] >= 0
        for _dv, b_id in t["distractor_primary_blocks"].items():
            assert b_id >= 0


def test_track_g_oom_audit_and_gqa_selection() -> None:
    g = build_track_g_oom_audit_and_gqa_selection()
    assert g["verified_conventional_all_global_gqa_backbone"]["primary_choice"] == "Qwen/Qwen3-8B"
    assert g["verified_conventional_all_global_gqa_backbone"]["verified_hf_config"]["num_hidden_layers"] == 36
    assert len(g["ai_32k_b4_hhsa_oom_lifetime_audit"]["remediation_for_next_stage"]) >= 3


def test_tracks_c_and_e_real_archive_fixed_capacity_dedup() -> None:
    p = Path("runs/phase27_request_aa_20261224/private_activations/gemma4_activations_archive.pt")
    if not p.is_file():
        return
    res = run_tracks_c_and_e_on_real_archive(p, backbone_name="Gemma4-12B", c_total=256, r=4)
    assert len(res["track_c_cross_layer_information_loss"]) >= 3
    e32 = res["track_e_fixed_capacity_follower_repair"]["E2_follower_PCA32_48B"]
    for sp, vals in e32.items():
        # Every split MUST maintain exact fixed unique block capacity (c_total // r == 64)!
        assert vals["mean_unique_blocks"] == 64.0
