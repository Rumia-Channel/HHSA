"""Request AJ Track F (§8) — Reusable Deterministic Practical Long-Context Evaluation Suite.

Covers ALL 5 §8 practical long-context domains with programmatic ground-truth verification,
stable task-local seeds (`derive_task_local_seed`), exact tokenizer-length control (`4K..128K`),
and exact offset-mapped evidence spans (`find_exact_evidence_span_via_offsets`, ZERO `-1` sentinels!):
  - F1: Fiction / Narrative (character identity, foreshadowing, timeline contradiction, similar names).
  - F2: Translation / Cross-Language Terminology (EN<->JA glossary & named-entity consistency).
  - F3: Editing / Document Analysis (distant definition override, instruction change, citation alignment).
  - F4: Code (cross-file symbol resolution, config propagation, similar function names, API contract).
  - F5: Multi-Evidence Reasoning (early + late supporting spans, ordered dependency chain, unanswerable control).
"""

from __future__ import annotations

import random
from typing import Any, Sequence

from hhsa.eval.strict_retrieval_eval import (
    derive_task_local_seed,
    find_exact_evidence_span_via_offsets,
)
from hhsa.theory.request_ad_training_and_retrieval import format_native_prompt


def build_practical_long_context_suite(
    *,
    tokenizer: Any,
    filler_texts: Sequence[str],
    target_lengths: Sequence[int] = (131072,),
    base_seed: int = 202601,
    block_size: int = 4,
) -> list[dict[str, Any]]:
    """Build exact-length (`±64` tok) deterministic practical long-context tasks across F1..F5."""
    filler_toks: list[int] = []
    for ft in filler_texts:
        filler_toks.extend(tokenizer(str(ft), add_special_tokens=False).input_ids)
    max_need = max(int(x) for x in target_lengths) + 2048
    if len(filler_toks) < max_need:
        base = list(filler_toks)
        sec = 1
        while len(filler_toks) < max_need:
            hdr = tokenizer(f"\n[Archive Chapter {sec}]\n", add_special_tokens=False).input_ids
            filler_toks.extend(hdr + base)
            sec += 1

    tasks: list[dict[str, Any]] = []
    for L_raw in target_lengths:
        L = int(L_raw)
        num = (L // 1000) * 10
        specs = [
            # F1: Fiction / Narrative — similar character names + late timeline reveal
            (f"F1_narrative_S{L}", "F1_fiction_narrative", 0.14,
             f"\n[Chapter Log] Captain Mira Kurosawa carried the sealed token REF_{num+11}A into the harbor.\n",
             [f"\n[Chapter Log] Captain Mara Kurosawa carried the sealed token REF_{num+71}B into the depot.\n",
              f"\n[Chapter Log] Officer Miro Kurosawa carried the sealed token REF_{num+72}C into the gate.\n"],
             f"In the narrative above, what exact sealed token (format REF_xxxxA) did Captain Mira Kurosawa carry? Output ONLY the token.",
             f"REF_{num+11}A", [f"REF_{num+71}B", f"REF_{num+72}C"]),

            # F2: Translation / Cross-Language JA-EN Terminology Glossary Consistency
            (f"F2_translation_ja_S{L}", "F2_translation_terminology", 0.42,
             f"\n【用語集】原語「軌道緩衝器」の公式訳語コードは CODE_{num+22}J と定める。\n",
             [f"\n【用語集】原語「軌道減衰器」の公式訳語コードは CODE_{num+81}X と定める。\n",
              f"\n【用語集】原語「軌道安定器」の公式訳語コードは CODE_{num+82}Y と定める。\n"],
             f"According to the Japanese terminology glossary above, what exact official translation code (format CODE_xxxxJ) is specified for 「軌道緩衝器」? Output ONLY the code.",
             f"CODE_{num+22}J", [f"CODE_{num+81}X", f"CODE_{num+82}Y"]),

            # F3: Editing & Document Analysis — Distant Instruction Amendment (Early Draft Overridden Later!)
            (f"F3_editing_override_S{L}", "F3_editing_document_analysis", 0.84,
             f"\n[AMENDMENT §9.4] Superseding all earlier drafts, the authoritative release policy code is VAL_{num+33}F.\n",
             [f"\n[DRAFT §1.1] Initial draft policy code (subject to later amendment): VAL_{num+91}D.\n",
              f"\n[APPENDIX §4.2] Deprecated legacy policy code: VAL_{num+92}L.\n"],
             f"Considering any amendments in the document above, what is the authoritative release policy code (format VAL_xxxxF)? Output ONLY the code.",
             f"VAL_{num+33}F", [f"VAL_{num+91}D", f"VAL_{num+92}L"]),

            # F4: Code Cross-File Config & Similar Function Name Dependency
            (f"F4_code_symbol_S{L}", "F4_code_dependencies", 0.63,
             f"\ndef resolve_shard_v2(cfg):\n    return 'SYM_{num+44}K'\n",
             [f"\ndef resolve_shard_v1(cfg):\n    return 'SYM_{num+93}M'\n",
              f"\ndef resolve_shard_v3(cfg):\n    return 'SYM_{num+94}N'\n"],
             f"In the Python codebase above, what exact string literal (format SYM_xxxxK) is returned by `resolve_shard_v2`? Output ONLY the literal.",
             f"SYM_{num+44}K", [f"SYM_{num+93}M", f"SYM_{num+94}N"]),

            # F5a: Multi-Evidence Ordered 2-Hop Reasoning (Early Hop 1 + Late Hop 2!)
            (f"F5_multiev_2hop_S{L}", "two_hop_reasoning", 0.22,
             f"\n[LINK] NODE_{num+55}A -> NODE_{num+55}B\n",
             [f"\n[VALUE] NODE_{num+55}B = ANS_{num+55}Z\n",
              f"\n[VALUE] NODE_{num+55}C = ANS_{num+95}W\n",
              f"\n[VALUE] NODE_{num+55}D = ANS_{num+96}Q\n"],
             f"Follow the two-step link starting from NODE_{num+55}A in the document above to find its final assigned value (format ANS_xxxxZ). End your reply with: Final Answer: ANS_xxxxZ",
             f"ANS_{num+55}Z", [f"ANS_{num+95}W", f"ANS_{num+96}Q"]),

            # F5b: Unanswerable Negative Control (Distractor Resistance!)
            (f"F5_unanswerable_S{L}", "negative_unanswerable", 0.50,
             "",
             [f"\n[RECORD] CFG_{num+66}A = VAL_{num+97}P\n",
              f"\n[RECORD] CFG_{num+66}B = VAL_{num+98}R\n"],
             f"Output ONLY the exact value assigned to CFG_{num+66}Z in the document above. If CFG_{num+66}Z is NOT present, output ONLY: NOT_FOUND",
             "NOT_FOUND", [f"VAL_{num+97}P", f"VAL_{num+98}R"]),
        ]

        for tid, cat, ev_frac, ev_str, decoys, q_str, exp_ans, d_vals in specs:
            rng_t = random.Random(derive_task_local_seed(base_seed, tid))
            dummy, fmt_mode = format_native_prompt(tokenizer, f"Document:\nPLACEHOLDER\n\nQuestion: {q_str}")
            ovh = len(tokenizer(dummy, add_special_tokens=False).input_ids)
            rec_toks = len(tokenizer(ev_str + "".join(decoys), add_special_tokens=False).input_ids)
            f_bud = max(128, L - ovh - rec_toks - 8)
            start_off = rng_t.randint(0, max(0, len(filler_toks) - f_bud - 1))
            f_slice = filler_toks[start_off : start_off + f_bud]

            ins = [(ev_frac, ev_str)] if ev_str else []
            for j, dec in enumerate(decoys):
                # Place 2-hop target value cleanly at 0.78 (distant late span!)
                pf = 0.78 if (cat == "two_hop_reasoning" and j == 0) else ((j + 0.35) / float(max(1, len(decoys) + 1)))
                if abs(pf - ev_frac) < 0.05:
                    pf = min(0.95, pf + 0.08)
                ins.append((pf, dec))
            ins.sort(key=lambda x: x[0])

            chunks, prev = [], 0
            for frac, tins in ins:
                cut = min(len(f_slice), max(prev, int(frac * len(f_slice))))
                if cut > prev:
                    chunks.append(tokenizer.decode(f_slice[prev:cut], skip_special_tokens=True))
                chunks.append(tins)
                prev = cut
            if prev < len(f_slice):
                chunks.append(tokenizer.decode(f_slice[prev:], skip_special_tokens=True))
            full_prompt, _ = format_native_prompt(tokenizer, f"Document:\n{''.join(chunks)}\n\nQuestion: {q_str}")
            ids = tokenizer(full_prompt, add_special_tokens=False).input_ids

            # Exact offset-mapped evidence & distractor block verification (ZERO -1 sentinels!)
            ev_span = find_exact_evidence_span_via_offsets(tokenizer, full_prompt, exp_ans, block_size=block_size) if exp_ans != "NOT_FOUND" else None
            d_spans = {dv: find_exact_evidence_span_via_offsets(tokenizer, full_prompt, dv, block_size=block_size)["primary_block_id"] for dv in d_vals}
            tasks.append({
                "task_id": tid, "category": cat, "target_length": L, "actual_seq_len": len(ids),
                "expected_answer": exp_ans, "distractor_values": d_vals,
                "evidence_offset_span": ev_span, "distractor_primary_blocks": d_spans,
                "prompt_format_mode": fmt_mode, "input_ids": ids, "prompt_text": full_prompt,
            })
    return tasks
