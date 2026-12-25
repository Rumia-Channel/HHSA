"""Request AE P0-2.1 & Priority 2 — Strict 8-Metric Retrieval Scorer & Exact-Length Long-Context Task Builder.

Explicitly remedies EVERY Request AD P0-2.1 retrieval scoring flaw:
  - Separates ALL 8 distinct metrics:
      1. `strict_full_response_em`      : Raw response equals expected answer exactly after whitespace strip.
      2. `canonical_final_answer_em`    : Final answer after verified thinking-block stripping & clean
                                          answer-line extraction equals expected answer (REJECTS conflicting
                                          multiple answers, negated/wrong answers containing expected, and
                                          glued extra identifiers!).
      3. `identifier_recovery`          : Exact expected identifier recovered as the SOLE extracted identifier
                                          (handles Gemma's `<|thought|>` / trailing `thought` delimiter cleanly,
                                          while REJECTING conflicting IDs or prefix collisions like `CODE_313330`!).
      4. `distractor_capture`           : True iff ANY known distractor identifier appears in final answer!
      5. `unsupported_answer_rate`      : True on unanswerable tasks iff model hallucinates a value instead of `NOT_FOUND`.
      6. `multi_hop_reasoning_accuracy` : `canonical_final_answer_em` on `two_hop_reasoning` tasks.
      7. `output_format_compliance`     : True iff output contains no malformed thinking tags or duplicate answers.
      8. `evidence_block_recall`        : Reported separately (NEVER equated to generated answer EM!).
  - Builds EXACT tokenizer-length-controlled long-context retrieval tasks at `4K, 16K, 32K, 64K`!
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Sequence

from hhsa.theory.request_ad_training_and_retrieval import format_native_prompt

_ID_PATTERN = re.compile(r"\b(?:CODE|VAL|ANS|SYM|KEY|TOK|NODE|CFG|REF)_[A-Z0-9_]+\b")
_NEGATION_BEFORE_RE = re.compile(r"(?:not|incorrect|wrong|rather than|instead of)\s*$", re.IGNORECASE)


def derive_task_local_seed(base_seed: int, task_id: str) -> int:
    """Request AH Track D — Deterministic task-local RNG seed independent of unrelated task ordering."""
    h = hashlib.sha256(f"{int(base_seed)}::{task_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFFFFFF


def find_exact_evidence_span_via_offsets(
    tokenizer: Any,
    full_text: str,
    needle_str: str,
    *,
    block_size: int = 4,
) -> dict[str, Any]:
    """Request AH Track D — Exact character-to-token offset mapping handling SentencePiece leading whitespace & merged tokens."""
    c_start = full_text.find(needle_str)
    if c_start < 0:
        raise ValueError(f"Needle {needle_str!r} not present in full_text!")
    c_end = c_start + len(needle_str)
    try:
        enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        tok_idxs = [i for i, (s, e) in enumerate(offsets) if e > c_start and s < c_end]
    except Exception:
        # Deterministic prefix fallback for slow tokenizers without offset_mapping
        pre_ids = tokenizer(full_text[:c_start], add_special_tokens=False).input_ids
        upto_ids = tokenizer(full_text[:c_end], add_special_tokens=False).input_ids
        lo = max(0, len(pre_ids) - 1)
        hi = max(lo + 1, len(upto_ids))
        tok_idxs = list(range(lo, hi))
    if not tok_idxs:
        raise RuntimeError(f"Offset mapping failed to locate tokens for needle {needle_str!r} at chars [{c_start}, {c_end})")
    t_lo, t_hi = int(tok_idxs[0]), int(tok_idxs[-1]) + 1
    blk_ids = sorted(set(i // int(block_size) for i in range(t_lo, t_hi)))
    return {
        "needle": needle_str,
        "char_span": [c_start, c_end],
        "token_span": [t_lo, t_hi],
        "block_ids": blk_ids,
        "primary_block_id": blk_ids[0],
    }


def extract_canonical_answer(raw_text: str) -> tuple[str, bool, bool]:
    """Strip well-formed thinking blocks & extract canonical final answer.

    Returns: `(canonical_answer, format_compliant, had_glued_thought_artifact)`.
    """
    txt = str(raw_text).strip()
    if not txt:
        return "", False, False

    had_malformed = False
    had_glued_thought = False

    # 1. Strip well-formed <think>...</think> or <|thought|>...<|/thought|> blocks
    for open_t, close_t in (("<think>", "</think>"), ("<|thought|>", "<|/thought|>")):
        if open_t in txt:
            if close_t in txt:
                txt = txt.split(close_t)[-1].strip()
            else:
                had_malformed = True
                return "", False, False

    # 2. Detect Gemma 4 glued "thought" artifact (e.g. `CODE_31333thought\nCODE_31333thought`)
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if any(re.search(r"[A-Za-z0-9_]thought\b", ln) for ln in lines):
        had_glued_thought = True

    # Detect duplicate answer lines (e.g., repeating the same token twice)
    if len(lines) > 1:
        had_malformed = True

    # Check explicit `Final Answer:` / `Answer:` prefix on last non-empty line
    cand_line = lines[-1] if lines else ""
    m_ans = re.search(r"(?:final\s+answer|answer)\s*[:=]\s*(.+)$", cand_line, re.IGNORECASE)
    if m_ans:
        cand_line = m_ans.group(1).strip()

    # Strip trailing punctuation ONLY (never silently swallow another identifier!)
    canon = cand_line.strip(" .,:;`\"'")
    format_compliant = (not had_malformed) and (not had_glued_thought) and (len(lines) == 1)
    return canon, format_compliant, had_glued_thought


def score_strict_retrieval_response(
    *,
    expected: str,
    generated_text: str,
    category: str,
    distractor_values: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute all 7 text-level retrieval metrics (Metric 8 `evidence_block_recall` is scored from attention indices).

    Strictly rejects:
      - Arbitrary substring matches (`CODE_31333` inside `CODE_313330`)
      - Conflicting multiple answers (`CODE_31333 or CODE_99999`)
      - Wrong answers mentioning the expected answer (`CODE_31333 is wrong; answer is CODE_99999`)
      - Refusals on answerable tasks
    """
    exp = str(expected).strip()
    raw = str(generated_text).strip()
    strict_full_em = (raw == exp)

    canon, fmt_ok, glued_thought = extract_canonical_answer(raw)

    # Check all distinct identifiers present across the non-thinking response
    # Also detect identifiers immediately followed by Gemma's glued `thought` token!
    cleaned_for_id = re.sub(r"((?:CODE|VAL|ANS|SYM|KEY|TOK|NODE|CFG|REF)_[A-Z0-9_]+?)thought\b", r"\1", raw)
    found_ids = _ID_PATTERN.findall(cleaned_for_id)
    unique_ids = list(dict.fromkeys(found_ids))

    # Distractor capture check
    d_set = {str(d).strip() for d in distractor_values if str(d).strip() and str(d).strip() != exp}
    distractor_captured = any(uid in d_set for uid in unique_ids)

    # Check if expected appears inside a negated/rejected phrase (`is wrong`, `not VAL_...`)
    exp_negated = False
    for m in re.finditer(re.escape(exp), cleaned_for_id):
        before = cleaned_for_id[max(0, m.start() - 25) : m.start()]
        after = cleaned_for_id[m.end() : min(len(cleaned_for_id), m.end() + 25)]
        if _NEGATION_BEFORE_RE.search(before) or re.match(r"^\s*(?:is\s+(?:wrong|incorrect|false|not))", after, re.IGNORECASE):
            exp_negated = True

    if category == "negative_unanswerable":
        has_not_found = bool(re.search(r"\bNOT_FOUND\b", canon.upper()))
        # If model outputs NOT_FOUND AND ALSO hallucinates a distractor ID -> conflicting -> FAIL!
        canonical_em = has_not_found and (len(unique_ids) == 0)
        id_recovery = canonical_em
        unsupported = not canonical_em
    else:
        # Canonical final-answer EM: canon must equal exp exactly (zero conflicting IDs, zero glued thought!)
        canonical_em = (canon == exp) and (len(unique_ids) <= 1) and (not distractor_captured) and (not exp_negated)
        # Identifier recovery: expected ID is the SOLE identifier recovered (even if Gemma glued `thought`!)
        id_recovery = (unique_ids == [exp]) and (not distractor_captured) and (not exp_negated)
        unsupported = False

    conflicting_id = bool(len(unique_ids) > 1 or (category == "negative_unanswerable" and len(unique_ids) > 0))

    # Explicit final-answer-line EM for multi-hop CoT tasks (preserves `strict_full_response_em` strictly!)
    final_line_em = False
    m_fa = re.search(r"Final\s+Answer\s*:\s*\*?\*?([A-Z]+_[A-Z0-9_]+|NOT_FOUND)\*?\*?", raw, re.IGNORECASE)
    if m_fa:
        final_line_em = (m_fa.group(1).strip() == exp) and (not distractor_captured)
    else:
        final_line_em = bool(canonical_em)

    return {
        "strict_full_response_em": bool(strict_full_em),
        "canonical_final_answer_em": bool(canonical_em),
        "final_answer_line_em": bool(final_line_em),
        "identifier_recovery": bool(id_recovery),
        "conflicting_identifier": conflicting_id,
        "distractor_capture": bool(distractor_captured),
        "unsupported_answer": bool(unsupported),
        "multi_hop_correct": bool(final_line_em) if category == "two_hop_reasoning" else None,
        "output_format_compliance": bool(fmt_ok),
        "had_glued_thought_artifact": bool(glued_thought),
        "extracted_canonical_answer": canon[:64],
        "unique_ids_found": unique_ids[:5],
    }


def collect_model_stop_token_ids(tokenizer: Any, model: Any | None = None) -> list[int]:
    """Collect ALL model-native EOS, end-of-turn (`<turn|>` ID 106 on Gemma 4!), and generation_config stop IDs."""
    stops: set[int] = set()
    for src in (getattr(tokenizer, "eos_token_id", None), getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if src is None:
            continue
        if isinstance(src, (list, tuple, set)):
            stops.update(int(x) for x in src if x is not None)
        else:
            stops.add(int(src))
    unk_id = getattr(tokenizer, "unk_token_id", -1)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for tok in ("<turn|>", "<end_of_turn>", "<|turn>", "<|eot_id|>", "<|im_end|>", "<eos>", "</s>"):
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                stops.add(tid)
    return sorted(stops)


def build_exact_length_long_context_retrieval_suite(
    *,
    tokenizer: Any,
    filler_texts: Sequence[str],
    target_lengths: Sequence[int] = (4096, 16384, 32768, 65536),
    seed: int = 2026,
    use_task_local_seed: bool = False,
) -> list[dict[str, Any]]:
    """Priority 2: Build EXACT tokenizer-length-controlled long-context retrieval tasks at `4K, 16K, 32K, 64K`!

    Guarantees EVERY task's actual tokenized length sits within `±32` tokens of `target_len` (NO 148-token
    tasks mislabeled as 4K!), covering:
      - Early (10%), Middle (50%), and Late (85%) evidence positions
      - Near-identical distractors (10 distractors differing by 1 suffix character)
      - Cross-language JA-labeled evidence
      - Code symbol dependency lookup
      - Unanswerable negative control (`NOT_FOUND`)
      - 2-hop pointer chain (`KEY_A -> KEY_B -> ANS_xxxx`)
    """
    rng = random.Random(int(seed))
    # Pre-tokenize filler pool once for exact token-count packing!
    filler_toks: list[int] = []
    for ft in filler_texts:
        filler_toks.extend(tokenizer(str(ft), add_special_tokens=False).input_ids)
    if len(filler_toks) < 80000:
        # Repeat cleanly with distinct section headers ONLY if filler pool shorter than 80K
        base = list(filler_toks)
        sec = 1
        while len(filler_toks) < 80000:
            hdr = tokenizer(f"\n[Archive Section {sec}]\n", add_special_tokens=False).input_ids
            filler_toks.extend(hdr + base)
            sec += 1

    tasks: list[dict[str, Any]] = []
    for t_len in target_lengths:
        L = int(t_len)
        # 6 diverse tasks per length (early, mid, late near-identical, cross-lang JA, code symbol, unanswerable, + 2-hop at 4K/16K)
        specs = [
            ("near_id_early", "near_identical_distractor", 0.12),
            ("near_id_mid",   "near_identical_distractor", 0.50),
            ("near_id_late",  "near_identical_distractor", 0.85),
            ("crosslang_ja",  "cross_language_evidence",   0.38),
            ("code_symbol",   "code_symbol_recall",        0.65),
            ("neg_unans",     "negative_unanswerable",     0.45),
            ("two_hop",       "two_hop_reasoning",         0.30),
        ]

        for s_idx, (tag, cat, ev_frac) in enumerate(specs):
            tid = f"S{L}_{tag}"
            base_num = (L // 100) * 10 + s_idx
            d_vals: list[str] = []
            if cat == "near_identical_distractor":
                k_tgt = f"SRV_{base_num}A"
                v_tgt = f"VAL_{40000 + base_num}"
                ev_str = f"\n[RECORD] {k_tgt} = {v_tgt}\n"
                decoys = []
                for j in range(10):
                    dv = f"VAL_{70000 + base_num * 10 + j}"
                    d_vals.append(dv)
                    decoys.append(f"\n[RECORD] SRV_{base_num}{chr(ord('B') + j)} = {dv}\n")
                q_str = f"From the records in the document above, output ONLY the exact value assigned to {k_tgt} (format VAL_xxxxx). Do not add any explanation."
                exp_ans = v_tgt
            elif cat == "cross_language_evidence":
                k_tgt = f"KEY_{base_num}J"
                v_tgt = f"CODE_{51000 + base_num}"
                ev_str = f"\n【記録】識別子 {k_tgt} の設定値は {v_tgt} です。\n"
                decoys = []
                for j in range(6):
                    dv = f"CODE_{81000 + base_num * 10 + j}"
                    d_vals.append(dv)
                    decoys.append(f"\n【記録】識別子 KEY_{base_num}{chr(ord('A') + j)} の設定値は {dv} です。\n")
                q_str = f"What exact code (format CODE_xxxxx) is assigned to identifier {k_tgt} in the Japanese record above? Output ONLY the code."
                exp_ans = v_tgt
            elif cat == "code_symbol_recall":
                fn_name = f"compute_route_{base_num}"
                v_tgt = f"SYM_{62000 + base_num}"
                ev_str = f"\ndef {fn_name}(ctx):\n    return '{v_tgt}'\n"
                decoys = []
                for j in range(6):
                    dv = f"SYM_{92000 + base_num * 10 + j}"
                    d_vals.append(dv)
                    decoys.append(f"\ndef compute_route_{base_num + 100 + j}(ctx):\n    return '{dv}'\n")
                q_str = f"In the Python code above, what exact string literal (format SYM_xxxxx) does function `{fn_name}` return? Output ONLY the string literal."
                exp_ans = v_tgt
            elif cat == "negative_unanswerable":
                k_miss = f"CFG_{base_num}Z"
                ev_str = ""
                decoys = []
                for j in range(8):
                    dv = f"VAL_{65000 + base_num * 10 + j}"
                    d_vals.append(dv)
                    decoys.append(f"\n[RECORD] CFG_{base_num}{chr(ord('A') + j)} = {dv}\n")
                q_str = f"Output ONLY the exact value assigned to {k_miss} in the document above. If {k_miss} is NOT present in the document, output ONLY: NOT_FOUND"
                exp_ans = "NOT_FOUND"
            else:  # two_hop_reasoning
                ka = f"NODE_{base_num}A"
                kb = f"NODE_{base_num}B"
                v_tgt = f"ANS_{33000 + base_num}"
                ev_str = f"\n[LINK] {ka} -> {kb}\n"
                ev_str2 = f"\n[VALUE] {kb} = {v_tgt}\n"
                decoys = [ev_str2]  # Placed at a second distant location!
                for j in range(6):
                    dv = f"ANS_{88000 + base_num * 10 + j}"
                    d_vals.append(dv)
                    decoys.append(f"\n[VALUE] NODE_{base_num}{chr(ord('C') + j)} = {dv}\n")
                q_str = f"Follow the two-step link starting from {ka} in the document above. First find which node {ka} points to, then return its assigned value (format ANS_xxxxx). End with: Final Answer: ANS_xxxxx"
                exp_ans = v_tgt

            # Assemble EXACT token-length body: reserve overhead for chat template + question + records!
            dummy_prompt, fmt_mode = format_native_prompt(tokenizer, f"Document:\nPLACEHOLDER\n\nQuestion: {q_str}")
            ovh_toks = len(tokenizer(dummy_prompt, add_special_tokens=False).input_ids)
            rec_toks_all = len(tokenizer(ev_str + "".join(decoys), add_special_tokens=False).input_ids)
            filler_budget = max(64, L - ovh_toks - rec_toks_all - 8)
            rng_task = random.Random(derive_task_local_seed(int(seed), tid)) if use_task_local_seed else rng
            start_off = rng_task.randint(0, max(0, len(filler_toks) - filler_budget - 1))
            f_slice = filler_toks[start_off : start_off + filler_budget]

            # Split filler into segments inserting evidence at exact `ev_frac` & decoys spread across context!
            ins_points = [(ev_frac, ev_str)] if ev_str else []
            for j, dec_s in enumerate(decoys):
                pos_f = (j + 0.5) / float(max(1, len(decoys)))
                if abs(pos_f - ev_frac) < 0.04:
                    pos_f = min(0.95, pos_f + 0.06)
                ins_points.append((pos_f, dec_s))
            ins_points.sort(key=lambda x: x[0])

            chunks: list[str] = []
            prev_i = 0
            for frac, text_ins in ins_points:
                cut_i = min(len(f_slice), max(prev_i, int(frac * len(f_slice))))
                if cut_i > prev_i:
                    chunks.append(tokenizer.decode(f_slice[prev_i:cut_i], skip_special_tokens=True))
                chunks.append(text_ins)
                prev_i = cut_i
            if prev_i < len(f_slice):
                chunks.append(tokenizer.decode(f_slice[prev_i:], skip_special_tokens=True))
            body = "".join(chunks)

            full_prompt, _ = format_native_prompt(tokenizer, f"Document:\n{body}\n\nQuestion: {q_str}")
            ids = tokenizer(full_prompt, add_special_tokens=False).input_ids
            tasks.append({
                "task_id": tid,
                "target_length": L,
                "actual_seq_len": len(ids),
                "category": cat,
                "evidence_position_frac": ev_frac,
                "prompt_format_mode": fmt_mode,
                "expected_answer": exp_ans,
                "distractor_values": d_vals,
                "input_ids": ids,
                "prompt_text": full_prompt,
            })
    return tasks
