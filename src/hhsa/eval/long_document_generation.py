"""Held-out, explicitly controlled retrieval/generation probes. No model calls."""

import re
import unicodedata
from collections import Counter

FAMILIES = (
    "character_identity",
    "cross_chapter_reference",
    "foreshadowing",
    "translation_terminology",
    "numerical_date_fidelity",
    "contradiction_detection",
    "timeline_reconstruction",
    "editing_constraints",
    "multilingual_reference_alignment",
    "evidence_among_distractors",
)


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).split())


def score(prediction, task, dense_prediction=None):
    """Closed-answer metrics, not semantic entailment or an LLM judge."""
    answer = normalize(task["answer"])
    prediction = normalize(prediction)

    def units(s):
        return Counter(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s))

    expected = units(answer)
    got = units(prediction)
    overlap = sum((expected & got).values())
    exact = float(prediction == answer)
    entities = task.get("entities") or [answer]
    recall = sum(normalize(v) in prediction for v in entities) / len(entities)
    unsupported = sum((got - expected).values())
    terms = task.get("required_terms") or [answer]
    return {
        "exact_match": exact,
        "entity_recall": recall,
        "factual_consistency": overlap / max(1, sum((expected | got).values())),
        "terminology_consistency": sum(normalize(t) in prediction for t in terms)
        / len(terms),
        "constraint_satisfaction": float(exact and not unsupported),
        "unsupported_additions": unsupported,
        "dense_relative_delta": None
        if dense_prediction is None
        else exact - float(normalize(dense_prediction) == answer),
    }


def prompt_ids(tokenizer, prompt, chat):
    """Apply the model template once, then encode without added special tokens."""
    messages = [{"role": "user", "content": prompt}]
    text = (
        tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if chat
        else prompt
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    if not chat and bos is not None and (not ids or ids[0] != bos):
        ids.insert(0, bos)
    if not ids or (bos is not None and ids[:2] == [bos, bos]) or ids[-1] == eos:
        raise ValueError("invalid prompt boundary")
    return ids, {
        "chat_template": chat,
        "bos_id": bos,
        "eos_id": eos,
        "starts_with_bos": ids[0] == bos,
        "ends_with_eos": False,
    }


def tasks(row):
    if row["split"] != "dev_long" or row["language"] not in ("en", "ja"):
        raise ValueError("requires a held-out text")
    ja = row["language"] == "ja"
    salt = int(row["raw_sha256"][:6], 16)
    label = f"R-{salt % 8999 + 1000}"
    day = f"2031-07-{salt % 27 + 1:02d}"
    who = ("澪", "玲", "由紀")[salt % 3] if ja else ("Mira", "Rin", "Lena")[salt % 3]
    if ja:
        fixtures = [
            (f"港の記録係は{who}。", "記録係の名前だけを答えて。", who),
            (
                f"第一章で{label}を灯台に保管した。",
                f"終章で{label}を探す場所は？",
                "灯台",
            ),
            (
                "冒頭で、錆びた鍵だけが北門を開けると教わった。",
                "終章で北門を開けるために必要なものは？",
                "錆びた鍵",
            ),
            (
                "本書では ownership を「所有権」と訳す。",
                "ownership の指定訳は？",
                "所有権",
            ),
            (f"出航予定日：{day}", "出航予定日をYYYY-MM-DDで答えて。", day),
            (
                "北門は日没後も閉鎖された。",
                "「日没後に北門が開いた」は整合か矛盾か？",
                "矛盾",
            ),
            (
                "出発は3日、帰還は9日、到着は5日。",
                "出来事を時間順に「→」で連結して。",
                "出発→到着→帰還",
            ),
            (
                f"編集規則：船を舟に置き換え、番号{label}を末尾に付ける。",
                "「青い船」を規則通り編集して。",
                "青い舟" + label,
            ),
            (
                f"索引：{label} = Blue Pier = 青い桟橋",
                f"{label}の日本語名は？",
                "青い桟橋",
            ),
            (f"{label}は銅。隣の箱は金。別の箱は銀。", f"{label}の素材は？", "銅"),
        ]
    else:
        fixtures = [
            (f"{who} is the harbor clerk.", "Name the clerk.", who),
            (
                f"Chapter I: deposit {label} in the lighthouse.",
                f"Final chapter: where was {label} deposited?",
                "lighthouse",
            ),
            (
                "Only the rusty key can unlock the north gate.",
                "Which object will open the north gate at the finale?",
                "rusty key",
            ),
            (
                "Translate 所有権 as ownership throughout.",
                "What term translates 所有権?",
                "ownership",
            ),
            (f"Sailing date: {day}.", "Give the sailing date as YYYY-MM-DD.", day),
            (
                "The north gate remained shut after sunset.",
                "Is “the north gate opened after sunset” consistent or contradictory?",
                "contradictory",
            ),
            (
                "Depart day 3, return day 9, arrive day 5.",
                "Order the three event verbs using →.",
                "Depart→arrive→return",
            ),
            (
                f"Editing rule: replace boat with ship and append {label} without spaces.",
                "Edit “blue boat” as instructed.",
                "blue ship" + label,
            ),
            (
                f"Index: {label} = Blue Pier = 青い桟橋",
                f"English name of {label}?",
                "Blue Pier",
            ),
            (
                f"{label} is copper; adjacent boxes are silver and gold.",
                f"Material of {label}?",
                "copper",
            ),
        ]
    for family, (evidence, question, answer) in zip(FAMILIES, fixtures, strict=True):
        yield {
            "task_id": row["doc_id"] + "_" + family,
            "family": family,
            "language": row["language"],
            "parent_document_ids": [row["doc_id"]],
            "group_id": row["group_id"],
            "construction": "controlled_overlay",
            "evidence": evidence,
            "question": question,
            "answer": answer,
        }


def render(task, parent):
    if (
        parent["doc_id"] not in task["parent_document_ids"]
        or parent["split"] != "dev_long"
    ):
        raise ValueError("wrong parent")
    instruction = "答えのみ。" if task["language"] == "ja" else "Answer only."
    return "\n".join([task["evidence"], parent["text"], task["question"], instruction])
