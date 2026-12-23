"""Static code probes: controlled cross-file fixtures plus mined real references.

Distances count intervening *parent* tokens, not header or question tokens.
Tasks store slices, never copied or repeated padding. Parent files are inert.
"""

import re

from hhsa.data.long_dependency_sampler import dependency_edges
from hhsa.eval.long_document_generation import score

__all__ = ["DISTANCES", "FAMILIES", "render_ids", "score", "tasks"]

FAMILIES = (
    "definition_call_site",
    "signature_recovery",
    "class_inheritance",
    "interface_implementation",
    "config_runtime",
    "test_implementation",
    "cross_file_type",
    "return_argument",
    "binding_resolution",
    "identifier_disambiguation",
)
DISTANCES = (1024, 4096, 8192, 16384, 32768, 65536)


def probes(salt):
    symbol = "route_" + salt
    base = "Base_" + salt
    obj = "Packet_" + salt
    return [
        (
            f"core.py: def {symbol}(value): return value\nclient.py: def send(): return {symbol}(3)\nother.py: def skip(): return route(2)",
            f"Which function calls {symbol}?",
            "send",
        ),
        (
            f"core.py: def {symbol}(packet, *, retries=2): ...",
            f"client.py imports {symbol}. Recover the complete parameter list including parentheses.",
            "(packet, *, retries=2)",
        ),
        (
            f"base.py: class {base}: ...\nchild.py: class {obj}({base}): ...",
            f"Direct superclass of {obj}?",
            base,
        ),
        (
            f"api.go: type Writer interface {{ Write([]byte) error }}\nimpl.go: func (p {obj}) Write(b []byte) error {{ return nil }}\nfunc (q Buffer) Write() {{}}",
            "Which receiver implements Writer?",
            obj,
        ),
        (
            f'config.toml: {symbol}=27\nloader.py: timeout = int(cfg["{symbol}"])\nif timeout < 0: raise ValueError',
            "consumer.py: wait(timeout). What integer is passed?",
            "27",
        ),
        (
            f"lib.py: def {symbol}(x): return x+1\nspec.py: from lib import {symbol} as target\ndef test_increment(): assert target(3)==4",
            "Original function checked by test_increment?",
            symbol,
        ),
        (
            f'types.ts: export type {obj} = {{ id: string }};\napi.ts: import {{ {obj} as Payload }} from "./types";',
            "Original type of p in accept(p: Payload)?",
            obj,
        ),
        (
            f"calc.py: def {symbol}(x, y): return y-x",
            f"client.py: {symbol}(3, 11). Return value?",
            "8",
        ),
        (
            f'bridge.cpp: m.def("{symbol}", &dispatch_{salt});\nm.def("alternate", &dispatch_alt);',
            f"Python: bridge.{symbol}(). Name the C++ target.",
            "dispatch_" + salt,
        ),
        (
            f"alpha.py: limit=8\nbeta.py: limit=17\n{symbol}.py: from beta import limit as active",
            f"Which module defines {symbol}.active originally?",
            "beta",
        ),
    ]


def tasks(row, tokenizers):
    if row["language"] != "code" or row["split"] != "dev_long":
        raise ValueError("requires held-out code")
    text = row["text"]
    parent = row["doc_id"]
    common = {
        "group_id": row["group_id"],
        "parent_document_ids": [parent],
        "language": "code",
    }
    for model, tok in tokenizers.items():
        encoding = tok.encode(text, add_special_tokens=False)
        offsets = encoding.offsets
        for distance in DISTANCES:
            if len(encoding) < distance:
                continue
            stop = offsets[distance - 1][1]
            # The authoritative intervening token sequence is encoding.ids[:distance].
            for family, (evidence, question, answer) in zip(
                FAMILIES, probes(parent[-6:]), strict=True
            ):
                yield dict(
                    **common,
                    task_id=f"{parent}_{model}_{family}_{distance}",
                    family=family,
                    construction="controlled_overlay",
                    tokenizer=model,
                    distance_tokens=distance,
                    stop_char=stop,
                    evidence=evidence,
                    question=question,
                    answer=answer,
                )
    for start, end, name in sorted(dependency_edges(row), key=lambda e: e[0] - e[1])[
        :10
    ]:
        origin = next(
            f
            for f in row["file_boundaries_where_applicable"]
            if f["start"] <= start < f["end"]
        )
        if (
            len(
                re.findall(
                    r"\b(?:def|func|fn|function|class)\s+" + re.escape(name) + r"\s*\(",
                    text,
                )
            )
            != 1
        ):
            continue
        yield dict(
            **common,
            task_id=f"{parent}_real_{end}",
            family="definition_call_site",
            construction="static_lexical_reference",
            definition_char=start,
            caller_char=end,
            question=f"Which relative file path defines {name} called at character {end}?",
            answer=origin["path"],
        )


def render_ids(task, row, tokenizer):
    if row["doc_id"] not in task["parent_document_ids"] or row["split"] != "dev_long":
        raise ValueError("wrong parent")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    return (
        encode(task.get("evidence", "") + "\n")
        + encode(row["text"])[: task.get("distance_tokens")]
        + encode("\n" + task["question"] + " Answer only.")
    )
