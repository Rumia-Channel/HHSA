"""Six-stage, volume-independent sampler. Only the four explicit fit shards are read.

The output is a sampling plan, not model results. Dependency difficulty is a
causal distance stratum for a retrieval probe, not evidence of a semantic link.
"""

import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path

from hhsa.data.document_family_dedup import rows

FIT = (
    "train_corpus_v3/train_fit.jsonl.gz",
    "train_corpus_v3_1/train_fit_v3_1_long.jsonl.gz",
    "train_corpus_v4/train_fit.jsonl.gz",
    "train_corpus_v4_1/train_fit.jsonl.gz",
)
LANGUAGES = {"ja": 0.35, "en": 0.35, "code": 0.30}
DOMAINS = {"literature": 0.30, "technical": 0.30, "nonfiction": 0.20, "law": 0.20}


def fit_rows(root=Path("data")):
    for filename in FIT:
        for row in rows(Path(root) / filename):
            yield dict(row, corpus=filename.split("/")[0])


def domain(row):
    raw = row["domain"]
    if row["language"] == "code":
        return "source_code"
    if "technical" in raw:
        return "technical"
    if "literature" in raw or raw == "en_long_book":
        return "literature"
    if "law" in raw or "parliamentary" in raw:
        return "law"
    return "nonfiction"


@dataclass(frozen=True)
class Config:
    languages: dict = field(default_factory=lambda: LANGUAGES.copy())
    domains: dict = field(default_factory=lambda: DOMAINS.copy())
    contexts: tuple = (4096, 8192, 16384, 32768, 65536)
    positions: tuple = (0.5, 0.75, 1.0)
    difficulty: dict = field(
        default_factory=lambda: {"near": 0.05, "medium": 0.35, "far": 0.85}
    )
    family_cap: int = 2
    tokenizer: str = "gemma4"

    def __post_init__(self):
        if (
            not self.languages.keys() <= LANGUAGES.keys()
            or not self.domains.keys() <= DOMAINS.keys()
        ):
            raise ValueError("unrecognized stratum")
        for weights in (self.languages, self.domains):
            if not any(weights.values()) or any(
                not isfinite(w) or w < 0 for w in weights.values()
            ):
                raise ValueError("invalid mixture")
        if (
            not self.contexts
            or min(self.contexts) < 2
            or self.family_cap < 1
            or not self.difficulty
            or not self.positions
            or any(not 0 < x <= 1 for x in (*self.positions, *self.difficulty.values()))
        ):
            raise ValueError("invalid sampling range")


def distribution(docs):
    result = defaultdict(Counter)
    for d in docs:
        c = result[d["language"] + "/" + d["domain"]]
        c["documents"] += 1
        c["tokens"] += d["tokens"]
    return dict(result)


def union_length(intervals):
    total = end = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def choose(rng, weights, available):
    keys = [k for k, w in weights.items() if w > 0 and k in available]
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


class HierarchicalSampler:
    def __init__(self, records, config=None):
        self.config = c = config or Config()
        self.groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        raw = []
        accepted = []
        seen = set()
        for r in records:
            lang = r["language"]
            dom = domain(r)
            family = r.get("family") or r["group_id"]
            if family.startswith("code_repo_"):
                family = "repo:" + family[10:].casefold()
            n = r.get("token_counts_by_model", {}).get(
                c.tokenizer,
                r.get("tokens_" + c.tokenizer, r.get(c.tokenizer + "_tokens", 0)),
            )
            d = {
                "doc_id": r["doc_id"],
                "language": lang,
                "domain": dom,
                "family": family,
                "tokens": n,
                "corpus": r.get("corpus"),
            }
            raw.append(d)
            if (
                r["split"] not in ("train_fit", "train_fit_v3_1_long")
                or n < min(c.contexts)
                or not c.languages.get(lang)
                or (lang != "code" and not c.domains.get(dom))
                or d["doc_id"] in seen
            ):
                continue
            seen.add(d["doc_id"])
            accepted.append(d)
            self.groups[lang][dom][family].append(d)
        self.raw = distribution(raw)
        self.accepted = distribution(accepted)
        self.tokens = sum(d["tokens"] for d in accepted)

    def sample(self, count, seed=42, matched=False):
        """Return at most count windows (count EN/JA pairs if matched).

        The cap applies globally per plan; exhausted strata are removed rather
        than violating the cap. Pair members share all stages except family.
        """
        rng = random.Random(seed)
        c = self.config
        uses = Counter()
        doc_uses = Counter()
        intervals = defaultdict(list)
        plan = []
        for _ in range(count):
            available = {}
            for lang, domains in self.groups.items():
                choices = {
                    d: [f for f in groups if uses[f] < c.family_cap]
                    for d, groups in domains.items()
                }
                if any(choices.values()):
                    available[lang] = {d: fs for d, fs in choices.items() if fs}
            if not available:
                break
            if matched:
                langs = ["en", "ja"]
                common = available.get("en", {}).keys() & available.get("ja", {}).keys()
                viable = {
                    d
                    for d in common
                    if len(set(available["en"][d] + available["ja"][d])) >= 2
                }
                if not viable:
                    break
                dom = choose(rng, c.domains, viable)
            else:
                langs = [choose(rng, c.languages, available)]
                dom = (
                    "source_code"
                    if langs[0] == "code"
                    else choose(rng, c.domains, available[langs[0]])
                )
            selected = []
            for lang in langs:
                fs = available[lang][dom]
                if matched and lang == "en" and len(available["ja"][dom]) == 1:
                    fs = [f for f in fs if f not in available["ja"][dom]]
                if selected:
                    fs = [f for f in fs if f != selected[0]["family"]]
                least = min(uses[f] for f in fs)
                family = rng.choice([f for f in fs if uses[f] == least])
                docs = self.groups[lang][dom][family]
                least = min(doc_uses[d["doc_id"]] for d in docs)
                selected.append(
                    rng.choice([d for d in docs if doc_uses[d["doc_id"]] == least])
                )
            context = rng.choice(
                [n for n in c.contexts if all(n <= d["tokens"] for d in selected)]
            )
            position = rng.choice(c.positions)
            query = max(1, int(context * position) - 1)
            level = rng.choice(list(c.difficulty))
            distance = max(1, round(query * c.difficulty[level]))
            for d in selected:
                start = rng.randint(0, d["tokens"] - context)
                intervals[d["doc_id"]].append((start, start + context))
                uses[d["family"]] += 1
                doc_uses[d["doc_id"]] += 1
                plan.append(
                    dict(
                        d,
                        start=start,
                        context=context,
                        position=position,
                        query=query,
                        difficulty=level,
                        key=query - distance,
                    )
                )
        sampled = distribution(dict(d, tokens=d["context"]) for d in plan)
        total = sum(d["context"] for d in plan)
        unique = sum(map(union_length, intervals.values()))
        report = {
            "config": asdict(c),
            "raw": self.raw,
            "accepted": self.accepted,
            "sampled": sampled,
            "unique_documents": len(doc_uses),
            "unique_families": len(uses),
            "family_counts": dict(uses),
            "unique_training_tokens": unique,
            "token_coverage": unique / self.tokens if self.tokens else 0,
            "oversampling_ratios": {
                k: sampled.get(k, {}).get("tokens", 0)
                * self.tokens
                / (v["tokens"] * total)
                if total
                else 0
                for k, v in self.accepted.items()
            },
            "requested": count * (2 if matched else 1),
            "emitted": len(plan),
            "matched": matched,
            "seed": seed,
            "stages": {
                k: dict(Counter(d[k] for d in plan))
                for k in (
                    "language",
                    "domain",
                    "family",
                    "context",
                    "position",
                    "difficulty",
                )
            },
        }
        return plan, report
