"""Generation CLI for HHSA recall-grid datasets.

  python -m hhsa.recall_grid.cli gen \
      --out runs/recall_grid/dev_e_4k.jsonl.gz --split E --lengths 4096,8192 \
      --filler-jsonl data/train_corpus_v1/train.jsonl --seed 20261201 --lang en

Key discipline (recorded in docs/qsa_long_context_distillation.md and enforced here):
- filler documents come only from the requested split's partition of the filler corpus;
- evaluation splits (E/V/F1/F2) never share filler with training generation;
- solver verification must pass before anything is written;
- the dataset records full provenance: filler doc ids/hashes, seed, lengths, language.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .core import DENSITY
from .generator import generate_grid, load_filler_texts
from .io import write_dataset
from .solver import check_dataset
from .splits import SPLITS, assign_split, split_seed
from .tokenize import CharCountTokenizer, HFTokenizerAdapter


def load_filler_jsonl(path: Path) -> dict[str, str]:
    """Load a corpus JSONL (one document per line, text+doc_id fields) as {doc_id: text}."""
    texts: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            doc_id = rec.get("doc_id") or rec.get("id") or hashlib.sha256(rec["text"].encode()).hexdigest()[:16]
            if doc_id in texts:
                raise ValueError(f"duplicate doc_id {doc_id} in {path}")
            texts[doc_id] = rec["text"]
    if not texts:
        raise ValueError(f"no documents in {path}")
    return texts


def cmd_gen(args) -> int:
    texts = load_filler_jsonl(args.filler_jsonl)
    assigned = {doc_id: assign_split(doc_id, args.salt) for doc_id in texts}
    mine = {doc_id: texts[doc_id] for doc_id in texts if assigned[doc_id] == args.split}
    if args.domain is not None:
        # optional domain filter when the corpus carries one
        with open(args.filler_jsonl, encoding="utf-8") as f:
            domains = {}
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    doc_id = rec.get("doc_id") or rec.get("id") or hashlib.sha256(rec["text"].encode()).hexdigest()[:16]
                    domains[doc_id] = rec.get("domain")
        mine = {d: t for d, t in mine.items() if domains.get(d) in args.domain}
    if not mine:
        raise SystemExit(f"no filler documents assigned to split {args.split} (have {len(texts)} total)")
    counts = {s: sum(1 for v in assigned.values() if v == s) for s in SPLITS}
    print(f"filler split counts: {counts}; using {len(mine)} documents for split {args.split}", flush=True)

    filler, provenance = load_filler_texts(mine)
    if args.hf_tokenizer:
        from transformers import AutoTokenizer

        hf_tk = AutoTokenizer.from_pretrained(args.hf_tokenizer, revision=args.hf_revision)
        desc = f"{args.hf_tokenizer}@{args.hf_revision}" if args.hf_revision else str(args.hf_tokenizer)
        tok = HFTokenizerAdapter(hf_tk, desc=desc)
    else:
        tok = CharCountTokenizer(args.chars_per_token)
    lengths = [int(x) for x in args.lengths.split(",")]
    seed = split_seed(args.split, args.seed)
    meta, documents = generate_grid(filler=filler, lengths=lengths, seed=seed, tok=tok, density=args.density, lang=args.lang)

    solved, total, problems = check_dataset(documents)
    mismatch = [p for p in problems if not p.startswith("off-bin")]
    offbin = [p for p in problems if p.startswith("off-bin")]
    print(f"solver check: {solved}/{total} solvable; off-bin warnings: {len(offbin)}", flush=True)
    if mismatch:
        for p in mismatch[:10]:
            print(" ", p, flush=True)
        raise SystemExit("solver verification failed; refusing to write an unsolvable dataset")
    if offbin:
        print("WARNING: some items drifted outside their depth bin (small-doc density absorption):", flush=True)
        for p in offbin[:10]:
            print(" ", p, flush=True)

    meta["split"] = args.split
    meta["split_salt"] = args.salt
    meta["filler_source"] = str(args.filler_jsonl)
    meta["filler_doc_ids"] = provenance["doc_ids"]
    meta["off_bin_items"] = len(offbin)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_dataset(args.out, meta, documents)
    n_items = sum(len(d["items"]) for d in documents)
    print(f"wrote {len(documents)} documents / {n_items} items to {args.out}", flush=True)
    return 0


def cmd_check(args) -> int:
    from .io import read_dataset

    meta, documents = read_dataset(args.data)
    solved, total, problems = check_dataset(documents)
    print(f"check: {solved}/{total} items solved from the document text alone "
          f"(split {meta.get('split')}, lang {meta.get('lang')}, seed {meta.get('seed')})", flush=True)
    for p in problems[:10]:
        print(" ", p, flush=True)
    return 1 if any(not p.startswith("off-bin") for p in problems) else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("gen", help="generate a grid dataset")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--split", choices=SPLITS, required=True)
    gen.add_argument("--lengths", type=str, default="4096,8192")
    gen.add_argument("--filler-jsonl", type=Path, required=True)
    gen.add_argument("--seed", type=int, default=20261201)
    gen.add_argument("--lang", choices=("en", "ja"), default="en")
    gen.add_argument("--density", type=float, default=DENSITY)
    gen.add_argument("--chars-per-token", type=float, default=3.5)
    gen.add_argument("--hf-tokenizer", type=str, default=None, help="real HF tokenizer repo/path to size documents exactly")
    gen.add_argument("--hf-revision", type=str, default=None, help="optional pinned HF tokenizer revision")
    gen.add_argument("--salt", type=str, default="hhsa-recall-grid-v1")
    gen.add_argument("--domain", type=str, nargs="*", default=None, help="restrict filler to these corpus domains")
    gen.set_defaults(func=cmd_gen)

    chk = sub.add_parser("check", help="verify a dataset is solvable from text alone")
    chk.add_argument("--data", type=Path, required=True)
    chk.set_defaults(func=cmd_check)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
