"""Prebuild keyed CPU preprocessing caches for Phase 8C GAD/Recall distillation.

Generates portable `.pt` cache files keyed by:
  - Tokenizer repo & pinned revision (independent of local OS/mount paths)
  - Corpus / Recall Grid file SHA-256
  - Preprocessing parameters (block_size, max_seq_len, prompt template)

Upload the resulting directory to Modal Volume `/vol/data/prep_cache` so GPU
training containers achieve near-instant (<1s) startup cache hits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import yaml
from transformers import AutoTokenizer

from hhsa.recall_grid.tokenize import HFTokenizerAdapter
from hhsa.training.gad_recall_distillation import (
    load_or_build_general_tokenized_docs,
    load_or_build_synthetic_buckets,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("data/train_corpus_v2"))
    parser.add_argument(
        "--recall-file",
        type=Path,
        action="append",
        required=True,
        help="Recall Grid v2 train file(s) in exact config order",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("data/prep_cache"))
    parser.add_argument("--model-repo", type=str, default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument(
        "--model-revision",
        type=str,
        default="68c46c4b3498877f3ef123c856ecfde50c39f404",
    )
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=32768)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_repo, revision=args.model_revision, use_fast=True
    )
    tk_adapter = HFTokenizerAdapter(tokenizer, desc=args.model_repo)

    train_jsonl = args.train_dir / "train.jsonl"
    train_manifest = args.train_dir / "manifest.yaml"
    train_dataset_sha = None
    if train_manifest.is_file():
        m = yaml.safe_load(train_manifest.read_text(encoding="utf-8"))
        if isinstance(m, dict):
            train_dataset_sha = m.get("train_dataset_sha")

    docs, gen_info = load_or_build_general_tokenized_docs(
        train_jsonl,
        tokenizer,
        prep_cache_dir=args.cache_dir,
        model_repo=args.model_repo,
        model_revision=args.model_revision,
        train_dataset_sha=train_dataset_sha,
    )
    buckets, rec_info = load_or_build_synthetic_buckets(
        args.recall_file,
        tokenizer,
        tk_adapter,
        block_size=args.block_size,
        max_seq_len=args.max_seq_len,
        prep_cache_dir=args.cache_dir,
        model_repo=args.model_repo,
        model_revision=args.model_revision,
    )

    # Verify immediate cache hit parity
    docs_hit, gen_hit_info = load_or_build_general_tokenized_docs(
        train_jsonl,
        tokenizer,
        prep_cache_dir=args.cache_dir,
        model_repo=args.model_repo,
        model_revision=args.model_revision,
        train_dataset_sha=train_dataset_sha,
    )
    buckets_hit, rec_hit_info = load_or_build_synthetic_buckets(
        args.recall_file,
        tokenizer,
        tk_adapter,
        block_size=args.block_size,
        max_seq_len=args.max_seq_len,
        prep_cache_dir=args.cache_dir,
        model_repo=args.model_repo,
        model_revision=args.model_revision,
    )
    assert gen_hit_info["hit"] is True and docs_hit == docs
    assert rec_hit_info["hit"] is True and buckets_hit == buckets

    summary = {
        "cache_dir": str(args.cache_dir.as_posix()),
        "model_repo": args.model_repo,
        "model_revision": args.model_revision,
        "block_size": args.block_size,
        "max_seq_len": args.max_seq_len,
        "general_build": gen_info,
        "general_verify_hit": gen_hit_info,
        "recall_build": rec_info,
        "recall_verify_hit": rec_hit_info,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
