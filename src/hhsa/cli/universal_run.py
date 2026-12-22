"""Common Model-Agnostic HHSA CLI (`python -m hhsa.cli.universal_run`).

Accepts ANY supported HF model (Qwen3, Qwen3.5, LFM3, LFM2.5 MoE, Gemma 4 E2B,
Gemma 4 12B Unified, Gemma 4 26B A4B) and executes the full unified pipeline:
  Load -> Discover -> Select Adapter -> Validate Capabilities -> Measure Sensitivity
  -> Strict Universal Calibration -> Universal Dispatch -> Real Sparse/KIVI/Shared-Proj Execution
  -> Audited Quality / Memory / Latency JSON Report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.core.indexer_guards import dump_strict_json
from hhsa.core.universal_pipeline import run_universal_hhsa_pipeline, run_universal_long_context_eval


def _load_model_auto(
    model_id: str,
    *,
    revision: str | None,
    dtype: torch.dtype,
    device: torch.device,
    trust_remote_code: bool,
) -> tuple[torch.nn.Module, Any, str]:
    cfg = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or ())]
    is_cond_gen = any("ConditionalGeneration" in a for a in archs)
    factory = AutoModelForImageTextToText if is_cond_gen else AutoModelForCausalLM
    # Preserve pre-quantized checkpoints (e.g. quant_method="gemma") without forcing BF16 overwrite!
    has_quant = getattr(cfg, "quantization_config", None) is not None
    load_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": trust_remote_code,
        "attn_implementation": "eager",
    }
    if not has_quant:
        load_kwargs["dtype"] = dtype
    model = factory.from_pretrained(model_id, **load_kwargs)
    model = model.eval().to(device)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    resolved_sha = str(getattr(cfg, "_commit_hash", None) or revision or "local")
    return model, tok, resolved_sha


def _build_tokens(tokenizer: Any, seq_len: int, device: torch.device, text_file: Path | None) -> torch.Tensor:
    if text_file is not None:
        if "test.jsonl" in str(text_file):
            raise PermissionError("Refusing to access sealed test.jsonl!")
        raw = text_file.read_text(encoding="utf-8")
    else:
        raw = (
            "Hybrid Hierarchical Sparse Attention preserves frozen backbone weights while adapting "
            "block selection budgets and KV cache quantization to arbitrary transformer geometries. "
        ) * 2048
    ids = tokenizer(raw, add_special_tokens=False, return_tensors="pt").input_ids
    while ids.shape[1] < seq_len:
        ids = torch.cat([ids, ids], dim=1)
    return ids[:, :seq_len].to(device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Universal Model-Agnostic HHSA End-to-End CLI")
    parser.add_argument("--model", required=True, help="HF model repo ID or local path")
    parser.add_argument("--revision", default=None, help="Pinned HF git revision SHA")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--kv-mode", default="auto", choices=("auto", "bf16", "kivi_k8v4", "kivi_k8v8", "kivi_k4v4", "shared_proj_int8", "shared_proj_int4"))
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--k-grid", default="", help="Comma-separated K candidates (e.g. 64,128,256)")
    parser.add_argument("--total-k-budget", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--decode-steps", type=int, default=4)
    parser.add_argument("--prefill-chunk-size", type=int, default=None, help="Unified chunked prefill size across 512..256K")
    parser.add_argument("--indexer-checkpoint", type=Path, default=None, help="Optional verified Indexer checkpoint (fail-closed)")
    parser.add_argument("--contexts", default="", help="Optional comma-separated context progression (uses atomic long-context runner)")
    parser.add_argument("--atomic-dir", type=Path, default=None, help="Directory for atomic per-unit long-context persistence")
    parser.add_argument("--text-file", type=Path, default=None, help="Optional dev/train text file (NEVER test.jsonl)")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--allow-multimodal", action="store_true")
    parser.add_argument("--skip-full-sha", action="store_true", help="Skip full-byte SHA-256 only for ultra-fast profiling")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    device = torch.device(args.device)
    model, tok, sha = _load_model_auto(
        args.model,
        revision=args.revision,
        dtype=dtype,
        device=device,
        trust_remote_code=args.trust_remote_code,
    )
    if args.contexts and args.atomic_dir is not None:
        ctx_list = [int(x) for x in args.contexts.split(",") if x.strip()]
        docs_by_ctx = {c: [("doc0", _build_tokens(tok, c, device, args.text_file))] for c in ctx_list}
        scorer = "learned_indexer" if args.indexer_checkpoint is not None else "attention_mass_oracle"
        manifest = run_universal_long_context_eval(
            model,
            docs_by_ctx,
            atomic_output_dir=args.atomic_dir,
            experiment_id=args.model.replace("/", "_"),
            arms=((f"hhsa_{args.kv_mode}", args.kv_mode, scorer),),
            prefill_chunk_size=int(args.prefill_chunk_size or 512),
            decode_steps=args.decode_steps,
            indexer_checkpoint_path=args.indexer_checkpoint,
            resume=True,
        )
        dump_strict_json(args.output_json, manifest)
        print(f"OK universal_run atomic long-ctx | status={manifest['overall_status']} | out={args.output_json}")
        return 0 if manifest["overall_status"] == "ok" else 1

    ids = _build_tokens(tok, args.seq_len, device, args.text_file)
    k_grid = [int(x) for x in args.k_grid.split(",") if x.strip()] if args.k_grid else None

    report = run_universal_hhsa_pipeline(
        model,
        ids,
        repo_or_name=args.model,
        revision_sha=sha,
        requested_kv_mode=args.kv_mode,
        candidate_k_grid=k_grid,
        total_k_budget=args.total_k_budget,
        block_size=args.block_size,
        decode_steps=args.decode_steps,
        prefill_chunk_size=args.prefill_chunk_size,
        strict_measured_only=True,
        allow_multimodal_inputs=args.allow_multimodal,
        compute_full_sha=not args.skip_full_sha,
        indexer_checkpoint_path=args.indexer_checkpoint,
    )
    dump_strict_json(args.output_json, report)
    print(
        f"OK universal_run | model={args.model} | adapter={report['adapter_selected']} "
        f"| parity={report['parity']['installed_dense_vs_native_max_abs']:.2e} "
        f"| dNLL={report['quality_and_perf']['delta_nll']:+.5f} "
        f"| fallback={report['execution_audit']['any_silent_fallback']} "
        f"| out={args.output_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
