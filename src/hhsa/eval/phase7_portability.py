"""Run the Phase 7 Dense/Oracle portability check on pretrained Base weights."""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.adapters.hybrid import Gemma4Adapter, Lfm25MoEAdapter, Lfm3Adapter, Qwen35Adapter
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig, OracleDiagnostics
from hhsa.utils.device import get_environment_info, set_seed
from hhsa.utils.run_log import make_run_record, save_run_manifest


@dataclass(frozen=True)
class Host:
    repo: str
    revision: str
    adapter: type[Qwen35Adapter] | type[Lfm3Adapter] | type[Lfm25MoEAdapter] | type[Gemma4Adapter]
    cache_argument: str
    remote_code: bool = False


HOSTS = {
    "qwen35": Host(
        "Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", Qwen35Adapter, "cache"
    ),
    "qwen35-9b": Host(
        "Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404", Qwen35Adapter, "cache"
    ),
    "lfm3": Host(
        "LiquidAI/LFM3-1.7B-Base", "7bca5038823c0d0f14efe06439109354a10e014c",
        Lfm3Adapter, "past_key_values", remote_code=True,
    ),
    # Target B MoE precursor: LiquidAI LFM2.5-8B-A1B-Base (6 Full-Attn + 18 Short-Conv, 32 Experts Top-4, 128K)
    "lfm25-8b-a1b": Host(
        "LiquidAI/LFM2.5-8B-A1B-Base", "6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8",
        Lfm25MoEAdapter, "past_key_values", remote_code=True,
    ),
    # Gemma 4 E2B: global (full-attention) head_dim=512, MQA Hkv=1, and trailing
    # KV-shared layers that reuse the last full-attention layer's K/V.
    "gemma4-e2b": Host(
        "google/gemma-4-E2B", "433813a669639fd7eaa83155828e9000ed357d53", Gemma4Adapter, "cache"
    ),
    # Same architecture on the 4-bit QAT (quantized, then unquantized to BF16) checkpoint.
    "gemma4-e2b-qat": Host(
        "google/gemma-4-E2B-it-qat-q4_0-unquantized",
        "6befbaca7398925921802abd1f277b495b78b738", Gemma4Adapter, "cache",
    ),
    # FINAL TARGET A: Gemma 4 12B Unified QAT (Global 8 layers Hkv=1 D=512 k_eq_v=True + SWA 40 layers, 256K, Text/Image/Video/Audio)
    "gemma4-12b-qat": Host(
        "google/gemma-4-12B-it-qat-q4_0-unquantized",
        "b6ed86275a6a5735884e208bfed95b445a684ca2", Gemma4Adapter, "cache",
    ),
    # FINAL TARGET B: Gemma 4 26B A4B MoE QAT (Global 5 layers Hkv=2 D=512 k_eq_v=True + SWA 25 layers, 128 Experts Top-8, 256K, Text/Image/Video)
    "gemma4-26b-a4b-qat": Host(
        "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized",
        "f1e06dc520982d9b9edd76859fdb7ab209449949", Gemma4Adapter, "cache",
    ),
}
SEED = 42
SMOKE_LENGTH = 32
DECODE_STEPS = 3
DEV_LENGTH = 320
BLOCK_SIZE = 4
SMOKE_K = 16
DEV_K = 128
DOMAINS = ("ja", "en", "code")


def _dev_samples(dev_path: Path) -> list[dict[str, Any]]:
    samples = {}
    with dev_path.open(encoding="utf-8") as stream:
        for line in stream:
            doc = json.loads(line)
            if doc["split"] != "dev":
                raise ValueError("Phase 7 portability must not use non-dev documents")
            if doc["domain"] in DOMAINS:
                samples.setdefault(doc["domain"], doc)
            if len(samples) == len(DOMAINS):
                return [samples[domain] for domain in DOMAINS]
    raise ValueError(f"Expected a dev document from each of {DOMAINS}")


def _logit_diff(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    delta = (actual.float() - expected.float()).abs()
    maximum = float(delta.max().item())
    mean = float(delta.mean().item())
    if not math.isfinite(maximum) or not math.isfinite(mean):
        raise AssertionError("Non-finite logits")
    return {"max_abs": maximum, "mean_abs": mean}


def _nll(logits: torch.Tensor, tokens: torch.Tensor) -> float:
    loss = F.cross_entropy(logits[0, :-1].float(), tokens[0, 1:])
    nll = float(loss.item())
    if not math.isfinite(nll):
        raise AssertionError("Non-finite dev NLL")
    return nll


def _decode(model: torch.nn.Module, tokens: torch.Tensor, cache_argument: str) -> torch.Tensor:
    split = tokens.shape[1] - DECODE_STEPS
    output = model(input_ids=tokens[:, :split], use_cache=True)
    cache = getattr(output, cache_argument)
    chunks = [output.logits]
    for col in range(split, tokens.shape[1]):
        output = model(input_ids=tokens[:, col : col + 1], use_cache=True, **{cache_argument: cache})
        chunks.append(output.logits)
    return torch.cat(chunks, dim=1)


def _assert_drift(
    result: dict[str, float], native: dict[str, float], *, max_margin: float, mean_margin: float
) -> None:
    # Compare to the native BF16 model's own prefill/decode numerical drift.
    assert result["max_abs"] <= native["max_abs"] + max_margin, result
    assert result["mean_abs"] <= native["mean_abs"] + mean_margin, result


@torch.inference_mode()
def _validate(
    host: Host, model_dir: Path, samples: list[dict[str, Any]], device: torch.device,
    metrics: dict[str, Any],
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model_factory = AutoModelForCausalLM if host.remote_code else AutoModelForImageTextToText
    model, loading = model_factory.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=host.remote_code,
        attn_implementation="eager", dtype=torch.bfloat16, output_loading_info=True,
    )
    metrics["loading"] = {key: sorted(str(item) for item in value) for key, value in loading.items()}
    assert not loading["missing_keys"] and not loading["mismatched_keys"], metrics["loading"]
    model = model.eval().to(device)
    adapter = host.adapter()
    layers = adapter.full_attention_layers(model)
    metrics["model_spec"] = asdict(adapter.get_model_spec(model))
    metrics["full_attention_layers"] = list(layers)

    tokenized = []
    for doc in samples:
        tokens = tokenizer(
            doc["text"], add_special_tokens=False, truncation=True, max_length=DEV_LENGTH, return_tensors="pt"
        ).input_ids.to(device)
        assert tokens.shape == (1, DEV_LENGTH), doc["doc_id"]
        tokenized.append(tokens)

    if tokenized:
        tokens = tokenized[0][:, :SMOKE_LENGTH]
    else:
        # Use real tokenizer IDs without consuming any evaluation documents.
        tokens = tokenizer(
            "A causal language model predicts the next token from preceding context. " * 8,
            add_special_tokens=False, truncation=True, max_length=SMOKE_LENGTH, return_tensors="pt",
        ).input_ids.to(device)
        assert tokens.shape == (1, SMOKE_LENGTH)
    prefix = SMOKE_LENGTH - 2 * BLOCK_SIZE
    changed = tokens.clone()
    changed[:, prefix:] = tokens[:, : SMOKE_LENGTH - prefix]
    assert not torch.equal(changed, tokens)

    def logits(ids: torch.Tensor) -> torch.Tensor:
        return model(input_ids=ids, use_cache=False).logits

    native = logits(tokens)
    native_seq = _decode(model, tokens, host.cache_argument)
    metrics["native_prefill_decode"] = _logit_diff(native_seq, native)
    # Native dev controls are measured before installing HHSA, with identical raw samples per host.
    dense_nll = [_nll(logits(ids), ids) for ids in tokenized]

    adapter.install(model)
    try:
        dense = logits(tokens)
        dense_seq = _decode(model, tokens, host.cache_argument)
        metrics["adapter_vs_native_prefill"] = _logit_diff(dense, native)
        metrics["adapter_vs_native_cached"] = _logit_diff(dense_seq, native_seq)
        for stage in ("adapter_vs_native_prefill", "adapter_vs_native_cached"):
            assert metrics[stage]["max_abs"] == 0.0, (stage, metrics[stage])
        metrics["adapter_prefill_decode"] = _logit_diff(dense_seq, dense)
        metrics["dense_prefix_causality"] = _logit_diff(logits(changed)[:, :prefix], dense[:, :prefix])
        assert metrics["dense_prefix_causality"]["max_abs"] == 0.0

        adapter.set_attention_backend(OracleAttentionBackend(OracleConfig("block_oracle_sum", SMOKE_LENGTH, BLOCK_SIZE)))
        metrics["oracle_dense_limit"] = _logit_diff(logits(tokens), native)
        assert metrics["oracle_dense_limit"]["max_abs"] == 0.0

        adapter.set_attention_backend(OracleAttentionBackend(OracleConfig("block_oracle_sum", SMOKE_K, BLOCK_SIZE)))
        sparse = logits(tokens)
        metrics["oracle_prefix_causality"] = _logit_diff(logits(changed)[:, :prefix], sparse[:, :prefix])
        assert metrics["oracle_prefix_causality"]["max_abs"] == 0.0
        metrics["oracle_prefill_decode"] = _logit_diff(_decode(model, tokens, host.cache_argument), sparse)
        _assert_drift(metrics["oracle_prefill_decode"], metrics["native_prefill_decode"], max_margin=0.5, mean_margin=0.05)
        metrics["oracle_vs_dense_sparse_rows"] = _logit_diff(sparse[:, SMOKE_K:], dense[:, SMOKE_K:])
        assert metrics["oracle_vs_dense_sparse_rows"]["max_abs"] > 0.0

        if tokenized:
            diagnostics = OracleDiagnostics(DEV_K)
            adapter.set_attention_backend(
                OracleAttentionBackend(OracleConfig("block_oracle_sum", DEV_K, BLOCK_SIZE), diagnostics=diagnostics)
            )
            rows = []
            for doc, ids, baseline in zip(samples, tokenized, dense_nll, strict=True):
                candidate = _nll(logits(ids), ids)
                rows.append({
                    "doc_id": doc["doc_id"], "domain": doc["domain"], "text_sha256": doc["text_sha256"],
                    "dense_nll": baseline, "oracle_nll": candidate, "delta_nll": candidate - baseline,
                })
            metrics["dev_samples"] = rows
            metrics["delta_nll"] = sum(row["delta_nll"] for row in rows) / len(rows)
            metrics["oracle_diagnostics"] = summary = diagnostics.summary()
            assert set(summary["layers"]) == set(map(str, layers)), summary
            assert summary["global"]["effective_tokens_max"] == DEV_K, summary
    finally:
        adapter.uninstall(model)

    metrics["uninstalled_vs_native"] = _logit_diff(logits(tokens), native)
    assert metrics["uninstalled_vs_native"]["max_abs"] == 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=HOSTS)
    parser.add_argument("--model-root", type=Path, required=True, help="Root of local org/model/revision folders")
    parser.add_argument("--run-dir", type=Path, required=True, help="A new run directory; never overwritten")
    parser.add_argument("--dev-corpus", type=Path, default=Path("data/eval_corpus_v1"))
    parser.add_argument("--device", choices=("xpu", "cuda"), default="xpu")
    parser.add_argument("--smoke-only", action="store_true", help="Check model and cache behavior without reading dev data")
    args = parser.parse_args()
    host = HOSTS[args.host]
    accelerator = getattr(torch, args.device)
    if not accelerator.is_available() or not accelerator.is_bf16_supported():
        parser.error(f"{args.device}:0 must be available and support BF16")
    device = torch.device(args.device, 0)
    env = get_environment_info(device)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    model_dir = args.model_root / host.repo / host.revision
    config = {
        "repo": host.repo, "model_path": str(model_dir), "dtype": "bfloat16", "batch_size": 1,
        "sequence_length": SMOKE_LENGTH if args.smoke_only else DEV_LENGTH,
        "eval_split": None if args.smoke_only else "dev", "baseline": "native eager",
        "block_size": BLOCK_SIZE, "token_budget": SMOKE_K if args.smoke_only else DEV_K,
        "smoke_length": SMOKE_LENGTH,
        "smoke_budget": SMOKE_K, "decode_steps": DECODE_STEPS,
        "oracle_decode_max_margin": 0.5, "oracle_decode_mean_margin": 0.05,
    }
    metrics: dict[str, Any] = {}
    status = "failed"
    failure = None
    dataset_sha = None
    try:
        set_seed(SEED)
        samples = []
        if not args.smoke_only:
            with (args.dev_corpus / "manifest.yaml").open(encoding="utf-8") as stream:
                dataset_sha = yaml.safe_load(stream)["dataset_sha"]
            samples = _dev_samples(args.dev_corpus / "dev.jsonl")
        _validate(host, model_dir, samples, device, metrics)
        status = "passed"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        path = args.run_dir / "manifest.yaml"
        save_run_manifest(args.run_dir, make_run_record(
            run_id=args.run_dir.name, phase=7, status=status, seed=SEED, environment=env,
            model_sha=host.revision, tokenizer_sha=host.revision, dataset_sha=dataset_sha,
            config=config, metrics=metrics, failure_reason=failure, artifact_paths=[path.as_posix()],
            command=shlex.join([sys.executable, "-m", "hhsa.eval.phase7_portability", *sys.argv[1:]]),
            notes="Short Dense/Oracle portability check; neither a quality gate nor a performance benchmark.",
        ))
    print(f"{host.repo}: {status}; {path}")


if __name__ == "__main__":
    main()
