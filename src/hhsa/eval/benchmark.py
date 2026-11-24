"""Phase 0 baseline SDPA latency, TTFT, decode, VRAM, and KV-bytes benchmarking."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.utils.device import (
    empty_cache,
    get_device,
    get_environment_info,
    max_memory_allocated,
    max_memory_reserved,
    reset_peak_memory_stats,
    set_seed,
    synchronize,
)
from hhsa.utils.run_log import save_json


def _stats_summary(samples: list[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _measure_cache_kv_bytes(cache: DynamicCache) -> tuple[int, int]:
    """Measure total KV tensor bytes and cached sequence length from DynamicCache."""
    total_bytes = 0
    seq_len = 0
    if hasattr(cache, "layers") and cache.layers:
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None:
                total_bytes += int(layer.keys.numel() * layer.keys.element_size())
                seq_len = int(layer.keys.shape[-2])
            if getattr(layer, "values", None) is not None:
                total_bytes += int(layer.values.numel() * layer.values.element_size())
        return total_bytes, seq_len
    # Legacy DynamicCache fallback
    for k, v in zip(getattr(cache, "key_cache", []), getattr(cache, "value_cache", [])):
        total_bytes += int(k.numel() * k.element_size() + v.numel() * v.element_size())
        seq_len = int(k.shape[-2])
    return total_bytes, seq_len


@torch.no_grad()
def _run_single_iter(
    model: torch.nn.Module,
    input_ids: torch.LongTensor,
    gen_tokens: int,
    device: torch.device,
    *,
    decode_yield_every: int = 8,
    decode_yield_s: float = 0.01,
) -> dict[str, float]:
    cache = DynamicCache(config=model.config)
    synchronize(device)

    t0 = time.perf_counter()
    out = model(
        input_ids=input_ids,
        cache=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    synchronize(device)
    t_prefill = time.perf_counter()

    next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    synchronize(device)
    t_first_tok = time.perf_counter()

    decode_steps_ms: list[float] = []
    total_yield_s = 0.0
    cur_pos = input_ids.shape[1]
    for step_idx in range(max(0, gen_tokens - 1)):
        td0 = time.perf_counter()
        pos_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        step_out = model(
            input_ids=next_token,
            position_ids=pos_ids,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        next_token = torch.argmax(step_out.logits[:, -1, :], dim=-1, keepdim=True)
        synchronize(device)
        td1 = time.perf_counter()
        decode_steps_ms.append((td1 - td0) * 1000.0)
        cur_pos += 1
        if decode_yield_every > 0 and decode_yield_s > 0.0 and (step_idx + 1) % decode_yield_every == 0:
            ty0 = time.perf_counter()
            time.sleep(decode_yield_s)
            total_yield_s += time.perf_counter() - ty0

    t_end = time.perf_counter()
    kv_bytes, kv_seq_len = _measure_cache_kv_bytes(cache)
    del cache, out

    prefill_ms = (t_prefill - t0) * 1000.0
    ttft_ms = (t_first_tok - t0) * 1000.0
    e2e_ms = ((t_end - t0) - total_yield_s) * 1000.0
    decode_ms_per_token = float(np.mean(decode_steps_ms)) if decode_steps_ms else 0.0

    return {
        "prefill_ms": prefill_ms,
        "ttft_ms": ttft_ms,
        "decode_ms_per_token": decode_ms_per_token,
        "e2e_ms": e2e_ms,
        "kv_bytes": float(kv_bytes),
        "kv_seq_len": float(kv_seq_len),
    }


def run_phase0_benchmark(
    config_path: Path, corpus_dir: Path, out_dir: Path, prefer_device: str | None = None
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seeds"][0]))
    device = get_device(prefer_device)
    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    bm_cfg = cfg["eval"]["benchmark"]
    safety_cfg = cfg.get("gpu_safety", {})

    gen_tokens = int(bm_cfg["gen_tokens"])
    base_warmup = int(bm_cfg["warmup"])
    base_iters = int(bm_cfg["iters"])
    max_stage_sec = float(bm_cfg["max_stage_seconds"])
    fallback_warmup = int(bm_cfg["fallback_warmup"])
    fallback_iters = int(bm_cfg["fallback_iters"])

    inter_iter_cooldown_s = float(safety_cfg.get("inter_iter_cooldown_ms", 200)) / 1000.0
    max_vram_fraction = float(safety_cfg.get("max_vram_fraction", 0.75))
    max_safe_prefill_ms = float(safety_cfg.get("max_safe_prefill_ms", 1200.0))
    tdr_escalation_guard_ms = float(safety_cfg.get("tdr_escalation_guard_ms", 1500.0))

    total_vram = get_environment_info(device).get("vram_total_bytes")

    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_repo,
        revision=model_rev,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    dev_docs = load_corpus_split(corpus_dir, "dev")
    # Concatenate English dev docs as deterministic realistic prompt source
    base_ids: list[int] = []
    for doc in dev_docs:
        if doc["domain"] == "en":
            base_ids.extend(tokenizer.encode(doc["text"], add_special_tokens=False))
        if len(base_ids) >= 32768:
            break

    max_pos = int(model.config.max_position_embeddings)
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    elem_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4
    theoretical_kv_bpt = (
        2
        * int(model.config.num_hidden_layers)
        * int(model.config.num_key_value_heads)
        * int(head_dim)
        * elem_bytes
    )

    by_length: dict[str, Any] = {}
    prev_ok_len: int | None = None
    prev_ok_prefill_ms: float | None = None
    stop_escalating = False
    stop_reason: str | None = None

    for seq_len in cfg["sequence_lengths"]:
        seq_len = int(seq_len)
        # Ensure N + gen_tokens <= max_position_embeddings
        effective_input_len = min(seq_len, max_pos - gen_tokens)

        if seq_len >= 16384:
            projected_prefill_ms = (
                prev_ok_prefill_ms * ((effective_input_len / prev_ok_len) ** 1.7)
                if (prev_ok_len and prev_ok_prefill_ms is not None)
                else None
            )
            if stop_escalating or (
                projected_prefill_ms is not None and projected_prefill_ms > tdr_escalation_guard_ms
            ):
                if stop_reason == "vram":
                    guard_status = "skipped_vram_guard"
                    reason = (
                        f"Skipped N={seq_len} to protect display GPU: prior length N={prev_ok_len} "
                        f"exceeded max_vram_fraction={max_vram_fraction:.2f}"
                    )
                else:
                    guard_status = "skipped_tdr_guard"
                    proj_str = f"{projected_prefill_ms:.1f}ms" if projected_prefill_ms is not None else "n/a"
                    reason = (
                        f"Skipped N={seq_len} to protect display GPU from Windows WDDM TDR reset: "
                        f"projected_prefill={proj_str} > guard={tdr_escalation_guard_ms:.1f}ms "
                        f"(prior N={prev_ok_len} prefill={prev_ok_prefill_ms}ms)"
                    )
                print(f"[Bench N={seq_len}] {guard_status}: {reason}", flush=True)
                by_length[str(seq_len)] = {
                    "requested_seq_len": seq_len,
                    "effective_input_len": effective_input_len,
                    "gen_tokens": gen_tokens,
                    "status": guard_status,
                    "reason": reason,
                    "prefill_ms": None,
                    "ttft_ms": None,
                    "decode_ms_per_token": None,
                    "e2e_ms": None,
                    "peak_allocated_vram_bytes": None,
                    "peak_reserved_vram_bytes": None,
                    "kv_bytes_per_token_measured": None,
                    "kv_bytes_per_token_theoretical": theoretical_kv_bpt,
                }
                continue

        prompt_ids = (base_ids * ((effective_input_len // len(base_ids)) + 1))[:effective_input_len]
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        empty_cache(device)
        reset_peak_memory_stats(device)

        try:
            # Probe 1 iteration to check OOM, wall-clock guard, and display-GPU TDR/VRAM bounds
            probe = _run_single_iter(model, input_tensor, gen_tokens, device)
            probe_alloc = max_memory_allocated(device)
            single_sec = probe["e2e_ms"] / 1000.0
            if (base_warmup + base_iters) * single_sec > max_stage_sec:
                warmup = fallback_warmup
                iters = fallback_iters
            else:
                warmup = base_warmup
                iters = base_iters

            local_cooldown_s = inter_iter_cooldown_s
            vram_exceeded = bool(
                total_vram and probe_alloc and probe_alloc > max_vram_fraction * total_vram
            )
            tdr_near = probe["prefill_ms"] > max_safe_prefill_ms
            if vram_exceeded or tdr_near:
                stop_escalating = True
                stop_reason = "vram" if vram_exceeded else "tdr"
                warmup = min(warmup, fallback_warmup)
                iters = min(iters, fallback_iters)
                local_cooldown_s = max(inter_iter_cooldown_s * 2.0, 0.4)

            if local_cooldown_s > 0.0:
                time.sleep(local_cooldown_s)

            # Run remaining warmup (probe counts as warmup 1)
            for _ in range(max(0, warmup - 1)):
                _run_single_iter(model, input_tensor, gen_tokens, device)
                if local_cooldown_s > 0.0:
                    time.sleep(local_cooldown_s)

            empty_cache(device)
            reset_peak_memory_stats(device)

            prefills, ttfts, decodes, e2es = [], [], [], []
            measured_kv_bpt = None
            for _ in range(iters):
                m = _run_single_iter(model, input_tensor, gen_tokens, device)
                prefills.append(m["prefill_ms"])
                ttfts.append(m["ttft_ms"])
                decodes.append(m["decode_ms_per_token"])
                e2es.append(m["e2e_ms"])
                if m["kv_seq_len"] > 0:
                    measured_kv_bpt = m["kv_bytes"] / m["kv_seq_len"]
                if local_cooldown_s > 0.0:
                    time.sleep(local_cooldown_s)

            peak_alloc = max_memory_allocated(device)
            peak_resv = max_memory_reserved(device)
            entry = {
                "requested_seq_len": seq_len,
                "effective_input_len": effective_input_len,
                "gen_tokens": gen_tokens,
                "warmup": warmup,
                "iters": iters,
                "cooldown_ms": round(local_cooldown_s * 1000.0, 1),
                "decode_yield_every": 8,
                "decode_yield_ms": 10.0,
                "status": "ok",
                "prefill_ms": _stats_summary(prefills),
                "ttft_ms": _stats_summary(ttfts),
                "decode_ms_per_token": _stats_summary(decodes),
                "e2e_ms": _stats_summary(e2es),
                "peak_allocated_vram_bytes": peak_alloc,
                "peak_reserved_vram_bytes": peak_resv,
                "kv_bytes_per_token_measured": measured_kv_bpt,
                "kv_bytes_per_token_theoretical": theoretical_kv_bpt,
            }
            prev_ok_len = effective_input_len
            prev_ok_prefill_ms = entry["prefill_ms"]["median"]
            print(
                f"[Bench N={seq_len} (in={effective_input_len})] warmup={warmup} iters={iters} | "
                f"prefill_med={entry['prefill_ms']['median']:.1f}ms "
                f"decode_med={entry['decode_ms_per_token']['median']:.2f}ms/tok "
                f"peak_alloc={peak_alloc}",
                flush=True,
            )
            by_length[str(seq_len)] = entry
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            msg = str(exc).lower()
            if (
                isinstance(exc, torch.OutOfMemoryError)
                or "out of memory" in msg
                or "out_of_device_memory" in msg
            ):
                empty_cache(device)
                by_length[str(seq_len)] = {
                    "requested_seq_len": seq_len,
                    "effective_input_len": effective_input_len,
                    "gen_tokens": gen_tokens,
                    "status": "oom",
                    "prefill_ms": None,
                    "ttft_ms": None,
                    "decode_ms_per_token": None,
                    "e2e_ms": None,
                    "peak_allocated_vram_bytes": max_memory_allocated(device),
                    "peak_reserved_vram_bytes": max_memory_reserved(device),
                    "kv_bytes_per_token_measured": None,
                    "kv_bytes_per_token_theoretical": theoretical_kv_bpt,
                    "error": str(exc),
                }
                print(f"[Bench N={seq_len}] OOM: {exc}", flush=True)
            else:
                raise

    result = {
        "model_repo": model_repo,
        "model_revision": model_rev,
        "attn_implementation": "sdpa",
        "dtype": str(dtype),
        "device": str(device),
        "batch_size": int(bm_cfg["batch_size"]),
        "by_length": by_length,
    }
    save_json(out_dir / "benchmark_results.json", result)
    del model
    import gc

    gc.collect()
    empty_cache(device)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark unmodified Qwen3-0.6B-Base SDPA baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase0.yaml"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/eval_corpus_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase0_baseline_qwen3_0.6b"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run_phase0_benchmark(args.config, args.corpus_dir, args.out_dir, args.device)


if __name__ == "__main__":
    main()
