"""Measure preselected sparse attention and native GQA Flash SDPA on CUDA."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from hhsa.kernels.triton_sparse import triton_available, triton_sparse_attention
from hhsa.utils.device import get_environment_info


WARMUP, REPEATS, D, HQ, HKV, K, R, SEED = 5, 20, 128, 16, 8, 512, 4, 42


def _selected_slots(tq: int, tk: int, device: torch.device) -> torch.Tensor:
    # Spread complete blocks chronologically and include the observed current block.
    visible = torch.arange(tk - tq + 1, tk + 1, device=device, dtype=torch.int32)[:, None]
    blocks = (visible - 1) // R
    tail = visible - blocks * R
    take = torch.minimum(blocks, (K - tail) // R)
    slot = torch.arange(K, device=device, dtype=torch.int32)[None, :]
    older = (slot // R) * blocks // take.clamp_min(1) * R + slot % R
    key = torch.where(slot < take * R, older, blocks * R + slot - take * R)
    return key.masked_fill(slot >= take * R + tail, -1).unsqueeze(0)


def _measure(fn) -> dict:
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "median_ms": statistics.median(times),
        "p95_ms": sorted(times)[math.ceil(len(times) * 0.95) - 1],
        "peak_allocated_increase_bytes": torch.cuda.max_memory_allocated() - before,
    }


def _bench(n: int, mode: str, device: torch.device, geometry: tuple[int, int, int]) -> dict:
    hq, hkv, d = geometry
    prefill = mode == "prefill"
    tq = n if prefill else 1
    rng = torch.Generator(device=device).manual_seed(SEED)

    def tensor(heads: int, tokens: int) -> torch.Tensor:
        return torch.randn((1, heads, tokens, d), device=device, dtype=torch.bfloat16, generator=rng)

    q, k, v = tensor(hq, tq), tensor(hkv, n), tensor(hkv, n)
    slots = _selected_slots(tq, n, device)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        dense = _measure(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=prefill, enable_gqa=True))
    sparse = _measure(lambda: triton_sparse_attention(q, k, v, slots, d**-0.5))
    grouped = _measure(lambda: triton_sparse_attention(q, k, v, slots, d**-0.5, grouped=True))
    split = None if prefill else _measure(
        lambda: triton_sparse_attention(q, k, v, slots, d**-0.5, split_k=True)
    )
    return {
        "mode": mode, "tk": n, "tq": tq,
        "flash_sdpa": dense, "triton_gather": sparse,
        "triton_grouped": grouped,
        "triton_split_k": split,
        "speedup_vs_flash_sdpa": dense["median_ms"] / sparse["median_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, action="append")
    parser.add_argument("--geometry", type=int, nargs=3, default=(HQ, HKV, D),
                        metavar=("Q_HEADS", "KV_HEADS", "HEAD_DIM"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lengths = args.length or [2048]
    if min(lengths) < 1:
        parser.error("length must be positive")
    geometry = tuple(args.geometry)
    hq, hkv, d = geometry
    if hq < 1 or hkv < 1 or hq % hkv or not 1 <= d <= 256:
        parser.error("geometry requires positive Q/KV heads, Q divisible by KV, and head dim in [1, 256]")
    if not triton_available() or not torch.cuda.is_bf16_supported():
        parser.error("BF16 CUDA and Triton are required")
    import triton

    device = torch.device("cuda:0")
    with args.out.open("x", encoding="utf-8") as stream, torch.inference_mode():
        rows = [_bench(n, mode, device, geometry) for n in lengths for mode in ("prefill", "decode")]
        report = {
            "environment": get_environment_info(device), "triton": triton.__version__,
            "dtype": "bfloat16", "seed": SEED, "batch": 1, "hq": hq, "hkv": hkv, "d": d,
            "token_budget": K, "block_size": R, "warmup": WARMUP, "repeats": REPEATS,
            "scope": "Raw attention calls; excludes generation of slots, Indexer, KV cache updates, and model projections.",
            "results": rows,
        }
        json.dump(report, stream, indent=2)
        stream.write("\n")
    for row in rows:
        split = row["triton_split_k"]
        split_label = "" if split is None else f", Triton split-K {split['median_ms']:.3f} ms"
        print(f"{row['mode']} N={row['tk']}: Flash SDPA {row['flash_sdpa']['median_ms']:.3f} ms, "
              f"Triton gather {row['triton_gather']['median_ms']:.3f} ms, "
              f"Triton grouped {row['triton_grouped']['median_ms']:.3f} ms{split_label}")


if __name__ == "__main__":
    main()
