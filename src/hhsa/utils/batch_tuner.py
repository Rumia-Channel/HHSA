"""Automatic VRAM inspection and safe micro-batch probing across CUDA/XPU/CPU."""

from __future__ import annotations

import gc
import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hhsa.utils.device import (
    current_memory_allocated,
    empty_cache,
    get_free_total_memory,
    is_wddm_display_gpu,
    max_memory_allocated,
    max_memory_reserved,
    parse_batch_size_arg,
    reset_peak_memory_stats,
    synchronize,
)

DEFAULT_PROFILE_PATH = Path("runs/hardware_batch_profile.json")
_PROBE_CACHE: dict[tuple[Any, ...], tuple[BatchProbeResult, int]] = {}


@dataclass(frozen=True)
class BatchProbeResult:
    """Resolved execution batch size, chunking, cooldown, and measured VRAM headroom."""

    batch_size: int
    query_chunk_size: int
    vram_free_bytes: int | None
    vram_total_bytes: int | None
    probe_peak_allocated_bytes: int | None
    probe_peak_reserved_bytes: int | None
    probe_step_seconds: float | None
    target_vram_fraction: float
    cooldown_s: float
    source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clear_probe_cache() -> None:
    """Clear in-process probe memoization (useful in tests or after model changes)."""
    _PROBE_CACHE.clear()


def is_oom_error(exc: BaseException) -> bool:
    """Return True if an exception indicates GPU/accelerator out-of-memory."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "out of memory",
            "out_of_device_memory",
            "cudaerrormemoryallocation",
            "insufficient memory",
        )
    )


def _snapshot_rng_state(device: torch.device) -> dict[str, Any]:
    snap: dict[str, Any] = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "cpu": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        snap["cuda"] = torch.cuda.get_rng_state_all()
    elif device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        snap["xpu"] = torch.xpu.get_rng_state_all()
    return snap


def _restore_rng_state(snap: dict[str, Any], device: torch.device) -> None:
    random.setstate(snap["py"])
    np.random.set_state(snap["np"])
    torch.set_rng_state(snap["cpu"])
    if device.type == "cuda" and "cuda" in snap and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(snap["cuda"])
    elif device.type == "xpu" and "xpu" in snap and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.set_rng_state_all(snap["xpu"])


def resolve_runtime_knobs(
    device: torch.device,
    *,
    seq_len: int,
    requested_query_chunk_size: int | None = None,
    configured_query_chunk_size: int = 128,
    requested_cooldown_ms: float | None = None,
    configured_cooldown_s: float = 0.0,
    target_vram_fraction: float | None = None,
) -> tuple[int, float, float, int | None, int | None]:
    """Resolve safe `(query_chunk_size, cooldown_s, target_vram_frac, free_b, total_b)`."""
    free_b, total_b = get_free_total_memory(device)
    wddm = is_wddm_display_gpu(device)

    if wddm:
        cooldown_s = (
            float(requested_cooldown_ms) / 1000.0
            if requested_cooldown_ms is not None
            else float(configured_cooldown_s)
        )
        qc = (
            int(requested_query_chunk_size)
            if requested_query_chunk_size is not None
            else int(configured_query_chunk_size)
        )
        t_frac = min(0.68, float(target_vram_fraction) if target_vram_fraction is not None else 0.68)
        return qc, cooldown_s, t_frac, free_b, total_b

    if device.type == "cuda":
        cooldown_s = float(requested_cooldown_ms) / 1000.0 if requested_cooldown_ms is not None else 0.0
        if requested_query_chunk_size is not None:
            qc = int(requested_query_chunk_size)
        else:
            high_vram = total_b is not None and total_b >= 20 * (1024**3)
            if seq_len <= 4096:
                qc = min(seq_len, 1024 if high_vram else 512)
            elif seq_len <= 8192:
                qc = 512 if high_vram else 256
            else:
                qc = 256 if high_vram else 128
        t_frac = float(target_vram_fraction) if target_vram_fraction is not None else 0.80
        return max(1, qc), cooldown_s, t_frac, free_b, total_b

    qc = (
        int(requested_query_chunk_size)
        if requested_query_chunk_size is not None
        else int(configured_query_chunk_size)
    )
    cooldown_s = float(requested_cooldown_ms) / 1000.0 if requested_cooldown_ms is not None else 0.0
    t_frac = float(target_vram_fraction) if target_vram_fraction is not None else 0.75
    return max(1, qc), cooldown_s, t_frac, free_b, total_b


def _persist_probe_profile(
    profile_path: Path,
    *,
    mode: str,
    seq_len: int,
    device: torch.device,
    result: BatchProbeResult,
) -> None:
    try:
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {}
        if profile_path.exists():
            with profile_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        entries = payload.setdefault("entries", {})
        entries[f"{device.type}:{mode}:N{seq_len}:qc{result.query_chunk_size}"] = {
            "mode": mode,
            "seq_len": seq_len,
            "device": str(device),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **result.to_dict(),
        }
        tmp = profile_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        tmp.replace(profile_path)
    except OSError:
        pass


def probe_optimal_batch_size(
    *,
    device: torch.device,
    mode: str,
    seq_len: int,
    probe_fn: Callable[[int, int], Any] | None = None,
    requested_batch_size: str | int | None = "auto",
    requested_query_chunk_size: int | None = None,
    configured_query_chunk_size: int = 128,
    requested_cooldown_ms: float | None = None,
    configured_cooldown_s: float = 0.0,
    max_items: int | None = None,
    max_batch_cap: int = 32,
    target_vram_fraction: float | None = None,
    max_step_seconds: float | None = None,
    profile_key: str = "default",
    profile_path: Path = DEFAULT_PROFILE_PATH,
    cleanup_fn: Callable[[], None] | None = None,
) -> BatchProbeResult:
    """Measure available VRAM and probe largest safe `batch_size` without exceeding safety caps."""
    parsed = parse_batch_size_arg(requested_batch_size)
    qc, cooldown_s, t_frac, free_b, total_b = resolve_runtime_knobs(
        device,
        seq_len=seq_len,
        requested_query_chunk_size=requested_query_chunk_size,
        configured_query_chunk_size=configured_query_chunk_size,
        requested_cooldown_ms=requested_cooldown_ms,
        configured_cooldown_s=configured_cooldown_s,
        target_vram_fraction=target_vram_fraction,
    )

    cap = max(1, int(max_batch_cap))
    if max_items is not None and max_items > 0:
        cap = min(cap, int(max_items))
    if is_wddm_display_gpu(device):
        cap = min(cap, 2 if seq_len <= 2048 else 1)

    if isinstance(parsed, int):
        eff_b = min(parsed, cap) if (max_items is not None and max_items > 0) else parsed
        return BatchProbeResult(
            batch_size=max(1, eff_b),
            query_chunk_size=qc,
            vram_free_bytes=free_b,
            vram_total_bytes=total_b,
            probe_peak_allocated_bytes=max_memory_allocated(device),
            probe_peak_reserved_bytes=max_memory_reserved(device),
            probe_step_seconds=None,
            target_vram_fraction=t_frac,
            cooldown_s=cooldown_s,
            source="user_override",
        )

    if device.type == "cpu" or probe_fn is None:
        return BatchProbeResult(
            batch_size=1,
            query_chunk_size=qc,
            vram_free_bytes=free_b,
            vram_total_bytes=total_b,
            probe_peak_allocated_bytes=None,
            probe_peak_reserved_bytes=None,
            probe_step_seconds=None,
            target_vram_fraction=t_frac,
            cooldown_s=cooldown_s,
            source="cpu_default" if device.type == "cpu" else "no_probe_fn",
        )

    cache_key = (
        str(device),
        mode,
        int(seq_len),
        int(qc),
        round(t_frac, 3),
        str(profile_key),
    )
    cache_entry = _PROBE_CACHE.get(cache_key)
    if cache_entry is not None:
        cached, tested_cap = cache_entry
        if cap <= tested_cap or cached.batch_size < tested_cap:
            clamped_b = max(1, min(cached.batch_size, cap))
            return BatchProbeResult(
                batch_size=clamped_b,
                query_chunk_size=cached.query_chunk_size,
                vram_free_bytes=free_b,
                vram_total_bytes=total_b,
                probe_peak_allocated_bytes=cached.probe_peak_allocated_bytes,
                probe_peak_reserved_bytes=cached.probe_peak_reserved_bytes,
                probe_step_seconds=cached.probe_step_seconds,
                target_vram_fraction=cached.target_vram_fraction,
                cooldown_s=cooldown_s,
                source="cached_probe",
            )

    raw_cands = [1, 2, 4, 8, 12, 16, 24, 32]
    candidates = [c for c in raw_cands if c <= cap]
    if cap not in candidates:
        candidates.append(cap)
    candidates = sorted(set(candidates))

    rng_snap = _snapshot_rng_state(device)
    base_alloc = current_memory_allocated(device) or 0
    best_b = 1
    best_peak_alloc: int | None = None
    best_peak_resv: int | None = None
    best_dt: float | None = None
    per_item_bytes: int | None = None
    resv_frac_cap = min(0.93, t_frac + 0.10)

    try:
        for idx, cand_b in enumerate(candidates):
            if (
                idx > 0
                and per_item_bytes is not None
                and total_b is not None
                and (base_alloc + per_item_bytes * cand_b) > int(total_b * (t_frac + 0.04))
            ):
                break

            gc.collect()
            empty_cache(device)
            reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            try:
                probe_fn(cand_b, qc)
                synchronize(device)
            except Exception as exc:
                if is_oom_error(exc):
                    if cleanup_fn is not None:
                        cleanup_fn()
                    gc.collect()
                    empty_cache(device)
                    break
                raise

            dt = time.perf_counter() - t0
            p_alloc = max_memory_allocated(device)
            p_resv = max_memory_reserved(device)

            within_alloc = (
                True
                if (total_b is None or p_alloc is None)
                else (p_alloc <= int(total_b * t_frac))
            )
            within_resv = (
                True
                if (total_b is None or p_resv is None)
                else (p_resv <= int(total_b * resv_frac_cap))
            )
            within_time = True if (max_step_seconds is None) else (dt <= float(max_step_seconds))

            if p_alloc is not None and p_alloc > base_alloc:
                per_item_bytes = max(1, (p_alloc - base_alloc) // cand_b)

            if within_alloc and within_resv and within_time:
                best_b = cand_b
                best_peak_alloc = p_alloc
                best_peak_resv = p_resv
                best_dt = dt
            else:
                if cand_b == 1:
                    best_b = 1
                    best_peak_alloc = p_alloc
                    best_peak_resv = p_resv
                    best_dt = dt
                break
    finally:
        if cleanup_fn is not None:
            cleanup_fn()
        _restore_rng_state(rng_snap, device)
        gc.collect()
        empty_cache(device)
        reset_peak_memory_stats(device)

    source = "wddm_safe_cap" if is_wddm_display_gpu(device) else "auto_probe"
    result = BatchProbeResult(
        batch_size=best_b,
        query_chunk_size=qc,
        vram_free_bytes=free_b,
        vram_total_bytes=total_b,
        probe_peak_allocated_bytes=best_peak_alloc,
        probe_peak_reserved_bytes=best_peak_resv,
        probe_step_seconds=best_dt,
        target_vram_fraction=t_frac,
        cooldown_s=cooldown_s,
        source=source,
    )
    _PROBE_CACHE[cache_key] = (result, cap)
    _persist_probe_profile(profile_path, mode=mode, seq_len=seq_len, device=device, result=result)

    peak_gb = (best_peak_alloc / (1024**3)) if best_peak_alloc is not None else 0.0
    free_gb = (free_b / (1024**3)) if free_b is not None else 0.0
    tot_gb = (total_b / (1024**3)) if total_b is not None else 0.0
    dt_s = f"{best_dt:.2f}s" if best_dt is not None else "n/a"
    print(
        f"[AutoBatch {mode} N={seq_len} qc={qc}] batch_size={best_b} "
        f"(probe_peak={peak_gb:.2f} GiB, free={free_gb:.2f}/{tot_gb:.2f} GiB, {dt_s}, {source})",
        flush=True,
    )
    return result
