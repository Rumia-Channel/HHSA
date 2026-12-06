"""Device selection, synchronization, memory inspection, and seeding utilities."""

from __future__ import annotations

import platform
import random
from typing import Any

import numpy as np
import torch


def _has_xpu() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def get_device(prefer: str | None = None) -> torch.device:
    """Return the preferred compute device (xpu -> cuda -> cpu when prefer is None)."""
    if prefer is not None:
        if prefer == "xpu" and not _has_xpu():
            raise RuntimeError("Requested device 'xpu' is not available.")
        if prefer == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested device 'cuda' is not available.")
        return torch.device(prefer)

    if _has_xpu():
        return torch.device("xpu", 0)
    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    return torch.device("cpu")


def synchronize(device: torch.device | str | None = None) -> None:
    """Synchronize accelerator device queues before timing measurements."""
    if device is None:
        return
    dev = torch.device(device)
    if dev.type == "xpu" and _has_xpu():
        torch.xpu.synchronize(dev)
    elif dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def empty_cache(device: torch.device | str | None = None) -> None:
    """Release cached allocator memory on CUDA devices (intentional no-op on Windows XPU).

    Verified on torch==2.15.0+xpu Windows: calling torch.xpu.empty_cache() after freeing
    large (>=200 MB) pooled blocks can trigger a native Windows access violation on
    subsequent XPU allocations.
    """
    if device is None:
        return
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def reset_peak_memory_stats(device: torch.device | str | None = None) -> None:
    """Reset peak allocated/reserved memory counters on accelerator devices."""
    if device is None:
        return
    dev = torch.device(device)
    if dev.type == "xpu" and _has_xpu():
        torch.xpu.reset_peak_memory_stats(dev)
    elif dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)


def max_memory_allocated(device: torch.device | str | None = None) -> int | None:
    """Return peak allocated bytes, or None on CPU (never reports 0 as measured VRAM)."""
    if device is None:
        return None
    dev = torch.device(device)
    if dev.type == "xpu" and _has_xpu():
        return int(torch.xpu.max_memory_allocated(dev))
    if dev.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated(dev))
    return None


def max_memory_reserved(device: torch.device | str | None = None) -> int | None:
    """Return peak reserved bytes, or None on CPU (never reports 0 as measured VRAM)."""
    if device is None:
        return None
    dev = torch.device(device)
    if dev.type == "xpu" and _has_xpu():
        return int(torch.xpu.max_memory_reserved(dev))
    if dev.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_reserved(dev))
    return None


def current_memory_allocated(device: torch.device | str | None = None) -> int | None:
    """Return current live allocated bytes on accelerator devices, or None on CPU."""
    if device is None:
        return None
    dev = torch.device(device)
    if dev.type == "xpu" and _has_xpu():
        return int(torch.xpu.memory_allocated(dev))
    if dev.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.memory_allocated(dev))
    return None


def get_free_total_memory(device: torch.device | str | None = None) -> tuple[int | None, int | None]:
    """Return `(free_bytes, total_bytes)` on CUDA/XPU, or `(None, None)` on CPU."""
    if device is None:
        return None, None
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else 0
    if dev.type == "cuda" and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(idx)
        return int(free_b), int(total_b)
    if dev.type == "xpu" and _has_xpu():
        if hasattr(torch.xpu, "mem_get_info"):
            free_b, total_b = torch.xpu.mem_get_info(idx)
            return int(free_b), int(total_b)
        props = torch.xpu.get_device_properties(idx)
        total_b = int(props.total_memory)
        resv_b = int(torch.xpu.memory_reserved(dev))
        return max(0, total_b - resv_b), total_b
    return None, None


def is_wddm_display_gpu(device: torch.device | str | None = None) -> bool:
    """Return True for Windows XPU display-attached GPUs requiring conservative WDDM safety."""
    if device is None:
        return False
    dev = torch.device(device)
    return platform.system().lower() == "windows" and dev.type == "xpu"


def parse_batch_size_arg(value: str | int | None) -> int | str:
    """Parse CLI/config batch size ('auto' or positive integer)."""
    if value is None:
        return "auto"
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in ("auto", ""):
            return "auto"
        parsed = int(stripped)
        if parsed < 1:
            raise ValueError(f"batch_size must be >= 1 or 'auto', got {value!r}")
        return parsed
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"batch_size must be >= 1 or 'auto', got {value!r}")
    return parsed


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/accelerator RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if _has_xpu():
        torch.xpu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def is_rocm(device: torch.device | str | None = None) -> bool:
    """Return True when running on AMD ROCm (HIP backend exposed as torch.cuda)."""
    hip_ver = getattr(torch.version, "hip", None)
    if not hip_ver:
        return False
    if device is None:
        return bool(torch.cuda.is_available())
    dev = torch.device(device)
    return dev.type == "cuda" and bool(torch.cuda.is_available())


def get_environment_info(device: torch.device | str | None = None) -> dict[str, Any]:
    """Collect hardware, driver/runtime, and package versions for run manifests."""
    dev = get_device() if device is None else torch.device(device)
    gpu_name: str | None = None
    vram_total_bytes: int | None = None
    cuda_version: str | None = None
    hip_version: str | None = None

    if dev.type == "xpu" and _has_xpu():
        idx = dev.index if dev.index is not None else 0
        gpu_name = torch.xpu.get_device_name(idx)
        props = torch.xpu.get_device_properties(idx)
        vram_total_bytes = int(props.total_memory)
    elif dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else 0
        gpu_name = torch.cuda.get_device_name(idx)
        props = torch.cuda.get_device_properties(idx)
        vram_total_bytes = int(props.total_memory)
        cuda_version = torch.version.cuda
        hip_version = getattr(torch.version, "hip", None)

    backend = "rocm" if hip_version else dev.type
    return {
        "gpu": gpu_name,
        "device_type": dev.type,
        "backend": backend,
        "vram_total_bytes": vram_total_bytes,
        "torch": str(torch.__version__),
        "transformers": _pkg_version("transformers"),
        "datasets": _pkg_version("datasets"),
        "accelerate": _pkg_version("accelerate"),
        "huggingface_hub": _pkg_version("huggingface_hub"),
        "cuda": cuda_version,
        "hip": hip_version,
        "python": platform.python_version(),
        "os": platform.platform(),
    }
