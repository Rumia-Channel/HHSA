"""P0 2.3 — Generalized R20 Process-Isolated Memory & NVML Measurement Core.

Restores and generalizes R20's rigorous memory accounting so NO report ever conflates
device-wide instantaneous `nvmlDeviceGetMemoryInfo().used` with true PID-level Process Peak NVML:
  - Continuous background polling (`sample_interval_ms`, default 10 ms)
  - Strict separation of:
      * `peak_allocated_mib` / `peak_reserved_mib` (PyTorch allocator)
      * `peak_process_nvml_mib` / `steady_process_nvml_mib` (PID-scoped via nvmlDeviceGetComputeRunningProcesses)
      * `peak_device_nvml_mib` / `steady_device_nvml_mib` (device-wide via nvmlDeviceGetMemoryInfo)
  - Explicit `prefill` vs `decode` phase tracking (`mark_phase("prefill")`, `mark_phase("decode")`)
  - Allocator configuration (`PYTORCH_CUDA_ALLOC_CONF`) & explicit sampling-interval limitations
  - `run_in_isolated_process()` helper for zero shared PyTorch CUDA allocator history across arms!
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import torch


@dataclass(frozen=True)
class PhaseMemoryStats:
    phase_name: str
    peak_allocated_mib: float | None
    peak_reserved_mib: float | None
    peak_process_nvml_mib: float | None
    peak_device_nvml_mib: float | None
    steady_process_nvml_mib: float | None
    steady_device_nvml_mib: float | None
    samples_collected: int


@dataclass(frozen=True)
class ProcessMemoryReport:
    pid: int
    device_index: int
    allocator_config: str
    sample_interval_ms: float
    total_samples: int
    peak_allocated_mib: float | None
    peak_reserved_mib: float | None
    peak_process_nvml_mib: float | None
    steady_process_nvml_mib: float | None
    peak_device_nvml_mib: float | None
    steady_device_nvml_mib: float | None
    nvml_pid_status: str = "UNAVAILABLE_IN_CONTAINER_OR_NO_CUDA"
    total_vram_formal_verdict_eligible: bool = False
    phases: dict[str, PhaseMemoryStats] = field(default_factory=dict)
    measurement_limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def query_instant_nvml_separated(
    device_index: int = 0,
    *,
    pid: int | None = None,
    _pynvml_mod: Any = None,
    _handle: Any = None,
) -> dict[str, float | None]:
    """Query BOTH device-wide NVML AND PID-specific process NVML separately (never conflate!)."""
    target_pid = int(os.getpid() if pid is None else pid)
    dev_mib: float | None = None
    proc_mib: float | None = None

    if not torch.cuda.is_available():
        return {"device_instant_nvml_mib": None, "process_pid_nvml_mib": None}

    try:
        free_b, total_b = torch.cuda.mem_get_info(device_index)
        dev_mib = round(float(total_b - free_b) / (1024.0**2), 2)
    except Exception:
        pass

    nv = _pynvml_mod
    hdl = _handle
    if nv is None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            nv = pynvml
            hdl = pynvml.nvmlDeviceGetHandleByIndex(int(device_index))
        except Exception:
            nv = None
            hdl = None

    if nv is not None and hdl is not None:
        try:
            info = nv.nvmlDeviceGetMemoryInfo(hdl)
            dev_mib = round(float(info.used) / (1024.0**2), 2)
        except Exception:
            pass
        try:
            procs = nv.nvmlDeviceGetComputeRunningProcesses(hdl)
            matched = [p for p in (procs or []) if int(p.pid) == target_pid]
            if matched and matched[0].usedGpuMemory is not None:
                proc_mib = round(float(matched[0].usedGpuMemory) / (1024.0**2), 2)
        except Exception:
            pass

    if proc_mib is None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={device_index}",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            )
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2 and int(parts[0]) == target_pid:
                    proc_mib = round(float(parts[1]), 2)
                    break
        except Exception:
            pass

    return {"device_instant_nvml_mib": dev_mib, "process_pid_nvml_mib": proc_mib}


class ProcessMemoryMonitor:
    """R20-grade background NVML monitor separating Process vs Device, Peak vs Steady, and Prefill vs Decode.

    Supports an injectable `query_fn` for deterministic CPU unit testing!
    """

    def __init__(
        self,
        *,
        device_index: int = 0,
        sample_interval_ms: float = 10.0,
        query_fn: Callable[[], dict[str, float | None]] | None = None,
    ) -> None:
        self.device_index = int(device_index)
        self.sample_interval_ms = max(1.0, float(sample_interval_ms))
        self.pid = int(os.getpid())
        self._query_fn = query_fn
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._current_phase: str = "global"
        self._phase_peaks: dict[str, dict[str, Any]] = {}
        self._overall_peak_proc: float | None = None
        self._overall_peak_dev: float | None = None
        self._total_samples: int = 0
        self._pynvml: Any = None
        self._handle: Any = None
        if query_fn is None and torch.cuda.is_available():
            try:
                import pynvml  # type: ignore

                pynvml.nvmlInit()
                self._pynvml = pynvml
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            except Exception:
                self._pynvml = None
                self._handle = None

    def _sample_once(self) -> dict[str, float | None]:
        if self._query_fn is not None:
            return self._query_fn()
        return query_instant_nvml_separated(
            self.device_index, pid=self.pid, _pynvml_mod=self._pynvml, _handle=self._handle
        )

    def _ensure_phase(self, name: str) -> dict[str, Any]:
        if name not in self._phase_peaks:
            self._phase_peaks[name] = {
                "peak_allocated_mib": None,
                "peak_reserved_mib": None,
                "peak_process_nvml_mib": None,
                "peak_device_nvml_mib": None,
                "steady_process_nvml_mib": None,
                "steady_device_nvml_mib": None,
                "samples_collected": 0,
            }
        return self._phase_peaks[name]

    def _record_sample(self, snap: dict[str, float | None]) -> None:
        proc = snap.get("process_pid_nvml_mib")
        dev = snap.get("device_instant_nvml_mib")
        with self._lock:
            self._total_samples += 1
            if proc is not None:
                self._overall_peak_proc = proc if self._overall_peak_proc is None else max(self._overall_peak_proc, proc)
            if dev is not None:
                self._overall_peak_dev = dev if self._overall_peak_dev is None else max(self._overall_peak_dev, dev)
            ph = self._ensure_phase(self._current_phase)
            ph["samples_collected"] += 1
            if proc is not None:
                ph["peak_process_nvml_mib"] = proc if ph["peak_process_nvml_mib"] is None else max(ph["peak_process_nvml_mib"], proc)
                ph["steady_process_nvml_mib"] = proc
            if dev is not None:
                ph["peak_device_nvml_mib"] = dev if ph["peak_device_nvml_mib"] is None else max(ph["peak_device_nvml_mib"], dev)
                ph["steady_device_nvml_mib"] = dev

    def mark_phase(self, phase_name: str) -> None:
        """Close previous phase's PyTorch allocator peaks and begin tracking `phase_name` (e.g. 'prefill', 'decode')."""
        snap = self._sample_once()
        self._record_sample(snap)
        with self._lock:
            prev = self._ensure_phase(self._current_phase)
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device_index)
                prev["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(self.device_index) / (1024**2), 2)
                prev["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(self.device_index) / (1024**2), 2)
                torch.cuda.reset_peak_memory_stats(self.device_index)
            self._current_phase = str(phase_name)
            self._ensure_phase(self._current_phase)

    def _poll_loop(self) -> None:
        interval_s = self.sample_interval_ms / 1000.0
        while not self._stop.is_set():
            self._record_sample(self._sample_once())
            self._stop.wait(interval_s)

    def start(self, initial_phase: str = "init") -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device_index)
        with self._lock:
            self._current_phase = str(initial_phase)
            self._ensure_phase(self._current_phase)
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> ProcessMemoryReport:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        steady = self._sample_once()
        self._record_sample(steady)

        peak_alloc: float | None = None
        peak_res: float | None = None
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device_index)
            peak_alloc = round(torch.cuda.max_memory_allocated(self.device_index) / (1024**2), 2)
            peak_res = round(torch.cuda.max_memory_reserved(self.device_index) / (1024**2), 2)

        with self._lock:
            cur = self._ensure_phase(self._current_phase)
            if peak_alloc is not None:
                cur["peak_allocated_mib"] = peak_alloc
                cur["peak_reserved_mib"] = peak_res
            phase_objs = {
                k: PhaseMemoryStats(phase_name=k, **v) for k, v in self._phase_peaks.items()
            }
            all_allocs = [p.peak_allocated_mib for p in phase_objs.values() if p.peak_allocated_mib is not None]
            all_res = [p.peak_reserved_mib for p in phase_objs.values() if p.peak_reserved_mib is not None]
            overall_alloc = max(all_allocs) if all_allocs else peak_alloc
            overall_res = max(all_res) if all_res else peak_res

        limitations = (
            f"Background polling interval is {self.sample_interval_ms:.1f} ms; transient sub-interval spikes shorter than {self.sample_interval_ms:.1f} ms may not be captured by NVML.",
            "Device-wide NVML includes other GPU tenants/driver contexts if present; only process_pid_nvml_mib is strictly scoped to this OS PID.",
            "For zero shared CUDA caching-allocator history between arms, invoke each arm via run_in_isolated_process().",
        )
        pid_avail = self._overall_peak_proc is not None
        return ProcessMemoryReport(
            pid=self.pid,
            device_index=self.device_index,
            allocator_config=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default"),
            sample_interval_ms=self.sample_interval_ms,
            total_samples=self._total_samples,
            peak_allocated_mib=overall_alloc,
            peak_reserved_mib=overall_res,
            peak_process_nvml_mib=self._overall_peak_proc,
            steady_process_nvml_mib=steady.get("process_pid_nvml_mib"),
            peak_device_nvml_mib=self._overall_peak_dev,
            steady_device_nvml_mib=steady.get("device_instant_nvml_mib"),
            nvml_pid_status=("AVAILABLE" if pid_avail else "UNAVAILABLE_IN_CONTAINER_OR_NO_CUDA"),
            total_vram_formal_verdict_eligible=bool(pid_avail),
            phases=phase_objs,
            measurement_limitations=limitations,
        )


def run_in_isolated_process(
    module_cmd: Sequence[str],
    *,
    alloc_conf: str = "expandable_segments:True",
    extra_env: dict[str, str] | None = None,
    timeout_s: float = 1800.0,
) -> subprocess.CompletedProcess[str]:
    """Launch an arm in a fresh OS subprocess with explicit PYTORCH_CUDA_ALLOC_CONF (R20 standard)."""
    env = dict(os.environ)
    if alloc_conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
    else:
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, *module_cmd],
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
