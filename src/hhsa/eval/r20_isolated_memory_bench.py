"""R20: Strictly Independent OS-Process Memory & Speed Confirmation Benchmark (128K).

Spawns EVERY evaluated arm in its own fresh OS subprocess so there is ZERO shared
PyTorch CUDA caching-allocator history between arms, and runs a continuous 10 ms
background NVML polling thread to separate TRUE Peak NVML (prefill+capture peak)
from Steady NVML (post-decode steady state).

Reports all 11 required components separately:
  1. peak_allocated_mib
  2. peak_reserved_mib
  3. peak_nvml_process_mib / peak_nvml_device_mib
  4. steady_nvml_process_mib / steady_nvml_device_mib
  5. model_weights_mib
  6. kv_payload_mib
  7. quantization_metadata_mib (+ sink_ring_mib, gdn_state_mib)
  8. indexer_mib
  9. workspace_mib
 10. cuda_graph_mib
 11. temporary_allocations_mib
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Canonical 128K arm definitions (matching R17/R18/R19 exactly)
STAGE3_128K_K = {3: 32768, 7: 32768, 11: 32768, 15: 32768, 19: 16384, 23: 16384, 27: 16384, 31: 16384}
STAGE3_128K_C = {3: 32768, 7: 32768, 15: 32768, 27: 16384}
R16_GRAD_128K_K = {3: 32768, 7: 32768, 11: 32768, 15: 16384, 19: 16384, 23: 16384, 27: 16384, 31: 32768}
R16_GRAD_128K_C = {3: 32768, 7: 32768, 15: 16384, 27: 32768}

ARM_SPECS: dict[str, dict[str, Any]] = {
    "armA_dense_bf16_expandable": {
        "kind": "dense",
        "kv_mode": "bf16",
        "alloc_conf": "expandable_segments:True",
        "k_map": None,
        "c_map": None,
        "kivi_kernel_variant": "ref",
        "kivi_num_splits": 32,
        "bf16_num_splits": 16,
        "use_int8_indexer": False,
    },
    "armB_dense_k8v4_expandable": {
        "kind": "dense",
        "kv_mode": "kivi_k8v4",
        "alloc_conf": "expandable_segments:True",
        "k_map": None,
        "c_map": None,
        "kivi_kernel_variant": "opt_v2",
        "kivi_num_splits": 32,
        "bf16_num_splits": 16,
        "use_int8_indexer": False,
    },
    "armC_hhsa_bf16_r16grad_expandable": {
        "kind": "hhsa",
        "kv_mode": "bf16",
        "alloc_conf": "expandable_segments:True",
        "k_map": R16_GRAD_128K_K,
        "c_map": R16_GRAD_128K_C,
        "kivi_kernel_variant": "opt_v2",
        "kivi_num_splits": 32,
        "bf16_num_splits": 16,
        "use_int8_indexer": True,
    },
    "armD_hhsa_k8v4_stage3_expandable": {
        "kind": "hhsa",
        "kv_mode": "kivi_k8v4",
        "alloc_conf": "expandable_segments:True",
        "k_map": STAGE3_128K_K,
        "c_map": STAGE3_128K_C,
        "kivi_kernel_variant": "opt_v2",
        "kivi_num_splits": 32,
        "bf16_num_splits": 16,
        "use_int8_indexer": True,
    },
    "armE_hhsa_k8v4_r16grad_expandable": {
        "kind": "hhsa",
        "kv_mode": "kivi_k8v4",
        "alloc_conf": "expandable_segments:True",
        "k_map": R16_GRAD_128K_K,
        "c_map": R16_GRAD_128K_C,
        "kivi_kernel_variant": "opt_v2",
        "kivi_num_splits": 32,
        "bf16_num_splits": 16,
        "use_int8_indexer": True,
    },
    "armA_dense_bf16_default_alloc": {
        "kind": "dense",
        "kv_mode": "bf16",
        "alloc_conf": "",
        "k_map": None,
        "c_map": None,
        "kivi_kernel_variant": "ref",
        "kivi_num_splits": 32,
        "bf16_num_splits": 16,
        "use_int8_indexer": False,
    },
    "armE_hhsa_k8v4_r16grad_default_alloc": {
        "kind": "hhsa",
        "kv_mode": "kivi_k8v4",
        "alloc_conf": "",
        "k_map": R16_GRAD_128K_K,
        "c_map": R16_GRAD_128K_C,
        "kivi_kernel_variant": "opt_v2",
        "kivi_num_splits": 32,
        "bf16_num_splits": 16,
        "use_int8_indexer": True,
    },
}


class PeakNvmlMonitor:
    """Background polling thread capturing true peak NVML / device GPU memory separately from steady state."""

    def __init__(self, *, sample_interval_s: float = 0.01, proc_query_every: int = 5) -> None:
        self.sample_interval_s = float(sample_interval_s)
        self.proc_query_every = max(1, int(proc_query_every))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_device_mib: float | None = None
        self.peak_process_mib: float | None = None
        self.samples_collected: int = 0
        self._pid_str = str(os.getpid())
        self._pynvml_handle: Any = None
        self._pynvml: Any = None
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._pynvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._pynvml = None
            self._pynvml_handle = None

    def query_instant(self, *, include_process: bool = True) -> tuple[float | None, float | None]:
        dev_mib: float | None = None
        proc_mib: float | None = None
        try:
            import torch

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                dev_mib = (total_b - free_b) / (1024.0**2)
        except Exception:
            pass

        if self._pynvml is not None and self._pynvml_handle is not None:
            try:
                mem_info = self._pynvml.nvmlDeviceGetMemoryInfo(self._pynvml_handle)
                dev_mib = float(mem_info.used) / (1024.0**2)
            except Exception:
                pass
            if include_process:
                try:
                    procs = self._pynvml.nvmlDeviceGetComputeRunningProcesses(self._pynvml_handle)
                    if procs:
                        matched = [p for p in procs if str(p.pid) == self._pid_str]
                        if matched:
                            proc_mib = float(matched[0].usedGpuMemory) / (1024.0**2)
                        elif len(procs) == 1:
                            proc_mib = float(procs[0].usedGpuMemory) / (1024.0**2)
                except Exception:
                    pass

        if include_process and proc_mib is None:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                )
                rows = []
                for line in out.strip().splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) == 2:
                        rows.append((parts[0], float(parts[1])))
                        if parts[0] == self._pid_str:
                            proc_mib = float(parts[1])
                if proc_mib is None and len(rows) == 1:
                    proc_mib = rows[0][1]
            except Exception:
                pass
        return dev_mib, proc_mib

    def _poll_loop(self) -> None:
        i = 0
        while not self._stop.is_set():
            dev_mib, proc_mib = self.query_instant(include_process=(i % self.proc_query_every == 0))
            if dev_mib is not None:
                self.peak_device_mib = dev_mib if self.peak_device_mib is None else max(self.peak_device_mib, dev_mib)
            if proc_mib is not None:
                self.peak_process_mib = proc_mib if self.peak_process_mib is None else max(self.peak_process_mib, proc_mib)
            self.samples_collected += 1
            i += 1
            self._stop.wait(self.sample_interval_s)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        steady_dev, steady_proc = self.query_instant(include_process=True)
        if steady_dev is not None:
            self.peak_device_mib = steady_dev if self.peak_device_mib is None else max(self.peak_device_mib, steady_dev)
        if steady_proc is not None:
            self.peak_process_mib = steady_proc if self.peak_process_mib is None else max(self.peak_process_mib, steady_proc)
        return {
            "peak_nvml_device_mib": round(self.peak_device_mib, 2) if self.peak_device_mib is not None else None,
            "peak_nvml_process_mib": round(self.peak_process_mib, 2) if self.peak_process_mib is not None else None,
            "steady_nvml_device_mib": round(steady_dev, 2) if steady_dev is not None else None,
            "steady_nvml_process_mib": round(steady_proc, 2) if steady_proc is not None else None,
            "nvml_samples_collected": int(self.samples_collected),
        }


def decompose_memory_components(
    *,
    peak_allocated_mib: float,
    peak_reserved_mib: float,
    nvml_summary: dict[str, Any],
    model_weights_mib: float,
    speed_rec: dict[str, Any],
) -> dict[str, Any]:
    """Compute all 11 required R20 memory components cleanly and reproducibly."""
    mb = speed_rec.get("memory_breakdown") or {}
    kv_total_mib = float(speed_rec.get("kv_cache_mib") or 0.0)
    mib = 1024.0**2

    # Separate KV payload vs quantization metadata vs sink/ring vs GDN state
    gdn_mib = float(mb.get("gdn_state_bytes") or 0) / mib
    if "reserved_payload_bytes" in mb or "active_payload_bytes" in mb:
        kv_payload_mib = float(mb.get("reserved_payload_bytes") or mb.get("active_payload_bytes") or 0) / mib
        quant_meta_mib = float(mb.get("reserved_metadata_bytes") or mb.get("active_metadata_bytes") or 0) / mib
        sink_ring_mib = float(mb.get("reserved_sink_ring_bytes") or mb.get("active_sink_ring_bytes") or 0) / mib
    else:
        # Dense BF16 / HHSA BF16: entire non-GDN KV cache is BF16 payload, 0 quantization metadata
        kv_payload_mib = max(0.0, kv_total_mib - gdn_mib)
        quant_meta_mib = 0.0
        sink_ring_mib = 0.0

    indexer_mib = float(mb.get("indexer_cache_bytes") or 0) / mib
    workspace_mib = float(mb.get("split_k_workspace_bytes") or 0) / mib
    graph_stats = speed_rec.get("cuda_graph_mem_delta_mib") or speed_rec.get("graph_mem_delta_mib") or {}
    cuda_graph_mib = float(
        (graph_stats.get("median") if isinstance(graph_stats, dict) else graph_stats) or 0.0
    )

    known_static_mib = model_weights_mib + kv_total_mib + indexer_mib + workspace_mib + cuda_graph_mib
    temp_alloc_mib = max(0.0, peak_allocated_mib - known_static_mib)

    return {
        "peak_allocated_mib": round(peak_allocated_mib, 2),
        "peak_reserved_mib": round(peak_reserved_mib, 2),
        "peak_nvml_process_mib": nvml_summary.get("peak_nvml_process_mib"),
        "peak_nvml_device_mib": nvml_summary.get("peak_nvml_device_mib"),
        "steady_nvml_process_mib": nvml_summary.get("steady_nvml_process_mib"),
        "steady_nvml_device_mib": nvml_summary.get("steady_nvml_device_mib"),
        "nvml_samples_collected": nvml_summary.get("nvml_samples_collected"),
        "model_weights_mib": round(model_weights_mib, 2),
        "kv_cache_total_mib": round(kv_total_mib, 2),
        "kv_payload_mib": round(kv_payload_mib, 2),
        "quantization_metadata_mib": round(quant_meta_mib, 2),
        "sink_ring_mib": round(sink_ring_mib, 2),
        "gdn_state_mib": round(gdn_mib, 2),
        "indexer_mib": round(indexer_mib, 3),
        "workspace_mib": round(workspace_mib, 3),
        "cuda_graph_mib": round(cuda_graph_mib, 2),
        "temporary_allocations_mib": round(temp_alloc_mib, 2),
    }


def _run_worker(args: argparse.Namespace) -> int:
    import torch
    from hhsa.eval.p8b_formal_gate import (
        ArmSpec,
        build_runtime_arm_backend,
        load_runtime_model_and_checkpoint,
        run_speed_measurement_for_arm,
        select_eligible_books,
    )

    arm_name = str(args.worker_arm)
    spec = ARM_SPECS[arm_name]
    out_file = Path(args.out_dir) / f"{arm_name}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    monitor = PeakNvmlMonitor(sample_interval_s=0.01, proc_query_every=5)
    monitor.start()
    t0 = time.perf_counter()

    env = load_runtime_model_and_checkpoint(args)
    device = env["device"]
    model = env["model"]
    bank = env["bank"]
    adapter = env["adapter"]
    facts = env["facts"]
    full_attn_layers = list(facts["full_attention_layers"])
    follower_to_leader = {11: 7, 19: 15, 23: 15, 31: 27}
    block_size = int(env["block_size"])

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        model_weights_mib = float(torch.cuda.memory_allocated(device)) / (1024.0**2)
    else:
        model_weights_mib = 0.0

    tokenized_docs = []
    dev_path = Path(args.corpus_dir) / "dev.jsonl"
    for line in dev_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        toks = env["tokenizer"].encode(d["text"], add_special_tokens=False)
        if len(toks) >= int(args.length) + int(args.nll_eval_tokens):
            tokenized_docs.append({"doc_id": d.get("doc_id") or d.get("id"), "tokens": toks})
            break
    books = select_eligible_books(
        tokenized_docs,
        seq_len=int(args.length),
        nll_eval_tokens=int(args.nll_eval_tokens),
        n_books=1,
    )
    prompt_ids = books[0]["tokens"][: int(args.length)]
    max_cache_len = int(args.length) + int(args.speed_gen_tokens) + 24

    if spec["kind"] == "dense":
        arm = ArmSpec(
            arm_id=arm_name,
            kind="dense",
            k_tokens=None,
            c_tokens=None,
            block_size=block_size,
            sharing_mode="dense",
            follower_to_leader={},
        )
    else:
        arm = ArmSpec(
            arm_id=arm_name,
            kind="hhsa",
            k_tokens=16384,
            c_tokens=65536,
            block_size=block_size,
            sharing_mode="selective_g4_4L",
            follower_to_leader=tuple(sorted(follower_to_leader.items())),
        )

    backend = build_runtime_arm_backend(
        arm,
        bank=bank,
        full_attn_layers=full_attn_layers,
        max_cache_len=max_cache_len,
        num_q_heads=int(facts["num_q_heads"]),
        head_dim=int(facts["head_dim"]),
        device=device,
        rerank_followers=(),
        leader_rel_dist_clamp={},
        token_budget_per_layer=spec["k_map"],
        candidate_budget_per_leader=spec["c_map"],
        bf16_num_splits=int(spec["bf16_num_splits"]),
        kivi_num_splits=int(spec["kivi_num_splits"]),
        kivi_kernel_variant=str(spec["kivi_kernel_variant"]),
        dense_kv_mode=str(spec["kv_mode"]) if spec["kind"] == "dense" else "bf16",
        use_int8_indexer=bool(spec["use_int8_indexer"]),
        strict_explicit_layer_budgets=(spec["kind"] == "hhsa"),
    )
    if spec["kind"] == "hhsa":
        assert backend.token_budget_per_layer == spec["k_map"], f"K mismatch: {backend.token_budget_per_layer} != {spec['k_map']}"
        assert backend.candidate_budget_per_leader == spec["c_map"], f"C mismatch: {backend.candidate_budget_per_leader} != {spec['c_map']}"

    adapter.install(model)
    adapter.set_attention_backend(backend)
    try:
        with torch.inference_mode():
            speed_rec = run_speed_measurement_for_arm(
                model=model,
                backend=backend,
                cache_argument=env["host"].cache_argument,
                prompt_ids=prompt_ids,
                max_cache_len=max_cache_len,
                device=device,
                vocab_size=int(facts["vocab_size"]),
                gen_tokens=int(args.speed_gen_tokens),
                repeats=int(args.speed_repeats),
                warmup_steps=int(args.speed_warmup_steps),
                kv_mode=str(spec["kv_mode"]),
                decode_mode="graph",
            )
    finally:
        adapter.uninstall(model)

    nvml_summary = monitor.stop()
    components = decompose_memory_components(
        peak_allocated_mib=float(speed_rec["peak_vram_mib"]),
        peak_reserved_mib=float(speed_rec["peak_vram_reserved_mib"]),
        nvml_summary=nvml_summary,
        model_weights_mib=model_weights_mib,
        speed_rec=speed_rec,
    )

    payload = {
        "schema": "hhsa_r20_isolated_process_worker_v1",
        "arm_name": arm_name,
        "os_pid": os.getpid(),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "length": int(args.length),
        "prompt_doc_id": str(books[0]["doc_id"]),
        "spec": spec,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "measurement_mode": speed_rec["measurement_mode"],
        "tpot_ms": speed_rec["tpot_ms"],
        "prefill_ms": speed_rec["prefill_ms"],
        "memory_components": components,
        "runtime_audit": speed_rec.get("runtime_audit"),
        "graph_audits": speed_rec.get("graph_audits"),
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[R20 {arm_name}] pid={os.getpid()} alloc_conf={payload['pytorch_cuda_alloc_conf'] or 'default'} "
        f"TPOT={speed_rec['tpot_ms']['median']:.4f}ms | alloc={components['peak_allocated_mib']:.1f} "
        f"resv={components['peak_reserved_mib']:.1f} peakNVML_p={components['peak_nvml_process_mib']} "
        f"peakNVML_d={components['peak_nvml_device_mib']} steadyNVML_p={components['steady_nvml_process_mib']} "
        f"kv={components['kv_cache_total_mib']:.1f} weights={components['model_weights_mib']:.1f}"
    )
    return 0


def _run_orchestrator(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms_to_run = list(args.arms) if args.arms else list(ARM_SPECS.keys())
    results: dict[str, Any] = {}
    t0 = time.perf_counter()

    for arm_name in arms_to_run:
        if arm_name not in ARM_SPECS:
            raise ValueError(f"Unknown arm {arm_name}; valid={list(ARM_SPECS.keys())}")
        if (out_dir / f"{arm_name}.json").exists():
            results[arm_name] = json.loads((out_dir / f"{arm_name}.json").read_text(encoding="utf-8"))
            print(f"[R20 reuse completed worker] {arm_name} pid={results[arm_name]['os_pid']}")
            continue
        spec = ARM_SPECS[arm_name]
        env = dict(os.environ)
        if spec["alloc_conf"]:
            env["PYTORCH_CUDA_ALLOC_CONF"] = spec["alloc_conf"]
        else:
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        cmd = [
            sys.executable,
            "-m",
            "hhsa.eval.r20_isolated_memory_bench",
            "--worker-arm",
            arm_name,
            "--out-dir",
            str(out_dir),
            "--model-root",
            str(args.model_root),
            "--model-key",
            str(args.model_key),
            "--corpus-dir",
            str(args.corpus_dir),
            "--checkpoint",
            str(args.checkpoint),
            "--length",
            str(args.length),
            "--nll-eval-tokens",
            str(args.nll_eval_tokens),
            "--speed-gen-tokens",
            str(args.speed_gen_tokens),
            "--speed-repeats",
            str(args.speed_repeats),
            "--speed-warmup-steps",
            str(args.speed_warmup_steps),
        ]
        proc = subprocess.run(cmd, env=env, check=True)
        assert proc.returncode == 0
        results[arm_name] = json.loads((out_dir / f"{arm_name}.json").read_text(encoding="utf-8"))

    # Verify strictly distinct OS PIDs across all isolated runs
    pids = [r["os_pid"] for r in results.values()]
    summary = {
        "schema": "hhsa_r20_isolated_memory_summary_v1",
        "length": int(args.length),
        "all_distinct_os_pids": len(pids) == len(set(pids)),
        "os_pids_by_arm": {k: v["os_pid"] for k, v in results.items()},
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "arms": results,
    }
    (out_dir / "r20_isolated_memory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"R20 COMPLETE ({len(results)} isolated OS processes, distinct_pids={summary['all_distinct_os_pids']}, {summary['elapsed_s']}s)")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="R20: Strictly Independent OS-Process Memory & Speed Confirmation")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--model-key", default="qwen35-9b")
    p.add_argument("--corpus-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--length", type=int, default=131072)
    p.add_argument("--nll-eval-tokens", type=int, default=64)
    p.add_argument("--speed-gen-tokens", type=int, default=128)
    p.add_argument("--speed-repeats", type=int, default=5)
    p.add_argument("--speed-warmup-steps", type=int, default=3)
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--worker-arm", default=None, help="Internal flag: run one arm in this fresh OS process.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.worker_arm:
        return _run_worker(args)
    return _run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
