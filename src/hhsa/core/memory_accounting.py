"""Request AE P0-2.6 — Authoritative Deduplicated Runtime Memory Accounting.

Eliminates `NOT_MEASURED` gaps and prevents double-counting aliased storage by deduplicating
every registered tensor via `(data_ptr, untyped_storage_nbytes)`. Missing telemetry is
explicitly recorded as `"NOT_MEASURED"` (NEVER silently replaced with `0.0`).
"""

from __future__ import annotations

import os
import subprocess
from typing import Any

import torch


def _unique_tensor_bytes(tensors: list[torch.Tensor], seen_storages: set[tuple[int, int]]) -> int:
    total = 0
    for t in tensors:
        if not isinstance(t, torch.Tensor) or t.numel() == 0:
            continue
        try:
            st = t.untyped_storage()
            key = (int(st.data_ptr()), int(st.nbytes()))
        except Exception:
            key = (int(t.data_ptr()), int(t.numel() * t.element_size()))
        if key in seen_storages:
            continue
        seen_storages.add(key)
        total += key[1]
    return total


def _collect_obj_tensors(obj: Any, depth: int = 0) -> list[torch.Tensor]:
    if obj is None or depth > 5:
        return []
    if isinstance(obj, torch.Tensor):
        return [obj]
    out: list[torch.Tensor] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_collect_obj_tensors(v, depth + 1))
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            out.extend(_collect_obj_tensors(v, depth + 1))
    elif hasattr(obj, "__dict__"):
        for k, v in obj.__dict__.items():
            if k in ("model", "adapter", "profile", "static_cache", "indexer_module"):
                continue
            out.extend(_collect_obj_tensors(v, depth + 1))
    return out


def query_process_and_device_nvml_mib(device: torch.device) -> dict[str, float | str]:
    """Query BOTH device-scoped and process-scoped GPU memory; returns 'NOT_MEASURED' if unavailable."""
    if device.type != "cuda":
        return {"device_nvml_used_mib": "NOT_MEASURED", "process_nvml_used_mib": "NOT_MEASURED"}
    dev_used: float | str = "NOT_MEASURED"
    try:
        free_b, tot_b = torch.cuda.mem_get_info(device)
        dev_used = round((tot_b - free_b) / (1024**2), 1)
    except Exception:
        pass

    proc_used: float | str = "NOT_MEASURED"
    pid = os.getpid()
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
        for ln in out.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                proc_used = round(float(parts[1]), 1)
                break
    except Exception:
        pass
    return {"device_nvml_used_mib": dev_used, "process_nvml_used_mib": proc_used}


def collect_authoritative_session_memory_mib(
    *,
    static_cache: Any,
    backend: Any,
    indexer: Any | None,
    device: torch.device,
    allocator_reserved_delta_mib: float | str = "NOT_MEASURED",
    cuda_graph_private_pool_mib: float | str = "NOT_MEASURED",
    graph_pool_delta_mib: float | str | None = None,
    recon_summary_tensors: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Collect deduplicated memory breakdown across ALL 11 P0-2.6 / AG-2.5 required buckets (in MiB).

    P0-2.5 Fix: Strictly separates signed `allocator_reserved_delta_mib` (which may be negative when
    transient prefill segments shrink) from nonnegative physical `cuda_graph_private_pool_mib`
    (kept 'NOT_MEASURED' unless a verified nonnegative driver-level pool ownership probe is supplied!).
    """
    if graph_pool_delta_mib is not None and allocator_reserved_delta_mib == "NOT_MEASURED":
        allocator_reserved_delta_mib = graph_pool_delta_mib
    if isinstance(cuda_graph_private_pool_mib, (int, float)) and float(cuda_graph_private_pool_mib) < 0.0:
        raise ValueError(f"Physical cuda_graph_private_pool_mib must be nonnegative, got {cuda_graph_private_pool_mib}")
    seen: set[tuple[int, int]] = set()
    to_mib = lambda b: round(float(b) / (1024**2), 3)

    # 1 & 2. Native KV vs Compressed KV payload + metadata inside UniversalStaticCache
    native_kv_tensors: list[torch.Tensor] = []
    comp_kv_tensors: list[torch.Tensor] = []
    if static_cache is not None and hasattr(static_cache, "_storage"):
        for lid, spec in static_cache.specs.items():
            if spec.kind == "cross_layer_shared_kv":
                continue
            st = static_cache._storage.get(lid)
            ts = _collect_obj_tensors(st)
            if spec.kind in ("quantized_dual_kv", "shared_projection_kv") and "bf16" not in str(spec.precision).lower():
                comp_kv_tensors.extend(ts)
            else:
                native_kv_tensors.extend(ts)
    native_kv_b = _unique_tensor_bytes(native_kv_tensors, seen)
    comp_kv_b = _unique_tensor_bytes(comp_kv_tensors, seen)

    # 3. Indexer / selector weights (learned Indexer OR calibration PCA/asymmetric Q&K projections!)
    idx_w_tensors = list(indexer.parameters()) + list(indexer.buffers()) if indexer is not None else []
    if backend is not None:
        for attr in ("stat_key_proj_by_layer", "stat_query_proj_by_layer"):
            mp = getattr(backend, attr, None)
            if isinstance(mp, dict):
                idx_w_tensors.extend(_collect_obj_tensors(mp))
    idx_w_b = _unique_tensor_bytes(idx_w_tensors, seen)

    # 4. Indexer persistent state (`UniversalIncrementalBlockIndexerCache` slots!)
    idx_state_tensors: list[torch.Tensor] = []
    if backend is not None and hasattr(backend, "_inc_indexer_caches"):
        for ic in backend._inc_indexer_caches.values():
            idx_state_tensors.extend(_collect_obj_tensors(getattr(ic, "_slots", {})))
    idx_state_b = _unique_tensor_bytes(idx_state_tensors, seen)

    # 5. Shared CSA2 candidate state
    shared_cand_tensors = _collect_obj_tensors(getattr(backend, "_shared_leader_state", {})) if backend is not None else []
    shared_cand_b = _unique_tensor_bytes(shared_cand_tensors, seen)

    # 6. Reconstruction summaries (if present)
    recon_b = _unique_tensor_bytes(recon_summary_tensors or [], seen)

    # 7. Selection workspaces (`StaticHierarchicalWorkspace`)
    ws_tensors = _collect_obj_tensors(getattr(backend, "_static_workspaces", {})) if backend is not None else []
    ws_b = _unique_tensor_bytes(ws_tensors, seen)

    # 8. Temporary / staging allocations (prefill staging, rope tables, pos grids)
    temp_tensors: list[torch.Tensor] = []
    if backend is not None:
        temp_tensors.extend(_collect_obj_tensors(getattr(backend, "_prefill_staging_kv", {})))
        temp_tensors.extend(_collect_obj_tensors(getattr(backend, "_graph_dense_pos_grid", {})))
        temp_tensors.extend(_collect_obj_tensors(getattr(backend, "_rope_tables", {})))
    temp_b = _unique_tensor_bytes(temp_tensors, seen)

    # 9. Peak allocated & reserved + NVML (process & device)
    peak_alloc: float | str = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else "NOT_MEASURED"
    peak_res: float | str = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2) if device.type == "cuda" else "NOT_MEASURED"
    nvml = query_process_and_device_nvml_mib(device)

    total_dedup_mib = to_mib(native_kv_b + comp_kv_b + idx_w_b + idx_state_b + shared_cand_b + recon_b + ws_b + temp_b)
    return {
        "schema": "hhsa_authoritative_memory_v1",
        "deduplicated_by_storage_ptr": True,
        "native_kv_mib": to_mib(native_kv_b),
        "compressed_kv_payload_and_meta_mib": to_mib(comp_kv_b),
        "total_kv_mib": to_mib(native_kv_b + comp_kv_b),
        "indexer_weights_mib": to_mib(idx_w_b),
        "indexer_persistent_state_mib": to_mib(idx_state_b),
        "shared_candidate_state_mib": to_mib(shared_cand_b),
        "reconstruction_summaries_mib": to_mib(recon_b),
        "selection_workspace_mib": to_mib(ws_b),
        "temporary_allocations_mib": to_mib(temp_b),
        "allocator_reserved_delta_mib": allocator_reserved_delta_mib,
        "cuda_graph_private_pool_mib": cuda_graph_private_pool_mib,
        "cuda_graph_pool_delta_mib": cuda_graph_private_pool_mib,  # Never negative!
        "total_hhsa_dedup_resident_mib": total_dedup_mib,
        "peak_allocated_mib": peak_alloc,
        "peak_reserved_mib": peak_res,
        "device_nvml_used_mib": nvml["device_nvml_used_mib"],
        "process_nvml_used_mib": nvml["process_nvml_used_mib"],
    }
