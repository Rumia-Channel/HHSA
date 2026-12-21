"""Cloned checkpoint + in-place restore for CUDA Graph cache + dispatch state.

Preserves tensor identity, storage `data_ptr()`, nested containers, and shared aliases
via object-ID memoization across snapshot and restore. No model weights or read-only
fields are invented; tensor shapes/dtype/device must match. Partial graph vs full model
vs eager/fallback are explicit in caller; no silent fallback. No GPU test claim.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class TensorSnapshot:
    value: torch.Tensor
    source_id: int = 0


@dataclass(frozen=True)
class ScalarSnapshot:
    value: object


@dataclass(frozen=True)
class ContainerSnapshot:
    kind: str  # dict | list | tuple | set
    value: object
    source_id: int = 0


@dataclass(frozen=True)
class AliasRef:
    """Reference to an already-snapshotted object ID (preserves shared tensor/container aliases)."""

    target_id: int


def snapshot_tree(value: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Recursively snapshot tensors and mutable containers while preserving shared aliases."""
    if _memo is None:
        _memo = {}
    if isinstance(value, torch.Tensor):
        oid = id(value)
        if oid in _memo:
            return AliasRef(oid)
        snap = TensorSnapshot(value.detach().clone(), source_id=oid)
        _memo[oid] = snap
        return snap
    if value is None or type(value) in (bool, int, float, str, bytes):
        return ScalarSnapshot(value)
    if isinstance(value, Mapping):
        oid = id(value)
        if oid in _memo:
            return AliasRef(oid)
        out_dict: dict[Any, Any] = {}
        snap = ContainerSnapshot("dict", out_dict, source_id=oid)
        _memo[oid] = snap
        for k, v in value.items():
            out_dict[k] = snapshot_tree(v, _memo)
        return snap
    if isinstance(value, list):
        oid = id(value)
        if oid in _memo:
            return AliasRef(oid)
        out_list: list[Any] = []
        snap = ContainerSnapshot("list", out_list, source_id=oid)
        _memo[oid] = snap
        for v in value:
            out_list.append(snapshot_tree(v, _memo))
        return snap
    if isinstance(value, tuple):
        return ContainerSnapshot("tuple", tuple(snapshot_tree(v, _memo) for v in value), source_id=id(value))
    if isinstance(value, set):
        return ContainerSnapshot("set", set(value), source_id=id(value))
    return ScalarSnapshot(value)


def _index_snapshots(snap: Any, index: dict[int, Any]) -> None:
    if isinstance(snap, TensorSnapshot) and snap.source_id:
        index[snap.source_id] = snap
    elif isinstance(snap, ContainerSnapshot):
        if snap.source_id:
            index[snap.source_id] = snap
        if snap.kind == "dict":
            assert isinstance(snap.value, dict)
            for v in snap.value.values():
                _index_snapshots(v, index)
        elif snap.kind in ("list", "tuple"):
            for v in snap.value:  # type: ignore[union-attr]
                _index_snapshots(v, index)


def _materialize(snapshot: Any, _index: dict[int, Any] | None = None, _mat_memo: dict[int, Any] | None = None) -> Any:
    if _index is None:
        _index = {}
        _index_snapshots(snapshot, _index)
    if _mat_memo is None:
        _mat_memo = {}
    if isinstance(snapshot, AliasRef):
        if snapshot.target_id in _mat_memo:
            return _mat_memo[snapshot.target_id]
        target = _index.get(snapshot.target_id)
        if target is None:
            raise KeyError(f"Unresolved AliasRef target_id={snapshot.target_id}")
        return _materialize(target, _index, _mat_memo)
    if isinstance(snapshot, TensorSnapshot):
        t = snapshot.value.detach().clone()
        if snapshot.source_id:
            _mat_memo[snapshot.source_id] = t
        return t
    if isinstance(snapshot, ScalarSnapshot):
        return snapshot.value
    if isinstance(snapshot, ContainerSnapshot):
        if snapshot.kind == "dict":
            out_d: dict[Any, Any] = {}
            if snapshot.source_id:
                _mat_memo[snapshot.source_id] = out_d
            for k, v in snapshot.value.items():  # type: ignore[union-attr]
                out_d[k] = _materialize(v, _index, _mat_memo)
            return out_d
        if snapshot.kind == "list":
            out_l: list[Any] = []
            if snapshot.source_id:
                _mat_memo[snapshot.source_id] = out_l
            for v in snapshot.value:  # type: ignore[union-attr]
                out_l.append(_materialize(v, _index, _mat_memo))
            return out_l
        if snapshot.kind == "tuple":
            return tuple(_materialize(v, _index, _mat_memo) for v in snapshot.value)  # type: ignore[union-attr]
        if snapshot.kind == "set":
            return set(snapshot.value)  # type: ignore[arg-type]
    return snapshot


def _restore_value(
    current: Any,
    snapshot: Any,
    assign: Callable[[Any], None],
    *,
    _index: dict[int, Any],
    _restored_targets: dict[int, Any],
) -> None:
    if isinstance(snapshot, AliasRef):
        if snapshot.target_id in _restored_targets:
            live_obj = _restored_targets[snapshot.target_id]
            if current is not live_obj:
                assign(live_obj)
            return
        target = _index.get(snapshot.target_id)
        if target is None:
            raise KeyError(f"Unresolved AliasRef target_id={snapshot.target_id}")
        _restore_value(current, target, assign, _index=_index, _restored_targets=_restored_targets)
        return
    if isinstance(snapshot, TensorSnapshot):
        if isinstance(current, torch.Tensor):
            if (
                current.shape != snapshot.value.shape
                or current.dtype != snapshot.value.dtype
                or current.device != snapshot.value.device
            ):
                raise ValueError("tensor shape/dtype/device restore mismatch")
            with torch.no_grad():
                current.copy_(snapshot.value)
            if snapshot.source_id:
                _restored_targets[snapshot.source_id] = current
            return
        new_t = snapshot.value.detach().clone()
        if snapshot.source_id:
            _restored_targets[snapshot.source_id] = new_t
        assign(new_t)
        return
    if isinstance(snapshot, ScalarSnapshot):
        assign(snapshot.value)
        return
    if isinstance(snapshot, ContainerSnapshot):
        if snapshot.kind == "dict":
            src = snapshot.value
            assert isinstance(src, dict)
            if isinstance(current, Mapping):
                if snapshot.source_id:
                    _restored_targets[snapshot.source_id] = current
                for key, val in src.items():
                    if key in current:
                        _restore_value(
                            current[key],
                            val,
                            (lambda value, k=key: current.__setitem__(k, value)),  # type: ignore[attr-defined]
                            _index=_index,
                            _restored_targets=_restored_targets,
                        )
                    elif isinstance(current, dict):
                        current[key] = _materialize(val, _index, _restored_targets)
                if isinstance(current, dict):
                    for key in list(current.keys()):
                        if key not in src:
                            del current[key]
                return
            assign(_materialize(snapshot, _index, _restored_targets))
            return
        if snapshot.kind == "list":
            src = snapshot.value
            assert isinstance(src, list)
            if isinstance(current, list):
                if snapshot.source_id:
                    _restored_targets[snapshot.source_id] = current
                if len(current) > len(src):
                    del current[len(src) :]
                overlap = min(len(current), len(src))
                for i in range(overlap):
                    _restore_value(
                        current[i],
                        src[i],
                        lambda value, i=i: current.__setitem__(i, value),
                        _index=_index,
                        _restored_targets=_restored_targets,
                    )
                for i in range(overlap, len(src)):
                    current.append(_materialize(src[i], _index, _restored_targets))
                return
            assign(_materialize(snapshot, _index, _restored_targets))
            return
        if snapshot.kind == "tuple":
            src = snapshot.value
            assert isinstance(src, tuple)
            if isinstance(current, tuple) and len(current) == len(src):
                all_in_place = True
                for i, val in enumerate(src):
                    if isinstance(val, (TensorSnapshot, AliasRef)) and isinstance(current[i], torch.Tensor):
                        _restore_value(
                            current[i],
                            val,
                            lambda _v: None,
                            _index=_index,
                            _restored_targets=_restored_targets,
                        )
                    elif isinstance(val, ScalarSnapshot) and current[i] == val.value:
                        continue
                    else:
                        all_in_place = False
                if all_in_place:
                    return
            assign(_materialize(snapshot, _index, _restored_targets))
            return
        assign(_materialize(snapshot, _index, _restored_targets))
        return
    assign(snapshot)


def snapshot_obj(obj: Any, *, attrs: tuple[str, ...] | None = None, _memo: dict[int, Any] | None = None) -> ContainerSnapshot:
    if _memo is None:
        _memo = {}
    names = attrs if attrs is not None else tuple(vars(obj).keys())
    return ContainerSnapshot(
        "dict",
        {name: snapshot_tree(getattr(obj, name), _memo) for name in names if hasattr(obj, name)},
        source_id=id(obj),
    )


def restore_obj(obj: Any, snapshot: Any, *, _index: dict[int, Any] | None = None, _restored_targets: dict[int, Any] | None = None) -> None:
    if not isinstance(snapshot, ContainerSnapshot) or snapshot.kind != "dict":
        raise ValueError("snapshot_obj output required")
    if _index is None:
        _index = {}
        _index_snapshots(snapshot, _index)
    if _restored_targets is None:
        _restored_targets = {}
    src = snapshot.value
    assert isinstance(src, dict)
    for name, val in src.items():
        name_str = str(name)
        if not hasattr(obj, name_str):
            continue
        current = getattr(obj, name_str)
        _restore_value(
            current,
            val,
            lambda value, name=name_str: setattr(obj, name, value),
            _index=_index,
            _restored_targets=_restored_targets,
        )


def snapshot_cache_and_backend(cache: Any, backend: Any | None = None) -> dict[str, Any]:
    memo: dict[int, Any] = {}
    snap: dict[str, Any] = {
        "cache": snapshot_obj(cache, _memo=memo),
        "cache_layers": [snapshot_obj(layer, _memo=memo) for layer in (getattr(cache, "layers", None) or [])],
    }
    if backend is not None:
        snap.update(
            {
                "backend_candidate": snapshot_obj(backend.candidate_buf, _memo=memo)
                if hasattr(backend, "candidate_buf")
                else None,
                "backend_int8": {
                    str(k): snapshot_obj(v, _memo=memo)
                    for k, v in (getattr(backend, "int8_caches", {}) or {}).items()
                },
                "backend_indexer": snapshot_obj(backend.indexer_cache, _memo=memo)
                if hasattr(backend, "indexer_cache")
                else None,
                "backend_partial": ContainerSnapshot(
                    "dict",
                    {
                        k: snapshot_obj(v, _memo=memo)
                        for k, v in (getattr(backend, "_partial_slots", {}) or {}).items()
                    },
                )
                if hasattr(backend, "_partial_slots")
                else None,
                "backend_gpu_pos": snapshot_tree(backend.gpu_q_pos, _memo=memo)
                if hasattr(backend, "gpu_q_pos")
                else None,
                "backend_warmup": snapshot_tree(backend._partial_warmup_rem, _memo=memo)
                if hasattr(backend, "_partial_warmup_rem")
                else None,
            }
        )
    return snap


def restore_cache_and_backend(cache: Any, snapshot: Mapping[str, Any], backend: Any | None = None) -> None:
    index: dict[int, Any] = {}
    for val in snapshot.values():
        if isinstance(val, list):
            for item in val:
                _index_snapshots(item, index)
        elif isinstance(val, dict):
            for item in val.values():
                _index_snapshots(item, index)
        else:
            _index_snapshots(val, index)
    restored_targets: dict[int, Any] = {}

    restore_obj(cache, snapshot["cache"], _index=index, _restored_targets=restored_targets)
    layers = getattr(cache, "layers", None) or []
    for i, layer_snap in enumerate(snapshot.get("cache_layers", [])):
        if i < len(layers):
            restore_obj(layers[i], layer_snap, _index=index, _restored_targets=restored_targets)
    if backend is None:
        return
    if snapshot.get("backend_candidate") is not None and hasattr(backend, "candidate_buf"):
        restore_obj(backend.candidate_buf, snapshot["backend_candidate"], _index=index, _restored_targets=restored_targets)
    for k, v in (snapshot.get("backend_int8") or {}).items():
        key = int(k)
        if key in backend.int8_caches:
            restore_obj(backend.int8_caches[key], v, _index=index, _restored_targets=restored_targets)
    if snapshot.get("backend_indexer") is not None and hasattr(backend, "indexer_cache"):
        restore_obj(backend.indexer_cache, snapshot["backend_indexer"], _index=index, _restored_targets=restored_targets)
    if snapshot.get("backend_partial") is not None and hasattr(backend, "_partial_slots"):
        source = snapshot["backend_partial"]
        if isinstance(source, ContainerSnapshot) and source.kind == "dict":
            source_map = source.value
            assert isinstance(source_map, dict)
            for key, val in source_map.items():
                if key in backend._partial_slots and isinstance(val, ContainerSnapshot):
                    restore_obj(backend._partial_slots[key], val, _index=index, _restored_targets=restored_targets)
    if snapshot.get("backend_gpu_pos") is not None and hasattr(backend, "gpu_q_pos"):
        _restore_value(
            backend.gpu_q_pos,
            snapshot["backend_gpu_pos"],
            lambda value: setattr(backend, "gpu_q_pos", value),
            _index=index,
            _restored_targets=restored_targets,
        )
    if snapshot.get("backend_warmup") is not None and hasattr(backend, "_partial_warmup_rem"):
        _restore_value(
            backend._partial_warmup_rem,
            snapshot["backend_warmup"],
            lambda value: setattr(backend, "_partial_warmup_rem", value),
            _index=index,
            _restored_targets=restored_targets,
        )
