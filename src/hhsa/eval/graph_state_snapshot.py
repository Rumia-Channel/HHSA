"""Cloned checkpoint + in-place restore for CUDA Graph cache + dispatch state.

Snapshot tensors + containers + scalar + shared KIVI/SWA/GDN/KV + Indexer + INT8 +
Candidate + Rerank + Pending + K/C + cache len + query positions + metadata. No model
weights or read-only fields are invented; tensor shapes/dtype/device must match.
Restore preserves existing tensor storage addresses + fixed shape. Partial graph vs
full model vs eager/fallback are explicit in caller; no silent fallback. No GPU test
claim. Restore after capture + failure; reset cursor; re-run output + cache + replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch


@dataclass(frozen=True)
class TensorSnapshot: value: torch.Tensor
@dataclass(frozen=True)
class ScalarSnapshot: value: object
@dataclass(frozen=True)
class ContainerSnapshot:
    kind: str  # dict | list | tuple | set
    value: object


def snapshot_tree(value: Any) -> Any:
    if isinstance(value,torch.Tensor): return TensorSnapshot(value.detach().clone())
    if value is None or type(value) in (bool,int,float,str,bytes): return ScalarSnapshot(value)
    if isinstance(value,Mapping): return ContainerSnapshot("dict",{k:snapshot_tree(v) for k,v in value.items()})
    if isinstance(value,list): return ContainerSnapshot("list",[snapshot_tree(v) for v in value])
    if isinstance(value,tuple): return ContainerSnapshot("tuple",tuple(snapshot_tree(v) for v in value))
    if isinstance(value,set): return ContainerSnapshot("set",set(value))
    return ScalarSnapshot(value)

def _materialize(snapshot:Any)->Any:
    if isinstance(snapshot,TensorSnapshot): return snapshot.value.detach().clone()
    if isinstance(snapshot,ScalarSnapshot): return snapshot.value
    if isinstance(snapshot,ContainerSnapshot):
        if snapshot.kind=="dict": return {k:_materialize(v) for k,v in snapshot.value.items()}  # type: ignore[union-attr]
        if snapshot.kind=="list": return [_materialize(v) for v in snapshot.value]  # type: ignore[union-attr]
        if snapshot.kind=="tuple": return tuple(_materialize(v) for v in snapshot.value)  # type: ignore[union-attr]
        if snapshot.kind=="set": return set(snapshot.value)  # type: ignore[arg-type]
    return snapshot

def _restore_value(current:Any,snapshot:Any,assign:Callable[[Any],None])->None:
    if isinstance(snapshot,TensorSnapshot):
        if isinstance(current,torch.Tensor):
            if current.shape!=snapshot.value.shape or current.dtype!=snapshot.value.dtype or current.device!=snapshot.value.device: raise ValueError("tensor shape/dtype/device restore mismatch")
            with torch.no_grad(): current.copy_(snapshot.value); return
        assign(snapshot.value.detach().clone()); return
    if isinstance(snapshot,ScalarSnapshot): assign(snapshot.value); return
    if isinstance(snapshot,ContainerSnapshot):
        if snapshot.kind=="dict":
            src=snapshot.value; assert isinstance(src,dict); 
            if isinstance(current,Mapping):
                for key,val in src.items():
                    if key in current:
                        _restore_value(current[key],val,(lambda value,k=key:current.__setitem__(k,value)))  # type: ignore[attr-defined]
                    elif isinstance(current,dict):
                        current[key] = _materialize(val)
                if isinstance(current,dict):
                    for key in list(current.keys()):
                        if key not in src: del current[key]
                return
            assign(_materialize(snapshot)); return
        if snapshot.kind=="list":
            src=snapshot.value; assert isinstance(src,list); 
            if isinstance(current,list):
                if len(current) > len(src): del current[len(src):]
                overlap=min(len(current),len(src)); 
                for i in range(overlap): _restore_value(current[i],src[i],lambda value,i=i:current.__setitem__(i,value))
                for i in range(overlap,len(src)): current.append(_materialize(src[i]))
                return
            assign(_materialize(snapshot)); return
        if snapshot.kind=="tuple":
            # Tensor contents restore; scalar/container tuple replacement needs assign.
            src=snapshot.value; assert isinstance(src,tuple); 
            if isinstance(current,tuple):
                for i,val in enumerate(src):
                    if i >= len(current): break
                    if isinstance(val,TensorSnapshot) and isinstance(current[i],torch.Tensor): _restore_value(current[i],val,lambda value,i=i:current.__setitem__(i,value))
                return
            assign(_materialize(snapshot)); return
        assign(_materialize(snapshot)); return
    assign(snapshot)


def snapshot_obj(obj:Any,*,attrs:tuple[str,...]|None=None)->ContainerSnapshot:
    names=attrs if attrs is not None else tuple(vars(obj).keys()); return ContainerSnapshot("dict",{name:snapshot_tree(getattr(obj,name)) for name in names if hasattr(obj,name)})


def restore_obj(obj:Any,snapshot:Any)->None:
    if not isinstance(snapshot,ContainerSnapshot) or snapshot.kind!="dict": raise ValueError("snapshot_obj output required")
    src=snapshot.value; assert isinstance(src,dict); 
    for name,val in src.items():
        name_str=str(name); 
        if not hasattr(obj,name_str): continue
        current=getattr(obj,name_str); _restore_value(current,val,lambda value,name=name_str:setattr(obj,name,value))


def snapshot_cache_and_backend(cache:Any,backend:Any|None=None)->dict[str,Any]:
    snap={"cache":snapshot_obj(cache),"cache_layers":[snapshot_obj(layer) for layer in (getattr(cache,"layers",None) or [])]}; 
    if backend is not None:
        snap.update({
            "backend_candidate":snapshot_obj(backend.candidate_buf) if hasattr(backend,"candidate_buf") else None,
            "backend_int8":{str(k):snapshot_obj(v) for k,v in (getattr(backend,"int8_caches",{}) or {}).items()},
            "backend_indexer":snapshot_obj(backend.indexer_cache) if hasattr(backend,"indexer_cache") else None,
            "backend_partial":ContainerSnapshot("dict",{k:snapshot_obj(v) for k,v in (getattr(backend,"_partial_slots",{}) or {}).items()}) if hasattr(backend,"_partial_slots") else None,
            "backend_gpu_pos":snapshot_tree(backend.gpu_q_pos) if hasattr(backend,"gpu_q_pos") else None,
            "backend_warmup":snapshot_tree(backend._partial_warmup_rem) if hasattr(backend,"_partial_warmup_rem") else None,
        })
    return snap


def restore_cache_and_backend(cache:Any,snapshot:Mapping[str,Any],backend:Any|None=None)->None:
    restore_obj(cache,snapshot["cache"]); layers=getattr(cache,"layers",None) or []; 
    for i,layer_snap in enumerate(snapshot.get("cache_layers",[])): 
        if i < len(layers): restore_obj(layers[i],layer_snap)
    if backend is None: return
    if snapshot.get("backend_candidate") is not None and hasattr(backend,"candidate_buf"): restore_obj(backend.candidate_buf,snapshot["backend_candidate"])
    int8_snap=snapshot.get("backend_int8") or {}
    for k,v in int8_snap.items():
        key=int(k); 
        if key in backend.int8_caches: restore_obj(backend.int8_caches[key],v)
    if snapshot.get("backend_indexer") is not None and hasattr(backend,"indexer_cache"): restore_obj(backend.indexer_cache,snapshot["backend_indexer"])
    if snapshot.get("backend_partial") is not None and hasattr(backend,"_partial_slots"):
        # `_partial_slots` contents restored in place; keys fixed at construction.
        source=snapshot["backend_partial"]; 
        if isinstance(source,ContainerSnapshot) and source.kind=="dict":
            source_map=source.value; assert isinstance(source_map,dict); 
            for key,val in source_map.items():
                if key in backend._partial_slots and isinstance(val,ContainerSnapshot): restore_obj(backend._partial_slots[key],val)
    if snapshot.get("backend_gpu_pos") is not None and hasattr(backend,"gpu_q_pos") and isinstance(snapshot["backend_gpu_pos"],TensorSnapshot): _restore_value(backend.gpu_q_pos,snapshot["backend_gpu_pos"],lambda value:setattr(backend,"gpu_q_pos",value))
    if snapshot.get("backend_warmup") is not None and hasattr(backend,"_partial_warmup_rem"): backend._partial_warmup_rem=_materialize(snapshot["backend_warmup"])
