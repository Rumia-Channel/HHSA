"""Strict provenance validation for formal Auto Layer-Adaptive calibration policies.

Only **Auto Calibration** policies generated + verified on `train_corpus_v2` may be
accepted by formal evaluation. Manual baselines, historical artifacts, synthetic /
mock curves, unknown types, contradictions, and incomplete measurement linkage are
neither silently accepted nor converted. Truthy `1`, `"true"`, missing values, and
self-reported booleans alone are rejected. Validator checks internal consistency;
actual corpus SHA + paired measurement truth are established by trusted collector +
pre-registration + `measurement_records`, not invented here. 
"""

from __future__ import annotations

from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Mapping

TRAIN_CORPUS_V2 = "train_corpus_v2"
CALIBRATION_SOURCE = TRAIN_CORPUS_V2
SPLIT = "train"; SOURCE_CORPUS = TRAIN_CORPUS_V2; FORMAL = True
MEASUREMENT_KINDS = frozenset({"measured", "verified"})
TRAIN_JSONL_SHA256 = "de6f2103317619a4c34205d048f5932390cf5b24812bcfae67471d8d0d0baab4"
TRAIN_CORPUS_SHA256 = "80af45e0eabe7fe23cd3fe0eea71de1a7d3fb642040bf2a13276a47bf86a9c73"
CANONICAL_TRAIN_JSONL_SHA256 = TRAIN_JSONL_SHA256; CANONICAL_TRAIN_DATASET_SHA256 = TRAIN_CORPUS_SHA256
REQUIRED_SOURCE_KEYS = ("source_corpus",)
PROVENANCE_REQUIRED_KEYS = ("source_corpus", "sample_ids", "measurement_records", "checkpoint", "conditions", "k", "c", "metric")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping): raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    return value

def _bool(value: object, name: str, expected: bool = True) -> bool:
    if type(value) is not bool or value is not expected: raise ValueError(f"{name} must be boolean {expected}, got {value!r}")
    return value

def _str(value: object, name: str, expected: str | frozenset[str] | set[str]) -> str:
    if type(value) is not str: raise ValueError(f"{name} must be string, got {type(value).__name__}")
    if isinstance(expected,str): ok = value == expected
    else: ok = value in expected
    if not ok: raise ValueError(f"{name} invalid value {value!r}; expected {expected}")
    return value

def _sha(value: object, name: str, expected: str | None = None) -> str:
    if type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value.lower()): raise ValueError(f"{name} must be SHA-256 hex")
    if expected is not None and value.lower() != expected: raise ValueError(f"{name} SHA mismatch got {value!r} expected {expected!r}")
    return value

def _ids(value: object, name: str) -> list[str]:
    if not isinstance(value,(list,tuple)) or not value: raise ValueError(f"{name} must be a nonempty list")
    out=[]
    for item in value:
        if type(item) not in (str,int) or (type(item) is str and not item): raise ValueError(f"invalid id in {name}: {item!r}")
        out.append(str(item))
    return out

def _int_keys(mapping: Mapping[int,int] | Mapping[str,int], name: str) -> tuple[dict[int,int],dict[int,int]]:
    raw={}; cleaned={}
    for k,v in mapping.items():
        if type(k) not in (str,int) or type(v) is not int or type(k) is bool or type(v) is bool: raise ValueError(f"{name} keys/values must be integer, got {k!r}:{v!r}")
        try: key=int(k)
        except (ValueError,TypeError) as exc: raise ValueError(f"{name} integer key required") from exc
        if key <0 or v <=0 or (type(k) is str and (not k.isdigit() or str(key)!=k)): raise ValueError(f"{name} invalid {k!r}:{v!r}")
        raw[key]=int(v); cleaned[key]=int(v)
    return raw,cleaned

def validate_formal_train_calibration_policy(policy: object) -> Mapping[str, object]:
    """Validate formal Auto policy + provenance; return immutable-shaped mapping view."""
    p=_mapping(policy,"budget policy"); kind=p.get("measurement_kind","unspecified")
    _str(kind,"measurement_kind",MEASUREMENT_KINDS); _bool(p.get("measurement_verified"),"measurement_verified"); _bool(p.get("source_verified"),"source_verified"); _bool(p.get("formal_train_corpus_v2"),"formal_train_corpus_v2")
    _str(p.get("calibration_source"),"calibration_source",CALIBRATION_SOURCE); _str(p.get("split"),"split",SPLIT); _str(p.get("source_corpus"),"source_corpus",SOURCE_CORPUS)
    # Contradictory source/split aliases cannot override authoritative fields.
    for key in ("source_split","corpus_split","dataset_split"):
        if key in p: _str(p[key],key,SPLIT)
    for key in ("corpus","corpus_name","source_dataset","corpus_source"):
        if key in p: _str(p[key],key,TRAIN_CORPUS_V2)
    if "measurement_status" in p:
        _str(p["measurement_status"],"measurement_status",{"formal_train_corpus_v2_verified", kind}); 
    if p.get("provenance_status") not in (None,"formal_train_corpus_v2_verified"): raise ValueError(f"contradictory provenance_status {p.get('provenance_status')!r}")
    _sha(p.get("corpus_train_jsonl_sha256"),"corpus_train_jsonl_sha256",TRAIN_JSONL_SHA256); _sha(p.get("corpus_train_sha256"),"corpus_train_sha256",TRAIN_CORPUS_SHA256)
    # Optional aliases, if present, must agree, never override.
    for key in ("train_jsonl_sha256",):
        if key in p: _sha(p[key],key,TRAIN_JSONL_SHA256)
    for key in ("train_dataset_sha","train_corpus_sha256","corpus_train_dataset_sha256"):
        if key in p: _sha(p[key],key,TRAIN_CORPUS_SHA256)
    if "corpus_sha256" in p:
        value=p["corpus_sha256"]
        if value not in (TRAIN_JSONL_SHA256,TRAIN_CORPUS_SHA256): raise ValueError("corpus_sha256 contradicts canonical train_corpus_v2 SHA")
    provenance=_mapping(p.get("measurement_provenance"),"measurement_provenance")
    for key in PROVENANCE_REQUIRED_KEYS:
        if key not in provenance or provenance[key] in (None,"",[],{}): raise ValueError(f"measurement_provenance missing {key}")
    source_value = provenance.get("source_corpus",provenance.get("source_dataset",provenance.get("calibration_source"))); _str(source_value,"measurement_provenance.source_corpus",TRAIN_CORPUS_V2)
    if "split" in provenance: _str(provenance["split"],"measurement_provenance.split",SPLIT)
    if "source_split" in provenance: _str(provenance["source_split"],"measurement_provenance.source_split",SPLIT)
    if "calibration_source" in provenance: _str(provenance["calibration_source"],"measurement_provenance.calibration_source",TRAIN_CORPUS_V2)
    _ids(provenance["sample_ids"],"measurement_provenance.sample_ids")
    for key in ("source_sha256","corpus_sha256","source_corpus_sha256","corpus_train_sha256","train_dataset_sha"):
        if key in provenance:
            if provenance[key] != TRAIN_CORPUS_SHA256: raise ValueError(f"measurement_provenance.{key} contradicts canonical dataset SHA")
    for key in ("source_jsonl_sha256","corpus_train_jsonl_sha256","train_jsonl_sha256"):
        if key in provenance:
            if provenance[key] != TRAIN_JSONL_SHA256: raise ValueError(f"measurement_provenance.{key} contradicts canonical JSONL SHA")
    checkpoint=provenance["checkpoint"]
    if type(checkpoint) is not str or not checkpoint: raise ValueError("checkpoint must be nonempty string")
    if checkpoint.startswith("synthetic") or checkpoint.startswith("mock") or checkpoint == "placeholder": raise ValueError("synthetic/mock/placeholder checkpoint cannot prove formal measurement")
    checkpoint_sha=provenance.get("checkpoint_sha256",provenance.get("checkpoint_hash"))
    if checkpoint_sha is None: raise ValueError("measurement_provenance checkpoint_sha256 required")
    _sha(checkpoint_sha,"measurement_provenance.checkpoint_sha256")
    conditions=_mapping(provenance["conditions"],"measurement_provenance.conditions")
    if not conditions: raise ValueError("measurement conditions empty")
    k_info=_mapping(provenance["k"],"measurement_provenance.k"); c_info=_mapping(provenance["c"],"measurement_provenance.c")
    if not k_info or not c_info: raise ValueError("K/C measurement linkage empty")
    _str(provenance["metric"],"measurement_provenance.metric",{"output_rel_l2","attention_output_relative_l2","attention_output_relative_l2_error"})
    records=provenance["measurement_records"]
    if not isinstance(records,list) or not records: raise ValueError("measurement_records must be nonempty list")
    seen_record_ids=set(); seen_measurement_keys=set(); seen_samples=set()
    for i,record_raw in enumerate(records):
        record=_mapping(record_raw,f"measurement_records[{i}]"); name=f"measurement_records[{i}]"
        for required_record_key in ("checkpoint","checkpoint_sha256","metric","source","split","calibration_source","conditions"):
            if required_record_key not in record or record[required_record_key] in (None,"",{}): raise ValueError(f"{name}.{required_record_key} required")
        record_id = record.get("record_id",record.get("measurement_id",record.get("id")))
        if type(record_id) not in (str,int) or record_id=="": raise ValueError(f"{name}.record_id required")
        record_id_str=str(record_id)
        if record_id_str in seen_record_ids: raise ValueError(f"duplicate record_id {record_id_str}")
        seen_record_ids.add(record_id_str)
        record_sha=record.get("sha256",record.get("record_sha256",record.get("source_sha256"))); _sha(record_sha,f"{name}.sha256")
        record_sample = record.get("sample_id",record.get("sample",record.get("source_id",record.get("doc_id")))); 
        if type(record_sample) not in (str,int) or record_sample=="": raise ValueError(f"{name}.sample id required")
        sample_str=str(record_sample)
        record_layer=record.get("layer_idx",record.get("layer")); record_k=record.get("k",record.get("k_tokens",record.get("k_value"))); record_c=record.get("c",record.get("c_tokens",record.get("c_value"))); record_conditions=record.get("conditions",record.get("condition")); record_output=record.get("output_rel_l2",record.get("measured_value",record.get("value"))); record_checkpoint=record.get("checkpoint"); record_metric=record.get("metric"); record_source=record.get("source"); record_split=record.get("split"); record_cal=record.get("calibration_source")
        for field,value in (("layer_idx",record_layer),("k",record_k),("c",record_c),("output_rel_l2",record_output)): 
            if value is None: raise ValueError(f"{name}.{field} required")
        if type(record_layer) is not int or record_layer <0 or type(record_k) is not int or record_k <=0 or type(record_c) is not int or record_c <=0 or record_k > record_c: raise ValueError(f"{name} invalid layer/K/C type/range or K>C")
        if type(record_output) not in (int,float) or type(record_output) is bool or not isfinite(float(record_output)) or float(record_output)<0: raise ValueError(f"{name}.output_rel_l2 must be finite nonnegative")
        if not isinstance(record_conditions,Mapping) or not record_conditions: raise ValueError(f"{name}.conditions mapping required")
        if type(record_checkpoint) is not str or not record_checkpoint: raise ValueError(f"{name}.checkpoint must be nonempty string")
        if record_checkpoint != checkpoint: raise ValueError(f"{name}.checkpoint contradicts measurement checkpoint")
        record_ckpt_sha = record.get("checkpoint_sha256", record.get("checkpoint_hash"))
        _sha(record_ckpt_sha, f"{name}.checkpoint_sha256")
        if str(record_ckpt_sha).lower() != str(checkpoint_sha).lower():
            raise ValueError(f"{name}.checkpoint_sha256 contradicts measurement_provenance.checkpoint_sha256")
        _str(record_metric,f"{name}.metric",provenance["metric"]); _str(record_source,f"{name}.source",TRAIN_CORPUS_V2); _str(record_split,f"{name}.split",SPLIT); _str(record_cal,f"{name}.calibration_source",TRAIN_CORPUS_V2)
        key=(record_id_str,sample_str,str(record_layer),str(record_k),str(record_c)); measurement_key=(str(record_layer),str(record_k),str(record_c),sample_str); 
        if measurement_key in seen_measurement_keys: raise ValueError(f"duplicate measurement target {measurement_key}")
        seen_measurement_keys.add(measurement_key); seen_samples.add(sample_str); _=key
    # K/C in policy + provenance refer to optimizer K/C totals + actual measured
    # per-layer records; no synthetic source, test source, or missing data hidden.
    k_per_layer,_cleaned_k=_int_keys(dict(p.get("k_per_layer") or {}),"k_per_layer"); c_per_leader,_cleaned_c=_int_keys(dict(p.get("c_per_leader") or {}),"c_per_leader"); 
    if not k_per_layer or not c_per_leader: raise ValueError("k_per_layer/c_per_leader required nonempty")
    raw_f2l = p.get("follower_to_leader") or {}
    f2l: dict[int, int] = {}
    if isinstance(raw_f2l, Mapping) and raw_f2l:
        for fk, lv in raw_f2l.items():
            f2l[int(str(fk))] = int(str(lv))
    expected_leaders = set(k_per_layer.keys()) - set(f2l.keys())
    if f2l:
        if set(c_per_leader.keys()) != expected_leaders:
            raise ValueError(
                f"c_per_leader keys {sorted(c_per_leader)} must match leaders {sorted(expected_leaders)} "
                f"(followers={sorted(f2l)})"
            )
        for fid, lid in f2l.items():
            if lid not in c_per_leader:
                raise ValueError(f"Follower {fid} maps to non-leader {lid} absent from c_per_leader")
            if fid in k_per_layer and k_per_layer[fid] > c_per_leader[lid]:
                raise ValueError(f"Follower {fid} K={k_per_layer[fid]} exceeds leader {lid} C={c_per_leader[lid]}")
    else:
        for leader,k_value in k_per_layer.items():
            if leader not in c_per_leader: raise ValueError(f"C per leader missing for layer {leader}")
    for leader,c_value in c_per_leader.items():
        if leader in k_per_layer and k_per_layer[leader] > c_value: raise ValueError(f"C<K at leader {leader}")
    measured_layers={int(r.get("layer_idx",r.get("layer",-1))) for r in records if isinstance(r,Mapping)}
    k_layers=set(k_per_layer)
    if not k_layers.issubset(measured_layers):
        raise ValueError(f"Policy k_per_layer layers {sorted(k_layers - measured_layers)} absent from measurement_records")
    sample_ids=set(_ids(provenance["sample_ids"],"sample_ids"))
    if not seen_samples.issubset(sample_ids):
        raise ValueError(f"measurement_records sample_ids {sorted(seen_samples - sample_ids)} not listed in provenance.sample_ids")
    return p


def validate_formal_train_corpus_v2_calibration(policy: object) -> Mapping[str,object]:
    return validate_formal_train_calibration_policy(policy)

def sha256_file(path: Path | str) -> str:
    h=sha256(); 
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
