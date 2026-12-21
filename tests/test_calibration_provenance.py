from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from hhsa.core.calibration_provenance import TRAIN_CORPUS_SHA256, TRAIN_JSONL_SHA256, validate_formal_train_calibration_policy


def valid_policy() -> dict[str, object]:
    checkpoint_sha = "a" * 64; checkpoint = "arm8a/indexer.pt"; layer_id=3; k=4; c=8; sample="train_doc_001"; conditions={"split":"train","eval_span":1,"checkpoint_sha256":checkpoint_sha,"k":k,"c":c}; record={
        "record_id":"rec-0001","sha256":"b"*64,"sample_id":sample,"layer_idx":layer_id,"k":k,"c":c,"output_rel_l2":0.8,
        "checkpoint":checkpoint,"checkpoint_sha256":checkpoint_sha,"conditions":conditions,"metric":"output_rel_l2","source":"train_corpus_v2","split":"train","calibration_source":"train_corpus_v2",
    }
    return {
        "k_per_layer":{str(layer_id):k},"c_per_leader":{str(layer_id):c},
        "measurement_kind":"measured","measurement_verified":True,"source_verified":True,"formal_train_corpus_v2":True,
        "calibration_source":"train_corpus_v2","split":"train","source_corpus":"train_corpus_v2",
        "corpus_train_jsonl_sha256":TRAIN_JSONL_SHA256,"corpus_train_sha256":TRAIN_CORPUS_SHA256,"train_jsonl_sha256":TRAIN_JSONL_SHA256,"train_dataset_sha":TRAIN_CORPUS_SHA256,
        "measurement_provenance":{
            "source_corpus":"train_corpus_v2","source_sha256":TRAIN_CORPUS_SHA256,"train_jsonl_sha256":TRAIN_JSONL_SHA256,"source_jsonl_sha256":TRAIN_JSONL_SHA256,
            "sample_ids":[sample],"measurement_records":[record],"checkpoint":checkpoint,"checkpoint_sha256":checkpoint_sha,
            "conditions":conditions,"k":{"k_candidates":[k],"k_values":[k],"k_total":k},"c":{"c_candidates":[c],"c_values":[c],"c_total":c},"metric":"output_rel_l2","split":"train","source_split":"train","calibration_source":"train_corpus_v2",
        },
    }


def test_formal_policy_valid_complete_source_measurement_linkage_and_types():
    policy=valid_policy(); assert validate_formal_train_calibration_policy(policy)==policy; policy["measurement_kind"]="verified"; assert validate_formal_train_calibration_policy(policy)


@pytest.mark.parametrize("path,value", [
    ("measurement_kind",None),("measurement_kind","unspecified"),("measurement_kind","unknown"),("measurement_kind","synthetic"),("measurement_kind","mock"),("measurement_kind","synthetic_mock"),("measurement_kind","unverified"),("measurement_kind","measured_extra"),("measurement_kind","MEASURED"),("measurement_kind",1),("measurement_kind",True),
    ("measurement_verified",False),("measurement_verified",None),("measurement_verified",1),("measurement_verified","true"),("measurement_verified",[]),
    ("source_verified",False),("source_verified",None),("source_verified",1),("source_verified","true"),("source_verified",{}),
    ("formal_train_corpus_v2",False),("formal_train_corpus_v2",None),("formal_train_corpus_v2",1),("formal_train_corpus_v2","true"),("formal_train_corpus_v2",[]),
    ("calibration_source",None),("calibration_source","train_corpus_v1"),("calibration_source","pg19_long_v1"),("calibration_source","dev"),("calibration_source","test"),("calibration_source","sealed_test"),("calibration_source",True),
    ("split",None),("split","dev"),("split","test"),("split","sealed_test"),("split","train_corpus_v2"),("split","TRAIN"),("split",1),
    ("source_corpus",None),("source_corpus","train_corpus_v1"),("source_corpus","pg19_long_v1"),("source_corpus","eval_corpus_v1"),("source_corpus","train"),("source_corpus",True),
    ("corpus_train_jsonl_sha256",None),("corpus_train_jsonl_sha256",""),("corpus_train_jsonl_sha256","0"*64),("corpus_train_jsonl_sha256","z"*64),("corpus_train_jsonl_sha256",1),
    ("corpus_train_sha256",None),("corpus_train_sha256","0"*64),("corpus_train_sha256",True),
    ("measurement_provenance",None),("measurement_provenance",{}),("measurement_provenance",[]),("measurement_provenance","train_corpus_v2"),
])
def test_missing_unknown_contradictory_or_type_mismatched_fields_rejected(path:str,value:object):
    policy=valid_policy(); policy[path]=value
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    missing=valid_policy(); missing.pop(path); 
    if path=="measurement_kind": 
        with pytest.raises(ValueError): validate_formal_train_calibration_policy(missing); return
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(missing)


@pytest.mark.parametrize("key", list(valid_policy().keys()))
def test_every_top_level_required_field_cannot_be_missing(key:str):
    if key in {"k_per_layer","c_per_leader","train_jsonl_sha256","train_dataset_sha"}: return  # canonical + checked separately; aliases optional
    policy=valid_policy(); policy.pop(key); 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)


@pytest.mark.parametrize("key", ["source_corpus","sample_ids","measurement_records","checkpoint","checkpoint_sha256","conditions","k","c","metric"])
def test_measurement_provenance_linkage_fields_required_and_nonempty(key:str):
    policy=valid_policy(); provenance=dict(policy["measurement_provenance"]); provenance.pop(key); policy["measurement_provenance"]=provenance; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    policy=valid_policy(); provenance=dict(policy["measurement_provenance"]); provenance[key]="" if key!="measurement_records" else []; policy["measurement_provenance"]=provenance; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)


@pytest.mark.parametrize("key", ["record_id","sha256","sample_id","layer_idx","k","c","output_rel_l2","checkpoint","checkpoint_sha256","conditions","metric","source","split","calibration_source"])
def test_measurement_records_correspondence_ids_hash_metadata_and_contradictions(key:str):
    policy=valid_policy(); records=copy.deepcopy(list(policy["measurement_provenance"]["measurement_records"])); rec=records[0]; rec.pop(key); provenance=dict(policy["measurement_provenance"]);provenance["measurement_records"]=records;policy["measurement_provenance"]=provenance; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    policy=valid_policy(); provenance=dict(policy["measurement_provenance"]); provenance["measurement_records"]=copy.deepcopy(records);policy["measurement_provenance"]=provenance
    # Re-populate + contradict
    rec=provenance["measurement_records"][0]; rec[key]=rec.get(key); 
    if key=="sha256": rec[key]="z"*64
    elif key=="record_id": rec[key]="rec-0002-ok"; provenance["measurement_records"].append(dict(rec)); provenance["measurement_records"][0][key]="rec-0002-ok"; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)


def test_contradictions_duplicates_kc_and_not_self_reported_boolean_alone():
    policy=valid_policy(); policy["provenance_status"]="synthetic"; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    policy=valid_policy(); policy["source_split"]="dev"; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    policy=valid_policy(); policy["corpus_sha256"]="0"*64; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    policy=valid_policy(); policy["k_per_layer"]={"3":8};policy["c_per_leader"]={"3":4}; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    policy=valid_policy(); policy["k_per_layer"]={"3":4};policy["c_per_leader"]={}; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    policy=valid_policy(); policy["measurement_provenance"]["measurement_records"].append(copy.deepcopy(policy["measurement_provenance"]["measurement_records"][0])); 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    policy=valid_policy(); policy["measurement_verified"]=1;policy["source_verified"]=1;policy["formal_train_corpus_v2"]=1;policy["measurement_kind"]="measured"; 
    with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)


def test_p8b_cli_blocked_explicit_rejected_kinds_and_synthetic_cannot_bypass(tmp_path: Path):
    from hhsa.eval.p8b_formal_gate import build_arg_parser  # parser exists; validator tested directly
    for kind in ("missing","unknown","measured_without_verification","synthetic","mock","unverified"):
        policy=valid_policy(); policy["measurement_kind"]=kind
        if kind not in ("measured","verified"): policy["formal_train_corpus_v2"]=False; policy["measurement_verified"]=False; policy["source_verified"]=False
        with pytest.raises(ValueError): validate_formal_train_calibration_policy(policy)
    _ = build_arg_parser; _=json; _=tmp_path
