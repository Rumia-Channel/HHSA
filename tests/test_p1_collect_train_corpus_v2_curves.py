from __future__ import annotations

import json
from pathlib import Path

import pytest

from hhsa.core.auto_budget_calibrator import TRAIN_CORPUS_V2
from hhsa.eval.p1_auto_budget_calibrate import calibrate_from_curves_json
from hhsa.eval.p1_collect_train_corpus_v2_curves import collect_and_calibrate, collect_layer_curves, verify_policy_connects_to_evaluation


def test_cpu_tiny_synthetic_measured_curve_collector_optimizer_policy_evaluation_connection(tmp_path: Path):
    calls=[]; layers=[5,47]; k_grids={5:(1,4,16),47:(1,4,16)}; latency_samples={}
    def measure(lid:int,k:int,c:int):
        calls.append((lid,k,c)); return {5:1.0,47:.8}[lid] * (1.0 / k) + .02
    def latency(lid:int,k:int,c:int): return 1.0 + k*.001 + (1.0 if lid==47 else .5); 
    aux = {"attention_mass_recall":lambda _lid,k,_c: min(1.0,k/16.0),"attention_entropy":lambda _lid,_k,_c:1.0}
    curves,c_curves=collect_layer_curves(layer_indices=layers,k_candidates=k_grids,measure_output_rel_l2=measure,measure_latency_ms=latency,aux_measures=aux,c_curves=False); assert len(curves)==2; assert curves[0].layer_idx==5 and curves[1].layer_idx==47; assert curves[0].k_candidates==(1,4,16); assert curves[0].attention_mass_recall==(1/16,.25,1.0); assert curves[0].latency_ms; assert curves[0].attention_entropy==(1.0,1.0,1.0); assert not c_curves; _ = latency_samples
    out=tmp_path/"policy.json"; policy=collect_and_calibrate(layer_indices=layers,k_candidates=k_grids,measure_output_rel_l2=measure,total_token_budget=8,measure_latency_ms=latency,aux_measures=None,output_path=out,calibration_source=TRAIN_CORPUS_V2); k={int(k):int(v) for k,v in dict(policy["k_per_layer"]).items()}; c={int(k):int(v) for k,v in dict(policy["c_per_leader"]).items()}; assert sum(k.values())<=8; assert set(k)==set(layers); assert k.keys()==c.keys(); assert policy["calibration_source"]=="train_corpus_v2"; assert policy["split"]=="train"; assert json.loads(out.read_text())==policy; assert verify_policy_connects_to_evaluation(policy)["k_per_layer"]=={k:v for k,v in k.items()}; assert calls


def test_c_curves_and_joint_restricted_fields_are_explicit_measured_not_fabricated():
    leaders=[3,11]; k_grids={3:(1,4,8),11:(1,4,8)}; observed=[]; follower={5:3}; layers=[3,5,11]
    def k_measure(lid:int,k:int,c:int): return 1.0/k
    def c_measure(lid:int,k:int,c:int): observed.append((lid,k,c)); return .9 - c/1000 + k/10000
    def c_latency(lid:int,k:int,c:int): return 1.0 + c/100 + k/1000
    _k,c=collect_layer_curves(layer_indices=layers,k_candidates={x:k_grids.get(x,(1,4,8)) for x in layers},measure_output_rel_l2=k_measure,c_curves=True,measure_c_output_rel_l2=c_measure,measure_c_latency_ms=c_latency,leader_layers=leaders,k_fixed=4,c_candidates={3:(4,8,16),11:(4,8,16)}); assert {x.leader_idx for x in c}==set(leaders); assert c[0].c_candidates==(4,8,16); assert c[0].latency_ms; assert observed and observed[0][0]==3 and observed[0][1]==4; _=follower


def test_rejects_dev_test_sealed_other_source_and_invalid_values_and_no_overwrite(tmp_path: Path):
    for bad in ("dev","test","sealed_test","train_corpus_v1"):
        with pytest.raises(ValueError): collect_layer_curves(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:1.0,calibration_source=bad)
    with pytest.raises(ValueError): collect_layer_curves(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:1.0,calibration_source="train_corpus_v2",corpus_dir=tmp_path/"dev")
    with pytest.raises(ValueError): collect_layer_curves(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:float("nan"))
    with pytest.raises(ValueError): collect_layer_curves(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:1.0,aux_measures={"not_a_real_signal":lambda _l,_k,_c:1.0})
    out=tmp_path/"policy"; out.write_text("original"); 
    with pytest.raises(FileExistsError):
        collect_and_calibrate(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:1.0,total_token_budget=1,output_path=out)
    assert out.read_text()=="original"


def test_collector_output_can_roundtrip_through_existing_curves_json(tmp_path: Path):
    corpus=tmp_path/"train_corpus_v2"; corpus.mkdir(); curves=[]; 
    for lid,ks in ((47,(1,4,16)),(5,(1,4,16))): curves.append({"layer_idx":lid,"k_candidates":list(ks),"output_rel_l2":[1.0,.5,.4]})
    source=tmp_path/"curves.json"; source.write_text(json.dumps({"calibration_source":TRAIN_CORPUS_V2,"split":"train","curves":curves})); output=tmp_path/"out_policy.json"; policy=calibrate_from_curves_json(source,total_token_budget=8,corpus_dir=corpus,output_path=output); assert set(policy["k_per_layer"])=={"5","47"}  # type: ignore[arg-type]


def test_calibration_provenance_never_equates_synthetic_mock_unverified_or_corpus_dir_none_with_formal_train(tmp_path: Path):
    for kind in ("synthetic","mock","unverified"):
        policy=collect_and_calibrate(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:1.0,total_token_budget=1,measurement_kind=kind,measurement_verified=True,measurement_provenance={"sample_ids":["synthetic"]})
        assert policy["measurement_kind"]==kind; assert policy["measurement_verified"] is True; assert policy["formal_train_corpus_v2"] is False; assert policy["source_verified"] is False; assert policy["measurement_provenance"]=={"sample_ids":["synthetic"]}; assert policy["provenance_status"]!="formal_train_corpus_v2_verified"
    policy=collect_and_calibrate(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:1.0,total_token_budget=1,measurement_kind="measured",measurement_verified=False); assert policy["measurement_kind"]=="measured"; assert policy["measurement_verified"] is False; assert policy["formal_train_corpus_v2"] is False; assert policy["provenance_status"]=="measured"
    with pytest.raises(ValueError,match="canonical SHA verification"): collect_and_calibrate(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:1.0,total_token_budget=1,verify_corpus_sha256=True,corpus_dir=None)


def test_formal_train_corpus_v2_policy_requires_real_source_canonical_sha_measurement_kind_verified_and_data_linkage(tmp_path: Path,monkeypatch:pytest.MonkeyPatch):
    import hhsa.eval.p1_collect_train_corpus_v2_curves as module
    corpus=tmp_path/"train_corpus_v2"; corpus.mkdir(); checked=[]
    def fake_validate(path: Path|str,*,verify_sha256:bool=False): checked.append((str(path),verify_sha256)); return Path(path)
    monkeypatch.setattr(module,"validate_train_corpus_v2",fake_validate); linkage={"split":"train","source_corpus":"train_corpus_v2","source_sha256":"80af45e0eabe7fe23cd3fe0eea71de1a7d3fb642040bf2a13276a47bf86a9c73","train_jsonl_sha256":"de6f2103317619a4c34205d048f5932390cf5b24812bcfae67471d8d0d0baab4","sample_ids":["train_doc_001"],"conditions":{"k_candidates":"measured","c_candidates":"measured","checkpoint":"sha-pinned","output_rel_l2":"paired per-layer Dense vs HHSA"}}
    policy=collect_and_calibrate(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:1.0,total_token_budget=1,corpus_dir=corpus,verify_corpus_sha256=True,measurement_kind="measured",measurement_verified=True,measurement_provenance=linkage); assert policy["formal_train_corpus_v2"] is True; assert policy["source_verified"] is True; assert policy["measurement_verified"] is True; assert policy["measurement_kind"]=="measured"; assert policy["measurement_provenance"]==linkage; assert checked==[(str(corpus),True)]; assert policy["provenance_status"]=="formal_train_corpus_v2_verified"; assert policy["calibration_source"]=="train_corpus_v2"; assert policy["split"]=="train"; assert policy["source_corpus"]=="train_corpus_v2"
    unverified=collect_and_calibrate(layer_indices=[0],k_candidates=[1],measure_output_rel_l2=lambda _l,_k,_c:1.0,total_token_budget=1,corpus_dir=corpus,verify_corpus_sha256=True,measurement_kind="mock",measurement_verified=True,measurement_provenance=linkage); assert unverified["formal_train_corpus_v2"] is False; assert unverified["measurement_kind"]=="mock"
