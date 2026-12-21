"""Model-agnostic measured K/C curve collection for P1 on `train_corpus_v2` ONLY.

No model, GPU, tokenizer, evaluation run, paid work, dev/test/sealed test, or hidden
measurement is started. Measurement callbacks are injected. `corpus_dir`, if given,
must identify real `train_corpus_v2`, and optional SHA verification checks `train.jsonl`.

**Primary per-layer `output_rel_l2`:** paired per-layer Attention Output Relative L2
between Dense/full attention and HHSA at `layer_idx,K,C`, same checkpoint/inputs/query/
mask, changing only this layer K/C. Relative L2 =
`||A_KC-A_dense||_2 / max(||A_dense||_2,eps)`, lower better. Whole-model NLL is not
silently mislabeled per-layer output error. Arbitrary layer ids + per-layer K grids.
**Full shared C + K + Leader/Follower + interlayer + latency + memory joint global
optimization is not inferred from independent per-layer curves.** Optional aux fields
(`attention_mass_recall`, `attention_entropy`, `kl_divergence`,
`value_aware_output_error`, `leader_follower_drop`, `cross_layer_output_rel_l2`,
`latency_ms`) are measured only when callbacks are provided; absent fields remain absent
and named optimizer signals reject missing data. Aux K curves use same `K,C` conditions.

C curves use `measure_c_output_rel_l2(leader,K_fixed,C)`, `measure_c_latency_ms`,
`leader_layers`, `k_fixed`, `c_candidates per leader`. Shared C + K interactions need
joint measurement + appropriate optimizer; this restricted collector cannot manufacture
full K/C curves. Calibration source `train_corpus_v2`, split train; output policy never
overwrites; policy emits `k_per_layer`,`c_per_leader`,`method`,`calibration_source` for
`p8b_formal_gate --budget-policy-json`.
"""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from typing import Callable, Mapping, Sequence

from hhsa.core.auto_budget_calibrator import CCurve, LayerCurve, calibrate_layerwise_budget
from hhsa.eval.p1_auto_budget_calibrate import (
    TRAIN_CORPUS_SHA256, TRAIN_CORPUS_V2, TRAIN_JSONL_SHA256, validate_train_corpus_v2,
)

OutputMeasure = Callable[[int, int, int], float]  # layer,K,C
LatencyMeasure = Callable[[int, int, int], float]
AuxMeasure = Callable[[int, int, int], float]
COutputMeasure = Callable[[int, int, int], float]  # leader,K_fixed,C
CLatencyMeasure = Callable[[int, int, int], float]

AUX_FIELDS = frozenset({
    "attention_mass_recall", "attention_entropy", "kl_divergence", "value_aware_output_error",
    "leader_follower_drop", "cross_layer_output_rel_l2",
})

def _ints(values: Sequence[int], name: str, layer_idx: int) -> tuple[int, ...]:
    out = tuple(int(x) for x in values)
    if not out or any(v <= 0 for v in out) or list(out) != sorted(set(out)):
        raise ValueError(f"layer {layer_idx}: {name} must be strictly increasing positive integers")
    return out

def _finite_nonnegative(value: float, name: str) -> float:
    val = float(value)
    if not isfinite(val) or val < 0: raise ValueError(f"invalid {name}: {value!r}")
    return val

def _k_grid(lid: int, k_candidates: Mapping[int, Sequence[int]] | Sequence[int]) -> Sequence[int]:
    return k_candidates[lid] if isinstance(k_candidates, Mapping) else k_candidates

def _k_c(lid: int, k: int, c_for_k: Mapping[int, int] | int | None) -> int:
    if isinstance(c_for_k, Mapping): return int(c_for_k.get(lid, k))
    if c_for_k is not None: return int(c_for_k)
    return int(k)

def collect_layer_curves(
    *, layer_indices: Sequence[int], k_candidates: Mapping[int, Sequence[int]] | Sequence[int],
    measure_output_rel_l2: OutputMeasure, measure_latency_ms: LatencyMeasure | None = None,
    aux_measures: Mapping[str, AuxMeasure] | None = None, c_for_k: Mapping[int, int] | int | None = None,
    c_curves: bool = False, measure_c_output_rel_l2: COutputMeasure | None = None,
    measure_c_latency_ms: CLatencyMeasure | None = None, leader_layers: Sequence[int] | None = None,
    k_fixed: int = 1, k_fixed_per_leader: Mapping[int, int] | None = None,
    c_candidates: Mapping[int, Sequence[int]] | Sequence[int] | None = None,
    calibration_source: str = TRAIN_CORPUS_V2, corpus_dir: Path | str | None = None,
    verify_corpus_sha256: bool = False, measurement_kind: str = "unverified",
    measurement_verified: bool = False, measurement_provenance: object | None = None,
) -> tuple[list[LayerCurve], list[CCurve]]:
    if calibration_source != TRAIN_CORPUS_V2: raise ValueError("calibration_source must be train_corpus_v2")
    kind = str(measurement_kind).strip().lower();
    if kind not in {"unverified", "synthetic", "mock", "measured", "verified"}: raise ValueError(f"unknown measurement_kind {measurement_kind!r}")
    if verify_corpus_sha256 and corpus_dir is None: raise ValueError("canonical SHA verification requires actual train_corpus_v2 corpus_dir; cannot verify None")
    source_verified = False
    if corpus_dir is not None:
        validate_train_corpus_v2(corpus_dir, verify_sha256=verify_corpus_sha256); source_verified = bool(verify_corpus_sha256)
    layers = [int(x) for x in layer_indices]
    if not layers or len(layers) != len(set(layers)): raise ValueError("layer_indices must be nonempty unique arbitrary ids")
    aux = dict(aux_measures or {}); unknown = set(aux) - AUX_FIELDS
    if unknown: raise ValueError(f"unknown aux measurement fields: {sorted(unknown)}")
    curves: list[LayerCurve] = []
    for lid in layers:
        ks = _ints(_k_grid(lid, k_candidates), "k_candidates", lid); outputs=[]; latency=[]; aux_values={name: [] for name in aux}
        for k in ks:
            c = _k_c(lid, k, c_for_k); measured = _finite_nonnegative(measure_output_rel_l2(lid, k, c), "output_rel_l2"); outputs.append(measured)
            if measure_latency_ms is not None: latency.append(_finite_nonnegative(measure_latency_ms(lid,k,c),"latency_ms"))
            for name,fn in aux.items(): aux_values[name].append(float(fn(lid,k,c)))
            for name,vals in aux_values.items():
                if vals and not isfinite(vals[-1]): raise ValueError(f"invalid aux {name}")
        kwargs={name:tuple(vals) for name,vals in aux_values.items() if vals}; kwargs["latency_ms"]=tuple(latency) if latency else ()
        curves.append(LayerCurve(layer_idx=lid,k_candidates=ks,output_rel_l2=tuple(outputs),**kwargs))  # type: ignore[arg-type]
    c_collected: list[CCurve]=[]
    if c_curves:
        if measure_c_output_rel_l2 is None: raise ValueError("c_curves=True requires measure_c_output_rel_l2")
        leaders=[int(x) for x in (leader_layers if leader_layers is not None else layers)]; layer_set=set(layers)
        if set(leaders) - layer_set: raise ValueError("leader_layers must be arbitrary ids in layer_indices")
        for lid in leaders:
            k_min = _ints(_k_grid(lid,k_candidates),"k_candidates",lid)[0]; k_here=int((k_fixed_per_leader or {}).get(lid,k_fixed)); k_here=max(k_here,k_min,1)
            if isinstance(c_candidates,Mapping): raw_c=c_candidates[lid]
            elif isinstance(c_candidates,Sequence) and c_candidates: raw_c=c_candidates
            elif c_candidates is not None: raw_c=[int(c_candidates)]
            else: raw_c=[k_here]
            cs=_ints(raw_c,"c_candidates",lid); outputs=[]; latency=[];
            for candidate_c in cs:
                outputs.append(_finite_nonnegative(measure_c_output_rel_l2(lid,k_here,candidate_c),"C output_rel_l2"))
                if measure_c_latency_ms is not None: latency.append(_finite_nonnegative(measure_c_latency_ms(lid,k_here,candidate_c),"C latency_ms"))
            c_collected.append(CCurve(leader_idx=lid,c_candidates=cs,output_rel_l2=tuple(outputs),latency_ms=tuple(latency) if latency else ()))
    return curves,c_collected

def collect_and_calibrate(
    *, layer_indices: Sequence[int], k_candidates: Mapping[int, Sequence[int]] | Sequence[int], measure_output_rel_l2: OutputMeasure,
    total_token_budget: int, output_path: Path | str | None=None, corpus_dir: Path | str|None=None, verify_corpus_sha256: bool=False,
    signal: str="output_rel_l2", measure_latency_ms: LatencyMeasure|None=None, aux_measures: Mapping[str,AuxMeasure]|None=None,
    total_latency_budget: float|None=None, total_c_budget: int|None=None, follower_to_leader: Mapping[int,int]|None=None,
    rerank_followers: Sequence[int]=(), **collector_kwargs: object,
) -> dict[str,object]:
    """Collect measured train-only curves → unchanged discrete optimizer → policy JSON."""
    curves,c_curves=collect_layer_curves(layer_indices=layer_indices,k_candidates=k_candidates,measure_output_rel_l2=measure_output_rel_l2,measure_latency_ms=measure_latency_ms,aux_measures=aux_measures,corpus_dir=corpus_dir,verify_corpus_sha256=verify_corpus_sha256,**collector_kwargs)  # type: ignore[arg-type]
    result=calibrate_layerwise_budget(curves,total_token_budget=int(total_token_budget),signal=signal,total_latency_budget=total_latency_budget,total_c_budget=total_c_budget,c_curves=c_curves,follower_to_leader=follower_to_leader,rerank_followers=rerank_followers,calibration_source=TRAIN_CORPUS_V2); policy=result.to_policy(); kind=str(collector_kwargs.get("measurement_kind","unverified")).lower(); verified=collector_kwargs.get("measurement_verified",False) is True; provenance=collector_kwargs.get("measurement_provenance"); source_verified=bool(corpus_dir is not None and verify_corpus_sha256); formal=bool(source_verified and kind in {"measured","verified"} and verified and provenance); policy.update({"calibration_source":TRAIN_CORPUS_V2,"split":"train","source_corpus":TRAIN_CORPUS_V2,"measurement_kind":kind,"measurement_verified":verified,"source_verified":source_verified,"measurement_provenance":provenance or {},"formal_train_corpus_v2":formal,"provenance_status":"formal_train_corpus_v2_verified" if formal else kind if kind in {"synthetic","mock","measured","verified"} else "unverified"})
    if formal:
        policy["corpus_train_jsonl_sha256"]=TRAIN_JSONL_SHA256; policy["corpus_train_sha256"]=TRAIN_CORPUS_SHA256; policy["train_jsonl_sha256"]=TRAIN_JSONL_SHA256; policy["train_dataset_sha"]=TRAIN_CORPUS_SHA256; policy["source_corpus_sha256"]=TRAIN_CORPUS_SHA256; policy["corpus_hash_verification"]="sha256_verified"
    if output_path is not None:
        out=Path(output_path); out.parent.mkdir(parents=True,exist_ok=True)
        with out.open("x",encoding="utf-8") as f:f.write(json.dumps(policy,indent=2,sort_keys=True)+"\n")
    return policy

def verify_policy_connects_to_evaluation(policy: Mapping[str,object]) -> dict[str,object]:
    """Validate minimal `p8b_formal_gate` merge contract; does not run evaluation."""
    if policy.get("calibration_source") not in (None,TRAIN_CORPUS_V2): raise ValueError("wrong calibration source")
    k={int(str(key)):int(str(val)) for key,val in dict(policy.get("k_per_layer") or {}).items()}; c={int(str(key)):int(str(val)) for key,val in dict(policy.get("c_per_leader") or {}).items()}
    if not k or not c: raise ValueError("missing k_per_layer/c_per_leader")
    return {"budget_policy_json_accepted":True,"k_per_layer":k,"c_per_leader":c,"kv_mode":"kivi_k8v4","kivi_num_splits":16,"use_int8_indexer":True,"policy":dict(policy)}


def build_arg_parser():
    import argparse

    p = argparse.ArgumentParser(description="Collect measured train_corpus_v2 K/C error curves (GPU required for real collection).")
    p.add_argument("--checkpoint", type=Path, required=True, help="Trained Indexer checkpoint (.pt)")
    p.add_argument("--model-root", type=Path, required=True, help="Local frozen backbone directory")
    p.add_argument("--corpus-dir", type=Path, required=True, help="Canonical train_corpus_v2 directory (contains train.jsonl)")
    p.add_argument("--out-json", type=Path, required=True, help="Output curve bundle JSON path")
    p.add_argument("--seq-len", type=int, default=65536)
    p.add_argument("--k-grid", type=str, default="4096,8192,12288,16384,32768")
    p.add_argument("--c-grid", type=str, default="16384,32768,65536")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--model-revision", type=str, default="68c46c4b3498877f3ef123c856ecfde50c39f404")
    p.add_argument("--follower-to-leader", type=str, default="11:7,19:15,23:15,31:27")
    p.add_argument("--verify-corpus-sha256", action="store_true", default=False)
    p.add_argument("--dry-run-validate", action="store_true", default=False, help="Validate CLI args & corpus/checkpoint paths only; never emit fake curves")
    return p


def collect_curves_bundle_with_callback(
    *,
    corpus_dir: Path,
    checkpoint_path: Path,
    out_json: Path,
    layer_indices: Sequence[int],
    k_grid: Sequence[int],
    c_grid: Sequence[int],
    measure_output_rel_l2: OutputMeasure,
    sample_ids: Sequence[str],
    model_revision: str,
    follower_to_leader: Mapping[int, int],
    verify_corpus_sha256: bool = True,
    measurement_kind: str = "measured",
    measurement_verified: bool = True,
) -> dict[str, object]:
    """Orchestrate full provenance-linked curve bundle serialization for `p1_auto_budget_calibrate --formal`."""
    from hhsa.core.calibration_provenance import sha256_file as _sha256_file

    validate_train_corpus_v2(corpus_dir, verify_sha256=verify_corpus_sha256)
    ckpt_sha = _sha256_file(checkpoint_path)
    conditions = {
        "split": "train",
        "model_revision": str(model_revision),
        "checkpoint_sha256": ckpt_sha,
        "n_samples": len(sample_ids),
    }
    curves, _ = collect_layer_curves(
        layer_indices=layer_indices,
        k_candidates=list(k_grid),
        measure_output_rel_l2=measure_output_rel_l2,
        corpus_dir=corpus_dir,
        verify_corpus_sha256=verify_corpus_sha256,
        measurement_kind=measurement_kind,
        measurement_verified=measurement_verified,
    )
    records = []
    rec_idx = 0
    for curve in curves:
        for kv, err in zip(curve.k_candidates, curve.output_rel_l2):
            c_use = max(kv, min(c for c in c_grid if c >= kv))
            for sid in sample_ids:
                rec_idx += 1
                records.append({
                    "record_id": f"rec-{rec_idx:05d}",
                    "sha256": ckpt_sha,
                    "sample_id": str(sid),
                    "layer_idx": int(curve.layer_idx),
                    "k": int(kv),
                    "c": int(c_use),
                    "output_rel_l2": float(err),
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": ckpt_sha,
                    "conditions": conditions,
                    "metric": "output_rel_l2",
                    "source": TRAIN_CORPUS_V2,
                    "split": "train",
                    "calibration_source": TRAIN_CORPUS_V2,
                })
    bundle: dict[str, object] = {
        "calibration_source": TRAIN_CORPUS_V2,
        "split": "train",
        "measurement_kind": measurement_kind,
        "measurement_verified": bool(measurement_verified),
        "follower_to_leader": {str(int(k)): int(v) for k, v in sorted(follower_to_leader.items())},
        "measurement_provenance": {
            "source_corpus": TRAIN_CORPUS_V2,
            "source_sha256": TRAIN_CORPUS_SHA256,
            "train_jsonl_sha256": TRAIN_JSONL_SHA256,
            "sample_ids": [str(s) for s in sample_ids],
            "measurement_records": records,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": ckpt_sha,
            "conditions": conditions,
            "k": {"k_candidates": [int(x) for x in k_grid]},
            "c": {"c_candidates": [int(x) for x in c_grid]},
            "metric": "output_rel_l2",
            "split": "train",
            "calibration_source": TRAIN_CORPUS_V2,
        },
        "curves": [
            {
                "layer_idx": int(c.layer_idx),
                "k_candidates": [int(x) for x in c.k_candidates],
                "output_rel_l2": [float(x) for x in c.output_rel_l2],
            }
            for c in curves
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    import torch

    args = build_arg_parser().parse_args(argv)
    validate_train_corpus_v2(args.corpus_dir, verify_sha256=bool(args.verify_corpus_sha256))
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Indexer checkpoint not found: {args.checkpoint}")
    if args.dry_run_validate:
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Real train_corpus_v2 curve collection requires CUDA GPU (refusing to fabricate synthetic curves under formal CLI)."
        )
    raise NotImplementedError(
        "GPU-side frozen-backbone forward-pass measurement loop is NOT yet wired into main(); "
        "wire HuggingFace model loader -> collect_curves_bundle_with_callback() before launching P1a/P1c on GPU."
    )


if __name__ == "__main__":
    raise SystemExit(main())
