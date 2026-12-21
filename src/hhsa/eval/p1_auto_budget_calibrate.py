"""P1 Auto Layer-Adaptive K/C calibration entry point (train_corpus_v2 only).

This runner accepts measured per-layer K/C curves (for example curves harvested from
``train_corpus_v2`` on GPU) or an already exported JSON curve bundle, solves the
model-agnostic discrete budget problem, and writes a policy JSON consumable by::

    p8b_formal_gate --budget-policy-json <output.json> ...

It refuses dev, eval, test, sealed-test, other-corpus, and other-source inputs.
No calibration path in this module reads sealed test or dev data.  Curve *collection*
is intentionally separate; this pure runner does not silently substitute synthetic
measurements or hardcoded per-model layer maps.

Curve bundle schema (single curves and C curves accept common aliases)::

  {
    "calibration_source": "train_corpus_v2",
    "split": "train",
    "curves": [
      {"layer_idx": 3, "k_candidates": [8192, 12288, 16384],
       "output_rel_l2": [0.8, 0.7, 0.65],
       "attention_mass_recall": [...], "attention_entropy": [...],
       "kl_divergence": [...], "value_aware_output_error": [...],
       "leader_follower_drop": [...], "cross_layer_output_rel_l2": [...],
       "latency_ms": [...]}
    ],
    "c_curves": [
      {"leader_idx": 3, "c_candidates": [...], "output_rel_l2": [...]}
    ]
  }
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence

from hhsa.core.auto_budget_calibrator import (
    CANDIDATE_SIGNALS,
    TRAIN_CORPUS_V2,
    CCurve,
    LayerCurve,
    calibrate_layerwise_budget,
    normalize_signal,
)

SPLIT_TRAIN = "train"
TRAIN_JSONL_SHA256 = "de6f2103317619a4c34205d048f5932390cf5b24812bcfae67471d8d0d0baab4"
# Canonical SHA recorded in data/train_corpus_v2/manifest.yaml for reconstruction.
TRAIN_CORPUS_SHA256 = "80af45e0eabe7fe23cd3fe0eea71de1a7d3fb642040bf2a13276a47bf86a9c73"

_FORBIDDEN_CORPUS_COMPONENTS = frozenset(
    {
        "dev",
        "test",
        "sealed_test",
        "eval",
        "evaluation",
        "eval_corpus_v1",
        "train_corpus_v1",
        "pg19_long_v1",
        "recall_grid",
        "recall_grid_v2",
        "recall_f1",
        "recall_f2",
    }
)
_PROVENANCE_SOURCE_KEYS = {
    "calibration_source",
    "corpus",
    "corpus_name",
    "corpus_path",
    "corpus_dir",
    "dataset",
    "dataset_name",
    "dataset_path",
    "source_corpus",
    "source_dataset",
}
_SOURCE_SPLIT_KEYS = {"split", "source_split", "corpus_split", "dataset_split"}


def _lower_components(path: Path) -> list[str]:
    return [p.strip().lower() for p in Path(path).parts]


def _reject_forbidden_source_references(obj: Any, *, where: str = "input") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            lkey = str(key).lower()
            if lkey in _PROVENANCE_SOURCE_KEYS:
                if lkey == "calibration_source":
                    if value != TRAIN_CORPUS_V2:
                        raise ValueError(f"{where}: calibration_source must be {TRAIN_CORPUS_V2!r}, got {value!r}")
                elif value is not None:
                    svalue = str(value); comps = _lower_components(Path(svalue))
                    if any(comp in _FORBIDDEN_CORPUS_COMPONENTS for comp in comps):
                        raise ValueError(f"{where}: forbidden source reference {svalue!r}")
                    source_components = comps[:-1] if comps and comps[-1] == "train.jsonl" else comps
                    if TRAIN_CORPUS_V2 not in source_components:
                        raise ValueError(f"{where}: source must be train_corpus_v2, got {svalue!r}")
                    if comps and comps[-1] == "train.jsonl" and (not source_components or source_components[-1] != TRAIN_CORPUS_V2):
                        raise ValueError(f"{where}: train.jsonl must be inside train_corpus_v2, got {svalue!r}")
                    if any(comp in {"dev", "test", "sealed_test"} for comp in comps):
                        raise ValueError(f"{where}: dev/test source references are forbidden: {svalue!r}")
            elif lkey in _SOURCE_SPLIT_KEYS and str(value).lower() != SPLIT_TRAIN:
                raise ValueError(f"{where}: only split='train' is allowed, got {value!r}")
            _reject_forbidden_source_references(value, where=where)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _reject_forbidden_source_references(value, where=where)


def validate_train_corpus_v2(
    corpus_dir: Path | str,
    *,
    verify_sha256: bool = False,
    verify_corpus_sha256: bool | None = None,
) -> Path:
    """Validate corpus identity/provenance and optionally verify exact SHA-256.

    Only the ``train_corpus_v2`` directory (or a parent containing it) and its
    ``train.jsonl`` file are accepted.  Any dev/test/sealed/eval source component,
    ``train_corpus_v1``, ``pg19_long_v1``, or recall corpus is rejected.
    """
    if verify_corpus_sha256 is not None:
        verify_sha256 = bool(verify_corpus_sha256)
    raw = Path(corpus_dir).expanduser()
    p = raw.resolve(strict=False)
    # Accept repo_root/data/train_corpus_v2 but never repo_root/data (which would
    # allow sibling dev/test corpora).  A user may point at train_corpus_v2 itself.
    if p.is_file():
        if p.name != "train.jsonl":
            raise ValueError(f"train corpus file must be train.jsonl inside train_corpus_v2, got {p}")
        p = p.parent
    if p.name.lower() != TRAIN_CORPUS_V2:
        raise ValueError(
            f"calibration corpus must be {TRAIN_CORPUS_V2!r}, got {str(corpus_dir)!r}; dev/test are forbidden"
        )
    if not p.is_dir():
        raise FileNotFoundError(f"train_corpus_v2 directory does not exist: {p}")
    lower_comps = _lower_components(p)
    for comp in lower_comps:
        if comp in _FORBIDDEN_CORPUS_COMPONENTS and comp != TRAIN_CORPUS_V2:
            raise ValueError(f"forbidden corpus source component {comp!r} in {p}")
    if any(comp in {"dev", "test", "sealed_test"} for comp in lower_comps):
        raise ValueError(f"dev/test corpus paths are forbidden: {p}")
    if verify_sha256:
        train_jsonl = p / "train.jsonl"
        if not train_jsonl.is_file():
            raise FileNotFoundError(f"missing {train_jsonl}")
        digest = sha256(train_jsonl.read_bytes()).hexdigest()
        if digest != TRAIN_JSONL_SHA256:
            raise ValueError(
                f"train_corpus_v2 SHA-256 mismatch: got {digest}, expected {TRAIN_JSONL_SHA256}"
            )
    return p


def _pick(d: Mapping[str, Any], *names: str, default: Any = None, required: bool = False) -> Any:
    for name in names:
        if name in d and d[name] is not None:
            return d[name]
    if required:
        raise ValueError(f"missing required field; tried {names}")
    return default


def _numbers(value: Any, name: str, *, required: bool = False) -> tuple[float, ...]:
    if value is None:
        if required:
            raise ValueError(f"missing required numeric series {name}")
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name}: expected list, got {type(value).__name__}")
    return tuple(float(x) for x in value)


def _ints(value: Any, name: str, *, required: bool = False) -> tuple[int, ...]:
    if value is None:
        if required:
            raise ValueError(f"missing required integer series {name}")
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name}: expected list")
    return tuple(int(x) for x in value)


def _curve_from_dict(d: Mapping[str, Any]) -> LayerCurve:
    _reject_forbidden_source_references(d, where="curve")
    layer_idx = int(_pick(d, "layer_idx", "layer", "layer_index", "layer_id", required=True))
    k_candidates = _ints(
        _pick(d, "k_candidates", "k_grid", "k_values", "k_tokens", "k", required=True),
        "k_candidates",
        required=True,
    )
    output = _numbers(
        _pick(
            d,
            "output_rel_l2",
            "attention_output_relative_l2",
            "attention_output_relative_l2_error",
            "rel_l2",
            "relative_l2",
            "errors",
            "error",
            required=True,
        ),
        "output_rel_l2",
        required=True,
    )
    return LayerCurve(
        layer_idx=layer_idx,
        k_candidates=k_candidates,
        output_rel_l2=output,
        attention_mass_recall=_numbers(_pick(d, "attention_mass_recall", "amr", "mass_recall"), "attention_mass_recall"),
        attention_entropy=_numbers(_pick(d, "attention_entropy", "entropy"), "attention_entropy"),
        kl_divergence=_numbers(_pick(d, "kl_divergence", "kl", "kl_div"), "kl_divergence"),
        value_aware_output_error=_numbers(
            _pick(d, "value_aware_output_error", "value_aware", "value_aware_output_distill"),
            "value_aware_output_error",
        ),
        leader_follower_drop=_numbers(
            _pick(d, "leader_follower_drop", "pool_drop", "leader_follower_sharing_candidate_drop", "candidate_drop"),
            "leader_follower_drop",
        ),
        cross_layer_output_rel_l2=_numbers(
            _pick(d, "cross_layer_output_rel_l2", "cross_layer_error_propagation", "coupled_output_rel_l2"),
            "cross_layer_output_rel_l2",
        ),
        latency_ms=_numbers(_pick(d, "latency_ms", "latency"), "latency_ms"),
    )


def _c_curve_from_dict(d: Mapping[str, Any]) -> CCurve:
    _reject_forbidden_source_references(d, where="c_curve")
    return CCurve(
        leader_idx=int(_pick(d, "leader_idx", "layer_idx", "layer", "layer_index", required=True)),
        c_candidates=_ints(
            _pick(d, "c_candidates", "c_grid", "c_values", "c_tokens", "c", required=True),
            "c_candidates",
            required=True,
        ),
        output_rel_l2=_numbers(
            _pick(d, "output_rel_l2", "rel_l2", "relative_l2", "errors", "error", required=True),
            "output_rel_l2",
            required=True,
        ),
        latency_ms=_numbers(_pick(d, "latency_ms", "latency"), "latency_ms"),
    )


def _unwrap_curves(raw: Any, key: str) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, Mapping):
        _reject_forbidden_source_references(raw, where="curve_bundle")
        if key in raw:
            vals = raw[key]
        elif key == "curves" and "layers" in raw:
            vals = raw["layers"]
        else:
            raise ValueError(f"curve JSON object must contain {key!r}")
        if not isinstance(vals, list):
            raise ValueError(f"{key}: expected list")
        return vals
    raise ValueError("curve JSON must be a list or object")


def load_curves_json(path: Path | str, key: str = "curves") -> list[Any]:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return _unwrap_curves(raw, key)


def load_layer_curves_json(path: Path | str) -> list[LayerCurve]:
    return [_curve_from_dict(dict(x)) for x in load_curves_json(path, "curves")]


def load_c_curves_json(path: Path | str) -> list[CCurve]:
    return [_c_curve_from_dict(dict(x)) for x in load_curves_json(path, "c_curves")]


def calibrate_from_curves_json(
    curves_json: Path | str,
    total_token_budget: int | None = None,
    *,
    corpus_dir: Path | str | None = None,
    verify_corpus_sha256: bool = False,
    signal: str = "output_rel_l2",
    total_k_budget: int | None = None,
    total_latency_budget: float | None = None,
    latency_budget_ms: float | None = None,
    total_c_budget: int | None = None,
    c_curves_json: Path | str | None = None,
    follower_to_leader: Mapping[int, int] | None = None,
    rerank_followers: Sequence[int] = (),
    calibration_source: str = TRAIN_CORPUS_V2,
    output_path: Path | str | None = None,
    formal: bool = False,
    measurement_kind: str | None = None,
    measurement_verified: bool | None = None,
    measurement_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load train-only measured curves, calibrate, optionally validate formal provenance & write policy JSON."""
    if calibration_source != TRAIN_CORPUS_V2:
        raise ValueError(f"calibration_source must be {TRAIN_CORPUS_V2!r}")
    sig = normalize_signal(signal)
    curves_path = Path(curves_json)
    raw = json.loads(curves_path.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping):
        _reject_forbidden_source_references(raw, where="curve_bundle")
    elif formal:
        raise ValueError("formal calibration requires a JSON object bundle with train_corpus_v2 provenance, not a bare list")
    if formal and not verify_corpus_sha256:
        raise ValueError("formal calibration requires verify_corpus_sha256=True on actual train_corpus_v2")
    corpus_root = (
        Path(corpus_dir)
        if corpus_dir is not None
        else Path(__file__).resolve().parents[3] / "data" / TRAIN_CORPUS_V2
    )
    validate_train_corpus_v2(corpus_root, verify_sha256=verify_corpus_sha256)
    layer_curves = [_curve_from_dict(dict(x)) for x in _unwrap_curves(raw, "curves")]
    c_curves: list[CCurve] = []
    if c_curves_json is not None:
        c_curves = load_c_curves_json(c_curves_json)
    elif isinstance(raw, Mapping) and raw.get("c_curves"):
        c_curves = [_c_curve_from_dict(dict(x)) for x in raw["c_curves"]]

    k_budget = total_k_budget if total_k_budget is not None else total_token_budget
    if k_budget is None and isinstance(raw, Mapping):
        k_budget = raw.get("total_k_budget", raw.get("total_token_budget", raw.get("total_budget")))
    if k_budget is None:
        raise ValueError("total_token_budget is required")
    latency_budget = total_latency_budget if total_latency_budget is not None else latency_budget_ms
    if latency_budget is None and isinstance(raw, Mapping):
        latency_budget = raw.get("total_latency_budget", raw.get("latency_budget_ms"))
    if total_c_budget is None and isinstance(raw, Mapping):
        total_c_budget = raw.get("total_c_budget")
    if follower_to_leader is None and isinstance(raw, Mapping):
        raw_f2l = raw.get("follower_to_leader") or {}
        follower_to_leader = {int(k): int(v) for k, v in raw_f2l.items()}
    if not rerank_followers and isinstance(raw, Mapping):
        rerank_followers = [int(x) for x in raw.get("rerank_followers") or []]

    result = calibrate_layerwise_budget(
        layer_curves,
        int(k_budget),
        total_k_budget=None,
        signal=sig,
        total_latency_budget=latency_budget,
        total_c_budget=total_c_budget,
        c_curves=c_curves,
        follower_to_leader=follower_to_leader,
        rerank_followers=rerank_followers,
        calibration_source=TRAIN_CORPUS_V2,
        method="attention_output_relative_l2_discrete_marginal_greedy",
    )
    raw_map = raw if isinstance(raw, Mapping) else {}
    eff_kind = str(
        measurement_kind
        if measurement_kind is not None
        else raw_map.get("measurement_kind", "unverified")
    ).strip()
    eff_verified = (
        measurement_verified is True
        if measurement_verified is not None
        else (raw_map.get("measurement_verified") is True)
    )
    eff_provenance = (
        dict(measurement_provenance)
        if measurement_provenance is not None
        else (dict(raw_map["measurement_provenance"]) if isinstance(raw_map.get("measurement_provenance"), Mapping) else {})
    )
    source_verified = bool(verify_corpus_sha256)
    is_formal = bool(
        source_verified
        and eff_kind in {"measured", "verified"}
        and eff_verified is True
        and bool(eff_provenance)
    )
    policy = result.to_policy()
    if follower_to_leader:
        policy["follower_to_leader"] = {str(int(k)): int(v) for k, v in sorted(follower_to_leader.items())}
    policy["calibration_source"] = TRAIN_CORPUS_V2
    policy["split"] = SPLIT_TRAIN
    policy["source_corpus"] = TRAIN_CORPUS_V2
    policy["measurement_kind"] = eff_kind
    policy["measurement_verified"] = bool(eff_verified)
    policy["source_verified"] = bool(source_verified)
    policy["formal_train_corpus_v2"] = bool(is_formal)
    policy["measurement_provenance"] = eff_provenance
    policy["provenance_status"] = (
        "formal_train_corpus_v2_verified"
        if is_formal
        else (eff_kind if eff_kind in {"synthetic", "mock", "measured", "verified"} else "unverified")
    )
    policy["corpus_hash_verification"] = "sha256_verified" if verify_corpus_sha256 else "source_name_checked_not_sha256"
    if verify_corpus_sha256:
        policy["corpus_train_jsonl_sha256"] = TRAIN_JSONL_SHA256
        policy["corpus_train_sha256"] = TRAIN_CORPUS_SHA256
    if formal:
        from hhsa.core.calibration_provenance import validate_formal_train_calibration_policy

        validate_formal_train_calibration_policy(policy)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as f:  # never overwrite prior policy/artifact
            f.write(json.dumps(policy, indent=2, sort_keys=True) + "\n")
    return policy


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description="P1 model-agnostic Auto Layer-Adaptive K/C calibration on train_corpus_v2")
    p.add_argument("--corpus-dir", type=Path, default=repo_root / "data" / TRAIN_CORPUS_V2)
    p.add_argument("--curves-json", type=Path, required=True, help="Measured train_corpus_v2 K/C curve bundle")
    p.add_argument("--c-curves-json", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--total-token-budget", type=int, default=None, help="Total sum(K_l) budget; required unless in JSON")
    p.add_argument("--total-k-budget", type=int, default=None)
    p.add_argument("--total-latency-budget", type=float, default=None)
    p.add_argument("--latency-budget-ms", type=float, default=None)
    p.add_argument("--total-c-budget", type=int, default=None)
    p.add_argument("--signal", choices=list(CANDIDATE_SIGNALS), default="output_rel_l2")
    p.add_argument("--follower-to-leader-json", type=Path, default=None)
    p.add_argument("--rerank-followers", type=int, nargs="*", default=[])
    p.add_argument("--verify-corpus-sha256", action="store_true", default=False)
    p.add_argument("--formal", action="store_true", default=False, help="Require full fail-closed formal provenance validation via calibration_provenance")
    p.add_argument("--measurement-kind", default=None, help="Optional override for measurement_kind (measured|verified|synthetic|mock|unverified)")
    p.add_argument("--measurement-verified", action="store_true", default=None)
    p.add_argument("--measurement-provenance-json", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    raw_mapping: Mapping[str, Any] = {}
    raw_path = Path(args.curves_json)
    raw_loaded = json.loads(raw_path.read_text(encoding="utf-8"))
    if isinstance(raw_loaded, Mapping):
        raw_mapping = raw_loaded
    f2l: dict[int, int] = {}
    if args.follower_to_leader_json is not None:
        loaded = json.loads(Path(args.follower_to_leader_json).read_text(encoding="utf-8"))
        f2l = {int(k): int(v) for k, v in loaded.items()}
    elif raw_mapping.get("follower_to_leader"):
        f2l = {int(k): int(v) for k, v in raw_mapping["follower_to_leader"].items()}
    prov_override: Mapping[str, Any] | None = None
    if args.measurement_provenance_json is not None:
        prov_override = json.loads(Path(args.measurement_provenance_json).read_text(encoding="utf-8"))

    policy = calibrate_from_curves_json(
        raw_path,
        total_token_budget=args.total_token_budget,
        total_k_budget=args.total_k_budget,
        corpus_dir=args.corpus_dir,
        verify_corpus_sha256=bool(args.verify_corpus_sha256),
        signal=args.signal,
        total_latency_budget=args.total_latency_budget,
        latency_budget_ms=args.latency_budget_ms,
        total_c_budget=args.total_c_budget,
        c_curves_json=args.c_curves_json,
        follower_to_leader=f2l,
        rerank_followers=args.rerank_followers,
        output_path=args.output,
        formal=bool(args.formal),
        measurement_kind=args.measurement_kind,
        measurement_verified=args.measurement_verified,
        measurement_provenance=prov_override,
    )
    print(json.dumps({"output": str(args.output), "k_per_layer": policy["k_per_layer"], "formal_train_corpus_v2": policy["formal_train_corpus_v2"]}, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
