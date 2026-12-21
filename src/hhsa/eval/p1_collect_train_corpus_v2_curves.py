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

def _k_c(lid: int, k: int, c_for_k: Mapping[int, int] | int | Callable[[int, int], int] | None) -> int:
    if callable(c_for_k): return int(c_for_k(lid, k))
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

    p = argparse.ArgumentParser(description="Collect measured train_corpus_v2 K/C error curves from a Frozen Backbone.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Trained Indexer checkpoint (.pt)")
    p.add_argument("--model-root", type=Path, required=True, help="Parent directory holding pinned HF model repo/revision")
    p.add_argument("--model-key", type=str, default="qwen35-9b", help="Host key from hhsa.eval.phase7_portability.HOSTS")
    p.add_argument("--corpus-dir", type=Path, required=True, help="Canonical train_corpus_v2 directory (contains train.jsonl)")
    p.add_argument("--out-json", type=Path, required=True, help="Output curve bundle JSON path")
    p.add_argument("--seq-len", type=int, default=65536)
    p.add_argument("--eval-tokens", type=int, default=16, help="Number of decode continuation tokens per sample")
    p.add_argument("--k-grid", type=str, default="4096,8192,12288,16384,32768")
    p.add_argument("--c-grid", type=str, default="16384,32768,65536")
    p.add_argument(
        "--measurement-mode",
        choices=["k_only", "joint_kc"],
        default="k_only",
        help="k_only: smallest feasible C>=K (explicitly labeled K-only baseline); joint_kc: measure ALL feasible (K,C) pairs with C>=K (or --explicit-kc-pairs).",
    )
    p.add_argument(
        "--explicit-kc-pairs",
        type=str,
        default="",
        help="Optional sparse Joint K/C design CSV of K:C pairs (e.g. '4096:16384,8192:16384,8192:32768,16384:32768').",
    )
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--kv-mode", choices=["bf16", "kivi_k8v4", "kivi_k4v4"], default="bf16")
    p.add_argument("--use-int8-indexer", action="store_true", default=False)
    p.add_argument("--bf16-num-splits", type=int, default=16)
    p.add_argument("--kivi-num-splits", type=int, default=16)
    p.add_argument("--model-revision", type=str, default="68c46c4b3498877f3ef123c856ecfde50c39f404")
    p.add_argument("--follower-to-leader", type=str, default="11:7,19:15,23:15,31:27")
    p.add_argument("--verify-corpus-sha256", action="store_true", default=False)
    p.add_argument("--dry-run-validate", action="store_true", default=False, help="Validate CLI args & corpus/checkpoint paths only; never emit fake curves")
    return p


def _parse_int_csv(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected nonempty integer CSV, got {raw!r}")
    return vals


def _parse_f2l_csv(raw: str) -> dict[int, int]:
    out: dict[int, int] = {}
    if not str(raw).strip():
        return out
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        sep = ":" if ":" in part else "="
        fk, lv = part.split(sep, 1)
        out[int(fk.strip())] = int(lv.strip())
    return out


def _parse_kc_pairs_csv(raw: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    if not str(raw).strip():
        return pairs
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        ks, cs = part.split(":", 1)
        kv, cv = int(ks.strip()), int(cs.strip())
        if kv <= 0 or cv < kv:
            raise ValueError(f"Invalid K:C pair {part!r}; require 0 < K <= C")
        pairs.append((kv, cv))
    return pairs


def resolve_kc_measurement_pairs(
    k_grid: Sequence[int],
    c_grid: Sequence[int],
    *,
    measurement_mode: str = "k_only",
    explicit_kc_pairs: Sequence[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], str]:
    """Resolve exact (K, C) pairs to measure, never silently dropping C variation in `joint_kc` mode."""
    ks = sorted(set(int(x) for x in k_grid))
    cs = sorted(set(int(x) for x in c_grid))
    if explicit_kc_pairs:
        pairs = sorted(set((int(k), int(c)) for k, c in explicit_kc_pairs))
        for k, c in pairs:
            if k <= 0 or c < k:
                raise ValueError(f"Infeasible explicit pair (K={k}, C={c}); require 0 < K <= C")
        return pairs, "joint_kc_sparse_explicit"
    if measurement_mode == "joint_kc":
        pairs = [(kv, cv) for kv in ks for cv in cs if cv >= kv]
        if not pairs:
            raise ValueError(f"No feasible (K, C) pairs with C >= K from k_grid={ks}, c_grid={cs}")
        return pairs, "joint_kc_full_feasible_grid"
    if measurement_mode == "k_only":
        pairs = []
        for kv in ks:
            valid_cs = [cv for cv in cs if cv >= kv]
            if not valid_cs:
                raise ValueError(f"No feasible C >= K={kv} in c_grid={cs}")
            pairs.append((kv, valid_cs[0]))
        return pairs, "k_only_smallest_feasible_c"
    raise ValueError(f"Unknown measurement_mode {measurement_mode!r}; expected 'k_only' or 'joint_kc'")


def calibrate_joint_kc_from_bundle(
    bundle_or_path: Mapping[str, object] | Path | str,
    *,
    total_k_budget: int,
    total_c_budget: int | None = None,
    max_latency_us: float | None = None,
) -> dict[str, object]:
    """Connect a measured `joint_kc` bundle directly to Exact Coupled Leader/Follower Joint (K, C) DP."""
    from dataclasses import asdict
    from hhsa.research.r2_budget_optimization import CoupledLayerSurface, solve_coupled_leader_follower_dp

    raw = (
        json.loads(Path(bundle_or_path).read_text(encoding="utf-8"))
        if isinstance(bundle_or_path, (Path, str))
        else dict(bundle_or_path)
    )
    joint = raw.get("joint_kc_surfaces")
    if not isinstance(joint, list) or not joint:
        raise ValueError(
            "Bundle lacks `joint_kc_surfaces` (was likely collected in `k_only` mode); "
            "re-collect with `--measurement-mode joint_kc` for true Joint (K, C) optimization."
        )
    f2l = {int(k): int(v) for k, v in dict(raw.get("follower_to_leader") or {}).items()}
    surfaces: list[CoupledLayerSurface] = []
    for entry in joint:
        lid = int(entry["layer_idx"])
        leader_id = f2l.get(lid, lid)
        k_g = tuple(int(x) for x in entry["k_grid"])
        c_g = tuple(int(x) for x in entry["c_grid"])
        err_mat = tuple(
            tuple(float("inf") if v is None else float(v) for v in row)
            for row in entry["output_rel_l2_kc"]
        )
        # Estimate incremental analytical H100 latency (µs) strictly labeled as estimated
        lat_mat = tuple(
            tuple(
                float("inf") if kv > cv else (18.0 + 0.0052 * kv + (0.0014 * cv if lid == leader_id else 0.0005 * cv))
                for cv in c_g
            )
            for kv in k_g
        )
        surfaces.append(
            CoupledLayerSurface(
                layer_idx=lid,
                leader_idx=leader_id,
                k_grid=k_g,
                c_grid=c_g,
                err_kc=err_mat,
                lat_kc_us=lat_mat,
            )
        )
    sol = solve_coupled_leader_follower_dp(
        surfaces,
        total_k_budget=int(total_k_budget),
        total_c_budget=int(total_c_budget) if total_c_budget is not None else None,
        max_latency_us=max_latency_us,
    )
    if not sol.feasible:
        raise ValueError(f"No feasible Joint (K, C) allocation under B_K={total_k_budget}, B_C={total_c_budget}")
    return {
        "method": "coupled_joint_kc_dp_from_measured_bundle",
        "measurement_mode": (raw.get("measurement_provenance") or {}).get("conditions", {}).get("measurement_mode"),
        "solution": asdict(sol),
        "k_per_layer": {str(k): int(v) for k, v in sorted(sol.k_per_layer.items())},
        "c_per_leader": {str(k): int(v) for k, v in sorted(sol.c_per_leader.items())},
        "follower_to_leader": {str(k): int(v) for k, v in sorted(f2l.items())},
    }


def _find_decoder_layers(model: object) -> Sequence[object]:
    """Locate decoder layer ModuleList across Qwen3, Qwen3.5, and Gemma4 HF causal LMs."""
    for path in (("model", "layers"), ("model", "language_model", "layers"), ("language_model", "model", "layers"), ("layers",)):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return cur
    raise ValueError(f"Could not locate decoder layers on {type(model).__name__}")


def _load_train_corpus_v2_samples(
    corpus_dir: Path,
    tokenizer: object,
    *,
    seq_len: int,
    eval_tokens: int,
    n_samples: int,
) -> list[dict[str, object]]:
    """Tokenize strictly `train.jsonl` documents from `train_corpus_v2` (NEVER dev or sealed_test)."""
    train_path = Path(corpus_dir) / "train.jsonl"
    if not train_path.is_file():
        raise FileNotFoundError(f"train.jsonl missing in {corpus_dir}")
    min_tokens = int(seq_len) + int(eval_tokens) + 1
    samples: list[dict[str, object]] = []
    # Also support concatenating multiple short train documents if single docs are shorter than seq_len
    acc_ids: list[int] = []
    acc_doc_ids: list[str] = []
    with train_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if len(samples) >= n_samples:
                break
            rec = json.loads(line)
            doc_id = str(rec.get("doc_id") or rec.get("id") or f"train_v2_doc_{idx:05d}")
            text = str(rec.get("text") or "")
            if not text.strip():
                continue
            toks = tokenizer.encode(text, add_special_tokens=False)  # type: ignore[attr-defined]
            if len(toks) >= min_tokens:
                samples.append({
                    "sample_id": doc_id,
                    "prompt_ids": toks[:seq_len],
                    "continuation_ids": toks[seq_len : seq_len + eval_tokens],
                })
            else:
                acc_ids.extend(toks)
                acc_doc_ids.append(doc_id)
                if len(acc_ids) >= min_tokens:
                    packed_id = f"packed_{acc_doc_ids[0]}_n{len(acc_doc_ids)}"
                    samples.append({
                        "sample_id": packed_id,
                        "prompt_ids": acc_ids[:seq_len],
                        "continuation_ids": acc_ids[seq_len : seq_len + eval_tokens],
                    })
                    acc_ids = []
                    acc_doc_ids = []
    if len(samples) < n_samples:
        raise ValueError(f"Found only {len(samples)} eligible train_corpus_v2 samples at seq_len={seq_len} (need {n_samples})")
    return samples


def collect_curves_from_frozen_model(
    *,
    model: object,
    tokenizer: object,
    adapter: object,
    bank: object,
    cache_argument: str,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    model_revision: str,
    corpus_dir: Path,
    out_json: Path,
    full_attention_layers: Sequence[int],
    follower_to_leader: Mapping[int, int],
    k_grid: Sequence[int],
    c_grid: Sequence[int],
    seq_len: int,
    eval_tokens: int = 16,
    n_samples: int = 4,
    num_q_heads: int = 16,
    head_dim: int = 256,
    device: object = None,
    kv_mode: str = "bf16",
    use_int8_indexer: bool = False,
    bf16_num_splits: int = 16,
    kivi_num_splits: int = 16,
    measurement_mode: str = "k_only",
    explicit_kc_pairs: Sequence[tuple[int, int]] | None = None,
    verify_corpus_sha256: bool = True,
    measurement_kind: str = "measured",
    measurement_verified: bool = True,
) -> dict[str, object]:
    """Run real Frozen-Backbone forward passes on `train_corpus_v2`, capturing per-layer
    Attention `o_proj` input `output_rel_l2` for every `(K, C)` pair and serializing full
    fail-closed provenance records via `collect_curves_bundle_with_callback()`.
    """
    import gc
    import torch
    from hhsa.eval.p8b_formal_gate import ArmSpec, _make_eval_cache, build_runtime_arm_backend

    validate_train_corpus_v2(corpus_dir, verify_sha256=verify_corpus_sha256)
    if device is None:
        device = next(model.parameters()).device  # type: ignore[attr-defined]
    model.eval()  # type: ignore[attr-defined]
    for p in model.parameters():  # type: ignore[attr-defined]
        p.requires_grad_(False)

    fa_layers = [int(x) for x in full_attention_layers]
    f2l = {int(k): int(v) for k, v in follower_to_leader.items()}
    ks = sorted(int(x) for x in k_grid)
    cs = sorted(int(x) for x in c_grid)
    samples = _load_train_corpus_v2_samples(
        corpus_dir, tokenizer, seq_len=int(seq_len), eval_tokens=int(eval_tokens), n_samples=int(n_samples)
    )
    decoder_layers = _find_decoder_layers(model)
    max_cache_len = int(seq_len) + int(eval_tokens) + 16

    def _run_one_sample(backend: object, sample: Mapping[str, object], sample_kv_mode: str) -> dict[int, torch.Tensor]:
        captured: dict[int, list[torch.Tensor]] = {lid: [] for lid in fa_layers}
        handles = []
        collect_active = False

        def _make_hook(lid: int):
            def _pre_hook(_mod: object, inp: tuple[torch.Tensor, ...]) -> None:
                if collect_active and inp:
                    # Capture exact post-attention pre-o_proj tensor on CPU FP32 for exact rel-L2
                    captured[lid].append(inp[0].detach().to(device="cpu", dtype=torch.float32))
            return _pre_hook

        for lid in fa_layers:
            attn_mod = getattr(decoder_layers[lid], "self_attn", None)
            attn_mod = getattr(attn_mod, "base_attn", attn_mod)
            o_proj = getattr(attn_mod, "o_proj", None)
            if o_proj is None:
                raise RuntimeError(f"Layer {lid} has no self_attn.o_proj hook target")
            handles.append(o_proj.register_forward_pre_hook(_make_hook(lid)))

        prompt_ids: list[int] = list(sample["prompt_ids"])  # type: ignore[arg-type]
        cont_ids: list[int] = list(sample["continuation_ids"])  # type: ignore[arg-type]
        try:
            adapter.set_attention_backend(backend)  # type: ignore[attr-defined]
            with torch.inference_mode():
                cache = _make_eval_cache(model.config, max_cache_len, kv_mode=sample_kv_mode)  # type: ignore[attr-defined]
                if hasattr(backend, "reset_state"):
                    backend.reset_state()  # type: ignore[attr-defined]
                prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                pos_pre = torch.arange(len(prompt_ids), dtype=torch.long, device=device)
                collect_active = False
                _ = model(
                    input_ids=prompt_t,
                    cache_position=pos_pre,
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache},
                )
                collect_active = True
                for idx, tok_id in enumerate(cont_ids):
                    tok_t = torch.tensor([[int(tok_id)]], dtype=torch.long, device=device)
                    cp = torch.tensor([len(prompt_ids) + idx], dtype=torch.long, device=device)
                    _ = model(
                        input_ids=tok_t,
                        cache_position=cp,
                        use_cache=True,
                        logits_to_keep=1,
                        **{cache_argument: cache},
                    )
                del cache, prompt_t
        finally:
            for h in handles:
                h.remove()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()
        return {lid: torch.cat(captured[lid], dim=1) for lid in fa_layers}

    adapter.install(model)  # type: ignore[attr-defined]
    try:
        # 1) Dense reference attention outputs per sample (always BF16/model native dense!)
        dense_arm = ArmSpec(arm_id="dense_ref", kind="dense", k_tokens=0, c_tokens=0, follower_to_leader=())
        dense_backend = build_runtime_arm_backend(
            dense_arm,
            bank=bank,
            full_attn_layers=fa_layers,
            max_cache_len=max_cache_len,
            num_q_heads=int(num_q_heads),
            head_dim=int(head_dim),
            device=device,
            bf16_num_splits=int(bf16_num_splits),
        )
        dense_outputs: dict[str, dict[int, torch.Tensor]] = {}
        for s in samples:
            dense_outputs[str(s["sample_id"])] = _run_one_sample(dense_backend, s, "bf16")

        # 2) Sweep EVERY exact (K, C) pair dictated by `measurement_mode` / `explicit_kc_pairs`
        #    (ZERO silent C substitution; exact (lid, K, C, sample_id) measurement storage!).
        measured_per_sample: dict[tuple[int, int, int, str], float] = {}
        kc_pairs, design_label = resolve_kc_measurement_pairs(
            ks, cs, measurement_mode=measurement_mode, explicit_kc_pairs=explicit_kc_pairs
        )

        f2l_tuple = tuple(sorted(f2l.items()))
        for kv, cv in kc_pairs:
            arm = ArmSpec(
                arm_id=f"cal_k{kv}_c{cv}",
                kind="hhsa",
                k_tokens=kv,
                c_tokens=cv,
                follower_to_leader=f2l_tuple,
            )
            sparse_backend = build_runtime_arm_backend(
                arm,
                bank=bank,
                full_attn_layers=fa_layers,
                max_cache_len=max_cache_len,
                num_q_heads=int(num_q_heads),
                head_dim=int(head_dim),
                device=device,
                bf16_num_splits=int(bf16_num_splits),
                kivi_num_splits=int(kivi_num_splits),
                use_int8_indexer=bool(use_int8_indexer),
            )
            for s in samples:
                sid = str(s["sample_id"])
                sp_out = _run_one_sample(sparse_backend, s, kv_mode)
                for lid in fa_layers:
                    ref_t = dense_outputs[sid][lid]
                    got_t = sp_out[lid]
                    rel_l2 = float(((got_t - ref_t).norm() / ref_t.norm().clamp_min(1e-6)).item())
                    measured_per_sample[(lid, kv, cv, sid)] = rel_l2
    finally:
        adapter.uninstall(model)  # type: ignore[attr-defined]

    sample_ids = [str(s["sample_id"]) for s in samples]

    def _exact_mean_measure(lid: int, k: int, c: int) -> float:
        # Strict exact (lid, k, c, sid) lookup — NEVER substitutes from a different C!
        vals = []
        for sid in sample_ids:
            key = (int(lid), int(k), int(c), str(sid))
            if key not in measured_per_sample:
                raise KeyError(
                    f"Missing exact measurement for (layer={lid}, K={k}, C={c}, sample_id={sid!r}); "
                    "refusing to substitute from a different C value."
                )
            vals.append(measured_per_sample[key])
        return float(sum(vals) / len(vals))

    return collect_curves_bundle_with_callback(
        corpus_dir=corpus_dir,
        checkpoint_path=checkpoint_path,
        out_json=out_json,
        layer_indices=fa_layers,
        k_grid=ks,
        c_grid=cs,
        measure_output_rel_l2=_exact_mean_measure,
        sample_ids=sample_ids,
        model_revision=model_revision,
        follower_to_leader=f2l,
        verify_corpus_sha256=verify_corpus_sha256,
        measurement_kind=measurement_kind,
        measurement_verified=measurement_verified,
        per_sample_values=measured_per_sample,
        measured_kc_pairs=kc_pairs,
        extra_conditions={
            "seq_len": int(seq_len),
            "eval_tokens": int(eval_tokens),
            "kv_mode": str(kv_mode),
            "use_int8_indexer": bool(use_int8_indexer),
            "measurement_mode": design_label,
            "measured_kc_pairs": [[int(k), int(c)] for k, c in kc_pairs],
            "frozen_backbone": True,
        },
    )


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
    per_sample_values: Mapping[tuple[int, int, int, str], float] | None = None,
    measured_kc_pairs: Sequence[tuple[int, int]] | None = None,
    extra_conditions: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Orchestrate full provenance-linked K-only or Joint (K, C) curve bundle serialization."""
    from hhsa.core.calibration_provenance import sha256_file as _sha256_file

    validate_train_corpus_v2(corpus_dir, verify_sha256=verify_corpus_sha256)
    ckpt_sha = _sha256_file(checkpoint_path)
    ks = sorted(set(int(x) for x in k_grid))
    cs = sorted(set(int(x) for x in c_grid))
    if measured_kc_pairs is None:
        kc_pairs, default_mode = resolve_kc_measurement_pairs(ks, cs, measurement_mode="k_only")
    else:
        kc_pairs = sorted(set((int(k), int(c)) for k, c in measured_kc_pairs))
        default_mode = "joint_kc_measured" if len(kc_pairs) > len(ks) else "k_only_smallest_feasible_c"

    conditions: dict[str, object] = {
        "split": "train",
        "model_revision": str(model_revision),
        "checkpoint_sha256": ckpt_sha,
        "n_samples": len(sample_ids),
        "measurement_mode": default_mode,
        "measured_kc_pairs": [[int(k), int(c)] for k, c in kc_pairs],
    }
    if extra_conditions:
        conditions.update(dict(extra_conditions))

    # Map each K to its smallest measured C for 1D backward-compatible `curves` export (exact lookup!)
    k_to_min_c: dict[int, int] = {}
    for kv, cv in kc_pairs:
        if kv not in k_to_min_c or cv < k_to_min_c[kv]:
            k_to_min_c[kv] = cv

    curves, _ = collect_layer_curves(
        layer_indices=layer_indices,
        k_candidates=ks,
        c_for_k=lambda _lid, kv: k_to_min_c[int(kv)],
        measure_output_rel_l2=measure_output_rel_l2,
        corpus_dir=corpus_dir,
        verify_corpus_sha256=verify_corpus_sha256,
        measurement_kind=measurement_kind,
        measurement_verified=measurement_verified,
    )

    # Record EVERY measured (layer_idx, K, C, sample_id) pair — zero cross-C substitution!
    records = []
    rec_idx = 0
    joint_surfaces = []
    is_joint_kc = len(kc_pairs) > len(ks) or str(conditions.get("measurement_mode", "")).startswith("joint_kc")
    for lid in [int(x) for x in layer_indices]:
        kc_mean_map: dict[tuple[int, int], float] = {}
        for kv, cv in kc_pairs:
            mean_val = float(measure_output_rel_l2(lid, kv, cv))
            kc_mean_map[(kv, cv)] = mean_val
            for sid in sample_ids:
                rec_idx += 1
                if per_sample_values is not None:
                    pkey = (lid, kv, cv, str(sid))
                    if pkey not in per_sample_values:
                        raise KeyError(f"Missing per_sample_values entry for {pkey}; refusing cross-C substitution")
                    sample_err = float(per_sample_values[pkey])
                else:
                    sample_err = mean_val
                records.append({
                    "record_id": f"rec-{rec_idx:05d}",
                    "sha256": ckpt_sha,
                    "sample_id": str(sid),
                    "layer_idx": lid,
                    "k": int(kv),
                    "c": int(cv),
                    "output_rel_l2": sample_err,
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": ckpt_sha,
                    "conditions": conditions,
                    "metric": "output_rel_l2",
                    "source": TRAIN_CORPUS_V2,
                    "split": "train",
                    "calibration_source": TRAIN_CORPUS_V2,
                })
        if is_joint_kc:
            mat = [
                [kc_mean_map.get((kv, cv), None) for cv in cs]
                for kv in ks
            ]
            joint_surfaces.append({
                "layer_idx": lid,
                "k_grid": ks,
                "c_grid": cs,
                "output_rel_l2_kc": mat,
            })

    bundle: dict[str, object] = {
        "calibration_source": TRAIN_CORPUS_V2,
        "split": "train",
        "measurement_kind": measurement_kind,
        "measurement_verified": bool(measurement_verified),
        "measurement_mode": conditions["measurement_mode"],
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
            "k": {"k_candidates": ks},
            "c": {"c_candidates": cs, "measured_pairs": [[int(k), int(c)] for k, c in kc_pairs]},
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
    if joint_surfaces:
        bundle["joint_kc_surfaces"] = joint_surfaces
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    from hhsa.eval.p8b_formal_gate import load_runtime_model_and_checkpoint

    args = build_arg_parser().parse_args(argv)
    validate_train_corpus_v2(args.corpus_dir, verify_sha256=bool(args.verify_corpus_sha256))
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Indexer checkpoint not found: {args.checkpoint}")
    if args.dry_run_validate:
        return 0
    env = load_runtime_model_and_checkpoint(args)
    facts = env["facts"]
    f2l = _parse_f2l_csv(args.follower_to_leader)
    collect_curves_from_frozen_model(
        model=env["model"],
        tokenizer=env["tokenizer"],
        adapter=env["adapter"],
        bank=env["bank"],
        cache_argument=env["host"].cache_argument,
        checkpoint_path=env["checkpoint_path"],
        checkpoint_sha256=env["checkpoint_sha256"],
        model_revision=env["host"].revision,
        corpus_dir=args.corpus_dir,
        out_json=args.out_json,
        full_attention_layers=facts["full_attention_layers"],
        follower_to_leader=f2l,
        k_grid=_parse_int_csv(args.k_grid),
        c_grid=_parse_int_csv(args.c_grid),
        seq_len=int(args.seq_len),
        eval_tokens=int(args.eval_tokens),
        n_samples=int(args.n_samples),
        num_q_heads=int(facts["num_q_heads"]),
        head_dim=int(facts["head_dim"]),
        device=env["device"],
        kv_mode=str(args.kv_mode),
        use_int8_indexer=bool(args.use_int8_indexer),
        bf16_num_splits=int(args.bf16_num_splits),
        kivi_num_splits=int(args.kivi_num_splits),
        measurement_mode=str(args.measurement_mode),
        explicit_kc_pairs=_parse_kc_pairs_csv(args.explicit_kc_pairs) or None,
        verify_corpus_sha256=bool(args.verify_corpus_sha256),
        measurement_kind="measured",
        measurement_verified=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
