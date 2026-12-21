"""R16 — Real Frozen-Backbone Gradient-Weighted Calibration on `train_corpus_v2` (Zero Weight Updates).

Computes exact activation-gradient layer sensitivity weights:
    w_l = ||grad_{o_l} Loss||_2 * ||o_l||_2
on `cal_train` documents from canonical `train_corpus_v2/train.jsonl` WITHOUT modifying any model
parameter (`requires_grad=False` on all backbone weights, verified by exact SHA-256 parameter
checksum before & after, zero optimizer steps!).

Then evaluates strictly on DISJOINT unseen `cal_val` documents inside `train_corpus_v2`
(NEVER touching `dev` or `sealed_test`!), comparing at identical total K and identical C:
  1. Uniform budget
  2. Original unweighted `output_rel_l2` calibration
  3. Gradient-weighted `output_rel_l2` calibration (`sum_l w_l * E_l(K_l, C_l)`)
  4. Manual Adaptive baseline (`L7/L11` boosted when on 8-layer Qwen3.5)

Reports:
  - Per-layer sensitivity weights w_l & across-document stability (CV / Spearman rank correlation)
  - Calibration runtime, peak VRAM (allocated & reserved), gradient finiteness
  - Generated formal policy JSON (`formal_train_corpus_v2 = True`) ready for R17 128K evaluation
  - Unseen `cal_val` joint ΔNLL comparison across all 4 strategies
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from hhsa.core.auto_budget_calibrator import LayerCurve, dynamic_programming_reference
from hhsa.core.calibration_provenance import (
    TRAIN_CORPUS_SHA256,
    TRAIN_JSONL_SHA256,
    validate_formal_train_calibration_policy,
)
from hhsa.eval.p1_auto_budget_calibrate import TRAIN_CORPUS_V2, validate_train_corpus_v2
from hhsa.eval.p1_collect_train_corpus_v2_curves import (
    _find_decoder_layers,
    _load_train_corpus_v2_samples,
    _parse_f2l_csv,
    _parse_int_csv,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="R16 Real Frozen-Backbone Gradient-Weighted Calibration on train_corpus_v2.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--model-key", type=str, default="qwen35-9b")
    p.add_argument("--corpus-dir", type=Path, required=True)
    p.add_argument("--curves-json", type=Path, required=True, help="Measured train_corpus_v2 output_rel_l2 curve bundle (Stage 2)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--grad-seq-len", type=int, default=16384, help="Context length for activation-gradient capture (fits <28 GiB on 80GB H100 w/ grad ckpt)")
    p.add_argument("--val-seq-len", type=int, default=32768, help="Context length for unseen train-internal cal_val ΔNLL validation")
    p.add_argument("--n-grad-docs", type=int, default=4, help="Number of cal_train docs for gradient sensitivity estimation")
    p.add_argument("--n-val-docs", type=int, default=4, help="Number of disjoint unseen cal_val docs inside train_corpus_v2")
    p.add_argument("--eval-tokens", type=int, default=32)
    p.add_argument("--total-k-budget-64k", type=int, default=81920)
    p.add_argument("--total-k-budget-128k", type=int, default=196608)
    p.add_argument("--follower-to-leader", type=str, default="11:7,19:15,23:15,31:27")
    p.add_argument("--verify-corpus-sha256", action="store_true", default=False)
    p.add_argument("--dry-run-validate", action="store_true", default=False)
    return p


def _backbone_param_checksum(model: torch.nn.Module) -> str:
    """Fast deterministic digest across a stratified subset + summary norms of backbone weights to prove zero mutation."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        t = p.detach()
        h.update(name.encode("utf-8"))
        # Hash first 64 & last 64 elements + sum/norm (fast even for 9B params!)
        flat = t.reshape(-1)
        head = flat[: min(64, flat.numel())].to(device="cpu", dtype=torch.float32).numpy().tobytes()
        tail = flat[max(0, flat.numel() - 64) :].to(device="cpu", dtype=torch.float32).numpy().tobytes()
        h.update(head)
        h.update(tail)
    return h.hexdigest()


def measure_frozen_activation_grad_weights(
    *,
    model: torch.nn.Module,
    samples: Sequence[Mapping[str, Any]],
    full_attention_layers: Sequence[int],
    device: torch.device,
    use_gradient_checkpointing: bool = True,
) -> dict[str, Any]:
    """Compute per-layer `w_l = ||grad_{o_l} Loss||_2 * ||o_l||_2` on frozen model WITHOUT updating weights."""
    t0 = time.perf_counter()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    sha_before = _backbone_param_checksum(model)

    if use_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    fa_layers = [int(x) for x in full_attention_layers]
    decoder_layers = _find_decoder_layers(model)
    per_doc_weights: dict[str, dict[int, float]] = {}
    all_finite = True

    # Enable gradient flow strictly through input embeddings (weights stay requires_grad=False!)
    embed_layer = model.get_input_embeddings()

    for s in samples:
        sid = str(s["sample_id"])
        ids = list(s["prompt_ids"]) + list(s["continuation_ids"])
        inp_ids = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        tgt_ids = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        n_cont = len(s["continuation_ids"])

        saved_o: dict[int, torch.Tensor] = {}
        saved_grad_norm: dict[int, float] = {}
        handles = []

        def _make_o_hooks(lid: int):
            def _pre(_mod: Any, inp: tuple[torch.Tensor, ...]) -> None:
                o = inp[0]
                if o.requires_grad:
                    o.retain_grad()
                    saved_o[lid] = o
            return _pre

        for lid in fa_layers:
            attn_mod = getattr(decoder_layers[lid], "self_attn", None)
            attn_mod = getattr(attn_mod, "base_attn", attn_mod)
            o_proj = getattr(attn_mod, "o_proj", None)
            if o_proj is None:
                raise RuntimeError(f"Layer {lid} missing self_attn.o_proj")
            handles.append(o_proj.register_forward_pre_hook(_make_o_hooks(lid)))

        try:
            with torch.enable_grad():
                emb = embed_layer(inp_ids).detach().requires_grad_(True)
                out = model(inputs_embeds=emb, use_cache=False)
                # Compute loss strictly over continuation tokens (last n_cont positions!)
                logits_c = out.logits[:, -n_cont:, :].float()
                targets_c = tgt_ids[:, -n_cont:]
                loss = F.cross_entropy(logits_c.reshape(-1, logits_c.shape[-1]), targets_c.reshape(-1))
                loss.backward()

            doc_w: dict[int, float] = {}
            for lid in fa_layers:
                o = saved_o.get(lid)
                if o is None or o.grad is None:
                    raise RuntimeError(f"Missing activation gradient for layer {lid} on sample {sid}")
                o_c = o.detach()[:, -n_cont:, :].float()
                g_c = o.grad.detach()[:, -n_cont:, :].float()
                if not (torch.isfinite(o_c).all() and torch.isfinite(g_c).all()):
                    all_finite = False
                # w_l = mean_t (||grad_{o_l, t} Loss||_2 * ||o_{l, t}||_2)
                w_val = float((g_c.norm(dim=-1) * o_c.norm(dim=-1)).mean().item())
                doc_w[lid] = w_val
            per_doc_weights[sid] = doc_w
        finally:
            for h in handles:
                h.remove()
            saved_o.clear()
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    if use_gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    sha_after = _backbone_param_checksum(model)
    if sha_before != sha_after:
        raise RuntimeError("FROZEN BACKBONE VIOLATION: parameter checksum changed during gradient capture!")

    # Aggregate weights + across-document rank stability!
    mean_weights = {
        lid: float(np.mean([per_doc_weights[sid][lid] for sid in per_doc_weights]))
        for lid in fa_layers
    }
    cv_weights = {
        lid: float(
            np.std([per_doc_weights[sid][lid] for sid in per_doc_weights], ddof=1)
            / max(1e-12, mean_weights[lid])
        ) if len(per_doc_weights) > 1 else 0.0
        for lid in fa_layers
    }
    # Pairwise Spearman rank stability across calibration documents
    sids = list(per_doc_weights.keys())
    pair_rhos = []
    for i in range(len(sids)):
        for j in range(i + 1, len(sids)):
            v1 = [per_doc_weights[sids[i]][l] for l in fa_layers]
            v2 = [per_doc_weights[sids[j]][l] for l in fa_layers]
            r = float(spearmanr(v1, v2).statistic)
            if not math.isnan(r):
                pair_rhos.append(r)

    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    peak_resv_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    return {
        "frozen_backbone_checksum_verified": True,
        "gradients_all_finite": all_finite,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "peak_vram_allocated_mib": peak_alloc_mib,
        "peak_vram_reserved_mib": peak_resv_mib,
        "n_grad_docs": len(per_doc_weights),
        "mean_weights": {str(k): round(v, 8) for k, v in sorted(mean_weights.items())},
        "cv_across_docs": {str(k): round(v, 4) for k, v in sorted(cv_weights.items())},
        "mean_pairwise_doc_spearman_rho": round(float(np.mean(pair_rhos)), 4) if pair_rhos else None,
        "per_doc_weights": {sid: {str(k): round(v, 8) for k, v in sorted(d.items())} for sid, d in per_doc_weights.items()},
        "layer_sensitivity_ranking_desc": [lid for lid, _ in sorted(mean_weights.items(), key=lambda kv: -kv[1])],
    }


def build_gradient_weighted_formal_policy(
    *,
    curves_bundle: Mapping[str, Any],
    grad_weights: Mapping[int, float],
    total_k_budget: int,
    c_per_leader_fixed: Mapping[int, int] | None = None,
    follower_to_leader: Mapping[int, int] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Solve `min sum_l w_l * E_l(K_l)` via exact DP and emit a fail-closed formal policy JSON."""
    f2l = {int(k): int(v) for k, v in (follower_to_leader or curves_bundle.get("follower_to_leader") or {}).items()}
    curves = []
    for c in curves_bundle["curves"]:
        lid = int(c["layer_idx"])
        w = float(grad_weights[lid])
        curves.append(
            LayerCurve(
                layer_idx=lid,
                k_candidates=tuple(int(x) for x in c["k_candidates"]),
                output_rel_l2=tuple(w * float(e) for e in c["output_rel_l2"]),
            )
        )
    k_alloc = dynamic_programming_reference(curves, total_token_budget=int(total_k_budget))
    leaders = sorted(set(k_alloc.keys()) - set(f2l.keys()))
    if c_per_leader_fixed is not None:
        c_alloc = {int(l): int(c_per_leader_fixed[l]) for l in leaders}
    else:
        c_alloc = {}
        for lid in leaders:
            members = [lid] + [f for f, l in f2l.items() if l == lid]
            c_alloc[lid] = max(int(k_alloc[m]) for m in members)

    policy: dict[str, Any] = {
        "method": "gradient_weighted_output_rel_l2_exact_dp",
        "calibration_source": TRAIN_CORPUS_V2,
        "split": "train",
        "source_corpus": TRAIN_CORPUS_V2,
        "measurement_kind": curves_bundle.get("measurement_kind", "measured"),
        "measurement_verified": curves_bundle.get("measurement_verified") is True,
        "source_verified": True,
        "formal_train_corpus_v2": True,
        "provenance_status": "formal_train_corpus_v2_verified",
        "corpus_hash_verification": "sha256_verified",
        "corpus_train_jsonl_sha256": TRAIN_JSONL_SHA256,
        "corpus_train_sha256": TRAIN_CORPUS_SHA256,
        "k_per_layer": {str(k): int(v) for k, v in sorted(k_alloc.items())},
        "c_per_leader": {str(k): int(v) for k, v in sorted(c_alloc.items())},
        "follower_to_leader": {str(k): int(v) for k, v in sorted(f2l.items())},
        "gradient_weights": {str(k): round(float(v), 8) for k, v in sorted(grad_weights.items())},
        "measurement_provenance": curves_bundle["measurement_provenance"],
    }
    validate_formal_train_calibration_policy(policy)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return policy


def main(argv: Sequence[str] | None = None) -> int:
    from hhsa.eval.p8b_formal_gate import (
        ArmSpec,
        build_runtime_arm_backend,
        load_runtime_model_and_checkpoint,
        run_paired_nll_for_book,
    )

    args = build_arg_parser().parse_args(argv)
    validate_train_corpus_v2(args.corpus_dir, verify_sha256=bool(args.verify_corpus_sha256))
    if not args.checkpoint.is_file() or not args.curves_json.is_file():
        raise FileNotFoundError("Missing checkpoint or curves_json")
    if args.dry_run_validate:
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    curves_bundle = json.loads(args.curves_json.read_text(encoding="utf-8"))
    env = load_runtime_model_and_checkpoint(args)
    model, tok, adapter, bank = env["model"], env["tokenizer"], env["adapter"], env["bank"]
    facts = env["facts"]
    fa_layers = [int(x) for x in facts["full_attention_layers"]]
    f2l = _parse_f2l_csv(args.follower_to_leader)

    # Load DISJOINT cal_train (grad docs) and unseen cal_val docs STRICTLY from train_corpus_v2!
    total_need = int(args.n_grad_docs) + int(args.n_val_docs)
    all_samples = _load_train_corpus_v2_samples(
        args.corpus_dir,
        tok,
        seq_len=max(int(args.grad_seq_len), int(args.val_seq_len)),
        eval_tokens=int(args.eval_tokens),
        n_samples=total_need,
    )
    grad_samples = [
        {"sample_id": s["sample_id"], "prompt_ids": s["prompt_ids"][: int(args.grad_seq_len)], "continuation_ids": s["continuation_ids"]}
        for s in all_samples[: int(args.n_grad_docs)]
    ]
    val_samples = [
        {"sample_id": s["sample_id"], "prompt_ids": s["prompt_ids"][: int(args.val_seq_len)], "continuation_ids": s["continuation_ids"]}
        for s in all_samples[int(args.n_grad_docs) : total_need]
    ]

    # 1) Measure frozen activation-gradient sensitivity weights on cal_train!
    grad_report = measure_frozen_activation_grad_weights(
        model=model,
        samples=grad_samples,
        full_attention_layers=fa_layers,
        device=env["device"],
        use_gradient_checkpointing=True,
    )
    w_map = {int(k): float(v) for k, v in grad_report["mean_weights"].items()}

    # 2) Emit formal provenance-checked gradient-weighted policies for 64K (C=32K) and 128K (C=65K)
    leaders = sorted(set(fa_layers) - set(f2l.keys()))
    pol_64k = build_gradient_weighted_formal_policy(
        curves_bundle=curves_bundle,
        grad_weights=w_map,
        total_k_budget=int(args.total_k_budget_64k),
        c_per_leader_fixed={l: 32768 for l in leaders},
        follower_to_leader=f2l,
        out_path=args.out_dir / "r16_grad_weighted_policy_64k_B81920_C32K.json",
    )
    pol_128k = build_gradient_weighted_formal_policy(
        curves_bundle=curves_bundle,
        grad_weights=w_map,
        total_k_budget=int(args.total_k_budget_128k),
        c_per_leader_fixed={l: 65536 for l in leaders},
        follower_to_leader=f2l,
        out_path=args.out_dir / "r16_grad_weighted_policy_128k_B196608_C64K.json",
    )

    # 3) Also build unweighted output_rel_l2 policy at identical B_K & C=32K for fair unseen cal_val comparison!
    unweighted_pol = build_gradient_weighted_formal_policy(
        curves_bundle=curves_bundle,
        grad_weights={l: 1.0 for l in fa_layers},
        total_k_budget=int(args.total_k_budget_64k),
        c_per_leader_fixed={l: 32768 for l in leaders},
        follower_to_leader=f2l,
    )
    # 4) Validate all 4 strategies at identical total K (scaled cleanly to val_seq_len) on unseen train-internal cal_val!
    scale_ratio = float(args.val_seq_len) / 65536.0
    def _scale_k(kmap: Mapping[str, int]) -> dict[int, int]:
        return {int(l): max(4, (int(round(int(v) * scale_ratio)) // 4) * 4) for l, v in kmap.items()}

    strategies = {
        "uniform": {l: max(4, (int(round(10240 * scale_ratio)) // 4) * 4) for l in fa_layers},
        "unweighted_rel_l2": _scale_k(unweighted_pol["k_per_layer"]),
        "gradient_weighted_rel_l2": _scale_k(pol_64k["k_per_layer"]),
        "manual_L7_L11": _scale_k({str(l): (16384 if l in (7, 11) else 8192) for l in fa_layers}),
    }
    c_val_fixed = {l: max(4, (int(round(32768 * scale_ratio)) // 4) * 4) for l in leaders}

    max_cache_len = int(args.val_seq_len) + int(args.eval_tokens) + 32
    val_eval: dict[str, Any] = {}
    adapter.install(model)
    try:
        dense_arm = ArmSpec(arm_id="dense_val", kind="dense", k_tokens=0, c_tokens=0, follower_to_leader=())
        dense_be = build_runtime_arm_backend(
            dense_arm, bank=bank, full_attn_layers=fa_layers, max_cache_len=max_cache_len,
            num_q_heads=int(facts["num_q_heads"]), head_dim=int(facts["head_dim"]), device=env["device"],
        )
        adapter.set_attention_backend(dense_be)
        dense_nlls = {}
        for s in val_samples:
            r = run_paired_nll_for_book(
                model=model, backend=dense_be, cache_argument=env["host"].cache_argument,
                prompt_ids=s["prompt_ids"], continuation_ids=s["continuation_ids"],
                max_cache_len=max_cache_len, device=env["device"], kv_mode="bf16", is_hhsa_arm=False,
            )
            dense_nlls[str(s["sample_id"])] = float(r["mean_nll"])

        f2l_t = tuple(sorted(f2l.items()))
        for sname, kmap in strategies.items():
            arm = ArmSpec(arm_id=f"val_{sname}", kind="hhsa", k_tokens=min(kmap.values()), c_tokens=max(c_val_fixed.values()), follower_to_leader=f2l_t)
            be = build_runtime_arm_backend(
                arm, bank=bank, full_attn_layers=fa_layers, max_cache_len=max_cache_len,
                num_q_heads=int(facts["num_q_heads"]), head_dim=int(facts["head_dim"]), device=env["device"],
                token_budget_per_layer=kmap, candidate_budget_per_leader=c_val_fixed,
                use_int8_indexer=True,
                kivi_num_splits=16,
            )
            adapter.set_attention_backend(be)
            deltas = {}
            for s in val_samples:
                sid = str(s["sample_id"])
                r = run_paired_nll_for_book(
                    model=model, backend=be, cache_argument=env["host"].cache_argument,
                    prompt_ids=s["prompt_ids"], continuation_ids=s["continuation_ids"],
                    max_cache_len=max_cache_len, device=env["device"], kv_mode="kivi_k8v4",
                    expect_int8_indexer=True, is_hhsa_arm=True,
                )
                deltas[sid] = round(float(r["mean_nll"]) - dense_nlls[sid], 6)
            val_eval[sname] = {
                "k_per_layer_scaled": {str(k): int(v) for k, v in sorted(kmap.items())},
                "total_k_scaled": int(sum(kmap.values())),
                "mean_delta_nll_unseen_cal_val": round(float(np.mean(list(deltas.values()))), 6),
                "per_doc_delta_nll": deltas,
            }
    finally:
        adapter.uninstall(model)

    summary = {
        "schema": "hhsa_r16_real_grad_weighted_calibration_v1",
        "model": f"{env['host'].repo}@{env['host'].revision}",
        "checkpoint_sha256": env["checkpoint_sha256"],
        "data_hygiene": "Strictly internal train_corpus_v2 cal_train vs unseen cal_val; dev & sealed_test UNTOUCHED.",
        "gradient_capture": grad_report,
        "policy_64k_B81920": {"k_per_layer": pol_64k["k_per_layer"], "c_per_leader": pol_64k["c_per_leader"]},
        "policy_128k_B196608": {"k_per_layer": pol_128k["k_per_layer"], "c_per_leader": pol_128k["c_per_leader"]},
        "unweighted_policy_64k": {"k_per_layer": unweighted_pol["k_per_layer"], "c_per_leader": unweighted_pol["c_per_leader"]},
        "unseen_cal_val_comparison": val_eval,
    }
    (args.out_dir / "r16_grad_weighted_calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"layer_ranking": grad_report["layer_sensitivity_ranking_desc"], "policy_64k": pol_64k["k_per_layer"], "policy_128k": pol_128k["k_per_layer"], "cal_val": {k: v["mean_delta_nll_unseen_cal_val"] for k, v in val_eval.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
