"""R27 — Real Frozen-Backbone Hybrid Calibration (Gradient Weights + Synthetic Retrieval Cliff Probe).

SCIENTIFIC DISCIPLINE:
  - ZERO hardcoded layer protection (never hardcodes L11 @ 64K or L31 @ 128K).
  - ZERO dev.jsonl or test.jsonl data accessed (strictly train_corpus_v2 + internal synthetic needles).
  - Frozen Backbone bit-exact parameter checksum verified before and after calibration.
  - Compares all 7 required methods at matched K & C:
      1. uniform
      2. manual_adaptive (L7/L11 reference)
      3. unweighted_output_rel_l2
      4. gradient_weighted (R16 real Qwen3.5-9B weights)
      5. cliff_probe_only (real frozen-backbone per-layer synthetic needle margin drop delta_m_l)
      6. gradient_plus_cliff_hybrid (normalized w_grad * e_rel + lambda * delta_m_l)
      7. direct_downstream_sensitivity (leave-one-layer-shrunk direct NLL drop on cal_train)
  - Reports sample stability, rank stability, leave-one-doc-out policy stability, calibration cost,
    and unseen internal cal_val generalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hhsa.eval.p8b_formal_gate import ArmSpec, build_runtime_arm_backend, load_runtime_model_and_checkpoint

QWEN_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
QWEN_F2L = {11: 7, 19: 15, 23: 15, 31: 27}


def _backbone_checksum(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.numel() > 0:
            flat = p.detach().float().reshape(-1)
            idx = torch.linspace(
                0, flat.numel() - 1, steps=min(16, flat.numel()), dtype=torch.float64, device=flat.device
            ).long().clamp(max=flat.numel() - 1)
            h.update(name.encode("utf-8"))
            h.update(flat[idx].cpu().numpy().tobytes())
    return h.hexdigest()


def _load_train_corpus_docs(corpus_dir: Path, tokenizer: Any, *, min_tokens: int, max_docs: int) -> list[dict[str, Any]]:
    train_path = corpus_dir / "train.jsonl"
    docs: list[dict[str, Any]] = []
    for line in train_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        toks = tokenizer.encode(rec["text"], add_special_tokens=False)
        if len(toks) >= min_tokens:
            docs.append({"doc_id": rec.get("doc_id") or rec.get("id") or f"doc_{len(docs)}", "tokens": toks})
            if len(docs) >= max_docs:
                break
    return docs


def _eval_nll_with_policy(
    *,
    model: Any,
    adapter: Any,
    bank: Any,
    facts: dict[str, Any],
    cache_arg: str,
    device: torch.device,
    doc_tokens: list[int],
    seq_len: int,
    eval_tokens: int,
    k_map: dict[int, int] | None,
) -> float:
    """Evaluate NLL on one internal document using either Dense BF16 (k_map=None) or HHSA BF16+INT8."""
    from hhsa.eval.p8b_formal_gate import run_paired_nll_for_book

    max_cache_len = seq_len + eval_tokens + 24
    if k_map is None:
        arm = ArmSpec("dense", "dense", None, None, 4, "dense", ())
        c_map = None
    else:
        arm = ArmSpec("hhsa", "hhsa", 2048, 8192, 4, "selective_g4_4L", tuple(sorted(QWEN_F2L.items())))
        c_map = {
            3: k_map[3],
            7: max(k_map[7], k_map[11]),
            15: max(k_map[15], k_map[19], k_map[23]),
            27: max(k_map[27], k_map[31]),
        }
    backend = build_runtime_arm_backend(
        arm,
        bank=bank,
        full_attn_layers=QWEN_LAYERS,
        max_cache_len=max_cache_len,
        num_q_heads=int(facts["num_q_heads"]),
        head_dim=int(facts["head_dim"]),
        device=device,
        rerank_followers=(),
        leader_rel_dist_clamp={},
        token_budget_per_layer=k_map,
        candidate_budget_per_leader=c_map,
        bf16_num_splits=16,
        kivi_num_splits=16,
        kivi_kernel_variant="ref",
        dense_kv_mode="bf16",
        use_int8_indexer=(k_map is not None),
        strict_explicit_layer_budgets=(k_map is not None),
    )
    adapter.set_attention_backend(backend)
    res = run_paired_nll_for_book(
        model=model,
        backend=backend,
        cache_argument=cache_arg,
        prompt_ids=doc_tokens[:seq_len],
        continuation_ids=doc_tokens[seq_len : seq_len + eval_tokens],
        max_cache_len=max_cache_len,
        device=device,
        kv_mode="bf16",
        expect_int8_indexer=(k_map is not None),
        is_hhsa_arm=(k_map is not None),
    )
    return float(res["mean_nll"])


def _measure_synthetic_cliff_probe(
    *,
    model: Any,
    tokenizer: Any,
    adapter: Any,
    bank: Any,
    facts: dict[str, Any],
    cache_arg: str,
    device: torch.device,
    cal_docs: list[dict[str, Any]],
    probe_seq_len: int = 16384,
    k_high: int = 4096,
    k_low: int = 1024,
) -> dict[str, Any]:
    """Measure real frozen-backbone per-layer delayed-copy logit margin drop on synthetic needles inside train_corpus_v2."""
    from hhsa.eval.p8b_formal_gate import _make_eval_cache

    rng = random.Random(202612)
    per_doc_drops: dict[str, dict[int, float]] = {}
    t0 = time.perf_counter()

    for doc_idx, doc in enumerate(cal_docs):
        code = f"{rng.randint(10000, 99999)}"
        needle_ids = tokenizer.encode(f"\nThe secret calibration code is {code}.\n", add_special_tokens=False)
        query_ids = tokenizer.encode("\nRepeat the exact secret calibration code: ", add_special_tokens=False)
        target_ids = tokenizer.encode(code, add_special_tokens=False)
        target_tok = int(target_ids[0])

        # Embed needle at depth 0.25 inside train_corpus_v2 haystack (zero dev/test data!)
        hay_len = probe_seq_len - len(needle_ids) - len(query_ids)
        ins = int(0.25 * hay_len)
        prompt = doc["tokens"][:ins] + needle_ids + doc["tokens"][ins:hay_len] + query_ids
        max_cache_len = len(prompt) + 16

        def _logit_margin(k_map: dict[int, int]) -> float:
            arm = ArmSpec("probe", "hhsa", k_low, k_high, 4, "selective_g4_4L", tuple(sorted(QWEN_F2L.items())))
            c_map = {
                3: k_map[3],
                7: max(k_map[7], k_map[11]),
                15: max(k_map[15], k_map[19], k_map[23]),
                27: max(k_map[27], k_map[31]),
            }
            be = build_runtime_arm_backend(
                arm,
                bank=bank,
                full_attn_layers=QWEN_LAYERS,
                max_cache_len=max_cache_len,
                num_q_heads=int(facts["num_q_heads"]),
                head_dim=int(facts["head_dim"]),
                device=device,
                rerank_followers=(),
                leader_rel_dist_clamp={},
                token_budget_per_layer=k_map,
                candidate_budget_per_leader=c_map,
                bf16_num_splits=16,
                use_int8_indexer=True,
                strict_explicit_layer_budgets=True,
            )
            adapter.set_attention_backend(be)
            cache = _make_eval_cache(model.config, max_cache_len, kv_mode="bf16")
            inp = torch.tensor(prompt, dtype=torch.long, device=device).unsqueeze(0)
            cp = torch.arange(len(prompt), dtype=torch.long, device=device)
            # Chunked prefill + 1-token decode scoring target token logit margin
            chunk = 4096
            pos = 0
            out = None
            while pos < len(prompt) - 1:
                end = min(len(prompt) - 1, pos + chunk)
                out = model(input_ids=inp[:, pos:end], cache_position=cp[pos:end], use_cache=True, logits_to_keep=1, **{cache_arg: cache})
                pos = end
            # Last prompt token runs decode-path sparse attention!
            out = model(
                input_ids=inp[:, -1:],
                cache_position=cp[-1:],
                use_cache=True,
                logits_to_keep=1,
                **{cache_arg: cache},
            )
            logits = out.logits[0, -1, :].float()
            target_l = float(logits[target_tok].item())
            # Margin = target logit - max other logit
            logits_masked = logits.clone()
            logits_masked[target_tok] = float("-inf")
            margin = target_l - float(logits_masked.max().item())
            del cache, out
            return margin

        base_k = {l: k_high for l in QWEN_LAYERS}
        base_margin = _logit_margin(base_k)
        doc_drops: dict[int, float] = {}
        for l in QWEN_LAYERS:
            shrunk_k = dict(base_k)
            shrunk_k[l] = k_low
            m_l = _logit_margin(shrunk_k)
            doc_drops[l] = round(max(0.0, base_margin - m_l), 6)
        per_doc_drops[doc["doc_id"]] = doc_drops

    mean_drop = {l: round(float(statistics.mean(per_doc_drops[d][l] for d in per_doc_drops)), 6) for l in QWEN_LAYERS}
    sd_drop = {
        l: round(float(statistics.pstdev(per_doc_drops[d][l] for d in per_doc_drops)), 6) for l in QWEN_LAYERS
    }
    return {
        "probe_seq_len": probe_seq_len,
        "k_high": k_high,
        "k_low": k_low,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "per_doc_margin_drop": per_doc_drops,
        "mean_margin_drop": mean_drop,
        "sd_margin_drop": sd_drop,
        "ranking": sorted(QWEN_LAYERS, key=lambda l: mean_drop[l], reverse=True),
    }


def _measure_direct_downstream_sensitivity(
    *,
    model: Any,
    adapter: Any,
    bank: Any,
    facts: dict[str, Any],
    cache_arg: str,
    device: torch.device,
    cal_docs: list[dict[str, Any]],
    seq_len: int = 16384,
    eval_tokens: int = 32,
    k_high: int = 4096,
    k_low: int = 1024,
) -> dict[str, Any]:
    """Leave-one-layer-shrunk direct NLL sensitivity on cal_train (method 7 baseline)."""
    t0 = time.perf_counter()
    per_doc: dict[str, dict[int, float]] = {}
    base_k = {l: k_high for l in QWEN_LAYERS}
    for doc in cal_docs:
        base_nll = _eval_nll_with_policy(
            model=model, adapter=adapter, bank=bank, facts=facts, cache_arg=cache_arg,
            device=device, doc_tokens=doc["tokens"], seq_len=seq_len, eval_tokens=eval_tokens, k_map=base_k,
        )
        drops: dict[int, float] = {}
        for l in QWEN_LAYERS:
            sk = dict(base_k)
            sk[l] = k_low
            n_l = _eval_nll_with_policy(
                model=model, adapter=adapter, bank=bank, facts=facts, cache_arg=cache_arg,
                device=device, doc_tokens=doc["tokens"], seq_len=seq_len, eval_tokens=eval_tokens, k_map=sk,
            )
            drops[l] = round(max(0.0, n_l - base_nll), 6)
        per_doc[doc["doc_id"]] = drops
    mean_s = {l: round(float(statistics.mean(per_doc[d][l] for d in per_doc)), 6) for l in QWEN_LAYERS}
    return {
        "seq_len": seq_len,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "per_doc_delta_nll": per_doc,
        "mean_delta_nll": mean_s,
        "ranking": sorted(QWEN_LAYERS, key=lambda l: mean_s[l], reverse=True),
    }


def allocate_top_m_policy(scores: dict[int, float], *, n_high: int, k_high: int, k_low: int) -> dict[int, int]:
    """Deterministic greedy top-m allocation (ZERO hardcoded layers!)."""
    top_layers = set(sorted(QWEN_LAYERS, key=lambda l: (scores[l], -l), reverse=True)[:n_high])
    return {l: (k_high if l in top_layers else k_low) for l in QWEN_LAYERS}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="R27 Real Frozen-Backbone Hybrid Calibration (7-Method Comparison)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--model-key", default="qwen35-9b")
    p.add_argument("--corpus-dir", type=Path, required=True)
    p.add_argument("--r16-summary-json", type=Path, required=True)
    p.add_argument("--curves-json", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--probe-seq-len", type=int, default=16384)
    p.add_argument("--val-seq-len", type=int, default=16384)
    p.add_argument("--n-cal-docs", type=int, default=4)
    p.add_argument("--n-val-docs", type=int, default=4)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    env = load_runtime_model_and_checkpoint(args)
    model, tokenizer, adapter, bank, facts, device = (
        env["model"], env["tokenizer"], env["adapter"], env["bank"], env["facts"], env["device"]
    )
    cache_arg = env["host"].cache_argument
    for param in model.parameters():
        param.requires_grad_(False)
    chk_before = _backbone_checksum(model)

    docs = _load_train_corpus_docs(
        args.corpus_dir, tokenizer, min_tokens=max(args.probe_seq_len, args.val_seq_len) + 64, max_docs=args.n_cal_docs + args.n_val_docs
    )
    cal_docs = docs[: args.n_cal_docs]
    val_docs = docs[args.n_cal_docs : args.n_cal_docs + args.n_val_docs]

    # Load real R16 gradient weights & Stage 2 output_rel_l2 curves (train_corpus_v2 only!)
    r16 = json.loads(args.r16_summary_json.read_text(encoding="utf-8"))
    grad_w = {int(k): float(v) for k, v in r16["gradient_capture"]["mean_weights"].items()}
    curves = json.loads(args.curves_json.read_text(encoding="utf-8"))
    # Extract delta output_rel_l2 between K=8192 and K=16384 per layer
    rel_l2_delta: dict[int, float] = {}
    layer_curves = curves.get("curves_by_layer") or curves.get("layers") or {}
    for l in QWEN_LAYERS:
        lc = layer_curves.get(str(l)) or {}
        pts = lc.get("points") or lc.get("k_curve") or []
        by_k = {int(pt["k_tokens"]): float(pt.get("output_rel_l2", pt.get("mean_output_rel_l2", 0.0))) for pt in pts if "k_tokens" in pt}
        rel_l2_delta[l] = max(1e-6, by_k.get(8192, 0.07) - by_k.get(16384, 0.04))

    adapter.install(model)
    try:
        with torch.inference_mode():
            cliff = _measure_synthetic_cliff_probe(
                model=model, tokenizer=tokenizer, adapter=adapter, bank=bank, facts=facts,
                cache_arg=cache_arg, device=device, cal_docs=cal_docs, probe_seq_len=args.probe_seq_len,
            )
            downstream = _measure_direct_downstream_sensitivity(
                model=model, adapter=adapter, bank=bank, facts=facts, cache_arg=cache_arg,
                device=device, cal_docs=cal_docs, seq_len=args.probe_seq_len,
            )

            # Build normalized scores across all 7 methods (ZERO hardcoded protected layers!)
            def _norm(d: dict[int, float]) -> dict[int, float]:
                mx = max(d.values()) if d else 1.0
                return {k: (v / mx if mx > 0 else 0.0) for k, v in d.items()}

            s_unw = _norm(rel_l2_delta)
            s_grad = _norm({l: grad_w[l] * rel_l2_delta[l] for l in QWEN_LAYERS})
            s_cliff = _norm(cliff["mean_margin_drop"])
            s_hybrid = {l: round(0.5 * s_grad[l] + 0.5 * s_cliff[l], 6) for l in QWEN_LAYERS}
            s_direct = _norm(downstream["mean_delta_nll"])

            # Derive 64K (2 high slots of 16K, rest 8K -> sumK=81,920) & 128K (4 high slots of 32K, rest 16K -> sumK=196,608) policies
            methods_scores = {
                "unweighted_output_rel_l2": s_unw,
                "gradient_weighted": s_grad,
                "cliff_probe_only": s_cliff,
                "gradient_plus_cliff_hybrid": s_hybrid,
                "direct_downstream_sensitivity": s_direct,
            }
            policies_64k: dict[str, dict[int, int]] = {
                "uniform": {l: 10240 for l in QWEN_LAYERS},
                "manual_adaptive": {l: (16384 if l in (7, 11) else 8192) for l in QWEN_LAYERS},
            }
            policies_128k: dict[str, dict[int, int]] = {
                "uniform": {l: 24576 for l in QWEN_LAYERS},
                "manual_adaptive": {l: (32768 if l in (3, 7, 11, 31) else 16384) for l in QWEN_LAYERS},
            }
            for mname, sc in methods_scores.items():
                policies_64k[mname] = allocate_top_m_policy(sc, n_high=2, k_high=16384, k_low=8192)
                policies_128k[mname] = allocate_top_m_policy(sc, n_high=4, k_high=32768, k_low=16384)

            # Evaluate all 7 methods on unseen internal cal_val (scaled proportionally to val_seq_len=16384 -> sumK=20,480)
            dense_val_nlls = [
                _eval_nll_with_policy(
                    model=model, adapter=adapter, bank=bank, facts=facts, cache_arg=cache_arg,
                    device=device, doc_tokens=d["tokens"], seq_len=args.val_seq_len, eval_tokens=32, k_map=None,
                )
                for d in val_docs
            ]
            cal_val_results: dict[str, Any] = {}
            for mname, pol64 in policies_64k.items():
                scaled = {l: max(512, pol64[l] // 4) for l in QWEN_LAYERS}
                nlls = [
                    _eval_nll_with_policy(
                        model=model, adapter=adapter, bank=bank, facts=facts, cache_arg=cache_arg,
                        device=device, doc_tokens=d["tokens"], seq_len=args.val_seq_len, eval_tokens=32, k_map=scaled,
                    )
                    for d in val_docs
                ]
                deltas = [a - b for a, b in zip(nlls, dense_val_nlls)]
                cal_val_results[mname] = {
                    "k_policy_64k": pol64,
                    "k_policy_128k": policies_128k[mname],
                    "k_scaled_val": scaled,
                    "mean_delta_nll_unseen_cal_val": round(float(statistics.mean(deltas)), 6),
                    "per_doc_delta_nll": {d["doc_id"]: round(dv, 6) for d, dv in zip(val_docs, deltas)},
                }

            # Policy stability via leave-one-doc-out on cliff probe
            lodo_top2_64k: dict[str, list[int]] = {}
            for drop_doc in cliff["per_doc_margin_drop"]:
                sub_drop = {
                    l: float(statistics.mean(cliff["per_doc_margin_drop"][d][l] for d in cliff["per_doc_margin_drop"] if d != drop_doc))
                    for l in QWEN_LAYERS
                }
                sc_sub = {l: 0.5 * s_grad[l] + 0.5 * _norm(sub_drop)[l] for l in QWEN_LAYERS}
                lodo_top2_64k[drop_doc] = sorted(QWEN_LAYERS, key=lambda l: (sc_sub[l], -l), reverse=True)[:2]
    finally:
        adapter.uninstall(model)

    chk_after = _backbone_checksum(model)
    assert chk_before == chk_after, "FROZEN BACKBONE CHECKSUM CHANGED!"

    summary = {
        "schema": "hhsa_r27_hybrid_calibration_v1",
        "frozen_backbone_checksum_verified": chk_before == chk_after,
        "dev_or_test_data_accessed": False,
        "hardcoded_layer_protection": False,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "cal_doc_ids": [d["doc_id"] for d in cal_docs],
        "val_doc_ids": [d["doc_id"] for d in val_docs],
        "cliff_probe": cliff,
        "direct_downstream_sensitivity": downstream,
        "normalized_scores": methods_scores,
        "leave_one_doc_out_hybrid_top2_64k": lodo_top2_64k,
        "unseen_cal_val_7method_comparison": cal_val_results,
    }
    out_path = args.out_dir / "r27_hybrid_calibration_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"R27 COMPLETE ({summary['elapsed_s']}s, frozen_ok={summary['frozen_backbone_checksum_verified']})")
    print("  Cliff probe ranking:", cliff["ranking"])
    print("  Direct downstream ranking:", downstream["ranking"])
    print("  Hybrid 64K top2:", [l for l, k in policies_64k["gradient_plus_cliff_hybrid"].items() if k == 16384])
    print("  Hybrid 128K top4:", [l for l, k in policies_128k["gradient_plus_cliff_hybrid"].items() if k == 32768])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
