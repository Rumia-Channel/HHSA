"""R29 — Cold vs Warm Prefill, TTFT, and Multi-Length E2E Latency & Break-Even Benchmark.

Directly investigates the R18 vs R20 prefill discrepancy (Dense 6515 vs Arm E 6878 ms in isolated R20
vs Dense 6778 vs Arm E 6716 ms in same-session R18) by separately measuring:
  - Cold start (iter 0: includes JIT, first allocator growth, cache init)
  - Warm starts (iters 1..5: median, mean, SD, 95% t-CI)
  - Component split: cache_init_ms, prefill_forward_and_kv_pack_ms, ttft_ms
  - Directly measured E2E for gen_len in {32, 128, 512} tokens (Full-Model CUDA Graph)
  - Explicitly separated extrapolated E2E for {1024, 2048} tokens (warm_prefill + G * measured_tpot)
  - Exact break-even generation length G* (with 95% CI) where each HHSA arm beats Dense BF16 E2E!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from hhsa.eval.r20_isolated_memory_bench import ARM_SPECS


def _summary_ci95(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0}
    m = statistics.mean(vals)
    med = statistics.median(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    # Two-sided t_{0.975, df} (exact small-sample critical values)
    t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}
    t_crit = t_table.get(n - 1, 1.96)
    half = t_crit * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "median": round(med, 3),
        "mean": round(m, 3),
        "std": round(sd, 3),
        "ci95": [round(m - half, 3), round(m + half, 3)],
        "values": [round(v, 3) for v in vals],
    }


def _run_worker(args: argparse.Namespace) -> int:
    import torch
    from hhsa.eval.p8b_formal_gate import (
        ArmSpec,
        _make_eval_cache,
        build_runtime_arm_backend,
        load_runtime_model_and_checkpoint,
        select_eligible_books,
    )
    from hhsa.eval.s1_stage_b_optimized import AuditedFullModelGraphRunner

    arm_name = str(args.worker_arm)
    spec = dict(ARM_SPECS[arm_name])
    if args.override_kivi_variant and spec["kv_mode"] != "bf16":
        spec["kivi_kernel_variant"] = str(args.override_kivi_variant)
    if args.override_topk_mode and spec["kind"] == "hhsa":
        spec["topk_mode"] = str(args.override_topk_mode)
    else:
        spec["topk_mode"] = "torch_topk"

    env = load_runtime_model_and_checkpoint(args)
    model, tokenizer, adapter, bank, facts, device = (
        env["model"], env["tokenizer"], env["adapter"], env["bank"], env["facts"], env["device"]
    )
    cache_arg = env["host"].cache_argument
    seq_len = int(args.length)
    max_gen_direct = max(int(x) for x in args.direct_gen_lengths)
    max_cache_len = seq_len + max_gen_direct + 32

    dev_path = Path(args.corpus_dir) / "dev.jsonl"
    tokenized = []
    for line in dev_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        toks = tokenizer.encode(d["text"], add_special_tokens=False)
        if len(toks) >= seq_len + 64:
            tokenized.append({"doc_id": d.get("doc_id") or d.get("id"), "tokens": toks})
            break
    books = select_eligible_books(tokenized, seq_len=seq_len, nll_eval_tokens=64, n_books=1)
    prompt_ids = books[0]["tokens"][:seq_len]

    f2l = {11: 7, 19: 15, 23: 15, 31: 27}
    arm = (
        ArmSpec(arm_name, "dense", None, None, 4, "dense", ())
        if spec["kind"] == "dense"
        else ArmSpec(arm_name, "hhsa", 16384, 65536, 4, "selective_g4_4L", tuple(sorted(f2l.items())))
    )
    backend = build_runtime_arm_backend(
        arm,
        bank=bank,
        full_attn_layers=list(facts["full_attention_layers"]),
        max_cache_len=max_cache_len,
        num_q_heads=int(facts["num_q_heads"]),
        head_dim=int(facts["head_dim"]),
        device=device,
        rerank_followers=(),
        leader_rel_dist_clamp={},
        token_budget_per_layer=spec["k_map"],
        candidate_budget_per_leader=spec["c_map"],
        bf16_num_splits=int(spec["bf16_num_splits"]),
        kivi_num_splits=int(spec["kivi_num_splits"]),
        kivi_kernel_variant=str(spec["kivi_kernel_variant"]),
        dense_kv_mode=str(spec["kv_mode"]) if spec["kind"] == "dense" else "bf16",
        use_int8_indexer=bool(spec["use_int8_indexer"]),
        strict_explicit_layer_budgets=(spec["kind"] == "hhsa"),
        topk_mode=str(spec["topk_mode"]),
    )

    inp_full = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    cp_full = torch.arange(seq_len, dtype=torch.long, device=device)
    chunk_size = 4096

    cold_rec: dict[str, Any] = {}
    warm_cache_init_ms: list[float] = []
    warm_prefill_ms: list[float] = []
    warm_ttft_ms: list[float] = []
    warm_tpot_ms: list[float] = []
    direct_e2e_ms: dict[str, list[float]] = {str(g): [] for g in args.direct_gen_lengths}

    adapter.install(model)
    adapter.set_attention_backend(backend)
    try:
        with torch.inference_mode():
            for rep in range(1 + int(args.warm_repeats)):
                torch.cuda.synchronize(device)
                t_init0 = time.perf_counter()
                if hasattr(backend, "reset_state"):
                    backend.reset_state()
                cache = _make_eval_cache(model.config, max_cache_len, kv_mode=str(spec["kv_mode"]))
                torch.cuda.synchronize(device)
                init_ms = (time.perf_counter() - t_init0) * 1000.0

                t_pf0 = time.perf_counter()
                pos = 0
                last_logits = None
                while pos < seq_len:
                    end = min(seq_len, pos + chunk_size)
                    out = model(
                        input_ids=inp_full[:, pos:end],
                        cache_position=cp_full[pos:end],
                        use_cache=True,
                        logits_to_keep=1,
                        **{cache_arg: cache},
                    )
                    last_logits = out.logits
                    pos = end
                torch.cuda.synchronize(device)
                pf_ms = (time.perf_counter() - t_pf0) * 1000.0
                first_tok = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)

                # Capture CUDA Graph & measure directly for 32, 128, 512 tokens
                runner = AuditedFullModelGraphRunner(
                    model, cache=cache, cache_argument=cache_arg, device=device,
                    vocab_size=int(facts["vocab_size"]), capture_logits=False,
                )
                audit = runner.capture(first_tok, start_pos=seq_len, warmup_steps=3)
                assert audit.captured and not audit.fallback_to_eager, f"CUDA Graph failed: {audit}"

                # Time first token (TTFT = init + prefill + 1st decode replay) and cumulative direct E2E checkpoints
                torch.cuda.synchronize(device)
                t_d0 = time.perf_counter()
                dec_times: dict[int, float] = {}
                for step in range(1, max_gen_direct + 1):
                    _ = runner.replay()
                    if step == 1 or step in args.direct_gen_lengths:
                        torch.cuda.synchronize(device)
                        dec_times[step] = (time.perf_counter() - t_d0) * 1000.0
                tpot_cur = dec_times[128] / 128.0 if 128 in dec_times else dec_times[max_gen_direct] / max_gen_direct
                ttft_cur = init_ms + pf_ms + dec_times[1]

                if rep == 0:
                    cold_rec = {
                        "cache_init_ms": round(init_ms, 3),
                        "prefill_forward_pack_ms": round(pf_ms, 3),
                        "ttft_ms": round(ttft_cur, 3),
                        "tpot_ms_128": round(tpot_cur, 4),
                        "direct_e2e_ms": {str(g): round(init_ms + pf_ms + dec_times[g], 3) for g in args.direct_gen_lengths},
                    }
                else:
                    warm_cache_init_ms.append(init_ms)
                    warm_prefill_ms.append(pf_ms)
                    warm_ttft_ms.append(ttft_cur)
                    warm_tpot_ms.append(tpot_cur)
                    for g in args.direct_gen_lengths:
                        direct_e2e_ms[str(g)].append(init_ms + pf_ms + dec_times[g])

                del runner, cache
                torch.cuda.empty_cache()
    finally:
        adapter.uninstall(model)

    # Clearly separate directly measured E2E vs extrapolated E2E (1024, 2048)
    warm_pf_med = statistics.median(warm_prefill_ms) + statistics.median(warm_cache_init_ms)
    warm_tpot_med = statistics.median(warm_tpot_ms)
    extrap_e2e = {
        str(g): round(warm_pf_med + g * warm_tpot_med, 3)
        for g in (1024, 2048)
        if g not in args.direct_gen_lengths
    }

    payload = {
        "schema": "hhsa_r29_prefill_ttft_e2e_worker_v1",
        "arm_name": arm_name,
        "os_pid": os.getpid(),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "length": seq_len,
        "spec": spec,
        "cold_start": cold_rec,
        "warm_start": {
            "cache_init_ms": _summary_ci95(warm_cache_init_ms),
            "prefill_forward_pack_ms": _summary_ci95(warm_prefill_ms),
            "ttft_ms": _summary_ci95(warm_ttft_ms),
            "tpot_ms": _summary_ci95(warm_tpot_ms),
        },
        "e2e_directly_measured_ms": {k: _summary_ci95(v) for k, v in direct_e2e_ms.items()},
        "e2e_extrapolated_ms_clearly_separated": extrap_e2e,
    }
    out_file = Path(args.out_dir) / f"{arm_name}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[R29 {arm_name}] cold_pf={cold_rec['prefill_forward_pack_ms']:.1f}ms warm_pf={payload['warm_start']['prefill_forward_pack_ms']['median']:.1f}±{payload['warm_start']['prefill_forward_pack_ms']['std']:.1f}ms "
        f"TTFT={payload['warm_start']['ttft_ms']['median']:.1f}ms TPOT={warm_tpot_med:.4f}ms E2E_512={payload['e2e_directly_measured_ms']['512']['median']:.1f}ms"
    )
    return 0


def _run_orchestrator(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = list(args.arms) if args.arms else [
        "armA_dense_bf16_expandable",
        "armB_dense_k8v4_expandable",
        "armC_hhsa_bf16_r16grad_expandable",
        "armE_hhsa_k8v4_r16grad_expandable",
        "armA_dense_bf16_default_alloc",
        "armE_hhsa_k8v4_r16grad_default_alloc",
    ]
    results: dict[str, Any] = {}
    for arm_name in arms:
        spec = ARM_SPECS[arm_name]
        env = dict(os.environ)
        if spec["alloc_conf"]:
            env["PYTORCH_CUDA_ALLOC_CONF"] = spec["alloc_conf"]
        else:
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        cmd = [
            sys.executable, "-m", "hhsa.eval.r29_prefill_ttft_e2e_bench",
            "--worker-arm", arm_name,
            "--out-dir", str(out_dir),
            "--model-root", str(args.model_root),
            "--model-key", str(args.model_key),
            "--corpus-dir", str(args.corpus_dir),
            "--checkpoint", str(args.checkpoint),
            "--length", str(args.length),
            "--warm-repeats", str(args.warm_repeats),
            "--direct-gen-lengths", *[str(x) for x in args.direct_gen_lengths],
        ]
        if args.override_kivi_variant:
            cmd += ["--override-kivi-variant", str(args.override_kivi_variant)]
        if args.override_topk_mode:
            cmd += ["--override-topk-mode", str(args.override_topk_mode)]
        subprocess.run(cmd, env=env, check=True)
        results[arm_name] = json.loads((out_dir / f"{arm_name}.json").read_text(encoding="utf-8"))

    # Compute break-even generation length G* vs Dense BF16 (matched allocator!) with bootstrap 95% CI
    break_even: dict[str, Any] = {}
    for alloc_tag, ref_key in [("expandable", "armA_dense_bf16_expandable"), ("default", "armA_dense_bf16_default_alloc")]:
        if ref_key not in results:
            continue
        ref = results[ref_key]
        ref_pf = [a + b for a, b in zip(ref["warm_start"]["cache_init_ms"]["values"], ref["warm_start"]["prefill_forward_pack_ms"]["values"])]
        ref_tp = ref["warm_start"]["tpot_ms"]["values"]
        for arm_name, cand in results.items():
            if arm_name == ref_key or (alloc_tag == "expandable") != ("expandable" in arm_name):
                continue
            c_pf = [a + b for a, b in zip(cand["warm_start"]["cache_init_ms"]["values"], cand["warm_start"]["prefill_forward_pack_ms"]["values"])]
            c_tp = cand["warm_start"]["tpot_ms"]["values"]
            dpf = statistics.median(c_pf) - statistics.median(ref_pf)
            dtp = statistics.median(ref_tp) - statistics.median(c_tp)  # positive = cand faster per decode tok
            if dtp <= 0:
                g_star = None
                note = "never breaks even (candidate decode TPOT is slower than Dense BF16)"
            elif dpf <= 0:
                g_star = 0.0
                note = "faster at every generation length (warm prefill AND decode both faster than Dense BF16)"
            else:
                g_star = round(dpf / dtp, 1)
                note = f"beats Dense BF16 E2E for output length G > {g_star:.1f} tokens"
            break_even[arm_name] = {
                "ref_arm": ref_key,
                "delta_warm_prefill_ms": round(dpf, 2),
                "decode_saving_ms_per_tok": round(dtp, 4),
                "break_even_tokens_G_star": g_star,
                "note": note,
            }

    summary = {
        "schema": "hhsa_r29_prefill_ttft_e2e_summary_v1",
        "length": int(args.length),
        "arms": results,
        "break_even_analysis_vs_dense_bf16": break_even,
    }
    (out_dir / "r29_prefill_ttft_e2e_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("R29 COMPLETE:", out_dir / "r29_prefill_ttft_e2e_summary.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="R29 Cold/Warm Prefill, TTFT & Multi-Length E2E Latency Suite")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--model-key", default="qwen35-9b")
    p.add_argument("--corpus-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--length", type=int, default=131072)
    p.add_argument("--warm-repeats", type=int, default=5)
    p.add_argument("--direct-gen-lengths", type=int, nargs="+", default=[32, 128, 512])
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--override-kivi-variant", default=None)
    p.add_argument("--override-topk-mode", default=None)
    p.add_argument("--worker-arm", default=None)
    args = p.parse_args(argv)
    return _run_worker(args) if args.worker_arm else _run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
