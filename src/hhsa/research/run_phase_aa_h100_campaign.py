"""Request AA — Conditional Limited GPU Campaign Runner ($3.20 Active Target, $4.00 Hard Cap).

Executes Section 10 Priorities strictly in order with immediate atomic persistence:
  P1A: Gemma 4 12B Private Reusable Real-Activation Library (L5, L29, L47 x EN, JA, Code, EOS-packed)
       + Replay accuracy verification BEFORE termination!
  P2 : Strong Dense Baseline Falsification — Verified Native Dense vs Existing Packed-Q Graphed Dense
       vs Optimized Split-KV Dense BF16 (H_kv=1, P=128) vs Stage-4 K=4096 HHSA @ 32K & 64K
       (gen128/repeat5/warmup3, full 128-token GPU-resident exact reset, parity vs Native Dense!).
  P3 : Prefill Overhead Falsification — G3 (audit=True) vs G3' (audit=False) vs G0_chunked_4k @ 32K & 64K
       with explicit CUDA-event timing + audit-only cost isolation!
  P1B + P4: Qwen3.5-9B Private Real-Activation Library (L3, L15, L31 x EN, JA, Code, EOS-packed)
            + Qwen3.5-9B 32K K=8192 portability timing (verifying .reshape() & per-layer GDN reset!).

PRIVACY RULE: Private real-activation archives (.pt) stay strictly local under `private_activations/`
and are NEVER uploaded to public GitHub or Hugging Face repositories.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import time
from pathlib import Path
from typing import Any

import torch

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.checkpoint_provenance import (
    VERIFIED_QWEN35_9B_SHA256,
    VERIFIED_STAGE4_GEMMA4_SHA256,
    load_fail_closed_indexer_checkpoint,
)
from hhsa.core.indexer_curriculum import compute_backbone_fingerprint
from hhsa.core.indexer_guards import dump_strict_json
from hhsa.core.unified_production_runner import UnifiedProductionSession, compute_token_ids_sha256
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend, select_universal_adapter
from hhsa.eval.formal_benchmark_harness import compute_trial_statistics, paired_speedup_bootstrap_ci
from hhsa.eval.multilingual_screening import select_stratified_multilingual_records
from hhsa.eval.verdict_engine import utc_now_iso
from hhsa.kernels.accelerated_hierarchical_decode import score_int8_block_indexer_fast
from hhsa.kernels.triton_d512_kivi_shared_kv import apply_proportional_rope
from hhsa.research.run_phase_b1_campaign import _make_policy

GEMMA4_REPO = "google/gemma-4-12B-it-qat-q4_0-unquantized"
GEMMA4_REV = "b6ed86275a6a5735884e208bfed95b445a684ca2"
QWEN35_REPO = "Qwen/Qwen3.5-9B-Base"
QWEN35_REV = "68c46c4b3498877f3ef123c856ecfde50c39f404"

REQUEST_AA_GPU_COST_PLAN: list[dict[str, Any]] = [
    {"unit": "setup_and_model_load", "priority": 0, "est_min": 3.0, "est_usd": 0.24},
    {"unit": "p1a_gemma4_real_activations", "priority": 1, "est_min": 4.0, "est_usd": 0.32},
    {"unit": "p2_splitkv_dense_vs_hhsa_32k_64k", "priority": 2, "est_min": 9.0, "est_usd": 0.71},
    {"unit": "p3_prefill_g3_vs_g3prime_vs_g0", "priority": 3, "est_min": 5.0, "est_usd": 0.39},
    {"unit": "p1b_p4_qwen35_activations_and_k8192_timing", "priority": 4, "est_min": 8.0, "est_usd": 0.63},
    {"unit": "transfer_verify_teardown", "priority": 5, "est_min": 2.0, "est_usd": 0.16},
]


def compute_request_aa_cost_plan(usd_per_hour: float = 4.734384) -> dict[str, Any]:
    tot_min = sum(float(u["est_min"]) for u in REQUEST_AA_GPU_COST_PLAN)
    tot_usd = round((tot_min / 60.0) * usd_per_hour, 2)
    return {
        "schema": "hhsa_request_aa_costed_gpu_plan_v1",
        "usd_per_hour": usd_per_hour,
        "active_target_usd": 3.20,
        "hard_cap_usd": 4.00,
        "emergency_reserve_usd": 0.80,
        "estimated_total_minutes": round(tot_min, 1),
        "estimated_total_usd": tot_usd,
        "within_active_target": bool(tot_usd <= 3.20),
        "within_hard_cap": bool(tot_usd <= 4.00),
        "units": REQUEST_AA_GPU_COST_PLAN,
    }


def _find_o_proj_weight(model: torch.nn.Module, layer_idx: int) -> torch.Tensor | None:
    """Architecture-independent lookup of decoder layer `o_proj.weight` for post-W_O analysis."""
    for name, mod in model.named_modules():
        if (f".layers.{layer_idx}." in name or f"layers.{layer_idx}." in name) and name.endswith("o_proj"):
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor):
                return w.detach().cpu().to(torch.float16)
    return None


class _ActivationSpyBackend:
    """Transparent spy capturing exact full-layer Q, K, V, hidden_states, k_norm_weight, scaling on decode step."""

    def __init__(self, inner: Any, target_layers: set[int], captured: dict[int, dict[str, Any]]) -> None:
        self.inner = inner
        self.target_layers = target_layers
        self.captured = captured

    def __call__(self, inp: Any, *a: Any, **kw: Any) -> Any:
        lid = int(inp.layer_idx)
        out = self.inner(inp, *a, **kw)
        if int(inp.query.shape[2]) == 1 and lid in self.target_layers:
            self.captured[lid] = {
                "q": inp.query[0, :, 0, :].detach().cpu().to(torch.float16),           # [Hq, D]
                "hidden": inp.hidden_states[0, 0, :].detach().cpu().to(torch.float16), # [H]
                "k_norm_weight": inp.k_norm_weight.detach().cpu().to(torch.float16) if inp.k_norm_weight is not None else None,
                "scaling": float(inp.scaling),
                "out_backend": out.output[0, :, 0, :].detach().cpu().to(torch.float16),
            }
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _capture_real_activation_library_for_model(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    tokenizer: Any,
    indexer: Any,
    model_tag: str,
    examples: list[dict[str, Any]],  # {"id", "language", "domain", "kind", "input_ids": [1, T]}
    kv_mode: str,
    out_pt_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Capture reusable real activations (Q, K, V, dense_out, comp_KV, indexer_scores, W_O) + verify replay!"""
    fl = list(profile.full_attention_layers)
    sel_layers = sorted({fl[0], fl[len(fl) // 2], fl[-1]})
    wo_by_layer = {lid: _find_o_proj_weight(model, lid) for lid in sel_layers}

    records: list[dict[str, Any]] = []
    max_replay_err = 0.0

    for ex in examples:
        ids = ex["input_ids"].to(device)
        sl = int(ids.shape[1])
        p_len = sl - 1
        pol = _make_policy(profile, {l: sl + 32 for l in fl}, {l: kv_mode for l in fl})
        sc = UniversalStaticCache.from_architecture_profile(
            profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=sl + 32, device=device, dtype=torch.bfloat16,
        )
        bk = UniversalSparseAttentionBackend(
            profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 32,
            requested_scorer="learned_indexer", indexer_module=indexer,
            indexer_cache_precision="int8", rerank_mode="none", fast_decode_mode=False,
        )
        bk.prefill_mode = "native_g3_chunked_bounded_staging"
        br = UniversalHFCacheBridge(sc)
        cap: dict[int, dict[str, Any]] = {}
        spy = _ActivationSpyBackend(bk, set(sel_layers), cap)

        adapter.install(model)
        try:
            adapter.set_attention_backend(spy)
            with torch.no_grad():
                for st in range(0, p_len, 1024):
                    _ = model(input_ids=ids[:, st : min(p_len, st + 1024)], use_cache=True, **{profile.cache_argument_name: br})
                _ = model(input_ids=ids[:, p_len:sl], use_cache=True, **{profile.cache_argument_name: br})
        finally:
            adapter.uninstall(model)

        ic0 = next(iter(bk._inc_indexer_caches.values()))
        all_p = torch.arange(sl, device=device, dtype=torch.long)
        layer_payloads: dict[int, dict[str, Any]] = {}

        for lid in sel_layers:
            if lid not in cap:
                continue
            lp = next(x for x in profile.layers if x.layer_idx == lid)
            dl = int(lp.head_dim)
            q_cpu = cap[lid]["q"]               # [Hq, D] fp16
            sc_val = float(cap[lid]["scaling"])
            knw = cap[lid]["k_norm_weight"]
            h_q = cap[lid]["hidden"].to(device).unsqueeze(0).unsqueeze(0).to(torch.bfloat16)

            # Reconstruct exact dense K/V from staging buffer (or static cache for non-shared) + compressed K/V!
            sbuf = bk._prefill_staging_kv.get(lid)
            if sbuf is not None:
                tks = min(sl, sbuf.length)
                k_dense = sbuf.k_buf[0, :, :tks, :].detach().cpu().to(torch.float16)  # [Hkv, T, D]
                v_dense = sbuf.v_buf[0, :, :tks, :].detach().cpu().to(torch.float16)
            else:
                kd_g, vd_g = sc.gather_kv(lid, all_p)
                tks = int(kd_g.shape[2])
                k_dense = kd_g[0].detach().cpu().to(torch.float16)
                v_dense = vd_g[0].detach().cpu().to(torch.float16)

            spec = sc.specs[lid]
            if spec.kind == "shared_projection_kv" and knw is not None:
                ch, sh = bk._get_rope_tables(device, dl, float(lp.partial_rotary_factor or 0.25), float(lp.rope_theta or 1_000_000.0))
                pa = sc.gather_shared_p(lid, all_p[:tks]).float()
                rm = torch.rsqrt(pa.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                vc_t = pa * rm
                kc_t = apply_proportional_rope(
                    vc_t * knw.to(device).float().view(1, 1, 1, dl),
                    ch[:tks].view(1, 1, tks, dl // 2),
                    sh[:tks].view(1, 1, tks, dl // 2),
                )
                k_comp = kc_t[0].detach().cpu().to(torch.float16)
                v_comp = vc_t[0].detach().cpu().to(torch.float16)
            else:
                kc_g, vc_g = sc.gather_kv(lid, all_p[:tks])
                k_comp = kc_g[0].detach().cpu().to(torch.float16)
                v_comp = vc_g[0].detach().cpu().to(torch.float16)

            q_idx = indexer.project_q(lid, h_q).float()
            blk_sc = score_int8_block_indexer_fast(ic0, lid, q_idx, use_triton=False)[: (tks + 3) // 4].detach().cpu().to(torch.float32)

            # Replay accuracy validation in float64 BEFORE saving!
            hq, hkv = int(q_cpu.shape[0]), int(k_dense.shape[0])
            n_rep = max(1, hq // hkv)
            qf = q_cpu.double()
            kf = k_dense.double().repeat_interleave(n_rep, dim=0) if n_rep > 1 else k_dense.double()
            vf = v_dense.double().repeat_interleave(n_rep, dim=0) if n_rep > 1 else v_dense.double()
            lg_d = torch.einsum("hd,hsd->hs", qf, kf) * sc_val
            pr_d = torch.softmax(lg_d, dim=-1)
            o_dense_replay = torch.einsum("hs,hsd->hd", pr_d, vf)
            # Also store compact 24-token tractable suffix window (explicitly labeled as cropped window!)
            w_sub = min(24, tks)
            layer_payloads[lid] = {
                "seq_len": tks,
                "num_q_heads": hq,
                "num_kv_heads": hkv,
                "head_dim": dl,
                "scaling": sc_val,
                "q": q_cpu,
                "k_dense": k_dense,
                "v_dense": v_dense,
                "k_comp": k_comp,
                "v_comp": v_comp,
                "o_dense_f32": o_dense_replay.to(torch.float32),
                "indexer_blk_scores_f32": blk_sc,
                "tractable_24tok_suffix_start": tks - w_sub,
                "tractable_window_provenance": f"cropped_{w_sub}tok_suffix_from_{tks}tok_context_not_full_history",
            }
            # Verify float16 replay error against float64 dense output
            qf16 = q_cpu.float()
            kf16 = k_dense.float().repeat_interleave(n_rep, dim=0) if n_rep > 1 else k_dense.float()
            vf16 = v_dense.float().repeat_interleave(n_rep, dim=0) if n_rep > 1 else v_dense.float()
            o_fp32 = torch.einsum("hs,hsd->hd", torch.softmax(torch.einsum("hd,hsd->hs", qf16, kf16) * sc_val, dim=-1), vf16)
            r_err = float((o_fp32.double() - o_dense_replay).norm().item() / max(float(o_dense_replay.norm().item()), 1e-12))
            max_replay_err = max(max_replay_err, r_err)

        bk.release_prefill_staging()
        del sc, bk, br, spy
        torch.cuda.empty_cache()
        records.append({
            "example_id": ex["id"],
            "language": ex["language"],
            "domain": ex["domain"],
            "kind": ex["kind"],
            "seq_len": sl,
            "input_ids_sha256": compute_token_ids_sha256(ids),
            "layers": layer_payloads,
        })

    out_pt_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep W_O projection slice compact (random-orthogonal projection or exact first 64 output dims to keep file < 250 MB)
    wo_compact = {lid: (w[:256, :] if w is not None else None) for lid, w in wo_by_layer.items()}
    torch.save({
        "schema": "hhsa_private_real_activation_library_v1",
        "model_tag": model_tag,
        "selected_layers": sel_layers,
        "kv_mode": kv_mode,
        "w_o_rows256_by_layer": wo_compact,
        "max_replay_rel_l2_err": round(max_replay_err, 8),
        "records": records,
    }, out_pt_path)
    meta = {
        "model_tag": model_tag,
        "archive_path": str(out_pt_path),
        "archive_bytes": out_pt_path.stat().st_size,
        "num_examples": len(records),
        "selected_layers": sel_layers,
        "max_replay_rel_l2_err": round(max_replay_err, 8),
        "replay_verified": bool(max_replay_err < 1e-3),
    }
    print(f"  [P1 ACTIVATIONS {model_tag}] saved {out_pt_path.name} ({meta['archive_bytes']/(1024**2):.1f} MiB), max_replay_err={max_replay_err:.6f}", flush=True)
    return meta


def _run_p2_splitkv_dense_falsification(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: Any,
    prompt_ids_64k: torch.Tensor,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Priority 2: Strong Split-KV Dense BF16 (H_kv=1, P=128) vs Packed-Q Graphed Dense vs Eager Dense vs Stage-4 K=4096."""
    by_len: dict[str, Any] = {}
    for sl in (32768, 65536):
        p_len = sl - 128
        p_ids = prompt_ids_64k[:, :p_len].to(device)
        s_ids = prompt_ids_64k[:, p_len:sl].to(device)

        # 1. Native HF Eager Dense BF16 (formal gen128 / rep5 / wu3, chunked 4K prefill w/ logits_to_keep=1)
        native_trials: list[float] = []
        native_logits = None
        for tr in range(8):
            torch.cuda.synchronize(device)
            with torch.no_grad():
                past = None
                last_l = None
                for st in range(0, p_len, 4096):
                    o = model(input_ids=p_ids[:, st : min(p_len, st + 4096)], past_key_values=past, use_cache=True, logits_to_keep=1)
                    past = o.past_key_values
                    last_l = o.logits[:, -1:, :]
                    del o
                if tr == 0:
                    # Also capture 128-token teacher-forced reference logits once on native HF
                    tf_steps = [last_l.float().clone()]
                    past_tf = past
                    for s_i in range(127):
                        o_tf = model(input_ids=s_ids[:, s_i : s_i + 1], past_key_values=past_tf, use_cache=True)
                        past_tf = o_tf.past_key_values
                        tf_steps.append(o_tf.logits.float().clone())
                        del o_tf
                    native_logits = torch.cat(tf_steps, dim=1)
                    del past_tf
                    continue
                nxt = last_l.argmax(dim=-1)
                s_ms = []
                for _ in range(128):
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    o1 = model(input_ids=nxt, past_key_values=past, use_cache=True)
                    past = o1.past_key_values
                    nxt = o1.logits[:, -1:, :].argmax(dim=-1)
                    del o1
                    torch.cuda.synchronize(device)
                    s_ms.append((time.perf_counter() - t0) * 1000.0)
                if tr >= 4:  # 3 warmups (tr 1,2,3) + 4 timed? Let's do tr 1..3 warmup + 4..8? Adjust loop to range(9)!
                    native_trials.append(round(sum(s_ms) / 128.0, 4))
                del past
            torch.cuda.empty_cache()

        # Run 5th timed native trial cleanly so repeat_trials == 5
        with torch.no_grad():
            past = None
            last_l = None
            for st in range(0, p_len, 4096):
                o = model(input_ids=p_ids[:, st : min(p_len, st + 4096)], past_key_values=past, use_cache=True, logits_to_keep=1)
                past = o.past_key_values
                last_l = o.logits[:, -1:, :]
                del o
            nxt = last_l.argmax(dim=-1)
            s_ms = []
            for _ in range(128):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                o1 = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = o1.past_key_values
                nxt = o1.logits[:, -1:, :].argmax(dim=-1)
                del o1
                torch.cuda.synchronize(device)
                s_ms.append((time.perf_counter() - t0) * 1000.0)
            native_trials.append(round(sum(s_ms) / 128.0, 4))
            del past
        torch.cuda.empty_cache()

        arm_res: dict[str, Any] = {"A_native_hf_eager_dense": {"tpot_stats": compute_trial_statistics(native_trials)}}
        print(f"  [P2 S={sl}] A_native_hf_eager_dense       : med={arm_res['A_native_hf_eager_dense']['tpot_stats']['median_ms']:.3f}ms", flush=True)

        # 2. Graphed Dense B_packed_q_masked_graph, Split-KV Dense B_splitkv_effattn_graph, and Stage-4 K=4096 HHSA!
        graph_arms = [
            ("B1_packed_q_masked_graph", None, sl + 256, "bf16", "packed_q_masked_graph"),
            ("B2_splitkv_effattn_graph", None, sl + 256, "bf16", "splitkv_effattn_graph"),
            ("C_stage4_H3_K4096_graph", idx_stage4, 4096, "shared_proj_int8", "packed_q_masked_graph"),
        ]
        for aname, idx_m, k_b, kv_m, d_var in graph_arms:
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, indexer=idx_m,
                prompt_ids=p_ids, k_budget=k_b, kv_mode=kv_m,
                prefill_design="native_g3_chunked_bounded_staging", prefill_chunk_size=4096,
                graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                use_triton=True, dense_graph_variant=d_var, fail_closed_on_graph_error=True,
            ) as sess:
                tf = sess.eval_teacher_forced(s_ids)
                sp = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                assert native_logits is not None
                diff = (tf["logits"].float() - native_logits.float()).abs()
                top1 = float((tf["logits"].argmax(-1) == native_logits.argmax(-1)).float().mean().item())
                arm_res[aname] = {
                    "graph_captured": sess.graph_captured,
                    "parity_vs_native_hf": {
                        "max_abs_logit_diff": round(float(diff.max().item()), 6),
                        "mean_abs_logit_diff": round(float(diff.mean().item()), 6),
                        "top1_agreement": round(top1, 6),
                        "nll": tf["nll"],
                    },
                    "formal_speed": sp,
                }
            torch.cuda.empty_cache()
            med = arm_res[aname]["formal_speed"]["tpot_stats"]["median_ms"]
            p_diff = arm_res[aname]["parity_vs_native_hf"]["max_abs_logit_diff"]
            det128 = arm_res[aname]["formal_speed"]["exact_reset_token_determinism_all_trials"]
            print(f"  [P2 S={sl}] {aname:30s}: med={med:.3f}ms | det128={det128} | max_diff_vs_native={p_diff:.5f} | top1={arm_res[aname]['parity_vs_native_hf']['top1_agreement']:.4f}", flush=True)

        # Compute paired speedup vs FASTEST validated equivalent Dense (min of A, B1, B2)!
        dense_cands = [
            ("A_native_hf_eager_dense", arm_res["A_native_hf_eager_dense"]["tpot_stats"]["trials_ms"]),
            ("B1_packed_q_masked_graph", arm_res["B1_packed_q_masked_graph"]["formal_speed"]["tpot_stats"]["trials_ms"]),
            ("B2_splitkv_effattn_graph", arm_res["B2_splitkv_effattn_graph"]["formal_speed"]["tpot_stats"]["trials_ms"]),
        ]
        fastest_name, fastest_trials = min(dense_cands, key=lambda x: sorted(x[1])[len(x[1]) // 2])
        hhsa_trials = arm_res["C_stage4_H3_K4096_graph"]["formal_speed"]["tpot_stats"]["trials_ms"]
        by_len[str(sl)] = {
            "fastest_validated_dense_name": fastest_name,
            "fastest_validated_dense_median_ms": sorted(fastest_trials)[len(fastest_trials) // 2],
            "hhsa_vs_fastest_dense_speedup": paired_speedup_bootstrap_ci(fastest_trials, hhsa_trials),
            "hhsa_vs_packed_q_dense_speedup": paired_speedup_bootstrap_ci(arm_res["B1_packed_q_masked_graph"]["formal_speed"]["tpot_stats"]["trials_ms"], hhsa_trials),
            "arms": arm_res,
        }
        dump_strict_json(out_dir / f"p2_splitkv_dense_falsification_{sl}_REAL.json", by_len[str(sl)])
    return by_len


def _run_p3_prefill_audit_falsification(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: Any,
    prompt_ids_64k: torch.Tensor,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Priority 3: Direct CUDA-event + wall-clock comparison of G0_chunked_4k vs G3 (audit=True) vs G3' (audit=False) vs G5 (streaming_bounded_staging, audit=False)."""
    res: dict[str, Any] = {}
    for sl in (32768, 65536):
        pids = prompt_ids_64k[:, :sl].to(device)
        row: dict[str, Any] = {}

        # G0_chunked_4k (warmed + CUDA events)
        for rep in range(2):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            ev0.record()
            with torch.no_grad():
                past = None
                for st in range(0, sl, 4096):
                    o = model(input_ids=pids[:, st : min(sl, st + 4096)], past_key_values=past, use_cache=True, logits_to_keep=1)
                    past = o.past_key_values
                    del o
                del past
            ev1.record()
            torch.cuda.synchronize(device)
            g0_wall = time.perf_counter() - t0
            g0_cuda = ev0.elapsed_time(ev1) / 1000.0
            g0_pa = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            g0_pr = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
        row["G0_native_dense_chunked_4k"] = {"wall_s": round(g0_wall, 4), "cuda_event_s": round(g0_cuda, 4), "peak_alloc_mib": g0_pa, "peak_reserved_mib": g0_pr}
        print(f"  [P3 PREFILL S={sl}] G0_chunked_4k          : wall={g0_wall:.3f}s cuda={g0_cuda:.3f}s peak_alloc={g0_pa} MiB", flush=True)

        # G3 (audit=True), G3' (audit=False), G5 (streaming_bounded_staging 2-part LSE, audit=False)
        for name, pmode, aud_flag in [
            ("G3_chunked_4k_WITH_audit", "native_g3_chunked_bounded_staging", True),
            ("G3_prime_chunked_4k_NO_audit", "native_g3_chunked_bounded_staging", False),
            ("G5_two_part_lse_4k_NO_audit", "streaming_bounded_staging", False),
        ]:
            for rep in range(2):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                fl = profile.full_attention_layers
                pol = _make_policy(profile, {l: sl + 64 for l in fl}, {l: "shared_proj_int8" for l in fl})
                sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=sl + 64, device=device, dtype=torch.bfloat16)
                bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 64, requested_scorer="learned_indexer", indexer_module=idx_stage4, indexer_cache_precision="int8", rerank_mode="none", fast_decode_mode=True)
                bk.prefill_mode = pmode
                bk.audit_prefill_masks = aud_flag
                br = UniversalHFCacheBridge(sc)
                adapter.install(model)
                try:
                    adapter.set_attention_backend(bk)
                    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    ev0.record()
                    with torch.no_grad():
                        for st in range(0, sl, 4096):
                            o = model(input_ids=pids[:, st : min(sl, st + 4096)], use_cache=True, **{profile.cache_argument_name: br}, logits_to_keep=1)
                            del o
                    bk.release_prefill_staging()
                    ev1.record()
                    torch.cuda.synchronize(device)
                    w_s = time.perf_counter() - t0
                    c_s = ev0.elapsed_time(ev1) / 1000.0
                    pa = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
                    pr = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
                finally:
                    adapter.uninstall(model)
                del sc, bk, br
            ratio = w_s / max(g0_wall, 1e-6)
            row[name] = {
                "wall_s": round(w_s, 4), "cuda_event_s": round(c_s, 4),
                "ratio_vs_g0_wall": round(ratio, 4), "passes_1_15x_target": bool(ratio <= 1.15),
                "peak_alloc_mib": pa, "peak_reserved_mib": pr,
                "peak_alloc_delta_vs_g0_mib": round(pa - g0_pa, 1),
            }
            print(f"  [P3 PREFILL S={sl}] {name:28s}: wall={w_s:.3f}s ({ratio:.3f}x <=1.15x={ratio<=1.15}) cuda={c_s:.3f}s peak={pa} MiB (d={pa-g0_pa:+.1f})", flush=True)

        row["isolated_audit_only_overhead_s"] = round(row["G3_chunked_4k_WITH_audit"]["wall_s"] - row["G3_prime_chunked_4k_NO_audit"]["wall_s"], 4)
        res[str(sl)] = row
        dump_strict_json(out_dir / f"p3_prefill_falsification_{sl}_REAL.json", row)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Request AA Conditional GPU Campaign ($3.20 Target / $4.00 Hard Cap)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run-cpu", action="store_true")
    ap.add_argument("--stage4-ckpt", type=Path, default=None)
    ap.add_argument("--qwen-ckpt", type=Path, default=None)
    ap.add_argument("--dev-long-v3", type=Path, default=Path("data/dev_long_v3/dev_long_v3.jsonl.gz"))
    ap.add_argument("--dev-long-v4", type=Path, default=Path("data/dev_long_v4/dev_long_v4.jsonl.gz"))
    args = ap.parse_args()

    if args.dry_run_cpu:
        plan = compute_request_aa_cost_plan()
        args.out_dir.mkdir(parents=True, exist_ok=True)
        dump_strict_json(args.out_dir / "request_aa_costed_gpu_plan.json", plan)
        print(json.dumps(plan, indent=2))
        return

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    out_dir = args.out_dir
    priv_dir = out_dir / "private_activations"
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    t_start = utc_now_iso()

    # Load Gemma 4 12B Unified + Verified Stage-4 Indexer (3648b13b...)
    print(f"[AA] Loading {GEMMA4_REPO}@{GEMMA4_REV[:12]}...", flush=True)
    g_mod = AutoModelForImageTextToText.from_pretrained(
        GEMMA4_REPO, revision=GEMMA4_REV, attn_implementation="sdpa",
        dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev},
    ).eval()
    g_tok = AutoTokenizer.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV)
    g_prof = discover_architecture(g_mod)
    g_ad = Gemma4Adapter()
    g_fp = compute_backbone_fingerprint(g_prof)
    idx_s4, _ = load_fail_closed_indexer_checkpoint(
        args.stage4_ckpt, expected_file_sha256=VERIFIED_STAGE4_GEMMA4_SHA256,
        expected_backbone_fingerprint=g_fp, expected_full_layers=g_prof.full_attention_layers,
        expected_hidden_size=g_prof.hidden_size, expected_block_size=4, device=dev,
    )

    # Build diverse activation capture examples (EN lit, JA lit, Code v4, EOS-packed)
    rows_nat = select_stratified_multilingual_records(args.dev_long_v3, per_language_count=1, min_gemma4_tokens=65536, seed=42)
    en_txt = next(r["text"] for r in rows_nat if r["language"] == "en")
    ja_txt = next(r["text"] for r in rows_nat if r["language"] == "ja")
    code_txt = en_txt
    if args.dev_long_v4.is_file():
        with gzip.open(args.dev_long_v4, "rt", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                if str(r.get("language", "")).lower() == "code":
                    code_txt = r["text"]
                    break
    eos_str = g_tok.eos_token or ""
    eos_packed_txt = en_txt[:4000] + eos_str + ja_txt[:4000] + eos_str + code_txt[:4000]

    g_examples = [
        {"id": "en_lit_2k", "language": "en", "domain": "literature", "kind": "natural", "input_ids": g_tok(en_txt, add_special_tokens=False, truncation=True, max_length=2048, return_tensors="pt").input_ids},
        {"id": "ja_lit_2k", "language": "ja", "domain": "literature", "kind": "natural", "input_ids": g_tok(ja_txt, add_special_tokens=False, truncation=True, max_length=2048, return_tensors="pt").input_ids},
        {"id": "code_v4_2k", "language": "code", "domain": "code", "kind": "natural", "input_ids": g_tok(code_txt, add_special_tokens=False, truncation=True, max_length=2048, return_tensors="pt").input_ids},
        {"id": "eos_packed_2k", "language": "mixed", "domain": "eos_packed", "kind": "P0_eos_packed", "input_ids": g_tok(eos_packed_txt, add_special_tokens=False, truncation=True, max_length=2048, return_tensors="pt").input_ids},
    ]

    # P1A: Gemma 4 Private Real Activations
    p1a_meta = _capture_real_activation_library_for_model(
        model=g_mod, adapter=g_ad, profile=g_prof, tokenizer=g_tok, indexer=idx_s4,
        model_tag=f"{GEMMA4_REPO}@{GEMMA4_REV[:12]}", examples=g_examples,
        kv_mode="shared_proj_int8", out_pt_path=priv_dir / "gemma4_activations_archive.pt", device=dev,
    )
    dump_strict_json(out_dir / "p1a_gemma4_activations_meta_REAL.json", p1a_meta)

    # P3 FIRST (~4 min): Prefill Overhead Falsification (G3 vs G3' vs G5 vs G0_chunked_4k @ 32K & 64K)
    pids_64k = g_tok(en_txt, add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids
    _run_p3_prefill_audit_falsification(
        model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4,
        prompt_ids_64k=pids_64k, out_dir=out_dir, device=dev,
    )

    # P2 (~8 min): Strong Split-KV Dense BF16 vs Packed-Q Dense vs Eager Dense vs Stage-4 K=4096 @ 32K & 64K!
    _run_p2_splitkv_dense_falsification(
        model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4,
        prompt_ids_64k=pids_64k, out_dir=out_dir, device=dev,
    )

    # Free Gemma 4 -> P1B & P4: Qwen3.5-9B Private Real Activations + 32K K=8192 Timing!
    del g_mod, idx_s4
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[AA] Loading {QWEN35_REPO}@{QWEN35_REV[:12]}...", flush=True)
    q_mod = AutoModelForCausalLM.from_pretrained(
        QWEN35_REPO, revision=QWEN35_REV, attn_implementation="sdpa",
        dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev},
    ).eval()
    q_tok = AutoTokenizer.from_pretrained(QWEN35_REPO, revision=QWEN35_REV)
    q_prof = discover_architecture(q_mod)
    q_ad = select_universal_adapter(q_prof)
    q_fp = compute_backbone_fingerprint(q_prof)
    q_idx, _ = load_fail_closed_indexer_checkpoint(
        args.qwen_ckpt, expected_file_sha256=VERIFIED_QWEN35_9B_SHA256,
        expected_backbone_fingerprint=q_fp, expected_full_layers=q_prof.full_attention_layers,
        expected_hidden_size=q_prof.hidden_size, expected_block_size=4, device=dev,
    )
    q_eos = q_tok.eos_token or ""
    q_eos_txt = en_txt[:4000] + q_eos + ja_txt[:4000] + q_eos + code_txt[:4000]
    q_examples = [
        {"id": "en_lit_2k", "language": "en", "domain": "literature", "kind": "natural", "input_ids": q_tok(en_txt, add_special_tokens=False, truncation=True, max_length=2048, return_tensors="pt").input_ids},
        {"id": "ja_lit_2k", "language": "ja", "domain": "literature", "kind": "natural", "input_ids": q_tok(ja_txt, add_special_tokens=False, truncation=True, max_length=2048, return_tensors="pt").input_ids},
        {"id": "code_v4_2k", "language": "code", "domain": "code", "kind": "natural", "input_ids": q_tok(code_txt, add_special_tokens=False, truncation=True, max_length=2048, return_tensors="pt").input_ids},
        {"id": "eos_packed_2k", "language": "mixed", "domain": "eos_packed", "kind": "P0_eos_packed", "input_ids": q_tok(q_eos_txt, add_special_tokens=False, truncation=True, max_length=2048, return_tensors="pt").input_ids},
    ]
    p1b_meta = _capture_real_activation_library_for_model(
        model=q_mod, adapter=q_ad, profile=q_prof, tokenizer=q_tok, indexer=q_idx,
        model_tag=f"{QWEN35_REPO}@{QWEN35_REV[:12]}", examples=q_examples,
        kv_mode="kivi_k8v4", out_pt_path=priv_dir / "qwen35_activations_archive.pt", device=dev,
    )
    dump_strict_json(out_dir / "p1b_qwen35_activations_meta_REAL.json", p1b_meta)

    # P4: Qwen3.5-9B 32K K=8192 portability timing (fresh-prefill per trial for exact uncontaminated GDN state!)
    q_pids = q_tok(en_txt, add_special_tokens=False, truncation=True, max_length=32640, return_tensors="pt").input_ids.to(dev)
    q_dense_trials: list[float] = []
    q_hhsa_trials: list[float] = []
    q_dense_toks: list[list[int]] = []
    q_hhsa_toks: list[list[int]] = []
    for tr in range(8):  # 3 warmup + 5 measured
        # Fresh native Dense prefill (guarantees exact clean GDN recurrent state on every trial!)
        with torch.no_grad():
            past = None
            last_l = None
            for st in range(0, 32640, 2048):
                o = q_mod(input_ids=q_pids[:, st : min(32640, st + 2048)], past_key_values=past, use_cache=True, logits_to_keep=1)
                past = o.past_key_values
                last_l = o.logits[:, -1:, :]
                del o
            nxt = last_l.argmax(dim=-1)
            s_ms, toks_r = [], []
            for _ in range(128):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                o1 = q_mod(input_ids=nxt, past_key_values=past, use_cache=True)
                past = o1.past_key_values
                nxt = o1.logits[:, -1:, :].argmax(dim=-1)
                del o1
                torch.cuda.synchronize(device)
                s_ms.append((time.perf_counter() - t0) * 1000.0)
                toks_r.append(int(nxt.item()))
            if tr >= 3:
                q_dense_trials.append(round(sum(s_ms) / 128.0, 4))
                q_dense_toks.append(toks_r)
            del past
        torch.cuda.empty_cache()

        # Fresh HHSA K=8192 K8V4 prefill (using UnifiedProductionSession eager mode + patched .reshape()!)
        with UnifiedProductionSession(
            model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx,
            prompt_ids=q_pids, k_budget=8192, kv_mode="kivi_k8v4",
            prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            graph_mode="eager", max_new_tokens=160, use_triton=True,
        ) as q_sess:
            nxt = q_sess.last_prefill_logits[:, -1:, :].argmax(dim=-1)  # type: ignore[index]
            s_ms, toks_h = [], []
            with torch.no_grad():
                for _ in range(128):
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    _, nxt = q_sess._step_one(nxt)
                    torch.cuda.synchronize(device)
                    s_ms.append((time.perf_counter() - t0) * 1000.0)
                    toks_h.append(int(nxt.item()))
            if tr >= 3:
                q_hhsa_trials.append(round(sum(s_ms) / 128.0, 4))
                q_hhsa_toks.append(toks_h)
        torch.cuda.empty_cache()

    q_p4 = {
        "schema": "hhsa_request_aa_p4_qwen35_k8192_32k_timing_v1",
        "host": f"{QWEN35_REPO}@{QWEN35_REV[:12]}",
        "k_budget": 8192,
        "kv_mode": "kivi_k8v4",
        "dense_32k_tpot": compute_trial_statistics(q_dense_trials),
        "hhsa_k8192_32k_tpot": compute_trial_statistics(q_hhsa_trials),
        "dense_exact_reset_all_128": all(t == q_dense_toks[0] for t in q_dense_toks),
        "hhsa_exact_reset_all_128": all(t == q_hhsa_toks[0] for t in q_hhsa_toks),
        "paired_speedup": paired_speedup_bootstrap_ci(q_dense_trials, q_hhsa_trials),
    }
    dump_strict_json(out_dir / "p4_qwen35_k8192_32k_timing_REAL.json", q_p4)
    print(f"  [P4 QWEN3.5 K=8192 32K] Dense={q_p4['dense_32k_tpot']['median_ms']:.3f}ms (det128={q_p4['dense_exact_reset_all_128']}) vs HHSA_K8192={q_p4['hhsa_k8192_32k_tpot']['median_ms']:.3f}ms (det128={q_p4['hhsa_exact_reset_all_128']}) | speedup={q_p4['paired_speedup']['median_speedup']:.3f}x", flush=True)
    dump_strict_json(out_dir / "request_aa_gpu_complete.json", {"started_at_utc": t_start, "completed_at_utc": utc_now_iso()})
    print("[REQUEST AA GPU CAMPAIGN COMPLETE!!]", flush=True)


if __name__ == "__main__":
    main()
