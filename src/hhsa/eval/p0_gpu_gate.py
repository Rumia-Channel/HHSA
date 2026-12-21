"""P0 Executable GPU Correctness & Dispatch Gate (9 independent checks -> `p0_gate_report.json`).

Independent checks (NEVER marks unexecuted checks as passed):
  1. cuda_graph_capture_and_replay_parity  (CUDA-only; marked `not_executed_requires_cuda` on CPU)
  2. multi_replay_state_consistency        (CUDA-only multi-replay + snapshot/restore state integrity)
  3. kivi_k8v4_reference_parity            (HybridKiviStaticCache K8V4 prefill/decode vs FP32 ref)
  4. splitk_4_8_16_32_numerical_parity     (Split-K R in {4, 8, 16, 32} vs single-pass FP32 ref)
  5. int8_selection_numerical_correctness  (INT8 vs FP32 Jaccard + Triton TC launch check on CUDA)
  6. zero_silent_fallbacks                 (StaticFusedSparseBackend dispatch_counts audit)
  7. zero_bf16_leader_dual_retention       (bf16_leader_calls==0, no INT8 leader BF16 block cache, KIVI keys/values is None)
  8. cache_length_position_and_memory      (D512 packed INT4 graph-safe append + capacity guard + resident bytes)
  9. nan_inf_detection                     (all outputs finite + zero/subnormal FP16 KIVI scale stress)

Under `--mode gpu`: requires CUDA AND 9/9 checks == "passed" (sets `gpu_verified=True`).
Under `--mode cpu-self-check`: executes CPU-runnable checks (7/9), leaves CUDA checks
explicitly `"not_executed_requires_cuda"`, and sets `gpu_verified=False`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from hhsa.cache.hybrid_kivi_static_cache import make_hybrid_kivi_static_cache_for_mode
from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval.graph_state_snapshot import restore_obj, snapshot_obj
from hhsa.kernels.triton_d512_kivi_shared_kv import KiviSharedKVConfig, KiviSharedProjectionKVCache
from hhsa.kernels.triton_int8_indexer_selection import StaticPrePaddedInt8KeyCache, fused_int8_tc_indexer_select
from hhsa.kernels.triton_kivi_static_graph import (
    allocate_kivi_splitk_workspace,
    triton_kivi_static_sparse_attention,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run 9-check P0 GPU correctness & dispatch gate -> p0_gate_report.json.")
    p.add_argument("--out-json", type=Path, required=True, help="Output report JSON path (e.g. p0_gate_report.json)")
    p.add_argument("--mode", choices=["gpu", "cpu-self-check"], default="gpu")
    return p


def _fp32_exact_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    d = q.shape[-1]
    logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(d)
    p = F.softmax(logits, dim=-1)
    return torch.matmul(p, v.float())


def _splitk_lse_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_splits: int) -> torch.Tensor:
    """Reference online-softmax Split-K reduction across `num_splits` partitions."""
    d = q.shape[-1]
    s = k.shape[-2]
    chunks = torch.chunk(torch.arange(s, device=q.device), min(num_splits, max(1, s)))
    part_o, part_lse = [], []
    qf, kf, vf = q.float(), k.float(), v.float()
    for ch in chunks:
        lg = torch.matmul(qf, kf[..., ch, :].transpose(-2, -1)) / math.sqrt(d)
        m = lg.amax(dim=-1, keepdim=True)
        ex = torch.exp(lg - m)
        l = ex.sum(dim=-1, keepdim=True)
        part_lse.append(m + torch.log(l.clamp_min(1e-30)))
        part_o.append(torch.matmul(ex / l.clamp_min(1e-30), vf[..., ch, :]))
    lses = torch.stack(part_lse, dim=0)
    outs = torch.stack(part_o, dim=0)
    w = torch.exp(lses - lses.amax(dim=0, keepdim=True))
    w = w / w.sum(dim=0, keepdim=True).clamp_min(1e-30)
    return (w * outs).sum(dim=0)


def run_p0_gate(out_json: Path, *, mode: str = "gpu") -> dict[str, Any]:
    if mode == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("P0 GPU gate requires CUDA (`--mode gpu` refuses to pass on CPU)")
    is_gpu = bool(mode == "gpu")
    device = torch.device("cuda" if is_gpu else "cpu")
    dtype = torch.bfloat16 if is_gpu else torch.float32
    torch.manual_seed(20261221)

    checks: dict[str, dict[str, Any]] = {}
    finite_tensors: list[torch.Tensor] = []

    # ------------------------------------------------------------------
    # Check 3: KIVI K8V4 reference parity + zero dual retention base setup
    # ------------------------------------------------------------------
    from transformers import Qwen3Config

    dummy_cfg = Qwen3Config(
        num_hidden_layers=2,
        num_key_value_heads=4,
        num_attention_heads=16,
        head_dim=64,
        hidden_size=1024,
        intermediate_size=2048,
        vocab_size=256,
        layer_types=["full_attention", "full_attention"],
    )
    kivi_cache = make_hybrid_kivi_static_cache_for_mode(
        "kivi_k8v4",
        model_config=dummy_cfg,
        max_cache_len=256,
        group_size=64,
        recent_window=32,
        sink_tokens=4,
    )
    B, H_kv, H_q, S_pre, D_k = 1, 4, 16, 160, 64
    k_pre = torch.randn(B, H_kv, S_pre, D_k, device=device, dtype=dtype)
    v_pre = torch.randn(B, H_kv, S_pre, D_k, device=device, dtype=dtype)
    kivi_cache.update(k_pre, v_pre, layer_idx=0, cache_kwargs={"cache_position": torch.arange(S_pre, device=device)})
    kivi_cache.update(k_pre, v_pre, layer_idx=1, cache_kwargs={"cache_position": torch.arange(S_pre, device=device)})
    # Append 8 decode tokens incrementally
    k_dec = torch.randn(B, H_kv, 8, D_k, device=device, dtype=dtype)
    v_dec = torch.randn(B, H_kv, 8, D_k, device=device, dtype=dtype)
    for t in range(8):
        cp = torch.tensor([S_pre + t], device=device, dtype=torch.long)
        kivi_cache.update(k_dec[:, :, t : t + 1, :], v_dec[:, :, t : t + 1, :], layer_idx=0, cache_kwargs={"cache_position": cp})
        kivi_cache.update(k_dec[:, :, t : t + 1, :], v_dec[:, :, t : t + 1, :], layer_idx=1, cache_kwargs={"cache_position": cp})
    k_all_ref = torch.cat([k_pre, k_dec], dim=2).float()
    v_all_ref = torch.cat([v_pre, v_dec], dim=2).float()
    kivi_layer0 = kivi_cache.layers[0]
    q_test = torch.randn(B, H_q, 1, D_k, device=device, dtype=dtype)
    n_rep = H_q // H_kv
    k_rep = k_all_ref.repeat_interleave(n_rep, dim=1)
    v_rep = v_all_ref.repeat_interleave(n_rep, dim=1)
    out_ref = _fp32_exact_attn(q_test, k_rep, v_rep)
    slots_all = torch.arange(S_pre + 8, device=device, dtype=torch.int32).view(1, 1, -1)
    scaling = 1.0 / math.sqrt(D_k)
    out_kivi_single = triton_kivi_static_sparse_attention(
        q_test, kivi_layer0, slots_all, scaling=scaling, num_splits=1
    )
    finite_tensors.extend([out_ref, out_kivi_single])
    kivi_rel_l2 = float(((out_kivi_single.float() - out_ref).norm() / out_ref.norm().clamp_min(1e-6)).item())
    kivi_len_ok = int(kivi_cache.get_seq_length(0)) == S_pre + 8
    checks["kivi_k8v4_reference_parity"] = {
        "status": "passed" if (math.isfinite(kivi_rel_l2) and kivi_rel_l2 < 0.25 and kivi_len_ok) else "failed",
        "rel_l2_vs_fp32": round(kivi_rel_l2, 6),
        "seq_len": int(kivi_cache.get_seq_length(0)),
        "expected_seq_len": S_pre + 8,
    }

    # ------------------------------------------------------------------
    # Check 4: Split-K 4 / 8 / 16 / 32 numerical parity (ACTUAL production kernel!)
    # ------------------------------------------------------------------
    splitk_errs: dict[str, float] = {}
    splitk_ok = True
    for R in (4, 8, 16, 32):
        ws = allocate_kivi_splitk_workspace(num_q_heads=H_q, num_splits=R, head_dim=D_k, device=device)
        out_r = triton_kivi_static_sparse_attention(
            q_test, kivi_layer0, slots_all, scaling=scaling, num_splits=R, splitk_workspace=ws
        )
        finite_tensors.append(out_r)
        rel = float(((out_r.float() - out_kivi_single.float()).norm() / out_kivi_single.float().norm().clamp_min(1e-6)).item())
        splitk_errs[str(R)] = round(rel, 7)
        tol = 5e-3 if is_gpu else 1e-4
        if not math.isfinite(rel) or rel > tol:
            splitk_ok = False
    checks["splitk_4_8_16_32_numerical_parity"] = {
        "status": "passed" if splitk_ok else "failed",
        "backend": "triton_kivi_static_cuda" if is_gpu else "triton_kivi_static_cpu_ref",
        "rel_l2_by_splits": splitk_errs,
    }

    # ------------------------------------------------------------------
    # Check 5, 6, 7: INT8 selection correctness + zero silent fallbacks + zero BF16 leader dual retention
    # ------------------------------------------------------------------
    icache = StaticPrePaddedInt8KeyCache(max_blocks=32, h_idx=4, d_idx=32, token_budget=24, device=device)
    k_blks_f = torch.randn(32, 32, device=device, dtype=torch.float32)
    icache.prefill_from_float(k_blks_f)
    q_idx = torch.randn(4, 32, device=device, dtype=torch.float32)
    w_idx = torch.ones(4, device=device, dtype=torch.float32)
    sel_out, rspec = fused_int8_tc_indexer_select(
        q_idx=q_idx, w_idx=w_idx, k_i8=None, k_scale=None,
        q_pos_buf=torch.tensor([127], device=device, dtype=torch.long),
        k_blocks=6, c_blocks=10, token_budget=24, block_size=4,
        mandatory_sink_blocks=1,
        pre_padded_cache=icache, use_triton=True,
    )
    # Exact FP32 reference: mandatory sink block 0 + top-5 non-sink completed blocks in [1..30]
    ref_scores = F.relu(torch.matmul(q_idx, k_blks_f[:31].T)).sum(dim=0)
    ref_scores[0] = float("inf")
    ref_top6 = set(torch.topk(ref_scores, k=6).indices.tolist())
    got_blks = set(int(x) for x in sel_out.sel_block_slots.reshape(-1).tolist() if int(x) >= 0)
    jaccard_int8 = float(len(got_blks & ref_top6)) / float(max(1, len(got_blks | ref_top6)))
    triton_ok = bool(rspec.used_triton_kernel) if is_gpu else (rspec.fallback_reason == "non_cuda_device")
    checks["int8_selection_numerical_correctness"] = {
        "status": "passed" if (jaccard_int8 >= 0.80 and triton_ok) else "failed",
        "jaccard_vs_fp32": round(jaccard_int8, 4),
        "used_triton_kernel": bool(rspec.used_triton_kernel),
        "fallback_reason": rspec.fallback_reason,
    }

    # Build real StaticFusedSparseBackend with use_int8_indexer=True and inspect runtime_audit!
    idx_cfg = IndexerConfig(num_q_heads=4, num_k_heads=1, head_dim=32, block_size=4)
    bank = IndexerBank(hidden_size=64, num_layers=2, config=idx_cfg, sparse_layers=[0, 1]).to(device=device, dtype=dtype)
    backend = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=[0, 1],
        follower_to_leader={1: 0},
        max_cache_len=256,
        token_budget=16,
        candidate_budget=32,
        dtype=dtype,
        device=device,
        use_int8_indexer=True,
        num_q_heads=4,
        head_dim=64,
    )
    audit = backend.runtime_audit(cache=kivi_cache)
    counts = audit.get("dispatch_counts") or {}
    dual_int8 = list(audit.get("bf16_indexer_dual_retention_int8_leaders") or [])
    kivi_zero_dual = all(
        getattr(kivi_cache.layers[l], "keys", None) is None and getattr(kivi_cache.layers[l], "values", None) is None
        for l in (0, 1)
    )
    checks["zero_silent_fallbacks"] = {
        "status": "passed" if int(counts.get("silent_fallbacks", 0)) == 0 else "failed",
        "silent_fallbacks": int(counts.get("silent_fallbacks", 0)),
    }
    checks["zero_bf16_leader_dual_retention"] = {
        "status": "passed" if (int(counts.get("bf16_leader_calls", 0)) == 0 and not dual_int8 and kivi_zero_dual) else "failed",
        "bf16_leader_calls": int(counts.get("bf16_leader_calls", 0)),
        "bf16_indexer_dual_retention_int8_leaders": dual_int8,
        "kivi_zero_bf16_keys_values": kivi_zero_dual,
    }

    # ------------------------------------------------------------------
    # Check 8: Cache length, position, and memory correctness (D512 + capacity guard + resident bytes)
    # ------------------------------------------------------------------
    d512_cfg = KiviSharedKVConfig(head_dim=512, h_kv=1, sink_tokens=4, recent_window=8, group_size=4, bits=4)
    p_full = torch.randn(1, 1, 29, 512, device=device, dtype=dtype)
    c_ref = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=32, config=d512_cfg, device=device, dtype=dtype)
    c_ref.prefill_from_shared_proj(p_full)
    c_inc = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=32, config=d512_cfg, device=device, dtype=dtype)
    for t in range(29):
        c_inc.append_shared_proj_token_graph_safe(p_full[:, :, t : t + 1, :])
    tot_len, q_len = c_inc.sync_host_lengths()
    d512_exact = bool(
        tot_len == 29 and q_len == c_ref.quant_len
        and torch.equal(c_ref.sink_p, c_inc.sink_p)
        and torch.equal(c_ref.quant_p_q, c_inc.quant_p_q)
        and torch.allclose(c_ref.quant_p_scale, c_inc.quant_p_scale, atol=0.0, rtol=0.0)
    )
    res_bytes = c_inc.allocated_resident_bytes()["allocated_total_resident_bytes"]
    log_bytes = c_inc.memory_bytes()["shared_proj_kivi_bytes"]
    # Verify eager capacity guard triggers past max_seq_len=32
    cap_guard_ok = False
    for _ in range(3):
        c_inc.append_shared_proj_token_graph_safe(p_full[:, :, :1, :])
    try:
        c_inc.append_shared_proj_token_graph_safe(p_full[:, :, :1, :])
    except IndexError:
        cap_guard_ok = True
    checks["cache_length_position_and_memory"] = {
        "status": "passed" if (d512_exact and cap_guard_ok and res_bytes >= log_bytes > 0) else "failed",
        "d512_graph_safe_parity": d512_exact,
        "capacity_guard_raised": cap_guard_ok,
        "allocated_resident_bytes": res_bytes,
        "logical_active_bytes": log_bytes,
    }

    # ------------------------------------------------------------------
    # Check 1 & 2: Actual CUDA Graph capture/replay parity & multi-replay state consistency
    # ------------------------------------------------------------------
    if not is_gpu:
        checks["cuda_graph_capture_and_replay_parity"] = {"status": "not_executed_requires_cuda"}
        checks["multi_replay_state_consistency"] = {"status": "not_executed_requires_cuda"}
    else:
        # Real CUDA Graph capture + replay parity + snapshot/restore multi-replay state consistency!
        d_g = 512
        g_cache = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=64, config=d512_cfg, device=device, dtype=torch.bfloat16)
        g_cache.prefill_from_shared_proj(p_full)
        static_tok = torch.randn(1, 1, 1, d_g, device=device, dtype=torch.bfloat16)
        static_out = torch.empty((1, 1, 1, d_g), device=device, dtype=torch.bfloat16)

        snap_pre = snapshot_obj(g_cache)
        # Eager reference of 1 step
        g_cache.append_shared_proj_token_graph_safe(static_tok)
        eager_total = int(g_cache.total_len_buf.item())
        eager_ring = g_cache.ring_p.clone()
        restore_obj(g_cache, snap_pre)

        # Warmup + rollback + capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            g_cache.append_shared_proj_token_graph_safe(static_tok)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        restore_obj(g_cache, snap_pre)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            g_cache.append_shared_proj_token_graph_safe(static_tok)
            static_out.copy_(static_tok)
        torch.cuda.synchronize()
        restore_obj(g_cache, snap_pre)

        # Replay 1 vs Eager
        graph.replay()
        torch.cuda.synchronize()
        cap_parity_ok = bool(int(g_cache.total_len_buf.item()) == eager_total and torch.equal(g_cache.ring_p, eager_ring))
        checks["cuda_graph_capture_and_replay_parity"] = {
            "status": "passed" if cap_parity_ok else "failed",
            "eager_total_len": eager_total,
            "replay1_total_len": int(g_cache.total_len_buf.item()),
        }

        # Multi-replay (3 more replays -> total_len + 3) + restore rollback back to exact pre-capture state!
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        after_4_replays = int(g_cache.total_len_buf.item())
        restore_obj(g_cache, snap_pre)
        restored_len = int(g_cache.total_len_buf.item())

        # ALSO verify CUDA Graph capture + replay parity on production KIVI K8V4 Split-K16 + INT8 Indexer!
        kivi_snap = snapshot_obj(kivi_cache)
        q_g = q_test.clone()
        slots_g = slots_all.clone()
        ws_g = allocate_kivi_splitk_workspace(num_q_heads=H_q, num_splits=16, head_dim=D_k, device=device)
        out_kivi_eager = triton_kivi_static_sparse_attention(
            q_g, kivi_layer0, slots_g, scaling=scaling, num_splits=16, splitk_workspace=ws_g
        ).clone()
        out_kivi_graph = torch.empty_like(out_kivi_eager)
        with torch.cuda.stream(s):
            triton_kivi_static_sparse_attention(
                q_g, kivi_layer0, slots_g, scaling=scaling, num_splits=16, splitk_workspace=ws_g, out=out_kivi_graph
            )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g_kivi = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_kivi, stream=s):
            triton_kivi_static_sparse_attention(
                q_g, kivi_layer0, slots_g, scaling=scaling, num_splits=16, splitk_workspace=ws_g, out=out_kivi_graph
            )
        torch.cuda.synchronize()
        out_kivi_graph.zero_()
        g_kivi.replay()
        torch.cuda.synchronize()
        kivi_graph_err = float(((out_kivi_graph.float() - out_kivi_eager.float()).norm() / out_kivi_eager.float().norm().clamp_min(1e-6)).item())
        kivi_graph_ok = bool(math.isfinite(kivi_graph_err) and kivi_graph_err < 1e-4)
        restore_obj(kivi_cache, kivi_snap)
        checks["cuda_graph_capture_and_replay_parity"] = {
            "status": "passed" if (cap_parity_ok and kivi_graph_ok) else "failed",
            "eager_total_len": eager_total,
            "replay1_total_len": eager_total if cap_parity_ok else -1,
            "kivi_splitk16_graph_vs_eager_rel_l2": round(kivi_graph_err, 8),
        }
        multi_ok = bool(after_4_replays == 29 + 4 and restored_len == 29 and kivi_graph_ok)
        checks["multi_replay_state_consistency"] = {
            "status": "passed" if multi_ok else "failed",
            "after_4_replays_total_len": after_4_replays,
            "restored_total_len": restored_len,
            "kivi_state_restored_seq_len": int(kivi_cache.get_seq_length(0)),
        }

    # ------------------------------------------------------------------
    # Check 9: Strict NaN / Inf detection (incl. zero & 1e-10 subnormal KIVI stress)
    # ------------------------------------------------------------------
    zero_cache = make_hybrid_kivi_static_cache_for_mode(
        "kivi_k8v4", model_config=dummy_cfg, max_cache_len=128, group_size=64, recent_window=16, sink_tokens=4
    )
    zk = torch.zeros(1, 4, 80, 64, device=device, dtype=dtype)
    zv = torch.full((1, 4, 80, 64), 1e-10, device=device, dtype=dtype)
    zero_cache.update(zk, zv, layer_idx=0, cache_kwargs={"cache_position": torch.arange(80, device=device)})
    all_finite = all(bool(torch.isfinite(t).all().item()) for t in finite_tensors)
    z_layer = zero_cache.layers[0]
    for attr in ("k_scale", "k_zero", "v_scale", "v_zero"):
        buf = getattr(z_layer, attr, None)
        if isinstance(buf, torch.Tensor) and buf.numel() > 0:
            if not bool(torch.isfinite(buf).all().item()):
                all_finite = False
    checks["nan_inf_detection"] = {
        "status": "passed" if all_finite else "failed",
        "checked_tensors": len(finite_tensors),
        "zero_subnormal_kivi_finite": all_finite,
    }

    n_total = len(checks)
    n_passed = sum(1 for v in checks.values() if v["status"] == "passed")
    n_failed = sum(1 for v in checks.values() if v["status"] == "failed")
    n_unexecuted = sum(1 for v in checks.values() if v["status"] == "not_executed_requires_cuda")
    # Strict: GPU mode requires ALL 9/9 checks passed (0 failed, 0 unexecuted)!
    all_passed_gpu = bool(is_gpu and n_passed == n_total and n_failed == 0 and n_unexecuted == 0)
    cpu_checks_ok = bool((not is_gpu) and n_failed == 0 and n_passed == (n_total - n_unexecuted))

    report = {
        "schema": "hhsa_p0_gate_report_v2",
        "mode": mode,
        "device": str(device),
        "gpu_verified": all_passed_gpu,
        "passed": all_passed_gpu if is_gpu else cpu_checks_ok,
        "counts": {"total": n_total, "passed": n_passed, "failed": n_failed, "not_executed_requires_cuda": n_unexecuted},
        "checks": checks,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if is_gpu and not all_passed_gpu:
        raise RuntimeError(f"P0 GPU gate FAILED ({n_passed}/{n_total} passed, {n_failed} failed, {n_unexecuted} unexecuted): {report}")
    if (not is_gpu) and n_failed > 0:
        raise RuntimeError(f"P0 CPU self-check FAILED: {report}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_p0_gate(args.out_json, mode=args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
