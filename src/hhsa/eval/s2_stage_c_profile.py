"""Stage C (S-2): Zero-CUPTI 15-item separated profiler + Leader/Follower & KIVI diagnostic on Qwen3.5-9B.

Strictly avoids ``torch.profiler`` / NVIDIA CUPTI (which deadlocks on Modal gVisor).
Separates GPU device execution time (``torch.cuda.Event``) from Host wall-clock time
(``time.perf_counter``) to isolate:
  - Main QKV/O Projections vs Indexer Projection
  - Indexer Score & Top-K/Top-C Selection
  - Cache Update & KIVI Quantization/Dequantization (BF16 vs K8V4 vs K4V4)
  - GDN / FLA (fused_recurrent) / causal_conv1d_update execution time
  - Leader ([3,7,15,27]) vs Follower ([11,19,23,31]) search cost
  - Python control / Kernel launch overhead, CPU-GPU sync, and GPU inter-op idle time
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
from transformers import DynamicCache

from hhsa.cache.hybrid_kivi_cache import KiviCacheLayer, make_hybrid_kivi_cache_for_mode
from hhsa.eval.e2e_benchmark import (
    _load_indexer_bank,
    build_sparse_backend,
    cache_forward_kwargs,
    language_model_config,
    synthesize_prompt,
)
from hhsa.eval.phase7_portability import HOSTS
from hhsa.eval.profile_stages import run_profile
from hhsa.training.host_loading import load_host_backbone
from hhsa.utils.device import synchronize


SELECTIVE_G4_MAP: dict[int, int] = {11: 7, 19: 15, 23: 15, 31: 27}
LEADER_LAYERS: tuple[int, ...] = (3, 7, 15, 27)
FOLLOWER_LAYERS: tuple[int, ...] = (11, 19, 23, 31)


def _log(t0: float, msg: str) -> None:
    print(f"[Stage C S-2 +{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


class _DualTimerRecorder:
    """Zero-CUPTI recorder pairing CUDA Events (device ms) with perf_counter (wall ms)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.use_cuda = device.type == "cuda"
        self._events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)
        self._wall_ms: dict[str, float] = defaultdict(float)
        self._calls: dict[str, int] = defaultdict(int)

    def record_scope(self, bucket: str):
        @contextmanager
        def _cm() -> Iterator[None]:
            t0 = time.perf_counter()
            if self.use_cuda:
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                try:
                    yield
                finally:
                    ev_e.record()
                    self._events[bucket].append((ev_s, ev_e))
                    self._wall_ms[bucket] += (time.perf_counter() - t0) * 1000.0
                    self._calls[bucket] += 1
            else:
                try:
                    yield
                finally:
                    self._wall_ms[bucket] += (time.perf_counter() - t0) * 1000.0
                    self._calls[bucket] += 1

        return _cm()

    def finalize(self, divisor: int = 1) -> dict[str, dict[str, float | int]]:
        if self.use_cuda:
            torch.cuda.synchronize(self.device)
        out: dict[str, dict[str, float | int]] = {}
        d = max(1, int(divisor))
        all_keys = sorted(set(self._wall_ms.keys()) | set(self._events.keys()))
        for k in all_keys:
            wall_total = self._wall_ms.get(k, 0.0)
            cuda_total = 0.0
            if self.use_cuda:
                for ev_s, ev_e in self._events.get(k, []):
                    cuda_total += float(ev_s.elapsed_time(ev_e))
            out[k] = {
                "calls_per_step": round(self._calls.get(k, 0) / d, 2),
                "cuda_ms_per_step": round(cuda_total / d, 4),
                "wall_ms_per_step": round(wall_total / d, 4),
            }
        return out


@contextmanager
def _hook_module_forward(mod: torch.nn.Module, bucket: str, rec: _DualTimerRecorder) -> Iterator[None]:
    orig = mod.forward

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        with rec.record_scope(bucket):
            return orig(*args, **kwargs)

    mod.forward = _wrapped  # type: ignore[method-assign]
    try:
        yield
    finally:
        mod.forward = orig  # type: ignore[method-assign]


@contextmanager
def _hook_attr_callable(obj: Any, attr: str, bucket: str, rec: _DualTimerRecorder) -> Iterator[None]:
    if obj is None or not hasattr(obj, attr):
        yield
        return
    orig = getattr(obj, attr)
    if not callable(orig):
        yield
        return

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        with rec.record_scope(bucket):
            return orig(*args, **kwargs)

    setattr(obj, attr, _wrapped)
    try:
        yield
    finally:
        setattr(obj, attr, orig)


@torch.inference_mode()
def _measure_deep_decode_arm(
    model: torch.nn.Module,
    adapter: Any,
    backend: Any | None,
    *,
    arm_name: str,
    kv_cache_mode: str,
    lengths: list[int],
    decode_steps: int,
    device: torch.device,
    t0: float,
) -> dict[str, Any]:
    """Measure unperturbed E2E decode (Wall vs GPU Event) + per-component breakdown."""
    decoder = adapter._decoder(model)
    text_cfg = language_model_config(model.config)
    vocab_size = int(text_cfg.vocab_size)
    cache_arg = HOSTS["qwen35-9b"].cache_argument
    layer_types = list(decoder.config.layer_types)
    full_attn_layers = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    gdn_layers = [i for i, lt in enumerate(layer_types) if lt != "full_attention"]
    gdn_module = inspect.getmodule(type(getattr(decoder.layers[0], "linear_attn", None)))

    arm_results: dict[str, Any] = {
        "arm": arm_name,
        "kv_cache_mode": kv_cache_mode,
        "lengths": {},
    }

    for seq_len in lengths:
        _log(t0, f"Deep decode diagnostic: arm={arm_name}, L={seq_len}")
        gc.collect()
        torch.cuda.empty_cache()
        prompt = synthesize_prompt(seq_len, vocab_size=vocab_size, seed=42, device=device)

        def _make_cache() -> Any:
            if kv_cache_mode == "bf16":
                return DynamicCache(config=model.config)
            return make_hybrid_kivi_cache_for_mode(
                kv_cache_mode,
                model_config=model.config,
                group_size=64,
                recent_window=128,
                sink_tokens=4,
                use_fast_decode_plan=True,
            )

        # --- Pass A: Sync-free unperturbed E2E decode (16 steps) ---
        cache = _make_cache()
        out = model(
            input_ids=prompt,
            use_cache=True,
            logits_to_keep=1,
            **cache_forward_kwargs(cache_arg, cache),
        )
        if getattr(out, cache_arg, None) is not None:
            cache = getattr(out, cache_arg)
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        # 2 warmup decode steps
        for _ in range(2):
            out = model(
                input_ids=tok,
                use_cache=True,
                logits_to_keep=1,
                **cache_forward_kwargs(cache_arg, cache),
            )
            if getattr(out, cache_arg, None) is not None:
                cache = getattr(out, cache_arg)
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        synchronize(device)
        ev_e2e_s = torch.cuda.Event(enable_timing=True)
        ev_e2e_e = torch.cuda.Event(enable_timing=True)
        t_wall0 = time.perf_counter()
        ev_e2e_s.record()
        for _ in range(decode_steps):
            out = model(
                input_ids=tok,
                use_cache=True,
                logits_to_keep=1,
                **cache_forward_kwargs(cache_arg, cache),
            )
            if getattr(out, cache_arg, None) is not None:
                cache = getattr(out, cache_arg)
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ev_e2e_e.record()
        synchronize(device)
        e2e_wall_ms = (time.perf_counter() - t_wall0) * 1000.0 / decode_steps
        e2e_gpu_ms = float(ev_e2e_s.elapsed_time(ev_e2e_e)) / decode_steps

        # --- Pass B: Component-level CUDA Event + Wall-clock breakdown (8 steps) ---
        prof_steps = min(8, decode_steps)
        rec = _DualTimerRecorder(device)
        with ExitStack() as stack:
            # GDN 24 layers + FLA / causal_conv1d
            for lid in gdn_layers:
                gdn_mod = getattr(decoder.layers[lid], "linear_attn", None)
                if gdn_mod is not None:
                    stack.enter_context(_hook_module_forward(gdn_mod, "gdn_linear_attn_total", rec))
            stack.enter_context(
                _hook_attr_callable(gdn_module, "torch_recurrent_gated_delta_rule", "gdn_fla_recurrent", rec)
            )
            stack.enter_context(
                _hook_attr_callable(gdn_module, "causal_conv1d_update", "gdn_causal_conv1d_update", rec)
            )
            # Full-Attention 8 layers split by Leader vs Follower + Main QKV/O Projections
            for lid in full_attn_layers:
                attn = decoder.layers[lid].self_attn
                role_bucket = "leader_full_attn_total" if lid in LEADER_LAYERS else "follower_full_attn_total"
                stack.enter_context(_hook_module_forward(attn, role_bucket, rec))
                for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    if hasattr(attn, pname):
                        stack.enter_context(_hook_module_forward(getattr(attn, pname), "main_qkv_o_proj", rec))
            # FFN across all 32 layers
            for lid in range(len(decoder.layers)):
                mlp = getattr(decoder.layers[lid], "mlp", None)
                if mlp is not None:
                    stack.enter_context(_hook_module_forward(mlp, "ffn_mlp_all_32_layers", rec))
            # Cache update (DynamicCache or HybridKiviDynamicCache)
            if hasattr(cache, "update"):
                stack.enter_context(_hook_attr_callable(cache, "update", "cache_update_all", rec))
            # KIVI quant/dequant & fused sparse attention
            import hhsa.cache.hf_kivi_cache as hf_kivi_mod
            import hhsa.kernels.triton_sparse as triton_sparse_mod

            stack.enter_context(
                _hook_attr_callable(hf_kivi_mod, "triton_kivi_sparse_attention", "kivi_fused_sparse_attn", rec)
            )
            stack.enter_context(
                _hook_attr_callable(triton_sparse_mod, "triton_sparse_attention", "bf16_triton_sparse_attn", rec)
            )
            if kv_cache_mode != "bf16":
                for lid in full_attn_layers:
                    layer_c = cache.layers[lid]
                    if isinstance(layer_c, KiviCacheLayer):
                        stack.enter_context(_hook_attr_callable(layer_c, "update", "kivi_layer_update_quant", rec))
            # HHSA backend sub-components: Indexer projection, score/select, leader vs follower backend call
            if backend is not None:
                bank = getattr(backend, "indexer_bank", None)
                if bank is not None:
                    for lid in full_attn_layers:
                        idx_mod = bank.indexers[str(lid)] if hasattr(bank, "indexers") and str(lid) in bank.indexers else None
                        if idx_mod is not None:
                            stack.enter_context(_hook_module_forward(idx_mod, "indexer_projection", rec))
                # Wrap backend.forward or __call__ split by leader vs follower
                orig_be_call = backend.__call__

                def _be_wrapped(*b_args: Any, **b_kwargs: Any) -> Any:
                    lid_arg = b_kwargs.get("layer_idx", b_args[0] if b_args else None)
                    b_bucket = (
                        "hhsa_backend_leader"
                        if isinstance(lid_arg, int) and lid_arg in LEADER_LAYERS
                        else "hhsa_backend_follower"
                    )
                    with rec.record_scope(b_bucket):
                        return orig_be_call(*b_args, **b_kwargs)

                backend.__call__ = _be_wrapped
                stack.callback(setattr, backend, "__call__", orig_be_call)

            synchronize(device)
            t_inst0 = time.perf_counter()
            for _ in range(prof_steps):
                out = model(
                    input_ids=tok,
                    use_cache=True,
                    logits_to_keep=1,
                    **cache_forward_kwargs(cache_arg, cache),
                )
                if getattr(out, cache_arg, None) is not None:
                    cache = getattr(out, cache_arg)
                tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            synchronize(device)
            inst_wall_ms = (time.perf_counter() - t_inst0) * 1000.0 / prof_steps

        comp = rec.finalize(divisor=prof_steps)

        # Derive GPU inter-op idle & host launch/sync overhead cleanly
        sum_major_cuda_ms = (
            comp.get("gdn_linear_attn_total", {}).get("cuda_ms_per_step", 0.0)
            + comp.get("leader_full_attn_total", {}).get("cuda_ms_per_step", 0.0)
            + comp.get("follower_full_attn_total", {}).get("cuda_ms_per_step", 0.0)
            + comp.get("ffn_mlp_all_32_layers", {}).get("cuda_ms_per_step", 0.0)
        )
        leader_cuda = comp.get("leader_full_attn_total", {}).get("cuda_ms_per_step", 0.0)
        follower_cuda = comp.get("follower_full_attn_total", {}).get("cuda_ms_per_step", 0.0)
        leader_be_cuda = comp.get("hhsa_backend_leader", {}).get("cuda_ms_per_step", 0.0)
        follower_be_cuda = comp.get("hhsa_backend_follower", {}).get("cuda_ms_per_step", 0.0)

        arm_results["lengths"][str(seq_len)] = {
            "unperturbed_e2e": {
                "wall_ms_per_tok": round(e2e_wall_ms, 4),
                "gpu_event_ms_per_tok": round(e2e_gpu_ms, 4),
                "host_sync_and_launch_gap_ms_per_tok": round(max(0.0, e2e_wall_ms - e2e_gpu_ms), 4),
                "decode_tok_s": round(1000.0 / max(1e-6, e2e_wall_ms), 2),
            },
            "instrumented_wall_ms_per_tok": round(inst_wall_ms, 4),
            "sum_major_layers_cuda_ms_per_tok": round(sum_major_cuda_ms, 4),
            "estimated_gpu_idle_plus_lmhead_norm_ms_per_tok": round(
                max(0.0, e2e_wall_ms - sum_major_cuda_ms), 4
            ),
            "leader_vs_follower_summary": {
                "leader_4_layers_attn_cuda_ms": round(leader_cuda, 4),
                "leader_per_layer_attn_cuda_ms": round(leader_cuda / 4.0, 4),
                "follower_4_layers_attn_cuda_ms": round(follower_cuda, 4),
                "follower_per_layer_attn_cuda_ms": round(follower_cuda / 4.0, 4),
                "leader_4_layers_hhsa_backend_cuda_ms": round(leader_be_cuda, 4),
                "follower_4_layers_hhsa_backend_cuda_ms": round(follower_be_cuda, 4),
                "leader_to_follower_backend_ratio": (
                    round(leader_be_cuda / follower_be_cuda, 3) if follower_be_cuda > 1e-6 else None
                ),
            },
            "components": comp,
        }
        del cache, out, prompt
        gc.collect()
        torch.cuda.empty_cache()

    return arm_results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/vol/models"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/vol/checkpoints/runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt"),
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    parser.add_argument("--decode-steps", type=int, default=16)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.perf_counter()

    # Part 1: Canonical 15-item separated profiler (Dense BF16 vs HHSA BF16 at 2K..16K)
    _log(t0, f"Part 1: Running canonical 15-item profile_stages on Qwen3.5-9B lengths={args.lengths}")
    stage15_path = args.out_dir / "s2_qwen35_9b_profile_stages_15.json"
    stage15_report = run_profile(
        out=stage15_path,
        lengths=args.lengths,
        decode_steps=4,
        warmup=1,
        repeats=3,
        mode="phase5",
        checkpoint=args.checkpoint,
        host="qwen35-9b",
        model_root=args.model_root,
        device=device,
        dtype=torch.bfloat16,
        seed=42,
        follower_mode="reuse",
        follower_to_leader=SELECTIVE_G4_MAP,
        fast_runtime=True,
        strict_validation=True,
        prefill_mode="dense_sdpa",
        indexer_dtype="bfloat16",
        skip_dense_mask=True,
    )
    _log(t0, "Part 1 complete; starting Part 2 deep decode diagnostic (BF16 + K8V4 + K4V4 + Leader/Follower)")

    # Part 2: Deep Decode Diagnostic across Dense BF16, HHSA BF16, HHSA KIVI K8V4, HHSA KIVI K4V4
    backbone = load_host_backbone(
        host_key="qwen35-9b",
        model_repo=HOSTS["qwen35-9b"].repo,
        model_rev=HOSTS["qwen35-9b"].revision,
        model_root=args.model_root,
        device=device,
        dtype=torch.bfloat16,
        query_chunk_size=256,
        attn_implementation="sdpa",
    )
    model = backbone.model.to(device).eval()
    adapter = backbone.adapter

    deep_arms: dict[str, Any] = {}
    deep_arms["dense_bf16"] = _measure_deep_decode_arm(
        model,
        adapter,
        None,
        arm_name="dense_bf16",
        kv_cache_mode="bf16",
        lengths=args.lengths,
        decode_steps=args.decode_steps,
        device=device,
        t0=t0,
    )

    adapter.install(model)
    try:
        bank, _ = _load_indexer_bank(
            args.checkpoint,
            adapter,
            model,
            device=device,
            block_size=4,
            seed=42,
            indexer_dtype=torch.bfloat16,
        )
        backend = build_sparse_backend(
            "phase5",
            bank,
            core_kernel="triton",
            token_budget=512,
            candidate_budget=2048,
            group_size=4,
            follower_mode="reuse",
            follower_to_leader=SELECTIVE_G4_MAP,
            mandatory_sink_blocks=1,
            fast_runtime=True,
            strict_validation=True,
            prefill_mode="dense_sdpa",
        )
        adapter.set_attention_backend(backend)
        for arm_name, kv_mode in (
            ("hhsa_bf16", "bf16"),
            ("hhsa_kivi_k8v4", "kivi_k8v4"),
            ("hhsa_kivi_k4v4", "kivi_k4v4"),
        ):
            deep_arms[arm_name] = _measure_deep_decode_arm(
                model,
                adapter,
                backend,
                arm_name=arm_name,
                kv_cache_mode=kv_mode,
                lengths=args.lengths,
                decode_steps=args.decode_steps,
                device=device,
                t0=t0,
            )
    finally:
        adapter.uninstall(model)

    summary = {
        "schema_version": "1.0",
        "host": "qwen35-9b",
        "lengths": args.lengths,
        "decode_steps": args.decode_steps,
        "timing_method": "cuda_event_and_wall_clock_zero_cupti",
        "stage15_profile_path": str(stage15_path.name),
        "stage15_summary": stage15_report.get("arms", {}),
        "deep_decode_arms": deep_arms,
    }
    out_path = args.out_dir / "s2_stage_c_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _log(t0, f"Stage C S-2 complete! Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
