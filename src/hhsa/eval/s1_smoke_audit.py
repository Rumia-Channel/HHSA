"""S-1 Qwen3.5-9B BF16 smoke test with full Backbone integration, VRAM, and non-destruction audit.

Runs on Modal A100-80GB:
  1. Verifies pinned Qwen/Qwen3.5-9B-Base load, Model/Indexer load times, VRAM deltas,
     8 Full-Attention vs 24 GDN layer separation, projection shapes, Partial RoPE,
     native causal-conv1d / FLA dispatch, selective_g4 follower_to_leader={11:7,19:15,23:15,31:27},
     zero NaN/Inf across prefill + 32-token decode, and bit-exact Backbone non-destruction.
  2. Executes the canonical salvaged `hhsa.eval.e2e_benchmark.run_e2e_benchmark` (2K/4K,
     gen=32, warmup=1, repeats=2, Dense SDPA vs HHSA Triton BF16) and enforces that every
     arm and length completes with status == 'ok'.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import DynamicCache
from transformers.cache_utils import LinearAttentionLayer
from transformers.utils.import_utils import is_flash_linear_attention_available

from hhsa.cache.hybrid_kivi_cache import (
    HybridKiviDynamicCache,
    KiviCacheLayer,
    make_hybrid_kivi_cache_for_mode,
)
from hhsa.eval.e2e_benchmark import (
    DENSE_ARM,
    TRITON_ARM,
    _load_indexer_bank,
    build_sparse_backend,
    cache_forward_kwargs,
    language_model_config,
    run_e2e_benchmark,
    synthesize_prompt,
)
from hhsa.eval.phase7_portability import HOSTS
from hhsa.training.host_loading import load_host_backbone
from hhsa.utils.device import synchronize


SELECTIVE_G4_MAP: dict[int, int] = {11: 7, 19: 15, 23: 15, 31: 27}


def _backbone_fingerprint(model: torch.nn.Module) -> dict[str, Any]:
    """Deterministic SHA-256 over representative 34 tensors (fast sampling check)."""
    h = hashlib.sha256()
    checked: list[str] = []
    total_params = 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        if any(
            tok in name
            for tok in (
                "embed_tokens.weight",
                "layers.0.",
                "layers.3.self_attn.",
                "layers.15.self_attn.",
                "layers.31.self_attn.",
                "lm_head.weight",
            )
        ):
            t_cpu = param.detach().to("cpu", dtype=torch.float32).contiguous()
            h.update(name.encode("utf-8"))
            h.update(t_cpu.numpy().tobytes())
            checked.append(name)
    return {
        "sha256": h.hexdigest(),
        "scope": "representative_34_tensors_sampling",
        "total_params": int(total_params),
        "fingerprinted_tensors": len(checked),
    }


def _backbone_full_sha256(model: torch.nn.Module) -> dict[str, Any]:
    """Full Backbone parameter SHA-256 over every parameter tensor (AGENTS.md preservation check)."""
    h = hashlib.sha256()
    tensor_count = 0
    total_params = 0
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        total_params += param.numel()
        tensor_count += 1
        t_cpu = param.detach().to("cpu").contiguous().view(torch.uint8)
        h.update(name.encode("utf-8"))
        h.update(str(tuple(param.shape)).encode("utf-8"))
        h.update(str(param.dtype).encode("utf-8"))
        h.update(memoryview(t_cpu.numpy()))
    return {
        "sha256": h.hexdigest(),
        "scope": "full_backbone_all_parameters",
        "total_params": int(total_params),
        "hashed_tensors": int(tensor_count),
    }


def _inspect_kernel_wrapper(fn: Any) -> dict[str, Any]:
    """Inspect a `@use_kernel_func_from_hub_with_fallback` wrapped callable's closure."""
    if fn is None:
        return {"present": False, "resolved_external": False, "implementation": None}
    cur = fn
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        closure = getattr(cur, "__closure__", None)
        code = getattr(cur, "__code__", None)
        if closure and code and code.co_freevars:
            free_map = {
                name: cell.cell_contents
                for name, cell in zip(code.co_freevars, closure)
            }
            if "is_new_implementation" in free_map and "implementation" in free_map:
                impl = free_map["implementation"]
                impl_name = (
                    f"{getattr(impl, '__module__', '?')}.{getattr(impl, '__qualname__', getattr(impl, '__name__', repr(impl)))}"
                    if impl is not None
                    else None
                )
                return {
                    "present": True,
                    "resolved_external": bool(free_map["is_new_implementation"]),
                    "implementation": impl_name,
                }
        cur = getattr(cur, "__wrapped__", None)
    return {
        "present": True,
        "resolved_external": False,
        "implementation": f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', repr(fn))}",
    }


def _inspect_native_gdn_fast_path(decoder: torch.nn.Module) -> dict[str, Any]:
    """Inspect Qwen3.5 GDN native causal-conv1d & FLA dispatch across all 7 states (transformers 5.24+)."""
    import transformers

    fla_installed = importlib.util.find_spec("fla") is not None
    fla_version: str | None = None
    fla_import_ok = False
    fla_import_error: str | None = None
    if fla_installed:
        try:
            import fla  # type: ignore[import-not-found]
            fla_version = str(getattr(fla, "__version__", "unknown"))
            fla_import_ok = True
        except Exception as exc:
            fla_import_error = f"{type(exc).__name__}: {exc}"

    conv1d_installed = importlib.util.find_spec("causal_conv1d") is not None
    conv1d_version: str | None = None
    if conv1d_installed:
        try:
            import causal_conv1d  # type: ignore[import-not-found]
            conv1d_version = str(getattr(causal_conv1d, "__version__", "unknown"))
        except Exception:
            pass

    info: dict[str, Any] = {
        "numpy_version": str(np.__version__),
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "cuda_version": str(torch.version.cuda),
        "fla_installed": fla_installed,
        "fla_version": fla_version,
        "fla_import_ok": fla_import_ok,
        "fla_import_error": fla_import_error,
        "is_flash_linear_attention_available": bool(is_flash_linear_attention_available()),
        "causal_conv1d_installed": conv1d_installed,
        "causal_conv1d_version": conv1d_version,
        "gdn_module": None,
        "gdn_layer0_class": None,
        "rmsnorm_gated_class": None,
        "rmsnorm_gated_kernelized": None,
        "kernels": {},
        "prefill_gdn_backend": "unknown",
        "decode_gdn_backend": "unknown",
        "dispatch_state_summary": "unknown",
    }
    try:
        layer0 = decoder.layers[0]
        gdn = getattr(layer0, "linear_attn", None)
        if gdn is not None:
            info["gdn_layer0_class"] = type(gdn).__name__
            norm_mod = getattr(gdn, "norm", None)
            if norm_mod is not None:
                info["rmsnorm_gated_class"] = type(norm_mod).__name__
                info["rmsnorm_gated_kernelized"] = bool(
                    getattr(norm_mod, "_is_kernelized", False)
                )
            mod = inspect.getmodule(type(gdn))
            if mod is not None:
                info["gdn_module"] = mod.__name__
                conv_fn = _inspect_kernel_wrapper(getattr(mod, "causal_conv1d_fn", None))
                conv_upd = _inspect_kernel_wrapper(getattr(mod, "causal_conv1d_update", None))
                chunk_gdr = _inspect_kernel_wrapper(
                    getattr(mod, "torch_chunk_gated_delta_rule", None)
                )
                rec_gdr = _inspect_kernel_wrapper(
                    getattr(mod, "torch_recurrent_gated_delta_rule", None)
                )
                info["kernels"] = {
                    "causal_conv1d_fn": conv_fn,
                    "causal_conv1d_update": conv_upd,
                    "chunk_gated_delta_rule": chunk_gdr,
                    "fused_recurrent_gated_delta_rule": rec_gdr,
                }
                info["prefill_gdn_backend"] = (
                    "fla_chunk" if chunk_gdr["resolved_external"] else "pytorch_fallback"
                )
                info["decode_gdn_backend"] = (
                    "fla_fused_recurrent" if rec_gdr["resolved_external"] else "pytorch_fallback"
                )
                if not fla_installed:
                    info["dispatch_state_summary"] = "1_fla_not_installed"
                elif not fla_import_ok:
                    info["dispatch_state_summary"] = "2_fla_import_failed"
                elif chunk_gdr["resolved_external"] and rec_gdr["resolved_external"]:
                    info["dispatch_state_summary"] = "5_6_transformers_resolved_fla_prefill_and_decode"
                elif chunk_gdr["resolved_external"]:
                    info["dispatch_state_summary"] = "5_fla_prefill_only_decode_pytorch_fallback"
                elif rec_gdr["resolved_external"]:
                    info["dispatch_state_summary"] = "6_fla_decode_only_prefill_pytorch_fallback"
                else:
                    info["dispatch_state_summary"] = "7_pytorch_fallback_despite_fla_installed"
    except Exception as exc:
        info["inspection_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _log_stage_a(t0: float, msg: str) -> None:
    """Emit a flushed progress line with elapsed wall seconds (safe on Modal gVisor)."""
    elapsed = time.perf_counter() - t0
    print(f"[Stage A +{elapsed:6.1f}s] {msg}", flush=True)


class _RuntimeDispatchTracker:
    """Zero-CUPTI, gVisor-safe runtime dispatch tracker for GDN FLA, causal_conv1d, and Fused KIVI.

    Note: ``torch.profiler.profile(activities=[..., CUDA])`` triggers NVIDIA CUPTI, which
    deadlocks on Modal's gVisor container runtime (observed in ap-4qTLyOyWMdEjXSNbOZdXzi).
    This tracker wraps the actual module call sites with ``try/finally`` restoration so we
    record exact runtime call counts, resolved native implementations, and tensor metadata
    with negligible overhead and zero CUPTI dependency.
    """

    def __init__(self, gdn_module: Any | None = None) -> None:
        self._gdn_module = gdn_module
        self._patches: list[tuple[Any, str, Any]] = []
        self.records: dict[str, dict[str, Any]] = {}

    def _wrap_target(
        self,
        key: str,
        module: Any,
        attr: str,
        *,
        is_hub_wrapper: bool = False,
    ) -> None:
        if module is None or not hasattr(module, attr):
            return
        orig = getattr(module, attr)
        if not callable(orig):
            return
        meta = _inspect_kernel_wrapper(orig) if is_hub_wrapper else {
            "present": True,
            "resolved_external": True,
            "implementation": f"{getattr(orig, '__module__', '?')}.{getattr(orig, '__qualname__', getattr(orig, '__name__', repr(orig)))}",
        }
        rec: dict[str, Any] = {
            "calls": 0,
            "total_ms": 0.0,
            "resolved_external": bool(meta.get("resolved_external", False)),
            "implementation": meta.get("implementation"),
            "first_call_device": None,
            "first_call_dtype": None,
            "first_call_shape": None,
        }
        self.records[key] = rec

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            if rec["calls"] == 0:
                first_t = None
                for a in args:
                    if torch.is_tensor(a):
                        first_t = a
                        break
                if first_t is None:
                    for v in kwargs.values():
                        if torch.is_tensor(v):
                            first_t = v
                            break
                if first_t is not None:
                    rec["first_call_device"] = str(first_t.device)
                    rec["first_call_dtype"] = str(first_t.dtype)
                    rec["first_call_shape"] = list(first_t.shape)
            t_s = time.perf_counter()
            out = orig(*args, **kwargs)
            rec["calls"] += 1
            rec["total_ms"] = round(rec["total_ms"] + (time.perf_counter() - t_s) * 1000.0, 3)
            return out

        setattr(module, attr, _wrapped)
        self._patches.append((module, attr, orig))

    def __enter__(self) -> "_RuntimeDispatchTracker":
        if self._gdn_module is not None:
            self._wrap_target(
                "torch_chunk_gated_delta_rule",
                self._gdn_module,
                "torch_chunk_gated_delta_rule",
                is_hub_wrapper=True,
            )
            self._wrap_target(
                "torch_recurrent_gated_delta_rule",
                self._gdn_module,
                "torch_recurrent_gated_delta_rule",
                is_hub_wrapper=True,
            )
            self._wrap_target(
                "causal_conv1d_fn",
                self._gdn_module,
                "causal_conv1d_fn",
                is_hub_wrapper=True,
            )
            self._wrap_target(
                "causal_conv1d_update",
                self._gdn_module,
                "causal_conv1d_update",
                is_hub_wrapper=True,
            )
        try:
            import hhsa.cache.hf_kivi_cache as hf_kivi_mod

            self._wrap_target(
                "triton_kivi_sparse_attention",
                hf_kivi_mod,
                "triton_kivi_sparse_attention",
                is_hub_wrapper=False,
            )
        except Exception:
            pass
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for module, attr, orig in reversed(self._patches):
            setattr(module, attr, orig)
        self._patches.clear()

    def summary(self) -> dict[str, Any]:
        chunk = self.records.get("torch_chunk_gated_delta_rule", {})
        rec = self.records.get("torch_recurrent_gated_delta_rule", {})
        conv_fn = self.records.get("causal_conv1d_fn", {})
        conv_upd = self.records.get("causal_conv1d_update", {})
        kivi = self.records.get("triton_kivi_sparse_attention", {})
        return {
            "tracker_method": "python_callsite_dispatch_hook_zero_cupti",
            "records": self.records,
            "fla_chunk_cuda_kernel_fired": bool(
                chunk.get("calls", 0) > 0 and chunk.get("resolved_external", False)
            ),
            "fla_recurrent_cuda_kernel_fired": bool(
                rec.get("calls", 0) > 0 and rec.get("resolved_external", False)
            ),
            "causal_conv1d_cuda_kernel_fired": bool(
                (conv_fn.get("calls", 0) > 0 and conv_fn.get("resolved_external", False))
                or (conv_upd.get("calls", 0) > 0 and conv_upd.get("resolved_external", False))
            ),
            "fused_kivi_cuda_kernel_fired": bool(kivi.get("calls", 0) > 0),
        }


def _trace_runtime_dispatch(fn: Any, *, gdn_module: Any | None = None) -> dict[str, Any]:
    """Run ``fn()`` under zero-CUPTI runtime dispatch tracking and return summary."""
    with _RuntimeDispatchTracker(gdn_module=gdn_module) as tracker:
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return tracker.summary()


def _collect_gdn_states_snapshot(
    cache: Any, linear_layers: list[int]
) -> dict[int, dict[str, torch.Tensor]]:
    """Clone conv_states and recurrent_states for specified linear layers."""
    snap: dict[int, dict[str, torch.Tensor]] = {}
    layers = getattr(cache, "layers", []) or []
    for lid in linear_layers:
        if lid >= len(layers):
            continue
        layer = layers[lid]
        entry: dict[str, torch.Tensor] = {}
        for attr in ("conv_states", "recurrent_states"):
            st = getattr(layer, attr, None)
            if isinstance(st, dict):
                for k, v in st.items():
                    if torch.is_tensor(v):
                        entry[f"{attr}.{k}"] = v.detach().clone()
            elif torch.is_tensor(st):
                entry[attr] = st.detach().clone()
        snap[lid] = entry
    return snap


@torch.inference_mode()
def _run_hybrid_kivi_smoke_audit(
    model: torch.nn.Module,
    *,
    prompt: torch.Tensor,
    cache_arg: str,
    full_attn_layers: list[int],
    gdn_layers: list[int],
    device: torch.device,
    gdn_module: Any | None = None,
    decode_steps: int = 16,
    t0: float | None = None,
) -> dict[str, Any]:
    """Audit HybridKiviDynamicCache (K8V4, K4V4) against native DynamicCache BF16 HHSA."""
    t_base = t0 if t0 is not None else time.perf_counter()
    _log_stage_a(t_base, f"HybridKivi smoke audit start (T={int(prompt.shape[1])}, decode_steps={decode_steps})")
    # Reference: native DynamicCache (BF16 HHSA)
    ref_cache = DynamicCache(config=model.config)
    ref_out = model(
        input_ids=prompt,
        use_cache=True,
        logits_to_keep=1,
        **cache_forward_kwargs(cache_arg, ref_cache),
    )
    if getattr(ref_out, cache_arg, None) is not None:
        ref_cache = getattr(ref_out, cache_arg)
    ref_prefill_logits = ref_out.logits[:, -1, :].detach().float()
    ref_next = ref_prefill_logits.argmax(dim=-1, keepdim=True)
    ref_tokens: list[int] = [int(ref_next.item())]
    ref_dec_logits: list[torch.Tensor] = []
    pre_full_gdn = [lid for lid in gdn_layers if lid < full_attn_layers[0]]
    ref_pre_gdn_prefill_snap = _collect_gdn_states_snapshot(ref_cache, pre_full_gdn)
    for _ in range(decode_steps - 1):
        ref_out = model(
            input_ids=ref_next,
            use_cache=True,
            logits_to_keep=1,
            **cache_forward_kwargs(cache_arg, ref_cache),
        )
        if getattr(ref_out, cache_arg, None) is not None:
            ref_cache = getattr(ref_out, cache_arg)
        lg = ref_out.logits[:, -1, :].detach().float()
        ref_dec_logits.append(lg)
        ref_next = lg.argmax(dim=-1, keepdim=True)
        ref_tokens.append(int(ref_next.item()))
    synchronize(device)
    ref_pre_gdn_tf_decode_snap = _collect_gdn_states_snapshot(ref_cache, pre_full_gdn)
    del ref_cache, ref_out
    gc.collect()
    torch.cuda.empty_cache()

    results: dict[str, Any] = {
        "prompt_len": int(prompt.shape[1]),
        "decode_steps": int(decode_steps),
        "pre_first_full_attn_gdn_layers": pre_full_gdn,
        "modes": {},
    }
    for mode_name in ("kivi_k8v4", "kivi_k4v4"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        kivi_cache = make_hybrid_kivi_cache_for_mode(
            mode_name,
            model_config=model.config,
            group_size=64,
            recent_window=128,
            sink_tokens=4,
            use_fast_decode_plan=True,
        )
        out = model(
            input_ids=prompt,
            use_cache=True,
            logits_to_keep=1,
            **cache_forward_kwargs(cache_arg, kivi_cache),
        )
        if getattr(out, cache_arg, None) is not None:
            kivi_cache = getattr(out, cache_arg)
        prefill_logits = out.logits[:, -1, :].detach().float()
        kivi_pre_gdn_prefill_snap = _collect_gdn_states_snapshot(kivi_cache, pre_full_gdn)
        nan_inf = 0 if torch.isfinite(prefill_logits).all() else 1
        prefill_max_diff = float((prefill_logits - ref_prefill_logits).abs().max().item())
        tok = prefill_logits.argmax(dim=-1, keepdim=True)
        gen_tokens: list[int] = [int(tok.item())]
        dec_max_diff = 0.0
        # Feed identical teacher-forced tokens (ref_tokens[step]) so pre-full-attention GDN layers (0..2)
        # receive bit-identical inputs across all decode steps while exercising Fused KIVI sparse decode.
        for step in range(decode_steps - 1):
            tf_tok = torch.tensor([[ref_tokens[step]]], dtype=prompt.dtype, device=device)
            is_prof_step = step == decode_steps - 2
            if is_prof_step:
                step_holder: dict[str, Any] = {}

                def _one_dec() -> None:
                    step_holder["out"] = model(
                        input_ids=tf_tok,
                        use_cache=True,
                        logits_to_keep=1,
                        **cache_forward_kwargs(cache_arg, kivi_cache),
                    )

                kivi_prof = _trace_runtime_dispatch(_one_dec, gdn_module=gdn_module)
                out = step_holder["out"]
            else:
                out = model(
                    input_ids=tf_tok,
                    use_cache=True,
                    logits_to_keep=1,
                    **cache_forward_kwargs(cache_arg, kivi_cache),
                )
            if getattr(out, cache_arg, None) is not None:
                kivi_cache = getattr(out, cache_arg)
            lg = out.logits[:, -1, :].detach().float()
            if not torch.isfinite(lg).all():
                nan_inf += 1
            if step < len(ref_dec_logits):
                dec_max_diff = max(dec_max_diff, float((lg - ref_dec_logits[step]).abs().max().item()))
            tok = lg.argmax(dim=-1, keepdim=True)
            gen_tokens.append(int(tok.item()))
        synchronize(device)
        kivi_pre_gdn_tf_decode_snap = _collect_gdn_states_snapshot(kivi_cache, pre_full_gdn)
        peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)

        # Verify layer types, zero duplicate BF16, and GDN state preservation
        no_dup_bf16 = all(
            isinstance(kivi_cache.layers[lid], KiviCacheLayer)
            and kivi_cache.layers[lid].keys is None
            and kivi_cache.layers[lid].values is None
            for lid in full_attn_layers
        )
        all_gdn_native = all(
            isinstance(kivi_cache.layers[lid], LinearAttentionLayer)
            for lid in gdn_layers
        )
        pre_gdn_max_diff = 0.0
        pre_gdn_keys_checked = 0
        for lid in pre_full_gdn:
            for k_name, ref_t in ref_pre_gdn_prefill_snap.get(lid, {}).items():
                got_t = kivi_pre_gdn_prefill_snap.get(lid, {}).get(k_name)
                if got_t is None or got_t.shape != ref_t.shape:
                    pre_gdn_max_diff = float("inf")
                else:
                    pre_gdn_keys_checked += 1
                    pre_gdn_max_diff = max(
                        pre_gdn_max_diff, float((got_t.float() - ref_t.float()).abs().max().item())
                    )
        pre_gdn_tf_decode_max_diff = 0.0
        pre_gdn_tf_decode_keys_checked = 0
        for lid in pre_full_gdn:
            for k_name, ref_t in ref_pre_gdn_tf_decode_snap.get(lid, {}).items():
                got_t = kivi_pre_gdn_tf_decode_snap.get(lid, {}).get(k_name)
                if got_t is None or got_t.shape != ref_t.shape:
                    pre_gdn_tf_decode_max_diff = float("inf")
                else:
                    pre_gdn_tf_decode_keys_checked += 1
                    pre_gdn_tf_decode_max_diff = max(
                        pre_gdn_tf_decode_max_diff,
                        float((got_t.float() - ref_t.float()).abs().max().item()),
                    )

        live_kv_b = int(kivi_cache.live_bytes())
        uncomp_kv_b = int(kivi_cache.uncompressed_equivalent_bytes())
        gdn_b = int(kivi_cache.gdn_state_bytes())
        exact_matches = sum(int(a == b) for a, b in zip(gen_tokens, ref_tokens))

        results["modes"][mode_name] = {
            "cache_class": type(kivi_cache).__name__,
            "all_full_attn_kivi_no_duplicate_bf16": no_dup_bf16,
            "all_gdn_layers_native_linear_attention": all_gdn_native,
            "pre_full_attn_gdn_bit_exact_with_native": (
                pre_gdn_keys_checked > 0
                and pre_gdn_max_diff == 0.0
                and pre_gdn_tf_decode_keys_checked > 0
                and pre_gdn_tf_decode_max_diff == 0.0
            ),
            "pre_full_attn_gdn_keys_checked": pre_gdn_keys_checked,
            "pre_full_attn_gdn_max_abs_diff": pre_gdn_max_diff,
            "pre_full_attn_gdn_tf_decode_keys_checked": pre_gdn_tf_decode_keys_checked,
            "pre_full_attn_gdn_tf_decode_max_abs_diff": pre_gdn_tf_decode_max_diff,
            "fused_kivi_cuda_kernel_fired": bool(kivi_prof["fused_kivi_cuda_kernel_fired"]),
            "fused_kivi_dispatch_record": kivi_prof["records"].get("triton_kivi_sparse_attention"),
            "gdn_decode_dispatch_during_kivi": {
                "fla_recurrent_cuda_kernel_fired": bool(kivi_prof["fla_recurrent_cuda_kernel_fired"]),
                "causal_conv1d_cuda_kernel_fired": bool(kivi_prof["causal_conv1d_cuda_kernel_fired"]),
            },
            "nan_inf_count": nan_inf,
            "prefill_max_abs_logit_diff": round(prefill_max_diff, 6),
            "prefill_top1_match": bool(gen_tokens[0] == ref_tokens[0]),
            "decode_exact_token_matches": exact_matches,
            "decode_total_tokens": len(ref_tokens),
            "decode_max_abs_logit_diff": round(dec_max_diff, 6),
            "theoretical_resident_kv": {
                "kivi_live_bytes": live_kv_b,
                "uncompressed_bf16_equivalent_bytes": uncomp_kv_b,
                "compression_ratio": round(uncomp_kv_b / max(1, live_kv_b), 4),
                "gdn_state_bytes": gdn_b,
                "total_cache_resident_bytes": live_kv_b + gdn_b,
            },
            "measured_device_vram": {
                "peak_allocated_vram_mib": peak_alloc_mib,
                "peak_reserved_vram_mib": peak_res_mib,
            },
        }
        del kivi_cache, out
        gc.collect()
        torch.cuda.empty_cache()

    return results


@torch.inference_mode()
def run_backbone_integration_audit(
    *,
    model_root: Path,
    checkpoint: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Verify full 9B Backbone integration, VRAM accounting, GDN preservation, and non-destruction."""
    t_stage0 = time.perf_counter()
    _log_stage_a(t_stage0, "Backbone integration audit start")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    alloc_before_model = int(torch.cuda.memory_allocated(device))
    res_before_model = int(torch.cuda.memory_reserved(device))

    t_model0 = time.perf_counter()
    backbone = load_host_backbone(
        host_key="qwen35-9b",
        model_repo=HOSTS["qwen35-9b"].repo,
        model_rev=HOSTS["qwen35-9b"].revision,
        model_root=model_root,
        device=device,
        dtype=torch.bfloat16,
        query_chunk_size=256,
        attn_implementation="sdpa",
    )
    model = backbone.model.to(device).eval()
    adapter = backbone.adapter
    synchronize(device)
    model_load_s = time.perf_counter() - t_model0
    alloc_after_model = int(torch.cuda.memory_allocated(device))
    res_after_model = int(torch.cuda.memory_reserved(device))
    _log_stage_a(
        t_stage0,
        f"Backbone loaded in {model_load_s:.2f}s (alloc={alloc_after_model / (1024**2):.1f} MiB); hashing full SHA-256 before install",
    )

    fp_before = _backbone_fingerprint(model)
    full_sha_before = _backbone_full_sha256(model)
    _log_stage_a(t_stage0, f"Full Backbone SHA-256 before install done ({full_sha_before['hashed_tensors']} tensors)")
    decoder = adapter._decoder(model)
    gdn_module = inspect.getmodule(type(getattr(decoder.layers[0], "linear_attn", None)))
    text_cfg = language_model_config(model.config)
    layer_types = list(decoder.config.layer_types)
    full_attn_layers = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    gdn_layers = [i for i, lt in enumerate(layer_types) if lt != "full_attention"]

    adapter.install(model)
    try:
        # Verify HHSA hook is ONLY on full_attention layers and NEVER on GDN layers
        hooked_full = [
            i for i in full_attn_layers if hasattr(decoder.layers[i].self_attn, "_hhsa_adapter")
        ]
        hooked_gdn = []
        for i in gdn_layers:
            for sub in decoder.layers[i].modules():
                if hasattr(sub, "_hhsa_adapter"):
                    hooked_gdn.append(i)
                    break

        attn0 = decoder.layers[full_attn_layers[0]].self_attn
        proj_shapes = {
            name: list(getattr(attn0, name).weight.shape)
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
            if hasattr(attn0, name) and hasattr(getattr(attn0, name), "weight")
        }
        rope_params = getattr(decoder.config, "rope_parameters", None)
        partial_rotary = getattr(decoder.config, "partial_rotary_factor", None)
        if partial_rotary is None and isinstance(rope_params, dict):
            partial_rotary = rope_params.get("partial_rotary_factor") or (
                rope_params.get("full_attention", {}).get("partial_rotary_factor")
                if isinstance(rope_params.get("full_attention"), dict)
                else None
            )

        synchronize(device)
        alloc_before_idx = int(torch.cuda.memory_allocated(device))
        t_idx0 = time.perf_counter()
        bank, bank_meta = _load_indexer_bank(
            checkpoint,
            adapter,
            model,
            device=device,
            block_size=4,
            seed=42,
            indexer_dtype=torch.bfloat16,
        )
        synchronize(device)
        indexer_load_s = time.perf_counter() - t_idx0
        alloc_after_idx = int(torch.cuda.memory_allocated(device))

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

        sched = getattr(backend, "schedule", None)
        if isinstance(sched, dict):
            applied_leaders = sorted(
                int(lid) for lid, plan in sched.items() if getattr(plan, "is_leader", False)
            )
            applied_f2l = {
                str(lid): int(plan.leader_layer)
                for lid, plan in sorted(sched.items())
                if not getattr(plan, "is_leader", False)
            }
            layer_modes = {
                str(lid): str(getattr(plan, "base_mode", "unknown"))
                for lid, plan in sorted(sched.items())
            }
            full_search_layers = sorted(
                int(lid) for lid, plan in sched.items() if getattr(plan, "base_mode", None) == "full"
            )
            reindex_layers = sorted(
                int(lid) for lid, plan in sched.items() if getattr(plan, "base_mode", None) == "reindex"
            )
            reuse_layers = sorted(
                int(lid) for lid, plan in sched.items() if getattr(plan, "base_mode", None) == "reuse"
            )
        else:
            applied_leaders = list(getattr(sched, "leaders", ())) if sched is not None else None
            applied_f2l = (
                {str(k): int(v) for k, v in sorted(getattr(sched, "follower_to_leader", {}).items())}
                if sched is not None
                else None
            )
            layer_modes = {}
            full_search_layers = []
            reindex_layers = []
            reuse_layers = []

        active_kv_layers = sorted(set(full_search_layers) | set(reindex_layers))
        idx_cfg = bank.config
        indexer_config_audit = {
            "num_q_heads": int(idx_cfg.num_q_heads),
            "num_k_heads": int(idx_cfg.num_k_heads),
            "head_dim": int(idx_cfg.head_dim),
            "partial_rotary_factor": float(idx_cfg.partial_rotary_factor),
            "rotary_dim": int(idx_cfg.rotary_dim),
            "block_size": int(idx_cfg.block_size),
            "pre_pool_k_norm": bool(idx_cfg.pre_pool_k_norm),
            "parameter_count": int(bank.parameter_count()),
            "all_sparse_layers": list(bank.layer_indices),
            "active_indexer_kv_layers": active_kv_layers,
            "theoretical_indexer_kv_bytes_per_token_all_layers_bf16": bank.kv_bytes_per_token(torch.bfloat16),
            "theoretical_indexer_kv_bytes_per_token_active_layers_bf16": (
                len(active_kv_layers) * int(idx_cfg.num_k_heads) * int(idx_cfg.head_dim) * 2
            ) / max(1, int(idx_cfg.block_size)),
        }

        # Short prefill + 32-token decode sanity check (NaN/Inf + cache contract + zero-CUPTI GDN dispatch)
        _log_stage_a(t_stage0, "Running prefill(256) + 32-token decode sanity check with runtime dispatch tracker")
        vocab_size = int(text_cfg.vocab_size)
        prompt = synthesize_prompt(256, vocab_size=vocab_size, seed=42, device=device)
        cache_arg = HOSTS["qwen35-9b"].cache_argument
        cache = DynamicCache(config=model.config)
        prefill_holder: dict[str, Any] = {}

        def _run_prefill() -> None:
            prefill_holder["out"] = model(
                input_ids=prompt,
                use_cache=True,
                logits_to_keep=1,
                **cache_forward_kwargs(cache_arg, cache),
            )

        prefill_cuda_profile = _trace_runtime_dispatch(_run_prefill, gdn_module=gdn_module)
        out = prefill_holder["out"]
        ret_cache = getattr(out, cache_arg, None)
        if ret_cache is not None:
            cache = ret_cache
        nan_inf_count = 0 if torch.isfinite(out.logits).all() else 1
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_tokens = 1
        decode_cuda_profile: dict[str, Any] = {}
        for step in range(31):
            if step == 2:
                dec_holder: dict[str, Any] = {}

                def _run_dec() -> None:
                    dec_holder["out"] = model(
                        input_ids=next_tok,
                        use_cache=True,
                        logits_to_keep=1,
                        **cache_forward_kwargs(cache_arg, cache),
                    )

                decode_cuda_profile = _trace_runtime_dispatch(_run_dec, gdn_module=gdn_module)
                out = dec_holder["out"]
            else:
                out = model(
                    input_ids=next_tok,
                    use_cache=True,
                    logits_to_keep=1,
                    **cache_forward_kwargs(cache_arg, cache),
                )
            ret_cache = getattr(out, cache_arg, None)
            if ret_cache is not None:
                cache = ret_cache
            if not torch.isfinite(out.logits).all():
                nan_inf_count += 1
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated_tokens += 1
        synchronize(device)
        _log_stage_a(
            t_stage0,
            f"Sanity prefill+decode done (tokens={generated_tokens}, nan_inf={nan_inf_count}, "
            f"fla_chunk={prefill_cuda_profile['fla_chunk_cuda_kernel_fired']}, "
            f"fla_rec={decode_cuda_profile.get('fla_recurrent_cuda_kernel_fired')})",
        )

        cache_info = {
            "cache_class": type(cache).__name__,
            "is_dynamic_cache": isinstance(cache, DynamicCache),
            "num_cache_layers": len(getattr(cache, "layers", []) or []),
            "has_conv_states": hasattr(cache, "conv_states"),
            "has_recurrent_states": hasattr(cache, "recurrent_states"),
        }
        sanity_runtime_stats = dict(getattr(backend, "runtime_stats", {}))
        native_gdn_info = _inspect_native_gdn_fast_path(decoder)
        native_gdn_info["runtime_cuda_kernel_dispatch"] = {
            "prefill_256": prefill_cuda_profile,
            "decode_step": decode_cuda_profile,
        }

        del cache, out, prompt, next_tok
        gc.collect()
        torch.cuda.empty_cache()

        # HybridKiviDynamicCache audit at T=1024 (> K=512 and > W=128+S=4) to exercise Fused KIVI sparse decode
        prompt_kivi = synthesize_prompt(1024, vocab_size=vocab_size, seed=43, device=device)
        hybrid_kivi_audit = _run_hybrid_kivi_smoke_audit(
            model,
            prompt=prompt_kivi,
            cache_arg=cache_arg,
            full_attn_layers=full_attn_layers,
            gdn_layers=gdn_layers,
            device=device,
            gdn_module=gdn_module,
            decode_steps=16,
            t0=t_stage0,
        )
        _log_stage_a(t_stage0, "HybridKivi smoke audit done; uninstalling adapter and verifying full SHA-256")

        del prompt_kivi, backend, bank
    finally:
        adapter.uninstall(model)

    fp_after = _backbone_fingerprint(model)
    full_sha_after = _backbone_full_sha256(model)
    backbone_non_destructive = (
        fp_before["sha256"] == fp_after["sha256"]
        and full_sha_before["sha256"] == full_sha_after["sha256"]
    )
    _log_stage_a(t_stage0, f"Full Backbone SHA-256 after uninstall done (verified={backbone_non_destructive})")

    del model, backbone, adapter
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "pinned_repo": HOSTS["qwen35-9b"].repo,
        "pinned_revision": HOSTS["qwen35-9b"].revision,
        "checkpoint": str(checkpoint),
        "timing": {
            "model_load_time_s": round(model_load_s, 3),
            "indexer_load_time_s": round(indexer_load_s, 3),
        },
        "vram_audit": {
            "alloc_before_model_mib": round(alloc_before_model / (1024**2), 2),
            "reserved_before_model_mib": round(res_before_model / (1024**2), 2),
            "alloc_after_model_mib": round(alloc_after_model / (1024**2), 2),
            "reserved_after_model_mib": round(res_after_model / (1024**2), 2),
            "model_alloc_delta_mib": round((alloc_after_model - alloc_before_model) / (1024**2), 2),
            "alloc_before_indexer_mib": round(alloc_before_idx / (1024**2), 2),
            "alloc_after_indexer_mib": round(alloc_after_idx / (1024**2), 2),
            "indexer_alloc_delta_mib": round((alloc_after_idx - alloc_before_idx) / (1024**2), 2),
        },
        "indexer_config_audit": indexer_config_audit,
        "architecture_verification": {
            "num_hidden_layers": len(layer_types),
            "full_attention_layers": full_attn_layers,
            "gdn_layers_count": len(gdn_layers),
            "hooked_full_attention_layers": hooked_full,
            "hooked_gdn_layers": hooked_gdn,
            "gdn_preserved": len(hooked_gdn) == 0 and hooked_full == full_attn_layers,
            "projection_shapes_layer3": proj_shapes,
            "partial_rotary_factor": partial_rotary,
            "rope_parameters": rope_params,
            "applied_leaders": applied_leaders,
            "applied_follower_to_leader": applied_f2l,
            "applied_layer_modes": layer_modes,
            "full_search_layers": full_search_layers,
            "reindex_layers": reindex_layers,
            "reuse_layers": reuse_layers,
        },
        "native_acceleration": native_gdn_info,
        "hybrid_kivi_audit": hybrid_kivi_audit,
        "sanity_generation": {
            "prompt_len": 256,
            "actual_generated_tokens": generated_tokens,
            "nan_inf_count": nan_inf_count,
            "cache": cache_info,
            "runtime_stats": sanity_runtime_stats,
        },
        "backbone_non_destructive": {
            "verified": backbone_non_destructive,
            "full_backbone_all_parameters": {
                "verified": full_sha_before["sha256"] == full_sha_after["sha256"],
                "sha256_before": full_sha_before["sha256"],
                "sha256_after": full_sha_after["sha256"],
                "total_params": full_sha_before["total_params"],
                "hashed_tensors": full_sha_before["hashed_tensors"],
            },
            "representative_34_tensors_sampling": {
                "verified": fp_before["sha256"] == fp_after["sha256"],
                "sha256_before": fp_before["sha256"],
                "sha256_after": fp_after["sha256"],
                "total_params": fp_before["total_params"],
                "fingerprinted_tensors": fp_before["fingerprinted_tensors"],
            },
        },
    }


def _enrich_throughput(report: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm_name, arm in report.get("arms", {}).items():
        arm_sum: dict[str, Any] = {"status": arm.get("status"), "lengths": {}}
        for length_str, row in arm.get("lengths", {}).items():
            eff_len = row.get("effective_input_len")
            pref_med = (row.get("prefill_ms") or {}).get("median")
            dec_med = (row.get("decode_ms_per_token") or {}).get("median")
            arm_sum["lengths"][length_str] = {
                "status": row.get("status"),
                "effective_input_len": eff_len,
                "gen_tokens": row.get("gen_tokens"),
                "prefill_ms_median": pref_med,
                "prefill_tok_s": round(eff_len / (pref_med / 1000.0), 2) if eff_len and pref_med else None,
                "ttft_ms_median": (row.get("ttft_ms") or {}).get("median"),
                "decode_ms_per_token_median": dec_med,
                "decode_tok_s": round(1000.0 / dec_med, 2) if dec_med else None,
                "e2e_ms_median": (row.get("e2e_ms") or {}).get("median"),
                "peak_allocated_vram_mib": (
                    round(row["peak_allocated_vram_bytes"] / (1024**2), 2)
                    if row.get("peak_allocated_vram_bytes") is not None
                    else None
                ),
                "peak_reserved_vram_mib": (
                    round(row["peak_reserved_vram_bytes"] / (1024**2), 2)
                    if row.get("peak_reserved_vram_bytes") is not None
                    else None
                ),
                "memory": row.get("memory"),
            }
        summary[arm_name] = arm_sum
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/vol/models"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/vol/checkpoints/runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt"),
    )
    parser.add_argument(
        "--follower-to-leader",
        type=str,
        default="11:7,19:15,23:15,31:27",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Run only run_backbone_integration_audit (GDN parity, SHA-256, dispatch) and skip 2K/4K E2E benchmarks.",
    )
    args = parser.parse_args()
    f2l_map: dict[int, int] = {}
    for pair in args.follower_to_leader.split(","):
        pair = pair.strip()
        if not pair:
            continue
        f_str, l_str = pair.split(":", 1)
        f2l_map[int(f_str)] = int(l_str)
    if f2l_map:
        SELECTIVE_G4_MAP.clear()
        SELECTIVE_G4_MAP.update(f2l_map)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t_main0 = time.perf_counter()

    audit = run_backbone_integration_audit(
        model_root=args.model_root,
        checkpoint=args.checkpoint,
        device=device,
    )

    report: dict[str, Any] | None = None
    kivi_reports: dict[str, dict[str, Any]] = {}
    if not args.audit_only:
        _log_stage_a(t_main0, "Starting 2K/4K E2E benchmark: Dense BF16 + HHSA BF16")
        bench_out = args.out_dir / "e2e_qwen35_9b_smoke_bf16.json"
        report = run_e2e_benchmark(
            out=bench_out,
            lengths=[2048, 4096],
            gen_tokens=32,
            warmup=1,
            repeats=2,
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
        _log_stage_a(t_main0, "Completed 2K/4K E2E benchmark: Dense BF16 + HHSA BF16")

        for kivi_mode, suffix in (("kivi_k8v4", "k8v4"), ("kivi_k4v4", "k4v4")):
            _log_stage_a(t_main0, f"Starting 2K/4K E2E benchmark: {kivi_mode}")
            k_out = args.out_dir / f"e2e_qwen35_9b_smoke_{suffix}.json"
            kivi_reports[kivi_mode] = run_e2e_benchmark(
                out=k_out,
                lengths=[2048, 4096],
                gen_tokens=32,
                warmup=1,
                repeats=2,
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
                kv_cache_mode=kivi_mode,
                kivi_group_size=64,
                kivi_recent_window=128,
                kivi_sink_tokens=4,
                skip_dense_mask=True,
            )
            _log_stage_a(t_main0, f"Completed 2K/4K E2E benchmark: {kivi_mode}")

        bf16_summary = _enrich_throughput(report)
        k8v4_summary = _enrich_throughput(kivi_reports["kivi_k8v4"])
        k4v4_summary = _enrich_throughput(kivi_reports["kivi_k4v4"])
        audit["benchmark_summary"] = bf16_summary
        audit["four_arm_comparison_2k_4k"] = {
            "dense_bf16": bf16_summary.get(DENSE_ARM),
            "hhsa_bf16": bf16_summary.get(TRITON_ARM),
            "hhsa_kivi_k8v4": k8v4_summary.get(TRITON_ARM),
            "hhsa_kivi_k4v4": k4v4_summary.get(TRITON_ARM),
        }
        audit["hhsa_runtime_stats"] = {
            "bf16": report.get("arms", {}).get(TRITON_ARM, {}).get("runtime_stats"),
            "kivi_k8v4": kivi_reports["kivi_k8v4"].get("arms", {}).get(TRITON_ARM, {}).get("runtime_stats"),
            "kivi_k4v4": kivi_reports["kivi_k4v4"].get("arms", {}).get(TRITON_ARM, {}).get("runtime_stats"),
        }
        audit["comparison"] = {
            "bf16": report.get("comparison"),
            "kivi_k8v4": kivi_reports["kivi_k8v4"].get("comparison"),
            "kivi_k4v4": kivi_reports["kivi_k4v4"].get("comparison"),
        }
    else:
        audit["audit_only"] = True

    # Enforce completion criteria strictly
    failures: list[str] = []
    if not audit["architecture_verification"]["gdn_preserved"]:
        failures.append("GDN layers were unexpectedly hooked or full-attention layers missed")
    if not audit["backbone_non_destructive"]["verified"]:
        failures.append("Backbone weight fingerprint changed after install/uninstall")
    if audit["sanity_generation"]["nan_inf_count"] != 0:
        failures.append(f"NaN/Inf detected in sanity generation: {audit['sanity_generation']['nan_inf_count']}")
    if audit["sanity_generation"]["actual_generated_tokens"] != 32:
        failures.append(f"Expected 32 generated tokens, got {audit['sanity_generation']['actual_generated_tokens']}")
    for mode_name, k_info in audit["hybrid_kivi_audit"]["modes"].items():
        if not k_info["all_full_attn_kivi_no_duplicate_bf16"]:
            failures.append(f"{mode_name}: duplicate BF16 history detected in KiviCacheLayer")
        if not k_info["all_gdn_layers_native_linear_attention"]:
            failures.append(f"{mode_name}: GDN layers not preserved as LinearAttentionLayer")
        if not k_info["pre_full_attn_gdn_bit_exact_with_native"]:
            failures.append(f"{mode_name}: pre-full-attention GDN state diverged from native DynamicCache")
        if k_info["nan_inf_count"] != 0:
            failures.append(f"{mode_name}: NaN/Inf detected ({k_info['nan_inf_count']})")
    if not args.audit_only and report is not None:
        for arm_label, rep in (
            ("bf16", report),
            ("kivi_k8v4", kivi_reports["kivi_k8v4"]),
            ("kivi_k4v4", kivi_reports["kivi_k4v4"]),
        ):
            for arm_key in (DENSE_ARM, TRITON_ARM):
                arm = rep.get("arms", {}).get(arm_key)
                if not arm or arm.get("status") != "ok":
                    failures.append(f"{arm_label}/{arm_key} did not complete with status=='ok': {arm}")
                    continue
                for length_str in ("2048", "4096"):
                    row = arm.get("lengths", {}).get(length_str)
                    if not row or row.get("status") != "ok":
                        failures.append(f"{arm_label}/{arm_key} length {length_str} failed: {row}")

    audit["completion_criteria"] = {
        "all_passed": len(failures) == 0,
        "failures": failures,
    }
    audit_path = args.out_dir / "s1_smoke_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
