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
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import DynamicCache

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
    """Deterministic SHA-256 fingerprint over representative Backbone parameters."""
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
        "total_params": int(total_params),
        "fingerprinted_tensors": len(checked),
    }


def _inspect_native_gdn_fast_path(decoder: torch.nn.Module) -> dict[str, Any]:
    """Inspect whether Qwen3.5 GDN layers resolve native causal-conv1d and FLA fast paths."""
    info: dict[str, Any] = {
        "numpy_version": str(np.__version__),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "gdn_module": None,
        "is_fast_path_available": None,
        "causal_conv1d_fn_present": None,
        "causal_conv1d_update_present": None,
        "chunk_gated_delta_rule_present": None,
        "fused_recurrent_gated_delta_rule_present": None,
        "gdn_layer0_class": None,
    }
    try:
        layer0 = decoder.layers[0]
        gdn = getattr(layer0, "linear_attn", None)
        if gdn is not None:
            info["gdn_layer0_class"] = type(gdn).__name__
            mod = inspect.getmodule(type(gdn))
            if mod is not None:
                info["gdn_module"] = mod.__name__
                info["is_fast_path_available"] = bool(getattr(mod, "is_fast_path_available", False))
                info["causal_conv1d_fn_present"] = getattr(mod, "causal_conv1d_fn", None) is not None
                info["causal_conv1d_update_present"] = getattr(mod, "causal_conv1d_update", None) is not None
                info["chunk_gated_delta_rule_present"] = getattr(mod, "chunk_gated_delta_rule", None) is not None
                info["fused_recurrent_gated_delta_rule_present"] = (
                    getattr(mod, "fused_recurrent_gated_delta_rule", None) is not None
                )
    except Exception as exc:
        info["inspection_error"] = f"{type(exc).__name__}: {exc}"
    return info


@torch.inference_mode()
def run_backbone_integration_audit(
    *,
    model_root: Path,
    checkpoint: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Verify full 9B Backbone integration, VRAM accounting, GDN preservation, and non-destruction."""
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

    fp_before = _backbone_fingerprint(model)
    decoder = adapter._decoder(model)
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
        applied_leaders = list(getattr(sched, "leaders", ())) if sched is not None else None
        applied_f2l = (
            {str(k): int(v) for k, v in sorted(getattr(sched, "follower_to_leader", {}).items())}
            if sched is not None
            else None
        )

        # Short prefill + 32-token decode sanity check (NaN/Inf + cache contract + GDN states)
        vocab_size = int(text_cfg.vocab_size)
        prompt = synthesize_prompt(256, vocab_size=vocab_size, seed=42, device=device)
        cache_arg = HOSTS["qwen35-9b"].cache_argument
        cache = DynamicCache(config=model.config)
        out = model(
            input_ids=prompt,
            use_cache=True,
            logits_to_keep=1,
            **cache_forward_kwargs(cache_arg, cache),
        )
        ret_cache = getattr(out, cache_arg, None)
        if ret_cache is not None:
            cache = ret_cache
        nan_inf_count = 0 if torch.isfinite(out.logits).all() else 1
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_tokens = 1
        for _ in range(31):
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

        cache_info = {
            "cache_class": type(cache).__name__,
            "is_dynamic_cache": isinstance(cache, DynamicCache),
            "num_cache_layers": len(getattr(cache, "layers", []) or []),
            "has_conv_states": hasattr(cache, "conv_states"),
            "has_recurrent_states": hasattr(cache, "recurrent_states"),
        }
        sanity_runtime_stats = dict(getattr(backend, "runtime_stats", {}))
        native_gdn_info = _inspect_native_gdn_fast_path(decoder)

        del cache, out, prompt, next_tok, backend, bank
    finally:
        adapter.uninstall(model)

    fp_after = _backbone_fingerprint(model)
    backbone_non_destructive = fp_before["sha256"] == fp_after["sha256"]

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
        },
        "native_acceleration": native_gdn_info,
        "sanity_generation": {
            "prompt_len": 256,
            "actual_generated_tokens": generated_tokens,
            "nan_inf_count": nan_inf_count,
            "cache": cache_info,
            "runtime_stats": sanity_runtime_stats,
        },
        "backbone_non_destructive": {
            "verified": backbone_non_destructive,
            "sha256_before": fp_before["sha256"],
            "sha256_after": fp_after["sha256"],
            "total_params": fp_before["total_params"],
            "fingerprinted_tensors": fp_before["fingerprinted_tensors"],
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

    audit = run_backbone_integration_audit(
        model_root=args.model_root,
        checkpoint=args.checkpoint,
        device=device,
    )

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

    audit["benchmark_summary"] = _enrich_throughput(report)
    audit["hhsa_runtime_stats"] = report.get("arms", {}).get(TRITON_ARM, {}).get("runtime_stats")
    audit["comparison"] = report.get("comparison")

    # Enforce Section 7 completion criteria strictly
    failures: list[str] = []
    if not audit["architecture_verification"]["gdn_preserved"]:
        failures.append("GDN layers were unexpectedly hooked or full-attention layers missed")
    if not audit["backbone_non_destructive"]["verified"]:
        failures.append("Backbone weight fingerprint changed after install/uninstall")
    if audit["sanity_generation"]["nan_inf_count"] != 0:
        failures.append(f"NaN/Inf detected in sanity generation: {audit['sanity_generation']['nan_inf_count']}")
    if audit["sanity_generation"]["actual_generated_tokens"] != 32:
        failures.append(f"Expected 32 generated tokens, got {audit['sanity_generation']['actual_generated_tokens']}")
    for arm_key in (DENSE_ARM, TRITON_ARM):
        arm = report.get("arms", {}).get(arm_key)
        if not arm or arm.get("status") != "ok":
            failures.append(f"Arm {arm_key} did not complete with status=='ok': {arm}")
            continue
        for length_str in ("2048", "4096"):
            row = arm.get("lengths", {}).get(length_str)
            if not row or row.get("status") != "ok":
                failures.append(f"Arm {arm_key} length {length_str} failed: {row}")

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
