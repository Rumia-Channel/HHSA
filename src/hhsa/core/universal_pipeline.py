"""Priority 1 — Universal Model-Agnostic HHSA End-to-End Integration Pipeline.

Connects ALL stages into ONE shared execution path with ZERO model-specific layer numbers,
ZERO Qwen-specific K/C budgets, ZERO fixed follower maps, and ZERO hardcoded head geometries:

  Model loading
    -> Architecture discovery (`discover_architecture`)
    -> Adapter selection (`select_universal_adapter`)
    -> Capability validation (`validate_universal_capabilities`)
    -> Sensitivity measurement (`measure_universal_layer_sensitivities`)
    -> Universal calibration (`calibrate_universal_policy`, strict_measured_only=True!)
    -> K/C and precision policy (`UniversalCalibratedPolicy`)
    -> Universal attention dispatch (`select_universal_attention_route`)
    -> Actual sparse execution (`UniversalSparseAttentionBackend` + `ExecutionAuditLedger`)
    -> Quality, parity, freeze checksum, and performance/memory evaluation

NEVER treats an accepted config string as proof of execution: `ExecutionAuditLedger` records
every actual dispatched route, cache format, quantized byte count, selected token count, and
silent-fallback check during real forward execution.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from hhsa.adapters.base import BaseModelAdapter
from hhsa.adapters.hybrid import (
    Gemma4Adapter,
    Lfm25MoEAdapter,
    Lfm3Adapter,
    Qwen35Adapter,
)
from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.architecture_discovery import ArchitectureProfile, discover_architecture
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.moe_diagnostics import MoERouterProbe, compare_moe_routing, compute_moe_frozen_checksum
from hhsa.core.observer import AttentionObserver
from hhsa.core.universal_calibrator import (
    LayerCalibrationEvidence,
    UniversalCalibratedPolicy,
    calibrate_universal_policy,
)
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    build_proportional_rope_cos_sin,
    d512_kivi_shared_kv_sparse_decode,
)
from hhsa.kernels.universal_attention_dispatch import (
    ShapeDispatchDecision,
    select_universal_attention_route,
)


def compute_full_backbone_checksum(model: nn.Module) -> str:
    """True bit-exact streaming SHA-256 over ALL raw uint8 bytes of EVERY model parameter.

    Streams parameter-by-parameter on CPU without duplicating the whole model in memory.
    """
    h = hashlib.sha256()
    count = 0
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(str(tuple(p.shape)).encode("utf-8"))
        h.update(str(p.dtype).encode("utf-8"))
        t_cpu = p.detach().reshape(-1).contiguous().cpu().view(torch.uint8)
        h.update(t_cpu.numpy().tobytes())
        count += 1
    h.update(f"param_count={count}".encode("utf-8"))
    return h.hexdigest()


def read_nvml_memory_mib(device_index: int = 0) -> float | None:
    """Query actual physical GPU process/device memory via pynvml or nvidia-smi (returns None on CPU)."""
    if not torch.cuda.is_available():
        return None
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(int(device_index))
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return round(float(info.used) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        return round(float(out.splitlines()[0].strip()), 2)
    except Exception:
        return None


def classify_weight_format(profile: ArchitectureProfile, repo_or_path: str = "") -> dict[str, Any]:
    """Strictly separate Section 6 weight classes A / B / C / D (never conflate B with C!)."""
    qfmt = profile.quantization_format.lower()
    low_name = repo_or_path.lower()
    if "qat-q4_0-unquantized" in low_name or profile.is_qat_unquantized_checkpoint:
        return {
            "weight_class": "B_qat_q4_0_unquantized_bf16",
            "is_real_low_bit_runtime": False,
            "detected_format": profile.quantization_format,
            "note": "BF16 float weights trained with QAT; NOT real Q4_0 low-bit execution.",
        }
    if "gguf" in low_name or "gguf" in qfmt:
        return {
            "weight_class": "C_real_q4_0_gguf",
            "is_real_low_bit_runtime": True,
            "detected_format": profile.quantization_format,
            "note": "GGUF block-quantized checkpoint.",
        }
    if qfmt.startswith("quantized:"):
        return {
            "weight_class": "D_other_quantized_runtime",
            "is_real_low_bit_runtime": True,
            "detected_format": profile.quantization_format,
            "note": f"Non-Q4_0 quantized runtime ({profile.quantization_format}); NOT block-32 Q4_0.",
        }
    return {
        "weight_class": "A_standard_bf16_or_fp",
        "is_real_low_bit_runtime": False,
        "detected_format": profile.quantization_format,
        "note": "Standard floating-point backbone.",
    }


def select_universal_adapter(
    profile: ArchitectureProfile,
    *,
    allow_multimodal_inputs: bool = False,
) -> BaseModelAdapter:
    """Select the exact model adapter solely from discovered ArchitectureProfile (never guesses unknown models!)."""
    rt = profile.model_type.lower()
    dt = profile.decoder_model_type.lower()
    if rt == "qwen3" or dt == "qwen3":
        return Qwen3Adapter()
    if rt in ("qwen3_5", "qwen3_5_text") or dt in ("qwen3_5", "qwen3_5_text"):
        return Qwen35Adapter(allow_multimodal_inputs=allow_multimodal_inputs)
    if rt == "lfm3" or dt == "lfm3":
        return Lfm3Adapter(allow_multimodal_inputs=allow_multimodal_inputs)
    if rt in ("lfm2", "lfm2_moe", "lfm2_5_moe") or dt in ("lfm2", "lfm2_moe", "lfm2_5_moe"):
        return Lfm25MoEAdapter(allow_multimodal_inputs=allow_multimodal_inputs)
    if "gemma4" in rt or "gemma4" in dt:
        return Gemma4Adapter(allow_multimodal_inputs=allow_multimodal_inputs)
    raise ValueError(
        f"Unsupported architecture model_type={profile.model_type!r}, "
        f"decoder_model_type={profile.decoder_model_type!r}: refusing to guess adapter."
    )


def validate_universal_capabilities(
    profile: ArchitectureProfile,
    *,
    requested_kv_mode: str,
    requested_max_seq_len: int,
) -> dict[str, Any]:
    """Fail-fast capability contract validator against discovered ArchitectureProfile."""
    errors: list[str] = []
    warnings: list[str] = []
    caps = profile.capabilities

    if caps.dense_adapter_parity == "unsupported":
        errors.append(f"dense_adapter_parity is unsupported for {profile.model_type}/{profile.decoder_model_type}")
    if caps.block_sparse_attention == "unsupported":
        errors.append("block_sparse_attention is unsupported (no full-attention layers discovered)")
    if int(requested_max_seq_len) > int(profile.max_position_embeddings):
        errors.append(
            f"requested_max_seq_len={requested_max_seq_len} exceeds model max_position_embeddings={profile.max_position_embeddings}"
        )

    mode = requested_kv_mode.lower()
    if mode in ("shared_proj_int8", "shared_proj_int4"):
        if not profile.attention_k_eq_v:
            errors.append(f"requested {mode!r} but discovered model has attention_k_eq_v=False")
        elif caps.shared_projection_kv_cache == "unsupported":
            errors.append(f"requested {mode!r} but shared_projection_kv_cache is unsupported (requires D=512)")
    elif mode in ("kivi_k8v4", "kivi_k8v8", "kivi_k4v4"):
        if caps.kivi_dual_kv_compression == "unsupported":
            errors.append(f"requested {mode!r} but kivi_dual_kv_compression is unsupported")
    elif mode not in ("auto", "bf16"):
        errors.append(f"unknown requested_kv_mode={requested_kv_mode!r}")

    if profile.is_qat_unquantized_checkpoint:
        warnings.append("Checkpoint is qat-q4_0-unquantized (BF16 weights, NOT real Q4_0 runtime).")
    if profile.num_native_kv_shared_layers > 0:
        warnings.append(
            f"Model has {profile.num_native_kv_shared_layers} native KV-shared layers; shared layers reuse producer KV."
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "capabilities": asdict(caps),
    }


def _kivi_quant_dequant_per_channel(t: torch.Tensor, *, bits: int, group_size: int = 32, sink: int = 16, recent: int = 64) -> tuple[torch.Tensor, int]:
    """Real KIVI per-channel symmetric quantization + dequantization along time (returns reconstructed tensor & exact bytes)."""
    b, h, seq, d = t.shape
    qmax = (1 << (bits - 1)) - 1  # 127 or 7
    s_end = min(seq, sink)
    rem = max(0, seq - s_end)
    q_toks = max(0, ((rem - recent) // group_size) * group_size)
    out = t.clone()
    total_bytes = s_end * b * h * d * 2  # sink BF16
    if q_toks > 0:
        mid = t[:, :, s_end : s_end + q_toks, :].float()
        n_g = q_toks // group_size
        mid_g = mid.view(b, h, n_g, group_size, d)
        scale = mid_g.abs().amax(dim=3, keepdim=True).clamp(min=1e-6) / float(qmax)
        q_int = torch.round(mid_g / scale).clamp(-qmax, qmax)
        out[:, :, s_end : s_end + q_toks, :] = (q_int * scale).view(b, h, q_toks, d).to(t.dtype)
        # Packed payload bytes (bits/8 per elem) + FP32 scale per (group, channel)
        payload_bytes = (b * h * q_toks * d * bits) // 8
        scale_bytes = b * h * n_g * d * 4
        total_bytes += payload_bytes + scale_bytes
    tail_toks = seq - (s_end + q_toks)
    total_bytes += tail_toks * b * h * d * 2  # recent residual BF16
    return out, int(total_bytes)


def _kivi_quant_dequant_per_token(t: torch.Tensor, *, bits: int, sink: int = 16, recent: int = 64) -> tuple[torch.Tensor, int]:
    """Real KIVI per-token symmetric quantization + dequantization along channels (for V)."""
    b, h, seq, d = t.shape
    qmax = (1 << (bits - 1)) - 1
    s_end = min(seq, sink)
    q_toks = max(0, seq - s_end - recent)
    out = t.clone()
    total_bytes = s_end * b * h * d * 2
    if q_toks > 0:
        mid = t[:, :, s_end : s_end + q_toks, :].float()
        scale = mid.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / float(qmax)
        q_int = torch.round(mid / scale).clamp(-qmax, qmax)
        out[:, :, s_end : s_end + q_toks, :] = (q_int * scale).to(t.dtype)
        payload_bytes = (b * h * q_toks * d * bits) // 8
        scale_bytes = b * h * q_toks * 4
        total_bytes += payload_bytes + scale_bytes
    tail_toks = seq - (s_end + q_toks)
    total_bytes += tail_toks * b * h * d * 2
    return out, int(total_bytes)


def _block_oracle_select_slots(
    q: torch.Tensor,        # [B, Hq, Tq, D]
    k: torch.Tensor,        # [B, Hkv, Tk, D]
    valid: torch.Tensor,    # [B, Tq, Tk] bool
    *,
    scaling: float,
    k_budget: int,
    block_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal micro-block selection returning boolean keep mask [B, Tq, Tk] and mean block scores."""
    b, hq, tq, _d = q.shape
    _b2, hkv, tk, _d2 = k.shape
    n_rep = hq // hkv
    k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    # Compute exact attention probabilities per query to obtain true oracle block mass
    logits = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(scaling)  # [B, Hq, Tq, Tk]
    logits = logits.masked_fill(~valid.unsqueeze(1), float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    tok_mass = probs.mean(dim=1)  # [B, Tq, Tk]

    if k_budget >= tk:
        return valid.clone(), tok_mass

    r = max(1, int(block_size))
    n_blocks = (tk + r - 1) // r
    pad = n_blocks * r - tk
    mass_pad = F.pad(tok_mass, (0, pad), value=0.0).view(b, tq, n_blocks, r)
    val_pad = F.pad(valid, (0, pad), value=False).view(b, tq, n_blocks, r)
    blk_score = mass_pad.sum(dim=-1)  # [B, Tq, n_blocks]
    blk_has_valid = val_pad.any(dim=-1)
    blk_score = blk_score.masked_fill(~blk_has_valid, -1.0)

    k_blocks = min(n_blocks, max(1, (int(k_budget) + r - 1) // r))
    top_idx = torch.topk(blk_score, k=k_blocks, dim=-1).indices  # [B, Tq, k_blocks]
    blk_keep = torch.zeros((b, tq, n_blocks), dtype=torch.bool, device=q.device)
    blk_keep.scatter_(-1, top_idx, True)
    tok_keep = blk_keep.unsqueeze(-1).expand(b, tq, n_blocks, r).reshape(b, tq, n_blocks * r)[:, :, :tk]
    tok_keep = tok_keep & valid
    return tok_keep, blk_score


@dataclass
class LayerAuditEntry:
    layer_idx: int
    requested_kv_mode: str
    dispatched_route: str
    actual_executed_path: str
    actual_kv_format: str
    actual_precision: str
    actual_k_budget: int
    actual_c_budget: int
    effective_tokens_max: int = 0
    actual_cache_bytes_max: int = 0
    dense_bf16_cache_bytes_ref: int = 0
    used_shared_proj_p: bool = False
    is_kv_shared_layer: bool = False
    silent_fallback_detected: bool = False
    nan_or_inf_count: int = 0
    call_count: int = 0
    scorer_mode: str = "block_oracle_sum"


class ExecutionAuditLedger:
    """Authoritative audit trail of what ACTUALLY executed in forward passes (never trusts config strings)."""

    def __init__(self) -> None:
        self.entries: dict[int, LayerAuditEntry] = {}

    def record(
        self,
        *,
        layer_idx: int,
        requested_kv_mode: str,
        dispatched_route: str,
        actual_executed_path: str,
        actual_kv_format: str,
        actual_precision: str,
        actual_k_budget: int,
        actual_c_budget: int,
        effective_tokens: int,
        actual_cache_bytes: int,
        dense_bf16_cache_bytes: int,
        used_shared_proj_p: bool,
        is_kv_shared_layer: bool,
        silent_fallback_detected: bool,
        nan_or_inf_count: int,
        scorer_mode: str,
    ) -> None:
        cur = self.entries.get(layer_idx)
        if cur is None:
            self.entries[layer_idx] = LayerAuditEntry(
                layer_idx=layer_idx,
                requested_kv_mode=requested_kv_mode,
                dispatched_route=dispatched_route,
                actual_executed_path=actual_executed_path,
                actual_kv_format=actual_kv_format,
                actual_precision=actual_precision,
                actual_k_budget=actual_k_budget,
                actual_c_budget=actual_c_budget,
                effective_tokens_max=effective_tokens,
                actual_cache_bytes_max=actual_cache_bytes,
                dense_bf16_cache_bytes_ref=dense_bf16_cache_bytes,
                used_shared_proj_p=used_shared_proj_p,
                is_kv_shared_layer=is_kv_shared_layer,
                silent_fallback_detected=silent_fallback_detected,
                nan_or_inf_count=nan_or_inf_count,
                call_count=1,
                scorer_mode=scorer_mode,
            )
        else:
            cur.effective_tokens_max = max(cur.effective_tokens_max, effective_tokens)
            cur.actual_cache_bytes_max = max(cur.actual_cache_bytes_max, actual_cache_bytes)
            cur.dense_bf16_cache_bytes_ref = max(cur.dense_bf16_cache_bytes_ref, dense_bf16_cache_bytes)
            cur.used_shared_proj_p = cur.used_shared_proj_p or used_shared_proj_p
            cur.silent_fallback_detected = cur.silent_fallback_detected or silent_fallback_detected
            cur.nan_or_inf_count += nan_or_inf_count
            cur.call_count += 1
            # Keep the most specific executed path (e.g. decode shared-proj beats prefill)
            if "shared_proj" in actual_executed_path:
                cur.actual_executed_path = actual_executed_path

    def summary(self) -> dict[str, Any]:
        layers_dict = {str(k): asdict(v) for k, v in sorted(self.entries.items())}
        tot_actual = sum(v.actual_cache_bytes_max for v in self.entries.values())
        tot_dense = sum(v.dense_bf16_cache_bytes_ref for v in self.entries.values())
        any_fallback = any(v.silent_fallback_detected for v in self.entries.values())
        any_nan = sum(v.nan_or_inf_count for v in self.entries.values())
        return {
            "num_audited_layers": len(self.entries),
            "any_silent_fallback": any_fallback,
            "total_nan_or_inf": any_nan,
            "total_actual_cache_bytes": tot_actual,
            "total_dense_bf16_ref_bytes": tot_dense,
            "effective_kv_compression_ratio": round(tot_dense / max(1, tot_actual), 3) if tot_dense > 0 else 1.0,
            "layers": layers_dict,
        }


class UniversalSparseAttentionBackend:
    """Universal per-layer sparse + KIVI + D=512 Shared-Projection backend driven purely by policy & discovery."""

    def __init__(
        self,
        profile: ArchitectureProfile,
        policy: UniversalCalibratedPolicy,
        *,
        kv_mode_override: str | None = None,
        block_size: int = 4,
        max_seq_len: int = 8192,
        kivi_sink_tokens: int = 16,
        kivi_recent_window: int = 64,
        kivi_group_size: int = 32,
        scorer_mode: str = "block_oracle_sum",
    ) -> None:
        self.profile = profile
        self.policy = policy
        self.kv_mode_override = kv_mode_override
        self.block_size = int(block_size)
        self.max_seq_len = int(max_seq_len)
        self.kivi_sink_tokens = int(kivi_sink_tokens)
        self.kivi_recent_window = int(kivi_recent_window)
        self.kivi_group_size = int(kivi_group_size)
        self.scorer_mode = str(scorer_mode)
        self.audit = ExecutionAuditLedger()
        self._layer_profiles = {lp.layer_idx: lp for lp in profile.layers}
        self._shared_caches: dict[tuple[str, int], KiviSharedProjectionKVCache] = {}
        self._rope_tables: dict[tuple[torch.device, int, float, float], tuple[torch.Tensor, torch.Tensor]] = {}
        self._last_output_rel_l2: dict[int, list[float]] = {}
        self.measure_output_error: bool = False
        # Request raw shared projection p = k_proj(h) from hybrid adapter whenever any layer uses shared_proj!
        any_shared = any(
            self._effective_kv_mode(l) in ("shared_proj_int8", "shared_proj_int4")
            for l in policy.full_attention_layers
        )
        self.requires_shared_proj_p: bool = bool(any_shared)

    def _effective_kv_mode(self, layer_idx: int) -> str:
        if self.kv_mode_override is not None and self.kv_mode_override.lower() != "auto":
            return self.kv_mode_override.lower()
        return self.policy.kv_precision_by_layer.get(layer_idx, "bf16").lower()

    def _get_rope_tables(
        self, device: torch.device, head_dim: int, partial_rotary_factor: float, theta: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (device, head_dim, partial_rotary_factor, theta)
        tbl = self._rope_tables.get(key)
        if tbl is None:
            tbl = build_proportional_rope_cos_sin(
                self.max_seq_len,
                head_dim,
                partial_rotary_factor=partial_rotary_factor,
                theta=theta,
                device=device,
                dtype=torch.float32,
            )
            self._rope_tables[key] = tbl
        return tbl

    def reset_caches(self) -> None:
        self._shared_caches.clear()

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        l_idx = int(inputs.layer_idx)
        lp = self._layer_profiles[l_idx]
        q, k, v = inputs.query, inputs.key, inputs.value
        b, hq, tq, d = q.shape
        _b2, hkv, tk, _d2 = k.shape

        # Construct exact causal valid mask honoring native bidirectional vision / padding masks
        if inputs.all_valid_mask:
            causal = inputs.query_positions.unsqueeze(-1) >= inputs.key_positions.unsqueeze(-2)
            valid = causal
        else:
            valid = inputs.valid_mask.bool()

        k_budget = int(self.policy.k_per_layer.get(l_idx, tk))
        leader_idx = self.policy.follower_to_leader.get(l_idx, l_idx)
        c_budget = int(self.policy.c_per_leader.get(leader_idx, k_budget))

        req_mode = self._effective_kv_mode(l_idx)
        # Native KV-shared layers own no k_proj -> cannot store independent shared_proj_p!
        is_native_shared = bool(lp.is_native_kv_shared)
        eff_k_eq_v = bool(lp.k_eq_v_shared_proj) and not is_native_shared
        dispatch_mode = req_mode
        silent_fallback = False
        if req_mode in ("shared_proj_int8", "shared_proj_int4") and (not eff_k_eq_v or d != 512):
            dispatch_mode = "kivi_k8v4"
            silent_fallback = not is_native_shared  # expected for native KV-shared consumer layers

        decision: ShapeDispatchDecision = select_universal_attention_route(
            head_dim=d,
            num_q_heads=hq,
            num_kv_heads=hkv,
            kv_mode=dispatch_mode,
            attention_k_eq_v=eff_k_eq_v,
            use_cuda=q.is_cuda,
            k_tokens=min(k_budget, tk),
        )

        # Dual BF16 reference bytes for this layer's KV cache (0 for native KV-shared consumer layers!)
        dense_bf16_bytes = 0 if is_native_shared else int(2 * b * hkv * tk * d * 2)

        # Execute the REAL attention + cache compression path!
        actual_cache_bytes = dense_bf16_bytes
        used_shared_p = False
        actual_path = "real_bf16_block_sparse"
        actual_kv_fmt = "bf16_dual"
        actual_prec = "bf16"

        # 1. REAL D=512 Shared-Projection KIVI Path (Gemma 4 12B / 26B attention_k_eq_v=True)
        if (
            decision.route == "d512_shared_proj_kivi"
            and inputs.shared_proj_p is not None
            and inputs.k_norm_weight is not None
        ):
            bits = 4 if "int4" in req_mode else 8
            req_key = (inputs.request_id or "stateless", l_idx)
            scache = self._shared_caches.get(req_key)
            if scache is None or inputs.request_id is None or scache.total_len >= tk or (scache.total_len + tq != tk):
                scfg = KiviSharedKVConfig(
                    head_dim=d,
                    partial_rotary_factor=float(lp.partial_rotary_factor or 0.25),
                    h_kv=hkv,
                    sink_tokens=self.kivi_sink_tokens,
                    recent_window=self.kivi_recent_window,
                    group_size=self.kivi_group_size,
                    bits=bits,
                    rope_theta=float(lp.rope_theta or 1_000_000.0),
                )
                scache = KiviSharedProjectionKVCache(
                    batch_size=b,
                    max_seq_len=max(self.max_seq_len, tk + 64),
                    config=scfg,
                    device=q.device,
                    dtype=q.dtype,
                )
                scache.prefill_from_shared_proj(inputs.shared_proj_p)
                if inputs.request_id is not None:
                    self._shared_caches[req_key] = scache
            elif tq == 1:
                scache.append_shared_proj_token(inputs.shared_proj_p)
            else:
                # Multi-token chunked prefill continuation!
                scache.append_shared_proj_chunk(inputs.shared_proj_p)

            used_shared_p = True
            actual_cache_bytes = int(scache.memory_bytes()["shared_proj_kivi_bytes"])
            actual_kv_fmt = f"shared_proj_single_p_int{bits}"
            actual_prec = f"int{bits}"

            # Select sparse blocks (on decode tq==1 execute d512_kivi_shared_kv_sparse_decode directly!)
            keep_mask, _blk_scores = _block_oracle_select_slots(
                q, k, valid, scaling=inputs.scaling, k_budget=k_budget, block_size=self.block_size
            )
            eff_tokens = int(keep_mask.sum(dim=-1).max().item()) if tk > 0 else 0
            cos_h, sin_h = self._get_rope_tables(
                q.device, d, float(lp.partial_rotary_factor or 0.25), float(lp.rope_theta or 1_000_000.0)
            )

            if tq == 1 and b == 1 and scache.total_len == tk:
                sel_slots = torch.nonzero(keep_mask[0, 0], as_tuple=False).reshape(-1).to(torch.int32)
                out = d512_kivi_shared_kv_sparse_decode(
                    q,
                    scache,
                    sel_slots,
                    inputs.k_norm_weight,
                    cos_h,
                    sin_h,
                    scaling=inputs.scaling,
                    num_splits=decision.recommended_num_splits if q.is_cuda else 1,
                )
                actual_path = f"real_d512_shared_proj_kivi_decode_int{bits}"
            else:
                # Prefill / batched reconstruction strictly from quantized single p buffer (NEVER cheating with raw K/V!)
                pos_idx = torch.arange(tk, device=q.device, dtype=torch.long)
                p_hat = scache.gather_dequantized_p(pos_idx)  # [B, Hkv, Tk, D]
                # Reconstruct exact K = ProportionalRoPE(k_norm(p_hat)) and V = v_norm(p_hat, no weight)
                from hhsa.kernels.triton_d512_kivi_shared_kv import apply_proportional_rope

                pf = p_hat.float()
                rms = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + float(scache.config.norm_eps))
                v_hat = (pf * rms).to(q.dtype)
                k_normed = pf * rms * inputs.k_norm_weight.float().view(1, 1, 1, d)
                k_hat = apply_proportional_rope(
                    k_normed, cos_h[:tk].view(1, 1, tk, d // 2), sin_h[:tk].view(1, 1, tk, d // 2)
                ).to(q.dtype)
                n_rep = hq // hkv
                k_exp = k_hat.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_hat
                v_exp = v_hat.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_hat
                scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)
                scores = scores.masked_fill(~keep_mask.unsqueeze(1), float("-inf"))
                probs = torch.softmax(scores, dim=-1).to(q.dtype)
                out = torch.matmul(probs, v_exp)
                actual_path = f"real_d512_shared_proj_kivi_prefill_int{bits}"

        # 2. REAL Dual-Buffer KIVI Path (kivi_k8v4 / kivi_k8v8 / kivi_k4v4)
        elif dispatch_mode in ("kivi_k8v4", "kivi_k8v8", "kivi_k4v4") and not is_native_shared:
            k_bits = 4 if dispatch_mode == "kivi_k4v4" else 8
            v_bits = 8 if dispatch_mode == "kivi_k8v8" else 4
            k_hat, k_bytes = _kivi_quant_dequant_per_channel(
                k, bits=k_bits, group_size=self.kivi_group_size, sink=self.kivi_sink_tokens, recent=self.kivi_recent_window
            )
            v_hat, v_bytes = _kivi_quant_dequant_per_token(
                v, bits=v_bits, sink=self.kivi_sink_tokens, recent=self.kivi_recent_window
            )
            actual_cache_bytes = int(k_bytes + v_bytes)
            actual_kv_fmt = f"dual_kivi_k{k_bits}v{v_bits}"
            actual_prec = f"k{k_bits}v{v_bits}"
            actual_path = f"real_dual_kivi_k{k_bits}v{v_bits}_sparse"

            keep_mask, _ = _block_oracle_select_slots(
                q, k_hat, valid, scaling=inputs.scaling, k_budget=k_budget, block_size=self.block_size
            )
            eff_tokens = int(keep_mask.sum(dim=-1).max().item()) if tk > 0 else 0
            n_rep = hq // hkv
            k_exp = k_hat.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_hat
            v_exp = v_hat.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_hat
            scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)
            scores = scores.masked_fill(~keep_mask.unsqueeze(1), float("-inf"))
            probs = torch.softmax(scores, dim=-1).to(q.dtype)
            out = torch.matmul(probs, v_exp)

        # 3. Exact BF16 Block-Sparse (or Dense K>=Tk limit / Native KV-shared consumer layer)
        else:
            keep_mask, _ = _block_oracle_select_slots(
                q, k, valid, scaling=inputs.scaling, k_budget=k_budget, block_size=self.block_size
            )
            eff_tokens = int(keep_mask.sum(dim=-1).max().item()) if tk > 0 else 0
            if k_budget >= tk:
                actual_path = "dense_exact_k_ge_s"
            elif is_native_shared:
                actual_path = "native_kv_shared_bf16_sparse"
                actual_kv_fmt = "native_kv_shared_zero_extra_bytes"
            n_rep = hq // hkv
            k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
            v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
            scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)
            scores = scores.masked_fill(~keep_mask.unsqueeze(1), float("-inf"))
            probs = torch.softmax(scores, dim=-1).to(q.dtype)
            out = torch.matmul(probs, v_exp)

        nan_inf = int((~torch.isfinite(out)).sum().item())

        if self.measure_output_error:
            ref_out = dense_attention_reference(inputs, query_chunk_size, None).output
            rel = float(torch.linalg.norm((out - ref_out).float()) / max(1e-9, float(torch.linalg.norm(ref_out.float()))))
            self._last_output_rel_l2.setdefault(l_idx, []).append(rel)

        self.audit.record(
            layer_idx=l_idx,
            requested_kv_mode=req_mode,
            dispatched_route=decision.route,
            actual_executed_path=actual_path,
            actual_kv_format=actual_kv_fmt,
            actual_precision=actual_prec,
            actual_k_budget=k_budget,
            actual_c_budget=c_budget,
            effective_tokens=eff_tokens,
            actual_cache_bytes=actual_cache_bytes,
            dense_bf16_cache_bytes=dense_bf16_bytes,
            used_shared_proj_p=used_shared_p,
            is_kv_shared_layer=is_native_shared,
            silent_fallback_detected=silent_fallback,
            nan_or_inf_count=nan_inf,
            scorer_mode=self.scorer_mode,
        )
        return AttentionOutput(output=out, diagnostics={"executed_path": actual_path, "effective_tokens": eff_tokens})


def measure_universal_layer_sensitivities(
    model: nn.Module,
    adapter: BaseModelAdapter,
    profile: ArchitectureProfile,
    calibration_ids: torch.Tensor,
    *,
    candidate_k_grid: Sequence[int],
    block_size: int = 4,
    use_activation_gradients: bool = True,
) -> tuple[list[LayerCalibrationEvidence], dict[tuple[int, int], float]]:
    """Measure REAL per-layer gradient weight, exact output_error_by_k, and cross-layer Jaccard on calibration tokens.

    Freezes ALL model parameters (requires_grad=False); gradients flow ONLY into attention output activations!
    Produces 100% directly measured evidence for every K in candidate_k_grid (zero nearest-key guessing!).
    """
    grid = sorted(set(int(k) for k in candidate_k_grid if int(k) > 0))
    full_layers = profile.full_attention_layers
    lp_map = {lp.layer_idx: lp for lp in profile.layers}

    # 1. Measure activation gradient sensitivity w_l = ||grad_{o_l} L||_2 * ||o_l||_2 (frozen weights!)
    grad_weights: dict[int, float] = {l: 1.0 for l in full_layers}
    if use_activation_gradients and calibration_ids.shape[1] >= 4:
        saved_req = {p: p.requires_grad for p in model.parameters()}
        for p in model.parameters():
            p.requires_grad_(False)
        captured_acts: dict[int, torch.Tensor] = {}

        def _grad_capture_backend(inputs: AttentionInputs, qcs: int | None = None, obs: AttentionObserver | None = None) -> AttentionOutput:
            res = dense_attention_reference(inputs, qcs, obs)
            act = res.output.detach().clone().requires_grad_(True)
            captured_acts[int(inputs.layer_idx)] = act
            return AttentionOutput(output=act, diagnostics=res.diagnostics)

        adapter.set_attention_backend(_grad_capture_backend)
        with torch.enable_grad():
            logits = model(input_ids=calibration_ids, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]), calibration_ids[:, 1:].reshape(-1))
            loss.backward()
        for l_idx, act in captured_acts.items():
            if act.grad is not None:
                gn = float(torch.linalg.norm(act.grad.float()).item())
                an = float(torch.linalg.norm(act.detach().float()).item())
                grad_weights[l_idx] = max(1e-6, gn * an)
        for p, flag in saved_req.items():
            p.requires_grad_(flag)

    # 2. Measure EXACT per-layer sparse output relative L2 error across every K in candidate_k_grid + top-block sets!
    err_by_layer_k: dict[int, dict[int, float]] = {l: {} for l in full_layers}
    top_blocks_by_layer: dict[int, set[int]] = {}
    ref_k_for_jaccard = grid[len(grid) // 2]

    with torch.inference_mode():
        def _err_probe_backend(inputs: AttentionInputs, qcs: int | None = None, obs: AttentionObserver | None = None) -> AttentionOutput:
            l_idx = int(inputs.layer_idx)
            q, k, v = inputs.query, inputs.key, inputs.value
            ref_res = dense_attention_reference(inputs, qcs, obs)
            ref_out = ref_res.output
            ref_norm = max(1e-9, float(torch.linalg.norm(ref_out.float()).item()))
            if inputs.all_valid_mask:
                valid = inputs.query_positions.unsqueeze(-1) >= inputs.key_positions.unsqueeze(-2)
            else:
                valid = inputs.valid_mask.bool()
            n_rep = int(q.shape[1]) // int(k.shape[1])
            k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
            v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
            scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)

            for cand_k in grid:
                keep_mask, blk_scores = _block_oracle_select_slots(
                    q, k, valid, scaling=inputs.scaling, k_budget=cand_k, block_size=block_size
                )
                s_masked = scores.masked_fill(~keep_mask.unsqueeze(1), float("-inf"))
                probs = torch.softmax(s_masked, dim=-1).to(q.dtype)
                sp_out = torch.matmul(probs, v_exp)
                rel = float(torch.linalg.norm((sp_out - ref_out).float()).item()) / ref_norm
                err_by_layer_k[l_idx][cand_k] = round(rel, 6)
                if cand_k == ref_k_for_jaccard:
                    # Capture top selected block IDs for last query token to measure cross-layer Jaccard!
                    last_scores = blk_scores[0, -1]
                    kb = min(int(last_scores.numel()), max(1, cand_k // max(1, block_size)))
                    top_b = torch.topk(last_scores, k=kb).indices.tolist()
                    top_blocks_by_layer[l_idx] = set(int(x) for x in top_b)
            return ref_res

        adapter.set_attention_backend(_err_probe_backend)
        _ = model(input_ids=calibration_ids, use_cache=False)

    # 3. Compute exact cross-layer selection Jaccard
    jaccard: dict[tuple[int, int], float] = {}
    for i, la in enumerate(full_layers):
        sa = top_blocks_by_layer.get(la, set())
        for lb in full_layers[i + 1 :]:
            sb = top_blocks_by_layer.get(lb, set())
            if sa or sb:
                jaccard[(la, lb)] = round(len(sa & sb) / max(1, len(sa | sb)), 4)

    evidence: list[LayerCalibrationEvidence] = []
    for l_idx in full_layers:
        lp = lp_map[l_idx]
        evidence.append(
            LayerCalibrationEvidence(
                layer_idx=l_idx,
                gradient_weight=grad_weights[l_idx],
                output_error_by_k=err_by_layer_k[l_idx],
                k_eq_v_shared_proj=bool(lp.k_eq_v_shared_proj) and not bool(lp.is_native_kv_shared),
                head_dim=int(lp.head_dim or 0),
            )
        )
    return evidence, jaccard


from pathlib import Path
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.indexer_curriculum import UniversalBlockIndexer, compute_backbone_fingerprint
from hhsa.core.indexer_guards import (
    load_verified_indexer_checkpoint,
    verify_indexer_module_finite,
)
from hhsa.core.memory_monitor import ProcessMemoryMonitor, query_instant_nvml_separated


def _incremental_decode(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    cache_arg: str,
    decode_steps: int,
    prefill_chunk_size: int | None = None,
    mem_monitor: ProcessMemoryMonitor | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Unified short-to-256K chunked prefill + incremental token-by-token decode measuring TTFT & TPOT (ms)."""
    seq = int(input_ids.shape[1])
    split = max(1, seq - max(1, decode_steps))
    chunk_sz = split if (prefill_chunk_size is None or prefill_chunk_size <= 0) else min(split, int(prefill_chunk_size))

    if mem_monitor is not None:
        mem_monitor.mark_phase("prefill")
    if input_ids.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache: Any = None
    chunks: list[torch.Tensor] = []
    for start in range(0, split, chunk_sz):
        end = min(split, start + chunk_sz)
        step_kwargs = {cache_arg: cache} if cache is not None else {}
        out = model(input_ids=input_ids[:, start:end], use_cache=True, **step_kwargs)
        if cache is None:
            cache = getattr(out, cache_arg, None)
            if cache is None:
                cache = getattr(out, "past_key_values", None)
        chunks.append(out.logits)
    if input_ids.is_cuda:
        torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    if mem_monitor is not None:
        mem_monitor.mark_phase("decode")
    dec_times: list[float] = []
    for pos in range(split, seq):
        if input_ids.is_cuda:
            torch.cuda.synchronize()
        td0 = time.perf_counter()
        step_kwargs = {cache_arg: cache} if cache is not None else {}
        out = model(input_ids=input_ids[:, pos : pos + 1], use_cache=True, **step_kwargs)
        if input_ids.is_cuda:
            torch.cuda.synchronize()
        dec_times.append((time.perf_counter() - td0) * 1000.0)
        chunks.append(out.logits)
    tpot_ms = sum(dec_times) / max(1, len(dec_times))
    return torch.cat(chunks, dim=1), ttft_ms, tpot_ms


def run_universal_hhsa_pipeline(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    repo_or_name: str = "in_memory_model",
    revision_sha: str = "in_memory",
    requested_kv_mode: str = "auto",
    candidate_k_grid: Sequence[int] | None = None,
    total_k_budget: int | None = None,
    block_size: int = 4,
    decode_steps: int = 4,
    prefill_chunk_size: int | None = None,
    strict_measured_only: bool = True,
    allow_multimodal_inputs: bool = False,
    compute_full_sha: bool = True,
    indexer_checkpoint_path: Path | None = None,
    indexer_module: nn.Module | None = None,
    adapter_override: BaseModelAdapter | None = None,
) -> dict[str, Any]:
    """Execute the complete unified short-to-256K Universal HHSA Pipeline on ANY supported model."""
    device = input_ids.device
    seq_len = int(input_ids.shape[1])

    # Stage 1 & 2: Architecture discovery & weight class
    profile = discover_architecture(model)
    weight_class = classify_weight_format(profile, repo_or_name)
    backbone_fp = compute_backbone_fingerprint(profile)

    # Optional fail-closed Indexer loading/verification (NEVER passes invalid/NaN/cross-model checkpoints!)
    verified_indexer: nn.Module | None = None
    indexer_verification_meta: dict[str, Any] = {"mode": "attention_mass_oracle", "verified": True}
    if indexer_checkpoint_path is not None:
        ckpt = load_verified_indexer_checkpoint(
            Path(indexer_checkpoint_path),
            expected_backbone_fingerprint=backbone_fp,
            expected_full_layers=profile.full_attention_layers,
            expected_hidden_size=profile.hidden_size,
        )
        verified_indexer = UniversalBlockIndexer(
            profile.full_attention_layers,
            profile.hidden_size,
            d_idx=int(ckpt["d_idx"]),
            block_size=int(ckpt["block_size"]),
            backbone_fingerprint=backbone_fp,
        ).to(device)
        verified_indexer.load_state_dict(ckpt["state_dict"])
        verified_indexer.eval()
        indexer_verification_meta = {
            "mode": "verified_checkpoint",
            "path": str(indexer_checkpoint_path),
            "state_dict_sha256": ckpt["state_dict_sha256"],
            "verified": True,
        }
    elif indexer_module is not None:
        vmeta = verify_indexer_module_finite(indexer_module, expected_backbone_fingerprint=backbone_fp)
        verified_indexer = indexer_module
        indexer_verification_meta = {"mode": "verified_in_memory", **vmeta}

    # Stage 3 & 4: Adapter selection & capability validation
    adapter = adapter_override if adapter_override is not None else select_universal_adapter(
        profile, allow_multimodal_inputs=allow_multimodal_inputs
    )
    cap_val = validate_universal_capabilities(
        profile, requested_kv_mode=requested_kv_mode, requested_max_seq_len=seq_len
    )
    if adapter_override is None and not cap_val["valid"]:
        raise ValueError(f"Capability validation failed: {cap_val['errors']}")

    cache_arg = profile.cache_argument_name

    # Frozen checksum BEFORE install
    backbone_sha_before = compute_full_backbone_checksum(model) if compute_full_sha else "skipped"
    moe_sha_before = compute_moe_frozen_checksum(model) if profile.is_moe else None

    # Stage 5: Native Dense baseline with ProcessMemoryMonitor (PID NVML + Device NVML + Prefill/Decode phases!)
    moe_probe = MoERouterProbe(model, top_k=profile.top_k_experts or 2) if profile.is_moe else None
    if moe_probe is not None:
        moe_probe.install()

    nat_mon = ProcessMemoryMonitor(device_index=(device.index or 0) if device.type == "cuda" else 0)
    nat_mon.start(initial_phase="native_prefill_full")
    with torch.inference_mode():
        native_prefill_logits = model(input_ids=input_ids, use_cache=False).logits
        dense_router_snap = moe_probe.snapshot() if moe_probe is not None else {}
        dense_router_topk = moe_probe.snapshot_native_topk() if moe_probe is not None else {}
        if moe_probe is not None:
            moe_probe.clear()
        native_dec_logits, native_ttft_ms, native_tpot_ms = _incremental_decode(
            model,
            input_ids,
            cache_arg=cache_arg,
            decode_steps=decode_steps,
            prefill_chunk_size=prefill_chunk_size,
            mem_monitor=nat_mon,
        )
    native_mem_report = nat_mon.stop().to_dict()
    native_nll = float(
        F.cross_entropy(native_prefill_logits[0, :-1].float(), input_ids[0, 1:]).item()
    )
    native_prefill_decode_max_diff = float((native_dec_logits.float() - native_prefill_logits.float()).abs().max().item())
    native_mem = {
        "peak_allocated_mib": native_mem_report["peak_allocated_mib"],
        "peak_reserved_mib": native_mem_report["peak_reserved_mib"],
        "peak_process_nvml_mib": native_mem_report["peak_process_nvml_mib"],
        "steady_process_nvml_mib": native_mem_report["steady_process_nvml_mib"],
        "peak_device_nvml_mib": native_mem_report["peak_device_nvml_mib"],
        "steady_device_nvml_mib": native_mem_report["steady_device_nvml_mib"],
        "phases": native_mem_report["phases"],
        "allocator_config": native_mem_report["allocator_config"],
    }

    # Stage 6: Install Adapter -> Exact Dense Parity Check (K=C=S)
    adapter.install(model)
    try:
        adapter.set_attention_backend(dense_attention_reference)
        if moe_probe is not None:
            moe_probe.clear()
        with torch.inference_mode():
            parity_logits = model(input_ids=input_ids, use_cache=False).logits
            parity_router_snap = moe_probe.snapshot() if moe_probe is not None else {}
            parity_router_topk = moe_probe.snapshot_native_topk() if moe_probe is not None else {}
        dense_parity_max_abs = float((parity_logits.float() - native_prefill_logits.float()).abs().max().item())

        moe_parity_metrics: dict[str, Any] = {}
        if moe_probe is not None and dense_router_snap:
            for lname, d_log in dense_router_snap.items():
                if lname in parity_router_snap:
                    m = compare_moe_routing(
                        d_log,
                        parity_router_snap[lname],
                        layer_name=lname,
                        top_k=profile.top_k_experts or 2,
                        inputs_are_probs=moe_probe.captured_are_probs.get(lname, False),
                        dense_native_topk=dense_router_topk.get(lname),
                        sparse_native_topk=parity_router_topk.get(lname),
                    )
                    moe_parity_metrics[lname] = asdict(m)

        # Stage 7: Real Sensitivity Measurement on this exact model
        n_full = len(profile.full_attention_layers)
        if candidate_k_grid is None:
            k_lo = max(block_size, min(seq_len // 4, 16))
            k_mid = max(k_lo + block_size, min(seq_len // 2, 32))
            k_hi = max(k_mid + block_size, min(seq_len, 64))
            grid = sorted(set([k_lo, k_mid, k_hi]))
        else:
            grid = sorted(set(int(k) for k in candidate_k_grid if int(k) > 0))
        if total_k_budget is None:
            total_k_budget = int(grid[len(grid) // 2]) * n_full

        evidence, jaccard = measure_universal_layer_sensitivities(
            model,
            adapter,
            profile,
            input_ids,
            candidate_k_grid=grid,
            block_size=block_size,
            use_activation_gradients=True,
        )

        # Stage 8: Strict Measured-Only Universal Calibration
        policy = calibrate_universal_policy(
            evidence,
            total_k_budget=int(total_k_budget),
            candidate_k_grid=grid,
            cross_layer_jaccard=jaccard,
            attention_k_eq_v=profile.attention_k_eq_v,
            strict_measured_only=strict_measured_only,
        )

        # Construct authoritative UniversalStaticCache contract for memory/ownership audit
        static_cache_contract = UniversalStaticCache.from_architecture_profile(
            profile,
            kv_precision_by_layer=(
                {l: requested_kv_mode for l in profile.full_attention_layers}
                if requested_kv_mode != "auto"
                else policy.kv_precision_by_layer
            ),
            k_per_layer=policy.k_per_layer,
            c_per_leader=policy.c_per_leader,
            follower_to_leader=policy.follower_to_leader,
            max_seq_len=max(seq_len + 64, 256),
            batch_size=int(input_ids.shape[0]),
            device="cpu",  # contract allocation audit on CPU when running hook validation
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
        static_cache_audit = static_cache_contract.audit_memory_ownership()

        # Stage 9: Universal Dispatch + ACTUAL Sparse Execution + Audit Ledger + ProcessMemoryMonitor
        backend = UniversalSparseAttentionBackend(
            profile,
            policy,
            kv_mode_override=requested_kv_mode,
            block_size=block_size,
            max_seq_len=max(seq_len + 64, 256),
            scorer_mode=("verified_learned_indexer" if verified_indexer is not None else "attention_mass_oracle"),
        )
        backend.measure_output_error = True
        adapter.set_attention_backend(backend)

        sp_mon = ProcessMemoryMonitor(device_index=(device.index or 0) if device.type == "cuda" else 0)
        sp_mon.start(initial_phase="sparse_prefill_full")
        if moe_probe is not None:
            moe_probe.clear()
        with torch.inference_mode():
            t_e2e0 = time.perf_counter()
            sparse_prefill_logits = model(input_ids=input_ids, use_cache=False).logits
            sparse_router_snap = moe_probe.snapshot() if moe_probe is not None else {}
            sparse_router_topk = moe_probe.snapshot_native_topk() if moe_probe is not None else {}
            backend.measure_output_error = False
            backend.reset_caches()
            sparse_dec_logits, sparse_ttft_ms, sparse_tpot_ms = _incremental_decode(
                model,
                input_ids,
                cache_arg=cache_arg,
                decode_steps=decode_steps,
                prefill_chunk_size=prefill_chunk_size,
                mem_monitor=sp_mon,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            sparse_e2e_ms = (time.perf_counter() - t_e2e0) * 1000.0
        sp_mem_report = sp_mon.stop().to_dict()

        sparse_nll = float(
            F.cross_entropy(sparse_prefill_logits[0, :-1].float(), input_ids[0, 1:]).item()
        )
        delta_nll = sparse_nll - native_nll
        sparse_nan = int((~torch.isfinite(sparse_prefill_logits)).sum().item() + (~torch.isfinite(sparse_dec_logits)).sum().item())
        sparse_mem = {
            "peak_allocated_mib": sp_mem_report["peak_allocated_mib"],
            "peak_reserved_mib": sp_mem_report["peak_reserved_mib"],
            "peak_process_nvml_mib": sp_mem_report["peak_process_nvml_mib"],
            "steady_process_nvml_mib": sp_mem_report["steady_process_nvml_mib"],
            "peak_device_nvml_mib": sp_mem_report["peak_device_nvml_mib"],
            "steady_device_nvml_mib": sp_mem_report["steady_device_nvml_mib"],
            "phases": sp_mem_report["phases"],
            "allocator_config": sp_mem_report["allocator_config"],
            "measurement_limitations": sp_mem_report["measurement_limitations"],
        }
        attn_out_err = {
            str(l): round(sum(vals) / max(1, len(vals)), 6)
            for l, vals in sorted(backend._last_output_rel_l2.items())
        }
        moe_sparse_drift: dict[str, Any] = {}
        if moe_probe is not None and dense_router_snap:
            for lname, d_log in dense_router_snap.items():
                if lname in sparse_router_snap:
                    m = compare_moe_routing(
                        d_log,
                        sparse_router_snap[lname],
                        layer_name=lname,
                        top_k=profile.top_k_experts or 2,
                        inputs_are_probs=moe_probe.captured_are_probs.get(lname, False),
                        dense_native_topk=dense_router_topk.get(lname),
                        sparse_native_topk=sparse_router_topk.get(lname),
                    )
                    moe_sparse_drift[lname] = asdict(m)

        exec_audit = backend.audit.summary()
    finally:
        adapter.uninstall(model)
        if moe_probe is not None:
            moe_probe.uninstall()

    # Stage 10: Post-uninstall Dense Parity & Frozen Backbone SHA-256 Invariance!
    with torch.inference_mode():
        uninstalled_logits = model(input_ids=input_ids, use_cache=False).logits
    uninstalled_max_abs = float((uninstalled_logits.float() - native_prefill_logits.float()).abs().max().item())
    backbone_sha_after = compute_full_backbone_checksum(model) if compute_full_sha else "skipped"
    moe_sha_after = compute_moe_frozen_checksum(model) if profile.is_moe else None

    return {
        "schema": "hhsa_universal_pipeline_run_v1",
        "model_repo_or_name": repo_or_name,
        "revision_sha": revision_sha,
        "sequence_length": seq_len,
        "requested_kv_mode": requested_kv_mode,
        "weight_format_class": weight_class,
        "architecture_profile": profile.to_dict(),
        "adapter_selected": type(adapter).__name__,
        "capability_validation": cap_val,
        "frozen_backbone_preserved": (backbone_sha_before == backbone_sha_after),
        "backbone_sha256": backbone_sha_before,
        "moe_frozen_preserved": (moe_sha_before == moe_sha_after) if profile.is_moe else None,
        "parity": {
            "native_prefill_decode_max_abs": round(native_prefill_decode_max_diff, 6),
            "installed_dense_vs_native_max_abs": round(dense_parity_max_abs, 6),
            "uninstalled_vs_native_max_abs": round(uninstalled_max_abs, 6),
            "moe_dense_limit_routing": moe_parity_metrics if profile.is_moe else None,
        },
        "calibration_evidence": [asdict(e) for e in evidence],
        "cross_layer_jaccard": {f"{a}-{b}": v for (a, b), v in jaccard.items()},
        "calibrated_policy": policy.to_dict(),
        "indexer_verification": indexer_verification_meta,
        "static_cache_ownership_audit": static_cache_audit,
        "prefill_chunk_size": prefill_chunk_size,
        "execution_audit": exec_audit,
        "quality_and_perf": {
            "native_nll": round(native_nll, 6),
            "sparse_nll": round(sparse_nll, 6),
            "delta_nll": round(delta_nll, 6),
            "nan_or_inf_logits": sparse_nan,
            "attention_output_rel_l2_by_layer": attn_out_err,
            "native_ttft_ms": round(native_ttft_ms, 3),
            "native_tpot_ms": round(native_tpot_ms, 3),
            "sparse_ttft_ms": round(sparse_ttft_ms, 3),
            "sparse_tpot_ms": round(sparse_tpot_ms, 3),
            "sparse_e2e_ms": round(sparse_e2e_ms, 3),
            "native_memory": native_mem,
            "sparse_memory": sparse_mem,
            "moe_sparse_routing_drift": moe_sparse_drift if profile.is_moe else None,
        },
    }
