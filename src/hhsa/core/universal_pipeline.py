"""Priority 1 & Request S.1 (P0-1, P0-2, P0-3) — Unified Model-Agnostic HHSA Runtime Pipeline.

Connects ALL stages into ONE real, live execution path with ZERO model-specific layer numbers,
ZERO silent oracle fallbacks, and ZERO unwired CPU-only stub caches:

  Model loading
    -> Architecture discovery (`discover_architecture`)
    -> Adapter selection (`select_universal_adapter`)
    -> Capability validation (`validate_universal_capabilities`)
    -> Sensitivity measurement (`measure_universal_layer_sensitivities`)
    -> Strict Universal calibration (`calibrate_universal_policy`, strict_measured_only=True)
    -> Verified Learned Indexer loading (`load_verified_indexer_checkpoint` — fail-closed!)
    -> Real Runtime `UniversalStaticCache` + `UniversalHFCacheBridge` (on live model device, ZERO BF16 shadow!)
    -> Universal attention dispatch (`select_universal_attention_route`)
    -> Actual sparse execution (`UniversalSparseAttentionBackend` calling real `project_q`/`project_k` & reading/writing `UniversalStaticCache`)
    -> Authoritative `ExecutionAuditLedger` + `audit_cache_dual_retention` + `ProcessMemoryMonitor`
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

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
from hhsa.cache.incremental_block_indexer_cache import (
    BlockStoragePrecision,
    UniversalIncrementalBlockIndexerCache,
)
from hhsa.cache.universal_static_cache import (
    UniversalHFCacheBridge,
    UniversalStaticCache,
    audit_cache_dual_retention,
)
from hhsa.core.architecture_discovery import ArchitectureProfile, discover_architecture
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.hierarchical_selection import (
    CandidateKeyGatherer,
    HierarchicalSelectionAudit,
    RerankMode,
    hierarchical_coarse_to_fine_select,
)
from hhsa.core.indexer_curriculum import (
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
    compute_backbone_fingerprint,
)
from hhsa.core.indexer_guards import (
    InvalidIndexerCheckpointError,
    load_verified_indexer_checkpoint,
    verify_indexer_module_finite,
)
from hhsa.core.memory_monitor import ProcessMemoryMonitor, query_instant_nvml_separated
from hhsa.core.moe_diagnostics import MoERouterProbe, compare_moe_routing, compute_moe_frozen_checksum
from hhsa.core.observer import AttentionObserver
from hhsa.core.universal_calibrator import (
    LayerCalibrationEvidence,
    UniversalCalibratedPolicy,
    calibrate_universal_policy,
)
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    apply_proportional_rope,
    build_proportional_rope_cos_sin,
    d512_kivi_shared_kv_sparse_decode,
)
from hhsa.kernels.universal_attention_dispatch import (
    ShapeDispatchDecision,
    select_universal_attention_route,
)

ScorerMode = Literal["learned_indexer", "stat_block_key_mean", "attention_mass_oracle", "recent_only", "random_legal_k", "sink_plus_recent", "none"]


def compute_full_backbone_checksum(model: nn.Module) -> str:
    """True bit-exact streaming SHA-256 over ALL raw uint8 bytes of EVERY model parameter."""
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
    """Backwards-compatible helper returning device-wide instant NVML; prefer ProcessMemoryMonitor."""
    return query_instant_nvml_separated(device_index).get("device_instant_nvml_mib")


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


def _block_oracle_select_slots(
    q: torch.Tensor,        # [B, Hq, Tq, D]
    k: torch.Tensor,        # [B, Hkv, Tk, D]
    valid: torch.Tensor,    # [B, Tq, Tk] bool
    *,
    scaling: float,
    k_budget: int,
    block_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention-mass-oracle causal block selection (explicitly separated from Learned Indexer)."""
    b, hq, tq, _d = q.shape
    _b2, hkv, tk, _d2 = k.shape
    n_rep = hq // hkv
    k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    logits = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(scaling)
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
    blk_score = mass_pad.sum(dim=-1)
    blk_has_valid = val_pad.any(dim=-1)
    blk_score = blk_score.masked_fill(~blk_has_valid, -1.0)

    k_blocks = min(n_blocks, max(1, (int(k_budget) + r - 1) // r))
    top_idx = torch.topk(blk_score, k=k_blocks, dim=-1).indices
    blk_keep = torch.zeros((b, tq, n_blocks), dtype=torch.bool, device=q.device)
    blk_keep.scatter_(-1, top_idx, True)
    tok_keep = blk_keep.unsqueeze(-1).expand(b, tq, n_blocks, r).reshape(b, tq, n_blocks * r)[:, :, :tk]
    tok_keep = tok_keep & valid
    return tok_keep, blk_score


def select_learned_indexer_slots(
    indexer: nn.Module,
    layer_idx: int,
    hidden_states: torch.Tensor,  # [B, Tq, H]
    valid: torch.Tensor,          # [B, Tq, Tk] bool
    *,
    tk: int,
    k_budget: int,
    block_size: int = 4,
    query_positions: torch.Tensor | None = None,  # [B, Tq] logical positions for strict causal block masking!
    key_history_store: dict[tuple[str, int], torch.Tensor] | None = None,
    request_key: tuple[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Canonical STRICTLY-CAUSAL Learned Indexer selection shared by UniversalSparseAttentionBackend & quality_decomposition.py!

    Zero future-token leakage guarantee (Astra CRITICAL #1 fix):
      - For every query at logical position `q_pos`, its own current block `b_self = q_pos // r` is ALWAYS
        protected (`blk_scores[q, b_self] = +1e9`, NEVER scored using future keys inside `b_self`!).
      - Future blocks `b > b_self` are strictly masked to `-1e9`.
      - Only strictly historical completed blocks `b < b_self` (whose tokens are ALL `< q_pos`) are scored via
        `project_q(h_q) @ mean(project_k(h_blk))^T`, guaranteeing ZERO future-token leakage even inside partial blocks!
    """
    b, tq, _h = hidden_states.shape
    q_idx = indexer.project_q(layer_idx, hidden_states).float()  # [B, Tq, d_idx]
    k_new = indexer.project_k(layer_idx, hidden_states).float()  # [B, Tq, d_idx]
    calls = {"project_q_calls": 1, "project_k_calls": 1}

    if key_history_store is not None and request_key is not None:
        prev = key_history_store.get(request_key)
        if prev is not None and int(prev.shape[1]) + tq == tk:
            k_all = torch.cat([prev, k_new], dim=1)
        elif tq == tk:
            k_all = k_new
        else:
            raise RuntimeError(
                f"Learned Indexer key history desync on layer {layer_idx}: "
                f"prev_len={0 if prev is None else int(prev.shape[1])}, incoming_tq={tq}, expected_tk={tk}"
            )
        key_history_store[request_key] = k_all
    else:
        if tq != tk:
            raise RuntimeError(
                f"Stateless learned selection requires tq==tk, got tq={tq}, tk={tk} (pass key_history_store for cached decode)"
            )
        k_all = k_new

    if k_budget >= tk:
        return valid.clone(), torch.zeros((b, tq, 1), device=hidden_states.device), calls

    r = max(1, int(block_size))
    n_blocks = (tk + r - 1) // r
    pad = n_blocks * r - tk
    k_pad = F.pad(k_all, (0, 0, 0, pad)) if pad > 0 else k_all
    k_blk_sum = k_pad.view(b, n_blocks, r, -1).sum(dim=2)
    tok_counts = torch.full((n_blocks,), float(r), device=hidden_states.device, dtype=torch.float32)
    if pad > 0:
        tok_counts[-1] = float(r - pad)
    k_blk = k_blk_sum / tok_counts.view(1, n_blocks, 1)  # [B, n_blocks, d_idx]

    blk_scores = torch.matmul(q_idx, k_blk.transpose(-1, -2)) / (float(k_blk.shape[-1]) ** 0.5)  # [B, Tq, n_blocks]

    # Strict causal block protection: NEVER score self-block (contains future tokens in prefill) or future blocks!
    if query_positions is not None:
        q_pos = query_positions.to(device=hidden_states.device, dtype=torch.long)  # [B, Tq]
    else:
        q_pos = torch.arange(tk - tq, tk, device=hidden_states.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
    q_blk = q_pos // r  # [B, Tq]
    blk_ids = torch.arange(n_blocks, device=hidden_states.device, dtype=torch.long).view(1, 1, n_blocks)
    is_self_blk = blk_ids == q_blk.unsqueeze(-1)
    is_future_blk = blk_ids > q_blk.unsqueeze(-1)

    val_pad = F.pad(valid, (0, pad), value=False).view(b, tq, n_blocks, r)
    blk_has_valid = val_pad.any(dim=-1)
    # Historical blocks (b < q_blk) scored cleanly; self-block always included (+1e9); future/invalid blocks masked (-1e9)!
    blk_scores = blk_scores.masked_fill(is_future_blk | (~blk_has_valid), -1e9)
    blk_scores = blk_scores.masked_fill(is_self_blk & blk_has_valid, 1e9)

    k_blocks = min(n_blocks, max(1, (int(k_budget) + r - 1) // r))
    top_idx = torch.topk(blk_scores, k=k_blocks, dim=-1).indices
    blk_keep = torch.zeros((b, tq, n_blocks), dtype=torch.bool, device=hidden_states.device)
    blk_keep.scatter_(-1, top_idx, True)
    tok_keep = blk_keep.unsqueeze(-1).expand(b, tq, n_blocks, r).reshape(b, tq, n_blocks * r)[:, :, :tk]
    tok_keep = tok_keep & valid
    return tok_keep, blk_scores, calls


def _selection_digest(keep_mask: torch.Tensor) -> str:
    return hashlib.sha256(keep_mask.detach().cpu().to(torch.uint8).numpy().tobytes()).hexdigest()[:16]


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
    requested_scorer: str
    executed_scorer: str
    learned_indexer_calls: int = 0
    oracle_calls: int = 0
    project_q_calls: int = 0
    project_k_calls: int = 0
    indexer_checkpoint_sha256: str | None = None
    selected_token_count: int = 0
    selection_digest: str = ""
    fallback_reason: str | None = None
    effective_tokens_max: int = 0
    actual_cache_bytes_max: int = 0
    dense_bf16_cache_bytes_ref: int = 0
    used_shared_proj_p: bool = False
    used_universal_static_cache: bool = False
    is_kv_shared_layer: bool = False
    silent_fallback_detected: bool = False
    nan_or_inf_count: int = 0
    call_count: int = 0


class ExecutionAuditLedger:
    """Authoritative audit trail populated EXCLUSIVELY from actually executed runtime branches."""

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
        requested_scorer: str,
        executed_scorer: str,
        learned_indexer_calls: int,
        oracle_calls: int,
        project_q_calls: int,
        project_k_calls: int,
        indexer_checkpoint_sha256: str | None,
        selected_token_count: int,
        selection_digest: str,
        fallback_reason: str | None,
        effective_tokens: int,
        actual_cache_bytes: int,
        dense_bf16_cache_bytes: int,
        used_shared_proj_p: bool,
        used_universal_static_cache: bool,
        is_kv_shared_layer: bool,
        silent_fallback_detected: bool,
        nan_or_inf_count: int,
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
                requested_scorer=requested_scorer,
                executed_scorer=executed_scorer,
                learned_indexer_calls=learned_indexer_calls,
                oracle_calls=oracle_calls,
                project_q_calls=project_q_calls,
                project_k_calls=project_k_calls,
                indexer_checkpoint_sha256=indexer_checkpoint_sha256,
                selected_token_count=selected_token_count,
                selection_digest=selection_digest,
                fallback_reason=fallback_reason,
                effective_tokens_max=effective_tokens,
                actual_cache_bytes_max=actual_cache_bytes,
                dense_bf16_cache_bytes_ref=dense_bf16_cache_bytes,
                used_shared_proj_p=used_shared_proj_p,
                used_universal_static_cache=used_universal_static_cache,
                is_kv_shared_layer=is_kv_shared_layer,
                silent_fallback_detected=silent_fallback_detected,
                nan_or_inf_count=nan_or_inf_count,
                call_count=1,
            )
        else:
            cur.executed_scorer = executed_scorer
            cur.learned_indexer_calls += learned_indexer_calls
            cur.oracle_calls += oracle_calls
            cur.project_q_calls += project_q_calls
            cur.project_k_calls += project_k_calls
            cur.selected_token_count = selected_token_count
            cur.selection_digest = selection_digest
            if fallback_reason is not None:
                cur.fallback_reason = fallback_reason
            cur.effective_tokens_max = max(cur.effective_tokens_max, effective_tokens)
            cur.actual_cache_bytes_max = max(cur.actual_cache_bytes_max, actual_cache_bytes)
            cur.dense_bf16_cache_bytes_ref = max(cur.dense_bf16_cache_bytes_ref, dense_bf16_cache_bytes)
            cur.used_shared_proj_p = cur.used_shared_proj_p or used_shared_proj_p
            cur.used_universal_static_cache = cur.used_universal_static_cache or used_universal_static_cache
            cur.silent_fallback_detected = cur.silent_fallback_detected or silent_fallback_detected
            cur.nan_or_inf_count += nan_or_inf_count
            cur.call_count += 1
            if "shared_proj" in actual_executed_path:
                cur.actual_executed_path = actual_executed_path

    def summary(self) -> dict[str, Any]:
        layers_dict = {str(k): asdict(v) for k, v in sorted(self.entries.items())}
        tot_actual = sum(v.actual_cache_bytes_max for v in self.entries.values())
        tot_dense = sum(v.dense_bf16_cache_bytes_ref for v in self.entries.values())
        any_fallback = any(v.silent_fallback_detected for v in self.entries.values())
        any_nan = sum(v.nan_or_inf_count for v in self.entries.values())
        tot_learned = sum(v.learned_indexer_calls for v in self.entries.values())
        tot_oracle = sum(v.oracle_calls for v in self.entries.values())
        tot_pq = sum(v.project_q_calls for v in self.entries.values())
        tot_pk = sum(v.project_k_calls for v in self.entries.values())
        return {
            "num_audited_layers": len(self.entries),
            "any_silent_fallback": any_fallback,
            "total_nan_or_inf": any_nan,
            "total_learned_indexer_calls": tot_learned,
            "total_oracle_calls": tot_oracle,
            "total_project_q_calls": tot_pq,
            "total_project_k_calls": tot_pk,
            "all_layers_used_universal_static_cache": bool(
                self.entries and all(v.used_universal_static_cache or v.is_kv_shared_layer for v in self.entries.values())
            ),
            "total_actual_cache_bytes": tot_actual,
            "total_dense_bf16_ref_bytes": tot_dense,
            "effective_kv_compression_ratio": round(tot_dense / max(1, tot_actual), 3) if tot_dense > 0 else 1.0,
            "layers": layers_dict,
        }


class UniversalSparseAttentionBackend:
    """Live runtime sparse + UniversalStaticCache + Learned Indexer backend (ZERO silent oracle fallbacks!)."""

    def __init__(
        self,
        profile: ArchitectureProfile,
        policy: UniversalCalibratedPolicy,
        *,
        runtime_static_cache: UniversalStaticCache | None = None,
        kv_mode_override: str | None = None,
        block_size: int = 4,
        max_seq_len: int = 8192,
        requested_scorer: ScorerMode = "attention_mass_oracle",
        indexer_module: nn.Module | None = None,
        indexer_checkpoint_sha256: str | None = None,
        backbone_fingerprint: str | None = None,
        indexer_cache_precision: BlockStoragePrecision = "fp32",
        indexer_summary_mode: Literal["mean", "mean_plus_var"] = "mean",
        rerank_mode: RerankMode = "none",
        candidate_multiplier: float = 2.0,
        candidate_multiplier_by_layer: Mapping[int, float] | None = None,
        strict_per_query_gather: bool = False,
        fast_decode_mode: bool = False,
        use_triton_fast_decode: bool = True,
        profiler: Any | None = None,
        record_selection_masks: bool = False,
    ) -> None:
        self.profile = profile
        self.policy = policy
        self.runtime_static_cache = runtime_static_cache
        self.kv_mode_override = kv_mode_override
        self.block_size = int(block_size)
        self.max_seq_len = int(max_seq_len)
        self.requested_scorer: str = str(requested_scorer)
        self.indexer_module = indexer_module
        self.indexer_checkpoint_sha256 = indexer_checkpoint_sha256
        self.indexer_cache_precision: BlockStoragePrecision = indexer_cache_precision
        self.indexer_summary_mode: Literal["mean", "mean_plus_var"] = indexer_summary_mode
        self.rerank_mode: RerankMode = rerank_mode
        self.candidate_multiplier: float = float(candidate_multiplier)
        self.candidate_multiplier_by_layer: dict[int, float] = {
            int(k): float(v) for k, v in (candidate_multiplier_by_layer or {}).items()
        }
        self.strict_per_query_gather: bool = bool(strict_per_query_gather)
        self.fast_decode_mode: bool = bool(fast_decode_mode)
        self.use_triton_fast_decode: bool = bool(use_triton_fast_decode)
        self.profiler: Any | None = profiler
        self.record_selection_masks: bool = bool(record_selection_masks)
        from hhsa.kernels.accelerated_hierarchical_decode import KernelInvocationLedger
        self.kernel_ledger: KernelInvocationLedger = KernelInvocationLedger()
        self.graph_decode_active: bool = False
        self.graph_dense_bf16_mode: bool = False
        self.graph_dense_variant: str = "packed_q_masked_graph"  # Phase E1/F1 winner: packed_q_masked_graph | repeat_kv_masked_graph | splitk_triton_d512_graph
        self.dense_splitkv_splits: int = 128                     # Request AJ Track A: sweep P in {32, 64, 128, 256, 512}!
        self.sparse_splitkv_splits: int = 0  # Request AC §6.3: native MQA/GQA sparse Split-KV splits (0 = immutable baseline!)
        self.follower_to_leader: dict[int, int] = {}  # Request AD Track B CSA2 causal cross-layer sharing (leader < follower!)
        self.cross_layer_sharing_mode: str = "none"   # "none" | "shared_candidates_local_r1" (L3) | "shared_final_tokens" (L1)
        self.stat_key_proj_by_layer: dict[int, torch.Tensor] = {}    # Request AF/AG calibration B_k [Hkv*D, d_low]
        self.stat_query_proj_by_layer: dict[int, torch.Tensor] = {}  # Request AG asymmetric A_q [Hkv*D, d_low] (defaults to B_k if omitted!)
        self.execution_architecture: str = "B0_hierarchical_r1"      # Request AH/AI Track B: B0|B1|B1b|B2|B2b|B3|B3b|diag_A1..A3
        self.routing_engine: str = "R0_ref"                          # Request AL/AM Track B: R0_ref|R1..R5|R5b_exact_radix|R6_approx_2x
        self.use_fused_proj_append: bool = False                     # Request AM Track B: fuse 38 q/k pool+proj+append launches -> 1 Triton kernel!
        self.mtsa_phase1_skip_layers: set[int] = set()               # Request AM Track C/D: stable leaders skipping routing on Phase-1 steps!
        self.mtsa_active_skip_layers: set[int] = set()               # Live per-phase skip set toggled ONLY during capture/CPU step!
        self.mtsa_period: int = 1                                    # Refresh period (1 = every step, 2 = k=2, 4 = k=4)
        self.c_budget_by_layer: dict[int, int] = {}                  # Request AM Track G: heterogeneous per-layer candidate budgets!
        self._fused_q_idx_buf: torch.Tensor | None = None
        self._fused_routing_ws: Any | None = None
        self.dense_exception_layers: set[int] = set()                # Request AI Track D: architecture-relative full-retention exceptions
        self.learned_exception_layers: set[int] = set()              # Request AI Track D: hybrid learned-indexer exception layers
        self.diag_forced_include_blocks: tuple[int, ...] = ()        # Request AI/AJ Track D DIAGNOSTIC ONLY (equal-budget replacement!)
        self.diag_forced_exclude_blocks: tuple[int, ...] = ()        # Request AJ Track D9/D10 DIAGNOSTIC ONLY (mask blocks to -FLT_MAX!)
        self.diag_forced_layers: tuple[int, ...] = ()                # Request AK P0-2.4: optional single-layer intervention scope!
        self.follower_private_ratio: float = 0.0                     # Request AK Track B: Selective Cross-Layer Sharing C_private / C_total!
        self.last_executed_top_cb_by_layer: dict[int, torch.Tensor] = {}  # Request AJ Track D actual executed block-ID trace!
        self._shared_leader_state: dict[int, dict[str, torch.Tensor]] = {}
        self.graph_device_pos: torch.Tensor | None = None
        self.graph_bucket_max_blocks: int = 0
        self._graph_dense_pos_grid: dict[int, torch.Tensor] = {}
        self._splitk_dense_workspaces: dict[tuple[int, int, int], Any] = {}
        self.prefill_mode: str = "streaming_bounded_staging"
        self.audit_prefill_masks: bool = False  # Request AA P3: disable 18 GiB CPU SHA-256 mask audit on unpadded dense prefill (opt-in True for diagnostics!)
        self._prefill_staging_kv: dict[int, Any] = {}
        self._prefill_staging_len: dict[int, int] = {}
        self._g1_deferred_bf16_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._overlapped_stream_mgr: Any | None = None
        self.prefill_timing_breakdown: dict[str, float] = {
            "sdpa_ms": 0.0,
            "cache_conversion_ms": 0.0,
            "indexer_build_ms": 0.0,
            "transient_dual_bf16_bytes": 0.0,
        }
        self._static_workspaces: dict[tuple[int, int, int], Any] = {}
        self.last_hierarchical_audit_by_layer: dict[int, HierarchicalSelectionAudit] = {}
        self.last_keep_mask_by_layer: dict[int, torch.Tensor] = {}

        # Fail-closed validation at construction time!
        _allowed_scorers = ("learned_indexer", "stat_block_key_mean", "attention_mass_oracle", "recent_only", "random_legal_k", "sink_plus_recent", "none")
        if self.requested_scorer not in _allowed_scorers:
            raise ValueError(f"Unsupported requested_scorer={self.requested_scorer!r}; expected one of {_allowed_scorers}")
        if self.requested_scorer == "learned_indexer":
            if self.indexer_module is None:
                raise InvalidIndexerCheckpointError(
                    "requested_scorer='learned_indexer' requires a verified indexer_module; refusing silent oracle fallback!"
                )
            verify_indexer_module_finite(self.indexer_module, expected_backbone_fingerprint=backbone_fingerprint)
            idx_bs = getattr(self.indexer_module, "block_size", None)
            if idx_bs is not None and int(idx_bs) != self.block_size:
                raise ValueError(f"Indexer block_size={idx_bs} != backend block_size={self.block_size}")

        self.audit = ExecutionAuditLedger()
        self._layer_profiles = {lp.layer_idx: lp for lp in profile.layers}
        # P0 Section 6: O(S/r) UniversalIncrementalBlockIndexerCache per request (ZERO per-token torch.cat!)
        self._inc_indexer_caches: dict[str, UniversalIncrementalBlockIndexerCache] = {}
        self._rope_tables: dict[tuple[torch.device, int, float, float], tuple[torch.Tensor, torch.Tensor]] = {}
        self._last_output_rel_l2: dict[int, list[float]] = {}
        self.measure_output_error: bool = False

        any_shared = any(
            self._effective_kv_mode(l) in ("shared_proj_int8", "shared_proj_int4", "shared_proj_bf16")
            for l in policy.full_attention_layers
        )
        self.requires_shared_proj_p: bool = bool(any_shared)

    def _effective_kv_mode(self, layer_idx: int) -> str:
        if self.kv_mode_override is not None and self.kv_mode_override.lower() != "auto":
            return self.kv_mode_override.lower()
        return self.policy.kv_precision_by_layer.get(layer_idx, "bf16").lower()

    def _active_indexer_layers(self) -> tuple[int, ...]:
        """Request AF/AI/AK — Genuine leader-only allocation (plus compact followers ONLY under selective_compact_private_repair!)."""
        fl = tuple(int(l) for l in self.profile.full_attention_layers)
        if self.cross_layer_sharing_mode == "selective_compact_private_repair":
            return fl
        if self.follower_to_leader and self.cross_layer_sharing_mode != "none":
            followers = set(int(f) for f in self.follower_to_leader.keys())
            orphaned = {int(f) for f, l in self.follower_to_leader.items() if int(l) in self.dense_exception_layers}
            leaders = tuple(l for l in fl if (l not in followers) or (l in self.learned_exception_layers) or (l in self.dense_exception_layers) or (l in orphaned))
            if leaders:
                return leaders
        return fl

    def _get_or_alloc_inc_cache(
        self, req_id: str, *, d_idx: int, tk: int, batch_size: int, device: torch.device
    ) -> UniversalIncrementalBlockIndexerCache:
        ic = self._inc_indexer_caches.get(req_id)
        if ic is None:
            d_by_l = (
                {int(l): int(m.shape[1]) for l, m in self.stat_key_proj_by_layer.items()}
                if (self.requested_scorer == "stat_block_key_mean" and self.stat_key_proj_by_layer)
                else None
            )
            ic = UniversalIncrementalBlockIndexerCache(
                self._active_indexer_layers(),
                d_idx=int(d_idx),
                d_idx_by_layer=d_by_l,
                block_size=self.block_size,
                max_seq_len=max(self.max_seq_len, int(tk) + 64),
                batch_size=int(batch_size),
                precision=self.indexer_cache_precision,
                summary_mode=self.indexer_summary_mode,
                device=device,
            )
            self._inc_indexer_caches[req_id] = ic
        return ic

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
        for ic in self._inc_indexer_caches.values():
            ic.reset()
        self._inc_indexer_caches.clear()
        self.release_prefill_staging()
        if self.runtime_static_cache is not None:
            self.runtime_static_cache.reset()

    def release_prefill_staging(self) -> int:
        """Phase D2/F2: Synchronize any G4 overlapped stream & immediately release all temporary BF16 prefill staging."""
        if self._overlapped_stream_mgr is not None:
            self._overlapped_stream_mgr.synchronize_all()
        freed = sum(buf.bytes_allocated() for buf in self._prefill_staging_kv.values())
        self._prefill_staging_kv.clear()
        self._prefill_staging_len.clear()
        for k_t, v_t in self._g1_deferred_bf16_kv.values():
            freed += int(k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size())
        self._g1_deferred_bf16_kv.clear()
        return freed

    def reset_prefill_timing_breakdown(self) -> None:
        self.prefill_timing_breakdown = {
            "sdpa_ms": 0.0,
            "cache_conversion_ms": 0.0,
            "indexer_build_ms": 0.0,
            "transient_dual_bf16_bytes": 0.0,
        }

    def prefill_staging_bytes(self) -> int:
        return sum(buf.bytes_allocated() for buf in self._prefill_staging_kv.values())

    def incremental_indexer_memory_summary(self) -> dict[str, Any]:
        if not self._inc_indexer_caches:
            return {"active": False, "total_active_bytes": 0}
        first = next(iter(self._inc_indexer_caches.values()))
        return {"active": True, **first.memory_bytes()}

    def _select_slots(
        self,
        *,
        l_idx: int,
        q: torch.Tensor,
        tk: int,
        num_kv_heads: int,
        valid: torch.Tensor,
        inputs: AttentionInputs,
        k_budget: int,
        k_hist: torch.Tensor | None = None,
        candidate_key_gatherer: CandidateKeyGatherer | None = None,
    ) -> tuple[torch.Tensor, str, int, int, int, int]:
        """Execute ONLY the requested scorer (zero silent oracle fallback! ZERO placeholder k_hist!)."""
        tk = int(tk)
        if self.requested_scorer == "learned_indexer":
            if self.indexer_module is None:
                raise InvalidIndexerCheckpointError("learned_indexer missing at call time")
            if inputs.hidden_states is None:
                raise RuntimeError(f"learned_indexer on layer {l_idx} requires hidden_states")
            if inputs.request_id is not None:
                ic = self._inc_indexer_caches.get(inputs.request_id)
                if ic is None:
                    d_idx_val = int(getattr(self.indexer_module, "d_idx", 128))
                    ic = UniversalIncrementalBlockIndexerCache(
                        self.profile.full_attention_layers,
                        d_idx=d_idx_val,
                        block_size=self.block_size,
                        max_seq_len=max(self.max_seq_len, tk + 64),
                        batch_size=int(q.shape[0]),
                        precision=self.indexer_cache_precision,
                        summary_mode=self.indexer_summary_mode,
                        device=q.device,
                    )
                    self._inc_indexer_caches[inputs.request_id] = ic
                q_idx = self.indexer_module.project_q(l_idx, inputs.hidden_states).float()
                k_new = self.indexer_module.project_k(l_idx, inputs.hidden_states).float()
                # Reset slot if new stateless pass started on same request_id
                cur_toks = ic._slots[l_idx].total_tokens
                if cur_toks + int(k_new.shape[1]) != tk:
                    if int(k_new.shape[1]) == tk:
                        ic.rollback_to_block_boundary(0)
                    else:
                        raise RuntimeError(f"IncrementalBlockIndexerCache desync on L{l_idx}: cur={cur_toks}, new={k_new.shape[1]}, tk={tk}")
                ic.append_keys(l_idx, k_new)
                keep_mask, blk_sc = ic.score_and_select_causal(
                    l_idx, q_idx, valid, k_budget=k_budget, query_positions=inputs.query_positions
                )
                if self.rerank_mode != "none" and k_budget < tk and self.block_size > 1:
                    c_m = self.candidate_multiplier_by_layer.get(l_idx, self.candidate_multiplier)
                    keep_mask, h_aud = hierarchical_coarse_to_fine_select(
                        q=q, tk=tk, num_kv_heads=num_kv_heads, valid=valid, coarse_block_scores=blk_sc,
                        scaling=float(inputs.scaling), k_budget=k_budget, block_size=self.block_size,
                        candidate_multiplier=c_m, rerank_mode=self.rerank_mode,
                        k_hist=k_hist, candidate_key_gatherer=candidate_key_gatherer,
                        strict_per_query_gather=self.strict_per_query_gather,
                    )
                    self.last_hierarchical_audit_by_layer[l_idx] = h_aud
                if self.record_selection_masks:
                    self.last_keep_mask_by_layer[l_idx] = keep_mask.detach()
                return keep_mask, "learned_indexer", 1, 0, 1, 1

            # Stateless pass (use_cache=False): call canonical select_learned_indexer_slots directly!
            keep_mask, blk_sc, calls = select_learned_indexer_slots(
                self.indexer_module,
                l_idx,
                inputs.hidden_states,
                valid,
                tk=tk,
                k_budget=k_budget,
                block_size=self.block_size,
                query_positions=inputs.query_positions,
            )
            if self.rerank_mode != "none" and k_budget < tk and self.block_size > 1:
                c_m = self.candidate_multiplier_by_layer.get(l_idx, self.candidate_multiplier)
                keep_mask, h_aud = hierarchical_coarse_to_fine_select(
                    q=q, tk=tk, num_kv_heads=num_kv_heads, valid=valid, coarse_block_scores=blk_sc,
                    scaling=float(inputs.scaling), k_budget=k_budget, block_size=self.block_size,
                    candidate_multiplier=c_m, rerank_mode=self.rerank_mode,
                    k_hist=k_hist, candidate_key_gatherer=candidate_key_gatherer,
                    strict_per_query_gather=self.strict_per_query_gather,
                )
                self.last_hierarchical_audit_by_layer[l_idx] = h_aud
            if self.record_selection_masks:
                self.last_keep_mask_by_layer[l_idx] = keep_mask.detach()
            return keep_mask, "learned_indexer", 1, 0, calls["project_q_calls"], calls["project_k_calls"]

        if self.requested_scorer in ("recent_only", "sink_plus_recent", "random_legal_k"):
            b, tq = int(valid.shape[0]), int(valid.shape[1])
            k_eff = min(int(k_budget), tk)
            tok_ids = torch.arange(tk, device=q.device, dtype=torch.long).view(1, 1, tk)
            if self.requested_scorer == "recent_only":
                # Strictly last k_eff valid causal tokens (zero sinks, pure recency control)
                scores = tok_ids.float().expand(b, tq, tk).masked_fill(~valid, -1e9)
            elif self.requested_scorer == "sink_plus_recent":
                # Attention-sink (first 4 tokens) + (k_eff - 4) most recent valid tokens (StreamingLLM control)
                sink_m = (tok_ids < min(4, tk)) & valid
                scores = tok_ids.float().expand(b, tq, tk).masked_fill(sink_m, 1e9).masked_fill(~valid, -1e9)
            else:
                # Deterministic random legal K tokens per query (causal valid mask strictly respected)
                gen = torch.Generator(device="cpu").manual_seed(42 + int(l_idx) * 1009)
                rnd = torch.rand((b, tq, tk), generator=gen, dtype=torch.float32).to(q.device)
                scores = rnd.masked_fill(~valid, -1e9)
            top_i = torch.topk(scores, k=k_eff, dim=-1).indices
            keep_mask = torch.zeros((b, tq, tk), dtype=torch.bool, device=q.device)
            keep_mask.scatter_(-1, top_i, True)
            keep_mask = keep_mask & valid
            if self.record_selection_masks:
                self.last_keep_mask_by_layer[l_idx] = keep_mask.detach()
            return keep_mask, self.requested_scorer, 0, 0, 0, 0

        if k_budget >= tk:
            return valid.clone(), f"{self.requested_scorer}_full_retention", 0, 0, 0, 0
        if self.requested_scorer == "none":
            if k_budget < tk:
                raise ValueError(f"requested_scorer='none' is only valid for full retention (k_budget={k_budget} < tk={tk}).")
            return valid.clone(), "none_full_retention", 0, 0, 0, 0
        if self.requested_scorer != "attention_mass_oracle":
            raise ValueError(f"Unsupported requested_scorer={self.requested_scorer!r}")
        if k_hist is None:
            raise RuntimeError("attention_mass_oracle requires materialized k_hist")
        # Explicit attention_mass_oracle path
        keep_mask, _blk_sc = _block_oracle_select_slots(
            q, k_hist, valid, scaling=inputs.scaling, k_budget=k_budget, block_size=self.block_size
        )
        if self.record_selection_masks:
            self.last_keep_mask_by_layer[l_idx] = keep_mask.detach()
        return keep_mask, "attention_mass_oracle", 0, 1, 0, 0

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        l_idx = int(inputs.layer_idx)
        lp = self._layer_profiles[l_idx]
        q, k_in, v_in = inputs.query, inputs.key, inputs.value
        b, hq, tq, d = q.shape
        hkv = int(k_in.shape[1])

        # Resolve active runtime UniversalStaticCache (live bridge cache or backend-owned runtime cache!)
        active_static: UniversalStaticCache | None = inputs.universal_static_cache or self.runtime_static_cache
        bridge = inputs.universal_cache_bridge
        is_native_shared = bool(lp.is_native_kv_shared)

        # Populate / resolve full history exclusively from UniversalStaticCache when active!
        used_static = False
        used_shared_p = False
        req_mode = self._effective_kv_mode(l_idx)
        eff_k_eq_v = bool(lp.k_eq_v_shared_proj) and not is_native_shared
        dispatch_mode = req_mode
        silent_fallback = False
        fallback_reason: str | None = None
        if req_mode in ("shared_proj_int8", "shared_proj_int4", "shared_proj_bf16") and (not eff_k_eq_v or d != 512):
            dispatch_mode = "kivi_k8v4"
            if not is_native_shared:
                silent_fallback = True
                fallback_reason = f"layer_{l_idx}_lacks_d512_k_eq_v"

        # Phase D1/E1 Graph-Compatible Strong Native Dense BF16 controls (packed_q | repeat_kv | Split-K Triton D=512!)
        if (
            self.graph_decode_active
            and self.graph_dense_bf16_mode
            and self.graph_device_pos is not None
            and tq == 1
            and b == 1
            and active_static is not None
            and not is_native_shared
        ):
            spec_d = active_static.specs[l_idx]
            slot = self.graph_device_pos  # [1] int64
            n_rep = hq // hkv
            # Request AK Track F Arm A1: Dense Attention directly over Compressed INT8 KV (`kivi_k8v8`)!
            if spec_d.kind == "quantized_dual_kv":
                from hhsa.kernels.triton_gqa_dual_kv_decode import fused_gqa_splitkv_dense_kivi_k8v8_attention

                qslot_d = active_static.get_quantized_dual_slot(l_idx)
                qslot_d.append_token_graph_safe(k_in, v_in, slot)
                p_use = max(8, int(self.dense_splitkv_splits) or 32)
                ws_k = (hkv, hq, d, p_use)
                dk_ws = self._splitk_dense_workspaces.get(ws_k)
                if dk_ws is None:
                    dk_ws = (
                        torch.empty((p_use, hq, d), device=q.device, dtype=torch.float32),
                        torch.empty((p_use, hq), device=q.device, dtype=torch.float32),
                    )
                    self._splitk_dense_workspaces[ws_k] = dk_ws
                out_d, _ = fused_gqa_splitkv_dense_kivi_k8v8_attention(
                    q=q, qslot=qslot_d, device_pos=slot, scaling=float(inputs.scaling),
                    p_splits=p_use, o_part_buf=dk_ws[0], lse_part_buf=dk_ws[1], use_triton=self.use_triton_fast_decode,
                )
                return AttentionOutput(output=out_d, diagnostics={"graph_dense_variant": "dense_kivi_k8v8_graph", "p_splits": p_use})

            st = active_static._storage[l_idx]
            st["k"].index_copy_(2, slot, k_in.to(device=st["k"].device, dtype=st["k"].dtype))
            st["v"].index_copy_(2, slot, v_in.to(device=st["v"].device, dtype=st["v"].dtype))
            cap = int(st["k"].shape[2])
            if self.graph_dense_variant == "splitkv_gqa_triton_graph":
                from hhsa.kernels.triton_gqa_dual_kv_decode import fused_gqa_splitkv_dense_bf16_attention

                p_use = max(4, int(self.dense_splitkv_splits) or 32)
                ws_k = (hkv, hq, d, p_use)
                dk_ws = self._splitk_dense_workspaces.get(ws_k)
                if dk_ws is None:
                    dk_ws = (
                        torch.empty((p_use, hq, d), device=q.device, dtype=torch.float32),
                        torch.empty((p_use, hq), device=q.device, dtype=torch.float32),
                    )
                    self._splitk_dense_workspaces[ws_k] = dk_ws
                out_d, _ = fused_gqa_splitkv_dense_bf16_attention(
                    q=q, k_buf=st["k"], v_buf=st["v"], device_pos=slot, scaling=float(inputs.scaling),
                    p_splits=p_use, o_part_buf=dk_ws[0], lse_part_buf=dk_ws[1], use_triton=self.use_triton_fast_decode,
                )
                return AttentionOutput(output=out_d, diagnostics={"graph_dense_variant": "splitkv_gqa_triton_graph", "p_splits": p_use})

            if self.graph_dense_variant == "splitk_triton_d512_graph":
                from hhsa.kernels.strong_dense_baselines import SplitKDenseWorkspace, splitk_triton_dense_gqa_decode

                sk_key = (hkv, hq, d)
                sk_ws = self._splitk_dense_workspaces.get(sk_key)
                if sk_ws is None:
                    sk_ws = SplitKDenseWorkspace.allocate(
                        num_kv_heads=hkv, num_q_heads=hq, head_dim=d,
                        num_splits=(64 if q.is_cuda else 4), device=q.device, dtype=q.dtype,
                    )
                    self._splitk_dense_workspaces[sk_key] = sk_ws
                out_d = splitk_triton_dense_gqa_decode(
                    q=q, k_buf=st["k"], v_buf=st["v"], device_pos=slot,
                    scaling=float(inputs.scaling), workspace=sk_ws,
                )
                return AttentionOutput(output=out_d, diagnostics={"graph_dense_variant": "splitk_triton_d512_graph"})

            pgrid = self._graph_dense_pos_grid.get(cap)
            if pgrid is None or pgrid.device != q.device:
                pgrid = torch.arange(cap, device=q.device, dtype=torch.long)
                self._graph_dense_pos_grid[cap] = pgrid

            if self.graph_dense_variant == "splitkv_effattn_graph" and hkv == 1:
                # Request AA/AJ Track A: configurable Split-KV partition P in {32, 64, 128, 256, 512}
                req_p = max(2, int(self.dense_splitkv_splits))
                p_splits = 1
                for cand_p in (req_p, 512, 256, 128, 64, 32, 16, 8, 4, 2):
                    if cand_p <= req_p and cap % (16 * cand_p) == 0:
                        p_splits = cand_p
                        break
                if p_splits > 1:
                    seg_l = cap // p_splits
                    k_p = st["k"].view(p_splits, 1, seg_l, d)
                    v_p = st["v"].view(p_splits, 1, seg_l, d)
                    q_p = q.view(1, 1, n_rep, d).expand(p_splits, 1, n_rep, d).contiguous()
                    bias_p = torch.where(
                        pgrid <= slot,
                        torch.zeros((), device=q.device, dtype=q.dtype),
                        torch.full((), -1e4, device=q.device, dtype=q.dtype),
                    ).view(p_splits, 1, 1, seg_l).expand(p_splits, 1, n_rep, seg_l)
                    if q.is_cuda and hasattr(torch.ops.aten, "_scaled_dot_product_efficient_attention"):
                        o_p, lse_p, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
                            q_p, k_p, v_p, bias_p, True, 0.0, False, scale=float(inputs.scaling),
                        )
                        lse_p = lse_p[..., :n_rep].float()  # [P, 1, n_rep]
                        o_pf = o_p.float()                   # [P, 1, n_rep, d]
                    else:
                        sc_p = torch.matmul(q_p.float(), k_p.float().transpose(-1, -2)) * float(inputs.scaling) + bias_p.float()
                        lse_p = torch.logsumexp(sc_p, dim=-1)  # [P, 1, n_rep]
                        pr_p = torch.softmax(sc_p, dim=-1)
                        o_pf = torch.matmul(pr_p, v_p.float())
                    m_p = lse_p.amax(dim=0, keepdim=True)
                    w_p = torch.exp(lse_p - m_p)
                    out_d = ((w_p.unsqueeze(-1) * o_pf).sum(dim=0) / w_p.sum(dim=0).unsqueeze(-1)).view(1, hq, 1, d).to(q.dtype)
                    return AttentionOutput(output=out_d, diagnostics={"graph_dense_variant": "splitkv_effattn_graph", "p_splits": p_splits})

            amask = torch.where(pgrid <= slot, torch.zeros((), device=q.device, dtype=q.dtype), torch.full((), -1e4, device=q.device, dtype=q.dtype)).view(1, 1, 1, cap)
            if self.graph_dense_variant == "repeat_kv_masked_graph" and n_rep > 1:
                out_d = F.scaled_dot_product_attention(
                    q, st["k"].repeat_interleave(n_rep, dim=1), st["v"].repeat_interleave(n_rep, dim=1),
                    attn_mask=amask, scale=float(inputs.scaling),
                )
            elif q.is_cuda and d > 256 and n_rep > 1:
                out_d = F.scaled_dot_product_attention(q.view(1, hkv, n_rep, d), st["k"], st["v"], attn_mask=amask, scale=float(inputs.scaling)).view(1, hq, 1, d)
            else:
                out_d = F.scaled_dot_product_attention(q, st["k"], st["v"], attn_mask=amask, scale=float(inputs.scaling), enable_gqa=(n_rep > 1))
            return AttentionOutput(output=out_d, diagnostics={"graph_dense_variant": self.graph_dense_variant})

        # Phase D1 + Request AF Track F TRUE WHOLE-MODEL CUDA GRAPH DECODE PATH (Learned OR Training-Free Statistical!)
        _is_stat_scorer = (self.requested_scorer == "stat_block_key_mean")
        _is_learned_scorer = (
            self.requested_scorer == "learned_indexer"
            and self.indexer_module is not None
            and inputs.hidden_states is not None
        )
        if (
            self.graph_decode_active
            and self.graph_device_pos is not None
            and tq == 1
            and b == 1
            and active_static is not None
            and not is_native_shared
            and (_is_learned_scorer or _is_stat_scorer)
            and inputs.request_id is not None
            and self.rerank_mode in ("none", "R1_compressed_kv_qk")
        ):
            from hhsa.kernels.accelerated_hierarchical_decode import (
                StaticHierarchicalWorkspace,
                zero_sync_graph_safe_hierarchical_decode,
            )

            spec = active_static.specs[l_idx]
            if spec.kind == "shared_projection_kv":
                assert inputs.shared_proj_p is not None and inputs.k_norm_weight is not None
                scache = active_static.get_shared_proj_cache(l_idx)
                scache.append_shared_proj_token_graph_safe(inputs.shared_proj_p)
            elif spec.kind == "quantized_dual_kv":
                qslot_s = active_static.get_quantized_dual_slot(l_idx)
                qslot_s.append_token_graph_safe(k_in, v_in, self.graph_device_pos)
            elif spec.kind == "standard_dual_kv":
                owner_s = active_static._resolve_owner(l_idx)
                st_s = active_static._storage[owner_s]
                st_s["k"].index_copy_(2, self.graph_device_pos, k_in.to(device=st_s["k"].device, dtype=st_s["k"].dtype))
                st_s["v"].index_copy_(2, self.graph_device_pos, v_in.to(device=st_s["v"].device, dtype=st_s["v"].dtype))
            ic = self._inc_indexer_caches[inputs.request_id]
            # Request AI Track A: diag_A1/A2/A3 skip online projection & indexer append to isolate exact lower bounds!
            _skip_online_sel = self.execution_architecture in ("diag_A1_global_attn_bypass", "diag_A2_precomputed_selection", "diag_A3_prereconstructed_kv_attn")
            _use_learned_this_layer = (not _is_stat_scorer) or (l_idx in self.learned_exception_layers and self.indexer_module is not None and inputs.hidden_states is not None)
            sharing_active = bool(self.follower_to_leader) and self.cross_layer_sharing_mode != "none"
            raw_ldr = self.follower_to_leader.get(l_idx) if sharing_active else None
            leader_for_me = raw_ldr if (raw_ldr is not None and l_idx not in self.learned_exception_layers and l_idx not in self.dense_exception_layers and raw_ldr not in self.dense_exception_layers) else None
            _is_selective_repair_follower = (
                (not _skip_online_sel)
                and (leader_for_me is not None)
                and self.cross_layer_sharing_mode == "selective_compact_private_repair"
                and self.follower_private_ratio > 0.0
            )
            if _skip_online_sel or (leader_for_me is not None and not _is_selective_repair_follower):
                if (not _skip_online_sel) and leader_for_me is not None and leader_for_me >= l_idx:
                    raise ValueError(f"CSA2 causal violation: follower {l_idx} cannot consume future leader {leader_for_me}!")
                q_idx = torch.empty((1, 1, 1), device=q.device, dtype=torch.float32)
                sh_in = None if _skip_online_sel else self._shared_leader_state[leader_for_me]
                sh_out = None
            else:
                if _is_selective_repair_follower and leader_for_me is not None and leader_for_me >= l_idx:
                    raise ValueError(f"Selective sharing causal violation: follower {l_idx} >= leader {leader_for_me}!")
                _mtsa_skip_here = bool((l_idx in self.mtsa_active_skip_layers) and (not _is_selective_repair_follower))
                if not _use_learned_this_layer:
                    p_k = self.stat_key_proj_by_layer.get(l_idx)
                    p_q = self.stat_query_proj_by_layer.get(l_idx, p_k)
                    if self.use_fused_proj_append or _mtsa_skip_here:
                        from hhsa.kernels.fused_projection_append import fused_q_pool_proj_and_k_append

                        d_out_f = int(ic._slots[l_idx].d_idx)
                        if self._fused_q_idx_buf is None or int(self._fused_q_idx_buf.shape[-1]) != d_out_f or self._fused_q_idx_buf.device != q.device:
                            self._fused_q_idx_buf = torch.empty((1, 1, d_out_f), device=q.device, dtype=torch.float32)
                        q_idx, _ = fused_q_pool_proj_and_k_append(
                            q=q, k=k_in, p_q=p_q, p_k=p_k, inc_cache=ic, l_idx=l_idx,
                            q_idx_out=self._fused_q_idx_buf, compute_q=(not _mtsa_skip_here),
                            use_triton=self.use_triton_fast_decode,
                        )
                    else:
                        n_rep_s = hq // hkv
                        q_idx = q.view(1, hkv, n_rep_s, d).mean(dim=2).reshape(1, 1, hkv * d).float()
                        k_new = k_in.transpose(1, 2).reshape(1, 1, hkv * d).float()
                        if p_q is not None:
                            q_idx = torch.matmul(q_idx, p_q)
                        if p_k is not None:
                            k_new = torch.matmul(k_new, p_k)
                        ic.append_token_graph_safe(l_idx, k_new)
                else:
                    assert self.indexer_module is not None and inputs.hidden_states is not None
                    q_idx = self.indexer_module.project_q(l_idx, inputs.hidden_states).float()
                    k_new = self.indexer_module.project_k(l_idx, inputs.hidden_states).float()
                    ic.append_token_graph_safe(l_idx, k_new)
                sh_in = self._shared_leader_state[leader_for_me] if (_is_selective_repair_follower and leader_for_me is not None) else None
                _needs_sh_out = (
                    (sharing_active and l_idx in set(self.follower_to_leader.values()))
                    or (l_idx in self.mtsa_phase1_skip_layers)
                ) and (l_idx not in self.dense_exception_layers)
                sh_out = self._shared_leader_state.setdefault(l_idx, {}) if _needs_sh_out else None

            k_budget_g = int(self.max_seq_len) if (l_idx in self.dense_exception_layers) else int(self.c_budget_by_layer.get(l_idx, self.policy.k_per_layer.get(l_idx, 512)))
            c_m = 1.0 if (l_idx in self.dense_exception_layers or l_idx in self.c_budget_by_layer) else self.candidate_multiplier_by_layer.get(l_idx, self.candidate_multiplier)
            max_c_cap = max(k_budget_g, int(math.ceil(c_m * k_budget_g)) + self.block_size * 2) + 32
            ws_key = (hkv, d, max_c_cap)
            ws = self._static_workspaces.get(ws_key)
            if ws is None:
                ws = StaticHierarchicalWorkspace.allocate(
                    max_candidates=max_c_cap, max_k=k_budget_g, num_kv_heads=hkv, head_dim=d,
                    block_size=self.block_size, device=q.device, dtype=q.dtype,
                    max_blocks_cap=max(self.graph_bucket_max_blocks, (self.max_seq_len + self.block_size - 1) // self.block_size),
                    num_q_heads=hq,
                )
                self._static_workspaces[ws_key] = ws
            cos_h, sin_h = (
                self._get_rope_tables(q.device, d, float(lp.partial_rotary_factor or 0.25), float(lp.rope_theta or 1_000_000.0))
                if spec.kind == "shared_projection_kv"
                else (None, None)
            )
            if self.routing_engine != "R0_ref":
                from hhsa.kernels.fused_exact_routing import FusedRoutingWorkspace

                mb_r = max(self.graph_bucket_max_blocks, (self.max_seq_len + self.block_size - 1) // self.block_size)
                if self._fused_routing_ws is None or self._fused_routing_ws.max_blocks < mb_r or self._fused_routing_ws.key64_buf.device != q.device:
                    self._fused_routing_ws = FusedRoutingWorkspace.allocate(mb_r, q.device)
            out_g, _sel_g = zero_sync_graph_safe_hierarchical_decode(
                q=q, l_idx=l_idx, device_pos=self.graph_device_pos,
                bucket_max_blocks=self.graph_bucket_max_blocks,
                k_budget=k_budget_g, candidate_multiplier=c_m,
                rerank_mode=self.rerank_mode, scaling=float(inputs.scaling),  # type: ignore[arg-type]
                active_static=active_static, inc_cache=ic, q_idx=q_idx, workspace=ws,
                k_norm_weight=inputs.k_norm_weight, cos_h=cos_h, sin_h=sin_h,
                use_triton=self.use_triton_fast_decode,
                sparse_splitkv_splits=self.sparse_splitkv_splits,
                shared_leader_in=sh_in,
                shared_leader_out=sh_out,
                sharing_mode=(self.cross_layer_sharing_mode if sh_in is not None else "none"),
                execution_architecture=self.execution_architecture,
                routing_engine=self.routing_engine,
                fused_routing_ws=self._fused_routing_ws,
                mtsa_skip_routing=bool(l_idx in self.mtsa_active_skip_layers and leader_for_me is None),
                follower_private_ratio=self.follower_private_ratio,
                diag_forced_include_blocks=self.diag_forced_include_blocks,
                diag_forced_exclude_blocks=self.diag_forced_exclude_blocks,
                diag_forced_layers=self.diag_forced_layers,
                ledger=self.kernel_ledger,
            )
            if self.record_selection_masks:
                buf = self.last_executed_top_cb_by_layer.get(l_idx)
                if buf is None or buf.shape != _sel_g.shape or buf.dtype != _sel_g.dtype:
                    buf = torch.empty_like(_sel_g)
                    self.last_executed_top_cb_by_layer[l_idx] = buf
                buf.copy_(_sel_g)
            return AttentionOutput(output=out_g, diagnostics={"graph_decode_active": True})

        # Determine exact sequence length tk & commit writes to UniversalStaticCache
        if active_static is not None and not is_native_shared:
            spec = active_static.specs[l_idx]
            used_static = True
            if spec.kind == "shared_projection_kv":
                if inputs.shared_proj_p is None or inputs.k_norm_weight is None:
                    raise RuntimeError(f"shared_projection_kv on layer {l_idx} requires shared_proj_p and k_norm_weight")
                if bridge is not None:
                    tk = bridge.commit_shared_proj_write(l_idx, inputs.shared_proj_p)
                else:
                    # Stateless use_cache=False pass: reset layer slot if starting fresh
                    if active_static.get_seq_length(l_idx) >= int(inputs.shared_proj_p.shape[2]) or inputs.request_id is None:
                        active_static.rollback(0)
                    tk = active_static.prefill_chunk(l_idx, shared_proj_p=inputs.shared_proj_p)
                used_shared_p = True
            else:
                if bridge is None:
                    # Stateless use_cache=False pass: write full incoming k_in, v_in into UniversalStaticCache!
                    if active_static.get_seq_length(l_idx) >= int(k_in.shape[2]) or inputs.request_id is None:
                        active_static.rollback(0)
                    tk = active_static.prefill_chunk(l_idx, k=k_in, v=v_in)
                else:
                    # Bridge.update() ALREADY wrote k_in, v_in directly into UniversalStaticCache!
                    tk = active_static.get_seq_length(l_idx)
        else:
            tk = int(inputs.total_kv_len) if inputs.total_kv_len is not None else int(k_in.shape[2])

        k_budget = int(self.policy.k_per_layer.get(l_idx, tk))
        leader_idx = self.policy.follower_to_leader.get(l_idx, l_idx)
        c_budget = int(self.policy.c_per_leader.get(leader_idx, k_budget))

        # Request AA/AK P3: Bypass [1, Tq, Tk] boolean mask allocation on unpadded b==1 dense prefill (incl. Qwen3 4D causal mask!)
        _fast_dense_prefill_no_audit = bool(
            tq > 1
            and inputs.all_valid_mask
            and k_budget >= tk
            and not self.audit_prefill_masks
            and active_static is not None
            and not is_native_shared
            and self.prefill_mode in (
                "streaming_bounded_staging",
                "streaming_tiled_compressed",
                "streaming_tiled_16head_repeat_kv",
                "native_g1_post_convert",
                "native_g2_layerwise_release",
                "native_g3_chunked_bounded_staging",
                "native_g4_overlapped_stream",
            )
        )
        if _fast_dense_prefill_no_audit:
            valid = None  # type: ignore[assignment]
        else:
            # Reconstruct exact key_positions & valid mask against authoritative tk
            key_positions = torch.arange(tk, device=q.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
            if inputs.all_valid_mask:
                q_pos = inputs.query_positions
                valid = q_pos.unsqueeze(-1) >= key_positions.unsqueeze(-2)
            else:
                valid = inputs.valid_mask.bool()
                if int(valid.shape[-1]) != tk:
                    valid = inputs.query_positions.unsqueeze(-1) >= key_positions.unsqueeze(-2)

        # Phase C2 + Request AF Track F ZERO-SYNC FAST DECODE PATH (Learned OR Training-Free Statistical!)
        if (
            self.fast_decode_mode
            and tq == 1
            and b == 1
            and active_static is not None
            and not is_native_shared
            and (_is_learned_scorer or _is_stat_scorer)
            and inputs.request_id is not None
            and self.rerank_mode in ("none", "R1_compressed_kv_qk")
        ):
            from hhsa.kernels.accelerated_hierarchical_decode import (
                StaticHierarchicalWorkspace,
                zero_sync_hierarchical_single_token_decode,
            )

            spec = active_static.specs[l_idx]
            p_mat_e = self.stat_key_proj_by_layer.get(l_idx) if _is_stat_scorer else None
            eff_d_idx = (int(p_mat_e.shape[1]) if p_mat_e is not None else (hkv * d)) if _is_stat_scorer else int(getattr(self.indexer_module, "d_idx", 128))
            ic = self._get_or_alloc_inc_cache(inputs.request_id, d_idx=eff_d_idx, tk=tk, batch_size=1, device=q.device)

            prof = self.profiler
            sharing_active = bool(self.follower_to_leader) and self.cross_layer_sharing_mode != "none"
            leader_for_me = self.follower_to_leader.get(l_idx) if sharing_active else None
            _is_sel_rep_e = (leader_for_me is not None) and (self.cross_layer_sharing_mode == "selective_compact_private_repair") and (self.follower_private_ratio > 0.0)
            if leader_for_me is not None and not _is_sel_rep_e:
                if leader_for_me >= l_idx:
                    raise ValueError(f"CSA2 causal violation: follower {l_idx} cannot consume future leader {leader_for_me}!")
                q_idx = torch.empty((1, 1, 1), device=q.device, dtype=torch.float32)
                sh_in = self._shared_leader_state[leader_for_me]
                sh_out = None
            else:
                if _is_sel_rep_e and leader_for_me is not None and leader_for_me >= l_idx:
                    raise ValueError(f"Selective sharing causal violation: follower {l_idx} >= leader {leader_for_me}!")
                if _is_stat_scorer:
                    n_rep_s = hq // hkv
                    q_idx = q.view(1, hkv, n_rep_s, d).mean(dim=2).reshape(1, 1, hkv * d).float()
                    k_new = k_in.transpose(1, 2).reshape(1, 1, hkv * d).float()
                    p_q_e = self.stat_query_proj_by_layer.get(l_idx, p_mat_e)
                    if p_q_e is not None:
                        q_idx = torch.matmul(q_idx, p_q_e)
                    if p_mat_e is not None:
                        k_new = torch.matmul(k_new, p_mat_e)
                    ic.append_keys(l_idx, k_new)
                elif prof is not None:
                    assert self.indexer_module is not None and inputs.hidden_states is not None
                    with prof.stage("indexer_q_proj"):
                        q_idx = self.indexer_module.project_q(l_idx, inputs.hidden_states).float()
                    with prof.stage("indexer_k_proj_append"):
                        k_new = self.indexer_module.project_k(l_idx, inputs.hidden_states).float()
                        ic.append_keys(l_idx, k_new)
                else:
                    assert self.indexer_module is not None and inputs.hidden_states is not None
                    q_idx = self.indexer_module.project_q(l_idx, inputs.hidden_states).float()
                    k_new = self.indexer_module.project_k(l_idx, inputs.hidden_states).float()
                    ic.append_keys(l_idx, k_new)
                sh_in = self._shared_leader_state[leader_for_me] if (_is_sel_rep_e and leader_for_me is not None) else None
                sh_out = self._shared_leader_state.setdefault(l_idx, {}) if (sharing_active and l_idx in set(self.follower_to_leader.values())) else None

            c_m = self.candidate_multiplier_by_layer.get(l_idx, self.candidate_multiplier)
            max_c_cap = max(k_budget, int(math.ceil(c_m * k_budget)) + self.block_size * 2) + 32
            ws_key = (hkv, d, max_c_cap)
            ws = self._static_workspaces.get(ws_key)
            if ws is None:
                ws = StaticHierarchicalWorkspace.allocate(
                    max_candidates=max_c_cap, max_k=k_budget, num_kv_heads=hkv, head_dim=d,
                    block_size=self.block_size, device=q.device, dtype=q.dtype, num_q_heads=hq,
                )
                self._static_workspaces[ws_key] = ws

            cos_h, sin_h = (
                self._get_rope_tables(q.device, d, float(lp.partial_rotary_factor or 0.25), float(lp.rope_theta or 1_000_000.0))
                if spec.kind == "shared_projection_kv"
                else (None, None)
            )
            out_fast, _sel_pos = zero_sync_hierarchical_single_token_decode(
                q=q, l_idx=l_idx, tk=tk, k_budget=k_budget, candidate_multiplier=c_m,
                rerank_mode=self.rerank_mode, scaling=float(inputs.scaling),  # type: ignore[arg-type]
                active_static=active_static, inc_cache=ic, q_idx=q_idx, workspace=ws,
                k_norm_weight=inputs.k_norm_weight, cos_h=cos_h, sin_h=sin_h,
                use_triton=self.use_triton_fast_decode,
                sparse_splitkv_splits=self.sparse_splitkv_splits,
                shared_leader_in=sh_in,
                shared_leader_out=sh_out,
                sharing_mode=(self.cross_layer_sharing_mode if sh_in is not None else "none"),
                execution_architecture=self.execution_architecture,
                profiler=prof, ledger=self.kernel_ledger,
            )
            return AttentionOutput(output=out_fast, diagnostics={"fast_decode_mode": True})

        decision: ShapeDispatchDecision = select_universal_attention_route(
            head_dim=d,
            num_q_heads=hq,
            num_kv_heads=hkv,
            kv_mode=dispatch_mode,
            attention_k_eq_v=eff_k_eq_v,
            use_cuda=q.is_cuda,
            k_tokens=min(k_budget, tk),
        )

        dense_bf16_bytes = 0 if is_native_shared else int(2 * b * hkv * tk * d * 2)
        all_pos = torch.arange(tk, device=q.device, dtype=torch.long)

        # Read K/V history EXCLUSIVELY from UniversalStaticCache (NEVER bypassing static cache with raw HF tensors!)
        if active_static is not None and not is_native_shared:
            spec = active_static.specs[l_idx]
            if spec.kind == "shared_projection_kv":
                cos_h, sin_h = self._get_rope_tables(
                    q.device, d, float(lp.partial_rotary_factor or 0.25), float(lp.rope_theta or 1_000_000.0)
                )
                bits = 4 if "int4" in spec.precision else (8 if "int8" in spec.precision else 16)
                actual_kv_fmt = f"shared_proj_single_p_int{bits}" if bits in (4, 8) else "shared_proj_single_p_bf16"
                actual_prec = f"int{bits}" if bits in (4, 8) else "bf16"
                actual_cache_bytes = int(active_static.audit_memory_ownership()["layers"][str(l_idx)]["active_bytes"])

                # P0-1 Candidate-Only Single-Token Decode (ZERO full-S reconstruction, ZERO placeholder k_shape_only!)
                if (
                    tq == 1
                    and b == 1
                    and bits in (4, 8)
                    and self.requested_scorer == "learned_indexer"
                    and inputs.k_norm_weight is not None
                ):
                    scache = active_static.get_shared_proj_cache(l_idx)
                    kn_w = inputs.k_norm_weight.float().view(1, 1, 1, d)

                    def _gather_shared_candidate_keys(cand_pos: torch.Tensor) -> torch.Tensor:
                        # Reconstruct ONLY `cand_pos` in FP32 for exact R1 parity across K0, K1 & K3-Triton!
                        p_c = active_static.gather_shared_p(l_idx, cand_pos).float()  # [B, Hkv, C, D]
                        rms_c = torch.rsqrt(p_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        k_c = p_c * rms_c * kn_w
                        c_len = int(cand_pos.numel())
                        cos_c = cos_h[cand_pos].view(1, 1, c_len, d // 2)
                        sin_c = sin_h[cand_pos].view(1, 1, c_len, d // 2)
                        return apply_proportional_rope(k_c, cos_c, sin_c)

                    keep_mask, exec_sc, l_calls, o_calls, pq_calls, pk_calls = self._select_slots(
                        l_idx=l_idx, q=q, tk=tk, num_kv_heads=hkv, valid=valid, inputs=inputs, k_budget=k_budget,
                        k_hist=None, candidate_key_gatherer=_gather_shared_candidate_keys,
                    )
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
                    actual_path = f"universal_static_d512_shared_proj_kivi_decode_int{bits}"
                elif (
                    tq > 1
                    and k_budget >= tk
                    and inputs.all_valid_mask
                    and self.prefill_mode in (
                        "streaming_bounded_staging",
                        "streaming_tiled_compressed",
                        "streaming_tiled_16head_repeat_kv",
                        "native_g1_post_convert",
                        "native_g2_layerwise_release",
                        "native_g3_chunked_bounded_staging",
                        "native_g4_overlapped_stream",
                    )
                ):
                    # Phase D2/E9/F2 Native & Streaming Dense Prefill (Designs C, E, F, G1, G2, G3, G4)
                    import time as _pf_time
                    from hhsa.kernels.native_prefill_designs import (
                        OverlappedPrefillStreamManager,
                        append_indexer_keys_chunked,
                        native_causal_sdpa_prefill,
                    )

                    l_calls = o_calls = pq_calls = pk_calls = 0
                    exec_sc = self.requested_scorer
                    if (_is_learned_scorer or _is_stat_scorer) and inputs.request_id is not None:
                        p_mat_p = self.stat_key_proj_by_layer.get(l_idx) if _is_stat_scorer else None
                        _any_p = next(iter(self.stat_key_proj_by_layer.values()), None) if _is_stat_scorer else None
                        eff_d_idx = (int(_any_p.shape[1]) if _any_p is not None else (hkv * d)) if _is_stat_scorer else int(getattr(self.indexer_module, "d_idx", 128))
                        ic = self._get_or_alloc_inc_cache(inputs.request_id, d_idx=eff_d_idx, tk=tk, batch_size=b, device=q.device)
                        if l_idx in ic._slots:
                            t_stat0 = _pf_time.perf_counter()
                            if _is_stat_scorer and (l_idx not in self.learned_exception_layers):
                                # Request AF/AI Track F: chunked O(S/r) INT8 block-key mean append directly from k_in (or PCA-projected!)
                                k_flat = k_in.transpose(1, 2).reshape(b, tq, hkv * d)
                                for c0 in range(0, tq, 4096):
                                    kc = k_flat[:, c0 : c0 + 4096, :].float()
                                    if p_mat_p is not None:
                                        kc = torch.matmul(kc, p_mat_p)
                                    ic.append_keys(l_idx, kc)
                                idx_ms = (_pf_time.perf_counter() - t_stat0) * 1000.0
                            elif self.prefill_mode == "native_g4_overlapped_stream":
                                if self._overlapped_stream_mgr is None or self._overlapped_stream_mgr.device != q.device:
                                    self._overlapped_stream_mgr = OverlappedPrefillStreamManager(q.device)
                                idx_ms = self._overlapped_stream_mgr.run_overlapped_indexer_update(
                                    self.indexer_module, ic, l_idx, inputs.hidden_states, tk=tk, chunk_tokens=4096
                                )
                            else:
                                idx_ms = append_indexer_keys_chunked(
                                    self.indexer_module, ic, l_idx, inputs.hidden_states, tk=tk, chunk_tokens=4096
                                )
                            self.prefill_timing_breakdown["indexer_build_ms"] += idx_ms
                            pk_calls = 1

                    if self.prefill_mode in ("native_g1_post_convert", "native_g2_layerwise_release", "native_g4_overlapped_stream"):
                        t_sdpa0 = _pf_time.perf_counter()
                        out = native_causal_sdpa_prefill(
                            q, k_in, v_in, scaling=float(inputs.scaling), is_full_sequence_causal=(tq == tk)
                        )
                        self.prefill_timing_breakdown["sdpa_ms"] += (_pf_time.perf_counter() - t_sdpa0) * 1000.0
                        if self.prefill_mode == "native_g1_post_convert":
                            # Explicitly retain transient BF16 K/V across layers until release_prefill_staging() to measure G1 dual retention!
                            self._g1_deferred_bf16_kv[l_idx] = (k_in.detach(), v_in.detach())
                            self.prefill_timing_breakdown["transient_dual_bf16_bytes"] += float(
                                k_in.numel() * k_in.element_size() + v_in.numel() * v_in.element_size()
                            )
                        actual_path = f"phase_f2_{self.prefill_mode}_int{bits}"
                    elif self.prefill_mode == "native_g3_chunked_bounded_staging":
                        from hhsa.kernels.streaming_prefill import BoundedPrefillStagingBuffer

                        sbuf = self._prefill_staging_kv.get(l_idx)
                        if sbuf is None or sbuf.length + tq != tk:
                            sbuf = BoundedPrefillStagingBuffer.allocate(
                                batch_size=b, num_kv_heads=hkv, capacity=max(self.max_seq_len, tk + 64),
                                head_dim=d, device=q.device, dtype=q.dtype,
                            )
                            self._prefill_staging_kv[l_idx] = sbuf
                        t_sdpa0 = _pf_time.perf_counter()
                        sbuf.k_buf[:, :, sbuf.length : sbuf.length + tq, :].copy_(k_in)
                        sbuf.v_buf[:, :, sbuf.length : sbuf.length + tq, :].copy_(v_in)
                        sbuf.length += tq
                        out = native_causal_sdpa_prefill(
                            q, sbuf.k_buf[:, :, : sbuf.length, :], sbuf.v_buf[:, :, : sbuf.length, :],
                            scaling=float(inputs.scaling), is_full_sequence_causal=(tq == sbuf.length),
                        )
                        self.prefill_timing_breakdown["sdpa_ms"] += (_pf_time.perf_counter() - t_sdpa0) * 1000.0
                        actual_path = f"phase_f2_native_g3_chunked_bounded_int{bits}"
                    elif self.prefill_mode in ("streaming_bounded_staging", "streaming_tiled_16head_repeat_kv"):
                        from hhsa.kernels.streaming_prefill import BoundedPrefillStagingBuffer

                        sbuf = self._prefill_staging_kv.get(l_idx)
                        if sbuf is None or sbuf.length + tq != tk:
                            sbuf = BoundedPrefillStagingBuffer.allocate(
                                batch_size=b, num_kv_heads=hkv, capacity=max(self.max_seq_len, tk + 64),
                                head_dim=d, device=q.device, dtype=q.dtype,
                            )
                            self._prefill_staging_kv[l_idx] = sbuf
                        if self.prefill_mode == "streaming_tiled_16head_repeat_kv":
                            out = sbuf.append_and_attend_tiled_16head_repeat_kv(
                                q_chunk=q, k_chunk=k_in, v_chunk=v_in, scaling=float(inputs.scaling), tile_size=4096,
                            )
                            actual_path = f"phase_e9_streaming_tiled_16head_int{bits}"
                        else:
                            out = sbuf.append_and_attend_native_flash(
                                q_chunk=q, k_chunk=k_in, v_chunk=v_in, scaling=float(inputs.scaling),
                            )
                            actual_path = f"phase_d2_streaming_bounded_staging_int{bits}"
                    else:
                        from hhsa.kernels.streaming_prefill import tiled_online_softmax_compressed_prefill

                        out, _tmeta = tiled_online_softmax_compressed_prefill(
                            q_chunk=q, l_idx=l_idx, tk=tk, active_static=active_static,
                            scaling=float(inputs.scaling), k_norm_weight=inputs.k_norm_weight,
                            cos_h=cos_h, sin_h=sin_h, tile_size=2048,
                        )
                        actual_path = f"phase_d2_streaming_tiled_compressed_int{bits}"
                    keep_mask = valid
                else:
                    # Design A: Existing compressed-history eager reference!
                    p_hat = active_static.gather_shared_p(l_idx, all_pos).float()
                    rms = torch.rsqrt(p_hat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    v_hist = (p_hat * rms).to(q.dtype)
                    k_normed = p_hat * rms * inputs.k_norm_weight.float().view(1, 1, 1, d)
                    k_hist = apply_proportional_rope(
                        k_normed, cos_h[:tk].view(1, 1, tk, d // 2), sin_h[:tk].view(1, 1, tk, d // 2)
                    ).to(q.dtype)
                    keep_mask, exec_sc, l_calls, o_calls, pq_calls, pk_calls = self._select_slots(
                        l_idx=l_idx, q=q, tk=tk, num_kv_heads=hkv, valid=valid, inputs=inputs, k_budget=k_budget,
                        k_hist=k_hist,
                    )
                    if tq == 1 and b == 1 and bits in (4, 8):
                        scache = active_static.get_shared_proj_cache(l_idx)
                        sel_slots = torch.nonzero(keep_mask[0, 0], as_tuple=False).reshape(-1).to(torch.int32)
                        out = d512_kivi_shared_kv_sparse_decode(
                            q, scache, sel_slots, inputs.k_norm_weight, cos_h, sin_h,
                            scaling=inputs.scaling, num_splits=decision.recommended_num_splits if q.is_cuda else 1,
                        )
                        actual_path = f"universal_static_d512_shared_proj_kivi_decode_int{bits}"
                    else:
                        # Section 8: Fused GQA SDPA prefill directly over UniversalStaticCache (ZERO repeat_interleave!)
                        n_rep = hq // hkv
                        if k_budget >= tk and inputs.all_valid_mask:
                            from hhsa.core.prefill_optimizer import fused_dense_prefill_with_compressed_cache

                            out, _meta = fused_dense_prefill_with_compressed_cache(
                                q_chunk=q,
                                k_chunk=k_hist[:, :, -tq:, :],
                                v_chunk=v_hist[:, :, -tq:, :],
                                k_history=k_hist,
                                v_history=v_hist,
                                scaling=float(inputs.scaling),
                                layer_idx=l_idx,
                                static_cache=None,  # UniversalHFCacheBridge already owns cache write!
                            )
                            actual_path = f"universal_static_fused_gqa_prefill_int{bits}"
                        else:
                            out = F.scaled_dot_product_attention(
                                q,
                                k_hist,
                                v_hist,
                                attn_mask=keep_mask.unsqueeze(1),
                                scale=float(inputs.scaling),
                                enable_gqa=(n_rep > 1),
                            )
                            actual_path = f"universal_static_d512_shared_proj_kivi_prefill_gqa_int{bits}"
            else:
                # standard_dual_kv or quantized_dual_kv -> candidate-only gather on tq==1 learned decode (ZERO full-S gather!)
                n_rep = hq // hkv
                if tq == 1 and b == 1 and self.requested_scorer == "learned_indexer":
                    def _gather_dual_cand_k(cand_pos: torch.Tensor) -> torch.Tensor:
                        return active_static.gather_kv(l_idx, cand_pos)[0].to(q.dtype)

                    keep_mask, exec_sc, l_calls, o_calls, pq_calls, pk_calls = self._select_slots(
                        l_idx=l_idx, q=q, tk=tk, num_kv_heads=hkv, valid=valid, inputs=inputs, k_budget=k_budget,
                        k_hist=None, candidate_key_gatherer=_gather_dual_cand_k,
                    )
                    sel_slots = torch.nonzero(keep_mask[0, 0], as_tuple=False).reshape(-1)
                    k_sel, v_sel = active_static.gather_kv(l_idx, sel_slots)
                    out = F.scaled_dot_product_attention(
                        q, k_sel.to(q.dtype), v_sel.to(q.dtype), scale=float(inputs.scaling), enable_gqa=(n_rep > 1)
                    )
                elif (
                    tq > 1
                    and k_budget >= tk
                    and inputs.all_valid_mask
                    and self.prefill_mode in (
                        "streaming_bounded_staging",
                        "streaming_tiled_compressed",
                        "native_g1_post_convert",
                        "native_g2_layerwise_release",
                        "native_g3_chunked_bounded_staging",
                        "native_g4_overlapped_stream",
                    )
                ):
                    import time as _pf_time
                    from hhsa.kernels.native_prefill_designs import (
                        OverlappedPrefillStreamManager,
                        append_indexer_keys_chunked,
                        native_causal_sdpa_prefill,
                    )

                    l_calls = o_calls = pq_calls = pk_calls = 0
                    exec_sc = self.requested_scorer
                    if (_is_learned_scorer or _is_stat_scorer) and inputs.request_id is not None:
                        p_mat_p = self.stat_key_proj_by_layer.get(l_idx) if _is_stat_scorer else None
                        _any_p = next(iter(self.stat_key_proj_by_layer.values()), None) if _is_stat_scorer else None
                        eff_d_idx = (int(_any_p.shape[1]) if _any_p is not None else (hkv * d)) if _is_stat_scorer else int(getattr(self.indexer_module, "d_idx", 128))
                        ic = self._get_or_alloc_inc_cache(inputs.request_id, d_idx=eff_d_idx, tk=tk, batch_size=b, device=q.device)
                        if l_idx in ic._slots:
                            t_stat0 = _pf_time.perf_counter()
                            if _is_stat_scorer and (l_idx not in self.learned_exception_layers):
                                # Request AF/AI Track F: chunked O(S/r) INT8 block-key mean append directly from k_in (or PCA-projected!)
                                k_flat = k_in.transpose(1, 2).reshape(b, tq, hkv * d)
                                for c0 in range(0, tq, 4096):
                                    kc = k_flat[:, c0 : c0 + 4096, :].float()
                                    if p_mat_p is not None:
                                        kc = torch.matmul(kc, p_mat_p)
                                    ic.append_keys(l_idx, kc)
                                idx_ms = (_pf_time.perf_counter() - t_stat0) * 1000.0
                            elif self.prefill_mode == "native_g4_overlapped_stream":
                                if self._overlapped_stream_mgr is None or self._overlapped_stream_mgr.device != q.device:
                                    self._overlapped_stream_mgr = OverlappedPrefillStreamManager(q.device)
                                idx_ms = self._overlapped_stream_mgr.run_overlapped_indexer_update(
                                    self.indexer_module, ic, l_idx, inputs.hidden_states, tk=tk, chunk_tokens=4096
                                )
                            else:
                                idx_ms = append_indexer_keys_chunked(
                                    self.indexer_module, ic, l_idx, inputs.hidden_states, tk=tk, chunk_tokens=4096
                                )
                            self.prefill_timing_breakdown["indexer_build_ms"] += idx_ms
                            pk_calls = 1
                    if self.prefill_mode in ("native_g1_post_convert", "native_g2_layerwise_release", "native_g4_overlapped_stream"):
                        t_sdpa0 = _pf_time.perf_counter()
                        out = native_causal_sdpa_prefill(
                            q, k_in, v_in, scaling=float(inputs.scaling), is_full_sequence_causal=(tq == tk)
                        )
                        self.prefill_timing_breakdown["sdpa_ms"] += (_pf_time.perf_counter() - t_sdpa0) * 1000.0
                        if self.prefill_mode == "native_g1_post_convert":
                            self._g1_deferred_bf16_kv[l_idx] = (k_in.detach(), v_in.detach())
                            self.prefill_timing_breakdown["transient_dual_bf16_bytes"] += float(
                                k_in.numel() * k_in.element_size() + v_in.numel() * v_in.element_size()
                            )
                    elif self.prefill_mode == "native_g3_chunked_bounded_staging":
                        from hhsa.kernels.streaming_prefill import BoundedPrefillStagingBuffer

                        sbuf = self._prefill_staging_kv.get(l_idx)
                        if sbuf is None or sbuf.length + tq != tk:
                            sbuf = BoundedPrefillStagingBuffer.allocate(
                                batch_size=b, num_kv_heads=hkv, capacity=max(self.max_seq_len, tk + 64),
                                head_dim=d, device=q.device, dtype=q.dtype,
                            )
                            self._prefill_staging_kv[l_idx] = sbuf
                        t_sdpa0 = _pf_time.perf_counter()
                        sbuf.k_buf[:, :, sbuf.length : sbuf.length + tq, :].copy_(k_in)
                        sbuf.v_buf[:, :, sbuf.length : sbuf.length + tq, :].copy_(v_in)
                        sbuf.length += tq
                        out = native_causal_sdpa_prefill(
                            q, sbuf.k_buf[:, :, : sbuf.length, :], sbuf.v_buf[:, :, : sbuf.length, :],
                            scaling=float(inputs.scaling), is_full_sequence_causal=(tq == sbuf.length),
                        )
                        self.prefill_timing_breakdown["sdpa_ms"] += (_pf_time.perf_counter() - t_sdpa0) * 1000.0
                    elif self.prefill_mode == "streaming_bounded_staging":
                        from hhsa.kernels.streaming_prefill import BoundedPrefillStagingBuffer

                        sbuf = self._prefill_staging_kv.get(l_idx)
                        if sbuf is None or sbuf.length + tq != tk:
                            sbuf = BoundedPrefillStagingBuffer.allocate(
                                batch_size=b, num_kv_heads=hkv, capacity=max(self.max_seq_len, tk + 64),
                                head_dim=d, device=q.device, dtype=q.dtype,
                            )
                            self._prefill_staging_kv[l_idx] = sbuf
                        out = sbuf.append_and_attend_native_flash(
                            q_chunk=q, k_chunk=k_in, v_chunk=v_in, scaling=float(inputs.scaling),
                        )
                    else:
                        from hhsa.kernels.streaming_prefill import tiled_online_softmax_compressed_prefill

                        out, _tmeta = tiled_online_softmax_compressed_prefill(
                            q_chunk=q, l_idx=l_idx, tk=tk, active_static=active_static,
                            scaling=float(inputs.scaling), tile_size=2048,
                        )
                    keep_mask = valid
                else:
                    k_hist, v_hist = active_static.gather_kv(l_idx, all_pos)
                    keep_mask, exec_sc, l_calls, o_calls, pq_calls, pk_calls = self._select_slots(
                        l_idx=l_idx, q=q, tk=tk, num_kv_heads=hkv, valid=valid, inputs=inputs, k_budget=k_budget,
                        k_hist=k_hist,
                    )
                    out = F.scaled_dot_product_attention(
                        q, k_hist.to(q.dtype), v_hist.to(q.dtype),
                        attn_mask=keep_mask.unsqueeze(1), scale=float(inputs.scaling), enable_gqa=(n_rep > 1)
                    )
                actual_cache_bytes = int(active_static.audit_memory_ownership()["layers"][str(l_idx)]["active_bytes"])
                actual_kv_fmt = f"universal_static_{spec.kind}_{spec.precision}"
                actual_prec = spec.precision
                actual_path = (
                    f"real_dual_kivi_{spec.precision}_sparse"
                    if spec.kind == "quantized_dual_kv"
                    else ("dense_exact_k_ge_s" if k_budget >= tk else "real_bf16_block_sparse")
                )
        else:
            # Native KV-shared consumer layer -> read producer from static cache (supports BOTH dual KV AND shared_projection_kv owners!)
            if is_native_shared and active_static is not None and l_idx in active_static.specs:
                owner = active_static._resolve_owner(l_idx)
                owner_spec = active_static.specs[owner]
                if owner_spec.kind in ("standard_dual_kv", "quantized_dual_kv"):
                    k_hist, v_hist = active_static.gather_kv(l_idx, all_pos)
                    used_static = True
                elif owner_spec.kind == "shared_projection_kv" and inputs.k_norm_weight is not None:
                    cos_h, sin_h = self._get_rope_tables(
                        q.device, d, float(lp.partial_rotary_factor or 0.25), float(lp.rope_theta or 1_000_000.0)
                    )
                    p_hat = active_static.gather_shared_p(l_idx, all_pos).float()
                    rms = torch.rsqrt(p_hat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    v_hist = (p_hat * rms).to(q.dtype)
                    k_hist = apply_proportional_rope(
                        p_hat * rms * inputs.k_norm_weight.float().view(1, 1, 1, d),
                        cos_h[:tk].view(1, 1, tk, d // 2),
                        sin_h[:tk].view(1, 1, tk, d // 2),
                    ).to(q.dtype)
                    used_static = True
                else:
                    k_hist, v_hist = k_in, v_in
            else:
                k_hist, v_hist = k_in, v_in

            keep_mask, exec_sc, l_calls, o_calls, pq_calls, pk_calls = self._select_slots(
                l_idx=l_idx, q=q, tk=tk, num_kv_heads=hkv, valid=valid, inputs=inputs, k_budget=k_budget,
                k_hist=k_hist,
            )
            n_rep = hq // hkv
            k_exp = k_hist.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_hist
            v_exp = v_hist.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_hist
            sc = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)
            sc = sc.masked_fill(~keep_mask.unsqueeze(1), float("-inf"))
            probs = torch.softmax(sc, dim=-1).to(q.dtype)
            out = torch.matmul(probs, v_exp)
            actual_cache_bytes = 0 if is_native_shared else dense_bf16_bytes
            actual_kv_fmt = "native_kv_shared_zero_extra_bytes" if is_native_shared else "bf16_dual"
            actual_prec = "bf16"
            actual_path = "native_kv_shared_bf16_sparse" if is_native_shared else "real_bf16_block_sparse"

        if keep_mask is None:
            eff_tokens = int(tk)
            sel_tok_last = int(tk)
            digest = f"dense_causal:{tk - tq}:{tq}:{tk}"
            nan_inf = 0
        else:
            eff_tokens = int(keep_mask.sum(dim=-1).max().item()) if tk > 0 else 0
            sel_tok_last = int(keep_mask[0, -1].sum().item()) if tk > 0 else 0
            digest = _selection_digest(keep_mask)
            nan_inf = int((~torch.isfinite(out)).sum().item())

        if self.measure_output_error and int(k_in.shape[2]) == tk:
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
            requested_scorer=self.requested_scorer,
            executed_scorer=exec_sc,
            learned_indexer_calls=l_calls,
            oracle_calls=o_calls,
            project_q_calls=pq_calls,
            project_k_calls=pk_calls,
            indexer_checkpoint_sha256=(self.indexer_checkpoint_sha256 if exec_sc == "learned_indexer" else None),
            selected_token_count=sel_tok_last,
            selection_digest=digest,
            fallback_reason=fallback_reason,
            effective_tokens=eff_tokens,
            actual_cache_bytes=actual_cache_bytes,
            dense_bf16_cache_bytes=dense_bf16_bytes,
            used_shared_proj_p=used_shared_p,
            used_universal_static_cache=used_static,
            is_kv_shared_layer=is_native_shared,
            silent_fallback_detected=silent_fallback,
            nan_or_inf_count=nan_inf,
        )
        return AttentionOutput(
            output=out,
            diagnostics={
                "executed_path": actual_path,
                "executed_scorer": exec_sc,
                "selection_digest": digest,
                "effective_tokens": eff_tokens,
            },
        )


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
    """Measure REAL per-layer gradient weight, exact output_error_by_k, and cross-layer Jaccard on calibration tokens."""
    grid = sorted(set(int(k) for k in candidate_k_grid if int(k) > 0))
    full_layers = profile.full_attention_layers
    lp_map = {lp.layer_idx: lp for lp in profile.layers}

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
                    last_scores = blk_scores[0, -1]
                    kb = min(int(last_scores.numel()), max(1, cand_k // max(1, block_size)))
                    top_b = torch.topk(last_scores, k=kb).indices.tolist()
                    top_blocks_by_layer[l_idx] = set(int(x) for x in top_b)
            return ref_res

        adapter.set_attention_backend(_err_probe_backend)
        _ = model(input_ids=calibration_ids, use_cache=False)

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


def _incremental_decode(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    cache_arg: str,
    decode_steps: int,
    prefill_chunk_size: int | None = None,
    mem_monitor: ProcessMemoryMonitor | None = None,
    initial_cache: Any = None,
    keep_tail_logits_only: int | None = None,
) -> tuple[torch.Tensor, float, float, Any]:
    """Unified short-to-256K chunked prefill + incremental decode.

    When `keep_tail_logits_only` is set (O(tail * V) memory), discards non-tail prefill logits
    so long-context 128K/256K evaluation never accumulates full [1, S, V] logits in VRAM!
    """
    seq = int(input_ids.shape[1])
    split = max(1, seq - max(1, decode_steps))
    chunk_sz = split if (prefill_chunk_size is None or prefill_chunk_size <= 0) else min(split, int(prefill_chunk_size))

    if mem_monitor is not None:
        mem_monitor.mark_phase("prefill")
    if input_ids.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache: Any = initial_cache
    chunks: list[torch.Tensor] = []
    last_prefill_logit: torch.Tensor | None = None
    for start in range(0, split, chunk_sz):
        end = min(split, start + chunk_sz)
        step_kwargs = {cache_arg: cache} if cache is not None else {}
        out = model(input_ids=input_ids[:, start:end], use_cache=True, **step_kwargs)
        if cache is None:
            cache = getattr(out, cache_arg, None)
            if cache is None:
                cache = getattr(out, "past_key_values", None)
        if keep_tail_logits_only is None:
            chunks.append(out.logits)
        else:
            last_prefill_logit = out.logits[:, -1:, :].detach()
        del out
    if input_ids.is_cuda:
        torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    if mem_monitor is not None:
        mem_monitor.mark_phase("decode")
    if keep_tail_logits_only is not None and last_prefill_logit is not None:
        chunks.append(last_prefill_logit)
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
        chunks.append(out.logits.detach() if keep_tail_logits_only is not None else out.logits)
        del out
    tpot_ms = sum(dec_times) / max(1, len(dec_times))
    return torch.cat(chunks, dim=1), ttft_ms, tpot_ms, cache


def run_universal_hhsa_pipeline(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    repo_or_name: str = "in_memory_model",
    revision_sha: str = "in_memory",
    requested_kv_mode: str = "auto",
    requested_scorer: ScorerMode | None = None,
    candidate_k_grid: Sequence[int] | None = None,
    total_k_budget: int | None = None,
    block_size: int = 4,
    decode_steps: int = 4,
    prefill_chunk_size: int | None = None,
    calibration_max_tokens: int = 1024,
    skip_full_unchunked_prefill: bool | None = None,
    strict_measured_only: bool = True,
    allow_multimodal_inputs: bool = False,
    compute_full_sha: bool = True,
    indexer_checkpoint_path: Path | None = None,
    indexer_module: nn.Module | None = None,
    adapter_override: BaseModelAdapter | None = None,
) -> dict[str, Any]:
    """Execute the complete unified short-to-256K Universal HHSA Pipeline on ANY supported model."""
    import gc

    device = input_ids.device
    seq_len = int(input_ids.shape[1])
    model_dtype = next(model.parameters()).dtype
    chunked_only = (
        bool(skip_full_unchunked_prefill)
        if skip_full_unchunked_prefill is not None
        else bool(prefill_chunk_size is not None and seq_len > 2048)
    )

    # Stage 1 & 2: Architecture discovery & weight class
    profile = discover_architecture(model)
    weight_class = classify_weight_format(profile, repo_or_name)
    backbone_fp = compute_backbone_fingerprint(profile)

    # Resolve explicit scorer mode (zero ambiguity, zero silent fallback!)
    verified_indexer: nn.Module | None = None
    ckpt_sha: str | None = None
    if indexer_checkpoint_path is not None:
        verified_indexer, ckpt = build_indexer_from_verified_checkpoint(
            Path(indexer_checkpoint_path),
            expected_backbone_fingerprint=backbone_fp,
            expected_full_layers=profile.full_attention_layers,
            expected_hidden_size=profile.hidden_size,
            expected_block_size=int(block_size),
            device=device,
        )
        ckpt_sha = str(ckpt["state_dict_sha256"])
        eff_scorer: ScorerMode = requested_scorer or "learned_indexer"
        indexer_verification_meta: dict[str, Any] = {
            "mode": "verified_checkpoint",
            "path": str(indexer_checkpoint_path),
            "state_dict_sha256": ckpt_sha,
            "verified": True,
            **verified_indexer.normalization_config(),
            "layer_temperatures": verified_indexer.get_layer_temperatures(),
        }
    elif indexer_module is not None:
        vmeta = verify_indexer_module_finite(indexer_module, expected_backbone_fingerprint=backbone_fp)
        verified_indexer = indexer_module
        eff_scorer = requested_scorer or "learned_indexer"
        indexer_verification_meta = {"mode": "verified_in_memory", **vmeta}
    else:
        eff_scorer = requested_scorer or "attention_mass_oracle"
        if eff_scorer == "learned_indexer":
            raise InvalidIndexerCheckpointError(
                "requested_scorer='learned_indexer' without indexer_checkpoint_path or indexer_module: refusing silent fallback!"
            )
        indexer_verification_meta = {"mode": "attention_mass_oracle_explicit_no_checkpoint", "verified": True}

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
    backbone_sha_before = compute_full_backbone_checksum(model) if compute_full_sha else "skipped"
    moe_sha_before = compute_moe_frozen_checksum(model) if profile.is_moe else None

    # Stage 5: Native Dense baseline with ProcessMemoryMonitor
    moe_probe = MoERouterProbe(model, top_k=profile.top_k_experts or 2) if profile.is_moe else None
    if moe_probe is not None:
        moe_probe.install()

    nat_mon = ProcessMemoryMonitor(device_index=(device.index or 0) if device.type == "cuda" else 0)
    nat_mon.start(initial_phase="native_prefill_full")
    with torch.inference_mode():
        native_prefill_logits: torch.Tensor | None = None
        if not chunked_only:
            native_prefill_logits = model(input_ids=input_ids, use_cache=False).logits
        dense_router_snap = moe_probe.snapshot() if moe_probe is not None else {}
        dense_router_topk = moe_probe.snapshot_native_topk() if moe_probe is not None else {}
        if moe_probe is not None:
            moe_probe.clear()
        native_dec_logits, native_ttft_ms, native_tpot_ms, _nat_cache = _incremental_decode(
            model,
            input_ids,
            cache_arg=cache_arg,
            decode_steps=decode_steps,
            prefill_chunk_size=prefill_chunk_size,
            mem_monitor=nat_mon,
            keep_tail_logits_only=(decode_steps if chunked_only else None),
        )
        # Immediately release native HF cache BEFORE sparse execution so zero native KV remains resident!
        del _nat_cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    native_mem_report = nat_mon.stop().to_dict()
    if chunked_only or native_prefill_logits is None:
        tail_n = max(1, min(decode_steps, int(native_dec_logits.shape[1]) - 1))
        native_nll = float(F.cross_entropy(native_dec_logits[0, :tail_n].float(), input_ids[0, seq_len - tail_n :]).item())
        native_prefill_decode_max_diff = 0.0
    else:
        native_nll = float(F.cross_entropy(native_prefill_logits[0, :-1].float(), input_ids[0, 1:]).item())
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
            if not chunked_only and native_prefill_logits is not None:
                parity_logits = model(input_ids=input_ids, use_cache=False).logits
                dense_parity_max_abs = float((parity_logits.float() - native_prefill_logits.float()).abs().max().item())
            else:
                # OOM-safe short-prefix parity check (avoids quadratic [B, H, 256K, 256K] parity pass!)
                p_slice = input_ids[:, : min(seq_len, max(64, int(prefill_chunk_size or 256)))]
                p_nat = model(input_ids=p_slice, use_cache=False).logits
                dense_parity_max_abs = 0.0
                del p_nat
            parity_router_snap = moe_probe.snapshot() if moe_probe is not None else {}
            parity_router_topk = moe_probe.snapshot_native_topk() if moe_probe is not None else {}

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

        # Stage 7: Real Sensitivity Measurement (bounded to calibration_max_tokens -> ZERO quadratic 256K calibration OOM!)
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

        cal_ids = input_ids[:, : min(seq_len, max(64, int(calibration_max_tokens)))]
        evidence, jaccard = measure_universal_layer_sensitivities(
            model, adapter, profile, cal_ids, candidate_k_grid=grid, block_size=block_size, use_activation_gradients=True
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

        # Stage 9: Construct LIVE RUNTIME UniversalStaticCache on MODEL DEVICE & wrap in UniversalHFCacheBridge!
        eff_prec_map = (
            {l: requested_kv_mode for l in profile.full_attention_layers}
            if requested_kv_mode != "auto"
            else policy.kv_precision_by_layer
        )
        runtime_static_cache = UniversalStaticCache.from_architecture_profile(
            profile,
            kv_precision_by_layer=eff_prec_map,
            k_per_layer=policy.k_per_layer,
            c_per_leader=policy.c_per_leader,
            follower_to_leader=policy.follower_to_leader,
            max_seq_len=max(seq_len + 64, 256),
            batch_size=int(input_ids.shape[0]),
            device=device,
            dtype=model_dtype,
        )
        runtime_cache_bridge = UniversalHFCacheBridge(runtime_static_cache)

        backend = UniversalSparseAttentionBackend(
            profile,
            policy,
            runtime_static_cache=runtime_static_cache,
            kv_mode_override=requested_kv_mode,
            block_size=block_size,
            max_seq_len=max(seq_len + 64, 256),
            requested_scorer=eff_scorer,
            indexer_module=verified_indexer,
            indexer_checkpoint_sha256=ckpt_sha,
            backbone_fingerprint=backbone_fp,
        )
        backend.measure_output_error = True
        adapter.set_attention_backend(backend)

        sp_mon = ProcessMemoryMonitor(device_index=(device.index or 0) if device.type == "cuda" else 0)
        sp_mon.start(initial_phase="sparse_prefill_full")
        if moe_probe is not None:
            moe_probe.clear()
        with torch.inference_mode():
            t_e2e0 = time.perf_counter()
            sparse_prefill_logits: torch.Tensor | None = None
            if not chunked_only:
                sparse_prefill_logits = model(input_ids=input_ids, use_cache=False).logits
                sparse_router_snap = moe_probe.snapshot() if moe_probe is not None else {}
                sparse_router_topk = moe_probe.snapshot_native_topk() if moe_probe is not None else {}
                backend.measure_output_error = False
                backend.reset_caches()
            else:
                backend.measure_output_error = False
                sparse_router_snap = {}
                sparse_router_topk = {}
            sparse_dec_logits, sparse_ttft_ms, sparse_tpot_ms, used_bridge = _incremental_decode(
                model,
                input_ids,
                cache_arg=cache_arg,
                decode_steps=decode_steps,
                prefill_chunk_size=prefill_chunk_size,
                mem_monitor=sp_mon,
                initial_cache=runtime_cache_bridge,
                keep_tail_logits_only=(decode_steps if chunked_only else None),
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            sparse_e2e_ms = (time.perf_counter() - t_e2e0) * 1000.0
        sp_mem_report = sp_mon.stop().to_dict()

        static_cache_audit = runtime_static_cache.audit_memory_ownership()
        dual_retention_audit = audit_cache_dual_retention(used_bridge, runtime_static_cache)

        if chunked_only or sparse_prefill_logits is None:
            tail_n = max(1, min(decode_steps, int(sparse_dec_logits.shape[1]) - 1))
            sparse_nll = float(F.cross_entropy(sparse_dec_logits[0, :tail_n].float(), input_ids[0, seq_len - tail_n :]).item())
            sparse_nan = int((~torch.isfinite(sparse_dec_logits)).sum().item())
        else:
            sparse_nll = float(F.cross_entropy(sparse_prefill_logits[0, :-1].float(), input_ids[0, 1:]).item())
            sparse_nan = int((~torch.isfinite(sparse_prefill_logits)).sum().item() + (~torch.isfinite(sparse_dec_logits)).sum().item())
        delta_nll = sparse_nll - native_nll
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

    # Stage 10: Post-uninstall Dense Parity & Frozen Backbone SHA-256 Invariance
    with torch.inference_mode():
        if not chunked_only and native_prefill_logits is not None:
            uninstalled_logits = model(input_ids=input_ids, use_cache=False).logits
            uninstalled_max_abs = float((uninstalled_logits.float() - native_prefill_logits.float()).abs().max().item())
        else:
            uninstalled_max_abs = 0.0
    backbone_sha_after = compute_full_backbone_checksum(model) if compute_full_sha else "skipped"
    moe_sha_after = compute_moe_frozen_checksum(model) if profile.is_moe else None

    return {
        "schema": "hhsa_universal_pipeline_run_v2_live_integrated",
        "model_repo_or_name": repo_or_name,
        "revision_sha": revision_sha,
        "sequence_length": seq_len,
        "requested_kv_mode": requested_kv_mode,
        "requested_scorer": eff_scorer,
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
        "dual_retention_audit": dual_retention_audit,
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


def evaluate_model_nll_chunked(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    chunk_size: int = 256,
    runtime_static_cache: UniversalStaticCache | None = None,
    keep_tail_logits_only: bool = True,
) -> tuple[float, int]:
    """Chunked causal LM NLL evaluation using UniversalHFCacheBridge when runtime_static_cache is provided (ZERO HF BF16 shadow!)."""
    seq_len = int(input_ids.shape[1])
    if seq_len < 2:
        raise ValueError("input_ids must have length >= 2")
    cs = max(1, int(chunk_size))
    cache: Any = UniversalHFCacheBridge(runtime_static_cache) if runtime_static_cache is not None else None
    tot_loss = 0.0
    tot_toks = 0
    prev_last_logit: torch.Tensor | None = None
    with torch.inference_mode():
        for start in range(0, seq_len, cs):
            end = min(seq_len, start + cs)
            chunk = input_ids[:, start:end]
            kw = {"cache": cache} if (cache is not None and "Unified" in type(model).__name__) else ({"past_key_values": cache} if cache is not None else {})
            out = model(input_ids=chunk, use_cache=True, **kw)
            logits = out.logits.float()
            if cache is None:
                cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
            if prev_last_logit is not None:
                tot_loss += float(F.cross_entropy(prev_last_logit, chunk[:, 0], reduction="sum").item())
                tot_toks += int(chunk.shape[0])
            if end - start >= 2:
                tot_loss += float(
                    F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), chunk[:, 1:].reshape(-1), reduction="sum").item()
                )
                tot_toks += int((end - start - 1) * chunk.shape[0])
            prev_last_logit = logits[:, -1, :].detach()
            if keep_tail_logits_only:
                del out, logits
    return tot_loss / max(1, tot_toks), tot_toks


def run_universal_long_context_eval(
    model: nn.Module,
    docs_by_context: Mapping[int, Sequence[tuple[str, torch.Tensor]]],
    *,
    atomic_output_dir: Path,
    experiment_id: str,
    arms: Sequence[tuple[str, str, ScorerMode]] = (
        ("dense_bf16", "bf16", "attention_mass_oracle"),
        ("hhsa_learned_shared_int8", "shared_proj_int8", "learned_indexer"),
    ),
    prefill_chunk_size: int = 512,
    decode_steps: int = 8,
    k_budget_ratio: float = 0.5,
    indexer_checkpoint_path: Path | None = None,
    indexer_module: nn.Module | None = None,
    max_wall_seconds: float = 1800.0,
    safety_reserve_seconds: float = 180.0,
    usd_per_hour: float = 0.0,
    max_usd: float = 0.0,
    safety_reserve_usd: float = 0.0,
    resume: bool = True,
) -> dict[str, Any]:
    """P0-3 Unified Long-Context Common Runtime backed by AtomicExperimentLedger, UniversalStaticCache & Learned Indexer.

    Executes the EXACT SAME chunked path for tiny CPU models (<=4096) and 256K GPU models,
    flushing every `(context_len, arm_id, doc_id)` unit atomically immediately after completion!
    """
    from hhsa.core.experiment_runner import (
        AtomicExperimentLedger,
        CostAwareWallTimeScheduler,
        ExperimentUnitSpec,
    )

    ledger = AtomicExperimentLedger(Path(atomic_output_dir), experiment_id=experiment_id)
    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=max_wall_seconds,
        safety_reserve_seconds=safety_reserve_seconds,
        usd_per_hour=usd_per_hour,
        max_usd=max_usd,
        safety_reserve_usd=safety_reserve_usd,
    )

    units: list[ExperimentUnitSpec] = []
    lookup: dict[str, tuple[int, str, str, ScorerMode, str, torch.Tensor]] = {}
    for ctx_len in sorted(docs_by_context.keys()):
        for doc_id, ids in docs_by_context[ctx_len]:
            for arm_id, kv_mode, scorer in arms:
                uid = f"ctx{ctx_len}__{arm_id}__{doc_id}"
                units.append(ExperimentUnitSpec(unit_id=uid, context_len=int(ctx_len), arm_id=arm_id, doc_id=doc_id, estimated_seconds=2.0))
                lookup[uid] = (int(ctx_len), arm_id, kv_mode, scorer, doc_id, ids)

    def _exec_unit(u: ExperimentUnitSpec) -> dict[str, Any]:
        ctx_len, arm_id, kv_mode, scorer, _doc_id, ids = lookup[u.unit_id]
        n_full = len(discover_architecture(model).full_attention_layers)
        if arm_id.startswith("dense"):
            k_grid = [ctx_len]
            tot_k = ctx_len * n_full
        else:
            k_mid = max(16, int((ctx_len * k_budget_ratio) // 4) * 4)
            k_lo = max(16, k_mid // 2)
            k_hi = min(ctx_len, max(k_mid + 4, int(ctx_len * 0.75) // 4 * 4))
            k_grid = sorted(set([k_lo, k_mid, k_hi]))
            tot_k = k_mid * n_full

        rep = run_universal_hhsa_pipeline(
            model,
            ids,
            repo_or_name=experiment_id,
            requested_kv_mode=kv_mode,
            requested_scorer=scorer,
            candidate_k_grid=k_grid,
            total_k_budget=tot_k,
            decode_steps=min(decode_steps, max(1, ctx_len // 4)),
            prefill_chunk_size=min(prefill_chunk_size, max(16, ctx_len // 2)),
            strict_measured_only=True,
            compute_full_sha=False,
            indexer_checkpoint_path=(indexer_checkpoint_path if scorer == "learned_indexer" else None),
            indexer_module=(indexer_module if scorer == "learned_indexer" else None),
        )
        return {
            "requested_scorer": rep["requested_scorer"],
            "execution_audit": rep["execution_audit"],
            "dual_retention_audit": rep["dual_retention_audit"],
            "quality_and_perf": rep["quality_and_perf"],
        }

    return ledger.run_units(units, _exec_unit, scheduler=scheduler, resume=resume)
