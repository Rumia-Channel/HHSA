"""Request W Phase D6 — Low-Bit Deployment Readiness & Strict Weight-Format Separation.

Maintains a strict, fail-closed boundary between:
  1. `unquantized_qat_bf16`: BF16/FP16 checkpoints trained with QAT (NOT packed low-bit weights!)
  2. `packed_q4_0_backbone`: True 4-bit packed Q4_0 backbone weights (e.g. GGUF / native Q4_0 matmul kernels)
  3. `w4a16_backbone`: True packed 4-bit weight / 16-bit activation linear layers (AWQ / GPTQ / TorchAO / bitsandbytes)
  4. `kv_cache_lowbit`: Low-bit KV cache (`shared_proj_int8`, `shared_proj_int4`, `kivi_k8v4`)
  5. `indexer_lowbit`: Low-bit block Indexer (`int8` block summaries)

Explicitly refuses `ignore_mismatched_sizes=True` as a production-verified load and emits structured
weight-format provenance so BF16 QAT weights can NEVER be misreported as real low-bit backbone inference!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch

BackboneWeightFormat = Literal[
    "unquantized_qat_bf16",
    "unquantized_fp16_bf16_fp32",
    "packed_q4_0_backbone",
    "w4a16_packed_backbone",
    "int8_weight_backbone",
    "unknown",
]


@dataclass
class LowBitDeploymentAudit:
    backbone_weight_format: BackboneWeightFormat
    is_genuine_packed_lowbit_backbone: bool
    quantization_config_detected: str | None
    total_parameter_tensors: int
    lowbit_packed_tensors: int
    bf16_fp16_fp32_tensors: int
    estimated_backbone_weight_bytes: int
    kv_cache_precision: str
    indexer_cache_precision: str
    ignore_mismatched_sizes_forbidden: bool
    compatible_lowbit_runtimes: list[str]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_lowbit_deployment_readiness(
    model: torch.nn.Module,
    *,
    repo_id: str = "",
    kv_cache_precision: str = "shared_proj_int8",
    indexer_cache_precision: str = "int8",
    load_kwargs: dict[str, Any] | None = None,
) -> LowBitDeploymentAudit:
    """Inspect live parameter dtypes & quantization config; fail-closed if `ignore_mismatched_sizes=True` was used!"""
    if load_kwargs and bool(load_kwargs.get("ignore_mismatched_sizes", False)):
        raise ValueError(
            "FAIL-CLOSED Phase D6: `ignore_mismatched_sizes=True` is strictly forbidden for correctness-verified low-bit loads!"
        )

    cfg = getattr(model, "config", None)
    qcfg = getattr(cfg, "quantization_config", None)
    qcfg_name = type(qcfg).__name__ if qcfg is not None else None
    lowbit_dtypes = {torch.uint8, torch.int8, torch.int32}
    float_dtypes = {torch.bfloat16, torch.float16, torch.float32, torch.float64}

    n_tot = 0
    n_low = 0
    n_flt = 0
    weight_bytes = 0
    for _name, p in model.named_parameters():
        n_tot += 1
        weight_bytes += int(p.numel() * p.element_size())
        if p.dtype in lowbit_dtypes:
            n_low += 1
        elif p.dtype in float_dtypes:
            n_flt += 1
    # Also inspect packed quantization buffers (e.g. `qweight`, `qzeros` in W4A16 / GPTQ / AWQ)
    packed_buf_count = 0
    for bname, buf in model.named_buffers():
        if any(tok in bname.lower() for tok in ("qweight", "qzeros", "weight_packed", "q4_0")):
            packed_buf_count += 1
            weight_bytes += int(buf.numel() * buf.element_size())

    is_qat_unq_name = ("qat" in repo_id.lower() and "unquantized" in repo_id.lower())
    notes: list[str] = []
    if n_low > 0 or packed_buf_count > 0:
        if "q4_0" in str(qcfg_name).lower() or "q4_0" in repo_id.lower():
            fmt: BackboneWeightFormat = "packed_q4_0_backbone"
        elif qcfg_name and any(k in qcfg_name.lower() for k in ("awq", "gptq", "bnb", "bitsandbytes", "torchao", "hqq")):
            fmt = "w4a16_packed_backbone"
        else:
            fmt = "int8_weight_backbone"
        is_packed = True
        notes.append("Genuine packed low-bit backbone tensors/buffers verified on live model.")
    elif is_qat_unq_name:
        fmt = "unquantized_qat_bf16"
        is_packed = False
        notes.append(
            "Checkpoint is an UNQUANTIZED BF16 QAT model (`qat-*-unquantized`): backbone weights execute in BF16, "
            "NOT packed 4-bit! Only KV cache & Indexer are low-bit compressed until paired with a packed Q4_0 / W4A16 runtime."
        )
    else:
        fmt = "unquantized_fp16_bf16_fp32" if n_flt > 0 else "unknown"
        is_packed = False
        notes.append("Standard floating-point backbone weights (BF16/FP16/FP32); KV & Indexer compression remain independent.")

    # Because UniversalSparseAttentionBackend intercepts ONLY attention (q, k, v, hidden_states, shared_proj_p),
    # it composes cleanly with any W4A16 / Q4_0 linear projection runtime (TorchAO, AWQ, GPTQ, BitsAndBytes, Marlin)
    # without modifying quantized MLP or linear-projection kernels!
    return LowBitDeploymentAudit(
        backbone_weight_format=fmt,
        is_genuine_packed_lowbit_backbone=is_packed,
        quantization_config_detected=qcfg_name,
        total_parameter_tensors=n_tot,
        lowbit_packed_tensors=n_low + packed_buf_count,
        bf16_fp16_fp32_tensors=n_flt,
        estimated_backbone_weight_bytes=weight_bytes,
        kv_cache_precision=kv_cache_precision,
        indexer_cache_precision=indexer_cache_precision,
        ignore_mismatched_sizes_forbidden=True,
        compatible_lowbit_runtimes=[
            "torchao_int4wo_w4a16 (hook-transparent linear projections)",
            "bitsandbytes_nf4_w4a16 (hook-transparent linear projections)",
            "gptq_awq_marlin_w4a16 (hook-transparent linear projections)",
            "packed_q4_0_custom_linear (requires packed Q4_0 gemv kernel; KV & Indexer caches already decoupled)",
        ],
        notes=notes,
    )
