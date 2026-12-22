"""Priority 4 & 8 — Universal Shape-Aware Attention & D512 Shared-Projection Dispatcher.

Routes ANY full-attention layer geometry cleanly without hardcoding D=256 or H_kv=4:
  - Head dims: D in {64, 128, 256, 512} (plus heterogeneous per-layer geometry!)
  - Head groupings: MQA (H_kv=1), GQA (1 < H_kv < H_q), MHA (H_kv == H_q)
  - KV storage modes:
      * bf16_dense / bf16_sparse
      * dual_kivi_k8v4 / dual_kivi_k4v4 (general D via triton_kivi_static_sparse_attention;
        opt_v2 / r25_gqa4_d128 selected ONLY when exact D==256 & GQA geometry matches!)
      * shared_proj_kivi_d512 (Gemma 4 attention_k_eq_v=True: stores single raw projection p,
        reconstructs K via k_norm + Proportional RoPE and V via scale-free v_norm strictly on K_sel!)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

KernelRoute = Literal[
    "d512_shared_proj_kivi",
    "d256_r25_gqa4_k8v4",
    "d256_opt_v2_gqa2_k8v4",
    "general_triton_kivi_ref",
    "general_bf16_sparse_splitk",
    "torch_reference_exact",
]


@dataclass(frozen=True)
class ShapeDispatchDecision:
    route: KernelRoute
    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    grouping: str
    kv_mode: str
    attention_k_eq_v: bool
    recommended_num_splits: int
    reason: str


def select_universal_attention_route(
    *,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    kv_mode: str,
    attention_k_eq_v: bool = False,
    use_cuda: bool = True,
    prefer_opt_d256: str = "opt_v2",
    k_tokens: int = 10240,
) -> ShapeDispatchDecision:
    """Pure shape-aware kernel selector (zero model-name branching; supports D=64/128/256/512 + MQA/GQA/MHA)."""
    d = int(head_dim)
    hq = int(num_q_heads)
    hkv = int(num_kv_heads)
    if hq <= 0 or hkv <= 0 or hq % hkv != 0:
        raise ValueError(f"Invalid GQA/MQA/MHA geometry: Hq={hq}, Hkv={hkv}")
    n_rep = hq // hkv
    grouping = "MQA" if hkv == 1 else ("MHA" if hkv == hq else f"GQA-{n_rep}")
    mode = str(kv_mode).strip().lower()

    # 1. Gemma 4 / Shared-Projection D=512 route (attention_k_eq_v=True)
    if attention_k_eq_v and mode in ("shared_proj_bf16", "shared_proj_int8", "shared_proj_int4", "shared_proj_kivi"):
        if d != 512:
            raise ValueError(f"shared_proj_kivi route currently targets D=512, got D={d}")
        from hhsa.kernels.triton_d512_kivi_shared_kv import resolve_d512_splitk_num_splits

        ns = resolve_d512_splitk_num_splits(k_tokens, hq)
        return ShapeDispatchDecision(
            route="d512_shared_proj_kivi",
            head_dim=d,
            num_q_heads=hq,
            num_kv_heads=hkv,
            grouping=grouping,
            kv_mode=mode,
            attention_k_eq_v=True,
            recommended_num_splits=ns,
            reason=f"Shared-Projection K/V reconstruction route for D={d} {grouping} (preserves k_norm+Proportional RoPE vs v_norm).",
        )

    # 2. BF16 sparse decode route (universal across D=64/128/256/512)
    if mode == "bf16":
        if use_cuda and d in (64, 128, 256, 512):
            ns = 16 if d <= 256 else 8
            return ShapeDispatchDecision(
                route="general_bf16_sparse_splitk",
                head_dim=d,
                num_q_heads=hq,
                num_kv_heads=hkv,
                grouping=grouping,
                kv_mode=mode,
                attention_k_eq_v=attention_k_eq_v,
                recommended_num_splits=ns,
                reason=f"Universal Split-K BF16 sparse decode for D={d} {grouping}.",
            )
        return ShapeDispatchDecision(
            route="torch_reference_exact",
            head_dim=d,
            num_q_heads=hq,
            num_kv_heads=hkv,
            grouping=grouping,
            kv_mode=mode,
            attention_k_eq_v=attention_k_eq_v,
            recommended_num_splits=1,
            reason=f"Exact PyTorch fallback for CPU or non-power-of-two D={d}.",
        )

    # 3. Dual-buffer KIVI K8V8 / K8V4 / K4V4 routes
    if mode in ("kivi_k8v8", "kivi_k8v4", "kivi_k4v4"):
        if use_cuda and mode == "kivi_k8v4" and d == 256:
            if prefer_opt_d256 == "r25_gqa4_d128" and n_rep == 4:
                return ShapeDispatchDecision(
                    route="d256_r25_gqa4_k8v4",
                    head_dim=d,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    grouping=grouping,
                    kv_mode=mode,
                    attention_k_eq_v=attention_k_eq_v,
                    recommended_num_splits=64,
                    reason="Exact D=256 GQA-4 match -> R25 GQA-4 2x128 tiled K8V4 kernel (R=64).",
                )
            if prefer_opt_d256 in ("opt_v2", "r25_gqa4_d128") and n_rep % 2 == 0:
                return ShapeDispatchDecision(
                    route="d256_opt_v2_gqa2_k8v4",
                    head_dim=d,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    grouping=grouping,
                    kv_mode=mode,
                    attention_k_eq_v=attention_k_eq_v,
                    recommended_num_splits=32,
                    reason="Exact D=256 even-GQA match -> frozen opt_v2 GQA-2 K8V4 baseline (R=32).",
                )
        if use_cuda and d in (64, 128, 256, 512):
            return ShapeDispatchDecision(
                route="general_triton_kivi_ref",
                head_dim=d,
                num_q_heads=hq,
                num_kv_heads=hkv,
                grouping=grouping,
                kv_mode=mode,
                attention_k_eq_v=attention_k_eq_v,
                recommended_num_splits=16 if d <= 256 else 8,
                reason=f"General Triton KIVI kernel for D={d} {grouping} ({mode}); avoids D=256-only specialization.",
            )
        return ShapeDispatchDecision(
            route="torch_reference_exact",
            head_dim=d,
            num_q_heads=hq,
            num_kv_heads=hkv,
            grouping=grouping,
            kv_mode=mode,
            attention_k_eq_v=attention_k_eq_v,
            recommended_num_splits=1,
            reason=f"Exact CPU reference KIVI decode for D={d} {grouping}.",
        )

    raise ValueError(f"Unsupported kv_mode={kv_mode!r}")


def execute_universal_decode(
    decision: ShapeDispatchDecision,
    *,
    q: torch.Tensor,
    token_slots: torch.Tensor,
    scaling: float,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    kivi_layer: Any = None,
    shared_kv_cache: Any = None,
    k_norm_weight: torch.Tensor | None = None,
    cos_table: torch.Tensor | None = None,
    sin_table: torch.Tensor | None = None,
    splitk_workspace: Any = None,
) -> torch.Tensor:
    """Execute the shape-selected decode kernel with strict contract checks."""
    route = decision.route
    if route == "d512_shared_proj_kivi":
        from hhsa.kernels.triton_d512_kivi_shared_kv import d512_kivi_shared_kv_sparse_decode

        if shared_kv_cache is None or k_norm_weight is None or cos_table is None or sin_table is None:
            raise ValueError("d512_shared_proj_kivi requires shared_kv_cache, k_norm_weight, cos_table, sin_table")
        return d512_kivi_shared_kv_sparse_decode(
            q,
            shared_kv_cache,
            token_slots.reshape(-1),
            k_norm_weight,
            cos_table,
            sin_table,
            scaling=scaling,
            num_splits=decision.recommended_num_splits,
            splitk_workspace=splitk_workspace,
        )
    if route == "d256_r25_gqa4_k8v4":
        from hhsa.kernels.triton_kivi_static_graph_r25 import launch_r25_k8v4

        return launch_r25_k8v4(
            "r25_gqa4_d128", q, kivi_layer, token_slots, scaling=scaling,
            num_splits=decision.recommended_num_splits, splitk_workspace=splitk_workspace,
        )
    if route == "d256_opt_v2_gqa2_k8v4":
        from hhsa.kernels.triton_kivi_static_graph_opt import triton_kivi_k8v4_opt_v2_gqa_2head

        return triton_kivi_k8v4_opt_v2_gqa_2head(
            q, kivi_layer, token_slots, scaling=scaling,
            num_splits=decision.recommended_num_splits, splitk_workspace=splitk_workspace,
        )
    if route == "general_triton_kivi_ref":
        from hhsa.kernels.triton_kivi_static_graph import triton_kivi_static_sparse_attention

        return triton_kivi_static_sparse_attention(
            q, kivi_layer, token_slots, scaling=scaling,
            num_splits=decision.recommended_num_splits, splitk_workspace=splitk_workspace,
        )
    if route == "general_bf16_sparse_splitk":
        from hhsa.kernels.triton_dense_static_decode import triton_sparse_static_decode

        return triton_sparse_static_decode(
            q, k, v, token_slots, scaling=scaling, num_splits=decision.recommended_num_splits,
        )
    # Exact PyTorch reference fallback (works for ANY D, MQA/GQA/MHA on CPU/GPU)
    if kivi_layer is not None:
        from hhsa.kernels.triton_kivi_static_graph import triton_kivi_static_sparse_attention

        return triton_kivi_static_sparse_attention(q, kivi_layer, token_slots, scaling=scaling, num_splits=1)
    assert k is not None and v is not None
    hq, hkv = int(q.shape[1]), int(k.shape[1])
    n_rep = hq // hkv
    tk = int(k.shape[2])
    slots = token_slots.reshape(-1).to(torch.long)
    valid = (slots >= 0) & (slots < tk)
    safe = slots.clamp(0, max(0, tk - 1))
    ks = k.index_select(2, safe)
    vs = v.index_select(2, safe)
    if n_rep > 1:
        ks = ks.repeat_interleave(n_rep, dim=1)
        vs = vs.repeat_interleave(n_rep, dim=1)
    scores = torch.matmul(q.float(), ks.float().transpose(-1, -2)) * float(scaling)
    scores = scores.masked_fill(~valid.view(1, 1, 1, -1), float("-inf"))
    probs = torch.where(valid.any(), torch.softmax(scores, dim=-1), torch.zeros_like(scores)).to(q.dtype)
    return torch.matmul(probs, vs)
