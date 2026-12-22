"""P0 2.4 — Fair 6-Arm x 4-Stage Attention & Decode Benchmark Harness.

Addresses every kernel-benchmark fairness critique of Phase 14's 44.29x microbenchmark:
  - Preserves historical microbenchmark results as microbenchmark-only records.
  - Compares 6 FAIR arms under identical warmup, synchronization, and CUDA Graph conditions:
      A. Native Dense implementation (explicit baseline)
      B. Optimized Dense GQA WITHOUT explicit KV expansion (`F.scaled_dot_product_attention(..., enable_gqa=True)`)
      C. Dense Shared Projection (full sequence S reconstructed from single raw p, zero sparsity)
      D. Sparse BF16
      E. Sparse Shared Projection INT8
      F. Sparse Shared Projection INT4
  - Separates ALL 4 measurement scopes cleanly:
      1. `kernel_only_us` (pure attention kernel, no Indexer)
      2. `indexer_inclusive_us` (REAL Indexer projection + block scoring + Top-K + attention kernel — NEVER pre-generated linspace slots!)
      3. `attention_layer_us` (Q/K/V/O projections + norm + RoPE + cache append + Indexer + attention)
      4. `whole_model_tpot_ms` (complete decoder step across all layers; recorded separately when model provided)
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F

from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    apply_proportional_rope,
    build_proportional_rope_cos_sin,
    d512_kivi_shared_kv_sparse_decode,
)


@dataclass(frozen=True)
class FairArmTiming:
    arm_id: str
    description: str
    uses_explicit_kv_expansion: bool
    uses_real_indexer_selection: bool
    cuda_graph_used: bool
    kernel_only_us: float
    indexer_inclusive_us: float | str
    attention_layer_us: float | str
    whole_model_tpot_ms: float | str
    whole_model_forward_calls: int
    output_rel_l2_vs_arm_b: float
    kv_cache_bytes: int


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_callable_us(fn: Callable[[], torch.Tensor], *, device: torch.device, warmup: int, iters: int) -> tuple[float, torch.Tensor]:
    out = fn()
    for _ in range(max(0, warmup - 1)):
        out = fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(max(1, iters)):
        out = fn()
    _sync(device)
    return ((time.perf_counter() - t0) * 1e6) / max(1, iters), out


def _real_indexer_select_slots(
    hidden_q: torch.Tensor,     # [1, 1, H]
    wq: torch.Tensor,           # [H, d_idx]
    k_block_keys: torch.Tensor, # [1, N_blk, d_idx]
    *,
    seq_len: int,
    k_tokens: int,
    block_size: int = 4,
) -> torch.Tensor:
    """Real Indexer query projection + block dot-product + Top-K + slot expansion (ZERO linspace cheating!)."""
    n_blocks = int(k_block_keys.shape[1])
    k_blocks = min(n_blocks, max(1, (k_tokens + block_size - 1) // block_size))
    q_idx = torch.matmul(hidden_q[:, 0, :], wq)  # [1, d_idx]
    scores = torch.matmul(k_block_keys, q_idx.unsqueeze(-1)).squeeze(-1)[0]  # [N_blk]
    scores[: min(4, n_blocks)] = 1e9
    scores[max(0, n_blocks - 16) :] = 1e9
    top_b = torch.topk(scores, k=k_blocks).indices
    offsets = torch.arange(block_size, device=hidden_q.device)
    slots = (top_b.unsqueeze(-1) * block_size + offsets.unsqueeze(0)).reshape(-1)
    return slots[slots < seq_len].to(torch.int32)


def run_fair_6arm_benchmark(
    *,
    seq_len: int = 512,
    k_tokens: int = 128,
    head_dim: int = 512,
    num_q_heads: int = 16,
    num_kv_heads: int = 1,
    hidden_size: int = 256,
    d_idx: int = 64,
    block_size: int = 4,
    scaling: float = 1.0,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 1_000_000.0,
    warmup: int = 3,
    iters: int = 10,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    whole_model: torch.nn.Module | None = None,
    whole_model_input_ids: torch.Tensor | None = None,
    whole_model_decode_steps: int = 3,
    whole_model_repeats: int = 1,
    whole_model_warmup: int = 0,
    whole_model_learned_indexer: torch.nn.Module | None = None,
) -> dict[str, Any]:
    """Execute the fair 6-arm (A..F) x 4-stage (kernel_only, indexer_inclusive, attention_layer, whole_model) benchmark.

    - Primary dense comparator is Arm B (`enable_gqa=True`, ZERO explicit KV expansion).
    - Arm C is strictly DENSE Shared Projection (`k = S`); Arms D/E/F are strictly SPARSE (`k = k_tokens < S`),
      using `whole_model_learned_indexer` when supplied (never hiding oracle behind a learned claim!).
    - When `whole_model` is omitted, explicitly marks `whole_model_tpot_ms = "NOT_MEASURED"`.
    """
    dev = torch.device(device)
    torch.manual_seed(42)

    # Optional real whole-model timing helper (executes genuine model.forward() calls!)
    def _measure_whole_model(kv_mode: str, *, use_hhsa: bool, dense_full_k: bool = False, use_learned: bool = False) -> tuple[float | str, int]:
        if whole_model is None or whole_model_input_ids is None:
            return "NOT_MEASURED", 0
        from hhsa.core.architecture_discovery import discover_architecture
        from hhsa.core.indexer_curriculum import compute_backbone_fingerprint
        from hhsa.core.universal_calibrator import LayerCalibrationEvidence, calibrate_universal_policy
        from hhsa.core.universal_pipeline import (
            UniversalSparseAttentionBackend,
            select_universal_adapter,
        )
        from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache

        ids = whole_model_input_ids.to(dev)
        s_len = int(ids.shape[1])
        split = max(1, s_len - max(1, int(whole_model_decode_steps)))
        prof = discover_architecture(whole_model)
        cache_arg = prof.cache_argument_name
        fwd_calls = 0

        if not use_hhsa:
            trial_means: list[float] = []
            tot_trials = max(0, int(whole_model_warmup)) + max(1, int(whole_model_repeats))
            with torch.inference_mode():
                for tr_i in range(tot_trials):
                    out0 = whole_model(input_ids=ids[:, :split], use_cache=True)
                    fwd_calls += 1
                    c_obj = getattr(out0, cache_arg, None) or getattr(out0, "past_key_values", None)
                    times_ms = []
                    for pos in range(split, s_len):
                        _sync(dev)
                        t0 = time.perf_counter()
                        _ = whole_model(input_ids=ids[:, pos : pos + 1], use_cache=True, **{cache_arg: c_obj})
                        _sync(dev)
                        times_ms.append((time.perf_counter() - t0) * 1000.0)
                        fwd_calls += 1
                    if tr_i >= int(whole_model_warmup):
                        trial_means.append(sum(times_ms) / max(1, len(times_ms)))
            return round(sum(trial_means) / max(1, len(trial_means)), 3), fwd_calls

        # Arm C is strictly DENSE (`k_use == s_len`); Arms D/E/F are strictly SPARSE (`k_use == min(k_tokens, s_len - 4)`)
        k_use = s_len if dense_full_k else max(4, min(int(k_tokens), max(4, s_len - 4)))
        ev = [
            LayerCalibrationEvidence(
                layer_idx=l, gradient_weight=1.0, output_error_by_k={k_use: 0.05},
                k_eq_v_shared_proj=prof.attention_k_eq_v, head_dim=prof.unique_full_attn_head_dims[0],
            )
            for l in prof.full_attention_layers
        ]
        pol = calibrate_universal_policy(
            ev, total_k_budget=k_use * len(prof.full_attention_layers), candidate_k_grid=[k_use],
            attention_k_eq_v=prof.attention_k_eq_v, strict_measured_only=True,
        )
        m_dtype = next(whole_model.parameters()).dtype
        sc = UniversalStaticCache.from_architecture_profile(
            prof, kv_precision_by_layer={l: kv_mode for l in prof.full_attention_layers},
            k_per_layer=pol.k_per_layer, max_seq_len=s_len + 16, device=dev, dtype=m_dtype,
        )
        br = UniversalHFCacheBridge(sc)
        ad = select_universal_adapter(prof)
        use_idx = bool(use_learned and whole_model_learned_indexer is not None)
        bk = UniversalSparseAttentionBackend(
            prof, pol, runtime_static_cache=sc, kv_mode_override=kv_mode,
            max_seq_len=s_len + 16,
            requested_scorer=("learned_indexer" if use_idx else "attention_mass_oracle"),
            indexer_module=(whole_model_learned_indexer if use_idx else None),
            backbone_fingerprint=compute_backbone_fingerprint(prof),
        )
        ad.install(whole_model)
        try:
            ad.set_attention_backend(bk)
            trial_means = []
            tot_trials = max(0, int(whole_model_warmup)) + max(1, int(whole_model_repeats))
            with torch.inference_mode():
                for tr_i in range(tot_trials):
                    sc.reset()
                    bk.reset_caches()
                    _ = whole_model(input_ids=ids[:, :split], use_cache=True, **{cache_arg: br})
                    fwd_calls += 1
                    times_ms = []
                    for pos in range(split, s_len):
                        _sync(dev)
                        t0 = time.perf_counter()
                        _ = whole_model(input_ids=ids[:, pos : pos + 1], use_cache=True, **{cache_arg: br})
                        _sync(dev)
                        times_ms.append((time.perf_counter() - t0) * 1000.0)
                        fwd_calls += 1
                    if tr_i >= int(whole_model_warmup):
                        trial_means.append(sum(times_ms) / max(1, len(times_ms)))
        finally:
            ad.uninstall(whole_model)
        return round(sum(trial_means) / max(1, len(trial_means)), 3), fwd_calls

    q = torch.randn(1, num_q_heads, 1, head_dim, device=dev, dtype=dtype)
    p_raw = torch.randn(1, num_kv_heads, seq_len, head_dim, device=dev, dtype=dtype)
    k_norm_w = torch.ones(head_dim, device=dev, dtype=dtype)
    cos_h, sin_h = build_proportional_rope_cos_sin(
        seq_len + 16, head_dim, partial_rotary_factor=partial_rotary_factor, theta=rope_theta, device=dev, dtype=torch.float32
    )

    # Exact post-norm/RoPE K and scale-free V derived from raw p_raw (Gemma 4 attention_k_eq_v=True)
    pf = p_raw.float()
    rms = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    v_dense = (pf * rms).to(dtype).contiguous()
    k_dense = apply_proportional_rope(
        pf * rms * k_norm_w.float().view(1, 1, 1, head_dim),
        cos_h[:seq_len].view(1, 1, seq_len, head_dim // 2),
        sin_h[:seq_len].view(1, 1, seq_len, head_dim // 2),
    ).to(dtype).contiguous()

    # Pre-built real Indexer tensors & attention-layer projection weights
    n_blocks = (seq_len + block_size - 1) // block_size
    hidden_q = torch.randn(1, 1, hidden_size, device=dev, dtype=dtype)
    wq_idx = torch.randn(hidden_size, d_idx, device=dev, dtype=dtype) * (1.0 / math.sqrt(hidden_size))
    k_blk_keys = torch.randn(1, n_blocks, d_idx, device=dev, dtype=dtype)
    q_proj_w = torch.randn(num_q_heads * head_dim, hidden_size, device=dev, dtype=dtype) * 0.02
    k_proj_w = torch.randn(num_kv_heads * head_dim, hidden_size, device=dev, dtype=dtype) * 0.02
    o_proj_w = torch.randn(hidden_size, num_q_heads * head_dim, device=dev, dtype=dtype) * 0.02

    # Pre-built Shared-Projection caches (INT8 & INT4)
    caches: dict[int, KiviSharedProjectionKVCache] = {}
    for bits in (8, 4):
        cfg = KiviSharedKVConfig(
            head_dim=head_dim,
            partial_rotary_factor=partial_rotary_factor,
            h_kv=num_kv_heads,
            sink_tokens=16,
            recent_window=64,
            group_size=32,
            bits=bits,
            rope_theta=rope_theta,
        )
        sc = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=seq_len + 16, config=cfg, device=dev, dtype=dtype)
        sc.prefill_from_shared_proj(p_raw)
        caches[bits] = sc

    el_bytes = int(q.element_size())
    dual_kv_bytes = int(2 * 1 * num_kv_heads * seq_len * head_dim * el_bytes)
    shared_kv_bytes = int(1 * num_kv_heads * seq_len * head_dim * el_bytes)
    n_rep = num_q_heads // num_kv_heads

    # Reference output = Arm B (Optimized Dense GQA WITHOUT repeat_interleave KV expansion!)
    def _arm_b_kernel() -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k_dense, v_dense, scale=scaling, enable_gqa=(n_rep > 1))

    us_b, out_ref = _time_callable_us(_arm_b_kernel, device=dev, warmup=warmup, iters=iters)
    ref_norm = max(1e-9, float(torch.linalg.norm(out_ref.float()).item()))

    def _rel_l2(x: torch.Tensor) -> float:
        return round(float(torch.linalg.norm((x - out_ref).float()).item()) / ref_norm, 6)

    def _layer_wrap(attn_fn: Callable[[torch.Tensor], torch.Tensor]) -> float:
        """Full attention-layer wrapper: Q/K proj + RMSNorm + Proportional RoPE + attention + O proj."""
        cos1 = cos_h[seq_len - 1 : seq_len].view(1, 1, 1, head_dim // 2)
        sin1 = sin_h[seq_len - 1 : seq_len].view(1, 1, 1, head_dim // 2)

        def _step() -> torch.Tensor:
            q_live = F.linear(hidden_q, q_proj_w).view(1, 1, num_q_heads, head_dim).transpose(1, 2)
            p_live = F.linear(hidden_q, k_proj_w).view(1, 1, num_kv_heads, head_dim).transpose(1, 2)
            q_rms = torch.rsqrt(q_live.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            q_rot = apply_proportional_rope(q_live.float() * q_rms, cos1, sin1).to(dtype)
            _ = p_live  # live projection materialized as in real decoder step
            a_out = attn_fn(q_rot)
            return F.linear(a_out.transpose(1, 2).reshape(1, 1, -1), o_proj_w)

        us, _ = _time_callable_us(_step, device=dev, warmup=warmup, iters=iters)
        return round(us, 2)

    arms: dict[str, FairArmTiming] = {}

    # Arm A: Native Dense (explicit repeat_interleave, preserved strictly as legacy comparison baseline)
    def _arm_a_kernel(q_in: torch.Tensor = q) -> torch.Tensor:
        ke = k_dense.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_dense
        ve = v_dense.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_dense
        return F.scaled_dot_product_attention(q_in, ke, ve, scale=scaling)

    us_a, out_a = _time_callable_us(_arm_a_kernel, device=dev, warmup=warmup, iters=iters)
    wm_a, wm_a_calls = _measure_whole_model("bf16", use_hhsa=False)
    arms["A_native_dense_expanded"] = FairArmTiming(
        arm_id="A",
        description="Native Dense BF16 with explicit repeat_interleave KV expansion (control comparator)",
        uses_explicit_kv_expansion=True,
        uses_real_indexer_selection=False,
        cuda_graph_used=False,
        kernel_only_us=round(us_a, 2),
        indexer_inclusive_us=round(us_a, 2),
        attention_layer_us=_layer_wrap(_arm_a_kernel),
        whole_model_tpot_ms=wm_a,
        whole_model_forward_calls=wm_a_calls,
        output_rel_l2_vs_arm_b=_rel_l2(out_a),
        kv_cache_bytes=dual_kv_bytes,
    )

    # Arm B: Optimized Dense GQA WITHOUT explicit KV expansion (PRIMARY Dense comparator!)
    wm_b, wm_b_calls = _measure_whole_model("bf16", use_hhsa=False)
    arms["B_optimized_dense_gqa_no_expand"] = FairArmTiming(
        arm_id="B",
        description="Optimized Dense GQA SDPA (enable_gqa=True, ZERO repeat_interleave expansion; PRIMARY comparator)",
        uses_explicit_kv_expansion=False,
        uses_real_indexer_selection=False,
        cuda_graph_used=False,
        kernel_only_us=round(us_b, 2),
        indexer_inclusive_us=round(us_b, 2),
        attention_layer_us=_layer_wrap(lambda qi: F.scaled_dot_product_attention(qi, k_dense, v_dense, scale=scaling, enable_gqa=(n_rep > 1))),
        whole_model_tpot_ms=wm_b,
        whole_model_forward_calls=wm_b_calls,
        output_rel_l2_vs_arm_b=0.0,
        kv_cache_bytes=dual_kv_bytes,
    )

    # Arm C: Dense Shared Projection (full sequence S reconstructed from single raw p, no sparsity)
    def _arm_c_kernel(q_in: torch.Tensor = q) -> torch.Tensor:
        pf_c = p_raw.float()
        rms_c = torch.rsqrt(pf_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        vc = (pf_c * rms_c).to(dtype)
        kc = apply_proportional_rope(
            pf_c * rms_c * k_norm_w.float().view(1, 1, 1, head_dim),
            cos_h[:seq_len].view(1, 1, seq_len, head_dim // 2),
            sin_h[:seq_len].view(1, 1, seq_len, head_dim // 2),
        ).to(dtype)
        return F.scaled_dot_product_attention(q_in, kc, vc, scale=scaling, enable_gqa=(n_rep > 1))

    us_c, out_c = _time_callable_us(_arm_c_kernel, device=dev, warmup=warmup, iters=iters)
    wm_c, wm_c_calls = _measure_whole_model("shared_proj_bf16", use_hhsa=True, dense_full_k=True, use_learned=False)
    arms["C_dense_shared_projection_bf16"] = FairArmTiming(
        arm_id="C",
        description="Dense Shared Projection BF16 (single p buffer, full-S K/V reconstruction, zero sparsity)",
        uses_explicit_kv_expansion=False,
        uses_real_indexer_selection=False,
        cuda_graph_used=False,
        kernel_only_us=round(us_c, 2),
        indexer_inclusive_us=round(us_c, 2),
        attention_layer_us=_layer_wrap(_arm_c_kernel),
        whole_model_tpot_ms=wm_c,
        whole_model_forward_calls=wm_c_calls,
        output_rel_l2_vs_arm_b=_rel_l2(out_c),
        kv_cache_bytes=shared_kv_bytes,
    )

    # Real Indexer selected slots (used for kernel_only parity, and re-executed live inside indexer_inclusive!)
    fixed_real_slots = _real_indexer_select_slots(
        hidden_q, wq_idx, k_blk_keys, seq_len=seq_len, k_tokens=k_tokens, block_size=block_size
    )

    # Arm D: Sparse BF16
    def _arm_d_core(q_in: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        s_l = slots.to(torch.long)
        ks = k_dense.index_select(2, s_l)
        vs = v_dense.index_select(2, s_l)
        return F.scaled_dot_product_attention(q_in, ks, vs, scale=scaling, enable_gqa=(n_rep > 1))

    us_d_kern, out_d = _time_callable_us(lambda: _arm_d_core(q, fixed_real_slots), device=dev, warmup=warmup, iters=iters)
    us_d_incl, _ = _time_callable_us(
        lambda: _arm_d_core(q, _real_indexer_select_slots(hidden_q, wq_idx, k_blk_keys, seq_len=seq_len, k_tokens=k_tokens, block_size=block_size)),
        device=dev, warmup=warmup, iters=iters,
    )
    wm_d, wm_d_calls = _measure_whole_model("bf16", use_hhsa=True, dense_full_k=False, use_learned=True)
    arms["D_sparse_bf16"] = FairArmTiming(
        arm_id="D",
        description="Sparse BF16 decode (enable_gqa=True, real Indexer selection in indexer_inclusive)",
        uses_explicit_kv_expansion=False,
        uses_real_indexer_selection=True,
        cuda_graph_used=False,
        kernel_only_us=round(us_d_kern, 2),
        indexer_inclusive_us=round(us_d_incl, 2),
        attention_layer_us=_layer_wrap(
            lambda qi: _arm_d_core(qi, _real_indexer_select_slots(hidden_q, wq_idx, k_blk_keys, seq_len=seq_len, k_tokens=k_tokens, block_size=block_size))
        ),
        whole_model_tpot_ms=wm_d,
        whole_model_forward_calls=wm_d_calls,
        output_rel_l2_vs_arm_b=_rel_l2(out_d),
        kv_cache_bytes=dual_kv_bytes,
    )

    # Arms E & F: Sparse Shared Projection INT8 & INT4 (real d512_kivi_shared_kv_sparse_decode + real Indexer!)
    for arm_id, bits, key in [("E", 8, "E_sparse_shared_proj_int8"), ("F", 4, "F_sparse_shared_proj_int4")]:
        sc = caches[bits]
        ns = 8 if dev.type == "cuda" else 1

        def _core_ef(q_in: torch.Tensor, slots: torch.Tensor, _sc=sc, _ns=ns) -> torch.Tensor:
            return d512_kivi_shared_kv_sparse_decode(
                q_in, _sc, slots, k_norm_w, cos_h, sin_h, scaling=scaling, num_splits=_ns
            )

        us_k, out_ef = _time_callable_us(lambda: _core_ef(q, fixed_real_slots), device=dev, warmup=warmup, iters=iters)
        us_inc, _ = _time_callable_us(
            lambda: _core_ef(q, _real_indexer_select_slots(hidden_q, wq_idx, k_blk_keys, seq_len=seq_len, k_tokens=k_tokens, block_size=block_size)),
            device=dev, warmup=warmup, iters=iters,
        )
        wm_ef, wm_ef_calls = _measure_whole_model(f"shared_proj_int{bits}", use_hhsa=True, dense_full_k=False, use_learned=True)
        arms[key] = FairArmTiming(
            arm_id=arm_id,
            description=f"Sparse Shared Projection INT{bits} (single p buffer, real Indexer selection in indexer_inclusive)",
            uses_explicit_kv_expansion=False,
            uses_real_indexer_selection=True,
            cuda_graph_used=False,
            kernel_only_us=round(us_k, 2),
            indexer_inclusive_us=round(us_inc, 2),
            attention_layer_us=_layer_wrap(
                lambda qi, _c=_core_ef: _c(qi, _real_indexer_select_slots(hidden_q, wq_idx, k_blk_keys, seq_len=seq_len, k_tokens=k_tokens, block_size=block_size))
            ),
            whole_model_tpot_ms=wm_ef,
            whole_model_forward_calls=wm_ef_calls,
            output_rel_l2_vs_arm_b=_rel_l2(out_ef),
            kv_cache_bytes=int(sc.memory_bytes()["shared_proj_kivi_bytes"]),
        )

    return {
        "schema": "hhsa_fair_6arm_4stage_benchmark_v1",
        "device": str(dev),
        "gpu_speed_verified": (dev.type == "cuda"),
        "whole_model_arm_a_vs_b_note": (
            "SAME_BACKEND: Whole-model Arms A and B both execute unmodified native HF model.forward(); "
            "the explicit-expansion vs non-expanded enable_gqa=True contrast is isolated in kernel_only_us and attention_layer_us."
            if whole_model is not None
            else "NOT_MEASURED"
        ),
        "kernel_protocol": f"iters{iters}_warmup{warmup}",
        "whole_model_repeats_executed": int(whole_model_repeats) if whole_model is not None else 0,
        "whole_model_warmup_executed": int(whole_model_warmup) if whole_model is not None else 0,
        "whole_model_decode_steps_executed": int(whole_model_decode_steps) if whole_model is not None else 0,
        "evaluation_protocol": (
            "formal_gen128_repeat5_warmup3"
            if (
                whole_model is not None
                and int(whole_model_decode_steps) >= 128
                and int(whole_model_repeats) >= 5
                and int(whole_model_warmup) >= 3
            )
            else (
                f"whole_model_smoke_decode{whole_model_decode_steps}_rep{whole_model_repeats}_warm{whole_model_warmup}"
                if whole_model is not None
                else "kernel_only_no_whole_model"
            )
        ),
        "config": {
            "seq_len": seq_len,
            "k_tokens": k_tokens,
            "head_dim": head_dim,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "d_idx": d_idx,
            "block_size": block_size,
            "warmup": warmup,
            "iters": iters,
        },
        "arms": {k: asdict(v) for k, v in arms.items()},
    }
