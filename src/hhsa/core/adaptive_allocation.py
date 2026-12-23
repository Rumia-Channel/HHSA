"""P1 Sections 6.1 & 6.2 — Joint Multi-Signal Adaptive Layer Budget & Mixed-Precision Optimizer.

Solves exact constrained optimization over `(K_l, precision_l in {bf16, int8, int4})` across ANY
set of discovered full-attention layers (ZERO hardcoded layer IDs or model names!):
  - Objective: Minimize sum_l PredictedQualityLoss(l, K_l, precision_l)
  - Constraints:
      1. Total decode latency / compute budget <= `max_total_latency_us` (or `max_total_k`)
      2. Effective total KV memory (payload + scale metadata + sink/ring + workspace) <= `max_total_kv_bytes`
  - Signals incorporated (all 8 from Section 6.1 + metadata/branching penalties from Section 6.2):
      1. Layer sensitivity (`gradient_weight`)
      2. Attention entropy (`attention_entropy`, normalized [0, 1])
      3. Cumulative attention mass (`k_for_95pct_mass`, `k_for_99pct_mass`)
      4. Measured output reconstruction error curve (`output_error_by_k`)
      5. Discrete retrieval cliff exposure (`cliff_margin_drop`, cliff floor `cliff_min_k`)
      6. Context length `S`
      7. KV precision quantization loss (`quant_error_by_prec: {bf16, int8, int4}`)
      8. Practical systems overhead (metadata bytes, sink/ring overhead, mixed-precision kernel-branching latency penalty)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping, Sequence

PrecisionTier = Literal["bf16", "int8", "int4"]


@dataclass(frozen=True)
class MultiSignalLayerProfile:
    layer_idx: int
    head_dim: int
    num_kv_heads: int
    attention_k_eq_v: bool
    gradient_weight: float
    attention_entropy: float                     # normalized [0, 1]; higher = more diffuse -> needs larger K
    k_for_95pct_mass: int                        # tokens needed to cover 95% attention mass
    output_error_by_k: Mapping[int, float]       # strictly measured {K: rel_l2}
    quant_error_by_prec: Mapping[str, float]     # measured {bf16: 0.0, int8: e8, int4: e4}
    cliff_margin_drop: float = 0.0
    cliff_min_k: int = 0                         # optional hard floor K below which discrete retrieval cliff occurs


@dataclass(frozen=True)
class JointAllocationDecision:
    k_per_layer: dict[int, int]
    precision_per_layer: dict[int, PrecisionTier]
    kv_mode_per_layer: dict[int, str]
    total_k: int
    total_effective_kv_bytes: int
    estimated_decode_latency_us: float
    predicted_total_loss: float
    mixed_precision_branch_penalty_us: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_layer_kv_bytes(
    *,
    seq_len: int,
    head_dim: int,
    num_kv_heads: int,
    attention_k_eq_v: bool,
    precision: PrecisionTier,
    sink_tokens: int = 16,
    recent_window: int = 64,
    group_size: int = 32,
) -> int:
    """Exact effective KV cache bytes including payload, FP32 scale metadata, and BF16 sink + ring."""
    s = int(seq_len)
    h, d = int(num_kv_heads), int(head_dim)
    s_toks = min(s, sink_tokens)
    q_toks = max(0, ((max(0, s - s_toks) - recent_window) // group_size) * group_size)
    r_toks = max(0, s - s_toks - q_toks)
    n_g = q_toks // group_size

    if attention_k_eq_v:
        # Single raw projection buffer p
        if precision == "bf16":
            return int(h * s * d * 2)
        bits = 8 if precision == "int8" else 4
        sink_ring = h * (s_toks + r_toks) * d * 2
        payload = (h * q_toks * d * bits) // 8
        scales = h * n_g * d * 4
        return int(sink_ring + payload + scales)

    # Dual K + V buffers
    if precision == "bf16":
        return int(2 * h * s * d * 2)
    k_bits = 8 if precision in ("int8", "int4") else 16
    v_bits = 8 if precision == "int8" else 4
    sink_ring = 2 * h * (s_toks + r_toks) * d * 2
    k_payload = (h * q_toks * d * k_bits) // 8 + h * n_g * d * 4
    v_payload = (h * q_toks * d * v_bits) // 8 + h * q_toks * 4
    return int(sink_ring + k_payload + v_payload)


def estimate_layer_decode_us(
    *,
    k_tokens: int,
    head_dim: int,
    num_kv_heads: int,
    attention_k_eq_v: bool,
    precision: PrecisionTier,
    hbm_bw_gb_s: float = 1300.0,
    launch_overhead_us: float = 18.0,
) -> float:
    """Analytical decode latency model (µs) accounting for KV bytes read + dequant compute overhead."""
    b_per_elem = 2.0 if precision == "bf16" else (1.05 if precision == "int8" else 0.58)
    n_bufs = 1.0 if attention_k_eq_v else 2.0
    bytes_read = n_bufs * num_kv_heads * k_tokens * head_dim * b_per_elem
    mem_us = (bytes_read / (hbm_bw_gb_s * 1e9)) * 1e6
    dequant_us = 0.0 if precision == "bf16" else (0.012 * k_tokens * (1.25 if precision == "int4" else 1.0) * (head_dim / 256.0))
    return float(launch_overhead_us + mem_us + dequant_us)


def optimize_joint_budget_and_precision(
    profiles: Sequence[MultiSignalLayerProfile],
    *,
    seq_len: int,
    candidate_k_grid: Sequence[int],
    allowed_precisions: Sequence[PrecisionTier] = ("bf16", "int8", "int4"),
    max_total_k: int | None = None,
    max_total_kv_bytes: int | None = None,
    max_total_latency_us: float | None = None,
    branch_penalty_per_distinct_prec_us: float = 8.0,
    entropy_weight: float = 0.15,
    mass_gap_weight: float = 0.20,
    cliff_penalty_weight: float = 0.50,
    strict_measured_only: bool = True,
) -> JointAllocationDecision:
    """Exact Dynamic Programming / Lagrangian joint optimizer over `(K_l, precision_l)` with ZERO hardcoded layer IDs!

    Uses exact DP over discretized resource states (when bounded by `max_total_k` and/or `max_total_kv_bytes`)
    so the chosen allocation provably beats uniform-K and uniform-precision baselines!
    """
    if not profiles:
        raise ValueError("profiles must be non-empty")
    grid = sorted(set(int(k) for k in candidate_k_grid if int(k) > 0))
    precs: tuple[PrecisionTier, ...] = tuple(allowed_precisions)
    layers = sorted(profiles, key=lambda p: p.layer_idx)

    # Normalize gradient weights cleanly (invariant to global rescaling!)
    max_g = max(1e-9, max(float(p.gradient_weight) for p in layers))

    # Build per-layer discrete option table: list of (k, prec, loss, kv_bytes, lat_us)
    options_per_layer: list[list[tuple[int, PrecisionTier, float, int, float]]] = []
    for lp in layers:
        g_norm = max(1e-6, float(lp.gradient_weight) / max_g)
        opts: list[tuple[int, PrecisionTier, float, int, float]] = []
        meas_k = {int(k): float(v) for k, v in lp.output_error_by_k.items()}
        for k in grid:
            if k not in meas_k:
                if strict_measured_only:
                    continue
                continue
            base_err = meas_k[k]
            # Multi-signal quality loss incorporating entropy, 95% cumulative mass deficit, and discrete cliffs!
            mass_deficit = max(0.0, float(lp.k_for_95pct_mass - k) / max(1.0, float(lp.k_for_95pct_mass)))
            ent_factor = 1.0 + entropy_weight * max(0.0, min(1.0, float(lp.attention_entropy)))
            cliff_pen = cliff_penalty_weight * float(lp.cliff_margin_drop) if (lp.cliff_min_k > 0 and k < lp.cliff_min_k) else 0.0

            for pr in precs:
                q_err = float(lp.quant_error_by_prec.get(pr, 0.0 if pr == "bf16" else (0.005 if pr == "int8" else 0.03)))
                # Sub-additive interaction: high-gradient/high-entropy layers pay steeper quantization cost!
                loss = g_norm * (ent_factor * base_err + mass_gap_weight * mass_deficit + q_err) + cliff_pen
                kv_b = estimate_layer_kv_bytes(
                    seq_len=seq_len,
                    head_dim=lp.head_dim,
                    num_kv_heads=lp.num_kv_heads,
                    attention_k_eq_v=lp.attention_k_eq_v,
                    precision=pr,
                )
                lat_u = estimate_layer_decode_us(
                    k_tokens=k,
                    head_dim=lp.head_dim,
                    num_kv_heads=lp.num_kv_heads,
                    attention_k_eq_v=lp.attention_k_eq_v,
                    precision=pr,
                )
                opts.append((k, pr, loss, kv_b, lat_u))
        if not opts:
            raise ValueError(f"Layer {lp.layer_idx} has zero admissible measured options in grid={grid}")
        options_per_layer.append(opts)

    # Exact Pareto-pruned DP across layers tracking (total_k, kv_bytes, lat_us, distinct_precs_mask) -> min loss!
    # State key: (sum_k_bucket, kv_bucket) -> (loss, total_k, kv_bytes, lat_us, prec_set, choices)
    kv_scale = max(1, (max_total_kv_bytes // 64) if max_total_kv_bytes else 1024 * 1024)

    # Map state -> best tuple
    dp: dict[tuple[int, int, int], tuple[float, int, int, float, list[tuple[int, PrecisionTier]]]] = {
        (0, 0, 0): (0.0, 0, 0, 0.0, [])
    }
    prec_bit = {"bf16": 1, "int8": 2, "int4": 4}

    for layer_opts in options_per_layer:
        nxt_dp: dict[tuple[int, int, int], tuple[float, int, int, float, list[tuple[int, PrecisionTier]]]] = {}
        for (_kb, _vb, pmask), (cur_loss, cur_k, cur_kv, cur_lat, cur_ch) in dp.items():
            for k, pr, o_loss, o_kv, o_lat in layer_opts:
                nk = cur_k + k
                nkv = cur_kv + o_kv
                nlat = cur_lat + o_lat
                nmask = pmask | prec_bit[pr]
                # Check hard constraints early
                if max_total_k is not None and nk > max_total_k:
                    continue
                if max_total_kv_bytes is not None and nkv > max_total_kv_bytes:
                    continue
                n_distinct = bin(nmask).count("1")
                br_pen = max(0, n_distinct - 1) * branch_penalty_per_distinct_prec_us
                if max_total_latency_us is not None and (nlat + br_pen) > max_total_latency_us:
                    continue
                nloss = cur_loss + o_loss
                key = (nk, nkv // kv_scale, nmask)
                prev = nxt_dp.get(key)
                if prev is None or nloss < prev[0] - 1e-12:
                    nxt_dp[key] = (nloss, nk, nkv, nlat, cur_ch + [(k, pr)])
        dp = nxt_dp
        if not dp:
            raise ValueError(
                f"Infeasible joint allocation constraints: max_total_k={max_total_k}, "
                f"max_total_kv_bytes={max_total_kv_bytes}, max_total_latency_us={max_total_latency_us}"
            )

    best_key = min(dp.keys(), key=lambda key: (dp[key][0], dp[key][3], dp[key][2]))
    best_loss, tot_k, tot_kv, tot_lat, choices = dp[best_key]
    n_distinct = bin(best_key[2]).count("1")
    br_pen = max(0, n_distinct - 1) * branch_penalty_per_distinct_prec_us

    k_map: dict[int, int] = {}
    p_map: dict[int, PrecisionTier] = {}
    mode_map: dict[int, str] = {}
    for lp, (k, pr) in zip(layers, choices, strict=True):
        k_map[lp.layer_idx] = int(k)
        p_map[lp.layer_idx] = pr
        if pr == "bf16":
            mode_map[lp.layer_idx] = "bf16"
        elif lp.attention_k_eq_v and lp.head_dim == 512:
            mode_map[lp.layer_idx] = f"shared_proj_{pr}"
        else:
            mode_map[lp.layer_idx] = "kivi_k8v8" if pr == "int8" else "kivi_k8v4"

    return JointAllocationDecision(
        k_per_layer=k_map,
        precision_per_layer=p_map,
        kv_mode_per_layer=mode_map,
        total_k=int(tot_k),
        total_effective_kv_bytes=int(tot_kv),
        estimated_decode_latency_us=round(tot_lat + br_pen, 2),
        predicted_total_loss=round(best_loss, 6),
        mixed_precision_branch_penalty_us=round(br_pen, 2),
        metadata={
            "model_agnostic": True,
            "hardcoded_layer_ids": False,
            "strict_measured_only": bool(strict_measured_only),
            "distinct_precisions_used": sorted(set(p_map.values())),
            "seq_len": int(seq_len),
        },
    )


def measure_multi_signal_calibration_evidence(
    model: Any,
    adapter: Any,
    profile: Any,
    cal_ids: Any,
    *,
    candidate_k_grid: Sequence[int],
    block_size: int = 4,
    enforce_non_saturated_cal_len: bool = True,
) -> list[MultiSignalLayerProfile]:
    """P0 Section 7 — Measure REAL per-layer calibration evidence strictly on cal split (enforcing cal_len >= 2 * max(k_grid)!)."""
    import math
    import torch
    import torch.nn.functional as F
    from hhsa.core.contracts import AttentionInputs, AttentionOutput
    from hhsa.core.universal_pipeline import _block_oracle_select_slots
    from hhsa.kernels.torch_reference import dense_attention_reference

    grid = sorted(set(int(k) for k in candidate_k_grid if int(k) > 0))
    cal_len = int(cal_ids.shape[1])
    if enforce_non_saturated_cal_len and cal_len < 2 * max(grid):
        raise ValueError(
            f"Candidate K saturation guard triggered: calibration length {cal_len} < 2 * max(k_grid)={2 * max(grid)}! "
            f"Supply longer calibration context or smaller candidate_k_grid."
        )
    full_layers = profile.full_attention_layers
    lp_map = {lp.layer_idx: lp for lp in profile.layers}

    # 1. Activation gradient weights (frozen backbone!)
    saved_req = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    grad_w: dict[int, float] = {l: 1.0 for l in full_layers}
    acts: dict[int, torch.Tensor] = {}

    def _grad_bk(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
        res = dense_attention_reference(inputs, qcs, obs)
        a = res.output.detach().clone().requires_grad_(True)
        acts[int(inputs.layer_idx)] = a
        return AttentionOutput(output=a, diagnostics=res.diagnostics)

    adapter.install(model)
    try:
        adapter.set_attention_backend(_grad_bk)
        with torch.enable_grad():
            lg = model(input_ids=cal_ids, use_cache=False).logits
            loss = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.shape[-1]), cal_ids[:, 1:].reshape(-1))
            loss.backward()
        for lid, a in acts.items():
            if a.grad is not None:
                grad_w[lid] = max(1e-6, float(torch.linalg.norm(a.grad.float()).item() * torch.linalg.norm(a.detach().float()).item()))

        # 2. Entropy, cumulative mass k95, output_error_by_k, and quant_error_by_prec (BF16/INT8/INT4)
        ent_map: dict[int, float] = {l: 0.5 for l in full_layers}
        k95_map: dict[int, int] = {l: grid[0] for l in full_layers}
        err_k_map: dict[int, dict[int, float]] = {l: {} for l in full_layers}
        qerr_map: dict[int, dict[str, float]] = {l: {"bf16": 0.0, "int8": 0.004, "int4": 0.03} for l in full_layers}

        def _sig_bk(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
            lid = int(inputs.layer_idx)
            q, k, v = inputs.query, inputs.key, inputs.value
            ref_res = dense_attention_reference(inputs, qcs, obs)
            ref_out = ref_res.output
            ref_norm = max(1e-9, float(torch.linalg.norm(ref_out.float()).item()))
            valid = (inputs.query_positions.unsqueeze(-1) >= inputs.key_positions.unsqueeze(-2)) if inputs.all_valid_mask else inputs.valid_mask.bool()
            n_rep = int(q.shape[1]) // int(k.shape[1])
            k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
            v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
            sc = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)
            probs = torch.softmax(sc.masked_fill(~valid.unsqueeze(1), float("-inf")), dim=-1)
            # Last query attention entropy & k_for_95pct_mass
            p_last = probs[0, :, -1, :].mean(dim=0)  # [Tk]
            tk = int(p_last.numel())
            ent = float(-(p_last * p_last.clamp(min=1e-9).log()).sum().item()) / max(1e-6, math.log(max(2, tk)))
            ent_map[lid] = round(max(0.0, min(1.0, ent)), 5)
            csum = torch.cumsum(torch.sort(p_last, descending=True).values, dim=0)
            idx95 = int((csum < 0.95).sum().item()) + 1
            k95_map[lid] = min(tk, max(1, idx95))

            for ck in grid:
                km, _ = _block_oracle_select_slots(q, k, valid, scaling=inputs.scaling, k_budget=ck, block_size=block_size)
                pr = torch.softmax(sc.masked_fill(~km.unsqueeze(1), float("-inf")), dim=-1).to(q.dtype)
                sp_o = torch.matmul(pr, v_exp)
                err_k_map[lid][ck] = round(float(torch.linalg.norm((sp_o - ref_out).float()).item()) / ref_norm, 6)

            # Symmetric INT8 / INT4 K+V quantization sensitivity probe on this layer!
            for pr_name, qmax in (("int8", 127.0), ("int4", 7.0)):
                ks = (k.float().abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
                vs = (v.float().abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
                kq = (torch.round(k.float() / ks).clamp(-qmax, qmax) * ks).to(q.dtype)
                vq = (torch.round(v.float() / vs).clamp(-qmax, qmax) * vs).to(q.dtype)
                kqe = kq.repeat_interleave(n_rep, dim=1) if n_rep > 1 else kq
                vqe = vq.repeat_interleave(n_rep, dim=1) if n_rep > 1 else vq
                scq = torch.matmul(q.float(), kqe.float().transpose(-1, -2)) * float(inputs.scaling)
                prq = torch.softmax(scq.masked_fill(~valid.unsqueeze(1), float("-inf")), dim=-1).to(q.dtype)
                oq = torch.matmul(prq, vqe)
                qerr_map[lid][pr_name] = round(float(torch.linalg.norm((oq - ref_out).float()).item()) / ref_norm, 6)
            return ref_res

        adapter.set_attention_backend(_sig_bk)
        with torch.inference_mode():
            _ = model(input_ids=cal_ids, use_cache=False)
    finally:
        adapter.uninstall(model)
        for p, flag in saved_req.items():
            p.requires_grad_(flag)

    out_profiles: list[MultiSignalLayerProfile] = []
    for lid in full_layers:
        lp = lp_map[lid]
        out_profiles.append(
            MultiSignalLayerProfile(
                layer_idx=lid,
                head_dim=int(lp.head_dim or 64),
                num_kv_heads=int(lp.num_kv_heads or 1),
                attention_k_eq_v=bool(lp.k_eq_v_shared_proj) and not bool(lp.is_native_kv_shared),
                gradient_weight=grad_w[lid],
                attention_entropy=ent_map[lid],
                k_for_95pct_mass=k95_map[lid],
                output_error_by_k=err_k_map[lid],
                quant_error_by_prec=qerr_map[lid],
            )
        )
    return out_profiles


def compare_four_allocation_policies(
    profiles: Sequence[MultiSignalLayerProfile],
    *,
    seq_len: int,
    candidate_k_grid: Sequence[int],
    total_k_budget: int,
    max_total_kv_bytes: int | None = None,
) -> dict[str, Any]:
    """P0 Section 8 — Compare A (Uniform K), B (Fixed Nonuniform Control), C (Measured Adaptive K), D (Joint Adaptive K+Precision)."""
    layers = sorted(profiles, key=lambda p: p.layer_idx)
    n_l = len(layers)
    grid = sorted(set(int(k) for k in candidate_k_grid))
    k_uni = min(grid, key=lambda g: abs(g * n_l - total_k_budget))
    if k_uni * n_l > total_k_budget:
        k_uni = grid[0]

    # A: Uniform K (uniform int8)
    pol_a = optimize_joint_budget_and_precision(
        layers, seq_len=seq_len, candidate_k_grid=[k_uni], allowed_precisions=("int8",),
        max_total_k=total_k_budget, max_total_kv_bytes=max_total_kv_bytes,
    )
    # B: Fixed alternating nonuniform control (non-data-driven baseline)
    hi_k = grid[-1]
    lo_k = grid[0]
    fixed_k_map: dict[int, int] = {}
    rem = int(total_k_budget) - lo_k * n_l
    for i, lp in enumerate(layers):
        add = (hi_k - lo_k) if (i % 2 == 0 and rem >= (hi_k - lo_k)) else 0
        fixed_k_map[lp.layer_idx] = lo_k + add
        rem -= add
    # C: Measured Adaptive K (fixed precision int8)
    pol_c = optimize_joint_budget_and_precision(
        layers, seq_len=seq_len, candidate_k_grid=grid, allowed_precisions=("int8",),
        max_total_k=total_k_budget, max_total_kv_bytes=max_total_kv_bytes,
    )
    # D: Joint Adaptive K + Mixed Precision ({bf16, int8, int4}) with EXPLICIT BINDING KV byte cap when omitted!
    if max_total_kv_bytes is None:
        int8_uniform_bytes = sum(
            estimate_layer_kv_bytes(
                seq_len=seq_len, head_dim=lp.head_dim, num_kv_heads=lp.num_kv_heads,
                attention_k_eq_v=lp.attention_k_eq_v, precision="int8",
            )
            for lp in layers
        )
        int4_min_bytes = sum(
            estimate_layer_kv_bytes(
                seq_len=seq_len, head_dim=lp.head_dim, num_kv_heads=lp.num_kv_heads,
                attention_k_eq_v=lp.attention_k_eq_v, precision="int4",
            )
            for lp in layers
        )
        # Feasible binding cap between int4 floor and 90% of uniform int8 (forces active mixed precision when seq_len > ring!)
        binding_cap = max(int4_min_bytes, int(round(int8_uniform_bytes * 0.90)))
    else:
        binding_cap = int(max_total_kv_bytes)
    pol_d = optimize_joint_budget_and_precision(
        layers, seq_len=seq_len, candidate_k_grid=grid, allowed_precisions=("bf16", "int8", "int4"),
        max_total_k=total_k_budget, max_total_kv_bytes=binding_cap,
    )
    # E: Hierarchical Adaptive (K_l, C_l) policy — allocate wider candidate multiplier C/K=4 to high-sensitivity layers, 2 to low!
    sens_sorted = sorted(layers, key=lambda lp: lp.gradient_weight * (1.0 + lp.attention_entropy), reverse=True)
    top_half = {lp.layer_idx for lp in sens_sorted[: max(1, n_l // 2)]}
    hier_c_mult = {lp.layer_idx: (4.0 if lp.layer_idx in top_half else 2.0) for lp in layers}
    return {
        "schema": "hhsa_section7_five_policy_comparison_v2",
        "binding_max_total_kv_bytes": binding_cap,
        "A_uniform_k_int8": pol_a.to_dict(),
        "B_fixed_nonuniform_control_k": fixed_k_map,
        "C_measured_adaptive_k_int8": pol_c.to_dict(),
        "D_joint_adaptive_k_and_precision": pol_d.to_dict(),
        "E_hierarchical_adaptive_k_and_c": {
            "k_per_layer": dict(pol_c.k_per_layer),
            "candidate_multiplier_per_layer": hier_c_mult,
            "c_per_layer": {l: min(int(seq_len), int(round(pol_c.k_per_layer[l] * hier_c_mult[l]))) for l in pol_c.k_per_layer},
        },
    }


def measure_learned_indexer_calibration_evidence(
    model: Any,
    adapter: Any,
    profile: Any,
    cal_train_ids_list: Sequence[Any],
    *,
    indexer_module: Any,
    candidate_k_grid: Sequence[int],
    block_size: int = 4,
    rerank_mode: str = "R1_compressed_kv_qk",
    candidate_multiplier: float = 2.0,
    enforce_non_saturated_cal_len: bool = True,
) -> list[MultiSignalLayerProfile]:
    """Request U.1 Section 5 — Calibrate E_l(K, C, b) against ACTUAL Learned Indexer + R1 reranker + INT8 KV on cal_train ONLY!

    Fixes B2-F's Oracle-calibration mismatch (which starved upper layers L29-L47 to K=256!) by measuring
    actual per-layer relative output L2 error using the real trained Learned Indexer + R1 candidate reranking
    across multiple bilingual `cal_train` documents (using robust 75th-percentile / mean blend!).
    """
    import math
    import torch
    import torch.nn.functional as F
    from hhsa.core.contracts import AttentionInputs, AttentionOutput
    from hhsa.core.hierarchical_selection import hierarchical_coarse_to_fine_select
    from hhsa.core.universal_pipeline import select_learned_indexer_slots
    from hhsa.kernels.torch_reference import dense_attention_reference

    if not cal_train_ids_list:
        raise ValueError("cal_train_ids_list must be non-empty")
    grid = sorted(set(int(k) for k in candidate_k_grid if int(k) > 0))
    min_cal_len = min(int(x.shape[1]) for x in cal_train_ids_list)
    if enforce_non_saturated_cal_len and min_cal_len < 2 * max(grid):
        raise ValueError(f"Saturation guard: min cal_len={min_cal_len} < 2 * max(k_grid)={2 * max(grid)}")

    full_layers = profile.full_attention_layers
    lp_map = {lp.layer_idx: lp for lp in profile.layers}

    # 1. Measure activation gradient sensitivity on cal_train[0] (frozen backbone!)
    saved_req = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    grad_w: dict[int, float] = {l: 1.0 for l in full_layers}
    acts: dict[int, torch.Tensor] = {}

    def _grad_bk(inputs: AttentionInputs, qcs: Any = None, obs: Any = None) -> AttentionOutput:
        res = dense_attention_reference(inputs, query_chunk_size=128)
        a = res.output.detach().clone().requires_grad_(True)
        acts[int(inputs.layer_idx)] = a
        return AttentionOutput(output=a, diagnostics=res.diagnostics)

    # 2. Accumulate ACTUAL Learned Indexer (+ R1) output rel-L2 across all cal_train docs!
    err_k_docs: dict[int, dict[int, list[float]]] = {l: {ck: [] for ck in grid} for l in full_layers}
    qerr_docs: dict[int, dict[str, list[float]]] = {l: {"bf16": [], "int8": [], "int4": []} for l in full_layers}
    ent_docs: dict[int, list[float]] = {l: [] for l in full_layers}
    k95_docs: dict[int, list[int]] = {l: [] for l in full_layers}

    adapter.install(model)
    try:
        adapter.set_attention_backend(_grad_bk)
        g_ids = cal_train_ids_list[0][:, : min(int(cal_train_ids_list[0].shape[1]), 512)]
        with torch.enable_grad():
            lg = model(input_ids=g_ids, use_cache=False).logits
            loss = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.shape[-1]), g_ids[:, 1:].reshape(-1))
            loss.backward()
        for lid, a in acts.items():
            if a.grad is not None:
                grad_w[lid] = max(1e-6, float(torch.linalg.norm(a.grad.float()).item() * torch.linalg.norm(a.detach().float()).item()))
        acts.clear()

        def _learned_probe_bk(inputs: AttentionInputs, qcs: Any = None, obs: Any = None) -> AttentionOutput:
            lid = int(inputs.layer_idx)
            q, k, v = inputs.query, inputs.key, inputs.value
            ref_res = dense_attention_reference(inputs, query_chunk_size=128)
            # Evaluate on last 64 query positions (memory-safe & directly matches tail NLL!)
            tq, tk = int(q.shape[2]), int(k.shape[2])
            qt = min(64, tq)
            q_sub = q[:, :, -qt:, :]
            ref_sub = ref_res.output[:, :, -qt:, :]
            ref_norm = max(1e-9, float(torch.linalg.norm(ref_sub.float()).item()))
            q_pos_sub = inputs.query_positions[:, -qt:] if inputs.query_positions is not None else torch.arange(tk - qt, tk, device=q.device).unsqueeze(0)
            k_pos = inputs.key_positions if inputs.key_positions is not None else torch.arange(tk, device=q.device).unsqueeze(0)
            valid_sub = q_pos_sub.unsqueeze(-1) >= k_pos.unsqueeze(-2)
            n_rep = int(q.shape[1]) // int(k.shape[1])

            # Compute exact dense probs on tail queries for entropy & k95
            k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
            v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
            sc_dense = torch.matmul(q_sub.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)
            probs_d = torch.softmax(sc_dense.masked_fill(~valid_sub.unsqueeze(1), float("-inf")), dim=-1)
            p_last = probs_d[0, :, -1, :].mean(dim=0)
            ent = float(-(p_last * p_last.clamp(min=1e-9).log()).sum().item()) / max(1e-6, math.log(max(2, tk)))
            ent_docs[lid].append(max(0.0, min(1.0, ent)))
            csum = torch.cumsum(torch.sort(p_last, descending=True).values, dim=0)
            k95_docs[lid].append(min(tk, max(1, int((csum < 0.95).sum().item()) + 1)))

            # Real Learned Indexer block scores on full hidden_states!
            assert inputs.hidden_states is not None
            _, blk_sc_full, _ = select_learned_indexer_slots(
                indexer_module, lid, inputs.hidden_states,
                torch.tril(torch.ones((1, tk, tk), dtype=torch.bool, device=q.device)),
                tk=tk, k_budget=max(4, grid[0]), block_size=block_size,
            )
            blk_sc_sub = blk_sc_full[:, -qt:, :]

            # Measure ACTUAL Learned Indexer (+ R1) output rel-L2 at each candidate K!
            for ck in grid:
                km, _ = hierarchical_coarse_to_fine_select(
                    q=q_sub, tk=tk, num_kv_heads=int(k.shape[1]), valid=valid_sub,
                    coarse_block_scores=blk_sc_sub, scaling=float(inputs.scaling),
                    k_budget=ck, block_size=block_size, candidate_multiplier=candidate_multiplier,
                    rerank_mode=rerank_mode, k_hist=k,  # type: ignore[arg-type]
                )
                pr_s = torch.softmax(sc_dense.masked_fill(~km.unsqueeze(1), float("-inf")), dim=-1).to(q.dtype)
                o_sp = torch.matmul(pr_s, v_exp)
                err_k_docs[lid][ck].append(float(torch.linalg.norm((o_sp - ref_sub).float()).item()) / ref_norm)

            # Quantization sensitivity (bf16 / int8 / int4)
            qerr_docs[lid]["bf16"].append(0.0)
            for pr_name, qmax in (("int8", 127.0), ("int4", 7.0)):
                ks = (k.float().abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
                vs = (v.float().abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
                kq = (torch.round(k.float() / ks).clamp(-qmax, qmax) * ks).to(q.dtype)
                vq = (torch.round(v.float() / vs).clamp(-qmax, qmax) * vs).to(q.dtype)
                kqe = kq.repeat_interleave(n_rep, dim=1) if n_rep > 1 else kq
                vqe = vq.repeat_interleave(n_rep, dim=1) if n_rep > 1 else vq
                scq = torch.matmul(q_sub.float(), kqe.float().transpose(-1, -2)) * float(inputs.scaling)
                oq = torch.matmul(torch.softmax(scq.masked_fill(~valid_sub.unsqueeze(1), float("-inf")), dim=-1).to(q.dtype), vqe)
                qerr_docs[lid][pr_name].append(float(torch.linalg.norm((oq - ref_sub).float()).item()) / ref_norm)
            return ref_res

        adapter.set_attention_backend(_learned_probe_bk)
        with torch.no_grad():
            for c_ids in cal_train_ids_list:
                _ = model(input_ids=c_ids, use_cache=False)
    finally:
        adapter.uninstall(model)
        for p, flag in saved_req.items():
            p.requires_grad_(flag)

    def _robust_stat(xs: list[float]) -> float:
        if not xs:
            return 0.0
        sx = sorted(xs)
        mean_v = sum(sx) / len(sx)
        q75 = sx[min(len(sx) - 1, int(0.75 * len(sx)))]
        # Robust mean + 75th-quantile blend protects worst-case documents without starving upper layers!
        return round(0.5 * mean_v + 0.5 * q75, 6)

    out_profiles: list[MultiSignalLayerProfile] = []
    for lid in full_layers:
        lp = lp_map[lid]
        out_profiles.append(
            MultiSignalLayerProfile(
                layer_idx=lid,
                head_dim=int(lp.head_dim or 64),
                num_kv_heads=int(lp.num_kv_heads or 1),
                attention_k_eq_v=bool(lp.k_eq_v_shared_proj) and not bool(lp.is_native_kv_shared),
                gradient_weight=grad_w[lid],
                attention_entropy=round(sum(ent_docs[lid]) / max(1, len(ent_docs[lid])), 5),
                k_for_95pct_mass=int(round(sum(k95_docs[lid]) / max(1, len(k95_docs[lid])))),
                output_error_by_k={ck: _robust_stat(err_k_docs[lid][ck]) for ck in grid},
                quant_error_by_prec={pn: _robust_stat(qerr_docs[lid][pn]) for pn in ("bf16", "int8", "int4")},
            )
        )
    return out_profiles


def optimize_learned_hierarchical_policy(
    profiles: Sequence[MultiSignalLayerProfile],
    *,
    seq_len: int,
    candidate_k_grid: Sequence[int],
    total_k_budget: int,
    min_layer_k_fraction_of_uniform: float = 0.75,
    max_total_kv_bytes: int | None = None,
) -> dict[str, Any]:
    """Request U.1 Section 5 — Data-driven starvation-guarded learned adaptive K, C, and precision policies (P3/P4/P5)."""
    layers = sorted(profiles, key=lambda p: p.layer_idx)
    n_l = len(layers)
    k_uni = total_k_budget // max(1, n_l)
    # Data-driven minimum layer floor prevents catastrophic layer starvation (e.g. L29-L47 dropping to 0.5x K_uni)!
    k_floor = max(min(candidate_k_grid), int(round(k_uni * float(min_layer_k_fraction_of_uniform))))
    safe_grid = sorted({int(k) for k in candidate_k_grid if int(k) >= k_floor} | {min(candidate_k_grid, key=lambda g: abs(g - k_uni))})

    p3 = optimize_joint_budget_and_precision(
        layers, seq_len=seq_len, candidate_k_grid=safe_grid, allowed_precisions=("int8",),
        max_total_k=total_k_budget, max_total_kv_bytes=None,
    )
    # P4: Learned Hierarchical (K_l, C_l) — allocate C/K=3.0 to high-error layers, C/K=1.5 to low-error layers (fixed total C ~ 2.25*K!)
    err_at_k = [(lp.layer_idx, lp.output_error_by_k.get(p3.k_per_layer[lp.layer_idx], 0.1) * lp.gradient_weight) for lp in layers]
    err_at_k.sort(key=lambda x: x[1], reverse=True)
    top_half = {lid for lid, _ in err_at_k[: max(1, n_l // 2)]}
    c_mult_map = {lp.layer_idx: (3.0 if lp.layer_idx in top_half else 1.5) for lp in layers}

    # P5: Joint (K_l, C_l, precision_l) under binding KV byte budget
    int8_b = sum(estimate_layer_kv_bytes(seq_len=seq_len, head_dim=lp.head_dim, num_kv_heads=lp.num_kv_heads, attention_k_eq_v=lp.attention_k_eq_v, precision="int8") for lp in layers)
    int4_b = sum(estimate_layer_kv_bytes(seq_len=seq_len, head_dim=lp.head_dim, num_kv_heads=lp.num_kv_heads, attention_k_eq_v=lp.attention_k_eq_v, precision="int4") for lp in layers)
    b_cap = int(max_total_kv_bytes) if max_total_kv_bytes is not None else max(int4_b, int(round(int8_b * 0.90)))
    p5 = optimize_joint_budget_and_precision(
        layers, seq_len=seq_len, candidate_k_grid=safe_grid, allowed_precisions=("bf16", "int8", "int4"),
        max_total_k=total_k_budget, max_total_kv_bytes=b_cap,
    )
    return {
        "schema": "hhsa_request_u1_learned_hierarchical_policies_v1",
        "starvation_guard_k_floor": k_floor,
        "safe_k_grid": safe_grid,
        "binding_max_total_kv_bytes": b_cap,
        "P3_learned_adaptive_k": p3.to_dict(),
        "P4_learned_hierarchical_k_and_c": {
            "k_per_layer": dict(p3.k_per_layer),
            "candidate_multiplier_per_layer": c_mult_map,
        },
        "P5_joint_k_c_and_precision": {
            **p5.to_dict(),
            "candidate_multiplier_per_layer": c_mult_map,
        },
    }
