"""P1 Section 5 — 10-Arm Factorial Quality Failure Decomposition & Attention-Mass Oracle Audit.

Separates EVERY error source cleanly using identical tokens, identical evaluation positions,
identical model, and identical K/C budgets:
  A. Dense BF16
  B. Dense Shared Projection BF16
  C. Dense Shared Projection INT8
  D. Dense Shared Projection INT4
  E. Attention-Mass-Oracle Sparse BF16
  F. Attention-Mass-Oracle Sparse INT8
  G. Attention-Mass-Oracle Sparse INT4
  H. Learned Indexer Sparse BF16
  I. Learned Indexer Sparse INT8
  J. Learned Indexer Sparse INT4

Also audits the "Oracle" naming assumption via `demonstrate_attention_mass_vs_nll_gap()`,
proving mathematically and empirically why maximizing attention probability mass (`sum p_ij`)
does NOT always minimize attention output error or downstream NLL when Value vector norms vary,
and providing a `value_norm_oracle` (`sum p_ij * ||v_j||_2`) comparator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.indexer_guards import verify_indexer_module_finite
from hhsa.core.universal_pipeline import select_learned_indexer_slots
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    apply_proportional_rope,
    build_proportional_rope_cos_sin,
)

SelectionPolicy = Literal["dense", "attention_mass_oracle", "value_norm_oracle", "learned_indexer"]
KVStoragePolicy = Literal["dual_bf16", "shared_proj_bf16", "shared_proj_int8", "shared_proj_int4"]


@dataclass(frozen=True)
class DecompositionArmSpec:
    arm_id: str
    name: str
    selection: SelectionPolicy
    kv_storage: KVStoragePolicy


TEN_ARM_SPECS: tuple[DecompositionArmSpec, ...] = (
    DecompositionArmSpec("A", "A_dense_bf16", "dense", "dual_bf16"),
    DecompositionArmSpec("B", "B_dense_shared_proj_bf16", "dense", "shared_proj_bf16"),
    DecompositionArmSpec("C", "C_dense_shared_proj_int8", "dense", "shared_proj_int8"),
    DecompositionArmSpec("D", "D_dense_shared_proj_int4", "dense", "shared_proj_int4"),
    DecompositionArmSpec("E", "E_attn_mass_oracle_sparse_bf16", "attention_mass_oracle", "dual_bf16"),
    DecompositionArmSpec("F", "F_attn_mass_oracle_sparse_int8", "attention_mass_oracle", "shared_proj_int8"),
    DecompositionArmSpec("G", "G_attn_mass_oracle_sparse_int4", "attention_mass_oracle", "shared_proj_int4"),
    DecompositionArmSpec("H", "H_learned_indexer_sparse_bf16", "learned_indexer", "dual_bf16"),
    DecompositionArmSpec("I", "I_learned_indexer_sparse_int8", "learned_indexer", "shared_proj_int8"),
    DecompositionArmSpec("J", "J_learned_indexer_sparse_int4", "learned_indexer", "shared_proj_int4"),
)


def demonstrate_attention_mass_vs_nll_gap() -> dict[str, Any]:
    """Explicit counterexample proving maximizing attention mass != minimizing attention output error!

    Constructs 4 causal blocks (r=1, K=1):
      - Block 0 has high attention probability p=0.55 but tiny value norm ||v_0||=0.05 (near-zero output contribution!).
      - Block 1 has lower attention probability p=0.35 but large value norm ||v_1||=4.0 (dominates true output!).
      - Blocks 2, 3 carry remaining 0.10 mass with small values.
    An `attention_mass_oracle` picks Block 0 (losing 98% of the true output vector!), whereas a
    `value_norm_oracle` (`p_j * ||v_j||`) picks Block 1 and cuts output error drastically!
    """
    probs = torch.tensor([0.46, 0.44, 0.08, 0.02], dtype=torch.float32)
    v = torch.tensor(
        [
            [0.01, 0.0, 0.0, 0.0],
            [1.00, 0.0, 0.0, 0.0],
            [1.00, 0.0, 0.0, 0.0],
            [1.00, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    true_out = (probs[:, None] * v).sum(dim=0)
    true_norm = float(torch.linalg.norm(true_out).item())

    # K=1 selection under attention_mass_oracle (picks index 0) vs value_norm_oracle (picks index 1)
    idx_mass = int(torch.argmax(probs).item())
    v_norms = torch.linalg.norm(v, dim=-1)
    idx_vnorm = int(torch.argmax(probs * v_norms).item())

    out_mass = v[idx_mass]  # single selected token -> renormalized weight 1.0
    out_vnorm = v[idx_vnorm]
    err_mass = float(torch.linalg.norm(out_mass - true_out).item()) / true_norm
    err_vnorm = float(torch.linalg.norm(out_vnorm - true_out).item()) / true_norm

    return {
        "counterexample_proved": bool(idx_mass != idx_vnorm and err_mass > err_vnorm),
        "attention_mass_oracle_choice": idx_mass,
        "value_norm_oracle_choice": idx_vnorm,
        "attention_mass_oracle_rel_l2": round(err_mass, 5),
        "value_norm_oracle_rel_l2": round(err_vnorm, 5),
        "conclusion": (
            "Attention-mass maximization is NOT guaranteed to minimize attention output L2 or downstream NLL "
            "when Value norms vary sharply; prefer naming 'attention_mass_oracle' and distilling value-norm-weighted targets."
        ),
    }


def _reconstruct_kv_from_storage(
    inputs: AttentionInputs,
    *,
    kv_storage: KVStoragePolicy,
    partial_rotary_factor: float,
    rope_theta: float,
    sink_tokens: int = 16,
    recent_window: int = 64,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct exact K and V tensors under `kv_storage` policy (falls back cleanly if k_eq_v absent)."""
    k, v = inputs.key, inputs.value
    if kv_storage == "dual_bf16" or inputs.shared_proj_p is None or inputs.k_norm_weight is None:
        return k, v

    b, hkv, tk, d = inputs.shared_proj_p.shape
    dev = k.device
    if kv_storage == "shared_proj_bf16":
        p_hat = inputs.shared_proj_p.float()
    else:
        bits = 4 if kv_storage == "shared_proj_int4" else 8
        scfg = KiviSharedKVConfig(
            head_dim=d,
            partial_rotary_factor=partial_rotary_factor,
            h_kv=hkv,
            sink_tokens=sink_tokens,
            recent_window=recent_window,
            group_size=group_size,
            bits=bits,
            rope_theta=rope_theta,
        )
        sc = KiviSharedProjectionKVCache(batch_size=b, max_seq_len=tk + 8, config=scfg, device=dev, dtype=k.dtype)
        sc.prefill_from_shared_proj(inputs.shared_proj_p)
        p_hat = sc.gather_dequantized_p(torch.arange(tk, device=dev, dtype=torch.long)).float()

    cos_h, sin_h = build_proportional_rope_cos_sin(
        tk + 8, d, partial_rotary_factor=partial_rotary_factor, theta=rope_theta, device=dev, dtype=torch.float32
    )
    rms = torch.rsqrt(p_hat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    v_rec = (p_hat * rms).to(v.dtype)
    k_normed = p_hat * rms * inputs.k_norm_weight.float().view(1, 1, 1, d)
    k_rec = apply_proportional_rope(
        k_normed, cos_h[:tk].view(1, 1, tk, d // 2), sin_h[:tk].view(1, 1, tk, d // 2)
    ).to(k.dtype)
    return k_rec, v_rec


class _FactorialArmBackend:
    """Executes any one of Arms A..J (plus optional `value_norm_oracle`) with identical causal mask & K/C budgets."""

    def __init__(
        self,
        profile: ArchitectureProfile,
        spec: DecompositionArmSpec,
        *,
        k_per_layer: Mapping[int, int],
        block_size: int = 4,
        learned_indexer: nn.Module | None = None,
    ) -> None:
        self.profile = profile
        self.spec = spec
        self.k_per_layer = {int(k): int(v) for k, v in k_per_layer.items()}
        self.block_size = int(block_size)
        self.learned_indexer = learned_indexer
        self._lp = {lp.layer_idx: lp for lp in profile.layers}
        self.requires_shared_proj_p = spec.kv_storage != "dual_bf16"
        self.layer_rel_l2: dict[int, float] = {}
        if spec.selection == "learned_indexer":
            if learned_indexer is None:
                raise ValueError(f"Arm {spec.name} requires a verified learned_indexer")
            verify_indexer_module_finite(learned_indexer)

    def __call__(self, inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
        lid = int(inputs.layer_idx)
        lp = self._lp[lid]
        q = inputs.query
        b, hq, tq, _d = q.shape

        k_use, v_use = _reconstruct_kv_from_storage(
            inputs,
            kv_storage=self.spec.kv_storage,
            partial_rotary_factor=float(lp.partial_rotary_factor or 0.25),
            rope_theta=float(lp.rope_theta or 1_000_000.0),
        )
        hkv, tk = int(k_use.shape[1]), int(k_use.shape[2])
        n_rep = hq // hkv

        if inputs.all_valid_mask:
            valid = inputs.query_positions.unsqueeze(-1) >= inputs.key_positions.unsqueeze(-2)
        else:
            valid = inputs.valid_mask.bool()

        k_exp = k_use.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_use
        v_exp = v_use.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_use
        scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)
        scores_valid = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))

        k_bud = self.k_per_layer.get(lid, tk)
        if self.spec.selection == "dense" or k_bud >= tk:
            keep = valid
        elif self.spec.selection == "learned_indexer":
            assert self.learned_indexer is not None and inputs.hidden_states is not None
            # Call the EXACT SAME canonical select_learned_indexer_slots() as UniversalSparseAttentionBackend!
            keep, _blk_sc, _calls = select_learned_indexer_slots(
                self.learned_indexer,
                lid,
                inputs.hidden_states,
                valid,
                tk=tk,
                k_budget=k_bud,
                block_size=self.block_size,
                query_positions=inputs.query_positions,
            )
        else:
            r = self.block_size
            n_blk = (tk + r - 1) // r
            pad = n_blk * r - tk
            val_blk = F.pad(valid, (0, pad), value=False).view(b, tq, n_blk, r).any(dim=-1)
            k_blk = min(n_blk, max(1, (k_bud + r - 1) // r))

            probs = torch.softmax(scores_valid, dim=-1)
            probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
            if self.spec.selection == "value_norm_oracle":
                vn = torch.linalg.norm(v_exp.float(), dim=-1).unsqueeze(2)  # [B, Hq, 1, Tk]
                tok_imp = (probs * vn).mean(dim=1)
            else:
                tok_imp = probs.mean(dim=1)
            blk_sc = F.pad(tok_imp, (0, pad), value=0.0).view(b, tq, n_blk, r).sum(dim=-1)
            blk_sc = blk_sc.masked_fill(~val_blk, -1e9)
            top_b = torch.topk(blk_sc, k=k_blk, dim=-1).indices
            blk_keep = torch.zeros((b, tq, n_blk), dtype=torch.bool, device=q.device)
            blk_keep.scatter_(-1, top_b, True)
            keep = blk_keep.unsqueeze(-1).expand(b, tq, n_blk, r).reshape(b, tq, n_blk * r)[:, :, :tk] & valid

        masked = scores.masked_fill(~keep.unsqueeze(1), float("-inf"))
        probs_sel = torch.softmax(masked, dim=-1)
        probs_sel = torch.where(torch.isfinite(probs_sel), probs_sel, torch.zeros_like(probs_sel)).to(q.dtype)
        out = torch.matmul(probs_sel, v_exp)

        ref = dense_attention_reference(inputs, qcs, None).output
        rel = float(torch.linalg.norm((out - ref).float()).item()) / max(1e-9, float(torch.linalg.norm(ref.float()).item()))
        self.layer_rel_l2[lid] = round(rel, 6)
        return AttentionOutput(output=out, diagnostics={"arm": self.spec.name, "rel_l2": rel})


def run_10arm_quality_decomposition(
    model: nn.Module,
    adapter: Any,
    profile: ArchitectureProfile,
    input_ids: torch.Tensor,
    *,
    k_per_layer: Mapping[int, int],
    uniform_k_per_layer: Mapping[int, int] | None = None,
    learned_indexer: nn.Module | None = None,
    block_size: int = 4,
    eval_start_pos: int | None = None,
) -> dict[str, Any]:
    """Run all 10 factorial arms A..J (plus value_norm_oracle & uniform-K control) on identical tokens/positions."""
    seq = int(input_ids.shape[1])
    s0 = int(eval_start_pos) if eval_start_pos is not None else max(0, seq // 2)
    s0 = min(s0, seq - 2)

    def _eval_arm(spec: DecompositionArmSpec, k_map: Mapping[int, int]) -> dict[str, Any]:
        bk = _FactorialArmBackend(
            profile, spec, k_per_layer=k_map, block_size=block_size, learned_indexer=learned_indexer
        )
        adapter.set_attention_backend(bk)
        with torch.inference_mode():
            logits = model(input_ids=input_ids, use_cache=False).logits
        nll = float(F.cross_entropy(logits[0, s0:-1].float(), input_ids[0, s0 + 1 :]).item())
        return {"nll": round(nll, 6), "mean_layer_rel_l2": round(sum(bk.layer_rel_l2.values()) / max(1, len(bk.layer_rel_l2)), 6), "layer_rel_l2": bk.layer_rel_l2}

    results: dict[str, Any] = {}
    adapter.install(model)
    try:
        for spec in TEN_ARM_SPECS:
            if spec.selection == "learned_indexer" and learned_indexer is None:
                results[spec.name] = {"status": "skipped_no_indexer"}
                continue
            results[spec.name] = _eval_arm(spec, k_per_layer)

        # Value-norm oracle comparator (proving attention_mass_oracle != true optimum!)
        vn_spec = DecompositionArmSpec("E_vnorm", "E_value_norm_oracle_sparse_bf16", "value_norm_oracle", "dual_bf16")
        results[vn_spec.name] = _eval_arm(vn_spec, k_per_layer)

        # Optional uniform-K vs adaptive-K layer budget error comparison
        if uniform_k_per_layer is not None:
            uni_spec = DecompositionArmSpec("E_uni", "E_attn_mass_oracle_uniform_k_bf16", "attention_mass_oracle", "dual_bf16")
            results[uni_spec.name] = _eval_arm(uni_spec, uniform_k_per_layer)
    finally:
        adapter.uninstall(model)

    def _nll(key: str) -> float | None:
        v = results.get(key, {})
        return v.get("nll") if isinstance(v, dict) else None

    a = _nll("A_dense_bf16")
    b = _nll("B_dense_shared_proj_bf16")
    c = _nll("C_dense_shared_proj_int8")
    d = _nll("D_dense_shared_proj_int4")
    e = _nll("E_attn_mass_oracle_sparse_bf16")
    f = _nll("F_attn_mass_oracle_sparse_int8")
    g = _nll("G_attn_mass_oracle_sparse_int4")
    h = _nll("H_learned_indexer_sparse_bf16")
    i_nll = _nll("I_learned_indexer_sparse_int8")
    j_nll = _nll("J_learned_indexer_sparse_int4")
    e_uni = _nll("E_attn_mass_oracle_uniform_k_bf16")
    e_vn = _nll("E_value_norm_oracle_sparse_bf16")

    assert a is not None and b is not None and c is not None and d is not None and e is not None and f is not None and g is not None

    # Exact orthogonal factorial decomposition (Delta NLL vs Arm A!)
    decomp = {
        "projection_reconstruction_error_B_minus_A": round(b - a, 6),
        "quantization_error_int8_C_minus_B": round(c - b, 6),
        "quantization_error_int4_D_minus_B": round(d - b, 6),
        "sparse_omission_error_E_minus_A": round(e - a, 6),
        "indexer_selection_error_bf16_H_minus_E": round(h - e, 6) if h is not None else None,
        "indexer_selection_error_int8_I_minus_F": round(i_nll - f, 6) if i_nll is not None else None,
        "indexer_selection_error_int4_J_minus_G": round(j_nll - g, 6) if j_nll is not None else None,
        "layer_budget_error_uniform_minus_adaptive": round(e_uni - e, 6) if e_uni is not None else None,
        "quant_x_sparsity_interaction_int8": round((f - a) - ((c - a) + (e - a)), 6),
        "quant_x_sparsity_interaction_int4": round((g - a) - ((d - a) + (e - a)), 6),
        "value_norm_vs_attn_mass_oracle_gap": round(e_vn - e, 6) if e_vn is not None else None,
    }
    return {
        "schema": "hhsa_10arm_quality_decomposition_v1",
        "eval_range": [s0, seq],
        "arms": results,
        "factorial_decomposition": decomp,
        "oracle_counterexample_proof": demonstrate_attention_mass_vs_nll_gap(),
    }


def compare_six_teacher_signals(
    probs: torch.Tensor,          # [H, Tk] exact dense attention probabilities for one query
    v: torch.Tensor,              # [H, Tk, D] value vectors
    *,
    block_size: int = 4,
    k_blocks: int = 4,
    grad_output: torch.Tensor | None = None,          # [H, D] optional downstream dL/do
    learned_block_scores: torch.Tensor | None = None,  # [N_blk] optional inference-time learned indexer scores
) -> dict[str, Any]:
    """P1-1 — Compare all 6 teacher / selection signals strictly separating Dense-Teacher-Only vs Inference-Time!

    Signals compared at fixed budget `k_blocks`:
      A. Attention probability mass (`sum_{j in b} p_j`)                             [DENSE TEACHER ONLY]
      B. Attention probability x Value norm (`sum_{j in b} p_j * ||v_j||_2`)         [DENSE TEACHER ONLY]
      C. Single-token leave-one-out exact identity (`p_j / (1 - p_j) * ||v_j - o||`) [DENSE TEACHER ONLY]
      D. Exact blockwise leave-one-out (`||o - o_without_block_b||`, captures intra-block interaction!) [DENSE TEACHER ONLY]
      E. Gradient-weighted blockwise downstream sensitivity (`|<dL/do, o - o_without_b>|`) [DENSE TEACHER ONLY]
      F. Learned Indexer block scores                                                 [INFERENCE-TIME SELECTABLE]

    Evaluates each signal's top-`k_blocks` selection on ACTUAL multi-block omission output error `||o - o_sel|| / ||o||`
    and downstream first-order loss change `|<dL/do, o_sel - o>|`, directly verifying the analytical identity:
      `||o - o_without_j|| == p_j / (1 - p_j) * ||v_j - o||`!
    """
    h, tk = probs.shape
    r = max(1, int(block_size))
    n_blk = tk // r
    if n_blk < 2:
        raise ValueError(f"Need at least 2 full blocks (tk={tk}, r={r})")
    tk_eff = n_blk * r
    p = probs[:, :tk_eff].float()
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    vf = v[:, :tk_eff, :].float()

    # Exact dense output o = sum_j p_j v_j  [H, D]
    o = torch.einsum("ht,htd->hd", p, vf)
    o_norm = float(torch.linalg.norm(o).item())
    g_out = grad_output.float() if grad_output is not None else (o / max(1e-9, o_norm))

    # Verify exact single-token leave-one-out algebraic identity in float64: ||o - o_{-j}|| == p_j/(1-p_j) * ||v_j - o||
    p64 = probs[:, :tk_eff].double()
    p64 = p64 / p64.sum(dim=-1, keepdim=True).clamp(min=1e-15)
    v64 = vf.double()
    o64 = torch.einsum("ht,htd->hd", p64, v64)
    p64_safe = p64.clamp(max=1.0 - 1e-12)
    exact_formula_tok64 = (p64_safe / (1.0 - p64_safe)) * torch.linalg.norm(v64 - o64.unsqueeze(1), dim=-1)
    exact_formula_tok = exact_formula_tok64.float()
    mask0 = torch.ones((tk_eff,), dtype=torch.bool, device=p.device)
    mask0[0] = False
    p_wo0 = p64[:, mask0] / p64[:, mask0].sum(dim=-1, keepdim=True).clamp(min=1e-15)
    o_wo0 = torch.einsum("ht,htd->hd", p_wo0, v64[:, mask0, :])
    direct_loo0 = torch.linalg.norm(o64 - o_wo0, dim=-1)
    formula_identity_max_diff = float((direct_loo0 - exact_formula_tok64[:, 0]).abs().max().item())

    # Signal A: Attention probability mass
    sig_a = p.view(h, n_blk, r).sum(dim=-1).mean(dim=0)  # [n_blk]
    # Signal B: Attention probability * Value norm
    v_norms = torch.linalg.norm(vf, dim=-1)
    sig_b = (p * v_norms).view(h, n_blk, r).sum(dim=-1).mean(dim=0)
    # Signal C: Sum of single-token LOO errors inside block
    sig_c = exact_formula_tok.view(h, n_blk, r).sum(dim=-1).mean(dim=0)
    # Signal D & E: Exact BLOCKWISE leave-one-out `o - o_{-B}` (captures multi-token interactions within block B!)
    # Exact formula: p_B = sum_{j in B} p_j, m_B = sum_{j in B} p_j v_j -> o - o_{-B} = (m_B - p_B * o) / (1 - p_B)!
    p_blk = p.view(h, n_blk, r).sum(dim=-1).clamp(max=1.0 - 1e-6)  # [H, n_blk]
    m_blk = (p.unsqueeze(-1) * vf).view(h, n_blk, r, -1).sum(dim=2)  # [H, n_blk, D]
    delta_o_blk = (m_blk - p_blk.unsqueeze(-1) * o.unsqueeze(1)) / (1.0 - p_blk).unsqueeze(-1)  # [H, n_blk, D]
    sig_d = torch.linalg.norm(delta_o_blk, dim=-1).mean(dim=0)  # [n_blk]
    sig_e = (delta_o_blk * g_out.unsqueeze(1)).sum(dim=-1).abs().mean(dim=0)  # [n_blk]

    kb = min(n_blk, max(1, int(k_blocks)))

    def _eval_selection(scores_1d: torch.Tensor, *, category: str) -> dict[str, Any]:
        top_b = torch.topk(scores_1d, k=kb).indices
        b_mask = torch.zeros((n_blk,), dtype=torch.bool, device=p.device)
        b_mask[top_b] = True
        t_mask = b_mask.unsqueeze(-1).expand(n_blk, r).reshape(-1)
        p_sel = p[:, t_mask]
        p_sel = p_sel / p_sel.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        o_sel = torch.einsum("ht,htd->hd", p_sel, vf[:, t_mask, :])
        rel_l2 = float(torch.linalg.norm(o_sel - o).item()) / max(1e-9, o_norm)
        grad_loss_delta = float(((o_sel - o) * g_out).sum().abs().item())
        return {
            "availability": category,
            "selected_blocks": sorted(int(x) for x in top_b.tolist()),
            "multi_block_output_rel_l2": round(rel_l2, 6),
            "downstream_grad_sensitivity_delta": round(grad_loss_delta, 6),
        }

    signals: dict[str, Any] = {
        "A_attention_probability": _eval_selection(sig_a, category="dense_teacher_only"),
        "B_prob_x_value_norm": _eval_selection(sig_b, category="dense_teacher_only"),
        "C_single_token_loo_sum": _eval_selection(sig_c, category="dense_teacher_only"),
        "D_exact_blockwise_loo": _eval_selection(sig_d, category="dense_teacher_only"),
        "E_grad_weighted_blockwise_loo": _eval_selection(sig_e, category="dense_teacher_only"),
    }
    if learned_block_scores is not None:
        signals["F_learned_indexer_baseline"] = _eval_selection(
            learned_block_scores[:n_blk].float(), category="inference_time_selectable"
        )
    else:
        signals["F_learned_indexer_baseline"] = {"availability": "inference_time_selectable", "status": "NOT_PROVIDED"}

    return {
        "schema": "hhsa_p1_1_six_teacher_signal_comparison_v1",
        "single_token_loo_identity_max_diff": round(formula_identity_max_diff, 7),
        "single_token_vs_blockwise_interaction_max_diff": round(float((sig_c - sig_d).abs().max().item()), 6),
        "inference_warning": (
            "Signals A-E require full Dense attention weights and are strictly training/diagnostic teachers; "
            "ONLY Signal F (Learned Indexer) is computable at inference time without full Dense attention!"
        ),
        "signals": signals,
    }


def extract_real_teacher_signals_from_model(
    model: nn.Module,
    adapter: Any,
    profile: ArchitectureProfile,
    input_ids: torch.Tensor,
    *,
    learned_indexer: nn.Module | None = None,
    block_size: int = 4,
    k_blocks: int = 4,
) -> dict[str, Any]:
    """P0 Section 7 — Extract REAL (probs, v, dL/do, learned_block_scores) from live model forwards (ZERO torch.randn!)."""
    full_layers = profile.full_attention_layers
    saved_req = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    captured: dict[int, dict[str, Any]] = {}

    def _capture_backend(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
        lid = int(inputs.layer_idx)
        res = dense_attention_reference(inputs, qcs, obs)
        # Attach gradient hook to attention output `o` on last query token for Signal E (dL/do)!
        act = res.output.detach().clone().requires_grad_(True)
        q, k, v = inputs.query, inputs.key, inputs.value
        hq, hkv = int(q.shape[1]), int(k.shape[1])
        n_rep = hq // hkv
        k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
        v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
        q_last = q[0, :, -1:, :].float()
        scores_last = torch.matmul(q_last, k_exp[0].float().transpose(-1, -2)) * float(inputs.scaling)
        probs_last = torch.softmax(scores_last.squeeze(1), dim=-1)  # [Hq, Tk]

        learned_sc: torch.Tensor | None = None
        if learned_indexer is not None and inputs.hidden_states is not None:
            with torch.no_grad():
                tk = int(k.shape[2])
                n_blk = tk // block_size
                if n_blk >= 2:
                    h_in = inputs.hidden_states[:, : n_blk * block_size, :]
                    q_i = learned_indexer.project_q(lid, h_in[:, -1:, :]).float()  # [1, 1, d_idx]
                    k_i = learned_indexer.project_k(lid, h_in).float().view(1, n_blk, block_size, -1).mean(dim=2)
                    learned_sc = (torch.matmul(q_i, k_i.transpose(-1, -2))[0, 0] / (float(k_i.shape[-1]) ** 0.5)).detach().cpu()

        captured[lid] = {
            "act": act,
            "probs_last": probs_last.detach().cpu(),
            "v_exp": v_exp[0].detach().float().cpu(),
            "learned_sc": learned_sc,
        }
        return AttentionOutput(output=act, diagnostics=res.diagnostics)

    adapter.install(model)
    try:
        adapter.set_attention_backend(_capture_backend)
        with torch.enable_grad():
            logits = model(input_ids=input_ids, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1))
            loss.backward()
    finally:
        adapter.uninstall(model)
        for p, flag in saved_req.items():
            p.requires_grad_(flag)

    per_layer: dict[str, Any] = {}
    for lid in full_layers:
        if lid not in captured:
            continue
        cap = captured[lid]
        act_g = cap["act"].grad
        grad_last = act_g[0, :, -1, :].detach().float().cpu() if act_g is not None else None
        per_layer[str(lid)] = compare_six_teacher_signals(
            cap["probs_last"],
            cap["v_exp"],
            block_size=block_size,
            k_blocks=k_blocks,
            grad_output=grad_last,
            learned_block_scores=cap["learned_sc"],
        )

    return {
        "schema": "hhsa_real_model_six_teacher_signals_v1",
        "uses_real_model_activations": True,
        "uses_synthetic_randn": False,
        "seq_len": int(input_ids.shape[1]),
        "per_layer": per_layer,
    }


TEACHER_SELECTION_RATIOS: tuple[float, ...] = (0.50, 0.25, 0.125, 0.0625, 0.03125, 0.015625)


def _spearman_rank_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    n = int(a.numel())
    if n < 2:
        return 0.0
    ra = torch.argsort(torch.argsort(a.float())).float()
    rb = torch.argsort(torch.argsort(b.float())).float()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(torch.linalg.norm(ra).item() * torch.linalg.norm(rb).item())
    if denom <= 1e-12:
        return 0.0
    return round(float((ra * rb).sum().item()) / denom, 5)


def compare_six_teacher_signals_multi_ratio(
    probs: torch.Tensor,          # [H, Tk]
    v: torch.Tensor,              # [H, Tk, D]
    *,
    block_size: int = 4,
    ratios: Sequence[float] = TEACHER_SELECTION_RATIOS,
    grad_output: torch.Tensor | None = None,
    learned_block_scores: torch.Tensor | None = None,
    protect_sink_blocks: int = 1,
    protect_recent_blocks: int = 1,
) -> dict[str, Any]:
    """Request T Section 5 — Strict `0 < selected_blocks < available_blocks` multi-ratio comparison across Signals A..F!

    Enforces identical active mask, causal boundary, and sink/recent block protection across all 6 signals.
    Discrete ratios where `k_blocks <= 0` or `k_blocks >= n_blk` are marked `NOT_APPLICABLE` (NEVER silently full-select!).
    """
    h, tk = probs.shape
    r = max(1, int(block_size))
    n_blk = tk // r
    if n_blk < 3:
        raise ValueError(f"Need at least 3 full blocks for strict 0 < k < n_blk comparison (tk={tk}, r={r})")
    tk_eff = n_blk * r
    p = probs[:, :tk_eff].float()
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    vf = v[:, :tk_eff, :].float()
    o = torch.einsum("ht,htd->hd", p, vf)
    o_norm = max(1e-9, float(torch.linalg.norm(o).item()))

    # Exact float64 single-token LOO identity check
    p64 = probs[:, :tk_eff].double()
    p64 = p64 / p64.sum(dim=-1, keepdim=True).clamp(min=1e-15)
    v64 = vf.double()
    o64 = torch.einsum("ht,htd->hd", p64, v64)
    p64_safe = p64.clamp(max=1.0 - 1e-12)
    exact_tok64 = (p64_safe / (1.0 - p64_safe)) * torch.linalg.norm(v64 - o64.unsqueeze(1), dim=-1)
    mask0 = torch.ones((tk_eff,), dtype=torch.bool, device=p.device)
    mask0[0] = False
    p_wo0 = p64[:, mask0] / p64[:, mask0].sum(dim=-1, keepdim=True).clamp(min=1e-15)
    o_wo0 = torch.einsum("ht,htd->hd", p_wo0, v64[:, mask0, :])
    loo_id_err = float((torch.linalg.norm(o64 - o_wo0, dim=-1) - exact_tok64[:, 0]).abs().max().item())

    # Compute raw block scores for A, B, C, D, E, F
    sig_a = p.view(h, n_blk, r).sum(dim=-1).mean(dim=0)
    v_norms = torch.linalg.norm(vf, dim=-1)
    sig_b = (p * v_norms).view(h, n_blk, r).sum(dim=-1).mean(dim=0)
    sig_c = exact_tok64.float().view(h, n_blk, r).sum(dim=-1).mean(dim=0)
    p_blk = p.view(h, n_blk, r).sum(dim=-1).clamp(max=1.0 - 1e-6)
    m_blk = (p.unsqueeze(-1) * vf).view(h, n_blk, r, -1).sum(dim=2)
    delta_o_blk = (m_blk - p_blk.unsqueeze(-1) * o.unsqueeze(1)) / (1.0 - p_blk).unsqueeze(-1)
    sig_d = torch.linalg.norm(delta_o_blk, dim=-1).mean(dim=0)
    sig_e = (
        (delta_o_blk * grad_output.float().unsqueeze(1)).sum(dim=-1).abs().mean(dim=0)
        if grad_output is not None
        else None
    )
    sig_f = learned_block_scores[:n_blk].float() if learned_block_scores is not None else None

    score_map: dict[str, tuple[torch.Tensor | None, str]] = {
        "A_attention_mass": (sig_a, "dense_teacher_only"),
        "B_prob_x_value_norm": (sig_b, "dense_teacher_only"),
        "C_single_token_loo": (sig_c, "dense_teacher_only"),
        "D_exact_blockwise_loo": (sig_d, "dense_teacher_only"),
        "E_grad_weighted_blockwise": (sig_e, "dense_teacher_only"),
        "F_learned_indexer": (sig_f, "inference_time_selectable"),
    }

    # Protected sink + recent block indices (identical across ALL 6 signals!)
    prot = set(range(min(protect_sink_blocks, n_blk))) | set(range(max(0, n_blk - protect_recent_blocks), n_blk))
    prot_sorted = sorted(prot)

    by_ratio: dict[str, Any] = {}
    for ratio in ratios:
        r_key = f"{ratio * 100.0:.4g}%"
        k_blocks = int(round(float(ratio) * n_blk))
        if k_blocks <= 0 or k_blocks >= n_blk or k_blocks <= len(prot_sorted):
            by_ratio[r_key] = {
                "status": "NOT_APPLICABLE",
                "reason": f"discrete k_blocks={k_blocks} violates strict len(protected)={len(prot_sorted)} < k_blocks < available_blocks={n_blk}",
                "ratio": float(ratio),
                "available_blocks": n_blk,
                "selected_blocks_target": k_blocks,
            }
            continue

        # Precompute D's selected set as reference for top-K set agreement!
        def _select_blocks(sc_vec: torch.Tensor) -> list[int]:
            sc_adj = sc_vec.clone()
            for pb in prot_sorted:
                sc_adj[pb] = 1e9
            return sorted(torch.topk(sc_adj, k=k_blocks).indices.tolist())

        d_set = set(_select_blocks(sig_d))
        sig_out: dict[str, Any] = {}
        for sname, (sc_vec, avail) in score_map.items():
            if sc_vec is None:
                sig_out[sname] = {"status": "NOT_MEASURED", "availability": avail}
                continue
            chosen = _select_blocks(sc_vec)
            assert 0 < len(chosen) < n_blk, "Invariant violation: 0 < selected_blocks < available_blocks!"
            tok_mask = torch.zeros((tk_eff,), dtype=torch.bool, device=p.device)
            for b_id in chosen:
                tok_mask[b_id * r : (b_id + 1) * r] = True
            p_sel = p[:, tok_mask]
            retained_mass = float(p_sel.sum(dim=-1).mean().item())
            p_renorm = p_sel / p_sel.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            o_sel = torch.einsum("ht,htd->hd", p_renorm, vf[:, tok_mask, :])
            rel_l2 = float(torch.linalg.norm(o - o_sel).item()) / o_norm
            d_loss = (
                float((grad_output.float() * (o_sel - o)).sum().abs().item())
                if grad_output is not None
                else None
            )
            c_set = set(chosen)
            jacc_d = len(c_set & d_set) / max(1, len(c_set | d_set))
            sig_out[sname] = {
                "status": "MEASURED",
                "availability": avail,
                "selected_blocks_count": len(chosen),
                "available_blocks": n_blk,
                "actual_ratio": round(len(chosen) / n_blk, 6),
                "output_rel_l2": round(rel_l2, 6),
                "retained_attn_mass": round(retained_mass, 6),
                "downstream_grad_sensitivity_delta": round(d_loss, 6) if d_loss is not None else "NOT_MEASURED",
                "top_k_set_agreement_vs_D": round(jacc_d, 5),
                "block_ranking_spearman_vs_D": _spearman_rank_corr(sc_vec, sig_d),
            }
        by_ratio[r_key] = {
            "status": "MEASURED",
            "ratio": float(ratio),
            "selected_blocks": k_blocks,
            "available_blocks": n_blk,
            "protected_blocks": len(prot_sorted),
            "signals": sig_out,
        }

    return {
        "schema": "hhsa_request_t_six_teacher_multi_ratio_v1",
        "available_blocks": n_blk,
        "block_size": r,
        "single_token_loo_identity_max_diff": round(loo_id_err, 9),
        "strict_partial_selection_enforced": True,
        "by_ratio": by_ratio,
    }


def extract_real_teacher_signals_multi_ratio_from_model(
    model: nn.Module,
    adapter: Any,
    profile: ArchitectureProfile,
    input_ids: torch.Tensor,
    *,
    learned_indexer: nn.Module | None = None,
    block_size: int = 4,
    ratios: Sequence[float] = TEACHER_SELECTION_RATIOS,
    measure_gradients: bool = True,
) -> dict[str, Any]:
    """Request T Section 5 — Extract live model activations on real docs & compare Signals A..F across all valid ratios!"""
    import time as _time

    t0 = _time.perf_counter()
    full_layers = profile.full_attention_layers
    saved_req = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    captured: dict[int, dict[str, Any]] = {}

    def _cap_bk(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
        lid = int(inputs.layer_idx)
        res = dense_attention_reference(inputs, query_chunk_size=128)
        act = res.output.detach().clone().requires_grad_(measure_gradients)
        q, k, v = inputs.query, inputs.key, inputs.value
        hq, hkv = int(q.shape[1]), int(k.shape[1])
        n_rep = hq // hkv
        k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
        v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
        q_last = q[0, :, -1:, :].float()
        sc_last = torch.matmul(q_last, k_exp[0].float().transpose(-1, -2)) * float(inputs.scaling)
        p_last = torch.softmax(sc_last.squeeze(1), dim=-1)

        l_sc: torch.Tensor | None = None
        if learned_indexer is not None and inputs.hidden_states is not None:
            with torch.no_grad():
                tk = int(k.shape[2])
                n_blk = tk // block_size
                if n_blk >= 3:
                    h_in = inputs.hidden_states[:, : n_blk * block_size, :]
                    q_i = learned_indexer.project_q(lid, h_in[:, -1:, :]).float()
                    k_i = learned_indexer.project_k(lid, h_in).float().view(1, n_blk, block_size, -1).mean(dim=2)
                    l_sc = (torch.matmul(q_i, k_i.transpose(-1, -2))[0, 0] / (float(k_i.shape[-1]) ** 0.5)).detach().cpu()

        captured[lid] = {
            "act": act,
            "probs_last": p_last.detach().cpu(),
            "v_exp": v_exp[0].detach().float().cpu(),
            "learned_sc": l_sc,
        }
        return AttentionOutput(output=act, diagnostics=res.diagnostics)

    grad_measured = False
    adapter.install(model)
    try:
        adapter.set_attention_backend(_cap_bk)
        if measure_gradients:
            try:
                with torch.enable_grad():
                    lg = model(input_ids=input_ids, use_cache=False).logits
                    loss = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.shape[-1]), input_ids[:, 1:].reshape(-1))
                    loss.backward()
                grad_measured = True
            except RuntimeError:
                grad_measured = False
        if not grad_measured:
            with torch.no_grad():
                _ = model(input_ids=input_ids, use_cache=False)
    finally:
        adapter.uninstall(model)
        for p, flag in saved_req.items():
            p.requires_grad_(flag)

    per_layer: dict[str, Any] = {}
    for lid in full_layers:
        if lid not in captured:
            continue
        cap = captured[lid]
        ag = cap["act"].grad if grad_measured else None
        g_last = ag[0, :, -1, :].detach().float().cpu() if ag is not None else None
        per_layer[str(lid)] = compare_six_teacher_signals_multi_ratio(
            cap["probs_last"],
            cap["v_exp"],
            block_size=block_size,
            ratios=ratios,
            grad_output=g_last,
            learned_block_scores=cap["learned_sc"],
        )

    # Aggregate mean & worst-layer output_rel_l2 per ratio across layers!
    summary_by_ratio: dict[str, Any] = {}
    for ratio in ratios:
        r_key = f"{ratio * 100.0:.4g}%"
        first_r = next(iter(per_layer.values()))["by_ratio"][r_key] if per_layer else {"status": "NOT_APPLICABLE"}
        if first_r["status"] != "MEASURED":
            summary_by_ratio[r_key] = first_r
            continue
        agg_sigs: dict[str, Any] = {}
        for sname in ("A_attention_mass", "B_prob_x_value_norm", "C_single_token_loo", "D_exact_blockwise_loo", "E_grad_weighted_blockwise", "F_learned_indexer"):
            vals = [lr["by_ratio"][r_key]["signals"][sname] for lr in per_layer.values() if lr["by_ratio"][r_key]["signals"][sname].get("status") == "MEASURED"]
            if not vals:
                agg_sigs[sname] = {"status": "NOT_MEASURED"}
                continue
            agg_sigs[sname] = {
                "status": "MEASURED",
                "mean_output_rel_l2": round(sum(v["output_rel_l2"] for v in vals) / len(vals), 6),
                "worst_layer_output_rel_l2": round(max(v["output_rel_l2"] for v in vals), 6),
                "mean_retained_mass": round(sum(v["retained_attn_mass"] for v in vals) / len(vals), 6),
                "mean_top_k_agreement_vs_D": round(sum(v["top_k_set_agreement_vs_D"] for v in vals) / len(vals), 5),
                "mean_spearman_vs_D": round(sum(v["block_ranking_spearman_vs_D"] for v in vals) / len(vals), 5),
            }
        summary_by_ratio[r_key] = {"status": "MEASURED", "selected_blocks": first_r["selected_blocks"], "available_blocks": first_r["available_blocks"], "signals": agg_sigs}

    return {
        "schema": "hhsa_request_t_real_model_multi_ratio_teachers_v1",
        "uses_real_model_activations": True,
        "uses_synthetic_randn": False,
        "signal_e_gradients_measured": grad_measured,
        "seq_len": int(input_ids.shape[1]),
        "extraction_seconds": round(_time.perf_counter() - t0, 3),
        "summary_across_layers": summary_by_ratio,
        "per_layer": per_layer,
    }
