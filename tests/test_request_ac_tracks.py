"""Request AC Phase AC0 Pre-GPU CPU Verification Gate (P0-2.1..2.6, Tracks A, B, C, D)."""

from __future__ import annotations

import math
import pytest
import torch

from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.kernels.accelerated_hierarchical_decode import native_sparse_splitkv_attention
from hhsa.theory.causal_training_factorial import (
    KL_SUPPORT_MODES,
    audit_pooling_order_discrepancy,
    compute_controlled_kl_loss,
    compute_production_block_scores,
    tokenize_and_validate_retrieval_task_strict,
)
from hhsa.theory.downstream_compensation_lab import (
    ActualPackedInt4SummaryStore,
    compute_exact_local_interpolation_oracle_f64,
    evaluate_cg0_to_cg8_controls_lodo_f64,
    extract_deployable_gate_features_f64,
    measure_reversible_subtraction_instability_f64,
)
from hhsa.data.attention_aware_corpus_v5 import build_near_identical_retrieval_task


@pytest.mark.parametrize("kl_mode", KL_SUPPORT_MODES)
def test_p0_2_1_controlled_kl_support_edge_cases(kl_mode: str) -> None:
    """Test all 3 KL supports on zero-history queries, zero-mass rows, partial legal blocks, and gradient flow."""
    torch.manual_seed(42)
    s = torch.randn((4, 16), requires_grad=True)
    t = torch.rand((4, 16))
    # Row 0: zero-history (all False); Row 1: zero-mass teacher; Row 2: partial (3 legal blocks < top_m=6); Row 3: full
    vm = torch.zeros((4, 16), dtype=torch.bool)
    vm[1, :8] = True
    t[1, :] = 0.0
    vm[2, :3] = True
    vm[3, :] = True

    loss, meta = compute_controlled_kl_loss(
        student_scores=s, teacher_raw=t, valid_mask=vm, kl_support_mode=kl_mode, top_m=6,
    )
    assert torch.isfinite(loss)
    assert meta["supervised_queries"] == 2
    assert meta["skipped_zero_history"] == 1
    assert meta["skipped_zero_mass"] == 1
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert float(s.grad[0].abs().max().item()) == 0.0  # Zero-history query gets 0 gradient!
    assert float(s.grad[3].abs().max().item()) > 0.0   # Valid query receives gradient!


def test_p0_2_4_strict_retrieval_validator_rejects_truncation_and_missing_offsets() -> None:
    task = build_near_identical_retrieval_task(task_id="t0", target_len_chars=2500, num_distractors=6, held_out_template=True, seed=7)

    class _FakeOffsetTok:
        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
            # Word-level deterministic offsets
            ids, offs = [], []
            i = 0
            while i < len(text):
                while i < len(text) and text[i].isspace():
                    i += 1
                if i >= len(text):
                    break
                j = i
                while j < len(text) and not text[j].isspace():
                    j += 1
                ids.append(hash(text[i:j]) % 1000)
                offs.append((i, j))
                i = j
            return {"input_ids": ids, "offset_mapping": offs if return_offsets_mapping else None}

    tok = _FakeOffsetTok()
    ok = tokenize_and_validate_retrieval_task_strict(task=task, tokenizer=tok, max_seq_len=2048, block_size=4)
    assert ok["question_intact_verified"] is True
    assert ok["offset_mapping_verified"] is True
    assert len(ok["evidence_blocks"]) >= 1 and len(ok["decoy_blocks"]) >= 1

    # Truncating max_seq_len MUST fail closed!
    with pytest.raises(ValueError, match="REJECTED"):
        tokenize_and_validate_retrieval_task_strict(task=task, tokenizer=tok, max_seq_len=50, block_size=4)

    class _NoOffsetTok:
        def __call__(self, text: str, **kwargs):
            return {"input_ids": [1, 2, 3, 4]}

    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        tokenize_and_validate_retrieval_task_strict(task=task, tokenizer=_NoOffsetTok(), max_seq_len=2048)


def test_p0_2_5_production_pooling_order_distinction() -> None:
    """Confirm that with QK-RMSNorm enabled, mean(project_k(h)) != project_k(mean(h)) while linear N0 matches!"""
    torch.manual_seed(42)
    h = torch.randn((32, 16))
    qp = torch.tensor([15, 31], dtype=torch.long)

    idx_linear = UniversalBlockIndexer([0], hidden_size=16, d_idx=8, block_size=4, use_qk_norm=False, use_input_norm=False, temperature_mode="none")
    d_lin = audit_pooling_order_discrepancy(idx_linear, 0, h, qp, block_size=4, k_top=4)
    assert d_lin["exact_match"] is True

    idx_norm = UniversalBlockIndexer([0], hidden_size=16, d_idx=8, block_size=4, use_qk_norm=True, use_input_norm=True, temperature_mode="learned")
    d_nrm = audit_pooling_order_discrepancy(idx_norm, 0, h, qp, block_size=4, k_top=4)
    assert d_nrm["exact_match"] is False and d_nrm["max_abs_score_diff"] > 1e-3


def test_track_b_exact_continuous_oracle_and_cg0_to_cg8_lodo() -> None:
    g = torch.Generator().manual_seed(42)
    h, d = 4, 16
    os_ = torch.randn((h, d), generator=g, dtype=torch.float64)
    oc = os_ + torch.randn((h, d), generator=g, dtype=torch.float64)
    # Construct O_dense strictly at g = 0.37!
    od = os_ + 0.37 * (oc - os_)
    wo = torch.randn((8, h * d), generator=g, dtype=torch.float64)
    res = compute_exact_local_interpolation_oracle_f64(o_dense_f64=od, o_s_f64=os_, o_c_f64=oc, w_o_f64=wo)
    assert abs(res["g_star_layer"] - 0.37) < 1e-6
    assert abs(res["post_wo"]["g_star_wo"] - 0.37) < 1e-6
    assert res["rel_l2_g_star_layer"] < 1e-12

    # Safe zero-direction handling (O_c == O_s)
    res0 = compute_exact_local_interpolation_oracle_f64(o_dense_f64=od, o_s_f64=os_, o_c_f64=os_)
    assert res0["g_star_layer"] == 0.0

    # LODO CG0..CG8 smoke
    recs = []
    for di in range(3):
        for lid in (5, 29):
            q = torch.randn((h, d), generator=g, dtype=torch.float64)
            lg_s = torch.randn((h, 8), generator=g, dtype=torch.float64)
            bsc = torch.randn((16,), generator=g, dtype=torch.float64)
            feats = extract_deployable_gate_features_f64(
                q_f64=q, selected_logits_f64=lg_s, indexer_blk_scores_f64=bsc,
                layer_depth_norm=lid / 48.0, est_alpha_hat=torch.full((h,), 0.7),
            )
            recs.append({"doc_id": f"d{di}", "layer": lid, "o_dense": od, "o_s": os_, "o_c": oc, "w_o": wo, "features": feats})
    lodo = evaluate_cg0_to_cg8_controls_lodo_f64(recs)
    assert len(lodo["controls"]) == 10
    assert lodo["controls"]["CG2_global_scalar_lodo"]["mean_pre_wo_rel_l2"] < 1e-5


def test_track_c_actual_packed_int4_and_subtraction_instability() -> None:
    g = torch.Generator().manual_seed(42)
    # Outlier channel (matching real Transformer key outliers) stretches asymmetric INT4 scale,
    # triggering r/rem_cnt quantization amplification on rem_1!
    k = 0.5 * torch.randn((2, 64, 32), generator=g, dtype=torch.float64)
    k[:, :, 0] = 20.0
    k[:, :, 1] = -20.0
    v = torch.randn((2, 64, 32), generator=g, dtype=torch.float64)
    st = ActualPackedInt4SummaryStore(k, v, block_size=16)
    assert st.k_packed.dtype == torch.uint8
    assert st.k_packed.shape == (2, 4, 16)  # 2x4-bit packed along D=32 -> 16 bytes!
    alloc = st.actual_allocated_bytes()
    assert alloc["k_packed_uint8"] == 2 * 4 * 16
    instab = measure_reversible_subtraction_instability_f64(k, v, block_size=16)
    assert instab["by_rem_cnt"]["rem_1_of_16"]["packed_int4_stabilized_rel_l2"] < instab["by_rem_cnt"]["rem_1_of_16"]["packed_int4_raw_sub_rel_l2"]


@pytest.mark.parametrize("hkv,hq,k_len,p_splits", [
    (1, 16, 256, 16),   # Gemma 4 MQA aligned
    (1, 16, 237, 16),   # Gemma 4 MQA NON-aligned K!
    (4, 16, 256, 8),    # Qwen3.5 GQA aligned
    (4, 16, 199, 8),    # Qwen3.5 GQA NON-aligned K!
])
def test_track_d_native_sparse_splitkv_exact_parity(hkv: int, hq: int, k_len: int, p_splits: int) -> None:
    """Verify native MQA/GQA sparse Split-KV matches exact reference SDPA for both aligned & non-aligned K!"""
    torch.manual_seed(42)
    d = 64
    scaling = 1.0 / math.sqrt(d)
    q = torch.randn((1, hq, 1, d), dtype=torch.float32)
    k = torch.randn((1, hkv, k_len, d), dtype=torch.float32)
    v = torch.randn((1, hkv, k_len, d), dtype=torch.float32)
    sel_valid = torch.ones((1, 1, 1, k_len), dtype=torch.bool)
    sel_valid[:, :, :, -17:] = False  # Test partial valid mask too!

    n_rep = hq // hkv
    out_ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1),
        attn_mask=sel_valid, scale=scaling,
    )
    out_sp = native_sparse_splitkv_attention(q, k, v, scaling=scaling, p_splits=p_splits, sel_valid=sel_valid)
    assert out_sp.shape == out_ref.shape
    assert float((out_sp - out_ref).abs().max().item()) <= 1e-5
