"""CPU regression tests for Optimized Stage B (Audit #1 Dense Split-K & stats/parity helpers)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hhsa.adapters.base import AttentionInputs
from hhsa.eval.s1_stage_b_optimized import (
    _compare_logits,
    _compare_selected_slots,
    _summarize_samples,
    evaluate_quality_gate,
)
from hhsa.kernels.triton_dense_static_decode import (
    StaticDenseTritonGraphBackend,
    triton_dense_static_decode,
)


def test_triton_dense_static_decode_cpu_parity() -> None:
    torch.manual_seed(0)
    hq, hkv, d, max_len, cur_len = 8, 2, 32, 64, 41
    scale = d**-0.5
    q = torch.randn((1, hq, 1, d), dtype=torch.float32)
    k = torch.randn((1, hkv, max_len, d), dtype=torch.float32)
    v = torch.randn((1, hkv, max_len, d), dtype=torch.float32)
    q_pos = torch.tensor([cur_len - 1], dtype=torch.long)

    out = triton_dense_static_decode(q, k, v, q_pos, scaling=scale, num_splits=4)
    k_ref = k[:, :, :cur_len, :].repeat_interleave(hq // hkv, dim=1)
    v_ref = v[:, :, :cur_len, :].repeat_interleave(hq // hkv, dim=1)
    ref = F.scaled_dot_product_attention(q, k_ref, v_ref, attn_mask=None, scale=scale)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_static_dense_triton_graph_backend_interface() -> None:
    torch.manual_seed(1)
    hq, hkv, d, max_len = 4, 2, 16, 32
    backend = StaticDenseTritonGraphBackend(
        num_q_heads=hq, head_dim=d, device=torch.device("cpu"), num_splits=4
    )
    q_pre = torch.randn((1, hq, 8, d))
    k_buf = torch.randn((1, hkv, max_len, d))
    v_buf = torch.randn((1, hkv, max_len, d))
    inp_pre = AttentionInputs(
        layer_idx=3,
        query=q_pre,
        key=k_buf,
        value=v_buf,
        hidden_states=torch.zeros((1, 8, 16)),
        query_positions=torch.arange(8),
        key_positions=torch.arange(max_len),
        valid_mask=None,
        scaling=d**-0.5,
    )
    out_pre = backend(inp_pre, None, None)
    assert out_pre.output.shape == (1, hq, 8, d)

    q_dec = torch.randn((1, hq, 1, d))
    inp_dec = AttentionInputs(
        layer_idx=3,
        query=q_dec,
        key=k_buf,
        value=v_buf,
        hidden_states=torch.zeros((1, 1, 16)),
        query_positions=torch.tensor([8]),
        key_positions=torch.arange(max_len),
        valid_mask=None,
        scaling=d**-0.5,
    )
    out_dec = backend(inp_dec, None, None)
    assert out_dec.output.shape == (1, hq, 1, d)


def test_stage_b_summary_and_parity_helpers() -> None:
    s = _summarize_samples([16.0, 16.2, 16.4, 16.1, 17.0])
    assert s["count"] == 5
    assert s["median"] == 16.2
    assert s["p95"] > 16.4
    assert s["variance"] > 0.0

    a = torch.tensor([[1.0, 5.0, 2.0, 4.0, 3.0, 0.5]])
    b = a + 1e-4
    lp = _compare_logits(a, b)
    assert lp["top1_match"] is True
    assert lp["top5_overlap"] == 5

    sp = _compare_selected_slots({7: [0, 1, 2, -1]}, {7: [0, 1, 2, -1]})
    assert sp["exact_match"] is True
    assert sp["mean_jaccard"] == 1.0


def test_evaluate_quality_gate_pass_and_fail() -> None:
    good_report = {
        "audit1_dense_dispatch_probe": {
            "lengths": {"4096": {"triton_vs_fp32_ref_max_abs_diff": 0.002}}
        },
        "stage_b_optimized_benchmarks": {
            "hhsa_selective_g4_mode_e": {
                "4096": {
                    "graph_audit_summary": {"all_captured": True, "any_fallback_to_eager": False}
                }
            }
        },
        "audit4_parity_and_tasks": {
            "cases": {
                "needle_retrieval_L4096": {
                    "hhsa_selective_g4_mode_e": {
                        "graph_audit": {"captured": True, "fallback_to_eager": False},
                        "exact_token_match": True,
                        "matched_tokens": 128,
                        "total_tokens": 128,
                        "gdn_state_parity": {"bit_exact": True, "max_abs_diff": 0.0},
                        "main_kv_update_parity": {"max_abs_diff": 0.0},
                        "indexer_cache_update_parity": {"max_abs_diff": 0.0},
                        "selected_positions_step0": {"exact_match": True, "mean_jaccard": 1.0},
                        "selected_positions_last": {"exact_match": True, "mean_jaccard": 1.0},
                        "passkey_found_eager": True,
                        "passkey_found_graph": True,
                    }
                }
            }
        },
    }
    res_ok = evaluate_quality_gate(good_report)
    assert res_ok["passed"] is True
    assert res_ok["failed_checks"] == []

    bad_report = dict(good_report)
    bad_report["audit4_parity_and_tasks"] = {
        "cases": {
            "needle_retrieval_L4096": {
                "hhsa_selective_g4_mode_e": {
                    **good_report["audit4_parity_and_tasks"]["cases"]["needle_retrieval_L4096"][
                        "hhsa_selective_g4_mode_e"
                    ],
                    "passkey_found_graph": False,
                }
            }
        }
    }
    res_fail = evaluate_quality_gate(bad_report)
    assert res_fail["passed"] is False
    assert any("needle_passkey_failed" in x for x in res_fail["failed_checks"])
