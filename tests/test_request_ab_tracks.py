"""Request AB Pre-GPU CPU Verification Gate (P0-2.1..2.5, Tracks A, B, D, F & §4)."""

from __future__ import annotations

import math
import pytest
import torch

from hhsa.cache.universal_static_cache import (
    LayerCacheSpec,
    UniversalHFCacheBridge,
    UniversalStaticCache,
)
from hhsa.data.attention_aware_corpus_v5 import (
    build_near_identical_retrieval_task,
    build_verified_eos_packed_sequence,
)
from hhsa.eval.formal_benchmark_harness import paired_speedup_bootstrap_ci
from hhsa.theory.adaptive_resolution_allocator import (
    compare_seven_allocators_on_real_slice_f64,
    prove_greedy_non_additive_failure_counterexample_f64,
)
from hhsa.theory.hardware_cost_model import (
    GEMMA4_12B_SPEC,
    H100_SPEC,
    estimate_decode_step_ms,
    run_breakeven_regime_sweep,
)
from hhsa.theory.summary_only_oc2 import (
    AccessCountedRawKVBuffer,
    SummaryOnlyHierarchyStore,
    analyze_jensen_and_second_order_f64,
    compute_full_physical_memory_accounting,
    decompose_reconstruction_error_f64,
    run_ten_limiting_regimes_f64,
    summary_only_multires_attention_f64,
)


@pytest.mark.parametrize("seq_len", [16, 17, 18, 19, 63, 64, 65, 67])
def test_p0_2_1_and_2_3_summary_only_oc2_poisoned_and_all_mod_r_offsets(seq_len: int) -> None:
    """Adversarial test for EVERY offset `s % r in {0, 1, 2, 3}` + NaN-poisoned zero-omitted-reads proof!"""
    g = torch.Generator().manual_seed(100 + seq_len)
    h_q, h_kv, d, r = 4, 2, 8, 4
    scaling = 1.0 / math.sqrt(d)
    q = torch.randn((h_q, d), generator=g, dtype=torch.float64)
    k = torch.randn((h_kv, seq_len, d), generator=g, dtype=torch.float64)
    v = torch.randn((h_kv, seq_len, d), generator=g, dtype=torch.float64)
    sel = sorted({0, 1, seq_len // 2, seq_len - 2, seq_len - 1})

    # Build store via INCREMENTAL token-by-token append AND compare against batch prefill!
    store_batch = SummaryOnlyHierarchyStore.from_prefill_kv(k, v, levels=(4, 16), summary_precision="fp64")
    store_inc = SummaryOnlyHierarchyStore(num_kv_heads=h_kv, head_dim=d, levels=(4, 16), summary_precision="fp64")
    for t in range(seq_len):
        store_inc.append_chunk(k[:, t : t + 1, :], v[:, t : t + 1, :])
    store_inc.materialize_levels()

    guard = AccessCountedRawKVBuffer(k, v)
    ks, vs = guard.extract_selected_only(sel, poison_omitted=True)
    assert guard.omitted_read_attempts == 0

    out_b = summary_only_multires_attention_f64(
        q_f64=q, scaling=scaling, selected_k_f64=ks, selected_v_f64=vs,
        selected_positions=sel, store=store_batch, legal_len=seq_len, default_omitted_level=r,
    )
    out_i = summary_only_multires_attention_f64(
        q_f64=q, scaling=scaling, selected_k_f64=ks, selected_v_f64=vs,
        selected_positions=sel, store=store_inc, legal_len=seq_len, default_omitted_level=r,
    )
    assert out_b["non_overlapping_exact"] is True
    assert out_b["covered_token_count"] == seq_len
    assert float((out_b["o_hat"] - out_i["o_hat"]).abs().max().item()) <= 1e-12

    # Direct mathematical reference on full tensors
    n_rep = h_q // h_kv
    k_e = k.repeat_interleave(n_rep, dim=0)
    v_e = v.repeat_interleave(n_rep, dim=0)
    t_sel = torch.tensor(sel, dtype=torch.long)
    lg_s = torch.einsum("hd,hkd->hk", q, k_e[:, t_sel, :]) * scaling
    m_s = lg_s.max(dim=-1, keepdim=True).values
    e_s = (lg_s - m_s).exp()
    z_s = e_s.sum(dim=-1)
    o_s = torch.einsum("hk,hkd->hd", e_s / z_s.unsqueeze(-1), v_e[:, t_sel, :])
    lz_s = m_s.squeeze(-1) + z_s.log()
    om_lz, om_v = [], []
    n_blk = (seq_len + r - 1) // r
    sel_set = set(sel)
    for b in range(n_blk):
        b_om = [p for p in range(b * r, min(seq_len, (b + 1) * r)) if p not in sel_set]
        if not b_om:
            continue
        tb = torch.tensor(b_om, dtype=torch.long)
        om_lz.append(math.log(float(len(b_om))) + torch.einsum("hd,hd->h", q, k_e[:, tb, :].mean(dim=1)) * scaling)
        om_v.append(v_e[:, tb, :].mean(dim=1))
    w = torch.softmax(torch.stack([lz_s] + om_lz, dim=-1), dim=-1)
    o_ref = torch.einsum("hm,hmd->hd", w, torch.stack([o_s] + om_v, dim=1))
    assert float((out_b["o_hat"] - o_ref).abs().max().item()) <= 1e-12


def test_p0_2_2_full_physical_memory_accounting() -> None:
    acc = compute_full_physical_memory_accounting(
        seq_len=65536, num_kv_heads=1, head_dim=512, stored_levels=(4, 16, 64),
        summary_precision="int8", k_budget=4096, alias_key_from_indexer=False,
    )
    acc_alias = compute_full_physical_memory_accounting(
        seq_len=65536, num_kv_heads=1, head_dim=512, stored_levels=(4, 16, 64),
        summary_precision="int8", k_budget=4096, alias_key_from_indexer=True,
    )
    assert acc["actual_allocated_bytes"] > acc["theoretical_payload_bytes"]
    assert acc["runtime_peak_bytes"] > acc["actual_allocated_bytes"]
    assert acc["components"]["key_summary_payload_bytes"] > 0
    assert acc["components"]["value_summary_payload_bytes"] > 0
    assert acc["components"]["hierarchical_parent_summaries_bytes"] > 0
    assert acc_alias["actual_allocated_bytes"] < acc["actual_allocated_bytes"]
    assert acc_alias["components"]["aliased_shared_storage_savings_bytes"] > 0


def test_p0_2_5_corrected_speedup_ci_estimands() -> None:
    # Exact Request AA P2 32K trials where ratio_of_medians (0.7617) previously fell outside mean CI [0.7521, 0.7611]!
    b2 = [17.849, 17.861, 17.879, 17.81, 17.806]
    c = [23.43, 23.474, 23.945, 23.431, 23.432]
    sp = paired_speedup_bootstrap_ci(b2, c)
    assert sp["ci95_estimand"] == "ratio_of_medians"
    assert sp["ratio_of_medians_ci95_low"] <= sp["ratio_of_medians"] <= sp["ratio_of_medians_ci95_high"]
    assert sp["ratio_of_means_ci95_low"] <= sp["ratio_of_means"] <= sp["ratio_of_means_ci95_high"]
    assert sp["paired_ratio_median_ci95_low"] <= sp["paired_ratio_median"] <= sp["paired_ratio_median_ci95_high"]
    assert sp["strict_pass_ci_low_gt_1"] is False


def test_track_f_gdn_chunked_conv_state_parity_and_exact_snapshot_restore() -> None:
    """Verify fixed UniversalHFCacheBridge.update_conv_state matches single-shot causal conv1d & exact snapshot restore!"""
    torch.manual_seed(42)
    spec = LayerCacheSpec(layer_idx=0, kind="hybrid_recurrent_state", num_kv_heads=1, head_dim=8, max_seq_len=32, recurrent_state_shape=(4, 4))
    sc = UniversalStaticCache([spec], batch_size=1, device=torch.device("cpu"), dtype=torch.float32)
    br = UniversalHFCacheBridge(sc)

    ks = 4
    conv = torch.nn.Conv1d(6, 6, kernel_size=ks, groups=6, padding=ks - 1)
    x_full = torch.randn(1, 6, 10)
    with torch.no_grad():
        y_full = conv(x_full)[:, :, :10]
        # Chunked prefill: chunk 1 = [0:6], chunk 2 = [6:10], then decode step +1 -> snapshot -> mutate -> restore!
        c1 = br.update_conv_state(x_full[:, :, :6], layer_idx=0, conv_kernel_size=ks)
        y1 = conv(c1)[:, :, : c1.shape[-1]][:, :, -6:]
        c2 = br.update_conv_state(x_full[:, :, 6:10], layer_idx=0, conv_kernel_size=ks)
        y2 = conv(c2)[:, :, : c2.shape[-1]][:, :, -4:]
        y_chunked = torch.cat([y1, y2], dim=-1)
        assert float((y_full - y_chunked).abs().max().item()) <= 1e-5

        # Snapshot prefill conv + recurrent state, mutate in-place (simulating causal_conv1d_update), restore!
        br.update_recurrent_state(torch.ones(1, 4, 4), layer_idx=0)
        snap = br.snapshot_bounded_state()
        st_ptr_before = br.get_conv_state(0).data_ptr()
        br.get_conv_state(0).add_(99.0)
        br.update_recurrent_state(torch.full((1, 4, 4), 7.0), layer_idx=0)
        br.restore_bounded_state(snap)
        assert br.get_conv_state(0).data_ptr() == st_ptr_before  # In-place static address preserved!
        assert float((br.get_conv_state(0) - x_full[:, :, -ks:]).abs().max().item()) == 0.0
        assert float((br.get_recurrent_state(0) - torch.ones(1, 4, 4)).abs().max().item()) == 0.0


def test_sec4_ten_limiting_regimes_and_track_b_greedy_counterexample() -> None:
    ten = run_ten_limiting_regimes_f64(seed=42)
    assert len(ten["regimes"]) == 10
    for r in ten["regimes"].values():
        assert r["omitted_raw_kv_reads"] == 0
        assert r["error_decomp_identity_ok"] is True

    ce = prove_greedy_non_additive_failure_counterexample_f64()
    assert ce["greedy_strictly_suboptimal"] is True
    assert ce["additive_dp_strictly_suboptimal"] is True
    assert ce["exact_oracle_err"] < 0.05 and ce["greedy_err"] > 1.0


def test_track_d_verified_eos_packing_and_near_identical_retrieval() -> None:
    tok_fn = lambda s: [ord(w[0]) % 256 for w in s.split()]
    segs = [
        {"text": " ".join(["en"] * 500), "language": "en", "domain": "lit", "group_id": "g1"},
        {"text": " ".join(["ja"] * 500), "language": "ja", "domain": "lit", "group_id": "g2"},
        {"text": " ".join(["code"] * 500), "language": "code", "domain": "code", "group_id": "g3"},
    ]
    packed = build_verified_eos_packed_sequence(
        segments=segs, tokenize_fn=tok_fn, eos_token_id=2, target_len=300,
        required_languages=["en", "ja", "code"], min_tokens_per_required_lang=50,
    )
    assert packed["composition_verified"] is True
    assert packed["exact_seq_len"] == 300
    assert all(packed["tokens_by_language"][lg] >= 90 for lg in ("en", "ja", "code"))
    with pytest.raises(ValueError):
        build_verified_eos_packed_sequence(
            segments=segs[:2], tokenize_fn=tok_fn, eos_token_id=2, target_len=300,
            required_languages=["en", "ja", "code"],
        )
    t_tr = build_near_identical_retrieval_task(task_id="tr_0", target_len_chars=2000, held_out_template=False, seed=1)
    t_ho = build_near_identical_retrieval_task(task_id="ho_0", target_len_chars=2000, held_out_template=True, seed=2)
    assert t_tr["answer_text"] in t_tr["prompt_text"]
    assert t_ho["held_out_template"] is True and len(t_ho["decoy_spans_char"]) == 12


def test_track_f_hardware_cost_model() -> None:
    sw = run_breakeven_regime_sweep()
    assert abs(sw["h100_gemma4_calibration"]["model_dense_32k_ms"] - 17.849) < 0.25
    assert abs(sw["h100_gemma4_calibration"]["model_dense_64k_ms"] - 18.147) < 0.25
    r1 = estimate_decode_step_ms(arch=GEMMA4_12B_SPEC, hw=H100_SPEC, seq_len=32768, batch_size=1)
    r2 = estimate_decode_step_ms(arch=GEMMA4_12B_SPEC, hw=H100_SPEC, seq_len=262144, batch_size=16)
    assert r2["speedup_vs_splitkv_dense"] > r1["speedup_vs_splitkv_dense"]
