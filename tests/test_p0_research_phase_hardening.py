"""P0 Research-Phase Hardening Regression Tests (CPU, zero GPU/Compute).

Covers:
1. Unified P1 CLI (`p1_auto_budget_calibrate`) <-> `calibration_provenance` <-> `p8b_formal_gate`.
2. Formal policy CLI override rejection vs explicit `hybrid_manual_ablation` reclassification + effective K/C re-validation.
3. Formal / screening / smoke tier enforcement (`gen>=128, repeats>=5, warmup>=3`; non-formal can NEVER emit `formal_gate_passed=True`).
4. D512 `KiviSharedProjectionKVCache.append_shared_proj_token_graph_safe` bit-exact parity (INT4 & INT8, sink=0 & sink>0, ring wrap, odd positions, BF16 & FP32) + `allocated_resident_bytes()`.
5. INT8 `num_k_heads==1` guard, `leader_rel_dist_clamp` pre-check order, Triton vs reference fallback spec audit, and `bf16_indexer_dual_retention_int8_leaders` hard failure.
6. `graph_state_snapshot` shared tensor & container alias identity/pointer preservation.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
from hhsa.core.calibration_provenance import (
    TRAIN_CORPUS_SHA256,
    TRAIN_JSONL_SHA256,
    validate_formal_train_calibration_policy,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval import p8b_formal_gate as fg
from hhsa.eval.graph_state_snapshot import restore_obj, snapshot_obj
from hhsa.eval.p1_auto_budget_calibrate import calibrate_from_curves_json
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    pack_int4_pairs,
    unpack_int4_pairs,
)
from hhsa.kernels.triton_int8_indexer_selection import (
    StaticPrePaddedInt8KeyCache,
    fused_int8_tc_indexer_select,
)


def _make_formal_curve_bundle(checkpoint_sha: str, model_revision: str = "rev_abc") -> dict:
    conditions = {
        "split": "train",
        "eval_span": 32,
        "checkpoint_sha256": checkpoint_sha,
        "model_revision": model_revision,
    }
    recs = [
        {
            "record_id": f"rec-{lid}",
            "sha256": "c" * 64,
            "sample_id": "train_doc_001",
            "layer_idx": lid,
            "k": 4,
            "c": 8,
            "output_rel_l2": 0.25,
            "checkpoint": "arm8a/indexer.pt",
            "checkpoint_sha256": checkpoint_sha,
            "conditions": conditions,
            "metric": "output_rel_l2",
            "source": "train_corpus_v2",
            "split": "train",
            "calibration_source": "train_corpus_v2",
        }
        for lid in (3, 7)
    ]
    return {
        "calibration_source": "train_corpus_v2",
        "split": "train",
        "measurement_kind": "measured",
        "measurement_verified": True,
        "measurement_provenance": {
            "source_corpus": "train_corpus_v2",
            "source_sha256": TRAIN_CORPUS_SHA256,
            "train_jsonl_sha256": TRAIN_JSONL_SHA256,
            "sample_ids": ["train_doc_001"],
            "measurement_records": recs,
            "checkpoint": "arm8a/indexer.pt",
            "checkpoint_sha256": checkpoint_sha,
            "conditions": conditions,
            "k": {"k_candidates": [4, 8]},
            "c": {"c_candidates": [8, 16]},
            "metric": "output_rel_l2",
            "split": "train",
            "calibration_source": "train_corpus_v2",
        },
        "curves": [
            {"layer_idx": 3, "k_candidates": [4, 8], "output_rel_l2": [0.40, 0.20]},
            {"layer_idx": 7, "k_candidates": [4, 8], "output_rel_l2": [0.30, 0.25]},
        ],
    }


def test_p1_cli_unified_formal_provenance_and_p8b_policy_override_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hhsa.eval.p1_auto_budget_calibrate as p1_mod

    ckpt_sha = "a" * 64
    corpus = tmp_path / "train_corpus_v2"
    corpus.mkdir()
    (corpus / "train.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(p1_mod, "validate_train_corpus_v2", lambda p, **kw: Path(p))

    bundle_path = tmp_path / "curves.json"
    bundle_path.write_text(json.dumps(_make_formal_curve_bundle(ckpt_sha)), encoding="utf-8")

    # Formal requires verify_corpus_sha256=True
    with pytest.raises(ValueError, match="verify_corpus_sha256"):
        calibrate_from_curves_json(
            bundle_path, total_token_budget=12, corpus_dir=corpus, verify_corpus_sha256=False, formal=True
        )

    pol_path = tmp_path / "formal_policy.json"
    pol = calibrate_from_curves_json(
        bundle_path,
        total_token_budget=12,
        corpus_dir=corpus,
        verify_corpus_sha256=True,
        formal=True,
        output_path=pol_path,
    )
    assert pol["formal_train_corpus_v2"] is True
    assert validate_formal_train_calibration_policy(pol) == pol

    # Exact match accepted as formal_auto_calibrated
    eff_k, eff_c, meta = fg.resolve_and_validate_effective_budget_policy(
        budget_policy_json=pol_path,
        cli_k_overrides={},
        cli_c_overrides={},
        full_attention_layers=[3, 7],
        follower_to_leader={},
        block_size=4,
        checkpoint_sha256=ckpt_sha,
        model_revision="rev_abc",
    )
    assert meta is not None and meta["policy_classification"] == "formal_auto_calibrated"
    assert eff_k == {3: 8, 7: 4}
    assert eff_c == {3: 8, 7: 4}

    # Mismatched checkpoint SHA rejected
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        fg.resolve_and_validate_effective_budget_policy(
            budget_policy_json=pol_path,
            cli_k_overrides={},
            cli_c_overrides={},
            full_attention_layers=[3, 7],
            follower_to_leader={},
            block_size=4,
            checkpoint_sha256="f" * 64,
            model_revision="rev_abc",
        )

    # Mismatched model revision rejected
    with pytest.raises(ValueError, match="model_revision"):
        fg.resolve_and_validate_effective_budget_policy(
            budget_policy_json=pol_path,
            cli_k_overrides={},
            cli_c_overrides={},
            full_attention_layers=[3, 7],
            follower_to_leader={},
            block_size=4,
            checkpoint_sha256=ckpt_sha,
            model_revision="rev_wrong",
        )

    # Manual CLI override on formal policy rejected by default
    with pytest.raises(ValueError, match="allow-policy-override-as-hybrid-ablation"):
        fg.resolve_and_validate_effective_budget_policy(
            budget_policy_json=pol_path,
            cli_k_overrides={7: 8},
            cli_c_overrides={7: 8},
            full_attention_layers=[3, 7],
            follower_to_leader={},
            block_size=4,
            checkpoint_sha256=ckpt_sha,
        )

    # With explicit hybrid flag -> reclassified & effective K/C revalidated
    eff_k2, eff_c2, meta2 = fg.resolve_and_validate_effective_budget_policy(
        budget_policy_json=pol_path,
        cli_k_overrides={7: 8},
        cli_c_overrides={7: 8},
        full_attention_layers=[3, 7],
        follower_to_leader={},
        block_size=4,
        checkpoint_sha256=ckpt_sha,
        allow_policy_override_as_hybrid_ablation=True,
    )
    assert meta2 is not None and meta2["policy_classification"] == "hybrid_manual_ablation"
    assert eff_k2 == {3: 8, 7: 8} and eff_c2 == {3: 8, 7: 8}

    # Invalid effective override (K > C or unaligned) still rejected even in hybrid mode
    with pytest.raises(ValueError, match="exceeds C"):
        fg.resolve_and_validate_effective_budget_policy(
            budget_policy_json=pol_path,
            cli_k_overrides={7: 12},
            cli_c_overrides={},
            full_attention_layers=[3, 7],
            follower_to_leader={},
            block_size=4,
            checkpoint_sha256=ckpt_sha,
            allow_policy_override_as_hybrid_ablation=True,
        )
    with pytest.raises(ValueError, match="divisible by block_size"):
        fg.resolve_and_validate_effective_budget_policy(
            budget_policy_json=pol_path,
            cli_k_overrides={7: 6},
            cli_c_overrides={7: 8},
            full_attention_layers=[3, 7],
            follower_to_leader={},
            block_size=4,
            checkpoint_sha256=ckpt_sha,
            allow_policy_override_as_hybrid_ablation=True,
        )


def test_formal_screening_smoke_tiers_and_speed_enforcement(tmp_path: Path) -> None:
    parser = fg.build_arg_parser()
    ckpt = tmp_path / "idx.pt"
    ckpt.write_bytes(b"x")
    mroot = tmp_path / "models"
    mroot.mkdir()
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    (cdir / "dev.jsonl").write_text("{}\n", encoding="utf-8")

    base_cli = [
        "--out-dir", str(tmp_path / "out"),
        "--checkpoint", str(ckpt),
        "--model-root", str(mroot),
        "--corpus-dir", str(cdir),
    ]
    # Defaults satisfy formal criteria (gen128, repeats5, warmup3)
    args_default = parser.parse_args(base_cli)
    assert args_default.eval_tier == "formal"
    assert args_default.speed_gen_tokens == 128
    assert args_default.speed_repeats == 5
    assert args_default.speed_warmup_steps == 3
    fg.validate_args(args_default)

    # Shortened speed rejected under formal tier
    for bad_flag in (["--speed-gen-tokens", "16"], ["--speed-repeats", "2"], ["--speed-warmup-steps", "1"]):
        with pytest.raises(ValueError, match="formal tier requires"):
            fg.validate_args(parser.parse_args(base_cli + bad_flag))

    # Screening/smoke allowed with shortened speed
    args_smoke = parser.parse_args(base_cli + ["--eval-tier", "smoke", "--speed-gen-tokens", "8", "--speed-repeats", "1", "--speed-warmup-steps", "1"])
    fg.validate_args(args_smoke)

    # Non-formal run NEVER emits formal_gate_passed=True even if all quality checks pass
    arms = fg.build_arms([(2048, 8192)])
    dense_id, hhsa_id = arms[0].arm_id, arms[1].arm_id
    books = ["b0", "b1", "b2"]
    trials = ["t0", "t1", "t2"]
    manifest = fg.make_run_manifest(
        fingerprint="fp123",
        fingerprint_config={"eval_tier": "screening"},
        config={"eval_tier": "screening"},
        checkpoint_info={"path": str(ckpt), "sha256": "0" * 64, "block_size": 4},
        model_info={"repo": "r", "revision": "rev", "model_sha": "m"},
        git_info={},
        environment_info={},
    )
    nll_recs = {
        dense_id: {"16384": [{"doc_id": b, "per_token_nll": [2.0, 2.0], "mean_nll": 2.0, "prompt_token_ids_sha256": "s", "continuation_token_ids_sha256": "c"} for b in books]},
        hhsa_id: {"16384": [{"doc_id": b, "per_token_nll": [2.001, 2.001], "mean_nll": 2.001, "prompt_token_ids_sha256": "s", "continuation_token_ids_sha256": "c"} for b in books]},
    }
    ret_recs = {
        dense_id: {"16384": [{"trial_id": t, "exact_match": True, "score": {"exact_match": True}} for t in trials]},
        hhsa_id: {"16384": [{"trial_id": t, "exact_match": True, "score": {"exact_match": True}} for t in trials]},
    }
    summary = fg.build_summary_payload(
        manifest=manifest,
        arms=arms,
        lengths=[16384],
        nll_records_by_arm_length=nll_recs,
        retrieval_records_by_arm_length=ret_recs,
        planned_book_ids_by_length={16384: books},
        retrieval_trial_ids_by_length={16384: trials},
        bootstrap_resamples=200,
        skip_speed=True,
    )
    assert summary["eval_tier"] == "screening"
    assert summary["tier_criteria_passed"] is True
    assert summary["formal_gate_passed"] is False
    assert summary["gate_outcome"] == "non_formal_passed"
    assert fg.validate_summary_schema(summary) is True

    # Schema rejects forged formal_gate_passed=True on non-formal summary
    forged = dict(summary)
    forged["formal_gate_passed"] = True
    with pytest.raises(ValueError, match="Non-formal"):
        fg.validate_summary_schema(forged)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("sink_tokens,recent_window", [(0, 4), (4, 8), (4, 0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_d512_graph_safe_append_bit_exact_vs_prefill_and_independent_ref(
    bits: int, sink_tokens: int, recent_window: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(2026)
    cfg = KiviSharedKVConfig(
        head_dim=512, h_kv=1, sink_tokens=sink_tokens, recent_window=recent_window, group_size=4, bits=bits
    )
    total_len = 37  # odd length crossing sink, multiple group rollovers, and ring wrap-arounds
    p_full = torch.randn(1, 1, total_len, 512, dtype=torch.float32)

    ref = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=64, config=cfg, device="cpu", dtype=dtype)
    ref.prefill_from_shared_proj(p_full)

    graph_inc = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=64, config=cfg, device="cpu", dtype=dtype)
    # Record fixed addresses before incremental graph-safe appends
    ptrs_before = (
        graph_inc.sink_p.data_ptr(),
        graph_inc.quant_p_q.data_ptr(),
        graph_inc.quant_p_scale.data_ptr(),
        graph_inc.ring_p.data_ptr(),
        graph_inc.total_len_buf.data_ptr(),
        graph_inc.quant_len_buf.data_ptr(),
    )
    for t in range(total_len):
        graph_inc.append_shared_proj_token_graph_safe(p_full[:, :, t : t + 1, :])
    ptrs_after = (
        graph_inc.sink_p.data_ptr(),
        graph_inc.quant_p_q.data_ptr(),
        graph_inc.quant_p_scale.data_ptr(),
        graph_inc.ring_p.data_ptr(),
        graph_inc.total_len_buf.data_ptr(),
        graph_inc.quant_len_buf.data_ptr(),
    )
    assert ptrs_before == ptrs_after
    tot, qlen = graph_inc.sync_host_lengths()
    assert tot == ref.total_len == total_len
    assert qlen == ref.quant_len
    torch.testing.assert_close(graph_inc.sink_p, ref.sink_p, atol=0.0, rtol=0.0)
    torch.testing.assert_close(graph_inc.quant_p_q, ref.quant_p_q, atol=0.0, rtol=0.0)
    torch.testing.assert_close(graph_inc.quant_p_scale, ref.quant_p_scale, atol=0.0, rtol=0.0)

    # Independent dequantization reference check on all valid + odd + invalid slots
    slots = torch.tensor(list(range(total_len)) + [-1, total_len], dtype=torch.int64)
    got = graph_inc.gather_dequantized_p(slots)
    p_cast = p_full.to(dtype).to(torch.float32)
    qmax = 7.0 if bits == 4 else 127.0
    for idx in range(total_len):
        if idx < sink_tokens:
            expected = p_cast[0, 0, idx]
        elif (idx - sink_tokens) < qlen:
            g_id = (idx - sink_tokens) // 4
            g_off = (idx - sink_tokens) % 4
            g_start = sink_tokens + g_id * 4
            grp = p_cast[0, 0, g_start : g_start + 4]
            sc = (grp.abs().amax(dim=0) / qmax).clamp_min(1e-8)
            qi = torch.round(grp / sc.unsqueeze(0)).clamp(-qmax, qmax).to(torch.int32)
            if bits == 4:
                qi = unpack_int4_pairs(pack_int4_pairs(qi))
            expected = qi[g_off].to(torch.float32) * sc
        else:
            expected = p_cast[0, 0, idx]
        torch.testing.assert_close(got[0, 0, idx], expected, atol=1e-6, rtol=1e-6)
    assert torch.all(got[0, 0, total_len:] == 0.0)

    # Distinguish physically allocated resident bytes from logical active memory_bytes()
    resident = graph_inc.allocated_resident_bytes()
    logical = graph_inc.memory_bytes()
    assert resident["allocated_total_resident_bytes"] > logical["shared_proj_kivi_bytes"]


def test_int8_guards_fallback_spec_and_dual_retention_audit() -> None:
    # 1) Multi-KV Indexer rejected when use_int8_indexer=True
    cfg_multi_kv = IndexerConfig(num_q_heads=4, num_k_heads=2, head_dim=32, block_size=4)
    bank_multi = IndexerBank(hidden_size=32, num_layers=2, config=cfg_multi_kv, sparse_layers=[0, 1])
    with pytest.raises(ValueError, match="num_k_heads==1"):
        StaticFusedSparseBackend(
            indexer_bank=bank_multi,
            full_attention_layers=[0, 1],
            follower_to_leader={1: 0},
            max_cache_len=32,
            token_budget=8,
            candidate_budget=16,
            dtype=torch.float32,
            device=torch.device("cpu"),
            use_int8_indexer=True,
        )

    # 2) leader_rel_dist_clamp + use_int8_indexer raises the intended compatibility error (not unrot KeyError)
    cfg_mqa = IndexerConfig(num_q_heads=4, num_k_heads=1, head_dim=32, block_size=4)
    bank_mqa = IndexerBank(hidden_size=32, num_layers=2, config=cfg_mqa, sparse_layers=[0, 1])
    with pytest.raises(ValueError, match="leader_rel_dist_clamp is not supported together with use_int8_indexer"):
        StaticFusedSparseBackend(
            indexer_bank=bank_mqa,
            full_attention_layers=[0, 1],
            follower_to_leader={1: 0},
            max_cache_len=32,
            token_budget=8,
            candidate_budget=16,
            dtype=torch.float32,
            device=torch.device("cpu"),
            use_int8_indexer=True,
            leader_rel_dist_clamp={0: 16},
        )

    # 3) CPU fused_int8_tc_indexer_select explicitly reports used_triton_kernel=False & fallback_reason
    icache = StaticPrePaddedInt8KeyCache(max_blocks=8, h_idx=4, d_idx=32, token_budget=8, device="cpu")
    icache.prefill_from_float(torch.randn(8, 32))
    _out, rspec = fused_int8_tc_indexer_select(
        q_idx=torch.randn(4, 32),
        w_idx=torch.ones(4),
        k_i8=None,
        k_scale=None,
        q_pos_buf=torch.tensor([16], dtype=torch.long),
        k_blocks=2,
        c_blocks=4,
        token_budget=8,
        block_size=4,
        pre_padded_cache=icache,
        use_triton=True,
    )
    assert rspec.used_triton_kernel is False
    assert rspec.fallback_reason == "non_cuda_device"

    # 4) _check_runtime_dispatch rejects BF16 leader block-cache dual retention on INT8 leaders
    fake_backend = SimpleNamespace(
        runtime_audit=lambda cache=None: {
            "use_int8_indexer": True,
            "bf16_indexer_dual_retention_int8_leaders": [0],
            "dispatch_counts": {"silent_fallbacks": 0, "int8_leader_calls": 4, "bf16_leader_calls": 0},
        }
    )
    with pytest.raises(RuntimeError, match="BF16 leader block-cache dual retention"):
        fg._check_runtime_dispatch(fake_backend, None, "bf16", stage="test")


def test_graph_state_snapshot_preserves_shared_tensor_and_list_aliases() -> None:
    t = torch.arange(6.0)
    shared_list = [1, 2, t]
    obj = SimpleNamespace(a=t, b=t, l1=shared_list, l2=shared_list)
    ptr_before = t.data_ptr()
    snap = snapshot_obj(obj)

    t.mul_(5.0)
    shared_list.append(99)
    obj.b = torch.zeros(6)  # break alias during mutation
    restore_obj(obj, snap)

    assert obj.a.data_ptr() == ptr_before
    assert obj.a is obj.b
    assert obj.l1 is obj.l2
    assert len(obj.l1) == 3 and obj.l1[2] is obj.a
    assert torch.equal(obj.a, torch.arange(6.0))
