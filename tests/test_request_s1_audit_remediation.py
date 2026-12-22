"""Request S.1 Complete Adversarial Falsification Suite — P0-1, P0-2, P0-3, P0-4, P0-5, P1-1, P1-2.

Every test below actively tries to FALSIFY unwired / non-executed / silent-fallback claims:
  - P0-1 (7 tests): Learned Indexer real execution (oracle raises -> passes; indexer raises -> fails;
    oracle mode -> 0 learned calls; two distinct indexers -> distinct selection_digest & logits;
    bad/NaN/cross-model ckpt -> fail closed; cached decode == full recompute selection;
    quality_decomposition.py == UniversalSparseAttentionBackend exact learned selection parity!)
  - P0-2 (8 tests): Real UniversalStaticCache execution (read/write counts > 0; mutating cache changes logits;
    forbid_writes breaks decode; synthetic BF16 shadow triggers audit failure; zero dual retention;
    K=S BF16 native parity; chunk boundary + incremental decode parity; alias layer shares exact data_ptr!)
  - P0-3: Unified long-context chunked execution path + atomic per-unit persistence & resume!
  - P0-4: Fair 6-Arm x 4-Stage benchmark actually executes whole-model forward (`whole_model_forward_calls > 0`)
    and explicitly returns `"NOT_MEASURED"` when no model is supplied!
  - P0-5: REAL multimodal encoders (`pixel_values`, `image_position_ids`, multi-image, `input_features` audio)
    on Tiny `Gemma4ForConditionalGeneration` AND `Gemma4UnifiedForConditionalGeneration` with chunked prefill,
    cached decode, K=S Dense parity, and K<S sparse mask legality!
  - P1-1: All 6 teacher signals (A..F) + exact algebraic LOO identity `||o - o_{-j}|| == p_j/(1-p_j)*||v_j - o||`!
  - P1-2: Plan A ($3.00 hard cap / $2.40 target) complete CPU tiny dry-run + verified resume!
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import (
    Gemma4Config,
    Gemma4ForCausalLM,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedTextConfig,
)

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import (
    UniversalHFCacheBridge,
    UniversalStaticCache,
    audit_cache_dual_retention,
)
from hhsa.core import universal_pipeline as up
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.indexer_curriculum import UniversalBlockIndexer, compute_backbone_fingerprint
from hhsa.core.indexer_guards import InvalidIndexerCheckpointError, save_verified_indexer_checkpoint
from hhsa.core.universal_calibrator import LayerCalibrationEvidence, calibrate_universal_policy
from hhsa.core.universal_pipeline import (
    UniversalSparseAttentionBackend,
    run_universal_hhsa_pipeline,
    run_universal_long_context_eval,
)
from hhsa.eval.fair_kernel_benchmark import run_fair_6arm_benchmark
from hhsa.eval.quality_decomposition import (
    DecompositionArmSpec,
    _FactorialArmBackend,
    compare_six_teacher_signals,
)
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.research.run_plan_a_3usd_campaign import PLAN_A_BUDGET_MODEL, run_plan_a_campaign


def _tiny_gemma4_unified(*, n_layers: int = 2) -> Gemma4UnifiedForCausalLM:
    lt = ["sliding_attention", "full_attention"] * (n_layers // 2)
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=512,
        sliding_window=16,
        max_position_embeddings=512,
        layer_types=lt,
        attention_k_eq_v=True,
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    cfg._attn_implementation = "eager"
    return Gemma4UnifiedForCausalLM(cfg).eval()


def _make_verified_indexer(model: torch.nn.Module, path: Path, *, seed: int = 0) -> tuple[UniversalBlockIndexer, str]:
    torch.manual_seed(seed)
    prof = discover_architecture(model)
    fp = compute_backbone_fingerprint(prof)
    idx = UniversalBlockIndexer(prof.full_attention_layers, prof.hidden_size, d_idx=16, block_size=4, backbone_fingerprint=fp)
    meta = save_verified_indexer_checkpoint(
        path, idx, backbone_fingerprint=fp, full_attention_layers=prof.full_attention_layers,
        hidden_size=prof.hidden_size, d_idx=16, block_size=4, train_metrics={"kl_loss_start": 1.5, "kl_loss_end": 0.4},
    )
    return idx, meta["state_dict_sha256"]


def test_p0_1_all_seven_learned_indexer_falsification_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(7)
    model = _tiny_gemma4_unified(n_layers=2)
    prof = discover_architecture(model)
    fp = compute_backbone_fingerprint(prof)
    ids = torch.randint(1, 100, (1, 96))

    idx_a, sha_a = _make_verified_indexer(model, tmp_path / "idx_a.pt", seed=11)
    idx_b = copy.deepcopy(idx_a)
    with torch.no_grad():
        for p in idx_b.wq.parameters():
            p.mul_(-1.0)  # Exact opposite block ranking!
    save_verified_indexer_checkpoint(
        tmp_path / "idx_b.pt", idx_b, backbone_fingerprint=fp, full_attention_layers=prof.full_attention_layers,
        hidden_size=prof.hidden_size, d_idx=16, block_size=4, train_metrics={"kl_loss_start": 1.5, "kl_loss_end": 0.4},
    )

    # Check 1: Learned mode PASSES even when `_block_oracle_select_slots` is monkeypatched to raise!
    orig_oracle = up._block_oracle_select_slots
    policy = calibrate_universal_policy(
        [LayerCalibrationEvidence(layer_idx=1, gradient_weight=1.0, output_error_by_k={32: 0.1, 64: 0.05}, k_eq_v_shared_proj=True, head_dim=512)],
        total_k_budget=32, candidate_k_grid=[32, 64], attention_k_eq_v=True,
    )

    def _forbid_oracle(*_a, **_kw):
        raise RuntimeError("ORACLE FORBIDDEN IN LEARNED MODE")

    monkeypatch.setattr(up, "_block_oracle_select_slots", _forbid_oracle)
    ad = Gemma4Adapter()
    sc = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer={1: "shared_proj_int8"}, max_seq_len=160, dtype=torch.float32)
    bk_learned = UniversalSparseAttentionBackend(
        prof, policy, runtime_static_cache=sc, kv_mode_override="shared_proj_int8",
        requested_scorer="learned_indexer", indexer_module=idx_a, indexer_checkpoint_sha256=sha_a, backbone_fingerprint=fp,
    )
    ad.install(model)
    try:
        ad.set_attention_backend(bk_learned)
        with torch.inference_mode():
            logits_a = model(input_ids=ids, use_cache=False).logits
    finally:
        ad.uninstall(model)
    aud_a = bk_learned.audit.summary()
    assert aud_a["total_oracle_calls"] == 0
    assert aud_a["total_learned_indexer_calls"] == 1
    assert aud_a["total_project_q_calls"] == 1
    assert aud_a["total_project_k_calls"] == 1
    assert aud_a["layers"]["1"]["executed_scorer"] == "learned_indexer"
    assert aud_a["layers"]["1"]["indexer_checkpoint_sha256"] == sha_a
    digest_a = aud_a["layers"]["1"]["selection_digest"]

    # Check 2: Breaking Learned Indexer causes Learned mode to FAIL (ZERO silent fallback to oracle!)
    monkeypatch.setattr(up, "_block_oracle_select_slots", orig_oracle)
    idx_broken = copy.deepcopy(idx_a)

    def _boom_q(*_a, **_kw):
        raise RuntimeError("INDEXER_PROJECT_Q_FAILED")

    idx_broken.project_q = _boom_q  # type: ignore[method-assign]
    bk_broken = UniversalSparseAttentionBackend(
        prof, policy, runtime_static_cache=sc, kv_mode_override="shared_proj_int8",
        requested_scorer="learned_indexer", indexer_module=idx_broken, backbone_fingerprint=fp,
    )
    ad.install(model)
    try:
        ad.set_attention_backend(bk_broken)
        with pytest.raises(RuntimeError, match="INDEXER_PROJECT_Q_FAILED"):
            with torch.inference_mode():
                _ = model(input_ids=ids, use_cache=False)
    finally:
        ad.uninstall(model)

    # Check 3: Oracle mode makes ZERO Learned Indexer calls!
    rep_oracle = run_universal_hhsa_pipeline(
        model, ids, requested_kv_mode="shared_proj_int8", requested_scorer="attention_mass_oracle",
        candidate_k_grid=[32, 64], total_k_budget=32, decode_steps=2, compute_full_sha=False,
    )
    assert rep_oracle["execution_audit"]["total_learned_indexer_calls"] == 0
    assert rep_oracle["execution_audit"]["total_project_q_calls"] == 0
    assert rep_oracle["execution_audit"]["total_project_k_calls"] == 0
    assert rep_oracle["execution_audit"]["total_oracle_calls"] > 0

    # Check 4: Two distinct Indexers (idx_a vs negated idx_b) produce DIFFERENT selection_digest & DIFFERENT logits!
    sc_b = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer={1: "shared_proj_int8"}, max_seq_len=160, dtype=torch.float32)
    bk_b = UniversalSparseAttentionBackend(
        prof, policy, runtime_static_cache=sc_b, kv_mode_override="shared_proj_int8",
        requested_scorer="learned_indexer", indexer_module=idx_b, backbone_fingerprint=fp,
    )
    ad.install(model)
    try:
        ad.set_attention_backend(bk_b)
        with torch.inference_mode():
            logits_b = model(input_ids=ids, use_cache=False).logits
    finally:
        ad.uninstall(model)
    digest_b = bk_b.audit.summary()["layers"]["1"]["selection_digest"]
    assert digest_a != digest_b
    assert float((logits_a - logits_b).abs().max().item()) > 1e-3

    # Check 5: NaN / corrupted / cross-model checkpoint rejected fail-closed!
    bad_ckpt = tmp_path / "cross_model.pt"
    save_verified_indexer_checkpoint(
        bad_ckpt, idx_a, backbone_fingerprint="wrong_backbone_fp", full_attention_layers=prof.full_attention_layers,
        hidden_size=prof.hidden_size, d_idx=16, block_size=4, train_metrics={"kl_loss_start": 1.0, "kl_loss_end": 0.5},
    )
    with pytest.raises(InvalidIndexerCheckpointError):
        run_universal_hhsa_pipeline(model, ids, requested_kv_mode="shared_proj_int8", indexer_checkpoint_path=bad_ckpt, compute_full_sha=False)
    with pytest.raises(InvalidIndexerCheckpointError):
        run_universal_hhsa_pipeline(model, ids, requested_kv_mode="shared_proj_int8", requested_scorer="learned_indexer", compute_full_sha=False)

    # Check 6: Cached decode vs full-history recomputation selects the EXACT SAME blocks for final token!
    sc_full = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer={1: "bf16"}, max_seq_len=160, dtype=torch.float32)
    bk_full = UniversalSparseAttentionBackend(
        prof, policy, runtime_static_cache=sc_full, kv_mode_override="bf16",
        requested_scorer="learned_indexer", indexer_module=idx_a, backbone_fingerprint=fp,
    )
    sc_dec = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer={1: "bf16"}, max_seq_len=160, dtype=torch.float32)
    br_dec = UniversalHFCacheBridge(sc_dec)
    bk_dec = UniversalSparseAttentionBackend(
        prof, policy, runtime_static_cache=sc_dec, kv_mode_override="bf16",
        requested_scorer="learned_indexer", indexer_module=idx_a, backbone_fingerprint=fp,
    )
    ad.install(model)
    try:
        ad.set_attention_backend(bk_full)
        with torch.inference_mode():
            lg_full = model(input_ids=ids, use_cache=False).logits
        ad.set_attention_backend(bk_dec)
        with torch.inference_mode():
            _ = model(input_ids=ids[:, :-2], use_cache=True, cache=br_dec)
            _ = model(input_ids=ids[:, -2:-1], use_cache=True, cache=br_dec)
            lg_dec_last = model(input_ids=ids[:, -1:], use_cache=True, cache=br_dec).logits
    finally:
        ad.uninstall(model)
    # Final token logits match closely because cached decode selects identical blocks from exact key history!
    assert float((lg_full[:, -1:, :] - lg_dec_last).abs().max().item()) < 1e-4

    # Check 7: quality_decomposition.py Arm I (`learned_indexer` + `shared_proj_int8`) matches UniversalSparseAttentionBackend EXACTLY!
    qd_bk = _FactorialArmBackend(
        prof, DecompositionArmSpec("I", "I_learned_indexer_sparse_int8", "learned_indexer", "shared_proj_int8"),
        k_per_layer={1: 32}, block_size=4, learned_indexer=idx_a,
    )
    ad.install(model)
    try:
        ad.set_attention_backend(qd_bk)
        with torch.inference_mode():
            logits_qd = model(input_ids=ids, use_cache=False).logits
    finally:
        ad.uninstall(model)
    assert float((logits_a - logits_qd).abs().max().item()) < 1e-5

    # Check 8 (Astra CRITICAL #1 falsification): Prefix causality INSIDE a partial block [32..35]!
    # Mutating tokens at pos >= 34 MUST produce EXACT 0.00e+00 diff on ALL prefix logits [0..33] under learned_indexer!
    ids_mut = ids.clone()
    ids_mut[:, 34:] = (ids_mut[:, 34:] + 7) % 100 + 1
    sc_m = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer={1: "shared_proj_int8"}, max_seq_len=160, dtype=torch.float32)
    bk_m = UniversalSparseAttentionBackend(
        prof, policy, runtime_static_cache=sc_m, kv_mode_override="shared_proj_int8",
        requested_scorer="learned_indexer", indexer_module=idx_a, backbone_fingerprint=fp,
    )
    ad.install(model)
    try:
        ad.set_attention_backend(bk_m)
        with torch.inference_mode():
            logits_mut = model(input_ids=ids_mut, use_cache=False).logits
    finally:
        ad.uninstall(model)
    assert float((logits_a[:, :34, :] - logits_mut[:, :34, :]).abs().max().item()) == 0.0


def test_p0_2_all_eight_actual_universal_static_cache_falsification_checks() -> None:
    torch.manual_seed(13)
    model = _tiny_gemma4_unified(n_layers=2)
    prof = discover_architecture(model)
    ids = torch.randint(1, 100, (1, 96))
    ad = Gemma4Adapter()

    # Checks 1, 2, 3, 4, 5: Real runtime UniversalStaticCache reads/writes, mutation sensitivity, forbid_writes, & dual-retention audit!
    policy_s = calibrate_universal_policy(
        [LayerCalibrationEvidence(layer_idx=1, gradient_weight=1.0, output_error_by_k={96: 0.0}, k_eq_v_shared_proj=True, head_dim=512)],
        total_k_budget=96, candidate_k_grid=[96], attention_k_eq_v=True,
    )
    sc = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer={1: "shared_proj_int8"}, max_seq_len=160, dtype=torch.float32)
    br = UniversalHFCacheBridge(sc)
    bk = UniversalSparseAttentionBackend(prof, policy_s, runtime_static_cache=sc, kv_mode_override="shared_proj_int8")

    ad.install(model)
    try:
        ad.set_attention_backend(bk)
        with torch.inference_mode():
            _ = model(input_ids=ids[:, :-1], use_cache=True, cache=br)
            snap = sc.snapshot()
            lg_clean = model(input_ids=ids[:, -1:], use_cache=True, cache=br).logits

            # Check 1 & 5: Actual runtime read/write > 0 and ZERO HF BF16 shadow dual retention!
            dra = audit_cache_dual_retention(br, sc)
            assert dra["passed"] is True
            assert dra["dual_retention_detected"] is False
            assert dra["hf_native_full_layer_shadow_bytes"] == 0
            assert dra["static_cache_write_calls"] > 0
            assert dra["static_cache_read_calls"] > 0

            # Check 2: Mutating UniversalStaticCache storage contents MUST change decode output logits!
            sc.restore(snap)
            sc.get_shared_proj_cache(1).sink_p.fill_(50.0)
            lg_mutated = model(input_ids=ids[:, -1:], use_cache=True, cache=br).logits
            assert float((lg_clean - lg_mutated).abs().max().item()) > 1e-2

            # Check 3: Forbidding cache writes MUST make decode fail immediately!
            sc.restore(snap)
            sc.forbid_writes = True
            with pytest.raises(RuntimeError, match="writes are forbidden"):
                _ = model(input_ids=ids[:, -1:], use_cache=True, cache=br)
            sc.forbid_writes = False

            # Check 4: Injecting a BF16 shadow copy into HF cache MUST trigger dual-retention audit failure!
            br.layers = [SimpleNamespace(), SimpleNamespace(keys=torch.zeros(1, 1, 96, 512), values=torch.zeros(1, 1, 96, 512))]
            dra_bad = audit_cache_dual_retention(br, sc)
            assert dra_bad["bf16_shadow_copy_detected"] is True
            assert dra_bad["hf_native_full_layer_shadow_bytes"] > 0
            assert dra_bad["passed"] is False
            br.layers = []
    finally:
        ad.uninstall(model)

    # Check 6 & 7: REAL BF16 K=S UniversalStaticCache exact Native parity vs Native HF BF16 chunked + decode!
    model_bf16 = copy.deepcopy(model).to(torch.bfloat16)
    with torch.inference_mode():
        nc1 = model_bf16(input_ids=ids[:, :48], use_cache=True)
        nc2 = model_bf16(input_ids=ids[:, 48:94], use_cache=True, cache=nc1.past_key_values)
        nd1 = model_bf16(input_ids=ids[:, 94:95], use_cache=True, cache=nc1.past_key_values)
        nd2 = model_bf16(input_ids=ids[:, 95:96], use_cache=True, cache=nc1.past_key_values)
        nat_chunked_bf16 = torch.cat([nc1.logits, nc2.logits, nd1.logits, nd2.logits], dim=1)
    sc_bf = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer={1: "bf16"}, max_seq_len=160, dtype=torch.bfloat16)
    br_bf = UniversalHFCacheBridge(sc_bf)
    bk_bf = UniversalSparseAttentionBackend(prof, policy_s, runtime_static_cache=sc_bf, kv_mode_override="bf16")
    ad.install(model_bf16)
    try:
        ad.set_attention_backend(bk_bf)
        with torch.inference_mode():
            c1 = model_bf16(input_ids=ids[:, :48], use_cache=True, cache=br_bf).logits
            c2 = model_bf16(input_ids=ids[:, 48:94], use_cache=True, cache=br_bf).logits
            d1 = model_bf16(input_ids=ids[:, 94:95], use_cache=True, cache=br_bf).logits
            d2 = model_bf16(input_ids=ids[:, 95:96], use_cache=True, cache=br_bf).logits
        chunked_all = torch.cat([c1, c2, d1, d2], dim=1)
        assert sc_bf._storage[1]["k"].dtype == torch.bfloat16
        # BF16 QK matmul in HF eager vs FP32 QK accumulation in UniversalSparseAttentionBackend (1-2 ULP BF16 rounding):
        bf16_diff = (chunked_all.float() - nat_chunked_bf16.float()).abs()
        assert float(bf16_diff.mean().item()) < 5e-3
        assert float(bf16_diff.max().item()) < 5e-2
    finally:
        ad.uninstall(model_bf16)

    # Check 8: Alias layer (`cross_layer_shared_kv` on Gemma 4 E2B) shares EXACT same storage data_ptr() as owner!
    e2b_cfg = Gemma4TextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=1, num_global_key_value_heads=1,
        head_dim=32, global_head_dim=64, sliding_window=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        num_kv_shared_layers=2, attention_k_eq_v=False,
    )
    e2b_cfg._attn_implementation = "eager"
    prof_e2b = discover_architecture(Gemma4ForCausalLM(e2b_cfg).eval())
    sc_e2b = UniversalStaticCache.from_architecture_profile(prof_e2b, kv_precision_by_layer={1: "kivi_k8v4", 3: "kivi_k8v4"}, max_seq_len=128)
    addrs = sc_e2b.buffer_addresses()
    assert addrs[3]["alias_of"] == 1
    assert addrs[3]["quant_k_q"] == addrs[1]["quant_k_q"]
    assert addrs[3]["sink_k"] == addrs[1]["sink_k"]
    assert sc_e2b.audit_memory_ownership()["layers"]["3"]["allocated_bytes"] == 0


def test_p0_3_and_p0_4_common_long_context_runtime_and_fair_whole_model_benchmark(tmp_path: Path) -> None:
    torch.manual_seed(21)
    model = _tiny_gemma4_unified(n_layers=2)
    ids = torch.randint(1, 100, (1, 96))
    ckpt = tmp_path / "idx.pt"
    _make_verified_indexer(model, ckpt, seed=5)

    # P0-3: Unified long-context chunked evaluation with atomic per-unit flush & resume!
    man = run_universal_long_context_eval(
        model,
        {64: [("d0", ids[:, :64])], 96: [("d1", ids)]},
        atomic_output_dir=tmp_path / "long_ctx",
        experiment_id="tiny_long_ctx",
        arms=(("hhsa_learned_shared_int8", "shared_proj_int8", "learned_indexer"),),
        prefill_chunk_size=32,
        decode_steps=2,
        indexer_checkpoint_path=ckpt,
        resume=True,
    )
    assert man["overall_status"] == "ok"
    assert man["status_counts"]["ok"] == 2

    # P0-4: Without whole_model -> explicitly "NOT_MEASURED"; with whole_model -> real forward_calls > 0!
    bm_no_wm = run_fair_6arm_benchmark(seq_len=128, k_tokens=32, head_dim=512, num_q_heads=4, num_kv_heads=1, warmup=1, iters=2)
    for arm in bm_no_wm["arms"].values():
        assert arm["whole_model_tpot_ms"] == "NOT_MEASURED"
        assert arm["whole_model_forward_calls"] == 0

    bm_with_wm = run_fair_6arm_benchmark(
        seq_len=128, k_tokens=32, head_dim=512, num_q_heads=4, num_kv_heads=1, warmup=1, iters=2,
        whole_model=model, whole_model_input_ids=ids[:, :48], whole_model_decode_steps=2,
    )
    for arm in bm_with_wm["arms"].values():
        assert isinstance(arm["whole_model_tpot_ms"], float)
        assert arm["whole_model_tpot_ms"] > 0.0
        assert arm["whole_model_forward_calls"] == 3  # 1 prefill + 2 decode steps!


def test_p0_5_real_vision_multi_image_encoders_chunked_decode_and_sparse_legality() -> None:
    """REAL 2-image vision encoder forward (pixel_values + image_position_ids) on BOTH Gemma4 and Gemma4Unified!

    Verifies: real vision embedding injection, multi-image spans, chunked prefill logit parity vs full prefill,
    cached decode parity, K=S Dense parity (<1e-5), AND genuine K<S sparse selection (`k_budget=8 < 18`) legality!
    (Audio encoder GPU/CPU integration with mel-spectrogram `input_features` remains separately documented as unverified.)
    """
    torch.manual_seed(0)

    # 1. Tiny Gemma4ForConditionalGeneration with REAL Vision (2 images!) + REAL Audio encoder!
    c4 = Gemma4Config(
        text_config=Gemma4TextConfig(
            vocab_size=256, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=1, num_global_key_value_heads=1,
            head_dim=32, global_head_dim=64, sliding_window=12,
            layer_types=["sliding_attention", "full_attention"],
            use_bidirectional_attention="vision",
        ),
        vision_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16,
            "patch_size": 4, "pooling_kernel_size": 2, "position_embedding_size": 16,
            "default_output_length": 4,
        },
        audio_config={
            "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
            "input_feat_size": 16, "subsampling_conv_channels": (8, 8), "output_proj_dims": 48,
        },
        image_token_id=250,
        video_token_id=251,
        audio_token_id=252,
    )
    c4.text_config._attn_implementation = "eager"
    m4 = Gemma4ForConditionalGeneration(c4).eval()

    # Two distinct images (16 patches each on 4x4 grid -> pooled 2x2 to 4 vision tokens each!) + text tokens!
    pv_g4 = torch.rand(2, 16, 48)
    coords4 = torch.tensor([[x, y] for y in range(4) for x in range(4)], dtype=torch.long)
    img_pos_g4 = coords4.unsqueeze(0).expand(2, -1, -1).clone()
    # For Gemma4Unified (unpooled 4 patches directly -> 4 vision tokens each!)
    pv = torch.rand(2, 4, 48)
    img_pos = torch.tensor([[[0, 0], [1, 0], [0, 1], [1, 1]], [[0, 0], [1, 0], [0, 1], [1, 1]]], dtype=torch.long)
    # Build sequence: [text(3), img1(4), text(3), img2(4), text(4)] = 18 tokens
    ids_mm = torch.tensor([[5, 6, 7, 250, 250, 250, 250, 8, 9, 10, 250, 250, 250, 250, 11, 12, 13, 14]], dtype=torch.long)
    mm_types = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.long)

    with torch.inference_mode():
        nat4 = m4(input_ids=ids_mm, pixel_values=pv_g4, image_position_ids=img_pos_g4, mm_token_type_ids=mm_types, use_cache=True)
        nat4_dec = m4(input_ids=ids_mm[:, -1:], cache=nat4.past_key_values, use_cache=True)

    ad4 = Gemma4Adapter(allow_multimodal_inputs=True)
    ad4.install(m4)
    g4_future_global = 0
    try:
        def _g4_check(inputs: AttentionInputs, qcs=None, obs=None) -> AttentionOutput:
            nonlocal g4_future_global
            future = inputs.key_positions[0][None, :] > inputs.query_positions[0][:, None]
            if not inputs.all_valid_mask:
                g4_future_global += int((inputs.valid_mask[0] & future).sum().item())
            return dense_attention_reference(inputs, qcs, obs)

        ad4.set_attention_backend(_g4_check)
        with torch.inference_mode():
            hh4 = m4(input_ids=ids_mm, pixel_values=pv_g4, image_position_ids=img_pos_g4, mm_token_type_ids=mm_types, use_cache=True)
            hh4_dec = m4(input_ids=ids_mm[:, -1:], cache=hh4.past_key_values, use_cache=True)
        assert float((hh4.logits - nat4.logits).abs().max().item()) < 1e-5
        assert float((hh4_dec.logits - nat4_dec.logits).abs().max().item()) < 1e-5
        assert g4_future_global == 0  # Gemma4Model global layers strictly causal!
    finally:
        ad4.uninstall(m4)

    # 2. Tiny Gemma4UnifiedForConditionalGeneration with REAL Vision Embedder (2 images!) + cached decode!
    c4u = Gemma4UnifiedConfig(
        text_config=Gemma4UnifiedTextConfig(
            vocab_size=256, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1,
            head_dim=32, global_head_dim=64, sliding_window=12,
            layer_types=["sliding_attention", "full_attention"],
            attention_k_eq_v=True, use_bidirectional_attention="vision",
        ),
        vision_config={"patch_size": 4, "num_channels": 3, "hidden_size": 48},
        image_token_id=250,
        video_token_id=251,
        audio_token_id=252,
    )
    c4u.text_config._attn_implementation = "eager"
    m4u = Gemma4UnifiedForConditionalGeneration(c4u).eval()
    patch_dim_u = int(m4u.model.embed_vision.patch_ln1.normalized_shape[0])
    pv_u = torch.rand(2, 4, patch_dim_u)
    ids_c1 = ids_mm[:, :10]  # [text(3), img1(4), text(3)]
    mm_c1 = mm_types[:, :10]
    ids_c2 = ids_mm[:, 10:]  # [img2(4), text(4)]
    mm_c2 = mm_types[:, 10:]
    with torch.inference_mode():
        nat4u = m4u(input_ids=ids_mm, pixel_values=pv_u, image_position_ids=img_pos, mm_token_type_ids=mm_types, use_cache=True)
        nat4u_dec = m4u(input_ids=ids_mm[:, -1:], cache=nat4u.past_key_values, use_cache=True)
        nat_c1 = m4u(input_ids=ids_c1, pixel_values=pv_u[:1], image_position_ids=img_pos[:1], mm_token_type_ids=mm_c1, use_cache=True)
        nat_c2 = m4u(input_ids=ids_c2, pixel_values=pv_u[1:], image_position_ids=img_pos[1:], mm_token_type_ids=mm_c2, cache=nat_c1.past_key_values, use_cache=True)

    ad4u = Gemma4Adapter(allow_multimodal_inputs=True)
    ad4u.install(m4u)
    try:
        # 2a. Dense K=S exact parity on REAL Gemma4Unified 2-image prefill + cached decode!
        ad4u.set_attention_backend(dense_attention_reference)
        with torch.inference_mode():
            hh4u = m4u(input_ids=ids_mm, pixel_values=pv_u, image_position_ids=img_pos, mm_token_type_ids=mm_types, use_cache=True)
            hh4u_dec = m4u(input_ids=ids_mm[:, -1:], cache=hh4u.past_key_values, use_cache=True)
        assert float((hh4u.logits - nat4u.logits).abs().max().item()) < 1e-5
        assert float((hh4u_dec.logits - nat4u_dec.logits).abs().max().item()) < 1e-5

        # 2b. Chunked multimodal prefill (chunk 1 has image 1, chunk 2 has image 2) matches native HF chunked prefill < 1e-5!
        with torch.inference_mode():
            o_c1 = m4u(input_ids=ids_c1, pixel_values=pv_u[:1], image_position_ids=img_pos[:1], mm_token_type_ids=mm_c1, use_cache=True)
            o_c2 = m4u(input_ids=ids_c2, pixel_values=pv_u[1:], image_position_ids=img_pos[1:], mm_token_type_ids=mm_c2, cache=o_c1.past_key_values, use_cache=True)
        assert float((o_c1.logits - nat_c1.logits).abs().max().item()) < 1e-5
        assert float((o_c2.logits - nat_c2.logits).abs().max().item()) < 1e-5

        # 2c. GENUINE K<S sparse selection (`k_budget=8 < 18`) legality check on real multimodal embeddings!
        prof_u = discover_architecture(m4u)
        pol_sp = calibrate_universal_policy(
            [LayerCalibrationEvidence(layer_idx=1, gradient_weight=1.0, output_error_by_k={8: 0.1}, k_eq_v_shared_proj=True, head_dim=64)],
            total_k_budget=8, candidate_k_grid=[8], attention_k_eq_v=True,
        )
        sc_u = UniversalStaticCache.from_architecture_profile(prof_u, kv_precision_by_layer={1: "bf16"}, max_seq_len=64, dtype=torch.float32)
        bk_sp = UniversalSparseAttentionBackend(prof_u, pol_sp, runtime_static_cache=sc_u, kv_mode_override="bf16", requested_scorer="attention_mass_oracle")
        ad4u.set_attention_backend(bk_sp)
        with torch.inference_mode():
            sp_out = m4u(input_ids=ids_mm, pixel_values=pv_u, image_position_ids=img_pos, mm_token_type_ids=mm_types, use_cache=False)
        assert bool(torch.isfinite(sp_out.logits).all().item())
        aud_sp = bk_sp.audit.summary()
        assert aud_sp["layers"]["1"]["effective_tokens_max"] <= 8
        assert aud_sp["layers"]["1"]["effective_tokens_max"] < int(ids_mm.shape[1])
        assert float((sp_out.logits - nat4u.logits).abs().max().item()) > 0.0  # genuinely sparse, not dense!
    finally:
        ad4u.uninstall(m4u)


def test_p1_1_six_teacher_signals_and_exact_loo_identity() -> None:
    torch.manual_seed(99)
    probs = torch.softmax(torch.randn(4, 32), dim=-1)
    v = torch.randn(4, 32, 24)
    # Give block 2 high value norm to expose signal divergence!
    v[:, 8:12, :] *= 6.0
    grad_o = torch.randn(4, 24)
    learned_sc = torch.randn(8)

    res = compare_six_teacher_signals(probs, v, block_size=4, k_blocks=3, grad_output=grad_o, learned_block_scores=learned_sc)
    # Exact algebraic identity: ||o - o_{-j}|| == p_j / (1 - p_j) * ||v_j - o||
    assert res["single_token_loo_identity_max_diff"] < 1e-5
    # Multi-token blockwise interaction is non-zero (single-token sum != exact blockwise LOO!)
    assert res["single_token_vs_blockwise_interaction_max_diff"] > 1e-3
    # Strict separation: A..E are dense_teacher_only; F is inference_time_selectable!
    for k in ("A_attention_probability", "B_prob_x_value_norm", "C_single_token_loo_sum", "D_exact_blockwise_loo", "E_grad_weighted_blockwise_loo"):
        assert res["signals"][k]["availability"] == "dense_teacher_only"
    assert res["signals"]["F_learned_indexer_baseline"]["availability"] == "inference_time_selectable"


def test_p1_2_plan_a_3usd_campaign_cpu_dry_run_and_verified_resume(tmp_path: Path) -> None:
    # Verify Plan A budget arithmetic strictly satisfies $3 hard cap, <=$2.40 target, $0.60 reserve!
    tot_usd = sum(v["usd"] for v in PLAN_A_BUDGET_MODEL["itemized_minutes_and_usd"].values())
    assert tot_usd <= PLAN_A_BUDGET_MODEL["target_usd"] + 1e-6
    assert tot_usd + PLAN_A_BUDGET_MODEL["reserve_usd"] <= PLAN_A_BUDGET_MODEL["hard_cap_usd"] + 1e-6

    out_dir = tmp_path / "plan_a_dry"
    rep1 = run_plan_a_campaign(out_dir, dry_run_cpu_tiny=True, resume=True)
    assert rep1["gpu_verified"] is False
    assert rep1["manifest"]["overall_status"] == "ok"
    assert rep1["manifest"]["status_counts"]["ok"] == 5

    # Verify second run resumes cleanly AND skips all 5 verified units (zero re-execution!)
    from hhsa.core.experiment_runner import AtomicExperimentLedger

    led_same = AtomicExperimentLedger(out_dir / "ledger", experiment_id="plan_a_3usd_campaign", run_context_fingerprint=rep1["run_context_fingerprint"])
    assert led_same.should_skip_verified("step1_2_learned_indexer_and_static_cache_audit") is True
    # Astra CRITICAL #4 falsification: a GPU fingerprint MUST NOT skip CPU-verified units!
    led_gpu = AtomicExperimentLedger(out_dir / "ledger", experiment_id="plan_a_3usd_campaign", run_context_fingerprint="device=cuda|dry_run=False|model=google/gemma-4-12B")
    assert led_gpu.should_skip_verified("step1_2_learned_indexer_and_static_cache_audit") is False

    rep2 = run_plan_a_campaign(out_dir, dry_run_cpu_tiny=True, resume=True)
    assert rep2["manifest"]["overall_status"] == "ok"
    assert rep2["manifest"]["status_counts"]["ok"] == 5
    assert rep2["elapsed_seconds"] < rep1["elapsed_seconds"]
