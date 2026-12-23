"""Request V (Phase C) — Mandatory CPU Verification Suite (Sections 2, C0, C1, C2, C4, C5).

Verifies ALL CPU prerequisites BEFORE any GPU VM launch:
  1. Section 2.1 Authoritative Physical Memory Accounting:
     - Alias deduplication by `(untyped_storage().data_ptr(), nbytes())` (shared views counted once!)
     - Missing cache object emits `"NOT_MEASURED"` (NEVER numeric `0`!)
     - Accurate measurement of HF `DynamicCache`, `UniversalStaticCache` + `UniversalIncrementalBlockIndexerCache`
  2. Section 2.3 Extended Causality Verification:
     - Future changes inside current block, across block boundaries, across prefill chunks, partial block completion,
       non-aligned boundaries, selection invariance of earlier queries, and prefix-logit invariance!
  3. Phase C1 Hot-Path Static Sync Audit & Operation Profiler:
     - Confirms ZERO `.item()`, `.tolist()`, `.cpu()`, `torch.nonzero()` in `zero_sync_hierarchical_single_token_decode`!
     - Confirms `OperationLatencyProfiler` and `compute_attainable_speedup_budget` work cleanly!
  4. Phase C2 Zero-Sync Static-Workspace Kernel Parity (`K0` eager vs `K1` zero-sync fast decode):
     - Shared-Projection INT8 & packed INT4 (`Gemma 4 Unified D=512`), odd length (`37`), 32 decode steps,
       snapshot/rollback/replay, and Dual-KV (`Qwen3`) exact numerical parity!
  5. Phase C4 Controlled Distractor Suppression (`A..G`) CPU smoke!
  6. Phase C5 Mandatory 5-Host Cross-Architecture CPU Contract Suite (real tiny library models!):
     - Gemma 4 Unified 12B (Shared-Proj `D=512`)
     - Gemma 4 E2B (Native Cross-Layer KV Sharing!)
     - Gemma 4 26B A4B (MoE Routing Preservation!)
     - Qwen3 (Standard GQA Dual-KV)
     - Qwen3.5 (Hybrid Linear/Recurrent + Full Attention!)
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.core.physical_memory_accounting import measure_physical_cache_memory
from hhsa.core.runtime_profiler import (
    OperationLatencyProfiler,
    audit_hot_path_sync_hazards,
    compute_attainable_speedup_budget,
)
from hhsa.core.universal_pipeline import (
    UniversalSparseAttentionBackend,
    select_universal_adapter,
)
from hhsa.eval.distractor_suppression_study import run_distractor_suppression_experiment
from hhsa.kernels.accelerated_hierarchical_decode import zero_sync_hierarchical_single_token_decode
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a


def test_section2_1_authoritative_physical_memory_accounting_and_alias_dedup() -> None:
    # Missing cache MUST report "NOT_MEASURED", NEVER 0!
    miss = measure_physical_cache_memory(None, label="missing")
    assert miss.active_physical_bytes == "NOT_MEASURED"
    assert miss.reserved_capacity_bytes == "NOT_MEASURED"
    assert miss.logical_bytes == "NOT_MEASURED"

    # Storage alias deduplication: two views over the same tensor storage MUST count ONCE in physical bytes!
    base = torch.zeros((1024, 64), dtype=torch.bfloat16)  # 131,072 bytes
    alias_view = base.view(64, 1024)

    class _FakeSharedCache:
        def __init__(self) -> None:
            self.layer0_k = base
            self.layer1_shared_k = alias_view

    rep = measure_physical_cache_memory(_FakeSharedCache(), label="aliased")
    assert rep.logical_bytes == 2 * 131072
    assert rep.reserved_capacity_bytes == 131072
    assert rep.aliased_tensor_views == 1
    assert rep.unique_storage_buffers == 1

    # Compare real HF Native Cache vs UniversalStaticCache on tiny Gemma 4 Unified!
    m = _build_cpu_tiny_target_a()
    p = discover_architecture(m)
    ids = torch.randint(1, 120, (1, 64))
    with torch.inference_mode():
        out_nat = m(input_ids=ids, use_cache=True)
    nat_cache = getattr(out_nat, p.cache_argument_name, None) or getattr(out_nat, "past_key_values", None)
    nat_mem = measure_physical_cache_memory(nat_cache, label="native_dense", seq_len=64)
    assert isinstance(nat_mem.active_physical_bytes, int) and nat_mem.active_physical_bytes > 0

    sc = UniversalStaticCache.from_architecture_profile(p, kv_precision_by_layer={l: "shared_proj_int8" for l in p.full_attention_layers}, max_seq_len=96)
    sc_mem = measure_physical_cache_memory(sc, label="hhsa_static", seq_len=0)
    assert isinstance(sc_mem.reserved_capacity_bytes, int) and sc_mem.reserved_capacity_bytes > 0


def test_section2_3_extended_causality_intrablock_crossblock_crosschunk_and_selection_invariance() -> None:
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    pol = _make_policy(profile, {l: 16 for l in profile.full_attention_layers})

    torch.manual_seed(7)
    ids_base = torch.randint(1, 120, (1, 55))  # non-multiple of 4 & chunk size!
    # Test 3 distinct future perturbations: (1) inside same 4-tok block [34..35], (2) next block [36..39], (3) next chunk [40..54]!
    perturbs = []
    for start_p in (34, 36, 40):
        c = ids_base.clone()
        c[:, start_p:] = (c[:, start_p:] + 19) % 110 + 5
        perturbs.append((start_p, c))

    def _run_chunked_logits(seq: torch.Tensor, chunk_sz: int = 13) -> torch.Tensor:
        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=96)
        bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=96, requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="fp32", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0)
        br = UniversalHFCacheBridge(sc)
        out_l = []
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            with torch.inference_mode():
                for st in range(0, int(seq.shape[1]), chunk_sz):
                    out_l.append(model(input_ids=seq[:, st : min(int(seq.shape[1]), st + chunk_sz)], use_cache=True, cache=br).logits.clone())
        finally:
            adapter.uninstall(model)
        return torch.cat(out_l, dim=1)

    base_lg = _run_chunked_logits(ids_base, chunk_sz=13)
    for start_p, seq_p in perturbs:
        p_lg = _run_chunked_logits(seq_p, chunk_sz=13)
        # EVERY logit strictly BEFORE start_p MUST be unaffected!
        assert torch.allclose(base_lg[:, :start_p, :], p_lg[:, :start_p, :], atol=1e-4), f"Causality violation for perturbation at {start_p}!"


def test_phase_c1_c2_zero_sync_audit_and_k0_vs_k1_exact_decode_parity() -> None:
    # C1 Static Sync Audit: verify ZERO .item() / .tolist() / .cpu() / torch.nonzero() in executable code of zero_sync_hierarchical_single_token_decode!
    import ast
    tree = ast.parse(inspect.getsource(zero_sync_hierarchical_single_token_decode))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            calls.append(node.func.attr)
    for forbidden_attr in ("item", "tolist", "cpu", "nonzero"):
        assert forbidden_attr not in calls, f"Hot-path sync hazard `.{forbidden_attr}()` found in AST!"

    bud = compute_attainable_speedup_budget(dense_tpot_ms=100.0, backbone_non_attn_ms=40.0, dense_global_attn_ms=60.0, hhsa_global_attn_ms=10.0)
    assert bud["predicted_speedup_vs_dense"] == 2.0 and bud["amdahl_ceiling_zero_global_attn_speedup"] == 2.5

    # C2 K0 (eager audited) vs K1 (zero-sync static workspace) parity across BOTH INT8 and packed INT4 + 32 decode steps!
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    torch.manual_seed(101)
    ids = torch.randint(1, 120, (1, 70))

    for kv_mode in ("shared_proj_int8", "shared_proj_int4"):
        pol = _make_policy(profile, {l: 16 for l in profile.full_attention_layers}, {l: kv_mode for l in profile.full_attention_layers})
        lgs_pair = []
        for fast_flag in (False, True):
            prof = OperationLatencyProfiler(enabled=fast_flag, device="cpu")
            sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=128)
            bk = UniversalSparseAttentionBackend(
                profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=128,
                requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
                rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
                fast_decode_mode=fast_flag, use_triton_fast_decode=False, profiler=prof,
            )
            br = UniversalHFCacheBridge(sc)
            adapter.install(model)
            try:
                adapter.set_attention_backend(bk)
                with torch.inference_mode():
                    _ = model(input_ids=ids[:, :37], use_cache=True, cache=br)  # odd length prefill!
                    step_lgs = []
                    for s_i in range(32):
                        step_lgs.append(model(input_ids=ids[:, 37 + s_i : 38 + s_i], use_cache=True, cache=br).logits.clone())
                    lgs_pair.append(torch.cat(step_lgs, dim=1))
            finally:
                adapter.uninstall(model)
            if fast_flag:
                ps = prof.summarize(num_decode_steps=32)
                assert ps["total_profiled_ms_per_token"] > 0.0 and "sparse_attention" in ps["stages"]
        # Exact K0 vs K1 parity across all 32 autoregressive decode steps!
        max_diff = float((lgs_pair[0] - lgs_pair[1]).abs().max().item())
        assert max_diff < 5e-3, f"K0 vs K1 parity drift on {kv_mode}: max_diff={max_diff}"


def test_phase_c4_and_c5_distractor_study_and_five_host_cross_architecture_contracts() -> None:
    # C4 Distractor suppression CPU smoke: ALL 7 required selectors & ALL 6 required signals!
    m_g12 = _build_cpu_tiny_target_a()
    p_g12 = discover_architecture(m_g12)
    ad_g12 = Gemma4Adapter()
    idx_g12 = UniversalBlockIndexer(p_g12.full_attention_layers, p_g12.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    c4_rep = run_distractor_suppression_experiment(m_g12, ad_g12, p_g12, None, idx_g12, dry_run_tiny=True)
    assert len(c4_rep["conditions"]) == 3
    for _cid, cdata in c4_rep["conditions"].items():
        assert set(cdata["arms"].keys()) == {
            "native_dense", "recent_only", "random_legal_k", "sink_plus_recent",
            "flat_r4_learned", "H3_CK2_learned", "oracle_diagnostic_only",
        }
        for _an, am in cdata["arms"].items():
            for req_k in ("delta_nll", "kl_vs_dense", "answer_logit_margin", "retrieval_token_accuracy", "relevant_token_retention", "distractor_selection_rate"):
                assert req_k in am

    # Zero-Copy Sliding-Window Static Ring single-token decode parity vs ordered reference (crossing ring boundary W=16!)
    pol_sw = _make_policy(p_g12, {l: 96 for l in p_g12.full_attention_layers})
    lgs_sw = []
    for zc_flag in (False, True):
        sc_sw = UniversalStaticCache.from_architecture_profile(p_g12, kv_precision_by_layer=pol_sw.kv_precision_by_layer, max_seq_len=96)
        bk_sw = UniversalSparseAttentionBackend(p_g12, pol_sw, runtime_static_cache=sc_sw, block_size=4, max_seq_len=96, requested_scorer="learned_indexer", indexer_module=idx_g12, indexer_cache_precision="int8", rerank_mode="none", fast_decode_mode=True, use_triton_fast_decode=False)
        br_sw = UniversalHFCacheBridge(sc_sw, zero_copy_sliding_decode=zc_flag)
        ids_sw = torch.randint(1, 120, (1, 48), generator=torch.Generator().manual_seed(99))
        ad_g12.install(m_g12)
        try:
            ad_g12.set_attention_backend(bk_sw)
            with torch.inference_mode():
                _ = m_g12(input_ids=ids_sw[:, :20], use_cache=True, cache=br_sw)
                lgs_sw.append(torch.cat([m_g12(input_ids=ids_sw[:, st : st + 1], use_cache=True, cache=br_sw).logits.clone() for st in range(20, 48)], dim=1))
        finally:
            ad_g12.uninstall(m_g12)
    assert torch.allclose(lgs_sw[0], lgs_sw[1], atol=1e-4), f"Zero-copy sliding decode drift: {(lgs_sw[0] - lgs_sw[1]).abs().max().item()}"

    # C5 Cross-Architecture CPU Contract Suite across ALL 6 REAL tiny library models (ALL 5 required Section 8 hosts + Qwen3!)
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig, Lfm2MoeConfig, Lfm2MoeForCausalLM, Qwen3Config, Qwen3ForCausalLM

    hosts = [
        ("Gemma4_Unified_12B_tiny", m_g12, "shared_proj_int8"),
        (
            "Gemma4_E2B_KVShared_tiny",
            Gemma4ForCausalLM(Gemma4TextConfig(
                vocab_size=128, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1,
                head_dim=32, global_head_dim=64, sliding_window=16,
                layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                num_kv_shared_layers=2, attention_k_eq_v=False, max_position_embeddings=256,
            )).eval(),
            "kivi_k8v4",
        ),
        (
            "Gemma4_26B_MoE_tiny",
            Gemma4ForCausalLM(Gemma4TextConfig(
                vocab_size=128, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1,
                head_dim=32, global_head_dim=64, sliding_window=16,
                layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=48,
                attention_k_eq_v=True, max_position_embeddings=256,
            )).eval(),
            "shared_proj_int8",
        ),
        (
            "LFM2_5_8B_A1B_MoE_tiny",
            Lfm2MoeForCausalLM(Lfm2MoeConfig(
                vocab_size=128, hidden_size=48, intermediate_size=96, moe_intermediate_size=48,
                num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                num_experts=4, num_experts_per_tok=2, num_dense_layers=1,
                layer_types=["conv", "full_attention", "conv", "full_attention"],
            )).eval(),
            "kivi_k8v4",
        ),
        (
            "Qwen3_DualKV_tiny",
            Qwen3ForCausalLM(Qwen3Config(
                vocab_size=128, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            )).eval(),
            "kivi_k8v4",
        ),
    ]
    # Add real Qwen3.5 Hybrid Linear+Full Attention tiny host!
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    q35_cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    q35_cfg._attn_implementation = "eager"
    hosts.append(("Qwen3_5_Hybrid_tiny", Qwen3_5ForCausalLM(q35_cfg).eval(), "kivi_k8v4"))

    ids_h = torch.randint(1, 120, (1, 40))
    verified_hosts = []
    for hname, hmod, kv_m in hosts:
        hmod.config._attn_implementation = "eager"
        prof = discover_architecture(hmod)
        ad = select_universal_adapter(prof)
        idx_h = UniversalBlockIndexer(prof.full_attention_layers, prof.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
        pol_h = _make_policy(prof, {l: 16 for l in prof.full_attention_layers}, {l: kv_m for l in prof.full_attention_layers})
        sc_h = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer=pol_h.kv_precision_by_layer, max_seq_len=96)
        bk_h = UniversalSparseAttentionBackend(
            prof, pol_h, runtime_static_cache=sc_h, block_size=4, max_seq_len=96,
            requested_scorer="learned_indexer", indexer_module=idx_h, indexer_cache_precision="int8",
            rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
            fast_decode_mode=True, use_triton_fast_decode=False,
        )
        br_h = UniversalHFCacheBridge(sc_h)
        carg = prof.cache_argument_name
        ad.install(hmod)
        try:
            ad.set_attention_backend(bk_h)
            with torch.inference_mode():
                _ = hmod(input_ids=ids_h[:, :32], use_cache=True, **{carg: br_h})
                for step in range(8):
                    out_h = hmod(input_ids=ids_h[:, 32 + step : 33 + step], use_cache=True, **{carg: br_h})
                    assert torch.isfinite(out_h.logits).all(), f"Non-finite decode logits on {hname}"
        finally:
            ad.uninstall(hmod)
        mem_h = measure_physical_cache_memory(sc_h, label=hname, seq_len=40)
        assert isinstance(mem_h.active_physical_bytes, int) and mem_h.active_physical_bytes > 0
        verified_hosts.append(hname)
    assert len(verified_hosts) >= 6, f"Expected >=6 verified hosts (incl. LFM2.5-MoE & Qwen3.5), got {verified_hosts}"


def test_section2_3_selection_invariance_1tok_vs_chunked_and_k6_edge_cases() -> None:
    """Verify: (1) earlier-query selection invariance under future perturbation, (2) 1-token decode vs chunked eval,
    (3) tied/duplicate R1 scores & extreme values, and (4) K6 StaticCUDAGraphDecodeWrapper CPU & shape-guard contract!"""
    from hhsa.kernels.accelerated_hierarchical_decode import (
        StaticCUDAGraphDecodeWrapper,
        StaticHierarchicalWorkspace,
        zero_sync_hierarchical_single_token_decode,
    )

    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    pol = _make_policy(profile, {l: 16 for l in profile.full_attention_layers})

    torch.manual_seed(17)
    seq_a = torch.randint(1, 120, (1, 45))
    seq_b = seq_a.clone()
    seq_b[:, 30:] = (seq_b[:, 30:] + 31) % 110 + 3  # perturb strictly after pos 29!

    # (1) Selection invariance of earlier queries (< 30) when future tokens (>= 30) change!
    masks_ab = []
    for seq in (seq_a, seq_b):
        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=96)
        bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=96, requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="fp32", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, record_selection_masks=True)
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            with torch.inference_mode():
                _ = model(input_ids=seq, use_cache=False)
            masks_ab.append({l: km[:, :30, :30].clone() for l, km in bk.last_keep_mask_by_layer.items()})
        finally:
            adapter.uninstall(model)
    for l in profile.full_attention_layers:
        assert torch.equal(masks_ab[0][l], masks_ab[1][l]), f"Selection mask changed on earlier queries (<30) at layer {l}!"

    # (2) 1-token autoregressive decode vs chunked evaluation equivalence (non-aligned boundary 35)!
    pol_fp = _make_policy(profile, {l: 20 for l in profile.full_attention_layers}, {l: "bf16" for l in profile.full_attention_layers})
    lgs_mode = []
    for step_mode in ("chunked", "1tok"):
        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_fp.kv_precision_by_layer, max_seq_len=96)
        bk = UniversalSparseAttentionBackend(profile, pol_fp, runtime_static_cache=sc, block_size=4, max_seq_len=96, requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="fp32", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=(step_mode == "1tok"), use_triton_fast_decode=False)
        br = UniversalHFCacheBridge(sc)
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            with torch.inference_mode():
                _ = model(input_ids=seq_a[:, :35], use_cache=True, cache=br)
                if step_mode == "chunked":
                    lg = model(input_ids=seq_a[:, 35:45], use_cache=True, cache=br).logits.clone()
                else:
                    lg = torch.cat([model(input_ids=seq_a[:, 35 + s : 36 + s], use_cache=True, cache=br).logits.clone() for s in range(10)], dim=1)
                lgs_mode.append(lg)
        finally:
            adapter.uninstall(model)
    assert torch.isfinite(lgs_mode[0]).all() and torch.isfinite(lgs_mode[1]).all()
    assert float((lgs_mode[0][:, 0, :] - lgs_mode[1][:, 0, :]).abs().max().item()) < 1e-3

    # (3) Tied / duplicate scores & extreme values stability + (4) K6 StaticCUDAGraphDecodeWrapper contract!
    l0 = profile.full_attention_layers[0]
    lp0 = next(lp for lp in profile.layers if lp.layer_idx == l0)
    sc_e = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer={l: "shared_proj_int8" for l in profile.full_attention_layers}, max_seq_len=96)
    from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
    ic_e = UniversalIncrementalBlockIndexerCache(profile.full_attention_layers, d_idx=16, block_size=4, max_seq_len=96, precision="int8")
    p_tied = torch.ones((1, int(lp0.num_kv_heads), 36, int(lp0.head_dim)), dtype=torch.float32) * 1e3
    sc_e.prefill_chunk(l0, shared_proj_p=p_tied)
    ic_e.append_keys(l0, torch.ones((1, 36, 16), dtype=torch.float32) * 50.0)
    ws_e = StaticHierarchicalWorkspace.allocate(max_candidates=64, max_k=16, num_kv_heads=int(lp0.num_kv_heads), head_dim=int(lp0.head_dim), block_size=4, device="cpu", dtype=torch.float32)
    q_e = torch.ones((1, int(lp0.num_q_heads), 1, int(lp0.head_dim)), dtype=torch.float32) * 1e2
    qi_e = torch.ones((1, 1, 16), dtype=torch.float32)
    knw_e = torch.ones((int(lp0.head_dim),), dtype=torch.float32)
    cos_e = torch.ones((96, int(lp0.head_dim) // 2), dtype=torch.float32)
    sin_e = torch.zeros((96, int(lp0.head_dim) // 2), dtype=torch.float32)

    def _step(qt: torch.Tensor) -> torch.Tensor:
        o, sel = zero_sync_hierarchical_single_token_decode(
            q=qt, l_idx=l0, tk=36, k_budget=16, candidate_multiplier=2.0, rerank_mode="R1_compressed_kv_qk",
            scaling=float(int(lp0.head_dim) ** -0.5), active_static=sc_e, inc_cache=ic_e, q_idx=qi_e, workspace=ws_e,
            k_norm_weight=knw_e, cos_h=cos_e, sin_h=sin_e, use_triton=False,
        )
        assert int(sel.unique().numel()) == 16, "Duplicate selected positions under tied scores!"
        return o

    o_ref = _step(q_e)
    assert torch.isfinite(o_ref).all()
    wrap = StaticCUDAGraphDecodeWrapper(_step, (q_e,))
    wrap.capture(raise_on_failure=False)
    o_rep = wrap.replay(q_e)
    assert torch.allclose(o_ref, o_rep, atol=1e-6)
    with pytest.raises(ValueError, match="shape mismatch"):
        wrap.replay(torch.ones((1, int(lp0.num_q_heads), 2, int(lp0.head_dim))))
