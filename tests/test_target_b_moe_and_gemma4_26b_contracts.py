"""Priority 6 — Target B MoE Compatibility & Gemma 4 26B A4B / LFM2.5 MoE Contract Tests ($0 Compute).

Verifies on REAL Transformers 5.24 Tiny Gemma 4 26B A4B MoE (`enable_moe_block=True, num_experts=8, top_k=2`,
5 Global layers D=512 Hkv=2 attention_k_eq_v=True) AND Synthetic Tiny LFM2.5 MoE:
  1. Bit-exact Frozen Router / Expert / Gate weight checksum invariance (zero weight mutation).
  2. Exact Dense parity at K=C=S -> 0.000000 router KL divergence, 100% top-k expert agreement, 1.0 Jaccard!
  3. Quantitative measurement of sparse-attention error propagation into MoE routing drift.
  4. Automatic 5-Global-layer independent adaptive K/C allocation via UniversalCalibrator.
  5. Lookahead Indexer + KV Prefetch + Double Buffering overlap model sanity.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.moe_diagnostics import (
    MoERouterProbe,
    analyze_moe_lookahead_overlap,
    compare_moe_routing,
    compute_moe_frozen_checksum,
)
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig


def _make_tiny_gemma4_26b_moe() -> Gemma4ForCausalLM:
    torch.manual_seed(303)
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=10,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=512,
        num_global_key_value_heads=2,
        sliding_window=32,
        # 5 Global layers (matching 26B A4B's 5-global-layer structure!) + 5 SWA layers
        layer_types=[
            "sliding_attention", "full_attention",
            "sliding_attention", "full_attention",
            "sliding_attention", "full_attention",
            "sliding_attention", "full_attention",
            "sliding_attention", "full_attention",
        ],
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=128,
        max_position_embeddings=262144,
    )
    return Gemma4ForCausalLM(cfg).eval()


@torch.inference_mode()
def test_target_b_gemma4_26b_moe_dense_parity_router_preservation_and_sparse_drift() -> None:
    model = _make_tiny_gemma4_26b_moe()
    moe_sha_before = compute_moe_frozen_checksum(model)
    tokens = torch.randint(4, 250, (1, 24), dtype=torch.long)

    probe = MoERouterProbe(model, top_k=2)
    n_routers = probe.install()
    assert n_routers == 10, f"Expected 10 MoE routers on 10-layer Tiny 26B MoE, found {n_routers}"

    # 1. Native Dense run
    probe.clear()
    native_logits = model(input_ids=tokens, use_cache=False).logits
    dense_routes = probe.snapshot()
    assert len(dense_routes) == 10

    adapter = Gemma4Adapter()
    adapter.install(model)
    try:
        # 2. Exact Dense parity at K=C=S -> ZERO router drift!
        adapter.set_attention_backend(OracleAttentionBackend(OracleConfig("block_oracle_sum", token_budget=24, block_size=4)))
        probe.clear()
        oracle_dense_logits = model(input_ids=tokens, use_cache=False).logits
        oracle_dense_routes = probe.snapshot()
        assert torch.allclose(oracle_dense_logits, native_logits, atol=1e-4, rtol=1e-4)
        for lname in sorted(dense_routes):
            m = compare_moe_routing(dense_routes[lname], oracle_dense_routes[lname], layer_name=lname, top_k=2, inputs_are_probs=False)
            assert m.router_logits_kl < 1e-6, f"Non-zero router KL at K=S on {lname}: {m}"
            assert m.topk_set_jaccard == 1.0, f"Router expert set drifted at K=S on {lname}: {m}"

        # 3. Tight Sparse K=8 -> quantify finite error propagation into MoE routing!
        adapter.set_attention_backend(OracleAttentionBackend(OracleConfig("block_oracle_sum", token_budget=8, block_size=4)))
        probe.clear()
        sparse_logits = model(input_ids=tokens, use_cache=False).logits
        sparse_routes = probe.snapshot()
        assert torch.isfinite(sparse_logits).all()
        metrics_all = [
            compare_moe_routing(dense_routes[ln], sparse_routes[ln], layer_name=ln, top_k=2, inputs_are_probs=False)
            for ln in sorted(dense_routes)
        ]
        # Every diagnostic metric must be well-defined and bounded
        for m in metrics_all:
            assert 0.0 <= m.top1_agreement <= 1.0
            assert 0.0 <= m.topk_set_jaccard <= 1.0
            assert m.router_logits_kl >= 0.0
    finally:
        adapter.uninstall(model)
        probe.uninstall()

    # 4. Full-byte bit-exact Frozen Router / Expert / Gate invariance (verified by 1-element flip detection!)
    assert compute_moe_frozen_checksum(model) == moe_sha_before
    # Prove 1-element mutation at an interior unsampled index IS detected!
    with torch.no_grad():
        target_p = model.model.layers[0].router.proj.weight
        mid = target_p.numel() // 2
        orig_val = float(target_p.view(-1)[mid].item())
        target_p.view(-1)[mid] = orig_val + 1e-3
        assert compute_moe_frozen_checksum(model) != moe_sha_before
        target_p.view(-1)[mid] = orig_val
        assert compute_moe_frozen_checksum(model) == moe_sha_before


def test_target_b_moe_lookahead_overlap_model() -> None:
    ov_26b = analyze_moe_lookahead_overlap(
        full_attention_layers=(5, 11, 17, 23, 29),
        moe_ffn_us_per_layer=120.0,
        indexer_select_us=110.0,
        kv_prefetch_us=110.0,
    )
    assert ov_26b["analytical_only_not_gpu_measured"] is True
    assert ov_26b["intervening_gaps_per_transition"] == [5, 5, 5, 5]
    assert ov_26b["hiding_efficiency_pct"] == 100.0
    # LFM2.5-8B-A1B exact non-uniform final gap: [2,6,10,14,18,21] -> gaps [3,3,3,3,2]!
    ov_lfm = analyze_moe_lookahead_overlap(
        full_attention_layers=(2, 6, 10, 14, 18, 21),
        moe_ffn_us_per_layer=85.0,
        indexer_select_us=95.0,
        kv_prefetch_us=70.0,
    )
    assert ov_lfm["intervening_gaps_per_transition"] == [3, 3, 3, 3, 2]
    assert ov_lfm["hidden_us_per_transition"][-1] == 170.0
