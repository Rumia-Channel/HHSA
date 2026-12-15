"""CPU unit & contract tests for Phase 8B 16K/32K Staged Ablation (`p8b_16k_32k_ablation.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from types import SimpleNamespace

import torch

from hhsa.core.contracts import AttentionInputs
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval.p8b_16k_32k_ablation import (
    DEFAULT_ARM3_STAGE0_CHECKPOINT,
    EXCLUDED_HOST_INAPPLICABLE_FEATURES,
    QWEN35_9B_FULL_ATTN_LAYERS,
    AblationProgressStore,
    Phase8BAblationAttentionBackend,
    build_base_ablation_arms,
    build_indexer_driven_tile_mask_2d,
    resolve_qwen35_adaptive_budgets,
    select_arm7_configuration,
)


def test_base_arms_checkpoint_and_host_exclusions() -> None:
    assert "stage0_L8192_indexer.pt" in DEFAULT_ARM3_STAGE0_CHECKPOINT
    assert "d512_shared_kv" in EXCLUDED_HOST_INAPPLICABLE_FEATURES
    assert "gemma4_bidirectional_spans" in EXCLUDED_HOST_INAPPLICABLE_FEATURES

    arms = build_base_ablation_arms()
    ids = [a.arm_id for a in arms]
    assert ids == [
        "arm0_native_dense",
        "arm1_hhsa_bf16_k1024",
        "arm2_adaptive_kc_k1024",
        "arm3_int8_exact_k1024",
        "arm4_superblock_k1024",
        "arm5_kivi_k8v4_k1024",
        "arm6_sparse_prefill_k1024",
        "arm1_hhsa_bf16_k2048",
    ]
    arm4 = next(a for a in arms if a.arm_id == "arm4_superblock_k1024")
    assert arm4.use_int8_indexer is True
    assert arm4.use_superblock is True
    assert arm4.comparison_base == "arm3_int8_exact_k1024"


def test_arm7_dynamic_selection_is_not_unconditional() -> None:
    # Case 1: K8V4 and Sparse Prefill regress quality or fail to improve TTFT -> NOT adopted
    mock_results = {
        "arm1_hhsa_bf16_k1024": {
            "16384": {"delta_nll_vs_dense": 0.050, "ttft_ms": 1300.0, "tpot_ms": 16.0, "kv_cache_live_mib": 560.0}
        },
        "arm2_adaptive_kc_k1024": {
            "16384": {"delta_nll_vs_dense": 0.045, "ttft_ms": 1300.0, "tpot_ms": 16.0, "kv_cache_live_mib": 560.0}
        },
        "arm3_int8_exact_k1024": {
            "16384": {"delta_nll_vs_dense": 0.051, "ttft_ms": 1300.0, "tpot_ms": 15.8, "kv_cache_live_mib": 560.0}
        },
        "arm4_superblock_k1024": {
            "16384": {"delta_nll_vs_dense": 0.052, "ttft_ms": 1300.0, "tpot_ms": 15.9, "kv_cache_live_mib": 560.0}  # slower than arm3!
        },
        "arm5_kivi_k8v4_k1024": {
            "16384": {"delta_nll_vs_dense": 0.090, "ttft_ms": 1300.0, "tpot_ms": 15.9, "kv_cache_live_mib": 220.0}  # regresses > 0.015!
        },
        "arm6_sparse_prefill_k1024": {
            "16384": {"delta_nll_vs_dense": 0.052, "ttft_ms": 1400.0, "tpot_ms": 16.0, "kv_cache_live_mib": 560.0}  # slower TTFT!
        },
    }
    specs, rationale = select_arm7_configuration(mock_results)
    assert len(specs) == 2
    assert specs[0].arm_id == "arm7_best_k1024"
    assert specs[1].arm_id == "arm7_best_k2048"
    assert specs[0].use_adaptive_kc is True
    assert specs[0].use_int8_indexer is True
    assert specs[0].use_superblock is False
    assert specs[0].kv_quant_mode == "bf16"
    assert specs[0].use_sparse_prefill_2d is False
    assert rationale["kv_quant_k8v4"]["adopted"] is False
    assert rationale["sparse_prefill_2d"]["adopted"] is False


def test_indexer_driven_tile_mask_2d_varies_with_scores() -> None:
    torch.manual_seed(0)
    seq_len = 256
    q_idx = torch.randn(4, seq_len, 128)
    k_blks_a = torch.randn(seq_len // 4, 128)
    k_blks_b = k_blks_a.clone()
    # Boost tile 2 strongly in k_blks_b so top-k tile selection changes deterministically
    k_blks_b[16:24] = q_idx[0, 224:256].mean(dim=0, keepdim=True) * 20.0
    w_idx = torch.ones(4)

    mask_a = build_indexer_driven_tile_mask_2d(
        q_idx, k_blks_a, w_idx, seq_len=seq_len, keep_kv_tiles_per_q_tile=3, sink_tiles=1, local_tiles=1
    )
    mask_b = build_indexer_driven_tile_mask_2d(
        q_idx, k_blks_b, w_idx, seq_len=seq_len, keep_kv_tiles_per_q_tile=3, sink_tiles=1, local_tiles=1
    )
    assert mask_a.shape == (8, 8)
    assert torch.equal(mask_a, torch.tril(mask_a))  # strictly causal
    assert mask_a[-1, 0].item() is True  # sink protected
    assert mask_a[-1, -1].item() is True  # local protected
    assert not torch.equal(mask_a, mask_b)  # driven by actual Indexer scores, not a fixed mask


def test_incremental_persistence_and_resume(tmp_path: Path) -> None:
    store = AblationProgressStore(tmp_path, checkpoint_path=DEFAULT_ARM3_STAGE0_CHECKPOINT)
    store.save_arm_result("arm0_native_dense", 16384, {"mean_nll": 1.80, "delta_nll_vs_dense": 0.0, "tpot_ms": 15.8})
    store.save_arm_result("arm1_hhsa_bf16_k1024", 16384, {"mean_nll": 1.88, "delta_nll_vs_dense": 0.08, "tpot_ms": 16.2})
    store.save_arm_result("arm3_int8_exact_k1024", 16384, {"mean_nll": 1.881, "delta_nll_vs_dense": 0.081, "tpot_ms": 15.9})
    store.save_arm_result("arm4_superblock_k1024", 16384, {"mean_nll": 1.882, "delta_nll_vs_dense": 0.082, "tpot_ms": 15.7})

    # Simulate resume in a fresh store instance
    resumed = AblationProgressStore(tmp_path, checkpoint_path=DEFAULT_ARM3_STAGE0_CHECKPOINT)
    assert resumed.load_existing() == 4
    assert resumed.is_completed("arm0_native_dense", 16384) is True
    assert resumed.is_completed("arm2_adaptive_kc_k1024", 16384) is False

    iso = resumed.compute_isolations()["16384"]
    assert abs(iso["superblock_vs_int8_exact"]["diff_tpot_ms"] - (-0.2)) < 1e-6
    summary = resumed.write_summary()
    text = summary.read_text(encoding="utf-8")
    assert '"formal_gate_passed": false' in text
    assert '"sealed_test_untouched": true' in text


def test_backend_cpu_smoke_all_non_kivi_modes() -> None:
    cfg = IndexerConfig(
        block_size=4, num_q_heads=4, num_k_heads=1, head_dim=32, partial_rotary_factor=0.5
    )
    bank = IndexerBank(
        hidden_size=64, num_layers=32, config=cfg, sparse_layers=QWEN35_9B_FULL_ATTN_LAYERS
    )
    arms = [a for a in build_base_ablation_arms() if not a.is_dense and a.kv_quant_mode == "bf16"][:5]

    for arm in arms:
        budgets = resolve_qwen35_adaptive_budgets(
            k_avg_tokens=32, c_tokens=64, seq_len=128, use_adaptive_kc=arm.use_adaptive_kc
        )
        backend = Phase8BAblationAttentionBackend(
            arm=arm,
            indexer_bank=bank,
            budgets=budgets,
            max_seq_len=140,
            d_idx=32,
            h_idx=4,
            mandatory_sink_blocks=1,
        )
        hidden = torch.randn(1, 64, 64)
        q = torch.randn(1, 8, 64, 32)
        k = torch.randn(1, 2, 64, 32)
        v = torch.randn(1, 2, 64, 32)
        for lid in QWEN35_9B_FULL_ATTN_LAYERS:
            out_pf = backend(
                AttentionInputs(
                    query=q, key=k, value=v,
                    query_positions=torch.arange(64).unsqueeze(0),
                    key_positions=torch.arange(64).unsqueeze(0),
                    valid_mask=torch.ones(1, 64, 64, dtype=torch.bool),
                    scaling=32 ** -0.5,
                    layer_idx=lid,
                    hidden_states=hidden,
                )
            )
            assert out_pf.output.shape == q.shape
            k_dec = torch.randn(1, 2, 65, 32)
            v_dec = torch.randn(1, 2, 65, 32)
            out_dec = backend(
                AttentionInputs(
                    query=q[:, :, :1, :], key=k_dec, value=v_dec,
                    query_positions=torch.tensor([[64]]),
                    key_positions=torch.arange(65).unsqueeze(0),
                    valid_mask=torch.ones(1, 1, 65, dtype=torch.bool),
                    scaling=32 ** -0.5,
                    layer_idx=lid,
                    hidden_states=hidden[:, :1, :],
                )
            )
            assert out_dec.output.shape == (1, 8, 1, 32)


def test_select_ablation_books_and_fixed_host_config() -> None:
    from hhsa.eval.p8b_16k_32k_ablation import _select_ablation_books

    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [1] * len(text)

    docs = [
        {"doc_id": "short", "text": "x" * 10},
        {"doc_id": "long_a", "text": "y" * 200},
        {"doc_id": "long_b", "text": "z" * 250},
    ]
    books = _select_ablation_books(_FakeTok(), docs, min_tokens=100, n_books=2)
    assert [b["doc_id"] for b in books] == ["long_a", "long_b"]
    assert [b["token_count"] for b in books] == [200, 250]
    with pytest.raises(RuntimeError):
        _select_ablation_books(_FakeTok(), docs, min_tokens=1000, n_books=1)


def test_backend_defaults_match_canonical_eval() -> None:
    import inspect

    from hhsa.eval.p8b_16k_32k_ablation import Phase8BAblationAttentionBackend

    sig = inspect.signature(Phase8BAblationAttentionBackend.__init__)
    assert sig.parameters["mandatory_sink_blocks"].default == 1
