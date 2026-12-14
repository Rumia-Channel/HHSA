"""Phase 8C Whole-Model Integration & CPU Contract Tests.

Verifies end-to-end model-wide orchestration across:
  - Model-agnostic topologies (Qwen3.5 D=256 separate KV and Gemma 4 D=512 Shared-Projection KV)
  - Adaptive K/C budgets with distinct Leader/Follower K and K_follower <= C_leader
  - Hybrid 2D Block-Sparse Prefill (Dense SDPA vs CSR 2D Sparse with Gemma 4 bidirectional spans)
  - Zero-host-sync Decode across Leader -> Rerank Follower -> Reuse Follower
  - D=512 KIVI Shared-Projection KV + Proportional RoPE (p=0.25) + Split-K (splits=32 provisional std)
  - Invariant static buffer addresses for CUDA Graph capture/replay
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from hhsa.core.phase8c_runtime import (
    Phase8CHolisticRuntime,
    Phase8CModelTopology,
    Phase8CRuntimeConfig,
)
from hhsa.core.superblock_search import SuperBlockConfig
from hhsa.kernels.triton_block_sparse_prefill_2d import TritonPrefill2DConfig


def test_phase8c_gemma4_d512_whole_model_prefill_and_decode_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end Gemma 4 (D=512, k_eq_v=True, p=0.25, splits=32) whole-model contract."""
    torch.manual_seed(801)
    top = Phase8CModelTopology(
        total_layers=16,
        full_attention_layers=(3, 7, 11, 15),
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=512,
        d_idx=64,
        h_idx=4,
        max_seq_len=8192,
        group_size=4,  # 1 group: Leader=3, Followers=7, 11, 15
        attention_k_eq_v=True,
        partial_rotary_factor=0.25,
        rerank_followers=(7, 11),
    )
    assert top.leader_layers == (3,)
    assert top.follower_to_leader == {7: 3, 11: 3, 15: 3}

    cfg = Phase8CRuntimeConfig(
        block_size=4,
        mandatory_sink_blocks=4,
        use_superblock=True,
        use_int8_indexer=True,
        super_block_config=SuperBlockConfig(
            super_block_size=16,
            min_blocks_for_twostage=64,
            coarse_top_m_multiplier=1.0,
            confidence_margin_threshold=0.05,
        ),
        prefill_2d_config=TritonPrefill2DConfig(
            q_block_size=32,
            kv_block_size=32,
            hybrid_dense_threshold=128,
        ),
        d512_bits=8,
        use_triton=False,
    )
    assert cfg.selection_mode == "exact"

    # Distinct Leader/Follower K budgets (K_follower <= C_leader)
    rt = Phase8CHolisticRuntime(
        top,
        cfg,
        explicit_k_overrides={3: 2048, 7: 1024, 11: 1024, 15: 512},
        explicit_c_overrides={3: 4096},
    )
    # A100 provisional standard: H_q=8, K=2048 -> splits=32
    assert rt.d512_num_splits == 32
    ptrs_before = rt.static_data_ptrs()

    # Prefill L=192 (> hybrid_dense_threshold=128 -> CSR 2D Sparse with Gemma 4 bidir span)
    seq_len = 192
    n_blocks = seq_len // cfg.block_size
    k_idx_per_layer: dict[int, torch.Tensor] = {}
    k_norm_w = torch.ones((512,), dtype=torch.float32)

    for lid in top.full_attention_layers:
        q_pf = torch.randn((1, top.num_attention_heads, seq_len, 512))
        p_pf = torch.randn((1, top.num_key_value_heads, seq_len, 512)) * 0.3
        k_blk = torch.randn((rt.max_blocks, top.d_idx)) * 0.05
        k_blk[0:4] = 2.0  # strong sink keys
        k_idx_per_layer[lid] = k_blk

        out_pf, stats_pf = rt.prefill_layer(
            lid,
            q=q_pf,
            k=p_pf,
            v=p_pf,
            k_idx_blocks=k_blk[:n_blocks],
            shared_proj_p=p_pf,
            bidirectional_spans=[(40, 104)],
        )
        assert out_pf.shape == (1, top.num_attention_heads, seq_len, 512)
        assert torch.isfinite(out_pf).all()
        assert stats_pf["mode"] == "sparse_2d_cpu_ref"
        assert stats_pf["dense_matrix_allocated"] is False

    # Decode step with zero host-device sync
    q_dec = torch.randn((1, top.num_attention_heads, 1, 512))
    q_idx = F.normalize(torch.randn((top.h_idx, top.d_idx)), dim=-1)
    w_idx = torch.ones((top.h_idx,))
    q_pos_buf = torch.tensor([seq_len], dtype=torch.int64)

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("Host-device sync (.item/.tolist) forbidden in whole-model decode!")

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "item", _forbid_sync)
        m.setattr(torch.Tensor, "tolist", _forbid_sync)
        outputs = {}
        selections = {}
        for lid in top.full_attention_layers:
            out_d, sel_d = rt.decode_layer(
                lid,
                q=q_dec,
                q_idx=q_idx,
                w_idx=w_idx,
                k_idx_blocks=k_idx_per_layer[lid],
                q_pos_buf=q_pos_buf,
                k_norm_weight=k_norm_w,
            )
            outputs[lid] = out_d
            selections[lid] = sel_d

    assert rt.static_data_ptrs() == ptrs_before
    for lid in top.full_attention_layers:
        assert outputs[lid].shape == (1, top.num_attention_heads, 1, 512)
        assert torch.isfinite(outputs[lid]).all()
        expected_k = rt.resolved_budgets.k_per_layer[lid]
        assert selections[lid].token_slots.shape == (1, 1, expected_k)
        # Sink blocks [0, 1, 2, 3] preserved across Leader, Rerank Followers, and Reuse Follower
        assert selections[lid].sel_block_slots.flatten()[:4].tolist() == [0, 1, 2, 3]


def test_phase8c_qwen35_d256_int8_indexer_whole_model_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end Qwen3.5-style (D=256, GQA, INT8 TC Indexer, separate K/V) contract."""
    torch.manual_seed(802)
    top = Phase8CModelTopology(
        total_layers=32,
        full_attention_layers=(3, 7, 11, 15, 19, 23, 27, 31),
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        d_idx=64,
        h_idx=4,
        max_seq_len=4096,
        group_size=4,  # 2 groups: Leaders=(3, 19)
        attention_k_eq_v=False,
        rerank_followers=(11, 23),
    )
    assert top.leader_layers == (3, 19)
    assert top.follower_to_leader == {7: 3, 11: 3, 15: 3, 23: 19, 27: 19, 31: 19}

    cfg = Phase8CRuntimeConfig(
        block_size=4,
        mandatory_sink_blocks=4,
        use_superblock=False,  # Direct INT8 TC Indexer path for Leaders
        use_int8_indexer=True,
        prefill_2d_config=TritonPrefill2DConfig(hybrid_dense_threshold=512),
        use_triton=False,
    )
    rt = Phase8CHolisticRuntime(top, cfg)
    assert not rt.d512_caches
    ptrs_before = rt.static_data_ptrs()

    seq_len = 96  # <= 512 -> Hybrid Dense SDPA prefill
    n_blocks = seq_len // cfg.block_size
    k_caches: dict[int, torch.Tensor] = {}
    v_caches: dict[int, torch.Tensor] = {}
    k_idx_per_layer: dict[int, torch.Tensor] = {}

    for lid in top.full_attention_layers:
        q_pf = torch.randn((1, top.num_attention_heads, seq_len, 256))
        k_pf = torch.randn((1, top.num_key_value_heads, seq_len, 256))
        v_pf = torch.randn((1, top.num_key_value_heads, seq_len, 256))
        k_full = torch.zeros((1, top.num_key_value_heads, top.max_seq_len, 256))
        v_full = torch.zeros((1, top.num_key_value_heads, top.max_seq_len, 256))
        k_full[:, :, :seq_len, :] = k_pf
        v_full[:, :, :seq_len, :] = v_pf
        k_caches[lid] = k_full
        v_caches[lid] = v_full

        k_blk = torch.randn((rt.max_blocks, top.d_idx)) * 0.1
        k_blk[0:4] = 3.0
        k_idx_per_layer[lid] = k_blk

        out_pf, stats_pf = rt.prefill_layer(
            lid, q=q_pf, k=k_pf, v=v_pf, k_idx_blocks=k_blk[:n_blocks]
        )
        assert out_pf.shape == (1, top.num_attention_heads, seq_len, 256)
        assert stats_pf["mode"] == "dense_sdpa_hybrid"

    q_dec = torch.randn((1, top.num_attention_heads, 1, 256))
    q_idx = F.normalize(torch.randn((top.h_idx, top.d_idx)), dim=-1)
    w_idx = torch.ones((top.h_idx,))
    q_pos_buf = torch.tensor([seq_len], dtype=torch.int64)

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("Host-device sync (.item/.tolist) forbidden!")

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "item", _forbid_sync)
        m.setattr(torch.Tensor, "tolist", _forbid_sync)
        selections = {}
        for lid in top.full_attention_layers:
            out_d, sel_d = rt.decode_layer(
                lid,
                q=q_dec,
                q_idx=q_idx,
                w_idx=w_idx,
                k_idx_blocks=k_idx_per_layer[lid],
                q_pos_buf=q_pos_buf,
                k_cache=k_caches[lid],
                v_cache=v_caches[lid],
            )
            assert out_d.shape == (1, top.num_attention_heads, 1, 256)
            assert torch.isfinite(out_d).all()
            selections[lid] = sel_d

    for lid in top.full_attention_layers:
        assert selections[lid].sel_block_slots.flatten()[:4].tolist() == [0, 1, 2, 3]

    assert rt.static_data_ptrs() == ptrs_before


def test_phase8c_gemma4_real_model_adapter_prefill_and_decode() -> None:
    """Connect Phase8CHolisticRuntime to Gemma4Adapter on a real tiny Gemma4ForConditionalGeneration."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
    from transformers.cache_utils import DynamicCache

    from hhsa.adapters.hybrid import Gemma4Adapter
    from hhsa.core.indexer import IndexerBank, IndexerConfig
    from hhsa.core.phase8c_runtime import Phase8CAdapterBackend
    from hhsa.utils.device import set_seed

    set_seed(42)
    vocab, hidden, num_layers, num_heads, num_kv_heads = 64, 64, 4, 2, 1
    text_cfg = Gemma4TextConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=16,
        global_head_dim=512,
        num_global_key_value_heads=num_kv_heads,
        attention_k_eq_v=False,
        layer_types=["sliding_attention", "full_attention", "full_attention", "full_attention"],
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=vocab,
        max_position_embeddings=1024,
        final_logit_softcapping=30.0,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    cfg_g4 = Gemma4Config(text_config=text_cfg, vision_config=None, audio_config=None, tie_word_embeddings=True)
    model = Gemma4ForConditionalGeneration(cfg_g4).eval()
    model.config.text_config._attn_implementation = "sdpa"
    model.model.language_model.config._attn_implementation = "sdpa"
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = Gemma4Adapter()
    model = adapter.install(model)
    try:
        spec = adapter.get_model_spec(model)
        fa_layers = adapter.full_attention_layers(model)
        assert fa_layers == (1, 2, 3)

        idx_cfg = IndexerConfig(
            num_q_heads=4,
            num_k_heads=1,
            head_dim=32,
            block_size=4,
            rope_theta=float(spec.rope_theta or 1_000_000.0),
        )
        bank = IndexerBank.from_model_spec(spec, idx_cfg, sparse_layers=list(fa_layers)).eval()
        for p in bank.parameters():
            p.requires_grad_(False)
        top = Phase8CModelTopology(
            total_layers=spec.num_layers,
            full_attention_layers=fa_layers,
            num_attention_heads=spec.num_q_heads,
            num_key_value_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            d_idx=idx_cfg.head_dim,
            h_idx=idx_cfg.num_q_heads,
            max_seq_len=256,
            group_size=3,  # Leader=1, Followers=(2, 3)
            attention_k_eq_v=False,
            rerank_followers=(2,),
        )
        rt = Phase8CHolisticRuntime(
            top,
            Phase8CRuntimeConfig(
                block_size=4,
                mandatory_sink_blocks=2,
                use_superblock=True,
                use_int8_indexer=True,
                super_block_config=SuperBlockConfig(super_block_size=4, min_blocks_for_twostage=32),
                prefill_2d_config=TritonPrefill2DConfig(hybrid_dense_threshold=64),
                use_triton=False,
            ),
            explicit_k_overrides={1: 16, 2: 12, 3: 8},
            explicit_c_overrides={1: 32},
        )
        ptrs_before = rt.static_data_ptrs()
        backend = Phase8CAdapterBackend(rt, bank)
        adapter.set_attention_backend(backend)

        prompt_len, decode_steps = 20, 4
        tokens = torch.randint(0, vocab, (1, prompt_len + decode_steps))
        cache = DynamicCache(config=model.config.get_text_config())

        with torch.inference_mode():
            out_pf = model(tokens[:, :prompt_len], cache=cache, use_cache=True, logits_to_keep=1)
            assert torch.isfinite(out_pf.logits).all()
            assert backend.stats["prefill_calls"] == len(fa_layers)
            assert backend.stats["decode_calls"] == 0

            for pos in range(prompt_len, prompt_len + decode_steps):
                out_dec = model(tokens[:, pos : pos + 1], cache=cache, use_cache=True, logits_to_keep=1)
                assert torch.isfinite(out_dec.logits).all()

        assert backend.stats["decode_calls"] == len(fa_layers) * decode_steps
        assert rt.static_data_ptrs() == ptrs_before
    finally:
        adapter.uninstall(model)
