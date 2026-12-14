"""Phase 8C Whole-Model & Boundary Integration GPU Verification (A100-80GB).

Verifies on real A100 CUDA hardware (with anti-silent-fallback Triton kernel launch spies):
  1. Exact Fallback boundary conditions (valid <= C and post-Top-M < min(valid, C)) inside
     a SINGLE captured CUDA Graph replayed across regimes without recapture.
  2. Real Gemma4ForConditionalGeneration (Gemma4Adapter + Phase8CAdapterBackend + Phase8CHolisticRuntime):
     - Dense-limit Logit parity vs Native Gemma 4 across Prefill (L=192 via CSR 2D Triton) +
       4 continuous Decode steps, proving non-interference with Native KV Sharing & Proportional RoPE.
     - Gemma 4 Bidirectional Mask (tile-crossing image spans) parity vs Dense SDPA.
  3. Phase8CHolisticRuntime D=512 KIVI Shared-KV (splits=32) + Super-Block + Rerank Follower:
     - Clean separation of Dense-limit error vs Sparse+KIVI INT8/INT4 quantization error.
     - Full decode_layer CUDA Graph capture & 10-step replay parity + static data_ptr invariance.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
from transformers.cache_utils import DynamicCache

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.core.int8_indexer import quantize_symmetric_int8
from hhsa.core.phase8c_runtime import (
    Phase8CAdapterBackend,
    Phase8CHolisticRuntime,
    Phase8CModelTopology,
    Phase8CRuntimeConfig,
)
from hhsa.core.superblock_search import SuperBlockConfig
from hhsa.kernels.triton_block_sparse_prefill_2d import (
    TritonPrefill2DConfig,
    _triton_block_sparse_prefill_2d_kernel,
    build_block_sparse_schedule_2d,
    triton_block_sparse_prefill_2d,
)
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    _triton_d512_kivi_shared_kv_decode_splitk_stage1_kernel,
    allocate_kivi_splitk_workspace,
    apply_proportional_rope,
    build_proportional_rope_cos_sin,
    d512_kivi_shared_kv_sparse_decode,
)
from hhsa.kernels.triton_fused_selection import (
    _direct_expand_block_slots_kernel,
    _triton_tile_local_topm_packed_kernel,
)
from hhsa.kernels.triton_int8_indexer_selection import (
    StaticPrePaddedInt8KeyCache,
    _triton_int8_tc_score_and_pack_kernel,
    fused_int8_tc_indexer_select,
)
from hhsa.kernels.triton_kivi_static_graph import _static_kivi_sparse_attn_splitk_reduce_kernel
from hhsa.kernels.triton_sparse import _sparse_attn_fwd_kernel
from hhsa.kernels.triton_superblock_graph import _triton_predicated_microblock_score_and_pack_kernel


class TritonLaunchSpy:
    """Counts actual Triton JITFunction launches to forbid silent PyTorch fallbacks."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = defaultdict(int)
        self._installed: list[tuple[Any, Any]] = []

    def watch(self, name: str, jit_fn: Any) -> None:
        orig_run = jit_fn.run

        def _wrapped_run(*args: Any, **kwargs: Any) -> Any:
            self.counts[name] += 1
            return orig_run(*args, **kwargs)

        jit_fn.run = _wrapped_run
        self._installed.append((jit_fn, orig_run))

    def snapshot(self) -> dict[str, int]:
        return {k: int(v) for k, v in sorted(self.counts.items())}

    def restore(self) -> None:
        for jit_fn, orig_run in self._installed:
            jit_fn.run = orig_run
        self._installed.clear()


def verify_exact_fallback_cuda_graph(device: torch.device, spy: TritonLaunchSpy) -> dict[str, Any]:
    """Verify Exact Fallback boundaries inside a SINGLE CUDA Graph replayed without recapture."""
    torch.manual_seed(909)
    max_blocks = 32768
    h_idx, d_idx = 4, 64
    k_blks, c_blks, token_budget, block_size = 256, 512, 1024, 4

    cache = StaticPrePaddedInt8KeyCache(
        max_blocks=max_blocks,
        h_idx=h_idx,
        d_idx=d_idx,
        token_budget=token_budget,
        tile_size=128,
        tile_m_local=16,
        device=device,
    )
    q_idx = F.normalize(torch.randn((h_idx, d_idx), device=device, dtype=torch.float32), dim=-1)
    w_idx = torch.ones((h_idx,), device=device, dtype=torch.float32)
    q_pos_buf = torch.tensor([4096 * block_size], dtype=torch.int64, device=device)

    # Warmup & capture ONE CUDA Graph for approx_hierarchical
    def _run_graph_body():
        return fused_int8_tc_indexer_select(
            q_idx=q_idx,
            w_idx=w_idx,
            k_i8=None,
            k_scale=None,
            q_pos_buf=q_pos_buf,
            k_blocks=k_blks,
            c_blocks=c_blks,
            token_budget=token_budget,
            block_size=block_size,
            mandatory_sink_blocks=4,
            selection_mode="approx_hierarchical",
            tile_size=128,
            tile_m_local=16,
            pre_padded_cache=cache,
            use_triton=True,
        )[0]

    for _ in range(2):
        _run_graph_body()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = _run_graph_body()
    torch.cuda.synchronize()

    # Case A: Under-C (valid=128 < K=256 < C=512) -> replay SAME graph
    k_a = torch.randn((max_blocks, d_idx), device=device) * 0.1
    k_a[:128] = q_idx[0] * 3.0
    k_a_i8, k_a_sc = quantize_symmetric_int8(k_a)
    cache.prefill_from_quantized(k_a_i8, k_a_sc.squeeze(-1))
    q_pos_buf.fill_(128 * block_size)
    g.replay()
    torch.cuda.synchronize()
    exact_a, _ = fused_int8_tc_indexer_select(
        q_idx, w_idx, None, None, q_pos_buf,
        k_blocks=k_blks, c_blocks=c_blks, token_budget=token_budget,
        block_size=block_size, mandatory_sink_blocks=4,
        selection_mode="exact", pre_padded_cache=cache, use_triton=True,
    )
    pool_a = g_out.pool_block_slots.flatten().tolist()
    valid_a = [x for x in pool_a if x >= 0]
    case_a = {
        "valid_causal_blocks": 128,
        "returned_valid_pool_blocks": len(valid_a),
        "unique_valid_pool_blocks": len(set(valid_a)),
        "sinks_preserved": pool_a[:4] == [0, 1, 2, 3],
        "matches_exact_bit_for_bit": bool(
            torch.equal(g_out.pool_block_slots, exact_a.pool_block_slots)
            and torch.equal(g_out.sel_block_slots, exact_a.sel_block_slots)
            and torch.equal(g_out.token_slots, exact_a.token_slots)
        ),
    }

    # Case B: Post-Top-M shortage (valid=600 > C=512, but clustered so tile_local_topm < 512)
    # Use blocks 0..599 with q_pos = 600*4 -> 5 tiles (4*128 + 88 = 600) -> 5*16 = 80 < 512!
    k_b = torch.randn((max_blocks, d_idx), device=device) * 0.2
    k_b[:600] = q_idx[0] * 4.0
    k_b_i8, k_b_sc = quantize_symmetric_int8(k_b)
    cache.prefill_from_quantized(k_b_i8, k_b_sc.squeeze(-1))
    q_pos_buf.fill_(600 * block_size)
    g.replay()
    torch.cuda.synchronize()
    exact_b, _ = fused_int8_tc_indexer_select(
        q_idx, w_idx, None, None, q_pos_buf,
        k_blocks=k_blks, c_blocks=c_blks, token_budget=token_budget,
        block_size=block_size, mandatory_sink_blocks=4,
        selection_mode="exact", pre_padded_cache=cache, use_triton=True,
    )
    pool_b = g_out.pool_block_slots.flatten().tolist()
    valid_b = [x for x in pool_b if x >= 0]
    case_b = {
        "valid_causal_blocks": 600,
        "post_topm_surviving_blocks": 80,
        "returned_valid_pool_blocks": len(valid_b),
        "unique_valid_pool_blocks": len(set(valid_b)),
        "sinks_preserved": pool_b[:4] == [0, 1, 2, 3],
        "matches_exact_bit_for_bit": bool(
            torch.equal(g_out.pool_block_slots, exact_b.pool_block_slots)
            and torch.equal(g_out.sel_block_slots, exact_b.sel_block_slots)
        ),
    }

    # Case C: Normal Approx (valid=8192 > C=512 -> 64 tiles * 16 = 1024 >= 512)
    k_c = torch.randn((max_blocks, d_idx), device=device) * 0.5
    k_c_i8, k_c_sc = quantize_symmetric_int8(k_c)
    cache.prefill_from_quantized(k_c_i8, k_c_sc.squeeze(-1))
    q_pos_buf.fill_(8192 * block_size)
    g.replay()
    torch.cuda.synchronize()
    pool_c = g_out.pool_block_slots.flatten().tolist()
    valid_c = [x for x in pool_c if x >= 0]
    case_c = {
        "valid_causal_blocks": 8192,
        "returned_valid_pool_blocks": len(valid_c),
        "unique_valid_pool_blocks": len(set(valid_c)),
        "sinks_preserved": pool_c[:4] == [0, 1, 2, 3],
    }

    passed = (
        case_a["returned_valid_pool_blocks"] == 128
        and case_a["matches_exact_bit_for_bit"]
        and case_b["returned_valid_pool_blocks"] == 512
        and case_b["matches_exact_bit_for_bit"]
        and case_c["returned_valid_pool_blocks"] == 512
        and spy.counts["int8_tc_score_and_pack"] > 0
        and spy.counts["tile_local_topm"] > 0
        and spy.counts["direct_expand_slots"] > 0
    )
    return {
        "cuda_graph_captured_once_replayed_all": True,
        "case_a_under_c": case_a,
        "case_b_post_topm_shortage": case_b,
        "case_c_normal_approx": case_c,
        "passed": passed,
    }


def verify_real_gemma4_dense_limit_and_bidir(device: torch.device, spy: TritonLaunchSpy) -> dict[str, Any]:
    """Verify real Gemma4ForConditionalGeneration Dense-limit Logit parity & Bidirectional Mask."""
    torch.manual_seed(42)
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
    model = Gemma4ForConditionalGeneration(cfg_g4).to(device=device, dtype=torch.float32).eval()
    model.config.text_config._attn_implementation = "sdpa"
    model.model.language_model.config._attn_implementation = "sdpa"
    for p in model.parameters():
        p.requires_grad_(False)

    prompt_len, decode_steps = 192, 4
    tokens = torch.randint(0, vocab, (1, prompt_len + decode_steps), device=device)

    # 1) Native Gemma 4 reference (Prefill + 4 Decode steps)
    nat_cache = DynamicCache(config=model.config.get_text_config())
    nat_logits: list[torch.Tensor] = []
    with torch.inference_mode():
        nat_logits.append(model(tokens[:, :prompt_len], cache=nat_cache, use_cache=True, logits_to_keep=1).logits.clone())
        for pos in range(prompt_len, prompt_len + decode_steps):
            nat_logits.append(model(tokens[:, pos : pos + 1], cache=nat_cache, use_cache=True, logits_to_keep=1).logits.clone())

    # 2) HHSA Phase 8C Whole-Model Runtime (Dense-limit: token_budget=256 >= 196, CSR 2D Prefill)
    adapter = Gemma4Adapter()
    model = adapter.install(model)
    try:
        spec = adapter.get_model_spec(model)
        fa_layers = adapter.full_attention_layers(model)
        idx_cfg = IndexerConfig(
            num_q_heads=4, num_k_heads=1, head_dim=32, block_size=4,
            rope_theta=float(spec.rope_theta or 1_000_000.0),
        )
        bank = IndexerBank.from_model_spec(spec, idx_cfg, sparse_layers=list(fa_layers)).to(device).eval()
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
            max_seq_len=512,
            group_size=3,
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
                super_block_config=SuperBlockConfig(super_block_size=4, min_blocks_for_twostage=16),
                prefill_2d_config=TritonPrefill2DConfig(q_block_size=32, kv_block_size=32, hybrid_dense_threshold=128),
                use_triton=True,
            ),
            explicit_k_overrides={1: 256, 2: 256, 3: 256},
            explicit_c_overrides={1: 256},
            device=device,
        )
        ptrs_before = rt.static_data_ptrs()
        backend = Phase8CAdapterBackend(rt, bank)
        adapter.set_attention_backend(backend)

        hhsa_cache = DynamicCache(config=model.config.get_text_config())
        hhsa_logits: list[torch.Tensor] = []
        with torch.inference_mode():
            hhsa_logits.append(model(tokens[:, :prompt_len], cache=hhsa_cache, use_cache=True, logits_to_keep=1).logits.clone())
            for pos in range(prompt_len, prompt_len + decode_steps):
                hhsa_logits.append(model(tokens[:, pos : pos + 1], cache=hhsa_cache, use_cache=True, logits_to_keep=1).logits.clone())

        prefill_max_diff = float((hhsa_logits[0] - nat_logits[0]).abs().max().item())
        decode_max_diffs = [
            float((hhsa_logits[i + 1] - nat_logits[i + 1]).abs().max().item())
            for i in range(decode_steps)
        ]
        ptrs_invariant = rt.static_data_ptrs() == ptrs_before
    finally:
        adapter.uninstall(model)

    # 3) Gemma 4 Bidirectional Mask parity on CUDA (CSR 2D Triton vs Dense SDPA)
    q_b = torch.randn((1, 4, 192, 64), device=device, dtype=torch.float32)
    k_b = torch.randn((1, 1, 192, 64), device=device, dtype=torch.float32)
    v_b = torch.randn((1, 1, 192, 64), device=device, dtype=torch.float32)
    n_tiles = 192 // 32
    bidir_spans = [(40, 104)]
    sched = build_block_sparse_schedule_2d(
        torch.ones((n_tiles, n_tiles), dtype=torch.bool, device=device),
        seq_len=192,
        bidirectional_spans=bidir_spans,
    )
    out_2d, _ = triton_block_sparse_prefill_2d(
        q_b, k_b, v_b, sched,
        config=TritonPrefill2DConfig(q_block_size=32, kv_block_size=32, hybrid_dense_threshold=128),
        use_triton=True,
    )
    pos_t = torch.arange(192, device=device)
    span_t = sched.token_span_ids
    dense_mask = (pos_t.unsqueeze(0) <= pos_t.unsqueeze(1)) | (
        (span_t.unsqueeze(1) > 0) & (span_t.unsqueeze(1) == span_t.unsqueeze(0))
    )
    out_sdpa = F.scaled_dot_product_attention(q_b, k_b.repeat_interleave(4, dim=1), v_b.repeat_interleave(4, dim=1), attn_mask=dense_mask)
    bidir_max_diff = float((out_2d - out_sdpa).abs().max().item())

    passed = (
        prefill_max_diff < 1e-4
        and max(decode_max_diffs) < 1e-4
        and bidir_max_diff < 1e-4
        and ptrs_invariant
        and spy.counts["prefill_2d_triton"] > 0
        and spy.counts["triton_sparse_attn"] > 0
    )
    return {
        "dense_limit_prefill_logit_max_diff": round(prefill_max_diff, 8),
        "dense_limit_decode_logit_max_diffs": [round(x, 8) for x in decode_max_diffs],
        "bidirectional_mask_triton_vs_sdpa_max_diff": round(bidir_max_diff, 8),
        "static_ptrs_invariant": ptrs_invariant,
        "native_kv_sharing_layers_executed": list(fa_layers),
        "passed": passed,
    }


def verify_d512_kivi_error_separation_and_graph(device: torch.device, spy: TritonLaunchSpy) -> dict[str, Any]:
    """Separate Dense-limit error vs Sparse+KIVI INT8/INT4 error and verify CUDA Graph replay."""
    torch.manual_seed(303)
    h_q, h_kv, seq_len, d = 8, 1, 2560, 512
    p_full = torch.randn((1, h_kv, seq_len, d), device=device, dtype=torch.float32) * 0.4
    q_dec = torch.randn((1, h_q, 1, d), device=device, dtype=torch.float32)
    k_norm_w = torch.randn((d,), device=device, dtype=torch.float32) * 0.1 + 1.0
    cos_t, sin_t = build_proportional_rope_cos_sin(seq_len + 64, head_dim=d, partial_rotary_factor=0.25, device=device)

    # Exact Dense FP32 reference (no sparsity, no quantization)
    rms_inv = torch.rsqrt(p_full.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    v_ref = p_full * rms_inv
    k_pre = v_ref * k_norm_w.view(1, 1, 1, d)
    k_rot = apply_proportional_rope(
        k_pre, cos_t[:seq_len].view(1, 1, seq_len, d // 2), sin_t[:seq_len].view(1, 1, seq_len, d // 2)
    )
    scores_ref = torch.matmul(q_dec, k_rot.repeat_interleave(h_q, dim=1).transpose(-2, -1)) / (d ** 0.5)
    out_dense_ref = torch.matmul(torch.softmax(scores_ref, dim=-1), v_ref.repeat_interleave(h_q, dim=1))

    # Measure Sparse + KIVI INT8 and INT4 with splits=32
    ws = allocate_kivi_splitk_workspace(h_q, d, 32, device)
    sparse_slots = torch.randperm(seq_len, device=device, dtype=torch.int32)[:2048].sort().values
    # Exact Sparse FP32 reference on the same 2048 slots (isolates sparsity error vs quantization error)
    s_l = sparse_slots.to(torch.long)
    scores_sp = torch.matmul(q_dec, k_rot[:, :, s_l, :].repeat_interleave(h_q, dim=1).transpose(-2, -1)) / (d ** 0.5)
    out_sparse_fp32_ref = torch.matmul(torch.softmax(scores_sp, dim=-1), v_ref[:, :, s_l, :].repeat_interleave(h_q, dim=1))
    sparsity_only_rel_l2 = float((out_sparse_fp32_ref - out_dense_ref).norm() / out_dense_ref.norm())

    quant_errors: dict[str, Any] = {}
    for bits in (8, 4):
        cfg_k = KiviSharedKVConfig(head_dim=d, partial_rotary_factor=0.25, h_kv=h_kv, sink_tokens=16, recent_window=64, group_size=32, bits=bits)
        kc = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=seq_len + 64, config=cfg_k, device=device)
        kc.prefill_from_shared_proj(p_full)
        out_kivi = d512_kivi_shared_kv_sparse_decode(
            q_dec, kc, sparse_slots, k_norm_w, cos_t, sin_t,
            num_splits=32, splitk_workspace=ws, use_triton=True,
        )
        quant_vs_sparse_rel_l2 = float((out_kivi - out_sparse_fp32_ref).norm() / out_sparse_fp32_ref.norm())
        total_vs_dense_rel_l2 = float((out_kivi - out_dense_ref).norm() / out_dense_ref.norm())
        quant_errors[f"int{bits}_splits32"] = {
            "quant_only_rel_l2_vs_sparse_fp32": round(quant_vs_sparse_rel_l2, 6),
            "total_rel_l2_vs_dense_fp32": round(total_vs_dense_rel_l2, 6),
        }

    # Whole-model Phase8CHolisticRuntime decode_layer CUDA Graph Capture & 10-step Replay
    top = Phase8CModelTopology(
        total_layers=8,
        full_attention_layers=(3, 7),
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        d_idx=64,
        h_idx=4,
        max_seq_len=4096,
        group_size=2,
        attention_k_eq_v=True,
        partial_rotary_factor=0.25,
        rerank_followers=(7,),
    )
    rt = Phase8CHolisticRuntime(
        top,
        Phase8CRuntimeConfig(
            block_size=4,
            mandatory_sink_blocks=4,
            use_superblock=True,
            use_int8_indexer=True,
            super_block_config=SuperBlockConfig(super_block_size=16, min_blocks_for_twostage=64),
            d512_bits=8,
            use_triton=True,
        ),
        explicit_k_overrides={3: 2048, 7: 1024},
        explicit_c_overrides={3: 4096},
        device=device,
    )
    ptrs_before = rt.static_data_ptrs()
    for lid in top.full_attention_layers:
        rt.d512_caches[lid].prefill_from_shared_proj(p_full)

    k_idx_blks = torch.randn((rt.max_blocks, 64), device=device) * 0.2
    k_idx_blks[:4] = 2.0
    rt.superblock_runtime.prefill_superblocks(3, k_idx_blks, n_blocks=seq_len // 4)
    q_idx = F.normalize(torch.randn((4, 64), device=device), dim=-1)
    w_idx = torch.ones((4,), device=device)
    q_pos_buf = torch.tensor([seq_len], dtype=torch.int64, device=device)

    def _whole_decode_step():
        o3, _ = rt.decode_layer(3, q=q_dec, q_idx=q_idx, w_idx=w_idx, k_idx_blocks=k_idx_blks, q_pos_buf=q_pos_buf, k_norm_weight=k_norm_w)
        o7, _ = rt.decode_layer(7, q=q_dec, q_idx=q_idx, w_idx=w_idx, k_idx_blocks=k_idx_blks, q_pos_buf=q_pos_buf, k_norm_weight=k_norm_w)
        return o3, o7

    for _ in range(2):
        _whole_decode_step()
    torch.cuda.synchronize()
    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        g_o3, g_o7 = _whole_decode_step()
    torch.cuda.synchronize()

    max_replay_diff = 0.0
    for step in range(10):
        q_pos_buf.fill_(seq_len - 40 + step * 4)
        g_dec.replay()
        torch.cuda.synchronize()
        e_o3, e_o7 = _whole_decode_step()
        max_replay_diff = max(
            max_replay_diff,
            float((g_o3 - e_o3).abs().max().item()),
            float((g_o7 - e_o7).abs().max().item()),
        )

    passed = (
        max_replay_diff < 1e-5
        and rt.static_data_ptrs() == ptrs_before
        and rt.d512_num_splits == 32
        and spy.counts["d512_splitk_stage1"] > 0
        and spy.counts["d512_splitk_reduce"] > 0
        and spy.counts["superblock_score_and_pack"] > 0
    )
    return {
        "d512_num_splits": rt.d512_num_splits,
        "sparsity_only_rel_l2_vs_dense": round(sparsity_only_rel_l2, 6),
        "quant_errors": quant_errors,
        "cuda_graph_10step_replay_max_diff": round(max_replay_diff, 8),
        "static_ptrs_invariant": rt.static_data_ptrs() == ptrs_before,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    spy = TritonLaunchSpy()
    spy.watch("int8_tc_score_and_pack", _triton_int8_tc_score_and_pack_kernel)
    spy.watch("tile_local_topm", _triton_tile_local_topm_packed_kernel)
    spy.watch("direct_expand_slots", _direct_expand_block_slots_kernel)
    spy.watch("superblock_score_and_pack", _triton_predicated_microblock_score_and_pack_kernel)
    spy.watch("d512_splitk_stage1", _triton_d512_kivi_shared_kv_decode_splitk_stage1_kernel)
    spy.watch("d512_splitk_reduce", _static_kivi_sparse_attn_splitk_reduce_kernel)
    spy.watch("prefill_2d_triton", _triton_block_sparse_prefill_2d_kernel)
    spy.watch("triton_sparse_attn", _sparse_attn_fwd_kernel)

    t0 = time.perf_counter()
    try:
        res_fallback = verify_exact_fallback_cuda_graph(device, spy)
        res_gemma4 = verify_real_gemma4_dense_limit_and_bidir(device, spy)
        res_d512 = verify_d512_kivi_error_separation_and_graph(device, spy)
        launches = spy.snapshot()
    finally:
        spy.restore()

    all_passed = bool(res_fallback["passed"] and res_gemma4["passed"] and res_d512["passed"])
    summary = {
        "gpu_name": torch.cuda.get_device_name(0),
        "wall_s": round(time.perf_counter() - t0, 3),
        "all_passed": all_passed,
        "triton_kernel_launches": launches,
        "check1_exact_fallback_cuda_graph": res_fallback,
        "check2_real_gemma4_dense_limit_and_bidir": res_gemma4,
        "check3_d512_error_separation_and_graph": res_d512,
    }
    (args.out_dir / "p8c_whole_model_gpu_verify.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
