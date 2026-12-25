"""Request AI — Comprehensive Pre-GPU CPU Regression & Adversarial Test Suite.

Covers:
  - P0-2.1 / P0-2.2 / P0-2.3: Exact `B2b` genuine block-ID gather-only & `B3b` block-ID attention parity vs `B3`
    on `KiviSharedProjectionKVCache` + exact measured `measure_actual_effective_budget` counters.
  - Track C / F: Routing `C0..C4` threshold bucket safety + multi-architecture feasibility regions.
  - Track E: Genuine WHOLE-MODEL Multi-Request `BatchedWholeModelHHSASession` on real `Qwen3ForCausalLM`
    (`B = 4` heterogeneous prompt lengths `[29, 43, 35, 51]`), verifying BOTH `dense_bf16` and `hhsa_int8`
    element-by-element (`b = 0..3`) against standalone `B = 1`, exact rollback, staggered EOS, and NaN immunity!
"""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.batched_whole_model_runner import BatchedWholeModelHHSASession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.kernels.fused_direct_block_attention import (
    fused_b3b_tensorcore_block_id_splitkv_attention,
    fused_kivi_int8_selected_splitkv_attention,
    genuine_block_id_gather_no_r1,
    measure_actual_effective_budget,
)
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    build_proportional_rope_cos_sin,
)
from hhsa.theory.request_ai_routing_and_portability import build_track_f_feasibility_regions


def test_p0_2_2_and_2_3_genuine_block_id_parity_and_measured_budget() -> None:
    torch.manual_seed(2026)
    hkv, hq, d, s_len = 1, 16, 64, 93  # Non-block-aligned S=93!
    cfg_k = KiviSharedKVConfig(h_kv=hkv, head_dim=d, bits=8, group_size=16, sink_tokens=4, recent_window=16)
    scache = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=128, config=cfg_k, device="cpu", dtype=torch.float32)
    scache.append_shared_proj_chunk(torch.randn((1, hkv, s_len, d)))

    q = torch.randn((1, hq, 1, d))
    knw = torch.randn((d,))
    cos_h, sin_h = build_proportional_rope_cos_sin(128, d, partial_rotary_factor=0.25, theta=1_000_000.0, device=torch.device("cpu"))
    dev_pos = torch.tensor([s_len - 1], dtype=torch.long)
    top_cb = torch.tensor([0, 3, 7, 12, 18, 22, 23], dtype=torch.long)  # Includes block 0 (overlaps sink) & partial block 23!

    # Reference token-expanded B3
    r, sink_n, rec_n = 4, 4, 16
    tk = s_len
    rec_start = tk - rec_n
    c_raw = (top_cb.unsqueeze(-1) * r + torch.arange(r).unsqueeze(0)).reshape(-1)
    c_val = (c_raw < tk) & (c_raw >= sink_n) & (c_raw < rec_start)
    s_pos = torch.arange(sink_n); s_val = torch.ones((sink_n,), dtype=torch.bool)
    r_pos = torch.arange(rec_start, tk); r_val = torch.ones((rec_n,), dtype=torch.bool)
    cand_pos = torch.cat([c_raw, s_pos, r_pos], 0).clamp(0, s_len - 1)
    valid_slot = torch.cat([c_val, s_val, r_val], 0)

    bud = measure_actual_effective_budget(cand_pos=cand_pos, valid_slot=valid_slot, sink_tokens=sink_n, recent_tokens=rec_n, tk=tk, selected_blocks=len(top_cb))
    assert bud["selected_blocks"] == 7
    assert bud["unique_attended_tokens"] == bud["valid_tokens"]  # Zero duplicates after sink/recent exclusion!
    assert bud["padding_inactive_tokens"] > 0  # Block 0 & partial/recent overlaps excluded!

    out_b3, _ = fused_kivi_int8_selected_splitkv_attention(
        q=q, scache_obj=scache, cand_pos=cand_pos, valid_slot=valid_slot,
        k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h, scaling=d**-0.5, use_triton=False,
    )
    out_b3b, _ = fused_b3b_tensorcore_block_id_splitkv_attention(
        q=q, scache_obj=scache, top_cb=top_cb, device_pos=dev_pos,
        k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h, scaling=d**-0.5,
        block_size=r, sink_tokens=sink_n, recent_tokens=rec_n, use_triton=False,
    )
    assert float((out_b3 - out_b3b).abs().max().item()) <= 1e-5

    # Also test genuine_block_id_gather_no_r1 output shape & valid mask exactness!
    tot = len(top_cb) * r + sink_n + rec_n
    k_b, v_b, val_b, _ = genuine_block_id_gather_no_r1(
        scache_obj=scache, top_cb=top_cb, device_pos=dev_pos, k_norm_weight=knw,
        cos_h=cos_h, sin_h=sin_h, block_size=r, sink_tokens=sink_n, recent_tokens=rec_n,
        k_out_buf=torch.zeros((1, hkv, tot, d)), v_out_buf=torch.zeros((1, hkv, tot, d)),
        valid_out_buf=torch.zeros((tot,), dtype=torch.uint8), use_triton=False,
    )
    assert torch.equal(val_b, valid_slot) and torch.isfinite(k_b).all() and torch.isfinite(v_b).all()


def test_track_f_feasibility_regions() -> None:
    tf = build_track_f_feasibility_regions()
    assert len(tf["models"]) == 7
    g4 = tf["models"][0]
    gqa = tf["models"][5]
    # Conventional 32-layer GQA-8 has much lower B*S crossover than 8-layer MQA-1 Gemma 4!
    assert gqa["crossover_B_times_S_tokens"] < g4["crossover_B_times_S_tokens"]
    assert gqa["grid"]["B4_S64K"]["feasible_gt_1_05x"] is True


@pytest.mark.parametrize("mode", ["dense_bf16", "hhsa_int8"])
def test_track_e_genuine_whole_model_batched_session_exact_b1_parity(mode: str) -> None:
    """Verify BatchedWholeModelHHSASession (B=4 heterogeneous prompt lengths) matches standalone B=1
    element-by-element on a REAL Qwen3ForCausalLM, with exact rollback, staggered EOS, & NaN immunity!"""
    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)

    # 4 genuinely distinct independent prompts with non-block-aligned lengths!
    prompts = [
        torch.randint(1, 200, (29,)).tolist(),
        torch.randint(1, 200, (43,)).tolist(),
        torch.randint(1, 200, (35,)).tolist(),
        torch.randint(1, 200, (51,)).tolist(),
    ]
    f2l = {1: 0, 3: 2}
    with BatchedWholeModelHHSASession(
        model=model, adapter=adapter, profile=prof, prompts_ids=prompts,
        mode=mode, k_budget=16, candidate_multiplier=2.0, block_size=4,  # type: ignore[arg-type]
        follower_to_leader=f2l, direct_candidate_attn=True, max_new_tokens=16,
        prefill_chunk_size=16, use_cuda_graph=False,
    ) as bsess:
        # Poison ALL inactive INT8 scale slots with NaN to verify 100% NaN immunity!
        if bsess.bk.vec_hhsa is not None:
            for bi, p_l in enumerate(prompts):
                for l in prof.full_attention_layers:
                    bsess.bk.vec_hhsa.k_s[l][bi, :, len(p_l) :, :] = float("nan")
                    bsess.bk.vec_hhsa.v_s[l][bi, :, len(p_l) :, :] = float("nan")
        res_b = bsess.bench_batched_decode(decode_steps=4, warmup_trials=1, repeat_trials=2)
        assert res_b["deterministic_all_trials"] is True
        batched_toks = res_b["generated_tokens_trial0"]

        # Staggered EOS check: freeze request 2 after restore -> its logits must stay finite & seq_len frozen!
        bsess.restore()
        bsess.bk.active_mask[2] = False
        if bsess.bk.vec_hhsa is not None:
            bsess.bk.vec_hhsa.active_mask[2] = False
        lgs_s = bsess.step_batch(torch.tensor([[10], [11], [12], [13]], dtype=torch.long))
        assert torch.isfinite(lgs_s).all()
        assert int(bsess.bk.seq_lens[2].item()) == len(prompts[2])

    # Validate EVERY single batch element b=0..3 against standalone B=1 whole-model execution!
    for bi in range(4):
        with BatchedWholeModelHHSASession(
            model=model, adapter=adapter, profile=prof, prompts_ids=[prompts[bi]],
            mode=mode, k_budget=16, candidate_multiplier=2.0, block_size=4,  # type: ignore[arg-type]
            follower_to_leader=f2l, direct_candidate_attn=True, max_new_tokens=16,
            prefill_chunk_size=16, use_cuda_graph=False,
        ) as s1:
            r1 = s1.bench_batched_decode(decode_steps=4, warmup_trials=0, repeat_trials=1)
        assert batched_toks[bi] == r1["generated_tokens_trial0"][0], f"Whole-model {mode} batch item {bi} diverged from standalone B=1!"
