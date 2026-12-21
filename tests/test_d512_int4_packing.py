from __future__ import annotations

import pytest
import torch

from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    pack_int4_pairs,
    unpack_int4_pairs,
)


def test_actual_int4_nibble_pack_unpack_roundtrip_symmetric_clamp_and_layout():
    q_signed = torch.randint(-7, 8, (1, 1, 3, 16, 8), dtype=torch.int32)
    packed = pack_int4_pairs(q_signed); restored = unpack_int4_pairs(packed)
    assert packed.dtype == torch.uint8; assert packed.shape == (1, 1, 3, 8, 8); assert torch.equal(restored, q_signed)
    first_q0 = q_signed[0, 0, 0, 0, 0].item(); first_q1 = q_signed[0, 0, 0, 1, 0].item(); first_packed = packed[0, 0, 0, 0, 0].item(); assert first_packed == (((first_q0 + 8) & 15) | (((first_q1 + 8) & 15) << 4))
    clamped = pack_int4_pairs(torch.tensor([[-12, 0], [-7, 12], [-1, 1], [3, -3]], dtype=torch.int32)); restored_clamped = unpack_int4_pairs(clamped); assert restored_clamped.tolist() == [[-7, 0], [-7, 7], [-1, 1], [3, -3]]
    with pytest.raises(ValueError, match="even"): pack_int4_pairs(torch.zeros(3, 8, dtype=torch.int32))


def test_actual_int4_quantization_error_pack_unpack_and_scaling():
    torch.manual_seed(77); original = torch.randn(1, 1, 64, 8); scale = original.abs().amax(dim=2, keepdim=True) / 7.0 + 1e-8; q_int = torch.round(original / scale).clamp(-7, 7).to(torch.int32); packed = pack_int4_pairs(q_int.view(1, 1, 1, 64, 8)); unpacked = unpack_int4_pairs(packed).view(1, 1, 64, 8); reconstructed = unpacked.to(original.dtype) * scale
    assert torch.equal(unpacked, q_int.view(1, 1, 64, 8))
    rel_l2 = float(((reconstructed - original).norm() / (original.norm() + 1e-12)).item()); max_abs = float((reconstructed - original).abs().max()); assert 0.0 < rel_l2 < 1.0; assert max_abs > 0.0; print("relative_l2", rel_l2, "max_abs", max_abs)


def test_actual_int4_append_matches_prefill_odd_lengths_odd_slots_and_alignment():
    torch.manual_seed(306); cfg = KiviSharedKVConfig(head_dim=512, h_kv=1, sink_tokens=4, recent_window=8, group_size=4, bits=4); total_len = 27; p_full = torch.randn(1, 1, total_len, 512, dtype=torch.float32); ref = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=64, config=cfg, device="cpu", dtype=torch.float32); ref.prefill_from_shared_proj(p_full); inc = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=64, config=cfg, device="cpu", dtype=torch.float32); inc.prefill_from_shared_proj(p_full[:, :, :2, :])
    for t in range(2,total_len): inc.append_shared_proj_token(p_full[:,:,t:t+1,:])
    torch.testing.assert_close(ref.quant_p_q, inc.quant_p_q, atol=0, rtol=0); torch.testing.assert_close(ref.quant_p_scale, inc.quant_p_scale, atol=0, rtol=0); assert ref.total_len==total_len==27; assert ref.quant_len==inc.quant_len>0; slots=torch.tensor([0,1,3,4,5,16,17,22,23,26,27,-1],dtype=torch.int64); torch.testing.assert_close(ref.gather_dequantized_p(slots), inc.gather_dequantized_p(slots), atol=0, rtol=0); assert slots[1].item()==1 and slots[2].item()==3
    narrowed_cfg=KiviSharedKVConfig(head_dim=512,h_kv=1,group_size=4,bits=4); odd_len=KiviSharedProjectionKVCache(batch_size=1,max_seq_len=32,config=narrowed_cfg,device="cpu"); odd_len.prefill_from_shared_proj(torch.randn(1,1,7,512)); assert odd_len.total_len==7
    with pytest.raises(ValueError,match="even"): KiviSharedProjectionKVCache(batch_size=1,max_seq_len=32,config=KiviSharedKVConfig(group_size=3,bits=4),device="cpu")
    with pytest.raises(ValueError,match="group_size"): KiviSharedProjectionKVCache(batch_size=1,max_seq_len=32,config=KiviSharedKVConfig(group_size=0,bits=4),device="cpu")
    with pytest.raises(ValueError,match="bits"): KiviSharedProjectionKVCache(batch_size=1,max_seq_len=32,config=KiviSharedKVConfig(group_size=4,bits=2),device="cpu")  # type: ignore[arg-type]


def test_memory_bytes_int4_actual_packed_payload_and_metadata_not_fake_int8():
    cfg=KiviSharedKVConfig(head_dim=512,h_kv=1,sink_tokens=0,recent_window=0,group_size=4,bits=4); cache=KiviSharedProjectionKVCache(batch_size=1,max_seq_len=32,config=cfg,device="cpu"); cache.prefill_from_shared_proj(torch.randn(1,1,16,512)); shape=cache.quant_p_q.shape; assert cache.quant_p_q.dtype==torch.uint8; assert shape[-2]==cfg.group_size//2; mem=cache.memory_bytes(); print(mem); assert mem["shared_proj_kivi_bytes"] < mem["shared_proj_bf16_bytes"]


def test_d512_zero_sink_and_reserved_source_gather_does_not_read_empty_sink():
    cfg=KiviSharedKVConfig(head_dim=512,h_kv=1,sink_tokens=0,recent_window=0,group_size=4,bits=4); cache=KiviSharedProjectionKVCache(batch_size=1,max_seq_len=32,config=cfg,device="cpu"); cache.prefill_from_shared_proj(torch.randn(1,1,16,512)); out=cache.gather_dequantized_p(torch.tensor([0,1,2,3,4,-1],dtype=torch.int64)); assert bool(torch.isfinite(out).all()); print(cache.memory_bytes())


def test_matching_precast_dtype_bf16_cache_fp32_prefill_vs_append_boundary():
    torch.manual_seed(123); cfg=KiviSharedKVConfig(head_dim=512,h_kv=1,sink_tokens=4,recent_window=8,group_size=4,bits=4); p_full=torch.randn(1,1,27,512,dtype=torch.float32); ref=KiviSharedProjectionKVCache(batch_size=1,max_seq_len=64,config=cfg,device="cpu",dtype=torch.bfloat16); ref.prefill_from_shared_proj(p_full); inc=KiviSharedProjectionKVCache(batch_size=1,max_seq_len=64,config=cfg,device="cpu",dtype=torch.bfloat16); inc.prefill_from_shared_proj(p_full[:,:,:2,:])
    for t in range(2,27): inc.append_shared_proj_token(p_full[:,:,t:t+1,:])
    torch.testing.assert_close(ref.quant_p_q,inc.quant_p_q,atol=0,rtol=0); torch.testing.assert_close(ref.quant_p_scale,inc.quant_p_scale,atol=0,rtol=0); torch.testing.assert_close(ref.sink_p,inc.sink_p,atol=0,rtol=0); print('matching pre-cast dtype boundary verified')
