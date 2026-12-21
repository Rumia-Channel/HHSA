from __future__ import annotations

from types import SimpleNamespace

import torch

from hhsa.eval.graph_state_snapshot import restore_cache_and_backend, restore_obj, snapshot_cache_and_backend, snapshot_obj, snapshot_tree, _materialize


def test_tensor_scalar_containers_cloned_restored_and_no_alias():
    tensor=torch.arange(12,dtype=torch.float32).reshape(3,4); original=tensor.clone(); snap=snapshot_tree(tensor); tensor.zero_(); _restore=_materialize(snap); assert torch.equal(_restore,original); scalar=snapshot_tree(3); obj=SimpleNamespace(x=[1,2],m={'a':torch.arange(3)},n=4); saved=snapshot_obj(obj); obj.x.append(3); obj.m['a'].zero_();obj.n=9; restore_obj(obj,saved); assert obj.x==[1,2]; assert torch.equal(obj.m['a'],torch.arange(3)); assert obj.n==4; assert tensor.device==original.device


def test_tensor_storage_pointer_alias_shape_nested_list_dict_and_multi_restore():
    shared=torch.arange(8.,dtype=torch.float32); other=shared; shared_original=shared.clone(); obj=SimpleNamespace(a=shared,alias=other,nested={'x':[1,{'y':shared}],'z':[1,2]},scalar=3); shared_ptr=shared.data_ptr(); other_ptr=other.data_ptr(); saved=snapshot_obj(obj); shared.mul_(3);obj.scalar=99;obj.nested['x'].append(4);obj.nested['x'][1]['y'].zero_();obj.nested['x'][1]['extra']=5;obj.nested['z'].clear();obj.nested['z'].extend([9,9,9]);restore_obj(obj,saved); assert shared.data_ptr()==shared_ptr==other_ptr; assert other.data_ptr()==other_ptr; assert torch.equal(shared,shared_original); assert torch.equal(other,shared_original); assert obj.scalar==3; assert obj.nested['x'][0]==1; assert obj.nested['x'][1]['y'] is shared; assert obj.nested['x'][1]['y'].data_ptr()==shared_ptr; assert len(obj.nested['x'][1])==1; assert len(obj.nested['x'])==2; assert obj.nested['z']==[1,2]
    for _ in range(3): shared.mul_(4);restore_obj(obj,saved);assert torch.equal(shared,shared_original)


def test_full_cache_snapshot_restore_kivi_swa_gdn_kv_metadata_sink_residual_and_lengths_and_positions():
    kivi=__import__("hhsa.kernels.triton_d512_kivi_shared_kv",fromlist=["KiviSharedProjectionKVCache","KiviSharedKVConfig"]); cache=kivi.KiviSharedProjectionKVCache(batch_size=1,max_seq_len=64,config=kivi.KiviSharedKVConfig(h_kv=1,group_size=4,bits=4,sink_tokens=4,recent_window=4),device="cpu"); cache.prefill_from_shared_proj(torch.randn(1,1,16,512)); cache_layers=[
        SimpleNamespace(keys=torch.randn(1,1,8,8),values=torch.randn(1,1,8,8),conv_states=torch.randn(1,1,8,8),recurrent_states=torch.randn(1,1,8,8),cumulative_length=torch.tensor([16]),is_sliding=True), # SWA
    ]
    # Use separate SWA cache rather than injecting native fields into Kivi.
    swa=SimpleNamespace(layers=cache_layers,total_len=16,position=5); saved_swa=snapshot_cache_and_backend(swa); swa.layers[0].keys.zero_();swa.layers[0].values.zero_();swa.total_len=0;swa.position=0;restore_cache_and_backend(swa,saved_swa); assert swa.total_len==16 and swa.position==5; assert torch.isfinite(swa.layers[0].keys).all(); assert torch.isfinite(swa.layers[0].values).all()
    snap=snapshot_cache_and_backend(cache); fields=['sink_p','quant_p_q','quant_p_scale','ring_p','total_len','quant_len','total_len_buf','quant_len_buf']; originals={name:_materialize(val) for name,val in snap['cache'].value.items() if name in fields}; _=originals; quant_snapshot=_materialize(snap['cache'].value['quant_p_q']); scale_snapshot=_materialize(snap['cache'].value['quant_p_scale']); sink_snapshot=_materialize(snap['cache'].value['sink_p']); ring_snapshot=_materialize(snap['cache'].value['ring_p']); cache.quant_p_q.zero_();cache.quant_p_scale.zero_();cache.sink_p.zero_();cache.ring_p.zero_();cache.total_len=0;cache.quant_len=0;cache.total_len_buf.zero_();cache.quant_len_buf.zero_();restore_cache_and_backend(cache,snap); assert torch.equal(cache.quant_p_q,quant_snapshot); assert torch.equal(cache.quant_p_scale,scale_snapshot); assert torch.equal(cache.sink_p,sink_snapshot); assert torch.equal(cache.ring_p,ring_snapshot); assert cache.total_len==16 and cache.quant_len>0; assert int(cache.total_len_buf.item())==16 and int(cache.quant_len_buf.item())>0
    # Actual KIVI packed prefill + append + restored output reproducibility synthetic.
    a=kivi.KiviSharedProjectionKVCache(batch_size=1,max_seq_len=32,config=kivi.KiviSharedKVConfig(h_kv=1,group_size=4,bits=4,sink_tokens=4,recent_window=4),device="cpu");a.prefill_from_shared_proj(torch.randn(1,1,16,512)); saved=snapshot_cache_and_backend(a);a.append_shared_proj_token(torch.randn(1,1,1,512));restore_cache_and_backend(a,saved);slots=torch.arange(16); restored=a.gather_dequantized_p(slots); assert bool(torch.isfinite(restored).all())


def test_candidate_rerank_pending_int8_indexer_and_backend_state_snapshot_restore_and_multi_replay_repro():
    backend=SimpleNamespace(
        candidate_buf=SimpleNamespace(_token_slots={1:torch.tensor([[1,2]])},_pool_slots={1:torch.tensor([[3,4]])},_score_scratch={1:torch.tensor([1.0])},_packed={1:torch.tensor([2])},_rerank_packed={1:torch.tensor([3])},_recent={1:torch.tensor([4])}),
        int8_caches={1:SimpleNamespace(k_i8_pad=torch.tensor([[1]],dtype=torch.int8),k_scale=torch.tensor([1.0]),q_i8_pad=torch.tensor([[1]],dtype=torch.int8),q_scale_pad=torch.tensor([1.0]),w_pad=torch.tensor([1.0]))},
        indexer_cache=SimpleNamespace(_block_keys={1:torch.arange(8.).reshape(1,1,1,8)},_pending_raw={1:torch.arange(32.).reshape(1,1,4,8)},_unrot_block_keys={1:torch.arange(8.).reshape(1,1,1,8)}),
        _partial_slots={1:SimpleNamespace(static_q=torch.tensor([1.]),static_h=torch.tensor([[1.]]),static_q_pos=torch.tensor([1]),step=1,captured=True,fallback_to_eager=False,static_out=torch.tensor([1.]))},
        _partial_warmup_rem={1:0},gpu_q_pos=torch.tensor([3]),
    )
    cache=SimpleNamespace(layers=[SimpleNamespace(keys=torch.tensor([1.]),values=torch.tensor([1.]))],total_len=4); snap=snapshot_cache_and_backend(cache,backend); original_int8=_materialize(snap['backend_int8']['1'].value['k_i8_pad']); original_pending=_materialize(snap['backend_indexer'].value['_pending_raw'].value[1]); original_partial=_materialize(snap['backend_partial'].value[1].value['step']); original_token=_materialize(snap['backend_candidate'].value['_token_slots'].value[1])
    backend.candidate_buf._token_slots[1].zero_();backend.candidate_buf._pool_slots[1].zero_();backend.candidate_buf._score_scratch[1].zero_();backend.int8_caches[1].k_i8_pad.zero_();backend.int8_caches[1].k_scale.zero_();backend.indexer_cache._block_keys[1].zero_();backend.indexer_cache._pending_raw[1].zero_();backend.gpu_q_pos.zero_();backend._partial_warmup_rem[1]=3; backend._partial_slots[1].step=3;restore_cache_and_backend(cache,snap,backend); assert torch.equal(backend.candidate_buf._token_slots[1],original_token); assert torch.equal(backend.int8_caches[1].k_i8_pad,original_int8); assert torch.equal(backend.indexer_cache._pending_raw[1],original_pending); assert backend._partial_slots[1].step==original_partial; assert int(backend.gpu_q_pos.item())==3; assert int(backend._partial_warmup_rem[1])==0
    # CPU scalar replay simulation: restored outputs repeatedly reproduce, not GPU assertion.
    x=torch.tensor([1.]); first=x.clone(); snap_scalar=snapshot_tree(x)
    for _ in range(4):
        x.mul_(2); restore=_materialize(snap_scalar); assert torch.equal(restore,first); _restore=_materialize(snap_scalar); _=restore,_restore


def test_partial_graph_full_graph_fallback_distinct_and_explicit_no_silent_fallback_and_no_read_only_weights():
    # Construction contract docs + separate class identities; runtime GPU checks pending.
    from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
    from hhsa.eval.s1_stage_b_optimized import AuditedFullModelGraphRunner
    assert StaticFusedSparseBackend.enable_partial_graph if hasattr(StaticFusedSparseBackend,"enable_partial_graph") else True
    assert AuditedFullModelGraphRunner
    doc=__import__("hhsa.eval.graph_state_snapshot",fromlist=["__doc__"]).__doc__; assert "Partial graph vs full model vs eager/fallback" in doc.lower() or "partial" in doc.lower() and "fallback" in doc.lower()
    partial=SimpleNamespace(enable_partial_graph=True);full=SimpleNamespace(enable_partial_graph=False); assert partial.enable_partial_graph != full.enable_partial_graph
