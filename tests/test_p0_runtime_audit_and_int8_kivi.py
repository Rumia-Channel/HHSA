from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
from hhsa.kernels.triton_int8_indexer_selection import StaticPrePaddedInt8KeyCache


def _bare_backend() -> StaticFusedSparseBackend:
    b = object.__new__(StaticFusedSparseBackend)
    b.token_budget_per_layer = {3: 8192, 7: 16384}
    b.candidate_budget_per_leader = {3: 16384}
    b.leader_layers = [3, 7]
    b.rerank_followers = [11]
    b.use_int8_indexer = True
    b.int8_caches = {3: SimpleNamespace(bytes=lambda: 1024)}
    b.kivi_num_splits = 16
    b.bf16_num_splits = 16
    b.dtype = "torch.bfloat16"
    b._audit_counts = {
        "int8_leader_calls": 2,
        "bf16_leader_calls": 0,
        "kivi_decode_calls": 3,
        "silent_fallbacks": 0,
        "rerank_follower_calls": 1,
    }
    b._kivi_splitk_ws = SimpleNamespace(bytes=lambda: 2048)
    b._bf16_scratch_acc = None
    b._bf16_scratch_m = None
    b._bf16_scratch_l = None
    b.indexer_cache = SimpleNamespace(allocated_bytes=lambda: 4096)
    return b


class _Layer:
    keys = None
    values = None


class _KiviCache:
    is_static_kivi = True
    full_attention_layers = [3, 7]
    mode_name = "kivi_k8v4"

    def get_kivi_layer(self, lid: int) -> _Layer:
        assert lid in self.full_attention_layers
        return _Layer()

    def detailed_memory_breakdown(self) -> dict[str, int]:
        return {"reserved_payload_bytes": 100, "reserved_metadata_bytes": 20, "bf16_active_kv_bytes": 0}


def test_runtime_audit_reports_applied_kc_int8_kivi_splitk_memory_and_no_silent_fallback():
    audit = _bare_backend().runtime_audit(cache=_KiviCache())
    assert audit["applied_token_budget_per_layer"] == {"3": 8192, "7": 16384}
    assert audit["applied_candidate_budget_per_leader"] == {"3": 16384}
    assert audit["use_int8_indexer"] is True
    assert audit["int8_leader_layers"] == [3]
    assert audit["kivi_num_splits"] == 16
    assert audit["bf16_num_splits"] == 16
    assert audit["dispatch_counts"]["int8_leader_calls"] > 0
    assert audit["dispatch_counts"]["kivi_decode_calls"] > 0
    assert audit["dispatch_counts"]["silent_fallbacks"] == 0
    assert audit["memory_bytes"]["indexer_bf16_cache_bytes"] == 4096
    assert audit["memory_bytes"]["indexer_int8_cache_bytes"] == 1024
    assert audit["memory_bytes"]["kivi_splitk_workspace_bytes"] == 2048
    assert audit["memory_bytes"]["bf16_splitk_workspace_bytes"] == 0
    kivi = audit["kivi_cache_audit"]
    assert kivi["zero_bf16_dual_retention"] is True
    assert kivi["memory_breakdown"]["reserved_payload_bytes"] == 100
    assert kivi["memory_breakdown"]["bf16_active_kv_bytes"] == 0


def test_runtime_audit_detects_bf16_dual_retention_and_does_not_invent_kivi_measurements():
    cache = _KiviCache()
    cache.get_kivi_layer = lambda lid: SimpleNamespace(keys=object(), values=None)  # type: ignore[attr-defined]
    audit = _bare_backend().runtime_audit(cache=cache)
    assert audit["kivi_cache_audit"]["zero_bf16_dual_retention"] is False
    plain = _bare_backend().runtime_audit(cache=None)
    assert plain["kivi_cache_audit"]["zero_bf16_dual_retention"] is None


def test_int8_static_reset_preserves_addresses_zeroes_payloads_and_restores_safe_scales():
    torch = pytest.importorskip("torch")
    cache = StaticPrePaddedInt8KeyCache(max_blocks=4, h_idx=16, d_idx=16, token_budget=16, device="cpu")
    ptrs = [cache.k_i8_pad.data_ptr(), cache.k_scale.data_ptr(), cache.q_i8_pad.data_ptr(), cache.q_scale_pad.data_ptr(), cache.w_pad.data_ptr()]
    cache.k_i8_pad.fill_(1)
    cache.q_i8_pad.fill_(1)
    cache.k_scale.fill_(3.0)
    cache.q_scale_pad.fill_(3.0)
    cache.w_pad.fill_(3.0)
    cache.reset()
    assert torch.all(cache.k_i8_pad == 0)
    assert torch.all(cache.q_i8_pad == 0)
    assert torch.all(cache.k_scale == 1.0)
    assert torch.all(cache.q_scale_pad == 0)
    assert torch.all(cache.w_pad == 0)
    assert ptrs == [cache.k_i8_pad.data_ptr(), cache.k_scale.data_ptr(), cache.q_i8_pad.data_ptr(), cache.q_scale_pad.data_ptr(), cache.w_pad.data_ptr()]


def test_int8_update_slot_from_float_matches_prefill_for_selected_slot():
    torch = pytest.importorskip("torch")
    blk_idx = 2
    k_blk = torch.randn(4, 16, dtype=torch.float32)
    reference = StaticPrePaddedInt8KeyCache(max_blocks=4, h_idx=16, d_idx=16, token_budget=16, device="cpu")
    actual = StaticPrePaddedInt8KeyCache(max_blocks=4, h_idx=16, d_idx=16, token_budget=16, device="cpu")
    reference.prefill_from_float(k_blk)
    actual.update_slot_from_float_inplace(k_blk, torch.tensor([blk_idx * 4 + 3]), block_size=4)
    assert torch.equal(actual.k_i8_pad[blk_idx], reference.k_i8_pad[blk_idx])
    assert torch.isclose(actual.k_scale[blk_idx], reference.k_scale[blk_idx])
    assert torch.all(actual.k_i8_pad[[i for i in range(4) if i != blk_idx]] == 0)


@pytest.mark.parametrize("value", [0.0, 1e-12, 1e-8, 0.25])
def test_int8_update_slot_zero_tiny_and_scaled_rows_match_prefill(value: float):
    torch = pytest.importorskip("torch")
    blk_idx = 1
    k_blk = torch.zeros(4, 16, dtype=torch.float32)
    k_blk[blk_idx].fill_(value)
    reference = StaticPrePaddedInt8KeyCache(max_blocks=4, h_idx=16, d_idx=16, token_budget=16, device="cpu")
    actual = StaticPrePaddedInt8KeyCache(max_blocks=4, h_idx=16, d_idx=16, token_budget=16, device="cpu")
    reference.prefill_from_float(k_blk)
    actual.update_slot_from_float_inplace(k_blk, torch.tensor([blk_idx * 4]), block_size=4)
    assert torch.equal(actual.k_i8_pad[blk_idx], reference.k_i8_pad[blk_idx])
    assert torch.isclose(actual.k_scale[blk_idx], reference.k_scale[blk_idx])


def test_runtime_dispatch_checks_apply_independently_of_skip_speed_and_reject_bf16_leader_calls():
    backend = _bare_backend(); backend._audit_counts.update({"silent_fallbacks": 0, "bf16_leader_calls": 0, "kivi_decode_calls": 1, "int8_leader_calls": 1}); cache = _KiviCache()
    # Reuse formal-gate verification shared by NLL/retrieval/speed; no skip_speed arg.
    from hhsa.eval.p8b_formal_gate import _check_runtime_dispatch
    _check_runtime_dispatch(backend, cache, "kivi_k8v4", stage="test")
    backend._audit_counts["bf16_leader_calls"] = 1
    with pytest.raises(RuntimeError, match="BF16 leader"):
        _check_runtime_dispatch(backend, cache, "kivi_k8v4", stage="test")


def test_int8_only_static_indexer_omits_bf16_block_keys_without_losing_pending_raw_or_int8():
    torch = pytest.importorskip("torch")
    from hhsa.cache.static_candidate_cache import StaticIndexerKVCache

    common = dict(active_layers=[3], max_cache_len=32, block_size=4, num_k_heads=1, head_dim=16, dtype=torch.float32, device="cpu")
    ordinary = StaticIndexerKVCache(**common)
    int8_only = StaticIndexerKVCache(**common, allocate_block_keys=[]); assert ordinary._block_keys and not int8_only._block_keys; assert int8_only.pending_raw(3) is not None; assert int8_only.allocated_bytes() < ordinary.allocated_bytes()
    new_key = torch.randn(1, 1, 1, 16); q_pos = torch.tensor([3]); out = int8_only.decode_update_inplace(3, new_key, q_pos, k_norm=None, rope_theta=1_000_000.0); assert out.shape == (1, 1, 1, 16); assert not int8_only._block_keys
    cache = StaticPrePaddedInt8KeyCache(max_blocks=32, h_idx=16, d_idx=16, token_budget=16, device="cpu"); cache.update_slot_from_block_inplace(out, q_pos, block_size=4); assert cache.k_scale[0].item() > 0
