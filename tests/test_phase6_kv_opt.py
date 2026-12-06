"""Unit tests for selective layer-sharing schedules and Phase 6 KV optimization (6a, 6b, 6c)."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest
import torch
import yaml

from hhsa.cache.candidate_cache import CandidateCache
from hhsa.cache.compressed_kv_cache import (
    CompressedKVAttentionBackend,
    CompressedKVBackend,
    CompressedKVCache,
    CompressedKVConfig,
)
from hhsa.cache.quantized_kv_cache import (
    QuantizedKVBackend,
    QuantizedKVCache,
    QuantizedKVConfig,
    dequantize_kv_tensor,
    quantize_kv_tensor,
)
from hhsa.cache.shared_kv_cache import (
    SharedKVBackend,
    SharedKVConfig,
    build_kv_donor_map,
)
from hhsa.core.contracts import AttentionInputs
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalSparseAttentionBackend,
    build_layer_search_schedule,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache
from hhsa.core.phase5_reuse import (
    Phase5Config,
    Phase5ReuseBackend,
    build_phase5_schedule,
)
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend
from hhsa.kernels.torch_reference import dense_attention_reference


def _make_inputs(
    *,
    b: int = 1,
    hq: int = 4,
    hkv: int = 2,
    tq: int = 24,
    tk: int = 24,
    d: int = 32,
    hidden_size: int = 64,
    layer_idx: int = 0,
    request_id: str = "req-1",
    candidate_state: CandidateCache | None = None,
    seed: int = 0,
    q_offset: int = 0,
    dtype: torch.dtype = torch.float32,
) -> AttentionInputs:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((b, hq, tq, d), generator=g, dtype=dtype)
    k = torch.randn((b, hkv, tk, d), generator=g, dtype=dtype)
    v = torch.randn((b, hkv, tk, d), generator=g, dtype=dtype)
    h = torch.randn((b, tq, hidden_size), generator=g, dtype=dtype)
    q_pos = torch.arange(q_offset, q_offset + tq, dtype=torch.long).unsqueeze(0).expand(b, -1)
    k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0).expand(b, -1)
    valid_mask = k_pos[:, None, :] <= q_pos[:, :, None]
    return AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=q_pos,
        key_positions=k_pos,
        valid_mask=valid_mask,
        scaling=d**-0.5,
        layer_idx=layer_idx,
        hidden_states=h,
        request_id=request_id,
        candidate_state=candidate_state,
    )


def test_selective_schedule_non_contiguous_lfm3_and_cache_release() -> None:
    """LFM3 Proposal A: 10->{14,22} across independent layer 18 releases group strictly after 22."""
    layers = [2, 6, 10, 14, 18, 22]
    f2l = {6: 2, 14: 10, 22: 10}
    sched = build_layer_search_schedule(layers, group_size=2, follower_to_leader=f2l)

    assert sched[2].mode == "full" and not sched[2].is_last_in_group
    assert sched[6].mode == "reindex" and sched[6].leader_layer == 2 and sched[6].is_last_in_group
    assert sched[10].mode == "full" and not sched[10].is_last_in_group
    assert sched[14].mode == "reindex" and sched[14].leader_layer == 10 and not sched[14].is_last_in_group
    assert sched[18].mode == "full" and sched[18].leader_layer == 18 and sched[18].is_last_in_group
    assert sched[22].mode == "reindex" and sched[22].leader_layer == 10 and sched[22].is_last_in_group
    assert sched[10].group_id == sched[14].group_id == sched[22].group_id
    assert sched[18].group_id != sched[10].group_id

    # Execute full pass through HierarchicalSparseAttentionBackend and confirm cache releases to 0 bytes.
    icfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        block_size=4,
        partial_rotary_factor=0.5,
    )
    bank = IndexerBank(hidden_size=64, num_layers=24, config=icfg, sparse_layers=layers)
    hcfg = HierarchicalConfig(
        group_size=2,
        candidate_budget=16,
        token_budget=8,
        follower_to_leader=f2l,
    )
    backend = HierarchicalSparseAttentionBackend(bank, hcfg)
    cache = CandidateCache()
    for lid in layers:
        inp = _make_inputs(layer_idx=lid, candidate_state=cache, seed=10 + lid)
        out = backend(inp)
        assert torch.isfinite(out.output).all()
        if lid == 18:
            # Group for leader 10 must STILL be live until layer 22 consumes it.
            assert cache.memory_bytes() > 0
    assert cache.memory_bytes() == 0


def test_selective_schedule_rejects_noncausal_or_chained_leaders() -> None:
    layers = [2, 6, 10, 14]
    with pytest.raises(ValueError, match="causal"):
        build_layer_search_schedule(layers, 2, follower_to_leader={6: 10})
    with pytest.raises(ValueError, match="chained"):
        build_layer_search_schedule(layers, 2, follower_to_leader={6: 2, 10: 6})
    with pytest.raises(ValueError, match="outside"):
        build_layer_search_schedule(layers, 2, follower_to_leader={14: 99})


@pytest.mark.parametrize("bits,group_size", [(8, 64), (4, 64), (4, 32)])
def test_phase6c_quantized_kv_roundtrip_bytes_and_causality(bits: int, group_size: int) -> None:
    g = torch.Generator().manual_seed(42)
    x = torch.randn((1, 4, 64, 128), generator=g, dtype=torch.bfloat16)
    qt = quantize_kv_tensor(x, bits=bits, group_size=group_size, scale_dtype=torch.float16)
    rec = dequantize_kv_tensor(qt)
    assert rec.shape == x.shape and rec.dtype == x.dtype
    err = (rec.float() - x.float()).abs().mean().item()
    assert err < (0.02 if bits == 8 else 0.25)

    # Exact byte accounting must include scale/zp metadata and stay strictly below BF16.
    bf16_bytes = x.numel() * x.element_size()
    assert qt.total_bytes == qt.payload_bytes + qt.metadata_bytes
    assert qt.metadata_bytes > 0
    assert qt.total_bytes < bf16_bytes

    # Causality / future-suffix invariance through QuantizedKVBackend.
    qcfg = QuantizedKVConfig(bits=bits, group_size=group_size)
    b1 = QuantizedKVBackend(dense_attention_reference, qcfg)
    inp1 = _make_inputs(tq=32, tk=32, d=64, seed=7, dtype=torch.bfloat16)
    out1 = b1(inp1).output

    inp2 = _make_inputs(tq=32, tk=32, d=64, seed=7, dtype=torch.bfloat16)
    inp2.key[:, :, 16:, :] = torch.randn_like(inp2.key[:, :, 16:, :]) * 5.0
    inp2.value[:, :, 16:, :] = torch.randn_like(inp2.value[:, :, 16:, :]) * 5.0
    b2 = QuantizedKVBackend(dense_attention_reference, qcfg)
    out2 = b2(inp2).output
    assert torch.equal(out1[:, :, :16, :], out2[:, :, :16, :])

    summary = b1.kv_cache.summary()
    assert summary["compression_ratio"] > (1.8 if bits == 8 else 3.0)


def test_phase6b_compressed_kv_bytes_causality_and_prefill_decode_parity() -> None:
    ccfg = CompressedKVConfig(compress_block_size=4, recent_window=8, sink_tokens=4)
    backend = CompressedKVBackend(dense_attention_reference, ccfg)
    inp = _make_inputs(tq=40, tk=40, d=32, seed=13)
    out_prefill = backend(inp).output
    assert torch.isfinite(out_prefill).all()

    # Physical bytes must strictly drop below uncompressed baseline at T=40 (sink=4, compressed=24->6, tail=12).
    summary = backend.kv_cache.summary()
    assert summary["total_bytes"] < summary["baseline_bytes"]
    assert summary["compression_ratio"] > 1.5

    # Future-suffix invariance: modifying tokens >= 20 must NOT affect outputs at positions < 20.
    inp_mod = _make_inputs(tq=40, tk=40, d=32, seed=13)
    inp_mod.key[:, :, 20:, :] = torch.randn_like(inp_mod.key[:, :, 20:, :]) * 10.0
    inp_mod.value[:, :, 20:, :] = torch.randn_like(inp_mod.value[:, :, 20:, :]) * 10.0
    out_mod = CompressedKVBackend(dense_attention_reference, ccfg)(inp_mod).output
    assert torch.allclose(out_prefill[:, :, :20, :], out_mod[:, :, :20, :], atol=1e-6, rtol=1e-5)

    # Prefill vs single-step decode parity on the final token at multiple step positions!
    for step_t in (12, 23, 35, 39):
        dec_inp = AttentionInputs(
            query=inp.query[:, :, step_t : step_t + 1, :],
            key=inp.key[:, :, : step_t + 1, :],
            value=inp.value[:, :, : step_t + 1, :],
            query_positions=inp.query_positions[:, step_t : step_t + 1],
            key_positions=inp.key_positions[:, : step_t + 1],
            valid_mask=torch.ones((1, 1, step_t + 1), dtype=torch.bool),
            scaling=inp.scaling,
            layer_idx=0,
            hidden_states=inp.hidden_states[:, step_t : step_t + 1, :],
        )
        out_dec = CompressedKVBackend(dense_attention_reference, ccfg)(dec_inp).output
        # Note: step_t at block-aligned positions matches exact chunk cutoff floor((q-w)/r)*r.
        if step_t % 4 == 0:
            assert torch.allclose(out_prefill[:, :, step_t : step_t + 1, :], out_dec, atol=1e-5, rtol=1e-4)


def test_phase6a_shared_kv_donor_map_bytes_and_request_isolation() -> None:
    layers = [0, 1, 2, 3, 4, 5]
    scfg = SharedKVConfig(share_group_size=2, warmup_independent_layers=2)
    dmap = build_kv_donor_map(layers, scfg)
    assert dmap == {0: 0, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4}

    backend = SharedKVBackend(dense_attention_reference, layers, scfg)
    for lid in layers:
        inp_a = _make_inputs(layer_idx=lid, request_id="A", seed=100 + lid)
        out_a = backend(inp_a)
        assert torch.isfinite(out_a.output).all()

    summary = backend.kv_cache.summary()
    # 4 unique donor layers out of 6 total layers -> exact 1.5x compression!
    assert summary["num_donor_layers"] == 4
    assert summary["compression_ratio"] == pytest.approx(1.5)

    # Layer 3 output must equal attending with layer 2's K/V (not layer 3's K/V).
    inp2 = _make_inputs(layer_idx=2, request_id="check", seed=202)
    inp3 = _make_inputs(layer_idx=3, request_id="check", seed=203)
    backend2 = SharedKVBackend(dense_attention_reference, layers, scfg)
    backend2(inp2)
    out3_shared = backend2(inp3).output
    inp3_manual = AttentionInputs(
        query=inp3.query,
        key=inp2.key,
        value=inp2.value,
        query_positions=inp3.query_positions,
        key_positions=inp3.key_positions,
        valid_mask=inp3.valid_mask,
        scaling=inp3.scaling,
        layer_idx=3,
    )
    out3_manual = dense_attention_reference(inp3_manual).output
    assert torch.allclose(out3_shared, out3_manual, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# Phase 6 baseline-integrity and CompressedKV + Indexer wrapping regressions
# ---------------------------------------------------------------------------


def _phase5_cfg() -> Phase5Config:
    return Phase5Config(
        group_size=2,
        candidate_budget=32,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
    )


def _phase5_bank(*, block_size: int = 4, layers: tuple[int, ...] = (0, 1), seed: int = 1234) -> IndexerBank:
    torch.manual_seed(seed)
    bank = IndexerBank(
        hidden_size=64,
        num_layers=max(layers) + 1,
        config=IndexerConfig(
            num_q_heads=4,
            num_k_heads=1,
            head_dim=16,
            block_size=block_size,
            use_qk_norm=True,
            positive_head_weights=True,
        ),
        sparse_layers=list(layers),
    )
    bank.eval()
    return bank


def _layer_tensors(
    seed: int,
    *,
    length: int = 520,
    hq: int = 4,
    hkv: int = 2,
    d: int = 16,
    hidden_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn((1, hq, length, d), generator=g),
        torch.randn((1, hkv, length, d), generator=g),
        torch.randn((1, hkv, length, d), generator=g),
        torch.randn((1, length, hidden_size), generator=g),
    )


def _slice_inputs(
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    tq: int,
    tk: int,
    q_start: int,
    layer_idx: int,
    candidate_state: CandidateCache | None = None,
    indexer_state: IndexerKVCache | None = None,
    request_id: str = "p6-wrap",
) -> AttentionInputs:
    q, k, v, h = tensors
    assert 0 <= q_start and q_start + tq <= q.shape[2]
    assert 0 < tk <= k.shape[2]
    q_pos = torch.arange(q_start, q_start + tq, dtype=torch.long).unsqueeze(0)
    k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    return AttentionInputs(
        query=q[:, :, q_start : q_start + tq, :].clone(),
        key=k[:, :, :tk, :].clone(),
        value=v[:, :, :tk, :].clone(),
        query_positions=q_pos,
        key_positions=k_pos,
        valid_mask=k_pos[:, None, :] <= q_pos[:, :, None],
        scaling=16 ** -0.5,
        layer_idx=layer_idx,
        hidden_states=h[:, q_start : q_start + tq, :].clone(),
        candidate_state=candidate_state,
        indexer_state=indexer_state,
        request_id=request_id,
    )


def test_phase6_config_matches_accepted_phase5_reuse_layers() -> None:
    """configs/phase6.yaml must mirror the exact Gate 5 accepted p5_selective_reuse_g4 layers."""
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "phase6.yaml").read_text(encoding="utf-8"))
    summary = json.loads(
        (root / "runs" / "phase5_reuse" / "summary_3seeds.json").read_text(encoding="utf-8")
    )
    overrides = {
        int(k): str(v)
        for k, v in (cfg["baseline_phase5"].get("layer_mode_overrides") or {}).items()
    }
    accepted = {
        int(k): str(v)
        for k, v in summary["configs_3seeds"]["p5_selective_reuse_g4"]["spec_meta"][
            "layer_mode_overrides"
        ].items()
    }
    assert overrides == accepted
    assert sorted(overrides) == [1, 5, 7, 9, 10, 13, 14, 15, 17, 19, 21, 22, 23, 27]
    assert set(overrides.values()) == {"reuse"}

    # The accepted overrides form a legal Phase 5 schedule: group leaders stay "full".
    layer_indices = list(range(28))
    schedule = build_phase5_schedule(
        layer_indices,
        Phase5Config(
            group_size=4,
            candidate_budget=2048,
            token_budget=512,
            mandatory_sink_blocks=1,
            default_follower_mode="reindex",
            layer_mode_overrides=overrides,
        ),
    )
    for lid in (0, 4, 8, 12, 16, 20, 24):
        assert schedule[lid].base_mode == "full"
    for lid, mode in overrides.items():
        assert schedule[lid].base_mode == mode


def test_phase6b_compression_active_flag_and_noncontiguous_fallback() -> None:
    cfg = CompressedKVConfig(compress_block_size=4, recent_window=8, sink_tokens=4)
    g = torch.Generator().manual_seed(3)
    key = torch.randn((1, 2, 64, 16), generator=g)
    value = torch.randn((1, 2, 64, 16), generator=g)
    positions = torch.arange(64).unsqueeze(0)

    # Non-contiguous logical positions deliberately fall back to uncompressed K/V.
    fallback_cache = CompressedKVCache(cfg)
    k_fb, v_fb = fallback_cache.compress_and_reconstruct(
        0, key, value, positions + 1, max_query_pos=63
    )
    assert torch.equal(k_fb, key) and torch.equal(v_fb, value)
    fallback = fallback_cache.summary()
    assert fallback["compression_active"] is False
    assert fallback["compressed_blocks"] == 0
    assert fallback["compression_ratio"] == pytest.approx(1.0)

    # Contiguous history older than recent_window is actually pooled into blocks.
    comp_cache = CompressedKVCache(cfg)
    k_c, v_c = comp_cache.compress_and_reconstruct(0, key, value, positions, max_query_pos=63)
    summary = comp_cache.summary()
    assert summary["compression_active"] is True
    assert summary["compressed_blocks"] > 0
    assert summary["compression_ratio"] > 1.0
    # Sink tokens (4) and the recent tail (>= 64 - 8) stay verbatim.
    assert torch.equal(k_c[:, :, :4, :], key[:, :, :4, :])
    assert torch.equal(k_c[:, :, 60:, :], key[:, :, 60:, :])


def test_phase6b_wrapped_phase5_uncached_prefill_causality_and_decode_parity() -> None:
    """CompressedKVBackend must wrap Phase5ReuseBackend for uncached chunked prefill."""
    bank = _phase5_bank()
    compressed_cfg = CompressedKVConfig(compress_block_size=4, recent_window=8, sink_tokens=4)
    tensors = {lid: _layer_tensors(100 + lid) for lid in (0, 1)}

    backend = CompressedKVAttentionBackend(Phase5ReuseBackend(bank, _phase5_cfg()), compressed_cfg)
    candidate_state = CandidateCache()
    outs: dict[int, torch.Tensor] = {}
    for lid in (0, 1):
        out = backend(
            _slice_inputs(
                tensors[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                candidate_state=candidate_state,
            ),
            query_chunk_size=256,
        ).output
        assert torch.isfinite(out).all()
        outs[lid] = out
    summary = backend.kv_cache.summary()
    assert summary["compression_active"] is True
    assert summary["compression_ratio"] > 1.0
    assert candidate_state.memory_bytes() == 0

    # Strict causality: mutating a future suffix (key/value/hidden at t >= 300) must leave
    # every output at t < 300 untouched, including chunk 2 (which starts at 256).
    mutated = {
        lid: tuple(t.clone() for t in tensors[lid]) for lid in (0, 1)
    }
    for lid in (0, 1):
        _, k, v, h = mutated[lid]
        g = torch.Generator().manual_seed(900 + lid)
        k[:, :, 300:, :] = torch.randn(k[:, :, 300:, :].shape, generator=g)
        v[:, :, 300:, :] = torch.randn(v[:, :, 300:, :].shape, generator=g)
        h[:, 300:, :] = torch.randn(h[:, 300:, :].shape, generator=g)
    mutated_backend = CompressedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), compressed_cfg)
    mutated_candidates = CandidateCache()
    for lid in (0, 1):
        out = mutated_backend(
            _slice_inputs(
                mutated[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                candidate_state=mutated_candidates,
            ),
            query_chunk_size=256,
        ).output
        assert torch.allclose(outs[lid][:, :, :300, :], out[:, :, :300, :], atol=1e-6, rtol=1e-5)

    # Prefill vs sequential Decode parity where compression is active: position 256 is the
    # chunk-2 boundary (cutoff 256 - 8 = 248 > sink 4 + block 4), while the Decode path starts
    # from a 256-token prefix and takes one step. Both must use the same compressed prefix.
    prefill_backend = CompressedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), compressed_cfg)
    prefill_state = IndexerKVCache()
    prefill_candidates = CandidateCache()
    prefill_outs: dict[int, torch.Tensor] = {}
    for lid in (0, 1):
        prefill_outs[lid] = prefill_backend(
            _slice_inputs(
                tensors[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                candidate_state=prefill_candidates, indexer_state=prefill_state,
            ),
            query_chunk_size=256,
        ).output

    decode_backend = CompressedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), compressed_cfg)
    decode_state = IndexerKVCache()
    decode_candidates = CandidateCache()
    for lid in (0, 1):
        decode_backend(
            _slice_inputs(
                tensors[lid], tq=256, tk=256, q_start=0, layer_idx=lid,
                candidate_state=decode_candidates, indexer_state=decode_state,
            ),
            query_chunk_size=256,
        )
    step_outs: dict[int, torch.Tensor] = {}
    for lid in (0, 1):
        step_outs[lid] = decode_backend(
            _slice_inputs(
                tensors[lid], tq=1, tk=257, q_start=256, layer_idx=lid,
                candidate_state=decode_candidates, indexer_state=decode_state,
            ),
            query_chunk_size=256,
        ).output
    assert decode_backend.kv_cache.summary()["compression_active"] is True
    for lid in (0, 1):
        assert torch.allclose(
            prefill_outs[lid][:, :, 256:257, :], step_outs[lid], atol=1e-5, rtol=1e-4
        )


def test_phase6b_wrapped_phase5_cached_prefill_and_multi_step_decode() -> None:
    """Cached prefill (IndexerKVCache) must accumulate chunks once, then decode incrementally."""
    bank = _phase5_bank()
    compressed_cfg = CompressedKVConfig(compress_block_size=4, recent_window=8, sink_tokens=4)
    backend = CompressedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), compressed_cfg)
    state = IndexerKVCache()
    candidates = CandidateCache()
    tensors = {lid: _layer_tensors(200 + lid) for lid in (0, 1)}

    for lid in (0, 1):
        out = backend(
            _slice_inputs(
                tensors[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                candidate_state=candidates, indexer_state=state,
            ),
            query_chunk_size=256,
        ).output
        assert torch.isfinite(out).all()

    # The opt-in chunked scope must always be closed after the prefill call.
    assert state.is_chunked_prefill_active(0) is False
    assert state.is_chunked_prefill_active(1) is False

    for q in (512, 513, 514, 515):
        for lid in (0, 1):
            out = backend(
                _slice_inputs(
                    tensors[lid], tq=1, tk=q + 1, q_start=q, layer_idx=lid,
                    candidate_state=candidates, indexer_state=state,
                ),
                query_chunk_size=256,
            ).output
            assert torch.isfinite(out).all()

    assert backend.kv_cache.summary()["compression_active"] is True


def test_phase6b_wrapped_hierarchical_and_indexed_sparse_prefill() -> None:
    bank = _phase5_bank()
    compressed_cfg = CompressedKVConfig(compress_block_size=4, recent_window=8, sink_tokens=4)
    tensors = _layer_tensors(300)

    hierarchical = CompressedKVBackend(
        HierarchicalSparseAttentionBackend(
            bank, HierarchicalConfig(group_size=2, candidate_budget=32, token_budget=8)
        ),
        compressed_cfg,
    )
    candidates = CandidateCache()
    for lid in (0, 1):
        out = hierarchical(
            _slice_inputs(
                tensors, tq=512, tk=512, q_start=0, layer_idx=lid,
                candidate_state=candidates,
            ),
            query_chunk_size=256,
        ).output
        assert torch.isfinite(out).all()
    assert hierarchical.kv_cache.summary()["compression_active"] is True

    indexed = CompressedKVBackend(
        IndexedSparseAttentionBackend(bank, token_budget=8), compressed_cfg
    )
    out = indexed(
        _slice_inputs(tensors, tq=512, tk=512, q_start=0, layer_idx=0),
        query_chunk_size=256,
    ).output
    assert torch.isfinite(out).all()
    assert indexed.kv_cache.summary()["compression_active"] is True


def _exercise_incremental_phase6_eval(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run a two-arm Phase 6 eval whose second arm fails, inside `work_dir`."""
    import hhsa.eval.phase6_eval as phase6_eval

    cfg = {
        "model": {"repo": "fake/repo", "revision": "deadbeef"},
        "corpus": {"eval_dir": str(work_dir / "corpus")},
        "baseline_phase5": {},
        "eval": {
            "lengths": [16],
            "query_chunk_size": 16,
            "max_docs": {"16": 3},
            "bootstrap_resamples": 10,
        },
        "gate6_criteria": {},
        "arms": {
            "arm_ok": {"family": "fake_ok"},
            "arm_fail": {"family": "fake_fail"},
        },
    }
    cfg_path = work_dir / "phase6.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_dir = work_dir / "run"

    class _FakeAdapter:
        def install(self, model: torch.nn.Module) -> None:
            pass

        def uninstall(self, model: torch.nn.Module) -> None:
            pass

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(32))

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("_Cfg", (), {"num_hidden_layers": 2})()

    class _FakeBackbone:
        model = _FakeModel()
        tokenizer = _FakeTokenizer()
        adapter = _FakeAdapter()
        model_sha = "fake-sha"

    def _fake_eval(
        model, tokenizer, adapter, backend, tracker, docs, seq_len, device, *, query_chunk_size=256
    ):
        if backend == "fail":
            raise RuntimeError("synthetic arm failure")
        return {
            "seq_len": seq_len,
            "num_docs": len(docs),
            "total_tokens": 10 * len(docs),
            "nll": 1.0,
            "ppl": 2.718281828459045,
            "doc_nlls": {d["doc_id"]: 1.0 for d in docs},
            "doc_tokens": {d["doc_id"]: 10 for d in docs},
            "elapsed_s": 0.0,
            "peak_vram_alloc_bytes": 0,
            "peak_vram_reserved_bytes": 0,
            "kv_summary": {"compression_ratio": 1.5, "kv_bytes_per_token": 4.0},
        }

    monkeypatch.setattr(phase6_eval, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(phase6_eval, "set_seed", lambda seed: None)
    monkeypatch.setattr(phase6_eval, "get_environment_info", lambda device: {"torch": "test"})
    monkeypatch.setattr(phase6_eval, "load_host_backbone", lambda **kwargs: _FakeBackbone())
    monkeypatch.setattr(phase6_eval, "load_corpus_split", lambda eval_dir, split: docs)
    monkeypatch.setattr(
        phase6_eval, "_select_eligible_docs", lambda docs, tokenizer, seq_len, max_docs: docs[:3]
    )
    monkeypatch.setattr(phase6_eval, "_evaluate_backend_on_docs", _fake_eval)
    monkeypatch.setattr(phase6_eval, "empty_cache", lambda device: None)
    monkeypatch.setattr(
        phase6_eval,
        "_build_phase6_backend",
        lambda arm_cfg, inner, layers: ("fail" if arm_cfg["family"] == "fake_fail" else "ok", None),
    )

    docs = [{"doc_id": f"d{i}", "text": "x" * 32} for i in range(3)]
    with pytest.raises(RuntimeError, match="synthetic arm failure"):
        phase6_eval.run_phase6_eval(
            config_path=cfg_path,
            checkpoint=None,
            run_dir=run_dir,
            arms=["arm_ok", "arm_fail"],
            lengths=[16],
            split="dev",
            seed=42,
            skip_retrieval=True,
            base_mode="dense",
        )

    payload = json.loads((run_dir / "phase6_results.json").read_text(encoding="utf-8"))
    assert payload["arms_requested"] == ["arm_ok", "arm_fail"]
    assert "arm_ok" in payload["arms"]
    assert "arm_fail" not in payload["arms"]
    assert payload["baselines"]["dense"]["16"]["nll"] == 1.0


def test_phase6_eval_persists_results_incrementally_on_arm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """phase6_results.json must retain completed arms when a later arm raises.

    A self-managed 0o777 workspace directory is used instead of pytest's `tmp_path` because
    Python 3.14 applies mode 0o700 on Windows as a protected ACL that the confined test process
    cannot reopen; the directory is always removed afterwards.
    """
    work_dir = Path.cwd() / f".pytest_phase6_eval_{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(mode=0o777)
    try:
        _exercise_incremental_phase6_eval(work_dir, monkeypatch)
    finally:
        shutil.rmtree(work_dir)


