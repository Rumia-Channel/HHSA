"""Wave 1 Step 1a tests: opt-in B1/A2 Phase 5 fast runtime equivalence and scaffolding.

Everything here is opt-in (`Phase5Config(fast_runtime=True)`); the legacy general path is
exercised side by side and must stay bit-identical whenever the fast preconditions hold.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache

import hhsa.core.phase5_reuse as p5
from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.cache.candidate_cache import CandidateCache, CandidatePoolEntry
from hhsa.core.compressor import compress_keys_to_blocks
from hhsa.core.contracts import AttentionInputs
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache
from hhsa.core.phase5_reuse import (
    Phase5Config,
    Phase5ReuseBackend,
    _fast_dense_slots,
    _fast_n_blocks_q,
    _fast_select_block_mask,
    _fast_select_candidate_slots,
    _fast_slots_from_mask,
    _fast_tail_and_budget,
)
from hhsa.core.selector import select_topk_blocks_from_scores
from hhsa.core.sparse_attention import (
    expand_block_slots_to_token_slots,
    run_sparse_core_chunk,
)
from hhsa.utils.device import set_seed

BLOCK_SIZE = 4
TOKEN_BUDGET = 8
CANDIDATE_BUDGET = 16
GROUP_SIZE = 4
# p5_selective_reuse_g4-style schedule: leader, reuse, reindex, reuse.
LAYER_OVERRIDES = {2: "reindex"}


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _tiny_qwen3(seed: int = 42, *, num_layers: int = 4, impl: str = "sdpa") -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = impl
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _tiny_bank(model: Qwen3ForCausalLM, *, block_size: int = BLOCK_SIZE, seed: int = 11) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=float(spec.rope_theta),
        block_size=block_size,
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(spec, cfg)
    bank.eval()
    return bank


def _backend(
    bank: IndexerBank,
    *,
    fast: bool,
    strict_validation: bool = True,
    adaptive_mode: str = "fixed",
    token_budget: int = TOKEN_BUDGET,
    candidate_budget: int = CANDIDATE_BUDGET,
    overrides: dict[int, str] | None = LAYER_OVERRIDES,
) -> Phase5ReuseBackend:
    cfg = Phase5Config(
        group_size=GROUP_SIZE,
        candidate_budget=candidate_budget,
        token_budget=token_budget,
        default_follower_mode="reuse",
        layer_mode_overrides=dict(overrides) if overrides else None,
        adaptive_mode=adaptive_mode,
        fast_runtime=fast,
        strict_validation=strict_validation,
    )
    return Phase5ReuseBackend(bank, cfg)


@torch.no_grad()
def _prefill(
    model: Qwen3ForCausalLM,
    bank: IndexerBank,
    ids: torch.LongTensor,
    *,
    fast: bool,
    query_chunk_size: int | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    doc_ids: torch.LongTensor | None = None,
    strict_validation: bool = True,
) -> torch.Tensor:
    adapter = Qwen3Adapter(
        query_chunk_size=query_chunk_size,
        attention_backend=_backend(
            bank, fast=fast, strict_validation=strict_validation
        ),
    )
    adapter.install(model)
    try:
        with adapter.request_context("wave1", doc_ids=doc_ids):
            out = model(
                input_ids=ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).logits
    finally:
        adapter.uninstall(model)
    return out


@torch.no_grad()
def _decode(
    model: Qwen3ForCausalLM,
    bank: IndexerBank,
    ids: torch.LongTensor,
    *,
    n_prefill: int,
    steps: int,
    fast: bool,
) -> torch.Tensor:
    adapter = Qwen3Adapter(attention_backend=_backend(bank, fast=fast))
    adapter.install(model)
    cache = DynamicCache()
    try:
        model(input_ids=ids[:, :n_prefill], cache=cache, use_cache=True)
        outs: list[torch.Tensor] = []
        for step in range(n_prefill, n_prefill + steps):
            outs.append(
                model(input_ids=ids[:, step : step + 1], cache=cache, use_cache=True).logits
            )
    finally:
        adapter.uninstall(model)
    return torch.cat(outs, dim=1)


def _capture_layer_masks(
    model: Qwen3ForCausalLM,
    bank: IndexerBank,
    ids: torch.LongTensor,
    *,
    fast: bool,
) -> list[tuple[int, torch.Tensor]]:
    """Run a prefill while recording the exact token-selection mask each layer used."""
    records: list[tuple[int, torch.Tensor]] = []
    original = p5.run_sparse_core_chunk

    def patched(**kwargs):  # type: ignore[no-untyped-def]
        mask = kwargs.get("sel_mask")
        slots = kwargs.get("sel_slots")
        if mask is None and slots is not None:
            slot_long = slots.to(torch.long)
            tk = int(kwargs["key_positions"].shape[1])
            build = torch.zeros(
                (slot_long.shape[0], slot_long.shape[1], tk + 1), dtype=torch.bool
            )
            index = torch.where(
                slot_long >= 0, slot_long, torch.full_like(slot_long, tk)
            )
            build.scatter_(dim=-1, index=index, src=slot_long >= 0)
            mask = build[..., :tk]
        assert mask is not None
        records.append((int(kwargs["layer_idx"]), mask.detach().clone()))
        return original(**kwargs)

    p5.run_sparse_core_chunk = patched  # type: ignore[assignment]
    try:
        _prefill(model, bank, ids, fast=fast)
    finally:
        p5.run_sparse_core_chunk = original  # type: ignore[assignment]
    return records


def _count_fast_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    original = p5.Phase5ReuseBackend._forward_fast

    def counting(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls[0] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(p5.Phase5ReuseBackend, "_forward_fast", counting)
    return calls


# ---------------------------------------------------------------------------
# (a) Exact numerical equivalence: prefill, chunked prefill, decode boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tq", [64, 128, 257])
def test_fast_runtime_prefill_matches_legacy_exactly(tq: int) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(3)
    ids = torch.randint(0, 256, (1, tq))

    ref = _prefill(model, bank, ids, fast=False)
    got = _prefill(model, bank, ids, fast=True)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)
    assert torch.equal(got, ref), (got - ref).abs().max().item()

    ref_chunked = _prefill(model, bank, ids, fast=False, query_chunk_size=7)
    got_chunked = _prefill(model, bank, ids, fast=True, query_chunk_size=7)
    torch.testing.assert_close(got_chunked, ref_chunked, atol=1e-5, rtol=1e-4)
    assert torch.equal(got_chunked, ref_chunked)


@pytest.mark.parametrize("n_prefill", [29, 30, 31, 32, 33, 34, 35])
def test_fast_runtime_decode_matches_legacy_at_block_boundaries(n_prefill: int) -> None:
    """`tk % r` cycles through 0..3 while stepping across completed-block boundaries."""
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(5)
    ids = torch.randint(0, 256, (1, 64))

    ref = _decode(model, bank, ids, n_prefill=n_prefill, steps=6, fast=False)
    got = _decode(model, bank, ids, n_prefill=n_prefill, steps=6, fast=True)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)
    assert torch.equal(got, ref), (got - ref).abs().max().item()


def test_fast_runtime_dense_limit_q_lt_k_matches_legacy() -> None:
    """`q + 1 <= K` rows take the Dense-limit override; both paths must agree exactly."""
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(9)
    ids = torch.randint(0, 256, (1, 24))  # q = 0..23 spans the K=8 dense boundary

    ref = _prefill(model, bank, ids, fast=False)
    got = _prefill(model, bank, ids, fast=True)
    assert torch.equal(got, ref), (got - ref).abs().max().item()


def test_fast_runtime_selected_token_sets_are_bit_exact() -> None:
    """The per-layer token selection masks must be identical, not merely numerically close."""
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(13)
    ids = torch.randint(0, 256, (1, 96))

    ref = _capture_layer_masks(model, bank, ids, fast=False)
    got = _capture_layer_masks(model, bank, ids, fast=True)
    assert [layer for layer, _ in ref] == [0, 1, 2, 3]
    assert [layer for layer, _ in got] == [0, 1, 2, 3]
    for (layer_ref, mask_ref), (layer_got, mask_got) in zip(ref, got):
        assert layer_ref == layer_got
        assert torch.equal(mask_ref, mask_got), f"layer {layer_ref} selection differs"
        # Causal sanity: never selects a future key, never exceeds the token budget.
        assert not mask_ref.triu(diagonal=1).any()
        assert int(mask_ref.sum(dim=-1).max()) <= TOKEN_BUDGET


def test_fast_select_block_mask_matches_legacy_selector_with_ties() -> None:
    """Block selection must match `select_topk_blocks_from_scores` even at exact ties."""
    set_seed(21)
    b, tq, n_blk = 1, 40, 12
    r = BLOCK_SIZE
    tk = 64
    scores = torch.rand((b, tq, n_blk))
    scores[:, :, 5:] = 0.0  # many exact score ties at the ReLU boundary
    query_positions = torch.arange(2, 2 + tq, dtype=torch.long).unsqueeze(0)
    key_positions = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    q_blk = torch.div(query_positions, r, rounding_mode="floor")
    k_blk = torch.div(key_positions, r, rounding_mode="floor")
    block_positions = torch.arange(n_blk, dtype=torch.long).unsqueeze(0) * r
    eligible = (
        torch.arange(n_blk, dtype=torch.long).view(1, 1, -1) < q_blk[:, :, None]
    )
    # True causal all-valid mask: num_valid == q_pos + 1, matching the fast path's regime.
    effective = key_positions[:, None, :] <= query_positions[:, :, None]
    token_to_block = torch.where(
        key_positions < n_blk * r,
        torch.div(key_positions, r, rounding_mode="floor"),
        torch.full_like(key_positions, -1),
    )

    q_blk_out, tail_count, dense_override = _fast_tail_and_budget(
        query_positions, token_budget=TOKEN_BUDGET, block_size=r
    )
    assert torch.equal(q_blk_out, q_blk)
    n_blocks_q = _fast_n_blocks_q(tail_count, token_budget=TOKEN_BUDGET, block_size=r)
    k_top = min(TOKEN_BUDGET // r, n_blk)

    fast_blocks = _fast_select_block_mask(
        scores, eligible, block_positions, n_blocks_q, dense_override, k_top=k_top
    )
    _sel_mask, legacy_blocks, _sel_pos = select_topk_blocks_from_scores(
        scores,
        block_positions,
        eligible,
        query_positions,
        key_positions,
        effective,
        token_to_block,
        TOKEN_BUDGET,
        r,
        is_contiguous_blocks=True,
        return_positions=False,
    )
    assert torch.equal(fast_blocks, legacy_blocks)


def test_fast_select_candidate_slots_matches_legacy_candidate_selector() -> None:
    from hhsa.core.hierarchical_indexer import select_topk_blocks_from_candidates

    set_seed(23)
    b, tq, m_cand = 1, 40, 4
    n_blk = 12
    r = BLOCK_SIZE
    tk = 64
    cand_slots = torch.tensor([[3, 1, -1, -1]], dtype=torch.long).repeat(tq, 1).unsqueeze(0)
    cand_slots = cand_slots.expand(b, tq, m_cand).clone()
    scores = torch.rand((b, tq, m_cand))
    scores[:, :, 2:] = 0.0
    query_positions = torch.arange(2, 2 + tq, dtype=torch.long).unsqueeze(0)
    key_positions = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    q_blk = torch.div(query_positions, r, rounding_mode="floor")
    k_blk = torch.div(key_positions, r, rounding_mode="floor")
    eligible = (
        torch.arange(n_blk, dtype=torch.long).view(1, 1, -1) < q_blk[:, :, None]
    )
    effective = key_positions[:, None, :] <= query_positions[:, :, None]
    token_to_block = (
        torch.div(key_positions, r, rounding_mode="floor") % n_blk
    )
    block_positions = torch.arange(n_blk, dtype=torch.long).unsqueeze(0) * r
    cand_elig = (cand_slots >= 0) & (cand_slots < q_blk[:, :, None])

    q_blk_out, tail_count, dense_override = _fast_tail_and_budget(
        query_positions, token_budget=TOKEN_BUDGET, block_size=r
    )
    assert torch.equal(q_blk_out, q_blk)
    n_blocks_q = _fast_n_blocks_q(tail_count, token_budget=TOKEN_BUDGET, block_size=r)
    slot_width = min(TOKEN_BUDGET // r, n_blk)
    k_top = min(slot_width, m_cand)

    fast_slots = _fast_select_candidate_slots(
        scores,
        cand_slots,
        cand_elig,
        n_blocks_q,
        dense_override,
        k_top=k_top,
        slot_width=slot_width,
        q_blk=q_blk,
    )
    _mask, legacy_blocks, _pos = select_topk_blocks_from_candidates(
        scores,
        cand_slots,
        cand_slots,
        cand_elig,
        eligible,
        query_positions,
        key_positions,
        effective,
        token_to_block,
        TOKEN_BUDGET,
        r,
        is_contiguous_blocks=True,
        return_positions=False,
    )
    fast_blocks = torch.zeros((b, tq, n_blk + 1), dtype=torch.bool)
    valid = fast_slots >= 0
    index = torch.where(valid, fast_slots, torch.full_like(fast_slots, n_blk))
    fast_blocks.scatter_(dim=-1, index=index, src=valid)
    fast_blocks = fast_blocks[..., :n_blk] & eligible
    assert torch.equal(fast_blocks, legacy_blocks & eligible)


# ---------------------------------------------------------------------------
# (b) Prefill vs sequential decode under the fast runtime
# ---------------------------------------------------------------------------


def test_fast_runtime_prefill_equals_sequential_decode() -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(31)
    ids = torch.randint(0, 256, (1, 40))

    full = _prefill(model, bank, ids, fast=True)
    seq = _decode(model, bank, ids, n_prefill=8, steps=32, fast=True)
    torch.testing.assert_close(seq, full[:, 8:, :], atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# (c) Causality: perturbing the future suffix leaves the prefix untouched
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fast", [False, True])
def test_fast_runtime_causality_under_suffix_perturbation(fast: bool) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(37)
    ids = torch.randint(0, 256, (1, 64))
    perturbed = ids.clone()
    perturbed[:, 48:] = (perturbed[:, 48:] + 7) % 256

    base = _prefill(model, bank, ids, fast=fast)
    other = _prefill(model, bank, perturbed, fast=fast)
    torch.testing.assert_close(base[:, :48, :], other[:, :48, :], atol=1e-6, rtol=1e-6)
    assert not torch.equal(base[:, 48:, :], other[:, 48:, :])


# ---------------------------------------------------------------------------
# (d) Fallback correctness for every unsupported fast-path input
# ---------------------------------------------------------------------------


def test_fast_runtime_falls_back_for_batch_padding_packing_and_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(41)
    ids = torch.randint(0, 256, (1, 40))

    cases: list[tuple[str, dict]] = [
        ("batch>1", {"ids": torch.randint(0, 256, (2, 40))}),
        (
            "padded mask",
            {
                "ids": ids,
                "attention_mask": torch.cat(
                    [torch.zeros(1, 6, dtype=torch.long), torch.ones(1, 34, dtype=torch.long)],
                    dim=1,
                ),
            },
        ),
        ("doc_ids", {"ids": ids, "doc_ids": torch.zeros_like(ids)}),
        (
            "non-contiguous positions",
            {"ids": ids, "position_ids": torch.arange(40).add(1).unsqueeze(0)},
        ),
    ]
    for name, case in cases:
        calls = _count_fast_calls(monkeypatch)
        kwargs = dict(case)
        ids_case = kwargs.pop("ids")
        ref = _prefill(model, bank, ids_case, fast=False, **kwargs)
        calls[0] = 0
        got = _prefill(model, bank, ids_case, fast=True, **kwargs)
        assert calls[0] == 0, f"{name} must not enter the fast runtime"
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)
        assert torch.isfinite(got).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"adaptive_mode": "query_drift_reuse"},
        {"token_budget": 0},
        {"overrides": None, "adaptive_mode": "cand_score_margin_refresh"},
    ],
)
def test_fast_runtime_falls_back_for_adaptive_and_zero_budget(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(43)
    ids = torch.randint(0, 256, (1, 40))
    calls = _count_fast_calls(monkeypatch)
    backend = _backend(bank, fast=True, **kwargs)
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    try:
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=False).logits
    finally:
        adapter.uninstall(model)
    assert calls[0] == 0
    assert torch.isfinite(out).all()


def test_fast_runtime_eager_4d_mask_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Eager attention hands over a 4D causal mask, so `all_valid_mask` is False -> legacy."""
    model = _tiny_qwen3(impl="eager")
    bank = _tiny_bank(model)
    set_seed(47)
    ids = torch.randint(0, 256, (1, 32))
    calls = _count_fast_calls(monkeypatch)
    ref = _prefill(model, bank, ids, fast=False)
    calls[0] = 0
    got = _prefill(model, bank, ids, fast=True)
    assert calls[0] == 0
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# (e) Fixed-reuse followers skip `project_k_raw` and `IndexerKVCache`
# ---------------------------------------------------------------------------


def test_fast_runtime_reuse_followers_skip_indexer_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hhsa.core.indexer import TokenIndexer

    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(53)
    ids = torch.randint(0, 256, (1, 40))

    projected_layers: list[int] = []
    block_layers: list[int] = []
    original_project = TokenIndexer.project_k_raw
    original_update = IndexerKVCache.update_blocks

    current = {"layer": -1}

    def project(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        projected_layers.append(current["layer"])
        return original_project(self, *args, **kwargs)

    def update(self, layer_idx, *args, **kwargs):  # type: ignore[no-untyped-def]
        block_layers.append(int(layer_idx))
        return original_update(self, layer_idx, *args, **kwargs)

    monkeypatch.setattr(TokenIndexer, "project_k_raw", project)
    monkeypatch.setattr(IndexerKVCache, "update_blocks", update)
    # Track which layer is projecting by watching the layer plan order.
    original_fast = p5.Phase5ReuseBackend._forward_fast

    def fast(self, inputs, **kwargs):  # type: ignore[no-untyped-def]
        current["layer"] = int(inputs.layer_idx)
        return original_fast(self, inputs, **kwargs)

    monkeypatch.setattr(p5.Phase5ReuseBackend, "_forward_fast", fast)

    backend = _backend(bank, fast=True)
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    try:
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
    finally:
        adapter.uninstall(model)

    # Leader (0) and the reindex follower (2) need their own Indexer keys/state.
    assert projected_layers == [0, 2], projected_layers
    assert block_layers == [0, 2], block_layers


def test_fast_runtime_legacy_still_projects_every_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hhsa.core.indexer import TokenIndexer

    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(59)
    ids = torch.randint(0, 256, (1, 40))
    calls = [0]
    original_project = TokenIndexer.project_k_raw

    def project(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls[0] += 1
        return original_project(self, *args, **kwargs)

    monkeypatch.setattr(TokenIndexer, "project_k_raw", project)
    _prefill(model, bank, ids, fast=False)
    assert calls[0] == 4  # all four layers, unchanged legacy behaviour


# ---------------------------------------------------------------------------
# (f) IndexerKVCache doubling capacity growth across > 300 blocks
# ---------------------------------------------------------------------------


def test_indexer_cache_preallocated_growth_matches_legacy_across_300_blocks() -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(61)
    layer = bank.get_layer(0)
    tk = 1400  # 350 completed r=4 blocks
    hidden = torch.randn(1, tk, 64)
    positions = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    all_valid = torch.ones(1, tk, dtype=torch.bool)
    raw_k = layer.project_k_raw(hidden)

    single = IndexerKVCache()
    single_keys, single_pos, single_valid = single.update_blocks(
        0,
        raw_k,
        positions,
        all_valid,
        block_size=BLOCK_SIZE,
        k_norm=layer.k_norm,
        rope_theta=layer.config.rope_theta,
        expected_tk=tk,
    )
    assert single_keys.shape[2] == 350
    assert single.active_block_count(0) == 350
    assert int(single_valid.sum()) == 350
    assert torch.equal(single_pos[0], torch.arange(350) * BLOCK_SIZE)

    # Grow one block at a time (many reallocations) and compare with the single-shot result.
    grown = IndexerKVCache()
    for step in range(1, tk + 1):
        out = grown.update_blocks(
            0,
            raw_k[:, :, step - 1 : step, :],
            positions[:, step - 1 : step],
            all_valid[:, step - 1 : step],
            block_size=BLOCK_SIZE,
            k_norm=layer.k_norm,
            rope_theta=layer.config.rope_theta,
            expected_tk=step,
        )
    grown_keys, grown_pos, grown_valid = out
    assert grown_keys.shape[2] == 350
    assert torch.equal(grown_pos, single_pos)
    assert torch.equal(grown_valid, single_valid)
    torch.testing.assert_close(grown_keys, single_keys, atol=1e-6, rtol=1e-6)

    # Active logical accounting stays exact; capacity headroom is reported separately.
    assert single.used_bytes() == single.memory_bytes()
    assert single.allocated_bytes() >= single.memory_bytes()

    # And the completed blocks match the stateless reference compressor.
    reference = compress_keys_to_blocks(
        raw_k,
        positions,
        positions,
        torch.ones(1, tk, tk, dtype=torch.bool),
        BLOCK_SIZE,
        k_norm=layer.k_norm,
        rope_theta=layer.config.rope_theta,
    )
    assert reference.num_blocks == 350
    torch.testing.assert_close(single_keys, reference.block_keys, atol=1e-6, rtol=1e-6)


def test_indexer_cache_chunked_prefill_semantics_preserved() -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(67)
    layer = bank.get_layer(0)
    tk = 64
    hidden = torch.randn(1, tk, 64)
    positions = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    all_valid = torch.ones(1, tk, dtype=torch.bool)
    raw_k = layer.project_k_raw(hidden)

    cache = IndexerKVCache()
    cache.begin_chunked_prefill(0, tk)
    for start in range(0, tk, 13):
        end = min(start + 13, tk)
        out = cache.update_blocks(
            0,
            raw_k[:, :, start:end, :],
            positions[:, start:end],
            all_valid[:, start:end],
            block_size=BLOCK_SIZE,
            k_norm=layer.k_norm,
            rope_theta=layer.config.rope_theta,
            expected_tk=tk,
        )
    cache.end_chunked_prefill(0)
    keys, blk_pos, blk_valid = out
    assert keys.shape[2] == tk // BLOCK_SIZE
    assert torch.equal(blk_pos[0], torch.arange(tk // BLOCK_SIZE) * BLOCK_SIZE)
    assert bool(blk_valid.all())


# ---------------------------------------------------------------------------
# (g) expand_block_slots_to_token_slots unit coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tk", [16, 17, 18, 19])
@pytest.mark.parametrize("q", [0, 3, 7, 12, 15])
def test_expand_block_slots_handles_boundaries(tk: int, q: int) -> None:
    if q >= tk:
        pytest.skip("query outside sequence")
    r = BLOCK_SIZE
    q_pos = torch.tensor([[q]], dtype=torch.long)
    q_blk = q // r
    tail_count = min(q - q_blk * r + 1, TOKEN_BUDGET)
    n_blocks_q = max(0, TOKEN_BUDGET - tail_count) // r
    # A valid caller never selects more completed blocks than the residual budget allows.
    n_take = min(3, q_blk, n_blocks_q)
    block_slots = torch.full((1, 1, 4), -1, dtype=torch.long)
    if n_take > 0:
        chosen = torch.arange(q_blk - n_take, q_blk, dtype=torch.long)
        block_slots[0, 0, :n_take] = chosen

    slots = expand_block_slots_to_token_slots(
        block_slots, q_pos, tk, r, TOKEN_BUDGET
    )
    assert slots.dtype == torch.int32
    assert slots.shape[:2] == (1, 1)
    assert slots.shape[-1] <= TOKEN_BUDGET
    valid = slots[0, 0][slots[0, 0] >= 0].tolist()
    assert valid == sorted(valid)
    assert len(valid) == len(set(valid))
    # The mandatory causal tail is always present.
    tail = list(range(q_blk * r, q + 1))
    assert set(tail).issubset(set(valid))
    assert all(v <= q for v in valid)


def test_expand_block_slots_dense_override_selects_exact_prefix() -> None:
    q = 6
    slots = expand_block_slots_to_token_slots(
        torch.full((1, 1, 2), -1, dtype=torch.long),
        torch.tensor([[q]], dtype=torch.long),
        32,
        BLOCK_SIZE,
        TOKEN_BUDGET,
    )
    assert slots[0, 0][: q + 1].tolist() == list(range(q + 1))
    assert int((slots >= 0).sum()) == q + 1


def test_expand_block_slots_empty_and_negative_only() -> None:
    slots = expand_block_slots_to_token_slots(
        torch.full((1, 1, 3), -1, dtype=torch.long),
        torch.tensor([[1]], dtype=torch.long),
        32,
        BLOCK_SIZE,
        TOKEN_BUDGET,
    )
    # q=1 -> q_blk=0 -> only the tail 0..1, with no completed blocks.
    assert slots[0, 0][slots[0, 0] >= 0].tolist() == [0, 1]

    empty = expand_block_slots_to_token_slots(
        torch.full((1, 1, 0), -1, dtype=torch.long),
        torch.tensor([[1]], dtype=torch.long),
        32,
        BLOCK_SIZE,
        TOKEN_BUDGET,
    )
    assert empty.shape[-1] <= TOKEN_BUDGET
    assert empty[0, 0][empty[0, 0] >= 0].tolist() == [0, 1]

    nothing = expand_block_slots_to_token_slots(
        torch.full((1, 1, 2), -1, dtype=torch.long),
        torch.tensor([[3]], dtype=torch.long),
        32,
        BLOCK_SIZE,
        0,
    )
    assert nothing.shape[-1] == 0


def test_expand_block_slots_ignores_non_causal_and_out_of_range_slots() -> None:
    q = 5  # q_blk = 1, so slot 1 (tokens 4..7) is the tail block, slot 7 is future
    block_slots = torch.tensor([[[0, 1, 7, -1]]], dtype=torch.long)
    slots = expand_block_slots_to_token_slots(
        block_slots, torch.tensor([[q]], dtype=torch.long), 32, BLOCK_SIZE, TOKEN_BUDGET
    )
    valid = slots[0, 0][slots[0, 0] >= 0].tolist()
    assert valid == [0, 1, 2, 3, 4, 5]


def test_run_sparse_core_chunk_accepts_sel_slots_for_dense_mask() -> None:
    set_seed(71)
    b, hq, hkv, tq, tk, d = 1, 2, 1, 1, 8, 4
    q = torch.randn(b, hq, tq, d)
    k = torch.randn(b, hkv, tk, d)
    v = torch.randn(b, hkv, tk, d)
    key_positions = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    q_pos = torch.tensor([[tk - 1]], dtype=torch.long)
    from hhsa.kernels.torch_reference import repeat_kv

    k_rep_t = repeat_kv(k, hq // hkv).transpose(2, 3)
    v_rep = repeat_kv(v, hq // hkv)
    sel_slots = torch.tensor([[[0, 1, 2, 3, 4, 5, 6, 7]]], dtype=torch.int32)

    out_slots, _, _ = run_sparse_core_chunk(
        q_chunk=q,
        k_rep_t=k_rep_t,
        v_rep=v_rep,
        scaling=0.5,
        sel_mask=None,
        mask_chunk=None,
        q_pos_chunk=q_pos,
        key_positions=key_positions,
        layer_idx=0,
        out_dtype=torch.float32,
        dropout_p=0.0,
        training=False,
        return_attn_probs=False,
        observer=None,
        compute_teacher=False,
        core_kernel="dense_mask",
        sel_slots=sel_slots,
    )
    sel_mask = torch.ones((b, tq, tk), dtype=torch.bool)
    out_mask, _, _ = run_sparse_core_chunk(
        q_chunk=q,
        k_rep_t=k_rep_t,
        v_rep=v_rep,
        scaling=0.5,
        sel_mask=sel_mask,
        mask_chunk=sel_mask,
        q_pos_chunk=q_pos,
        key_positions=key_positions,
        layer_idx=0,
        out_dtype=torch.float32,
        dropout_p=0.0,
        training=False,
        return_attn_probs=False,
        observer=None,
        compute_teacher=False,
        core_kernel="dense_mask",
    )
    torch.testing.assert_close(out_slots, out_mask, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# CandidateCache compact slots + opt-in non-sync validation
# ---------------------------------------------------------------------------


def _entry(**overrides) -> CandidatePoolEntry:
    base = dict(
        request_id="req",
        group_id=0,
        leader_layer=0,
        chunk_start=0,
        chunk_end=2,
        block_size=BLOCK_SIZE,
        candidate_budget=CANDIDATE_BUDGET,
        is_full_pool=False,
        block_positions=torch.tensor([[[0, 4], [8, 12]]], dtype=torch.long),
        block_doc_ids=None,
        query_positions=torch.tensor([[0, 1]], dtype=torch.long),
        query_doc_ids=None,
    )
    base.update(overrides)
    return CandidatePoolEntry(**base)


def test_candidate_cache_stores_and_accounts_block_slots() -> None:
    cache = CandidateCache()
    entry = _entry(
        block_slots=torch.tensor([[[1, -1], [2, 3]]], dtype=torch.long),
        prev_sel_block_slots=torch.tensor([[[0, -1], [1, 2]]], dtype=torch.long),
    )
    cache.put_chunk(entry)
    assert cache.memory_bytes() == entry.memory_bytes()
    stored = cache.get_chunk(
        request_id="req",
        group_id=0,
        chunk_start=0,
        chunk_end=2,
        query_positions=torch.tensor([[0, 1]], dtype=torch.long),
    )
    assert stored.block_slots is not None and stored.prev_sel_block_slots is not None
    assert stored.block_slots.tolist() == [[[1, -1], [2, 3]]]
    assert not stored.block_slots.requires_grad
    assert stored.block_slots is not entry.block_slots  # detached copy


def test_candidate_cache_rejects_bad_block_slot_shape() -> None:
    cache = CandidateCache()
    with pytest.raises(ValueError, match="block_slots shape"):
        cache.put_chunk(_entry(block_slots=torch.zeros((1, 2), dtype=torch.long)))
    with pytest.raises(ValueError, match="prev_sel_block_slots shape"):
        cache.put_chunk(
            _entry(prev_sel_block_slots=torch.zeros((1, 3, 2), dtype=torch.long))
        )


def test_candidate_cache_strict_validation_rejects_value_mismatch() -> None:
    cache = CandidateCache(strict_validation=True)
    cache.put_chunk(_entry())
    with pytest.raises(ValueError, match="Query position isolation"):
        cache.get_chunk(
            request_id="req",
            group_id=0,
            chunk_start=0,
            chunk_end=2,
            query_positions=torch.tensor([[0, 5]], dtype=torch.long),
        )


def test_candidate_cache_non_strict_keeps_shape_and_request_checks() -> None:
    cache = CandidateCache(strict_validation=False)
    cache.put_chunk(_entry())
    # Request isolation is structural (the request id is part of the cache key).
    with pytest.raises(KeyError):
        cache.get_chunk(
            request_id="other",
            group_id=0,
            chunk_start=0,
            chunk_end=2,
            query_positions=torch.tensor([[0, 1]], dtype=torch.long),
        )
    with pytest.raises(ValueError, match="Query position isolation"):
        cache.get_chunk(
            request_id="req",
            group_id=0,
            chunk_start=0,
            chunk_end=2,
            query_positions=torch.tensor([[0, 1, 2]], dtype=torch.long),
        )
    # Value mismatches are intentionally not synced for, so this lookup succeeds.
    entry = cache.get_chunk(
        request_id="req",
        group_id=0,
        chunk_start=0,
        chunk_end=2,
        query_positions=torch.tensor([[9, 9]], dtype=torch.long),
    )
    assert entry.request_id == "req"


# ---------------------------------------------------------------------------
# Contract additions: all_valid_mask + 1-byte broadcast mask
# ---------------------------------------------------------------------------


def test_attention_inputs_all_valid_mask_defaults_false() -> None:
    inputs = AttentionInputs(
        query=torch.zeros(1, 1, 1, 1),
        key=torch.zeros(1, 1, 1, 1),
        value=torch.zeros(1, 1, 1, 1),
        query_positions=torch.zeros(1, 1, dtype=torch.long),
        key_positions=torch.zeros(1, 1, dtype=torch.long),
        valid_mask=torch.ones(1, 1, 1, dtype=torch.bool),
        scaling=1.0,
        layer_idx=0,
    )
    assert inputs.all_valid_mask is False


def test_adapter_broadcasts_mask_and_sets_all_valid_flag() -> None:
    from hhsa.adapters.qwen3 import _to_valid_mask

    mask = _to_valid_mask(None, 3, 5, 7, torch.device("cpu"))
    assert mask.shape == (3, 5, 7)
    assert mask.dtype == torch.bool
    assert mask.numel() == 3 * 5 * 7
    # Storage is a single broadcast byte, not B*Tq*Tk.
    assert mask.untyped_storage().nbytes() == 1
    assert bool(mask.all())

    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    seen: list[bool] = []
    backend = _backend(bank, fast=True)
    original = type(backend).__call__

    def spy(self, inputs, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(bool(inputs.all_valid_mask))
        return original(self, inputs, *args, **kwargs)

    type(backend).__call__ = spy  # type: ignore[method-assign]
    try:
        adapter = Qwen3Adapter(attention_backend=backend)
        adapter.install(model)
        try:
            with torch.no_grad():
                model(input_ids=torch.randint(0, 256, (1, 8)), use_cache=False)
        finally:
            adapter.uninstall(model)
    finally:
        type(backend).__call__ = original  # type: ignore[method-assign]
    assert seen and all(seen)


# ---------------------------------------------------------------------------
# Position buffer reuse in the adapter
# ---------------------------------------------------------------------------


def test_adapter_position_buffer_reuses_capacity_across_decode_steps() -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(73)
    ids = torch.randint(0, 256, (1, 48))
    backend = _backend(bank, fast=True)
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    cache = DynamicCache()
    capacities: list[int] = []
    try:
        with torch.no_grad():
            model(input_ids=ids[:, :16], cache=cache, use_cache=True)
            for step in range(16, 32):
                model(input_ids=ids[:, step : step + 1], cache=cache, use_cache=True)
                buffers = adapter._position_buffers.get(cache, {})
                capacities.append(int(buffers[0].shape[1]))
    finally:
        adapter.uninstall(model)
    # The capacity doubles at most a few times instead of reallocating every step.
    assert capacities == sorted(capacities)
    assert len(set(capacities)) <= 3


def test_adapter_set_strict_validation_propagates_to_live_caches() -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(79)
    backend = _backend(bank, fast=True)
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    cache = DynamicCache()
    try:
        with torch.no_grad():
            model(input_ids=torch.randint(0, 256, (1, 12)), cache=cache, use_cache=True)
        live = adapter.get_candidate_cache(cache)
        assert live is not None and live.strict_validation is True
        adapter.set_strict_validation(False)
        updated = adapter.get_candidate_cache(cache)
        assert updated is not None and updated.strict_validation is False
        assert adapter.get_candidate_cache().strict_validation is False
    finally:
        adapter.uninstall(model)


# ---------------------------------------------------------------------------
# Eval CLI plumbing: opt-in flags must reach Phase5Config and the adapter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_name", ["profile_stages", "e2e_benchmark"])
def test_eval_backend_builder_forwards_fast_runtime_flags(module_name: str) -> None:
    import importlib

    module = importlib.import_module(f"hhsa.eval.{module_name}")
    model = _tiny_qwen3()
    bank = _tiny_bank(model)

    defaults = module.build_sparse_backend("phase5", bank, core_kernel="dense_mask")
    assert defaults.config.fast_runtime is False
    assert defaults.config.strict_validation is True

    backend = module.build_sparse_backend(
        "phase5",
        bank,
        core_kernel="dense_mask",
        fast_runtime=True,
        strict_validation=False,
    )
    assert backend.config.fast_runtime is True
    assert backend.config.strict_validation is False


@pytest.mark.parametrize("module_name", ["profile_stages", "e2e_benchmark"])
def test_eval_cli_parses_fast_runtime_flags(module_name: str) -> None:
    import importlib

    parser = importlib.import_module(f"hhsa.eval.{module_name}").build_parser()
    flags = parser.parse_args(["--out", "x.json", "--mode", "phase5", "--fast-runtime",
                               "--no-strict-validation"])
    assert flags.fast_runtime is True
    assert flags.no_strict_validation is True
    defaults = parser.parse_args(["--out", "x.json", "--mode", "phase5"])
    assert defaults.fast_runtime is False
    assert defaults.no_strict_validation is False


def test_e2e_benchmark_fast_runtime_flags_reach_phase5_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hhsa.eval import e2e_benchmark as bench

    captured: list[Phase5Config] = []
    original_init = p5.Phase5ReuseBackend.__init__

    def init(self, bank, config, **kwargs):  # type: ignore[no-untyped-def]
        captured.append(config)
        return original_init(self, bank, config, **kwargs)

    monkeypatch.setattr(p5.Phase5ReuseBackend, "__init__", init)
    bank = _tiny_bank(_tiny_qwen3())

    def dense_factory():
        return _tiny_qwen3(impl="sdpa"), None

    def hhsa_factory():
        return _tiny_qwen3(impl="sdpa"), None, Qwen3Adapter(query_chunk_size=8)

    # Deliberately workspace-relative (no `tmp_path`) so this case also runs where the
    # harness cannot create pytest's sandboxed temporary directories.
    out_dir = Path(".wave1_test_artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "e2e_fast.json"
    try:
        bench.run_e2e_benchmark(
            out=out,
            lengths=[16, 24],
            gen_tokens=2,
            warmup=0,
            repeats=2,
            mode="phase5",
            device=torch.device("cpu"),
            dtype=torch.float32,
            indexer_bank=bank,
            token_budget=TOKEN_BUDGET,
            candidate_budget=CANDIDATE_BUDGET,
            group_size=2,
            mandatory_sink_blocks=0,
            fast_runtime=True,
            strict_validation=False,
            dense_factory=dense_factory,
            hhsa_factory=hhsa_factory,
        )
        assert out.is_file()
    finally:
        if out.is_file():
            out.unlink()
        try:
            out_dir.rmdir()
        except OSError:
            pass
    assert captured, "phase5 backend was never constructed"
    assert all(cfg.fast_runtime for cfg in captured)
    assert all(cfg.strict_validation is False for cfg in captured)


def test_qwen3_adapter_install_after_eval_preserves_eval_state_for_fast_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: calling adapter.install(model) after model.eval() must keep training=False.

    Otherwise Qwen3AttentionWrapper inherits nn.Module's default training=True, which silently
    disables Triton inference fast paths and Wave 1 _forward_fast in e2e_benchmark/profile_stages.
    """
    model = _tiny_qwen3()
    model.eval()
    bank = _tiny_bank(model)
    backend = _backend(bank, fast=True)
    seen_training: list[bool] = []
    fast_calls = [0]
    original_fast = backend._forward_fast
    original_call = type(backend).__call__

    def spy_call(self, inputs, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen_training.append(bool(inputs.training))
        return original_call(self, inputs, *args, **kwargs)

    def spy_fast(*args, **kwargs):  # type: ignore[no-untyped-def]
        fast_calls[0] += 1
        return original_fast(*args, **kwargs)

    monkeypatch.setattr(type(backend), "__call__", spy_call)
    monkeypatch.setattr(backend, "_forward_fast", spy_fast)

    adapter = Qwen3Adapter(attention_backend=backend, query_chunk_size=8)
    adapter.install(model)  # Intentionally called AFTER model.eval()
    try:
        for layer in model.model.layers:
            assert layer.self_attn.training is False
        with torch.no_grad():
            model(input_ids=torch.randint(0, 256, (1, 16)), use_cache=False)
    finally:
        adapter.uninstall(model)

    assert seen_training and all(flag is False for flag in seen_training)
    assert fast_calls[0] == 4

