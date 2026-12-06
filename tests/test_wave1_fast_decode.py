"""Wave 1 Step 1d ultra-low-launch single-token Decode fast-path tests.

Covers the opt-in Decode path added to `Phase5ReuseBackend`, the compact token-slot
expansion in `sparse_attention`, the CandidateCache `prev_token_slots` field, the
`IndexerKVCache` in-place pending buffer, the `TokenIndexer` scoring refactors and the
`profile_stages` instrumentation of the new decode expansion.

The legacy `fast_runtime=False` path is the reference everywhere; the fast path is opt-in.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache

import hhsa.core.phase5_reuse as p5
import hhsa.core.sparse_attention as sa
from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.cache.candidate_cache import CandidateCache, CandidatePoolEntry
from hhsa.core.indexer import (
    IndexerBank,
    IndexerConfig,
    IndexerKVCache,
    TokenIndexer,
)
from hhsa.core.phase5_reuse import (
    Phase5Config,
    Phase5ReuseBackend,
)
from hhsa.core.sparse_attention import (
    expand_block_slots_to_token_slots,
    expand_unique_block_slots_decode,
    run_sparse_core_chunk,
)
from hhsa.kernels.torch_reference import repeat_kv
from hhsa.utils.device import set_seed

BLOCK_SIZE = 4
TOKEN_BUDGET = 8
CANDIDATE_BUDGET = 16
GROUP_SIZE = 4
# p5_selective_reuse_g4-style schedule: leader, reuse, reindex, reuse.
LAYER_OVERRIDES = {2: "reindex"}
HIDDEN = 64
HEAD_DIM = 16


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _tiny_qwen3(seed: int = 42, *, num_layers: int = 4, impl: str = "sdpa") -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=HEAD_DIM,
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


def _tiny_bank(
    model: Qwen3ForCausalLM,
    *,
    block_size: int = BLOCK_SIZE,
    seed: int = 11,
    dtype: torch.dtype = torch.float32,
    num_k_heads: int = 1,
) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=num_k_heads,
        head_dim=HEAD_DIM,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=float(spec.rope_theta),
        block_size=block_size,
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(spec, cfg, sparse_layers=range(4))
    bank.eval().to(dtype=dtype)
    return bank


def _backend(
    bank: IndexerBank,
    *,
    fast: bool,
    strict_validation: bool = True,
    token_budget: int = TOKEN_BUDGET,
    candidate_budget: int = CANDIDATE_BUDGET,
    prefill_mode: str = "sparse",
    overrides: dict[int, str] | None = LAYER_OVERRIDES,
) -> Phase5ReuseBackend:
    cfg = Phase5Config(
        group_size=GROUP_SIZE,
        candidate_budget=candidate_budget,
        token_budget=token_budget,
        default_follower_mode="reuse",
        layer_mode_overrides=dict(overrides) if overrides else None,
        adaptive_mode="fixed",
        fast_runtime=fast,
        strict_validation=strict_validation,
        prefill_mode=prefill_mode,
    )
    return Phase5ReuseBackend(bank, cfg)


@torch.no_grad()
def _decode(
    model: Qwen3ForCausalLM,
    bank: IndexerBank,
    ids: torch.LongTensor,
    *,
    n_prefill: int,
    steps: int,
    fast: bool,
    strict_validation: bool = True,
    prefill_mode: str = "sparse",
    disable_fast_decode: bool = False,
) -> tuple[torch.Tensor, Phase5ReuseBackend]:
    backend = _backend(
        bank,
        fast=fast,
        strict_validation=strict_validation,
        prefill_mode=prefill_mode,
    )
    adapter = Qwen3Adapter(attention_backend=backend)
    original_decode = Phase5ReuseBackend._forward_fast_decode
    if disable_fast_decode:
        Phase5ReuseBackend._forward_fast_decode = lambda self, inputs, **kwargs: None  # type: ignore[assignment]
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
        Phase5ReuseBackend._forward_fast_decode = original_decode  # type: ignore[assignment]
        adapter.uninstall(model)
    return torch.cat(outs, dim=1), backend


def _entry(**overrides) -> CandidatePoolEntry:
    base = dict(
        request_id="req",
        group_id=0,
        leader_layer=0,
        chunk_start=0,
        chunk_end=1,
        block_size=BLOCK_SIZE,
        candidate_budget=CANDIDATE_BUDGET,
        is_full_pool=False,
        block_positions=torch.tensor([[[0, 4]]], dtype=torch.long),
        block_doc_ids=None,
        query_positions=torch.tensor([[9]], dtype=torch.long),
        query_doc_ids=None,
    )
    base.update(overrides)
    return CandidatePoolEntry(**base)


def _reference_score_from_qk(
    layer: TokenIndexer,
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor | None,
) -> torch.Tensor:
    """The pre-Step-1d expanded-GQA reference implementation."""
    b, hkv, tk, d = k_idx.shape
    if layer.n_rep > 1:
        k_rep = k_idx[:, :, None, :, :].expand(b, hkv, layer.n_rep, tk, d).reshape(
            b, layer.num_q_heads, tk, d
        )
    else:
        k_rep = k_idx
    dots = torch.matmul(q_idx.to(torch.float32), k_rep.transpose(2, 3).to(torch.float32))
    relu_dots = torch.relu(dots * layer.scaling)
    if w_idx is not None:
        return (relu_dots * w_idx.to(torch.float32).unsqueeze(-1)).sum(dim=1)
    return relu_dots.sum(dim=1)


class _LayerWork:
    """Counts Decode-time work primitives per layer (leader vs follower)."""

    _KEYS = (
        "score_chunk",
        "score_candidates",
        "topk",
        "expand_decode",
        "expand_generic",
        "put_chunk",
    )

    def __init__(self) -> None:
        self.current = -1
        self.counts: dict[int, dict[str, int]] = {}

    def bump(self, key: str) -> None:
        row = self.counts.setdefault(self.current, {name: 0 for name in self._KEYS})
        row[key] += 1

    def get(self, layer: int, key: str) -> int:
        return int(self.counts.get(layer, {}).get(key, 0))

    def reset(self) -> None:
        self.counts.clear()

    def install(self, monkeypatch: pytest.MonkeyPatch) -> "_LayerWork":
        original_call = p5.Phase5ReuseBackend.__call__
        original_score_chunk = TokenIndexer.score_chunk
        original_score_candidates = TokenIndexer.score_candidates
        original_topk = torch.topk
        original_expand_decode = p5.expand_unique_block_slots_decode
        original_expand_generic = p5.expand_block_slots_to_token_slots
        original_put = CandidateCache.put_chunk

        def call(inner, inputs, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.current = int(inputs.layer_idx)
            return original_call(inner, inputs, *args, **kwargs)

        def score_chunk(inner, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.bump("score_chunk")
            return original_score_chunk(inner, *args, **kwargs)

        def score_candidates(inner, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.bump("score_candidates")
            return original_score_candidates(inner, *args, **kwargs)

        def topk(*args, **kwargs):  # type: ignore[no-untyped-def]
            self.bump("topk")
            return original_topk(*args, **kwargs)

        def expand_decode(*args, **kwargs):  # type: ignore[no-untyped-def]
            self.bump("expand_decode")
            return original_expand_decode(*args, **kwargs)

        def expand_generic(*args, **kwargs):  # type: ignore[no-untyped-def]
            self.bump("expand_generic")
            return original_expand_generic(*args, **kwargs)

        def put_chunk(inner, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.bump("put_chunk")
            return original_put(inner, *args, **kwargs)

        monkeypatch.setattr(p5.Phase5ReuseBackend, "__call__", call)
        monkeypatch.setattr(TokenIndexer, "score_chunk", score_chunk)
        monkeypatch.setattr(TokenIndexer, "score_candidates", score_candidates)
        monkeypatch.setattr(torch, "topk", topk)
        monkeypatch.setattr(p5, "expand_unique_block_slots_decode", expand_decode)
        monkeypatch.setattr(p5, "expand_block_slots_to_token_slots", expand_generic)
        monkeypatch.setattr(CandidateCache, "put_chunk", put_chunk)
        return self


# ---------------------------------------------------------------------------
# (a) Numerical parity vs the legacy path across Decode regimes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("indexer_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("strict_validation", [True, False])
def test_decode_fast_path_matches_legacy_sparse_prefill(
    indexer_dtype: torch.dtype, strict_validation: bool
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model, dtype=indexer_dtype)
    set_seed(5)
    ids = torch.randint(0, 256, (1, 56))

    ref, ref_backend = _decode(
        model,
        bank,
        ids,
        n_prefill=29,
        steps=20,
        fast=False,
        strict_validation=strict_validation,
    )
    got, backend = _decode(
        model,
        bank,
        ids,
        n_prefill=29,
        steps=20,
        fast=True,
        strict_validation=strict_validation,
    )
    assert ref_backend.runtime_stats["legacy_calls"] > 0
    assert backend.runtime_stats["legacy_calls"] == 0
    assert backend.runtime_stats["fast_decode_calls"] > 0
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)
    if strict_validation:
        assert torch.equal(got, ref), (got - ref).abs().max().item()


@pytest.mark.parametrize("indexer_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("strict_validation", [True, False])
def test_decode_fast_path_matches_previous_fast_runtime_after_dense_prefill(
    indexer_dtype: torch.dtype, strict_validation: bool
) -> None:
    """`dense_sdpa` Prefill is fast-runtime only, so isolate the Decode change."""
    model = _tiny_qwen3()
    bank = _tiny_bank(model, dtype=indexer_dtype)
    set_seed(5)
    ids = torch.randint(0, 256, (1, 56))

    previous, previous_backend = _decode(
        model,
        bank,
        ids,
        n_prefill=29,
        steps=20,
        fast=True,
        strict_validation=strict_validation,
        prefill_mode="dense_sdpa",
        disable_fast_decode=True,
    )
    assert previous_backend.runtime_stats["dense_prefill_calls"] > 0
    assert previous_backend.runtime_stats["fast_decode_calls"] == 0
    got, backend = _decode(
        model,
        bank,
        ids,
        n_prefill=29,
        steps=20,
        fast=True,
        strict_validation=strict_validation,
        prefill_mode="dense_sdpa",
    )
    assert backend.runtime_stats["fast_decode_calls"] > 0
    torch.testing.assert_close(got, previous, atol=1e-5, rtol=1e-4)
    if strict_validation:
        assert torch.equal(got, previous), (got - previous).abs().max().item()


@pytest.mark.parametrize("strict_validation", [True, False])
def test_decode_dense_limit_to_sparse_transition(strict_validation: bool) -> None:
    """`tk <= K` uses the Dense-limit rule; the next step must switch to sparse Top-K."""
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(9)
    ids = torch.randint(0, 256, (1, 24))

    ref, _ = _decode(
        model,
        bank,
        ids,
        n_prefill=6,
        steps=12,
        fast=False,
        strict_validation=strict_validation,
    )
    got, backend = _decode(
        model,
        bank,
        ids,
        n_prefill=6,
        steps=12,
        fast=True,
        strict_validation=strict_validation,
    )
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)
    if strict_validation:
        assert torch.equal(got, ref)
    # n_prefill=6 -> tk=7..18; the sparse decode path is entered for tk > 8 (steps 2..11).
    assert backend.runtime_stats["fast_decode_calls"] == 10 * 4


def test_decode_fast_path_is_causal_and_budgeted() -> None:
    """Every recorded decode selection stays within the causal prefix and the token budget."""
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(13)
    ids = torch.randint(0, 256, (1, 48))
    backend = _backend(bank, fast=True)
    adapter = Qwen3Adapter(attention_backend=backend)
    records: list[tuple[int, torch.Tensor, int]] = []
    original = p5.run_sparse_core_chunk

    def patched(**kwargs):  # type: ignore[no-untyped-def]
        slots = kwargs.get("sel_slots")
        is_decode = int(kwargs["q_chunk"].shape[2]) == 1
        if slots is not None and kwargs.get("sel_mask") is None and is_decode:
            records.append(
                (
                    int(kwargs["layer_idx"]),
                    slots.detach().clone(),
                    int(kwargs["key_positions"].shape[1]),
                )
            )
        return original(**kwargs)

    adapter.install(model)
    cache = DynamicCache()
    p5.run_sparse_core_chunk = patched  # type: ignore[assignment]
    try:
        with torch.no_grad():
            model(input_ids=ids[:, :32], cache=cache, use_cache=True)
            for step in range(32, 40):
                model(input_ids=ids[:, step : step + 1], cache=cache, use_cache=True)
    finally:
        p5.run_sparse_core_chunk = original  # type: ignore[assignment]
        adapter.uninstall(model)

    assert records, "fast decode never passed compact token slots"
    decode_records = [(layer, slots, tk) for layer, slots, tk in records if tk > TOKEN_BUDGET]
    assert decode_records
    assert {layer for layer, _slots, _tk in decode_records} == {0, 1, 2, 3}
    for layer, slots, tk in decode_records:
        assert slots.dtype == torch.int32
        valid = slots[slots >= 0]
        assert int(valid.numel()) == int(slots.numel())
        assert int(valid.numel()) <= TOKEN_BUDGET
        assert int(valid.max()) <= tk - 1
        assert torch.equal(valid, valid.sort().values), f"layer {layer} slots not ascending"


# ---------------------------------------------------------------------------
# (b) Fixed-reuse followers do no selection / expansion / cache work
# ---------------------------------------------------------------------------


def test_fixed_reuse_decode_followers_skip_all_selection_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(23)
    ids = torch.randint(0, 256, (1, 48))
    tracker = _LayerWork().install(monkeypatch)
    backend = _backend(bank, fast=True)
    adapter = Qwen3Adapter(attention_backend=backend)
    adapter.install(model)
    cache = DynamicCache()
    try:
        with torch.no_grad():
            model(input_ids=ids[:, :24], cache=cache, use_cache=True)
            tracker.reset()
            for step in range(24, 40):
                model(input_ids=ids[:, step : step + 1], cache=cache, use_cache=True)
    finally:
        adapter.uninstall(model)

    reuse_layers = (1, 3)
    reindex_layer = 2
    leader_layer = 0
    for layer in reuse_layers:
        for key in _LayerWork._KEYS:
            assert tracker.get(layer, key) == 0, f"layer {layer} ran {key}"
    assert tracker.get(leader_layer, "score_chunk") > 0
    assert tracker.get(leader_layer, "topk") > 0
    assert tracker.get(leader_layer, "put_chunk") > 0
    assert tracker.get(leader_layer, "expand_decode") > 0
    assert tracker.get(reindex_layer, "score_candidates") > 0
    assert tracker.get(reindex_layer, "put_chunk") > 0
    assert tracker.get(reindex_layer, "expand_decode") > 0
    # No Decode call may fall back to the generic block-slot expansion.
    for layer in (0, 2):
        assert tracker.get(layer, "expand_generic") == 0
    assert backend.runtime_stats["fast_decode_calls"] == 16 * 4


# ---------------------------------------------------------------------------
# (c) Triton + compact slots never builds the `[B, Tq, Tk + 1]` dense mask
# ---------------------------------------------------------------------------


def test_triton_sel_slots_never_allocates_dense_selection_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_seed(29)
    b, hq, hkv, tq, tk, d = 1, 2, 1, 1, 8, 4
    q = torch.randn(b, hq, tq, d)
    k = torch.randn(b, hkv, tk, d)
    v = torch.randn(b, hkv, tk, d)
    key_positions = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    q_pos = torch.tensor([[tk - 1]], dtype=torch.long)
    sel_slots = torch.tensor([[[0, 1, 2, 3, 4, 5, 6, 7]]], dtype=torch.int32)

    kernel_calls: list[torch.Tensor] = []

    def fake_kernel(q_chunk, k_raw, v_raw, slots, scaling, **kwargs):  # type: ignore[no-untyped-def]
        kernel_calls.append(slots.detach().clone())
        return torch.zeros_like(q_chunk)

    zero_shapes: list[tuple[int, ...]] = []
    original_zeros = torch.zeros

    def spy_zeros(*args, **kwargs):  # type: ignore[no-untyped-def]
        shape = args[0] if args else kwargs.get("size")
        if isinstance(shape, (tuple, list)):
            zero_shapes.append(tuple(int(x) for x in shape))
        return original_zeros(*args, **kwargs)

    monkeypatch.setattr(sa, "triton_available", lambda: True)
    monkeypatch.setattr(sa, "triton_sparse_attention", fake_kernel)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch, "zeros", spy_zeros)

    out, _teacher, _probs = run_sparse_core_chunk(
        q_chunk=q,
        k_rep_t=None,
        v_rep=None,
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
        core_kernel="triton",
        k_raw=k,
        v_raw=v,
        max_slots=TOKEN_BUDGET,
        sel_slots=sel_slots,
    )
    assert kernel_calls and kernel_calls[0].equal(sel_slots)
    assert zero_shapes == [], zero_shapes
    assert out.shape == q.shape

    # Control: the dense-mask fallback with the same slots does build the chunk-local mask,
    # so the spy above is capable of observing it.
    zero_shapes.clear()
    k_rep_t = repeat_kv(k, hq // hkv).transpose(2, 3)
    v_rep = repeat_kv(v, hq // hkv)
    run_sparse_core_chunk(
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
    assert (1, 1, tk + 1) in zero_shapes, zero_shapes


# ---------------------------------------------------------------------------
# (d) Compact decode slot expansion unit coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tk", [9, 10, 11, 12, 15, 16, 17, 20])
def test_expand_unique_block_slots_matches_generic_expansion(tk: int) -> None:
    r = BLOCK_SIZE
    q = tk - 1
    q_blk = q // r
    tail_len = q - q_blk * r + 1
    tail_count = min(tail_len, TOKEN_BUDGET)
    n_blocks_q = max(0, TOKEN_BUDGET - tail_count) // r
    n_take = max(0, min(q_blk, n_blocks_q))
    block_slots = torch.arange(q_blk - n_take, q_blk, dtype=torch.long).view(1, 1, -1)

    fast = expand_unique_block_slots_decode(
        block_slots.to(torch.int32),
        q_blk_int=q_blk,
        tail_len_int=tail_len,
        tk=tk,
        block_size=r,
    )
    generic = expand_block_slots_to_token_slots(
        block_slots, torch.tensor([[q]], dtype=torch.long), tk, r, TOKEN_BUDGET
    )
    assert fast.dtype == torch.int32
    valid_fast = fast[fast >= 0]
    valid_generic = generic[generic >= 0]
    assert torch.equal(valid_fast, valid_generic)
    assert torch.equal(valid_fast, valid_fast.sort().values)
    assert int(valid_fast.numel()) == fast.shape[-1] == n_take * r + tail_len
    assert int(generic.shape[-1]) >= int(valid_fast.numel())
    assert torch.equal(
        valid_fast[-tail_len:],
        torch.arange(q_blk * r, tk, dtype=torch.int32),
    )


def test_expand_unique_block_slots_empty_selection_is_tail_only() -> None:
    r = BLOCK_SIZE
    tk = 13
    q_blk = (tk - 1) // r
    tail_len = tk - q_blk * r
    out = expand_unique_block_slots_decode(
        torch.empty((1, 1, 0), dtype=torch.int32),
        q_blk_int=q_blk,
        tail_len_int=tail_len,
        tk=tk,
        block_size=r,
    )
    assert out.tolist() == [[list(range(q_blk * r, tk))]]
    with pytest.raises(ValueError, match="tail_len_int"):
        expand_unique_block_slots_decode(
            torch.empty((1, 1, 0), dtype=torch.int32),
            q_blk_int=q_blk,
            tail_len_int=tail_len + 1,
            tk=tk,
            block_size=r,
        )
    with pytest.raises(ValueError, match=r"\[1, 1, M\]"):
        expand_unique_block_slots_decode(
            torch.empty((2, 1, 0), dtype=torch.int32),
            q_blk_int=q_blk,
            tail_len_int=tail_len,
            tk=tk,
            block_size=r,
        )


# ---------------------------------------------------------------------------
# (e) Indexer scoring refactors are numerically exact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_k_heads", [1, 2])
@pytest.mark.parametrize("with_w", [True, False])
def test_score_from_qk_matches_expanded_reference(
    num_k_heads: int, with_w: bool
) -> None:
    set_seed(31)
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=num_k_heads, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    layer = IndexerBank(hidden_size=HIDDEN, num_layers=1, config=cfg).get_layer(0)
    b, tq, tk = 2, 7, 13
    q_idx = torch.randn(b, 4, tq, HEAD_DIM)
    k_idx = torch.randn(b, num_k_heads, tk, HEAD_DIM)
    w_idx = torch.rand(b, 4, tq) if with_w else None
    got = layer.score_from_qk(q_idx, k_idx, w_idx)
    ref = _reference_score_from_qk(layer, q_idx, k_idx, w_idx)
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("b,tq,hk", [(1, 1, 1), (2, 3, 2)])
def test_score_candidates_matches_score_chunk_gather(b: int, tq: int, hk: int) -> None:
    set_seed(37)
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=hk, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    layer = IndexerBank(hidden_size=HIDDEN, num_layers=1, config=cfg).get_layer(0)
    hidden = torch.randn(b, tq, HIDDEN)
    positions = torch.arange(20, 20 + tq, dtype=torch.long).unsqueeze(0).expand(b, tq)
    k_idx = torch.randn(b, hk, 16, HEAD_DIM)
    slots = torch.tensor([[15, 3, 0, 7]])
    slots = slots.expand(b, tq, 4).clone()
    full = layer.score_chunk(hidden, positions, k_idx)
    got = layer.score_candidates(hidden, positions, k_idx, slots)
    ref = torch.gather(full, dim=-1, index=slots)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
    assert got.shape == (b, tq, 4)
    assert got.dtype == torch.float32


def test_score_candidates_bfloat16_streamlined_path() -> None:
    set_seed(41)
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=1, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    bank = IndexerBank(hidden_size=HIDDEN, num_layers=1, config=cfg).to(torch.bfloat16)
    layer = bank.get_layer(0)
    hidden = torch.randn(1, 1, HIDDEN)
    positions = torch.tensor([[9]], dtype=torch.long)
    k_idx = torch.randn(1, 1, 12, HEAD_DIM).to(torch.bfloat16)
    slots = torch.tensor([[[11, 5, 0]]], dtype=torch.long)
    full = layer.score_chunk(hidden, positions, k_idx)
    got = layer.score_candidates(hidden, positions, k_idx, slots)
    ref = torch.gather(full, dim=-1, index=slots)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# (f) IndexerKVCache in-place pending buffer + exact byte accounting
# ---------------------------------------------------------------------------


def test_indexer_cache_streaming_pending_matches_cat_path() -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(43)
    layer = bank.get_layer(0)
    tk = 41
    hidden = torch.randn(1, tk, HIDDEN)
    positions = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    all_valid = torch.ones(1, tk, dtype=torch.bool)
    raw_k = layer.project_k_raw(hidden)

    fast = IndexerKVCache()
    reference = IndexerKVCache()
    for step in range(1, tk + 1):
        chunk = raw_k[:, :, step - 1 : step, :]
        chunk_pos = positions[:, step - 1 : step]
        chunk_valid = all_valid[:, step - 1 : step]
        fast_out = fast.update_blocks(
            0,
            chunk,
            chunk_pos,
            chunk_valid,
            block_size=BLOCK_SIZE,
            k_norm=layer.k_norm,
            rope_theta=layer.config.rope_theta,
            rotary_dim=layer.config.rotary_dim,
            expected_tk=step,
            assume_all_valid=True,
        )
        ref_out = reference.update_blocks(
            0,
            chunk,
            chunk_pos,
            chunk_valid,
            block_size=BLOCK_SIZE,
            k_norm=layer.k_norm,
            rope_theta=layer.config.rope_theta,
            rotary_dim=layer.config.rotary_dim,
            expected_tk=step,
        )
        for left, right in zip(fast_out, ref_out):
            assert torch.equal(left, right), f"step {step}"
        assert fast.used_bytes() == reference.used_bytes(), f"step {step}"
        assert fast.allocated_bytes() >= fast.used_bytes()
        pending = fast._pending_raw.get(0)
        assert (0 if pending is None else int(pending.shape[2])) == step % BLOCK_SIZE

    assert fast.active_block_count(0) == tk // BLOCK_SIZE
    assert reference.active_block_count(0) == tk // BLOCK_SIZE


def test_indexer_cache_generic_flush_reenters_inplace_pending_path() -> None:
    """A multi-token generic flush must not strand the Decode pending buffer count."""
    cache = IndexerKVCache()
    r = BLOCK_SIZE
    head_dim = 2

    def update(start: int, length: int) -> None:
        tk = start + length
        raw = torch.arange(length * head_dim, dtype=torch.float32).reshape(
            1, 1, length, head_dim
        )
        positions = torch.arange(start, tk, dtype=torch.long).unsqueeze(0)
        valid = torch.ones((1, length), dtype=torch.bool)
        cache.update_blocks(
            0,
            raw,
            positions,
            valid,
            block_size=r,
            k_norm=None,
            rope_theta=10000.0,
            expected_tk=tk,
            assume_all_valid=True,
        )

    for start in range(3):
        update(start, 1)
    assert cache._pending_count[0] == 3

    update(3, r + 1)  # Generic multi-token path; 3 + 5 pending tokens exactly fill 2 blocks.
    assert cache._pending_count[0] == 0
    assert 0 not in cache._pending_raw

    update(2 * r, 1)
    pending = cache._pending_raw[0]
    assert cache._pending_count[0] == 1
    assert pending.shape == (1, 1, 1, head_dim)
    assert pending.data_ptr() == cache._pending_buf[0].data_ptr()


def test_indexer_cache_bf16_pending_bytes_are_half_fp32() -> None:
    model = _tiny_qwen3()
    set_seed(47)
    layer_cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=HEAD_DIM,
        block_size=BLOCK_SIZE,
    )

    def _bytes(dtype: torch.dtype) -> int:
        set_seed(53)
        bank = IndexerBank(hidden_size=HIDDEN, num_layers=1, config=layer_cfg)
        bank.to(dtype=dtype).eval()
        layer = bank.get_layer(0)
        cache = IndexerKVCache()
        raw = layer.project_k_raw(torch.randn(1, 31, HIDDEN))
        positions = torch.arange(31, dtype=torch.long).unsqueeze(0)
        valid = torch.ones(1, 31, dtype=torch.bool)
        cache.update_blocks(
            0,
            raw[:, :, :28, :],
            positions[:, :28],
            valid[:, :28],
            block_size=BLOCK_SIZE,
            k_norm=layer.k_norm,
            rope_theta=layer.config.rope_theta,
            expected_tk=28,
            assume_all_valid=True,
        )
        for step in (28, 29, 30):
            cache.update_blocks(
                0,
                raw[:, :, step : step + 1, :],
                positions[:, step : step + 1],
                valid[:, step : step + 1],
                block_size=BLOCK_SIZE,
                k_norm=layer.k_norm,
                rope_theta=layer.config.rope_theta,
                expected_tk=step + 1,
                assume_all_valid=True,
            )
        # 7 completed blocks + 3 active pending tokens, no capacity slack.
        expected = 7 * 1 * HEAD_DIM * torch.tensor([], dtype=dtype).element_size()
        expected += 3 * HEAD_DIM * torch.tensor([], dtype=dtype).element_size()
        assert cache.used_bytes() == expected
        return cache.used_bytes()

    fp32_bytes = _bytes(torch.float32)
    bf16_bytes = _bytes(torch.bfloat16)
    assert bf16_bytes * 2 == fp32_bytes


def test_rope_inv_freq_cache_is_not_a_persistent_buffer() -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    layer = bank.get_layer(0)
    keys_before = set(bank.state_dict())
    hidden = torch.randn(1, 8, HIDDEN)
    positions = torch.arange(8, dtype=torch.long).unsqueeze(0)
    first = layer.project_k(hidden, positions)
    second = layer.project_k(hidden, positions)
    assert torch.equal(first, second)
    assert set(bank.state_dict()) == keys_before
    assert list(bank.buffers()) == []
    assert not any("inv_freq" in name for name in bank.state_dict())


def test_existing_indexer_checkpoints_load_with_strict_true(tmp_path: Path) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    layer = bank.get_layer(0)
    # Warm the module-level RoPE cache before saving to prove it is not persisted.
    layer.project_k(torch.randn(1, 4, HIDDEN), torch.arange(4).unsqueeze(0))
    path = tmp_path / "indexer.pt"
    bank.save_checkpoint(path, metadata={"wave": "1d"})
    loaded, metadata = IndexerBank.load_checkpoint(path)
    assert metadata["wave"] == "1d"
    assert set(loaded.state_dict()) == set(bank.state_dict())
    loaded.load_state_dict(bank.state_dict(), strict=True)

    run_checkpoints = sorted(Path(__file__).resolve().parents[1].glob("runs/**/indexer.pt"))
    if not run_checkpoints:
        pytest.skip("no run checkpoint present in this checkout")
    restored, _meta = IndexerBank.load_checkpoint(run_checkpoints[0])
    assert restored.parameter_count() > 0


# ---------------------------------------------------------------------------
# (g) CandidateCache carries the leader's expanded token slots
# ---------------------------------------------------------------------------


def test_candidate_cache_roundtrips_and_accounts_prev_token_slots() -> None:
    cache = CandidateCache()
    tokens = torch.tensor([[[0, 4, 8, 9]]], dtype=torch.int32)
    entry = _entry(prev_token_slots=tokens)
    cache.put_chunk(entry)
    assert cache.memory_bytes() == entry.memory_bytes()
    assert entry.memory_bytes() - _entry().memory_bytes() == 4 * tokens.element_size()
    stored = cache.get_chunk(
        request_id="req",
        group_id=0,
        chunk_start=0,
        chunk_end=1,
        query_positions=torch.tensor([[9]], dtype=torch.long),
    )
    assert stored.prev_token_slots is not None
    assert stored.prev_token_slots.tolist() == [[[0, 4, 8, 9]]]
    assert stored.prev_token_slots is not tokens
    assert not stored.prev_token_slots.requires_grad


def test_candidate_cache_rejects_bad_prev_token_slots_shape() -> None:
    cache = CandidateCache()
    with pytest.raises(ValueError, match="prev_token_slots shape"):
        cache.put_chunk(_entry(prev_token_slots=torch.zeros((1, 2), dtype=torch.int32)))
    with pytest.raises(ValueError, match="prev_token_slots shape"):
        cache.put_chunk(
            _entry(prev_token_slots=torch.zeros((1, 2, 3), dtype=torch.int32))
        )


def test_candidate_cache_stitches_prev_token_slots_per_query() -> None:
    cache = CandidateCache(strict_validation=False)
    q0 = torch.tensor([[3]], dtype=torch.long)
    q1 = torch.tensor([[4]], dtype=torch.long)
    cache.put_chunk(
        _entry(
            chunk_start=0,
            chunk_end=1,
            query_positions=q0,
            prev_token_slots=torch.zeros((1, 1, 3), dtype=torch.int32),
        )
    )
    cache.put_chunk(
        _entry(
            chunk_start=1,
            chunk_end=2,
            query_positions=q1,
            prev_token_slots=torch.ones((1, 1, 5), dtype=torch.int32),
        )
    )
    stitched = cache.get_chunk(
        request_id="req",
        group_id=0,
        chunk_start=0,
        chunk_end=2,
        query_positions=torch.tensor([[3, 4]], dtype=torch.long),
    )
    assert stitched.prev_token_slots is not None
    assert stitched.prev_token_slots.shape == (1, 2, 5)
    assert stitched.prev_token_slots[0, 0].tolist() == [0, 0, 0, -1, -1]
    assert stitched.prev_token_slots[0, 1].tolist() == [1, 1, 1, 1, 1]


# ---------------------------------------------------------------------------
# (h) End-to-end: the fast decode path is opt-in and the stats are resettable
# ---------------------------------------------------------------------------


def test_fast_decode_is_disabled_without_fast_runtime() -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    set_seed(59)
    ids = torch.randint(0, 256, (1, 32))
    _out, backend = _decode(model, bank, ids, n_prefill=20, steps=4, fast=False)
    assert backend.runtime_stats["fast_calls"] == 0
    assert backend.runtime_stats["fast_decode_calls"] == 0
    backend.reset_runtime_stats()
    assert backend.runtime_stats["fast_decode_calls"] == 0


def test_profile_stages_instruments_decode_expansion() -> None:
    from hhsa.eval import profile_stages as profile

    targets = {(mod.__name__, name) for mod, name, _bucket in profile._PATCH_SPECS}
    assert ("hhsa.core.phase5_reuse", "expand_unique_block_slots_decode") in targets
    buckets = {
        name: bucket
        for mod, name, bucket in profile._PATCH_SPECS
        if mod is p5
    }
    assert buckets["expand_unique_block_slots_decode"] == profile._BUCKET_INDEXER_SCORE
