"""Wave 1 Step 1e (Candidate A1/A2 low-launch Decode) regression tests.

Covers the three owned changes:

* `phase5_reuse._fast_leader_single_topk_selection`: ONE sorted Top-K must reproduce the
  accepted double-Top-K + sink-boost leader selection **exactly** (block sets) for
  `mandatory_sink_blocks=1`, `strict_validation=False`, including a live end-to-end Decode
  run that checks every leader step against the reference selection.
* `TokenIndexer.score_candidates`: gather the `M` candidate keys *before* the FP32 cast
  (bit-identical to the old cast-all-then-gather order), the Triton single-token Score
  dispatch never fires under autograd, and autograd still flows through the PyTorch path.
* `sparse_attention.expand_unique_block_slots_decode`: int32/int64 inputs, the shared
  module-level block-offset cache, and no new `nn.Module` buffers (checkpoint parity).

Triton parity tests are skipped on CPU hosts (this checkout runs torch XPU with no CUDA)
and become active on MI300X ROCm 10.2 CUDA-compatible devices.
"""

from __future__ import annotations

import pytest
import torch

from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache

import hhsa.core.indexer as indexer_mod
import hhsa.core.phase5_reuse as p5
import hhsa.core.sparse_attention as sa
from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.indexer import IndexerBank, IndexerConfig, TokenIndexer
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.core.sparse_attention import expand_unique_block_slots_decode
from hhsa.utils.device import set_seed

BLOCK_SIZE = 4
TOKEN_BUDGET = 8
CANDIDATE_BUDGET = 16
GROUP_SIZE = 2  # leader + fixed-reuse follower, so two leader Decode layers per step.
HIDDEN = 64
HEAD_DIM = 16
N_LAYERS = 4


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _tiny_qwen3(seed: int = 42) -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=HEAD_DIM,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _tiny_bank(
    model: Qwen3ForCausalLM,
    *,
    seed: int = 11,
    dtype: torch.dtype = torch.float32,
) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=HEAD_DIM,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=float(spec.rope_theta),
        block_size=BLOCK_SIZE,
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(spec, cfg, sparse_layers=range(N_LAYERS))
    bank.eval().to(dtype=dtype)
    return bank


def _backend(bank: IndexerBank, *, strict_validation: bool = False) -> Phase5ReuseBackend:
    cfg = Phase5Config(
        group_size=GROUP_SIZE,
        candidate_budget=CANDIDATE_BUDGET,
        token_budget=TOKEN_BUDGET,
        mandatory_sink_blocks=1,
        default_follower_mode="reuse",
        adaptive_mode="fixed",
        fast_runtime=True,
        strict_validation=strict_validation,
        prefill_mode="sparse",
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
    disable_fast_decode: bool = False,
) -> tuple[torch.Tensor, Phase5ReuseBackend]:
    backend = _backend(bank)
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


def _reference_leader_selection(
    idx_scores: torch.Tensor,
    n_blks_take: int,
    n_pool_take: int,
    *,
    mandatory_sink_blocks: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The accepted pre-Step-1e double-Top-K leader selection (block sets, exact code order)."""
    sel_slots = torch.topk(idx_scores, k=n_blks_take, dim=-1, sorted=False).indices
    sink_scores = idx_scores.clone()
    sink_n = min(mandatory_sink_blocks, int(idx_scores.shape[-1]))
    sink_scores[:, :, :sink_n] = float("inf")
    pool_slots = torch.topk(sink_scores, k=n_pool_take, dim=-1, sorted=False).indices
    return sel_slots, pool_slots


def _as_sorted_set(tensor: torch.Tensor) -> list[int]:
    return sorted(int(v) for v in tensor.reshape(-1).tolist())


def _reference_score_from_qk(
    layer: TokenIndexer,
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Pre-Step-1d expanded-GQA reference for `score_from_qk`."""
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


def _reference_score_candidates_full_cast(
    layer: TokenIndexer,
    hidden: torch.Tensor,
    positions: torch.LongTensor,
    k_idx: torch.Tensor,
    slots: torch.LongTensor,
) -> torch.Tensor:
    """Pre-Step-1e `score_candidates` single-token branch: cast ALL keys, then gather."""
    q_idx = layer.project_q(hidden, positions).to(torch.float32)
    w_idx = layer.project_w(hidden)
    slots_c = slots[0, 0].clamp_min(0)
    k_cand = torch.index_select(k_idx[0, 0].to(torch.float32), 0, slots_c)
    dots = torch.matmul(q_idx[0, :, 0, :], k_cand.transpose(0, 1))
    dots = dots.unsqueeze(0).unsqueeze(0)
    relu_dots = torch.relu(dots * layer.scaling)
    if w_idx is None:
        return relu_dots.sum(dim=1)
    w_exp = w_idx.permute(0, 2, 1).to(torch.float32).unsqueeze(-1)
    return (relu_dots * w_exp).sum(dim=2)


# ---------------------------------------------------------------------------
# (1) Single-Top-K leader selection matches the double-Top-K reference exactly
# ---------------------------------------------------------------------------


def _case_scores(rank_of_block_zero: int, n_blocks: int = 8) -> torch.Tensor:
    """Descending distinct scores where block 0 has the requested 1-based rank."""
    order = [i for i in range(1, n_blocks)]
    order.insert(rank_of_block_zero - 1, 0)
    scores = torch.empty(n_blocks, dtype=torch.float32)
    for rank, block in enumerate(order):
        scores[block] = float(n_blocks - rank)
    return scores.view(1, 1, n_blocks)


@pytest.mark.parametrize(
    "case,rank_of_block_zero,n_blks_take,n_pool_take",
    [
        # (a) block 0 is already in the top-pool AND in the final Top-K.
        ("sink_in_pool_and_topk", 1, 2, 4),
        # (a') block 0 is in the top-pool but NOT in the final Top-K.
        ("sink_in_pool_not_topk", 3, 2, 4),
        # (b) block 0 is NOT in the top-pool (the lowest score).
        ("sink_lowest", 8, 2, 4),
        # (c) n_pool_take == n_blks_take, sink inside / outside the shared Top-K.
        ("equal_width_sink_in", 1, 3, 3),
        ("equal_width_sink_out", 8, 3, 3),
        # (d) n_pool_take == 1 (implies n_blks_take == 1).
        ("single_pool_sink_in", 1, 1, 1),
        ("single_pool_sink_out", 8, 1, 1),
    ],
)
def test_single_topk_leader_selection_matches_reference(
    case: str, rank_of_block_zero: int, n_blks_take: int, n_pool_take: int
) -> None:
    del case  # parametrization label only
    idx_scores = _case_scores(rank_of_block_zero)
    sel, pool = p5._fast_leader_single_topk_selection(
        idx_scores, n_blks_take=n_blks_take, n_pool_take=n_pool_take
    )
    ref_sel, ref_pool = _reference_leader_selection(
        idx_scores, n_blks_take, n_pool_take
    )

    assert sel.shape == (1, 1, n_blks_take)
    assert pool.shape == (1, 1, n_pool_take)
    assert sel.dtype == torch.long and pool.dtype == torch.long
    assert _as_sorted_set(sel) == _as_sorted_set(ref_sel)
    assert _as_sorted_set(pool) == _as_sorted_set(ref_pool)
    # The mandatory sink block must be in the pool. The final Top-K is only guaranteed to be
    # inside the pool when the pool is strictly wider; at equal width the accepted reference
    # itself can displace a raw Top-K block with the sink (`sel == {1,2,3}` vs `pool == {0,1,2}`
    # in `equal_width_sink_out`), and the set-equality assertions above pin that parity.
    assert 0 in _as_sorted_set(pool)
    if n_blks_take < n_pool_take:
        assert set(_as_sorted_set(sel)) <= set(_as_sorted_set(pool))
    # Verify the parametrization really exercises the intended sink-membership branch.
    raw_top_pool = torch.topk(idx_scores, k=n_pool_take, dim=-1, sorted=True).indices
    if rank_of_block_zero > n_pool_take:
        assert 0 not in _as_sorted_set(raw_top_pool)
    else:
        assert 0 in _as_sorted_set(raw_top_pool)


def test_single_topk_leader_selection_matches_reference_random() -> None:
    """Randomised block-set equivalence over the whole `1 <= n_blks <= n_pool < n_blocks` range."""
    set_seed(1234)
    for n_blocks in (5, 8, 17, 40):
        for n_pool_take in range(1, n_blocks):
            for n_blks_take in range(1, n_pool_take + 1):
                idx_scores = torch.randn(1, 1, n_blocks)
                sel, pool = p5._fast_leader_single_topk_selection(
                    idx_scores, n_blks_take=n_blks_take, n_pool_take=n_pool_take
                )
                ref_sel, ref_pool = _reference_leader_selection(
                    idx_scores, n_blks_take, n_pool_take
                )
                assert _as_sorted_set(sel) == _as_sorted_set(ref_sel), (
                    n_blocks,
                    n_blks_take,
                    n_pool_take,
                )
                assert _as_sorted_set(pool) == _as_sorted_set(ref_pool), (
                    n_blocks,
                    n_blks_take,
                    n_pool_take,
                )
                assert 0 in _as_sorted_set(pool)


def test_single_topk_leader_selection_uses_one_topk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, ...]] = []
    original_topk = torch.topk

    def spy(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(tuple(args[0].shape))
        return original_topk(*args, **kwargs)

    monkeypatch.setattr(torch, "topk", spy)
    idx_scores = torch.randn(1, 1, 12)
    p5._fast_leader_single_topk_selection(idx_scores, n_blks_take=2, n_pool_take=5)
    assert calls == [(1, 1, 12)]


@torch.no_grad()
def test_selected_leader_candidate_pool_is_written_and_reused() -> None:
    """The pooled slots produced by the single-Top-K branch are valid unique completed blocks."""
    idx_scores = _case_scores(8)  # block 0 absent from the raw leaderboard.
    sel, pool = p5._fast_leader_single_topk_selection(
        idx_scores, n_blks_take=2, n_pool_take=4
    )
    assert _as_sorted_set(pool) == [0, 1, 2, 3]
    assert _as_sorted_set(sel) == [1, 2]
    assert len(set(_as_sorted_set(pool))) == 4  # unique slots, no duplicated sink


# ---------------------------------------------------------------------------
# (2) End-to-end Decode: the rewired fast path matches the accepted fast runtime
# ---------------------------------------------------------------------------


@torch.no_grad()
def _install_leader_selection_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    original = p5._fast_leader_single_topk_selection

    def spy(
        idx_scores: torch.Tensor, *, n_blks_take: int, n_pool_take: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sel, pool = original(
            idx_scores, n_blks_take=n_blks_take, n_pool_take=n_pool_take
        )
        ref_sel, ref_pool = _reference_leader_selection(
            idx_scores, n_blks_take, n_pool_take
        )
        records.append(
            {
                "n_blks_take": int(n_blks_take),
                "n_pool_take": int(n_pool_take),
                "sel_matches": _as_sorted_set(sel) == _as_sorted_set(ref_sel),
                "pool_matches": _as_sorted_set(pool) == _as_sorted_set(ref_pool),
                "sink_selected": 0 in _as_sorted_set(sel),
                "sink_pooled": 0 in _as_sorted_set(pool),
            }
        )
        return sel, pool

    monkeypatch.setattr(p5, "_fast_leader_single_topk_selection", spy)
    return records


def _fast_leader_guard_holds(tk: int) -> tuple[int, int, int]:
    """Recompute the pure-int guard of `_forward_fast_decode` for the test config."""
    r = BLOCK_SIZE
    q_blk = (tk - 1) // r
    tail = tk - q_blk * r
    n_blks_take = min(q_blk, max(0, (TOKEN_BUDGET - tail) // r))
    n_pool_take = min(q_blk, max(0, (CANDIDATE_BUDGET - tail) // r))
    return q_blk, n_blks_take, n_pool_take


@pytest.mark.parametrize("indexer_dtype", [torch.float32, torch.bfloat16])
def test_decode_single_topk_leaders_match_previous_fast_runtime(
    indexer_dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _tiny_qwen3()
    bank = _tiny_bank(model, dtype=indexer_dtype)
    set_seed(5)
    ids = torch.randint(0, 256, (1, 56))
    n_prefill, steps = 29, 10

    with monkeypatch.context() as patch:
        records = _install_leader_selection_spy(patch)
        got, backend = _decode(
            model, bank, ids, n_prefill=n_prefill, steps=steps
        )
    reference, reference_backend = _decode(
        model,
        bank,
        ids,
        n_prefill=n_prefill,
        steps=steps,
        disable_fast_decode=True,
    )

    assert backend.runtime_stats["fast_decode_calls"] > 0
    assert reference_backend.runtime_stats["fast_decode_calls"] == 0
    # The guard must be live for every one of these Decode steps, otherwise the assertion
    # below would be vacuous.
    live_steps = [
        tk
        for tk in range(n_prefill + 1, n_prefill + steps + 1)
        if (lambda g: 0 < g[1] < g[0] and g[1] <= g[2] < g[0])(_fast_leader_guard_holds(tk))
    ]
    assert len(live_steps) == steps
    # Two leaders per Decode step (GROUP_SIZE=2 over four layers).
    assert len(records) == 2 * steps
    assert all(record["sel_matches"] for record in records)
    assert all(record["pool_matches"] for record in records)
    assert {record["n_blks_take"] for record in records} == {1}
    assert {record["n_pool_take"] for record in records} == {3}
    # The mandatory sink is always pooled, whether or not it is part of the raw Top-K.
    assert all(record["sink_pooled"] for record in records)

    torch.testing.assert_close(got, reference, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# (3) `score_candidates`: gather before cast, exact parity, autograd untouched
# ---------------------------------------------------------------------------


def _bf16_candidate_fixture() -> tuple[
    TokenIndexer, torch.Tensor, torch.LongTensor, torch.Tensor, torch.LongTensor
]:
    set_seed(41)
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=1, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    bank = IndexerBank(hidden_size=HIDDEN, num_layers=1, config=cfg).to(torch.bfloat16)
    layer = bank.get_layer(0).eval()
    hidden = torch.randn(1, 1, HIDDEN)
    positions = torch.tensor([[9]], dtype=torch.long)
    k_idx = torch.randn(1, 1, 12, HEAD_DIM).to(torch.bfloat16)
    slots = torch.tensor([[[11, 5, 0]]], dtype=torch.long)
    return layer, hidden, positions, k_idx, slots


def test_score_candidates_gathers_before_fp32_cast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer, hidden, positions, k_idx, slots = _bf16_candidate_fixture()
    seen: list[tuple[torch.dtype, tuple[int, ...]]] = []
    original_index_select = torch.index_select

    def spy(input, dim, index, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append((input.dtype, tuple(input.shape)))
        return original_index_select(input, dim, index, *args, **kwargs)

    monkeypatch.setattr(torch, "index_select", spy)
    got = layer.score_candidates(hidden, positions, k_idx, slots)

    # Exactly one gather, over the *un-cast* BF16 `[Tk, D]` matrix and its `M` candidates,
    # never over a full `[Tk, D]` FP32 copy of the key matrix.
    assert seen == [(torch.bfloat16, (12, HEAD_DIM))]
    assert got.shape == (1, 1, 3)
    assert got.dtype == torch.float32


def test_score_candidates_no_grad_gather_first_even_for_requires_grad_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inference keeps the memory optimization even for a leaf key created with grad enabled."""
    layer, hidden, positions, k_base, slots = _bf16_candidate_fixture()
    k_idx = k_base.detach().requires_grad_()
    seen: list[tuple[torch.dtype, tuple[int, ...]]] = []
    original_index_select = torch.index_select

    def spy(input, dim, index, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append((input.dtype, tuple(input.shape)))
        return original_index_select(input, dim, index, *args, **kwargs)

    monkeypatch.setattr(torch, "index_select", spy)
    with torch.no_grad():
        got = layer.score_candidates(hidden, positions, k_idx, slots)

    assert seen == [(torch.bfloat16, (12, HEAD_DIM))]
    assert got.shape == (1, 1, 3)
    assert not got.requires_grad


def test_score_candidates_bf16_gather_matches_full_cast_exactly() -> None:
    layer, hidden, positions, k_idx, slots = _bf16_candidate_fixture()
    got = layer.score_candidates(hidden, positions, k_idx, slots)
    reference = _reference_score_candidates_full_cast(
        layer, hidden, positions, k_idx, slots
    )
    # bf16 -> fp32 is exact, so gathering first is bit-identical to casting first.
    assert torch.equal(got, reference)


def test_score_candidates_bf16_duplicate_slot_backward_matches_legacy_cast_first() -> None:
    """Training keeps the legacy FP32 scatter accumulation for duplicate/padded slots.

    `-1` padding clamps to block 0, so duplicate key rows are part of the normal candidate
    contract. The inference memory optimization (gather BF16, then cast) must not change the
    accepted training gradient, whose `index_select` backward accumulated in FP32.
    """
    layer, hidden, positions, k_base, _slots = _bf16_candidate_fixture()
    slots = torch.tensor([[[11, 5, 0, -1, -1]]], dtype=torch.long)
    k_got = k_base.detach().requires_grad_()
    k_ref = k_base.detach().requires_grad_()

    got = layer.score_candidates(hidden, positions, k_got, slots)
    reference = _reference_score_candidates_full_cast(layer, hidden, positions, k_ref, slots)
    assert torch.equal(got, reference)

    upstream = torch.linspace(0.5, 1.5, steps=int(got.numel()), dtype=torch.float32).view_as(got)
    got.backward(upstream)
    reference.backward(upstream)
    assert k_got.grad is not None and k_ref.grad is not None
    # Bit-exact legacy gradient: duplicate slot contributions are scatter-accumulated in
    # FP32 and only then rounded back to BF16.
    assert torch.equal(k_got.grad, k_ref.grad)


def test_score_candidates_autograd_still_works_with_grad_enabled() -> None:
    set_seed(43)
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=1, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    layer = TokenIndexer(HIDDEN, cfg)
    for parameter in layer.parameters():
        parameter.requires_grad_(True)
    hidden = torch.randn(1, 1, HIDDEN, requires_grad=True)
    positions = torch.tensor([[9]], dtype=torch.long)
    k_idx = torch.randn(1, 1, 12, HEAD_DIM, requires_grad=True)
    slots = torch.tensor([[[11, 5, 0]]], dtype=torch.long)

    assert torch.is_grad_enabled()
    # The autograd-preserving guard must refuse dispatch while grad mode is on.
    assert not layer._can_dispatch_triton_decode_score(
        torch.randn(1, 4, 1, HEAD_DIM, requires_grad=True), k_idx
    )

    out = layer.score_candidates(hidden, positions, k_idx, slots)
    assert out.requires_grad
    out.sum().backward()

    # `score_candidates` receives pre-projected Indexer keys, so only the query/weight
    # projections are in the graph; the gathered key tensor itself must receive gradients.
    for module_name in ("q_proj", "w_proj"):
        grad = getattr(layer, module_name).weight.grad
        assert grad is not None, module_name
        assert torch.isfinite(grad).all(), module_name
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert k_idx.grad is not None and torch.isfinite(k_idx.grad).all()


def test_triton_decode_score_guard_requires_inference_and_cuda() -> None:
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=1, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    layer = TokenIndexer(HIDDEN, cfg)
    q_idx = torch.randn(1, 4, 1, HEAD_DIM)
    k_idx = torch.randn(1, 1, 12, HEAD_DIM)

    # CPU tensors never dispatch, even in inference mode.
    with torch.no_grad():
        assert not layer._can_dispatch_triton_decode_score(q_idx, k_idx)
    # Autograd-connected inputs never dispatch under grad mode either.
    assert torch.is_grad_enabled()
    assert not layer._can_dispatch_triton_decode_score(
        q_idx.requires_grad_(), k_idx.requires_grad_()
    )


# ---------------------------------------------------------------------------
# (4) Compact Decode slot expansion: int32/int64, cached offsets, checkpoint parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tk", [9, 12, 13, 17, 31])
def test_expand_unique_block_slots_decode_int32_and_int64(tk: int) -> None:
    r = BLOCK_SIZE
    q_blk = (tk - 1) // r
    tail_len = tk - q_blk * r
    n_take = max(0, min(q_blk, 2))
    selected = torch.arange(q_blk - n_take, q_blk, dtype=torch.long).view(1, 1, -1)

    out_i32 = expand_unique_block_slots_decode(
        selected.to(torch.int32),
        q_blk_int=q_blk,
        tail_len_int=tail_len,
        tk=tk,
        block_size=r,
    )
    out_i64 = expand_unique_block_slots_decode(
        selected,
        q_blk_int=q_blk,
        tail_len_int=tail_len,
        tk=tk,
        block_size=r,
    )
    assert out_i32.dtype == torch.int32
    assert out_i64.dtype == torch.int32
    assert torch.equal(out_i32, out_i64)
    assert int(out_i32.shape[-1]) == n_take * r + tail_len
    assert torch.equal(out_i32, out_i32.sort().values)


def test_expand_unique_block_slots_decode_reuses_cached_offsets() -> None:
    r = 13  # distinctive block size: an isolated cache key
    device = torch.device("cpu")
    cache_key = ("cpu", None, r)
    sa._BLOCK_OFFSET_CACHE.pop(cache_key, None)

    blocks = torch.tensor([[[3, 1]]], dtype=torch.long)
    first = expand_unique_block_slots_decode(
        blocks, q_blk_int=5, tail_len_int=2, tk=67, block_size=r
    )
    assert cache_key in sa._BLOCK_OFFSET_CACHE
    cached = sa._BLOCK_OFFSET_CACHE[cache_key]
    assert cached.dtype == torch.int32
    assert cached.tolist() == list(range(r))
    cached_version = cached._version

    entries_before = len(sa._BLOCK_OFFSET_CACHE)
    second = expand_unique_block_slots_decode(
        blocks, q_blk_int=5, tail_len_int=2, tk=67, block_size=r
    )
    assert torch.equal(first, second)
    assert len(sa._BLOCK_OFFSET_CACHE) == entries_before
    # Same shared tensor, untouched (read-only cache contract).
    assert sa._BLOCK_OFFSET_CACHE[cache_key] is cached
    assert cached._version == cached_version
    assert torch.equal(sa._block_offsets_int32(r, device), cached)

    # A different block size gets its own entry.
    other = sa._block_offsets_int32(r + 4, device)
    assert other.shape == (r + 4,)
    assert sa._BLOCK_OFFSET_CACHE[("cpu", None, r + 4)] is other
    sa._BLOCK_OFFSET_CACHE.pop(("cpu", None, r + 4), None)
    sa._BLOCK_OFFSET_CACHE.pop(cache_key, None)


def test_block_offset_cache_is_not_an_nn_module_buffer() -> None:
    assert isinstance(sa._BLOCK_OFFSET_CACHE, dict)
    assert not isinstance(sa._BLOCK_OFFSET_CACHE, torch.nn.Module)
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=1, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    layer = TokenIndexer(HIDDEN, cfg)
    assert not any("offset" in name for name in layer.state_dict())
    assert not any("offset" in name for name in dict(layer.named_buffers()))


def test_decode_keeps_checkpoint_keys_identical() -> None:
    """No new parameters/buffers: `state_dict()` keys are unchanged by a Decode run."""
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    keys_before = tuple(bank.state_dict().keys())
    set_seed(7)
    ids = torch.randint(0, 256, (1, 40))
    _, backend = _decode(model, bank, ids, n_prefill=29, steps=4)

    assert backend.runtime_stats["fast_decode_calls"] > 0
    assert tuple(bank.state_dict().keys()) == keys_before
    # Every cached checkpoint tensor still loads strictly into the post-Decode module.
    bank.load_state_dict(bank.state_dict(), strict=True)
    assert not any("block_offset" in key for key in keys_before)


def test_out_dtype_coercion_skips_matching_dtype() -> None:
    tensor = torch.randn(2, 3)
    assert sa._as_out_dtype(tensor, torch.float32) is tensor
    bf16 = tensor.to(torch.bfloat16)
    promoted = sa._as_out_dtype(bf16, torch.float32)
    assert promoted is not bf16
    assert promoted.dtype == torch.float32
    assert torch.equal(promoted, bf16.float())


# ---------------------------------------------------------------------------
# (5) CUDA/ROCm Triton parity (cleanly skipped on CPU hosts)
# ---------------------------------------------------------------------------

_CUDA_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton Indexer Score kernels require CUDA/ROCm"
)


def _require_triton_indexer_score() -> None:
    pytest.importorskip("hhsa.kernels.triton_indexer_score")
    if indexer_mod.triton_indexer_score_decode is None:
        pytest.skip("hhsa.kernels.triton_indexer_score has no decode implementation")
    if not indexer_mod.triton_indexer_score_available():
        pytest.skip("Triton is not available on this host")


@_CUDA_ONLY
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_score_from_qk_matches_pytorch_reference(dtype: torch.dtype) -> None:
    _require_triton_indexer_score()
    set_seed(101)
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=1, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    layer = TokenIndexer(HIDDEN, cfg).cuda().to(dtype)
    layer.eval()
    q_idx = torch.randn(1, 4, 1, HEAD_DIM, device="cuda", dtype=dtype)
    k_idx = torch.randn(1, 1, 24, HEAD_DIM, device="cuda", dtype=dtype)
    w_idx = torch.rand(1, 4, 1, device="cuda", dtype=torch.float32)

    with torch.no_grad():
        assert layer._can_dispatch_triton_decode_score(q_idx, k_idx, w_idx)
        got = layer.score_from_qk(q_idx, k_idx, w_idx)
    reference = _reference_score_from_qk(layer, q_idx, k_idx, w_idx)
    assert got.shape == reference.shape
    assert got.dtype == torch.float32
    atol, rtol = (1e-5, 1e-4) if dtype == torch.float32 else (1e-3, 1e-2)
    torch.testing.assert_close(got, reference, atol=atol, rtol=rtol)


@_CUDA_ONLY
def test_triton_score_candidates_matches_pytorch_including_padding() -> None:
    """`-1` slots keep the PyTorch `clamp_min(0)` (block-0) padding semantics."""
    _require_triton_indexer_score()
    set_seed(103)
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=1, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    layer = TokenIndexer(HIDDEN, cfg).cuda().to(torch.bfloat16)
    layer.eval()
    hidden = torch.randn(1, 1, HIDDEN, device="cuda")
    positions = torch.tensor([[30]], dtype=torch.long, device="cuda")
    k_idx = torch.randn(1, 1, 32, HEAD_DIM, device="cuda").to(torch.bfloat16)
    slots = torch.tensor([[[31, 5, 0, -1, 17]]], dtype=torch.long, device="cuda")

    with torch.no_grad():
        assert layer._can_dispatch_triton_decode_score(
            layer.project_q(hidden, positions), k_idx, layer.project_w(hidden)
        )
        got = layer.score_candidates(hidden, positions, k_idx, slots)
    reference = _reference_score_candidates_full_cast(
        layer, hidden, positions, k_idx, slots
    )
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, reference, atol=1e-3, rtol=1e-2)


@_CUDA_ONLY
def test_cuda_autocast_decode_scoring_preserves_pytorch_matmul() -> None:
    _require_triton_indexer_score()
    set_seed(104)
    cfg = IndexerConfig(
        num_q_heads=4, num_k_heads=1, head_dim=HEAD_DIM, block_size=BLOCK_SIZE
    )
    layer = TokenIndexer(HIDDEN, cfg).cuda().eval()
    hidden = torch.randn(1, 1, HIDDEN, device="cuda")
    positions = torch.tensor([[30]], device="cuda")
    q_idx = torch.randn(1, 4, 1, HEAD_DIM, device="cuda")
    k_idx = torch.randn(1, 1, 32, HEAD_DIM, device="cuda")
    slots = torch.tensor([[[31, 5, 0, -1, 17]]], device="cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        # With grad enabled, both APIs use the PyTorch reference path.
        with torch.enable_grad():
            expected_all = layer.score_from_qk(q_idx, k_idx)
            expected_candidates = layer.score_candidates(hidden, positions, k_idx, slots)
        with torch.no_grad():
            actual_all = layer.score_from_qk(q_idx, k_idx)
            actual_candidates = layer.score_candidates(hidden, positions, k_idx, slots)

    torch.testing.assert_close(actual_all, expected_all, rtol=0, atol=0)
    torch.testing.assert_close(actual_candidates, expected_candidates, rtol=0, atol=0)
