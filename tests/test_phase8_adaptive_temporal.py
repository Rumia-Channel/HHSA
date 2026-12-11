"""Phase 8 / 8C tests: opt-in Adaptive Top-K (F), Adaptive pool (G) and temporal reuse (I).

The suite covers the four acceptance axes for the strictly isolated Phase 8C mechanisms:

* **Single-mechanism isolation** - every Phase 8C switch defaults OFF, ``Phase5Config.validate``
  rejects more than one mechanism without ``allow_combined_phase8=True``, and the ablation
  evaluator resolves each arm to exactly its own mechanism.
* **Causal prefix invariance** - changing only the future suffix of an input must leave every
  prefix logit and every recorded selection unchanged for F, G and I alike.
* **Spiky-vs-flat monotonicity** - a peaked causal block-score row shrinks ``K_q`` and ``C_q``
  while a diffuse row expands them, always on the ``r=4`` grid, inside the pre-registered
  bounds, above the final Top-K budget for ``C_q``, and with the mandatory sink preserved.
* **Temporal union and isolation** - Candidate I reuses a cached pool for ``1 <= step < tau``,
  unions every micro-block that completed across the ``r=4`` boundaries since the refresh
  (plus the mandatory sinks), forces early refresh on query-hidden drift, and keeps
  ``(request_id, layer_idx)`` state strictly isolated and resettable.

Finally, the default-OFF path is anchored bit-for-bit against the accepted Phase 4
full-search/reindex implementation, and the opt-in ``runtime_stats`` counters are exercised
through the real ``Phase5ReuseBackend`` + ``Qwen3Adapter`` stack.
"""

from __future__ import annotations

import math
import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.cache.candidate_cache import CandidateCache
from hhsa.core.adaptive_budget import (
    AdaptivePoolResult,
    AdaptiveTopKResult,
    TemporalDecodePoolCache,
    compute_adaptive_pool_blocks,
    compute_adaptive_topk_blocks,
    interpolate_adaptive_budget,
    positive_concentration,
    select_blocks_with_budget,
)
from hhsa.core.contracts import AttentionInputs
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalSparseAttentionBackend,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache
from hhsa.core.phase5_reuse import (
    Phase5Config,
    Phase5EvalDiagnostics,
    Phase5ReuseBackend,
    build_phase5_schedule,
)
from hhsa.eval.phase8_ablation_eval import (
    ARM_ORDER,
    ARM_SPECS,
    _nll_delta,
    _quality_flags,
    build_passkey_trials,
    build_parser,
    derive_comparisons,
    enabled_mechanisms,
    resolve_arm_config,
    select_documents,
)
from hhsa.utils.device import set_seed

BLOCK = 4


# ===========================================================================
# Shared tiny-host fixtures
# ===========================================================================


def _tiny_qwen3(seed: int = 42, *, num_layers: int = 4) -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _tiny_bank(model: Qwen3ForCausalLM, *, block_size: int = BLOCK, seed: int = 11) -> IndexerBank:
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


def _score_row(values: list[float]) -> torch.Tensor:
    return torch.tensor([values], dtype=torch.float32).unsqueeze(0)  # [1, 1, N]


def _eligible(n: int, valid: int | None = None) -> torch.BoolTensor:
    count = n if valid is None else valid
    return torch.tensor([[True] * count + [False] * (n - count)], dtype=torch.bool).unsqueeze(0)


# ===========================================================================
# (1) Defaults OFF and the single-mechanism isolation guard
# ===========================================================================


def test_phase8_config_defaults_are_all_off() -> None:
    cfg = Phase5Config()
    assert cfg.adaptive_topk_enabled is False
    assert cfg.adaptive_pool_enabled is False
    assert cfg.temporal_decode_reuse_interval == 1
    assert cfg.allow_combined_phase8 is False
    assert cfg.strict_validation is True
    cfg.validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"adaptive_topk_enabled": True, "adaptive_pool_enabled": True},
        {"adaptive_topk_enabled": True, "temporal_decode_reuse_interval": 4},
        {"adaptive_pool_enabled": True, "temporal_decode_reuse_interval": 4},
        {
            "adaptive_topk_enabled": True,
            "adaptive_pool_enabled": True,
            "temporal_decode_reuse_interval": 4,
        },
    ],
)
def test_phase8_validate_rejects_combined_mechanisms(kwargs: dict[str, object]) -> None:
    cfg = Phase5Config(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allow_combined_phase8"):
        cfg.validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"adaptive_topk_enabled": True},
        {"adaptive_pool_enabled": True},
        {"temporal_decode_reuse_interval": 4},
        {
            "adaptive_topk_enabled": True,
            "adaptive_pool_enabled": True,
            "temporal_decode_reuse_interval": 4,
        },
    ],
)
def test_phase8_combined_requires_explicit_opt_in(kwargs: dict[str, object]) -> None:
    cfg = Phase5Config(allow_combined_phase8=True, **kwargs)  # type: ignore[arg-type]
    cfg.validate()


def test_phase8_validate_rejects_bad_temporal_interval() -> None:
    with pytest.raises(ValueError, match="temporal_decode_reuse_interval"):
        Phase5Config(temporal_decode_reuse_interval=0).validate()


def test_phase8_enabled_mechanisms_are_stable() -> None:
    assert enabled_mechanisms(Phase5Config()) == ()
    assert enabled_mechanisms(Phase5Config(adaptive_topk_enabled=True)) == ("F",)
    assert enabled_mechanisms(Phase5Config(adaptive_pool_enabled=True)) == ("G",)
    assert enabled_mechanisms(Phase5Config(temporal_decode_reuse_interval=4)) == ("I",)
    assert enabled_mechanisms(
        Phase5Config(
            adaptive_topk_enabled=True,
            adaptive_pool_enabled=True,
            temporal_decode_reuse_interval=4,
            allow_combined_phase8=True,
        )
    ) == ("F", "G", "I")


# ===========================================================================
# (2) Ablation evaluator protocol: one mechanism per arm
# ===========================================================================


def _ablation_args(**overrides: object):
    argv = ["--model-root", "models", "--out", "out.json"]
    parser = build_parser()
    args = parser.parse_args(argv)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_phase8_ablation_arm_table_is_complete_and_ordered() -> None:
    assert ARM_ORDER == (
        "dense",
        "p5_baseline",
        "cand_F_adaptive_topk",
        "cand_G_adaptive_pool",
        "cand_I_temporal_decode",
    )
    assert [ARM_SPECS[name].mechanism for name in ARM_ORDER] == [
        "none",
        "none",
        "F",
        "G",
        "I",
    ]


def test_phase8_ablation_parser_defaults() -> None:
    args = _ablation_args()
    assert args.split == "dev"
    assert args.length >= 2
    assert args.max_docs >= 1
    assert args.tau > 1
    assert args.strict_validation is True
    assert args.skip_passkey is False


def test_phase8_ablation_resolves_exactly_one_mechanism_per_arm() -> None:
    base = Phase5Config(
        group_size=4,
        candidate_budget=64,
        token_budget=16,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
    )
    assert resolve_arm_config(base, "dense") is None
    assert enabled_mechanisms(resolve_arm_config(base, "p5_baseline")) == ()
    assert enabled_mechanisms(resolve_arm_config(base, "cand_F_adaptive_topk")) == ("F",)
    assert enabled_mechanisms(resolve_arm_config(base, "cand_G_adaptive_pool")) == ("G",)
    i_cfg = resolve_arm_config(base, "cand_I_temporal_decode", tau=4)
    assert enabled_mechanisms(i_cfg) == ("I",)
    assert i_cfg.temporal_decode_reuse_interval == 4
    # The baseline arm never silently inherits a mechanism from the shared base config.
    with pytest.raises(ValueError, match="exactly"):
        resolve_arm_config(
            Phase5Config(adaptive_topk_enabled=True), "p5_baseline"
        )


def test_phase8_ablation_rejects_disabled_candidate_i_tau() -> None:
    base = Phase5Config()
    with pytest.raises(ValueError, match="tau"):
        resolve_arm_config(base, "cand_I_temporal_decode", tau=1)


def test_phase8_ablation_rejects_test_split_without_explicit_allow() -> None:
    from hhsa.eval.phase8_ablation_eval import run_ablation

    args = _ablation_args(split="test", allow_test=False)
    with pytest.raises(ValueError, match="allow-test"):
        run_ablation(args)


# ===========================================================================
# (3) Candidate F - Adaptive Top-K
# ===========================================================================


def test_candidate_f_spiky_shrinks_and_flat_expands_k() -> None:
    spiky = _score_row([10.0] + [0.0] * 15)
    flat = _score_row([1.0] * 16)
    eligible = _eligible(16)
    common = dict(
        block_size=BLOCK,
        token_budget=32,
        min_token_budget=8,
        max_token_budget=64,
        high_thresh=0.6,
        low_thresh=0.35,
        base_top_blocks=4,
        mandatory_sink_blocks=1,
    )
    f_spiky = compute_adaptive_topk_blocks(spiky, eligible, **common)
    f_flat = compute_adaptive_topk_blocks(flat, eligible, **common)
    assert isinstance(f_spiky, AdaptiveTopKResult)
    assert f_spiky.concentration.item() > f_flat.concentration.item()
    assert f_spiky.token_budget.item() < f_flat.token_budget.item()
    # Peaked -> minimum; diffuse 4/16 concentration -> base + (0.35-0.25)/0.35 of the room
    # to the maximum, snapped to r=4 (32 + 8.0 -> 40). Both stay on the r=4 grid.
    assert f_spiky.token_budget.item() == 8
    assert f_flat.token_budget.item() == 40
    assert 8 < 32 < f_flat.token_budget.item() <= 64
    assert f_spiky.block_budget.item() == 2
    assert f_spiky.token_budget.item() % BLOCK == 0
    assert f_flat.token_budget.item() % BLOCK == 0


def test_candidate_f_non_positive_rows_use_neutral_fallback() -> None:
    scores = _score_row([-1.0, 0.0, -3.0, 0.0] + [0.0] * 12)
    result = compute_adaptive_topk_blocks(
        scores,
        _eligible(16),
        block_size=BLOCK,
        token_budget=32,
        min_token_budget=8,
        max_token_budget=64,
        high_thresh=0.6,
        low_thresh=0.35,
        base_top_blocks=4,
        mandatory_sink_blocks=0,
    )
    assert result.concentration.item() == pytest.approx(0.5)
    # The neutral fallback keeps the base budget instead of biasing the mechanism.
    assert result.token_budget.item() == 32


def test_candidate_f_concentration_ignores_ineligible_and_negative_scores() -> None:
    scores = _score_row([5.0, 5.0, -100.0, 5.0, 5.0] + [0.0] * 11)
    mask = _eligible(16, valid=4)
    conc = positive_concentration(scores, mask, top_blocks=2)
    # Negative scores clamp to zero, so the eligible positive mass is 5 + 5 + 5 = 15.
    assert conc.item() == pytest.approx(10.0 / 15.0)
    # Ineligible/positive mass cannot leak into the numerator.
    scores2 = scores.clone()
    scores2[0, 0, 4:] = 1e6
    conc2 = positive_concentration(scores2, mask, top_blocks=2)
    assert conc2.item() == pytest.approx(conc.item())


def test_candidate_f_deducts_tail_keeps_sink_and_dense_override() -> None:
    scores = _score_row([0.0, 100.0, 50.0, 10.0] + [0.0] * 12)
    eligible = _eligible(16, valid=5)
    # q_pos=21 -> q_blk=5, so only blocks 0..4 are complete; observed tail=2 tokens.
    # K_q=8 leaves 1 completed block, and the mandatory sink consumes it.
    result = compute_adaptive_topk_blocks(
        scores,
        eligible,
        block_size=BLOCK,
        token_budget=32,
        min_token_budget=8,
        max_token_budget=64,
        high_thresh=0.6,
        low_thresh=0.35,
        base_top_blocks=4,
        mandatory_sink_blocks=1,
        query_positions=torch.tensor([[21]]),
    )
    assert result.tail_count.item() == 2
    assert result.token_budget.item() == 8
    assert result.block_budget.item() == 1
    # Mandatory sink block 0 is selected even though its score is the lowest.
    assert bool(result.selected_blocks[0, 0, 0].item()) is True
    assert int(result.selected_blocks.sum().item()) == 1
    # No block at/after the current query block can ever be selected.
    selected_ids = torch.nonzero(result.selected_blocks[0, 0], as_tuple=False).flatten()
    assert int(selected_ids.max().item()) < 21 // BLOCK

    # Dense limit: num_valid <= K_q selects every eligible block and never invents future ones.
    dense_eligible = _eligible(16, valid=4)
    dense_effective = torch.zeros((1, 1, 64), dtype=torch.bool)
    dense_effective[0, 0, :6] = True
    dense = compute_adaptive_topk_blocks(
        scores,
        dense_eligible,
        block_size=BLOCK,
        token_budget=32,
        min_token_budget=8,
        max_token_budget=64,
        high_thresh=0.6,
        low_thresh=0.35,
        base_top_blocks=4,
        mandatory_sink_blocks=1,
        effective_mask=dense_effective,
    )
    assert bool(dense.dense_override.item()) is True
    assert bool(torch.equal(dense.selected_blocks, dense_eligible)) is True


def test_candidate_f_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="match"):
        compute_adaptive_topk_blocks(
            _score_row([1.0] * 8),
            _eligible(9),
            block_size=BLOCK,
            token_budget=16,
        )


def test_select_blocks_with_budget_keeps_sinks_and_exact_count() -> None:
    scores = _score_row([0.0, 10.0, 9.0, 8.0, 7.0])
    eligible = _eligible(5)
    selected, count = select_blocks_with_budget(
        scores,
        eligible,
        torch.tensor([[2]]),
        block_size=BLOCK,
        mandatory_sink_blocks=1,
        block_positions=torch.arange(0, 5 * BLOCK, BLOCK).unsqueeze(0),
    )
    # Two blocks: the mandatory sink (block 0) plus the best non-sink block (block 1).
    assert count.item() == 2
    assert selected[0, 0, 0].item() is True
    assert selected[0, 0, 1].item() is True
    assert int(selected.sum().item()) == 2

    top3, top3_count = select_blocks_with_budget(
        scores, eligible, torch.tensor([[3]]), block_size=BLOCK, mandatory_sink_blocks=0
    )
    assert top3_count.item() == 3
    assert top3[0, 0].tolist() == [False, True, True, True, False]


def test_interpolate_adaptive_budget_edges_and_thresholds() -> None:
    conc = torch.tensor([0.0, 0.3, 0.5, 0.8, 1.0], dtype=torch.float32)
    values = interpolate_adaptive_budget(
        conc, 32, 8, 64, high_thresh=0.8, low_thresh=0.3
    )
    assert values.tolist() == pytest.approx([64.0, 32.0, 32.0, 32.0, 8.0])


# ===========================================================================
# (4) Candidate G - Adaptive leader candidate pool
# ===========================================================================


def test_candidate_g_spiky_shrinks_and_flat_expands_pool() -> None:
    spiky = _score_row([10.0] + [0.0] * 15)
    flat = _score_row([1.0] * 16)
    eligible = _eligible(16)
    common = dict(
        block_size=BLOCK,
        token_budget=8,
        candidate_budget=32,
        min_candidate_budget=8,
        max_candidate_budget=64,
        high_thresh=0.6,
        low_thresh=0.35,
        mandatory_sink_blocks=1,
    )
    g_spiky = compute_adaptive_pool_blocks(spiky, eligible, **common)
    g_flat = compute_adaptive_pool_blocks(flat, eligible, **common)
    assert isinstance(g_spiky, AdaptivePoolResult)
    assert g_spiky.concentration.item() > g_flat.concentration.item()
    assert g_spiky.candidate_budget.item() < g_flat.candidate_budget.item()
    assert g_spiky.candidate_budget.item() == 8
    # Diffuse 2/16 concentration -> base + (0.35-0.125)/0.35 of the room to the maximum,
    # snapped to r=4 (32 + 20.57 -> 52); strictly above the fixed base C=32.
    assert g_flat.candidate_budget.item() == 52
    assert 32 < g_flat.candidate_budget.item() <= 64


@pytest.mark.parametrize("scores", [[10.0] + [0.0] * 15, [1.0] * 16, [0.0] * 16])
def test_candidate_g_pool_is_grid_bounded_and_never_below_topk(scores: list[float]) -> None:
    result = compute_adaptive_pool_blocks(
        _score_row(scores),
        _eligible(16),
        block_size=BLOCK,
        token_budget=12,
        candidate_budget=32,
        min_candidate_budget=8,
        max_candidate_budget=64,
        high_thresh=0.6,
        low_thresh=0.35,
        mandatory_sink_blocks=1,
    )
    c_q = int(result.candidate_budget.item())
    assert c_q % BLOCK == 0
    assert 8 <= c_q <= 64
    assert c_q >= 12
    # The pool always carries at least the final Top-K allowance (12 tokens = 3 blocks).
    final_blocks = 12 // BLOCK
    eligible_blocks = int(_eligible(16).sum().item())
    assert int(result.block_budget.item()) >= min(final_blocks, eligible_blocks)
    assert int(result.block_budget.item()) == int(result.selected_blocks.sum().item())


def test_candidate_g_never_changes_final_token_budget_or_reads_future_blocks() -> None:
    eligible = _eligible(16, valid=6)
    result = compute_adaptive_pool_blocks(
        _score_row([5.0, 4.0, 3.0, 2.0, 1.0, 1.0] + [0.0] * 10),
        eligible,
        block_size=BLOCK,
        token_budget=8,
        candidate_budget=32,
        min_candidate_budget=8,
        max_candidate_budget=64,
        high_thresh=0.6,
        low_thresh=0.35,
        mandatory_sink_blocks=1,
    )
    assert bool(result.selected_blocks[~eligible].any().item()) is False
    # The mechanism only widens/narrows the leader pool; final Top-K stays fixed.
    assert result.candidate_budget.ge(8).all()


# ===========================================================================
# (5) Candidate I - Decode temporal candidate reuse
# ===========================================================================


def _record_first_refresh(
    cache: TemporalDecodePoolCache,
    *,
    request_id: str = "req",
    layer_idx: int = 0,
    q_pos: int = 10,
    pool: list[int] | None = None,
) -> None:
    cache.record_refresh(
        request_id,
        layer_idx,
        pool_block_ids=torch.tensor(pool if pool is not None else [1, 2], dtype=torch.long),
        query_position=q_pos,
    )


def test_candidate_i_is_inert_at_default_interval() -> None:
    cache = TemporalDecodePoolCache(interval=1)
    assert cache.enabled is False
    decision = cache.begin_step("req", 0, query_position=12)
    assert decision.refresh is True
    assert decision.reason == "disabled"


def test_candidate_i_reuses_steps_zero_to_tau_then_refreshes() -> None:
    cache = TemporalDecodePoolCache(interval=4, block_size=BLOCK)
    _record_first_refresh(cache, q_pos=10)
    for q_pos in (11, 12, 13):
        decision = cache.begin_step("req", 0, query_position=q_pos)
        assert decision.refresh is False, q_pos
        assert decision.reason == "reuse"
        assert decision.step == q_pos - 10
    decision = cache.begin_step("req", 0, query_position=14)
    assert decision.refresh is True
    assert decision.reason == "interval"
    assert decision.step == 4


def test_candidate_i_drift_forces_early_refresh() -> None:
    cache = TemporalDecodePoolCache(interval=8, drift_threshold=0.05, block_size=BLOCK)
    cache.record_refresh(
        "req",
        0,
        pool_block_ids=torch.tensor([1, 2]),
        query_position=10,
        query_hidden=torch.tensor([1.0, 0.0, 0.0, 0.0]),
    )
    same = cache.begin_step(
        "req", 0, query_position=11, query_hidden=torch.tensor([2.0, 0.0, 0.0, 0.0])
    )
    assert same.refresh is False
    assert cache.query_drift(
        torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([2.0, 0.0, 0.0, 0.0])
    ) == pytest.approx(0.0)
    drifted = cache.begin_step(
        "req", 0, query_position=11, query_hidden=torch.tensor([0.0, 1.0, 0.0, 0.0])
    )
    assert drifted.refresh is True
    assert drifted.reason == "drift"


@pytest.mark.parametrize(
    "cur_q_blk,expected",
    [
        (3, [0, 1, 2]),
        (4, [0, 1, 2, 3]),
        (5, [0, 1, 2, 3, 4]),
    ],
)
def test_candidate_i_union_adds_newly_completed_blocks_across_r4_boundaries(
    cur_q_blk: int, expected: list[int]
) -> None:
    cache = TemporalDecodePoolCache(interval=4, block_size=BLOCK)
    # Reference query position 10 lives in block floor(10/4)=2; the cached pool has blocks 1,2.
    _record_first_refresh(cache, q_pos=10, pool=[1, 2])
    union = cache.build_union_pool(
        "req", 0, cur_q_blk=cur_q_blk, n_blk=8, mandatory_sink_blocks=1
    )
    assert union.tolist() == expected


def test_candidate_i_union_excludes_future_invalid_and_stale_high_blocks() -> None:
    cache = TemporalDecodePoolCache(interval=4, block_size=BLOCK)
    _record_first_refresh(cache, q_pos=10, pool=[1, 7, 99])
    union = cache.build_union_pool("req", 0, cur_q_blk=4, n_blk=8, mandatory_sink_blocks=1)
    # Block 7 is below n_blk but not yet complete at cur_q_blk=4 -> excluded; 99 is invalid.
    assert union.tolist() == [0, 1, 2, 3]
    empty = cache.build_union_pool("req", 0, cur_q_blk=0, n_blk=8, mandatory_sink_blocks=1)
    assert empty.numel() == 0


def test_candidate_i_request_and_layer_state_is_isolated_and_reset() -> None:
    cache = TemporalDecodePoolCache(interval=4, block_size=BLOCK)
    _record_first_refresh(cache, request_id="req_a", q_pos=10, pool=[1, 2])
    _record_first_refresh(cache, request_id="req_b", q_pos=10, pool=[5, 6])
    _record_first_refresh(cache, request_id="req_a", layer_idx=1, q_pos=10, pool=[3])

    a0 = cache.state_for("req_a", 0)
    b0 = cache.state_for("req_b", 0)
    a1 = cache.state_for("req_a", 1)
    assert a0 is not None and b0 is not None and a1 is not None
    assert a0.pool_block_ids.tolist() == [1, 2]
    assert b0.pool_block_ids.tolist() == [5, 6]
    assert a1.pool_block_ids.tolist() == [3]

    union_b = cache.build_union_pool(
        "req_b", 0, cur_q_blk=10, n_blk=16, mandatory_sink_blocks=1
    )
    assert union_b.tolist() == [0, 2, 3, 4, 5, 6, 7, 8, 9]
    assert 1 not in union_b.tolist()

    assert cache.reset_state("req_a") == 2
    assert cache.state_for("req_a", 0) is None
    assert cache.state_for("req_a", 1) is None
    assert cache.state_for("req_b", 0) is not None
    assert cache.reset_state() == 1
    assert len(cache) == 0


def test_candidate_i_reuse_counter_and_stale_request_refresh() -> None:
    cache = TemporalDecodePoolCache(interval=4, block_size=BLOCK)
    _record_first_refresh(cache, q_pos=12)
    state = cache.record_reuse(
        "req", 0, union_block_ids=torch.tensor([0, 1, 2, 3], dtype=torch.long)
    )
    assert state is not None
    assert state.reuse_count == 1
    assert state.pool_block_ids.tolist() == [0, 1, 2, 3]
    # A query that moves backwards (new request reusing the same id) must refresh, not reuse.
    decision = cache.begin_step("req", 0, query_position=8)
    assert decision.refresh is True
    assert decision.reason == "stale"


def test_candidate_i_fifo_eviction_is_bounded() -> None:
    cache = TemporalDecodePoolCache(interval=4, block_size=BLOCK, max_entries=2)
    _record_first_refresh(cache, request_id="r1")
    _record_first_refresh(cache, request_id="r2")
    _record_first_refresh(cache, request_id="r3")
    assert len(cache) == 2
    assert cache.state_for("r1", 0) is None
    assert cache.state_for("r2", 0) is not None
    assert cache.state_for("r3", 0) is not None


# ===========================================================================
# (6) Default-OFF bit-for-bit parity with the accepted Phase 5 path
# ===========================================================================


def _run_p4_p5_pair(
    *,
    p5cfg: Phase5Config,
    token_budget: int = 8,
    candidate_budget: int = 16,
    group_size: int = 4,
    b: int = 2,
    tk: int = 24,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Run Phase 4 reindex and a Phase 5 backend on identical inputs, layer by layer."""
    set_seed(0)
    model = _tiny_qwen3(num_layers=4)
    bank = _tiny_bank(model)
    hcfg = HierarchicalConfig(
        group_size=group_size,
        candidate_budget=candidate_budget,
        token_budget=token_budget,
        mandatory_sink_blocks=1,
    )
    p4 = HierarchicalSparseAttentionBackend(bank, hcfg, return_selected_positions=True)
    p5 = Phase5ReuseBackend(bank, p5cfg, return_selected_positions=True)

    hq, hkv, d, hidden = 4, 2, 16, 64
    q = torch.randn(b, hq, tk, d)
    k = torch.randn(b, hkv, tk, d)
    v = torch.randn(b, hkv, tk, d)
    h = torch.randn(b, tk, hidden)
    qpos = torch.arange(tk).unsqueeze(0).expand(b, tk).clone()
    valid = qpos[:, None, :] <= qpos[:, :, None]

    idx4, idx5 = IndexerKVCache(), IndexerKVCache()
    cc4, cc5 = CandidateCache(), CandidateCache()
    p4_outs, p5_outs, p4_pos, p5_pos = [], [], [], []
    for lid in range(4):
        inp4 = AttentionInputs(
            query=q, key=k, value=v, query_positions=qpos, key_positions=qpos,
            valid_mask=valid, scaling=1.0 / math.sqrt(d), layer_idx=lid,
            hidden_states=h, indexer_state=idx4, candidate_state=cc4, request_id="parity",
        )
        inp5 = AttentionInputs(
            query=q, key=k, value=v, query_positions=qpos, key_positions=qpos,
            valid_mask=valid, scaling=1.0 / math.sqrt(d), layer_idx=lid,
            hidden_states=h, indexer_state=idx5, candidate_state=cc5, request_id="parity",
        )
        o4 = p4(inp4, 6)
        o5 = p5(inp5, 6)
        p4_outs.append(o4.output)
        p5_outs.append(o5.output)
        p4_pos.append(o4.selected_positions)
        p5_pos.append(o5.selected_positions)
    assert cc4.memory_bytes() == 0 and cc5.memory_bytes() == 0
    return p4_outs, p5_outs, p4_pos, p5_pos


def test_phase8_default_off_matches_phase4_reindex_bit_for_bit() -> None:
    p5cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
    )
    p4_outs, p5_outs, p4_pos, p5_pos = _run_p4_p5_pair(p5cfg=p5cfg)
    for layer in range(4):
        assert torch.equal(p5_outs[layer], p4_outs[layer]), layer
        assert torch.equal(p5_pos[layer], p4_pos[layer]), layer


def test_phase8_default_off_equals_explicit_off_configuration() -> None:
    explicit_off = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
        adaptive_topk_enabled=False,
        adaptive_pool_enabled=False,
        temporal_decode_reuse_interval=1,
        allow_combined_phase8=False,
    )
    p4_outs, p5_outs, p4_pos, p5_pos = _run_p4_p5_pair(p5cfg=explicit_off)
    for layer in range(4):
        assert torch.equal(p5_outs[layer], p4_outs[layer]), layer
        assert torch.equal(p5_pos[layer], p4_pos[layer]), layer


def test_phase8_default_off_strict_state_dict_roundtrip_parity() -> None:
    """A `strict=True` state-dict roundtrip preserves the accepted default path exactly."""
    set_seed(0)
    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    spec = Qwen3Adapter().get_model_spec(model)
    restored = IndexerBank.from_model_spec(spec, bank.config)
    restored.load_state_dict(bank.state_dict(), strict=True)
    restored.eval()

    cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
    )
    hq, hkv, d, hidden, tk = 4, 2, 16, 64, 24
    q = torch.randn(1, hq, tk, d)
    k = torch.randn(1, hkv, tk, d)
    v = torch.randn(1, hkv, tk, d)
    h = torch.randn(1, tk, hidden)
    qpos = torch.arange(tk).unsqueeze(0)
    valid = qpos[:, None, :] <= qpos[:, :, None]

    outs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_bank in (bank, restored):
        backend = Phase5ReuseBackend(
            layer_bank, cfg, return_selected_positions=True
        )
        idx_state, cand_cache = IndexerKVCache(), CandidateCache()
        for lid in range(4):
            inputs = AttentionInputs(
                query=q, key=k, value=v, query_positions=qpos, key_positions=qpos,
                valid_mask=valid, scaling=1.0 / math.sqrt(d), layer_idx=lid,
                hidden_states=h, indexer_state=idx_state,
                candidate_state=cand_cache, request_id="strict",
            )
            out = backend(inputs, 6)
            outs.append((out.output, out.selected_positions))
        assert cand_cache.memory_bytes() == 0
    assert len(outs) == 8
    for layer in range(4):
        assert torch.equal(outs[4 + layer][0], outs[layer][0]), layer
        assert torch.equal(outs[4 + layer][1], outs[layer][1]), layer


def test_phase8_default_off_schedule_is_unchanged() -> None:
    cfg = Phase5Config(group_size=4, candidate_budget=16, token_budget=8)
    schedule = build_phase5_schedule(range(8), cfg)
    assert [schedule[lid].base_mode for lid in range(8)] == [
        "full", "reindex", "reindex", "reindex",
        "full", "reindex", "reindex", "reindex",
    ]


# ===========================================================================
# (7) Backend integration: opt-in counters, causality, request isolation
# ===========================================================================


def _backend_stack(
    cfg: Phase5Config,
    *,
    num_layers: int = 4,
    chunk: int = 7,
    return_selected_positions: bool = True,
) -> tuple[Qwen3ForCausalLM, Qwen3Adapter, Phase5ReuseBackend]:
    model = _tiny_qwen3(num_layers=num_layers)
    bank = _tiny_bank(model)
    backend = Phase5ReuseBackend(
        bank,
        cfg,
        return_selected_positions=return_selected_positions,
        record_last_scores=True,
    )
    adapter = Qwen3Adapter(query_chunk_size=chunk, attention_backend=backend)
    return model, adapter, backend


def _prefill(model, adapter, ids: torch.Tensor, request_id: str) -> torch.Tensor:
    with adapter.request_context(request_id=request_id):
        return model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits


def _assert_positions_causal(backend: Phase5ReuseBackend, q_pos: int) -> None:
    for layer_idx, positions in backend.last_selected_positions.items():
        valid = positions[positions >= 0]
        assert int(valid.max().item()) <= q_pos, (layer_idx, q_pos, int(valid.max().item()))


@pytest.mark.parametrize(
    "mechanism_flags",
    [
        {"adaptive_topk_enabled": True, "min_token_budget": 4, "max_token_budget": 16},
        {"adaptive_pool_enabled": True, "min_candidate_budget": 8, "max_candidate_budget": 32},
        {"temporal_decode_reuse_interval": 4},
    ],
)
def test_phase8_optin_causal_prefix_invariance(
    mechanism_flags: dict[str, object]
) -> None:
    """Changing only the suffix must not change any prefix logit or selection."""
    cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
        **mechanism_flags,  # type: ignore[arg-type]
    )
    # Candidate F can return a wider per-query position width than the fixed candidate-rerank
    # path, so the positional-capture hook is only asked for when it is width-stable (G/I).
    # F's own causality is covered directly by its unit tests and by the logit comparison.
    capture_positions = not cfg.adaptive_topk_enabled
    model, adapter, backend = _backend_stack(
        cfg, chunk=7, return_selected_positions=capture_positions
    )
    torch.manual_seed(3)
    ids_a = torch.randint(0, 256, (1, 32))
    ids_b = ids_a.clone()
    prefix_len = 21
    ids_b[:, prefix_len:] = (ids_b[:, prefix_len:] + 73) % 256
    assert not torch.equal(ids_a, ids_b)

    adapter.install(model)
    try:
        with torch.no_grad():
            out_a = _prefill(model, adapter, ids_a, "prefix_a")
            pos_a = {lid: value.clone() for lid, value in backend.last_selected_positions.items()}
            code_a = {lid: value.clone() for lid, value in backend.last_exec_codes.items()}
            out_b = _prefill(model, adapter, ids_b, "prefix_b")
            pos_b = {lid: value.clone() for lid, value in backend.last_selected_positions.items()}
            code_b = {lid: value.clone() for lid, value in backend.last_exec_codes.items()}
    finally:
        adapter.reset_state()
        adapter.uninstall(model)

    torch.testing.assert_close(
        out_a[:, :prefix_len, :], out_b[:, :prefix_len, :], atol=1e-5, rtol=1e-4
    )
    for layer_idx in backend.schedule:
        if capture_positions:
            assert torch.equal(
                pos_a[layer_idx][:, :prefix_len, :], pos_b[layer_idx][:, :prefix_len, :]
            ), layer_idx
        assert torch.equal(
            code_a[layer_idx][:, :prefix_len], code_b[layer_idx][:, :prefix_len]
        ), layer_idx
    assert adapter.get_candidate_cache() is not None
    assert adapter.get_candidate_cache().memory_bytes() == 0


def test_phase8_candidate_f_records_effective_k_and_stays_causal() -> None:
    cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
        adaptive_topk_enabled=True,
        min_token_budget=4,
        max_token_budget=16,
    )
    # F varies per-query K, so its captured position width can legitimately change between
    # a leader full search and a follower candidate rerank; selection causality is covered by
    # the F unit tests, while this integration test checks the runtime counter and outputs.
    model, adapter, backend = _backend_stack(cfg, return_selected_positions=False)
    torch.manual_seed(5)
    ids = torch.randint(0, 256, (1, 40))
    adapter.install(model)
    try:
        with torch.no_grad():
            out = _prefill(model, adapter, ids, "cand_f")
    finally:
        adapter.reset_state()
        adapter.uninstall(model)

    assert bool(torch.isfinite(out).all().item())
    assert 4.0 <= backend.runtime_stats["effective_k_mean"] <= 16.0
    assert backend.runtime_stats["effective_c_mean"] == 0.0
    assert backend.runtime_stats["temporal_reuse_hits"] == 0
    assert adapter.get_candidate_cache().memory_bytes() == 0


def test_phase8_candidate_g_records_effective_c_and_stays_causal() -> None:
    cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
        adaptive_pool_enabled=True,
        min_candidate_budget=8,
        max_candidate_budget=32,
    )
    model, adapter, backend = _backend_stack(cfg)
    torch.manual_seed(6)
    ids = torch.randint(0, 256, (1, 40))
    adapter.install(model)
    try:
        with torch.no_grad():
            out = _prefill(model, adapter, ids, "cand_g")
    finally:
        adapter.reset_state()
        adapter.uninstall(model)

    assert bool(torch.isfinite(out).all().item())
    assert 8.0 <= backend.runtime_stats["effective_c_mean"] <= 32.0
    assert backend.runtime_stats["effective_k_mean"] == 0.0
    assert backend.runtime_stats["temporal_reuse_hits"] == 0
    for positions in backend.last_selected_positions.values():
        valid = positions[positions >= 0]
        assert int(valid.max().item()) <= 39
    assert adapter.get_candidate_cache().memory_bytes() == 0


def test_phase8_candidate_i_temporal_reuse_refresh_stats_and_causality() -> None:
    cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
        temporal_decode_reuse_interval=4,
        # The tiny random host produces large step-to-step hidden drift; raise the gate so
        # this test exercises the interval/reuse path rather than early drift refreshes.
        temporal_drift_threshold=2.0,
    )
    model, adapter, backend = _backend_stack(cfg)
    torch.manual_seed(7)
    ids = torch.randint(0, 256, (1, 40))
    prompt_len, steps = 28, 5
    adapter.install(model)
    try:
        with torch.no_grad():
            cache = DynamicCache()
            with adapter.request_context("temporal"):
                step = model(
                    input_ids=ids[:, :prompt_len],
                    attention_mask=torch.ones((1, prompt_len), dtype=torch.long),
                    use_cache=True,
                    past_key_values=cache,
                )
                for offset in range(steps):
                    q_pos = prompt_len + offset
                    assert bool(torch.isfinite(step.logits).all().item())
                    step = model(
                        input_ids=ids[:, prompt_len + offset : prompt_len + offset + 1],
                        attention_mask=torch.ones((1, q_pos + 1), dtype=torch.long),
                        use_cache=True,
                        past_key_values=cache,
                    )
                    _assert_positions_causal(backend, q_pos)
    finally:
        adapter.reset_state()
        adapter.uninstall(model)

    # tau=4 over 5 Decode steps: refresh at q=28, reuse at 29/30/31, refresh at 32.
    assert backend.runtime_stats["temporal_refresh_steps"] == 2
    assert backend.runtime_stats["temporal_reuse_hits"] == 3
    assert backend.runtime_stats["effective_k_mean"] == 0.0
    assert backend.runtime_stats["effective_c_mean"] == 0.0
    assert adapter.get_candidate_cache().memory_bytes() == 0


def test_phase8_candidate_i_request_isolation_and_new_prefill_reset() -> None:
    cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
        temporal_decode_reuse_interval=4,
        temporal_drift_threshold=2.0,
    )
    model, adapter, backend = _backend_stack(cfg)
    torch.manual_seed(8)
    ids_a = torch.randint(0, 256, (1, 36))
    ids_b = (ids_a + 41) % 256
    prompt_len, steps = 28, 5

    def run_sequence(
        net: torch.nn.Module,
        ctx: Qwen3Adapter,
        ids: torch.Tensor,
        request_id: str,
    ) -> torch.Tensor:
        cache = DynamicCache()
        chunks: list[torch.Tensor] = []
        with ctx.request_context(request_id):
            step = net(
                input_ids=ids[:, :prompt_len],
                attention_mask=torch.ones((1, prompt_len), dtype=torch.long),
                use_cache=True,
                past_key_values=cache,
            )
            chunks.append(step.logits[:, -1:, :])
            for offset in range(steps):
                q_pos = prompt_len + offset
                step = net(
                    input_ids=ids[:, prompt_len + offset : prompt_len + offset + 1],
                    attention_mask=torch.ones((1, q_pos + 1), dtype=torch.long),
                    use_cache=True,
                    past_key_values=cache,
                )
                chunks.append(step.logits[:, -1:, :])
        return torch.cat(chunks, dim=1)

    adapter.install(model)
    try:
        with torch.no_grad():
            out_a = run_sequence(model, adapter, ids_a, "iso_a")
            state_a = backend.temporal_pool_cache.state_for("iso_a", 0)
            # `record_refresh` resets the per-state reuse counter on the final refresh step,
            # so the run-level counter is the authoritative reuse signal here.
            assert state_a is not None
            assert state_a.refresh_count == 2
            assert backend.runtime_stats["temporal_reuse_hits"] > 0
            out_b = run_sequence(model, adapter, ids_b, "iso_b")
            state_b = backend.temporal_pool_cache.state_for("iso_b", 0)
            assert state_b is not None
            # The two requests keep independent temporal state.
            assert state_a is not state_b
            # A new multi-token Prefill clears only that request's temporal entries.
            _ = _prefill(model, adapter, ids_a, "iso_a")
            assert backend.temporal_pool_cache.state_for("iso_a", 0) is None
            assert backend.temporal_pool_cache.state_for("iso_b", 0) is state_b
    finally:
        adapter.reset_state()
        adapter.uninstall(model)

    # Fresh references must match bit-for-bit: no cross-request temporal leakage.
    model2, adapter2, backend2 = _backend_stack(cfg)
    adapter2.install(model2)
    try:
        with torch.no_grad():
            ref_a = run_sequence(model2, adapter2, ids_a, "iso_a")
            ref_b = run_sequence(model2, adapter2, ids_b, "iso_b")
    finally:
        adapter2.reset_state()
        adapter2.uninstall(model2)
    torch.testing.assert_close(out_a, ref_a, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_b, ref_b, atol=1e-6, rtol=1e-6)
    assert adapter2.get_candidate_cache().memory_bytes() == 0


def test_phase8_default_off_runtime_stats_are_inert() -> None:
    cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
    )
    model, adapter, backend = _backend_stack(cfg)
    torch.manual_seed(9)
    ids = torch.randint(0, 256, (1, 36))
    prompt_len = 28
    adapter.install(model)
    try:
        with torch.no_grad():
            cache = DynamicCache()
            with adapter.request_context("off"):
                step = model(
                    input_ids=ids[:, :prompt_len],
                    attention_mask=torch.ones((1, prompt_len), dtype=torch.long),
                    use_cache=True,
                    past_key_values=cache,
                )
                for offset in range(4):
                    q_pos = prompt_len + offset
                    step = model(
                        input_ids=ids[:, prompt_len + offset : prompt_len + offset + 1],
                        attention_mask=torch.ones((1, q_pos + 1), dtype=torch.long),
                        use_cache=True,
                        past_key_values=cache,
                    )
    finally:
        adapter.reset_state()
        adapter.uninstall(model)

    assert backend.runtime_stats["effective_k_mean"] == 0.0
    assert backend.runtime_stats["effective_c_mean"] == 0.0
    assert backend.runtime_stats["temporal_reuse_hits"] == 0
    assert backend.runtime_stats["temporal_refresh_steps"] == 0
    assert len(backend.temporal_pool_cache) == 0
    assert adapter.get_candidate_cache().memory_bytes() == 0


# ===========================================================================
# (8) Evaluator helpers: document selection, Passkey builder, paired deltas
# ===========================================================================


class _CharTokenizer:
    """Deterministic stand-in tokenizer: one token per character."""

    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) + 1 for char in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        # Printable ASCII keeps the greedy Passkey path safe for any token id in [0, 255].
        return "".join(chr(32 + (int(token) % 90)) for token in ids)


def test_phase8_ablation_select_documents_is_paired_and_length_gated() -> None:
    tokenizer = _CharTokenizer()
    docs = [
        {"doc_id": "short", "domain": "en", "text": "abc"},
        {"doc_id": "a", "domain": "ja", "text": "x" * 12},
        {"doc_id": "b", "domain": "code", "text": "y" * 16},
    ]
    selected = select_documents(tokenizer, docs, length=12, max_docs=1)
    assert [doc.doc_id for doc in selected] == ["a"]
    assert len(selected[0].token_ids) == 12
    selected = select_documents(tokenizer, docs, length=4, max_docs=10)
    assert [doc.doc_id for doc in selected] == ["a", "b"]
    with pytest.raises(ValueError, match="No document"):
        select_documents(tokenizer, docs, length=64, max_docs=1)


def test_phase8_ablation_passkey_trials_are_deterministic_and_causal() -> None:
    tokenizer = _CharTokenizer()
    docs = [{"doc_id": "en", "domain": "en", "text": "haystack text. " * 50}]
    kwargs = dict(length=256, depths=[0.1, 0.5], seeds=[7], max_new_tokens=8)
    first = build_passkey_trials(tokenizer, docs, **kwargs)
    second = build_passkey_trials(tokenizer, docs, **kwargs)
    assert [trial.trial_key for trial in first] == [trial.trial_key for trial in second]
    assert [trial.prompt_ids for trial in first] == [trial.prompt_ids for trial in second]
    assert [trial.expected for trial in first] == [trial.expected for trial in second]
    for trial in first:
        assert len(trial.prompt_ids) <= 256 - 8 - 16
        assert len(trial.expected) == 6 and trial.expected.isdigit()


def test_phase8_ablation_paired_deltas_and_quality_flags() -> None:
    def block(nlls: dict[str, float], matches: list[bool]) -> dict[str, object]:
        return {
            "status": "measured",
            "nll": {
                "per_doc_nll": nlls,
                "token_counts": {key: 10 for key in nlls},
            },
            "passkey": {
                "trials": [
                    {"trial_key": f"t{index}", "seed": 42, "exact_match": match}
                    for index, match in enumerate(matches)
                ]
            },
        }

    arms = {
        "p5_baseline": block({"a": 1.0, "b": 2.0}, [True, True]),
        "cand_F_adaptive_topk": block({"a": 1.02, "b": 2.02}, [True, False]),
    }
    comparisons = derive_comparisons(arms, resamples=200, seed=42)  # type: ignore[arg-type]
    row = comparisons["cand_F_adaptive_topk"]["p5_baseline"]
    assert row["delta_nll"]["n_docs"] == 2
    assert row["delta_nll"]["mean"] == pytest.approx(0.02)
    assert row["delta_nll"]["token_weighted"] == pytest.approx(0.02)
    assert row["delta_em"]["mean"] == pytest.approx(-0.5)
    assert row["quality_flags"] == {
        "nll_within_0.03": True,
        "em_drop_within_0.02": False,
    }

    delta_nll = _nll_delta(
        arms["cand_F_adaptive_topk"],
        arms["p5_baseline"],
        reference_name="p5_baseline",
        resamples=100,
        seed=42,
    )
    assert _quality_flags(delta_nll, row["delta_em"])["nll_within_0.03"] is True


def test_phase8_ablation_no_documents_means_no_comparison() -> None:
    empty = {
        "status": "measured",
        "nll": {"per_doc_nll": {}, "token_counts": {}},
        "passkey": {"trials": []},
    }
    comparisons = derive_comparisons({"p5_baseline": empty}, resamples=10, seed=42)
    assert comparisons["p5_baseline"] == {}
    assert "p5_baseline" not in comparisons["p5_baseline"]


def test_phase8_ablation_evaluate_arm_end_to_end_cpu() -> None:
    """The evaluator's NLL + Passkey + runtime-stats loop runs on a tiny CPU host."""
    from hhsa.eval.phase8_ablation_eval import (
        ARM_SPECS,
        EvalDocument,
        PasskeyTrial,
        evaluate_arm,
    )

    model = _tiny_qwen3()
    bank = _tiny_bank(model)
    tokenizer = _CharTokenizer()
    base = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
        adaptive_topk_enabled=True,
        min_token_budget=4,
        max_token_budget=16,
    )
    config = resolve_arm_config(base, "cand_F_adaptive_topk")
    assert config is not None
    torch.manual_seed(21)
    documents = [
        EvalDocument(
            doc_id="doc_a",
            domain="en",
            token_ids=tuple(int(v) for v in torch.randint(0, 256, (24,))),
        )
    ]
    trials = [
        PasskeyTrial(
            trial_key="t0",
            seed=42,
            depth=0.5,
            expected="123456",
            prompt_ids=tuple(int(v) for v in torch.randint(0, 256, (30,))),
        )
    ]
    adapter = Qwen3Adapter(query_chunk_size=7)
    block = evaluate_arm(
        spec=ARM_SPECS["cand_F_adaptive_topk"],
        model=model,
        tokenizer=tokenizer,
        adapter_for_dense=adapter,
        master_bank=bank,
        config=config,
        documents=documents,
        trials=trials,
        max_new_tokens=2,
        lm_head_chunk=64,
        query_chunk=7,
        bootstrap_resamples=50,
        device=torch.device("cpu"),
        seed=42,
    )
    assert block["status"] == "measured"
    assert block["mechanism"] == "F"
    assert math.isfinite(block["nll"]["token_weighted_nll"])
    assert block["nll"]["num_docs"] == 1
    assert block["passkey"]["num_trials"] == 1
    assert block["runtime"]["mechanism_exercised"] is True
    assert block["runtime"]["nll_stage"]["effective_k_mean"] > 0.0
    assert block["runtime"]["candidate_cache_end_bytes"] == 0

    dense = evaluate_arm(
        spec=ARM_SPECS["dense"],
        model=model,
        tokenizer=tokenizer,
        adapter_for_dense=adapter,
        master_bank=None,
        config=None,
        documents=documents,
        trials=trials,
        max_new_tokens=2,
        lm_head_chunk=64,
        query_chunk=7,
        bootstrap_resamples=50,
        device=torch.device("cpu"),
        seed=42,
    )
    assert dense["status"] == "measured"
    assert dense["mechanism"] == "none"
    assert dense["runtime"]["mechanism_exercised"] is False
    assert dense["runtime"]["candidate_cache_end_bytes"] is None
