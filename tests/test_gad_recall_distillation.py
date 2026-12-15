"""CPU unit and integration tests for Phase 8 / 8B GAD x recall distillation.

Acceptance coverage
-------------------
(a) leader *and* follower objectives send finite gradients into the shared
    :class:`IndexerBank` while the frozen backbone SHA-256 is unchanged;
(b) follower candidate-pool restriction is finite and NaN-free for empty,
    partial, and full ``gold_blocks`` / ``C_l`` intersections;
(c) editing the future suffix leaves leader pools and follower losses invariant;
(d) ``leader_gold_pool_recall`` is computed exactly over causal gold blocks;
(e) ``--init-checkpoint`` is a weights-only warm start distinct from D1
    ``--resume``, and a strict resume matches an uninterrupted run exactly;
(f) the pre-registered YAML config exposes all five arms and the required
    hierarchy / curriculum values.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.contracts import AttentionInputs
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.training import gad_recall_distillation as gad
from hhsa.training.distillation import (
    TRAINER_STATE_FILENAME,
    compute_backbone_fingerprint,
    load_trainer_state,
)
from hhsa.training.recall_distillation import SampleRecallLabels
from hhsa.utils.device import set_seed
from hhsa.utils.run_log import hash_file_sha256

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = WORKSPACE_ROOT / "configs" / "gad_recall_distill.yaml"
_TEMP_ROOT = WORKSPACE_ROOT / ".tmp_gad_recall_tests"

SEQ_LEN = 96
HIDDEN_SIZE = 32
TINY_LAYERS = 4


# ---------------------------------------------------------------------------
# Workspace-local temporary directory (tmp_path can lose the sandbox DACL)
# ---------------------------------------------------------------------------
@pytest.fixture()
def case_dir() -> Iterator[Path]:
    _TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    case = _TEMP_ROOT / f"case_{uuid.uuid4().hex[:12]}"
    case.mkdir()
    try:
        yield case
    finally:
        shutil.rmtree(case, ignore_errors=True)
        try:
            _TEMP_ROOT.rmdir()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Tiny CPU fixtures
# ---------------------------------------------------------------------------
class _CharTokenizer:
    """Deterministic character tokenizer with exact one-char offsets.

    ``HFTokenizerAdapter`` accepts this object because it implements both ``encode``
    and a callable returning ``offset_mapping``; no hub download or global state.
    """

    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((ord(ch) * 7 + i * 13) % 250) + 1 for i, ch in enumerate(text)]

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
    ) -> dict[str, object]:
        return {
            "input_ids": self.encode(text),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def _tiny_backbone(seed: int = 1234) -> SimpleNamespace:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=64,
        num_hidden_layers=TINY_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        rope_theta=10_000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return SimpleNamespace(
        model=model,
        tokenizer=_CharTokenizer(),
        adapter=Qwen3Adapter(query_chunk_size=32),
        model_sha="tiny-gad-revision",
    )


def _indexer_config(**overrides: object) -> IndexerConfig:
    values: dict[str, object] = dict(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        block_size=4,
        teacher_pool="sum",
        partial_rotary_factor=0.5,
        pre_pool_k_norm=True,
    )
    values.update(overrides)
    return IndexerConfig(**values)  # type: ignore[arg-type]


def _tiny_bank(
    *, seed: int = 11, hidden_size: int = 64, num_layers: int = 4
) -> IndexerBank:
    set_seed(seed)
    return IndexerBank(
        hidden_size=hidden_size,
        num_layers=num_layers,
        config=_indexer_config(),
        sparse_layers=list(range(num_layers)),
    )


def _attention_inputs(
    layer_idx: int, generator: torch.Generator, *, seq_len: int = 32, hidden_size: int = 64
) -> AttentionInputs:
    q = torch.randn(1, 4, seq_len, 16, generator=generator)
    k = torch.randn(1, 2, seq_len, 16, generator=generator)
    v = torch.randn(1, 2, seq_len, 16, generator=generator)
    hidden = torch.randn(1, seq_len, hidden_size, generator=generator)
    positions = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    mask = positions[:, None, :] <= positions[:, :, None]
    return AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=positions,
        key_positions=positions,
        valid_mask=mask,
        scaling=16**-0.5,
        layer_idx=layer_idx,
        hidden_states=hidden,
    )


def _loss_config(**overrides: object) -> gad.GADRecallLossConfig:
    values: dict[str, object] = dict(
        lambda_kl=1.0,
        lambda_answer=0.3,
        mu_margin=0.1,
        margin=2.0,
        restrict_topk_blocks=8,
    )
    values.update(overrides)
    return gad.GADRecallLossConfig(**values)  # type: ignore[arg-type]


def _labels(
    *,
    answer: list[int] | None = None,
    decoy: list[int] | None = None,
    q_start: int = 24,
    q_end: int = 32,
) -> SampleRecallLabels:
    return SampleRecallLabels(
        answer_block_ids=list(answer if answer is not None else [1, 2]),
        decoy_block_ids=list(decoy if decoy is not None else [3]),
        question_start_token=q_start,
        question_end_token=q_end,
    )


# ---------------------------------------------------------------------------
# Config / CLI
# ---------------------------------------------------------------------------
def test_cli_help_lists_every_required_flag() -> None:
    venv = WORKSPACE_ROOT / ".venv"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(WORKSPACE_ROOT / "src"), str(venv / "Lib" / "site-packages")]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PATH"] = os.pathsep.join(
        [
            str(venv / "Library" / "bin"),
            str(venv / "Library" / "bin" / "pti"),
            str(venv / "Lib" / "site-packages" / "torch" / "lib"),
            env.get("PATH", ""),
        ]
    )
    result = subprocess.run(
        [sys.executable, "-m", "hhsa.training.gad_recall_distillation", "--help"],
        cwd=WORKSPACE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    for flag in (
        "--config",
        "--arm",
        "--init-checkpoint",
        "--resume",
        "--host",
        "--model-root",
        "--run-dir",
        "--max-tokens",
        "--seq-len",
        "--seed",
        "--device",
    ):
        assert flag in result.stdout, f"missing CLI flag {flag}"


def test_yaml_config_exposes_five_preregistered_arms() -> None:
    config = gad.load_gad_recall_config(CONFIG_PATH)
    assert config["phase"] == 8
    assert str(config["subsystem"]) == "8B"

    arms = config["arms"]
    assert set(arms) == {
        "gad_B_general_kl",
        "gad_C_mix_kl",
        "gad_D_mix_answer",
        "gad_E_mix_answer_margin",
        "gad_F_mix_answer_margin_rkl",
    }

    hierarchy = config["hierarchical"]
    assert int(hierarchy["group_size"]) == 4
    assert int(hierarchy["candidate_budget"]) == 2048
    assert int(hierarchy["token_budget"]) == 512
    assert int(hierarchy["mandatory_sink_blocks"]) == 1
    assert hierarchy["skip_reuse_layers"] is False

    training = config["training"]
    assert [int(stage["seq_len"]) for stage in training["stages"]] == [8192, 16384]
    assert [int(stage["tokens"]) for stage in training["stages"]] == [524288, 524288]
    assert int(training["target_tokens"]) == 1048576

    loss_by_arm: dict[str, gad.GADRecallLossConfig] = {}
    for arm_name in arms:
        arm_cfg = gad.resolve_arm(config, arm_name)
        loss = gad.build_loss_config(arm_cfg, block_size=4, token_budget=512)
        loss.validate()
        loss_by_arm[arm_name] = loss

    assert loss_by_arm["gad_B_general_kl"].lambda_answer == 0.0
    assert float(arms["gad_C_mix_kl"]["synthetic_ratio"]) == pytest.approx(0.5)
    assert loss_by_arm["gad_D_mix_answer"].lambda_answer == pytest.approx(0.3)
    assert loss_by_arm["gad_E_mix_answer_margin"].mu_margin == pytest.approx(0.1)
    assert loss_by_arm["gad_F_mix_answer_margin_rkl"].restrict_kl is True
    assert loss_by_arm["gad_F_mix_answer_margin_rkl"].restrict_topk_blocks == 128

    with pytest.raises(ValueError, match="Unknown arm"):
        gad.resolve_arm(config, "not_an_arm")


def test_config_loader_rejects_missing_or_armless_yaml(case_dir: Path) -> None:
    with pytest.raises(ValueError, match="config not found"):
        gad.load_gad_recall_config(case_dir / "missing.yaml")

    armless = case_dir / "armless.yaml"
    armless.write_text("model: {repo: tiny/fake}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least one arm"):
        gad.load_gad_recall_config(armless)


# ---------------------------------------------------------------------------
# Curriculum / schedule helpers
# ---------------------------------------------------------------------------
def test_staged_length_curriculum_resolution_and_validation() -> None:
    raw = {
        "stages": [
            {"seq_len": 8, "tokens": 16},
            {"seq_len": 16, "tokens": 16},
        ]
    }
    stages = gad.build_length_curriculum(raw)
    assert [stage.to_dict() for stage in stages] == [
        {"seq_len": 8, "tokens": 16},
        {"seq_len": 16, "tokens": 16},
    ]

    capped = gad.build_length_curriculum(raw, max_tokens=20)
    assert [stage.to_dict() for stage in capped] == [
        {"seq_len": 8, "tokens": 16},
        {"seq_len": 16, "tokens": 4},
    ]

    forced = gad.build_length_curriculum(raw, seq_len_override=4, max_tokens=8)
    assert [stage.to_dict() for stage in forced] == [{"seq_len": 4, "tokens": 8}]

    resolved = gad.resolve_length_curriculum({"training": raw})
    assert [stage.seq_len for stage in resolved] == [8, 16]

    with pytest.raises(ValueError, match="divisible by block_size"):
        gad.validate_length_curriculum([gad.CurriculumStage(10, 8)], block_size=4)
    with pytest.raises(ValueError, match="seq_len override"):
        gad.build_length_curriculum(raw, seq_len_override=0)
    with pytest.raises(ValueError, match="max_tokens must be >= 1"):
        gad.build_length_curriculum(raw, max_tokens=0)


def test_gad_schedule_is_g4_and_optional_reuse_filter_is_checked() -> None:
    schedule = gad.build_gad_recall_schedule(range(8), group_size=4)
    leaders = [layer for layer, plan in schedule.items() if plan.mode == "full"]
    followers = [layer for layer, plan in schedule.items() if plan.mode == "reindex"]
    assert leaders == [0, 4]
    assert followers == [1, 2, 3, 5, 6, 7]
    assert all(plan.leader_layer == 0 for layer in (1, 2, 3) for plan in [schedule[layer]])
    assert all(plan.leader_layer == 4 for layer in (5, 6, 7) for plan in [schedule[layer]])

    # Default: reuse followers are still trained as reindex so the checkpoint serves
    # both Phase 4 g=4 and Phase 5 selective/adaptive reuse.
    default = gad.build_gad_recall_schedule(
        range(8), group_size=4, reuse_layers=[1, 2], skip_reuse_layers=False
    )
    assert set(default) == set(range(8))

    filtered = gad.build_gad_recall_schedule(
        range(8), group_size=4, reuse_layers=[1, 2], skip_reuse_layers=True
    )
    assert set(filtered) == {0, 3, 4, 5, 6, 7}

    with pytest.raises(ValueError, match="leader"):
        gad.build_gad_recall_schedule(
            range(8), group_size=4, reuse_layers=[0], skip_reuse_layers=True
        )


# ---------------------------------------------------------------------------
# Candidate pool / recall diagnostics
# ---------------------------------------------------------------------------
def test_mandatory_sinks_and_leader_pool_preserve_causal_sinks() -> None:
    block_positions = torch.tensor([[0, 4, 8, 12]], dtype=torch.long)
    eligible = torch.tensor([[[True, True, True, False]]])
    sinks = gad.mandatory_sink_block_mask(
        eligible, block_positions, block_size=4, mandatory_sink_blocks=1
    )
    assert sinks.tolist() == [[[True, False, False, False]]]

    without_first = eligible.clone()
    without_first[..., 0] = False
    shifted = gad.mandatory_sink_block_mask(
        without_first, block_positions, block_size=4, mandatory_sink_blocks=1
    )
    assert shifted.tolist() == [[[False, True, False, False]]]

    two = gad.mandatory_sink_block_mask(
        eligible, block_positions, block_size=4, mandatory_sink_blocks=2
    )
    assert two.tolist() == [[[True, True, False, False]]]

    # A tiny candidate budget is entirely occupied by the prioritized sink, so the
    # leader pool must still contain block 0 even when block 1 has the higher raw score.
    key_positions = torch.arange(16, dtype=torch.long).unsqueeze(0)
    query_positions = torch.tensor([[8]], dtype=torch.long)
    effective = torch.ones((1, 1, 16), dtype=torch.bool)
    effective[:, :, 9:] = False
    block_eligible = torch.tensor([[[True, True, False, False]]])
    scores = torch.tensor([[[0.0, 5.0, -5.0, 9.0]]], dtype=torch.float32)

    tiny_pool = gad.select_leader_candidate_pool(
        scores,
        block_positions,
        block_eligible,
        query_positions,
        key_positions,
        effective,
        None,
        candidate_budget=4,
        block_size=4,
        mandatory_sink_blocks=1,
        is_contiguous_blocks=True,
    )
    assert tiny_pool.tolist() == [[[True, False, False, False]]]

    budgeted_pool = gad.select_leader_candidate_pool(
        scores,
        block_positions,
        block_eligible,
        query_positions,
        key_positions,
        effective,
        None,
        candidate_budget=16,
        block_size=4,
        mandatory_sink_blocks=1,
        is_contiguous_blocks=True,
    )
    assert budgeted_pool[..., 0].all()
    assert budgeted_pool[..., 1].all()


def test_leader_gold_pool_recall_matches_hand_computed_fraction() -> None:
    # Single row: gold {1, 2}, pool {0, 2} -> captured 1/2.
    pool = torch.tensor([[[True, False, True, False, False]]])
    eligible = torch.ones_like(pool)
    gold = torch.tensor([[False, True, True, False, False]])
    recall, rows = gad.compute_leader_gold_pool_recall(pool, eligible, gold)
    assert rows == 1
    assert recall == pytest.approx(0.5)
    assert gad.leader_gold_pool_recall(pool, eligible, gold) == pytest.approx(0.5)

    # Two active rows, 2 captured of 3 causal gold blocks: row 0 captures block 2,
    # row 1 captures block 2 and sees only gold block 2 (total gold = 3).
    pool2 = torch.tensor(
        [
            [
                [True, False, True, False, False],
                [False, False, True, False, False],
            ]
        ]
    )
    gold2 = torch.tensor([[False, True, True, False, False], [False, False, True, False, False]])
    eligible2 = torch.ones_like(pool2)
    recall2, rows2 = gad.compute_leader_gold_pool_recall(pool2, eligible2, gold2)
    assert rows2 == 2
    assert recall2 == pytest.approx(2.0 / 3.0)

    # Question-row filtering and the no-gold fallback must be exact and NaN-free.
    qmask = torch.tensor([[True, False]])
    recall3, rows3 = gad.compute_leader_gold_pool_recall(pool2, eligible2, gold2, qmask)
    assert rows3 == 1 and recall3 == pytest.approx(0.5)
    empty_recall, empty_rows = gad.compute_leader_gold_pool_recall(
        pool2, eligible2, torch.zeros_like(gold2)
    )
    assert empty_rows == 0 and empty_recall == 0.0
    assert math.isfinite(empty_recall)

    # A row with visible gold but an empty pool still contributes a measured zero
    # (not an unmeasured row), and 2-D masks broadcast over query rows.
    flat_pool = torch.tensor([[True, False, False, False, False]])
    flat_recall, flat_rows = gad.compute_leader_gold_pool_recall(flat_pool, eligible[0], gold)
    assert flat_rows == 1 and flat_recall == 0.0


def test_renormalize_teacher_to_candidates_empty_and_zero_mass() -> None:
    teacher = torch.tensor([[[0.1, 0.2, 0.3, 0.4]]], dtype=torch.float32)
    slots = torch.tensor([[[0, 2, -1]]], dtype=torch.long)
    candidate_mask = torch.tensor([[[True, True, False]]])

    out = gad.renormalize_teacher_to_candidates(teacher, slots, candidate_mask)
    assert torch.isfinite(out).all()
    assert out[0, 0, 0].item() == pytest.approx(0.25)
    assert out[0, 0, 1].item() == pytest.approx(0.75)
    assert out[0, 0, 2].item() == 0.0

    zero_mass = gad.renormalize_teacher_to_candidates(
        torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]), slots, candidate_mask
    )
    assert torch.isfinite(zero_mass).all()
    assert zero_mass.tolist() == [[[0.0, 0.0, 0.0]]]

    empty = gad.renormalize_teacher_to_candidates(
        teacher,
        torch.empty((1, 1, 0), dtype=torch.long),
        torch.empty((1, 1, 0), dtype=torch.bool),
    )
    assert empty.shape == (1, 1, 0) and torch.isfinite(empty).all()


# ---------------------------------------------------------------------------
# (a) leader + follower gradients reach the IndexerBank
# ---------------------------------------------------------------------------
def test_leader_and_follower_objectives_send_gradients_into_indexer_bank() -> None:
    bank = _tiny_bank(seed=11)
    backend = gad.GADRecallDistillationBackend(
        bank,
        _loss_config(),
        group_size=4,
        candidate_budget=32,
        token_budget=16,
        mandatory_sink_blocks=1,
    )
    backend.set_step_context(labels=_labels(), step=0, seed=42)

    generator = torch.Generator().manual_seed(7)
    inputs = [_attention_inputs(layer, generator) for layer in range(4)]
    for layer, tensor_input in enumerate(inputs):
        output = backend(tensor_input, query_chunk_size=8)
        assert output.output.shape == (1, 4, 32, 16)
        assert torch.isfinite(output.output).all()
        metrics = backend.last_layer_metrics[layer]
        for key in ("kl", "answer_loss", "margin_loss", "leader_gold_pool_recall"):
            assert math.isfinite(float(metrics[key])), f"{key} not finite at layer {layer}"

    assert backend.last_layer_metrics[0]["is_leader"] == 1.0
    assert backend.last_layer_metrics[1]["is_leader"] == 0.0
    assert 0.0 <= backend.last_leader_gold_pool_recall <= 1.0

    for layer in (0, 1):
        grads = [
            parameter.grad
            for name, parameter in bank.named_parameters()
            if name.startswith(f"layers.{layer}.") and parameter.grad is not None
        ]
        assert grads, f"no gradient reached Indexer layer {layer}"
        assert any(float(gradient.abs().sum()) > 0.0 for gradient in grads)
        assert all(torch.isfinite(gradient).all() for gradient in grads)

    # Only the trainable IndexerBank receives gradients: never the attention tensors.
    for tensor_input in inputs:
        assert tensor_input.query.grad is None
        assert tensor_input.key.grad is None
        assert tensor_input.value.grad is None
        assert tensor_input.hidden_states is not None
        assert tensor_input.hidden_states.grad is None


def test_model_forward_trains_both_roles_without_mutating_frozen_backbone() -> None:
    backbone = _tiny_backbone()
    before = compute_backbone_fingerprint(backbone.model)
    set_seed(11)
    spec = backbone.adapter.get_model_spec(backbone.model)
    bank = IndexerBank.from_model_spec(
        spec,
        IndexerConfig(
            num_q_heads=4,
            num_k_heads=1,
            head_dim=8,
            use_head_weights=True,
            positive_head_weights=True,
            use_qk_norm=True,
            rope_theta=10_000.0,
            block_size=4,
            teacher_pool="sum",
            partial_rotary_factor=0.5,
            pre_pool_k_norm=True,
        ),
        sparse_layers=[0, 1, 2, 3],
    )
    bank.train()
    backend = gad.GADRecallDistillationBackend(
        bank,
        _loss_config(),
        group_size=4,
        candidate_budget=32,
        token_budget=16,
        mandatory_sink_blocks=1,
    )
    backend.set_step_context(
        labels=_labels(q_start=64, q_end=SEQ_LEN),
        step=0,
        seed=42,
    )
    backbone.adapter.set_attention_backend(backend)
    backbone.adapter.install(backbone.model)
    try:
        input_ids = torch.randint(1, 250, (1, SEQ_LEN))
        with torch.no_grad():
            backbone.model(input_ids=input_ids, use_cache=False)
    finally:
        backbone.adapter.uninstall(backbone.model)

    assert compute_backbone_fingerprint(backbone.model) == before
    assert all(parameter.grad is None for parameter in backbone.model.parameters())
    assert set(backend.last_layer_metrics) == {0, 1, 2, 3}
    assert backend.last_layer_metrics[0]["is_leader"] == 1.0
    assert backend.last_layer_metrics[1]["is_leader"] == 0.0
    grads = [parameter.grad for parameter in bank.parameters() if parameter.grad is not None]
    assert grads and all(torch.isfinite(gradient).all() for gradient in grads)
    assert 0.0 <= backend.last_leader_gold_pool_recall <= 1.0


def test_frozen_backbone_fingerprint_detects_mutation() -> None:
    model = _tiny_backbone().model
    before = compute_backbone_fingerprint(model)
    assert gad.verify_frozen_backbone(model, before) == before
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    with pytest.raises(RuntimeError, match="Frozen backbone weights changed"):
        gad.verify_frozen_backbone(model, before)


# ---------------------------------------------------------------------------
# (b) follower candidate-pool restriction edge cases
# ---------------------------------------------------------------------------
def test_follower_restriction_empty_partial_and_full_gold_intersections() -> None:
    bank = _tiny_bank(seed=13)
    backend = gad.GADRecallDistillationBackend(
        bank,
        _loss_config(lambda_answer=0.3, mu_margin=0.1),
        group_size=4,
        candidate_budget=32,
        token_budget=16,
        mandatory_sink_blocks=1,
    )
    labels = SampleRecallLabels(
        answer_block_ids=[1, 2],
        decoy_block_ids=[3],
        question_start_token=8,
        question_end_token=32,
    )
    backend.set_step_context(labels=labels, step=0, seed=42)

    generator = torch.Generator().manual_seed(21)
    layer_inputs = [_attention_inputs(layer, generator) for layer in range(4)]
    backend(layer_inputs[0], query_chunk_size=8)
    state = backend._leader_states[0]
    original_pool = state.pool_blocks_mask.clone()

    empty_pool = torch.zeros_like(original_pool)
    no_gold_pool = torch.zeros_like(original_pool)
    no_gold_pool[..., 0] = True  # mandatory sink only: C_l is non-empty but gold ∩ C_l is empty

    partial_pool = torch.zeros_like(original_pool)
    partial_pool[..., 0] = True  # sink
    partial_pool[..., 1] = True  # one of two gold blocks
    partial_pool[..., 3] = True  # clean decoy

    cases = [
        ("empty_pool", empty_pool, 0, 0),
        ("no_gold_overlap", no_gold_pool, 0, 0),
        ("partial_overlap", partial_pool, 24, 16),
        ("full_overlap", original_pool, 24, 16),
    ]
    for name, pool, expected_answer_rows, expected_margin_rows in cases:
        state.pool_blocks_mask = pool
        backend._leader_states[0] = state
        backend.last_layer_metrics.clear()
        bank.zero_grad(set_to_none=True)

        output = backend(layer_inputs[1], query_chunk_size=8)
        metrics = backend.last_layer_metrics[1]
        assert torch.isfinite(output.output).all(), name
        for key in ("kl", "answer_loss", "margin_loss", "candidate_pool_tokens"):
            assert math.isfinite(float(metrics[key])), f"{name}: {key}"
        assert metrics["answer_active_rows"] == float(expected_answer_rows), name
        assert metrics["margin_active_rows"] == float(expected_margin_rows), name
        if expected_answer_rows == 0:
            assert metrics["answer_loss"] == 0.0, name
        if expected_margin_rows == 0:
            assert metrics["margin_loss"] == 0.0, name
        for parameter in bank.parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all(), name

    assert float(backend.last_layer_metrics[1]["candidate_pool_tokens"]) >= 0.0


def test_restricted_kl_path_is_finite_for_leaders_and_followers() -> None:
    bank = _tiny_bank(seed=19)
    backend = gad.GADRecallDistillationBackend(
        bank,
        _loss_config(restrict_kl=True, restrict_topk_blocks=2),
        group_size=4,
        candidate_budget=16,
        token_budget=16,
        mandatory_sink_blocks=1,
    )
    backend.set_step_context(labels=_labels(), step=0, seed=42)
    generator = torch.Generator().manual_seed(23)
    for layer in range(4):
        tensor_input = _attention_inputs(layer, generator)
        output = backend(tensor_input, query_chunk_size=8)
        metrics = backend.last_layer_metrics[layer]
        for key in ("kl", "answer_loss", "margin_loss"):
            assert math.isfinite(float(metrics[key])), f"layer {layer}: {key}"
        assert torch.isfinite(output.output).all()
    for parameter in bank.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


# ---------------------------------------------------------------------------
# (c) causal future-suffix invariance
# ---------------------------------------------------------------------------
def test_future_suffix_edit_preserves_prefix_leader_pools_and_follower_losses() -> None:
    bank = _tiny_bank(seed=17)
    backend = gad.GADRecallDistillationBackend(
        bank,
        _loss_config(lambda_kl=1.0, lambda_answer=0.3, mu_margin=0.1, kl_rows=8),
        group_size=4,
        candidate_budget=32,
        token_budget=16,
        mandatory_sink_blocks=1,
    )
    labels = SampleRecallLabels(
        answer_block_ids=[1],
        decoy_block_ids=[2],
        question_start_token=8,
        question_end_token=16,
    )

    generator = torch.Generator().manual_seed(7)
    q_full = torch.randn(1, 4, 32, 16, generator=generator)
    k_full = torch.randn(1, 2, 32, 16, generator=generator)
    v_full = torch.randn(1, 2, 32, 16, generator=generator)
    h_full = torch.randn(1, 32, 64, generator=generator)

    suffix_generator = torch.Generator().manual_seed(999)
    q_edited = q_full.clone()
    k_edited = k_full.clone()
    v_edited = v_full.clone()
    h_edited = h_full.clone()
    q_edited[:, :, 16:] = torch.randn(1, 4, 16, 16, generator=suffix_generator)
    k_edited[:, :, 16:] = torch.randn(1, 2, 16, 16, generator=suffix_generator)
    v_edited[:, :, 16:] = torch.randn(1, 2, 16, 16, generator=suffix_generator)
    h_edited[:, 16:] = torch.randn(1, 16, 64, generator=suffix_generator)

    def _run(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: torch.Tensor, length: int
    ) -> tuple[dict[int, dict[str, float]], torch.BoolTensor]:
        backend.set_step_context(labels=labels, step=0, seed=42)
        positions = torch.arange(length, dtype=torch.long).unsqueeze(0)
        mask = positions[:, None, :] <= positions[:, :, None]
        metrics: dict[int, dict[str, float]] = {}
        pool: torch.BoolTensor | None = None
        for layer in range(4):
            tensor_input = AttentionInputs(
                query=q[:, :, :length].contiguous(),
                key=k[:, :, :length].contiguous(),
                value=v[:, :, :length].contiguous(),
                query_positions=positions,
                key_positions=positions,
                valid_mask=mask,
                scaling=16**-0.5,
                layer_idx=layer,
                hidden_states=h[:, :length].contiguous(),
            )
            backend(tensor_input, query_chunk_size=8)
            metrics[layer] = dict(backend.last_layer_metrics[layer])
            if layer == 0:
                pool = backend.leader_pool_masks[0].clone()
        assert pool is not None
        return metrics, pool

    full_metrics, full_pool = _run(q_edited, k_edited, v_edited, h_edited, 32)
    truncated_metrics, truncated_pool = _run(q_full, k_full, v_full, h_full, 16)

    # Query rows 0..15 are unaffected by the suffix edit; compare their leader pools
    # exactly, after slicing away blocks that exist only in the 32-token grid.
    assert torch.equal(full_pool[:, :16, :4], truncated_pool)

    for layer in range(4):
        for key in ("kl", "answer_loss", "margin_loss", "leader_gold_pool_recall"):
            assert full_metrics[layer][key] == pytest.approx(
                truncated_metrics[layer][key], abs=1e-6
            ), f"layer {layer} {key} changed after a future-suffix edit"


# ---------------------------------------------------------------------------
# (e) integration: init warm start, D1 strict resume, backbone freeze
# ---------------------------------------------------------------------------
def _write_corpus(root: Path) -> Path:
    train_dir = root / "train_corpus"
    train_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"text": "abcdefghij" * 400, "domain": "en", "token_count": 4000},
        {"text": "あいうえおかきくけこ" * 400, "domain": "ja", "token_count": 4000},
    ]
    with (train_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return train_dir


def _write_synthetic(root: Path) -> Path:
    path = root / "synthetic_recall.jsonl"
    document = "AAAABBBBCCCCDDDDEEEEFFFFGGGGHHHHIIIIJJJJKKKKLLLL"
    item = {
        "id": "synthetic-0",
        "split": "train",
        "document": document,
        "question": "Where is the key?",
        "evidence_spans": [[0, 4], [20, 24]],
        "decoy_spans": [[40, 44]],
    }
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    return path


def _tiny_config(
    root: Path, train_dir: Path, synthetic: Path, *, lr: float, target_tokens: int
) -> tuple[Path, dict[str, object]]:
    config: dict[str, object] = {
        "model": {"repo": "tiny/fake", "revision": "tiny-gad-revision"},
        "corpus": {
            "train_dir": train_dir.as_posix(),
            "recall_train_files": [synthetic.as_posix()],
        },
        "indexer": {
            "block_size": 4,
            "token_budget": 32,
            "teacher_pool": "sum",
            "sparse_layers": [0, 1, 2, 3],
            "num_q_heads": 4,
            "num_k_heads": 1,
            "head_dim": 8,
            "use_head_weights": True,
            "positive_head_weights": True,
            "use_qk_norm": True,
            "partial_rotary_factor": 0.5,
            "pre_pool_k_norm": True,
        },
        "hierarchical": {
            "group_size": 4,
            "candidate_budget": 64,
            "token_budget": 32,
            "mandatory_sink_blocks": 1,
            "warmup_full_layers": 0,
            "reuse_layers": [],
            "skip_reuse_layers": False,
        },
        "training": {
            "stages": [{"seq_len": SEQ_LEN, "tokens": target_tokens}],
            "seq_len": SEQ_LEN,
            "target_tokens": target_tokens,
            "lr": lr,
            "min_lr_ratio": 0.5,
            "warmup_ratio": 0.0,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "query_chunk_size": 32,
            "save_every_steps": 1,
        },
        "arms": {
            "arm_test_full": {
                "synthetic_ratio": 1.0,
                "lambda_kl": 1.0,
                "lambda_answer": 0.3,
                "mu_margin": 0.1,
                "margin": 2.0,
                "restrict_kl": False,
                "teacher_pool": "sum",
            },
            "arm_test_mix": {
                "synthetic_ratio": 0.5,
                "lambda_kl": 1.0,
                "lambda_answer": 0.3,
                "mu_margin": 0.1,
                "margin": 2.0,
                "restrict_kl": False,
                "teacher_pool": "sum",
            },
        },
    }
    path = root / "gad_recall_tiny.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path, config


def _parent_checkpoint(
    backbone: SimpleNamespace, path: Path, config: dict[str, object]
) -> Path:
    set_seed(9)
    spec = backbone.adapter.get_model_spec(backbone.model)
    indexer_cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=8,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        block_size=4,
        teacher_pool="sum",
        block_rope_position="start",
        partial_rotary_factor=0.5,
        pre_pool_k_norm=True,
    )
    bank = IndexerBank.from_model_spec(
        spec,
        indexer_cfg,
        sparse_layers=[int(i) for i in config["indexer"]["sparse_layers"]],  # type: ignore[index]
    )
    bank.save_checkpoint(path, metadata={"tokens_seen": 77})
    return path


def _patch_host(monkeypatch: pytest.MonkeyPatch, backbone: SimpleNamespace) -> None:
    monkeypatch.setattr(gad, "load_host_backbone", lambda **_: backbone)


def _run_tiny(
    config_path: Path,
    run_dir: Path,
    *,
    arm: str,
    max_steps: int,
    max_tokens: int,
    seed: int = 42,
    **kwargs: object,
) -> dict[str, object]:
    return gad.run_gad_recall_distillation(
        config_path=config_path,
        arm=arm,
        run_dir=run_dir,
        max_steps=max_steps,
        seq_len=SEQ_LEN,
        max_tokens=max_tokens,
        seed=seed,
        device="cpu",
        save_every_steps=1,
        **kwargs,
    )


def _log_steps(path: Path) -> list[int]:
    return [
        int(json.loads(line)["step"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _state_dict(path: Path) -> dict[str, torch.Tensor]:
    bank, _meta = IndexerBank.load_checkpoint(path, map_location="cpu")
    return {name: tensor.detach().cpu() for name, tensor in bank.state_dict().items()}


def _assert_same_weights(left: Path, right: Path, *, atol: float = 1e-7) -> None:
    lhs = _state_dict(left)
    rhs = _state_dict(right)
    assert set(lhs) == set(rhs)
    for name in lhs:
        max_diff = float((lhs[name] - rhs[name]).abs().max().item())
        assert max_diff <= atol, f"weight mismatch on {name}: max|diff|={max_diff:.3e}"


def test_init_checkpoint_is_weights_only_warm_start_and_backbone_stays_frozen(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backbone = _tiny_backbone()
    before_sha = compute_backbone_fingerprint(backbone.model)
    train_dir = _write_corpus(case_dir)
    synthetic = _write_synthetic(case_dir)
    config_path, config = _tiny_config(
        case_dir, train_dir, synthetic, lr=0.0, target_tokens=SEQ_LEN * 2
    )
    parent = _parent_checkpoint(backbone, case_dir / "parent.pt", config)
    _patch_host(monkeypatch, backbone)

    run_dir = case_dir / "init_run"
    summary = _run_tiny(
        config_path,
        run_dir,
        arm="arm_test_full",
        max_steps=2,
        max_tokens=SEQ_LEN * 2,
        init_checkpoint=parent,
        lr=0.0,
    )

    assert summary["opt_steps"] == 2
    assert summary["strict_resume"] is False
    assert summary["init_checkpoint"] == parent.as_posix()
    assert summary["parent_tokens_seen"] == 77
    assert int(summary["synthetic_steps"]) == 2
    # The synthetic recall-grid spans must produce observable causal gold blocks.
    assert int(summary["leader_gold_pool_total"]) > 0
    assert int(summary["leader_gold_pool_rows"]) > 0
    assert float(summary["leader_gold_pool_recall"]) > 0.0
    assert summary["backbone_preserved"] is True
    assert summary["backbone_sha_before"] == summary["backbone_sha_after"] == before_sha
    assert compute_backbone_fingerprint(backbone.model) == before_sha
    assert all(parameter.grad is None for parameter in backbone.model.parameters())
    assert all(not parameter.requires_grad for parameter in backbone.model.parameters())

    # lr=0 makes the optimizer a no-op: a warm start must preserve the parent exactly.
    _assert_same_weights(parent, run_dir / "indexer.pt", atol=0.0)

    checkpoint_bank, metadata = IndexerBank.load_checkpoint(run_dir / "indexer.pt")
    assert metadata["phase"] == 8
    assert metadata["subsystem"] == "8B"
    assert metadata["model_sha"] == "tiny-gad-revision"
    assert metadata["backbone_sha"] == before_sha
    assert metadata["leader_gold_pool_recall"] == pytest.approx(
        float(summary["leader_gold_pool_recall"])
    )
    assert checkpoint_bank.layer_indices == [0, 1, 2, 3]

    summary_json = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
    for record in (summary, summary_json):
        assert "leader_gold_pool_recall" in record
        assert float(record["leader_gold_pool_recall"]) == pytest.approx(
            float(summary["leader_gold_pool_recall"])
        )
        captured = int(record["leader_gold_pool_captured"])
        total = int(record["leader_gold_pool_total"])
        assert captured >= 0 and total >= captured
        expected = float(captured) / float(total) if total > 0 else 0.0
        assert float(record["leader_gold_pool_recall"]) == pytest.approx(expected)
        assert 0.0 <= float(record["leader_gold_pool_recall"]) <= 1.0
        assert "leader_gold_pool_recall_by_layer" in record

    rows = [
        json.loads(line)
        for line in (run_dir / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    for row in rows:
        captured = float(row["leader_gold_pool_captured"])
        total = float(row["leader_gold_pool_total"])
        expected = captured / total if total > 0 else 0.0
        assert float(row["leader_gold_pool_recall"]) == pytest.approx(expected)
        assert total >= captured >= 0.0
        assert "0" in row["layers"] and "1" in row["layers"]
        assert row["layers"]["0"]["is_leader"] == 1.0
        assert row["layers"]["1"]["is_leader"] == 0.0
        leader = row["layers"]["0"]
        layer_total = float(leader["leader_gold_pool_total"])
        layer_expected = (
            float(leader["leader_gold_pool_captured"]) / layer_total
            if layer_total > 0
            else 0.0
        )
        assert float(leader["leader_gold_pool_recall"]) == pytest.approx(layer_expected)

    state = load_trainer_state(run_dir / TRAINER_STATE_FILENAME)
    assert state["trainer"] == "gad_recall_distillation"
    assert state["opt_step"] == 2
    assert state["data_cursor"]["kind"] == "stage_step"
    assert (run_dir / "manifest.yaml").is_file()
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["strict_resume"] is False
    assert manifest["init_checkpoint"] == parent.as_posix()
    assert manifest["model_sha"] == "tiny-gad-revision"


def test_strict_resume_matches_uninterrupted_run_exactly(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backbone = _tiny_backbone()
    train_dir = _write_corpus(case_dir)
    synthetic = _write_synthetic(case_dir)
    config_path, config = _tiny_config(
        case_dir, train_dir, synthetic, lr=0.01, target_tokens=SEQ_LEN * 4
    )
    parent = _parent_checkpoint(backbone, case_dir / "parent.pt", config)
    _patch_host(monkeypatch, backbone)

    baseline = _run_tiny(
        config_path,
        case_dir / "baseline",
        arm="arm_test_mix",
        max_steps=4,
        max_tokens=SEQ_LEN * 4,
        init_checkpoint=parent,
        lr=0.01,
    )
    interrupted = _run_tiny(
        config_path,
        case_dir / "interrupted",
        arm="arm_test_mix",
        max_steps=4,
        max_tokens=SEQ_LEN * 4,
        init_checkpoint=parent,
        lr=0.01,
        max_opt_steps=2,
    )

    interrupted_state = load_trainer_state(case_dir / "interrupted" / TRAINER_STATE_FILENAME)
    assert interrupted_state["opt_step"] == 2
    assert interrupted_state["data_cursor"]["next_global_step"] == 2
    assert interrupted_state["tokens_seen"] == int(interrupted["tokens_seen"])
    interrupted_sha = hash_file_sha256(case_dir / "interrupted" / "indexer.pt")
    assert interrupted_state["indexer_sha256"] == interrupted_sha

    with pytest.raises(ValueError, match="expect-checkpoint-sha256 mismatch"):
        _run_tiny(
            config_path,
            case_dir / "bad_sha",
            arm="arm_test_mix",
            max_steps=4,
            max_tokens=SEQ_LEN * 4,
            resume=case_dir / "interrupted",
            expect_checkpoint_sha256="0" * 64,
        )

    resumed = _run_tiny(
        config_path,
        case_dir / "resumed",
        arm="arm_test_mix",
        max_steps=4,
        max_tokens=SEQ_LEN * 4,
        resume=case_dir / "interrupted",
    )

    assert resumed["strict_resume"] is True
    assert resumed["resumed_from_sha256"] == interrupted_sha
    assert resumed["opt_steps"] == baseline["opt_steps"] == 4
    assert resumed["tokens_seen"] == baseline["tokens_seen"] > 0
    assert int(resumed["general_steps"]) + int(resumed["synthetic_steps"]) == 4

    _assert_same_weights(
        case_dir / "baseline" / "indexer.pt", case_dir / "resumed" / "indexer.pt"
    )
    resumed_state = load_trainer_state(case_dir / "resumed" / TRAINER_STATE_FILENAME)
    assert resumed_state["opt_step"] == 4
    assert resumed_state["tokens_seen"] == resumed["tokens_seen"]
    assert resumed_state["data_cursor"]["next_global_step"] == 4
    assert _log_steps(case_dir / "resumed" / "train_steps.jsonl") == [3, 4]

    manifest = yaml.safe_load(
        (case_dir / "resumed" / "manifest.yaml").read_text(encoding="utf-8")
    )
    assert manifest["strict_resume"] is True
    assert manifest["resumed_from_sha256"] == interrupted_sha
    assert resumed["leader_gold_pool_recall"] == pytest.approx(
        baseline["leader_gold_pool_recall"]
    )
    assert resumed["leader_gold_pool_captured"] == baseline["leader_gold_pool_captured"]
    assert resumed["leader_gold_pool_total"] == baseline["leader_gold_pool_total"]


# ---------------------------------------------------------------------------
# Optimization & edge-case regression tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("restrict_kl", [False, True])
def test_chunked_vs_unchunked_gradient_and_metric_parity(restrict_kl: bool) -> None:
    def _run_with_chunk(chunk_size: int | None) -> tuple[dict[str, torch.Tensor], dict[int, dict[str, float]]]:
        bank = _tiny_bank(seed=31)
        backend = gad.GADRecallDistillationBackend(
            bank,
            _loss_config(
                lambda_kl=1.0,
                lambda_answer=0.3,
                mu_margin=0.1,
                restrict_kl=restrict_kl,
                restrict_topk_blocks=4,
            ),
            group_size=4,
            candidate_budget=24,
            token_budget=16,
            mandatory_sink_blocks=1,
            release_after_group=True,
        )
        backend.set_step_context(labels=_labels(answer=[1, 2], decoy=[2, 3]), step=0, seed=42)
        gen = torch.Generator().manual_seed(101)
        for layer in range(4):
            inp = _attention_inputs(layer, gen, seq_len=32, hidden_size=64)
            # Deliberately enable requires_grad on hidden_states to verify zero gradient leak.
            assert inp.hidden_states is not None
            inp.hidden_states.requires_grad_(True)
            out = backend(inp, query_chunk_size=chunk_size)
            assert torch.isfinite(out.output).all()
            assert inp.hidden_states.grad is None, f"gradient leaked into hidden_states at layer {layer}"
        # Group 0 ended at layer 3 -> candidate pool must have been released cleanly.
        assert len(backend.leader_pool_masks) == 0
        grads = {
            name: p.grad.detach().clone()
            for name, p in bank.named_parameters()
            if p.grad is not None
        }
        return grads, dict(backend.last_layer_metrics)

    full_grads, full_metrics = _run_with_chunk(None)
    chunk_grads, chunk_metrics = _run_with_chunk(8)
    assert set(full_grads) == set(chunk_grads) and len(full_grads) > 0
    for name in full_grads:
        assert torch.allclose(full_grads[name], chunk_grads[name], atol=1e-5, rtol=1e-4), (
            f"chunked vs unchunked grad mismatch on {name} (restrict_kl={restrict_kl})"
        )
    for layer in range(4):
        for key in (
            "kl",
            "answer_loss",
            "margin_loss",
            "overlap_blocks",
            "total_decoy_blocks",
            "leader_gold_pool_recall",
        ):
            assert full_metrics[layer][key] == pytest.approx(
                chunk_metrics[layer][key], abs=1e-5
            ), f"layer {layer} {key} mismatch across chunk sizes"


def test_skip_reuse_last_follower_recomputes_group_release_and_leader_recall() -> None:
    schedule = gad.build_gad_recall_schedule(
        range(8), group_size=4, reuse_layers=[3, 5, 6, 7], skip_reuse_layers=True
    )
    assert set(schedule) == {0, 1, 2, 4}
    assert schedule[2].is_last_in_group is True
    assert schedule[4].is_last_in_group is True

    bank = _tiny_bank(seed=41)
    backend = gad.GADRecallDistillationBackend(
        bank,
        _loss_config(),
        group_size=4,
        candidate_budget=24,
        token_budget=16,
        mandatory_sink_blocks=1,
        reuse_layers=[3],
        skip_reuse_layers=True,
        release_after_group=True,
    )
    backend.set_step_context(labels=_labels(), step=0, seed=42)
    gen = torch.Generator().manual_seed(55)
    for layer in range(4):
        backend(_attention_inputs(layer, gen), query_chunk_size=8)
    # Layer 2 became last in group 0 after layer 3 was skipped -> pool released.
    assert len(backend.leader_pool_masks) == 0
    assert 3 not in backend.last_layer_metrics


def test_select_leader_candidate_pool_defaults_and_follower_zero_teacher_mass() -> None:
    # Regression: calling select_leader_candidate_pool without token_to_block or
    # is_contiguous_blocks must infer contiguous blocks safely without OOB indexing.
    block_positions = torch.tensor([[0, 4, 8, 12]], dtype=torch.long)
    key_positions = torch.arange(16, dtype=torch.long).unsqueeze(0)
    query_positions = torch.tensor([[12]], dtype=torch.long)
    effective = torch.ones((1, 1, 16), dtype=torch.bool)
    effective[:, :, 13:] = False
    block_eligible = torch.tensor([[[True, True, True, False]]])
    scores = torch.tensor([[[0.1, 2.0, 1.0, 9.0]]], dtype=torch.float32)

    pool = gad.select_leader_candidate_pool(
        scores,
        block_positions,
        block_eligible,
        query_positions,
        key_positions,
        effective,
        None,
        candidate_budget=8,
        block_size=4,
        mandatory_sink_blocks=1,
    )
    assert pool.shape == (1, 1, 4)
    assert pool[0, 0, 0].item() is True
    assert pool[0, 0, 3].item() is False

    # Follower row with >= 2 valid candidates but zero teacher mass inside C_l must
    # exclude that row cleanly from KL (zero NaN, kl_active_rows == 0).
    bank = _tiny_bank(seed=43)
    backend = gad.GADRecallDistillationBackend(
        bank,
        _loss_config(lambda_kl=1.0, lambda_answer=0.0, mu_margin=0.0),
        group_size=4,
        candidate_budget=32,
        token_budget=16,
        mandatory_sink_blocks=1,
    )
    backend.set_step_context(labels=None, step=0, seed=42)
    gen = torch.Generator().manual_seed(71)
    inp0 = _attention_inputs(0, gen, seq_len=16, hidden_size=64)
    backend(inp0, query_chunk_size=16)

    # Craft layer 1 Q/K so dense softmax puts ~100% weight on key 15 (tail), 0.0 in
    # FP32 on completed blocks 0..2, while C_l contains blocks {0, 1}.
    inp1 = _attention_inputs(1, gen, seq_len=16, hidden_size=64)
    q_zero = torch.zeros_like(inp1.query)
    k_zero = torch.zeros_like(inp1.key)
    q_zero[:, :, :, 0] = 1.0
    k_zero[:, :, -4:, 0] = 500.0  # exp(-500 / 4) underflows to 0.0 in fp32 on earlier blocks
    inp1 = AttentionInputs(
        query=q_zero,
        key=k_zero,
        value=inp1.value,
        query_positions=inp1.query_positions,
        key_positions=inp1.key_positions,
        valid_mask=inp1.valid_mask,
        scaling=inp1.scaling,
        layer_idx=1,
        hidden_states=inp1.hidden_states,
    )
    state = backend._leader_states[0]
    pool_two = torch.zeros_like(state.pool_blocks_mask)
    pool_two[:, 12:, 0] = True
    pool_two[:, 12:, 1] = True
    state.pool_blocks_mask = pool_two
    backend._leader_states[0] = state

    out1 = backend(inp1, query_chunk_size=16)
    m1 = backend.last_layer_metrics[1]
    assert torch.isfinite(out1.output).all()
    assert m1["kl_active_rows"] == 0.0
    assert m1["kl"] == 0.0
    for p in bank.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_multifile_synthetic_interleaving_and_split_guard(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backbone = _tiny_backbone()
    train_dir = _write_corpus(case_dir)
    en_path = case_dir / "train_en.jsonl"
    ja_path = case_dir / "train_ja.jsonl"
    doc_en = "AAAABBBBCCCCDDDDEEEEFFFFGGGGHHHHIIIIJJJJKKKKLLLL"
    doc_ja = "ああああいいいいううううええええおおおおかかかかききききくくくくけけけけここここささささしししし"
    en_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"en-{i}",
                    "split": "train",
                    "document": doc_en,
                    "question": f"EN key {i}?",
                    "evidence_spans": [[0, 4]],
                    "decoy_spans": [[20, 24]],
                }
            )
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    ja_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"ja-{i}",
                    "split": "train",
                    "document": doc_ja,
                    "question": f"JA key {i}?",
                    "evidence_spans": [[0, 4]],
                    "decoy_spans": [[20, 24]],
                },
                ensure_ascii=False,
            )
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    config_path, _cfg = _tiny_config(
        case_dir, train_dir, en_path, lr=0.01, target_tokens=SEQ_LEN * 4
    )
    _patch_host(monkeypatch, backbone)

    run_dir = case_dir / "interleave_run"
    summary = gad.run_gad_recall_distillation(
        config_path=config_path,
        arm="arm_test_full",
        run_dir=run_dir,
        recall_train_files=[en_path, ja_path],
        max_steps=4,
        seq_len=SEQ_LEN,
        max_tokens=SEQ_LEN * 4,
        seed=42,
        device="cpu",
    )
    assert summary["synthetic_steps"] == 4
    rows = [
        json.loads(line)
        for line in (run_dir / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    source_files = [row["source_file"] for row in rows]
    assert source_files.count("train_en.jsonl") == 2
    assert source_files.count("train_ja.jsonl") == 2

    bad_dev = case_dir / "bad_dev.jsonl"
    bad_dev.write_text(
        json.dumps(
            {
                "id": "leak-0",
                "split": "dev",
                "document": doc_en,
                "question": "Leak?",
                "evidence_spans": [[0, 4]],
                "decoy_spans": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-train split"):
        gad.run_gad_recall_distillation(
            config_path=config_path,
            arm="arm_test_full",
            run_dir=case_dir / "bad_split_run",
            recall_train_files=[bad_dev],
            max_steps=1,
            seq_len=SEQ_LEN,
            max_tokens=SEQ_LEN,
            seed=42,
            device="cpu",
        )


def test_two_stage_curriculum_midstage_resume_and_flag_conflicts(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backbone = _tiny_backbone()
    train_dir = _write_corpus(case_dir)
    synthetic = _write_synthetic(case_dir)
    config_path, config = _tiny_config(
        case_dir, train_dir, synthetic, lr=0.01, target_tokens=SEQ_LEN * 4
    )
    # Two-stage curriculum: 2 steps at seq_len=96 + 2 steps at seq_len=128.
    config["training"]["stages"] = [  # type: ignore[index]
        {"seq_len": 96, "tokens": 192},
        {"seq_len": 128, "tokens": 256},
    ]
    config["gpu_safety"] = {"chunk_sizes": {96: 16, 128: 32}}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    parent = _parent_checkpoint(backbone, case_dir / "parent_2stage.pt", config)
    _patch_host(monkeypatch, backbone)

    baseline = gad.run_gad_recall_distillation(
        config_path=config_path,
        arm="arm_test_mix",
        run_dir=case_dir / "two_stage_base",
        init_checkpoint=parent,
        seed=42,
        device="cpu",
        save_every_steps=1,
    )
    interrupted = gad.run_gad_recall_distillation(
        config_path=config_path,
        arm="arm_test_mix",
        run_dir=case_dir / "two_stage_part",
        init_checkpoint=parent,
        max_opt_steps=3,  # mid-stage 1!
        seed=42,
        device="cpu",
        save_every_steps=1,
    )
    assert interrupted["opt_steps"] == 3
    resumed = gad.run_gad_recall_distillation(
        config_path=config_path,
        arm="arm_test_mix",
        run_dir=case_dir / "two_stage_resumed",
        resume=case_dir / "two_stage_part",
        seed=42,
        device="cpu",
        save_every_steps=1,
    )
    assert resumed["opt_steps"] == baseline["opt_steps"] == 4
    assert resumed["tokens_seen"] == baseline["tokens_seen"]
    assert resumed["leader_gold_pool_recall"] == pytest.approx(
        baseline["leader_gold_pool_recall"]
    )
    assert resumed["leader_gold_pool_recall_by_layer"] == baseline[
        "leader_gold_pool_recall_by_layer"
    ]
    _assert_same_weights(
        case_dir / "two_stage_base" / "indexer.pt",
        case_dir / "two_stage_resumed" / "indexer.pt",
    )
    assert _log_steps(case_dir / "two_stage_resumed" / "train_steps.jsonl") == [4]

    # Conflicting --lr on strict resume must fail loudly instead of silently overriding.
    with pytest.raises(ValueError, match="Strict resume lr mismatch"):
        gad.run_gad_recall_distillation(
            config_path=config_path,
            arm="arm_test_mix",
            run_dir=case_dir / "bad_lr_resume",
            resume=case_dir / "two_stage_part",
            lr=0.05,
            seed=42,
            device="cpu",
        )

    # Mutual exclusion: --init-checkpoint + --resume must raise ValueError.
    with pytest.raises(ValueError, match="cannot be combined"):
        gad.run_gad_recall_distillation(
            config_path=config_path,
            arm="arm_test_mix",
            run_dir=case_dir / "conflict",
            init_checkpoint=parent,
            resume=case_dir / "two_stage_part",
            seed=42,
            device="cpu",
        )

    # Weights-only directory (no trainer_state.pt) must be rejected by --resume.
    weights_only_dir = case_dir / "weights_only_dir"
    weights_only_dir.mkdir()
    shutil.copy2(parent, weights_only_dir / "indexer.pt")
    with pytest.raises(ValueError, match="--init-checkpoint"):
        gad.run_gad_recall_distillation(
            config_path=config_path,
            arm="arm_test_mix",
            run_dir=case_dir / "reject_weights_only",
            resume=weights_only_dir,
            seed=42,
            device="cpu",
        )



# ---------------------------------------------------------------------------
# Streaming LSE Teacher & O(1)-Attention-Matrix Long-Context Fast Path Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["sum", "max"])
@pytest.mark.parametrize("k_chunk_blocks", [2, 5, 16])
def test_streaming_block_teacher_probs_exact_parity(mode: str, k_chunk_blocks: int) -> None:
    torch.manual_seed(2026)
    b, hq, hkv, tq, d = 1, 8, 2, 37, 16  # non-multiple of r=4 to test trailing tail in LSE
    r = 4
    n_blk = tq // r
    scaling = 1.0 / math.sqrt(d)
    q = torch.randn(b, hq, tq, d, dtype=torch.float32)
    k = torch.randn(b, hkv, tq, d, dtype=torch.float32)
    q_pos = torch.arange(tq, dtype=torch.long).unsqueeze(0)
    k_pos = torch.arange(tq, dtype=torch.long).unsqueeze(0)

    # Dense reference
    from hhsa.core.compressor import aggregate_teacher_to_blocks
    from hhsa.kernels.torch_reference import repeat_kv
    k_rep = repeat_kv(k, hq // hkv)
    causal = k_pos[:, None, :] <= q_pos[:, :, None]
    scores = (torch.matmul(q, k_rep.transpose(2, 3)) * scaling).masked_fill(~causal[:, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1).mean(dim=1)  # [B, Tq, Tk]
    q_blk = q_pos // r
    k_blk = k_pos // r
    comp_valid = causal & (k_blk[:, None, :] < q_blk[:, :, None])
    blk_elig = torch.arange(n_blk, dtype=torch.long)[None, None, :] < q_blk[:, :, None]
    tok2blk = torch.where(k_pos < n_blk * r, k_blk, torch.full_like(k_blk, -1))
    ref = aggregate_teacher_to_blocks(
        probs, comp_valid, tok2blk, n_blk, blk_elig, block_size=r, is_contiguous=True, mode=mode
    )

    got = gad.compute_streaming_block_teacher_probs(
        q, k, q_pos, scaling=scaling, block_size=r, num_blocks=n_blk, mode=mode, k_chunk_blocks=k_chunk_blocks
    )
    assert got.shape == ref.shape
    assert torch.isfinite(got).all()
    assert float((got - ref).abs().max().item()) < 1e-5


@pytest.mark.parametrize("kl_rows", [None, 12])
@pytest.mark.parametrize("restrict_kl", [False, True])
def test_streaming_gad_backend_matches_legacy_dense_loss_and_grads(
    kl_rows: int | None, restrict_kl: bool
) -> None:
    torch.manual_seed(99)
    b, hq, hkv, tq, d = 1, 4, 2, 36, 16
    hidden_size = 32
    r = 4
    scaling = 1.0 / math.sqrt(d)

    cfg = IndexerConfig(
        block_size=r,
        num_q_heads=2,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        partial_rotary_factor=0.5,
        pre_pool_k_norm=True,
    )
    bank_ref = IndexerBank(hidden_size=hidden_size, num_layers=8, sparse_layers=[3, 7], config=cfg)
    bank_str = IndexerBank(hidden_size=hidden_size, num_layers=8, sparse_layers=[3, 7], config=cfg)
    bank_str.load_state_dict(bank_ref.state_dict())

    loss_cfg = gad.GADRecallLossConfig(
        lambda_kl=1.0,
        lambda_answer=0.3,
        mu_margin=0.1,
        margin=2.0,
        restrict_kl=restrict_kl,
        restrict_topk_blocks=4,
        kl_rows=kl_rows,
        teacher_pool="sum",
    )
    from hhsa.core.hierarchical_indexer import HierarchicalConfig
    hcfg = HierarchicalConfig(
        group_size=4,
        candidate_budget=24,
        token_budget=16,
        mandatory_sink_blocks=1,
        follower_to_leader={7: 3},
    )
    be_ref = gad.GADRecallDistillationBackend(
        bank_ref, loss_cfg, hierarchical_config=hcfg, backward_enabled=True, use_streaming_teacher=False
    )
    be_str = gad.GADRecallDistillationBackend(
        bank_str, loss_cfg, hierarchical_config=hcfg, backward_enabled=True, use_streaming_teacher=True, k_chunk_blocks=3
    )

    labels = SampleRecallLabels(
        question_start_token=28,
        question_end_token=36,
        answer_block_ids=(1, 2),
        decoy_block_ids=(3, 4),
    )
    be_ref.set_step_context(labels=labels, step=7, seed=42)
    be_str.set_step_context(labels=labels, step=7, seed=42)

    q_pos = torch.arange(tq, dtype=torch.long).unsqueeze(0)
    k_pos = torch.arange(tq, dtype=torch.long).unsqueeze(0)
    valid = torch.ones((b, tq, tq), dtype=torch.bool)

    for layer_idx in (3, 7):
        q = torch.randn(b, hq, tq, d)
        k = torch.randn(b, hkv, tq, d)
        v = torch.randn(b, hkv, tq, d)
        h = torch.randn(b, tq, hidden_size)
        inp = AttentionInputs(
            layer_idx=layer_idx,
            query=q,
            key=k,
            value=v,
            query_positions=q_pos,
            key_positions=k_pos,
            valid_mask=valid,
            scaling=scaling,
            hidden_states=h,
            all_valid_mask=True,
        )
        out_ref = be_ref(inp, query_chunk_size=10).output
        out_str = be_str(inp, query_chunk_size=10).output
        assert float((out_ref - out_str).abs().max().item()) < 1e-5

        for key in ("kl", "answer_loss", "margin_loss", "leader_gold_pool_recall"):
            assert abs(be_ref.last_layer_metrics[layer_idx][key] - be_str.last_layer_metrics[layer_idx][key]) < 1e-5

    for (n1, p1), (n2, p2) in zip(bank_ref.named_parameters(), bank_str.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert float((p1.grad - p2.grad).abs().max().item()) < 1e-5


def test_qwen35_9b_long_curriculum_config_validates_cleanly() -> None:
    cfg_path = Path("configs/gad_recall_distill_qwen35_9b.yaml")
    cfg = gad.load_gad_recall_config(cfg_path)
    stages = gad.resolve_length_curriculum(cfg)
    assert [s.seq_len for s in stages] == [8192, 16384, 32768, 65536]
    gad.validate_length_curriculum(stages, block_size=4)
    for arm_name in (
        "arm0_len_only_indep8l_kl",
        "arm1_len_gad_g4_kl",
        "arm2_mix_gad_g4_kl",
        "arm3_mix_gad_g4_recall",
        "arm4_mix_gad_g4_recall_restricted_kl",
    ):
        arm_cfg = gad.resolve_arm(cfg, arm_name)
        lc = gad.build_loss_config(arm_cfg, block_size=4, token_budget=512)
        lc.validate()
        if arm_name == "arm4_mix_gad_g4_recall_restricted_kl":
            assert lc.restrict_kl is True


def test_prep_cache_key_invalidation_and_bit_exact_roundtrip(tmp_path: Path) -> None:
    import json

    class _SimpleTok:
        vocab_size = 100
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(ord(c) % 97) + 1 for c in text]

    tok = _SimpleTok()
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({"domain": "en", "text": "hello world " * 4}) + "\n"
        + json.dumps({"domain": "ja", "text": "abcdef " * 4}) + "\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "prep_cache"

    k1, _ = gad.build_general_prep_cache_key(
        train_jsonl, tok, model_repo="repo/a", model_revision="rev1", train_dataset_sha="sha1"
    )
    k_rev, _ = gad.build_general_prep_cache_key(
        train_jsonl, tok, model_repo="repo/a", model_revision="rev2", train_dataset_sha="sha1"
    )
    assert k1 != k_rev

    docs1, info1 = gad.load_or_build_general_tokenized_docs(
        train_jsonl, tok, prep_cache_dir=cache_dir, model_repo="repo/a", model_revision="rev1"
    )
    docs2, info2 = gad.load_or_build_general_tokenized_docs(
        train_jsonl, tok, prep_cache_dir=cache_dir, model_repo="repo/a", model_revision="rev1"
    )
    assert info1["hit"] is False
    assert info2["hit"] is True
    assert info1["cache_key"] == info2["cache_key"]
    assert docs1 == docs2

    # Mutating corpus file invalidates cache key
    train_jsonl.write_text(
        json.dumps({"domain": "en", "text": "changed text " * 4}) + "\n",
        encoding="utf-8",
    )
    k_mut, _ = gad.build_general_prep_cache_key(
        train_jsonl, tok, model_repo="repo/a", model_revision="rev1", train_dataset_sha="sha1"
    )
    assert k_mut != k1

    # Recall cache key invalidates on block_size / max_seq_len / revision
    rec_file = tmp_path / "rec.jsonl"
    rec_file.write_text(
        json.dumps(
            {
                "id": "x1",
                "split": "train",
                "document": "alpha beta gamma delta " * 2,
                "question": "what?",
                "evidence_spans": [[0, 5]],
                "decoy_spans": [[6, 10]],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rk1, _ = gad.build_recall_prep_cache_key(
        [rec_file], tok, block_size=4, max_seq_len=1024, model_repo="repo/a", model_revision="rev1"
    )
    rk_blk, _ = gad.build_recall_prep_cache_key(
        [rec_file], tok, block_size=8, max_seq_len=1024, model_repo="repo/a", model_revision="rev1"
    )
    rk_len, _ = gad.build_recall_prep_cache_key(
        [rec_file], tok, block_size=4, max_seq_len=2048, model_repo="repo/a", model_revision="rev1"
    )
    rk_rev, _ = gad.build_recall_prep_cache_key(
        [rec_file], tok, block_size=4, max_seq_len=1024, model_repo="repo/a", model_revision="rev2"
    )
    assert len({rk1, rk_blk, rk_len, rk_rev}) == 4

    class _SimpleAdapter:
        def offsets(self, text: str) -> list[tuple[int, int]]:
            return [(i, i + 1) for i in range(len(text))]

    b1, binfo1 = gad.load_or_build_synthetic_buckets(
        [rec_file],
        tok,
        _SimpleAdapter(),  # type: ignore[arg-type]
        block_size=4,
        max_seq_len=1024,
        prep_cache_dir=cache_dir,
        model_repo="repo/a",
        model_revision="rev1",
    )
    b2, binfo2 = gad.load_or_build_synthetic_buckets(
        [rec_file],
        tok,
        _SimpleAdapter(),  # type: ignore[arg-type]
        block_size=4,
        max_seq_len=1024,
        prep_cache_dir=cache_dir,
        model_repo="repo/a",
        model_revision="rev1",
    )
    assert binfo1["hit"] is False
    assert binfo2["hit"] is True
    assert b1 == b2


def test_union_restricted_kl_preserves_gradient_for_missed_teacher_topk_blocks() -> None:
    """Union Restricted Forward KL (Student Top-K ∪ Teacher Top-K) keeps gradient on missed gold blocks."""
    from hhsa.training.recall_distillation import compute_restricted_kl_loss

    # 6 valid blocks, K=2:
    # Student ranks blocks [0, 1] highest; Teacher puts most mass on blocks [4, 5] (missed by student).
    valid = torch.ones((1, 1, 6), dtype=torch.bool)
    teacher = torch.tensor([[[0.05, 0.05, 0.02, 0.03, 0.45, 0.40]]], dtype=torch.float32)

    s_stu = torch.tensor([[[5.0, 4.0, 0.0, 0.0, -2.0, -3.0]]], dtype=torch.float32, requires_grad=True)
    loss_stu, cnt_stu = compute_restricted_kl_loss(s_stu, teacher, valid, topk_blocks=2, mode="student_topk")
    assert cnt_stu == 1
    loss_stu.backward()
    assert s_stu.grad is not None
    # Under student_topk, missed teacher blocks 4 & 5 receive strictly zero gradient.
    assert float(s_stu.grad[0, 0, 4].item()) == 0.0
    assert float(s_stu.grad[0, 0, 5].item()) == 0.0

    s_uni = torch.tensor([[[5.0, 4.0, 0.0, 0.0, -2.0, -3.0]]], dtype=torch.float32, requires_grad=True)
    loss_uni, cnt_uni = compute_restricted_kl_loss(s_uni, teacher, valid, topk_blocks=2, mode="union_topk")
    assert cnt_uni == 1
    loss_uni.backward()
    assert s_uni.grad is not None
    # Under union_topk, missed high-mass teacher blocks 4 & 5 get negative grad (pulled UP),
    # while over-scored student blocks 0 & 1 get positive grad (pushed DOWN), and unselected 2 & 3 stay 0.
    assert float(s_uni.grad[0, 0, 4].item()) < -0.1
    assert float(s_uni.grad[0, 0, 5].item()) < -0.1
    assert float(s_uni.grad[0, 0, 0].item()) > 0.1
    assert float(s_uni.grad[0, 0, 2].item()) == 0.0
    assert float(s_uni.grad[0, 0, 3].item()) == 0.0

    with pytest.raises(ValueError, match="student_topk"):
        compute_restricted_kl_loss(s_uni.detach(), teacher, valid, topk_blocks=2, mode="invalid")


def test_k_linked_restricted_kl_and_stage_lr_multipliers_in_9b_config() -> None:
    """Verify K-linked restrict_topk_blocks, union_topk, and Stage 1+ low-LR arms stay cleanly isolated."""
    cfg = gad.load_gad_recall_config(Path("configs/gad_recall_distill_qwen35_9b.yaml"))

    arm4 = gad.resolve_arm(cfg, "arm4_mix_gad_g4_recall_restricted_kl")
    arm4b = gad.resolve_arm(cfg, "arm4b_k_linked_restricted_kl")
    arm5a = gad.resolve_arm(cfg, "arm5a_union_restricted_kl_k512")
    arm5b = gad.resolve_arm(cfg, "arm5b_union_restricted_kl_k2048")
    arm6a = gad.resolve_arm(cfg, "arm6a_low_lr_stage1plus_arm3")
    arm6b = gad.resolve_arm(cfg, "arm6b_low_lr_stage1plus_arm4")

    l4 = gad.build_loss_config(arm4, block_size=4, token_budget=512)
    l4b = gad.build_loss_config(arm4b, block_size=4, token_budget=512)
    l5a = gad.build_loss_config(arm5a, block_size=4, token_budget=512)
    l5b = gad.build_loss_config(arm5b, block_size=4, token_budget=512)
    l6a = gad.build_loss_config(arm6a, block_size=4, token_budget=512)
    l6b = gad.build_loss_config(arm6b, block_size=4, token_budget=512)

    assert l4.restrict_topk_blocks == 128 and l4.restrict_kl_mode == "student_topk"
    assert l4b.restrict_topk_blocks == 512 and l4b.restrict_kl_mode == "student_topk"
    assert l5a.restrict_topk_blocks == 128 and l5a.restrict_kl_mode == "union_topk"
    assert l5b.restrict_topk_blocks == 512 and l5b.restrict_kl_mode == "union_topk"
    # Arm 6a/6b must NOT alter loss config vs arm3/arm4 (LR isolation)
    assert l6a == gad.build_loss_config(gad.resolve_arm(cfg, "arm3_mix_gad_g4_recall"), block_size=4, token_budget=512)
    assert l6b == l4

    # Auto-link respects arm-level token_budget override
    l_auto = gad.build_loss_config(
        {"restrict_kl": True, "token_budget": 1024, "restrict_topk_blocks": "auto"},
        block_size=4,
        token_budget=512,
    )
    assert l_auto.restrict_topk_blocks == 256

    # Stage LR multipliers
    assert gad.resolve_stage_lr_multipliers(arm4, cfg.get("training")) is None
    assert gad.resolve_stage_lr_multipliers(arm5b, cfg.get("training")) is None
    m6a = gad.resolve_stage_lr_multipliers(arm6a, cfg.get("training"))
    m6b = gad.resolve_stage_lr_multipliers(arm6b, cfg.get("training"))
    assert m6a == [1.0, 0.2, 0.2, 0.2]
    assert m6b == [1.0, 0.2, 0.2, 0.2]
    assert gad.stage_lr_multiplier_for(m6a, 0) == 1.0
    assert gad.stage_lr_multiplier_for(m6a, 1) == 0.2
    assert gad.stage_lr_multiplier_for(m6a, 5) == 0.2
    assert gad.stage_lr_multiplier_for(None, 2) == 1.0

    with pytest.raises(ValueError, match="finite > 0"):
        gad.resolve_stage_lr_multipliers({"stage_lr_multipliers": [1.0, 0.0]})


def test_arm6c_arm6d_config_and_strict_loss_branch_continuation(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify arm6c/arm6d 9B config and strict Stage-0->Stage-1 loss-only branch continuation."""
    cfg_9b = gad.load_gad_recall_config(Path("configs/gad_recall_distill_qwen35_9b.yaml"))
    arm6a = gad.resolve_arm(cfg_9b, "arm6a_low_lr_stage1plus_arm3")
    arm6c = gad.resolve_arm(cfg_9b, "arm6c_low_lr_rkl512_student")
    arm6d = gad.resolve_arm(cfg_9b, "arm6d_low_lr_rkl512_union")
    l6c = gad.build_loss_config(arm6c, block_size=4, token_budget=512)
    l6d = gad.build_loss_config(arm6d, block_size=4, token_budget=512)
    assert l6c.restrict_kl is True and l6c.restrict_topk_blocks == 512 and l6c.restrict_kl_mode == "student_topk"
    assert l6d.restrict_kl is True and l6d.restrict_topk_blocks == 512 and l6d.restrict_kl_mode == "union_topk"
    assert gad.resolve_stage_lr_multipliers(arm6c, cfg_9b.get("training")) == [1.0, 0.2, 0.2, 0.2]
    assert gad.resolve_stage_lr_multipliers(arm6d, cfg_9b.get("training")) == [1.0, 0.2, 0.2, 0.2]
    assert float(arm6c["synthetic_ratio"]) == float(arm6d["synthetic_ratio"]) == float(arm6a["synthetic_ratio"]) == 0.3

    backbone = _tiny_backbone()
    train_dir = _write_corpus(case_dir)
    synthetic = _write_synthetic(case_dir)
    config_path, config = _tiny_config(
        case_dir, train_dir, synthetic, lr=0.01, target_tokens=SEQ_LEN * 4
    )
    config["training"]["stages"] = [  # type: ignore[index]
        {"seq_len": 96, "tokens": 192},
        {"seq_len": 128, "tokens": 256},
    ]
    config["gpu_safety"] = {"chunk_sizes": {96: 16, 128: 32}}
    base_arm = dict(config["arms"]["arm_test_mix"])  # type: ignore[index]
    base_arm["stage_lr_multipliers"] = [1.0, 0.2]
    config["arms"]["arm_base_low_lr"] = dict(base_arm)  # type: ignore[index]
    branch_stu = dict(base_arm)
    branch_stu.update({"restrict_kl": True, "restrict_topk_blocks": 8, "restrict_kl_mode": "student_topk"})
    config["arms"]["arm_branch_rkl_stu"] = branch_stu  # type: ignore[index]
    branch_uni = dict(base_arm)
    branch_uni.update({"restrict_kl": True, "restrict_topk_blocks": 8, "restrict_kl_mode": "union_topk"})
    config["arms"]["arm_branch_rkl_uni"] = branch_uni  # type: ignore[index]
    bad_lr_branch = dict(branch_stu)
    bad_lr_branch["stage_lr_multipliers"] = [1.0, 0.5]
    config["arms"]["arm_branch_bad_lr"] = bad_lr_branch  # type: ignore[index]
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    parent = _parent_checkpoint(backbone, case_dir / "parent_branch.pt", config)
    _patch_host(monkeypatch, backbone)

    # 1. Run full baseline (Stage 0 + Stage 1) and verify per-stage trainer_state is self-consistent.
    full_run = gad.run_gad_recall_distillation(
        config_path=config_path,
        arm="arm_base_low_lr",
        run_dir=case_dir / "full_base",
        init_checkpoint=parent,
        seed=42,
        device="cpu",
        save_every_steps=1,
    )
    assert len(full_run["stage_checkpoints"]) == 2
    s0_ckpt = Path(full_run["stage_checkpoints"][0]["path"])
    s0_state = Path(full_run["stage_checkpoints"][0]["trainer_state_path"])
    s0_sha = full_run["stage_checkpoints"][0]["sha256"]
    assert s0_ckpt.is_file() and s0_state.is_file()

    # 2. Same-loss strict resume from archived Stage 0 trainer_state must match uninterrupted Stage 1 bit-for-bit.
    same_resumed = gad.run_gad_recall_distillation(
        config_path=config_path,
        arm="arm_base_low_lr",
        run_dir=case_dir / "same_resumed",
        resume=s0_state,
        seed=42,
        device="cpu",
        save_every_steps=1,
    )
    _assert_same_weights(case_dir / "full_base" / "indexer.pt", case_dir / "same_resumed" / "indexer.pt")
    assert same_resumed["overall_data_fingerprint"] == full_run["overall_data_fingerprint"]

    # 3. Without --allow-loss-branch, changing arm/loss must fail strict validation.
    with pytest.raises(ValueError):
        gad.run_gad_recall_distillation(
            config_path=config_path,
            arm="arm_branch_rkl_stu",
            run_dir=case_dir / "should_fail_no_flag",
            resume=s0_state,
            resume_indexer_checkpoint=s0_ckpt,
            expect_checkpoint_sha256=s0_sha,
            allow_loss_branch=False,
            seed=42,
            device="cpu",
        )

    # 4. With --allow-loss-branch, non-loss drift (stage_lr_multipliers) must STILL fail.
    with pytest.raises(ValueError):
        gad.run_gad_recall_distillation(
            config_path=config_path,
            arm="arm_branch_bad_lr",
            run_dir=case_dir / "should_fail_bad_lr",
            resume=s0_state,
            resume_indexer_checkpoint=s0_ckpt,
            expect_checkpoint_sha256=s0_sha,
            allow_loss_branch=True,
            seed=42,
            device="cpu",
        )

    # 5. Valid loss-only branch continuation (student_topk and union_topk) via override + SHA-256.
    b_stu = gad.run_gad_recall_distillation(
        config_path=config_path,
        arm="arm_branch_rkl_stu",
        run_dir=case_dir / "branch_stu",
        resume=s0_state,
        resume_indexer_checkpoint=s0_ckpt,
        expect_checkpoint_sha256=s0_sha,
        allow_loss_branch=True,
        max_opt_steps=4,
        seed=42,
        device="cpu",
        save_every_steps=1,
    )
    b_uni = gad.run_gad_recall_distillation(
        config_path=config_path,
        arm="arm_branch_rkl_uni",
        run_dir=case_dir / "branch_uni",
        resume=s0_state,
        resume_indexer_checkpoint=s0_ckpt,
        expect_checkpoint_sha256=s0_sha,
        allow_loss_branch=True,
        max_opt_steps=4,
        seed=42,
        device="cpu",
        save_every_steps=1,
    )
    for res, expected_mode in ((b_stu, "student_topk"), (b_uni, "union_topk")):
        assert res["strict_resume"] is True
        assert res["allow_loss_branch"] is True
        assert res["loss_branch"]["from_arm"] == "arm_base_low_lr"
        assert res["loss_branch"]["from_opt_step"] == 2
        assert res["overall_data_fingerprint"] == full_run["overall_data_fingerprint"]
        assert res["tokens_seen"] == full_run["tokens_seen"]
        assert res["loss_config"]["restrict_kl_mode"] == expected_mode
        assert _log_steps(Path(res["trainer_state_path"]).parent / "train_steps.jsonl") == [3, 4]
        assert len(res["stage_checkpoints"]) == 1
        assert res["stage_checkpoints"][0]["stage_index"] == 1



def test_legacy_loss_config_resume_normalization() -> None:
    """trainer_state.pt saved before restrict_kl_mode must still strict-resume."""
    legacy = {
        "lambda_kl": 1.0,
        "lambda_answer": 0.3,
        "mu_margin": 0.1,
        "margin": 2.0,
        "restrict_kl": False,
        "restrict_topk_blocks": 128,
        "kl_rows": 2048,
        "teacher_pool": "sum",
    }
    current = {**legacy, "restrict_kl_mode": "student_topk"}
    assert gad._normalize_loss_config_for_resume(legacy) == gad._normalize_loss_config_for_resume(current)

    # Real loss hyperparameter differences must still be detected.
    changed = {**legacy, "lambda_answer": 0.0}
    assert gad._normalize_loss_config_for_resume(legacy) != gad._normalize_loss_config_for_resume(changed)
    # With restrict_kl=True the legacy implicit default is student_topk.
    legacy_rkl = {**legacy, "restrict_kl": True, "restrict_topk_blocks": 128}
    current_rkl = {**legacy_rkl, "restrict_kl_mode": "student_topk"}
    assert gad._normalize_loss_config_for_resume(legacy_rkl) == gad._normalize_loss_config_for_resume(current_rkl)
    union_rkl = {**legacy_rkl, "restrict_kl_mode": "union_topk"}
    assert gad._normalize_loss_config_for_resume(legacy_rkl) != gad._normalize_loss_config_for_resume(union_rkl)
