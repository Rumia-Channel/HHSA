"""Strict training-resume and checkpoint SHA-256 verification tests (Candidate D1).

Covers the three distillation trainers:
  * ``distillation.py``              (Phase 2/3 dense KL)
  * ``recall_distillation.py``       (Phase 7 / G2 recall specialization)
  * ``hierarchical_distillation.py`` (Phase 4 CSA2 hierarchical sharing)

The central acceptance property is that ``N`` uninterrupted optimizer steps and
``N/2`` steps -> ``trainer_state.pt`` -> strict resume for ``N/2`` more steps
produce identical Indexer weights and identical consumed-data accounting, i.e.
the resumed run never re-consumes the windows from step 0.  Legacy weights-only
warm starts (``--resume-checkpoint``) must keep their old behaviour.
"""

from __future__ import annotations

import json
import random
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.training import distillation, hierarchical_distillation, recall_distillation
from hhsa.training.distillation import (
    TRAINER_STATE_FILENAME,
    build_trainer_state,
    capture_rng_state,
    load_trainer_state,
    resolve_resume_inputs,
    restore_rng_state,
    save_trainer_state,
    verify_checkpoint_sha256,
)
from hhsa.utils.device import set_seed
from hhsa.utils.run_log import hash_file_sha256

SEQ_LEN = 16
STEPS = 4
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
_TEMP_ROOT = WORKSPACE_ROOT / ".tmp_training_resume_tests"


@pytest.fixture()
def case_dir() -> Iterator[Path]:
    """Workspace-local temp directory with default (non-restrictive) permissions.

    ``tmp_path`` creates directories with mode ``0o700``; under the Windows
    sandbox that DACL drops the sandbox package ACE and every later access
    fails with WinError 5. This fixture keeps artifacts inside the repository,
    where the confined token retains access, and always removes them.
    """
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
class _FakeTokenizer:
    """Deterministic character tokenizer; no downloads and no global state."""

    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((ord(ch) * 7 + idx * 13) % 250) + 1 for idx, ch in enumerate(text)]


def _build_tiny_backbone(seed: int = 1234) -> SimpleNamespace:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return SimpleNamespace(
        model=model,
        tokenizer=_FakeTokenizer(),
        adapter=Qwen3Adapter(query_chunk_size=8),
        model_sha="tiny-qwen3-test-sha",
    )


def _indexer_config(**overrides: object) -> IndexerConfig:
    values: dict[str, object] = dict(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        use_qk_norm=True,
        block_size=1,
        teacher_pool="sum",
    )
    values.update(overrides)
    return IndexerConfig(**values)  # type: ignore[arg-type]


def _make_parent_checkpoint(
    backbone: SimpleNamespace, path: Path, *, seed: int = 7, **overrides: object
) -> Path:
    set_seed(seed)
    spec = backbone.adapter.get_model_spec(backbone.model)
    bank = IndexerBank.from_model_spec(
        spec, _indexer_config(**overrides), sparse_layers=[0, 1]
    )
    bank.save_checkpoint(path, metadata={"tokens_seen": 0})
    return path


def _write_corpus(root: Path, *, tokens: int = 128) -> Path:
    """Write a two-domain train corpus with enough windows for ``STEPS`` batches."""
    train_dir = root / "train_corpus"
    train_dir.mkdir(parents=True, exist_ok=True)
    long_en = "".join(chr(97 + (i % 26)) for i in range(tokens))
    long_ja = "".join(chr(0x3042 + (i % 50)) for i in range(tokens))
    rows = [
        {"text": long_en, "domain": "en", "token_count": len(long_en)},
        {"text": long_ja, "domain": "ja", "token_count": len(long_ja)},
    ]
    with (train_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return train_dir


def _write_distill_config(root: Path, train_dir: Path, *, lr: float = 0.01, phase: int = 2) -> Path:
    cfg = {
        "phase": phase,
        "model": {"repo_id": "tiny/fake", "revision": "test-rev"},
        "training": {
            "seq_len": SEQ_LEN,
            "grad_accum_steps": 1,
            "lr": lr,
            "min_lr_ratio": 0.5,
            "warmup_ratio": 0.0,
            "weight_decay": 0.0,
            "betas": [0.9, 0.95],
            "grad_clip_norm": 1.0,
            "eval_every_tokens": 10_000,
            "log_every_steps": 1,
        },
        "indexer": {
            "block_size": 1,
            "num_q_heads": 4,
            "num_k_heads": 1,
            "head_dim": 16,
            "use_head_weights": True,
            "positive_head_weights": True,
            "use_qk_norm": True,
            "rms_norm_eps": 1e-6,
            "token_budget": 8,
            "teacher_pool": "sum",
        },
        "train_corpus": {"output_dir": train_dir.as_posix()},
        "eval_corpus": {"dir": (root / "eval_corpus").as_posix(), "split": "dev", "screen_docs_per_domain": 1},
        "eval": {"lm_head_chunk_size": 64},
        "gpu_safety": {
            "inter_step_cooldown_ms": 0,
            "inter_doc_cooldown_ms": 0,
            "chunk_sizes": {str(SEQ_LEN): 8},
        },
    }
    path = root / f"distill_phase{phase}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _write_hierarchical_config(root: Path, train_dir: Path) -> Path:
    cfg = {
        "model": {"repo_id": "tiny/fake", "revision": "test-rev"},
        "indexer": {"token_budget": 8, "block_size": 1},
        "hierarchical": {"release_after_group": True},
        "train_corpus": {"output_dir": train_dir.as_posix()},
        "eval": {"lm_head_chunk_size": 64},
        "gpu_safety": {
            "inter_step_cooldown_ms": 0,
            "inter_doc_cooldown_ms": 0,
            "chunk_sizes": {str(SEQ_LEN): 8},
        },
    }
    path = root / "hierarchical.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _write_recall_config(root: Path, train_dir: Path) -> Path:
    cfg = {
        "model": {"repo": "tiny/fake", "revision": "test-rev"},
        "corpus": {
            "train_dir": train_dir.as_posix(),
            "recall_train_file": (root / "unused_recall.jsonl.gz").as_posix(),
        },
        "training": {
            "seq_len": SEQ_LEN,
            "target_tokens": SEQ_LEN * STEPS,
            "lr": 0.01,
            "min_lr_ratio": 0.5,
            "warmup_ratio": 0.0,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "query_chunk_size": 8,
        },
        "arms": {
            "arm_test_general": {
                "synthetic_ratio": 0.0,
                "lambda_answer": 0.0,
                "mu_margin": 0.0,
                "restrict_kl": False,
                "teacher_pool": "sum",
            }
        },
    }
    path = root / "recall.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _patch_backbone(monkeypatch: pytest.MonkeyPatch, module: object, backbone: SimpleNamespace) -> None:
    monkeypatch.setattr(module, "load_host_backbone", lambda **_: backbone)


def _patch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Recall's entry point hard-codes ``get_device()``; force CPU for unit tests."""
    monkeypatch.setattr(recall_distillation, "get_device", lambda prefer=None: torch.device("cpu"))


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    bank, _meta = IndexerBank.load_checkpoint(path, map_location="cpu")
    return {key: value.detach().cpu() for key, value in bank.state_dict().items()}


def _assert_same_weights(left: Path, right: Path, *, atol: float = 1e-7) -> None:
    lhs = _load_state_dict(left)
    rhs = _load_state_dict(right)
    assert set(lhs) == set(rhs)
    for key in lhs:
        assert lhs[key].shape == rhs[key].shape
        max_diff = float((lhs[key] - rhs[key]).abs().max().item())
        assert max_diff <= atol, f"weight mismatch on {key}: max|diff|={max_diff:.3e}"


def _curve_steps(path: Path) -> list[int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [int(row["step"]) for row in rows if row.get("type") in (None, "train")]


def _assert_manifest_checkpoint_records(run_dir: Path, *, resumed_sha: str) -> dict[str, object]:
    """Both the manifest and summary must carry checkpoint SHA/size records."""
    manifest = yaml.safe_load((run_dir / "train_manifest.yaml").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
    for record in (manifest, summary):
        files = {Path(entry["path"]).name: entry for entry in record["checkpoint_files"]}
        assert {"indexer.pt", TRAINER_STATE_FILENAME} <= set(files)
        for entry in files.values():
            assert len(entry["sha256"]) == 64
            assert int(entry["bytes"]) > 0
            assert entry["sha256"] == hash_file_sha256(Path(entry["path"]))
        artifacts = {Path(path).name for path in record["artifact_paths"]}
        assert {"indexer.pt", TRAINER_STATE_FILENAME} <= artifacts
        assert record["resumed_from_sha256"] == resumed_sha
    return manifest


def _distill_kwargs(
    config_path: Path, run_dir: Path, *, no_val_during_train: bool = True
) -> dict[str, object]:
    return dict(
        config_path=config_path,
        run_id=run_dir.name,
        max_tokens=SEQ_LEN * STEPS,
        seed=42,
        out_dir=run_dir,
        no_val_during_train=no_val_during_train,
        batch_size=1,
        lr_scale=False,
        prefer_device="cpu",
        cooldown_ms=0.0,
    )


# ---------------------------------------------------------------------------
# State payload / SHA-256 primitives
# ---------------------------------------------------------------------------
def test_trainer_state_payload_roundtrip_and_sha_mismatch(case_dir: Path) -> None:
    set_seed(11)
    bank = IndexerBank(hidden_size=32, num_layers=1, config=_indexer_config(), sparse_layers=[0])
    optimizer = torch.optim.AdamW(bank.parameters(), lr=1e-3)
    checkpoint = case_dir / "indexer.pt"
    bank.save_checkpoint(checkpoint, metadata={"tokens_seen": 48})
    expected_sha = hash_file_sha256(checkpoint)

    state = build_trainer_state(
        trainer="distillation",
        run_id="unit",
        seed=42,
        config={"seq_len": SEQ_LEN, "block_size": 1},
        optimizer=optimizer,
        lr=1e-3,
        opt_step=3,
        tokens_seen=48,
        stage_tokens_seen=48,
        data_cursor={"kind": "batch", "next_batch_index": 3, "next_sample_index": 3},
        indexer_checkpoint=checkpoint,
        scheduler={"total_opt_steps": 4, "warmup_steps": 0},
        extra={"data_fingerprint": "abc"},
        named_parameters=bank.named_parameters(),
    )
    state_path = save_trainer_state(case_dir / TRAINER_STATE_FILENAME, state)
    loaded = load_trainer_state(state_path)

    assert loaded["indexer_sha256"] == expected_sha
    assert loaded["indexer_bytes"] == checkpoint.stat().st_size
    assert loaded["optimizer"] and loaded["seed"] == 42
    assert loaded["opt_step"] == 3 and loaded["tokens_seen"] == 48
    assert loaded["data_cursor"]["next_batch_index"] == 3
    assert loaded["rng"]["python"] and loaded["rng"]["torch_cpu"].numel() > 0
    assert "numpy" in loaded["rng"]
    assert loaded["scheduler"]["total_opt_steps"] == 4

    resolved = resolve_resume_inputs(resume_state=state_path)
    assert resolved["strict"] is True
    assert resolved["resumed_from_sha256"] == expected_sha
    resolved_dir = resolve_resume_inputs(resume_dir=case_dir)
    assert resolved_dir["strict"] is True
    assert resolved_dir["state_path"] == state_path

    # `--resume-dir` with only indexer.pt keeps the legacy weights-only path.
    legacy_dir = case_dir / "legacy_only"
    legacy_dir.mkdir()
    shutil.copyfile(checkpoint, legacy_dir / "indexer.pt")
    legacy = resolve_resume_inputs(resume_dir=legacy_dir)
    assert legacy["strict"] is False
    assert legacy["state"] is None
    assert legacy["resumed_from_sha256"] == expected_sha

    with pytest.raises(ValueError, match="expect-checkpoint-sha256 mismatch"):
        resolve_resume_inputs(resume_state=state_path, expect_checkpoint_sha256="0" * 64)

    # Tampered digest must be rejected before any training starts.
    loaded["indexer_sha256"] = "0" * 64
    save_trainer_state(case_dir / "bad_state.pt", loaded)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_resume_inputs(resume_state=case_dir / "bad_state.pt")

    # Explicit expectation mismatch / malformed digest also raise ValueError.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checkpoint_sha256(checkpoint, "0" * 64, context="unit")
    with pytest.raises(ValueError, match="Invalid SHA-256"):
        verify_checkpoint_sha256(checkpoint, "not-a-digest", context="unit")


def test_rng_state_roundtrip_covers_python_numpy_and_torch() -> None:
    set_seed(3)
    state = capture_rng_state()
    py_draw = random.random()
    np_draw = float(np.random.random())
    torch_draw = torch.rand(3)
    restore_rng_state(state)
    assert random.random() == py_draw
    assert float(np.random.random()) == np_draw
    assert torch.equal(torch.rand(3), torch_draw)


# ---------------------------------------------------------------------------
# Strict resume numerical equivalence
# ---------------------------------------------------------------------------
def test_distillation_strict_resume_matches_uninterrupted(case_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backbone = _build_tiny_backbone()
    train_dir = _write_corpus(case_dir)
    config_path = _write_distill_config(case_dir, train_dir)
    _patch_backbone(monkeypatch, distillation, backbone)

    baseline_dir = case_dir / "baseline"
    distillation.run_distillation(**_distill_kwargs(config_path, baseline_dir))

    interrupted_dir = case_dir / "interrupted"
    distillation.run_distillation(**_distill_kwargs(config_path, interrupted_dir), max_opt_steps=2)
    state_path = interrupted_dir / TRAINER_STATE_FILENAME
    assert state_path.is_file()
    first_state = load_trainer_state(state_path)
    assert first_state["opt_step"] == 2
    assert first_state["data_cursor"]["next_batch_index"] == 2
    assert first_state["data_cursor"]["next_sample_index"] == 2
    first_checkpoint_sha = hash_file_sha256(interrupted_dir / "indexer.pt")
    assert first_state["indexer_sha256"] == first_checkpoint_sha

    resumed_dir = case_dir / "resumed"
    resumed = distillation.run_distillation(
        **_distill_kwargs(config_path, resumed_dir), resume_dir=interrupted_dir
    )

    assert resumed["strict_resume"] is True
    assert resumed["resumed_from_sha256"] == first_checkpoint_sha
    assert resumed["opt_steps"] == STEPS
    assert resumed["tokens_seen"] == SEQ_LEN * STEPS
    # Stage accounting continues from the saved 2-step state; a re-consumed
    # step 0-1 would have produced 96 tokens instead of 64.
    assert resumed["stage_tokens_seen"] == SEQ_LEN * STEPS

    baseline_summary = json.loads((baseline_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert baseline_summary["opt_steps"] == resumed["opt_steps"]
    assert baseline_summary["tokens_seen"] == resumed["tokens_seen"]
    assert baseline_summary["stage_tokens_seen"] == SEQ_LEN * STEPS

    _assert_same_weights(baseline_dir / "indexer.pt", resumed_dir / "indexer.pt")

    resumed_state = load_trainer_state(resumed_dir / TRAINER_STATE_FILENAME)
    assert resumed_state["data_cursor"]["next_batch_index"] == STEPS
    assert resumed_state["data_cursor"]["next_sample_index"] == STEPS
    assert resumed_state["opt_step"] == STEPS
    assert resumed_state["tokens_seen"] == SEQ_LEN * STEPS
    # Resume continued at step 3 and never re-logged steps 1-2.
    assert _curve_steps(resumed_dir / "train_curve.jsonl") == [3, 4]


def test_recall_strict_resume_matches_uninterrupted(case_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backbone = _build_tiny_backbone()
    _patch_cpu(monkeypatch)
    _patch_backbone(monkeypatch, recall_distillation, backbone)
    train_dir = _write_corpus(case_dir)
    config_path = _write_recall_config(case_dir, train_dir)
    parent = _make_parent_checkpoint(backbone, case_dir / "parent.pt")

    def _run(run_dir: Path, **overrides: object) -> dict[str, object]:
        return recall_distillation.run_recall_distillation(
            config_path=config_path,
            arm="arm_test_general",
            run_dir=run_dir,
            seed=42,
            max_steps=STEPS,
            **overrides,
        )

    baseline = _run(case_dir / "recall_baseline", resume_checkpoint=parent)
    assert baseline["strict_resume"] is False
    assert baseline["resumed_from_sha256"] == hash_file_sha256(parent)
    interrupted = _run(case_dir / "recall_interrupted", resume_checkpoint=parent, max_opt_steps=2)
    state_path = case_dir / "recall_interrupted" / TRAINER_STATE_FILENAME
    assert state_path.is_file()
    first_state = load_trainer_state(state_path)
    assert first_state["opt_step"] == 2
    assert first_state["data_cursor"]["next_step"] == 2
    first_sha = hash_file_sha256(case_dir / "recall_interrupted" / "indexer.pt")
    assert first_state["indexer_sha256"] == first_sha

    resumed = _run(case_dir / "recall_resumed", resume_dir=case_dir / "recall_interrupted")

    assert resumed["strict_resume"] is True
    assert resumed["resumed_from_sha256"] == first_sha
    assert resumed["opt_steps"] == baseline["opt_steps"] == STEPS
    assert resumed["tokens_seen"] == baseline["tokens_seen"] == SEQ_LEN * STEPS
    assert resumed["general_steps"] + resumed["synthetic_steps"] == STEPS
    _assert_same_weights(case_dir / "recall_baseline" / "indexer.pt", case_dir / "recall_resumed" / "indexer.pt")

    resumed_state = load_trainer_state(case_dir / "recall_resumed" / TRAINER_STATE_FILENAME)
    assert resumed_state["data_cursor"]["next_step"] == STEPS
    assert resumed_state["data_cursor"]["next_general_index"] == STEPS
    assert resumed_state["tokens_seen"] == SEQ_LEN * STEPS
    assert _curve_steps(case_dir / "recall_resumed" / "train_steps.jsonl") == [2, 3]
    _assert_manifest_checkpoint_records(case_dir / "recall_resumed", resumed_sha=first_sha)
    # Legacy filename stays in place for pre-D1 G2 tooling.
    assert (case_dir / "recall_resumed" / "manifest.yaml").is_file()


def test_hierarchical_strict_resume_matches_uninterrupted(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backbone = _build_tiny_backbone()
    _patch_backbone(monkeypatch, hierarchical_distillation, backbone)
    train_dir = _write_corpus(case_dir)
    config_path = _write_hierarchical_config(case_dir, train_dir)
    parent = _make_parent_checkpoint(backbone, case_dir / "parent.pt")

    def _run(run_dir: Path, **overrides: object) -> dict[str, object]:
        return hierarchical_distillation.run_hierarchical_distillation(
            config_path=config_path,
            run_id=run_dir.name,
            out_dir=run_dir,
            max_tokens=SEQ_LEN * STEPS,
            seed=42,
            seq_len=SEQ_LEN,
            lr=0.01,
            grad_accum_steps=1,
            eval_every_tokens=10_000,
            group_size=2,
            candidate_budget=64,
            warmup_full_layers=0,
            mandatory_sink_blocks=1,
            no_val_during_train=True,
            batch_size=1,
            lr_scale=False,
            prefer_device="cpu",
            cooldown_ms=0.0,
            **overrides,
        )

    baseline = _run(case_dir / "hier_baseline", resume_checkpoint=parent)
    assert baseline["strict_resume"] is False
    assert baseline["resumed_from_sha256"] == hash_file_sha256(parent)
    interrupted = _run(case_dir / "hier_interrupted", resume_checkpoint=parent, max_opt_steps=2)
    state_path = case_dir / "hier_interrupted" / TRAINER_STATE_FILENAME
    assert state_path.is_file()
    first_state = load_trainer_state(state_path)
    assert first_state["opt_step"] == 2
    assert first_state["data_cursor"]["next_batch_index"] == 2
    first_sha = hash_file_sha256(case_dir / "hier_interrupted" / "indexer.pt")
    assert first_state["indexer_sha256"] == first_sha

    resumed = _run(case_dir / "hier_resumed", resume_dir=case_dir / "hier_interrupted")

    assert resumed["strict_resume"] is True
    assert resumed["resumed_from_sha256"] == first_sha
    assert resumed["opt_steps"] == baseline["opt_steps"] == STEPS
    assert resumed["tokens_seen"] == baseline["tokens_seen"] == SEQ_LEN * STEPS
    assert resumed["stage_tokens_seen"] == SEQ_LEN * STEPS
    _assert_same_weights(case_dir / "hier_baseline" / "indexer.pt", case_dir / "hier_resumed" / "indexer.pt")
    # Hierarchical logs step 1 and the final step only; the resumed process must
    # log exactly one final row at the global step, never restart at step 1.
    assert _curve_steps(case_dir / "hier_resumed" / "train_curve.jsonl") == [STEPS]
    resumed_state = load_trainer_state(case_dir / "hier_resumed" / TRAINER_STATE_FILENAME)
    assert resumed_state["opt_step"] == STEPS
    assert resumed_state["tokens_seen"] == SEQ_LEN * STEPS
    assert resumed_state["data_cursor"]["next_batch_index"] == STEPS
    _assert_manifest_checkpoint_records(case_dir / "hier_resumed", resumed_sha=first_sha)


# ---------------------------------------------------------------------------
# Legacy weights-only warm start + explicit SHA argument
# ---------------------------------------------------------------------------
def test_legacy_weights_only_resume_preserves_old_behaviour(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backbone = _build_tiny_backbone()
    _patch_backbone(monkeypatch, distillation, backbone)
    train_dir = _write_corpus(case_dir)
    # lr=0 makes the single optimizer step a no-op, so the saved Indexer must
    # remain byte-identical to the weights-only warm-start checkpoint.
    config_path = _write_distill_config(case_dir, train_dir, lr=0.0)
    parent = _make_parent_checkpoint(backbone, case_dir / "parent.pt")
    parent_sha = hash_file_sha256(parent)

    run_dir = case_dir / "legacy"
    summary = distillation.run_distillation(
        **_distill_kwargs(config_path, run_dir),
        resume_checkpoint=parent,
        max_opt_steps=1,
    )

    assert summary["strict_resume"] is False
    assert summary["resumed_from_sha256"] == parent_sha
    # Legacy semantics: counters restart at zero instead of continuing a run.
    assert summary["opt_steps"] == 1
    assert summary["stage_tokens_seen"] == SEQ_LEN
    assert summary["tokens_seen"] == SEQ_LEN
    assert _load_state_dict(run_dir / "indexer.pt").keys() == _load_state_dict(parent).keys()
    _assert_same_weights(parent, run_dir / "indexer.pt", atol=0.0)

    legacy_state = load_trainer_state(run_dir / TRAINER_STATE_FILENAME)
    assert legacy_state["opt_step"] == 1
    assert legacy_state["tokens_seen"] == SEQ_LEN
    assert legacy_state["data_cursor"]["next_batch_index"] == 1


def test_expect_checkpoint_sha256_rejects_mismatch(case_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backbone = _build_tiny_backbone()
    _patch_backbone(monkeypatch, distillation, backbone)
    train_dir = _write_corpus(case_dir)
    config_path = _write_distill_config(case_dir, train_dir)
    parent = _make_parent_checkpoint(backbone, case_dir / "parent.pt")
    good_sha = hash_file_sha256(parent)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        distillation.run_distillation(
            **_distill_kwargs(config_path, case_dir / "bad_sha"),
            resume_checkpoint=parent,
            expect_checkpoint_sha256="0" * 64,
        )

    summary = distillation.run_distillation(
        **_distill_kwargs(config_path, case_dir / "good_sha"),
        resume_checkpoint=parent,
        expect_checkpoint_sha256=good_sha,
        max_opt_steps=1,
    )
    assert summary["resumed_from_sha256"] == good_sha

    # A tampered strict state (paired indexer.pt digest changed) is rejected at
    # load, before the model/optimizer is touched.
    tampered = load_trainer_state(case_dir / "good_sha" / TRAINER_STATE_FILENAME)
    tampered["indexer_sha256"] = "0" * 64
    bad_state = save_trainer_state(case_dir / "good_sha" / "tampered_state.pt", tampered)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        distillation.run_distillation(
            **_distill_kwargs(config_path, case_dir / "tampered_run"),
            resume_state=bad_state,
        )


# ---------------------------------------------------------------------------
# Manifest / summary checkpoint recording
# ---------------------------------------------------------------------------
def test_manifest_and_summary_record_checkpoint_sha_and_artifacts(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backbone = _build_tiny_backbone()
    _patch_backbone(monkeypatch, distillation, backbone)
    train_dir = _write_corpus(case_dir)
    eval_dir = case_dir / "eval_corpus"
    eval_dir.mkdir()
    val_text = "".join(chr(65 + (i % 26)) for i in range(48))
    (eval_dir / "dev.jsonl").write_text(
        json.dumps({"text": val_text, "domain": "en", "token_count": len(val_text)}) + "\n",
        encoding="utf-8",
    )
    config_path = _write_distill_config(case_dir, train_dir)

    run_dir = case_dir / "manifest_run"
    external_parent = _make_parent_checkpoint(backbone, case_dir / "external_parent.pt")
    parent_sha = hash_file_sha256(external_parent)
    summary = distillation.run_distillation(
        **_distill_kwargs(config_path, run_dir, no_val_during_train=False),
        resume_checkpoint=external_parent,
    )

    manifest = yaml.safe_load((run_dir / "train_manifest.yaml").read_text(encoding="utf-8"))
    disk_summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))

    for record in (manifest, disk_summary, summary):
        files = {Path(entry["path"]).name: entry for entry in record["checkpoint_files"]}
        names = set(files)
        assert {"indexer.pt", "indexer_best.pt", TRAINER_STATE_FILENAME} <= names
        if "checkpoint_artifacts" in record:
            assert record["checkpoint_files"] == record["checkpoint_artifacts"]
        for entry in files.values():
            assert len(entry["sha256"]) == 64
            assert int(entry["bytes"]) > 0
            assert entry["sha256"] == hash_file_sha256(Path(entry["path"]))
        artifacts = {Path(path).name for path in record["artifact_paths"]}
        assert {"indexer.pt", "indexer_best.pt", TRAINER_STATE_FILENAME} <= artifacts
        assert record["resumed_from_sha256"] == parent_sha
        assert record["strict_resume"] is False

    state = load_trainer_state(run_dir / TRAINER_STATE_FILENAME)
    paired = {Path(entry["path"]).name: entry["sha256"] for entry in manifest["checkpoint_files"]}
    assert state["indexer_sha256"] == paired["indexer.pt"]
    assert state["indexer_sha256"] == hash_file_sha256(run_dir / "indexer.pt")
    assert "trainer_state_path" in disk_summary
    assert Path(disk_summary["trainer_state_path"]).name == TRAINER_STATE_FILENAME
