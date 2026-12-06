"""CPU tests for the Wave 1 controlled quality-parity harness (`hhsa.eval.wave1_quality_check`).

Acceptance mapping
------------------
(a) ``p5_fast_fp32`` matches ``p5_legacy_fp32`` on per-document NLL (``|delta| <= 1e-5``) and on
    every greedy Passkey token sequence.
(b) ``p5_fast_bf16`` runs without dtype errors, reports a finite NLL, and halves the Indexer
    parameter bytes (and Indexer KV bytes/token) versus ``p5_fast_fp32``.
(c) ``p5_fast_hybrid_fp32`` matches ``dense`` on Prefill NLL (``|delta| <= 1e-5``) while the
    generation steps keep running the sparse Decode path (proved by the dispatch counters).
(d) The CLI parser, the pre-registered parity predicates, and the incremental (per-arm) atomic
    JSON flush all behave.

Everything runs on a real tiny ``Qwen3ForCausalLM`` in FP32 on CPU. Documents are tokenized by
a deterministic stub tokenizer, and the end-to-end CLI test saves a tiny WordLevel
``PreTrainedTokenizerFast`` next to a saved model, so the tests need neither network access nor
downloaded weights. Scratch directories are workspace-local and are always removed (no
``tmp_path`` fixtures).
"""

from __future__ import annotations

import json
import math
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any, Iterator, Sequence

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

import hhsa.eval.wave1_quality_check as wqc
from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.utils.device import set_seed

VOCAB = 64
TINY_LAYERS = 4
TINY_HIDDEN = 64
TINY_HEADS = 4
TINY_KV_HEADS = 2
TINY_HEAD_DIM = 16
BLOCK_SIZE = 4
TOKEN_BUDGET = 8
CANDIDATE_BUDGET = 16
GROUP_SIZE = 4
# Layer 0 is the only group leader for 4 layers / group_size 4, so layer 2 is a valid follower.
REUSE_LAYERS = (2,)
# Long enough for a S-NIAH prompt (needle + question + answer reserve) at the same length.
DOC_LENGTH = 96
MAX_NEW_TOKENS = 4
DEPTHS = (0.2, 0.8)
RETRIEVAL_SEEDS = (42,)
BOOTSTRAP = 200
CHARS_PER_TOKEN = 4

DOC_TEXTS = tuple(
    f"doc {index} " + "".join(f"w{index}{(index * 7 + offset) % 97:02d} " for offset in range(80))
    for index in range(3)
)


# ---------------------------------------------------------------------------
# Fixtures and tiny-model builders (workspace-local scratch dirs, no tmp_path)
# ---------------------------------------------------------------------------


@pytest.fixture()
def scratch_dir() -> Iterator[Path]:
    """Workspace-local scratch directory, removed even when a test fails."""
    with TemporaryDirectory(
        dir=Path(__file__).resolve().parents[1], prefix=".pytest_wave1_qc_"
    ) as root:
        yield Path(root)


class StubTokenizer:
    """Deterministic offline tokenizer: one token id per ``chars_per_token`` characters."""

    eos_token_id = 0
    pad_token_id = 0

    def __init__(self, vocab: int = VOCAB, chars_per_token: int = CHARS_PER_TOKEN) -> None:
        self.vocab = int(vocab)
        self.chars_per_token = int(chars_per_token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        units = len(str(text)) // self.chars_per_token
        return [(index * 31 + 7) % (self.vocab - 1) + 1 for index in range(units)]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        tokens = [int(token) for token in token_ids]
        if skip_special_tokens:
            tokens = [token for token in tokens if token != self.eos_token_id]
        return " ".join(str(token) for token in tokens)


def _tiny_model(seed: int = 42) -> Qwen3ForCausalLM:
    set_seed(seed)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=TINY_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=TINY_LAYERS,
        num_attention_heads=TINY_HEADS,
        num_key_value_heads=TINY_KV_HEADS,
        head_dim=TINY_HEAD_DIM,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).to(dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _tiny_bank(model: Qwen3ForCausalLM, *, seed: int = 11) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    config = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=10000.0,
        block_size=BLOCK_SIZE,
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(spec, config, sparse_layers=list(range(TINY_LAYERS)))
    bank.eval().to(dtype=torch.float32)
    return bank


def _write_corpus(scratch: Path) -> Path:
    """Write a tiny frozen-corpus-shaped ``dev.jsonl`` and return the corpus directory."""
    corpus = scratch / "eval_corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    with (corpus / "dev.jsonl").open("w", encoding="utf-8") as handle:
        for index, text in enumerate(DOC_TEXTS):
            handle.write(
                json.dumps(
                    {"doc_id": f"en_{index:04d}", "domain": "en", "text": text},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return corpus


def _run(
    scratch: Path,
    *,
    arms: Sequence[str] | None = None,
    lengths: Sequence[int] = (DOC_LENGTH,),
    skip_retrieval: bool = False,
    max_new_tokens: int = MAX_NEW_TOKENS,
    on_arm_complete: Any = None,
    model: Qwen3ForCausalLM | None = None,
    bank: IndexerBank | None = None,
    out_name: str = "report.json",
) -> dict[str, Any]:
    """Run the harness on the tiny model with a workspace-local corpus and artifact."""
    model = model if model is not None else _tiny_model()
    bank = bank if bank is not None else _tiny_bank(model)
    corpus = _write_corpus(scratch)
    return wqc.run_quality_check(
        out=scratch / out_name,
        eval_dir=corpus,
        split="dev",
        lengths=list(lengths),
        max_docs=len(DOC_TEXTS),
        reuse_layers=REUSE_LAYERS,
        query_chunk=256,
        seed=7,
        skip_retrieval=skip_retrieval,
        arms=arms,
        depths=DEPTHS,
        retrieval_seeds=RETRIEVAL_SEEDS,
        max_new_tokens=max_new_tokens,
        bootstrap_resamples=BOOTSTRAP,
        token_budget=TOKEN_BUDGET,
        candidate_budget=CANDIDATE_BUDGET,
        group_size=GROUP_SIZE,
        mandatory_sink_blocks=1,
        dtype=torch.float32,
        device=torch.device("cpu"),
        model=model,
        tokenizer=StubTokenizer(),
        indexer_bank=bank,
        on_arm_complete=on_arm_complete,
    )


def _row(report: dict[str, Any], arm: str, length: int = DOC_LENGTH) -> dict[str, Any]:
    return report["arms"][arm]["by_length"][str(length)]


# ---------------------------------------------------------------------------
# (a) B1 fast runtime is numerically identical to the legacy general path
# ---------------------------------------------------------------------------


def test_fast_fp32_matches_legacy_fp32_nll_and_greedy_passkey(scratch_dir: Path) -> None:
    report = _run(scratch_dir, arms=("dense", "p5_legacy_fp32", "p5_fast_fp32"))
    legacy = _row(report, "p5_legacy_fp32")
    fast = _row(report, "p5_fast_fp32")

    assert legacy["status"] == fast["status"] == "measured"
    assert legacy["num_docs"] == fast["num_docs"] == len(DOC_TEXTS)
    assert abs(fast["token_weighted_nll"] - legacy["token_weighted_nll"]) <= 1e-5
    assert fast["delta_nll_vs_legacy_p5"]["mean"] == pytest.approx(0.0, abs=1e-5)
    assert fast["delta_nll_vs_legacy_p5"]["token_weighted"] == pytest.approx(0.0, abs=1e-5)
    assert fast["parity_flags"]["nll_matches_legacy_p5"] is True
    assert report["summary"]["p5_fast_fp32"]["parity_flags"]["nll_matches_legacy_p5"] is True

    legacy_trials = legacy["retrieval"]["trials"]
    fast_trials = fast["retrieval"]["trials"]
    assert legacy_trials and len(fast_trials) == len(legacy_trials)
    assert [trial["predicted_ids"] for trial in fast_trials] == [
        trial["predicted_ids"] for trial in legacy_trials
    ]
    assert [trial["exact_match"] for trial in fast_trials] == [
        trial["exact_match"] for trial in legacy_trials
    ]
    assert fast["retrieval"]["delta_em_vs_legacy_p5"]["mean"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# (b) J3 BF16 Indexer: no dtype errors, finite NLL, halved bytes
# ---------------------------------------------------------------------------


def test_fast_bf16_runs_finite_and_halves_indexer_bytes(scratch_dir: Path) -> None:
    report = _run(scratch_dir, arms=("p5_fast_fp32", "p5_fast_bf16"))
    fp32 = _row(report, "p5_fast_fp32")
    bf16 = _row(report, "p5_fast_bf16")

    assert math.isfinite(bf16["token_weighted_nll"])
    assert math.isfinite(bf16["doc_mean_nll"])
    assert bf16["ppl"] is not None and bf16["ppl"] > 0.0
    assert all(math.isfinite(doc["nll"]) for doc in bf16["documents"])
    assert bf16["indexer_param_count"] == fp32["indexer_param_count"] > 0
    assert bf16["indexer_param_bytes"] * 2 == fp32["indexer_param_bytes"]
    assert bf16["indexer_kv_bytes_per_token"] * 2 == pytest.approx(
        fp32["indexer_kv_bytes_per_token"]
    )
    # Dense/BF16 generation still produces usable (finite) logits: every trial has tokens.
    assert bf16["retrieval"]["status"] == "measured"
    assert bf16["retrieval"]["num_trials"] == len(DEPTHS) * len(RETRIEVAL_SEEDS)
    assert all(trial["predicted_ids"] for trial in bf16["retrieval"]["trials"])

    # Without a dense/legacy reference arm the parity flags must stay null (never a free pass).
    assert bf16["parity_flags"]["nll_within_dense_tolerance"] is None
    assert bf16["parity_flags"]["em_within_dense_tolerance"] is None
    assert report["summary"]["p5_fast_bf16"]["quality_parity"] is None


# ---------------------------------------------------------------------------
# (c) K-1 hybrid Prefill equals dense Prefill, Decode stays sparse
# ---------------------------------------------------------------------------


def test_hybrid_fp32_matches_dense_prefill_and_decodes_sparsely(scratch_dir: Path) -> None:
    report = _run(scratch_dir, arms=("dense", "p5_fast_hybrid_fp32"))
    dense = _row(report, "dense")
    hybrid = _row(report, "p5_fast_hybrid_fp32")

    assert abs(hybrid["token_weighted_nll"] - dense["token_weighted_nll"]) <= 1e-5
    assert hybrid["delta_nll_vs_dense"]["mean"] == pytest.approx(0.0, abs=1e-5)
    assert hybrid["delta_nll_vs_dense"]["token_weighted"] == pytest.approx(0.0, abs=1e-5)
    assert hybrid["parity_flags"]["nll_within_dense_tolerance"] is True

    # Dense Prefill: exactly one Dense SDPA substitution per layer per evaluated document.
    nll_runtime = hybrid["runtime"]["nll"]
    assert nll_runtime["dense_prefill_calls"] == TINY_LAYERS * hybrid["num_docs"]
    assert nll_runtime["sparse_fast_calls"] == 0
    assert nll_runtime["general_forward_calls"] == 0
    # The unmodified Dense arm never runs the Phase 5 backend at all.
    assert dense["runtime"]["nll"] is None

    retrieval = hybrid["retrieval"]
    assert retrieval["status"] == "measured"
    # The EM comparison is reported, and flagged unidentifiable exactly when Dense solves nothing.
    assert retrieval["delta_em_vs_dense"]["n_trials"] == retrieval["num_trials"]
    assert retrieval["identifiable"] == bool(dense["retrieval"]["exact_matches"] > 0)
    assert report["summary"]["p5_fast_hybrid_fp32"]["retrieval_identifiable"] == bool(
        dense["retrieval"]["exact_matches"] > 0
    )
    num_trials = retrieval["num_trials"]
    prefill = retrieval["runtime"]["prefill"]
    decode = retrieval["runtime"]["decode"]
    assert prefill["dense_prefill_calls"] == TINY_LAYERS * num_trials
    assert prefill["sparse_fast_calls"] == 0
    # Sparse Decode: no Dense substitution after the Prefill, every Decode call is sparse fast.
    assert decode["dense_prefill_calls"] == 0
    assert decode["sparse_fast_calls"] == decode["indexer_attention_calls"] > 0
    assert retrieval["decode_forwards_total"] >= 1
    assert decode["indexer_attention_calls"] == TINY_LAYERS * retrieval["decode_forwards_total"]
    if not retrieval["identifiable"]:
        assert hybrid["parity_flags"]["em_within_dense_tolerance"] is None
        assert report["summary"]["p5_fast_hybrid_fp32"]["quality_parity"] is None


def test_decode_forward_that_emits_eos_is_counted() -> None:
    model = _tiny_model()
    forward_lengths: list[int] = []

    def force_eos_after_one_token(_head, _args, logits):
        logits.fill_(-torch.inf)
        logits[..., 3 if not forward_lengths else 0] = 0
        forward_lengths.append(int(logits.shape[1]))
        return logits

    with model.lm_head.register_forward_hook(force_eos_after_one_token):
        ids, runtime = wqc.greedy_generate(
            model,
            [5, 4, 3, 2],
            max_new_tokens=4,
            stop_ids=[0],
            device=torch.device("cpu"),
            backend=None,
        )

    assert ids == [3]
    assert len(forward_lengths) == 2
    assert runtime["decode_forwards"] == 1


def test_hybrid_bf16_keeps_dense_prefill_and_finite_decode(scratch_dir: Path) -> None:
    report = _run(scratch_dir, arms=("dense", "p5_fast_hybrid_bf16"))
    row = _row(report, "p5_fast_hybrid_bf16")
    dense = _row(report, "dense")
    assert math.isfinite(row["token_weighted_nll"])
    assert abs(row["token_weighted_nll"] - dense["token_weighted_nll"]) <= 1e-5
    assert row["retrieval"]["runtime"]["decode"]["dense_prefill_calls"] == 0
    assert row["retrieval"]["runtime"]["decode"]["sparse_fast_calls"] > 0


def test_hybrid_prefill_is_used_even_with_small_query_chunk(scratch_dir: Path) -> None:
    """The hybrid Prefill must be one Dense SDPA call per layer regardless of chunking."""
    model = _tiny_model()
    bank = _tiny_bank(model)
    corpus = _write_corpus(scratch_dir)
    report = wqc.run_quality_check(
        out=scratch_dir / "chunked.json",
        eval_dir=corpus,
        lengths=[DOC_LENGTH],
        max_docs=len(DOC_TEXTS),
        reuse_layers=REUSE_LAYERS,
        query_chunk=7,
        seed=7,
        skip_retrieval=True,
        arms=("dense", "p5_fast_hybrid_fp32"),
        token_budget=TOKEN_BUDGET,
        candidate_budget=CANDIDATE_BUDGET,
        group_size=GROUP_SIZE,
        bootstrap_resamples=BOOTSTRAP,
        dtype=torch.float32,
        device=torch.device("cpu"),
        model=model,
        tokenizer=StubTokenizer(),
        indexer_bank=bank,
    )
    row = _row(report, "p5_fast_hybrid_fp32")
    assert row["runtime"]["nll"]["dense_prefill_calls"] == TINY_LAYERS * len(DOC_TEXTS)
    assert abs(row["token_weighted_nll"] - _row(report, "dense")["token_weighted_nll"]) <= 1e-5


# ---------------------------------------------------------------------------
# (d) CLI parser, parity predicates, and incremental JSON flushing
# ---------------------------------------------------------------------------


def test_parser_defaults_and_required_out() -> None:
    parser = wqc.build_parser()
    defaults = parser.parse_args(["--out", "x.json"])
    assert defaults.out == Path("x.json")
    assert defaults.model_root is None
    assert defaults.checkpoint is None
    assert defaults.eval_dir == Path("data/eval_corpus_v1")
    assert defaults.split == "dev"
    assert defaults.lengths == "4096,8192,16384"
    assert wqc.parse_lengths(defaults.lengths) == [4096, 8192, 16384]
    assert defaults.max_docs == 16
    assert wqc.parse_reuse_layers(defaults.reuse_layers) == [
        1,
        5,
        7,
        9,
        10,
        13,
        14,
        15,
        17,
        19,
        21,
        22,
        23,
        27,
    ]
    assert tuple(wqc.parse_reuse_layers(defaults.reuse_layers)) == wqc.DEFAULT_REUSE_LAYERS
    assert defaults.query_chunk == 256
    assert defaults.seed == 42
    assert defaults.skip_retrieval is False
    assert defaults.token_budget == 512
    assert defaults.candidate_budget == 2048
    assert defaults.group_size == 4
    assert defaults.dtype == "auto"

    with pytest.raises(SystemExit):
        parser.parse_args([])  # --out is required


def test_main_rejects_invalid_arguments(
    scratch_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = str(scratch_dir / "report.json")
    weights = scratch_dir / "weights"
    weights.mkdir()
    checkpoint = scratch_dir / "indexer.pt"
    checkpoint.write_bytes(b"not really a checkpoint")
    corpus = _write_corpus(scratch_dir)
    base = [
        "--out", out, "--model-root", str(weights), "--checkpoint", str(checkpoint),
        "--eval-dir", str(corpus),
    ]
    invalid = (
        (["--out", out, "--checkpoint", str(checkpoint)], "--model-root is required"),
        (["--out", out, "--model-root", str(weights)], "--checkpoint is required"),
        (base + ["--lengths", "0"], "length must be >= 2"),
        (base + ["--lengths", "4096,eight"], "invalid --lengths"),
        (base + ["--max-docs", "0"], "--max-docs must be >= 1"),
        (base + ["--query-chunk", "0"], "--query-chunk must be >= 1"),
        (base + ["--seed", "-1"], "--seed must be non-negative"),
        (base + ["--candidate-budget", "8", "--token-budget", "16"], "--candidate-budget must be"),
        (base + ["--reuse-layers", ""], "--reuse-layers must list"),
        (base + ["--reuse-layers", "1,x"], "invalid --reuse-layers"),
        (base + ["--split", "train"], "argument --split: invalid choice"),
        (base + ["--dtype", "float16"], "argument --dtype: invalid choice"),
        (base + ["--eval-dir", str(scratch_dir / "missing_corpus")], "--eval-dir has no dev.jsonl"),
    )
    for argv, error in invalid:
        with pytest.raises(SystemExit) as excinfo:
            wqc.main(argv)
        assert excinfo.value.code == 2
        assert error in capsys.readouterr().err


def test_parse_helpers_validate_and_dedupe() -> None:
    assert wqc.parse_lengths("64, 32,64") == [64, 32]
    assert wqc.parse_lengths([64, 32, 64]) == [64, 32]
    assert wqc.parse_lengths(None) == list(wqc.DEFAULT_LENGTHS)
    for bad in ("", "  ", "1", "-4", "32,oops"):
        with pytest.raises(ValueError):
            wqc.parse_lengths(bad)

    assert wqc.parse_reuse_layers("1, 5,1") == [1, 5]
    assert wqc.parse_reuse_layers([3, 1, 3]) == [3, 1]
    assert wqc.parse_reuse_layers("") == []
    assert wqc.parse_reuse_layers(None) == list(wqc.DEFAULT_REUSE_LAYERS)
    with pytest.raises(ValueError):
        wqc.parse_reuse_layers("-1,5")
    with pytest.raises(ValueError):
        wqc.parse_reuse_layers("1,x")


def test_parity_predicates_apply_the_preregistered_thresholds() -> None:
    assert wqc.nll_within_dense_tolerance({"mean": 0.03, "token_weighted": 0.029}) is True
    assert wqc.nll_within_dense_tolerance({"mean": -0.5, "token_weighted": -0.5}) is True
    assert wqc.nll_within_dense_tolerance({"mean": 0.0301, "token_weighted": 0.0}) is False
    assert wqc.nll_within_dense_tolerance({"mean": None, "token_weighted": None}) is None
    assert wqc.nll_within_dense_tolerance(None) is None

    assert wqc.nll_matches_legacy_p5({"mean": 0.001, "token_weighted": -0.001}) is True
    assert wqc.nll_matches_legacy_p5({"mean": 0.0011, "token_weighted": 0.0}) is False
    assert wqc.nll_matches_legacy_p5({"mean": -0.002, "token_weighted": 0.0}) is False

    assert wqc.em_within_dense_tolerance({"mean": -0.02}) is True
    assert wqc.em_within_dense_tolerance({"mean": -0.0201}) is False
    assert wqc.em_within_dense_tolerance({"mean": 0.1}) is True
    assert wqc.em_within_dense_tolerance(None) is None


def test_indexer_param_bytes_and_perplexity_guards() -> None:
    model = _tiny_model()
    bank = _tiny_bank(model)
    fp32_bytes = wqc.indexer_param_bytes(bank)
    fp32_kv = wqc.indexer_kv_bytes_per_token(bank)
    bank.to(dtype=torch.bfloat16)
    bf16_bytes = wqc.indexer_param_bytes(bank)
    bf16_kv = wqc.indexer_kv_bytes_per_token(bank)
    assert fp32_bytes > 0
    assert bf16_bytes * 2 == fp32_bytes
    assert bf16_kv * 2 == pytest.approx(fp32_kv)
    assert fp32_kv > 0.0

    assert wqc.perplexity(0.0) == pytest.approx(1.0)
    assert wqc.perplexity(1.0) == pytest.approx(math.e)
    assert wqc.perplexity(1e6) is None
    assert wqc.perplexity(float("nan")) is None


def test_report_records_controlled_conditions(scratch_dir: Path) -> None:
    report = _run(scratch_dir)
    assert report["status"] == "complete"
    assert report["completed_arms"] == list(wqc.ARM_ORDER)
    assert report["pending_arms"] == []
    assert report["schema"] == "wave1_quality_check/1"
    assert report["eval_corpus"]["skipped_lengths"] == []
    document_set = report["eval_corpus"]["document_sets"][str(DOC_LENGTH)]
    assert document_set["num_docs"] == len(DOC_TEXTS)
    assert document_set["eval_tokens"] == len(DOC_TEXTS) * (DOC_LENGTH - 1)
    assert len(document_set["fingerprint_sha256"]) == 64
    assert report["passkey"]["status"] == "built"
    assert len(report["passkey"]["fingerprints_sha256"][str(DOC_LENGTH)]) == 64
    assert report["passkey"]["trials_per_length"][str(DOC_LENGTH)] == len(DEPTHS) * len(
        RETRIEVAL_SEEDS
    )
    assert report["parity_thresholds"]["nll_matches_legacy_p5"] == 0.001
    assert report["parity_thresholds"]["max_delta_nll_vs_dense"] == 0.03
    assert report["parity_thresholds"]["min_delta_em_vs_dense"] == -0.02

    # Every arm scored exactly the same documents, in the same order (paired comparison).
    reference_ids = [doc["doc_id"] for doc in _row(report, "dense")["documents"]]
    for arm in report["completed_arms"]:
        assert [doc["doc_id"] for doc in _row(report, arm)["documents"]] == reference_ids
        assert [t["trial_key"] for t in _row(report, arm)["retrieval"]["trials"]] == [
            t["trial_key"] for t in _row(report, "dense")["retrieval"]["trials"]
        ]


def test_multi_length_runs_skip_unreachable_lengths(scratch_dir: Path) -> None:
    report = _run(
        scratch_dir,
        arms=("dense", "p5_fast_fp32"),
        lengths=(64, DOC_LENGTH, 4096),
        skip_retrieval=True,
    )
    assert report["eval_corpus"]["requested_lengths"] == [64, DOC_LENGTH, 4096]
    assert report["eval_corpus"]["evaluated_lengths"] == [64, DOC_LENGTH]
    assert report["eval_corpus"]["skipped_lengths"] == [4096]
    for arm in ("dense", "p5_fast_fp32"):
        assert set(report["arms"][arm]["by_length"]) == {"64", str(DOC_LENGTH)}
    summary = report["summary"]["p5_fast_fp32"]
    assert summary["lengths_measured"] == ["64", str(DOC_LENGTH)]
    # The fast arm is still exactly the accepted Phase 5 path at every measured length.
    assert summary["parity_flags"] == {
        "nll_within_dense_tolerance": True,
        "nll_matches_legacy_p5": None,
        "em_within_dense_tolerance": None,
    }
    assert summary["quality_parity"] is None
    for length_key in ("64", str(DOC_LENGTH)):
        row = report["arms"]["p5_fast_fp32"]["by_length"][length_key]
        assert row["delta_nll_vs_legacy_p5"] is None  # legacy arm not requested
        assert row["parity_flags"]["nll_matches_legacy_p5"] is None


def test_skip_retrieval_leaves_em_flags_unmeasured(scratch_dir: Path) -> None:
    report = _run(
        scratch_dir, arms=("dense", "p5_fast_fp32"), skip_retrieval=True
    )
    row = _row(report, "p5_fast_fp32")
    assert row["retrieval"]["status"] == "skipped"
    assert row["retrieval"]["em"] is None
    assert row["retrieval"]["trials"] == []
    assert row["parity_flags"]["em_within_dense_tolerance"] is None
    assert row["parity_flags"]["nll_within_dense_tolerance"] is True
    assert report["summary"]["p5_fast_fp32"]["quality_parity"] is None


def test_dense_only_run_does_not_require_an_indexer(scratch_dir: Path) -> None:
    report = wqc.run_quality_check(
        out=scratch_dir / "dense.json",
        eval_dir=_write_corpus(scratch_dir),
        lengths=(DOC_LENGTH,),
        arms=("dense",),
        skip_retrieval=True,
        device=torch.device("cpu"),
        model=_tiny_model(),
        tokenizer=StubTokenizer(),
    )
    assert report["status"] == "complete"
    assert report["checkpoint"] is report["phase5"] is None
    assert _row(report, "dense")["indexer_param_bytes"] == 0
    assert math.isfinite(_row(report, "dense")["token_weighted_nll"])


def test_json_is_flushed_after_each_completed_arm(scratch_dir: Path) -> None:
    snapshots: list[dict[str, Any]] = []

    def hook(path: Path) -> None:
        snapshots.append(json.loads(path.read_text(encoding="utf-8")))

    report = _run(
        scratch_dir,
        arms=("dense", "p5_fast_hybrid_fp32"),
        on_arm_complete=hook,
    )
    assert len(snapshots) == 2
    assert snapshots[0]["status"] == "running"
    assert snapshots[0]["completed_arms"] == ["dense"]
    assert snapshots[0]["pending_arms"] == ["p5_fast_hybrid_fp32"]
    assert "p5_fast_hybrid_fp32" not in snapshots[0]["arms"]
    assert "dense" in snapshots[0]["arms"]
    assert snapshots[1]["completed_arms"] == ["dense", "p5_fast_hybrid_fp32"]
    assert snapshots[1]["pending_arms"] == []

    on_disk = json.loads((scratch_dir / "report.json").read_text(encoding="utf-8"))
    assert on_disk["status"] == "complete"
    assert on_disk == report


def test_failed_arm_keeps_previous_arm_on_disk(
    scratch_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = wqc.evaluate_arm
    calls = {"count": 0}

    def flaky(**kwargs: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("synthetic arm failure")
        return original(**kwargs)

    monkeypatch.setattr(wqc, "evaluate_arm", flaky)

    with pytest.raises(RuntimeError, match="synthetic arm failure"):
        _run(scratch_dir, arms=("dense", "p5_fast_fp32"), out_name="failed.json")

    on_disk = json.loads((scratch_dir / "failed.json").read_text(encoding="utf-8"))
    assert on_disk["status"] == "failed"
    assert "synthetic arm failure" in on_disk["failure_reason"]
    assert on_disk["completed_arms"] == ["dense"]
    assert "dense" in on_disk["arms"]
    assert "p5_fast_fp32" not in on_disk["arms"]


def test_main_runs_end_to_end_on_a_saved_tiny_checkout(scratch_dir: Path) -> None:
    """`python -m hhsa.eval.wave1_quality_check` wiring: from_pretrained + checkpoint load."""
    model_dir = scratch_dir / "model"
    vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2}
    for index in range(VOCAB - 3):
        vocab[f"w{index}"] = len(vocab)
    word_level = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    word_level.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=word_level,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
    ).save_pretrained(model_dir)
    model = _tiny_model()
    model.save_pretrained(model_dir)

    checkpoint = scratch_dir / "indexer.pt"
    _tiny_bank(model).save_checkpoint(checkpoint, metadata={"kind": "unit_test"})
    corpus = scratch_dir / "corpus"
    corpus.mkdir()
    with (corpus / "dev.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(len(DOC_TEXTS)):
            words = " ".join(f"w{(index * 7 + offset) % (VOCAB - 3)}" for offset in range(80))
            handle.write(
                json.dumps({"doc_id": f"en_{index:04d}", "domain": "en", "text": words}) + "\n"
            )
    out = scratch_dir / "cli.json"

    code = wqc.main(
        [
            "--model-root",
            str(model_dir),
            "--checkpoint",
            str(checkpoint),
            "--eval-dir",
            str(corpus),
            "--lengths",
            "32",
            "--max-docs",
            "3",
            "--reuse-layers",
            "2",
            "--query-chunk",
            "16",
            "--skip-retrieval",
            "--bootstrap",
            "50",
            "--dtype",
            "float32",
            "--device",
            "cpu",
            "--out",
            str(out),
        ]
    )

    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["status"] == "complete"
    assert report["completed_arms"] == list(wqc.ARM_ORDER)
    assert report["checkpoint"]["source"] == "checkpoint"
    assert report["checkpoint"]["sparse_layers"] == list(range(TINY_LAYERS))
    assert len(report["checkpoint"]["sha256"]) == 64
    assert report["checkpoint"]["metadata"]["kind"] == "unit_test"
    assert report["backbone"]["class"] == "Qwen3ForCausalLM"
    assert report["phase5"]["block_size"] == BLOCK_SIZE
    assert "hhsa.eval.wave1_quality_check" in (report["command"] or "")

    legacy = _row(report, "p5_legacy_fp32", 32)
    fast = _row(report, "p5_fast_fp32", 32)
    hybrid = _row(report, "p5_fast_hybrid_fp32", 32)
    assert fast["token_weighted_nll"] == pytest.approx(legacy["token_weighted_nll"], abs=1e-5)
    assert hybrid["token_weighted_nll"] == pytest.approx(
        _row(report, "dense", 32)["token_weighted_nll"], abs=1e-5
    )
    # Each arm really took its own Wave 1 branch (4 layers x 3 documents).
    assert legacy["runtime"]["nll"]["general_forward_calls"] == TINY_LAYERS * 3
    assert fast["runtime"]["nll"]["sparse_fast_calls"] == TINY_LAYERS * 3
    assert hybrid["runtime"]["nll"]["dense_prefill_calls"] == TINY_LAYERS * 3
    assert hybrid["runtime"]["nll"]["sparse_fast_calls"] == 0


def test_rejects_reuse_layer_that_is_a_group_leader(scratch_dir: Path) -> None:
    model = _tiny_model()
    bank = _tiny_bank(model)
    corpus = _write_corpus(scratch_dir)
    with pytest.raises(ValueError, match="leader"):
        wqc.run_quality_check(
            out=scratch_dir / "bad.json",
            eval_dir=corpus,
            lengths=[DOC_LENGTH],
            reuse_layers=(0,),
            skip_retrieval=True,
            arms=("dense", "p5_fast_fp32"),
            token_budget=TOKEN_BUDGET,
            candidate_budget=CANDIDATE_BUDGET,
            group_size=GROUP_SIZE,
            bootstrap_resamples=BOOTSTRAP,
            dtype=torch.float32,
            device=torch.device("cpu"),
            model=model,
            tokenizer=StubTokenizer(),
            indexer_bank=bank,
        )
    with pytest.raises(ValueError, match="outside the host"):
        wqc.run_quality_check(
            out=scratch_dir / "bad2.json",
            eval_dir=corpus,
            lengths=[DOC_LENGTH],
            reuse_layers=(TINY_LAYERS + 3,),
            skip_retrieval=True,
            arms=("dense", "p5_fast_fp32"),
            token_budget=TOKEN_BUDGET,
            candidate_budget=CANDIDATE_BUDGET,
            group_size=GROUP_SIZE,
            bootstrap_resamples=BOOTSTRAP,
            dtype=torch.float32,
            device=torch.device("cpu"),
            model=model,
            tokenizer=StubTokenizer(),
            indexer_bank=bank,
        )
