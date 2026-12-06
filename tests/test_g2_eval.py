"""Unit tests for the G2 recall-specialization arm ablation CLI (`hhsa.eval.eval_g2_ablation`)."""

from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval import eval_g2_ablation
from hhsa.recall_grid.io import write_dataset
from hhsa.training.recall_distillation import compute_recall_diagnostics


@pytest.fixture()
def work_root() -> Iterator[Path]:
    """Workspace-local scratch root (pytest's platform tmp dir is not sandbox-writable here)."""
    base = Path(__file__).resolve().parent.parent / ".pytest_g2_eval_tmp"
    base.mkdir(parents=True, exist_ok=True)
    case_dir = base / f"case_{uuid.uuid4().hex[:12]}"
    case_dir.mkdir()
    try:
        yield case_dir
    finally:
        shutil.rmtree(case_dir, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


def test_cli_defaults_and_required_arguments(work_root: Path) -> None:
    parser = eval_g2_ablation.build_arg_parser()
    args = parser.parse_args(
        [
            "--model-root",
            str(work_root),
            "--arm",
            "arm_A=runs/a/indexer.pt",
            "--out",
            str(work_root / "report.json"),
        ]
    )
    assert args.host is None
    assert args.model_repo == "Qwen/Qwen3-0.6B-Base"
    assert args.model_rev == "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
    assert args.eval_dir == Path("data/eval_corpus_v1")
    assert args.split == "dev"
    assert args.lengths == "4096,8192,16384"
    assert args.max_docs == 16
    assert args.budget == 512
    assert args.recall_data is None
    assert args.recall_max_items == 32
    assert args.query_chunk == 256
    assert args.arm == ["arm_A=runs/a/indexer.pt"]

    for missing in ("--model-root", "--arm", "--out"):
        argv = [
            "--model-root",
            str(work_root),
            "--arm",
            "arm_A=a.pt",
            "--out",
            str(work_root / "report.json"),
        ]
        index = argv.index(missing)
        del argv[index : index + 2]
        with pytest.raises(SystemExit):
            parser.parse_args(argv)


def test_parse_arm_specs_roundtrip_and_errors() -> None:
    specs = eval_g2_ablation.parse_arm_specs(
        [
            "arm_A=runs/g2/arm_a/indexer.pt",
            r"arm_B=C:\models\arm_b\indexer.pt",
            "arm_C=runs/with=equals/indexer.pt",
        ]
    )
    assert [spec.name for spec in specs] == ["arm_A", "arm_B", "arm_C"]
    assert specs[0].checkpoint == Path("runs/g2/arm_a/indexer.pt")
    assert specs[2].checkpoint == Path("runs/with=equals/indexer.pt")

    bad_specs = [
        [],
        ["arm_A"],
        ["=runs/a/indexer.pt"],
        ["arm_A="],
        ["arm_A=a.pt", "arm_A=b.pt"],
    ]
    for bad in bad_specs:
        with pytest.raises(ValueError):
            eval_g2_ablation.parse_arm_specs(bad)


def test_parse_lengths_order_dedup_and_errors() -> None:
    assert eval_g2_ablation.parse_lengths("4096,8192,16384") == [4096, 8192, 16384]
    assert eval_g2_ablation.parse_lengths("192, 224,192") == [192, 224]
    for bad in ("", "192,", "192,,224", "0,192", "abc", "-4"):
        with pytest.raises(ValueError):
            eval_g2_ablation.parse_lengths(bad)


def test_recall_diagnostics_recorder_accumulates_helper_scores() -> None:
    scores = torch.tensor(
        [
            [
                [0.0, 3.0, 2.0, -1.0],
                [0.0, 1.0, 2.5, 0.5],
            ]
        ]
    )
    valid = torch.tensor(
        [
            [
                [True, True, True, False],
                [True, True, True, True],
            ]
        ]
    )
    answer = torch.tensor([[False, True, False, False]])
    decoy = torch.tensor([[False, False, False, True]])
    question = torch.ones((1, 2), dtype=torch.bool)

    recorder = eval_g2_ablation._RecallDiagnosticsRecorder(
        block_size=2,
        topk_blocks=2,
        answer_mask=answer,
        decoy_mask=decoy,
        question_mask=question,
    )
    recorder.record_chunk(
        0,
        scores,
        None,
        torch.ones((1, 2, 4), dtype=torch.bool),
        torch.zeros((1, 2, 4), dtype=torch.bool),
        block_eligible_mask=valid,
        query_positions=torch.tensor([[0, 1]]),
        key_positions=torch.arange(4).unsqueeze(0),
    )

    expected = compute_recall_diagnostics(
        scores, valid, answer, decoy, question, topk_blocks=2
    )
    active = float(expected["active_q_rows"])
    assert active == 2.0
    assert recorder.layer_counts[0] == active
    for metric in eval_g2_ablation.RECALL_METRICS:
        assert recorder.layer_sums[0][metric] == pytest.approx(
            float(expected[metric]) * active
        )


def test_select_eval_docs_balanced_round_robin() -> None:
    docs = [
        {"doc_id": "en0", "domain": "en"},
        {"doc_id": "en1", "domain": "en"},
        {"doc_id": "ja0", "domain": "ja"},
        {"doc_id": "code0", "domain": "code"},
    ]
    selected = eval_g2_ablation.select_eval_docs(docs, max_docs=3)
    assert [doc["doc_id"] for doc in selected] == ["en0", "ja0", "code0"]
    assert len(eval_g2_ablation.select_eval_docs(docs, max_docs=10)) == 4


def _build_tokenizer(texts: list[str]) -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        model_max_length=1024,
    )


def _build_fixture(root: Path) -> dict[str, Path]:
    filler = "The archive contains routine maintenance notes and weather observations. "
    evidence = "The secret launch code for project alpha is 918273."
    decoy = "The secret launch code for project beta is 111222."
    corpus_texts = [
        "First distinct sample. " + filler * 5 + evidence + " " + filler * 3 + decoy,
        "Second unique sample. "
        + filler * 5
        + "The special magic number for key K0 is 424242. "
        + filler * 3,
        "Recall sample document. " + filler + evidence + " " + filler + decoy + " " + filler,
        "Question: what is the value? Answer: the value is listed in the archive. ",
    ]
    tokenizer = _build_tokenizer(corpus_texts)

    model_dir = root / "model_root" / "tiny-qwen3" / "rev1"
    model_dir.mkdir(parents=True)
    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1024,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(7)
    model = Qwen3ForCausalLM(config).eval()
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    eval_dir = root / "corpus"
    eval_dir.mkdir()
    records = []
    for index, text in enumerate(corpus_texts[:2]):
        records.append(
            {
                "doc_id": f"en_{index:04d}",
                "domain": "en",
                "text": text,
                "token_count": len(tokenizer.encode(text, add_special_tokens=False)),
            }
        )
    with (eval_dir / "dev.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    recall_doc = corpus_texts[2]
    evidence_start = recall_doc.index(evidence)
    decoy_start = recall_doc.index(decoy)
    recall_path = root / "recall.jsonl.gz"
    write_dataset(
        recall_path,
        {"format": "hhsa-recall-grid/1", "split": "dev", "seed": 42},
        [
            {
                "L": len(recall_doc),
                "hid": "doc0",
                "doc": recall_doc,
                "items": [
                    {
                        "id": "guid-b0-r0",
                        "type": "guid",
                        "q": "What is the secret launch code for project alpha?",
                        "want": "918273",
                        "bin": 0,
                        "evidence_spans": [[evidence_start, evidence_start + len(evidence)]],
                        "decoy_spans": [[decoy_start, decoy_start + len(decoy)]],
                    }
                ],
            }
        ],
    )

    arm_dir = root / "arms"
    arm_dir.mkdir()
    arm_paths: dict[str, Path] = {}
    for index, name in enumerate(("arm_A", "arm_B")):
        torch.manual_seed(100 + index)
        bank = IndexerBank(
            hidden_size=64,
            num_layers=2,
            config=IndexerConfig(
                num_q_heads=4, num_k_heads=1, head_dim=16, block_size=4
            ),
            sparse_layers=[0, 1],
        )
        path = arm_dir / f"{name}.pt"
        bank.save_checkpoint(path, metadata={"arm": name, "seed": 42})
        arm_paths[name] = path

    return {
        "model_root": root / "model_root",
        "eval_dir": eval_dir,
        "recall_path": recall_path,
        "arm_A": arm_paths["arm_A"],
        "arm_B": arm_paths["arm_B"],
        "out": root / "report.json",
    }


def test_end_to_end_cpu_ablation(work_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _build_fixture(work_root)
    monkeypatch.setattr(
        eval_g2_ablation, "get_device", lambda prefer=None: torch.device("cpu")
    )
    report = eval_g2_ablation.main(
        [
            "--model-root",
            str(fixture["model_root"]),
            "--model-repo",
            "tiny-qwen3",
            "--model-rev",
            "rev1",
            "--arm",
            f"arm_A={fixture['arm_A']}",
            "--arm",
            f"arm_B={fixture['arm_B']}",
            "--eval-dir",
            str(fixture["eval_dir"]),
            "--split",
            "dev",
            "--lengths",
            "192,224",
            "--max-docs",
            "2",
            "--budget",
            "16",
            "--recall-data",
            str(fixture["recall_path"]),
            "--recall-max-items",
            "1",
            "--query-chunk",
            "32",
            "--out",
            str(fixture["out"]),
        ]
    )

    assert report["schema"] == "hhsa.g2-ablation/1"
    assert report["environment"]["device"] == "cpu"
    config = report["config"]
    assert config["reference_arm"] == "arm_A"
    assert config["lengths"] == [192, 224]
    assert config["budget"] == 16
    assert config["retrieval_depths"] == [0.1, 0.3, 0.5, 0.7, 0.9]
    assert config["retrieval_seeds"] == [42, 43, 44]
    assert config["retrieval_batch_size"] == 1
    assert set(report["arms"]) == {"arm_A", "arm_B"}

    # Dense controls are shared and use exactly the same documents for every arm.
    dense_192 = report["dense_by_length"]["192"]
    assert dense_192["status"] == "ok"
    assert dense_192["num_docs"] == 2
    dense_doc_nlls = [entry["nll"] for entry in dense_192["per_doc"]]
    assert dense_doc_nlls[0] != dense_doc_nlls[1]

    for arm_name in ("arm_A", "arm_B"):
        arm = report["arms"][arm_name]
        assert arm["block_size"] == 4
        assert arm["sparse_layers"] == [0, 1]
        for seq_len in ("192", "224"):
            entry = arm["by_length"][seq_len]
            assert entry["status"] == "ok"
            assert entry["num_docs"] == 2
            assert entry["doc_ids"] == [
                e["doc_id"] for e in report["dense_by_length"][seq_len]["per_doc"]
            ]
            assert entry["dense"] == {
                "token_weighted_nll": report["dense_by_length"][seq_len]["token_weighted_nll"],
                "ppl": report["dense_by_length"][seq_len]["ppl"],
                "doc_mean_nll": report["dense_by_length"][seq_len]["doc_mean_nll"],
            }
            assert entry["sparse"]["status"] == "ok"
            assert entry["sparse"]["num_docs"] == 2
            assert entry["sparse"]["ppl"] is not None

            delta = entry["delta_nll_vs_dense"]
            assert delta is not None
            assert len(delta["ci_95"]) == 2
            assert delta["ci_95"][0] <= delta["mean"] <= delta["ci_95"][1]
            assert delta["mean"] != 0.0  # the sparse backend must actually change attention

            retrieval = entry["retrieval"]
            assert retrieval["status"] == "ok"
            assert retrieval["context_len"] == int(seq_len)
            assert retrieval["num_trials"] == 15
            assert set(retrieval["by_depth"]) == {"0.1", "0.3", "0.5", "0.7", "0.9"}
            assert retrieval["retrieval_em"] is not None
            assert 0.0 <= retrieval["retrieval_em"] <= 1.0

        assert arm["recall_diagnostics"]["status"] == "ok"
        assert arm["recall_diagnostics"]["num_items_used"] == 1
        assert set(arm["recall_diagnostics"]["layers"]) == {"0", "1"}
        means = arm["recall_diagnostics"]["mean"]
        assert means is not None
        assert means["evidence_block_recall"] == means["answer_block_recall"]
        for key in ("answer_block_recall", "all_evidence_recall", "decoy_capture_rate"):
            assert 0.0 <= means[key] <= 1.0
        assert means["worst_gold_rank"] >= 1.0
        assert arm["recall_diagnostics"]["num_layers_scored"] == 2
        assert arm["recall_diagnostics"]["active_question_layer_rows"] > 0

    assert report["arms"]["arm_A"]["by_length"]["192"]["delta_nll_vs_reference"] is None
    assert report["arms"]["arm_B"]["by_length"]["192"]["delta_nll_vs_reference"] is not None
    assert report["arms"]["arm_B"]["by_length"]["224"]["delta_nll_vs_reference"] is not None

    assert fixture["out"].is_file()
    on_disk = json.loads(fixture["out"].read_text(encoding="utf-8"))
    assert on_disk["config"]["reference_arm"] == "arm_A"
    assert on_disk["arms"]["arm_B"]["recall_diagnostics"]["mean"] is not None
