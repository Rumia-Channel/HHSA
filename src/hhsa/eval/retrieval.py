"""Passkey / Needle-in-a-Haystack retrieval evaluation for Base models (S-NIAH style)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.utils.batch_tuner import probe_optimal_batch_size
from hhsa.utils.device import empty_cache, get_device, parse_batch_size_arg, set_seed, synchronize
from hhsa.utils.run_log import save_json


def build_passkey_prompt_tokens(
    tokenizer: Any,
    haystack_texts: list[str],
    *,
    target_tokens: int,
    depth: float,
    key_id: str,
    magic_number: str,
    reserve_answer_tokens: int = 32,
) -> tuple[list[int], str]:
    """Construct a base-model completion Needle-in-a-Haystack prompt of exact <= target_tokens.

    Returns (prompt_token_ids, expected_magic_number).
    """
    needle_str = f"\nThe special magic number for key {key_id} is {magic_number}.\n"
    question_str = (
        f"\nQuestion: What is the special magic number for key {key_id}?\n"
        f"Answer: The special magic number for key {key_id} is "
    )

    needle_ids = tokenizer.encode(needle_str, add_special_tokens=False)
    question_ids = tokenizer.encode(question_str, add_special_tokens=False)

    max_prompt_len = target_tokens - reserve_answer_tokens
    haystack_budget = max_prompt_len - len(needle_ids) - len(question_ids)
    if haystack_budget < 0:
        raise ValueError(
            f"target_tokens ({target_tokens}) too small for needle+question+reserve"
        )

    filler_ids: list[int] = []
    idx = 0
    while len(filler_ids) < haystack_budget:
        text = haystack_texts[idx % len(haystack_texts)]
        filler_ids.extend(tokenizer.encode(text + "\n", add_special_tokens=False))
        idx += 1
    filler_ids = filler_ids[:haystack_budget]

    insert_at = max(0, min(len(filler_ids), int(round(depth * len(filler_ids)))))
    prompt_ids = filler_ids[:insert_at] + needle_ids + filler_ids[insert_at:] + question_ids
    return prompt_ids, magic_number


def score_retrieval_exact_match(generated_text: str, expected_magic_number: str) -> bool:
    """Return True if the expected magic number appears cleanly at the start / digits of output."""
    cleaned = generated_text.strip()
    if cleaned.startswith(expected_magic_number):
        return True
    # Also handle leading punctuation/whitespace before the digits
    digits = "".join(ch if ch.isdigit() else " " for ch in cleaned).split()
    return bool(digits and digits[0] == expected_magic_number)


@torch.no_grad()
def evaluate_retrieval_length(
    model: torch.nn.Module,
    tokenizer: Any,
    dev_docs: list[dict[str, Any]],
    *,
    context_len: int,
    depths: list[float],
    seeds: list[int],
    max_new_tokens: int,
    device: torch.device,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    """Run deterministic greedy passkey retrieval across depths x seeds for one context length."""
    en_docs = [d["text"] for d in dev_docs if d["domain"] == "en"]
    if not en_docs:
        en_docs = [d["text"] for d in dev_docs]

    prompt_specs: list[tuple[int, float, list[int], str]] = []
    for seed in seeds:
        rng = random.Random(seed + context_len)
        shuffled = list(en_docs)
        rng.shuffle(shuffled)
        for d_idx, depth in enumerate(depths):
            key_id = f"K{seed}_{d_idx}"
            magic_num = f"{rng.randint(100000, 999999)}"
            rotated = shuffled[d_idx:] + shuffled[:d_idx]
            prompt_ids, expected = build_passkey_prompt_tokens(
                tokenizer,
                rotated,
                target_tokens=context_len,
                depth=depth,
                key_id=key_id,
                magic_number=magic_num,
                reserve_answer_tokens=max_new_tokens + 16,
            )
            prompt_specs.append((seed, depth, prompt_ids, expected))

    if not prompt_specs:
        return {
            "context_len": context_len,
            "status": "ok",
            "num_trials": 0,
            "retrieval_em": None,
            "by_depth": {f"{d:.1f}": None for d in depths},
            "trials": [],
        }

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    max_plen = max(len(spec[2]) for spec in prompt_specs)

    def _run_probe_gen(cand_b: int, _qc: int) -> None:
        sample_ids = prompt_specs[0][2]
        p_t = torch.tensor([sample_ids], dtype=torch.long, device=device).expand(cand_b, -1).contiguous()
        m_t = torch.ones_like(p_t, dtype=torch.long)
        _ = model.generate(
            input_ids=p_t,
            attention_mask=m_t,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=pad_id,
            use_cache=True,
        )

    probe = probe_optimal_batch_size(
        device=device,
        mode="retrieval",
        seq_len=max_plen,
        probe_fn=_run_probe_gen,
        requested_batch_size=batch_size,
        max_items=len(prompt_specs),
        max_batch_cap=len(prompt_specs),
        profile_key=f"ret_{type(model).__name__}",
    )
    eff_b = max(1, probe.batch_size)

    trials: list[dict[str, Any]] = []
    by_depth: dict[str, list[bool]] = {f"{d:.1f}": [] for d in depths}

    try:
        for bs in range(0, len(prompt_specs), eff_b):
            chunk = prompt_specs[bs : bs + eff_b]
            cur_b = len(chunk)
            c_lens = [len(item[2]) for item in chunk]
            c_max = max(c_lens)
            if cur_b == 1 or all(ln == c_max for ln in c_lens):
                input_tensor = torch.tensor([item[2] for item in chunk], dtype=torch.long, device=device)
                attn_mask = torch.ones_like(input_tensor, dtype=torch.long)
            else:
                # Left-pad unequal prompts so generation starts cleanly at column c_max for every row
                input_tensor = torch.full((cur_b, c_max), int(pad_id), dtype=torch.long, device=device)
                attn_mask = torch.zeros((cur_b, c_max), dtype=torch.long, device=device)
                for row_i, item in enumerate(chunk):
                    ln = len(item[2])
                    input_tensor[row_i, c_max - ln :] = torch.tensor(item[2], dtype=torch.long, device=device)
                    attn_mask[row_i, c_max - ln :] = 1

            gen_out = model.generate(
                input_ids=input_tensor,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                use_cache=True,
            )
            for row_i, (seed, depth, p_ids, expected) in enumerate(chunk):
                new_tokens = gen_out[row_i, c_max:].tolist()
                pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
                em = score_retrieval_exact_match(pred_text, expected)
                by_depth[f"{depth:.1f}"].append(em)
                trials.append(
                    {
                        "seed": seed,
                        "depth": depth,
                        "prompt_tokens": len(p_ids),
                        "expected": expected,
                        "predicted_text": pred_text,
                        "exact_match": em,
                    }
                )
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            empty_cache(device)
            return {
                "context_len": context_len,
                "status": "oom",
                "retrieval_em": None,
                "num_trials": len(trials),
                "error": str(exc),
            }
        raise

    synchronize(device)
    total_correct = sum(1 for t in trials if t["exact_match"])
    overall_em = total_correct / len(trials) if trials else None
    depth_summary = {
        k: (sum(1 for v in vals if v) / len(vals) if vals else None)
        for k, vals in by_depth.items()
    }
    print(
        f"[Retrieval N={context_len} B={eff_b}] EM={overall_em:.4f} ({total_correct}/{len(trials)}) "
        f"by_depth={depth_summary}",
        flush=True,
    )
    return {
        "context_len": context_len,
        "batch_size": eff_b,
        "status": "ok",
        "num_trials": len(trials),
        "retrieval_em": overall_em,
        "by_depth": depth_summary,
        "trials": trials,
    }


def run_phase0_retrieval(
    config_path: Path,
    corpus_dir: Path,
    out_dir: Path,
    prefer_device: str | None = None,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seeds"][0]))
    device = get_device(prefer_device)
    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    ret_cfg = cfg["eval"]["retrieval"]

    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_repo,
        revision=model_rev,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    dev_docs = load_corpus_split(corpus_dir, "dev")
    unsolvable_thresh = float(ret_cfg["unsolvable_em_threshold"])

    by_length: dict[str, Any] = {}
    for ctx_len in ret_cfg["context_lengths"]:
        res = evaluate_retrieval_length(
            model,
            tokenizer,
            dev_docs,
            context_len=int(ctx_len),
            depths=[float(d) for d in ret_cfg["depths"]],
            seeds=[int(s) for s in ret_cfg["seeds"]],
            max_new_tokens=int(ret_cfg["max_new_tokens"]),
            device=device,
            batch_size=batch_size,
        )
        em = res.get("retrieval_em")
        res["solvable"] = None if em is None else bool(em >= unsolvable_thresh)
        res["classification"] = (
            "oom"
            if res["status"] == "oom"
            else ("識別可能" if res["solvable"] else "識別不能")
        )
        by_length[str(ctx_len)] = res

    result = {
        "model_repo": model_repo,
        "model_revision": model_rev,
        "dtype": str(dtype),
        "device": str(device),
        "unsolvable_em_threshold": unsolvable_thresh,
        "by_length": by_length,
    }
    save_json(out_dir / "retrieval_results.json", result)
    del model
    import gc

    gc.collect()
    empty_cache(device)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 baseline passkey retrieval evaluation.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase0.yaml"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/eval_corpus_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase0_baseline_qwen3_0.6b"))
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run_phase0_retrieval(
        args.config, args.corpus_dir, args.out_dir, args.device, parse_batch_size_arg(args.batch_size)
    )


if __name__ == "__main__":
    main()
