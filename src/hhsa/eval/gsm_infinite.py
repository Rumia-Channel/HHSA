"""GSM-Infinite (arXiv:2502.05252) long-context multi-hop benchmark evaluation."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import random
import re
from typing import Any, Callable

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
import yaml

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalSparseAttentionBackend,
)
from hhsa.core.indexer import IndexerBank
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend
from hhsa.eval.hierarchical_eval import _parse_ablation_spec
from hhsa.utils.batch_tuner import probe_optimal_batch_size
from hhsa.utils.device import empty_cache, get_device, parse_batch_size_arg, set_seed, synchronize
from hhsa.utils.run_log import save_json

_SYM_CONST_RE = re.compile(r"^\s*assign\s+(V\d+)\s*=\s*(-?\d+)\s*\.?\s*$")
_SYM_EXPR_RE = re.compile(r"^\s*assign\s+(V\d+)\s*=\s*(V\d+)(?:\s*([+-])\s*(\d+))?\s*\.?\s*$")
_VAR_RE = re.compile(r"\bV\d+\b")
_DEF_RE = re.compile(r"Define\s+(.+?)\s+as\s+[A-Za-z_]+\s*;")
_GT_INT_RE = re.compile(r"Answer:\s*(-?\d+)")


def solve_symbolic_clauses(problem_text: str, target_val: int) -> set[str]:
    """Deterministically solve a GSM-Infinite Symbolic clause set and return vars == target_val."""
    consts: dict[str, int] = {}
    exprs: list[tuple[str, str, int]] = []
    for raw_clause in problem_text.split("."):
        clause = raw_clause.strip()
        if not clause:
            continue
        m_c = _SYM_CONST_RE.match(clause)
        if m_c:
            consts[m_c.group(1)] = int(m_c.group(2))
            continue
        m_e = _SYM_EXPR_RE.match(clause)
        if m_e:
            lhs, rhs, op_ch, num = m_e.groups()
            delta = 0 if op_ch is None else (int(num) if op_ch == "+" else -int(num))
            exprs.append((lhs, rhs, delta))

    values: dict[str, int] = dict(consts)
    changed = True
    while changed:
        changed = False
        for lhs, rhs, delta in exprs:
            if lhs not in values and rhs in values:
                values[lhs] = values[rhs] + delta
                changed = True
    return {var for var, val in values.items() if val == int(target_val)}


def partition_symbolic_clauses(
    problem: str, solution: str, answer_list: list[str]
) -> tuple[list[int], list[int], list[str]]:
    """Partition Symbolic clauses into connected causal signal clauses vs distractor clauses."""
    clauses = [f"{c.strip()}." for c in problem.split(".") if c.strip()]
    adj: dict[str, set[str]] = defaultdict(set)
    clause_vars: list[list[str]] = []
    for clause in clauses:
        vs = _VAR_RE.findall(clause)
        clause_vars.append(vs)
        for u in vs:
            for v in vs:
                if u != v:
                    adj[u].add(v)

    seeds = set(answer_list) | set(_VAR_RE.findall(solution or ""))
    reachable: set[str] = set(seeds)
    q: deque[str] = deque(seeds)
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in reachable:
                reachable.add(nxt)
                q.append(nxt)

    signal_indices: list[int] = []
    distractor_indices: list[int] = []
    for idx, vs in enumerate(clause_vars):
        if any(v in reachable for v in vs):
            signal_indices.append(idx)
        else:
            distractor_indices.append(idx)
    return signal_indices, distractor_indices, clauses


def partition_medium_sentences(
    problem: str, question: str, solution: str
) -> tuple[list[int], list[int], list[str]]:
    """Partition Medium problem sentences into LHS-relevant signal sentences vs distractors."""
    raw_parts = [s.strip() for s in problem.split(". ") if s.strip()]
    sentences = [s if s.endswith(".") else f"{s}." for s in raw_parts]
    defs = [d.strip().lower() for d in _DEF_RE.findall(solution or "") if d.strip()]
    if not defs:
        # Fallback if a solution has no explicit Define clause
        q_low = (question or "").lower()
        sig = [
            i
            for i, s in enumerate(sentences)
            if any(tok in s.split(" equals ", 1)[0].lower() for tok in re.findall(r"[a-z]{4,}", q_low))
        ]
        if not sig:
            sig = list(range(len(sentences)))
        dist = [i for i in range(len(sentences)) if i not in set(sig)]
        return sig, dist, sentences

    loc_containers: set[str] = set()
    for dl in defs:
        if "total " in dl and " in " in dl:
            loc_containers.add(dl.split(" in ", 1)[1].strip())

    signal_indices: list[int] = []
    distractor_indices: list[int] = []
    for idx, sent in enumerate(sentences):
        lhs = re.split(r"\s+(?:equals|is|was)\s+", sent, maxsplit=1, flags=re.IGNORECASE)[0].lower()
        is_sig = any(dl in lhs for dl in defs) or any(
            f" in {loc}" in lhs for loc in loc_containers
        )
        if is_sig:
            signal_indices.append(idx)
        else:
            distractor_indices.append(idx)
    return signal_indices, distractor_indices, sentences


def format_symbolic_prompt(
    shots: list[dict[str, Any]], target_problem: str, answer_q: int
) -> str:
    """Format a Base-model 2-shot completion prompt for GSM-Infinite Symbolic."""
    parts: list[str] = []
    for sh in shots:
        sol_lines = sh["solution"].strip().splitlines()
        # Normalize 'ANSWER:\nV1, V2' into 'ANSWER: V1, V2'
        norm_sol = sh["solution"].strip()
        if "ANSWER:\n" in norm_sol:
            head, tail = norm_sol.rsplit("ANSWER:\n", 1)
            ans_line = tail.strip() or "None"
            norm_sol = f"{head}ANSWER: {ans_line}"
        elif "ANSWER:" not in norm_sol:
            ans_str = ", ".join(sh.get("answer_list", [])) or "None"
            norm_sol = f"{norm_sol}\nANSWER: {ans_str}"
        elif not sol_lines[-1].strip():
            norm_sol = norm_sol.rstrip()
        parts.append(
            f"<context>\n{sh['problem'].strip()}\n</context>\n"
            f"Question: Using only the assignments above, list all variables whose value equals {int(sh['answer_q'])}.\n"
            f"Reasoning:\n{norm_sol}"
        )
    parts.append(
        f"<context>\n{target_problem.strip()}\n</context>\n"
        f"Question: Using only the assignments above, list all variables whose value equals {int(answer_q)}.\n"
        f"Reasoning:\n"
    )
    return "\n\n".join(parts)


def format_medium_prompt(
    rule_header: str, shots: list[dict[str, Any]], target_problem: str, target_question: str
) -> str:
    """Format a Base-model 2-shot completion prompt for GSM-Infinite Medium."""
    shot_blocks = [
        f"Problem: {sh['problem'].strip()} Question: {sh['question'].strip()} Solution: {sh['solution'].strip()}"
        for sh in shots
    ]
    target_block = f"Problem: {target_problem.strip()} Question: {target_question.strip()} Solution:"
    return "\n\n".join([rule_header.strip(), *shot_blocks, target_block]) + " "


def _truncate_symbolic_generation(text: str) -> str:
    for stop_tok in ("\n\n<context>", "\n<context>", "\nQuestion:"):
        if stop_tok in text:
            text = text.split(stop_tok, 1)[0]
    return text.strip()


def _truncate_medium_generation(text: str) -> str:
    for stop_tok in ("\n\nProblem:", "\nProblem:"):
        if stop_tok in text:
            text = text.split(stop_tok, 1)[0]
    return text.strip()


def score_symbolic_output(generated_text: str, answer_list: list[str]) -> tuple[bool, float, list[str]]:
    """Score Symbolic completion with deterministic regex extraction and exact set match + F1."""
    clean = _truncate_symbolic_generation(generated_text)
    if "</think>" in clean:
        clean = clean.split("</think>")[-1].strip()
    matches = list(re.finditer(r"ANSWER:\s*([^\n]*)", clean, flags=re.IGNORECASE))
    if matches:
        ans_segment = matches[-1].group(1).strip()
        vars_found = set(_VAR_RE.findall(ans_segment))
        if not vars_found and "none" in ans_segment.lower():
            pred_set: set[str] = set()
        else:
            pred_set = vars_found
    else:
        non_empty = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        tail = non_empty[-1] if non_empty else ""
        pred_set = set(_VAR_RE.findall(tail))

    gt_set = set(answer_list)
    em = pred_set == gt_set
    if not pred_set and not gt_set:
        f1 = 1.0
    elif not pred_set or not gt_set:
        f1 = 0.0
    else:
        inter = len(pred_set & gt_set)
        f1 = (2.0 * inter) / (len(pred_set) + len(gt_set))
    return em, float(f1), sorted(pred_set)


def extract_medium_gt(solution: str) -> int:
    """Extract the ground-truth integer from a Medium solution string."""
    m = _GT_INT_RE.search(solution)
    if not m:
        raise ValueError(f"Could not find 'Answer: <int>' in solution: {solution!r}")
    return int(m.group(1))


def score_medium_output(generated_text: str, expected_int: int) -> tuple[bool, int | None]:
    """Score Medium completion using deterministic integer extraction."""
    clean = _truncate_medium_generation(generated_text)
    if "</think>" in clean:
        clean = clean.split("</think>")[-1].strip()
    clean = re.sub(r".\x08", "b", clean)

    pred_int: int | None = None
    for pat in (
        r"(?:final\s+answer\s*:\s*)?(?:answer|solution)\s*:\s*(-?\d+)",
        r"\\boxed\{\s*(-?\d+)\s*\}",
        r"(?:equals|is|=)\s*(-?\d+)\s*[.\n]*$",
    ):
        found = list(re.finditer(pat, clean, flags=re.IGNORECASE))
        if found:
            pred_int = int(found[-1].group(1))
            break
    if pred_int is None:
        nums = re.findall(r"-?\d+", clean)
        if nums:
            pred_int = int(nums[-1])

    return (pred_int == int(expected_int)), pred_int


def _subsample_items_to_token_budget(
    *,
    tokenizer: Any,
    items: list[str],
    signal_indices: list[int],
    distractor_indices: list[int],
    build_prompt_fn: Callable[[str], str],
    max_prompt_tokens: int,
    seed: int,
    verify_symbolic_gt: tuple[int, list[str]] | None = None,
) -> tuple[str, list[int], bool]:
    """Deterministically keep all signal items plus max fitting subset of distractors."""
    sig_set = set(signal_indices)
    full_problem = " ".join(items)
    full_prompt = build_prompt_fn(full_problem)
    full_ids = tokenizer.encode(full_prompt, add_special_tokens=False)
    if len(full_ids) <= max_prompt_tokens:
        return full_problem, full_ids, False

    rng = random.Random(seed)
    shuffled_dist = list(distractor_indices)
    rng.shuffle(shuffled_dist)

    def _assemble(k_dist: int) -> tuple[str, list[int]]:
        keep = sig_set | set(shuffled_dist[:k_dist])
        prob = " ".join(items[i] for i in range(len(items)) if i in keep)
        prompt = build_prompt_fn(prob)
        return prob, tokenizer.encode(prompt, add_special_tokens=False)

    prob0, ids0 = _assemble(0)
    if len(ids0) > max_prompt_tokens:
        # Rare extreme fallback: drop trailing prefix tokens if even 0 distractors exceed budget
        return prob0, ids0[-max_prompt_tokens:], True

    lo, hi = 0, len(shuffled_dist)
    best_prob, best_ids = prob0, ids0
    while lo <= hi:
        mid = (lo + hi) // 2
        prob_m, ids_m = _assemble(mid)
        if len(ids_m) <= max_prompt_tokens:
            best_prob, best_ids = prob_m, ids_m
            lo = mid + 1
        else:
            hi = mid - 1

    if verify_symbolic_gt is not None:
        target_q, gt_list = verify_symbolic_gt
        if solve_symbolic_clauses(best_prob, target_q) != set(gt_list):
            raise AssertionError(
                f"Symbolic causal subsampling changed solution! target={target_q}, gt={gt_list}"
            )
    return best_prob, best_ids, True


def build_gsm_prompt_tokens(
    *,
    subset: str,
    row: dict[str, Any],
    shots: list[dict[str, Any]],
    tokenizer: Any,
    context_len: int,
    max_new_tokens: int,
    reserve_extra_tokens: int,
    seed: int,
    item_idx: int,
    rule_header: str = "",
) -> tuple[list[int], dict[str, Any]]:
    """Build exact <= (context_len - reserve) prompt tokens for zero or 2K..16K context."""
    reserve = max_new_tokens + reserve_extra_tokens
    if subset == "symbolic":
        target_q = int(row["answer_q"])
        gt_list = list(row["answer_list"])
        build_fn = lambda prob_str: format_symbolic_prompt(shots, prob_str, target_q)
        if context_len <= 0:
            prob_str = row["problem"]
            p_ids = tokenizer.encode(build_fn(prob_str), add_special_tokens=False)
            truncated = False
        else:
            sig, dist, clauses = partition_symbolic_clauses(
                row["problem"], row.get("solution", ""), gt_list
            )
            prob_str, p_ids, truncated = _subsample_items_to_token_budget(
                tokenizer=tokenizer,
                items=clauses,
                signal_indices=sig,
                distractor_indices=dist,
                build_prompt_fn=build_fn,
                max_prompt_tokens=max(128, context_len - reserve),
                seed=seed + item_idx * 997 + context_len,
                verify_symbolic_gt=(target_q, gt_list),
            )
        meta = {
            "answer_q": target_q,
            "answer_list": gt_list,
            "subsampled": truncated,
            "prompt_tokens": len(p_ids),
        }
        return p_ids, meta

    if subset == "medium":
        expected_int = extract_medium_gt(row["solution"])
        header = rule_header or str(row["messages"][1]["content"])
        q_str = str(row["question"])
        build_fn = lambda prob_str: format_medium_prompt(header, shots, prob_str, q_str)
        if context_len <= 0:
            prob_str = row["problem"]
            p_ids = tokenizer.encode(build_fn(prob_str), add_special_tokens=False)
            truncated = False
        else:
            sig, dist, sents = partition_medium_sentences(
                row["problem"], q_str, row.get("solution", "")
            )
            prob_str, p_ids, truncated = _subsample_items_to_token_budget(
                tokenizer=tokenizer,
                items=sents,
                signal_indices=sig,
                distractor_indices=dist,
                build_prompt_fn=build_fn,
                max_prompt_tokens=max(128, context_len - reserve),
                seed=seed + item_idx * 997 + context_len,
                verify_symbolic_gt=None,
            )
        meta = {
            "expected_int": expected_int,
            "template": row.get("template"),
            "mode": row.get("mode"),
            "subsampled": truncated,
            "prompt_tokens": len(p_ids),
        }
        return p_ids, meta

    raise ValueError(f"Unsupported GSM-Infinite subset: {subset!r}")


class _AnswerStoppingCriteria(StoppingCriteria):
    """Stop batched greedy decoding early once every row finishes its answer or starts next example."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        prompt_width: int,
        subset: str,
        check_interval: int = 4,
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_width = prompt_width
        self.subset = subset
        self.check_interval = max(1, int(check_interval))
        self.done: list[bool] = []
        self._step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        bsz = int(input_ids.shape[0])
        if len(self.done) != bsz:
            self.done = [False] * bsz
        self._step += 1
        if self._step % self.check_interval != 0:
            return False

        for i in range(bsz):
            if self.done[i]:
                continue
            gen_ids = input_ids[i, self.prompt_width :].tolist()
            if not gen_ids:
                continue
            if self.tokenizer.eos_token_id is not None and self.tokenizer.eos_token_id in gen_ids:
                self.done[i] = True
                continue
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if self.subset == "symbolic":
                if (
                    "\n\n<context>" in text
                    or "\nQuestion:" in text
                    or re.search(r"ANSWER:\s*[^\n]+\n", text, flags=re.IGNORECASE)
                ):
                    self.done[i] = True
            else:
                if (
                    "\n\nProblem:" in text
                    or "\nProblem:" in text
                    or re.search(r"Answer:\s*-?\d+\s*\.", text, flags=re.IGNORECASE)
                ):
                    self.done[i] = True
        return all(self.done)


@dataclass
class _DatasetCache:
    splits: dict[tuple[str, int], list[dict[str, Any]]]


def _load_split_rows(
    cache: _DatasetCache, repo_id: str, revision: str, op: int
) -> list[dict[str, Any]]:
    key = (f"{repo_id}@{revision}", op)
    if key not in cache.splits:
        local_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            filename=f"data/ops_{op}-00000-of-00001.parquet",
        )
        cache.splits[key] = pq.read_table(local_path).to_pylist()
    return cache.splits[key]


def _base_split_key_for_len(context_len: int) -> str:
    if context_len <= 0:
        return "0"
    if context_len <= 8192:
        return "8192"
    return "16384"


@torch.no_grad()
def evaluate_gsm_cell(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    subset: str,
    op: int,
    context_len: int,
    zero_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    shot_indices: list[int],
    num_examples: int,
    max_new_tokens: int,
    reserve_extra_tokens: int,
    seed: int,
    device: torch.device,
    batch_size: int | str = "auto",
    adapter: Qwen3Adapter | None = None,
    query_chunk_size: int | None = None,
) -> dict[str, Any]:
    """Run batched 2-shot deterministic greedy generation & scoring for one (subset, op, length)."""
    shots = [zero_rows[idx] for idx in shot_indices if idx < len(zero_rows)]
    if not shots:
        shots = zero_rows[-2:]
    rule_header = (
        str(zero_rows[0]["messages"][1]["content"])
        if subset == "medium" and zero_rows and "messages" in zero_rows[0]
        else ""
    )

    prompt_items: list[tuple[int, list[int], dict[str, Any]]] = []
    for i in range(min(num_examples, len(eval_rows))):
        row = eval_rows[i]
        p_ids, meta = build_gsm_prompt_tokens(
            subset=subset,
            row=row,
            shots=shots,
            tokenizer=tokenizer,
            context_len=context_len,
            max_new_tokens=max_new_tokens,
            reserve_extra_tokens=reserve_extra_tokens,
            seed=seed,
            item_idx=i,
            rule_header=rule_header,
        )
        prompt_items.append((i, p_ids, meta))

    if not prompt_items:
        return {
            "subset": subset,
            "op": op,
            "context_len": context_len,
            "status": "ok",
            "num_examples": 0,
            "em": None,
            "f1": None,
            "examples": [],
        }

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    max_plen = max(len(x[1]) for x in prompt_items)

    if adapter is not None and query_chunk_size is not None:
        adapter.set_query_chunk_size(query_chunk_size)

    empty_cache(device)

    def _run_probe(cand_b: int, _qc: int) -> None:
        sample = max((x[1] for x in prompt_items), key=len)
        p_t = torch.tensor([sample], dtype=torch.long, device=device).expand(cand_b, -1).contiguous()
        m_t = torch.ones_like(p_t, dtype=torch.long)
        if adapter is not None:
            with adapter.request_context(f"probe_gsm_{subset}_{op}_{context_len}"):
                _ = model.generate(
                    input_ids=p_t,
                    attention_mask=m_t,
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
        else:
            _ = model.generate(
                input_ids=p_t,
                attention_mask=m_t,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=pad_id,
                use_cache=True,
            )

    probe = probe_optimal_batch_size(
        device=device,
        mode="gsm_infinite",
        seq_len=max_plen,
        probe_fn=_run_probe,
        requested_batch_size=batch_size,
        requested_query_chunk_size=query_chunk_size,
        configured_query_chunk_size=query_chunk_size or 256,
        max_items=len(prompt_items),
        max_batch_cap=len(prompt_items),
        profile_key=f"gsm_{type(model).__name__}",
    )
    eff_b = max(1, probe.batch_size)

    examples_out: list[dict[str, Any]] = []
    while True:
        examples_out = []
        try:
            for bs in range(0, len(prompt_items), eff_b):
                chunk = prompt_items[bs : bs + eff_b]
                cur_b = len(chunk)
                c_lens = [len(it[1]) for it in chunk]
                c_max = max(c_lens)
                if cur_b == 1 or all(ln == c_max for ln in c_lens):
                    input_tensor = torch.tensor([it[1] for it in chunk], dtype=torch.long, device=device)
                    attn_mask = torch.ones_like(input_tensor, dtype=torch.long)
                else:
                    # Left-pad unequal prompts so decode aligns at column c_max
                    input_tensor = torch.full((cur_b, c_max), int(pad_id), dtype=torch.long, device=device)
                    attn_mask = torch.zeros((cur_b, c_max), dtype=torch.long, device=device)
                    for row_i, (_, p_ids, _) in enumerate(chunk):
                        ln = len(p_ids)
                        input_tensor[row_i, c_max - ln :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                        attn_mask[row_i, c_max - ln :] = 1

                stop = StoppingCriteriaList(
                    [_AnswerStoppingCriteria(tokenizer=tokenizer, prompt_width=c_max, subset=subset)]
                )
                gen_kwargs = {
                    "input_ids": input_tensor,
                    "attention_mask": attn_mask,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "pad_token_id": pad_id,
                    "use_cache": True,
                    "stopping_criteria": stop,
                }
                if adapter is not None:
                    with adapter.request_context(f"gsm_{subset}_op{op}_N{context_len}_b{bs}"):
                        gen_out = model.generate(**gen_kwargs)
                else:
                    gen_out = model.generate(**gen_kwargs)

                for row_i, (ex_idx, _p_ids, meta) in enumerate(chunk):
                    new_tokens = gen_out[row_i, c_max:].tolist()
                    pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
                    if subset == "symbolic":
                        em, f1, pred_vars = score_symbolic_output(pred_text, meta["answer_list"])
                        examples_out.append(
                            {
                                "idx": ex_idx,
                                **meta,
                                "pred_vars": pred_vars,
                                "exact_match": em,
                                "f1": f1,
                                "generated_tail": pred_text[-200:],
                            }
                        )
                    else:
                        em, pred_int = score_medium_output(pred_text, meta["expected_int"])
                        examples_out.append(
                            {
                                "idx": ex_idx,
                                **meta,
                                "pred_int": pred_int,
                                "exact_match": em,
                                "f1": 1.0 if em else 0.0,
                                "generated_tail": pred_text[-200:],
                            }
                        )
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                empty_cache(device)
                if eff_b > 1:
                    eff_b = max(1, eff_b // 2)
                    print(
                        f"[GSM-Inf OOM backoff {subset} op={op} N={context_len}] retrying with batch_size={eff_b}",
                        flush=True,
                    )
                    continue
                return {
                    "subset": subset,
                    "op": op,
                    "context_len": context_len,
                    "status": "oom",
                    "num_examples": len(examples_out),
                    "em": None,
                    "f1": None,
                    "error": str(exc),
                }
            raise

    synchronize(device)
    empty_cache(device)
    correct = sum(1 for ex in examples_out if ex["exact_match"])
    em_score = correct / len(examples_out)
    f1_score = float(np.mean([ex["f1"] for ex in examples_out]))
    return {
        "subset": subset,
        "op": op,
        "context_len": context_len,
        "batch_size": eff_b,
        "status": "ok",
        "num_examples": len(examples_out),
        "num_correct": correct,
        "em": float(em_score),
        "f1": f1_score,
        "examples": examples_out,
    }


def _load_dense_reference(
    solvable_from: Path, threshold: float
) -> tuple[
    set[tuple[str, int, int]],
    dict[tuple[str, int, int], float],
    dict[tuple[str, int, int], dict[int, dict[str, Any]]],
]:
    """Return solvable `(subset, context_len, op)` cells, Dense EM map, and per-example Dense outcomes."""
    raw = json.loads(solvable_from.read_text(encoding="utf-8"))
    by_spec = raw.get("specs", raw)
    dense_payload = next(iter(by_spec.values())) if "by_subset" not in raw else raw
    by_subset = dense_payload["by_subset"]

    solvable_cells: set[tuple[str, int, int]] = set()
    cell_dense_em: dict[tuple[str, int, int], float] = {}
    cell_dense_examples: dict[tuple[str, int, int], dict[int, dict[str, Any]]] = {}
    for subset, len_map in by_subset.items():
        for len_k, op_map in len_map.items():
            clen = int(len_k)
            for op_k, cell in op_map.items():
                op_i = int(op_k)
                em = cell.get("em")
                if em is None:
                    continue
                em_f = float(em)
                key = (subset, clen, op_i)
                cell_dense_em[key] = em_f
                if em_f >= threshold:
                    solvable_cells.add(key)
                ex_map: dict[int, dict[str, Any]] = {}
                for ex in cell.get("examples", []):
                    if "idx" in ex:
                        ex_map[int(ex["idx"])] = {
                            "exact_match": bool(ex.get("exact_match", False)),
                            "f1": float(ex.get("f1", 0.0)),
                        }
                if ex_map:
                    cell_dense_examples[key] = ex_map
    return solvable_cells, cell_dense_em, cell_dense_examples


def attach_paired_dense_metrics(
    cell: dict[str, Any],
    *,
    dense_em: float | None,
    dense_ex_map: dict[int, dict[str, Any]] | None,
    threshold: float,
) -> dict[str, Any]:
    """Attach exact example-ID paired Dense comparison onto a sparse GSM-Infinite cell."""
    updated = dict(cell)
    if dense_em is not None:
        updated["dense_em"] = float(dense_em)
        updated["dense_full_em"] = float(dense_em)
        updated["dense_solvable_at_length"] = bool(dense_em >= threshold)
        updated["classification"] = "識別可能" if dense_em >= threshold else "識別不能"
    elif updated.get("em") is not None:
        updated["classification"] = "識別可能" if float(updated["em"]) >= threshold else "識別不能"

    examples = updated.get("examples") or []
    if dense_ex_map and examples and updated.get("em") is not None:
        matched = [ex for ex in examples if "idx" in ex and int(ex["idx"]) in dense_ex_map]
        if matched:
            d_em_vals = [1.0 if dense_ex_map[int(ex["idx"])]["exact_match"] else 0.0 for ex in matched]
            d_f1_vals = [float(dense_ex_map[int(ex["idx"])]["f1"]) for ex in matched]
            s_em_vals = [1.0 if ex.get("exact_match") else 0.0 for ex in matched]
            s_f1_vals = [float(ex.get("f1", 0.0)) for ex in matched]
            both_c = sum(1 for sv, dv in zip(s_em_vals, d_em_vals) if sv > 0.5 and dv > 0.5)
            sp_only = sum(1 for sv, dv in zip(s_em_vals, d_em_vals) if sv > 0.5 and dv < 0.5)
            dn_only = sum(1 for sv, dv in zip(s_em_vals, d_em_vals) if sv < 0.5 and dv > 0.5)
            both_w = len(matched) - both_c - sp_only - dn_only
            d_matched_em = float(np.mean(d_em_vals))
            d_matched_f1 = float(np.mean(d_f1_vals))
            s_matched_em = float(np.mean(s_em_vals))
            s_matched_f1 = float(np.mean(s_f1_vals))
            updated["num_matched_examples"] = len(matched)
            updated["dense_matched_em"] = d_matched_em
            updated["dense_matched_f1"] = d_matched_f1
            updated["delta_em_vs_dense_matched"] = float(s_matched_em - d_matched_em)
            updated["delta_f1_vs_dense_matched"] = float(s_matched_f1 - d_matched_f1)
            updated["paired_counts"] = {
                "both_correct": both_c,
                "sparse_only": sp_only,
                "dense_only": dn_only,
                "both_wrong": both_w,
            }
    return updated


def _compute_seed_summary_by_length(
    by_subset: dict[str, Any],
    lengths: list[int],
    subsets: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for clen in lengths:
        ck = str(clen)
        all_ems: list[float] = []
        solv_ems: list[float] = []
        d_matched_solv_ems: list[float] = []
        delta_matched_solv: list[float] = []
        for sub_name in subsets:
            for _op_k, c in by_subset.get(sub_name, {}).get(ck, {}).items():
                if c.get("em") is None:
                    continue
                em_v = float(c["em"])
                all_ems.append(em_v)
                is_solv = c.get("dense_solvable_at_length")
                if is_solv is True or (is_solv is None and c.get("classification") == "識別可能"):
                    solv_ems.append(em_v)
                    if c.get("dense_matched_em") is not None:
                        d_matched_solv_ems.append(float(c["dense_matched_em"]))
                    if c.get("delta_em_vs_dense_matched") is not None:
                        delta_matched_solv.append(float(c["delta_em_vs_dense_matched"]))
        out[ck] = {
            "all_cells_em_mean": float(np.mean(all_ems)) if all_ems else None,
            "solvable_cells_em_mean": float(np.mean(solv_ems)) if solv_ems else None,
            "dense_matched_solvable_cells_em_mean": (
                float(np.mean(d_matched_solv_ems)) if d_matched_solv_ems else None
            ),
            "delta_solvable_em_vs_dense_matched_mean": (
                float(np.mean(delta_matched_solv)) if delta_matched_solv else None
            ),
            "num_cells": len(all_ems),
            "num_solvable_cells": len(solv_ems),
        }
    return out


def _compute_spec_aggregate_by_length(
    per_seed: dict[str, Any],
    run_seeds: list[int],
    lengths: list[int],
) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for clen in lengths:
        ck = str(clen)
        s_means = [
            per_seed[str(s)]["summary_by_length"][ck]["solvable_cells_em_mean"]
            for s in run_seeds
            if per_seed[str(s)]["summary_by_length"][ck]["solvable_cells_em_mean"] is not None
        ]
        a_means = [
            per_seed[str(s)]["summary_by_length"][ck]["all_cells_em_mean"]
            for s in run_seeds
            if per_seed[str(s)]["summary_by_length"][ck]["all_cells_em_mean"] is not None
        ]
        dm_means = [
            per_seed[str(s)]["summary_by_length"][ck].get("dense_matched_solvable_cells_em_mean")
            for s in run_seeds
            if per_seed[str(s)]["summary_by_length"][ck].get("dense_matched_solvable_cells_em_mean")
            is not None
        ]
        del_means = [
            per_seed[str(s)]["summary_by_length"][ck].get("delta_solvable_em_vs_dense_matched_mean")
            for s in run_seeds
            if per_seed[str(s)]["summary_by_length"][ck].get("delta_solvable_em_vs_dense_matched_mean")
            is not None
        ]
        agg[ck] = {
            "solvable_cells_em": (
                {
                    "mean": float(np.mean(s_means)),
                    "std": float(np.std(s_means, ddof=1)) if len(s_means) > 1 else 0.0,
                }
                if s_means
                else None
            ),
            "dense_matched_solvable_cells_em": (
                {"mean": float(np.mean(dm_means)), "std": 0.0} if dm_means else None
            ),
            "delta_solvable_em_vs_dense_matched": (
                {
                    "mean": float(np.mean(del_means)),
                    "std": float(np.std(del_means, ddof=1)) if len(del_means) > 1 else 0.0,
                }
                if del_means
                else None
            ),
            "all_cells_em": (
                {
                    "mean": float(np.mean(a_means)),
                    "std": float(np.std(a_means, ddof=1)) if len(a_means) > 1 else 0.0,
                }
                if a_means
                else None
            ),
        }
    return agg


def recompute_paired_gsm_file(target_path: Path, solvable_from: Path) -> dict[str, Any]:
    """Attach paired Dense example metrics to an existing GSM-Infinite JSON file without inference."""
    payload = json.loads(target_path.read_text(encoding="utf-8"))
    thresh = float(payload.get("unsolvable_em_threshold", 0.20))
    _solv_cells, dense_cell_em, dense_cell_examples = _load_dense_reference(solvable_from, thresh)

    for _sp_name, sp_data in payload.get("specs", {}).items():
        run_seeds = [int(s) for s in sp_data["seeds"]]
        lengths_seen: set[int] = set()
        subsets_seen: set[str] = set()
        for s_k, s_data in sp_data["per_seed"].items():
            by_sub = s_data["by_subset"]
            for sub_name, lmap in by_sub.items():
                subsets_seen.add(sub_name)
                for len_k, op_map in lmap.items():
                    clen = int(len_k)
                    lengths_seen.add(clen)
                    for op_k, cell in list(op_map.items()):
                        key = (sub_name, clen, int(op_k))
                        op_map[op_k] = attach_paired_dense_metrics(
                            cell,
                            dense_em=dense_cell_em.get(key),
                            dense_ex_map=dense_cell_examples.get(key),
                            threshold=thresh,
                        )
            s_data["summary_by_length"] = _compute_seed_summary_by_length(
                by_sub, sorted(lengths_seen), sorted(subsets_seen)
            )
        sp_data["aggregate_by_length"] = _compute_spec_aggregate_by_length(
            sp_data["per_seed"], run_seeds, sorted(lengths_seen)
        )
    payload["solvable_from"] = str(solvable_from.as_posix())
    save_json(target_path, payload)
    return payload


def _build_backend_from_spec(
    *,
    backend_kind: str,
    spec_str: str | None,
    ckpt_path: Path | None,
    device: torch.device,
    token_budget: int,
    group_size: int,
    candidate_budget: int,
    warmup_full_layers: int,
    mandatory_sink_blocks: int,
    seed: int = 42,
    phase5_config_path: Path = Path("configs/phase5.yaml"),
) -> tuple[Any, IndexerBank | None, dict[str, Any]]:
    if backend_kind in ("sdpa", "dense_adapter"):
        return None, None, {"backend": backend_kind}

    if backend_kind == "phase5":
        from hhsa.core.phase5_reuse import Phase5ReuseBackend
        from hhsa.eval.phase5_eval import resolve_phase5_spec

        with phase5_config_path.open("r", encoding="utf-8") as f:
            p5_yaml = yaml.safe_load(f)
        assert spec_str is not None
        p5cfg, resolved_ckpt, _ptag, spec_meta = resolve_phase5_spec(spec_str, p5_yaml, seed)
        use_ckpt = ckpt_path or resolved_ckpt
        bank, ckpt_meta = IndexerBank.load_checkpoint(use_ckpt, map_location=device)
        bank = bank.to(device=device, dtype=torch.float32)
        bank.eval()
        backend = Phase5ReuseBackend(indexer_bank=bank, config=p5cfg, diagnostics=None)
        return backend, bank, {"backend": "phase5", "spec_meta": spec_meta, "checkpoint": str(use_ckpt.as_posix()), "ckpt_meta": ckpt_meta}

    if ckpt_path is None:
        raise ValueError(f"--checkpoint-path is required for backend={backend_kind!r}")
    bank, ckpt_meta = IndexerBank.load_checkpoint(ckpt_path, map_location=device)
    bank = bank.to(device=device, dtype=torch.float32)
    bank.eval()

    if backend_kind == "phase3_qsa":
        return (
            IndexedSparseAttentionBackend(
                bank, token_budget=token_budget, diagnostics=None
            ),
            bank,
            {"backend": backend_kind, "checkpoint": str(ckpt_path.as_posix()), "ckpt_meta": ckpt_meta},
        )

    if spec_str is not None:
        # Handle gad_g4_c2048_sink1 or w3_g7_c2048_s1 or g4_c2048_s1
        clean_spec = re.sub(r"^(?:gad|p4b|p4)_", "", spec_str).replace("_sink", "_s")
        pr = _parse_ablation_spec(clean_spec)
        g = pr["group_size"]
        c = pr["candidate_budget"]
        w = pr["warmup_full_layers"]
        s = pr["mandatory_sink_blocks"]
    else:
        g, c, w, s = group_size, candidate_budget, warmup_full_layers, mandatory_sink_blocks

    hcfg = HierarchicalConfig(
        group_size=g,
        candidate_budget=c,
        token_budget=token_budget,
        release_after_group=True,
        warmup_full_layers=w,
        mandatory_sink_blocks=s,
    )
    hcfg.validate()
    backend = HierarchicalSparseAttentionBackend(
        indexer_bank=bank,
        config=hcfg,
        diagnostics=None,
    )
    return (
        backend,
        bank,
        {
            "backend": "hierarchical",
            "group_size": g,
            "candidate_budget": c,
            "warmup_full_layers": w,
            "mandatory_sink_blocks": s,
            "checkpoint": str(ckpt_path.as_posix()),
            "ckpt_meta": ckpt_meta,
        },
    )


def run_gsm_infinite_eval(
    *,
    config_path: Path,
    backend_kind: str,
    spec_names: list[str] | None = None,
    checkpoint_template: str | None = None,
    seeds: list[int] | None = None,
    lengths: list[int] | None = None,
    subsets: list[str] | None = None,
    num_examples: int | None = None,
    solvable_from: Path | None = None,
    include_unsolvable: bool = False,
    group_size: int = 4,
    candidate_budget: int = 2048,
    warmup_full_layers: int = 0,
    mandatory_sink_blocks: int = 1,
    batch_size: int | str = "auto",
    query_chunk_size: int | None = None,
    out_path: Path = Path("runs/phase0_baseline_qwen3_0.6b/gsm_infinite_results.json"),
    prefer_device: str | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = get_device(prefer_device)
    ev_cfg = cfg["eval"]
    eval_seed = int(ev_cfg.get("seed", 42))
    set_seed(eval_seed)
    shot_indices = [int(x) for x in ev_cfg["shot_indices"]]
    reserve_extra = int(ev_cfg.get("reserve_answer_extra_tokens", 16))
    thresh = float(ev_cfg.get("unsolvable_em_threshold", 0.20))
    token_budget = int(cfg["indexer"]["token_budget"])
    chunk_map = {int(k): int(v) for k, v in cfg.get("gpu_safety", {}).get("chunk_sizes", {}).items()}

    use_lengths = lengths or [int(x) for x in ev_cfg["context_lengths"]]
    use_subsets = subsets or list(cfg["datasets"].keys())
    n_ex = int(
        num_examples
        if num_examples is not None
        else (ev_cfg["num_examples_phase0"] if backend_kind in ("sdpa", "dense_adapter") else ev_cfg["num_examples_sparse"])
    )

    solvable_cells: set[tuple[str, int, int]] | None = None
    dense_cell_em: dict[tuple[str, int, int], float] = {}
    dense_cell_examples: dict[tuple[str, int, int], dict[int, dict[str, Any]]] = {}
    if solvable_from is not None:
        solvable_cells, dense_cell_em, dense_cell_examples = _load_dense_reference(
            solvable_from, thresh
        )

    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    attn_impl = "sdpa" if backend_kind == "sdpa" else "eager"
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_repo, revision=model_rev, dtype=dtype, attn_implementation=attn_impl
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ds_cache = _DatasetCache(splits={})
    run_seeds = seeds or [42]
    run_specs = spec_names or [backend_kind]
    specs_out: dict[str, Any] = {}

    for sp_name in run_specs:
        per_seed: dict[str, Any] = {}
        cc_ends: list[int] = []
        for s in run_seeds:
            ckpt_p: Path | None = None
            if backend_kind in ("phase3_qsa", "hierarchical"):
                if checkpoint_template is not None:
                    ckpt_p = Path(checkpoint_template.format(seed=s, spec=sp_name))
                else:
                    # Infer standard Phase 3 vs Phase 4b checkpoint convention from spec name
                    if sp_name.startswith("gad_g4"):
                        ckpt_p = Path(f"runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s{s}/indexer.pt")
                    elif sp_name.startswith("gad_w3_g7"):
                        ckpt_p = Path(f"runs/phase4_hierarchical/p4b_c1_w3g7_s1_8k_s{s}/indexer.pt")
                    elif sp_name.startswith("gad_g7"):
                        ckpt_p = Path(f"runs/phase4_hierarchical/p4b_c1_g7_s1_8k_s{s}/indexer.pt")
                    else:
                        ckpt_p = Path(
                            cfg["phase3_checkpoints"]["dir"]
                        ) / cfg["phase3_checkpoints"]["template"].format(seed=s)

            backend, bank, b_meta = _build_backend_from_spec(
                backend_kind=backend_kind,
                spec_str=sp_name if spec_names else None,
                ckpt_path=ckpt_p,
                device=device,
                token_budget=token_budget,
                group_size=group_size,
                candidate_budget=candidate_budget,
                warmup_full_layers=warmup_full_layers,
                mandatory_sink_blocks=mandatory_sink_blocks,
                seed=s,
            )

            adapter: Qwen3Adapter | None = None
            if backend_kind != "sdpa":
                adapter = Qwen3Adapter(
                    query_chunk_size=query_chunk_size or 256,
                    attention_backend=backend,
                )
                adapter.install(model)

            by_subset: dict[str, Any] = {}
            try:
                for sub_name in use_subsets:
                    sub_cfg = cfg["datasets"][sub_name]
                    ops_all = [int(o) for o in sub_cfg["ops"]]
                    max_new = int(sub_cfg.get("max_new_tokens", 224))
                    zero_meta = sub_cfg["splits_by_length"]["0"]

                    len_out: dict[str, Any] = {}
                    for clen in use_lengths:
                        sp_key = _base_split_key_for_len(clen)
                        eval_meta = sub_cfg["splits_by_length"][sp_key]
                        qc = int(query_chunk_size) if query_chunk_size is not None else chunk_map.get(clen, 256)
                        op_out: dict[str, Any] = {}
                        for op in ops_all:
                            cell_key = (sub_name, clen, op)
                            d_em = dense_cell_em.get(cell_key)
                            if (
                                solvable_cells is not None
                                and not include_unsolvable
                                and cell_key not in solvable_cells
                            ):
                                cell = {
                                    "subset": sub_name,
                                    "op": op,
                                    "context_len": clen,
                                    "status": "skipped_dense_unsolvable",
                                    "num_examples": 0,
                                    "em": None,
                                    "f1": None,
                                    "dense_em": d_em,
                                    "dense_full_em": d_em,
                                    "dense_solvable_at_length": False,
                                    "classification": "識別不能",
                                }
                                print(
                                    f"[GSM-Inf {sp_name} s={s} {sub_name} op={op} N={clen}] "
                                    f"skipped (Dense={d_em} < {thresh}, 識別不能)",
                                    flush=True,
                                )
                                op_out[str(op)] = cell
                                continue

                            zero_rows = _load_split_rows(
                                ds_cache, zero_meta["repo_id"], zero_meta["revision"], op
                            )
                            eval_rows = _load_split_rows(
                                ds_cache, eval_meta["repo_id"], eval_meta["revision"], op
                            )
                            cell = evaluate_gsm_cell(
                                model=model,
                                tokenizer=tokenizer,
                                subset=sub_name,
                                op=op,
                                context_len=clen,
                                zero_rows=zero_rows,
                                eval_rows=eval_rows,
                                shot_indices=shot_indices,
                                num_examples=n_ex,
                                max_new_tokens=max_new,
                                reserve_extra_tokens=reserve_extra,
                                seed=eval_seed,
                                device=device,
                                batch_size=batch_size,
                                adapter=adapter,
                                query_chunk_size=qc,
                            )
                            cell = attach_paired_dense_metrics(
                                cell,
                                dense_em=d_em,
                                dense_ex_map=dense_cell_examples.get(cell_key),
                                threshold=thresh,
                            )
                            print(
                                f"[GSM-Inf {sp_name} s={s} {sub_name} op={op} N={clen}] "
                                f"EM={cell.get('em')} dense_matched={cell.get('dense_matched_em')} "
                                f"Δ={cell.get('delta_em_vs_dense_matched')} class={cell.get('classification')}",
                                flush=True,
                            )
                            op_out[str(op)] = cell
                        len_out[str(clen)] = op_out
                    by_subset[sub_name] = len_out
            finally:
                if adapter is not None:
                    gc.collect()
                    cc = adapter.get_candidate_cache()
                    live_bytes = (cc.memory_bytes() if cc is not None else 0) + sum(
                        c.memory_bytes() for c in adapter._candidate_caches.values()
                    )
                    cc_ends.append(int(live_bytes))
                    adapter.uninstall(model)
                if bank is not None:
                    del bank

            # Compute per-length solvable summary for this seed
            seed_summary_by_len = _compute_seed_summary_by_length(
                by_subset, use_lengths, use_subsets
            )

            per_seed[str(s)] = {
                "meta": b_meta,
                "by_subset": by_subset,
                "summary_by_length": seed_summary_by_len,
            }

        # Aggregate across seeds per summary_by_length
        agg_by_len = _compute_spec_aggregate_by_length(per_seed, run_seeds, use_lengths)

        specs_out[sp_name] = {
            "seeds": run_seeds,
            "candidate_cache_end_bytes": max(cc_ends) if cc_ends else 0,
            "aggregate_by_length": agg_by_len,
            "per_seed": per_seed,
        }
        if len(run_specs) == 1 and len(run_seeds) == 1:
            # Also expose top-level by_subset for convenience as Phase 0 reference
            specs_out[sp_name]["by_subset"] = per_seed[str(run_seeds[0])]["by_subset"]

    payload = {
        "benchmark": "GSM-Infinite",
        "arxiv": "2502.05252",
        "model": model_repo,
        "model_sha": model_rev,
        "dtype": str(dtype),
        "device": str(device),
        "eval_seed": eval_seed,
        "num_examples": n_ex,
        "unsolvable_em_threshold": thresh,
        "solvable_from": str(solvable_from.as_posix()) if solvable_from else None,
        "specs": specs_out,
    }
    if len(run_specs) == 1 and len(run_seeds) == 1:
        only = next(iter(specs_out.values()))
        payload["by_subset"] = only["by_subset"]
        payload["aggregate_by_length"] = only["aggregate_by_length"]

    save_json(out_path, payload)
    del model
    empty_cache(device)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HHSA models on GSM-Infinite (Symbolic & Medium).")
    parser.add_argument("--config", type=Path, default=Path("configs/gsm_infinite.yaml"))
    parser.add_argument(
        "--backend",
        choices=["sdpa", "dense_adapter", "phase3_qsa", "hierarchical", "phase5"],
        required=False,
    )
    parser.add_argument("--recompute-paired", nargs="+", type=Path, default=None)
    parser.add_argument("--specs", nargs="+", default=None)
    parser.add_argument("--checkpoint-template", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--lengths", nargs="+", type=int, default=None)
    parser.add_argument("--subsets", nargs="+", default=None)
    parser.add_argument("--num-examples", type=int, default=None)
    parser.add_argument("--solvable-from", type=Path, default=None)
    parser.add_argument("--include-unsolvable", action="store_true")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--candidate-budget", type=int, default=2048)
    parser.add_argument("--warmup-full-layers", type=int, default=0)
    parser.add_argument("--mandatory-sink-blocks", type=int, default=1)
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--query-chunk-size", type=int, default=None)
    parser.add_argument("--out-path", type=Path, required=False)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.recompute_paired:
        if args.solvable_from is None:
            raise ValueError("--solvable-from is required with --recompute-paired")
        for target_p in args.recompute_paired:
            recompute_paired_gsm_file(target_p, args.solvable_from)
            print(f"[GSM-Inf recompute-paired] updated {target_p}", flush=True)
        return

    if args.backend is None or args.out_path is None:
        raise ValueError("--backend and --out-path are required unless --recompute-paired is used")

    run_gsm_infinite_eval(
        config_path=args.config,
        backend_kind=args.backend,
        spec_names=args.specs,
        checkpoint_template=args.checkpoint_template,
        seeds=args.seeds,
        lengths=args.lengths,
        subsets=args.subsets,
        num_examples=args.num_examples,
        solvable_from=args.solvable_from,
        include_unsolvable=bool(args.include_unsolvable),
        group_size=args.group_size,
        candidate_budget=args.candidate_budget,
        warmup_full_layers=args.warmup_full_layers,
        mandatory_sink_blocks=args.mandatory_sink_blocks,
        batch_size=parse_batch_size_arg(args.batch_size),
        query_chunk_size=args.query_chunk_size,
        out_path=args.out_path,
        prefer_device=args.device,
    )


if __name__ == "__main__":
    main()
