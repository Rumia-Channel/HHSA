"""Phase 8C L11 Re-ranking Completion (001/002 -> 4-Book Mean) + Same-HS 3-Axis Long-Context Extrapolation Diagnosis + L11 Micro-Cost Benchmark.

Runs in a single A100-80GB container:
1. Completes L11-only Follower Re-ranking 128K evaluation on missing PG-19 dev books
   (`pg19_validation_001_bfb98bc955`, `pg19_validation_002_03927e9d14`) for both
   `arm3_stage0` and `arm6e_stage1` at K2048/C8192 & K4096/C16384, and merges with
   the saved `004`/`006` JSONL to produce the exact 4-book average.
2. Reuses the already-prefilled 128K cache on `001` & `002` (zero extra prefill!) to run
   a Same-Hidden-State 3-Axis Long-Context Extrapolation Diagnosis on L7, L11, L15, L27:
   - Axis A (Relative Positional Distance Δp): fixed 2048-block (8K) windows at
     [0,8K), [32K,40K), [96K,104K), [120K,128K) with fixed 6.25% selectivity (K_blk=128),
     plus full-128K distance-bucketed recall & ReLU zero-rate, plus Zero-Shot RoPE
     distance clamp (Δp <= 8192) and Zero-Shot NoPE (Δp = 0) on the exact same Q/K/V.
   - Axis B (Candidate Count / Competition Dilution N_blk): fixed selectivity 6.25%
     and fixed 128K span via uniform striding (N_blk in {2048, 4096, 8192, 16384, 32768}),
     plus Near-8K + Far-Noise injection (0 / 6144 / 30720 far blocks).
   - Axis C (Selectivity Ratio K/L): fixed full 128K (N_blk=32768) varying K/L in
     {1.56%, 3.125%, 6.25%, 12.5%, 25.0%} (K = 2048..32768).
   Measures Selection Recall, AMR, AMR/Oracle, and Attention Output Rel-L2 on the exact
   same Hidden State / Q / K / V.
3. After Parts 1 & 2 complete and save, runs L11 per-component CUDA-event micro-cost
   benchmark within remaining wall-clock budget.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, StaticCache

from hhsa.adapters.base import AttentionInputs, AttentionOutput
from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.cache.hybrid_static_graph import (
    StaticFusedSparseBackend,
    snapshot_gdn_states,
)
from hhsa.cache.static_candidate_cache import StaticIndexerKVCache
from hhsa.core.indexer import IndexerBank, apply_rope_from_positions
from hhsa.eval.e2e_benchmark import HOSTS
from hhsa.eval.s1_stage_b_optimized import (
    DEFAULT_F2L,
    StaticDenseTritonGraphBackend,
    _log,
)
from hhsa.eval.s2_long_quality_ablation import (
    compute_kv_prefix_checksum,
    restore_shared_prefill_state,
    snapshot_indexer_cache_tail,
)
from hhsa.eval.s2_long_quality_eval import (
    A100_80GB_USD_PER_SEC,
    QualitySample,
    load_split_documents,
)
from hhsa.eval.s3_l11_rerank_eval import (
    RerankArmSpec,
    RerankDiagnosticBackend,
    _DualBankPrefillBackend,
    aggregate_rerank_records,
    benchmark_l11_rerank_micro_costs,
)
from hhsa.utils.device import synchronize


def _eval_subset_metrics(
    *,
    logits_full: torch.Tensor,   # [Hq, T_past] fp32
    v_past: torch.Tensor,        # [Hkv, T_past, D] bf16/fp32
    s_student_full: torch.Tensor,  # [N_blk] fp32
    cand_blk_ids: torch.Tensor,  # [M] int64
    k_blk: int,
    block_size: int,
) -> dict[str, float]:
    """Evaluate Selection Recall, AMR, Oracle AMR, AMR/Oracle, and Output Rel-L2 on a candidate subset."""
    hq, _ = logits_full.shape
    hkv, _, d = v_past.shape
    g = hq // hkv
    m = int(cand_blk_ids.numel())
    k_eff = min(int(k_blk), m)

    # Expand block IDs -> token IDs [M * r]
    offsets = torch.arange(block_size, device=cand_blk_ids.device, dtype=torch.long)
    cand_tok_ids = (cand_blk_ids.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)

    sub_logits = logits_full.index_select(1, cand_tok_ids)  # [Hq, M*r] fp32
    sub_probs = torch.softmax(sub_logits, dim=-1)           # [Hq, M*r] fp32
    p_blk = sub_probs.view(hq, m, block_size).sum(dim=-1).mean(dim=0)  # [M] fp32

    # Exact dense output over candidate subset (GQA-aware, zero KV repeat copy)
    v_sub = v_past.index_select(1, cand_tok_ids).to(torch.float32)  # [Hkv, M*r, D]
    o_dense = torch.matmul(
        sub_probs.view(hkv, g, 1, m * block_size),
        v_sub.unsqueeze(1),
    ).view(hq, d)

    # Student scores on candidate subset
    s_sub = s_student_full.index_select(0, cand_blk_ids)
    relu_zero_rate = float((s_sub <= 0.0).to(torch.float32).mean().item())

    idx_local = torch.topk(s_sub, k=k_eff, dim=0, largest=True, sorted=False).indices
    ora_local = torch.topk(p_blk, k=k_eff, dim=0, largest=True, sorted=False).indices

    # Selection Recall via fast GPU boolean mask
    ora_mask = torch.zeros(m, dtype=torch.bool, device=cand_blk_ids.device)
    ora_mask[ora_local] = True
    sel_recall = float(ora_mask[idx_local].to(torch.float32).mean().item())

    amr = float(p_blk.index_select(0, idx_local).sum().item())
    ora_amr = float(p_blk.index_select(0, ora_local).sum().item())
    amr_ratio = amr / max(ora_amr, 1e-8)

    # Sparse attention output restricted to S_idx tokens
    sel_tok_local = (idx_local.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)
    sel_logits = sub_logits.index_select(1, sel_tok_local)  # [Hq, K*r]
    sel_probs = torch.softmax(sel_logits, dim=-1)
    v_sel = v_sub.index_select(1, sel_tok_local)            # [Hkv, K*r, D]
    o_sparse = torch.matmul(
        sel_probs.view(hkv, g, 1, k_eff * block_size),
        v_sel.unsqueeze(1),
    ).view(hq, d)

    diff_norm = float(torch.linalg.vector_norm(o_sparse - o_dense).item())
    base_norm = float(torch.linalg.vector_norm(o_dense).item())
    rel_l2 = diff_norm / max(base_norm, 1e-8)

    return {
        "selection_recall": sel_recall,
        "amr": amr,
        "oracle_amr": ora_amr,
        "amr_over_oracle": amr_ratio,
        "output_rel_l2": rel_l2,
        "relu_zero_rate": relu_zero_rate,
    }


def _score_indexer_blocks(
    q_idx: torch.Tensor,   # [1, Hq, 1, D]
    k_blks: torch.Tensor,  # [1, Hk, N_blk, D]
    w_idx: torch.Tensor | None,  # [1, Hq, 1]
    scale: float,
) -> torch.Tensor:
    """Compute exact FP32 Student Indexer block scores [N_blk]."""
    hq = int(q_idx.shape[1])
    hk = int(k_blks.shape[1])
    k_exp = k_blks.repeat_interleave(hq // hk, dim=1) if (hq // hk) > 1 else k_blks
    dots = torch.matmul(q_idx.to(torch.float32), k_exp.to(torch.float32).transpose(-1, -2))  # [1, Hq, 1, N]
    relu_dots = torch.relu(dots * scale)
    if w_idx is not None:
        scores = (relu_dots * w_idx.to(torch.float32).unsqueeze(-1)).sum(dim=1)
    else:
        scores = relu_dots.sum(dim=1)
    return scores.view(-1)


class ThreeAxisDiagBackend:
    """Runs Dense BF16 decode while running exact Same-HS 3-Axis extrapolation probes on target layers."""

    def __init__(
        self,
        *,
        dense_inner: StaticDenseTritonGraphBackend,
        banks: Mapping[str, IndexerBank],
        idx_caches: Mapping[str, StaticIndexerKVCache],
        target_layers: Sequence[int],
        probe_steps: Sequence[int],
        block_size: int,
    ) -> None:
        self.dense_inner = dense_inner
        self.banks = dict(banks)
        self.idx_caches = dict(idx_caches)
        self.target_layers = set(int(x) for x in target_layers)
        self.probe_steps = set(int(x) for x in probe_steps)
        self.block_size = int(block_size)
        self.step_counter: dict[int, int] = defaultdict(int)
        # metrics[ckpt][layer_name][condition_name][metric_key] -> list[float]
        self.metrics: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}

    def _record(self, ckpt: str, lname: str, cond: str, m: Mapping[str, float]) -> None:
        c_d = self.metrics.setdefault(ckpt, {}).setdefault(lname, {}).setdefault(cond, {})
        for k, v in m.items():
            c_d.setdefault(k, []).append(float(v))

    def __call__(
        self,
        inputs: AttentionInputs,
        budget_override: int | None = None,
        observer: Any = None,
    ) -> AttentionOutput:
        out = self.dense_inner(inputs, budget_override, observer)
        lid = int(inputs.layer_idx)
        if lid not in self.target_layers:
            return out
        step = self.step_counter[lid]
        self.step_counter[lid] = step + 1
        if step not in self.probe_steps or inputs.query.shape[2] != 1:
            return out

        # Exact Same Hidden State / Q / K / V at this decode step
        q_pos = int(inputs.query_positions[0, 0].item())
        r = self.block_size
        n_blk = min(q_pos // r, 32768)
        t_past = n_blk * r
        if n_blk < 30720:
            return out

        device = inputs.query.device
        q_main = inputs.query[0, :, 0, :].to(torch.float32)  # [Hq, D]
        k_past = inputs.key[0, :, :t_past, :].to(torch.float32)  # [Hkv, T_past, D]
        v_past = inputs.value[0, :, :t_past, :]                  # [Hkv, T_past, D]
        hq, d = q_main.shape
        hkv = int(k_past.shape[0])
        g = hq // hkv
        scale_main = float(inputs.scaling)

        # Full causal past main attention logits [Hq, T_past] fp32
        logits_full = (
            torch.matmul(
                q_main.view(hkv, g, 1, d),
                k_past.unsqueeze(1).transpose(-1, -2),
            ).view(hq, t_past)
            * scale_main
        )
        full_probs = torch.softmax(logits_full, dim=-1)
        p_blk_full = full_probs.view(hq, n_blk, r).sum(dim=-1).mean(dim=0)  # [N_blk]

        all_blk_ids = torch.arange(n_blk, device=device, dtype=torch.long)
        pos_q_t = torch.tensor([[q_pos]], device=device, dtype=torch.long)
        blk_starts = all_blk_ids * r  # block_rope_position="start"

        # Precompute candidate index sets for Axis A, Axis B, Axis C
        axis_a_windows = {
            "axisA_dist_0_8k": (torch.arange(n_blk - 2048, n_blk, device=device), 128),
            "axisA_dist_32k_40k": (torch.arange(n_blk - 10240, n_blk - 8192, device=device), 128),
            "axisA_dist_96k_104k": (torch.arange(n_blk - 26624, n_blk - 24576, device=device), 128),
            "axisA_dist_120k_128k": (torch.arange(n_blk - 32768, n_blk - 30720, device=device), 128),
        }
        axis_b_strides = {
            "axisB_cand_2048_s16_sel6.25pct": (torch.arange(0, n_blk, 16, device=device)[:2048], 128),
            "axisB_cand_4096_s8_sel6.25pct": (torch.arange(0, n_blk, 8, device=device)[:4096], 256),
            "axisB_cand_8192_s4_sel6.25pct": (torch.arange(0, n_blk, 4, device=device)[:8192], 512),
            "axisB_cand_16384_s2_sel6.25pct": (torch.arange(0, n_blk, 2, device=device)[:16384], 1024),
            "axisB_cand_32768_s1_sel6.25pct": (all_blk_ids, 2048),
        }
        axis_c_sels = {
            "axisC_sel_1.56pct_k2048": (all_blk_ids, 512),
            "axisC_sel_3.12pct_k4096": (all_blk_ids, 1024),
            "axisC_sel_6.25pct_k8192": (all_blk_ids, 2048),
            "axisC_sel_12.5pct_k16384": (all_blk_ids, 4096),
            "axisC_sel_25.0pct_k32768": (all_blk_ids, 8192),
        }

        # Distance buckets for full-128K Top-512 (K2048) breakdown
        rel_dist = q_pos - blk_starts  # [N_blk]
        dist_buckets = {
            "full128k_bucket_0_8k": (rel_dist < 8192),
            "full128k_bucket_8k_32k": (rel_dist >= 8192) & (rel_dist < 32768),
            "full128k_bucket_32k_64k": (rel_dist >= 32768) & (rel_dist < 65536),
            "full128k_bucket_64k_128k": (rel_dist >= 65536),
        }

        # Near-8K + Far-Noise dilution subsets (fixed near Oracle blocks)
        near_ids = torch.arange(n_blk - 2048, n_blk, device=device)
        far_6k = torch.arange(0, 6144, device=device)
        far_all = torch.arange(0, n_blk - 2048, device=device)
        p_near = p_blk_full.index_select(0, near_ids)
        near_ora_top128 = near_ids.index_select(0, torch.topk(p_near, k=128, dim=0).indices)

        lname = f"L{lid}"
        for ckpt_label, bank in self.banks.items():
            idx_mod = bank.get_layer(lid)
            q_idx = idx_mod.project_q(inputs.hidden_states, pos_q_t)  # [1, Hq, 1, D]
            w_idx = idx_mod.project_w(inputs.hidden_states)           # [1, Hq, 1]
            blk_keys_full = self.idx_caches[ckpt_label].block_keys(lid)[:, :, :n_blk, :]  # [1, Hk, N_blk, D]
            scale_idx = float(idx_mod.scaling)
            s_student = _score_indexer_blocks(q_idx, blk_keys_full, w_idx, scale_idx)

            # Axis A: Distance isolation
            for cname, (c_ids, k_b) in axis_a_windows.items():
                m = _eval_subset_metrics(
                    logits_full=logits_full, v_past=v_past, s_student_full=s_student,
                    cand_blk_ids=c_ids, k_blk=k_b, block_size=r,
                )
                self._record(ckpt_label, lname, cname, m)

            # Axis B: Candidate count isolation (uniform stride over full 128K)
            for cname, (c_ids, k_b) in axis_b_strides.items():
                m = _eval_subset_metrics(
                    logits_full=logits_full, v_past=v_past, s_student_full=s_student,
                    cand_blk_ids=c_ids, k_blk=k_b, block_size=r,
                )
                self._record(ckpt_label, lname, cname, m)

            # Axis B2: Near-8K + Far-Noise dilution (how often near Oracle top-128 survives top-128 / top-512)
            for dname, pool_ids, k_keep in (
                ("axisB_near_only_k128", near_ids, 128),
                ("axisB_near_plus_6kfar_k128", torch.cat([far_6k, near_ids]), 128),
                ("axisB_near_plus_allfar_k512", all_blk_ids, 512),
            ):
                s_pool = s_student.index_select(0, pool_ids)
                chosen_blks = pool_ids.index_select(0, torch.topk(s_pool, k=k_keep, dim=0).indices)
                chosen_mask = torch.zeros(n_blk, dtype=torch.bool, device=device)
                chosen_mask[chosen_blks] = True
                near_surv = float(chosen_mask[near_ora_top128].to(torch.float32).mean().item())
                self._record(ckpt_label, lname, dname, {"near_oracle128_survival": near_surv})

            # Axis C: Selectivity ratio isolation (full 128K)
            for cname, (c_ids, k_b) in axis_c_sels.items():
                m = _eval_subset_metrics(
                    logits_full=logits_full, v_past=v_past, s_student_full=s_student,
                    cand_blk_ids=c_ids, k_blk=k_b, block_size=r,
                )
                self._record(ckpt_label, lname, cname, m)

            # Full-128K Distance-Bucketed Recall & ReLU Zero-Rate (for Top-512 = K2048)
            ora_512 = torch.topk(p_blk_full, k=512, dim=0).indices
            idx_512 = torch.topk(s_student, k=512, dim=0).indices
            idx_mask = torch.zeros(n_blk, dtype=torch.bool, device=device)
            idx_mask[idx_512] = True
            for bname, bmask in dist_buckets.items():
                ora_in_b = ora_512[bmask[ora_512]]
                n_ora_b = int(ora_in_b.numel())
                rec_b = float(idx_mask[ora_in_b].to(torch.float32).mean().item()) if n_ora_b > 0 else float("nan")
                zero_b = float((s_student[bmask] <= 0.0).to(torch.float32).mean().item())
                mass_b = float(p_blk_full[bmask].sum().item())
                rec_dict: dict[str, float] = {
                    "teacher_mass_share": mass_b,
                    "oracle_blk_count": float(n_ora_b),
                    "relu_zero_rate": zero_b,
                }
                if not math.isnan(rec_b):
                    rec_dict["bucket_recall_at_k2048"] = rec_b
                self._record(ckpt_label, lname, bname, rec_dict)

            # Zero-Shot RoPE Interventions on exact same Q/K/V (full 128K, K2048 & K4096)
            rd = int(idx_mod.config.rotary_dim)
            theta = float(idx_mod.config.rope_theta)
            # 1) Distance Clamp Δp <= 8192
            p_clamp = torch.clamp(blk_starts, min=max(0, q_pos - 8192))
            delta_clamp = (p_clamp - blk_starts).unsqueeze(0)  # [1, N_blk] >= 0
            k_clamp = apply_rope_from_positions(blk_keys_full, delta_clamp, theta, rotary_dim=rd)
            s_clamp = _score_indexer_blocks(q_idx, k_clamp, w_idx, scale_idx)
            for k_b, tag in ((512, "k2048"), (1024, "k4096")):
                m_c = _eval_subset_metrics(
                    logits_full=logits_full, v_past=v_past, s_student_full=s_clamp,
                    cand_blk_ids=all_blk_ids, k_blk=k_b, block_size=r,
                )
                self._record(ckpt_label, lname, f"zeroshot_rope_clamp8k_{tag}", m_c)

            # 2) Zero-Shot NoPE (Δp = 0 for all keys)
            delta_nope = (q_pos - blk_starts).unsqueeze(0)
            k_nope = apply_rope_from_positions(blk_keys_full, delta_nope, theta, rotary_dim=rd)
            s_nope = _score_indexer_blocks(q_idx, k_nope, w_idx, scale_idx)
            for k_b, tag in ((512, "k2048"), (1024, "k4096")):
                m_n = _eval_subset_metrics(
                    logits_full=logits_full, v_past=v_past, s_student_full=s_nope,
                    cand_blk_ids=all_blk_ids, k_blk=k_b, block_size=r,
                )
                self._record(ckpt_label, lname, f"zeroshot_nope_{tag}", m_n)

            del k_clamp, k_nope

        return out

    def summarize(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for ckpt, lmap in self.metrics.items():
            out[ckpt] = {}
            for lname, cmap in sorted(lmap.items()):
                out[ckpt][lname] = {}
                for cond, mmap in sorted(cmap.items()):
                    out[ckpt][lname][cond] = {
                        mk: round(statistics.fmean(vals), 6) for mk, vals in sorted(mmap.items()) if vals
                    }
        return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 8C L11 Re-ranking 001/002 Completion + Same-HS 3-Axis Extrapolation Diagnosis + L11 Micro-Costs."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--arm3-checkpoint", type=Path, required=True)
    parser.add_argument("--arm6e-checkpoint", type=Path, required=True)
    parser.add_argument("--prior-records", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--nll-eval-tokens", type=int, default=32)
    parser.add_argument("--amr-stride", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument(
        "--doc-ids",
        type=str,
        nargs="+",
        default=[
            "pg19_validation_001_bfb98bc955",
            "pg19_validation_002_03927e9d14",
        ],
    )
    parser.add_argument("--diag-layers", type=int, nargs="+", default=[7, 11, 15, 27])
    parser.add_argument("--diag-steps", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--max-wall-s", type=float, default=370.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_jsonl = out_dir / "l11_rerank_001_002_records.jsonl"
    if records_jsonl.exists():
        records_jsonl.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    host = HOSTS["qwen35-9b"]
    model_dir = Path(args.model_root) / host.repo / host.revision
    _log(t0, f"Loading Qwen3.5-9B-Base + arm3_stage0 + arm6e_stage1 from {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    text_cfg = model.config.get_text_config(decoder=True)
    num_q_heads = int(text_cfg.num_attention_heads)
    head_dim = int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // num_q_heads))
    full_attn_layers = [
        i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"
    ]
    cache_argument = host.cache_argument

    bank_arm3, _ = IndexerBank.load_checkpoint(args.arm3_checkpoint, map_location=device)
    bank_arm3 = bank_arm3.to(device=device, dtype=torch.bfloat16).eval()
    bank_arm6e, _ = IndexerBank.load_checkpoint(args.arm6e_checkpoint, map_location=device)
    bank_arm6e = bank_arm6e.to(device=device, dtype=torch.bfloat16).eval()
    banks = {"arm3_stage0": bank_arm3, "arm6e_stage1": bank_arm6e}
    block_size = int(bank_arm3.config.block_size)

    adapter = Qwen35Adapter()
    adapter.install(model)

    docs, _ = load_split_documents(args.corpus_dir, "dev")
    docs_by_id = {str(d.get("doc_id")): d for d in docs}
    samples: list[QualitySample] = []
    for idx, doc_id in enumerate(args.doc_ids):
        doc = docs_by_id[doc_id]
        toks = tokenizer.encode(doc["text"][:900_000], add_special_tokens=False)
        need = args.seq_len + args.nll_eval_tokens
        if len(toks) < need:
            toks = tokenizer.encode(doc["text"], add_special_tokens=False)
        samples.append(
            QualitySample(
                sample_id=f"pg19_dev_{doc_id}_L{args.seq_len}",
                task="paired_nll",
                seq_len=args.seq_len,
                split="dev",
                seed=30_000 + args.seq_len + idx,
                prompt_ids=toks[: args.seq_len],
                eval_continuation_ids=toks[args.seq_len : need],
                metadata={"doc_id": doc_id, "title": str(doc.get("title", ""))},
            )
        )

    arms: list[RerankArmSpec] = [RerankArmSpec("dense_bf16", "dense", "dense", None, None, block_size)]
    for ckpt_label in ("arm3_stage0", "arm6e_stage1"):
        for k_tok in args.budgets:
            c_tok = int(k_tok) * 4
            arms.append(
                RerankArmSpec(
                    f"{ckpt_label}_l11_rerank_k{k_tok}_c{c_tok}",
                    ckpt_label,
                    "l11_rerank",
                    int(k_tok),
                    c_tok,
                    block_size,
                )
            )

    new_records: list[dict[str, Any]] = []
    diag_collector: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}
    max_cache_len = args.seq_len + args.nll_eval_tokens + 24

    for sample in samples:
        seq_len = len(sample.prompt_ids)
        prompt_t = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)
        idx_caches = {
            label: StaticIndexerKVCache(
                active_layers=full_attn_layers,
                max_cache_len=max_cache_len,
                block_size=block_size,
                num_k_heads=int(b.config.num_k_heads),
                head_dim=int(b.config.head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            for label, b in banks.items()
        }
        cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        t_pre0 = time.perf_counter()
        adapter.set_attention_backend(_DualBankPrefillBackend(banks, idx_caches))
        with torch.no_grad():
            out_pre = model(
                input_ids=prompt_t,
                cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
                use_cache=True,
                logits_to_keep=1,
                **{cache_argument: cache},
            )
            synchronize(device)
            prefill_s = round(time.perf_counter() - t_pre0, 3)
            logits_pre_fp32 = out_pre.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32).clone()
            del out_pre, prompt_t

        start_blk = seq_len // block_size
        gdn_post = snapshot_gdn_states(cache)
        idx_tails = {label: snapshot_indexer_cache_tail(c, start_blk) for label, c in idx_caches.items()}
        kv_checksum = compute_kv_prefix_checksum(cache, full_attn_layers, seq_len)

        # --- Part 1: L11 Re-ranking Quality Arms on 001 / 002 ---
        for spec in arms:
            tail_pairs = idx_tails[spec.ckpt_label] if spec.ckpt_label in idx_tails else []
            restore_shared_prefill_state(
                cache=cache,
                seq_len=seq_len,
                gdn_post=gdn_post,
                idx_tail_post=tail_pairs,
                expected_kv_checksum=kv_checksum,
                full_attn_layers=full_attn_layers,
            )
            if spec.variant == "dense":
                arm_backend: Any = StaticDenseTritonGraphBackend(
                    num_q_heads=num_q_heads, head_dim=head_dim, device=device
                )
            else:
                assert spec.k_tokens is not None and spec.c_tokens is not None
                inner = StaticFusedSparseBackend(
                    indexer_bank=banks[spec.ckpt_label],
                    full_attention_layers=full_attn_layers,
                    follower_to_leader=dict(DEFAULT_F2L),
                    rerank_followers=(11,),
                    max_cache_len=max_cache_len,
                    token_budget=spec.k_tokens,
                    candidate_budget=spec.c_tokens,
                    mandatory_sink_blocks=1,
                    enforce_sink_in_sel=True,
                    dtype=torch.bfloat16,
                    device=device,
                    enable_partial_graph=False,
                    kivi_num_splits=1,
                    num_q_heads=num_q_heads,
                    head_dim=head_dim,
                )
                arm_backend = RerankDiagnosticBackend(
                    inner,
                    shared_indexer_cache=idx_caches[spec.ckpt_label],
                    measure_amr=True,
                    amr_stride=args.amr_stride,
                    chunk_blocks=max(32, 4096 // max(1, spec.block_size)),
                )
                arm_backend.reset_arm_state()

            adapter.set_attention_backend(arm_backend)
            t_a0 = time.perf_counter()
            cont = sample.eval_continuation_ids
            with torch.no_grad():
                nlls: list[float] = [
                    float(F.cross_entropy(logits_pre_fp32, torch.tensor([cont[0]], dtype=torch.long)).item())
                ]
                for step_idx in range(1, len(cont)):
                    prev_tok = torch.tensor([[cont[step_idx - 1]]], dtype=torch.long, device=device)
                    cp = torch.tensor([seq_len + step_idx - 1], dtype=torch.long, device=device)
                    step_out = model(
                        input_ids=prev_tok,
                        cache_position=cp,
                        use_cache=True,
                        logits_to_keep=1,
                        **{cache_argument: cache},
                    )
                    step_logits = step_out.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
                    nlls.append(
                        float(F.cross_entropy(step_logits, torch.tensor([cont[step_idx]], dtype=torch.long)).item())
                    )
                synchronize(device)
            arm_wall_s = round(time.perf_counter() - t_a0, 3)
            amr_summary = arm_backend.tracker.summary() if hasattr(arm_backend, "tracker") else {}
            rec = {
                "sample_id": sample.sample_id,
                "doc_id": sample.metadata.get("doc_id"),
                "arm": spec.name,
                "ckpt_label": spec.ckpt_label,
                "variant": spec.variant,
                "k_tokens": spec.k_tokens,
                "c_tokens": spec.c_tokens,
                "shared_prefill_s": prefill_s,
                "arm_decode_s": arm_wall_s,
                "mean_nll": round(statistics.fmean(nlls), 6),
                "per_token_nll": [round(x, 6) for x in nlls],
                "amr_summary": amr_summary,
            }
            new_records.append(rec)
            with records_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _log(
                t0,
                f"  [{sample.sample_id}] {spec.name:34s}: nll={rec['mean_nll']:.4f} "
                f"amr={amr_summary.get('amr_all_layers_mean')} ({arm_wall_s:.2f}s)",
            )
            del arm_backend

        # --- Part 2: Same-HS 3-Axis Long-Context Extrapolation Diagnosis on THIS prefilled cache ---
        t_d0 = time.perf_counter()
        restore_shared_prefill_state(
            cache=cache,
            seq_len=seq_len,
            gdn_post=gdn_post,
            idx_tail_post=[],
            expected_kv_checksum=kv_checksum,
            full_attn_layers=full_attn_layers,
        )
        diag_backend = ThreeAxisDiagBackend(
            dense_inner=StaticDenseTritonGraphBackend(
                num_q_heads=num_q_heads, head_dim=head_dim, device=device
            ),
            banks=banks,
            idx_caches=idx_caches,
            target_layers=args.diag_layers,
            probe_steps=args.diag_steps,
            block_size=block_size,
        )
        adapter.set_attention_backend(diag_backend)
        max_diag_step = max(args.diag_steps) + 1
        with torch.no_grad():
            for step_idx in range(1, max_diag_step + 1):
                prev_tok = torch.tensor([[sample.eval_continuation_ids[step_idx - 1]]], dtype=torch.long, device=device)
                cp = torch.tensor([seq_len + step_idx - 1], dtype=torch.long, device=device)
                _ = model(
                    input_ids=prev_tok,
                    cache_position=cp,
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache},
                )
            synchronize(device)
        for ckpt_k, lmap in diag_backend.metrics.items():
            for lname, cmap in lmap.items():
                for cname, mmap in cmap.items():
                    dst = diag_collector.setdefault(ckpt_k, {}).setdefault(lname, {}).setdefault(cname, {})
                    for mk, vals in mmap.items():
                        dst.setdefault(mk, []).extend(vals)
        _log(t0, f"  [{sample.sample_id}] 3-Axis Same-HS Diagnosis done ({time.perf_counter() - t_d0:.2f}s)")

        del cache, idx_caches, gdn_post, idx_tails, diag_backend
        gc.collect()
        torch.cuda.empty_cache()

    # Merge with prior 004/006 records if available
    merged_records = list(new_records)
    if args.prior_records is not None and args.prior_records.exists():
        prior = [
            json.loads(line)
            for line in args.prior_records.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        merged_records = prior + new_records
        _log(t0, f"Merged {len(prior)} prior records (004/006) + {len(new_records)} new records (001/002)")

    three_axis_summary: dict[str, Any] = {}
    for ckpt_k, lmap in diag_collector.items():
        three_axis_summary[ckpt_k] = {}
        for lname, cmap in sorted(lmap.items()):
            three_axis_summary[ckpt_k][lname] = {
                cname: {mk: round(statistics.fmean(vals), 6) for mk, vals in sorted(mmap.items()) if vals}
                for cname, mmap in sorted(cmap.items())
            }

    # Save Parts 1 & 2 immediately BEFORE Part 3 micro-costs!
    report: dict[str, Any] = {
        "experiment": "s3_eval_l11_rerank_001_002_and_3axis",
        "seq_len": args.seq_len,
        "new_doc_ids": list(args.doc_ids),
        "diag_layers": list(args.diag_layers),
        "diag_steps": list(args.diag_steps),
        "quality_001_002_summary": aggregate_rerank_records(new_records),
        "quality_4book_merged_summary": aggregate_rerank_records(merged_records),
        "three_axis_extrapolation_diag": three_axis_summary,
        "l11_micro_costs": None,
    }
    report_path = out_dir / "l11_rerank_4book_and_3axis_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(t0, f"Saved Parts 1 & 2 report -> {report_path}")

    # --- Part 3: L11 Per-Component CUDA-Event Micro-Cost Benchmark (within remaining budget) ---
    if time.perf_counter() - t0 < args.max_wall_s - 25.0:
        _log(t0, "Running L11 per-component CUDA-event micro-cost benchmark at L=131072...")
        micro_costs = benchmark_l11_rerank_micro_costs(
            bank=bank_arm3,
            full_attn_layers=full_attn_layers,
            seq_len=args.seq_len,
            budgets=args.budgets,
            device=device,
        )
        report["l11_micro_costs"] = micro_costs
        _log(t0, f"L11 micro-costs completed: {json.dumps(micro_costs)}")
    else:
        _log(t0, "Skipped Part 3 micro-costs due to wall guard.")

    total_wall_s = round(time.perf_counter() - t0, 3)
    est_cost_usd = round(total_wall_s * A100_80GB_USD_PER_SEC, 4)
    report["wall_s"] = total_wall_s
    report["est_function_cost_usd"] = est_cost_usd
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    adapter.uninstall(model)
    _log(t0, f"DONE wall_s={total_wall_s:.2f}s est_function_cost=${est_cost_usd:.4f} -> {report_path}")


if __name__ == "__main__":
    main()
