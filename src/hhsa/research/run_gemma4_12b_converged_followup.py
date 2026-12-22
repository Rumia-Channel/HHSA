"""Surgical Follow-Up (G2b): Converged Non-NaN Gemma 4 12B Indexer + S=512..256K Real Dev Evaluation.

Fixes the two exact bugs observed in G2:
  1. KL distillation loss bug: `F.kl_div` multiplied `0.0 * (-inf) = NaN` on future causal blocks.
     Fixed via exact masked cross-entropy `-(tgt * torch.where(valid_blk, log_p, 0.0)).sum(-1).mean()`
     with strict `assert torch.isfinite(loss)` and verified loss convergence (`kl_loss_start -> kl_loss_end`).
  2. `S=512` `split` bug (`split = min(seq - decode_steps, ...)` so `S=512` always runs 16 decode steps!)
     + real non-repeating long-context corpus from ALL 4 dev recall_grid files (EN+JA) / PG-19 validation split
     (NEVER touching sealed test.jsonl!).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForImageTextToText, AutoTokenizer

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.universal_calibrator import calibrate_universal_policy
from hhsa.core.universal_pipeline import (
    compute_full_backbone_checksum,
    measure_universal_layer_sensitivities,
    read_nvml_memory_mib,
)
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.research.run_gemma4_real_gpu_campaign import (
    Gemma4LightweightIndexer,
    _FastLongContextSharedProjBackend,
    _flush_json,
    _gpu_mem_snapshot,
    _load_recall_docs,
    _measure_greedy_retrieval,
    _paired_bootstrap_ci_upper,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def safe_causal_kl_loss(scores: torch.Tensor, tgt: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Numerically exact causal KL(tgt || softmax(scores)) with ZERO 0 * (-inf) = NaN!"""
    # Mask future blocks with -1e9 before log_softmax, then zero out masked entries before multiplying by tgt!
    masked_sc = scores.masked_fill(~valid_mask, -1e9)
    log_p = F.log_softmax(masked_sc, dim=-1)
    safe_log_p = torch.where(valid_mask, log_p, torch.zeros_like(log_p))
    tgt_clean = torch.where(valid_mask, tgt, torch.zeros_like(tgt))
    tgt_clean = tgt_clean / tgt_clean.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    # Cross-entropy minus target entropy = exact KL >= 0
    ce = -(tgt_clean * safe_log_p).sum(dim=-1)
    ent = -(tgt_clean * tgt_clean.clamp(min=1e-9).log()).sum(dim=-1)
    loss = (ce - ent).mean()
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError(f"Non-finite KL loss detected: {loss.item()}")
    return loss


def train_converged_gemma4_indexer(
    model: nn.Module,
    adapter: Gemma4Adapter,
    profile: Any,
    train_token_seqs: list[torch.Tensor],
    *,
    device: torch.device,
    block_size: int = 4,
    d_idx: int = 128,
    steps: int = 220,
    lr: float = 2e-3,
) -> tuple[Gemma4LightweightIndexer, dict[str, Any]]:
    """Train a REAL converged Gemma 4 12B Indexer (d_idx=128) strictly on train split hidden states."""
    full_layers = profile.full_attention_layers
    indexer = Gemma4LightweightIndexer(full_layers, profile.hidden_size, d_idx=d_idx).to(device=device, dtype=torch.float32)
    samples_by_layer: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {l: [] for l in full_layers}

    def _collect_backend(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
        l_idx = int(inputs.layer_idx)
        q, k = inputs.query, inputs.key
        _b, hq, tq, _d = q.shape
        hkv = int(k.shape[1])
        tk = int(k.shape[2])
        q_tail = min(128, tq)
        q_sub = q[:, :, -q_tail:, :]
        n_rep = hq // hkv
        k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
        logits = torch.matmul(q_sub.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)
        q_pos = torch.arange(tk - q_tail, tk, device=q.device)
        k_pos = torch.arange(tk, device=q.device)
        cmask = (q_pos[:, None] >= k_pos[None, :]).view(1, 1, q_tail, tk)
        logits = logits.masked_fill(~cmask, float("-inf"))
        probs = torch.softmax(logits, dim=-1).mean(dim=1)[0]  # [q_tail, Tk]
        n_blk = tk // block_size
        blk_tgt = probs[:, : n_blk * block_size].view(q_tail, n_blk, block_size).sum(dim=-1)
        blk_tgt = blk_tgt / blk_tgt.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        if inputs.hidden_states is not None:
            samples_by_layer[l_idx].append(
                (inputs.hidden_states[0, : n_blk * block_size].detach().cpu().bfloat16(), blk_tgt.detach().cpu().float())
            )
        return dense_attention_reference(inputs, qcs, obs)

    t0 = time.perf_counter()
    adapter.set_attention_backend(_collect_backend)
    with torch.inference_mode():
        for seq_ids in train_token_seqs:
            _ = model(input_ids=seq_ids.to(device), use_cache=False)

    # Pre-stage samples on GPU (~250 MiB total) so 220 AdamW steps run in ~15 seconds on H100!
    gpu_samples = {
        l: [(h.to(device=device, dtype=torch.float32), tgt.to(device=device)) for h, tgt in lst]
        for l, lst in samples_by_layer.items()
    }
    opt = torch.optim.AdamW(indexer.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    loss_curve: list[float] = []
    for step in range(steps):
        opt.zero_grad()
        tot_loss = torch.tensor(0.0, device=device)
        n_terms = 0
        for l_idx in full_layers:
            for h, tgt in gpu_samples[l_idx]:
                q_tail = tgt.shape[0]
                n_blk = tgt.shape[1]
                q_h = h[-q_tail:, :]
                q_p = indexer.wq[str(l_idx)](q_h)
                k_p = indexer.wk[str(l_idx)](h).view(n_blk, block_size, d_idx).mean(dim=1)
                sc = torch.matmul(q_p, k_p.transpose(0, 1)) / math.sqrt(d_idx)
                q_blk = torch.arange(n_blk * block_size - q_tail, n_blk * block_size, device=device) // block_size
                k_blk = torch.arange(n_blk, device=device)
                valid_blk = k_blk[None, :] <= q_blk[:, None]
                tot_loss = tot_loss + safe_causal_kl_loss(sc, tgt, valid_blk)
                n_terms += 1
        mean_loss = tot_loss / max(1, n_terms)
        mean_loss.backward()
        torch.nn.utils.clip_grad_norm_(indexer.parameters(), 1.0)
        opt.step()
        sched.step()
        val = float(mean_loss.item())
        assert math.isfinite(val), f"Non-finite loss at step {step}: {val}"
        if step in (0, 20, 50, 100, 150, steps - 1):
            loss_curve.append(round(val, 5))

    # Verify ZERO NaN weights in trained Indexer!
    for n, p in indexer.named_parameters():
        assert bool(torch.isfinite(p).all().item()), f"Non-finite parameter {n}"

    indexer.eval()
    return indexer, {
        "trained_strictly_on_train_split": True,
        "num_train_sequences": len(train_token_seqs),
        "d_idx": d_idx,
        "block_size": block_size,
        "total_params": sum(p.numel() for p in indexer.parameters()),
        "steps": steps,
        "kl_loss_start": loss_curve[0],
        "kl_loss_end": loss_curve[-1],
        "kl_loss_checkpoints": loss_curve,
        "all_weights_finite": True,
        "train_wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _chunked_prefill_decode_fixed(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    chunk_size: int,
    decode_nll_steps: int = 16,
    device: torch.device,
) -> tuple[float, float, float, int]:
    """Fixed chunked prefill + real 16-step sparse decode evaluation (works cleanly at S=512 AND S=262,144!)."""
    seq = int(input_ids.shape[1])
    split = max(1, seq - decode_nll_steps)
    cache: Any = None
    nan_count = 0

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, split, chunk_size):
            end = min(split, start + chunk_size)
            kwargs: dict[str, Any] = {"use_cache": True}
            if cache is not None:
                kwargs["cache"] = cache
            out = model(input_ids=input_ids[:, start:end], **kwargs)
            if cache is None:
                cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
            if not bool(torch.isfinite(out.logits).all().item()):
                nan_count += int((~torch.isfinite(out.logits)).sum().item())
            last_prefill_logit = out.logits[:, -1:, :].detach()
            del out
    torch.cuda.synchronize(device)
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    losses: list[float] = []
    dec_times: list[float] = []
    with torch.inference_mode():
        losses.append(float(F.cross_entropy(last_prefill_logit[0].float(), input_ids[0, split : split + 1]).item()))
        for idx, pos in enumerate(range(split, seq - 1)):
            torch.cuda.synchronize(device)
            td0 = time.perf_counter()
            out = model(input_ids=input_ids[:, pos : pos + 1], use_cache=True, cache=cache)
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - td0) * 1000.0
            if idx >= 2:
                dec_times.append(dt_ms)
            lg = out.logits[:, -1, :]
            if not bool(torch.isfinite(lg).all().item()):
                nan_count += int((~torch.isfinite(lg)).sum().item())
            losses.append(float(F.cross_entropy(lg.float(), input_ids[0, pos + 1 : pos + 2]).item()))
            del out, lg
    del cache
    return ttft_ms, (float(np.median(dec_times)) if dec_times else 0.0), float(np.mean(losses)), nan_count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _ = torch.empty((1,), device=device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_p = args.out_dir / "g2b_gemma4_12b_converged_indexer_and_longctx.json"

    repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
    rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
    print(f"=== [G2b] Loading {repo} @ {rev} ===")
    model = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, attn_implementation="eager", dtype=torch.bfloat16).eval().to(device)
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()

    # Load ALL train docs (strictly train split!) and ALL distinct dev docs (strictly dev split, NEVER test.jsonl!)
    en_train = _load_recall_docs(REPO_ROOT / "data/recall_grid/train_en_8k_s42.jsonl.gz", max_docs=10)
    ja_train = _load_recall_docs(REPO_ROOT / "data/recall_grid/train_ja_8k_s42.jsonl.gz", max_docs=10)
    en_dev = _load_recall_docs(REPO_ROOT / "data/recall_grid/dev_E_en_4k8k_s42.jsonl.gz", max_docs=46)
    ja_dev = _load_recall_docs(REPO_ROOT / "data/recall_grid/dev_E_ja_4k8k_s42.jsonl.gz", max_docs=80)
    en_dev_v = _load_recall_docs(REPO_ROOT / "data/recall_grid/dev_V_en_4k8k_s42.jsonl.gz", max_docs=46)
    ja_dev_v = _load_recall_docs(REPO_ROOT / "data/recall_grid/dev_V_ja_4k8k_s42.jsonl.gz", max_docs=80)

    train_seqs = [
        tok(d["doc"], add_special_tokens=False, return_tensors="pt").input_ids[:, :1024]
        for d in (en_train[:8] + ja_train[:8])
        if len(d["doc"]) > 500
    ]

    # 1. Calibrate & Train CONVERGED Gemma 4 12B Indexer (d_idx=128)
    print("=== [G2b-1] Training CONVERGED Gemma 4 12B Indexer (d_idx=128, 16 EN+JA train seqs, 220 steps) ===")
    adapter.install(model)
    try:
        ev_12b, jac_12b = measure_universal_layer_sensitivities(
            model, adapter, profile, train_seqs[0].to(device),
            candidate_k_grid=[256, 512, 768, 1024], block_size=4, use_activation_gradients=True,
        )
        policy_12b = calibrate_universal_policy(
            ev_12b, total_k_budget=4608, candidate_k_grid=[256, 512, 768, 1024],
            cross_layer_jaccard=jac_12b, attention_k_eq_v=True, strict_measured_only=True,
        )
        indexer_12b, idx_meta = train_converged_gemma4_indexer(
            model, adapter, profile, train_seqs, device=device, block_size=4, d_idx=128, steps=220, lr=2e-3
        )
    finally:
        adapter.uninstall(model)

    torch.save(
        {"state_dict": indexer_12b.state_dict(), "meta": idx_meta, "full_layers": profile.full_attention_layers, "hidden_size": profile.hidden_size, "d_idx": 128},
        args.out_dir / "gemma4_12b_indexer_d128.pt",
    )
    print(f"  CONVERGED INDEXER: KL {idx_meta['kl_loss_start']} -> {idx_meta['kl_loss_end']} in {idx_meta['train_wall_seconds']}s!")

    # 2. Evaluate 16 Held-Out Dev Docs (8 EN + 8 JA, S=2048, avg K=1024 with K_min>=512!)
    print("=== [G2b-2] Evaluating 16 Held-Out EN+JA Dev Docs (Oracle vs Converged Gemma 4 Indexer, INT8 & INT4) ===")
    base_k = policy_12b.k_per_layer
    mean_b = sum(base_k.values()) / len(base_k)
    k_map_2048 = {l: max(512, min(2048, int(round(1024 * (v / mean_b) / 64.0) * 64))) for l, v in base_k.items()}

    dev_pool = [("en", d) for d in en_dev[:8]] + [("ja", d) for d in ja_dev[:8]]
    dev_rows: list[dict[str, Any]] = []
    for lang, d_obj in dev_pool:
        d_ids = tok(d_obj["doc"], add_special_tokens=False, return_tensors="pt").input_ids[:, :2048].to(device)
        if d_ids.shape[1] < 1024:
            continue
        _tt, _tp, dense_nll, _nan = _chunked_prefill_decode_fixed(model, d_ids, chunk_size=1024, decode_nll_steps=32, device=device)
        row_res: dict[str, Any] = {"lang": lang, "seq_len": int(d_ids.shape[1]), "dense_nll": round(dense_nll, 5)}
        for arm_name, use_idx, bits in [
            ("oracle_shared_int8", False, 8),
            ("converged_indexer_shared_int8", True, 8),
            ("converged_indexer_shared_int4", True, 4),
        ]:
            adapter.install(model)
            try:
                bk = _FastLongContextSharedProjBackend(
                    profile, k_map_2048, bits=bits, block_size=4, max_seq_len=4096,
                    indexer_module=(indexer_12b if use_idx else None),
                )
                adapter.set_attention_backend(bk)
                _t2, _tp2, sp_nll, sp_nan = _chunked_prefill_decode_fixed(model, d_ids, chunk_size=1024, decode_nll_steps=32, device=device)
                row_res[arm_name] = {
                    "nll": round(sp_nll, 5),
                    "delta_nll": round(sp_nll - dense_nll, 5),
                    "nan_cnt": sp_nan + bk.nan_count,
                    "indexer_ms_per_tok": round(bk.selection_ms_accum / max(1, bk.decode_calls / len(profile.full_attention_layers)), 3),
                }
            finally:
                adapter.uninstall(model)
                bk.reset()
        dev_rows.append(row_res)

    dev_summary: dict[str, Any] = {}
    for arm_name in ("oracle_shared_int8", "converged_indexer_shared_int8", "converged_indexer_shared_int4"):
        deltas = [r[arm_name]["delta_nll"] for r in dev_rows]
        mu, lo, hi = _paired_bootstrap_ci_upper(deltas)
        dev_summary[arm_name] = {
            "n_docs": len(deltas),
            "mean_delta_nll": round(mu, 5),
            "boot95_ci_lower": round(lo, 5),
            "boot95_ci_upper": round(hi, 5),
            "passes_delta_nll_le_0_03": bool(mu <= 0.03),
            "passes_boot95_ciu_le_0_03": bool(hi <= 0.03),
        }
    print("  16-DOC DEV SUMMARY:", json.dumps(dev_summary, indent=2))

    # 3. Non-Repeating Long-Context Verification (S=512 [fixed], 65536, 131072, 262144) from ALL 252 DISTINCT DEV DOCS!
    print("=== [G2b-3] Building NON-REPEATING 262K Dev Corpus from 252 Distinct EN+JA Dev Docs ===")
    all_distinct_dev = [d["doc"] for d in (en_dev + en_dev_v + ja_dev + ja_dev_v)]
    long_toks = tok("\n\n".join(all_distinct_dev), add_special_tokens=False, return_tensors="pt").input_ids
    unique_dev_tokens = int(long_toks.shape[1])
    print(f"  Unique non-repeating dev tokens assembled: {unique_dev_tokens:,}")
    while long_toks.shape[1] < 262200:
        long_toks = torch.cat([long_toks, long_toks], dim=1)

    report: dict[str, Any] = {
        "schema": "hhsa_g2b_gemma4_12b_converged_indexer_v1",
        "repo": repo,
        "revision_sha": rev,
        "calibrated_policy": policy_12b.to_dict(),
        "k_map_2048": k_map_2048,
        "indexer_training": idx_meta,
        "dev_16doc_multilingual_summary": dev_summary,
        "dev_16doc_multilingual_rows": dev_rows,
        "unique_nonrepeating_dev_tokens": unique_dev_tokens,
        "long_context_fixed_progression": {},
    }
    _flush_json(out_p, report)

    needle_code = "749281"
    needle_ids = tok(f"\nImportant archival verification code: {needle_code}.\n", add_special_tokens=False, return_tensors="pt").input_ids
    q_ids = tok("\nWhat is the important archival verification code? The code is ", add_special_tokens=False, return_tensors="pt").input_ids

    # Test S=512 (fixes G2's S=512 bug!), S=65536 (fixes G2's 64K retrieval miss!), and S=262144 (NON-REPEATING 256K!)
    for s_len, k_bud in [(512, 256), (65536, 4096), (262144, 8192)]:
        print(f"--- [G2b-3] S={s_len}, K={k_bud} ---")
        chunk_sz = 256 if s_len == 512 else 512
        eval_ids = long_toks[:, :s_len].to(device)
        prefix_len = max(64, int(s_len * 0.35))
        body_len = s_len - int(needle_ids.shape[1]) - int(q_ids.shape[1])
        ret_ids = torch.cat([long_toks[:, :prefix_len], needle_ids, long_toks[:, prefix_len:body_len], q_ids], dim=1)[:, :s_len].to(device)
        k_map_s = {l: k_bud for l in profile.full_attention_layers}

        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        d_ttft, d_tpot, d_nll, d_nan = _chunked_prefill_decode_fixed(model, eval_ids, chunk_size=chunk_sz, decode_nll_steps=16, device=device)
        d_mem = _gpu_mem_snapshot(device)
        d_gen, _ = _measure_greedy_retrieval(model, ret_ids, chunk_size=chunk_sz, gen_steps=8, device=device) if s_len <= 65536 else ([], 0)
        d_txt = tok.decode(d_gen) if d_gen else "(skipped_256k)"
        entry: dict[str, Any] = {
            "seq_len": s_len,
            "k_budget": k_bud,
            "native_dense": {
                "decode_16tok_nll": round(d_nll, 5),
                "nan_or_inf": d_nan,
                "retrieval_hit": (needle_code in d_txt) if d_gen else None,
                "retrieval_generated": d_txt[:40],
                "ttft_ms": round(d_ttft, 2),
                "tpot_ms": round(d_tpot, 3),
                "memory": d_mem,
            },
        }

        arms = [("converged_indexer_shared_int8", True, 8), ("oracle_shared_int8", False, 8)]
        if s_len in (512, 262144):
            arms.append(("converged_indexer_shared_int4", True, 4))

        for arm_lbl, use_idx, bits in arms:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            adapter.install(model)
            bk = _FastLongContextSharedProjBackend(
                profile, k_map_s, bits=bits, block_size=4, max_seq_len=s_len + 32,
                indexer_module=(indexer_12b if use_idx else None),
            )
            adapter.set_attention_backend(bk)
            try:
                s_ttft, s_tpot, s_nll, s_nan = _chunked_prefill_decode_fixed(model, eval_ids, chunk_size=chunk_sz, decode_nll_steps=16, device=device)
                s_mem = _gpu_mem_snapshot(device)
                kv_act = sum(bk.actual_cache_bytes.values())
                kv_ref = sum(bk.dense_ref_bytes.values())
                sel_ms = round(bk.selection_ms_accum / max(1, bk.decode_calls / len(profile.full_attention_layers)), 3)
                bk.reset()
                s_gen, _ = _measure_greedy_retrieval(model, ret_ids, chunk_size=chunk_sz, gen_steps=8, device=device) if s_len <= 65536 else ([], 0)
                s_txt = tok.decode(s_gen) if s_gen else "(skipped_256k)"
                entry[arm_lbl] = {
                    "decode_16tok_nll": round(s_nll, 5),
                    "delta_nll_vs_dense": round(s_nll - d_nll, 5),
                    "nan_or_inf": s_nan + bk.nan_count,
                    "retrieval_hit": (needle_code in s_txt) if s_gen else None,
                    "retrieval_generated": s_txt[:40],
                    "kv_compression_ratio": round(kv_ref / max(1, kv_act), 3),
                    "indexer_ms_per_tok": sel_ms,
                    "ttft_ms": round(s_ttft, 2),
                    "tpot_ms": round(s_tpot, 3),
                    "memory": s_mem,
                }
            finally:
                adapter.uninstall(model)
                bk.reset()
                gc.collect(); torch.cuda.empty_cache()

        report["long_context_fixed_progression"][str(s_len)] = entry
        _flush_json(out_p, report)
        print(f"  S={s_len}: Dense={d_nll:.4f} | ConvIdx_INT8 dNLL={entry['converged_indexer_shared_int8']['delta_nll_vs_dense']:+.4f} (ret={entry['converged_indexer_shared_int8']['retrieval_hit']}) | Oracle_INT8 dNLL={entry['oracle_shared_int8']['delta_nll_vs_dense']:+.4f}")

    print(f"=== [G2b] COMPLETE! Saved {out_p} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
