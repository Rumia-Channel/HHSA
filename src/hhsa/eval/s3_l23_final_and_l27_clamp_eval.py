"""Integrated lightweight 128K evaluation:
  Priority 1: Complete 4-book L23 Re-ranking (001 & 006; reuses 002 & 004 from s3_diag_l23_l27_128k).
  Priority 2: Measure Full-Model CUDA Graph Decode speed for L11+L23 Re-ranking (K2048 w/ L7c8k, K4096 w/o clamp)
              reusing 006's live KV cache (zero extra prefill).
  Priority 3: Limited E2E verification of L27 8K/16K relative distance clamp on 002 & 004 on top of L11+L23 Re-ranking.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, StaticCache

from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.cache.hybrid_static_graph import (
    StaticFusedSparseBackend,
    snapshot_gdn_states,
)
from hhsa.cache.static_candidate_cache import StaticIndexerKVCache
from hhsa.core.indexer import IndexerBank
from hhsa.eval.e2e_benchmark import HOSTS
from hhsa.eval.s1_stage_b_optimized import (
    DEFAULT_F2L,
    AuditedFullModelGraphRunner,
    StaticDenseTritonGraphBackend,
    _log,
    _summarize_samples,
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
from hhsa.eval.s3_l11_rerank_eval import _DualBankPrefillBackend
from hhsa.eval.s3_l23_l27_diag import (
    L23L27InterventionBackend,
    compute_dense_fidelity_metrics,
)
from hhsa.utils.device import synchronize


@dataclass(frozen=True)
class EvalArm:
    name: str
    k_tokens: int
    c_tokens: int
    rerank_followers: tuple[int, ...]
    clamp_map: dict[int, int] | None


def build_p1_l23_arms() -> list[EvalArm]:
    """Priority 1 arms on 001 & 006 to complete 4-book L23 Re-ranking (reusing 002/004)."""
    return [
        EvalArm("k2048_c8192_l7c8k_base", 2048, 8192, (11,), {7: 8192}),
        EvalArm("k2048_c8192_l7c8k_l23_rerank", 2048, 8192, (11, 23), {7: 8192}),
        EvalArm("k4096_c16384_noc_base", 4096, 16384, (11,), None),
        EvalArm("k4096_c16384_noc_l23_rerank", 4096, 16384, (11, 23), None),
    ]


def build_p3_l27_clamp_arms() -> list[EvalArm]:
    """Priority 3 limited L27 8K/16K clamp E2E arms on 002 & 004 on top of L11+L23 Re-ranking."""
    return [
        EvalArm("k2048_c8192_l7c8k_l23r_l27c8k", 2048, 8192, (11, 23), {7: 8192, 27: 8192}),
        EvalArm("k2048_c8192_l7c8k_l23r_l27c16k", 2048, 8192, (11, 23), {7: 8192, 27: 16384}),
        EvalArm("k4096_c16384_noc_l23r_l27c8k", 4096, 16384, (11, 23), {27: 8192}),
        EvalArm("k4096_c16384_noc_l23r_l27c16k", 4096, 16384, (11, 23), {27: 16384}),
    ]


@torch.no_grad()
def _run_book_arms(
    *,
    model: torch.nn.Module,
    adapter: Qwen35Adapter,
    bank: IndexerBank,
    cache_argument: str,
    full_attn_layers: list[int],
    num_q_heads: int,
    head_dim: int,
    block_size: int,
    sample: QualitySample,
    max_cache_len: int,
    unrot_layers: tuple[int, ...],
    arms: Sequence[EvalArm],
    amr_stride: int,
    records_jsonl: Path,
    device: torch.device,
    t0: float,
    max_wall_s: float,
    keep_cache_for_speed: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    seq_len = len(sample.prompt_ids)
    cont_ids = sample.eval_continuation_ids
    doc_id = str(sample.metadata["doc_id"])
    prompt_t = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)

    idx_cache = StaticIndexerKVCache(
        active_layers=full_attn_layers,
        max_cache_len=max_cache_len,
        block_size=block_size,
        num_k_heads=int(bank.config.num_k_heads),
        head_dim=int(bank.config.head_dim),
        dtype=torch.bfloat16,
        device=device,
        unrot_layers=unrot_layers,
    )
    cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
    t_pre0 = time.perf_counter()
    adapter.set_attention_backend(_DualBankPrefillBackend({"arm": bank}, {"arm": idx_cache}))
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
    idx_tail_post = snapshot_indexer_cache_tail(idx_cache, start_blk)
    kv_checksum = compute_kv_prefix_checksum(cache, full_attn_layers, seq_len)

    # Dense reference
    restore_shared_prefill_state(
        cache=cache,
        seq_len=seq_len,
        gdn_post=gdn_post,
        idx_tail_post=[],
        expected_kv_checksum=kv_checksum,
        full_attn_layers=full_attn_layers,
    )
    adapter.set_attention_backend(
        StaticDenseTritonGraphBackend(num_q_heads=num_q_heads, head_dim=head_dim, device=device)
    )
    dense_logits_cpu: list[torch.Tensor] = [logits_pre_fp32]
    dense_nlls: list[float] = [
        float(F.cross_entropy(logits_pre_fp32, torch.tensor([cont_ids[0]], dtype=torch.long)).item())
    ]
    for step_idx in range(len(cont_ids) - 1):
        inp = torch.tensor([[cont_ids[step_idx]]], dtype=torch.long, device=device)
        cp = torch.tensor([seq_len + step_idx], dtype=torch.long, device=device)
        step_out = model(
            input_ids=inp,
            cache_position=cp,
            use_cache=True,
            logits_to_keep=1,
            **{cache_argument: cache},
        )
        lg = step_out.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
        dense_logits_cpu.append(lg)
        dense_nlls.append(
            float(F.cross_entropy(lg, torch.tensor([cont_ids[step_idx + 1]], dtype=torch.long)).item())
        )
    _log(t0, f"L={seq_len} {doc_id[:20]} dense_bf16: nll={statistics.fmean(dense_nlls):.4f} (prefill={prefill_s}s)")

    out_records: list[dict[str, Any]] = []
    for arm in arms:
        if time.perf_counter() - t0 > max_wall_s - 5.0:
            _log(t0, f"Hit wall guard before {arm.name} on {doc_id}; stopping cleanly.")
            break
        restore_shared_prefill_state(
            cache=cache,
            seq_len=seq_len,
            gdn_post=gdn_post,
            idx_tail_post=idx_tail_post,
            expected_kv_checksum=kv_checksum,
            full_attn_layers=full_attn_layers,
        )
        inner = StaticFusedSparseBackend(
            indexer_bank=bank,
            full_attention_layers=full_attn_layers,
            follower_to_leader=dict(DEFAULT_F2L),
            rerank_followers=arm.rerank_followers,
            leader_rel_dist_clamp=arm.clamp_map,
            max_cache_len=max_cache_len,
            token_budget=arm.k_tokens,
            candidate_budget=arm.c_tokens,
            mandatory_sink_blocks=1,
            enforce_sink_in_sel=True,
            dtype=torch.bfloat16,
            device=device,
            enable_partial_graph=False,
            kivi_num_splits=1,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
        )
        arm_backend = L23L27InterventionBackend(
            inner,
            shared_indexer_cache=idx_cache,
            l23_mode="rerank" if 23 in arm.rerank_followers else "shared",
            l27_mode="learned",
            measure_amr=True,
            amr_stride=amr_stride,
        )
        arm_backend.reset_arm_state()
        adapter.set_attention_backend(arm_backend)

        t_a0 = time.perf_counter()
        cand_logits_cpu: list[torch.Tensor] = [logits_pre_fp32]
        cand_nlls: list[float] = [dense_nlls[0]]
        for step_idx in range(len(cont_ids) - 1):
            inp = torch.tensor([[cont_ids[step_idx]]], dtype=torch.long, device=device)
            cp = torch.tensor([seq_len + step_idx], dtype=torch.long, device=device)
            step_out = model(
                input_ids=inp,
                cache_position=cp,
                use_cache=True,
                logits_to_keep=1,
                **{cache_argument: cache},
            )
            lg = step_out.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
            cand_logits_cpu.append(lg)
            cand_nlls.append(
                float(F.cross_entropy(lg, torch.tensor([cont_ids[step_idx + 1]], dtype=torch.long)).item())
            )
        synchronize(device)
        arm_s = round(time.perf_counter() - t_a0, 3)

        fidelity = compute_dense_fidelity_metrics(cand_logits_cpu, dense_logits_cpu, cand_nlls, dense_nlls)
        amr_summary = arm_backend.tracker.summary()
        rec = {
            "record_type": "l23_final_l27_clamp",
            "seq_len": seq_len,
            "doc_id": doc_id,
            "arm": arm.name,
            "k_tokens": arm.k_tokens,
            "c_tokens": arm.c_tokens,
            "rerank_followers": list(arm.rerank_followers),
            "clamp_map": arm.clamp_map,
            "mean_nll": round(statistics.fmean(cand_nlls), 6),
            "dense_mean_nll": round(statistics.fmean(dense_nlls), 6),
            "per_token_nll": [round(x, 6) for x in cand_nlls],
            "fidelity_vs_dense": fidelity,
            "amr_summary": amr_summary,
            "arm_decode_s": arm_s,
        }
        out_records.append(rec)
        with records_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
        pl = amr_summary.get("per_layer", {})
        _log(
            t0,
            f"L={seq_len} {doc_id[:20]} {arm.name:36s}: dNLL={fidelity['signed_delta_nll']:+.4f} "
            f"L1={fidelity['l1_nll_error_vs_dense']:.4f} KL={fidelity['mean_logit_kl_vs_dense']:.4f} "
            f"L23={pl.get('L23', {}).get('amr_mean')} L27={pl.get('L27', {}).get('amr_mean')} "
            f"L31={pl.get('L31', {}).get('amr_mean')} ({arm_s:.2f}s)",
        )
        del arm_backend, inner, cand_logits_cpu

    del dense_logits_cpu
    if keep_cache_for_speed:
        state = {
            "cache": cache,
            "idx_cache": idx_cache,
            "gdn_post": gdn_post,
            "idx_tail_post": idx_tail_post,
            "kv_checksum": kv_checksum,
            "first_tok": torch.tensor([[cont_ids[0]]], dtype=torch.long, device=device),
            "seq_len": seq_len,
        }
        return out_records, state

    del cache, idx_cache, gdn_post, idx_tail_post
    gc.collect()
    torch.cuda.empty_cache()
    return out_records, None


@torch.no_grad()
def _benchmark_l11_l23_cuda_graph_speed(
    *,
    model: torch.nn.Module,
    adapter: Qwen35Adapter,
    bank: IndexerBank,
    cache_state: dict[str, Any],
    cache_argument: str,
    vocab_size: int,
    full_attn_layers: list[int],
    num_q_heads: int,
    head_dim: int,
    max_cache_len: int,
    gen_tokens: int,
    repeats: int,
    device: torch.device,
    t0: float,
) -> dict[str, Any]:
    configs: list[tuple[str, int, int, dict[int, int] | None]] = [
        ("l11_l23_rerank_l7clamp8k_k2048_c8192", 2048, 8192, {7: 8192}),
        ("l11_l23_rerank_none_k4096_c16384", 4096, 16384, None),
    ]
    results: dict[str, Any] = {}
    cache = cache_state["cache"]
    idx_cache = cache_state["idx_cache"]
    gdn_post = cache_state["gdn_post"]
    idx_tail_post = cache_state["idx_tail_post"]
    kv_checksum = cache_state["kv_checksum"]
    first_tok = cache_state["first_tok"]
    seq_len = int(cache_state["seq_len"])

    for vname, k_tok, c_tok, clamp_map in configs:
        restore_shared_prefill_state(
            cache=cache,
            seq_len=seq_len,
            gdn_post=gdn_post,
            idx_tail_post=idx_tail_post,
            expected_kv_checksum=kv_checksum,
            full_attn_layers=full_attn_layers,
        )
        backend = StaticFusedSparseBackend(
            indexer_bank=bank,
            full_attention_layers=full_attn_layers,
            follower_to_leader=dict(DEFAULT_F2L),
            rerank_followers=(11, 23),
            leader_rel_dist_clamp=clamp_map,
            max_cache_len=max_cache_len,
            token_budget=k_tok,
            candidate_budget=c_tok,
            mandatory_sink_blocks=1,
            enforce_sink_in_sel=True,
            dtype=torch.bfloat16,
            device=device,
            enable_partial_graph=False,
            kivi_num_splits=1,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
        )
        backend.indexer_cache = idx_cache
        backend.candidate_buf.reset()
        backend.gpu_q_pos.zero_()
        adapter.set_attention_backend(backend)

        runner = AuditedFullModelGraphRunner(
            model,
            cache=cache,
            cache_argument=cache_argument,
            device=device,
            vocab_size=vocab_size,
            capture_logits=False,
        )
        audit = runner.capture(first_tok, start_pos=seq_len, warmup_steps=2)
        if not audit.captured or audit.fallback_to_eager:
            raise RuntimeError(f"CUDA Graph capture failed for {vname}: {audit}")

        ms_runs: list[float] = []
        for _ in range(repeats):
            restore_shared_prefill_state(
                cache=cache,
                seq_len=seq_len,
                gdn_post=gdn_post,
                idx_tail_post=idx_tail_post,
                expected_kv_checksum=kv_checksum,
                full_attn_layers=full_attn_layers,
            )
            runner.reset_cursor(first_tok, seq_len)
            synchronize(device)
            t_r0 = time.perf_counter()
            for _ in range(gen_tokens):
                _ = runner.replay()
            synchronize(device)
            ms_runs.append(((time.perf_counter() - t_r0) * 1000.0) / gen_tokens)

        stat = _summarize_samples(ms_runs)
        results[vname] = {
            "graph_captured": True,
            "rerank_followers": [11, 23],
            "leader_rel_dist_clamp": clamp_map,
            "k_tokens": k_tok,
            "c_tokens": c_tok,
            "gen_tokens": gen_tokens,
            "repeats": repeats,
            "decode_ms_per_tok": stat,
        }
        _log(
            t0,
            f"SPEED L={seq_len} {vname:38s}: median={stat['median']:.3f} ms/tok "
            f"(std={stat['std']:.3f}, graph=True)",
        )
        del runner, backend
    return results


def _make_sample(tokenizer: Any, doc: dict[str, Any], doc_id: str, seq_len: int, nll_eval_tokens: int, seed: int) -> QualitySample:
    need = seq_len + nll_eval_tokens
    toks = tokenizer.encode(doc["text"][:750_000], add_special_tokens=False)
    if len(toks) < need:
        toks = tokenizer.encode(doc["text"], add_special_tokens=False)
    return QualitySample(
        sample_id=f"pg19_dev_{doc_id}_L{seq_len}",
        task="paired_nll",
        seq_len=seq_len,
        split="dev",
        seed=seed,
        prompt_ids=toks[:seq_len],
        eval_continuation_ids=toks[seq_len:need],
        metadata={"doc_id": doc_id, "title": str(doc.get("title", ""))},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Integrated 128K L23 Re-ranking 4-book + Speed + L27 Clamp E2E Eval.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--nll-eval-tokens", type=int, default=32)
    parser.add_argument("--amr-stride", type=int, default=8)
    parser.add_argument("--speed-gen-tokens", type=int, default=32)
    parser.add_argument("--speed-repeats", type=int, default=3)
    parser.add_argument("--max-wall-s", type=float, default=225.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_jsonl = out_dir / "l23_final_l27_clamp_records.jsonl"
    if records_jsonl.exists():
        records_jsonl.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    host = HOSTS["qwen35-9b"]
    model_dir = Path(args.model_root) / host.repo / host.revision
    _log(t0, f"Loading Qwen3.5-9B-Base and checkpoint {args.checkpoint}")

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
    vocab_size = int(text_cfg.vocab_size)
    full_attn_layers = [
        i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"
    ]
    cache_argument = host.cache_argument

    bank, _ = IndexerBank.load_checkpoint(args.checkpoint, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()
    block_size = int(bank.config.block_size)

    adapter = Qwen35Adapter()
    adapter.install(model)

    docs, _ = load_split_documents(args.corpus_dir, "dev")
    docs_by_id = {str(d.get("doc_id")): d for d in docs}
    max_cache_len = args.seq_len + max(args.nll_eval_tokens, args.speed_gen_tokens) + 32

    all_records: list[dict[str, Any]] = []
    speed_results: dict[str, Any] = {}

    # --- PRIORITY 1: 001 & 006 for 4-book L23 Re-ranking completion ---
    p1_docs = [
        ("pg19_validation_001_bfb98bc955", False),
        ("pg19_validation_006_de32b3713d", True),  # keep cache for Priority 2 speed
    ]
    p1_arms = build_p1_l23_arms()
    speed_cache_state: dict[str, Any] | None = None
    for idx, (doc_id, keep_for_speed) in enumerate(p1_docs):
        sample = _make_sample(tokenizer, docs_by_id[doc_id], doc_id, args.seq_len, args.nll_eval_tokens, 31_000 + idx)
        recs, cstate = _run_book_arms(
            model=model,
            adapter=adapter,
            bank=bank,
            cache_argument=cache_argument,
            full_attn_layers=full_attn_layers,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
            block_size=block_size,
            sample=sample,
            max_cache_len=max_cache_len,
            unrot_layers=(7,),
            arms=p1_arms,
            amr_stride=args.amr_stride,
            records_jsonl=records_jsonl,
            device=device,
            t0=t0,
            max_wall_s=args.max_wall_s,
            keep_cache_for_speed=keep_for_speed,
        )
        all_records.extend(recs)
        if keep_for_speed:
            speed_cache_state = cstate

    # --- PRIORITY 2: Full-Model CUDA Graph Decode Speed for L11+L23 Re-ranking ---
    if speed_cache_state is not None and (time.perf_counter() - t0 < args.max_wall_s - 25.0):
        speed_results = _benchmark_l11_l23_cuda_graph_speed(
            model=model,
            adapter=adapter,
            bank=bank,
            cache_state=speed_cache_state,
            cache_argument=cache_argument,
            vocab_size=vocab_size,
            full_attn_layers=full_attn_layers,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
            max_cache_len=max_cache_len,
            gen_tokens=args.speed_gen_tokens,
            repeats=args.speed_repeats,
            device=device,
            t0=t0,
        )
        (out_dir / "speed_results.json").write_text(
            json.dumps(speed_results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if speed_cache_state is not None:
        del speed_cache_state
        gc.collect()
        torch.cuda.empty_cache()

    # --- PRIORITY 3: Limited L27 8K/16K Clamp E2E on 002 & 004 ---
    p3_docs = [
        "pg19_validation_002_03927e9d14",
        "pg19_validation_004_bc2797f46e",
    ]
    p3_arms = build_p3_l27_clamp_arms()
    for idx, doc_id in enumerate(p3_docs):
        if time.perf_counter() - t0 > args.max_wall_s - 30.0:
            _log(t0, f"Hit wall guard before P3 {doc_id}; stopping cleanly.")
            break
        sample = _make_sample(tokenizer, docs_by_id[doc_id], doc_id, args.seq_len, args.nll_eval_tokens, 32_000 + idx)
        recs, _ = _run_book_arms(
            model=model,
            adapter=adapter,
            bank=bank,
            cache_argument=cache_argument,
            full_attn_layers=full_attn_layers,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
            block_size=block_size,
            sample=sample,
            max_cache_len=max_cache_len,
            unrot_layers=(7, 27),
            arms=p3_arms,
            amr_stride=args.amr_stride,
            records_jsonl=records_jsonl,
            device=device,
            t0=t0,
            max_wall_s=args.max_wall_s,
            keep_cache_for_speed=False,
        )
        all_records.extend(recs)

    wall_s = round(time.perf_counter() - t0, 2)
    summary = {
        "schema_version": "s3_l23_final_l27_clamp_v1",
        "seq_len": args.seq_len,
        "nll_eval_tokens": args.nll_eval_tokens,
        "amr_stride": args.amr_stride,
        "num_records": len(all_records),
        "speed_results": speed_results,
        "wall_s": wall_s,
        "cost_usd_est": round(wall_s * A100_80GB_USD_PER_SEC, 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(t0, f"DONE in {wall_s:.2f}s (est ${summary['cost_usd_est']:.4f} Function)")


if __name__ == "__main__":
    main()
