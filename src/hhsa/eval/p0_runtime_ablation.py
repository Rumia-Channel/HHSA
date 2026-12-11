"""P0-1 / P0-2 / P0-3: Zero-CUPTI Runtime Optimization Ablation & Microbenchmark Harness."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, DynamicCache, StaticCache

from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.cache.hybrid_static_graph import (
    FullModelDecodeGraphRunner,
    GraphExecutionAudit,
    StaticDensePartialGraphBackend,
    StaticFusedSparseBackend,
    compare_gdn_snapshots,
    snapshot_gdn_states,
)
from hhsa.core.indexer import IndexerBank
from hhsa.eval.e2e_benchmark import build_sparse_backend, synthesize_prompt
from hhsa.eval.phase7_portability import HOSTS
from hhsa.kernels.triton_fused_selection import fused_leader_score_select_expand
from hhsa.utils.device import set_seed, synchronize

DEFAULT_F2L: dict[int, int] = {11: 7, 19: 15, 23: 15, 31: 27}
P01_CONDITIONS: tuple[str, ...] = (
    "dynamic_eager",
    "static_eager",
    "partial_graph",
    "full_model_graph",
)
ABLATION_MODES: tuple[str, ...] = ("A", "B", "C", "D", "E")


def _log(t0: float, msg: str) -> None:
    print(f"[P0 Ablation +{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


def build_p0_ablation_matrix(
    *,
    lengths: tuple[int, ...] = (4096, 16384, 32768),
    modes: tuple[str, ...] = ABLATION_MODES,
) -> list[dict[str, Any]]:
    """Return the symmetric P0-3 ablation matrix across Dense, Independent QSA, and HHSA."""
    matrix: list[dict[str, Any]] = []
    for arm in ("dense_bf16", "independent_qsa_bf16", "hhsa_selective_g4_bf16"):
        for mode in modes:
            if arm == "dense_bf16" and mode in ("D", "E"):
                continue
            matrix.append(
                {
                    "arm": arm,
                    "ablation_mode": mode,
                    "uses_static_cache": mode in ("B", "C", "E"),
                    "uses_cuda_graph": mode in ("C", "E"),
                    "uses_fused_selection": (arm != "dense_bf16") and mode in ("D", "E"),
                    "lengths": list(lengths),
                }
            )
    return matrix


def _eager_reference_score_select_expand(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor,
    q_blk: int,
    *,
    block_size: int,
    token_budget: int,
    candidate_budget: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Baseline Eager Score + Top-K/Top-C + Expand (simulating pre-P0-2 Phase5 decode path)."""
    d = int(q_idx.shape[-1])
    k_act = k_idx[:, :, :q_blk, :].to(torch.float32)
    q_f = q_idx.to(torch.float32)
    dots = torch.matmul(q_f, k_act.transpose(-1, -2)) * (d**-0.5)
    scores = (torch.relu(dots) * w_idx.unsqueeze(-1)).sum(dim=1).squeeze(0).squeeze(0)
    k_blks = min(token_budget // block_size, q_blk)
    c_blks = min(candidate_budget // block_size, q_blk)
    _, sel = torch.topk(scores, k=k_blks, sorted=True)
    boosted = scores.clone()
    if q_blk > 0:
        boosted[0] = float("inf")
    _, pool = torch.topk(boosted, k=c_blks, sorted=True)
    offs = torch.arange(block_size, device=q_idx.device, dtype=torch.long)
    toks = (sel.unsqueeze(-1) * block_size + offs.unsqueeze(0)).reshape(-1)
    toks_sorted, _ = torch.sort(toks)
    return toks_sorted, pool


@torch.inference_mode()
def run_p02_kernel_microbenchmark(
    *,
    device: torch.device,
    lengths: list[int],
    repeats: int = 100,
    warmup: int = 20,
    t0: float,
) -> dict[str, Any]:
    """Microbenchmark Baseline Eager vs P0-2 Fused Score+Selection+Expand at 9B dimensions."""
    hq, hk, d, r = 4, 1, 128, 4
    token_budget, candidate_budget = 512, 2048
    results: dict[str, Any] = {
        "shape": {"Hq": hq, "Hk": hk, "D": d, "r": r, "K": token_budget, "C": candidate_budget},
        "lengths": {},
    }
    set_seed(42)
    for seq_len in lengths:
        q_blk = (seq_len - 1) // r
        max_blocks = seq_len // r + 16
        q_idx = torch.randn((1, hq, 1, d), dtype=torch.bfloat16, device=device)
        k_idx = torch.randn((1, hk, max_blocks, d), dtype=torch.bfloat16, device=device)
        w_idx = torch.rand((1, hq, 1), dtype=torch.float32, device=device)
        q_pos = torch.tensor([seq_len - 1], dtype=torch.long, device=device)
        score_buf = torch.empty((max_blocks,), dtype=torch.float32, device=device)
        packed_buf = torch.empty((max_blocks,), dtype=torch.int64, device=device)
        tok_buf = torch.empty((token_budget,), dtype=torch.int32, device=device)

        for _ in range(warmup):
            _eager_reference_score_select_expand(
                q_idx, k_idx, w_idx, q_blk, block_size=r, token_budget=token_budget, candidate_budget=candidate_budget
            )
            fused_leader_score_select_expand(
                q_idx,
                k_idx,
                w_idx,
                q_pos,
                block_size=r,
                token_budget=token_budget,
                candidate_budget=candidate_budget,
                mandatory_sink_blocks=1,
                score_buf=score_buf,
                packed_buf=packed_buf,
                token_buf=tok_buf,
            )
        synchronize(device)

        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        t_w0 = time.perf_counter()
        ev_s.record()
        for _ in range(repeats):
            _eager_reference_score_select_expand(
                q_idx, k_idx, w_idx, q_blk, block_size=r, token_budget=token_budget, candidate_budget=candidate_budget
            )
        ev_e.record()
        synchronize(device)
        eager_wall_ms = (time.perf_counter() - t_w0) * 1000.0 / repeats
        eager_ev_ms = float(ev_s.elapsed_time(ev_e)) / repeats

        t_w1 = time.perf_counter()
        ev_s.record()
        for _ in range(repeats):
            fused_leader_score_select_expand(
                q_idx,
                k_idx,
                w_idx,
                q_pos,
                block_size=r,
                token_budget=token_budget,
                candidate_budget=candidate_budget,
                mandatory_sink_blocks=1,
                score_buf=score_buf,
                packed_buf=packed_buf,
                token_buf=tok_buf,
            )
        ev_e.record()
        synchronize(device)
        fused_wall_ms = (time.perf_counter() - t_w1) * 1000.0 / repeats
        fused_ev_ms = float(ev_s.elapsed_time(ev_e)) / repeats

        results["lengths"][str(seq_len)] = {
            "eager_1layer_wall_ms": round(eager_wall_ms, 4),
            "eager_1layer_cuda_event_ms": round(eager_ev_ms, 4),
            "fused_1layer_wall_ms": round(fused_wall_ms, 4),
            "fused_1layer_cuda_event_ms": round(fused_ev_ms, 4),
            "speedup_wall_x": round(eager_wall_ms / max(1e-6, fused_wall_ms), 3),
            "projected_4leader_fused_wall_ms": round(fused_wall_ms * 4.0, 4),
            "projected_8leader_fused_wall_ms": round(fused_wall_ms * 8.0, 4),
        }
        _log(
            t0,
            f"P0-2 microbench L={seq_len}: eager={eager_wall_ms:.3f}ms -> fused={fused_wall_ms:.3f}ms "
            f"({eager_wall_ms / max(1e-6, fused_wall_ms):.2f}x)",
        )
    return results


@torch.inference_mode()
def _time_decode_condition(
    model: torch.nn.Module,
    *,
    prompt: torch.Tensor,
    cache: Any,
    cache_argument: str,
    condition: str,
    decode_steps: int,
    warmup_steps: int,
    device: torch.device,
    partial_audit_fn: Any = None,
) -> dict[str, Any]:
    """Run prefill + warmup + timed decode for one P0-1 condition, returning metrics + GDN snapshot."""
    use_static_cache = condition in ("static_eager", "partial_graph", "full_model_graph")
    seq_len = int(prompt.shape[1])
    prefill_kwargs: dict[str, Any] = {
        "input_ids": prompt,
        "use_cache": True,
        "logits_to_keep": 1,
        cache_argument: cache,
    }
    if use_static_cache:
        prefill_kwargs["cache_position"] = torch.arange(seq_len, device=device, dtype=torch.long)

    synchronize(device)
    t_p0 = time.perf_counter()
    out = model(**prefill_kwargs)
    synchronize(device)
    prefill_ms = (time.perf_counter() - t_p0) * 1000.0
    first_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()

    if condition == "full_model_graph":
        runner = FullModelDecodeGraphRunner(
            model, cache=cache, cache_argument=cache_argument, device=device
        )
        audit = runner.capture(first_tok, start_pos=seq_len, warmup_steps=warmup_steps)
        if not audit.captured:
            return {
                "status": "capture_failed",
                "prefill_ms": round(prefill_ms, 3),
                "audit": audit.as_dict(),
                "wall_ms_per_tok": None,
                "cuda_event_ms_per_tok": None,
                "tok_s": None,
                "tokens": [],
                "gdn_snapshot": snapshot_gdn_states(cache),
            }
        tok_buf = torch.empty((decode_steps,), device=device, dtype=torch.long)
        synchronize(device)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        t_w0 = time.perf_counter()
        ev_s.record()
        for step in range(decode_steps):
            out_tok = runner.replay()
            tok_buf[step] = out_tok.squeeze()
        ev_e.record()
        synchronize(device)
        wall_ms = (time.perf_counter() - t_w0) * 1000.0 / decode_steps
        ev_ms = float(ev_s.elapsed_time(ev_e)) / decode_steps
        return {
            "status": "ok",
            "prefill_ms": round(prefill_ms, 3),
            "audit": runner.audit.as_dict(),
            "wall_ms_per_tok": round(wall_ms, 4),
            "cuda_event_ms_per_tok": round(ev_ms, 4),
            "tok_s": round(1000.0 / max(1e-6, wall_ms), 2),
            "tokens": tok_buf.tolist(),
            "gdn_snapshot": snapshot_gdn_states(cache),
        }

    tok = first_tok
    cur_pos = seq_len
    eff_warmup = warmup_steps + 1 if condition == "partial_graph" else warmup_steps
    for _ in range(eff_warmup):
        step_kwargs: dict[str, Any] = {
            "input_ids": tok,
            "use_cache": True,
            "logits_to_keep": 1,
            cache_argument: cache,
        }
        if use_static_cache:
            step_kwargs["cache_position"] = torch.tensor([cur_pos], device=device, dtype=torch.long)
        out = model(**step_kwargs)
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_pos += 1

    tok_buf = torch.empty((decode_steps,), device=device, dtype=torch.long)
    cp_steps = (
        [torch.tensor([cur_pos + s], device=device, dtype=torch.long) for s in range(decode_steps)]
        if use_static_cache
        else None
    )
    synchronize(device)
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    t_w0 = time.perf_counter()
    ev_s.record()
    for step in range(decode_steps):
        step_kwargs = {
            "input_ids": tok,
            "use_cache": True,
            "logits_to_keep": 1,
            cache_argument: cache,
        }
        if cp_steps is not None:
            step_kwargs["cache_position"] = cp_steps[step]
        out = model(**step_kwargs)
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_buf[step] = tok.squeeze()
    ev_e.record()
    synchronize(device)
    wall_ms = (time.perf_counter() - t_w0) * 1000.0 / decode_steps
    ev_ms = float(ev_s.elapsed_time(ev_e)) / decode_steps

    if condition == "partial_graph" and callable(partial_audit_fn):
        audit = partial_audit_fn()
        status = "ok" if audit.captured else "capture_failed"
    else:
        audit = GraphExecutionAudit(
            mode=condition,
            captured=False,
            fallback_to_eager=False,
            graph_replay_count=0,
            capture_error=None,
        )
        status = "ok"

    return {
        "status": status,
        "prefill_ms": round(prefill_ms, 3),
        "audit": audit.as_dict(),
        "wall_ms_per_tok": round(wall_ms, 4),
        "cuda_event_ms_per_tok": round(ev_ms, 4),
        "tok_s": round(1000.0 / max(1e-6, wall_ms), 2),
        "tokens": tok_buf.tolist(),
        "gdn_snapshot": snapshot_gdn_states(cache),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/vol/models"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/vol/checkpoints/runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt"),
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384, 32768])
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--microbench-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.lengths = [4096]
        args.decode_steps = 16
        args.warmup_steps = 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.perf_counter()

    micro = run_p02_kernel_microbenchmark(device=device, lengths=args.lengths, t0=t0)
    report: dict[str, Any] = {
        "schema_version": "1.1",
        "timing_method": "cuda_event_and_wall_clock_zero_cupti",
        "timing_caveat": "CUDA Event spans on Eager runs include inter-kernel GPU idle time and are NOT pure GPU compute time.",
        "p02_kernel_microbenchmark": micro,
        "p01_p03_qwen35_9b": {},
    }
    if args.microbench_only:
        out_path = args.out_dir / "p0_runtime_ablation.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0

    host = HOSTS["qwen35-9b"]
    model_dir = args.model_root / host.repo / host.revision
    _log(t0, f"Loading Qwen3.5-9B-Base from {model_dir}")
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    text_cfg = model.config.get_text_config(decoder=True)
    vocab_size = int(text_cfg.vocab_size)
    full_attn_layers = [
        i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"
    ]

    dense_res: dict[str, Any] = {}
    for seq_len in args.lengths:
        prompt = synthesize_prompt(seq_len, vocab_size=vocab_size, seed=42, device=device)
        max_cache_len = seq_len + args.decode_steps + args.warmup_steps + 16
        dyn = _time_decode_condition(
            model,
            prompt=prompt,
            cache=DynamicCache(config=model.config),
            cache_argument=host.cache_argument,
            condition="dynamic_eager",
            decode_steps=args.decode_steps,
            warmup_steps=args.warmup_steps,
            device=device,
        )
        stat = _time_decode_condition(
            model,
            prompt=prompt,
            cache=StaticCache(config=model.config, max_cache_len=max_cache_len),
            cache_argument=host.cache_argument,
            condition="static_eager",
            decode_steps=args.decode_steps,
            warmup_steps=args.warmup_steps,
            device=device,
        )
        grp = _time_decode_condition(
            model,
            prompt=prompt,
            cache=StaticCache(config=model.config, max_cache_len=max_cache_len),
            cache_argument=host.cache_argument,
            condition="full_model_graph",
            decode_steps=args.decode_steps,
            warmup_steps=args.warmup_steps,
            device=device,
        )
        dense_res[str(seq_len)] = {
            "A_dynamic_eager": {k: v for k, v in dyn.items() if k != "gdn_snapshot"},
            "B_static_eager": {
                **{k: v for k, v in stat.items() if k != "gdn_snapshot"},
                "exact_token_match_vs_A": stat["tokens"] == dyn["tokens"],
                "gdn_parity_vs_A": compare_gdn_snapshots(dyn["gdn_snapshot"], stat["gdn_snapshot"]),
            },
            "C_static_full_graph": {
                **{k: v for k, v in grp.items() if k != "gdn_snapshot"},
                "exact_token_match_vs_A": (grp["tokens"] == dyn["tokens"]) if grp["status"] == "ok" else None,
                "gdn_parity_vs_A": (
                    compare_gdn_snapshots(dyn["gdn_snapshot"], grp["gdn_snapshot"])
                    if grp["status"] == "ok"
                    else None
                ),
            },
        }
        _log(
            t0,
            f"Dense L={seq_len}: A={dyn['wall_ms_per_tok']}ms B={stat['wall_ms_per_tok']}ms "
            f"C_full={grp['wall_ms_per_tok']}ms (captured={grp['audit']['captured']})",
        )
        gc.collect()
        torch.cuda.empty_cache()

    adapter = Qwen35Adapter()
    adapter.install(model)

    dense_pg_backend = StaticDensePartialGraphBackend(full_attention_layers=full_attn_layers)
    adapter.set_attention_backend(dense_pg_backend)
    for seq_len in args.lengths:
        prompt = synthesize_prompt(seq_len, vocab_size=vocab_size, seed=42, device=device)
        max_cache_len = seq_len + args.decode_steps + args.warmup_steps + 16
        dense_pg_backend.reset_state(warmup_steps=args.warmup_steps)
        pg = _time_decode_condition(
            model,
            prompt=prompt,
            cache=StaticCache(config=model.config, max_cache_len=max_cache_len),
            cache_argument=host.cache_argument,
            condition="partial_graph",
            decode_steps=args.decode_steps,
            warmup_steps=args.warmup_steps,
            device=device,
            partial_audit_fn=dense_pg_backend.get_partial_graph_audit,
        )
        dense_res[str(seq_len)]["C_static_partial_graph"] = {
            k: v for k, v in pg.items() if k != "gdn_snapshot"
        }
        _log(
            t0,
            f"Dense L={seq_len}: C_partial={pg['wall_ms_per_tok']}ms (captured={pg['audit']['captured']})",
        )
        gc.collect()
        torch.cuda.empty_cache()

    report["p01_p03_qwen35_9b"]["dense_bf16"] = dense_res

    bank, _meta = IndexerBank.load_checkpoint(args.checkpoint, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()

    for arm_name, f2l in (("hhsa_selective_g4_bf16", DEFAULT_F2L), ("independent_qsa_bf16", {})):
        arm_res: dict[str, Any] = {}
        for seq_len in args.lengths:
            prompt = synthesize_prompt(seq_len, vocab_size=vocab_size, seed=42, device=device)
            max_cache_len = seq_len + args.decode_steps + args.warmup_steps + 16

            legacy_backend = build_sparse_backend(
                mode="phase5",
                bank=bank,
                core_kernel="triton",
                group_size=4 if f2l else 1,
                token_budget=512,
                candidate_budget=2048,
                mandatory_sink_blocks=1,
                follower_mode="reuse",
                follower_to_leader=f2l if f2l else None,
                fast_runtime=True,
                prefill_mode="dense_sdpa",
            )
            adapter.set_attention_backend(legacy_backend)
            a_dyn_eager = _time_decode_condition(
                model,
                prompt=prompt,
                cache=DynamicCache(config=model.config),
                cache_argument=host.cache_argument,
                condition="dynamic_eager",
                decode_steps=args.decode_steps,
                warmup_steps=args.warmup_steps,
                device=device,
            )

            backend_fused = StaticFusedSparseBackend(
                indexer_bank=bank,
                full_attention_layers=full_attn_layers,
                follower_to_leader=f2l,
                max_cache_len=max_cache_len,
                token_budget=512,
                candidate_budget=2048,
                mandatory_sink_blocks=1,
                dtype=torch.bfloat16,
                device=device,
                enable_partial_graph=False,
            )
            adapter.set_attention_backend(backend_fused)
            backend_fused.reset_state()
            d_dyn_fused = _time_decode_condition(
                model,
                prompt=prompt,
                cache=DynamicCache(config=model.config),
                cache_argument=host.cache_argument,
                condition="dynamic_eager",
                decode_steps=args.decode_steps,
                warmup_steps=args.warmup_steps,
                device=device,
            )

            backend_fused.reset_state()
            b_stat_fused = _time_decode_condition(
                model,
                prompt=prompt,
                cache=StaticCache(config=model.config, max_cache_len=max_cache_len),
                cache_argument=host.cache_argument,
                condition="static_eager",
                decode_steps=args.decode_steps,
                warmup_steps=args.warmup_steps,
                device=device,
            )

            backend_pg = StaticFusedSparseBackend(
                indexer_bank=bank,
                full_attention_layers=full_attn_layers,
                follower_to_leader=f2l,
                max_cache_len=max_cache_len,
                token_budget=512,
                candidate_budget=2048,
                mandatory_sink_blocks=1,
                dtype=torch.bfloat16,
                device=device,
                enable_partial_graph=True,
                partial_graph_warmup=args.warmup_steps,
            )
            adapter.set_attention_backend(backend_pg)
            backend_pg.reset_state()
            c_part_graph = _time_decode_condition(
                model,
                prompt=prompt,
                cache=StaticCache(config=model.config, max_cache_len=max_cache_len),
                cache_argument=host.cache_argument,
                condition="partial_graph",
                decode_steps=args.decode_steps,
                warmup_steps=args.warmup_steps,
                device=device,
                partial_audit_fn=backend_pg.get_partial_graph_audit,
            )

            adapter.set_attention_backend(backend_fused)
            backend_fused.reset_state()
            e_full_graph = _time_decode_condition(
                model,
                prompt=prompt,
                cache=StaticCache(config=model.config, max_cache_len=max_cache_len),
                cache_argument=host.cache_argument,
                condition="full_model_graph",
                decode_steps=args.decode_steps,
                warmup_steps=args.warmup_steps,
                device=device,
            )

            arm_res[str(seq_len)] = {
                "A_dynamic_eager_legacy": {k: v for k, v in a_dyn_eager.items() if k != "gdn_snapshot"},
                "D_dynamic_fused_eager": {
                    **{k: v for k, v in d_dyn_fused.items() if k != "gdn_snapshot"},
                    "exact_token_match_vs_A": d_dyn_fused["tokens"] == a_dyn_eager["tokens"],
                    "gdn_parity_vs_A": compare_gdn_snapshots(
                        a_dyn_eager["gdn_snapshot"], d_dyn_fused["gdn_snapshot"]
                    ),
                },
                "B_static_fused_eager": {
                    **{k: v for k, v in b_stat_fused.items() if k != "gdn_snapshot"},
                    "exact_token_match_vs_D": b_stat_fused["tokens"] == d_dyn_fused["tokens"],
                    "gdn_parity_vs_D": compare_gdn_snapshots(
                        d_dyn_fused["gdn_snapshot"], b_stat_fused["gdn_snapshot"]
                    ),
                },
                "C_partial_graph": {
                    **{k: v for k, v in c_part_graph.items() if k != "gdn_snapshot"},
                    "exact_token_match_vs_B": (
                        c_part_graph["tokens"] == b_stat_fused["tokens"]
                        if c_part_graph["status"] == "ok"
                        else None
                    ),
                },
                "E_static_fused_full_graph": {
                    **{k: v for k, v in e_full_graph.items() if k != "gdn_snapshot"},
                    "exact_token_match_vs_B": (
                        e_full_graph["tokens"] == b_stat_fused["tokens"]
                        if e_full_graph["status"] == "ok"
                        else None
                    ),
                    "gdn_parity_vs_B": (
                        compare_gdn_snapshots(b_stat_fused["gdn_snapshot"], e_full_graph["gdn_snapshot"])
                        if e_full_graph["status"] == "ok"
                        else None
                    ),
                },
            }
            _log(
                t0,
                f"{arm_name} L={seq_len}: A={a_dyn_eager['wall_ms_per_tok']}ms "
                f"D={d_dyn_fused['wall_ms_per_tok']}ms B={b_stat_fused['wall_ms_per_tok']}ms "
                f"C_part={c_part_graph['wall_ms_per_tok']}ms E={e_full_graph['wall_ms_per_tok']}ms "
                f"(E_captured={e_full_graph['audit']['captured']})",
            )
            del legacy_backend, backend_fused, backend_pg
            gc.collect()
            torch.cuda.empty_cache()
        report["p01_p03_qwen35_9b"][arm_name] = arm_res

    out_path = args.out_dir / "p0_runtime_ablation.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _log(t0, f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
