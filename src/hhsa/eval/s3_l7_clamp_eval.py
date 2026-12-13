"""Phase 8C L7-Only Zero-Shot Relative Distance Clamp + Mode E L11 Re-ranking Evaluation.

Evaluates L7-only relative distance clamp (`none` [reused from prior 4-book JSONLs] vs
`clamp8k` [max_rel_dist=8192] vs `clamp16k` [max_rel_dist=16384]) combined with
Mode E + L11-only Follower Re-ranking on Qwen3.5-9B-Base at 128K (K2048/C8192 & K4096/C16384)
across 4 PG-19 dev books (004, 006, 001, 002) for BOTH `arm3_stage0` and `arm6e_stage1`.

Scope guarantees:
- Backbone RoPE is untouched.
- Non-L7 Indexer RoPE (L3, L11, L15, L19, L23, L27, L31) is untouched.
- Relative distance clamp (`p_b_eff = max(p_b, q_pos - D_max)`) is strictly distinct from
  absolute Position ID clamp and verified numerically equivalent to the prior 3-axis diagnosis
  (same Block Pooling -> k_norm -> RoPE order).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
from hhsa.core.indexer import IndexerBank, apply_rope_from_positions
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
from hhsa.eval.s3_l11_rerank_eval import (
    RerankDiagnosticBackend,
    _DualBankPrefillBackend,
    aggregate_rerank_records,
)
from hhsa.kernels.triton_fused_selection import fused_leader_score_select_expand
from hhsa.utils.device import synchronize


@dataclass(frozen=True)
class ClampArmSpec:
    name: str
    ckpt_label: str  # "arm3_stage0" | "arm6e_stage1"
    clamp_dist: int  # 8192 | 16384
    k_tokens: int
    c_tokens: int
    block_size: int = 4


@torch.no_grad()
def audit_triton_rel_clamp_equivalence(
    *,
    bank: IndexerBank,
    idx_cache: StaticIndexerKVCache,
    q_pos_val: int,
    clamp_dists: Sequence[int],
    device: torch.device,
) -> dict[str, Any]:
    """Verify GPU Triton rel-clamp kernel matches exact 3-axis diagnosis RoPE formula at L=128K."""
    lid = 7
    mod = bank.get_layer(lid)
    r = int(bank.config.block_size)
    d = int(bank.config.head_dim)
    scale = 1.0 / math.sqrt(d)
    q_blk = q_pos_val // r

    torch.manual_seed(777)
    h_tok = torch.randn((1, 1, int(mod.q_proj.in_features)), dtype=torch.bfloat16, device=device)
    q_pos_t = torch.tensor([q_pos_val], dtype=torch.long, device=device)
    q_idx = mod.project_q(h_tok, q_pos_t.view(1, 1))
    w_idx = mod.project_w(h_tok)
    k_rot = idx_cache.block_keys(lid)
    k_unrot = idx_cache.unrot_block_keys(lid)

    out: dict[str, Any] = {}
    for dist in clamp_dists:
        q_far = mod.project_q(h_tok, torch.tensor([[dist]], dtype=torch.long, device=device))
        triton_sel = fused_leader_score_select_expand(
            q_idx,
            k_rot,
            w_idx,
            q_pos_t,
            block_size=r,
            token_budget=2048,
            candidate_budget=8192,
            mandatory_sink_blocks=1,
            enforce_sink_in_sel=True,
            q_far=q_far,
            k_unrot=k_unrot,
            max_rel_dist=int(dist),
        )
        # Exact 3-axis diagnosis reference: RoPE(max(p_b, q_pos - dist)) on k_unrot
        blk_pos = torch.arange(q_blk, dtype=torch.long, device=device) * r
        eff_pos = torch.clamp(blk_pos, min=q_pos_val - int(dist)).unsqueeze(0)
        k_ref = apply_rope_from_positions(
            k_unrot[:, :, :q_blk, :].float(),
            eff_pos,
            rope_theta=float(mod.config.rope_theta),
            rotary_dim=int(mod.config.rotary_dim),
        )
        dots_ref = torch.relu(torch.matmul(q_idx[0, :, 0, :].float(), k_ref[0, 0, :, :].T) * scale)
        scores_ref = (dots_ref * w_idx[0, :, 0].float().unsqueeze(1)).sum(dim=0)
        scores_ref[0] = 1e9  # sink block 0 boost
        ref_top_c = torch.topk(scores_ref, k=8192 // r, largest=True, sorted=True).indices
        ref_top_k = ref_top_c[: 2048 // r]

        tri_top_c = triton_sel.pool_block_slots.view(-1).to(torch.long)
        tri_top_k = triton_sel.sel_block_slots.view(-1).to(torch.long)
        c_overlap = float(torch.isin(ref_top_c, tri_top_c).float().mean().item())
        k_overlap = float(torch.isin(ref_top_k, tri_top_k).float().mean().item())
        out[f"clamp_{dist}"] = {
            "q_pos": q_pos_val,
            "q_blk": q_blk,
            "top_c_overlap_vs_fp32_ref": round(c_overlap, 6),
            "top_k_overlap_vs_fp32_ref": round(k_overlap, 6),
        }
    return out


def compute_cache_memory_accounting(
    *,
    seq_len: int,
    max_cache_len: int,
    block_size: int,
    num_k_heads: int,
    head_dim: int,
    device: torch.device,
) -> dict[str, Any]:
    """Measure exact Indexer KV cache byte footprint for g4 vs L11-rerank vs L11-rerank+L7-clamp."""
    def _bytes(active_layers: Sequence[int], unrot_layers: Sequence[int], mlen: int) -> int:
        c = StaticIndexerKVCache(
            active_layers=active_layers,
            max_cache_len=mlen,
            block_size=block_size,
            num_k_heads=num_k_heads,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
            unrot_layers=unrot_layers,
        )
        b = c.allocated_bytes()
        del c
        return b

    res: dict[str, Any] = {}
    for tag, mlen in (("at_128k_exact", seq_len), ("at_runtime_max_cache_len", max_cache_len)):
        b_g4 = _bytes([3, 7, 15, 27], (), mlen)
        b_l11 = _bytes([3, 7, 11, 15, 27], (), mlen)
        b_clamp = _bytes([3, 7, 11, 15, 27], (7,), mlen)
        res[tag] = {
            "max_cache_len": mlen,
            "mode_e_g4_bytes": b_g4,
            "mode_e_g4_mib": round(b_g4 / (1024**2), 4),
            "mode_e_l11_rerank_none_bytes": b_l11,
            "mode_e_l11_rerank_none_mib": round(b_l11 / (1024**2), 4),
            "mode_e_l11_rerank_l7clamp_bytes": b_clamp,
            "mode_e_l11_rerank_l7clamp_mib": round(b_clamp / (1024**2), 4),
            "extra_bytes_l7clamp_vs_l11_none": b_clamp - b_l11,
            "extra_mib_l7clamp_vs_l11_none": round((b_clamp - b_l11) / (1024**2), 4),
            "extra_bytes_l7clamp_vs_g4": b_clamp - b_g4,
            "extra_mib_l7clamp_vs_g4": round((b_clamp - b_g4) / (1024**2), 4),
        }
    return res


@torch.no_grad()
def benchmark_clamp_cuda_graph_speed(
    *,
    model: torch.nn.Module,
    adapter: Qwen35Adapter,
    bank: IndexerBank,
    shared_indexer_cache: StaticIndexerKVCache,
    cache: StaticCache,
    cache_argument: str,
    vocab_size: int,
    full_attn_layers: list[int],
    num_q_heads: int,
    head_dim: int,
    seq_len: int,
    max_cache_len: int,
    first_tok: torch.Tensor,
    gdn_post: Mapping[str, torch.Tensor],
    idx_tail_post: list[tuple[torch.Tensor, torch.Tensor]],
    kv_checksum: Mapping[int, tuple[float, float]],
    budgets: Sequence[int],
    clamp_modes: Sequence[tuple[str, dict[int, int] | None]],
    gen_tokens: int,
    repeats: int,
    device: torch.device,
    t0: float,
) -> dict[str, Any]:
    """Compare Full-Model CUDA Graph Decode ms/tok for none vs L7-clamp 8K vs 16K."""
    results: dict[str, Any] = {}
    for k_tok in budgets:
        c_tok = int(k_tok) * 4
        for cname, clamp_map in clamp_modes:
            vname = f"l11_rerank_{cname}_k{k_tok}_c{c_tok}"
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
                rerank_followers=(11,),
                leader_rel_dist_clamp=clamp_map,
                max_cache_len=max_cache_len,
                token_budget=int(k_tok),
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
            backend.indexer_cache = shared_indexer_cache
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
                "clamp_mode": cname,
                "leader_rel_dist_clamp": clamp_map,
                "k_tokens": int(k_tok),
                "c_tokens": c_tok,
                "gen_tokens": gen_tokens,
                "repeats": repeats,
                "decode_ms_per_tok": stat,
            }
            _log(
                t0,
                f"SPEED L={seq_len} {vname:34s}: median={stat['median']:.3f} ms/tok "
                f"(std={stat['std']:.3f}, graph=True)",
            )
            del runner, backend
            gc.collect()
            torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 8C L7-Only Zero-Shot Relative Distance Clamp + L11 Re-ranking 128K Eval."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--arm3-checkpoint", type=Path, required=True)
    parser.add_argument("--arm6e-checkpoint", type=Path, required=True)
    parser.add_argument("--prior-records", type=Path, nargs="+", required=True)
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--nll-eval-tokens", type=int, default=32)
    parser.add_argument("--amr-stride", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--clamp-dists", type=int, nargs="+", default=[8192, 16384])
    parser.add_argument("--speed-gen-tokens", type=int, default=32)
    parser.add_argument("--speed-repeats", type=int, default=3)
    parser.add_argument("--skip-speed", action="store_true")
    parser.add_argument("--skip-dense-parity", action="store_true")
    parser.add_argument("--skip-triton-audit", action="store_true")
    parser.add_argument(
        "--doc-ids",
        type=str,
        nargs="+",
        default=[
            "pg19_validation_004_bc2797f46e",
            "pg19_validation_006_de32b3713d",
            "pg19_validation_001_bfb98bc955",
            "pg19_validation_002_03927e9d14",
        ],
    )
    parser.add_argument("--max-wall-s", type=float, default=195.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_jsonl = out_dir / "l7_clamp_records.jsonl"
    if records_jsonl.exists():
        records_jsonl.unlink()

    # Load prior dense_bf16 + none (L11 Re-ranking) + any already-completed l7_clamp records
    prior_records: list[dict[str, Any]] = []
    prior_dense_by_doc: dict[str, dict[str, Any]] = {}
    completed_pairs: set[tuple[str, str]] = set()
    for p in args.prior_records:
        if not p.exists():
            raise FileNotFoundError(f"Prior records JSONL not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                did = str(rec.get("doc_id"))
                if did not in args.doc_ids:
                    continue
                arm = str(rec.get("arm"))
                if arm == "dense_bf16" or "_l11_rerank_" in arm:
                    if (did, arm) in completed_pairs:
                        continue
                    prior_records.append(rec)
                    completed_pairs.add((did, arm))
                    if arm == "dense_bf16":
                        prior_dense_by_doc[did] = rec
    _log(
        t0,
        f"Loaded {len(prior_records)} prior records across {len(prior_dense_by_doc)} books "
        f"(completed pairs={len(completed_pairs)})",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    host = HOSTS["qwen35-9b"]
    model_dir = Path(args.model_root) / host.repo / host.revision
    _log(t0, f"Loading Qwen3.5-9B-Base from {model_dir} and arm3_stage0 + arm6e_stage1 checkpoints")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    text_cfg = model.config.get_text_config(decoder=True)
    vocab_size = int(text_cfg.vocab_size)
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

    # Priority order: clamp_dists outer (8K first, then 16K), then ckpt, then budget
    arms: list[ClampArmSpec] = []
    for dist in args.clamp_dists:
        dtag = f"{dist // 1024}k" if (dist % 1024 == 0) else str(dist)
        for ckpt_label in ("arm3_stage0", "arm6e_stage1"):
            for k_tok in args.budgets:
                c_tok = int(k_tok) * 4
                arms.append(
                    ClampArmSpec(
                        name=f"{ckpt_label}_l11_rerank_l7clamp{dtag}_k{k_tok}_c{c_tok}",
                        ckpt_label=ckpt_label,
                        clamp_dist=int(dist),
                        k_tokens=int(k_tok),
                        c_tokens=c_tok,
                        block_size=block_size,
                    )
                )

    max_cache_len = args.seq_len + max(args.nll_eval_tokens, args.speed_gen_tokens) + 24
    cache_memory_accounting = (
        {}
        if args.skip_speed
        else compute_cache_memory_accounting(
            seq_len=args.seq_len,
            max_cache_len=max_cache_len,
            block_size=block_size,
            num_k_heads=int(bank_arm3.config.num_k_heads),
            head_dim=int(bank_arm3.config.head_dim),
            device=device,
        )
    )

    new_records: list[dict[str, Any]] = []
    speed_results: dict[str, Any] = {}
    triton_audit: dict[str, Any] = {}
    dense_parity_check: dict[str, Any] = {}

    for s_idx, doc_id in enumerate(args.doc_ids):
        pending_arms = [spec for spec in arms if (doc_id, spec.name) not in completed_pairs]
        if not pending_arms:
            _log(t0, f"Skipping {doc_id}: all {len(arms)} clamped arms already completed.")
            continue
        if new_records and time.perf_counter() - t0 > args.max_wall_s - 20.0:
            _log(t0, f"Hit wall guard before {doc_id}; stopping quality loop cleanly.")
            break

        doc = docs_by_id[doc_id]
        need = args.seq_len + args.nll_eval_tokens
        toks = tokenizer.encode(doc["text"][:750_000], add_special_tokens=False)
        if len(toks) < need:
            toks = tokenizer.encode(doc["text"], add_special_tokens=False)
        sample = QualitySample(
            sample_id=f"pg19_dev_{doc_id}_L{args.seq_len}",
            task="paired_nll",
            seq_len=args.seq_len,
            split="dev",
            seed=30_000 + args.seq_len + s_idx,
            prompt_ids=toks[: args.seq_len],
            eval_continuation_ids=toks[args.seq_len : need],
            metadata={"doc_id": doc_id, "title": str(doc.get("title", ""))},
        )
        seq_len = len(sample.prompt_ids)
        prompt_t = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)

        needed_ckpts = sorted({spec.ckpt_label for spec in pending_arms})
        if s_idx == 0 and (not args.skip_speed or not args.skip_triton_audit):
            if "arm3_stage0" not in needed_ckpts:
                needed_ckpts.append("arm3_stage0")
        active_banks = {label: banks[label] for label in needed_ckpts}
        idx_caches = {
            label: StaticIndexerKVCache(
                active_layers=full_attn_layers,
                max_cache_len=max_cache_len,
                block_size=block_size,
                num_k_heads=int(b.config.num_k_heads),
                head_dim=int(b.config.head_dim),
                dtype=torch.bfloat16,
                device=device,
                unrot_layers=(7,),
            )
            for label, b in active_banks.items()
        }
        cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        t_pre0 = time.perf_counter()
        adapter.set_attention_backend(_DualBankPrefillBackend(active_banks, idx_caches))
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
            first_tok = out_pre.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()
            del out_pre, prompt_t

        start_blk = seq_len // block_size
        gdn_post = snapshot_gdn_states(cache)
        idx_tails = {label: snapshot_indexer_cache_tail(c, start_blk) for label, c in idx_caches.items()}
        kv_checksum = compute_kv_prefix_checksum(cache, full_attn_layers, seq_len)

        # Book 0: optional Triton vs exact 3-axis FP32 reference audit + dense_bf16 parity check
        if s_idx == 0 and not args.skip_triton_audit:
            triton_audit = audit_triton_rel_clamp_equivalence(
                bank=bank_arm3,
                idx_cache=idx_caches["arm3_stage0"],
                q_pos_val=seq_len,
                clamp_dists=args.clamp_dists,
                device=device,
            )
            _log(t0, f"Triton rel-clamp equivalence audit: {json.dumps(triton_audit)}")

        if s_idx == 0 and not args.skip_dense_parity and doc_id in prior_dense_by_doc:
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
            cont_ids = sample.eval_continuation_ids
            nlls_d: list[float] = []
            with torch.no_grad():
                nlls_d.append(
                    float(
                        F.cross_entropy(
                            logits_pre_fp32, torch.tensor([cont_ids[0]], dtype=torch.long)
                        ).item()
                    )
                )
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
                    nlls_d.append(
                        float(
                            F.cross_entropy(
                                step_out.logits[:, -1, :].float(),
                                torch.tensor([cont_ids[step_idx + 1]], dtype=torch.long, device=device),
                            ).item()
                        )
                    )
            cur_dense_nll = round(statistics.fmean(nlls_d), 6)
            prior_dense_nll = float(prior_dense_by_doc[doc_id]["mean_nll"])
            diff = abs(cur_dense_nll - prior_dense_nll)
            dense_parity_check = {
                "doc_id": doc_id,
                "cur_dense_mean_nll": cur_dense_nll,
                "prior_dense_mean_nll": prior_dense_nll,
                "abs_diff": round(diff, 6),
                "verified": diff < 1e-3,
            }
            _log(t0, f"Dense parity check ({doc_id}): diff={diff:.6f} (verified={diff < 1e-3})")

        for spec in pending_arms:
            if time.perf_counter() - t0 > args.max_wall_s - 5.0:
                _log(t0, f"Hit wall guard before arm {spec.name} on {doc_id}; exiting loop cleanly.")
                break
            restore_shared_prefill_state(
                cache=cache,
                seq_len=seq_len,
                gdn_post=gdn_post,
                idx_tail_post=idx_tails[spec.ckpt_label],
                expected_kv_checksum=kv_checksum,
                full_attn_layers=full_attn_layers,
            )
            inner = StaticFusedSparseBackend(
                indexer_bank=banks[spec.ckpt_label],
                full_attention_layers=full_attn_layers,
                follower_to_leader=dict(DEFAULT_F2L),
                rerank_followers=(11,),
                leader_rel_dist_clamp={7: spec.clamp_dist},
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
            )
            arm_backend.reset_arm_state()
            adapter.set_attention_backend(arm_backend)

            t_a0 = time.perf_counter()
            cont_ids = sample.eval_continuation_ids
            nlls: list[float] = []
            with torch.no_grad():
                nlls.append(
                    float(
                        F.cross_entropy(
                            logits_pre_fp32, torch.tensor([cont_ids[0]], dtype=torch.long)
                        ).item()
                    )
                )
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
                    nlls.append(
                        float(
                            F.cross_entropy(
                                step_out.logits[:, -1, :].float(),
                                torch.tensor([cont_ids[step_idx + 1]], dtype=torch.long, device=device),
                            ).item()
                        )
                    )
            synchronize(device)
            arm_s = round(time.perf_counter() - t_a0, 3)
            amr_summary = arm_backend.tracker.summary()
            rec = {
                "record_type": "l7_clamp_nll",
                "seq_len": seq_len,
                "sample_id": sample.sample_id,
                "doc_id": doc_id,
                "arm": spec.name,
                "ckpt_label": spec.ckpt_label,
                "clamp_dist": spec.clamp_dist,
                "k_tokens": spec.k_tokens,
                "c_tokens": spec.c_tokens,
                "shared_prefill_s": prefill_s,
                "arm_decode_s": arm_s,
                "mean_nll": round(statistics.fmean(nlls), 6),
                "per_token_nll": [round(x, 6) for x in nlls],
                "amr_summary": amr_summary,
                "state_restore_verified": True,
            }
            new_records.append(rec)
            with records_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            l7_crec = amr_summary.get("per_layer", {}).get("L7", {}).get("candidate_recall_mean")
            l11_frec = amr_summary.get("per_layer", {}).get("L11", {}).get("final_selection_recall_mean")
            _log(
                t0,
                f"L={seq_len} {doc_id[:20]} {spec.name:44s}: nll={rec['mean_nll']:.4f} "
                f"all_amr={amr_summary.get('amr_all_layers_mean')} "
                f"L7_crec={l7_crec} L11_frec={l11_frec} ({arm_s:.2f}s)",
            )
            del arm_backend

        # Run Full-Model CUDA Graph Decode speed comparison on Book 0 (reusing prefill!)
        if s_idx == 0 and not args.skip_speed:
            clamp_modes: list[tuple[str, dict[int, int] | None]] = [("none", None)]
            for dist in args.clamp_dists:
                dtag = f"{dist // 1024}k" if (dist % 1024 == 0) else str(dist)
                clamp_modes.append((f"l7clamp{dtag}", {7: int(dist)}))
            speed_results = benchmark_clamp_cuda_graph_speed(
                model=model,
                adapter=adapter,
                bank=bank_arm3,
                shared_indexer_cache=idx_caches["arm3_stage0"],
                cache=cache,
                cache_argument=cache_argument,
                vocab_size=vocab_size,
                full_attn_layers=full_attn_layers,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
                seq_len=seq_len,
                max_cache_len=max_cache_len,
                first_tok=first_tok,
                gdn_post=gdn_post,
                idx_tail_post=idx_tails["arm3_stage0"],
                kv_checksum=kv_checksum,
                budgets=args.budgets,
                clamp_modes=clamp_modes,
                gen_tokens=args.speed_gen_tokens,
                repeats=args.speed_repeats,
                device=device,
                t0=t0,
            )

        del cache, idx_caches, gdn_post, idx_tails
        gc.collect()
        torch.cuda.empty_cache()

    combined_records = prior_records + new_records
    agg = aggregate_rerank_records(combined_records)
    wall_s = round(time.perf_counter() - t0, 2)
    summary = {
        "schema_version": "s3_l7_clamp_eval_v1",
        "seq_len": args.seq_len,
        "nll_eval_tokens": args.nll_eval_tokens,
        "amr_stride": args.amr_stride,
        "clamp_dists": args.clamp_dists,
        "doc_ids_evaluated": sorted({str(r["doc_id"]) for r in new_records}),
        "dense_parity_check": dense_parity_check,
        "triton_vs_fp32_ref_audit": triton_audit,
        "cache_memory_accounting": cache_memory_accounting,
        "quality_aggregate_4book": agg,
        "full_model_cuda_graph_speed": speed_results,
        "wall_s": wall_s,
        "cost_usd_est": round(wall_s * A100_80GB_USD_PER_SEC, 4),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _log(t0, f"DONE in {wall_s:.2f}s (est ${summary['cost_usd_est']:.4f} Function)")


if __name__ == "__main__":
    main()
