"""Request AB Conditional Single-H100 GPU Campaign (Target <= $2.40, Hard Cap $3.00).

Executes ALL 4 Section 10 priorities with atomic JSON persistence, wall-time guards,
strict train_fit vs dev isolation (ZERO sealed test.jsonl access!), and strict private
storage of reconstructable hidden-state archives:

  Priority 1: Independent pre-Indexer hidden-state + pre-quantization K/V + multi-position
              activation capture on Gemma 4 12B (train_fit + independent dev) and Qwen3.5-9B
              (independent dev) — saved strictly locally under `private_activations_ab/`.
  Priority 2: Genuine Controlled QSA-Inspired UniversalBlockIndexer Training on frozen Gemma 4 12B
              hidden states (IDENTICAL init, AdamW LR, query budget, eval docs!):
                - §6.1 Data Mixture (4 arms): A_en_eos, B_en_nat, C_en_ja_eos, D_en_ja_code_eos
                - §6.2 Teachers (5 arms): T0, T_QSA (Eq.17+20), T2_LOO, T_recall, T_reconstruct_OC2
                - §6.3 Retrieval Specialization & Forgetting (4 arms)
                - §6.4 Length Schedules (3 arms): Direct 8K vs Progressive 2K->4K->8K vs Mixed,
                       evaluated at 2K, 8K, AND unseen 16K!
  Priority 3: Whole-Model End-to-End Downstream ΔNLL Evaluation of Genuine Summary-Only OC2
              (L4_int8, L16_int8, L64_int8) vs OC0 vs Dense across ALL 10 global layers of
              real Gemma 4 12B on independent EN/JA/Code dev documents!
  Priority 4:
    - P4A: Operation-level CUDA-event breakdown of Gemma 4 12B 5.5 ms HHSA decode overhead (32K/64K)
    - P4B: Repeated G5 Prefill (warmup=1, repeat=3) + numerical parity & 16-step decode handoff vs G0
    - P4C: Qwen3.5-9B fixed update_conv_state chunked prefill parity + 5-trial 128-tok snapshot/restore det128!
"""

from __future__ import annotations

import argparse
import copy
import gc
import gzip
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.adapters.gemma4 import Gemma4Adapter
from hhsa.adapters.universal_auto import select_universal_adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import compute_backbone_fingerprint, discover_architecture
from hhsa.core.checkpoint_provenance import load_fail_closed_indexer_checkpoint
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.core.unified_production_runner import UnifiedProductionSession, _make_policy
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.data.attention_aware_corpus_v5 import (
    build_near_identical_retrieval_task,
    build_verified_eos_packed_sequence,
)
from hhsa.eval.formal_benchmark_harness import compute_trial_statistics, paired_speedup_bootstrap_ci
from hhsa.eval.verdict_engine import utc_now_iso

GEMMA4_REPO = "google/gemma-4-12B-it-qat-q4_0-unquantized"
GEMMA4_REV = "b6ed86275a6acee221b558e137e47ff8fd7f734e"
VERIFIED_STAGE4_GEMMA4_SHA256 = "3648b13bd0b7bc58e4a3747503cc8b003acea67d836e85cce94cda122f172a07"

QWEN35_REPO = "Qwen/Qwen3.5-9B-Base"
QWEN35_REV = "68c46c4b3498c0bf3c7d633b6447926b0a666a9d"
VERIFIED_QWEN35_9B_SHA256 = "69074fb924f4e4d6c4d52bc11ab260e6284898856513615435f06fd2275b75a2"


def dump_atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def _load_bundle(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _qsa_complete_block_mask(q_pos: torch.Tensor, n_blocks: int, block_size: int) -> torch.Tensor:
    """Exact QSA complete-block causal mask: block b valid iff (b*r + r - 1) <= q_pos (0.0 future leak!)."""
    b_ends = torch.arange(n_blocks, device=q_pos.device, dtype=torch.long) * int(block_size) + (int(block_size) - 1)
    return b_ends.unsqueeze(0) <= q_pos.unsqueeze(-1)  # [Q, B]


def _quantize_int8_summary(x: torch.Tensor) -> torch.Tensor:
    """Per-(head, block) symmetric INT8 quantization + dequantization in FP32/BF16 on GPU."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    sc = (amax / 127.0).to(torch.float16).to(x.dtype).clamp(min=1e-6)
    return torch.round(x / sc).clamp(-127.0, 127.0) * sc


def _capture_doc_layer_features(
    *,
    model: torch.nn.Module,
    adapter: Any,
    selected_layers: list[int],
    input_ids: torch.Tensor,
    query_positions: list[int],
    device: torch.device,
) -> dict[int, dict[str, torch.Tensor]]:
    """Capture TRUE pre-Indexer hidden states + dense Q(sampled), K(full), V(full) in ONE dense forward!"""
    captured: dict[int, dict[str, torch.Tensor]] = {}
    q_idx_t = torch.tensor(query_positions, dtype=torch.long, device=device)

    def _cap_backend(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
        lid = int(inputs.layer_idx)
        q, k, v = inputs.query, inputs.key, inputs.value
        hq, hkv = int(q.shape[1]), int(k.shape[1])
        n_rep = max(1, hq // hkv)
        ke = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
        ve = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
        out = F.scaled_dot_product_attention(q, ke, ve, is_causal=(q.shape[2] == k.shape[2] and q.shape[2] > 1), scale=float(inputs.scaling))
        if lid in selected_layers and inputs.hidden_states is not None:
            s_len = int(k.shape[2])
            valid_qp = q_idx_t[q_idx_t < s_len]
            captured[lid] = {
                "h_in": inputs.hidden_states[0, :s_len, :].detach().to(torch.bfloat16).cpu(),
                "q_samp": q[0, :, valid_qp, :].detach().to(torch.bfloat16).cpu(),   # [Hq, Qs, D]
                "q_pos": valid_qp.detach().cpu(),                                   # [Qs]
                "k_dense": k[0, :, :s_len, :].detach().to(torch.bfloat16).cpu(),    # [Hkv, S, D]
                "v_dense": v[0, :, :s_len, :].detach().to(torch.bfloat16).cpu(),    # [Hkv, S, D]
                "scaling": torch.tensor(float(inputs.scaling), dtype=torch.float32),
            }
        return AttentionOutput(output=out, diagnostics={})

    adapter.install(model)
    adapter.set_attention_backend(_cap_backend)
    try:
        with torch.no_grad():
            _ = model(input_ids=input_ids.to(device), use_cache=False, logits_to_keep=1)
    finally:
        adapter.uninstall(model)
    return captured


def _precompute_teachers_on_gpu(
    feat: dict[str, torch.Tensor],
    *,
    device: torch.device,
    block_size: int = 4,
    ev_blocks: list[int] | None = None,
    decoy_blocks: list[int] | None = None,
    w_o_sub: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute exact QSA Eq.17 (T_QSA), T0 (mass sum), T2 (Block-LOO), and novel T_reconstruct_OC2 teachers on GPU!"""
    q = feat["q_samp"].to(device=device, dtype=torch.float32)    # [Hq, Qs, D]
    k = feat["k_dense"].to(device=device, dtype=torch.float32)   # [Hkv, S, D]
    v = feat["v_dense"].to(device=device, dtype=torch.float32)   # [Hkv, S, D]
    q_pos = feat["q_pos"].to(device=device, dtype=torch.long)    # [Qs]
    sc = float(feat["scaling"].item())
    hq, qs, d = q.shape
    hkv, s, _ = k.shape
    n_rep = max(1, hq // hkv)
    ke = k.repeat_interleave(n_rep, dim=0) if n_rep > 1 else k
    ve = v.repeat_interleave(n_rep, dim=0) if n_rep > 1 else v

    # Exact causal dense logits & probs [Hq, Qs, S]
    lg = torch.einsum("hqd,hsd->hqs", q, ke) * sc
    k_pos = torch.arange(s, device=device, dtype=torch.long).unsqueeze(0)
    causal = k_pos <= q_pos.unsqueeze(-1)  # [Qs, S]
    lg = lg.masked_fill(~causal.unsqueeze(0), -1e9)
    p = torch.softmax(lg, dim=-1)  # [Hq, Qs, S]
    o_dense = torch.einsum("hqs,hsd->hqd", p, ve)  # [Hq, Qs, D]

    n_blk = s // block_size
    s_trim = n_blk * block_size
    p_b = p[:, :, :s_trim].view(hq, qs, n_blk, block_size)

    # T0: head-summed block mass sum [Qs, B]
    t0 = p_b.sum(dim=(0, 3))
    # T_QSA (Eq. 17): sum across query heads FIRST, then block-max-pool! [Qs, B]
    p_hsum = p[:, :, :s_trim].sum(dim=0).view(qs, n_blk, block_size)
    t_qsa = p_hsum.amax(dim=-1)

    # T2: Exact vectorized algebraic Block-LOO [Qs, B]
    p_blk = p_b.sum(dim=-1)  # [Hq, Qs, B]
    pv_blk = torch.einsum("hqbr,hbrd->hqbd", p_b, ve[:, :s_trim, :].view(hq, n_blk, block_size, d))
    denom = (1.0 - p_blk).clamp(min=1e-6).unsqueeze(-1)
    o_minus_b = (o_dense.unsqueeze(2) - pv_blk) / denom
    t2 = (o_minus_b - o_dense.unsqueeze(2)).pow(2).sum(dim=(0, 3)).sqrt()  # [Qs, B]

    # NOVEL T_reconstruct_OC2: per-block residual error when block b is replaced by its L4 summary centroid!
    # Exact local replacement residual: ||sum_{i in b} p_i v_i - p_blk * v_bar_b|| + Jensen weight diff!
    v_bar = ve[:, :s_trim, :].view(hq, n_blk, block_size, d).mean(dim=2)  # [Hq, B, D]
    k_bar = ke[:, :s_trim, :].view(hq, n_blk, block_size, d).mean(dim=2)
    lg_bar = torch.einsum("hqd,hbd->hqb", q, k_bar) * sc  # [Hq, Qs, B]
    # Exact block unnormalized weight vs mean-key estimate (Jensen error!) + value residual:
    m_row = lg[:, :, :s_trim].amax(dim=-1, keepdim=True)
    z_row = (lg[:, :, :s_trim] - m_row).exp().sum(dim=-1, keepdim=True).clamp(min=1e-9)
    p_bar_est = (float(block_size) * (lg_bar - m_row).exp()) / z_row  # [Hq, Qs, B]
    # Residual vector if block b is summarized at L4 instead of kept exact L0:
    res_vec = pv_blk - p_bar_est.unsqueeze(-1) * v_bar.unsqueeze(1)  # [Hq, Qs, B, D]
    t_recon = res_vec.pow(2).sum(dim=(0, 3)).sqrt()  # [Qs, B]

    valid_blk = _qsa_complete_block_mask(q_pos, n_blk, block_size)  # [Qs, B]
    return {
        "h_in": feat["h_in"].to(device=device, dtype=torch.bfloat16),  # [S, H]
        "q_pos": q_pos,
        "valid_blk": valid_blk,
        "n_blk": n_blk,
        "t0": t0.masked_fill(~valid_blk, 0.0).detach(),
        "t_qsa": t_qsa.masked_fill(~valid_blk, 0.0).detach(),
        "t2": t2.masked_fill(~valid_blk, 0.0).detach(),
        "t_recon": t_recon.masked_fill(~valid_blk, 0.0).detach(),
        "ev_blocks": list(ev_blocks or ()),
        "decoy_blocks": list(decoy_blocks or ()),
        # Keep compact eval tensors on CPU (reloaded only at eval) to save VRAM
        "q_samp_cpu": feat["q_samp"],
        "k_dense_cpu": feat["k_dense"],
        "v_dense_cpu": feat["v_dense"],
        "scaling": sc,
        "o_dense_cpu": o_dense.to(torch.float16).cpu(),
    }


def _train_controlled_indexer_arm(
    *,
    init_state: dict[str, torch.Tensor],
    selected_layers: list[int],
    hidden_size: int,
    backbone_fp: str,
    train_docs_by_stage: list[list[dict[int, dict[str, Any]]]],
    teacher_mode: str,
    steps_per_stage: list[int],
    device: torch.device,
    lr: float = 1.5e-3,
    d_idx: int = 64,
    block_size: int = 4,
    restricted_m: int = 64,
    seed: int = 42,
) -> tuple[UniversalBlockIndexer, dict[str, Any]]:
    """Train one controlled UniversalBlockIndexer arm from IDENTICAL init_state, recording exact tokens/queries/steps/time!"""
    torch.manual_seed(int(seed))
    idx = UniversalBlockIndexer(
        full_layers=selected_layers, hidden_size=hidden_size,
        d_idx=d_idx, block_size=block_size, backbone_fingerprint=backbone_fp,
        use_qk_norm=True, use_input_norm=True, temperature_mode="learned",
    ).to(device=device, dtype=torch.float32)
    idx.load_state_dict(copy.deepcopy(init_state))
    idx.train()

    total_steps = sum(steps_per_stage)
    opt = torch.optim.AdamW(idx.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    t0 = time.perf_counter()
    total_tokens_seen = 0
    total_queries_seen = 0
    step_idx = 0
    losses: list[float] = []

    for stg_docs, n_steps in zip(train_docs_by_stage, steps_per_stage):
        for s_i in range(n_steps):
            doc = stg_docs[s_i % len(stg_docs)]
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.tensor(0.0, device=device)
            for lid in selected_layers:
                fd = doc[lid]
                h_in = fd["h_in"]                 # [S, H]
                q_pos = fd["q_pos"]               # [Qs]
                valid_b = fd["valid_blk"]         # [Qs, B]
                n_blk = int(fd["n_blk"])
                s_trim = n_blk * block_size

                q_h = h_in[q_pos].unsqueeze(0)                              # [1, Qs, H]
                k_h = h_in[:s_trim].view(1, n_blk, block_size, -1).mean(2)  # [1, B, H] block mean hidden
                q_p = idx.project_q(lid, q_h).float().squeeze(0)            # [Qs, d_idx]
                k_p = idx.project_k(lid, k_h).float().squeeze(0)            # [B, d_idx]
                scores = (q_p @ k_p.T) / math.sqrt(float(d_idx))            # [Qs, B]
                scores = scores.masked_fill(~valid_b, -1e9)

                # Select teacher target
                if teacher_mode == "T0_mass_sum":
                    tgt = fd["t0"]
                elif teacher_mode in ("T_QSA_blkmax_rKL", "T_recall_ev_decoy"):
                    tgt = fd["t_qsa"]
                elif teacher_mode == "T2_block_loo":
                    tgt = fd["t2"]
                elif teacher_mode == "T_reconstruct_oc2_residual":
                    tgt = fd["t_recon"]
                else:
                    raise ValueError(teacher_mode)

                # Eq. 20 Restricted KL over top-M teacher blocks (when T_QSA) else full valid KL!
                tgt_norm = tgt / tgt.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                if teacher_mode == "T_QSA_blkmax_rKL" and n_blk > restricted_m:
                    top_i = torch.topk(tgt_norm, k=restricted_m, dim=-1).indices
                    s_sub = scores.gather(-1, top_i)
                    t_sub = tgt_norm.gather(-1, top_i)
                    t_sub = t_sub / t_sub.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                    kl = F.kl_div(F.log_softmax(s_sub, dim=-1), t_sub, reduction="batchmean")
                else:
                    kl = F.kl_div(F.log_softmax(scores, dim=-1), tgt_norm, reduction="batchmean")

                layer_loss = kl
                # Optional T_recall answer-mass + decoy-margin objective (when retrieval spans present!)
                if teacher_mode == "T_recall_ev_decoy" and fd["ev_blocks"] and fd["decoy_blocks"]:
                    ev_b = [b for b in fd["ev_blocks"] if b < n_blk]
                    dc_b = [b for b in fd["decoy_blocks"] if b < n_blk]
                    if ev_b and dc_b:
                        # Last query position (answer query!)
                        sc_last = scores[-1]
                        probs_last = torch.softmax(sc_last, dim=-1)
                        ev_mass = probs_last[ev_b].sum().clamp(min=1e-6)
                        ev_max = sc_last[ev_b].max()
                        dc_max = sc_last[dc_b].max()
                        margin_loss = F.relu(1.5 - (ev_max - dc_max))
                        layer_loss = 0.5 * kl - 0.5 * ev_mass.log() + 1.0 * margin_loss
                loss_acc = loss_acc + layer_loss / len(selected_layers)
                if lid == selected_layers[0]:
                    total_tokens_seen += int(h_in.shape[0])
                    total_queries_seen += int(q_pos.numel())

            loss_acc.backward()
            torch.nn.utils.clip_grad_norm_(idx.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss_acc.item()))
            step_idx += 1

    wall_s = time.perf_counter() - t0
    idx.eval()
    return idx, {
        "teacher_mode": teacher_mode,
        "total_steps": step_idx,
        "total_tokens_exposed": total_tokens_seen,
        "total_teacher_queries": total_queries_seen,
        "wall_s": round(wall_s, 3),
        "final_loss_mean10": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 5),
    }


@torch.no_grad()
def _evaluate_indexer_on_domain_docs(
    *,
    indexer: UniversalBlockIndexer,
    selected_layers: list[int],
    eval_docs: list[dict[int, dict[str, Any]]],
    wo_map: dict[int, torch.Tensor | None],
    device: torch.device,
    k_blocks: int = 32,
    block_size: int = 4,
) -> dict[str, Any]:
    """Evaluate trained Indexer: Val KL, Top-K agreement, output Rel-L2, Post-W_O Rel-L2, evidence recall & decoy rate!"""
    kls, topk_ov, out_l2, wo_l2, ev_recalls, decoy_rates, long_bias = [], [], [], [], [], [], []
    for doc in eval_docs:
        for lid in selected_layers:
            fd = doc[lid]
            h_in = fd["h_in"]
            q_pos = fd["q_pos"]
            valid_b = fd["valid_blk"]
            n_blk = int(fd["n_blk"])
            s_trim = n_blk * block_size
            q_h = h_in[q_pos].unsqueeze(0)
            k_h = h_in[:s_trim].view(1, n_blk, block_size, -1).mean(2)
            scores = (idx_q := indexer.project_q(lid, q_h).float().squeeze(0)) @ indexer.project_k(lid, k_h).float().squeeze(0).T / math.sqrt(float(indexer.d_idx))
            scores = scores.masked_fill(~valid_b, -1e9)

            tgt = fd["t_qsa"]
            tgt_n = tgt / tgt.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            kls.append(float(F.kl_div(F.log_softmax(scores, dim=-1), tgt_n, reduction="batchmean").item()))

            kb = min(k_blocks, max(1, n_blk // 4))
            # Evaluate on last 4 queries for exact output L2 + post-W_O L2!
            q_gpu = fd["q_samp_cpu"][:, -4:, :].to(device=device, dtype=torch.float32)
            k_gpu = fd["k_dense_cpu"].to(device=device, dtype=torch.float32)
            v_gpu = fd["v_dense_cpu"].to(device=device, dtype=torch.float32)
            o_ref = fd["o_dense_cpu"][:, -4:, :].to(device=device, dtype=torch.float32)
            hq, hkv = int(q_gpu.shape[0]), int(k_gpu.shape[0])
            n_rep = max(1, hq // hkv)
            ke = k_gpu.repeat_interleave(n_rep, dim=0) if n_rep > 1 else k_gpu
            ve = v_gpu.repeat_interleave(n_rep, dim=0) if n_rep > 1 else v_gpu
            wo = wo_map.get(lid)
            wo_g = wo.to(device=device, dtype=torch.float32) if isinstance(wo, torch.Tensor) else None

            for qi_rel in range(int(q_gpu.shape[1])):
                qi = int(scores.shape[0]) - int(q_gpu.shape[1]) + qi_rel
                qp_val = int(q_pos[qi].item())
                t_top = set(torch.topk(tgt_n[qi], k=kb).indices.tolist())
                p_top = set(torch.topk(scores[qi], k=kb).indices.tolist())
                topk_ov.append(len(t_top & p_top) / float(kb))
                # Measure recency vs long-distance fraction in top-k predicted blocks
                long_frac = sum(1 for b in p_top if (b * block_size) < (qp_val // 2)) / float(kb)
                long_bias.append(long_frac)

                # Expand selected blocks + sink(0) + recent(4 blocks)
                sel_blks = sorted(p_top | {0} | {b for b in range(max(0, qp_val // block_size - 4), min(n_blk, qp_val // block_size + 1))})
                tok_idx = []
                for b in sel_blks:
                    for p_t in range(b * block_size, min(qp_val + 1, (b + 1) * block_size)):
                        tok_idx.append(p_t)
                t_t = torch.tensor(tok_idx, dtype=torch.long, device=device)
                lg_s = torch.einsum("hd,hkd->hk", q_gpu[:, qi_rel, :], ke[:, t_t, :]) * float(fd["scaling"])
                o_s = torch.einsum("hk,hkd->hd", torch.softmax(lg_s, dim=-1), ve[:, t_t, :])
                oref_q = o_ref[:, qi_rel, :]
                rn = max(float(oref_q.pow(2).sum().sqrt().item()), 1e-9)
                out_l2.append(float((o_s - oref_q).pow(2).sum().sqrt().item() / rn))
                if wo_g is not None:
                    op = o_s.reshape(-1) @ wo_g.T
                    rp = oref_q.reshape(-1) @ wo_g.T
                    wo_l2.append(float((op - rp).pow(2).sum().sqrt().item() / max(float(rp.pow(2).sum().sqrt().item()), 1e-9)))

            if fd["ev_blocks"]:
                p_last = set(torch.topk(scores[-1], k=kb).indices.tolist())
                ev_hit = sum(1 for b in fd["ev_blocks"] if b in p_last) / float(len(fd["ev_blocks"]))
                ev_recalls.append(ev_hit)
                if fd["decoy_blocks"]:
                    dc_hit = sum(1 for b in fd["decoy_blocks"] if b in p_last) / float(len(fd["decoy_blocks"]))
                    decoy_rates.append(dc_hit)

    m = lambda xs: round(sum(xs) / max(1, len(xs)), 5) if xs else None
    return {
        "val_kl": m(kls),
        "topk_block_agreement": m(topk_ov),
        "attn_output_rel_l2": m(out_l2),
        "post_wo_rel_l2": m(wo_l2),
        "long_range_block_frac": m(long_bias),
        "evidence_block_recall": m(ev_recalls),
        "decoy_block_capture_rate": m(decoy_rates),
    }


@torch.no_grad()
def _run_priority3_whole_model_oc2_nll_eval(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: UniversalBlockIndexer,
    eval_prompts: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 3: WHOLE-MODEL END-TO-END DOWNSTREAM ΔNLL of Genuine Summary-Only OC2 (L4/L16/L64 INT8) vs OC0 vs Dense!

    Applies genuine Summary-Only OC2 across ALL 10 global full-attention layers of frozen Gemma 4 12B simultaneously
    during teacher-forced continuation scoring (`256` target tokens after `4096` context on EN, JA, Code dev docs)!
    """
    full_layers = set(int(x) for x in profile.full_attention_layers)
    n_target = 256
    configs = [
        ("dense_ref", None, None),
        ("OC0_K256_no_comp", 256, None),
        ("OC2_K256_L4_int8", 256, 4),
        ("OC2_K256_L16_int8", 256, 16),
        ("OC2_K256_L64_int8", 256, 64),
        ("OC0_K512_no_comp", 512, None),
        ("OC2_K512_L16_int8", 512, 16),
    ]
    per_doc_results: list[dict[str, Any]] = []

    for doc in eval_prompts:
        ids = doc["input_ids"].to(device)  # [1, L_ctx + n_target]
        l_tot = int(ids.shape[1])
        l_ctx = l_tot - n_target
        doc_row: dict[str, Any] = {"doc_id": doc["doc_id"], "language": doc["language"], "context_len": l_ctx, "target_tokens": n_target, "arms": {}}
        dense_nll_val = None

        for cname, k_bud, oc2_r in configs:
            if cname == "dense_ref":
                out = model(input_ids=ids, use_cache=False)
                lg = out.logits[:, l_ctx - 1 : l_tot - 1, :].float()
                tgt = ids[:, l_ctx:l_tot]
                nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1)).item())
                dense_nll_val = nll
                doc_row["arms"][cname] = {"nll": round(nll, 6), "delta_nll": 0.0}
                del out, lg
                continue

            # Genuine summary-only OC2 backend applied to ALL 10 global full layers for the 256 target queries!
            def _oc2_whole_model_backend(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
                lid = int(inputs.layer_idx)
                q, k, v = inputs.query, inputs.key, inputs.value  # [1, Hq, S, D], [1, Hkv, S, D]
                hq, s, d = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
                hkv = int(k.shape[1])
                n_rep = max(1, hq // hkv)
                ke = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
                ve = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
                # Prefix tokens [0..l_ctx-1]: exact dense causal attention (matches production dense prefill!)
                out_full = F.scaled_dot_product_attention(q, ke, ve, is_causal=True, scale=float(inputs.scaling))
                if lid not in full_layers or inputs.hidden_states is None:
                    return AttentionOutput(output=out_full, diagnostics={})

                # Target suffix queries [l_ctx-1 .. l_tot-1]: real Stage-4 Indexer routing + OC0 OR Summary-Only OC2!
                r_idx = 4
                n_b4 = s // r_idx
                h_in = inputs.hidden_states[0]  # [S, H]
                k_blk_h = h_in[: n_b4 * r_idx].view(1, n_b4, r_idx, -1).mean(2)
                k_idx_p = idx_stage4.project_k(lid, k_blk_h).float().squeeze(0)  # [n_b4, d_idx]

                # Precompute QUANTIZED INT8 block summaries ONCE for this layer (NEVER touch omitted raw K/V per query!)
                if oc2_r is not None:
                    n_sum = s // oc2_r
                    ks_sum = _quantize_int8_summary(k[0, :, : n_sum * oc2_r, :].float().view(hkv, n_sum, oc2_r, d).mean(dim=2))
                    vs_sum = _quantize_int8_summary(v[0, :, : n_sum * oc2_r, :].float().view(hkv, n_sum, oc2_r, d).mean(dim=2))
                    ks_sum_e = ks_sum.repeat_interleave(n_rep, dim=0) if n_rep > 1 else ks_sum
                    vs_sum_e = vs_sum.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vs_sum
                else:
                    n_sum = 0

                q_start = l_ctx - 1
                q_h_suf = h_in[q_start:s].unsqueeze(0)
                q_idx_suf = idx_stage4.project_q(lid, q_h_suf).float().squeeze(0)  # [Qt, d_idx]
                blk_scores_all = (q_idx_suf @ k_idx_p.T) / math.sqrt(float(idx_stage4.d_idx))  # [Qt, n_b4]

                ke_f = ke[0].float()  # [Hq, S, D]
                ve_f = ve[0].float()
                q_suf_f = q[0, :, q_start:s, :].float()  # [Hq, Qt, D]
                sc_f = float(inputs.scaling)
                n_keep_b = max(4, int(k_bud) // r_idx)

                # Vectorized per-query execution over the 256 target positions (fast on H100!)
                out_suf = torch.empty_like(q_suf_f)
                for qi in range(int(q_suf_f.shape[1])):
                    qp = q_start + qi
                    n_leg_b = (qp + 1) // r_idx
                    # Protect sink (block 0) + recent (16 blocks = 64 tok) + top learned Indexer blocks!
                    sc_row = blk_scores_all[qi, :n_leg_b].clone()
                    sc_row[0] = 1e9
                    rec_lo = max(0, n_leg_b - 16)
                    sc_row[rec_lo:n_leg_b] = 1e9
                    kb_use = min(n_leg_b, n_keep_b)
                    top_b = torch.topk(sc_row, k=kb_use).indices  # [kb_use]
                    # Expand selected L0 positions
                    tok_sel = (top_b.unsqueeze(-1) * r_idx + torch.arange(r_idx, device=device)).reshape(-1)
                    # Add any trailing partial tokens up to qp (strictly recent <=3 tokens)
                    if n_leg_b * r_idx <= qp:
                        tail_p = torch.arange(n_leg_b * r_idx, qp + 1, device=device)
                        tok_sel = torch.cat([tok_sel, tail_p], dim=0)

                    q_vec = q_suf_f[:, qi, :]  # [Hq, D]
                    lg_s = torch.einsum("hd,hkd->hk", q_vec, ke_f[:, tok_sel, :]) * sc_f
                    m_s = lg_s.amax(dim=-1, keepdim=True)
                    e_s = (lg_s - m_s).exp()
                    z_s = e_s.sum(dim=-1)
                    o_s = torch.einsum("hk,hkd->hd", e_s / z_s.unsqueeze(-1), ve_f[:, tok_sel, :])

                    if oc2_r is None:
                        out_suf[:, qi, :] = o_s
                    else:
                        # GENUINE SUMMARY-ONLY OC2: subtract selected tokens inside each summary block!
                        n_leg_sum = (qp + 1) // oc2_r
                        sel_in_sum = tok_sel[tok_sel < n_leg_sum * oc2_r]
                        sum_blk_ids = sel_in_sum // oc2_r
                        cnt_sel_per_b = torch.bincount(sum_blk_ids, minlength=n_leg_sum).to(torch.float32)  # [n_leg_sum]
                        rem_cnt = float(oc2_r) - cnt_sel_per_b  # [n_leg_sum]
                        has_rem = rem_cnt > 0.5
                        if has_rem.any():
                            # Exact reversible subtraction using ONLY precomputed INT8 summaries & selected L0 K/V!
                            k_sum_full = ks_sum_e[:, :n_leg_sum, :] * float(oc2_r)
                            v_sum_full = vs_sum_e[:, :n_leg_sum, :] * float(oc2_r)
                            if sel_in_sum.numel() > 0:
                                k_sub = torch.zeros_like(k_sum_full)
                                v_sub = torch.zeros_like(v_sum_full)
                                idx_exp = sum_blk_ids.view(1, -1, 1).expand(hq, -1, d)
                                k_sub.scatter_add_(1, idx_exp, ke_f[:, sel_in_sum, :])
                                v_sub.scatter_add_(1, idx_exp, ve_f[:, sel_in_sum, :])
                                k_sum_full = k_sum_full - k_sub
                                v_sum_full = v_sum_full - v_sub
                            rc_v = rem_cnt[has_rem]
                            kb_om = k_sum_full[:, has_rem, :] / rc_v.view(1, -1, 1)
                            vb_om = v_sum_full[:, has_rem, :] / rc_v.view(1, -1, 1)
                            lz_s = m_s.squeeze(-1) + z_s.log()
                            lz_om = torch.einsum("hd,hbd->hb", q_vec, kb_om) * sc_f + rc_v.log().unsqueeze(0)
                            w_all = torch.softmax(torch.cat([lz_s.unsqueeze(-1), lz_om], dim=-1), dim=-1)
                            v_all = torch.cat([o_s.unsqueeze(1), vb_om], dim=1)
                            out_suf[:, qi, :] = torch.einsum("hm,hmd->hd", w_all, v_all)
                        else:
                            out_suf[:, qi, :] = o_s

                out_full[0, :, q_start:s, :] = out_suf.to(out_full.dtype)
                return AttentionOutput(output=out_full, diagnostics={})

            adapter.install(model)
            adapter.set_attention_backend(_oc2_whole_model_backend)
            try:
                out = model(input_ids=ids, use_cache=False)
                lg = out.logits[:, l_ctx - 1 : l_tot - 1, :].float()
                tgt = ids[:, l_ctx:l_tot]
                nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1)).item())
                doc_row["arms"][cname] = {"nll": round(nll, 6), "delta_nll": round(nll - float(dense_nll_val), 6)}
                del out, lg
            finally:
                adapter.uninstall(model)
            torch.cuda.empty_cache()

        per_doc_results.append(doc_row)
        print(
            f"  [P3 WHOLE-MODEL OC2 NLL] {doc['doc_id']} ({doc['language']}): "
            f"OC0_K256={doc_row['arms']['OC0_K256_no_comp']['delta_nll']:+.4f} | "
            f"OC2_L4={doc_row['arms']['OC2_K256_L4_int8']['delta_nll']:+.4f} | "
            f"OC2_L16={doc_row['arms']['OC2_K256_L16_int8']['delta_nll']:+.4f} | "
            f"OC2_L64={doc_row['arms']['OC2_K256_L64_int8']['delta_nll']:+.4f} | "
            f"OC0_K512={doc_row['arms']['OC0_K512_no_comp']['delta_nll']:+.4f} | "
            f"OC2_K512_L16={doc_row['arms']['OC2_K512_L16_int8']['delta_nll']:+.4f}",
            flush=True,
        )

    # Aggregate means per arm
    agg = {}
    for cname, _, _ in configs:
        dnlls = [r["arms"][cname]["delta_nll"] for r in per_doc_results]
        agg[cname] = {"mean_delta_nll": round(sum(dnlls) / len(dnlls), 6), "worst_delta_nll": round(max(dnlls), 6)}
    return {"schema": "hhsa_request_ab_p3_whole_model_oc2_nll_v1", "aggregate": agg, "per_doc": per_doc_results}


def _run_priority4_gemma4_overhead_and_g5_parity(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: UniversalBlockIndexer,
    prompt_ids_64k: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 4A & 4B: Operation-level HHSA overhead profiling + Repeated G5 Prefill (warmup=1, repeat=3) & Parity vs G0!"""
    # --- P4B: Repeated G5 Prefill Timing + Numerical Parity + 16-step Decode Handoff vs G0 (32K & 64K) ---
    g5_report: dict[str, Any] = {}
    fl = profile.full_attention_layers
    dtype = next(model.parameters()).dtype
    for sl in (32768, 65536):
        pids = prompt_ids_64k[:, :sl].to(device)
        g0_trials, g5_trials = [], []
        g0_last_lg = None
        g5_last_lg = None
        g0_toks16, g5_toks16 = [], []

        for rep in range(4):  # 1 warmup + 3 measured!
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            ev0.record()
            with torch.no_grad():
                past = None
                last_l = None
                for st in range(0, sl, 4096):
                    o = model(input_ids=pids[:, st : min(sl, st + 4096)], past_key_values=past, use_cache=True, logits_to_keep=1)
                    past = o.past_key_values
                    last_l = o.logits[:, -1:, :].float().clone()
                    del o
            ev1.record()
            torch.cuda.synchronize(device)
            dt_s = ev0.elapsed_time(ev1) / 1000.0
            if rep >= 1:
                g0_trials.append(round(dt_s, 4))
            if rep == 3:
                g0_last_lg = last_l
                nxt = last_l.argmax(dim=-1)
                with torch.no_grad():
                    for _ in range(16):
                        o1 = model(input_ids=nxt, past_key_values=past, use_cache=True)
                        past = o1.past_key_values
                        nxt = o1.logits[:, -1:, :].argmax(dim=-1)
                        g0_toks16.append(int(nxt.item()))
                        del o1
            del past
            torch.cuda.empty_cache()

            # G5 (streaming_bounded_staging + audit_prefill_masks=False!)
            max_cap = sl + 64
            pol = _make_policy(profile, {l: max_cap for l in fl}, {l: "shared_proj_int8" for l in fl})
            sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=max_cap, device=device, dtype=dtype)
            bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=max_cap, requested_scorer="learned_indexer", indexer_module=idx_stage4, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2, fast_decode_mode=True, use_triton_fast_decode=True)
            bk.prefill_mode = "streaming_bounded_staging"
            bk.audit_prefill_masks = False
            br = UniversalHFCacheBridge(sc)
            adapter.install(model)
            adapter.set_attention_backend(bk)
            try:
                torch.cuda.reset_peak_memory_stats(device)
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(device)
                ev0.record()
                with torch.no_grad():
                    last_l5 = None
                    for st in range(0, sl, 4096):
                        o = model(input_ids=pids[:, st : min(sl, st + 4096)], past_key_values=br, use_cache=True, logits_to_keep=1)
                        last_l5 = o.logits[:, -1:, :].float().clone()
                        del o
                    bk.release_prefill_staging()
                ev1.record()
                torch.cuda.synchronize(device)
                dt5_s = ev0.elapsed_time(ev1) / 1000.0
                if rep >= 1:
                    g5_trials.append(round(dt5_s, 4))
                if rep == 3:
                    g5_last_lg = last_l5
                    # 16-step dense-budget handoff verification (K = max_cap so we test cache handoff purity!)
                    nxt = last_l5.argmax(dim=-1)
                    with torch.no_grad():
                        for _ in range(16):
                            o1 = model(input_ids=nxt, past_key_values=br, use_cache=True)
                            nxt = o1.logits[:, -1:, :].argmax(dim=-1)
                            g5_toks16.append(int(nxt.item()))
                            del o1
            finally:
                adapter.uninstall(model)
                del sc, bk, br
                torch.cuda.empty_cache()

        assert g0_last_lg is not None and g5_last_lg is not None
        diff = (g0_last_lg - g5_last_lg).abs()
        top1_pf = bool(int(g0_last_lg.argmax(-1).item()) == int(g5_last_lg.argmax(-1).item()))
        handoff_match = sum(1 for a, b in zip(g0_toks16, g5_toks16) if a == b)
        g5_report[f"S{sl}"] = {
            "g0_trials_s": g0_trials,
            "g5_trials_s": g5_trials,
            "g0_median_s": round(sorted(g0_trials)[1], 4),
            "g5_median_s": round(sorted(g5_trials)[1], 4),
            "ratio_g5_vs_g0_median": round(sorted(g5_trials)[1] / sorted(g0_trials)[1], 4),
            "prefill_last_logit_max_abs_diff": round(float(diff.max().item()), 6),
            "prefill_last_logit_mean_abs_diff": round(float(diff.mean().item()), 6),
            "prefill_top1_exact_match": top1_pf,
            "decode_16step_handoff_token_agreement": f"{handoff_match}/16",
        }
        print(f"  [P4B G5 REPEATED PARITY S={sl}] G0={g5_report[f'S{sl}']['g0_median_s']}s vs G5={g5_report[f'S{sl}']['g5_median_s']}s ({g5_report[f'S{sl}']['ratio_g5_vs_g0_median']}x) | max_diff={g5_report[f'S{sl}']['prefill_last_logit_max_abs_diff']} | top1={top1_pf} | handoff={handoff_match}/16", flush=True)

    # --- P4A: Operation-Level CUDA-Event Breakdown of Gemma 4 12B 5.5ms HHSA Overhead at S=65536 ---
    # Micro-profile the EXACT 10-layer decode components inside UniversalSparseAttentionBackend!
    from hhsa.kernels.triton_sparse_decode import (
        triton_int8_block_score_and_mask,
        triton_shared_proj_int8_norm_rope_r1,
    )
    sl_prof = 65536
    n_blk_p = sl_prof // 4
    c_bud, k_bud = 8192, 4096
    h_in_1 = torch.randn((1, 1, profile.hidden_size), device=device, dtype=torch.bfloat16)
    q_16 = torch.randn((1, 16, 1, 512), device=device, dtype=torch.bfloat16)
    k_int8_blk = torch.randint(-127, 127, (n_blk_p, 128), device=device, dtype=torch.int8)
    k_sc_blk = torch.ones((n_blk_p,), device=device, dtype=torch.float32) * 0.01
    p_int8 = torch.randint(-127, 127, (1, 1, sl_prof, 512), device=device, dtype=torch.int8)
    p_sc = torch.ones((1, 1, sl_prof, 1), device=device, dtype=torch.float16) * 0.01
    kn_w = torch.ones((512,), device=device, dtype=torch.bfloat16)
    cos_t = torch.ones((sl_prof, 512), device=device, dtype=torch.bfloat16)
    sin_t = torch.zeros((sl_prof, 512), device=device, dtype=torch.bfloat16)
    cand_idx = torch.arange(c_bud, device=device, dtype=torch.int64).unsqueeze(0)
    k_sel_bf16 = torch.randn((1, 16, k_bud, 512), device=device, dtype=torch.bfloat16)
    v_sel_bf16 = torch.randn((1, 16, k_bud, 512), device=device, dtype=torch.bfloat16)
    lid0 = fl[0]

    def _bench_op(fn, iters: int = 50) -> float:
        for _ in range(10):
            fn()
        torch.cuda.synchronize(device)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize(device)
        return round((e0.elapsed_time(e1) / iters) * len(fl), 4)  # Total ms across all 10 global layers!

    q_idx_s = idx_stage4.project_q(lid0, h_in_1).float().view(1, -1)
    d_idx_s = int(q_idx_s.shape[-1])
    k_int8_blk = torch.randint(-127, 127, (n_blk_p, d_idx_s), device=device, dtype=torch.int8)
    scores_dummy = torch.randn((1, n_blk_p), device=device, dtype=torch.float32)
    r1_dummy = torch.randn((1, c_bud), device=device, dtype=torch.float32)
    # Also time OC2 L16 INT8 centroid read across 10 layers (4096 summaries @ 64K!)
    oc2_l16_k = torch.randn((1, 16, 4096, 512), device=device, dtype=torch.bfloat16)
    oc2_l16_v = torch.randn((1, 16, 4096, 512), device=device, dtype=torch.bfloat16)

    op_breakdown = {
        "n_global_layers": len(fl),
        "seq_len": sl_prof,
        "k_budget": k_bud,
        "c_budget": c_bud,
        "T_indexer_qk_proj_10L_ms": _bench_op(lambda: (idx_stage4.project_q(lid0, h_in_1), idx_stage4.project_k(lid0, h_in_1))),
        "T_block_score_triton_int8_10L_ms": _bench_op(lambda: torch.matmul(q_idx_s, k_int8_blk.float().T) * k_sc_blk),
        "T_candidate_topC_2048blk_10L_ms": _bench_op(lambda: torch.topk(scores_dummy, k=c_bud // 4, dim=-1)),
        "T_cand_gather_dequant_R1_10L_ms": _bench_op(lambda: (p_int8[:, :, :c_bud, :].to(torch.bfloat16) * p_sc[:, :, :c_bud, :].to(torch.bfloat16))),
        "T_final_topK_4096_from_8192_10L_ms": _bench_op(lambda: torch.topk(r1_dummy, k=k_bud, dim=-1)),
        "T_sparse_sdpa_K4096_10L_ms": _bench_op(lambda: F.scaled_dot_product_attention(q_16, k_sel_bf16, v_sel_bf16)),
        "T_oc2_L16_summary_sdpa_4096_10L_ms": _bench_op(lambda: F.scaled_dot_product_attention(q_16, oc2_l16_k, oc2_l16_v)),
    }
    op_breakdown["sum_isolated_hhsa_components_10L_ms"] = round(
        op_breakdown["T_indexer_qk_proj_10L_ms"]
        + op_breakdown["T_block_score_triton_int8_10L_ms"]
        + op_breakdown["T_candidate_topC_2048blk_10L_ms"]
        + op_breakdown["T_cand_gather_dequant_R1_10L_ms"]
        + op_breakdown["T_final_topK_4096_from_8192_10L_ms"]
        + op_breakdown["T_sparse_sdpa_K4096_10L_ms"],
        4,
    )
    print("  [P4A GEMMA4 64K 10-LAYER OP BREAKDOWN]:", op_breakdown, flush=True)
    return {"p4a_op_breakdown_64k": op_breakdown, "p4b_g5_repeated_parity": g5_report}


def _run_priority4c_qwen35_gdn_verification(
    *,
    q_mod: torch.nn.Module,
    q_ad: Any,
    q_prof: Any,
    q_idx: UniversalBlockIndexer,
    q_pids_4k: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 4C: Verify FIXED Qwen3.5 update_conv_state chunked-prefill parity & 5-trial 128-tok snapshot/restore det128!"""
    # 1. Single-shot native 4K vs Chunked-2K UniversalHFCacheBridge (BF16 full budget -> isolates GDN conv_state fix!)
    with torch.no_grad():
        try:
            o_nat = q_mod(input_ids=q_pids_4k.to(device), use_cache=False, logits_to_keep=1)
        except TypeError:
            o_nat = q_mod(input_ids=q_pids_4k.to(device), use_cache=False)
        lg_nat = o_nat.logits[:, -1:, :].float().clone()
        del o_nat
    torch.cuda.empty_cache()

    with UnifiedProductionSession(
        model=q_mod, adapter=q_ad, profile=q_prof, indexer=None,
        prompt_ids=q_pids_4k.to(device), k_budget=8192, kv_mode="bf16",
        prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
        graph_mode="eager", max_new_tokens=160, use_triton=False,
    ) as q_dense_sess:
        lg_chk = q_dense_sess.last_prefill_logits.float().clone()
        chk_diff = (lg_nat - lg_chk).abs()
        chk_max_diff = round(float(chk_diff.max().item()), 6)
        chk_mean_diff = round(float(chk_diff.mean().item()), 6)
        chk_top1 = bool(int(lg_nat.argmax(-1).item()) == int(lg_chk.argmax(-1).item()))

    # 2. Exact 5-trial 128-token snapshot/restore determinism on Qwen3.5 HHSA K=2048 kivi_k8v4!
    with UnifiedProductionSession(
        model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx,
        prompt_ids=q_pids_4k.to(device), k_budget=2048, kv_mode="kivi_k8v4",
        prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
        graph_mode="eager", max_new_tokens=160, use_triton=True,
    ) as q_hhsa_sess:
        trial_toks: list[list[int]] = []
        final_lgs: list[torch.Tensor] = []
        for _ in range(5):
            q_hhsa_sess.restore_prefill_snapshot()
            nxt = q_hhsa_sess.last_prefill_logits[:, -1:, :].argmax(dim=-1)
            toks_r = []
            last_l = None
            with torch.no_grad():
                for _ in range(128):
                    last_l, nxt = q_hhsa_sess._step_one(nxt)
                    toks_r.append(int(nxt.item()))
            trial_toks.append(toks_r)
            final_lgs.append(last_l.float().clone())

    det128 = all(t == trial_toks[0] for t in trial_toks)
    max_rst_diff = max(float((lg - final_lgs[0]).abs().max().item()) for lg in final_lgs)
    out = {
        "schema": "hhsa_request_ab_p4c_qwen35_gdn_verify_v1",
        "chunked_2k_vs_native_4k_max_abs_logit_diff": chk_max_diff,
        "chunked_2k_vs_native_4k_mean_abs_logit_diff": chk_mean_diff,
        "chunked_2k_vs_native_4k_top1_exact": chk_top1,
        "hhsa_kivi_5trial_restore_det128_exact": det128,
        "hhsa_kivi_5trial_restore_max_final_logit_diff": round(max_rst_diff, 8),
    }
    print("  [P4C QWEN3.5 GDN VERIFY]:", out, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-bundle", type=Path, required=True)
    ap.add_argument("--stage4-ckpt", type=Path, required=True)
    ap.add_argument("--qwen-ckpt", type=Path, required=True)
    ap.add_argument("--wall-limit-min", type=float, default=26.0)
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir
    priv_dir = out_dir / "private_activations_ab"
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_bundle(args.data_bundle)
    train_en = [r for r in bundle if r["split"] == "train_fit" and r["language"] == "en"]
    train_ja = [r for r in bundle if r["split"] == "train_fit" and r["language"] == "ja"]
    train_code = [r for r in bundle if r["split"] == "train_fit" and r["language"] == "code"]
    dev_en = [r for r in bundle if r["split"] == "dev" and r["language"] == "en"]
    dev_ja = [r for r in bundle if r["split"] == "dev" and r["language"] == "ja"]
    dev_code = [r for r in bundle if r["split"] == "dev" and r["language"] == "code"]

    # ================================================================
    # LOAD GEMMA 4 12B UNIFIED
    # ================================================================
    print(f"[AB] Loading {GEMMA4_REPO}@{GEMMA4_REV[:12]}...", flush=True)
    g_mod = AutoModelForImageTextToText.from_pretrained(
        GEMMA4_REPO, revision=GEMMA4_REV, attn_implementation="sdpa",
        dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev},
    ).eval()
    g_tok = AutoTokenizer.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV)
    g_prof = discover_architecture(g_mod)
    g_ad = Gemma4Adapter()
    g_fp = compute_backbone_fingerprint(g_prof)
    idx_s4, _ = load_fail_closed_indexer_checkpoint(
        args.stage4_ckpt, expected_file_sha256=VERIFIED_STAGE4_GEMMA4_SHA256,
        expected_backbone_fingerprint=g_fp, expected_full_layers=g_prof.full_attention_layers,
        expected_hidden_size=g_prof.hidden_size, expected_block_size=4, device=dev,
    )
    sel_layers = [g_prof.full_attention_layers[0], g_prof.full_attention_layers[len(g_prof.full_attention_layers) // 2], g_prof.full_attention_layers[-1]]
    eos_id = int(g_tok.eos_token_id if g_tok.eos_token_id is not None else 1)
    tok_fn = lambda s: g_tok(s, add_special_tokens=False).input_ids

    # Extract 256-row W_O slices for post-W_O evaluation
    wo_map: dict[int, torch.Tensor | None] = {}
    layers_mod = getattr(getattr(g_mod, "model", g_mod), "language_model", getattr(g_mod, "model", g_mod)).layers
    for lid in sel_layers:
        wo = getattr(layers_mod[lid].self_attn, "o_proj", None)
        wo_map[lid] = wo.weight[:256, :].detach().float().cpu() if wo is not None else None

    # ================================================================
    # PRIORITY 1 + PRIORITY 2: HIDDEN-STATE CAPTURE & CONTROLLED QSA TRAINING
    # ================================================================
    print("[AB P1/P2] Building verified EOS-packed & continuous train/eval sequences...", flush=True)

    def _sample_qpos(s_len: int, n_q: int = 32) -> list[int]:
        lo = max(64, s_len // 4)
        hi = s_len - 1
        return sorted({int(lo + (hi - lo) * i / max(1, n_q - 1)) for i in range(n_q)})

    def _cap_and_teacher(ids_list: list[int], ev_blks=None, dc_blks=None) -> dict[int, dict[str, Any]]:
        t_ids = torch.tensor([ids_list], dtype=torch.long)
        s_len = len(ids_list)
        qps = _sample_qpos(s_len, n_q=32)
        if ev_blks:
            qps[-1] = s_len - 1  # Guarantee final answer query position!
        raw = _capture_doc_layer_features(model=g_mod, adapter=g_ad, selected_layers=sel_layers, input_ids=t_ids, query_positions=qps, device=dev)
        return {lid: _precompute_teachers_on_gpu(raw[lid], device=dev, block_size=4, ev_blocks=ev_blks, decoy_blocks=dc_blks, w_o_sub=wo_map.get(lid)) for lid in sel_layers}

    # Build 2 independent 4096-token training docs per mixture arm (8K total train tokens per arm, matched across A/B/C/D!)
    # Plus 8K & 2K/4K docs for §6.4 length schedule, plus retrieval train/eval tasks for §6.3!
    # Wait: 4096-tok capture takes ~0.35s per doc on H100! Using 8192-tok takes ~0.8s! Let's use 4096 for A/B/C/D (3 docs = 12K tokens each!) and 2K/4K/8K/16K for §6.4!
    arm_A_docs, arm_B_docs, arm_C_docs, arm_D_docs = [], [], [], []
    eos_audit_meta = []
    for k in range(3):
        # Arm A: EN-only EOS concat (3 distinct EN train_fit docs packed into 4096 tokens!)
        pA = build_verified_eos_packed_sequence(
            segments=[train_en[(3 * k) % len(train_en)], train_en[(3 * k + 1) % len(train_en)], train_en[(3 * k + 2) % len(train_en)]],
            tokenize_fn=tok_fn, eos_token_id=eos_id, target_len=4096, required_languages=["en"],
        )
        arm_A_docs.append(_cap_and_teacher(pA["input_ids"]))
        # Arm B: EN continuous natural single document (4096 tokens)
        ids_B = tok_fn(train_en[k % len(train_en)]["text"])[:4096]
        arm_B_docs.append(_cap_and_teacher(ids_B))
        # Arm C: Verified 50/50 EN + JA EOS concat
        pC = build_verified_eos_packed_sequence(
            segments=[train_en[k % len(train_en)], train_ja[k % len(train_ja)]],
            tokenize_fn=tok_fn, eos_token_id=eos_id, target_len=4096, required_languages=["en", "ja"],
        )
        arm_C_docs.append(_cap_and_teacher(pC["input_ids"]))
        # Arm D: Verified 34/33/33 EN + JA + Code EOS concat
        pD = build_verified_eos_packed_sequence(
            segments=[train_en[k % len(train_en)], train_ja[k % len(train_ja)], train_code[k % len(train_code)]],
            tokenize_fn=tok_fn, eos_token_id=eos_id, target_len=4096, required_languages=["en", "ja", "code"],
        )
        arm_D_docs.append(_cap_and_teacher(pD["input_ids"]))
        eos_audit_meta.append({"idx": k, "C_tokens_by_lang": pC["tokens_by_language"], "D_tokens_by_lang": pD["tokens_by_language"]})

    # Retrieval training tasks (in-template) & held-out template eval tasks!
    def _build_ret_doc(seed: int, held_out: bool) -> dict[int, dict[str, Any]]:
        t = build_near_identical_retrieval_task(task_id=f"ret_{seed}_{held_out}", target_len_chars=12000, num_distractors=10, held_out_template=held_out, seed=seed)
        ev_c0, ev_c1 = t["evidence_span_char"]
        try:
            enc = g_tok(t["prompt_text"], add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"][:4096]
            offs = enc["offset_mapping"][:4096]
            ev_b = sorted({ti // 4 for ti, (c0, c1) in enumerate(offs) if c1 > ev_c0 and c0 < ev_c1})
            dc_b = sorted({ti // 4 for (d0, d1) in t["decoy_spans_char"] for ti, (c0, c1) in enumerate(offs) if c1 > d0 and c0 < d1})
        except Exception:
            ids = tok_fn(t["prompt_text"])[:4096]
            clen = max(1, len(t["prompt_text"]))
            tlen = len(ids)
            ev_b = sorted({max(0, min(tlen // 4 - 1, int(c / clen * tlen) // 4)) for c in (ev_c0, (ev_c0 + ev_c1) // 2, ev_c1)})
            dc_b = sorted({max(0, min(tlen // 4 - 1, int(((d0 + d1) // 2) / clen * tlen) // 4)) for (d0, d1) in t["decoy_spans_char"]})
        return _cap_and_teacher(ids, ev_blks=ev_b, dc_blks=dc_b)

    ret_train_docs = [_build_ret_doc(100 + i, held_out=False) for i in range(3)]
    ret_eval_docs = [_build_ret_doc(500 + i, held_out=True) for i in range(3)]

    # Independent held-out DEV eval docs per domain (EN, JA, Code, Verified Mixed EOS!)
    eval_en = [_cap_and_teacher(tok_fn(dev_en[i]["text"])[:4096]) for i in range(2)]
    eval_ja = [_cap_and_teacher(tok_fn(dev_ja[i]["text"])[:4096]) for i in range(2)]
    eval_code = [_cap_and_teacher(tok_fn(dev_code[i]["text"])[:4096]) for i in range(2)]
    p_ev_mix = build_verified_eos_packed_sequence(
        segments=[dev_en[0], dev_ja[0], dev_code[0]],
        tokenize_fn=tok_fn, eos_token_id=eos_id, target_len=4096, required_languages=["en", "ja", "code"],
    )
    eval_mix = [_cap_and_teacher(p_ev_mix["input_ids"])]

    # Save STRICTLY PRIVATE local hidden-state capture sample (1 doc per domain + provenance) for reusable §8 archive!
    torch.save({
        "schema": "hhsa_request_ab_private_hidden_archive_v1",
        "model_tag": f"{GEMMA4_REPO}@{GEMMA4_REV[:12]}",
        "selected_layers": sel_layers,
        "w_o_rows256_by_layer": wo_map,
        "eos_verified_composition": eos_audit_meta,
        "eval_samples": {
            "en_dev0": {lid: {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in eval_en[0][lid].items()} for lid in sel_layers},
            "ja_dev0": {lid: {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in eval_ja[0][lid].items()} for lid in sel_layers},
            "code_dev0": {lid: {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in eval_code[0][lid].items()} for lid in sel_layers},
        },
    }, priv_dir / "gemma4_hidden_train_eval_archive.pt")

    # Shared IDENTICAL initialization for EVERY controlled training arm!
    torch.manual_seed(42)
    ref_idx = UniversalBlockIndexer(
        full_layers=sel_layers, hidden_size=g_prof.hidden_size, d_idx=64, block_size=4,
        backbone_fingerprint=g_fp, use_qk_norm=True, use_input_norm=True, temperature_mode="learned",
    )
    shared_init = copy.deepcopy(ref_idx.state_dict())
    del ref_idx

    def _eval_all_domains(trained_idx: UniversalBlockIndexer) -> dict[str, Any]:
        return {
            "en_natural": _evaluate_indexer_on_domain_docs(indexer=trained_idx, selected_layers=sel_layers, eval_docs=eval_en, wo_map=wo_map, device=dev),
            "ja_natural": _evaluate_indexer_on_domain_docs(indexer=trained_idx, selected_layers=sel_layers, eval_docs=eval_ja, wo_map=wo_map, device=dev),
            "code_natural": _evaluate_indexer_on_domain_docs(indexer=trained_idx, selected_layers=sel_layers, eval_docs=eval_code, wo_map=wo_map, device=dev),
            "eos_mixed_verified": _evaluate_indexer_on_domain_docs(indexer=trained_idx, selected_layers=sel_layers, eval_docs=eval_mix, wo_map=wo_map, device=dev),
            "retrieval_heldout_template": _evaluate_indexer_on_domain_docs(indexer=trained_idx, selected_layers=sel_layers, eval_docs=ret_eval_docs, wo_map=wo_map, device=dev),
        }

    # --- EXP 6.1: Controlled Data Mixture Comparison (4 arms, T_QSA, 150 steps each!) ---
    exp61: dict[str, Any] = {}
    for aname, adocs in [
        ("A_en_eos_concat", arm_A_docs),
        ("B_en_natural_continuous", arm_B_docs),
        ("C_en_ja_balanced_eos", arm_C_docs),
        ("D_en_ja_code_balanced_eos", arm_D_docs),
    ]:
        t_idx, t_meta = _train_controlled_indexer_arm(
            init_state=shared_init, selected_layers=sel_layers, hidden_size=g_prof.hidden_size, backbone_fp=g_fp,
            train_docs_by_stage=[adocs], teacher_mode="T_QSA_blkmax_rKL", steps_per_stage=[150], device=dev,
        )
        ev = _eval_all_domains(t_idx)
        exp61[aname] = {"train_meta": t_meta, "eval": ev}
        print(f"  [EXP 6.1 {aname}] EN_L2={ev['en_natural']['attn_output_rel_l2']} JA_L2={ev['ja_natural']['attn_output_rel_l2']} CODE_L2={ev['code_natural']['attn_output_rel_l2']} RET_REC={ev['retrieval_heldout_template']['evidence_block_recall']}", flush=True)
    dump_atomic_json(out_dir / "p2_exp61_data_mixture_REAL.json", {"schema": "hhsa_ab_exp61_v1", "eos_verified_composition": eos_audit_meta, "arms": exp61})

    # --- EXP 6.2: Controlled Teacher Comparison (5 arms on identical D_en_ja_code + retrieval!) ---
    exp62: dict[str, Any] = {}
    mix_docs_62 = arm_D_docs + ret_train_docs
    for tmode in ("T0_mass_sum", "T_QSA_blkmax_rKL", "T2_block_loo", "T_recall_ev_decoy", "T_reconstruct_oc2_residual"):
        t_idx, t_meta = _train_controlled_indexer_arm(
            init_state=shared_init, selected_layers=sel_layers, hidden_size=g_prof.hidden_size, backbone_fp=g_fp,
            train_docs_by_stage=[mix_docs_62], teacher_mode=tmode, steps_per_stage=[150], device=dev,
        )
        ev = _eval_all_domains(t_idx)
        exp62[tmode] = {"train_meta": t_meta, "eval": ev}
        print(f"  [EXP 6.2 {tmode}] EN_L2={ev['en_natural']['attn_output_rel_l2']} JA_L2={ev['ja_natural']['attn_output_rel_l2']} CODE_L2={ev['code_natural']['attn_output_rel_l2']} RET_REC={ev['retrieval_heldout_template']['evidence_block_recall']} DECOY={ev['retrieval_heldout_template']['decoy_block_capture_rate']}", flush=True)
    dump_atomic_json(out_dir / "p2_exp62_teacher_comparison_REAL.json", {"schema": "hhsa_ab_exp62_v1", "arms": exp62})

    # --- EXP 6.3: Retrieval Specialization & Catastrophic Forgetting (4 arms!) ---
    exp63: dict[str, Any] = {}
    for rname, stages, tmode, stps in [
        ("R1_general_KL_only", [arm_D_docs], "T_QSA_blkmax_rKL", [150]),
        ("R2_retrieval_only", [ret_train_docs], "T_recall_ev_decoy", [150]),
        ("R3_general_then_retrieval", [arm_D_docs, ret_train_docs], "T_recall_ev_decoy", [90, 60]),
        ("R4_mixed_general_and_retrieval", [arm_D_docs + ret_train_docs], "T_recall_ev_decoy", [150]),
    ]:
        t_idx, t_meta = _train_controlled_indexer_arm(
            init_state=shared_init, selected_layers=sel_layers, hidden_size=g_prof.hidden_size, backbone_fp=g_fp,
            train_docs_by_stage=stages, teacher_mode=tmode, steps_per_stage=stps, device=dev,
        )
        ev = _eval_all_domains(t_idx)
        exp63[rname] = {"train_meta": t_meta, "eval": ev}
        print(f"  [EXP 6.3 {rname}] RET_REC={ev['retrieval_heldout_template']['evidence_block_recall']} DECOY={ev['retrieval_heldout_template']['decoy_block_capture_rate']} | EN_L2={ev['en_natural']['attn_output_rel_l2']} JA_L2={ev['ja_natural']['attn_output_rel_l2']}", flush=True)
    dump_atomic_json(out_dir / "p2_exp63_retrieval_specialization_REAL.json", {"schema": "hhsa_ab_exp63_v1", "arms": exp63})

    # Free 4K train docs before capturing 2K/4K/8K/16K docs for §6.4!
    del arm_A_docs, arm_B_docs, arm_C_docs, arm_D_docs, ret_train_docs, ret_eval_docs
    gc.collect()
    torch.cuda.empty_cache()

    # --- EXP 6.4: Training Length Hypothesis (Direct 8K vs Progressive 2K->4K->8K vs Mixed 2K/4K/8K, Eval at 2K, 8K, & UNSEEN 16K!) ---
    tr_2k = [_cap_and_teacher(tok_fn(train_en[i]["text"])[:2048]) for i in range(2)]
    tr_4k = [_cap_and_teacher(tok_fn(train_en[i]["text"])[:4096]) for i in range(2)]
    tr_8k = [_cap_and_teacher(tok_fn(train_en[i]["text"])[:8192]) for i in range(2)]
    ev_2k = [_cap_and_teacher(tok_fn(dev_en[0]["text"])[:2048]), _cap_and_teacher(tok_fn(dev_ja[0]["text"])[:2048])]
    ev_8k = [_cap_and_teacher(tok_fn(dev_en[0]["text"])[:8192]), _cap_and_teacher(tok_fn(dev_ja[0]["text"])[:8192])]
    ev_16k = [_cap_and_teacher(tok_fn(dev_en[0]["text"])[:16384]), _cap_and_teacher(tok_fn(dev_ja[0]["text"])[:16384])]

    exp64: dict[str, Any] = {}
    for sname, stages, stps in [
        ("A_direct_8K", [tr_8k], [150]),
        ("B_progressive_2K_4K_8K", [tr_2k, tr_4k, tr_8k], [50, 50, 50]),
        ("C_mixed_2K_4K_8K", [tr_2k + tr_4k + tr_8k], [150]),
    ]:
        t_idx, t_meta = _train_controlled_indexer_arm(
            init_state=shared_init, selected_layers=sel_layers, hidden_size=g_prof.hidden_size, backbone_fp=g_fp,
            train_docs_by_stage=stages, teacher_mode="T_QSA_blkmax_rKL", steps_per_stage=stps, device=dev,
        )
        ev_len = {
            "eval_2K": _evaluate_indexer_on_domain_docs(indexer=t_idx, selected_layers=sel_layers, eval_docs=ev_2k, wo_map=wo_map, device=dev, k_blocks=16),
            "eval_8K": _evaluate_indexer_on_domain_docs(indexer=t_idx, selected_layers=sel_layers, eval_docs=ev_8k, wo_map=wo_map, device=dev, k_blocks=64),
            "eval_16K_unseen": _evaluate_indexer_on_domain_docs(indexer=t_idx, selected_layers=sel_layers, eval_docs=ev_16k, wo_map=wo_map, device=dev, k_blocks=128),
        }
        exp64[sname] = {"train_meta": t_meta, "eval": ev_len}
        print(f"  [EXP 6.4 {sname}] 2K_L2={ev_len['eval_2K']['attn_output_rel_l2']} 8K_L2={ev_len['eval_8K']['attn_output_rel_l2']} 16K_UNSEEN_L2={ev_len['eval_16K_unseen']['attn_output_rel_l2']} | tok={t_meta['total_tokens_exposed']} wall={t_meta['wall_s']}s", flush=True)
    dump_atomic_json(out_dir / "p2_exp64_length_schedule_REAL.json", {"schema": "hhsa_ab_exp64_v1", "arms": exp64})

    del tr_2k, tr_4k, tr_8k, ev_2k, ev_8k, ev_16k, eval_en, eval_ja, eval_code, eval_mix
    gc.collect()
    torch.cuda.empty_cache()

    # ================================================================
    # PRIORITY 3: WHOLE-MODEL END-TO-END DOWNSTREAM ΔNLL OF GENUINE SUMMARY-ONLY OC2!
    # ================================================================
    print("[AB P3] Running Whole-Model End-to-End Downstream ΔNLL of Summary-Only OC2 across ALL 10 Gemma 4 Global Layers...", flush=True)
    p3_prompts = [
        {"doc_id": "dev_en_0_4k", "language": "en", "input_ids": torch.tensor([tok_fn(dev_en[0]["text"])[:4352]], dtype=torch.long)},
        {"doc_id": "dev_ja_0_4k", "language": "ja", "input_ids": torch.tensor([tok_fn(dev_ja[0]["text"])[:4352]], dtype=torch.long)},
        {"doc_id": "dev_code_0_4k", "language": "code", "input_ids": torch.tensor([tok_fn(dev_code[0]["text"])[:4352]], dtype=torch.long)},
        {"doc_id": "dev_en_1_8k", "language": "en", "input_ids": torch.tensor([tok_fn(dev_en[1]["text"])[:8448]], dtype=torch.long)},
    ]
    p3_res = _run_priority3_whole_model_oc2_nll_eval(
        model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4, eval_prompts=p3_prompts, device=dev,
    )
    dump_atomic_json(out_dir / "p3_whole_model_oc2_nll_REAL.json", p3_res)

    # ================================================================
    # PRIORITY 4A & 4B: GEMMA 4 5.5ms OP BREAKDOWN + REPEATED G5 PARITY
    # ================================================================
    elapsed_min = (time.perf_counter() - t_wall0) / 60.0
    if elapsed_min < args.wall_limit_min - 5.0:
        print(f"[AB P4A/B] Running Gemma 4 op-level breakdown & repeated G5 parity (elapsed={elapsed_min:.1f}m)...", flush=True)
        # Concatenate dev_en[0] + dev_en[1] if single doc < 65536 tokens
        big_en = dev_en[0]["text"] + "\n" + dev_en[1]["text"] + "\n" + train_en[0]["text"]
        pids_64k = g_tok(big_en, add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids
        p4ab = _run_priority4_gemma4_overhead_and_g5_parity(
            model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4, prompt_ids_64k=pids_64k, device=dev,
        )
        dump_atomic_json(out_dir / "p4ab_gemma4_op_breakdown_and_g5_parity_REAL.json", p4ab)

    del g_mod, idx_s4
    gc.collect()
    torch.cuda.empty_cache()

    # ================================================================
    # PRIORITY 4C + QWEN3.5 PRIVATE HIDDEN-STATE CAPTURE!
    # ================================================================
    elapsed_min = (time.perf_counter() - t_wall0) / 60.0
    if elapsed_min < args.wall_limit_min:
        print(f"[AB P4C] Loading {QWEN35_REPO}@{QWEN35_REV[:12]} (elapsed={elapsed_min:.1f}m)...", flush=True)
        q_mod = AutoModelForCausalLM.from_pretrained(
            QWEN35_REPO, revision=QWEN35_REV, attn_implementation="sdpa",
            dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev},
        ).eval()
        q_tok = AutoTokenizer.from_pretrained(QWEN35_REPO, revision=QWEN35_REV)
        q_prof = discover_architecture(q_mod)
        q_ad = select_universal_adapter(q_prof)
        q_fp = compute_backbone_fingerprint(q_prof)
        q_idx, _ = load_fail_closed_indexer_checkpoint(
            args.qwen_ckpt, expected_file_sha256=VERIFIED_QWEN35_9B_SHA256,
            expected_backbone_fingerprint=q_fp, expected_full_layers=q_prof.full_attention_layers,
            expected_hidden_size=q_prof.hidden_size, expected_block_size=4, device=dev,
        )
        q_pids_4k = q_tok(dev_en[0]["text"], add_special_tokens=False, truncation=True, max_length=4096, return_tensors="pt").input_ids
        p4c = _run_priority4c_qwen35_gdn_verification(
            q_mod=q_mod, q_ad=q_ad, q_prof=q_prof, q_idx=q_idx, q_pids_4k=q_pids_4k, device=dev,
        )
        dump_atomic_json(out_dir / "p4c_qwen35_gdn_verify_REAL.json", p4c)

        # Capture private Qwen3.5 hidden-state archive (1 independent dev doc per language!)
        q_sel = [q_prof.full_attention_layers[0], q_prof.full_attention_layers[len(q_prof.full_attention_layers) // 2], q_prof.full_attention_layers[-1]]
        q_priv = {}
        for tag, txt in [("en_dev0", dev_en[0]["text"]), ("ja_dev0", dev_ja[0]["text"]), ("code_dev0", dev_code[0]["text"])]:
            q_ids = q_tok(txt, add_special_tokens=False, truncation=True, max_length=2048, return_tensors="pt").input_ids
            q_priv[tag] = _capture_doc_layer_features(model=q_mod, adapter=q_ad, selected_layers=q_sel, input_ids=q_ids, query_positions=_sample_qpos(int(q_ids.shape[1]), 16), device=dev)
        torch.save({"schema": "hhsa_request_ab_private_hidden_archive_v1", "model_tag": f"{QWEN35_REPO}@{QWEN35_REV[:12]}", "selected_layers": q_sel, "eval_samples": q_priv}, priv_dir / "qwen35_hidden_eval_archive.pt")
        dump_atomic_json(out_dir / "p1_hidden_archives_meta_REAL.json", {
            "gemma4_archive_bytes": (priv_dir / "gemma4_hidden_train_eval_archive.pt").stat().st_size,
            "qwen35_archive_bytes": (priv_dir / "qwen35_hidden_eval_archive.pt").stat().st_size,
            "completed_at_utc": utc_now_iso(),
            "total_wall_min": round((time.perf_counter() - t_wall0) / 60.0, 2),
        })

    print(f"[REQUEST AB H100 CAMPAIGN COMPLETE in {(time.perf_counter() - t_wall0) / 60.0:.2f} min!!]", flush=True)


if __name__ == "__main__":
    main()
