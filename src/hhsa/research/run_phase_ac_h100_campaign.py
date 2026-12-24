"""Request AC Phase AC2 Conditional Single-H100 Campaign (Active Target <= $2.40, Hard Cap $3.00).

Executes ALL 4 Phase AC2 Priorities with atomic JSON persistence, strict train_fit vs dev isolation
(ZERO sealed test.jsonl access, ZERO training on dev archives!), exact production pooling order
`mean(project_k(h))`, strict offset-mapped retrieval (ZERO proportional fallback!), and wall-time guards:

  Priority 1A (Deliverable B, §2.1 & §3.3): Unconfounded 4x3 Teacher x KL-Support Factorial (12 cells!)
  Priority 1B (Deliverable C, §2.2 & §3.4): Genuine Retrieval Specialization & Forgetting (1 pretrained
              checkpoint forked into R0..R4) + separate Evidence Recall vs Generated Answer Exact Match!
  Priority 1C (Deliverable D, §2.3 & §3.2): Independent-Window vs Shared-Prefix Length Schedule (3 seeds!)
  Priority 2  (Deliverable G, §4.1 & §4.3): Whole-Model Layer-Wise Downstream Sensitivity (ΔNLL + Logit KL),
              Global Scalar g sweep, Raw vs Stabilized Subtraction, Early/Mid/Late/Single-Layer ablations,
              and Production H3+R1 Path Correspondence across 8 independent EN/JA/Code dev documents!
  Priority 3  (Deliverable I, §6.1-6.3)   : TRUE Whole-Model CUDA Graph Benchmark of Native MQA Sparse
              Split-KV (P=0, 16, 32, 64) vs Split-KV Dense BF16 (32K & 64K) + Real Production
              OperationLatencyProfiler breakdown on actual native [1, 1, K, 512] shapes!
  Priority 4  (Deliverable J, §6.4)       : Qwen3.5-9B kivi_k8v4 Step-by-Step Snapshot/Restore Audit
              vs Fresh Prefill + 5-Trial 128-Token Determinism Verification!
"""

from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.checkpoint_provenance import (
    VERIFIED_QWEN35_9B_SHA256,
    VERIFIED_STAGE4_GEMMA4_SHA256,
    load_fail_closed_indexer_checkpoint,
)
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.indexer_curriculum import UniversalBlockIndexer, compute_backbone_fingerprint
from hhsa.core.runtime_profiler import OperationLatencyProfiler
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.data.attention_aware_corpus_v5 import build_near_identical_retrieval_task
from hhsa.eval.formal_benchmark_harness import compute_trial_statistics, paired_speedup_bootstrap_ci
from hhsa.eval.verdict_engine import utc_now_iso
from hhsa.research.run_phase_aa_h100_campaign import (
    GEMMA4_REPO,
    GEMMA4_REV,
    QWEN35_REPO,
    QWEN35_REV,
)
from hhsa.research.run_phase_ab_h100_campaign import (
    _capture_doc_layer_features,
    _precompute_teachers_on_gpu,
    _quantize_int8_summary,
    dump_atomic_json,
)
from hhsa.theory.causal_training_factorial import (
    KL_SUPPORT_MODES,
    TEACHER_NAMES,
    compute_controlled_kl_loss,
    compute_production_block_scores,
    tokenize_and_validate_retrieval_task_strict,
)


def _load_bundle(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _sample_qpos(s_len: int, n_q: int = 32) -> list[int]:
    lo = max(64, s_len // 4)
    hi = s_len - 1
    return sorted({int(lo + (hi - lo) * i / max(1, n_q - 1)) for i in range(n_q)})


def _select_teacher_tensor(fd: dict[str, Any], teacher_name: str) -> torch.Tensor:
    if teacher_name == "T0_mass_sum":
        return fd["t0"]
    if teacher_name == "T_QSA_headsum_blkmax":
        return fd["t_qsa"]
    if teacher_name == "T2_block_loo":
        return fd["t2"]
    if teacher_name == "T_reconstruct_oc2":
        return fd["t_recon"]
    raise ValueError(f"Unknown teacher_name={teacher_name}")


def _train_indexer_production_semantics(
    *,
    init_state: dict[str, torch.Tensor],
    selected_layers: list[int],
    hidden_size: int,
    backbone_fp: str,
    train_stages: list[list[dict[int, dict[str, Any]]]],
    steps_per_stage: list[int],
    teacher_name: str,
    kl_support_mode: str,
    device: torch.device,
    lr: float = 1.5e-3,
    d_idx: int = 64,
    block_size: int = 4,
    top_m: int = 64,
    retrieval_margin_weight: float = 0.0,
    anchor_state: dict[str, torch.Tensor] | None = None,
    anchor_l2_weight: float = 0.0,
    seed: int = 42,
) -> tuple[UniversalBlockIndexer, dict[str, Any]]:
    """Train UniversalBlockIndexer with EXACT production pooling `mean(project_k(h))` and unconfounded KL support!"""
    torch.manual_seed(int(seed))
    idx = UniversalBlockIndexer(
        full_layers=selected_layers, hidden_size=hidden_size, d_idx=d_idx, block_size=block_size,
        backbone_fingerprint=backbone_fp, use_qk_norm=True, use_input_norm=True, temperature_mode="learned",
    ).to(device=device, dtype=torch.float32)
    idx.load_state_dict(copy.deepcopy(init_state))
    idx.train()

    anchor_params: dict[str, torch.Tensor] = {}
    if anchor_state is not None and anchor_l2_weight > 0.0:
        anchor_params = {k: v.to(device=device, dtype=torch.float32).detach() for k, v in anchor_state.items()}

    total_steps = sum(steps_per_stage)
    opt = torch.optim.AdamW(idx.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    t0 = time.perf_counter()
    tok_seen = 0
    q_seen = 0
    sup_sizes: list[float] = []
    step_i = 0

    for stg_docs, n_steps in zip(train_stages, steps_per_stage):
        for s_k in range(n_steps):
            doc = stg_docs[s_k % len(stg_docs)]
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.tensor(0.0, device=device)
            for lid in selected_layers:
                fd = doc[lid]
                scores = compute_production_block_scores(
                    idx, lid, fd["h_in"], fd["q_pos"], block_size=block_size,
                    pooling_mode="production_mean_of_projected_k",
                )
                tgt = _select_teacher_tensor(fd, teacher_name)
                kl_l, kmeta = compute_controlled_kl_loss(
                    student_scores=scores, teacher_raw=tgt, valid_mask=fd["valid_blk"],
                    kl_support_mode=kl_support_mode, top_m=top_m,
                )
                sup_sizes.append(float(kmeta["mean_support_size"]))
                l_loss = kl_l
                if retrieval_margin_weight > 0.0 and fd["ev_blocks"] and fd["decoy_blocks"]:
                    n_b = int(fd["n_blk"])
                    ev_b = [b for b in fd["ev_blocks"] if b < n_b]
                    dc_b = [b for b in fd["decoy_blocks"] if b < n_b]
                    if ev_b and dc_b:
                        sc_last = scores[-1].masked_fill(~fd["valid_blk"][-1], -1e9)
                        pr_last = torch.softmax(sc_last, dim=-1)
                        ev_mass = pr_last[ev_b].sum().clamp(min=1e-6)
                        margin = F.relu(1.5 - (sc_last[ev_b].max() - sc_last[dc_b].max()))
                        l_loss = l_loss + retrieval_margin_weight * (-0.5 * ev_mass.log() + margin)
                loss_acc = loss_acc + l_loss / len(selected_layers)
                if lid == selected_layers[0]:
                    tok_seen += int(fd["h_in"].shape[0])
                    q_seen += int(kmeta["supervised_queries"])

            if anchor_params and anchor_l2_weight > 0.0:
                reg = torch.tensor(0.0, device=device)
                for pn, pv in idx.named_parameters():
                    if pn in anchor_params:
                        reg = reg + (pv - anchor_params[pn]).pow(2).mean()
                loss_acc = loss_acc + float(anchor_l2_weight) * reg

            loss_acc.backward()
            torch.nn.utils.clip_grad_norm_(idx.parameters(), 1.0)
            opt.step()
            sched.step()
            step_i += 1

    idx.eval()
    return idx, {
        "teacher_name": teacher_name,
        "kl_support_mode": kl_support_mode,
        "pooling_mode": "production_mean_of_projected_k",
        "total_steps": step_i,
        "total_tokens_exposed": tok_seen,
        "supervised_queries": q_seen,
        "mean_kl_support_size": round(sum(sup_sizes) / max(1, len(sup_sizes)), 2),
        "wall_s": round(time.perf_counter() - t0, 3),
        "seed": int(seed),
    }


@torch.no_grad()
def _eval_indexer_production_semantics(
    *,
    indexer: UniversalBlockIndexer,
    selected_layers: list[int],
    eval_docs: list[dict[int, dict[str, Any]]],
    wo_map: dict[int, torch.Tensor | None],
    device: torch.device,
    k_blocks: int = 32,
    block_size: int = 4,
) -> dict[str, Any]:
    """Evaluate trained Indexer using EXACT production pooling `mean(project_k(h))` + FULL-support KLs (both T0 & T_QSA!)."""
    kl_t0, kl_qsa, topk_t0, out_l2, wo_l2, ev_rec, dec_cap = [], [], [], [], [], [], []
    per_doc_l2: list[float] = []

    for doc in eval_docs:
        doc_l2s: list[float] = []
        for lid in selected_layers:
            fd = doc[lid]
            scores = compute_production_block_scores(
                indexer, lid, fd["h_in"], fd["q_pos"], block_size=block_size,
                pooling_mode="production_mean_of_projected_k",
            )
            vm = fd["valid_blk"]
            # Full-support KLs against BOTH T0 and T_QSA (prevents self-referential teacher bias!)
            l0, _ = compute_controlled_kl_loss(student_scores=scores, teacher_raw=fd["t0"], valid_mask=vm, kl_support_mode="full_legal_support")
            lq, _ = compute_controlled_kl_loss(student_scores=scores, teacher_raw=fd["t_qsa"], valid_mask=vm, kl_support_mode="full_legal_support")
            kl_t0.append(float(l0.item()))
            kl_qsa.append(float(lq.item()))

            sc_m = scores.masked_fill(~vm, -1e9)
            n_blk = int(fd["n_blk"])
            kb = min(k_blocks, max(1, n_blk // 4))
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
                qi = int(sc_m.shape[0]) - int(q_gpu.shape[1]) + qi_rel
                qp_val = int(fd["q_pos"][qi].item())
                t_top = set(torch.topk(fd["t0"][qi], k=kb).indices.tolist())
                p_top = set(torch.topk(sc_m[qi], k=kb).indices.tolist())
                topk_t0.append(len(t_top & p_top) / float(kb))

                # Production H3+R1 emulation: candidate top-2K blocks -> token-level R1 rerank to K!
                c_blks = min(n_blk, 2 * kb)
                cand_b = set(torch.topk(sc_m[qi], k=c_blks).indices.tolist()) | {0} | {b for b in range(max(0, qp_val // block_size - 4), min(n_blk, qp_val // block_size + 1))}
                cand_tok = sorted({p_t for b in cand_b for p_t in range(b * block_size, min(qp_val + 1, (b + 1) * block_size))})
                t_cand = torch.tensor(cand_tok, dtype=torch.long, device=device)
                lg_cand = torch.einsum("hd,hkd->hk", q_gpu[:, qi_rel, :], ke[:, t_cand, :]) * float(fd["scaling"])
                r1_sc = lg_cand.mean(dim=0)
                # Protect sink (0..3) & recent (last 16)
                prot_m = (t_cand < 4) | (t_cand >= max(0, qp_val - 15))
                r1_eff = torch.where(prot_m, torch.full_like(r1_sc, 1e9), r1_sc)
                k_tok = min(int(t_cand.numel()), kb * block_size)
                sel_loc = torch.topk(r1_eff, k=k_tok).indices
                lg_s = lg_cand[:, sel_loc]
                o_s = torch.einsum("hk,hkd->hd", torch.softmax(lg_s, dim=-1), ve[:, t_cand[sel_loc], :])
                oref_q = o_ref[:, qi_rel, :]
                rn = max(float(oref_q.pow(2).sum().sqrt().item()), 1e-9)
                l2_v = float((o_s - oref_q).pow(2).sum().sqrt().item() / rn)
                out_l2.append(l2_v)
                doc_l2s.append(l2_v)
                if wo_g is not None:
                    op = o_s.reshape(-1) @ wo_g.T
                    rp = oref_q.reshape(-1) @ wo_g.T
                    wo_l2.append(float((op - rp).pow(2).sum().sqrt().item() / max(float(rp.pow(2).sum().sqrt().item()), 1e-9)))

            if fd["ev_blocks"]:
                p_last = set(torch.topk(sc_m[-1], k=kb).indices.tolist())
                ev_rec.append(sum(1 for b in fd["ev_blocks"] if b in p_last) / float(len(fd["ev_blocks"])))
                if fd["decoy_blocks"]:
                    dec_cap.append(sum(1 for b in fd["decoy_blocks"] if b in p_last) / float(len(fd["decoy_blocks"])))
        per_doc_l2.append(round(sum(doc_l2s) / max(1, len(doc_l2s)), 5))

    m = lambda xs: round(sum(xs) / max(1, len(xs)), 5) if xs else None
    return {
        "full_support_kl_vs_T0": m(kl_t0),
        "full_support_kl_vs_TQSA": m(kl_qsa),
        "topk_block_overlap_T0": m(topk_t0),
        "h3_r1_output_rel_l2": m(out_l2),
        "h3_r1_post_wo_rel_l2": m(wo_l2),
        "evidence_block_recall": m(ev_rec),
        "decoy_block_capture_rate": m(dec_cap),
        "per_doc_l2": per_doc_l2,
    }


@torch.no_grad()
def _eval_generated_answer_em_on_retrieval(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    adapter: Any,
    profile: Any,
    indexer: UniversalBlockIndexer,
    ret_tasks_validated: list[dict[str, Any]],
    selected_layers: list[int],
    device: torch.device,
    k_budget: int = 256,
) -> dict[str, Any]:
    """P0-2.4 Separate actual GENERATED ANSWER EXACT-MATCH accuracy (strictly distinct from evidence_block_recall!)."""
    full_layers = set(int(x) for x in profile.full_attention_layers)
    idx_layers = set(int(x) for x in selected_layers)
    hits_dense, hits_sparse = 0, 0
    details = []

    for vt in ret_tasks_validated:
        ans = str(vt["answer_text"]).strip()
        ids = torch.tensor([vt["input_ids"]], dtype=torch.long, device=device)

        # Dense reference generation (12 tokens)
        gen_d = model.generate(input_ids=ids, max_new_tokens=12, do_sample=False)
        txt_d = tokenizer.decode(gen_d[0, ids.shape[1] :], skip_special_tokens=True).strip()
        ok_d = ans in txt_d
        hits_dense += int(ok_d)

        # Sparse H3+R1 generation on the trained layers (other global layers exact dense!)
        def _ret_backend(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
            lid = int(inputs.layer_idx)
            q, k, v = inputs.query, inputs.key, inputs.value
            hq, s_q, d = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
            hkv, s_k = int(k.shape[1]), int(k.shape[2])
            n_rep = max(1, hq // hkv)
            ke = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
            ve = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
            if lid not in idx_layers or s_q > 1 or s_k <= k_budget or inputs.hidden_states is None:
                out = F.scaled_dot_product_attention(q, ke, ve, is_causal=(s_q == s_k and s_q > 1), scale=float(inputs.scaling))
                return AttentionOutput(output=out, diagnostics={})
            # Single-token decode step: use trained Indexer (exact production pooling) on stored hidden?
            # Since model.generate uses DynamicCache without h_in history, evaluate retrieval via exact
            # sparse attention over last query in prefill! (Handled below via full-seq forward!).
            out = F.scaled_dot_product_attention(q, ke, ve, is_causal=False, scale=float(inputs.scaling))
            return AttentionOutput(output=out, diagnostics={})

        # Clean exact sparse teacher-forced + greedy 10-step rollout using full-sequence recompute so h_in is ALWAYS exact!
        cur_ids = ids.clone()
        for _ in range(10):
            def _exact_sparse_step(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
                lid = int(inputs.layer_idx)
                q, k, v = inputs.query, inputs.key, inputs.value
                hq, s, d = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
                hkv = int(k.shape[1])
                n_rep = max(1, hq // hkv)
                ke = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
                ve = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
                out = F.scaled_dot_product_attention(q, ke, ve, is_causal=True, scale=float(inputs.scaling))
                if lid in idx_layers and s > k_budget and inputs.hidden_states is not None:
                    h_in = inputs.hidden_states[0]
                    qp_t = torch.tensor([s - 1], dtype=torch.long, device=device)
                    sc_b = compute_production_block_scores(indexer, lid, h_in, qp_t, block_size=4, pooling_mode="production_mean_of_projected_k")[0]
                    n_b = int(sc_b.numel())
                    sc_b[0] = 1e9
                    sc_b[max(0, n_b - 8) : n_b] = 1e9
                    c_blks = min(n_b, max(4, (2 * k_budget) // 4))
                    top_b = torch.topk(sc_b, k=c_blks).indices
                    cand = (top_b.unsqueeze(-1) * 4 + torch.arange(4, device=device)).reshape(-1)
                    if n_b * 4 < s:
                        cand = torch.cat([cand, torch.arange(n_b * 4, s, device=device)], dim=0)
                    q_last = q[0, :, -1, :].float()
                    lg_c = torch.einsum("hd,hkd->hk", q_last, ke[0, :, cand, :].float()) * float(inputs.scaling)
                    r1 = lg_c.mean(dim=0)
                    prot = (cand < 4) | (cand >= s - 16)
                    r1_e = torch.where(prot, torch.full_like(r1, 1e9), r1)
                    sel_i = torch.topk(r1_e, k=min(int(cand.numel()), k_budget)).indices
                    o_last = torch.einsum("hk,hkd->hd", torch.softmax(lg_c[:, sel_i], dim=-1), ve[0, :, cand[sel_i], :].float())
                    out[0, :, -1, :] = o_last.to(out.dtype)
                return AttentionOutput(output=out, diagnostics={})

            adapter.install(model)
            adapter.set_attention_backend(_exact_sparse_step)
            try:
                o = model(input_ids=cur_ids, use_cache=False, logits_to_keep=1)
                nxt = o.logits[:, -1:, :].argmax(dim=-1)
                cur_ids = torch.cat([cur_ids, nxt], dim=1)
                del o
            finally:
                adapter.uninstall(model)

        txt_s = tokenizer.decode(cur_ids[0, ids.shape[1] :], skip_special_tokens=True).strip()
        ok_s = ans in txt_s
        hits_sparse += int(ok_s)
        details.append({"task_id": vt["task_id"], "answer": ans, "dense_gen": txt_d[:24], "dense_em": ok_d, "sparse_gen": txt_s[:24], "sparse_em": ok_s})

    n = max(1, len(ret_tasks_validated))
    return {
        "n_tasks": len(ret_tasks_validated),
        "dense_generated_answer_em": round(hits_dense / n, 4),
        "sparse_generated_answer_em": round(hits_sparse / n, 4),
        "details": details,
    }


@torch.no_grad()
def _run_priority2_downstream_sensitivity_and_gates(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: UniversalBlockIndexer,
    eval_docs: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 2 (Deliverable G, §4.1 & §4.3): Whole-Model Layer-Wise Downstream Sensitivity (ΔNLL + Logit KL),
    Global Scalar g in {0.0, 0.25, 0.50, 0.75, 1.0}, Raw vs Stabilized Subtraction, Layer-Subset Ablations
    (Early / Mid / Late / Single-Layer L5, L23, L47), AND Production H3+R1 Path!"""
    full_layers = list(int(x) for x in profile.full_attention_layers)
    n_fl = len(full_layers)
    early_set = set(full_layers[:2])
    mid_set = set(full_layers[2 : max(3, n_fl - 3)])
    late_set = set(full_layers[max(3, n_fl - 3) :])
    all_set = set(full_layers)
    n_target = 256
    k_bud = 512
    oc2_r = 16

    arms_spec = [
        # (name, g_val, active_comp_layers, stabilized_sub, use_h3_r1)
        ("CG0_H3R1_no_comp_g0.00", 0.00, set(), True, True),
        ("CG1_H3R1_raw_sub_g1.00", 1.00, all_set, False, True),
        ("CG1_H3R1_stab_sub_g1.00", 1.00, all_set, True, True),
        ("CG2_H3R1_stab_g0.25", 0.25, all_set, True, True),
        ("CG2_H3R1_stab_g0.50", 0.50, all_set, True, True),
        ("CG2_H3R1_stab_g0.75", 0.75, all_set, True, True),
        ("SUBSET_early_only_g0.50", 0.50, early_set, True, True),
        ("SUBSET_mid_only_g0.50", 0.50, mid_set, True, True),
        ("SUBSET_late_only_g0.50", 0.50, late_set, True, True),
        ("SINGLE_layer_first_g1.00", 1.00, {full_layers[0]}, True, True),
        ("SINGLE_layer_mid_g1.00", 1.00, {full_layers[n_fl // 2]}, True, True),
        ("SINGLE_layer_last_g1.00", 1.00, {full_layers[-1]}, True, True),
        ("FLAT_AB_compat_g1.00", 1.00, all_set, False, False),  # P0-2.5 correspondence check vs H3+R1!
    ]

    per_doc: list[dict[str, Any]] = []
    for doc in eval_docs:
        ids = doc["input_ids"].to(device)
        l_tot = int(ids.shape[1])
        l_ctx = l_tot - n_target
        # Dense reference logits & NLL
        o_d = model(input_ids=ids, use_cache=False)
        lg_d = o_d.logits[:, l_ctx - 1 : l_tot - 1, :].float()
        tgt = ids[:, l_ctx:l_tot]
        dense_nll = float(F.cross_entropy(lg_d.reshape(-1, lg_d.shape[-1]), tgt.reshape(-1)).item())
        p_d_ref = torch.softmax(lg_d, dim=-1)
        log_p_d_ref = F.log_softmax(lg_d, dim=-1)
        del o_d

        row: dict[str, Any] = {"doc_id": doc["doc_id"], "language": doc["language"], "dense_nll": round(dense_nll, 6), "arms": {}}
        for aname, g_val, comp_layers, stab_sub, use_h3_r1 in arms_spec:
            def _backend(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
                lid = int(inputs.layer_idx)
                q, k, v = inputs.query, inputs.key, inputs.value
                hq, s, d = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
                hkv = int(k.shape[1])
                n_rep = max(1, hq // hkv)
                ke = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
                ve = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
                out_full = F.scaled_dot_product_attention(q, ke, ve, is_causal=True, scale=float(inputs.scaling))
                if lid not in all_set or inputs.hidden_states is None:
                    return AttentionOutput(output=out_full, diagnostics={})

                r_idx = 4
                n_b4 = s // r_idx
                h_in = inputs.hidden_states[0]
                # EXACT PRODUCTION POOLING: mean(project_k(h))!
                k_tok_p = idx_stage4.project_k(lid, h_in[: n_b4 * r_idx].unsqueeze(0)).float().squeeze(0)
                k_idx_p = k_tok_p.view(n_b4, r_idx, -1).mean(dim=1)

                do_comp = (g_val > 0.0) and (lid in comp_layers)
                if do_comp:
                    n_sum = s // oc2_r
                    ks_sum = _quantize_int8_summary(k[0, :, : n_sum * oc2_r, :].float().view(hkv, n_sum, oc2_r, d).mean(dim=2))
                    vs_sum = _quantize_int8_summary(v[0, :, : n_sum * oc2_r, :].float().view(hkv, n_sum, oc2_r, d).mean(dim=2))
                    ks_sum_e = ks_sum.repeat_interleave(n_rep, dim=0) if n_rep > 1 else ks_sum
                    vs_sum_e = vs_sum.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vs_sum

                q_start = l_ctx - 1
                q_idx_suf = idx_stage4.project_q(lid, h_in[q_start:s].unsqueeze(0)).float().squeeze(0)
                blk_sc_all = (q_idx_suf @ k_idx_p.T) / math.sqrt(float(idx_stage4.d_idx))

                ke_f = ke[0].float()
                ve_f = ve[0].float()
                q_suf_f = q[0, :, q_start:s, :].float()
                sc_f = float(inputs.scaling)
                n_cand_b = max(4, (2 * k_bud if use_h3_r1 else k_bud) // r_idx)

                out_suf = torch.empty_like(q_suf_f)
                for qi in range(int(q_suf_f.shape[1])):
                    qp = q_start + qi
                    n_leg_b = (qp + 1) // r_idx
                    sc_row = blk_sc_all[qi, :n_leg_b].clone()
                    sc_row[0] = 1e9
                    sc_row[max(0, n_leg_b - 16) : n_leg_b] = 1e9
                    top_b = torch.topk(sc_row, k=min(n_leg_b, n_cand_b)).indices
                    cand = (top_b.unsqueeze(-1) * r_idx + torch.arange(r_idx, device=device)).reshape(-1)
                    if n_leg_b * r_idx <= qp:
                        cand = torch.cat([cand, torch.arange(n_leg_b * r_idx, qp + 1, device=device)], dim=0)

                    q_vec = q_suf_f[:, qi, :]
                    if use_h3_r1 and int(cand.numel()) > k_bud:
                        lg_c = torch.einsum("hd,hkd->hk", q_vec, ke_f[:, cand, :]) * sc_f
                        r1 = lg_c.mean(dim=0)
                        prot = (cand < 4) | (cand >= qp - 15)
                        r1_e = torch.where(prot, torch.full_like(r1, 1e9), r1)
                        sel_i = torch.topk(r1_e, k=k_bud).indices
                        tok_sel = cand[sel_i]
                        lg_s = lg_c[:, sel_i]
                    else:
                        tok_sel = cand
                        lg_s = torch.einsum("hd,hkd->hk", q_vec, ke_f[:, tok_sel, :]) * sc_f

                    m_s = lg_s.amax(dim=-1, keepdim=True)
                    e_s = (lg_s - m_s).exp()
                    z_s = e_s.sum(dim=-1)
                    o_s = torch.einsum("hk,hkd->hd", e_s / z_s.unsqueeze(-1), ve_f[:, tok_sel, :])

                    if not do_comp:
                        out_suf[:, qi, :] = o_s
                    else:
                        n_leg_sum = (qp + 1) // oc2_r
                        sel_in_sum = tok_sel[tok_sel < n_leg_sum * oc2_r]
                        s_bids = sel_in_sum // oc2_r
                        cnt_sel = torch.bincount(s_bids, minlength=n_leg_sum).to(torch.float32)
                        rem_cnt = float(oc2_r) - cnt_sel
                        # Stabilized subtraction avoids r/rem_cnt amplification when rem_cnt < r//2!
                        has_rem = (rem_cnt >= float(oc2_r // 2)) if stab_sub else (rem_cnt > 0.5)
                        if has_rem.any():
                            k_sf = ks_sum_e[:, :n_leg_sum, :] * float(oc2_r)
                            v_sf = vs_sum_e[:, :n_leg_sum, :] * float(oc2_r)
                            if sel_in_sum.numel() > 0:
                                k_sub = torch.zeros_like(k_sf)
                                v_sub = torch.zeros_like(v_sf)
                                idx_e = s_bids.view(1, -1, 1).expand(hq, -1, d)
                                k_sub.scatter_add_(1, idx_e, ke_f[:, sel_in_sum, :])
                                v_sub.scatter_add_(1, idx_e, ve_f[:, sel_in_sum, :])
                                k_sf = k_sf - k_sub
                                v_sf = v_sf - v_sub
                            rc_v = rem_cnt[has_rem]
                            kb_om = k_sf[:, has_rem, :] / rc_v.view(1, -1, 1)
                            vb_om = v_sf[:, has_rem, :] / rc_v.view(1, -1, 1)
                            lz_s = m_s.squeeze(-1) + z_s.log()
                            lz_om = torch.einsum("hd,hbd->hb", q_vec, kb_om) * sc_f + rc_v.log().unsqueeze(0)
                            w_all = torch.softmax(torch.cat([lz_s.unsqueeze(-1), lz_om], dim=-1), dim=-1)
                            v_all = torch.cat([o_s.unsqueeze(1), vb_om], dim=1)
                            o_c = torch.einsum("hm,hmd->hd", w_all, v_all)
                            out_suf[:, qi, :] = o_s + float(g_val) * (o_c - o_s)
                        else:
                            out_suf[:, qi, :] = o_s

                out_full[0, :, q_start:s, :] = out_suf.to(out_full.dtype)
                return AttentionOutput(output=out_full, diagnostics={})

            adapter.install(model)
            adapter.set_attention_backend(_backend)
            try:
                out = model(input_ids=ids, use_cache=False)
                lg = out.logits[:, l_ctx - 1 : l_tot - 1, :].float()
                nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1)).item())
                # Exact downstream logit KL(p_dense || p_arm) averaged over the 256 target tokens!
                log_p_arm = F.log_softmax(lg, dim=-1)
                kl_logit = float((p_d_ref * (log_p_d_ref - log_p_arm)).sum(dim=-1).mean().item())
                row["arms"][aname] = {
                    "nll": round(nll, 6),
                    "delta_nll": round(nll - dense_nll, 6),
                    "downstream_logit_kl": round(kl_logit, 6),
                }
                del out, lg
            finally:
                adapter.uninstall(model)
            torch.cuda.empty_cache()

        per_doc.append(row)
        print(
            f"  [P2 SENS {doc['doc_id']} ({doc['language']})] "
            f"g0={row['arms']['CG0_H3R1_no_comp_g0.00']['delta_nll']:+.4f} "
            f"g.25={row['arms']['CG2_H3R1_stab_g0.25']['delta_nll']:+.4f} "
            f"g.50={row['arms']['CG2_H3R1_stab_g0.50']['delta_nll']:+.4f} "
            f"g1_raw={row['arms']['CG1_H3R1_raw_sub_g1.00']['delta_nll']:+.4f} "
            f"g1_stab={row['arms']['CG1_H3R1_stab_sub_g1.00']['delta_nll']:+.4f} | "
            f"early={row['arms']['SUBSET_early_only_g0.50']['delta_nll']:+.4f} "
            f"mid={row['arms']['SUBSET_mid_only_g0.50']['delta_nll']:+.4f} "
            f"late={row['arms']['SUBSET_late_only_g0.50']['delta_nll']:+.4f}",
            flush=True,
        )

    agg = {}
    for aname, _, _, _, _ in arms_spec:
        dn = [r["arms"][aname]["delta_nll"] for r in per_doc]
        kl = [r["arms"][aname]["downstream_logit_kl"] for r in per_doc]
        by_lang = {}
        for lg_k in sorted({r["language"] for r in per_doc}):
            sub = [r["arms"][aname]["delta_nll"] for r in per_doc if r["language"] == lg_k]
            by_lang[lg_k] = round(sum(sub) / len(sub), 5)
        agg[aname] = {
            "mean_delta_nll": round(sum(dn) / len(dn), 6),
            "worst_delta_nll": round(max(dn), 6),
            "mean_logit_kl": round(sum(kl) / len(kl), 6),
            "by_language": by_lang,
        }
    return {"schema": "hhsa_request_ac_p2_downstream_sensitivity_v1", "full_layers": full_layers, "n_docs": len(per_doc), "aggregate": agg, "per_doc": per_doc}


def _run_priority3_production_sparse_splitkv_and_profiler(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: UniversalBlockIndexer,
    prompt_ids_64k: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 3 (Deliverable I, §6.1-6.3): TRUE Whole-Model CUDA Graph Benchmark of Native MQA Sparse Split-KV
    (P = 0, 16, 32, 64) vs Authoritative B2_splitkv_dense_bf16 + Real Production OperationLatencyProfiler Breakdown!"""
    out: dict[str, Any] = {"schema": "hhsa_request_ac_p3_native_sparse_splitkv_v1", "by_context": {}}

    for sl in (32768, 65536):
        pids = prompt_ids_64k[:, :sl].to(device)
        ctx_row: dict[str, Any] = {}

        # 1. Authoritative B2 Split-KV Dense BF16 CUDA Graph
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=profile, indexer=None, prompt_ids=pids,
            k_budget=sl + 256, kv_mode="bf16", prefill_design="streaming_bounded_staging",
            prefill_chunk_size=4096, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
            use_triton=True, dense_graph_variant="splitkv_effattn_graph",
        ) as sess_b2:
            b2_sp = sess_b2.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
            ctx_row["B2_splitkv_dense_bf16"] = {
                "tpot_stats": b2_sp["tpot_stats"],
                "det128": b2_sp["exact_reset_token_determinism_all_trials"],
                "graph_captured": b2_sp["graph_captured"],
            }
            b2_trials = b2_sp["tpot_stats"]["trials_ms"]
        torch.cuda.empty_cache()

        # 2. Production HHSA K=4096 Whole-Model CUDA Graph across P in {0 (baseline), 16, 32, 64}!
        p0_trials = None
        p0_first_toks = None
        for p_sp in (0, 16, 32, 64):
            aname = f"HHSA_K4096_sparse_splitkv_P{p_sp}"
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, indexer=idx_stage4, prompt_ids=pids,
                k_budget=4096, kv_mode="shared_proj_int8", prefill_design="streaming_bounded_staging",
                prefill_chunk_size=4096, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                use_triton=True, sparse_splitkv_splits=p_sp,
            ) as sess_h:
                h_sp = sess_h.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                gen_check = sess_h.generate_greedy(max_new_tokens=32)["generated_token_ids"]
                h_trials = h_sp["tpot_stats"]["trials_ms"]
                if p_sp == 0:
                    p0_trials = h_trials
                    p0_first_toks = gen_check
                entry = {
                    "sparse_splitkv_splits": p_sp,
                    "tpot_stats": h_sp["tpot_stats"],
                    "det128": h_sp["exact_reset_token_determinism_all_trials"],
                    "graph_captured": h_sp["graph_captured"],
                    "parity_32tok_vs_P0": sum(1 for a, b in zip(gen_check, p0_first_toks or gen_check) if a == b),
                    "speedup_vs_B2_dense": paired_speedup_bootstrap_ci(b2_trials, h_trials),
                    "speedup_vs_HHSA_P0": paired_speedup_bootstrap_ci(p0_trials or h_trials, h_trials),
                }
                ctx_row[aname] = entry
                print(
                    f"  [P3 GRAPH S={sl} {aname}] med={h_sp['tpot_stats']['median_ms']:.3f}ms "
                    f"(det128={entry['det128']}, vs_B2={entry['speedup_vs_B2_dense']['ratio_of_medians']:.4f}x, "
                    f"vs_P0={entry['speedup_vs_HHSA_P0']['ratio_of_medians']:.4f}x, tok32_vs_P0={entry['parity_32tok_vs_P0']}/32)",
                    flush=True,
                )
            torch.cuda.empty_cache()

        # 3. Non-timed REAL PRODUCTION OperationLatencyProfiler on actual native [1, 1, K, 512] shapes (P0 vs P32)!
        if sl == 65536:
            prof_break: dict[str, Any] = {}
            for p_sp in (0, 32):
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=profile, indexer=idx_stage4, prompt_ids=pids,
                    k_budget=4096, kv_mode="shared_proj_int8", prefill_design="streaming_bounded_staging",
                    prefill_chunk_size=4096, graph_mode="eager", max_new_tokens=32,
                    use_triton=True, sparse_splitkv_splits=p_sp,
                ) as sess_p:
                    # Warm 3 steps uninstrumented
                    nxt = sess_p.last_prefill_logits[:, -1:, :].argmax(dim=-1)
                    with torch.no_grad():
                        for _ in range(3):
                            _, nxt = sess_p._step_one(nxt)
                    op_prof = OperationLatencyProfiler(enabled=True)
                    sess_p.bk.profiler = op_prof
                    with torch.no_grad():
                        for _ in range(16):
                            _, nxt = sess_p._step_one(nxt)
                    summ = op_prof.summarize()["stages"]
                    # Per-decode-step ms across all global layers (sum over 16 steps / 16)
                    per_step_ms = {k: round(v["total_ms"] / 16.0, 4) for k, v in summ.items()}
                    prof_break[f"prod_native_eager_P{p_sp}_per_step_ms"] = per_step_ms
            ctx_row["real_production_native_profiler_64k"] = prof_break
            print("  [P3 REAL NATIVE PROFILER 64K]:", prof_break, flush=True)

        out["by_context"][f"S{sl}"] = ctx_row
    return out


def _run_priority4_qwen35_kivi_step_by_step_diagnostic(
    *,
    q_mod: torch.nn.Module,
    q_ad: Any,
    q_prof: Any,
    q_idx: UniversalBlockIndexer,
    q_pids_4k: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 4 (Deliverable J, §6.4): Verify deterministic Stage-1 Top-C fix + Step-by-Step State Audit vs Fresh Prefill!"""
    # 1. Run 5 repeat trials of 128 decode steps via restore_prefill_snapshot()
    with UnifiedProductionSession(
        model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx,
        prompt_ids=q_pids_4k.to(device), k_budget=2048, kv_mode="kivi_k8v4",
        prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
        graph_mode="eager", max_new_tokens=160, use_triton=True,
    ) as q_sess:
        trial_toks: list[list[int]] = []
        trial_step0_lgs: list[torch.Tensor] = []
        trial_final_lgs: list[torch.Tensor] = []
        for tr in range(5):
            q_sess.restore_prefill_snapshot()
            nxt = q_sess.last_prefill_logits[:, -1:, :].argmax(dim=-1)
            toks_r = []
            last_l = None
            with torch.no_grad():
                for stp in range(128):
                    last_l, nxt = q_sess._step_one(nxt)
                    if stp == 0:
                        trial_step0_lgs.append(last_l.float().clone())
                    toks_r.append(int(nxt.item()))
            trial_toks.append(toks_r)
            trial_final_lgs.append(last_l.float().clone())

    # 2. Compare Trial 0 vs Trial 1 step-by-step against a COMPLETELY FRESH prefill!
    with UnifiedProductionSession(
        model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx,
        prompt_ids=q_pids_4k.to(device), k_budget=2048, kv_mode="kivi_k8v4",
        prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
        graph_mode="eager", max_new_tokens=160, use_triton=True,
    ) as q_fresh:
        nxt = q_fresh.last_prefill_logits[:, -1:, :].argmax(dim=-1)
        fresh_toks = []
        fresh_step0_lg = None
        fresh_final_lg = None
        with torch.no_grad():
            for stp in range(128):
                fresh_final_lg, nxt = q_fresh._step_one(nxt)
                if stp == 0:
                    fresh_step0_lg = fresh_final_lg.float().clone()
                fresh_toks.append(int(nxt.item()))

    det128_restore = all(t == trial_toks[0] for t in trial_toks)
    det128_vs_fresh = (trial_toks[0] == fresh_toks)
    first_div_restore = next((i for i in range(128) if any(t[i] != trial_toks[0][i] for t in trial_toks[1:])), None)
    first_div_fresh = next((i for i in range(128) if trial_toks[0][i] != fresh_toks[i]), None)
    max_s0_restore = max(float((lg - trial_step0_lgs[0]).abs().max().item()) for lg in trial_step0_lgs[1:])
    max_fin_restore = max(float((lg - trial_final_lgs[0]).abs().max().item()) for lg in trial_final_lgs[1:])
    max_s0_fresh = float((fresh_step0_lg - trial_step0_lgs[0]).abs().max().item())
    max_fin_fresh = float((fresh_final_lg.float() - trial_final_lgs[0]).abs().max().item())

    # 3. Also test use_triton=False if det128_restore is False (isolates Triton vs PyTorch CUDA non-determinism!)
    py_det128 = None
    py_max_fin = None
    if not det128_restore:
        with UnifiedProductionSession(
            model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx,
            prompt_ids=q_pids_4k.to(device), k_budget=2048, kv_mode="kivi_k8v4",
            prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            graph_mode="eager", max_new_tokens=160, use_triton=False,
        ) as q_py:
            py_toks, py_lgs = [], []
            for _ in range(3):
                q_py.restore_prefill_snapshot()
                nxt = q_py.last_prefill_logits[:, -1:, :].argmax(dim=-1)
                tr_t, ll = [], None
                with torch.no_grad():
                    for _ in range(128):
                        ll, nxt = q_py._step_one(nxt)
                        tr_t.append(int(nxt.item()))
                py_toks.append(tr_t)
                py_lgs.append(ll.float().clone())
            py_det128 = all(t == py_toks[0] for t in py_toks)
            py_max_fin = round(max(float((lg - py_lgs[0]).abs().max().item()) for lg in py_lgs[1:]), 6)

    res = {
        "schema": "hhsa_request_ac_p4_qwen35_kivi_diagnostic_v1",
        "triton_5trial_restore_det128": det128_restore,
        "triton_first_divergent_step_restore": first_div_restore,
        "triton_step0_max_logit_diff_restore": round(max_s0_restore, 8),
        "triton_step127_max_logit_diff_restore": round(max_fin_restore, 8),
        "triton_trial0_vs_fresh_det128": det128_vs_fresh,
        "triton_first_divergent_step_vs_fresh": first_div_fresh,
        "triton_step0_max_logit_diff_vs_fresh": round(max_s0_fresh, 8),
        "triton_step127_max_logit_diff_vs_fresh": round(max_fin_fresh, 8),
        "pytorch_no_triton_3trial_restore_det128": py_det128,
        "pytorch_no_triton_step127_max_logit_diff": py_max_fin,
    }
    print("  [P4 QWEN3.5 KIVI DIAGNOSTIC]:", res, flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-bundle", type=Path, required=True)
    ap.add_argument("--stage4-ckpt", type=Path, required=True)
    ap.add_argument("--qwen-ckpt", type=Path, required=True)
    ap.add_argument("--wall-limit-min", type=float, default=23.0)
    ap.add_argument("--only-p3-p4", action="store_true")
    ap.add_argument("--fast-prof-p4", action="store_true")
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir
    priv_dir = out_dir / "private_activations_ac"
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_bundle(args.data_bundle)
    tr_en = [r for r in bundle if r["split"] == "train_fit" and r["language"] == "en"]
    tr_ja = [r for r in bundle if r["split"] == "train_fit" and r["language"] == "ja"]
    tr_co = [r for r in bundle if r["split"] == "train_fit" and r["language"] == "code"]
    dv_en = [r for r in bundle if r["split"] == "dev" and r["language"] == "en"]
    dv_ja = [r for r in bundle if r["split"] == "dev" and r["language"] == "ja"]
    dv_co = [r for r in bundle if r["split"] == "dev" and r["language"] == "code"]

    # ================================================================
    # LOAD GEMMA 4 12B UNIFIED
    # ================================================================
    print(f"[AC] Loading {GEMMA4_REPO}@{GEMMA4_REV[:12]}...", flush=True)
    g_mod = AutoModelForImageTextToText.from_pretrained(
        GEMMA4_REPO, revision=GEMMA4_REV, attn_implementation="sdpa",
        dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev}, use_kernels=False,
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
    tok_fn = lambda s: g_tok(s, add_special_tokens=False).input_ids

    if args.only_p3_p4 or args.fast_prof_p4:
        print("[AC P3+P4] Running P3 (Native MQA Sparse Split-KV & Production Profiler) + P4 (Qwen3.5 KIVI Diagnostic)...", flush=True)
        big_en = "\n".join(r["text"] for r in dv_en[:3]) + "\n" + tr_en[0]["text"]
        pids_64k = g_tok(big_en, add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids
        if args.fast_prof_p4:
            # Fast 64K graph verification (B2 vs P0 vs P32) + Real Production Native OperationLatencyProfiler!
            sl = 65536
            pids = pids_64k[:, :sl].to(dev)
            ctx_row: dict[str, Any] = {}
            with UnifiedProductionSession(
                model=g_mod, adapter=g_ad, profile=g_prof, indexer=None, prompt_ids=pids,
                k_budget=sl + 256, kv_mode="bf16", prefill_design="streaming_bounded_staging",
                prefill_chunk_size=4096, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                use_triton=True, dense_graph_variant="splitkv_effattn_graph",
            ) as sb2:
                b2_sp = sb2.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                ctx_row["B2_splitkv_dense_bf16"] = {"tpot_stats": b2_sp["tpot_stats"], "det128": b2_sp["exact_reset_token_determinism_all_trials"], "graph_captured": b2_sp["graph_captured"]}
                b2_trials = b2_sp["tpot_stats"]["trials_ms"]
            torch.cuda.empty_cache()
            p0_trials, p0_toks = None, None
            for p_sp in (0, 32):
                aname = f"HHSA_K4096_sparse_splitkv_P{p_sp}"
                with UnifiedProductionSession(
                    model=g_mod, adapter=g_ad, profile=g_prof, indexer=idx_s4, prompt_ids=pids,
                    k_budget=4096, kv_mode="shared_proj_int8", prefill_design="streaming_bounded_staging",
                    prefill_chunk_size=4096, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                    use_triton=True, sparse_splitkv_splits=p_sp,
                ) as sh:
                    h_sp = sh.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                    gt = sh.generate_greedy(max_new_tokens=32)["generated_token_ids"]
                    ht = h_sp["tpot_stats"]["trials_ms"]
                    if p_sp == 0:
                        p0_trials, p0_toks = ht, gt
                    ctx_row[aname] = {
                        "sparse_splitkv_splits": p_sp, "tpot_stats": h_sp["tpot_stats"],
                        "det128": h_sp["exact_reset_token_determinism_all_trials"], "graph_captured": h_sp["graph_captured"],
                        "parity_32tok_vs_P0": sum(1 for a, b in zip(gt, p0_toks or gt) if a == b),
                        "speedup_vs_B2_dense": paired_speedup_bootstrap_ci(b2_trials, ht),
                        "speedup_vs_HHSA_P0": paired_speedup_bootstrap_ci(p0_trials or ht, ht),
                    }
                    print(f"  [P3 FAST 64K {aname}] med={h_sp['tpot_stats']['median_ms']:.3f}ms vs_B2={ctx_row[aname]['speedup_vs_B2_dense']['ratio_of_medians']:.4f}x vs_P0={ctx_row[aname]['speedup_vs_HHSA_P0']['ratio_of_medians']:.4f}x", flush=True)
                torch.cuda.empty_cache()
            prof_break: dict[str, Any] = {}
            for p_sp in (0, 32):
                with UnifiedProductionSession(
                    model=g_mod, adapter=g_ad, profile=g_prof, indexer=idx_s4, prompt_ids=pids,
                    k_budget=4096, kv_mode="shared_proj_int8", prefill_design="streaming_bounded_staging",
                    prefill_chunk_size=4096, graph_mode="eager", max_new_tokens=32,
                    use_triton=True, sparse_splitkv_splits=p_sp,
                ) as sp:
                    nxt = sp.last_prefill_logits[:, -1:, :].argmax(dim=-1)
                    with torch.no_grad():
                        for _ in range(3):
                            _, nxt = sp._step_one(nxt)
                    op_prof = OperationLatencyProfiler(enabled=True)
                    sp.bk.profiler = op_prof
                    with torch.no_grad():
                        for _ in range(16):
                            _, nxt = sp._step_one(nxt)
                    summ = op_prof.summarize()["stages"]
                    prof_break[f"prod_native_eager_P{p_sp}_per_step_ms"] = {k: round(v["total_ms"] / 16.0, 4) for k, v in summ.items()}
                torch.cuda.empty_cache()
            ctx_row["real_production_native_profiler_64k"] = prof_break
            print("  [P3 REAL NATIVE PROFILER 64K]:", prof_break, flush=True)
            p3_res = {"schema": "hhsa_request_ac_p3_native_sparse_splitkv_v1", "by_context": {"S65536": ctx_row}}
        else:
            p3_res = _run_priority3_production_sparse_splitkv_and_profiler(
                model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4, prompt_ids_64k=pids_64k, device=dev,
            )
        dump_atomic_json(out_dir / "p3_native_sparse_splitkv_graph_REAL.json", p3_res)
        del g_mod, idx_s4
        gc.collect()
        torch.cuda.empty_cache()

        print(f"[AC P4] Loading {QWEN35_REPO}@{QWEN35_REV[:12]} for KIVI diagnostic...", flush=True)
        q_mod = AutoModelForCausalLM.from_pretrained(
            QWEN35_REPO, revision=QWEN35_REV, attn_implementation="sdpa",
            dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev}, use_kernels=False,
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
        q_pids_4k = q_tok(dv_en[0]["text"], add_special_tokens=False, truncation=True, max_length=4096, return_tensors="pt").input_ids
        p4_res = _run_priority4_qwen35_kivi_step_by_step_diagnostic(
            q_mod=q_mod, q_ad=q_ad, q_prof=q_prof, q_idx=q_idx, q_pids_4k=q_pids_4k, device=dev,
        )
        dump_atomic_json(out_dir / "p4_qwen35_kivi_diagnostic_REAL.json", p4_res)
        dump_atomic_json(out_dir / "request_ac_gpu_meta_REAL.json", {
            "completed_at_utc": utc_now_iso(),
            "p3_p4_wall_min": round((time.perf_counter() - t_wall0) / 60.0, 2),
        })
        print(f"[REQUEST AC P3+P4 COMPLETE in {(time.perf_counter() - t_wall0) / 60.0:.2f} min!!]", flush=True)
        return

    wo_map: dict[int, torch.Tensor | None] = {}
    layers_mod = getattr(getattr(g_mod, "model", g_mod), "language_model", getattr(g_mod, "model", g_mod)).layers
    for lid in sel_layers:
        wo = getattr(layers_mod[lid].self_attn, "o_proj", None)
        wo_map[lid] = wo.weight[:256, :].detach().float().cpu() if wo is not None else None

    def _cap(ids_list: list[int], ev_b=None, dc_b=None) -> dict[int, dict[str, Any]]:
        t_ids = torch.tensor([ids_list], dtype=torch.long)
        qps = _sample_qpos(len(ids_list), n_q=32)
        if ev_b:
            qps[-1] = len(ids_list) - 1
        raw = _capture_doc_layer_features(model=g_mod, adapter=g_ad, selected_layers=sel_layers, input_ids=t_ids, query_positions=qps, device=dev)
        return {lid: _precompute_teachers_on_gpu(raw[lid], device=dev, block_size=4, ev_blocks=ev_b, decoy_blocks=dc_b) for lid in sel_layers}

    # ================================================================
    # PRIORITY 1A: UNCONFOUNDED 4x3 TEACHER x KL-SUPPORT FACTORIAL!
    # ================================================================
    print("[AC P1A] Capturing 12 independent train_fit families + 6 independent dev families + strict offset-mapped retrieval...", flush=True)
    # 12 independent train_fit families (4 EN, 4 JA, 4 Code @ 4096 tok)
    tr_pool_12 = (
        [_cap(tok_fn(tr_en[i]["text"])[:4096]) for i in range(4)]
        + [_cap(tok_fn(tr_ja[i]["text"])[:4096]) for i in range(4)]
        + [_cap(tok_fn(tr_co[i]["text"])[:4096]) for i in range(4)]
    )
    # 6 independent dev families (2 EN, 2 JA, 2 Code @ 4096 tok)
    dv_en_docs = [_cap(tok_fn(dv_en[i]["text"])[:4096]) for i in range(2)]
    dv_ja_docs = [_cap(tok_fn(dv_ja[i]["text"])[:4096]) for i in range(2)]
    dv_co_docs = [_cap(tok_fn(dv_co[i]["text"])[:4096]) for i in range(2)]
    dv_nat_all = dv_en_docs + dv_ja_docs + dv_co_docs

    # Strict offset-mapped retrieval tasks (ZERO proportional fallback, complete question verified!)
    ret_tr_valid = [tokenize_and_validate_retrieval_task_strict(task=build_near_identical_retrieval_task(task_id=f"rtr_{i}", target_len_chars=9000, num_distractors=10, held_out_template=False, seed=100 + i), tokenizer=g_tok, max_seq_len=4096) for i in range(6)]
    ret_ev_valid = [tokenize_and_validate_retrieval_task_strict(task=build_near_identical_retrieval_task(task_id=f"rev_{i}", target_len_chars=9000, num_distractors=10, held_out_template=True, seed=500 + i), tokenizer=g_tok, max_seq_len=4096) for i in range(4)]
    ret_tr_docs = [_cap(vt["input_ids"], ev_b=vt["evidence_blocks"], dc_b=vt["decoy_blocks"]) for vt in ret_tr_valid]
    ret_ev_docs = [_cap(vt["input_ids"], ev_b=vt["evidence_blocks"], dc_b=vt["decoy_blocks"]) for vt in ret_ev_valid]

    # Save strictly separated private train-only vs dev-only hidden-state sample locally (NEVER uploaded!)
    torch.save({"schema": "hhsa_ac_train_only_hidden_v1", "split": "train_fit_ONLY", "layers": sel_layers, "n_families": 12, "sample_doc0": {l: {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in tr_pool_12[0][l].items()} for l in sel_layers}}, priv_dir / "gemma4_train_only_archive.pt")
    torch.save({"schema": "hhsa_ac_dev_only_hidden_v1", "split": "dev_ONLY", "layers": sel_layers, "n_families": 6, "sample_doc0": {l: {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in dv_en_docs[0][l].items()} for l in sel_layers}}, priv_dir / "gemma4_dev_only_archive.pt")

    torch.manual_seed(42)
    ref_idx = UniversalBlockIndexer(sel_layers, g_prof.hidden_size, d_idx=64, block_size=4, backbone_fingerprint=g_fp, use_qk_norm=True, use_input_norm=True, temperature_mode="learned")
    shared_init = copy.deepcopy(ref_idx.state_dict())
    del ref_idx

    factorial_cells: dict[str, Any] = {}
    for tname in TEACHER_NAMES:
        for klm in KL_SUPPORT_MODES:
            cname = f"{tname}__{klm}"
            t_idx, t_meta = _train_indexer_production_semantics(
                init_state=shared_init, selected_layers=sel_layers, hidden_size=g_prof.hidden_size, backbone_fp=g_fp,
                train_stages=[tr_pool_12], steps_per_stage=[144], teacher_name=tname, kl_support_mode=klm, device=dev, seed=42,
            )
            ev_nat = _eval_indexer_production_semantics(indexer=t_idx, selected_layers=sel_layers, eval_docs=dv_nat_all, wo_map=wo_map, device=dev)
            ev_ret = _eval_indexer_production_semantics(indexer=t_idx, selected_layers=sel_layers, eval_docs=ret_ev_docs, wo_map=wo_map, device=dev)
            factorial_cells[cname] = {"train_meta": t_meta, "eval_natural_6docs": ev_nat, "eval_retrieval_4docs": ev_ret}
            print(f"  [P1A FACTORIAL {cname:40s}] NAT_L2={ev_nat['h3_r1_output_rel_l2']:.4f} WO={ev_nat['h3_r1_post_wo_rel_l2']:.4f} KL_T0={ev_nat['full_support_kl_vs_T0']:.3f} KL_QSA={ev_nat['full_support_kl_vs_TQSA']:.3f} | RET_REC={ev_ret['evidence_block_recall']:.3f}", flush=True)
    dump_atomic_json(out_dir / "p1a_teacher_kl_factorial_4x3_REAL.json", {"schema": "hhsa_ac_factorial_4x3_v1", "n_train_families": 12, "n_dev_families": 6, "cells": factorial_cells})

    # ================================================================
    # PRIORITY 1B: GENUINE RETRIEVAL SPECIALIZATION & FORGETTING (FORKED FROM 1 CHECKPOINT!)
    # ================================================================
    print("[AC P1B] Training ONE general base checkpoint & forking into R0..R4 (+ separate Generated Answer EM!)...", flush=True)
    base_idx, base_meta = _train_indexer_production_semantics(
        init_state=shared_init, selected_layers=sel_layers, hidden_size=g_prof.hidden_size, backbone_fp=g_fp,
        train_stages=[tr_pool_12], steps_per_stage=[120], teacher_name="T_QSA_headsum_blkmax", kl_support_mode="full_legal_support", device=dev, seed=42,
    )
    base_sd = copy.deepcopy(base_idx.state_dict())
    before_nat = _eval_indexer_production_semantics(indexer=base_idx, selected_layers=sel_layers, eval_docs=dv_nat_all, wo_map=wo_map, device=dev)
    before_ret = _eval_indexer_production_semantics(indexer=base_idx, selected_layers=sel_layers, eval_docs=ret_ev_docs, wo_map=wo_map, device=dev)
    before_em = _eval_generated_answer_em_on_retrieval(model=g_mod, tokenizer=g_tok, adapter=g_ad, profile=g_prof, indexer=base_idx, ret_tasks_validated=ret_ev_valid, selected_layers=sel_layers, device=dev)

    ret_branches: dict[str, Any] = {
        "BASE_before_continuation": {"train_meta": base_meta, "eval_natural": before_nat, "eval_retrieval": before_ret, "generated_answer_em": before_em}
    }
    print(f"  [P1B BASE] NAT_L2={before_nat['h3_r1_output_rel_l2']:.4f} RET_REC={before_ret['evidence_block_recall']:.3f} GEN_EM={before_em['sparse_generated_answer_em']:.2f} (dense={before_em['dense_generated_answer_em']:.2f})", flush=True)

    # 5 genuinely distinct continuations (+72 steps each, lr=6e-4) forked from IDENTICAL base_sd!
    replay_mix = ret_tr_docs + ret_tr_docs + ret_tr_docs + tr_pool_12[:6]  # 75% retrieval + 25% general replay!
    balanced_mix = ret_tr_docs + tr_pool_12[:6]                             # 50% retrieval + 50% general!
    for bname, b_docs, marg_w, anc_w in [
        ("R0_continued_general", tr_pool_12, 0.0, 0.0),
        ("R1_retrieval_only_continuation", ret_tr_docs, 1.0, 0.0),
        ("R2_mixed_50_50_continuation", balanced_mix, 1.0, 0.0),
        ("R3_retrieval_75_general_replay_25", replay_mix, 1.0, 0.0),
        ("R4_retrieval_l2_anchor_reg", ret_tr_docs, 1.0, 0.25),
    ]:
        f_idx, f_meta = _train_indexer_production_semantics(
            init_state=base_sd, selected_layers=sel_layers, hidden_size=g_prof.hidden_size, backbone_fp=g_fp,
            train_stages=[b_docs], steps_per_stage=[72], teacher_name="T_QSA_headsum_blkmax", kl_support_mode="full_legal_support",
            device=dev, lr=6e-4, retrieval_margin_weight=marg_w,
            anchor_state=(base_sd if anc_w > 0 else None), anchor_l2_weight=anc_w, seed=42,
        )
        en_after = _eval_indexer_production_semantics(indexer=f_idx, selected_layers=sel_layers, eval_docs=dv_nat_all, wo_map=wo_map, device=dev)
        er_after = _eval_indexer_production_semantics(indexer=f_idx, selected_layers=sel_layers, eval_docs=ret_ev_docs, wo_map=wo_map, device=dev)
        em_after = _eval_generated_answer_em_on_retrieval(model=g_mod, tokenizer=g_tok, adapter=g_ad, profile=g_prof, indexer=f_idx, ret_tasks_validated=ret_ev_valid, selected_layers=sel_layers, device=dev)
        forgetting_delta_l2 = round(float(en_after["h3_r1_output_rel_l2"]) - float(before_nat["h3_r1_output_rel_l2"]), 5)
        ret_branches[bname] = {
            "train_meta": f_meta,
            "eval_natural": en_after,
            "true_forgetting_delta_nat_l2": forgetting_delta_l2,
            "eval_retrieval": er_after,
            "generated_answer_em": em_after,
        }
        print(f"  [P1B {bname:34s}] NAT_L2={en_after['h3_r1_output_rel_l2']:.4f} (forget={forgetting_delta_l2:+.4f}) | RET_REC={er_after['evidence_block_recall']:.3f} DECOY={er_after['decoy_block_capture_rate']:.3f} | GEN_EM={em_after['sparse_generated_answer_em']:.2f}", flush=True)
    dump_atomic_json(out_dir / "p1b_genuine_forgetting_and_em_REAL.json", {"schema": "hhsa_ac_forgetting_v1", "branches": ret_branches})

    del tr_pool_12, dv_en_docs, dv_ja_docs, dv_co_docs, dv_nat_all, ret_tr_docs, ret_ev_docs
    gc.collect()
    torch.cuda.empty_cache()

    # ================================================================
    # PRIORITY 1C: INDEPENDENT-WINDOW vs SHARED-PREFIX LENGTH SCHEDULE (3 SEEDS!)
    # ================================================================
    print("[AC P1C] Capturing strictly independent random-offset 2K/4K/8K windows + shared-prefix control (3 seeds!)...", flush=True)
    # 6 distinct EN+JA train_fit families -> disjoint random offsets for 2K, 4K, 8K (ZERO overlapping tokens!)
    pool_long = tr_en[:6] + tr_ja[:6]
    rng_off = random.Random(42)
    indep_2k, indep_4k, indep_8k = [], [], []
    for i in range(4):
        t2 = tok_fn(pool_long[i]["text"])
        o2 = rng_off.randint(0, max(0, len(t2) - 2048))
        indep_2k.append(_cap(t2[o2 : o2 + 2048]))
        t4 = tok_fn(pool_long[4 + i]["text"])
        o4 = rng_off.randint(0, max(0, len(t4) - 4096))
        indep_4k.append(_cap(t4[o4 : o4 + 4096]))
        t8 = tok_fn(pool_long[8 + i]["text"])
        o8 = rng_off.randint(0, max(0, len(t8) - 8192))
        indep_8k.append(_cap(t8[o8 : o8 + 8192]))
    # Shared-prefix control (reproducing Request AB's shared prefix structure from pool_long[8..11]!)
    shared_2k = [_cap(tok_fn(pool_long[8 + i]["text"])[:2048]) for i in range(4)]
    shared_4k = [_cap(tok_fn(pool_long[8 + i]["text"])[:4096]) for i in range(4)]
    shared_8k = [_cap(tok_fn(pool_long[8 + i]["text"])[:8192]) for i in range(4)]

    ev_2k = [_cap(tok_fn(dv_en[0]["text"])[:2048]), _cap(tok_fn(dv_ja[0]["text"])[:2048]), _cap(tok_fn(dv_co[0]["text"])[:2048])]
    ev_8k = [_cap(tok_fn(dv_en[0]["text"])[:8192]), _cap(tok_fn(dv_ja[0]["text"])[:8192]), _cap(tok_fn(dv_co[0]["text"])[:8192])]
    ev_16k = [_cap(tok_fn(dv_en[0]["text"])[:16384]), _cap(tok_fn(dv_ja[0]["text"])[:16384]), _cap(tok_fn(dv_co[0]["text"])[:16384])]

    len_arms = [
        ("S0_direct_8K", [indep_8k], [144]),
        ("S1_progressive_2K_4K_8K_indep", [indep_2k, indep_4k, indep_8k], [48, 48, 48]),
        ("S2_mixed_uniform_indep_windows", [indep_2k + indep_4k + indep_8k], [144]),
        ("S3_mixed_long_biased_indep", [indep_2k[:2] + indep_4k[:2] + indep_8k], [144]),
        ("S2b_mixed_SHARED_PREFIX_ctrl", [shared_2k + shared_4k + shared_8k], [144]),
    ]
    len_results: dict[str, Any] = {}
    for lname, lstages, lstps in len_arms:
        seed_runs = []
        for sd_i in (42, 43, 44):
            t_idx, t_meta = _train_indexer_production_semantics(
                init_state=shared_init, selected_layers=sel_layers, hidden_size=g_prof.hidden_size, backbone_fp=g_fp,
                train_stages=lstages, steps_per_stage=lstps, teacher_name="T_QSA_headsum_blkmax", kl_support_mode="full_legal_support",
                device=dev, seed=sd_i,
            )
            seed_runs.append({
                "seed": sd_i,
                "train_meta": t_meta,
                "eval_2K": _eval_indexer_production_semantics(indexer=t_idx, selected_layers=sel_layers, eval_docs=ev_2k, wo_map=wo_map, device=dev, k_blocks=16),
                "eval_8K": _eval_indexer_production_semantics(indexer=t_idx, selected_layers=sel_layers, eval_docs=ev_8k, wo_map=wo_map, device=dev, k_blocks=64),
                "eval_16K_unseen": _eval_indexer_production_semantics(indexer=t_idx, selected_layers=sel_layers, eval_docs=ev_16k, wo_map=wo_map, device=dev, k_blocks=128),
            })
        agg_l = {}
        for ek in ("eval_2K", "eval_8K", "eval_16K_unseen"):
            v_l2 = [r[ek]["h3_r1_output_rel_l2"] for r in seed_runs]
            v_wo = [r[ek]["h3_r1_post_wo_rel_l2"] for r in seed_runs]
            agg_l[ek] = {
                "mean_l2": round(statistics.fmean(v_l2), 5), "std_l2": round(statistics.stdev(v_l2), 5),
                "mean_wo": round(statistics.fmean(v_wo), 5), "std_wo": round(statistics.stdev(v_wo), 5),
            }
        len_results[lname] = {"aggregate_3seeds": agg_l, "per_seed": seed_runs}
        print(f"  [P1C {lname:32s}] 2K={agg_l['eval_2K']['mean_l2']:.4f}±{agg_l['eval_2K']['std_l2']:.4f} | 8K={agg_l['eval_8K']['mean_l2']:.4f}±{agg_l['eval_8K']['std_l2']:.4f} | 16K={agg_l['eval_16K_unseen']['mean_l2']:.4f}±{agg_l['eval_16K_unseen']['std_l2']:.4f}", flush=True)
    dump_atomic_json(out_dir / "p1c_independent_window_length_schedule_3seeds_REAL.json", {"schema": "hhsa_ac_length_3seeds_v1", "arms": len_results})

    del indep_2k, indep_4k, indep_8k, shared_2k, shared_4k, shared_8k, ev_2k, ev_8k, ev_16k
    gc.collect()
    torch.cuda.empty_cache()

    # ================================================================
    # PRIORITY 2: WHOLE-MODEL LAYER-WISE DOWNSTREAM SENSITIVITY (8 INDEPENDENT DEV DOCS!)
    # ================================================================
    print(f"[AC P2] Running Whole-Model Layer-Wise Downstream Sensitivity on 8 independent EN/JA/Code dev docs (elapsed={(time.perf_counter()-t_wall0)/60:.1f}m)...", flush=True)
    p2_docs = (
        [{"doc_id": f"dv_en_{i}", "language": "en", "input_ids": torch.tensor([tok_fn(dv_en[i]["text"])[:4352]], dtype=torch.long)} for i in range(min(3, len(dv_en)))]
        + [{"doc_id": f"dv_ja_{i}", "language": "ja", "input_ids": torch.tensor([tok_fn(dv_ja[i]["text"])[:4352]], dtype=torch.long)} for i in range(min(3, len(dv_ja)))]
        + [{"doc_id": f"dv_co_{i}", "language": "code", "input_ids": torch.tensor([tok_fn(dv_co[i]["text"])[:4352]], dtype=torch.long)} for i in range(min(2, len(dv_co)))]
    )
    p2_res = _run_priority2_downstream_sensitivity_and_gates(
        model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4, eval_docs=p2_docs, device=dev,
    )
    dump_atomic_json(out_dir / "p2_downstream_sensitivity_and_gates_REAL.json", p2_res)

    # ================================================================
    # PRIORITY 3: TRUE WHOLE-MODEL CUDA GRAPH NATIVE MQA SPARSE SPLIT-KV (P=0,16,32,64)
    # ================================================================
    elapsed_m = (time.perf_counter() - t_wall0) / 60.0
    if elapsed_m < args.wall_limit_min - 4.0:
        print(f"[AC P3] Running Whole-Model CUDA Graph Native MQA Sparse Split-KV benchmark (elapsed={elapsed_m:.1f}m)...", flush=True)
        big_en = "\n".join(r["text"] for r in dv_en[:3]) + "\n" + tr_en[0]["text"]
        pids_64k = g_tok(big_en, add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids
        p3_res = _run_priority3_production_sparse_splitkv_and_profiler(
            model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4, prompt_ids_64k=pids_64k, device=dev,
        )
        dump_atomic_json(out_dir / "p3_native_sparse_splitkv_graph_REAL.json", p3_res)

    del g_mod, idx_s4
    gc.collect()
    torch.cuda.empty_cache()

    # ================================================================
    # PRIORITY 4: QWEN3.5-9B KIVI SNAPSHOT/RESTORE STEP-BY-STEP DIAGNOSTIC
    # ================================================================
    elapsed_m = (time.perf_counter() - t_wall0) / 60.0
    if elapsed_m < args.wall_limit_min:
        print(f"[AC P4] Loading {QWEN35_REPO}@{QWEN35_REV[:12]} for KIVI diagnostic (elapsed={elapsed_m:.1f}m)...", flush=True)
        q_mod = AutoModelForCausalLM.from_pretrained(
            QWEN35_REPO, revision=QWEN35_REV, attn_implementation="sdpa",
            dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev}, use_kernels=False,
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
        q_pids_4k = q_tok(dv_en[0]["text"], add_special_tokens=False, truncation=True, max_length=4096, return_tensors="pt").input_ids
        p4_res = _run_priority4_qwen35_kivi_step_by_step_diagnostic(
            q_mod=q_mod, q_ad=q_ad, q_prof=q_prof, q_idx=q_idx, q_pids_4k=q_pids_4k, device=dev,
        )
        dump_atomic_json(out_dir / "p4_qwen35_kivi_diagnostic_REAL.json", p4_res)

    dump_atomic_json(out_dir / "request_ac_gpu_meta_REAL.json", {
        "completed_at_utc": utc_now_iso(),
        "total_wall_min": round((time.perf_counter() - t_wall0) / 60.0, 2),
    })
    print(f"[REQUEST AC H100 CAMPAIGN COMPLETE in {(time.perf_counter() - t_wall0) / 60.0:.2f} min!!]", flush=True)


if __name__ == "__main__":
    main()
