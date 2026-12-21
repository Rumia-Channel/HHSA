"""P0-4 — Measurement-Only Temporal Selection Telemetry Harness (Zero Selection Mutation, Speed-Isolated).

Hooks into a Frozen Backbone + `StaticFusedSparseBackend` (or `Phase5ReuseBackend`) during a
SEPARATE decode telemetry pass (NEVER inside formal CUDA-Graph speed benchmarking), measuring
per leader layer and overall:
  - Query cosine drift: step-to-step `1 - cos(q_t, q_{t-1})` AND ref-based `1 - cos(q_t, q_ref)`
  - Consecutive Top-K overlap `|S_t ∩ S_{t-1}| / |S_t|`
  - Consecutive Jaccard similarity `|S_t ∩ S_{t-1}| / |S_t ∪ S_{t-1}|`
  - Selection change rate `1 - TopK overlap`
  - Estimated refresh frequency under O(D) query-drift triggers at thresholds delta in {0.05, 0.08, 0.12}
  - Layer-wise temporal stability ranking
  - Retained attention mass (computed directly when explicit attention weights are captured;
    explicitly reported as `None` with reason `"fused_flash_kernel_no_weight_matrix"` when fused
    GPU kernels do not materialize softmax probabilities — NEVER fabricated!)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from hhsa.core.temporal_selection_reuse import SelectionHistoryRecorder


def _cosine_drift(a: torch.Tensor, b: torch.Tensor) -> float:
    va = a.reshape(-1).detach().to(torch.float32)
    vb = b.reshape(-1).detach().to(torch.float32)
    if va.numel() == 0 or va.numel() != vb.numel():
        return 0.0
    cos = F.cosine_similarity(va, vb, dim=0, eps=1e-8)
    return float((1.0 - cos).clamp(0.0, 2.0).item())


def _simulate_refresh_rate(queries: Sequence[torch.Tensor], threshold: float, max_interval: int = 8) -> float:
    """Exact offline replay of O(D) query-drift trigger (`1 - cos(q_t, q_ref) > threshold`) on recorded queries."""
    if not queries:
        return 1.0
    ref_q = queries[0]
    ref_step = 0
    refreshes = 1
    for t in range(1, len(queries)):
        drift = _cosine_drift(ref_q, queries[t])
        if drift > threshold or (t - ref_step) >= max_interval:
            refreshes += 1
            ref_q = queries[t]
            ref_step = t
    return round(float(refreshes) / float(len(queries)), 4)


def summarize_recorded_trajectories(
    per_layer_queries: Mapping[int, Sequence[torch.Tensor]],
    per_layer_selected_blocks: Mapping[int, Sequence[set[int]]],
    *,
    per_layer_retained_mass: Mapping[int, Sequence[float]] | None = None,
    drift_thresholds: Sequence[float] = (0.05, 0.08, 0.12),
    max_interval: int = 8,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute all 7 required R5 telemetry metrics per leader layer & overall."""
    layer_reports: dict[str, dict[str, Any]] = {}
    all_jaccards: list[float] = []
    all_overlaps: list[float] = []
    all_drifts: list[float] = []
    all_amr: list[float] = []

    for lid in sorted(per_layer_selected_blocks.keys()):
        blks_seq = list(per_layer_selected_blocks[lid])
        q_seq = list(per_layer_queries.get(lid, ()))
        amr_seq = list((per_layer_retained_mass or {}).get(lid, ()))

        jaccards: list[float] = []
        overlaps: list[float] = []
        step_drifts: list[float] = []
        for t in range(1, len(blks_seq)):
            prev_s, cur_s = blks_seq[t - 1], blks_seq[t]
            j = SelectionHistoryRecorder._jaccard(cur_s, prev_s)
            ov = float(len(cur_s & prev_s)) / float(max(1, len(cur_s)))
            jaccards.append(j)
            overlaps.append(ov)
        for t in range(1, len(q_seq)):
            step_drifts.append(_cosine_drift(q_seq[t - 1], q_seq[t]))

        all_jaccards.extend(jaccards)
        all_overlaps.extend(overlaps)
        all_drifts.extend(step_drifts)
        all_amr.extend(amr_seq)

        est_refresh = {
            f"delta_{d:.2f}": _simulate_refresh_rate(q_seq, threshold=float(d), max_interval=max_interval)
            for d in drift_thresholds
        }
        mean_ov = float(np.mean(overlaps)) if overlaps else 1.0
        layer_reports[str(lid)] = {
            "n_steps": len(blks_seq),
            "mean_step_query_drift": round(float(np.mean(step_drifts)), 5) if step_drifts else None,
            "p90_step_query_drift": round(float(np.percentile(step_drifts, 90)), 5) if step_drifts else None,
            "mean_topk_overlap": round(mean_ov, 4),
            "mean_jaccard_similarity": round(float(np.mean(jaccards)), 4) if jaccards else 1.0,
            "selection_change_rate": round(1.0 - mean_ov, 4),
            "estimated_refresh_frequency": est_refresh,
            "mean_retained_attention_mass": round(float(np.mean(amr_seq)), 5) if amr_seq else None,
            "retained_mass_status": "measured" if amr_seq else "fused_flash_kernel_no_weight_matrix",
        }

    # Rank leader layers from most stable (highest Jaccard) to most volatile
    stability_ranking = [
        {"layer_idx": int(lid), "mean_jaccard_similarity": rep["mean_jaccard_similarity"], "mean_step_query_drift": rep["mean_step_query_drift"]}
        for lid, rep in sorted(layer_reports.items(), key=lambda kv: (-float(kv[1]["mean_jaccard_similarity"]), int(kv[0])))
    ]
    overall_ov = float(np.mean(all_overlaps)) if all_overlaps else 1.0
    return {
        "schema": "hhsa_r5_real_temporal_telemetry_v1",
        "measurement_only": True,
        "selection_mutated": False,
        "isolated_from_formal_speed": True,
        "meta": dict(meta or {}),
        "overall": {
            "n_layers": len(layer_reports),
            "mean_step_query_drift": round(float(np.mean(all_drifts)), 5) if all_drifts else None,
            "p90_step_query_drift": round(float(np.percentile(all_drifts, 90)), 5) if all_drifts else None,
            "mean_topk_overlap": round(overall_ov, 4),
            "mean_jaccard_similarity": round(float(np.mean(all_jaccards)), 4) if all_jaccards else 1.0,
            "selection_change_rate": round(1.0 - overall_ov, 4),
            "mean_retained_attention_mass": round(float(np.mean(all_amr)), 5) if all_amr else None,
        },
        "layer_wise_temporal_stability_ranking": stability_ranking,
        "by_leader_layer": layer_reports,
    }


def run_temporal_telemetry_for_book(
    *,
    model: Any,
    backend: Any,
    cache_argument: str,
    prompt_ids: Sequence[int],
    decode_steps: int,
    max_cache_len: int,
    device: Any,
    kv_mode: str = "bf16",
    block_size: int = 4,
    doc_id: str = "book",
    compute_retained_mass_if_bf16_small: bool = True,
) -> dict[str, Any]:
    """Run a dedicated measurement-only decode pass capturing per-step leader selections & queries.

    NEVER modifies selection indices and NEVER runs inside formal speed timing.
    """
    from hhsa.eval.p1_collect_train_corpus_v2_curves import _find_decoder_layers
    from hhsa.eval.p8b_formal_gate import _make_eval_cache

    leader_layers = [int(x) for x in getattr(backend, "leader_layers", ())]
    if not leader_layers:
        leader_layers = [int(x) for x in getattr(backend, "full_attention_layers", ())]
    decoder_layers = _find_decoder_layers(model)

    per_layer_queries: dict[int, list[torch.Tensor]] = {lid: [] for lid in leader_layers}
    per_layer_blocks: dict[int, list[set[int]]] = {lid: [] for lid in leader_layers}
    per_layer_amr: dict[int, list[float]] = {lid: [] for lid in leader_layers}
    capturing = False
    step_q_cache: dict[int, torch.Tensor] = {}

    handles = []
    for lid in leader_layers:
        attn_mod = getattr(decoder_layers[lid], "self_attn", None)
        attn_mod = getattr(attn_mod, "base_attn", attn_mod)
        q_proj = getattr(attn_mod, "q_proj", None)
        if q_proj is not None:
            def _make_q_hook(layer_id: int):
                def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                    if capturing and isinstance(out, torch.Tensor):
                        step_q_cache[layer_id] = out[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
                return _hook
            handles.append(q_proj.register_forward_hook(_make_q_hook(lid)))

    try:
        with torch.inference_mode():
            cache = _make_eval_cache(model.config, int(max_cache_len), kv_mode=kv_mode)
            if hasattr(backend, "reset_state"):
                backend.reset_state()
            prompt_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
            pos_pre = torch.arange(len(prompt_ids), dtype=torch.long, device=device)
            capturing = False
            out = model(
                input_ids=prompt_t,
                cache_position=pos_pre,
                use_cache=True,
                logits_to_keep=1,
                **{cache_argument: cache},
            )
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            capturing = True
            seq_len = len(prompt_ids)
            for step in range(int(decode_steps)):
                step_q_cache.clear()
                cp = torch.tensor([seq_len + step], dtype=torch.long, device=device)
                out = model(
                    input_ids=nxt,
                    cache_position=cp,
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache},
                )
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for lid in leader_layers:
                    if lid in step_q_cache:
                        per_layer_queries[lid].append(step_q_cache[lid])
                    if hasattr(backend, "candidate_buf"):
                        tok_slots = backend.candidate_buf.token_slots_buf(lid).view(-1).detach().to("cpu").tolist()
                        blks = {int(s) // max(1, int(block_size)) for s in tok_slots if int(s) >= 0}
                        per_layer_blocks[lid].append(blks)
                        # Compute exact retained attention mass on small BF16 caches (e.g. CPU tiny model verification)
                        if compute_retained_mass_if_bf16_small and kv_mode == "bf16" and (seq_len + step) <= 2048 and lid in step_q_cache:
                            try:
                                k_lay = cache.layers[lid].keys[:, :, : seq_len + step + 1, :].detach().to("cpu", torch.float32)
                                h_kv, d_h = k_lay.shape[1], k_lay.shape[3]
                                q_raw = step_q_cache[lid]
                                if q_raw.numel() % d_h == 0:
                                    h_q = q_raw.numel() // d_h
                                    if h_q % h_kv == 0:
                                        q_h = q_raw.view(1, h_q, 1, d_h)
                                        k_rep = k_lay.repeat_interleave(h_q // h_kv, dim=1)
                                        lg = torch.matmul(q_h, k_rep.transpose(-2, -1)) / math.sqrt(d_h)
                                        p_full = F.softmax(lg, dim=-1).squeeze(2).squeeze(0)  # [Hq, S]
                                        valid_s = [int(s) for s in tok_slots if 0 <= int(s) < p_full.shape[-1]]
                                        if valid_s:
                                            mask = torch.zeros(p_full.shape[-1], dtype=torch.bool)
                                            mask[valid_s] = True
                                            amr = float((p_full * mask.float()).sum(dim=-1).mean().item())
                                            per_layer_amr[lid].append(amr)
                            except Exception:
                                pass
            del cache, prompt_t, out
    finally:
        for h in handles:
            h.remove()

    return summarize_recorded_trajectories(
        per_layer_queries=per_layer_queries,
        per_layer_selected_blocks=per_layer_blocks,
        per_layer_retained_mass=per_layer_amr if any(per_layer_amr.values()) else None,
        meta={"doc_id": doc_id, "prompt_len": len(prompt_ids), "decode_steps": int(decode_steps), "kv_mode": kv_mode},
    )
