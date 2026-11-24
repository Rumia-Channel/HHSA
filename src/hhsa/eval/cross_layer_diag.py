"""Phase 1 cross-layer candidate sharing diagnostics (static dense vs dynamic sparse)."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig, build_oracle_selection_mask
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.utils.device import empty_cache, get_device, get_environment_info, set_seed, synchronize
from hhsa.utils.run_log import make_run_record, save_json, save_run_manifest


@torch.no_grad()
def compute_cross_layer_pair_metrics(
    *,
    s_src: torch.BoolTensor,
    s_tgt: torch.BoolTensor,
    c_src: torch.BoolTensor,
    a_tgt: torch.Tensor,
    eligible_mask: torch.BoolTensor,
) -> dict[str, torch.Tensor]:
    """Compute per-query Jaccard, Candidate Recall, and Attention Mass Recall on eligible queries."""
    s_src_e = s_src[eligible_mask]
    s_tgt_e = s_tgt[eligible_mask]
    c_src_e = c_src[eligible_mask]
    a_tgt_e = a_tgt[eligible_mask]

    inter_s = (s_src_e & s_tgt_e).sum(dim=-1).float()
    union_s = (s_src_e | s_tgt_e).sum(dim=-1).clamp_min(1).float()
    jaccard = inter_s / union_s

    inter_c = (c_src_e & s_tgt_e).sum(dim=-1).float()
    denom_s = s_tgt_e.sum(dim=-1).clamp_min(1).float()
    cand_recall = inter_c / denom_s

    mass_recall = (a_tgt_e * c_src_e.to(a_tgt_e.dtype)).sum(dim=-1)
    return {
        "jaccard": jaccard,
        "candidate_recall": cand_recall,
        "mass_recall": mass_recall,
    }


def summarize_metric_samples(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p05": None, "median": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "p05": float(np.percentile(arr, 5)),
        "median": float(np.median(arr)),
    }


def _select_stratified(docs: list[dict[str, Any]], per_domain: int, min_len: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for dom in ("en", "ja", "code"):
        cands = [d for d in docs if d["domain"] == dom and int(d["token_count"]) >= min_len]
        out.extend(cands[:per_domain])
    return out


@torch.no_grad()
def run_cross_layer_diagnostics(
    *,
    config_path: Path,
    out_dir: Path,
    adopted_token_budget: int,
    adopted_block_size: int,
    adopted_sparse_layers: list[int] | None,
    prefer_device: str | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seeds"][0]))
    device = get_device(prefer_device)
    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    diag_cfg = cfg["cross_layer_diag"]
    safety = cfg.get("gpu_safety", {})
    cooldown_s = float(safety.get("inter_doc_cooldown_ms", 100)) / 1000.0
    chunk_map = {int(k): int(v) for k, v in safety.get("chunk_sizes", {}).items()}

    distances = [int(d) for d in diag_cfg["distances"]]
    max_dist = max(distances)
    mults = [int(m) for m in diag_cfg["candidate_multipliers"]]

    corpus_dir = Path(cfg["corpus"]["dir"])
    dev_docs = load_corpus_split(corpus_dir, "dev")

    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_repo, revision=model_rev, dtype=dtype, attn_implementation="eager"
    ).to(device)
    model.eval()
    num_layers = int(model.config.num_hidden_layers)

    sparse_set = frozenset(adopted_sparse_layers) if adopted_sparse_layers is not None else None
    modes: list[tuple[str, OracleConfig]] = [
        (
            "static_dense_observation",
            OracleConfig(mode="dense", token_budget=adopted_token_budget, block_size=1),
        ),
        (
            "dynamic_sparse_observation",
            OracleConfig(
                mode="block_oracle_sum" if adopted_block_size > 1 else "token_oracle",
                token_budget=adopted_token_budget,
                block_size=adopted_block_size,
                sparse_layers=sparse_set,
                seed=int(cfg["seeds"][0]),
            ),
        ),
    ]

    results: dict[str, Any] = {
        "model_repo": model_repo,
        "model_revision": model_rev,
        "adopted_token_budget": adopted_token_budget,
        "adopted_block_size": adopted_block_size,
        "adopted_sparse_layers": adopted_sparse_layers,
        "distances": distances,
        "candidate_multipliers": mults,
        "observations": {},
    }

    configs_to_run = [
        (2048, int(diag_cfg["docs_per_domain_2048"]), int(diag_cfg["query_stride_2048"])),
        (4096, int(diag_cfg["docs_per_domain_4096"]), int(diag_cfg["query_stride_4096"])),
    ]

    for obs_name, oracle_cfg in modes:
        obs_by_len: dict[str, Any] = {}
        for seq_len, per_dom, q_stride in configs_to_run:
            docs = _select_stratified(dev_docs, per_dom, seq_len)
            if not docs:
                continue
            q_chunk = chunk_map.get(seq_len, 64)

            # Aggregators keyed by (dist, mult) -> lists of floats & quartile buckets & layer pairs
            agg: dict[tuple[int, int], dict[str, list[float]]] = {
                (d, mult): {"jaccard": [], "candidate_recall": [], "mass_recall": []}
                for d in distances
                for mult in mults
            }
            quartiles: dict[tuple[int, int, str], dict[str, list[float]]] = {
                (d, mult, f"Q{qi}"): {"jaccard": [], "candidate_recall": [], "mass_recall": []}
                for d in distances
                for mult in mults
                for qi in range(1, 5)
            }
            pair_agg: dict[tuple[int, int, int, int], dict[str, list[float]]] = {}

            for doc_idx, doc in enumerate(docs):
                ids = tokenizer.encode(doc["text"], add_special_tokens=False)[:seq_len]
                cur_seq_len = len(ids)
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)

                # Rolling CPU cache per layer: layer_idx -> dict of chunks assembled on layer completion
                buf_a: dict[int, list[torch.Tensor]] = {}
                buf_qpos: dict[int, list[torch.Tensor]] = {}
                buf_mask: dict[int, list[torch.Tensor]] = {}
                kpos_ref: list[torch.Tensor] = []

                # Precomputed masks in rolling window [m - max_dist .. m]
                win_s: dict[int, torch.BoolTensor] = {}
                win_c: dict[tuple[int, int], torch.BoolTensor] = {}

                def _hook(
                    layer_idx: int,
                    q_pos_c: torch.Tensor,
                    k_pos: torch.Tensor,
                    teacher_a: torch.Tensor,
                    eff_mask_c: torch.Tensor,
                    _sel_mask_c: torch.Tensor,
                    _doc_len: int = cur_seq_len,
                ) -> None:
                    q_cpu = q_pos_c.detach().cpu()[0]  # [Tq_c]
                    if q_stride > 1:
                        keep = (q_cpu % q_stride) == 0
                        if not keep.any():
                            return
                        q_cpu = q_cpu[keep]
                        a_cpu = teacher_a.detach().cpu()[0][keep]
                        m_cpu = eff_mask_c.detach().cpu()[0][keep]
                    else:
                        a_cpu = teacher_a.detach().cpu()[0]
                        m_cpu = eff_mask_c.detach().cpu()[0]

                    if not kpos_ref:
                        kpos_ref.append(k_pos.detach().cpu()[0])

                    buf_a.setdefault(layer_idx, []).append(a_cpu)
                    buf_qpos.setdefault(layer_idx, []).append(q_cpu)
                    buf_mask.setdefault(layer_idx, []).append(m_cpu)

                    # Finalize layer when all doc tokens have arrived
                    total_seen = sum(t.shape[0] for t in buf_qpos[layer_idx])
                    expected_rows = (_doc_len + q_stride - 1) // q_stride if q_stride > 1 else _doc_len
                    if total_seen < expected_rows:
                        return

                    a_full = torch.cat(buf_a.pop(layer_idx), dim=0)  # [M, Tk]
                    q_full = torch.cat(buf_qpos.pop(layer_idx), dim=0)  # [M]
                    m_full = torch.cat(buf_mask.pop(layer_idx), dim=0)  # [M, Tk]
                    kp_full = kpos_ref[0]  # [Tk]

                    num_valid = m_full.sum(dim=-1)
                    elig = num_valid >= adopted_token_budget

                    s_cur = build_oracle_selection_mask(
                        a_full.unsqueeze(0),
                        q_full.unsqueeze(0),
                        kp_full.unsqueeze(0),
                        m_full.unsqueeze(0),
                        OracleConfig("token_oracle", token_budget=adopted_token_budget, block_size=1),
                        layer_idx,
                    )[0]
                    win_s[layer_idx] = s_cur

                    for mult in mults:
                        cand_b = min(mult * adopted_token_budget, seq_len)
                        c_cur = build_oracle_selection_mask(
                            a_full.unsqueeze(0),
                            q_full.unsqueeze(0),
                            kp_full.unsqueeze(0),
                            m_full.unsqueeze(0),
                            OracleConfig(
                                "block_oracle_sum" if adopted_block_size > 1 else "token_oracle",
                                token_budget=cand_b,
                                block_size=adopted_block_size,
                            ),
                            layer_idx,
                        )[0]
                        win_c[(layer_idx, mult)] = c_cur

                    # Compare against earlier layers l = layer_idx - d
                    if elig.any():
                        q_elig = q_full[elig]
                        q_bins = torch.clamp((q_elig * 4) // seq_len, 0, 3)
                        for d in distances:
                            src_l = layer_idx - d
                            if src_l < 0 or src_l not in win_s:
                                continue
                            s_src = win_s[src_l]
                            for mult in mults:
                                c_src = win_c[(src_l, mult)]
                                res_m = compute_cross_layer_pair_metrics(
                                    s_src=s_src,
                                    s_tgt=s_cur,
                                    c_src=c_src,
                                    a_tgt=a_full,
                                    eligible_mask=elig,
                                )
                                for metric_name, vec in res_m.items():
                                    vals = vec.tolist()
                                    agg[(d, mult)][metric_name].extend(vals)
                                    pair_agg.setdefault(
                                        (d, mult, src_l, layer_idx),
                                        {"jaccard": [], "candidate_recall": [], "mass_recall": []},
                                    )[metric_name].extend(vals)
                                    for qi in range(4):
                                        q_sel = q_bins == qi
                                        if q_sel.any():
                                            quartiles[(d, mult, f"Q{qi + 1}")][metric_name].extend(
                                                vec[q_sel].tolist()
                                            )

                    # Drop layers older than max_dist
                    evict_l = layer_idx - max_dist
                    if evict_l >= 0:
                        win_s.pop(evict_l, None)
                        for mult in mults:
                            win_c.pop((evict_l, mult), None)

                backend = OracleAttentionBackend(oracle_cfg, teacher_hook=_hook)
                adapter = Qwen3Adapter(query_chunk_size=q_chunk, attention_backend=backend)
                adapter.install(model)
                _ = model(input_ids=input_ids, use_cache=False)
                synchronize(device)
                adapter.uninstall(model)
                print(
                    f"[CrossLayer {obs_name} N={seq_len}] {doc_idx + 1}/{len(docs)} ({doc['doc_id']})",
                    flush=True,
                )
                if cooldown_s > 0:
                    time.sleep(cooldown_s)

            # Summarize this (obs_name, seq_len)
            summary_grid: dict[str, Any] = {}
            for d in distances:
                d_key = f"d{d}"
                summary_grid[d_key] = {}
                for mult in mults:
                    c_tokens = min(mult * adopted_token_budget, seq_len)
                    c_key = f"C_{mult}K_{c_tokens}"
                    bucket = agg[(d, mult)]
                    q_summary = {
                        f"Q{qi}": {
                            m_name: summarize_metric_samples(quartiles[(d, mult, f"Q{qi}")][m_name])
                            for m_name in ("jaccard", "candidate_recall", "mass_recall")
                        }
                        for qi in range(1, 5)
                    }
                    # Per-layer summary (mean & p05 per src->tgt pair)
                    per_pair: dict[str, Any] = {}
                    for l_idx in range(num_layers - d):
                        m_idx = l_idx + d
                        p_bucket = pair_agg.get((d, mult, l_idx, m_idx))
                        if p_bucket:
                            per_pair[f"L{l_idx:02d}->L{m_idx:02d}"] = {
                                "jaccard_mean": summarize_metric_samples(p_bucket["jaccard"])["mean"],
                                "candidate_recall_mean": summarize_metric_samples(p_bucket["candidate_recall"])["mean"],
                                "candidate_recall_p05": summarize_metric_samples(p_bucket["candidate_recall"])["p05"],
                                "mass_recall_mean": summarize_metric_samples(p_bucket["mass_recall"])["mean"],
                                "mass_recall_p05": summarize_metric_samples(p_bucket["mass_recall"])["p05"],
                            }

                    summary_grid[d_key][c_key] = {
                        "distance": d,
                        "multiplier": mult,
                        "candidate_budget": c_tokens,
                        "jaccard": summarize_metric_samples(bucket["jaccard"]),
                        "candidate_recall": summarize_metric_samples(bucket["candidate_recall"]),
                        "mass_recall": summarize_metric_samples(bucket["mass_recall"]),
                        "by_position_quartile": q_summary,
                        "by_layer_pair": per_pair,
                    }

            obs_by_len[str(seq_len)] = {
                "seq_len": seq_len,
                "num_docs": len(docs),
                "doc_ids": [d["doc_id"] for d in docs],
                "query_stride": q_stride,
                "grid": summary_grid,
            }
        results["observations"][obs_name] = obs_by_len

    out_json = out_dir / "cross_layer_diag.json"
    save_json(out_json, results)

    # Save Section 15 manifest for cross-layer diagnostics
    env_info = get_environment_info(device)
    grid_2k_dyn = (
        results["observations"]
        .get("dynamic_sparse_observation", {})
        .get("2048", {})
        .get("grid", {})
        .get("d1", {})
    )
    c4k_key = f"C_4K_{min(4 * adopted_token_budget, 2048)}"
    c4k_stats = grid_2k_dyn.get(c4k_key, {})
    manifest = make_run_record(
        run_id="phase1_cross_layer_diag",
        phase=1,
        parent_run="phase0_baseline_qwen3_0.6b",
        status="passed",
        seed=int(cfg["seeds"][0]),
        environment=env_info,
        model_sha=model_rev,
        tokenizer_sha=model_rev,
        dataset_sha=cfg["corpus"]["dataset_sha"],
        config={
            "dtype": "bf16" if device.type in ("xpu", "cuda") else "fp32",
            "sequence_length": 2048,
            "block_size": adopted_block_size,
            "token_budget": adopted_token_budget,
            "candidate_budget": min(4 * adopted_token_budget, 2048),
            "group_size": 2,
            "sparse_layers": adopted_sparse_layers if adopted_sparse_layers is not None else list(range(num_layers)),
            "kv_mode": "independent",
            "train_tokens": 0,
        },
        metrics={
            "nll": None,
            "ppl": None,
            "retrieval_em": None,
            "mass_recall": (c4k_stats.get("mass_recall") or {}).get("mean"),
            "candidate_recall": (c4k_stats.get("candidate_recall") or {}).get("mean"),
            "prefill_ms": None,
            "decode_ms_per_token": None,
            "peak_vram_bytes": None,
            "kv_bytes_per_token": None,
        },
        artifact_paths=[str(out_json.as_posix())],
        command="uv run python -m hhsa.eval.cross_layer_diag",
        notes="Static dense and dynamic sparse cross-layer diagnostics saved across d=1,2,4,7 and C=2K..16K.",
    )
    save_run_manifest(out_dir, manifest, "manifest_cross_layer_diag.yaml")

    del model
    gc.collect()
    empty_cache(device)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 cross-layer candidate sharing diagnostics.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase1_oracle"))
    parser.add_argument("--token-budget", type=int, required=True)
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--sparse-layers", type=str, default=None, help="Comma-separated layer indices, or omit for all.")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    layers = (
        None
        if (args.sparse_layers is None or args.sparse_layers.strip().lower() == "all")
        else [int(x.strip()) for x in args.sparse_layers.split(",") if x.strip()]
    )
    run_cross_layer_diagnostics(
        config_path=args.config,
        out_dir=args.out_dir,
        adopted_token_budget=args.token_budget,
        adopted_block_size=args.block_size,
        adopted_sparse_layers=layers,
        prefer_device=args.device,
    )


if __name__ == "__main__":
    main()
