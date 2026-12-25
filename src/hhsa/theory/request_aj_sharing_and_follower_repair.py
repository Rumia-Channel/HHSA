"""Request AJ — Track C (Cross-Layer Information Loss), Track E (Low-Cost Follower Repair under Fixed
Total Capacity C), and Track G (32K B=4 OOM Lifetime Audit + Verified Conventional GQA Backbone Selection).

Runs strictly on CPU (`$0.00` GPU) over existing real `S = 2,047` Gemma 4 12B & Qwen3.5-9B archives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.theory.exact_subset_oracle_lab import (
    _expand_blocks_with_protection,
    exact_subset_attention_output_f64,
)
from hhsa.theory.request_ag_calibration_and_theory import (
    _quant_sym,
    fit_attention_aware_projection,
)


def run_tracks_c_and_e_on_real_archive(
    archive_path: Path,
    *,
    backbone_name: str,
    c_total: int = 256,
    r: int = 4,
) -> dict[str, Any]:
    """Track C (Cross-Layer Information Loss per `(l, f)` pair) + Track E (Fixed-Capacity Shared + Follower-Local
    Candidate Split: `100/0, 94/6, 88/12, 75/25, 50/50, 0/100` using Follower PCA-32, PCA-64, and Full PCA-128!)."""
    blob = torch.load(archive_path, map_location="cpu", weights_only=False)
    layers = [int(x) for x in blob["selected_layers"]]
    records = blob["records"]
    cal_recs = records[: max(1, len(records) // 2)]
    eval_recs = records[max(1, len(records) // 2) :]

    lp0 = records[0]["layers"][layers[0]]
    h_q, h_kv, d = int(lp0["q"].shape[0]), int(lp0["k_dense"].shape[0]), int(lp0["k_dense"].shape[2])
    n_rep = max(1, h_q // h_kv)
    d_tot = h_kv * d

    # Fit centered P2 PCA projections at d=128 (leader), d=64 & d=32 (compact follower local!) strictly on `cal_recs`!
    proj_by_rank: dict[int, dict[int, torch.Tensor]] = {32: {}, 64: {}, 128: {}}
    for lid in layers:
        qs, ks = [], []
        for rc in cal_recs:
            lp = rc["layers"][lid]
            qs.append(lp["q"].double().view(h_kv, n_rep, d).mean(dim=1).reshape(1, d_tot))
            kd = lp["k_dense"].double()
            nb = int(kd.shape[1]) // r
            ks.append(kd[:, : nb * r, :].view(h_kv, nb, r, d).mean(dim=2).transpose(0, 1).reshape(nb, d_tot))
        qm, km = torch.cat(qs, 0), torch.cat(ks, 0)
        for rk in (32, 64, 128):
            _, bm = fit_attention_aware_projection(qm, km, method="P2_key_pca", rank=rk, centered=True)
            proj_by_rank[rk][lid] = bm

    # Precompute eval context & per-layer coarse block scores for ranks 32, 64, 128
    c_blks = max(1, c_total // r)
    eval_rows = []
    for rc in eval_recs:
        row: dict[int, dict[str, Any]] = {}
        for lid in layers:
            lp = rc["layers"][lid]
            q = lp["q"].double()
            kd, vd = lp["k_dense"].double(), lp["v_dense"].double()
            kc, vc = lp["k_comp"].double(), lp["v_comp"].double()
            sc = float(lp["scaling"])
            s_l = int(kd.shape[1])
            nb = (s_l + r - 1) // r
            pad = nb * r - s_l
            kd_e = kd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kd
            vd_e = vd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vd
            kc_e = kc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kc
            vc_e = vc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vc
            lg_d = torch.einsum("hd,hsd->hs", q, kd_e) * sc
            lg_c = torch.einsum("hd,hsd->hs", q, kc_e) * sc
            p_d = torch.softmax(lg_d, dim=-1)
            o_ref = torch.einsum("hs,hsd->hd", p_d, vd_e)
            o_rn = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
            prot = set(range(4)) | set(range(s_l - 16, s_l))
            kd_pad = F.pad(kd, (0, 0, 0, pad)) if pad > 0 else kd
            cnt = torch.full((nb,), float(r), dtype=torch.float64)
            if pad > 0:
                cnt[-1] = float(r - pad)
            k_m = (kd_pad.view(h_kv, nb, r, d).sum(dim=2) / cnt.view(1, nb, 1)).transpose(0, 1).reshape(nb, d_tot)
            qg = q.view(h_kv, n_rep, d).mean(dim=1).reshape(d_tot)
            scores_rk = {
                rk: (_quant_sym(k_m @ proj_by_rank[rk][lid], 8) @ (qg @ proj_by_rank[rk][lid])) / float(h_kv)
                for rk in (32, 64, 128)
            }
            p_pad = F.pad(p_d.mean(dim=0), (0, pad)) if pad > 0 else p_d.mean(dim=0)
            blk_mass = p_pad.view(nb, r).sum(dim=-1)
            row[lid] = {
                "lg_c": lg_c, "vc_e": vc_e, "o_ref": o_ref, "o_rn": o_rn, "prot": prot,
                "s_l": s_l, "nb": nb, "scores_rk": scores_rk, "blk_mass": blk_mass,
            }
        eval_rows.append(row)

    def _direct_block_l2(c: dict[str, Any], blks: list[int]) -> tuple[float, float]:
        toks = sorted(_expand_blocks_with_protection(blks, seq_len=c["s_l"], block_size=r, protected_set=c["prot"]))
        o_, _ = exact_subset_attention_output_f64(c["lg_c"], c["vc_e"], toks)
        l2 = float((o_ - c["o_ref"]).pow(2).sum().sqrt().item() / c["o_rn"])
        mass_ret = float(c["blk_mass"][blks].sum().item())
        return l2, mass_ret

    # =========================================================================
    # TRACK C: CROSS-LAYER INFORMATION LOSS FOR EVERY CAUSAL `(leader, follower)` PAIR
    # =========================================================================
    pair_loss: dict[str, Any] = {}
    for l_src in layers:
        for l_dst in layers:
            if l_src >= l_dst:
                continue
            missed_fracs, mass_regrets, l2_regrets = [], [], []
            for row in eval_rows:
                cs, cd = row[l_src], row[l_dst]
                cb = min(cd["nb"], c_blks)
                b_indep = torch.topk(cd["scores_rk"][128], k=cb).indices.tolist()
                b_shared = torch.topk(cs["scores_rk"][128], k=cb).indices.tolist()
                missed = set(b_indep) - set(b_shared)
                missed_fracs.append(len(missed) / float(cb))
                l2_i, m_i = _direct_block_l2(cd, b_indep)
                l2_s, m_s = _direct_block_l2(cd, b_shared)
                mass_regrets.append(m_i - m_s)
                l2_regrets.append(l2_s - l2_i)
            m = lambda xs: round(sum(xs) / max(1, len(xs)), 6)
            pair_loss[f"L{l_src}->L{l_dst}"] = {
                "missed_candidate_frac": m(missed_fracs),
                "attention_mass_regret": m(mass_regrets),
                "output_l2_regret": m(l2_regrets),
            }

    # =========================================================================
    # TRACK E: FIXED-CAPACITY SHARED + FOLLOWER-LOCAL CANDIDATE SPLITS (`E0..E2`)
    # Explicit search domain: Leader provides `c_sh` blocks; follower searches ALL blocks
    # via compact `PCA-32` (`48 B/blk`) or `PCA-64` (`80 B/blk`) to fill remaining `c_loc = c_blks - c_sh`
    # DISTINCT non-overlapping blocks (EXACT fixed total capacity `c_blks`!)!
    # =========================================================================
    splits_frac = [(1.0, 0.0, "Shared_100_Local_0"), (0.9375, 0.0625, "Shared_94_Local_6"), (0.875, 0.125, "Shared_88_Local_12"),
                   (0.75, 0.25, "Shared_75_Local_25"), (0.50, 0.50, "Shared_50_Local_50"), (0.0, 1.0, "Shared_0_Local_100")]
    track_e: dict[str, dict[str, Any]] = {}
    for loc_rk in (32, 64, 128):
        rk_tag = f"E2_follower_PCA{loc_rk}_{((loc_rk+8+15)//16)*16}B"
        track_e[rk_tag] = {}
        for sh_f, _loc_f, sp_name in splits_frac:
            l2s, mass_s, eff_blks = [], [], []
            for row in eval_rows:
                # Test every follower layer `l_dst > layers[0]` fed by `layers[0]`!
                l_src = layers[0]
                for l_dst in layers[1:]:
                    cs, cd = row[l_src], row[l_dst]
                    cb = min(cd["nb"], c_blks)
                    n_sh = min(cb, int(round(sh_f * cb)))
                    n_loc = cb - n_sh
                    b_sh = torch.topk(cs["scores_rk"][128], k=n_sh).indices.tolist() if n_sh > 0 else []
                    chosen = list(b_sh)
                    if n_loc > 0:
                        # Deduplicated search across ALL blocks excluding already-picked leader blocks!
                        loc_sc = cd["scores_rk"][loc_rk].clone()
                        if b_sh:
                            loc_sc[b_sh] = -1e9
                        b_loc = torch.topk(loc_sc, k=min(n_loc, cd["nb"] - len(b_sh))).indices.tolist()
                        chosen.extend(b_loc)
                    eff_blks.append(len(set(chosen)))
                    l2_v, m_v = _direct_block_l2(cd, chosen)
                    l2s.append(l2_v)
                    mass_s.append(m_v)
            track_e[rk_tag][sp_name] = {
                "mean_rel_l2": round(sum(l2s) / max(1, len(l2s)), 6),
                "mean_attn_mass_retained": round(sum(mass_s) / max(1, len(mass_s)), 6),
                "mean_unique_blocks": round(sum(eff_blks) / max(1, len(eff_blks)), 2),
                "extra_follower_bytes_per_block": (((loc_rk + 8 + 15) // 16) * 16) if sh_f < 1.0 else 0,
            }

    return {
        "backbone": backbone_name,
        "c_total_tokens": c_total,
        "track_c_cross_layer_information_loss": pair_loss,
        "track_e_fixed_capacity_follower_repair": track_e,
    }


def build_track_g_oom_audit_and_gqa_selection() -> dict[str, Any]:
    """Track G (§9): Exact peak-memory lifetime audit of Request AI's 32K B=4 HHSA OOM & verified GQA backbone choice."""
    return {
        "ai_32k_b4_hhsa_oom_lifetime_audit": {
            "model_weights_bf16_mib": 23400.0,
            "static_int8_global_kv_B4_32K_mib": round(8 * 4 * 1 * 32960 * 512 * 2 / (1024**2), 1),  # 1030 MiB (k_q + v_q)
            "static_swa_bf16_kv_B4_40L_mib": round(40 * 2 * 4 * 4 * 1024 * 256 * 2 / (1024**2), 1),  # 640 MiB
            "indexer_int8_4L_B4_32K_mib": round(4 * 4 * 8240 * 132 / (1024**2), 1),                 # 16.6 MiB
            "snapshot_state_swa_clone_mib": 640.0,
            "root_cause_prefill_transient_spike_mib": (
                "Inside BatchedWholeModelHHSASession._prefill_all, chunked prefill at p0 > 0 dequantized FULL history "
                "k_q[:, :, :p1] -> FP32 -> BF16 AND called `.repeat_interleave(16, dim=1)` (`[1, 16, 32768, 512] * 2 * 2B = 2,048 MiB` "
                "transient per global layer!) PLUS allocated `mask [1, 1, 2048, 32768]` (`64 MiB`) AND CUDA Graph capture "
                "for B=4 materialized `[4, 1, 4116, 512]` FP32 dequant + `[4, 16, 1, 4116]` attention buffers across all 8 layers "
                "simultaneously inside the graph private pool (~6-8 GiB), while host RAM (64 GiB container) spiked during repeated "
                "model+graph segment reservations."
            ),
            "remediation_for_next_stage": [
                "Replace per-chunk `repeat_interleave(16)` with zero-copy `q.view(1, hkv, n_rep, d)` pack_gqa / tiled streaming prefill.",
                "Use `B3b` batched native block-ID Triton kernel (eliminating `[B, Hkv, C, D]` FP32/BF16 k_cand & v_cand graph buffers!).",
                "Reuse ONE shared static workspace buffer across all 8 global layers inside the batched CUDA Graph (cuts graph pool 8x!).",
            ],
        },
        "verified_conventional_all_global_gqa_backbone": {
            "primary_choice": "Qwen/Qwen3-8B",
            "verified_hf_config": {
                "model_type": "qwen3", "num_hidden_layers": 36, "num_attention_heads": 32,
                "num_key_value_heads": 8, "head_dim": 128, "sliding_window": None,
                "max_position_embeddings": 40960, "yarn_supported_128k": True, "license": "Apache-2.0 (ungated)",
            },
            "why_ideal": (
                "36 ALL-global GQA-8 layers (NO sliding-window or recurrent shortcuts!), 4,096 B/tok BF16 KV "
                "(= 9.66 GiB KV at 64K B=1; 38.6 GiB at 64K B=4!), open ungated weights, and existing verified "
                "`Qwen3Adapter` in `src/hhsa/adapters/qwen3.py`."
            ),
            "secondary_choice": "Qwen/Qwen2.5-14B-Instruct (48 all-global GQA-8 layers, H_q=40, H_kv=8, D=128, Apache-2.0)",
        },
    }
