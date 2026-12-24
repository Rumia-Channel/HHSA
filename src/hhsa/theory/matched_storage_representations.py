"""Request AA Research Track F — Exact Total Physical Storage Matched Representation Laboratory.

Unlike payload-only comparisons, accounts for EVERY physical byte consumed per block:
  total_physical_bytes_per_block = align16(
      payload_bytes + scale_bytes + zero_point_bytes + metadata_bytes + aux_bytes
  )
plus explicit partial-block working state bytes per layer!

Compares all 7 Track F representations at EXACT EQUAL TOTAL ALIGNED PHYSICAL STORAGE
(default: `total_aligned_bytes_per_block == 80 B` and `144 B`) on arbitrary synthetic OR
captured real-model activations `(q, k, v)`:
  1. mean_pooling
  2. mean_plus_dispersion
  3. directional_extrema
  4. multi_rep_keys
  5. value_aware_summary
  6. query_conditioned_sketch
  7. hierarchical_summary (2-level r_coarse=16 parent + r_fine=4 child residual)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch

from hhsa.theory.exact_subset_oracle_lab import (
    compute_individual_loo_scores_f64,
    exact_subset_attention_output_f64,
)


def align_up(n_bytes: int, alignment: int = 16) -> int:
    return ((int(n_bytes) + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class PhysicalBlockStorageSpec:
    name: str
    num_vectors: int
    vec_dim: int
    bits_per_elem: int
    scale_bytes: int
    zero_point_bytes: int
    metadata_bytes: int
    aux_bytes_per_block: int
    partial_block_state_bytes_per_layer: int
    alignment_bytes: int = 16

    @property
    def payload_bytes(self) -> int:
        return (self.num_vectors * self.vec_dim * self.bits_per_elem + 7) // 8

    @property
    def raw_bytes_per_block(self) -> int:
        return self.payload_bytes + self.scale_bytes + self.zero_point_bytes + self.metadata_bytes + self.aux_bytes_per_block

    @property
    def aligned_total_bytes_per_block(self) -> int:
        return align_up(self.raw_bytes_per_block, self.alignment_bytes)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "payload_bytes": self.payload_bytes,
            "raw_bytes_per_block": self.raw_bytes_per_block,
            "aligned_total_bytes_per_block": self.aligned_total_bytes_per_block,
        }


def build_exact_matched_storage_specs(target_aligned_bytes: int = 80) -> dict[str, PhysicalBlockStorageSpec]:
    """Construct all 7 Track F representations with IDENTICAL aligned total physical bytes per block!

    For `target_aligned_bytes = 80` (5 x 16B cache lines):
      - 1-vector INT8 (`mean_pooling`): 76B payload + 2B fp16 scale + 2B meta = 80B aligned!
      - 2-vector INT8 (`mean+disp`, `extrema`, `multi_rep`, `value_aware`, `sketch`):
          2 x 36B = 72B payload + 4B fp16 scales + 2B zp + 2B meta = 80B aligned!
      - `hierarchical_summary` (r=4 child 60B + amortized 1/4 of 64B r=16 parent = 16B aux + 4B scales/meta = 80B aligned!)
    """
    if target_aligned_bytes < 48 or target_aligned_bytes % 16 != 0:
        raise ValueError("target_aligned_bytes must be a multiple of 16 >= 48.")
    d_one = target_aligned_bytes - 4         # 2B fp16 scale + 2B metadata
    d_two = (target_aligned_bytes - 8) // 2  # 4B scales + 2B zero-point/meta + 2B metadata
    aux_hier = 16                             # amortized 1/4 of 64B coarse r=16 parent summary
    d_hier = target_aligned_bytes - aux_hier - 4
    specs = {
        "mean_pooling": PhysicalBlockStorageSpec("mean_pooling", 1, d_one, 8, 2, 0, 2, 0, 4 * d_one),
        "mean_plus_dispersion": PhysicalBlockStorageSpec("mean_plus_dispersion", 2, d_two, 8, 4, 2, 2, 0, 8 * d_two),
        "directional_extrema": PhysicalBlockStorageSpec("directional_extrema", 2, d_two, 8, 4, 2, 2, 0, 8 * d_two),
        "multi_rep_keys": PhysicalBlockStorageSpec("multi_rep_keys", 2, d_two, 8, 4, 2, 2, 0, 8 * d_two),
        "value_aware_summary": PhysicalBlockStorageSpec("value_aware_summary", 2, d_two, 8, 4, 2, 2, 0, 8 * d_two),
        "query_conditioned_sketch": PhysicalBlockStorageSpec("query_conditioned_sketch", 2, d_two, 8, 4, 2, 2, 0, 8 * d_two),
        "hierarchical_summary": PhysicalBlockStorageSpec("hierarchical_summary", 1, d_hier, 8, 2, 0, 2, aux_hier, 4 * d_hier + 64),
    }
    for sp in specs.values():
        assert sp.aligned_total_bytes_per_block == target_aligned_bytes, f"Mismatch on {sp.name}: {sp.aligned_total_bytes_per_block} != {target_aligned_bytes}"
    return specs


def evaluate_matched_physical_storage_on_activations_f64(
    *,
    queries: Sequence[dict[str, torch.Tensor]],  # each: {"q": [H, D], "k": [H_kv, S, D], "v": [H_kv, S, D], "scaling": float}
    block_size: int = 4,
    k_budget: int = 16,
    target_aligned_bytes: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate all 7 representations at EXACT equal total aligned physical bytes/block on real or synthetic activations."""
    specs = build_exact_matched_storage_specs(target_aligned_bytes)
    d_in = int(queries[0]["q"].shape[-1])
    gen = torch.Generator().manual_seed(int(seed))

    # Build deterministic orthonormal projection matrices for each representation's exact matched dim!
    proj_cache: dict[int, torch.Tensor] = {}
    for sp in specs.values():
        dm = min(d_in, sp.vec_dim)
        if dm not in proj_cache:
            if dm == d_in:
                proj_cache[dm] = torch.eye(d_in, dtype=torch.float64)
            else:
                rm = torch.randn((d_in, dm), generator=gen, dtype=torch.float64)
                q_mat, _ = torch.linalg.qr(rm)
                proj_cache[dm] = q_mat  # [d_in, dm]

    def _q_int8(x: torch.Tensor) -> torch.Tensor:
        sc = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-9) / 127.0
        return torch.round(x / sc).clamp(-127, 127) * sc

    err_sum = {name: 0.0 for name in specs}
    mass_sum = {name: 0.0 for name in specs}
    recall_sum = {name: 0.0 for name in specs}

    for item in queries:
        q = item["q"].double()          # [H, D]
        k = item["k"].double()          # [H_kv, S, D]
        v = item["v"].double()          # [H_kv, S, D]
        sc_val = float(item.get("scaling", 1.0 / math.sqrt(d_in)))
        h, d = int(q.shape[0]), int(q.shape[1])
        h_kv, s, _ = k.shape
        n_rep = max(1, h // h_kv)
        k_exp = k.repeat_interleave(n_rep, dim=0) if n_rep > 1 else k
        v_exp = v.repeat_interleave(n_rep, dim=0) if n_rep > 1 else v

        logits = torch.einsum("hd,hsd->hs", q, k_exp) * sc_val
        probs = torch.softmax(logits, dim=-1)
        o_ref = torch.einsum("hs,hsd->hd", probs, v_exp)
        o_rn = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)

        n_blk = s // block_size
        k_blks = min(n_blk, max(1, k_budget // block_size))
        s_trim = n_blk * block_size
        loo_ref = compute_individual_loo_scores_f64(logits[:, :s_trim], v_exp[:, :s_trim, :], block_size=block_size)
        true_top = set(torch.topk(loo_ref, k=k_blks).indices.tolist())

        # Shared-head query prototype & KV0 slice (model-agnostic: averages across KV heads when H_kv > 1)
        q_bar = q.mean(dim=0)                                        # [D]
        k_blk_raw = k.mean(dim=0)[:s_trim].view(n_blk, block_size, d)  # [n_blk, r, D]
        v_blk_raw = v.mean(dim=0)[:s_trim].view(n_blk, block_size, d)

        for name, sp in specs.items():
            dm = min(d_in, sp.vec_dim)
            P = proj_cache[dm]
            qp = q_bar @ P                # [dm]
            kb = k_blk_raw @ P            # [n_blk, r, dm]
            if name == "mean_pooling":
                blk_sc = _q_int8(kb.mean(dim=1)) @ qp
            elif name == "mean_plus_dispersion":
                m_v = _q_int8(kb.mean(dim=1))
                s_v = _q_int8(kb.std(dim=1, unbiased=False))
                blk_sc = (m_v @ qp) + 0.5 * (s_v @ qp.abs())
            elif name == "directional_extrema":
                lo = _q_int8(kb.amin(dim=1))
                hi = _q_int8(kb.amax(dim=1))
                blk_sc = torch.maximum(lo * qp, hi * qp).sum(dim=-1)
            elif name == "multi_rep_keys":
                i1 = kb.norm(dim=-1).argmax(dim=-1)
                r1 = kb[torch.arange(n_blk), i1]
                i2 = (kb - r1.unsqueeze(1)).norm(dim=-1).argmax(dim=-1)
                r2 = kb[torch.arange(n_blk), i2]
                blk_sc = torch.maximum(_q_int8(r1) @ qp, _q_int8(r2) @ qp)
            elif name == "value_aware_summary":
                vn = v_blk_raw.norm(dim=-1)  # [n_blk, r]
                vw = vn / vn.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                kv = _q_int8((kb * vw.unsqueeze(-1)).sum(dim=1) * vn.mean(dim=-1, keepdim=True).log1p())
                blk_sc = 0.5 * (_q_int8(kb.mean(dim=1)) @ qp) + 0.5 * (kv @ qp)
            elif name == "query_conditioned_sketch":
                sk = torch.zeros((n_blk,), dtype=torch.float64)
                for bi in range(n_blk):
                    _u, sv, vt = torch.linalg.svd(kb[bi], full_matrices=False)
                    b2 = _q_int8(vt[:2] * sv[:2].unsqueeze(-1))
                    sk[bi] = (b2 @ qp).norm()
                blk_sc = sk
            else:  # hierarchical_summary (coarse parent r_p=4 blocks + fine child residual)
                m_child = _q_int8(kb.mean(dim=1))
                p_grp = max(1, n_blk // 4)
                if p_grp * 4 == n_blk:
                    m_par = _q_int8(kb.view(p_grp, 4 * block_size, dm).mean(dim=1)).repeat_interleave(4, dim=0)
                else:
                    m_par = m_child
                blk_sc = 0.7 * (m_child @ qp) + 0.3 * (m_par @ qp)

            sel_b = sorted(torch.topk(blk_sc, k=k_blks).indices.tolist())
            sel_t = [b * block_size + t for b in sel_b for t in range(block_size)]
            o_s, m_s = exact_subset_attention_output_f64(logits, v_exp, sel_t)
            err_sum[name] += float((o_s - o_ref).pow(2).sum().sqrt().item() / o_rn)
            mass_sum[name] += float(m_s.mean().item())
            recall_sum[name] += len(set(sel_b) & true_top) / float(k_blks)

    n_q = max(1, len(queries))
    out_reps = {}
    for name, sp in specs.items():
        out_reps[name] = {
            "storage_spec": sp.to_dict(),
            "mean_output_rel_l2": round(err_sum[name] / n_q, 6),
            "mean_retained_mass": round(mass_sum[name] / n_q, 6),
            "mean_block_loo_topk_recall": round(recall_sum[name] / n_q, 4),
        }
    return {
        "schema": "hhsa_track_f_exact_matched_storage_v1",
        "target_aligned_bytes_per_block": target_aligned_bytes,
        "num_queries": n_q,
        "block_size": block_size,
        "k_budget": k_budget,
        "representations": out_reps,
    }
