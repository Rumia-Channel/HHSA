"""Request AL Tracks E & F — Independent Hippocampal Token Retention (HTR) Reference Implementation,
Bounded Metadata Pool, Exact Fixed-Capacity Merger (`H0..H16`), and Exact Metrics (`ER/MER/PUC/DL/NMG`).

100% independent clean-room implementation (zero third-party code copied; respects MITNC-1.0 boundaries).
Strictly enforces:
  - Bounded metadata (`16 B/block` theoretical struct + separate actual PyTorch tensor byte accounting).
  - ZERO full-KV duplication (protects lightweight block-ID routing metadata ONLY).
  - Exact fixed effective candidate capacity (mandatory sinks/recent reserved first, exact deduplication,
    automatic backfill from ordinary candidates so unique count ALWAYS equals budget!).
  - Strict causality (`block_id <= self_blk`), zero future leakage, deterministic tie-breaking (larger `pos` wins!).
  - Exact `None` (`null`) reporting whenever any metric denominator (`|E|`, `|E - B|`, `|P|`) is zero!
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass
class BoundedRetentionPool:
    """Static-address bounded HTR metadata pool (`P` slots, 16 B/slot raw metadata)."""

    capacity: int
    device: torch.device
    block_id: torch.Tensor       # [P] int32 (4 B; -1 = empty)
    novelty: torch.Tensor        # [P] float16 (2 B)
    retention: torch.Tensor      # [P] float16 (2 B)
    last_position: torch.Tensor  # [P] int32 (4 B)
    flags: torch.Tensor          # [P] int32/uint32-compatible (4 B)
    count: int = 0

    @classmethod
    def allocate(cls, capacity: int, device: torch.device | str = "cpu") -> "BoundedRetentionPool":
        cap = max(1, int(capacity))
        dev = torch.device(device)
        return cls(
            capacity=cap,
            device=dev,
            block_id=torch.full((cap,), -1, device=dev, dtype=torch.int32),
            novelty=torch.zeros((cap,), device=dev, dtype=torch.float16),
            retention=torch.zeros((cap,), device=dev, dtype=torch.float16),
            last_position=torch.full((cap,), -1, device=dev, dtype=torch.int32),
            flags=torch.zeros((cap,), device=dev, dtype=torch.int32),
            count=0,
        )

    def reset(self) -> None:
        self.block_id.fill_(-1)
        self.novelty.zero_()
        self.retention.zero_()
        self.last_position.fill_(-1)
        self.flags.zero_()
        self.count = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id.detach().cpu().clone(),
            "novelty": self.novelty.detach().cpu().clone(),
            "retention": self.retention.detach().cpu().clone(),
            "last_position": self.last_position.detach().cpu().clone(),
            "flags": self.flags.detach().cpu().clone(),
            "count": int(self.count),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.block_id.copy_(snap["block_id"].to(self.device))
        self.novelty.copy_(snap["novelty"].to(self.device))
        self.retention.copy_(snap["retention"].to(self.device))
        self.last_position.copy_(snap["last_position"].to(self.device))
        self.flags.copy_(snap["flags"].to(self.device))
        self.count = int(snap["count"])

    def memory_accounting(self) -> dict[str, int]:
        raw_16b = self.capacity * 16
        actual_tensors = sum(
            t.numel() * t.element_size()
            for t in (self.block_id, self.novelty, self.retention, self.last_position, self.flags)
        )
        # CUDA/PyTorch allocator rounds each tensor allocation up to 256B/512B boundaries
        aligned_512 = sum(
            ((t.numel() * t.element_size() + 511) // 512) * 512
            for t in (self.block_id, self.novelty, self.retention, self.last_position, self.flags)
        )
        return {
            "capacity_blocks": self.capacity,
            "theoretical_raw_16B_metadata_bytes": raw_16b,
            "actual_pytorch_tensor_bytes": actual_tensors,
            "allocator_512B_aligned_bytes": aligned_512,
        }

    def active_block_ids(self) -> list[int]:
        valid = self.block_id >= 0
        return [int(x) for x in self.block_id[valid].tolist()]


def compute_causal_ema_novelty(
    z_blocks: torch.Tensor,  # [N, D] float
    *,
    beta: float = 0.99,
) -> torch.Tensor:
    """H3: Strictly causal EMA cosine novelty `N_i = 1 - cos(z_i, mu_i)` with cold-start, zero-norm, & non-finite safety."""
    zf = z_blocks.float()
    n, d = int(zf.shape[0]), int(zf.shape[1])
    nov = torch.zeros((n,), dtype=torch.float32, device=zf.device)
    if n == 0:
        return nov
    mu = torch.zeros((d,), dtype=torch.float32, device=zf.device)
    initialized = False
    for i in range(n):
        zi = zf[i]
        if not bool(torch.isfinite(zi).all().item()):
            nov[i] = 0.0
            continue
        zn = float(torch.linalg.norm(zi).item())
        if zn < 1e-8:
            nov[i] = 0.0
            continue
        if not initialized:
            # Cold-start: first valid block initializes running centroid with neutral novelty 0.0
            mu = zi.clone()
            initialized = True
            nov[i] = 0.0
        else:
            mn = float(torch.linalg.norm(mu).item())
            if mn < 1e-8:
                nov[i] = 0.0
            else:
                cos_v = float(torch.dot(zi, mu).item()) / (zn * mn)
                nov[i] = max(0.0, min(2.0, 1.0 - cos_v))
            # Strictly causal update AFTER scoring block i (ZERO future leakage!)
            mu = beta * mu + (1.0 - beta) * zi
    return nov


def exact_fixed_budget_merge(
    *,
    ordinary_ranked: Sequence[int],   # full causal ranked list of valid non-mandatory blocks (best first)
    protected_ranked: Sequence[int],  # candidate protection blocks ranked by protection/query score (best first)
    mandatory_blocks: Sequence[int],  # mandatory sink/current/recent blocks (ALWAYS included first!)
    c_budget: int,                    # exact total unique block capacity
    repair_quota: int,                # max slots reserved for `protected_ranked`
    max_valid_block: int,             # strict causal bound (`b <= max_valid_block`)
) -> tuple[list[int], list[int]]:
    """Exact fixed-budget deduplicated merger with automatic backfill from ordinary candidates.

    Returns `(final_unique_blocks, actually_added_protected_blocks)`.
    Guarantees:
      - All valid mandatory blocks included first.
      - Zero duplicates, zero future blocks (`b <= max_valid_block`).
      - Up to `repair_quota` unique blocks from `protected_ranked` (non-overlapping with mandatory & core).
      - Backfills any unused/duplicate protection slots from `ordinary_ranked` so `len(final) == min(c_budget, n_avail)`!
    """
    final: list[int] = []
    seen: set[int] = set()

    # 1. Mandatory positions first
    for b in mandatory_blocks:
        bi = int(b)
        if 0 <= bi <= max_valid_block and bi not in seen and len(final) < c_budget:
            final.append(bi)
            seen.add(bi)

    rem_slots = max(0, c_budget - len(final))
    q_eff = max(0, min(int(repair_quota), rem_slots))
    core_slots = rem_slots - q_eff

    # 2. Ordinary core candidates
    ord_clean = [int(b) for b in ordinary_ranked if 0 <= int(b) <= max_valid_block and int(b) not in seen]
    for bi in ord_clean[:core_slots]:
        if bi not in seen:
            final.append(bi)
            seen.add(bi)

    # 3. Protected repair candidates (strictly unique additions!)
    added_prot: list[int] = []
    for b in protected_ranked:
        if len(added_prot) >= q_eff or len(final) >= c_budget:
            break
        bi = int(b)
        if 0 <= bi <= max_valid_block and bi not in seen:
            final.append(bi)
            seen.add(bi)
            added_prot.append(bi)

    # 4. Automatic backfill from ordinary_ranked if protected pool had duplicates or fewer than q_eff items!
    for bi in ord_clean[core_slots:]:
        if len(final) >= c_budget:
            break
        if bi not in seen:
            final.append(bi)
            seen.add(bi)

    return final, added_prot


def neighborhood_gap_candidates(
    selected_set: set[int],
    query_scores: torch.Tensor,  # [N] float32
    *,
    max_valid_block: int,
    mode: str = "two_sided_gap1",
) -> list[int]:
    """H13: Automatic Neighborhood Gap Repair (`G = {i not in A | i-1 in A and i+1 in A}`, plus variants!).

    Zero hardcoded block IDs; ranks gap blocks strictly by available query-conditioned scores!
    """
    gaps: set[int] = set()
    for i in range(max_valid_block + 1):
        if i in selected_set:
            continue
        if mode == "two_sided_gap1":
            if (i - 1) in selected_set and (i + 1) in selected_set:
                gaps.add(i)
        elif mode == "two_sided_gap2":
            left = any((i - d) in selected_set for d in (1, 2))
            right = any((i + d) in selected_set for d in (1, 2))
            if left and right:
                gaps.add(i)
        elif mode == "two_sided_gap3":
            left = any((i - d) in selected_set for d in (1, 2, 3))
            right = any((i + d) in selected_set for d in (1, 2, 3))
            if left and right:
                gaps.add(i)
        elif mode == "one_sided_adj":
            if (i - 1) in selected_set or (i + 1) in selected_set:
                gaps.add(i)
        else:
            raise ValueError(f"Unknown gap mode={mode!r}")

    # Deterministic ranking: higher query score, break ties by larger block ID (matching HHSA!)
    sc = query_scores.float().tolist()
    return sorted(gaps, key=lambda idx: (sc[idx], idx), reverse=True)


def adaptive_retention_gate(
    current_probe: set[int],
    historical_pool: set[int],
    universe_size: int,
    *,
    z_threshold: float = 1.5,
) -> dict[str, Any]:
    """H15: Adaptive Retention Gate (`A_t = |F_t ∩ P_t| - E_t`, hypergeometric z-score, & Jaccard)."""
    n_u = max(1, int(universe_size))
    nf, np_ = len(current_probe), len(historical_pool)
    if nf == 0 or np_ == 0:
        return {"enable_retention": False, "overlap": 0, "expected": 0.0, "a_t": 0.0, "z_score": 0.0, "jaccard": 0.0}
    inter = len(current_probe & historical_pool)
    exp_o = (nf * np_) / float(n_u)
    a_t = inter - exp_o
    # Exact hypergeometric variance: nf * (np_/n_u) * (1 - np_/n_u) * (n_u - nf) / max(1, n_u - 1)
    p = np_ / float(n_u)
    var = nf * p * (1.0 - p) * max(0.0, (n_u - nf) / float(max(1, n_u - 1)))
    z_sc = a_t / math.sqrt(max(var, 1e-9))
    jacc = inter / float(max(1, len(current_probe | historical_pool)))
    return {
        "enable_retention": bool(z_sc >= z_threshold and a_t > 0.0),
        "overlap": inter,
        "expected": round(exp_o, 4),
        "a_t": round(a_t, 4),
        "z_score": round(z_sc, 4),
        "jaccard": round(jacc, 4),
    }


def temporally_stratified_pool(
    max_valid_block: int,
    pool_capacity: int,
    *,
    scheme: str = "equal_width",
    seed: int = 42,
) -> list[int]:
    """H2: Bounded temporally stratified random pool (equal-width or logarithmic strata; zero unbounded growth!)."""
    n_val = max(0, int(max_valid_block) + 1)
    cap = min(int(pool_capacity), n_val)
    if cap <= 0:
        return []
    rng = random.Random(seed)
    n_strata = min(8, cap)
    per_s = cap // n_strata
    rem = cap - per_s * n_strata
    edges = [0]
    if scheme == "equal_width":
        for s in range(1, n_strata):
            edges.append(int(round(s * n_val / float(n_strata))))
    elif scheme == "logarithmic":
        # Finer strata near recent history, coarser in distant past
        for s in range(1, n_strata):
            frac = (math.exp(2.0 * s / n_strata) - 1.0) / (math.exp(2.0) - 1.0)
            edges.append(int(round(frac * n_val)))
    else:
        raise ValueError(f"Unknown scheme={scheme!r}")
    edges.append(n_val)

    picked: list[int] = []
    seen: set[int] = set()
    for s in range(n_strata):
        lo, hi = edges[s], edges[s + 1]
        want = per_s + (1 if s < rem else 0)
        cands = [x for x in range(lo, hi) if x not in seen]
        take = min(want, len(cands))
        if take > 0:
            ch = rng.sample(cands, take)
            picked.extend(ch)
            seen.update(ch)
    return picked


def compute_htr_metrics(
    *,
    baseline_set: set[int],
    final_set: set[int],
    protected_selected: set[int],
    evidence_set: set[int],
    block_masses: torch.Tensor,  # [N] float (sums to <= 1.0)
) -> dict[str, float | int | None]:
    """§19.1 Exact HTR evaluation metrics (`ER, MER, PUC, DL, NMG`); undefined denominators return `None`!"""
    n_e = len(evidence_set)
    missed_base = evidence_set - baseline_set
    n_missed = len(missed_base)
    n_p = len(protected_selected)

    er = (len(final_set & evidence_set) / float(n_e)) if n_e > 0 else None
    mer = (len((final_set - baseline_set) & evidence_set) / float(n_missed)) if n_missed > 0 else None
    puc = (len(protected_selected - baseline_set) / float(n_p)) if n_p > 0 else None

    displaced = list(baseline_set - final_set)
    dl = float(block_masses[displaced].sum().item()) if displaced else 0.0
    m_h = float(block_masses[list(final_set)].sum().item()) if final_set else 0.0
    m_b = float(block_masses[list(baseline_set)].sum().item()) if baseline_set else 0.0
    nmg = m_h - m_b

    return {
        "ER": round(er, 6) if er is not None else None,
        "MER": round(mer, 6) if mer is not None else None,
        "PUC": round(puc, 6) if puc is not None else None,
        "DL": round(dl, 6),
        "NMG": round(nmg, 6),
        "retained_mass_H": round(m_h, 6),
        "retained_mass_B": round(m_b, 6),
        "n_unique_final": len(final_set),
        "n_unique_base": len(baseline_set),
    }
