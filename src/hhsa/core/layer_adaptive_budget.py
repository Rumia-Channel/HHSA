"""Model-agnostic layer- and length-adaptive K/C budget resolution for HHSA.

Zero hardcoded layer indices: policies are defined via normalized relative depth in
`full_attention_layers` (0.0 = first global layer, 1.0 = last global layer), layer role
(`leader`, `follower`, `rerank_follower`), and context length tiers. Works uniformly across
Qwen3.5 (8 global layers), Gemma 4 12B (8 global layers), Gemma 4 26B A4B (5 global layers),
and LFM2.5 (6 global layers).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


def _align_budget(value: float, block_size: int, min_tokens: int) -> int:
    r = max(1, int(block_size))
    aligned = int(round(value / r)) * r
    return max(int(min_tokens), aligned)


@dataclass(frozen=True)
class LengthTier:
    """Base K/C budget for sequences up to `max_seq_len`."""

    max_seq_len: int
    base_k: int
    base_c: int


@dataclass(frozen=True)
class DepthBandRule:
    """Model-agnostic budget multiplier over normalized global-layer depth `[0.0, 1.0]`."""

    min_rel_depth: float
    max_rel_depth: float
    k_multiplier: float = 1.0
    c_multiplier: float = 1.0
    roles: tuple[str, ...] = ("leader", "follower", "rerank_follower")

    def matches(self, rel_depth: float, role: str) -> bool:
        return (self.min_rel_depth <= rel_depth <= self.max_rel_depth) and (role in self.roles)


@dataclass(frozen=True)
class ResolvedAdaptiveBudgets:
    """Validated per-layer static budgets ready for CUDA-Graph fixed-shape allocation."""

    seq_len: int
    block_size: int
    k_per_layer: dict[int, int]
    c_per_leader: dict[int, int]
    roles_per_layer: dict[int, str]
    rel_depth_per_layer: dict[int, float]
    mean_k: float
    max_k: int
    max_c: int
    budget_signature: str

    def validate_leader_follower_consistency(
        self,
        follower_to_leader: Mapping[int, int],
        rerank_followers: Sequence[int] = (),
    ) -> None:
        """Guarantee that every follower's K fits within its leader's Candidate Pool C."""
        for f_raw, l_raw in follower_to_leader.items():
            f, l = int(f_raw), int(l_raw)
            if f not in self.k_per_layer or l not in self.c_per_leader:
                raise ValueError(f"Missing resolved budget for follower={f} or leader={l}")
            k_f = self.k_per_layer[f]
            c_l = self.c_per_leader[l]
            if k_f > c_l:
                raise ValueError(
                    f"Follower layer {f} token_budget ({k_f}) exceeds leader {l} candidate_budget ({c_l})"
                )
            if k_f % self.block_size != 0:
                raise ValueError(
                    f"Follower layer {f} token_budget ({k_f}) must be divisible by block_size ({self.block_size})"
                )
        for fid in rerank_followers:
            if int(fid) not in follower_to_leader:
                raise ValueError(f"rerank_follower {fid} is not in follower_to_leader")


@dataclass(frozen=True)
class AdaptiveBudgetPolicy:
    """Model-agnostic policy resolving length- and depth-adaptive K/C budgets."""

    length_tiers: tuple[LengthTier, ...] = (
        LengthTier(max_seq_len=8192, base_k=512, base_c=2048),
        LengthTier(max_seq_len=32768, base_k=1024, base_c=4096),
        LengthTier(max_seq_len=131072, base_k=2048, base_c=8192),
        LengthTier(max_seq_len=262144, base_k=4096, base_c=16384),
    )
    depth_rules: tuple[DepthBandRule, ...] = field(default_factory=tuple)
    min_k: int = 256
    max_k: int = 8192
    max_c: int = 32768
    auto_expand_leader_pool: bool = True

    def select_tier(self, seq_len: int) -> LengthTier:
        if not self.length_tiers:
            raise ValueError("AdaptiveBudgetPolicy.length_tiers must not be empty")
        ordered = sorted(self.length_tiers, key=lambda t: t.max_seq_len)
        for tier in ordered:
            if int(seq_len) <= int(tier.max_seq_len):
                return tier
        return ordered[-1]

    def resolve(
        self,
        *,
        full_attention_layers: Sequence[int],
        follower_to_leader: Mapping[int, int] | None = None,
        rerank_followers: Sequence[int] = (),
        seq_len: int,
        block_size: int = 4,
        explicit_k_overrides: Mapping[int, int] | None = None,
        explicit_c_overrides: Mapping[int, int] | None = None,
    ) -> ResolvedAdaptiveBudgets:
        layers = tuple(sorted(int(x) for x in full_attention_layers))
        if not layers:
            raise ValueError("full_attention_layers must not be empty")
        f2l = {int(f): int(l) for f, l in (follower_to_leader or {}).items()}
        rerank_set = frozenset(int(x) for x in rerank_followers)
        tier = self.select_tier(seq_len)
        r = max(1, int(block_size))

        n_layers = len(layers)
        k_per_layer: dict[int, int] = {}
        c_per_leader: dict[int, int] = {}
        roles_per_layer: dict[int, str] = {}
        rel_depth_per_layer: dict[int, float] = {}

        for rank, lid in enumerate(layers):
            rel_d = float(rank) / float(max(1, n_layers - 1))
            if lid in rerank_set:
                role = "rerank_follower"
            elif lid in f2l:
                role = "follower"
            else:
                role = "leader"
            roles_per_layer[lid] = role
            rel_depth_per_layer[lid] = round(rel_d, 6)

            k_mult = 1.0
            c_mult = 1.0
            for rule in self.depth_rules:
                if rule.matches(rel_d, role):
                    k_mult *= float(rule.k_multiplier)
                    c_mult *= float(rule.c_multiplier)

            k_val = _align_budget(tier.base_k * k_mult, r, self.min_k)
            k_val = min(k_val, _align_budget(self.max_k, r, self.min_k))
            if explicit_k_overrides and lid in explicit_k_overrides:
                k_val = _align_budget(float(explicit_k_overrides[lid]), r, r)
            k_per_layer[lid] = k_val

            if role == "leader":
                c_val = _align_budget(tier.base_c * c_mult, r, k_val)
                c_val = min(c_val, _align_budget(self.max_c, r, k_val))
                if explicit_c_overrides and lid in explicit_c_overrides:
                    c_val = _align_budget(float(explicit_c_overrides[lid]), r, r)
                c_per_leader[lid] = max(c_val, k_val)

        # Ensure every leader's candidate pool C_l >= max(K_l, max_{f->l} K_f)
        for fid, lid in f2l.items():
            if lid not in c_per_leader:
                raise ValueError(f"Leader {lid} (for follower {fid}) is not a leader in {layers}")
            if k_per_layer[fid] > c_per_leader[lid]:
                if self.auto_expand_leader_pool:
                    c_per_leader[lid] = k_per_layer[fid]
                else:
                    raise ValueError(
                        f"Follower {fid} K={k_per_layer[fid]} exceeds Leader {lid} C={c_per_leader[lid]}"
                    )

        mean_k = sum(k_per_layer.values()) / float(len(k_per_layer))
        sig_parts = [f"L{lid}:K{k_per_layer[lid]}" for lid in layers]
        sig_parts.extend(f"P{lid}:C{c_per_leader[lid]}" for lid in sorted(c_per_leader))
        resolved = ResolvedAdaptiveBudgets(
            seq_len=int(seq_len),
            block_size=r,
            k_per_layer=k_per_layer,
            c_per_leader=c_per_leader,
            roles_per_layer=roles_per_layer,
            rel_depth_per_layer=rel_depth_per_layer,
            mean_k=round(mean_k, 2),
            max_k=max(k_per_layer.values()),
            max_c=max(c_per_leader.values()) if c_per_leader else max(k_per_layer.values()),
            budget_signature="|".join(sig_parts),
        )
        resolved.validate_leader_follower_consistency(f2l, rerank_followers)
        return resolved


def make_deep_weighted_adaptive_policy() -> AdaptiveBudgetPolicy:
    """Example model-agnostic policy: allocate more K/C to deep global layers (rel_depth >= 0.65)
    and trim early/mid layers to preserve ~1.0x average K budget without hardcoding layer IDs."""
    return AdaptiveBudgetPolicy(
        depth_rules=(
            DepthBandRule(min_rel_depth=0.0, max_rel_depth=0.35, k_multiplier=0.75, c_multiplier=0.75),
            DepthBandRule(min_rel_depth=0.65, max_rel_depth=1.0, k_multiplier=1.50, c_multiplier=1.50),
        ),
    )
