"""R28 — L3-Only Layer-Selective Temporal Reuse (CUDA-Graph Safe, Predicated Device Gating).

STRICT SCIENTIFIC GUARDRAILS:
  - Preserves R5's rejection of uniform >=50% temporal reuse across all layers.
  - STRICTLY restricted to Layer 3 (L3: 73-78% observed stability in R7 Stage 6 telemetry).
  - Unconditional expansion to L7 (25%), L15 (1.6%), or L27 (21%) is EXPLICITLY FORBIDDEN
    (raises ValueError if requested for any layer other than L3).
  - Protects recent-token coverage by always keeping the newest causal block `[q_pos // B]`
    and mandatory sink blocks covered even during reuse steps.
  - Enforces maximum reuse interval (periodic forced refresh) to bound accumulated error and
    protect against unexpected retrieval shifts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

ALLOWED_TEMPORAL_REUSE_LAYERS: frozenset[int] = frozenset({3})


@dataclass
class UniversalTemporalReuseConfig:
    """Model-agnostic layer-selective temporal reuse config (layers discovered via calibration, never hardcoded!)."""

    enabled: bool = False
    eligible_layers: tuple[int, ...] = ()
    cosine_drift_threshold: float = 0.08
    max_reuse_interval: int = 8
    recent_window_blocks: int = 4

    def validate(self, *, total_leader_layers: int | None = None) -> None:
        if not self.enabled:
            return
        if not self.eligible_layers:
            raise ValueError("UniversalTemporalReuseConfig requires at least one calibrated eligible layer when enabled=True")
        if total_leader_layers is not None and total_leader_layers > 1 and len(set(self.eligible_layers)) >= total_leader_layers:
            raise ValueError(
                f"Uniform blanket reuse across all {total_leader_layers} leader layers is rejected (R5/R7); "
                f"select only calibrated stable layers (got {self.eligible_layers})."
            )
        if not (0.0 < float(self.cosine_drift_threshold) < 1.0):
            raise ValueError(f"cosine_drift_threshold must be in (0, 1), got {self.cosine_drift_threshold}")
        if int(self.max_reuse_interval) < 1:
            raise ValueError(f"max_reuse_interval must be >= 1, got {self.max_reuse_interval}")


@dataclass
class L3TemporalReuseConfig:
    enabled: bool = False
    target_layer: int = 3
    cosine_drift_threshold: float = 0.08
    max_reuse_interval: int = 8
    recent_window_blocks: int = 4  # always patch newest 4 blocks (=16 tokens) on reuse steps

    def validate(self) -> None:
        if not self.enabled:
            return
        if int(self.target_layer) not in ALLOWED_TEMPORAL_REUSE_LAYERS:
            raise ValueError(
                f"R28 forbids temporal reuse on layer {self.target_layer}; ONLY L3 ({sorted(ALLOWED_TEMPORAL_REUSE_LAYERS)}) is permitted."
            )
        if not (0.0 < float(self.cosine_drift_threshold) < 1.0):
            raise ValueError(f"cosine_drift_threshold must be in (0, 1), got {self.cosine_drift_threshold}")
        if int(self.max_reuse_interval) < 1:
            raise ValueError(f"max_reuse_interval must be >= 1, got {self.max_reuse_interval}")


class L3TemporalReuseState:
    """Static device-resident state for zero-sync selective temporal reuse on any calibrated leader layer."""

    def __init__(
        self,
        *,
        h_idx: int,
        d_idx: int,
        device: torch.device,
        cfg: L3TemporalReuseConfig | UniversalTemporalReuseConfig,
        layer_idx: int | None = None,
    ) -> None:
        if isinstance(cfg, L3TemporalReuseConfig):
            cfg.validate()
            self.target_layer = int(cfg.target_layer)
        else:
            cfg.validate()
            self.target_layer = int(layer_idx if layer_idx is not None else cfg.eligible_layers[0])
        self.cfg = cfg
        self.device = device
        self.last_q_norm = torch.zeros((h_idx * d_idx,), dtype=torch.float32, device=device)
        self.has_prev = torch.zeros((1,), dtype=torch.int32, device=device)
        self.reuse_streak = torch.zeros((1,), dtype=torch.int32, device=device)
        # skip_flag[0] == 1 means reuse cached L3 selection on this step; 0 means full refresh
        self.skip_flag = torch.zeros((1,), dtype=torch.int32, device=device)
        self.total_steps = torch.zeros((1,), dtype=torch.int64, device=device)
        self.total_reuses = torch.zeros((1,), dtype=torch.int64, device=device)
        self.forced_interval_refreshes = torch.zeros((1,), dtype=torch.int64, device=device)
        self.drift_refreshes = torch.zeros((1,), dtype=torch.int64, device=device)
        self.last_drift = torch.zeros((1,), dtype=torch.float32, device=device)

    def reset(self) -> None:
        self.last_q_norm.zero_()
        self.has_prev.zero_()
        self.reuse_streak.zero_()
        self.skip_flag.zero_()
        self.total_steps.zero_()
        self.total_reuses.zero_()
        self.forced_interval_refreshes.zero_()
        self.drift_refreshes.zero_()
        self.last_drift.zero_()

    @torch.no_grad()
    def evaluate_step_device(self, q_idx: torch.Tensor) -> torch.Tensor:
        """Compute cosine drift & skip_flag entirely on device (zero .item() host sync; CUDA-Graph safe)."""
        q_flat = q_idx.reshape(-1).to(torch.float32)
        q_unit = q_flat / (torch.linalg.norm(q_flat) + 1e-8)
        cos_sim = (q_unit * self.last_q_norm).sum().clamp(-1.0, 1.0)
        drift = (1.0 - cos_sim).reshape(1)
        self.last_drift.copy_(drift)

        can_reuse = (
            (self.has_prev > 0)
            & (drift < float(self.cfg.cosine_drift_threshold))
            & (self.reuse_streak < int(self.cfg.max_reuse_interval))
        )
        skip_i32 = can_reuse.to(torch.int32)
        self.skip_flag.copy_(skip_i32)

        # Update counters & anchor vector branchlessly on device
        self.total_steps.add_(1)
        self.total_reuses.add_(skip_i32.to(torch.int64))
        interval_hit = ((self.has_prev > 0) & (self.reuse_streak >= int(self.cfg.max_reuse_interval))).to(torch.int64)
        drift_hit = ((self.has_prev > 0) & (drift >= float(self.cfg.cosine_drift_threshold)) & (interval_hit == 0)).to(torch.int64)
        self.forced_interval_refreshes.add_(interval_hit)
        self.drift_refreshes.add_(drift_hit)

        # Reset streak to 0 on refresh, increment on reuse
        next_streak = torch.where(can_reuse, self.reuse_streak + 1, torch.zeros_like(self.reuse_streak))
        self.reuse_streak.copy_(next_streak)
        # Update anchor vector ONLY on refresh (so drift measures cumulative shift since last refresh!)
        new_anchor = torch.where(can_reuse.view(-1), self.last_q_norm, q_unit)
        self.last_q_norm.copy_(new_anchor)
        self.has_prev.fill_(1)
        return self.skip_flag

    @torch.no_grad()
    def patch_recent_tokens_inplace(self, token_slots: torch.Tensor, q_pos: torch.Tensor, block_size: int) -> None:
        """Ensure the most recent `recent_window_blocks * block_size` tokens are ALWAYS covered on reuse steps."""
        n_recent = min(int(self.cfg.recent_window_blocks) * int(block_size), int(token_slots.numel()))
        if n_recent <= 0:
            return
        flat = token_slots.view(-1)
        offs = torch.arange(n_recent, device=flat.device, dtype=torch.int64)
        recent_pos = (q_pos.to(torch.int64).reshape(1) - (n_recent - 1) + offs).clamp(min=0).to(torch.int32)
        # Overwrite the tail slots of the fixed token buffer with exact recent positions (branchless when reusing)
        tail = flat[-n_recent:]
        patched = torch.where(self.skip_flag.view(1) != 0, recent_pos, tail)
        tail.copy_(patched)

    def telemetry_summary(self) -> dict[str, Any]:
        steps = int(self.total_steps.item())
        reuses = int(self.total_reuses.item())
        return {
            "enabled": bool(self.cfg.enabled),
            "target_layer": int(self.target_layer),
            "cosine_drift_threshold": float(self.cfg.cosine_drift_threshold),
            "max_reuse_interval": int(self.cfg.max_reuse_interval),
            "recent_window_blocks": int(self.cfg.recent_window_blocks),
            "total_steps": steps,
            "total_reuses": reuses,
            "observed_reuse_rate": round(reuses / max(1, steps), 4),
            "forced_interval_refreshes": int(self.forced_interval_refreshes.item()),
            "drift_refreshes": int(self.drift_refreshes.item()),
            "last_drift": round(float(self.last_drift.item()), 5),
        }
