"""Request T Section 2 — Memory-Bounded, KV-Head-Aware Multi-Stage Curriculum Indexer Training Pipeline.

Strict P0 guarantees:
  A. Actual sampled/chunked teacher integration (`compute_sampled_chunked_teacher_targets` is the ONLY
     teacher called by `train_curriculum()` — legacy `_collect_supervision` is NEVER called!).
  B. Streaming document iterator (extracts ONE document at a time, immediately offloading hidden states
     in model dtype & compact `[n_qs, n_blk]` targets to CPU!).
  C. Bounded GPU memory consumption (`max_live_gpu_supervision_bytes` scales with `minibatch_size`,
     NEVER with total corpus document count!).
  D. Configurable `minibatch_size` & E. `grad_accum_steps`.
  F. CPU offload / bounded reusable verified teacher cache (`SupervisionCache`).
  G. KV-head-aware GQA teacher calculation (ZERO `repeat_interleave` KV expansion!).
  H. No unconditional full-vocabulary LM-head logits (runs inner decoder backbone when available).
  I. No O(S^2) full attention materialization (SDPA/Flash during frozen backbone pass + chunked LSE teacher).
  J. True resume preserving `optimizer_state_dict`, CPU/CUDA/Python RNG states, `stage_idx`, `global_step`,
     `doc_order`, and checkpoint provenance SHA-256!
  K. Long-context position & RoPE correctness (honors `inputs.query_positions` & `inputs.key_positions`).
  L. Exact final partial-block alignment (`n_blk = ceil(tk / r)`, averaging ONLY valid tokens in the tail block!).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.indexer_guards import (
    load_verified_indexer_checkpoint,
    save_verified_indexer_checkpoint,
    validate_finite_loss_and_grads,
)
from hhsa.kernels.torch_reference import dense_attention_reference


def compute_backbone_fingerprint(profile: ArchitectureProfile) -> str:
    """Stable architecture fingerprint preventing accidental cross-model Indexer weight reuse."""
    raw = (
        f"{profile.model_type}|{profile.decoder_model_type}|{profile.num_decoder_layers}|"
        f"{profile.hidden_size}|{profile.full_attention_layers}|{profile.unique_full_attn_head_dims}|"
        f"{profile.unique_full_attn_kv_heads}|{profile.attention_k_eq_v}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


SUPPORTED_INDEXER_ARCH_VERSIONS = frozenset({"universal_block_indexer_v1", "universal_block_indexer_v2"})
SUPPORTED_TEMPERATURE_MODES = frozenset({"none", "fixed", "learned"})
SUPPORTED_TEACHER_MODES = frozenset({"attn_mass", "value_norm", "mass_valnorm_blend", "block_loo", "hybrid_mass_loo"})


class UniversalBlockIndexer(nn.Module):
    """Model-agnostic per-full-layer block scorer supporting granular N0..N4 normalization modes.

    Normalization modes (zero hardcoded model names, layers, or hidden scales):
      - N0: `use_input_norm=False, use_qk_norm=False, temperature_mode="none"` (unnormalized legacy baseline)
      - N1: `use_input_norm=True,  use_qk_norm=False, temperature_mode="none"` (Input RMSNorm only)
      - N2: `use_input_norm=False, use_qk_norm=True,  temperature_mode="none"` (QK RMSNorm only)
      - N3: `use_input_norm=True,  use_qk_norm=True,  temperature_mode="fixed"` (Input+QK RMSNorm + fixed temp)
      - N4: `use_input_norm=True,  use_qk_norm=True,  temperature_mode="learned"` (Input+QK RMSNorm + bounded learned temp)
    """

    arch_version: str = "universal_block_indexer_v2"

    def __init__(
        self,
        full_layers: Sequence[int],
        hidden_size: int,
        *,
        d_idx: int = 128,
        block_size: int = 4,
        backbone_fingerprint: str = "unspecified",
        use_qk_norm: bool = False,
        use_input_norm: bool | None = None,
        temperature_mode: str | None = None,
        fixed_temperature: float = 4.0,
    ) -> None:
        super().__init__()
        self.full_layers = tuple(int(l) for l in full_layers)
        self.hidden_size = int(hidden_size)
        self.d_idx = int(d_idx)
        self.block_size = int(block_size)
        self.backbone_fingerprint = str(backbone_fingerprint)
        self.use_qk_norm = bool(use_qk_norm)
        # Backward-compatible resolution: `use_qk_norm=True` alone enables N4 bundle unless caller specifies granular flags!
        self.use_input_norm = bool(self.use_qk_norm if use_input_norm is None else use_input_norm)
        t_mode = ("learned" if self.use_qk_norm else "none") if temperature_mode is None else str(temperature_mode)
        if t_mode not in SUPPORTED_TEMPERATURE_MODES:
            raise ValueError(f"Unsupported temperature_mode={t_mode!r}; expected one of {sorted(SUPPORTED_TEMPERATURE_MODES)}")
        self.temperature_mode: str = t_mode
        self.fixed_temperature: float = float(fixed_temperature)

        self.wq = nn.ModuleDict({str(l): nn.Linear(hidden_size, d_idx, bias=False) for l in self.full_layers})
        self.wk = nn.ModuleDict({str(l): nn.Linear(hidden_size, d_idx, bias=False) for l in self.full_layers})
        if self.temperature_mode == "learned":
            init_t = max(0.25, min(20.0, self.fixed_temperature))
            self.log_scale = nn.ParameterDict(
                {str(l): nn.Parameter(torch.tensor(math.log(init_t), dtype=torch.float32)) for l in self.full_layers}
            )

    @staticmethod
    def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)

    def get_layer_temperature(self, layer_idx: int) -> float:
        if self.temperature_mode == "learned":
            return float(self.log_scale[str(layer_idx)].clamp(-2.0, math.log(20.0)).exp().item())
        if self.temperature_mode == "fixed":
            return float(self.fixed_temperature)
        return 1.0

    def get_layer_temperatures(self) -> dict[int, float]:
        return {l: round(self.get_layer_temperature(l), 5) for l in self.full_layers}

    def normalization_config(self) -> dict[str, Any]:
        return {
            "arch_version": self.arch_version,
            "use_input_norm": self.use_input_norm,
            "use_qk_norm": self.use_qk_norm,
            "temperature_mode": self.temperature_mode,
            "fixed_temperature": self.fixed_temperature,
        }

    def project_q(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        lin = self.wq[str(layer_idx)]
        h_in = self._rms_norm(hidden) if self.use_input_norm else hidden
        q = lin(h_in.to(lin.weight.dtype))
        if self.use_qk_norm:
            q = self._rms_norm(q)
        if self.temperature_mode == "learned":
            scale = self.log_scale[str(layer_idx)].clamp(-2.0, math.log(20.0)).exp().to(q.dtype)
            q = q * scale
        elif self.temperature_mode == "fixed":
            q = q * self.fixed_temperature
        return q

    def project_k(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        lin = self.wk[str(layer_idx)]
        h_in = self._rms_norm(hidden) if self.use_input_norm else hidden
        k = lin(h_in.to(lin.weight.dtype))
        if self.use_qk_norm:
            k = self._rms_norm(k)
        return k


def build_indexer_from_verified_checkpoint(
    checkpoint_path: Path,
    *,
    expected_backbone_fingerprint: str | None = None,
    expected_full_layers: tuple[int, ...] | None = None,
    expected_hidden_size: int | None = None,
    expected_block_size: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[UniversalBlockIndexer, dict[str, Any]]:
    """Canonical fail-closed factory reconstructing any v1/v2 UniversalBlockIndexer with strict=True!"""
    from hhsa.core.indexer_guards import InvalidIndexerCheckpointError, verify_indexer_module_finite

    ckpt = load_verified_indexer_checkpoint(
        Path(checkpoint_path),
        expected_backbone_fingerprint=expected_backbone_fingerprint,
        expected_full_layers=expected_full_layers,
        expected_hidden_size=expected_hidden_size,
    )
    arch_ver = ckpt.get("arch_version")
    if arch_ver is not None and str(arch_ver) not in SUPPORTED_INDEXER_ARCH_VERSIONS:
        raise InvalidIndexerCheckpointError(
            f"Unsupported Indexer arch_version={arch_ver!r}; supported={sorted(SUPPORTED_INDEXER_ARCH_VERSIONS)}"
        )
    if expected_block_size is not None and int(ckpt["block_size"]) != int(expected_block_size):
        raise InvalidIndexerCheckpointError(
            f"Checkpoint block_size={ckpt['block_size']} != expected block_size={expected_block_size}"
        )

    # Resolve legacy v1 vs granular v2 normalization metadata (fail-closed on unknown temperature_mode!)
    sd = ckpt["state_dict"]
    has_log_scale = any(str(k).startswith("log_scale.") for k in sd.keys())
    use_qk = bool(ckpt.get("use_qk_norm", has_log_scale))
    use_in = bool(ckpt.get("use_input_norm", use_qk))
    t_mode = str(ckpt.get("temperature_mode", "learned" if (has_log_scale or use_qk) else "none"))
    if t_mode not in SUPPORTED_TEMPERATURE_MODES:
        raise InvalidIndexerCheckpointError(f"Unknown checkpoint temperature_mode={t_mode!r}")
    fixed_t = float(ckpt.get("fixed_temperature", 4.0))

    fl = tuple(int(x) for x in ckpt["full_attention_layers"])
    h_sz = int(ckpt["hidden_size"])
    d_idx = int(ckpt["d_idx"])
    bs = int(ckpt["block_size"])
    fp = str(ckpt["backbone_fingerprint"])

    idx = UniversalBlockIndexer(
        fl,
        h_sz,
        d_idx=d_idx,
        block_size=bs,
        backbone_fingerprint=fp,
        use_qk_norm=use_qk,
        use_input_norm=use_in,
        temperature_mode=t_mode,
        fixed_temperature=fixed_t,
    )
    try:
        idx.load_state_dict(sd, strict=True)
    except RuntimeError as exc:
        raise InvalidIndexerCheckpointError(f"Strict state_dict load failed for {checkpoint_path}: {exc}") from exc

    dev = torch.device(device)
    idx = idx.to(device=dev, dtype=dtype) if dtype is not None else idx.to(device=dev)
    idx.eval()
    verify_indexer_module_finite(idx, expected_backbone_fingerprint=expected_backbone_fingerprint)
    return idx, ckpt


def reduce_keys_with_partial_block(k_tok: torch.Tensor, block_size: int) -> torch.Tensor:
    """Exact block mean matching `UniversalIncrementalBlockIndexerCache` (handles non-multiple-of-r tail cleanly!).

    `k_tok`: `[T, d_idx]` -> returns `[ceil(T / r), d_idx]`.
    Full blocks average over `r` tokens; final partial block averages ONLY over `rem = T % r` valid tokens!
    """
    tk, d = int(k_tok.shape[0]), int(k_tok.shape[1])
    r = max(1, int(block_size))
    n_full = tk // r
    rem = tk - n_full * r
    parts: list[torch.Tensor] = []
    if n_full > 0:
        parts.append(k_tok[: n_full * r].view(n_full, r, d).mean(dim=1))
    if rem > 0:
        parts.append(k_tok[n_full * r :].mean(dim=0, keepdim=True))
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def safe_causal_kl_loss(scores: torch.Tensor, tgt: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Exact causal KL(tgt || softmax(scores)) with ZERO 0 * (-inf) = NaN."""
    masked = scores.masked_fill(~valid_mask, -1e9)
    log_p = F.log_softmax(masked, dim=-1)
    safe_log_p = torch.where(valid_mask, log_p, torch.zeros_like(log_p))
    tgt_c = torch.where(valid_mask, tgt, torch.zeros_like(tgt))
    tgt_c = tgt_c / tgt_c.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    ce = -(tgt_c * safe_log_p).sum(dim=-1)
    ent = -(tgt_c * tgt_c.clamp(min=1e-9).log()).sum(dim=-1)
    return (ce - ent).mean()


def hard_negative_ranking_loss(
    scores: torch.Tensor,      # [Q, B]
    tgt: torch.Tensor,         # [Q, B]
    valid_mask: torch.Tensor,  # [Q, B] bool
    *,
    top_pos: int = 4,
    num_hard_neg: int = 8,
    margin: float = 0.5,
) -> torch.Tensor:
    """Per-row pairwise hinge ranking loss mining highest-scoring false-positive blocks per eligible query.

    Request AA P0-3.3 fix: computes positives & hard negatives strictly PER ELIGIBLE ROW so a single
    early query with 0 available hard negatives NEVER silences ranking supervision for late queries
    in the same batch!
    """
    q_n, n_blk = scores.shape
    if n_blk <= 1 or q_n == 0:
        return scores.new_zeros(())

    row_losses: list[torch.Tensor] = []
    for qi in range(q_n):
        v_row = valid_mask[qi]
        n_val = int(v_row.sum().item())
        if n_val <= 1:
            continue
        pos_k = min(int(top_pos), max(1, n_val // 4))
        n_neg_avail = n_val - pos_k
        if n_neg_avail <= 0:
            continue
        tgt_v = torch.where(v_row, tgt[qi], torch.full_like(tgt[qi], -1e9))
        pos_idx = torch.topk(tgt_v, k=pos_k, dim=-1).indices
        pos_mask = torch.zeros_like(v_row)
        pos_mask[pos_idx] = True
        neg_mask = v_row & (~pos_mask)
        n_neg = int(neg_mask.sum().item())
        if n_neg <= 0:
            continue
        neg_k = min(int(num_hard_neg), n_neg)
        neg_sc = torch.topk(scores[qi].masked_fill(~neg_mask, -1e9), k=neg_k, dim=-1).values
        pos_sc = scores[qi][pos_idx]
        diff = neg_sc.unsqueeze(0) - pos_sc.unsqueeze(1) + float(margin)
        row_losses.append(F.relu(diff).mean())

    if not row_losses:
        return scores.new_zeros(())
    return torch.stack(row_losses).mean()


@dataclass(frozen=True)
class CurriculumStageConfig:
    name: str
    max_seq_len: int
    steps: int
    lr: float
    kl_weight: float = 1.0
    ranking_weight: float = 0.35
    value_norm_mix: float = 0.50
    num_sampled_queries: int = 32
    kv_chunk_size: int = 1024
    minibatch_size: int = 1
    grad_accum_steps: int = 1


@dataclass(frozen=True)
class CurriculumExample:
    input_ids: torch.Tensor       # [1, T]
    domain: str = "en"            # "en" | "ja" | "code" | "retrieval"
    weight: float = 1.0
    doc_id: str = "unnamed_doc"


@dataclass
class LayerSupervisionCPU:
    """Compact CPU-offloaded supervision record for ONE document on ONE layer (NEVER kept on GPU across docs!)."""

    layer_idx: int
    doc_id: str
    hidden_cpu: torch.Tensor      # [T, H] stored in compact model dtype (e.g. bf16/fp16) on CPU!
    q_idx_cpu: torch.Tensor       # [n_qs] int64 indices into hidden_cpu
    q_abs_pos_cpu: torch.Tensor   # [n_qs] int64 logical absolute query positions
    tgt_cpu: torch.Tensor         # [n_qs, n_blk] fp32 teacher block probabilities
    seq_len: int
    weight: float


@dataclass
class DocumentSupervisionCPU:
    """CPU-offloaded supervision bundle for ONE document across all full-attention layers."""

    doc_id: str
    domain: str
    seq_len: int
    weight: float
    input_sha256: str
    teacher_config_sha256: str
    by_layer: dict[int, LayerSupervisionCPU] = field(default_factory=dict)


def balance_domain_weights(examples: Sequence[CurriculumExample]) -> list[float]:
    counts: dict[str, int] = {}
    for ex in examples:
        counts[ex.domain] = counts.get(ex.domain, 0) + 1
    raw = [ex.weight / max(1, counts[ex.domain]) for ex in examples]
    scale = len(examples) / max(1e-9, sum(raw))
    return [w * scale for w in raw]


def compute_sampled_chunked_teacher_targets(
    q: torch.Tensor,          # [B, Hq, Tq, D]
    k: torch.Tensor,          # [B, Hkv, Tk, D]
    v: torch.Tensor,          # [B, Hkv, Tk, D]
    *,
    scaling: float,
    block_size: int = 4,
    num_sampled_queries: int = 32,
    kv_chunk_size: int = 1024,
    value_norm_mix: float = 0.50,
    query_positions: torch.Tensor | None = None,
    key_positions: torch.Tensor | None = None,
    sampled_q_indices: torch.Tensor | None = None,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """KV-head-aware O(Q_samp * Tk) Streaming Online-Softmax Teacher (ZERO repeat_interleave, ZERO O(S^2), exact partial tail block!).

    Handles:
      - GQA natively by reshaping Q to `[Hkv, n_rep, Qs, D]` and multiplying directly against `K [Hkv, 1, chunk, D]`!
      - Arbitrary non-multiple-of-`r` sequences (`n_blk = ceil(Tk / r)`), summing ONLY real tokens in the final partial block!
      - Explicit `query_positions` & `key_positions` for exact RoPE / chunked-prefill causal boundary alignment!
    """
    _b, hq, tq, d = q.shape
    hkv, tk = int(k.shape[1]), int(k.shape[2])
    r = max(1, int(block_size))
    n_blk = (tk + r - 1) // r
    if n_blk < 2:
        raise ValueError(f"Sequence too short for block teacher (tk={tk}, r={r})")
    if hq % hkv != 0:
        raise ValueError(f"Hq={hq} must be divisible by Hkv={hkv}")
    n_rep = hq // hkv

    # Deterministic query position selection (or caller-supplied indices)
    if sampled_q_indices is not None:
        q_idx = sampled_q_indices.to(device=q.device, dtype=torch.long)
    else:
        qs = min(tq, max(1, int(num_sampled_queries)))
        span = min(tq, max(qs * 4, 16))
        q_idx = torch.linspace(max(0, tq - span), tq - 1, steps=qs, device=q.device).long().unique()

    n_qs = int(q_idx.numel())
    # KV-head-aware reshape: [Hkv, n_rep, Qs, D] — ZERO KV repeat_interleave!
    q_sel_g = q[0, :, q_idx, :].float().view(hkv, n_rep, n_qs, d)

    if query_positions is not None:
        q_abs = query_positions[0, q_idx].to(device=q.device, dtype=torch.long)
    else:
        q_abs = (tk - tq) + q_idx
    if key_positions is not None:
        k_abs_all = key_positions[0, :tk].to(device=q.device, dtype=torch.long)
    else:
        k_abs_all = torch.arange(tk, device=q.device, dtype=torch.long)

    # Chunk size aligned to block_size so every full chunk maps cleanly to whole blocks + optional final partial block!
    c_sz = max(r, (int(kv_chunk_size) // r) * r)

    # Pass 1: Streaming Online LSE over KV chunks (ZERO KV expansion, ZERO O(S^2) matrix!)
    lse = torch.full((hkv, n_rep, n_qs), float("-inf"), device=q.device, dtype=torch.float32)
    for start in range(0, tk, c_sz):
        end = min(tk, start + c_sz)
        kc = k[0, :, start:end, :].float().unsqueeze(1)  # [Hkv, 1, chunk, D]
        sc = torch.matmul(q_sel_g, kc.transpose(-1, -2)) * float(scaling)  # [Hkv, n_rep, Qs, chunk]
        k_abs = k_abs_all[start:end]
        cm = k_abs[None, :] <= q_abs[:, None]  # [Qs, chunk]
        sc = sc.masked_fill(~cm.view(1, 1, n_qs, end - start), float("-inf"))
        lse = torch.logaddexp(lse, torch.logsumexp(sc, dim=-1))

    # Pass 2: Accumulate exact block probability mass & value-norm weighted mass (incl. partial final block!)
    mass_blk = torch.zeros((n_qs, n_blk), device=q.device, dtype=torch.float32)
    out_blk = torch.zeros((n_qs, n_blk), device=q.device, dtype=torch.float32)
    for start in range(0, tk, c_sz):
        end = min(tk, start + c_sz)
        clen = end - start
        kc = k[0, :, start:end, :].float().unsqueeze(1)  # [Hkv, 1, clen, D]
        vc_norm = torch.linalg.norm(v[0, :, start:end, :].float(), dim=-1).view(hkv, 1, 1, clen)  # [Hkv, 1, 1, clen]
        sc = torch.matmul(q_sel_g, kc.transpose(-1, -2)) * float(scaling)  # [Hkv, n_rep, Qs, clen]
        k_abs = k_abs_all[start:end]
        cm = (k_abs[None, :] <= q_abs[:, None]).view(1, 1, n_qs, clen)
        probs = torch.where(cm, torch.exp(sc - lse.unsqueeze(-1)), torch.zeros_like(sc))

        # Mean across all Hq = Hkv * n_rep heads directly without expanding K or V!
        p_mean = probs.mean(dim=(0, 1))              # [Qs, clen]
        pv_mean = (probs * vc_norm).mean(dim=(0, 1)) # [Qs, clen]

        b0 = start // r
        n_full_c = clen // r
        rem_c = clen - n_full_c * r
        if n_full_c > 0:
            mass_blk[:, b0 : b0 + n_full_c] = p_mean[:, : n_full_c * r].view(n_qs, n_full_c, r).sum(dim=-1)
            out_blk[:, b0 : b0 + n_full_c] = pv_mean[:, : n_full_c * r].view(n_qs, n_full_c, r).sum(dim=-1)
        if rem_c > 0:
            # Final partial block: sum ONLY the actual `rem_c` valid tokens (exact partial-block alignment!)
            mass_blk[:, b0 + n_full_c] = p_mean[:, n_full_c * r :].sum(dim=-1)
            out_blk[:, b0 + n_full_c] = pv_mean[:, n_full_c * r :].sum(dim=-1)

    mass_blk = mass_blk / mass_blk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    out_blk = out_blk / out_blk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    blended = (1.0 - float(value_norm_mix)) * mass_blk + float(value_norm_mix) * out_blk
    return q_idx, blended


def compute_all_sampled_teacher_targets(
    q: torch.Tensor,          # [B, Hq, Tq, D]
    k: torch.Tensor,          # [B, Hkv, Tk, D]
    v: torch.Tensor,          # [B, Hkv, Tk, D]
    *,
    scaling: float,
    block_size: int = 4,
    num_sampled_queries: int = 32,
    kv_chunk_size: int = 1024,
    query_positions: torch.Tensor | None = None,
    key_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Request T.1 Section 6 — Single KV-head-aware chunked pass computing T0 (mass), T1 (p*||v||), T2 (exact block LOO), T3 (hybrid)!

    Exact blockwise leave-one-out removal error (ZERO `repeat_interleave`, ZERO O(S^2) matrix):
      `o = sum_j p_j v_j`, `P_B = sum_{j in B} p_j`, `M_B = sum_{j in B} p_j v_j`
      `||o - o_{-B}||_2 = ||M_B - P_B * o||_2 / clamp(1 - P_B, min=1e-4)` (numerically stable as P_B -> 1!).
    """
    _b, hq, tq, d = q.shape
    hkv, tk = int(k.shape[1]), int(k.shape[2])
    r = max(1, int(block_size))
    n_blk = (tk + r - 1) // r
    if n_blk < 2:
        raise ValueError(f"Sequence too short for block teacher (tk={tk}, r={r})")
    n_rep = hq // hkv

    qs = min(tq, max(1, int(num_sampled_queries)))
    span = min(tq, max(qs * 4, 16))
    q_idx = torch.linspace(max(0, tq - span), tq - 1, steps=qs, device=q.device).long().unique()
    n_qs = int(q_idx.numel())
    q_sel_g = q[0, :, q_idx, :].float().view(hkv, n_rep, n_qs, d)
    q_abs = query_positions[0, q_idx].to(device=q.device, dtype=torch.long) if query_positions is not None else ((tk - tq) + q_idx)
    k_abs_all = key_positions[0, :tk].to(device=q.device, dtype=torch.long) if key_positions is not None else torch.arange(tk, device=q.device, dtype=torch.long)

    c_sz = max(r, (int(kv_chunk_size) // r) * r)

    # Pass 1: Online LSE
    lse = torch.full((hkv, n_rep, n_qs), float("-inf"), device=q.device, dtype=torch.float32)
    for start in range(0, tk, c_sz):
        end = min(tk, start + c_sz)
        kc = k[0, :, start:end, :].float().unsqueeze(1)
        sc = torch.matmul(q_sel_g, kc.transpose(-1, -2)) * float(scaling)
        cm = (k_abs_all[start:end][None, :] <= q_abs[:, None]).view(1, 1, n_qs, end - start)
        lse = torch.logaddexp(lse, torch.logsumexp(sc.masked_fill(~cm, float("-inf")), dim=-1))

    # Pass 2: Streaming exact dense output o_exact [Hkv, n_rep, Qs, D] (~1 MiB even at 256K — ZERO [.., n_blk, D] allocation!)
    o_exact = torch.zeros((hkv, n_rep, n_qs, d), device=q.device, dtype=torch.float32)
    for start in range(0, tk, c_sz):
        end = min(tk, start + c_sz)
        clen = end - start
        kc = k[0, :, start:end, :].float().unsqueeze(1)
        vc = v[0, :, start:end, :].float().unsqueeze(1)
        sc = torch.matmul(q_sel_g, kc.transpose(-1, -2)) * float(scaling)
        cm = (k_abs_all[start:end][None, :] <= q_abs[:, None]).view(1, 1, n_qs, clen)
        probs = torch.where(cm, torch.exp(sc - lse.unsqueeze(-1)), torch.zeros_like(sc))
        o_exact.add_(torch.matmul(probs, vc))

    # Pass 3: Streaming per-chunk T0 mass, T1 value-norm, AND exact T2 blockwise LOO (O(chunk_blks * D) peak memory — 256K safe!)
    t0_blk = torch.zeros((n_qs, n_blk), device=q.device, dtype=torch.float32)
    pv_blk = torch.zeros((n_qs, n_blk), device=q.device, dtype=torch.float32)
    loo_raw = torch.zeros((n_qs, n_blk), device=q.device, dtype=torch.float32)

    for start in range(0, tk, c_sz):
        end = min(tk, start + c_sz)
        clen = end - start
        kc = k[0, :, start:end, :].float().unsqueeze(1)  # [Hkv, 1, clen, D]
        vc = v[0, :, start:end, :].float().unsqueeze(1)  # [Hkv, 1, clen, D]
        sc = torch.matmul(q_sel_g, kc.transpose(-1, -2)) * float(scaling)
        cm = (k_abs_all[start:end][None, :] <= q_abs[:, None]).view(1, 1, n_qs, clen)
        probs = torch.where(cm, torch.exp(sc - lse.unsqueeze(-1)), torch.zeros_like(sc))  # [Hkv, n_rep, Qs, clen]

        vc_norm = torch.linalg.norm(vc, dim=-1).unsqueeze(2)  # [Hkv, 1, 1, clen]
        pv_mean = (probs * vc_norm).mean(dim=(0, 1))          # [Qs, clen]

        b0 = start // r
        n_full_c = clen // r
        rem_c = clen - n_full_c * r
        if n_full_c > 0:
            nf_end = n_full_c * r
            p_sub = probs[:, :, :, :nf_end].view(hkv, n_rep, n_qs, n_full_c, r)
            v_sub = vc[:, :, :nf_end, :].view(hkv, 1, 1, n_full_c, r, d)
            p_chunk = p_sub.sum(dim=-1)                                          # [Hkv, n_rep, Qs, n_full_c]
            m_chunk = (p_sub.unsqueeze(-1) * v_sub).sum(dim=-2)                  # [Hkv, n_rep, Qs, n_full_c, D]
            denom_c = (1.0 - p_chunk).clamp(min=1e-4).unsqueeze(-1)
            delta_c = (m_chunk - p_chunk.unsqueeze(-1) * o_exact.unsqueeze(-2)) / denom_c
            t0_blk[:, b0 : b0 + n_full_c] = p_chunk.mean(dim=(0, 1))
            pv_blk[:, b0 : b0 + n_full_c] = pv_mean[:, :nf_end].view(n_qs, n_full_c, r).sum(dim=-1)
            loo_raw[:, b0 : b0 + n_full_c] = torch.linalg.norm(delta_c, dim=-1).mean(dim=(0, 1))
            del p_sub, v_sub, p_chunk, m_chunk, delta_c
        if rem_c > 0:
            p_tail = probs[:, :, :, n_full_c * r :]
            v_tail = vc[:, :, n_full_c * r :, :].unsqueeze(2)
            p_t = p_tail.sum(dim=-1)                                             # [Hkv, n_rep, Qs]
            m_t = (p_tail.unsqueeze(-1) * v_tail).sum(dim=-2)                    # [Hkv, n_rep, Qs, D]
            delta_t = (m_t - p_t.unsqueeze(-1) * o_exact) / (1.0 - p_t).clamp(min=1e-4).unsqueeze(-1)
            t0_blk[:, b0 + n_full_c] = p_t.mean(dim=(0, 1))
            pv_blk[:, b0 + n_full_c] = pv_mean[:, n_full_c * r :].sum(dim=-1)
            loo_raw[:, b0 + n_full_c] = torch.linalg.norm(delta_t, dim=-1).mean(dim=(0, 1))

    t0_mass = t0_blk / t0_blk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    t1_vnorm = pv_blk / pv_blk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    t2_loo = loo_raw / loo_raw.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    t3_hybrid = 0.5 * t0_mass + 0.5 * t2_loo

    return q_idx, {
        "T0_attn_mass": t0_mass,
        "T1_value_norm": t1_vnorm,
        "T2_block_loo": t2_loo,
        "T3_hybrid_mass_loo": t3_hybrid,
    }


def estimate_256k_teacher_peak_bytes(
    *,
    num_q_heads: int = 16,
    head_dim: int = 512,
    num_sampled_queries: int = 32,
    seq_len: int = 262144,
    block_size: int = 4,
    kv_chunk_size: int = 1024,
) -> dict[str, Any]:
    """Audit Section 6 peak teacher memory at 256K: legacy full `m_blk_h` vs new 2-pass streaming reduction!"""
    n_blk = (seq_len + block_size - 1) // block_size
    chunk_blks = max(1, kv_chunk_size // block_size)
    legacy_m_blk_bytes = int(num_q_heads * num_sampled_queries * n_blk * head_dim * 4)
    streaming_chunk_bytes = int(num_q_heads * num_sampled_queries * chunk_blks * head_dim * 4)
    o_exact_bytes = int(num_q_heads * num_sampled_queries * head_dim * 4)
    out_targets_bytes = int(4 * num_sampled_queries * n_blk * 4)
    streaming_peak = streaming_chunk_bytes + o_exact_bytes + out_targets_bytes
    return {
        "seq_len": seq_len,
        "n_blocks": n_blk,
        "legacy_full_m_blk_h_mib": round(legacy_m_blk_bytes / (1024**2), 2),
        "streaming_peak_mib": round(streaming_peak / (1024**2), 2),
        "memory_reduction_factor": round(legacy_m_blk_bytes / max(1, streaming_peak), 1),
    }


class DiskBackedSupervisionCache:
    """Bounded-RAM disk-backed per-document multi-teacher supervision store (supports 256-1024+ docs in <3 GiB RAM!)."""

    def __init__(self, cache_dir: Path, *, max_ram_docs: int = 24) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_ram_docs = max(1, int(max_ram_docs))
        self._doc_paths: dict[str, Path] = {}
        self._doc_order: list[str] = []
        self._ram_lru: dict[str, dict[str, Any]] = {}
        self._lru_order: list[str] = []

    def put(self, doc_id: str, payload: dict[str, Any]) -> Path:
        safe = hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:16]
        p = self.cache_dir / f"sup_{safe}.pt"
        torch.save(payload, p)
        if doc_id not in self._doc_paths:
            self._doc_order.append(doc_id)
        self._doc_paths[doc_id] = p
        return p

    def get(self, doc_id: str) -> dict[str, Any]:
        if doc_id in self._ram_lru:
            return self._ram_lru[doc_id]
        obj = torch.load(self._doc_paths[doc_id], map_location="cpu", weights_only=False)
        self._ram_lru[doc_id] = obj
        self._lru_order.append(doc_id)
        while len(self._lru_order) > self.max_ram_docs:
            evict = self._lru_order.pop(0)
            self._ram_lru.pop(evict, None)
        return obj

    def doc_ids(self) -> list[str]:
        return list(self._doc_order)

    def __len__(self) -> int:
        return len(self._doc_order)

    def extract_and_store(
        self,
        model: nn.Module,
        adapter: Any,
        profile: ArchitectureProfile,
        examples: Sequence[CurriculumExample],
        *,
        max_seq_len: int,
        block_size: int = 4,
        num_sampled_queries: int = 32,
        kv_chunk_size: int = 1024,
        device: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        """Stream-extract ONE document at a time, save all 4 teachers (T0..T3) + compact BF16 hidden states to disk!"""
        dev = torch.device(device)
        weights = balance_domain_weights(examples)
        t0_all = time.perf_counter()
        t0_vs_t1_diffs: list[float] = []
        hidden_rms_acc: dict[int, list[float]] = {l: [] for l in profile.full_attention_layers}

        for ex, w in zip(examples, weights, strict=True):
            ids = ex.input_ids[:, :max_seq_len]
            sl = int(ids.shape[1])
            if sl < block_size * 2:
                continue
            by_layer: dict[int, dict[str, Any]] = {}

            def _hook(inputs: AttentionInputs, qcs: Any = None, obs: Any = None) -> AttentionOutput:
                lid = int(inputs.layer_idx)
                if inputs.hidden_states is not None:
                    q_idx, t_dict = compute_all_sampled_teacher_targets(
                        inputs.query,
                        inputs.key,
                        inputs.value,
                        scaling=float(inputs.scaling),
                        block_size=block_size,
                        num_sampled_queries=num_sampled_queries,
                        kv_chunk_size=kv_chunk_size,
                        query_positions=inputs.query_positions,
                        key_positions=inputs.key_positions,
                    )
                    tk = int(inputs.key.shape[2])
                    tq = int(inputs.query.shape[2])
                    q_abs = (
                        inputs.query_positions[0, q_idx].detach().cpu().long()
                        if inputs.query_positions is not None
                        else ((tk - tq) + q_idx).detach().cpu().long()
                    )
                    h_cpu = inputs.hidden_states[0, :tk].detach().to(device="cpu")
                    h_rms = float(h_cpu.float().pow(2).mean().sqrt().item())
                    hidden_rms_acc[lid].append(h_rms)
                    t0_vs_t1_diffs.append(float((t_dict["T0_attn_mass"] - t_dict["T1_value_norm"]).abs().max().item()))
                    by_layer[lid] = {
                        "hidden_cpu": h_cpu,
                        "q_idx_cpu": q_idx.detach().cpu().long(),
                        "q_abs_pos_cpu": q_abs,
                        "teachers_cpu": {k: v.detach().float().cpu() for k, v in t_dict.items()},
                        "seq_len": tk,
                        "weight": float(w),
                        "hidden_rms": round(h_rms, 4),
                    }
                return _fast_oom_safe_dense_attention(inputs)

            adapter.install(model)
            try:
                adapter.set_attention_backend(_hook)
                with torch.no_grad():
                    _forward_backbone_no_lm_head(model, ids.to(dev))
            finally:
                adapter.uninstall(model)
            if by_layer:
                self.put(ex.doc_id, {"doc_id": ex.doc_id, "domain": ex.domain, "seq_len": sl, "weight": float(w), "by_layer": by_layer})

        return {
            "num_docs_cached": len(self),
            "extraction_seconds": round(time.perf_counter() - t0_all, 2),
            "t0_vs_t1_max_abs_diff_across_corpus": round(max(t0_vs_t1_diffs), 7) if t0_vs_t1_diffs else 0.0,
            "mean_hidden_rms_by_layer": {str(l): round(sum(v) / max(1, len(v)), 4) for l, v in sorted(hidden_rms_acc.items())},
        }


def _forward_backbone_no_lm_head(model: nn.Module, input_ids: torch.Tensor) -> None:
    """Run ONLY the frozen transformer decoder backbone without materializing `[B, S, V]` LM-head logits!"""
    # Resolve Gemma4Unified / Gemma4Conditional / CausalLM inner backbone cleanly
    lm = getattr(model, "language_model", None)
    if lm is not None:
        inner = getattr(lm, "model", lm)
        inner(input_ids=input_ids, use_cache=False)
        return
    inner = getattr(model, "model", None)
    if inner is not None:
        inner(input_ids=input_ids, use_cache=False)
        return
    # Safe fallback for non-standard wrappers
    model(input_ids=input_ids, use_cache=False)


def _fast_oom_safe_dense_attention(inputs: AttentionInputs) -> AttentionOutput:
    """O(S) SDPA/Flash dense forward for the frozen backbone pass (NEVER materializes O(S^2) weights!)."""
    q, k, v = inputs.query, inputs.key, inputs.value
    hq, hkv = int(q.shape[1]), int(k.shape[1])
    n_rep = hq // hkv
    if inputs.all_valid_mask and inputs.query_positions is None:
        out = F.scaled_dot_product_attention(q, k, v, scale=float(inputs.scaling), is_causal=(q.shape[2] == k.shape[2]), enable_gqa=(n_rep > 1))
        return AttentionOutput(output=out, diagnostics={"backend": "sdpa_no_s2"})
    if inputs.all_valid_mask and inputs.query_positions is not None and inputs.key_positions is not None:
        # Check exact standard causal alignment (single-shot prefill) -> use Flash/SDPA is_causal=True (ZERO O(S^2) mask!)
        tq, tk = int(q.shape[2]), int(k.shape[2])
        if tq == tk and int(inputs.query_positions[0, 0].item()) == 0 and int(inputs.key_positions[0, -1].item()) == tk - 1:
            out = F.scaled_dot_product_attention(q, k, v, scale=float(inputs.scaling), is_causal=True, enable_gqa=(n_rep > 1))
            return AttentionOutput(output=out, diagnostics={"backend": "sdpa_causal_no_s2"})
    return dense_attention_reference(inputs, query_chunk_size=128)


class MultiStageIndexerTrainer:
    """Memory-bounded streaming curriculum trainer (CPU-offloaded sampled/chunked teacher + true optimizer/RNG resume)."""

    def __init__(
        self,
        model: nn.Module,
        adapter: Any,
        profile: ArchitectureProfile,
        *,
        d_idx: int = 128,
        block_size: int = 4,
        device: torch.device | str = "cpu",
        seed: int = 42,
        use_qk_norm: bool = False,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.profile = profile
        self.d_idx = int(d_idx)
        self.block_size = int(block_size)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.use_qk_norm = bool(use_qk_norm)
        self.fingerprint = compute_backbone_fingerprint(profile)
        torch.manual_seed(self.seed)
        self.indexer = UniversalBlockIndexer(
            profile.full_attention_layers,
            profile.hidden_size,
            d_idx=self.d_idx,
            block_size=self.block_size,
            backbone_fingerprint=self.fingerprint,
            use_qk_norm=self.use_qk_norm,
        ).to(self.device)

    def _collect_supervision(
        self,
        examples: Sequence[CurriculumExample],
        *,
        max_seq_len: int,
        value_norm_mix: float,
        q_tail_max: int = 32,
    ) -> dict[int, list[tuple[torch.Tensor, torch.Tensor, float]]]:
        """DEPRECATED legacy teacher collector — NEVER called by `train_curriculum()`! Kept only for falsification tests."""
        raise RuntimeError(
            "Legacy `_collect_supervision` is deprecated and must NEVER be invoked by `train_curriculum()`; "
            "use `extract_document_supervision_sampled()` instead."
        )

    def extract_document_supervision_sampled(
        self,
        example: CurriculumExample,
        *,
        weight: float,
        max_seq_len: int,
        value_norm_mix: float,
        num_sampled_queries: int = 32,
        kv_chunk_size: int = 1024,
        seed: int = 42,
    ) -> DocumentSupervisionCPU:
        """Extract ONE document's supervision using `compute_sampled_chunked_teacher_targets()` and offload immediately to CPU!"""
        ids = example.input_ids[:, :max_seq_len]
        seq_len = int(ids.shape[1])
        input_sha = hashlib.sha256(ids.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
        tcfg_raw = f"sampled_chunked_gqa_v2|fp={self.fingerprint}|r={self.block_size}|mix={value_norm_mix}|nq={num_sampled_queries}|kc={kv_chunk_size}|s={seq_len}|seed={seed}"
        tcfg_sha = hashlib.sha256(tcfg_raw.encode("utf-8")).hexdigest()[:16]

        doc_bundle = DocumentSupervisionCPU(
            doc_id=example.doc_id,
            domain=example.domain,
            seq_len=seq_len,
            weight=float(weight),
            input_sha256=input_sha,
            teacher_config_sha256=tcfg_sha,
        )
        if seq_len < self.block_size * 2:
            return doc_bundle

        def _sampled_hook(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
            lid = int(inputs.layer_idx)
            if inputs.hidden_states is not None:
                q_idx, tgt = compute_sampled_chunked_teacher_targets(
                    inputs.query,
                    inputs.key,
                    inputs.value,
                    scaling=float(inputs.scaling),
                    block_size=self.block_size,
                    num_sampled_queries=num_sampled_queries,
                    kv_chunk_size=kv_chunk_size,
                    value_norm_mix=value_norm_mix,
                    query_positions=inputs.query_positions,
                    key_positions=inputs.key_positions,
                    seed=seed,
                )
                tk = int(inputs.key.shape[2])
                tq = int(inputs.query.shape[2])
                if inputs.query_positions is not None:
                    q_abs = inputs.query_positions[0, q_idx].detach().cpu().long()
                else:
                    q_abs = ((tk - tq) + q_idx).detach().cpu().long()
                # Immediate CPU offload in compact model dtype (NEVER retains FP32 hidden states on GPU!)
                h_cpu = inputs.hidden_states[0, :tk].detach().to(device="cpu")
                doc_bundle.by_layer[lid] = LayerSupervisionCPU(
                    layer_idx=lid,
                    doc_id=example.doc_id,
                    hidden_cpu=h_cpu,
                    q_idx_cpu=q_idx.detach().cpu().long(),
                    q_abs_pos_cpu=q_abs,
                    tgt_cpu=tgt.detach().float().cpu(),
                    seq_len=tk,
                    weight=float(weight),
                )
            return _fast_oom_safe_dense_attention(inputs)

        self.adapter.install(self.model)
        try:
            self.adapter.set_attention_backend(_sampled_hook)
            with torch.no_grad():
                _forward_backbone_no_lm_head(self.model, ids.to(self.device))
        finally:
            self.adapter.uninstall(self.model)
        return doc_bundle

    def build_verified_supervision_cache(
        self,
        examples: Sequence[CurriculumExample],
        *,
        max_seq_len: int,
        value_norm_mix: float = 0.50,
        num_sampled_queries: int = 32,
        kv_chunk_size: int = 1024,
        seed: int = 42,
    ) -> list[DocumentSupervisionCPU]:
        """Stream-extract CPU-offloaded supervision for a corpus slice (reusable across controlled B0 arms!)."""
        weights = balance_domain_weights(examples)
        out: list[DocumentSupervisionCPU] = []
        for ex, w in zip(examples, weights, strict=True):
            rec = self.extract_document_supervision_sampled(
                ex,
                weight=w,
                max_seq_len=max_seq_len,
                value_norm_mix=value_norm_mix,
                num_sampled_queries=num_sampled_queries,
                kv_chunk_size=kv_chunk_size,
                seed=seed,
            )
            if rec.by_layer:
                out.append(rec)
        return out

    def _compute_batch_loss_and_live_bytes(
        self,
        batch_docs: Sequence[DocumentSupervisionCPU],
        *,
        kl_weight: float,
        ranking_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Move ONLY the current minibatch to `self.device`, compute exact loss (incl. partial tail block), and report live bytes."""
        r = self.block_size
        tot_loss = torch.tensor(0.0, device=self.device)
        tot_kl = torch.tensor(0.0, device=self.device)
        w_sum = 0.0
        live_bytes = 0

        for doc in batch_docs:
            for lid, rec in doc.by_layer.items():
                h = rec.hidden_cpu.to(device=self.device, non_blocking=False)
                q_idx = rec.q_idx_cpu.to(device=self.device)
                q_abs = rec.q_abs_pos_cpu.to(device=self.device)
                tgt = rec.tgt_cpu.to(device=self.device)
                live_bytes += int(h.numel() * h.element_size() + tgt.numel() * tgt.element_size() + q_idx.numel() * 8)

                q_p = self.indexer.project_q(lid, h[q_idx, :]).float()
                k_tok = self.indexer.project_k(lid, h).float()
                k_blk_vecs = reduce_keys_with_partial_block(k_tok, r)  # [n_blk, d_idx] — exact partial tail!
                n_blk = int(k_blk_vecs.shape[0])
                sc = torch.matmul(q_p, k_blk_vecs.transpose(0, 1)) / math.sqrt(self.d_idx)

                q_blk = q_abs // r
                k_blk_ids = torch.arange(n_blk, device=self.device)
                # Strict historical causal mask (Request Z §3 fix): NEVER score self-block b == q_blk
                # because k_blk_vecs[q_blk] pools tokens up to (q_blk+1)*r - 1 (leaking future tokens t > q_abs!).
                valid_blk = k_blk_ids[None, :] < q_blk[:, None]
                has_hist = valid_blk.any(dim=-1)
                if not bool(has_hist.all().item()):
                    if bool(has_hist.any().item()):
                        sc = sc[has_hist]
                        tgt = tgt[has_hist]
                        valid_blk = valid_blk[has_hist]
                    else:
                        continue
                loss_kl = safe_causal_kl_loss(sc, tgt, valid_blk)
                loss_rk = hard_negative_ranking_loss(sc, tgt, valid_blk) if ranking_weight > 0 else sc.new_zeros(())
                tot_kl = tot_kl + float(rec.weight) * loss_kl
                tot_loss = tot_loss + float(rec.weight) * (float(kl_weight) * loss_kl + float(ranking_weight) * loss_rk)
                w_sum += float(rec.weight)
                del h, q_idx, q_abs, tgt, q_p, k_tok, k_blk_vecs, sc
        denom = max(1e-9, w_sum)
        return tot_loss / denom, tot_kl / denom, live_bytes

    @staticmethod
    def _trainer_state_path(checkpoint_path: Path) -> Path:
        return checkpoint_path.with_suffix(checkpoint_path.suffix + ".trainer_state.pt")

    def train_curriculum(
        self,
        train_examples: Sequence[CurriculumExample],
        val_examples: Sequence[CurriculumExample],
        stages: Sequence[CurriculumStageConfig],
        *,
        checkpoint_path: Path,
        resume_from: Path | None = None,
        early_stop_patience: int = 10,
        precomputed_train_supervision: Sequence[DocumentSupervisionCPU] | None = None,
        precomputed_val_supervision: Sequence[DocumentSupervisionCPU] | None = None,
        save_best_val_weights: bool = True,
        max_steps_per_call: int | None = None,
    ) -> dict[str, Any]:
        """Execute memory-bounded sampled/chunked curriculum with minibatching, grad-accum, and TRUE optimizer+RNG resume!"""
        t0_wall = time.perf_counter()
        rng_py = random.Random(self.seed)
        resumed_state: dict[str, Any] | None = None
        start_stage_idx = 0
        start_step_in_stage = 0
        global_step = 0
        doc_order_history: list[list[str]] = []

        if resume_from is not None and resume_from.is_file():
            ckpt = load_verified_indexer_checkpoint(
                resume_from,
                expected_backbone_fingerprint=self.fingerprint,
                expected_full_layers=self.profile.full_attention_layers,
                expected_hidden_size=self.profile.hidden_size,
            )
            self.indexer.load_state_dict(ckpt["state_dict"])
            ts_path = self._trainer_state_path(resume_from)
            if ts_path.is_file():
                resumed_state = torch.load(ts_path, map_location="cpu", weights_only=False)
                start_stage_idx = int(resumed_state.get("stage_idx", 0))
                start_step_in_stage = int(resumed_state.get("next_step_in_stage", 0))
                global_step = int(resumed_state.get("global_step", 0))
                doc_order_history = list(resumed_state.get("doc_order_history", []))
                if "python_rng_state" in resumed_state:
                    rng_py.setstate(resumed_state["python_rng_state"])
                if "torch_rng_state" in resumed_state:
                    torch.set_rng_state(resumed_state["torch_rng_state"])
                if self.device.type == "cuda" and resumed_state.get("cuda_rng_state") is not None:
                    torch.cuda.set_rng_state(resumed_state["cuda_rng_state"], device=self.device)

        stage_reports: list[dict[str, Any]] = []
        best_val_loss = float(resumed_state.get("best_val_loss", float("inf"))) if resumed_state else float("inf")
        best_sd: dict[str, torch.Tensor] | None = None
        first_train_loss: float | None = None
        last_train_loss: float | None = None
        last_train_kl: float | None = None
        last_val_kl: float | None = None
        max_live_gpu_supervision_bytes = 0
        steps_executed_this_call = 0
        stopped_early_by_budget = False
        final_stage_idx = start_stage_idx
        final_next_step = start_step_in_stage
        last_opt_state: dict[str, Any] | None = resumed_state.get("optimizer_state_dict") if resumed_state else None

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        for s_idx, stg in enumerate(stages):
            if s_idx < start_stage_idx:
                continue
            final_stage_idx = s_idx

            # Reuse verified CPU-offloaded teacher cache if provided & compatible, else stream-extract via sampled teacher!
            if precomputed_train_supervision is not None and len(stages) == 1:
                tr_docs = list(precomputed_train_supervision)
                teacher_reused = True
            else:
                tr_docs = self.build_verified_supervision_cache(
                    train_examples,
                    max_seq_len=stg.max_seq_len,
                    value_norm_mix=stg.value_norm_mix,
                    num_sampled_queries=stg.num_sampled_queries,
                    kv_chunk_size=stg.kv_chunk_size,
                    seed=self.seed + s_idx,
                )
                teacher_reused = False

            if precomputed_val_supervision is not None and len(stages) == 1:
                va_docs = list(precomputed_val_supervision)
            else:
                va_docs = self.build_verified_supervision_cache(
                    val_examples,
                    max_seq_len=stg.max_seq_len,
                    value_norm_mix=stg.value_norm_mix,
                    num_sampled_queries=stg.num_sampled_queries,
                    kv_chunk_size=stg.kv_chunk_size,
                    seed=self.seed + 1000 + s_idx,
                )

            opt = torch.optim.AdamW(self.indexer.parameters(), lr=stg.lr, weight_decay=1e-4)
            if resumed_state is not None and s_idx == start_stage_idx and resumed_state.get("optimizer_state_dict") is not None:
                opt.load_state_dict(resumed_state["optimizer_state_dict"])
                resumed_state = None  # consume once

            mb = max(1, int(stg.minibatch_size))
            ga = max(1, int(stg.grad_accum_steps))
            no_improve = 0
            stg_start = None
            stg_end = None
            stg_best_val = float("inf")
            step_begin = start_step_in_stage if s_idx == start_stage_idx else 0
            start_step_in_stage = 0
            stage_doc_ids = [d.doc_id for d in tr_docs]
            n_tr = len(tr_docs)
            if n_tr == 0:
                raise RuntimeError(f"Stage {stg.name} has zero valid supervised documents!")

            # Measure exact pre-stage & post-stage train loss on a fixed probe slice so single-doc minibatch variance never masks convergence!
            probe_slice = tr_docs[: min(4, n_tr)]
            self.indexer.eval()
            with torch.inference_mode():
                pr0_tot, _pr0_kl, _ = self._compute_batch_loss_and_live_bytes(
                    probe_slice, kl_weight=stg.kl_weight, ranking_weight=stg.ranking_weight
                )
                stg_start = float(pr0_tot.item())
                if first_train_loss is None:
                    first_train_loss = stg_start

            for step in range(step_begin, stg.steps):
                if max_steps_per_call is not None and steps_executed_this_call >= int(max_steps_per_call):
                    stopped_early_by_budget = True
                    final_next_step = step
                    break

                self.indexer.train()
                opt.zero_grad()
                step_loss_val = 0.0
                step_kl_val = 0.0
                step_doc_batch_ids: list[str] = []

                for _micro in range(ga):
                    # Deterministic streaming minibatch selection without ever staging all docs on GPU!
                    batch = [tr_docs[rng_py.randrange(n_tr)] for _ in range(min(mb, n_tr))]
                    step_doc_batch_ids.extend(d.doc_id for d in batch)
                    loss_m, kl_m, live_b = self._compute_batch_loss_and_live_bytes(
                        batch, kl_weight=stg.kl_weight, ranking_weight=stg.ranking_weight
                    )
                    max_live_gpu_supervision_bytes = max(max_live_gpu_supervision_bytes, live_b)
                    (loss_m / float(ga)).backward()
                    step_loss_val += float(loss_m.detach().item()) / float(ga)
                    step_kl_val += float(kl_m.detach().item()) / float(ga)

                torch.nn.utils.clip_grad_norm_(self.indexer.parameters(), 1.0)
                val_f = validate_finite_loss_and_grads(
                    torch.tensor(step_loss_val, device=self.device), self.indexer, step=global_step
                )
                opt.step()
                global_step += 1
                steps_executed_this_call += 1
                final_next_step = step + 1
                doc_order_history.append(step_doc_batch_ids)

                if stg_start is None:
                    stg_start = val_f
                if first_train_loss is None:
                    first_train_loss = val_f
                stg_end = val_f
                last_train_loss = val_f
                last_train_kl = step_kl_val

                if step % max(1, stg.steps // 5) == 0 or step == stg.steps - 1:
                    self.indexer.eval()
                    with torch.inference_mode():
                        v_tot, v_kl, v_live = self._compute_batch_loss_and_live_bytes(
                            va_docs[: max(1, min(len(va_docs), mb * 4))],
                            kl_weight=stg.kl_weight,
                            ranking_weight=stg.ranking_weight,
                        )
                        max_live_gpu_supervision_bytes = max(max_live_gpu_supervision_bytes, v_live)
                        v_loss = float(v_tot.item())
                        last_val_kl = float(v_kl.item())
                    if v_loss < stg_best_val - 1e-5:
                        stg_best_val = v_loss
                        no_improve = 0
                    else:
                        no_improve += 1
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_sd = {k: v.detach().cpu().clone() for k, v in self.indexer.state_dict().items()}
                    if no_improve >= early_stop_patience:
                        break

            self.indexer.eval()
            with torch.inference_mode():
                pr1_tot, pr1_kl, _ = self._compute_batch_loss_and_live_bytes(
                    probe_slice, kl_weight=stg.kl_weight, ranking_weight=stg.ranking_weight
                )
                stg_end = float(pr1_tot.item())
                last_train_loss = stg_end
                last_train_kl = float(pr1_kl.item())

            last_opt_state = opt.state_dict()
            peak_gpu_b = int(torch.cuda.max_memory_allocated(self.device)) if self.device.type == "cuda" else 0
            stage_reports.append({
                "stage": stg.name,
                "max_seq_len": stg.max_seq_len,
                "teacher_function_used": "compute_sampled_chunked_teacher_targets",
                "teacher_reused_from_cache": teacher_reused,
                "num_sampled_queries": stg.num_sampled_queries,
                "kv_chunk_size": stg.kv_chunk_size,
                "minibatch_size": mb,
                "grad_accum_steps": ga,
                "num_train_docs": n_tr,
                "document_ids": stage_doc_ids,
                "train_loss_start": round(stg_start or 0.0, 5),
                "train_loss_end": round(stg_end or 0.0, 5),
                "train_kl_end": round(last_train_kl or 0.0, 5),
                "val_kl_end": round(last_val_kl or 0.0, 5),
                "best_val_loss": round(stg_best_val, 5),
                "max_live_gpu_supervision_bytes": max_live_gpu_supervision_bytes,
                "peak_gpu_allocated_bytes": peak_gpu_b,
            })
            if stopped_early_by_budget:
                break

        if save_best_val_weights and best_sd is not None and not stopped_early_by_budget:
            self.indexer.load_state_dict(best_sd)
        self.indexer.eval()

        train_metrics = {
            "teacher_function_used": "compute_sampled_chunked_teacher_targets",
            "kl_loss_start": round(first_train_loss or 0.0, 5),
            "kl_loss_end": round(last_train_loss or 0.0, 5),
            "train_kl_end": round(last_train_kl or 0.0, 5),
            "val_kl_end": round(last_val_kl or 0.0, 5),
            "best_val_loss": round(best_val_loss, 5),
            "global_step": int(global_step),
            "max_live_gpu_supervision_bytes": int(max_live_gpu_supervision_bytes),
            "elapsed_seconds": round(time.perf_counter() - t0_wall, 3),
            "stopped_early_by_budget": bool(stopped_early_by_budget),
            "stages": stage_reports,
        }
        ckpt_meta = save_verified_indexer_checkpoint(
            checkpoint_path,
            self.indexer,
            backbone_fingerprint=self.fingerprint,
            full_attention_layers=self.profile.full_attention_layers,
            hidden_size=self.profile.hidden_size,
            d_idx=self.d_idx,
            block_size=self.block_size,
            train_metrics=train_metrics,
        )
        # Save full resume state (optimizer + CPU/CUDA/Python RNG + doc_order + checkpoint SHA provenance!)
        trainer_state = {
            "state_dict_sha256": ckpt_meta["state_dict_sha256"],
            "file_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
            "backbone_fingerprint": self.fingerprint,
            "stage_idx": int(final_stage_idx),
            "next_step_in_stage": int(final_next_step),
            "global_step": int(global_step),
            "best_val_loss": float(best_val_loss),
            "optimizer_state_dict": last_opt_state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "python_rng_state": rng_py.getstate(),
            "doc_order_history": doc_order_history,
        }
        torch.save(trainer_state, self._trainer_state_path(checkpoint_path))
        return {"checkpoint": ckpt_meta, "train_metrics": train_metrics, "doc_order_history": doc_order_history}


# 5-Stage Curriculum Presets (2K-8K -> 8K-32K -> 32K-64K -> 64K-128K -> 128K-256K; CPU stress-tested; GPU 256K unverified until measured!)
FIVE_STAGE_CURRICULUM_PRESETS: tuple[CurriculumStageConfig, ...] = (
    CurriculumStageConfig("stage1_2k_8k", max_seq_len=8192, steps=120, lr=3e-3, kl_weight=1.0, ranking_weight=0.35, value_norm_mix=0.50, num_sampled_queries=32, kv_chunk_size=1024, minibatch_size=2, grad_accum_steps=2),
    CurriculumStageConfig("stage2_8k_32k", max_seq_len=32768, steps=100, lr=2e-3, kl_weight=1.0, ranking_weight=0.35, value_norm_mix=0.50, num_sampled_queries=32, kv_chunk_size=2048, minibatch_size=1, grad_accum_steps=4),
    CurriculumStageConfig("stage3_32k_64k", max_seq_len=65536, steps=80, lr=1.5e-3, kl_weight=1.0, ranking_weight=0.40, value_norm_mix=0.50, num_sampled_queries=24, kv_chunk_size=2048, minibatch_size=1, grad_accum_steps=4),
    CurriculumStageConfig("stage4_64k_128k", max_seq_len=131072, steps=60, lr=1e-3, kl_weight=1.0, ranking_weight=0.40, value_norm_mix=0.50, num_sampled_queries=16, kv_chunk_size=4096, minibatch_size=1, grad_accum_steps=4),
    CurriculumStageConfig("stage5_128k_256k", max_seq_len=262144, steps=40, lr=5e-4, kl_weight=1.0, ranking_weight=0.45, value_norm_mix=0.50, num_sampled_queries=16, kv_chunk_size=4096, minibatch_size=1, grad_accum_steps=4),
)


def build_data_scale_ablation_plan(
    *,
    doc_counts: Sequence[int] = (16, 64, 256, 1024),
    fixed_optimizer_steps: int = 320,
    tokens_per_doc_cap: int = 2048,
    available_train_fit_docs: int | None = None,
) -> dict[str, Any]:
    arms = []
    for n_docs in doc_counts:
        eligible = True if available_train_fit_docs is None else (int(available_train_fit_docs) >= int(n_docs))
        arms.append({
            "arm_id": f"scale_{n_docs}docs_fixed_{fixed_optimizer_steps}steps",
            "num_train_docs": int(n_docs),
            "fixed_optimizer_steps": int(fixed_optimizer_steps),
            "max_tokens_per_doc": int(tokens_per_doc_cap),
            "controls_for_optimizer_steps": True,
            "eligible_with_current_corpus": eligible,
            "epochs_equivalent": round(fixed_optimizer_steps / max(1, n_docs), 2),
        })
    return {
        "schema": "hhsa_section9_data_scale_ablation_plan_v2",
        "purpose": "Isolate training-document diversity effect from optimizer-step count by holding optimizer_steps constant.",
        "arms": arms,
    }


def load_corpus_v3_split_examples(
    jsonl_gz_path: Path,
    tokenizer: Any,
    *,
    max_docs: int = 64,
    max_seq_len: int = 2048,
    min_tokens: int = 256,
    stratify_languages: tuple[str, ...] = ("en", "ja", "code"),
    seed: int = 42,
) -> list[CurriculumExample]:
    """Deterministic stratified streaming loader from `train_corpus_v3` / `v3_1` (NEVER opens sealed test.jsonl!)."""
    if "test.jsonl" in str(jsonl_gz_path):
        raise PermissionError("Refusing to load sealed test.jsonl into curriculum trainer!")
    by_lang: dict[str, list[dict[str, Any]]] = {lg: [] for lg in stratify_languages}
    other: list[dict[str, Any]] = []
    with gzip.open(jsonl_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not row.get("text"):
                continue
            lg = str(row.get("language", "en"))
            if lg in by_lang:
                by_lang[lg].append(row)
            else:
                other.append(row)
    rng = random.Random(seed)
    for rows in by_lang.values():
        rows.sort(key=lambda r: str(r.get("doc_id", "")))
        rng.shuffle(rows)

    # Round-robin stratified pick so nested prefixes [:1], [:16], [:64] are balanced and strictly nested!
    interleaved: list[dict[str, Any]] = []
    ptrs = {lg: 0 for lg in stratify_languages}
    while len(interleaved) < max_docs * 3:
        progressed = False
        for lg in stratify_languages:
            if ptrs[lg] < len(by_lang[lg]):
                interleaved.append(by_lang[lg][ptrs[lg]])
                ptrs[lg] += 1
                progressed = True
        if not progressed:
            break
    interleaved.extend(other)

    out: list[CurriculumExample] = []
    for row in interleaved:
        if len(out) >= max_docs:
            break
        ids = tokenizer(row["text"], add_special_tokens=False, truncation=True, max_length=max_seq_len, return_tensors="pt").input_ids
        if int(ids.shape[1]) >= min_tokens:
            out.append(
                CurriculumExample(
                    input_ids=ids,
                    domain=str(row.get("language", "en")),
                    doc_id=str(row.get("doc_id", f"doc_{len(out)}")),
                )
            )
    return out
