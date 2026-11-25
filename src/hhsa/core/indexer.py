"""DSA-style learnable r=1 Token Indexer, bank container, KV cache, and KL loss."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from hhsa.core.contracts import ModelSpec


@dataclass(frozen=True)
class IndexerConfig:
    """Model-agnostic hyperparameters for r=1 TokenIndexer modules."""

    num_q_heads: int = 4
    num_k_heads: int = 1
    head_dim: int = 64
    use_head_weights: bool = True
    positive_head_weights: bool = True
    use_qk_norm: bool = True
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    block_size: int = 1

    def validate(self) -> None:
        if self.block_size != 1:
            raise ValueError(f"Phase 2 TokenIndexer requires block_size=1, got {self.block_size}")
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"Indexer head_dim must be a positive even integer, got {self.head_dim}")
        if self.num_q_heads <= 0 or self.num_k_heads <= 0:
            raise ValueError("Indexer head counts must be positive")
        if self.num_q_heads % self.num_k_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by num_k_heads ({self.num_k_heads})"
            )


class IndexerRMSNorm(nn.Module):
    """Per-head RMSNorm computed in FP32 matching modern Transformer QK-Norm."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(var + self.eps)
        return (normed * self.weight.to(torch.float32)).to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_from_positions(
    x: torch.Tensor,
    positions: torch.LongTensor,
    rope_theta: float,
) -> torch.Tensor:
    """Apply standard rotary position embedding to x [B, H, T, D] using logical positions [B, T]."""
    head_dim = x.shape[-1]
    orig_dtype = x.dtype
    inv_idx = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (float(rope_theta) ** (inv_idx / float(head_dim)))

    # Clamp -1 padding sentinels to >=0; masked out keys will be excluded downstream.
    pos_fp32 = positions.to(device=x.device, dtype=torch.float32).clamp_min(0.0)
    freqs = torch.einsum("bt,f->btf", pos_fp32, inv_freq)  # [B, T, D/2]
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # [B, 1, T, D]
    cos = emb.cos()
    sin = emb.sin()
    x_fp32 = x.to(torch.float32)
    out = (x_fp32 * cos) + (_rotate_half(x_fp32) * sin)
    return out.to(orig_dtype)


class IndexerKVCache:
    """Per-request cache holding projected Indexer keys [B, Hk, Tk, d_idx] across decode steps."""

    def __init__(self) -> None:
        self._keys: dict[int, torch.Tensor] = {}

    def set_precomputed(self, layer_idx: int, keys: torch.Tensor) -> None:
        self._keys[layer_idx] = keys.detach()

    def get_precomputed(self, layer_idx: int, expected_tk: int) -> torch.Tensor:
        if layer_idx not in self._keys:
            raise KeyError(f"IndexerKVCache missing layer {layer_idx}")
        k = self._keys[layer_idx]
        if k.shape[2] != expected_tk:
            raise ValueError(
                f"IndexerKVCache layer {layer_idx} length {k.shape[2]} != expected {expected_tk}"
            )
        return k

    def update(self, layer_idx: int, new_keys: torch.Tensor, expected_tk: int) -> torch.Tensor:
        """Append `new_keys` [B, Hk, Tq, d_idx] and validate total cached length == expected_tk."""
        prev = self._keys.get(layer_idx)
        tq = new_keys.shape[2]
        if prev is None:
            if tq != expected_tk:
                raise ValueError(
                    f"Initial IndexerKVCache update len {tq} != expected Tk {expected_tk}"
                )
            full = new_keys.detach()
        elif prev.shape[0] == new_keys.shape[0] and prev.shape[2] + tq == expected_tk:
            full = torch.cat([prev, new_keys.detach()], dim=2)
        elif prev.shape[0] == new_keys.shape[0] and prev.shape[2] == expected_tk and tq == expected_tk:
            # Repeated prefill of identical sequence length overwrites cleanly
            full = new_keys.detach()
        else:
            raise ValueError(
                f"IndexerKVCache length mismatch on layer {layer_idx}: "
                f"prev={prev.shape[2]}, new={tq}, expected_tk={expected_tk}"
            )
        self._keys[layer_idx] = full
        return full

    def clear(self) -> None:
        self._keys.clear()

    def memory_bytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in self._keys.values())


class TokenIndexer(nn.Module):
    """Independent DSA-style r=1 query/key/weight projections with ReLU multi-head aggregation."""

    def __init__(self, hidden_size: int, config: IndexerConfig) -> None:
        super().__init__()
        config.validate()
        self.hidden_size = int(hidden_size)
        self.config = config
        self.num_q_heads = config.num_q_heads
        self.num_k_heads = config.num_k_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_q_heads // self.num_k_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(self.hidden_size, self.num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_k_heads * self.head_dim, bias=False)
        self.w_proj = (
            nn.Linear(self.hidden_size, self.num_q_heads, bias=True)
            if config.use_head_weights
            else None
        )
        self.q_norm = (
            IndexerRMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.use_qk_norm else None
        )
        self.k_norm = (
            IndexerRMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.use_qk_norm else None
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.q_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=0.02)
        if self.w_proj is not None:
            nn.init.normal_(self.w_proj.weight, mean=0.0, std=0.02)
            if self.config.positive_head_weights:
                nn.init.constant_(self.w_proj.bias, math.log(math.e - 1.0))
            else:
                nn.init.ones_(self.w_proj.bias)

    def _cast_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.q_proj.weight.dtype
        if hidden_states.dtype != target_dtype:
            return hidden_states.to(target_dtype)
        return hidden_states

    def project_q(
        self, hidden_states: torch.Tensor, positions: torch.LongTensor
    ) -> torch.Tensor:
        b, tq, _ = hidden_states.shape
        x = self._cast_input(hidden_states)
        q = self.q_proj(x).view(b, tq, self.num_q_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
        return apply_rope_from_positions(q, positions, self.config.rope_theta)

    def project_k(
        self, hidden_states: torch.Tensor, positions: torch.LongTensor
    ) -> torch.Tensor:
        b, tk, _ = hidden_states.shape
        x = self._cast_input(hidden_states)
        k = self.k_proj(x).view(b, tk, self.num_k_heads, self.head_dim).transpose(1, 2)
        if self.k_norm is not None:
            k = self.k_norm(k)
        return apply_rope_from_positions(k, positions, self.config.rope_theta)

    def project_w(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self.w_proj is None:
            return None
        x = self._cast_input(hidden_states)
        if self.config.positive_head_weights:
            x_fp32 = x.to(torch.float32)
            var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (x_fp32 * torch.rsqrt(var + self.config.rms_norm_eps)).to(x.dtype)
            raw_w = self.w_proj(x_norm).transpose(1, 2).to(torch.float32)
            return F.softplus(raw_w)
        return self.w_proj(x).transpose(1, 2).to(torch.float32)  # [B, Hq, Tq]

    def score_from_qk(
        self,
        q_idx: torch.Tensor,
        k_idx: torch.Tensor,
        w_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute FP32 ReLU-aggregated Indexer relevance scores [B, Tq, Tk]."""
        if self.n_rep > 1:
            b, hkv, tk, d = k_idx.shape
            k_rep = k_idx[:, :, None, :, :].expand(b, hkv, self.n_rep, tk, d).reshape(
                b, self.num_q_heads, tk, d
            )
        else:
            k_rep = k_idx
        dots = torch.matmul(q_idx.to(torch.float32), k_rep.transpose(2, 3).to(torch.float32))
        relu_dots = F.relu(dots * self.scaling)
        if w_idx is not None:
            return (relu_dots * w_idx.to(torch.float32).unsqueeze(-1)).sum(dim=1)
        return relu_dots.sum(dim=1)

    def score_chunk(
        self,
        hidden_q: torch.Tensor,
        q_pos: torch.LongTensor,
        k_idx_all: torch.Tensor,
    ) -> torch.Tensor:
        """Score query chunk [B, Tq_c, hidden] against cached keys [B, Hk, Tk, d_idx]."""
        q_idx = self.project_q(hidden_q, q_pos)
        w_idx = self.project_w(hidden_q)
        return self.score_from_qk(q_idx, k_idx_all, w_idx)


class IndexerBank(nn.Module):
    """Per-layer collection of TokenIndexers instantiated dynamically from ModelSpec."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_layers: int,
        config: IndexerConfig,
        sparse_layers: Iterable[int] | None = None,
    ) -> None:
        super().__init__()
        config.validate()
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.config = config
        if sparse_layers is None:
            layers = list(range(self.num_layers))
        else:
            layers = sorted({int(i) for i in sparse_layers})
        for idx in layers:
            if idx < 0 or idx >= self.num_layers:
                raise ValueError(f"sparse layer index {idx} out of range [0, {self.num_layers})")
        self._sparse_layers = layers
        self._sparse_set = frozenset(layers)
        self.layers = nn.ModuleDict({str(i): TokenIndexer(self.hidden_size, config) for i in layers})

    @classmethod
    def from_model_spec(
        cls,
        spec: ModelSpec,
        config: IndexerConfig,
        sparse_layers: Iterable[int] | None = None,
    ) -> IndexerBank:
        """Instantiate an IndexerBank purely from dynamic ModelSpec (no hardcoded constants)."""
        effective_cfg = IndexerConfig(
            num_q_heads=config.num_q_heads,
            num_k_heads=config.num_k_heads,
            head_dim=config.head_dim,
            use_head_weights=config.use_head_weights,
            positive_head_weights=config.positive_head_weights,
            use_qk_norm=config.use_qk_norm,
            rope_theta=float(spec.rope_theta) if spec.rope_theta is not None else config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            block_size=config.block_size,
        )
        return cls(
            hidden_size=spec.hidden_size,
            num_layers=spec.num_layers,
            config=effective_cfg,
            sparse_layers=sparse_layers,
        )

    @property
    def layer_indices(self) -> list[int]:
        return list(self._sparse_layers)

    def has_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._sparse_set

    def get_layer(self, layer_idx: int) -> TokenIndexer:
        return self.layers[str(int(layer_idx))]  # type: ignore[return-value]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def kv_bytes_per_token(self, dtype: torch.dtype = torch.bfloat16) -> int:
        elem_size = torch.tensor([], dtype=dtype).element_size()
        return len(self._sparse_layers) * self.config.num_k_heads * self.config.head_dim * elem_size

    def save_checkpoint(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "config": asdict(self.config),
            "sparse_layers": self._sparse_layers,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls, path: Path, map_location: str | torch.device = "cpu"
    ) -> tuple[IndexerBank, dict[str, Any]]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        cfg_dict = dict(payload["config"])
        cfg_dict.setdefault("positive_head_weights", False)
        cfg = IndexerConfig(**cfg_dict)
        bank = cls(
            hidden_size=int(payload["hidden_size"]),
            num_layers=int(payload["num_layers"]),
            config=cfg,
            sparse_layers=payload["sparse_layers"],
        )
        bank.load_state_dict(payload["state_dict"])
        return bank, dict(payload.get("metadata", {}))


def compute_indexer_kl_loss(
    indexer_scores: torch.Tensor,
    teacher_probs: torch.Tensor,
    effective_mask: torch.BoolTensor,
) -> tuple[torch.Tensor, int]:
    """Compute NaN-free FP32 KL(teacher || softmax(indexer_scores)) sum and active row count.

    Rows with fewer than 2 valid candidate keys are excluded from the KL objective (they have
    zero information to rank or softmax entropy == 0). All-invalid rows are masked safely
    before log_softmax so backward gradients never contain NaN.
    """
    num_valid = effective_mask.sum(dim=-1)  # [B, Tq_c]
    active_rows = num_valid >= 2
    active_count = int(active_rows.sum().item())
    if active_count == 0:
        return (indexer_scores.to(torch.float32) * 0.0).sum(), 0

    scores_fp32 = indexer_scores.to(torch.float32)
    masked_logits = scores_fp32.masked_fill(~effective_mask, float("-inf"))
    # Replace completely empty rows before log_softmax so gradients remain zero rather than NaN.
    safe_logits = torch.where(active_rows.unsqueeze(-1), masked_logits, torch.zeros_like(masked_logits))
    log_q = F.log_softmax(safe_logits, dim=-1)
    safe_log_q = torch.where(effective_mask & active_rows.unsqueeze(-1), log_q, 0.0)

    p_raw = teacher_probs.detach().to(torch.float32).masked_fill(~effective_mask, 0.0)
    p_sum = p_raw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    safe_p = torch.where(effective_mask & active_rows.unsqueeze(-1), p_raw / p_sum, 0.0)
    p_log_p = torch.where(safe_p > 0.0, safe_p * torch.log(safe_p.clamp_min(1e-12)), 0.0)

    row_kl = (p_log_p - safe_p * safe_log_q).sum(dim=-1)
    kl_sum = torch.where(active_rows, row_kl, torch.zeros_like(row_kl)).sum()
    return kl_sum, active_count
