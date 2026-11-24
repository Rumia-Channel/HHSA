"""Streaming low-memory attention probability observer for Phase 0 diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class _LayerAccumulator:
    query_count: int = 0
    valid_keys_sum: float = 0.0
    head_entropy_sum: float = 0.0
    avg_head_entropy_sum: float = 0.0
    sink_mass_sum: float = 0.0
    local_mass_sums: dict[int, float] = field(default_factory=dict)
    topk_mass_all_sums: dict[int, float] = field(default_factory=dict)
    topk_mass_eligible_sums: dict[int, float] = field(default_factory=dict)
    topk_eligible_counts: dict[int, int] = field(default_factory=dict)
    k90_sum: float = 0.0
    k95_sum: float = 0.0
    inter_head_cosine_sum: float = 0.0


class AttentionObserver:
    """Collects per-layer attention distribution statistics without storing full matrices.

    All probability inputs are expected to be FP32 post-causal-softmax probabilities of
    shape [B, Hq, Tq_chunk, Tk].
    """

    def __init__(
        self,
        *,
        sink_tokens: int = 4,
        local_windows: tuple[int, ...] = (64, 128, 256),
        topk_values: tuple[int, ...] = (64, 128, 256, 512),
        min_query_pos: int = 0,
        query_stride: int = 1,
        record_last_probs: bool = False,
    ) -> None:
        if query_stride < 1:
            raise ValueError("query_stride must be >= 1")
        self.sink_tokens = sink_tokens
        self.local_windows = tuple(local_windows)
        self.topk_values = tuple(topk_values)
        self.min_query_pos = min_query_pos
        self.query_stride = query_stride
        self.record_last_probs = record_last_probs

        self._layers: dict[int, _LayerAccumulator] = {}
        self.last_probs: dict[int, list[dict[str, torch.Tensor]]] = {}

    def reset(self) -> None:
        self._layers.clear()
        self.last_probs.clear()

    def _get_acc(self, layer_idx: int) -> _LayerAccumulator:
        if layer_idx not in self._layers:
            acc = _LayerAccumulator(
                local_mass_sums={w: 0.0 for w in self.local_windows},
                topk_mass_all_sums={k: 0.0 for k in self.topk_values},
                topk_mass_eligible_sums={k: 0.0 for k in self.topk_values},
                topk_eligible_counts={k: 0 for k in self.topk_values},
            )
            self._layers[layer_idx] = acc
        return self._layers[layer_idx]

    @torch.no_grad()
    def on_attention_chunk(
        self,
        layer_idx: int,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
        probs_fp32: torch.Tensor,
        valid_mask_chunk: torch.Tensor,
    ) -> None:
        """Accumulate statistics for one query chunk [B, Hq, Tq_c, Tk]."""
        # Offload to CPU up front: PyTorch 2.15.0+xpu Level Zero hits AssertHandler/DEVICE_LOST
        # on torch.sort and on boolean indexing of zero-stride .expand() tensors.
        if probs_fp32.device.type != "cpu":
            query_positions = query_positions.detach().cpu()
            key_positions = key_positions.detach().cpu()
            probs_fp32 = probs_fp32.detach().cpu()
            valid_mask_chunk = valid_mask_chunk.detach().cpu()

        if self.record_last_probs:
            self.last_probs.setdefault(layer_idx, []).append(
                {
                    "query_positions": query_positions.clone(),
                    "key_positions": key_positions.clone(),
                    "probs": probs_fp32.clone(),
                    "valid_mask": valid_mask_chunk.clone(),
                }
            )

        valid_queries = valid_mask_chunk.any(dim=-1)
        keep = valid_queries & (query_positions >= self.min_query_pos)
        if self.query_stride > 1:
            keep = keep & ((query_positions % self.query_stride) == 0)

        if not keep.any():
            return

        b, _hq, tq_c, tk = probs_fp32.shape
        # [B, Tq_c, Hq, Tk] -> [M, Hq, Tk]
        p = probs_fp32.permute(0, 2, 1, 3)[keep]
        vm = valid_mask_chunk[keep]  # [M, Tk]
        q_pos = query_positions[keep]  # [M]
        k_pos = key_positions.unsqueeze(1).expand(b, tq_c, tk)[keep]  # [M, Tk]

        m = p.shape[0]
        a = p.mean(dim=1)  # [M, Tk] head-averaged probabilities

        acc = self._get_acc(layer_idx)
        acc.query_count += int(m)

        num_valid_keys = vm.sum(dim=-1)  # [M]
        acc.valid_keys_sum += float(num_valid_keys.sum().item())

        # Entropies (exact 0 * log(0) = 0)
        p_log = torch.where(p > 0.0, p * p.clamp_min(1e-12).log(), torch.zeros_like(p))
        head_entropy = -p_log.sum(dim=-1).mean(dim=-1)  # [M]
        acc.head_entropy_sum += float(head_entropy.sum().item())

        a_log = torch.where(a > 0.0, a * a.clamp_min(1e-12).log(), torch.zeros_like(a))
        avg_head_entropy = -a_log.sum(dim=-1)  # [M]
        acc.avg_head_entropy_sum += float(avg_head_entropy.sum().item())

        # Sink mass: logical absolute position < sink_tokens
        sink_mask = vm & (k_pos >= 0) & (k_pos < self.sink_tokens)
        sink_mass = (a * sink_mask.to(a.dtype)).sum(dim=-1)
        acc.sink_mass_sum += float(sink_mass.sum().item())

        # Local window mass: 0 <= q_pos - k_pos < W
        rel_dist = q_pos.unsqueeze(-1) - k_pos
        for w in self.local_windows:
            local_mask = vm & (rel_dist >= 0) & (rel_dist < w)
            local_mass = (a * local_mask.to(a.dtype)).sum(dim=-1)
            acc.local_mass_sums[w] += float(local_mass.sum().item())

        # Top-K mass & k90 / k95 via single descending sort on CPU
        a_masked = a.masked_fill(~vm, 0.0)
        sorted_a, _ = torch.sort(a_masked, dim=-1, descending=True)
        cum_a = torch.cumsum(sorted_a, dim=-1)

        for k in self.topk_values:
            idx = min(k, tk) - 1
            mass_k = cum_a[:, idx]
            acc.topk_mass_all_sums[k] += float(mass_k.sum().item())
            eligible = num_valid_keys >= k
            if eligible.any():
                acc.topk_mass_eligible_sums[k] += float(mass_k[eligible].sum().item())
                acc.topk_eligible_counts[k] += int(eligible.sum().item())

        k90 = torch.minimum((cum_a < (0.90 - 1e-6)).sum(dim=-1) + 1, num_valid_keys)
        k95 = torch.minimum((cum_a < (0.95 - 1e-6)).sum(dim=-1) + 1, num_valid_keys)
        acc.k90_sum += float(k90.sum().item())
        acc.k95_sum += float(k95.sum().item())

        # Inter-head cosine similarity to head-averaged distribution
        dot = (p * a.unsqueeze(1)).sum(dim=-1)  # [M, Hq]
        norm_p = p.norm(dim=-1).clamp_min(1e-12)
        norm_a = a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cos = (dot / (norm_p * norm_a)).mean(dim=-1)  # [M]
        acc.inter_head_cosine_sum += float(cos.sum().item())

    def summary(self) -> dict[str, Any]:
        """Return per-layer and global attention distribution statistics."""
        per_layer: dict[str, dict[str, Any]] = {}
        total_queries = 0
        global_acc = _LayerAccumulator(
            local_mass_sums={w: 0.0 for w in self.local_windows},
            topk_mass_all_sums={k: 0.0 for k in self.topk_values},
            topk_mass_eligible_sums={k: 0.0 for k in self.topk_values},
            topk_eligible_counts={k: 0 for k in self.topk_values},
        )

        for layer_idx in sorted(self._layers):
            acc = self._layers[layer_idx]
            n = acc.query_count
            if n == 0:
                continue
            total_queries += n
            global_acc.query_count += n
            global_acc.valid_keys_sum += acc.valid_keys_sum
            global_acc.head_entropy_sum += acc.head_entropy_sum
            global_acc.avg_head_entropy_sum += acc.avg_head_entropy_sum
            global_acc.sink_mass_sum += acc.sink_mass_sum
            global_acc.k90_sum += acc.k90_sum
            global_acc.k95_sum += acc.k95_sum
            global_acc.inter_head_cosine_sum += acc.inter_head_cosine_sum

            layer_dict: dict[str, Any] = {
                "query_count": n,
                "mean_valid_keys": acc.valid_keys_sum / n,
                "head_entropy_mean": acc.head_entropy_sum / n,
                "avg_head_entropy_mean": acc.avg_head_entropy_sum / n,
                "sink_mass_mean": acc.sink_mass_sum / n,
                "k90_mean": acc.k90_sum / n,
                "k95_mean": acc.k95_sum / n,
                "inter_head_cosine_mean": acc.inter_head_cosine_sum / n,
                "local_mass_mean": {},
                "topk_mass_all_mean": {},
                "topk_mass_eligible_mean": {},
                "topk_eligible_count": {},
            }
            for w in self.local_windows:
                val = acc.local_mass_sums[w]
                global_acc.local_mass_sums[w] += val
                layer_dict["local_mass_mean"][str(w)] = val / n
            for k in self.topk_values:
                val_all = acc.topk_mass_all_sums[k]
                global_acc.topk_mass_all_sums[k] += val_all
                layer_dict["topk_mass_all_mean"][str(k)] = val_all / n

                ec = acc.topk_eligible_counts[k]
                val_el = acc.topk_mass_eligible_sums[k]
                global_acc.topk_eligible_counts[k] += ec
                global_acc.topk_mass_eligible_sums[k] += val_el
                layer_dict["topk_eligible_count"][str(k)] = ec
                layer_dict["topk_mass_eligible_mean"][str(k)] = (val_el / ec) if ec > 0 else None

            per_layer[str(layer_idx)] = layer_dict

        global_summary: dict[str, Any] | None = None
        if total_queries > 0:
            global_summary = {
                "query_count": total_queries,
                "mean_valid_keys": global_acc.valid_keys_sum / total_queries,
                "head_entropy_mean": global_acc.head_entropy_sum / total_queries,
                "avg_head_entropy_mean": global_acc.avg_head_entropy_sum / total_queries,
                "sink_mass_mean": global_acc.sink_mass_sum / total_queries,
                "k90_mean": global_acc.k90_sum / total_queries,
                "k95_mean": global_acc.k95_sum / total_queries,
                "inter_head_cosine_mean": global_acc.inter_head_cosine_sum / total_queries,
                "local_mass_mean": {
                    str(w): global_acc.local_mass_sums[w] / total_queries for w in self.local_windows
                },
                "topk_mass_all_mean": {
                    str(k): global_acc.topk_mass_all_sums[k] / total_queries for k in self.topk_values
                },
                "topk_mass_eligible_mean": {
                    str(k): (
                        global_acc.topk_mass_eligible_sums[k] / global_acc.topk_eligible_counts[k]
                        if global_acc.topk_eligible_counts[k] > 0
                        else None
                    )
                    for k in self.topk_values
                },
            }

        return {
            "config": {
                "sink_tokens": self.sink_tokens,
                "local_windows": list(self.local_windows),
                "topk_values": list(self.topk_values),
                "min_query_pos": self.min_query_pos,
                "query_stride": self.query_stride,
            },
            "global": global_summary,
            "layers": per_layer,
        }
