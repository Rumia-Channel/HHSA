"""Phase 1 Oracle Sparse Attention selection and diagnostic backend (no training).

IMPORTANT (AGENTS.md Section 3.3 & Section 7):
    Uses PyTorch dense-mask re-normalized softmax over teacher-selected positions.
    This is a diagnostic Oracle separating selection quality from Indexer estimation error;
    it is NOT a runtime optimization.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F

from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.observer import AttentionObserver
from hhsa.kernels.torch_reference import repeat_kv

OracleMode = Literal[
    "dense",
    "token_oracle",
    "block_oracle_sum",
    "block_oracle_max",
    "recent",
    "random",
]

TeacherHookFn = Callable[
    [
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    None,
]


@dataclass(frozen=True)
class OracleConfig:
    """Configuration for Oracle / baseline sparse selection."""

    mode: OracleMode
    token_budget: int
    block_size: int = 1
    sparse_layers: frozenset[int] | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.token_budget < 0:
            raise ValueError(f"token_budget must be >= 0, got {self.token_budget}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")


@dataclass
class _OracleLayerStats:
    query_count: int = 0
    eligible_count: int = 0
    mass_recall_sum: float = 0.0
    mass_recall_eligible_sum: float = 0.0
    effective_tokens_sum: float = 0.0
    effective_tokens_eligible_sum: float = 0.0
    effective_tokens_min: int | None = None
    effective_tokens_max: int | None = None


class OracleDiagnostics:
    """Running low-memory accumulator for Oracle mass recall and effective reference count."""

    def __init__(self, token_budget: int) -> None:
        self.token_budget = token_budget
        self._layers: dict[int, _OracleLayerStats] = {}

    def reset(self) -> None:
        self._layers.clear()

    @torch.no_grad()
    def record_chunk(
        self,
        layer_idx: int,
        teacher_probs: torch.Tensor,
        effective_mask: torch.Tensor,
        sel_mask: torch.Tensor,
    ) -> None:
        """Record mass recall and effective selected count on valid query rows."""
        # Reduce per-query scalars on device, then transfer only [B, Tq_c] tensors off XPU
        valid_queries = effective_mask.any(dim=-1)
        num_valid = effective_mask.sum(dim=-1)
        eff_tok = sel_mask.sum(dim=-1)
        mass_rec = (teacher_probs * sel_mask.to(teacher_probs.dtype)).sum(dim=-1)

        if valid_queries.device.type != "cpu":
            valid_queries = valid_queries.detach().cpu()
            num_valid = num_valid.detach().cpu()
            eff_tok = eff_tok.detach().cpu()
            mass_rec = mass_rec.detach().cpu()

        if not valid_queries.any():
            return

        vq = valid_queries
        m_all = mass_rec[vq]
        e_all = eff_tok[vq]
        nv_all = num_valid[vq]

        stats = self._layers.setdefault(layer_idx, _OracleLayerStats())
        stats.query_count += int(m_all.numel())
        stats.mass_recall_sum += float(m_all.sum().item())
        stats.effective_tokens_sum += float(e_all.sum().item())

        cur_min = int(e_all.min().item())
        cur_max = int(e_all.max().item())
        stats.effective_tokens_min = (
            cur_min if stats.effective_tokens_min is None else min(stats.effective_tokens_min, cur_min)
        )
        stats.effective_tokens_max = (
            cur_max if stats.effective_tokens_max is None else max(stats.effective_tokens_max, cur_max)
        )

        elig = nv_all >= self.token_budget
        if elig.any():
            stats.eligible_count += int(elig.sum().item())
            stats.mass_recall_eligible_sum += float(m_all[elig].sum().item())
            stats.effective_tokens_eligible_sum += float(e_all[elig].sum().item())

    def summary(self) -> dict[str, Any]:
        """Return per-layer and global Oracle mass recall and effective token counts."""
        per_layer: dict[str, dict[str, Any]] = {}
        tot_q = 0
        tot_el = 0
        tot_mr = 0.0
        tot_mr_el = 0.0
        tot_eff = 0.0
        tot_eff_el = 0.0
        g_min: int | None = None
        g_max: int | None = None

        for lid in sorted(self._layers):
            s = self._layers[lid]
            if s.query_count == 0:
                continue
            tot_q += s.query_count
            tot_el += s.eligible_count
            tot_mr += s.mass_recall_sum
            tot_mr_el += s.mass_recall_eligible_sum
            tot_eff += s.effective_tokens_sum
            tot_eff_el += s.effective_tokens_eligible_sum
            if s.effective_tokens_min is not None:
                g_min = s.effective_tokens_min if g_min is None else min(g_min, s.effective_tokens_min)
            if s.effective_tokens_max is not None:
                g_max = s.effective_tokens_max if g_max is None else max(g_max, s.effective_tokens_max)

            per_layer[str(lid)] = {
                "query_count": s.query_count,
                "eligible_count": s.eligible_count,
                "mass_recall_all_mean": s.mass_recall_sum / s.query_count,
                "mass_recall_eligible_mean": (
                    s.mass_recall_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
                ),
                "effective_tokens_mean": s.effective_tokens_sum / s.query_count,
                "effective_tokens_eligible_mean": (
                    s.effective_tokens_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
                ),
                "effective_tokens_min": s.effective_tokens_min,
                "effective_tokens_max": s.effective_tokens_max,
            }

        global_dict: dict[str, Any] | None = None
        if tot_q > 0:
            global_dict = {
                "query_count": tot_q,
                "eligible_count": tot_el,
                "mass_recall_all_mean": tot_mr / tot_q,
                "mass_recall_eligible_mean": (tot_mr_el / tot_el) if tot_el > 0 else None,
                "effective_tokens_mean": tot_eff / tot_q,
                "effective_tokens_eligible_mean": (tot_eff_el / tot_el) if tot_el > 0 else None,
                "effective_tokens_min": g_min,
                "effective_tokens_max": g_max,
            }
        return {"token_budget": self.token_budget, "global": global_dict, "layers": per_layer}


def _stateless_random_scores(
    *,
    seed: int,
    layer_idx: int,
    q_ids: torch.Tensor,
    k_ids: torch.Tensor,
    target_device: torch.device,
) -> torch.Tensor:
    """Compute deterministic length-invariant pseudo-random scores on CPU for (q_id, k_id)."""
    # Compute on CPU with safe 64-bit integer mixing (no Python int overflow, identical across backends).
    q_cpu = (q_ids.detach().to("cpu", dtype=torch.int64)[:, :, None] + 1) & 0x7FFFFFFF
    k_cpu = (k_ids.detach().to("cpu", dtype=torch.int64)[:, None, :] + 1) & 0x7FFFFFFF
    s_mix = ((int(seed) + 1) * 0x14D049BB) & 0x7FFFFFFF
    l_mix = ((int(layer_idx) + 1) * 0x56E8FEB8) & 0x7FFFFFFF
    x = (q_cpu * 0x1E3779B9) ^ (k_cpu * 0x3F58476D) ^ s_mix ^ l_mix
    x = (x ^ (x >> 16)) * 0x45D9F3B
    x = (x ^ (x >> 16)) * 0x27D4EB2D
    x = x ^ (x >> 16)
    scores_cpu = (x & 0xFFFFFF).to(torch.float32)
    return scores_cpu.to(target_device)


def _is_contiguous_arange(key_positions: torch.Tensor) -> bool:
    tk = key_positions.shape[1]
    if tk == 0:
        return True
    expected = torch.arange(tk, device=key_positions.device, dtype=key_positions.dtype)
    return bool((key_positions == expected.unsqueeze(0)).all().item())


def _cap_tail_mask(
    tail_mask: torch.BoolTensor,
    key_positions: torch.Tensor,
    budget: int,
) -> torch.BoolTensor:
    """Ensure tail_mask selects at most `budget` tokens (keeping the most recent valid tail tokens)."""
    if budget <= 0:
        return torch.zeros_like(tail_mask)
    tk = key_positions.shape[1]
    k_cap = min(budget, tk)
    if k_cap == 0:
        return torch.zeros_like(tail_mask)

    tail_count = tail_mask.sum(dim=-1)
    if not (tail_count > budget).any():
        return tail_mask

    tail_scores = (
        key_positions[:, None, :]
        .to(torch.float32)
        .expand_as(tail_mask)
        .masked_fill(~tail_mask, float("-inf"))
    )
    top_vals, top_idx = torch.topk(tail_scores, k=k_cap, dim=-1)
    capped = torch.zeros_like(tail_mask)
    capped.scatter_(dim=-1, index=top_idx, src=torch.isfinite(top_vals))
    capped = capped & tail_mask
    return torch.where((tail_count > budget).unsqueeze(-1), capped, tail_mask)


@torch.no_grad()
def build_oracle_selection_mask(
    teacher_probs: torch.Tensor,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    effective_mask: torch.BoolTensor,
    config: OracleConfig,
    layer_idx: int,
) -> torch.BoolTensor:
    """Build strictly causal [B, Tq_c, Tk] selection mask according to OracleConfig."""
    b, tq_c, tk = effective_mask.shape
    device = effective_mask.device
    budget = config.token_budget

    if budget <= 0 or tk == 0:
        return torch.zeros_like(effective_mask)

    if config.mode == "dense":
        return effective_mask

    num_valid = effective_mask.sum(dim=-1)  # [B, Tq_c]

    if config.mode == "token_oracle" or (
        config.mode in ("block_oracle_sum", "block_oracle_max") and config.block_size == 1
    ):
        k_top = min(budget, tk)
        scores = teacher_probs.masked_fill(~effective_mask, -1.0)
        _, top_idx = torch.topk(scores, k=k_top, dim=-1)
        sel = torch.zeros_like(effective_mask)
        sel.scatter_(dim=-1, index=top_idx, value=True)
        sel = sel & effective_mask
        return torch.where((num_valid <= budget).unsqueeze(-1), effective_mask, sel)

    if config.mode == "recent":
        k_top = min(budget, tk)
        scores = (
            key_positions[:, None, :]
            .to(torch.float32)
            .expand(b, tq_c, tk)
            .masked_fill(~effective_mask, float("-inf"))
        )
        _, top_idx = torch.topk(scores, k=k_top, dim=-1)
        sel = torch.zeros_like(effective_mask)
        sel.scatter_(dim=-1, index=top_idx, value=True)
        sel = sel & effective_mask
        return torch.where((num_valid <= budget).unsqueeze(-1), effective_mask, sel)

    if config.mode == "random" and config.block_size == 1:
        k_top = min(budget, tk)
        rand_scores = _stateless_random_scores(
            seed=config.seed,
            layer_idx=layer_idx,
            q_ids=query_positions,
            k_ids=key_positions,
            target_device=device,
        )
        scores = rand_scores.masked_fill(~effective_mask, -1.0)
        _, top_idx = torch.topk(scores, k=k_top, dim=-1)
        sel = torch.zeros_like(effective_mask)
        sel.scatter_(dim=-1, index=top_idx, value=True)
        sel = sel & effective_mask
        return torch.where((num_valid <= budget).unsqueeze(-1), effective_mask, sel)

    # Block-level selection (r > 1): block_oracle_sum, block_oracle_max, or block random
    r = config.block_size
    q_blk = torch.div(query_positions, r, rounding_mode="floor")
    k_blk = torch.div(key_positions, r, rounding_mode="floor")

    tail_mask = effective_mask & (k_blk[:, None, :] == q_blk[:, :, None])
    tail_mask = _cap_tail_mask(tail_mask, key_positions, budget)
    tail_count = tail_mask.sum(dim=-1)  # [B, Tq_c], <= min(r, budget)

    comp_valid = effective_mask & (k_blk[:, None, :] < q_blk[:, :, None])
    n_blocks_q = (budget - tail_count).clamp_min(0) // r  # [B, Tq_c]
    max_n_blocks = int(n_blocks_q.max().item())

    if max_n_blocks <= 0 or not comp_valid.any():
        return torch.where((num_valid <= budget).unsqueeze(-1), effective_mask, tail_mask)

    a_comp = teacher_probs.masked_fill(~comp_valid, 0.0)
    use_fast_contiguous = _is_contiguous_arange(key_positions)

    if use_fast_contiguous:
        num_blks = (tk + r - 1) // r
        pad_len = num_blks * r
        pad_right = pad_len - tk
        if pad_right > 0:
            a_pad = F.pad(a_comp, (0, pad_right), value=0.0)
            cv_pad = F.pad(comp_valid, (0, pad_right), value=False)
        else:
            a_pad = a_comp
            cv_pad = comp_valid

        has_comp = cv_pad.view(b, tq_c, num_blks, r).any(dim=-1)
        if config.mode == "block_oracle_sum":
            blk_scores = a_pad.view(b, tq_c, num_blks, r).sum(dim=-1)
        elif config.mode == "block_oracle_max":
            blk_scores = a_pad.masked_fill(~cv_pad, float("-inf")).view(b, tq_c, num_blks, r).amax(dim=-1)
        elif config.mode == "random":
            blk_ids = torch.arange(num_blks, device=device, dtype=torch.long).unsqueeze(0).expand(b, num_blks)
            blk_scores = _stateless_random_scores(
                seed=config.seed,
                layer_idx=layer_idx,
                q_ids=q_blk,
                k_ids=blk_ids,
                target_device=device,
            )
        else:
            raise ValueError(f"Unsupported block mode: {config.mode}")
        blk_scores = blk_scores.masked_fill(~has_comp, float("-inf"))
    else:
        max_blk_id = int(k_blk.clamp_min(0).max().item())
        num_blks = max_blk_id + 1
        blk_idx = k_blk.clamp_min(0)[:, None, :].expand(b, tq_c, tk).contiguous()

        comp_counts = torch.zeros((b, tq_c, num_blks), dtype=torch.int32, device=device)
        comp_counts.scatter_add_(dim=-1, index=blk_idx, src=comp_valid.to(torch.int32))
        has_comp = comp_counts > 0

        if config.mode == "block_oracle_sum":
            blk_scores = torch.zeros((b, tq_c, num_blks), dtype=torch.float32, device=device)
            blk_scores.scatter_add_(dim=-1, index=blk_idx, src=a_comp)
        elif config.mode == "block_oracle_max":
            a_neg = torch.where(comp_valid, a_comp, torch.full_like(a_comp, float("-inf")))
            blk_scores = torch.full((b, tq_c, num_blks), float("-inf"), dtype=torch.float32, device=device)
            blk_scores.scatter_reduce_(
                dim=-1, index=blk_idx, src=a_neg, reduce="amax", include_self=True
            )
        elif config.mode == "random":
            blk_ids = torch.arange(num_blks, device=device, dtype=torch.long).unsqueeze(0).expand(b, num_blks)
            blk_scores = _stateless_random_scores(
                seed=config.seed,
                layer_idx=layer_idx,
                q_ids=q_blk,
                k_ids=blk_ids,
                target_device=device,
            )
        else:
            raise ValueError(f"Unsupported block mode: {config.mode}")
        blk_scores = blk_scores.masked_fill(~has_comp, float("-inf"))

    k_blk_top = min(max_n_blocks, num_blks)
    top_vals, top_blks = torch.topk(blk_scores, k=k_blk_top, dim=-1)
    rank = torch.arange(k_blk_top, device=device, dtype=torch.long).view(1, 1, k_blk_top)
    take_blk = (rank < n_blocks_q.unsqueeze(-1)) & torch.isfinite(top_vals)

    selected_blks = torch.zeros((b, tq_c, num_blks), dtype=torch.bool, device=device)
    selected_blks.scatter_(dim=-1, index=top_blks, src=take_blk)

    if use_fast_contiguous:
        comp_sel = (
            selected_blks.unsqueeze(-1)
            .expand(b, tq_c, num_blks, r)
            .reshape(b, tq_c, num_blks * r)[:, :, :tk]
            & comp_valid
        )
    else:
        comp_sel = torch.gather(selected_blks, dim=-1, index=blk_idx) & comp_valid

    sel = tail_mask | comp_sel
    return torch.where((num_valid <= budget).unsqueeze(-1), effective_mask, sel)


class OracleAttentionBackend:
    """Adapter backend callable executing causal Oracle/Baseline sparse attention."""

    def __init__(
        self,
        config: OracleConfig,
        *,
        diagnostics: OracleDiagnostics | None = None,
        teacher_hook: TeacherHookFn | None = None,
    ) -> None:
        self.config = config
        self.diagnostics = diagnostics
        self.teacher_hook = teacher_hook

    @torch.no_grad()
    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)

        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, _tk, _dk = inputs.key.shape
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv

        logical_causal = (
            (inputs.query_positions[:, :, None] >= 0)
            & (inputs.key_positions[:, None, :] >= 0)
            & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        )
        effective_mask = inputs.valid_mask & logical_causal

        is_sparse_layer = (
            self.config.mode != "dense"
            and (self.config.sparse_layers is None or inputs.layer_idx in self.config.sparse_layers)
        )

        k_rep = repeat_kv(inputs.key, n_rep)
        v_rep = repeat_kv(inputs.value, n_rep)
        k_rep_t = k_rep.transpose(2, 3)

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (start, min(start + query_chunk_size, tq)) for start in range(0, tq, query_chunk_size)
            ]

        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)
        attn_chunks: list[torch.Tensor] | None = [] if inputs.return_attn_probs else None

        for start, end in chunk_bounds:
            q_chunk = inputs.query[:, :, start:end, :]
            q_pos_chunk = inputs.query_positions[:, start:end]
            mask_chunk = effective_mask[:, start:end, :]

            scores = torch.matmul(q_chunk, k_rep_t) * inputs.scaling
            dense_scores_fp32 = scores.float().masked_fill(~mask_chunk[:, None, :, :], float("-inf"))
            has_valid = mask_chunk[:, None, :, :].any(dim=-1, keepdim=True)
            dense_probs_fp32 = torch.softmax(dense_scores_fp32, dim=-1)
            dense_probs_fp32 = torch.where(
                has_valid, dense_probs_fp32, torch.zeros_like(dense_probs_fp32)
            )
            teacher_a: torch.Tensor | None = None
            if is_sparse_layer or self.teacher_hook is not None:
                teacher_a = dense_probs_fp32.mean(dim=1)  # [B, Tq_c, Tk] FP32

            if is_sparse_layer:
                assert teacher_a is not None
                sel_mask = build_oracle_selection_mask(
                    teacher_probs=teacher_a,
                    query_positions=q_pos_chunk,
                    key_positions=inputs.key_positions,
                    effective_mask=mask_chunk,
                    config=self.config,
                    layer_idx=inputs.layer_idx,
                )
                sparse_scores_fp32 = scores.float().masked_fill(
                    ~sel_mask[:, None, :, :], float("-inf")
                )
                has_sel = sel_mask[:, None, :, :].any(dim=-1, keepdim=True)
                out_probs_fp32 = torch.softmax(sparse_scores_fp32, dim=-1)
                out_probs_fp32 = torch.where(
                    has_sel, out_probs_fp32, torch.zeros_like(out_probs_fp32)
                )
            else:
                sel_mask = mask_chunk
                out_probs_fp32 = dense_probs_fp32

            if observer is not None:
                observer.on_attention_chunk(
                    inputs.layer_idx,
                    q_pos_chunk,
                    inputs.key_positions,
                    out_probs_fp32,
                    sel_mask,
                )
            if self.diagnostics is not None and is_sparse_layer:
                assert teacher_a is not None
                self.diagnostics.record_chunk(inputs.layer_idx, teacher_a, mask_chunk, sel_mask)
            if self.teacher_hook is not None:
                assert teacher_a is not None
                self.teacher_hook(
                    inputs.layer_idx,
                    q_pos_chunk,
                    inputs.key_positions,
                    teacher_a,
                    mask_chunk,
                    sel_mask,
                )

            probs = out_probs_fp32.to(inputs.query.dtype)
            if inputs.training and inputs.dropout_p > 0.0:
                probs = F.dropout(probs, p=inputs.dropout_p, training=True)

            out_full[:, :, start:end, :] = torch.matmul(probs, v_rep)
            if attn_chunks is not None:
                attn_chunks.append(probs)

        diagnostics: dict[str, Any] = {
            "attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks is not None else None
        }
        return AttentionOutput(output=out_full, selected_positions=None, diagnostics=diagnostics)
