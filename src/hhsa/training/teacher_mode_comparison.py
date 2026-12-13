"""Step 5 (Pre-256K Distillation Gate): Streaming / Query-Sampled / Restricted Teacher Comparison.

Before launching 256K full distillation, this module benchmarks and compares the three
memory-efficient Teacher attention-mass target estimators against Exact Full Teacher:
  1. `streaming`: Block-tiled Flash-style exact Online Softmax accumulation (O(L) peak
     memory, exact match to Full Teacher, zero bias).
  2. `query_sampled`: Exact teacher mass computed on a sampled subset of `Q_sub` query
     rows (O(Q_sub * L) memory & FLOPs, unbiased gradient estimator).
  3. `candidate_restricted`: Teacher softmax restricted to `Union(Candidate Pool C, Sink/Recent,
     optional random negatives)`. Explicitly measures **Outside-Pool Mass Leakage** and
     **Indexer KL / Gradient Cosine Alignment** so bias is quantified before 256K training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


__all__ = [
    "TeacherModeConfig",
    "TeacherMassResult",
    "compute_exact_full_teacher_block_mass",
    "compute_streaming_teacher_block_mass",
    "compute_query_sampled_teacher_block_mass",
    "compute_candidate_restricted_teacher_block_mass",
    "estimate_teacher_memory_and_flops",
    "run_teacher_mode_comparison",
]


@dataclass(frozen=True)
class TeacherModeConfig:
    """Configuration for Pre-256K Teacher mode comparison."""

    block_size: int = 4
    stream_kv_chunk: int = 64
    query_sample_count: int = 32
    candidate_pool_blocks: int = 32
    sink_blocks: int = 4
    random_negative_blocks: int = 8
    eps: float = 1e-8


@dataclass(frozen=True)
class TeacherMassResult:
    """Block-level teacher attention mass over `[Q_eval, N_blk]` + diagnostics."""

    mode: str
    query_indices: torch.Tensor  # [Q_eval] int64
    block_mass: torch.Tensor  # [Q_eval, N_blk] float32 (sums to 1 over valid causal blocks)
    outside_pool_mass_ratio: float  # 0.0 for exact/streaming/sampled; >=0 for restricted
    peak_logit_elements: int  # Max simultaneous logit tensor elements materialized


def _causal_block_mask(q_indices: torch.Tensor, n_blocks: int, block_size: int) -> torch.Tensor:
    """Boolean `[Q_eval, N_blk]` mask where block `b` ends strictly before `q_pos` (`b < q_pos // r`)."""
    q_blk = (q_indices // int(block_size)).unsqueeze(1)  # [Q_eval, 1]
    blk_ids = torch.arange(int(n_blocks), device=q_indices.device).unsqueeze(0)
    return blk_ids < q_blk


def compute_exact_full_teacher_block_mass(
    q: torch.Tensor,  # [H_q, L_q, D]
    k: torch.Tensor,  # [H_kv, L_k, D]
    *,
    query_indices: torch.Tensor | None = None,
    block_size: int = 4,
) -> TeacherMassResult:
    """Ground-truth dense Full Teacher block-level attention mass (head-averaged)."""
    h_q, l_q, d = q.shape
    h_kv, l_k, _ = k.shape
    assert h_q % h_kv == 0
    k_exp = k.repeat_interleave(h_q // h_kv, dim=0).to(torch.float32)
    q_f32 = q.to(torch.float32)

    if query_indices is None:
        query_indices = torch.arange(l_q, device=q.device, dtype=torch.int64)
    q_sub = q_f32[:, query_indices, :]  # [H_q, Q_eval, D]
    q_eval = int(query_indices.numel())
    scale = 1.0 / math.sqrt(float(d))

    logits = torch.matmul(q_sub, k_exp.transpose(-2, -1)) * scale  # [H_q, Q_eval, L_k]
    k_pos = torch.arange(l_k, device=q.device).unsqueeze(0)
    causal_tok = k_pos <= query_indices.unsqueeze(1)  # [Q_eval, L_k]
    logits = logits.masked_fill(~causal_tok.unsqueeze(0), float("-inf"))
    probs = torch.softmax(logits, dim=-1).mean(dim=0)  # [Q_eval, L_k]

    n_blocks = l_k // int(block_size)
    probs_blk = probs[:, : n_blocks * block_size].view(q_eval, n_blocks, block_size).sum(dim=-1)
    # Normalize over strictly completed causal blocks
    valid_blk = _causal_block_mask(query_indices, n_blocks, block_size)
    probs_blk = torch.where(valid_blk, probs_blk, torch.zeros_like(probs_blk))
    denom = probs_blk.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    block_mass = probs_blk / denom
    return TeacherMassResult(
        mode="exact_full",
        query_indices=query_indices,
        block_mass=block_mass,
        outside_pool_mass_ratio=0.0,
        peak_logit_elements=int(h_q * q_eval * l_k),
    )


def compute_streaming_teacher_block_mass(
    q: torch.Tensor,  # [H_q, L_q, D]
    k: torch.Tensor,  # [H_kv, L_k, D]
    *,
    query_indices: torch.Tensor | None = None,
    block_size: int = 4,
    kv_chunk_tokens: int = 64,
) -> TeacherMassResult:
    """Two-pass Online Softmax Streaming Teacher (ZERO [H_q, Q, L_k] logit matrix!).

    Pass 1: Streams `kv_chunk_tokens` chunks to compute exact `(m_i, l_i)` per `(head, query)`.
    Pass 2: Re-streams chunks to accumulate exact block-level attention mass using `(m_i, l_i)`.
    Peak logit elements = `H_q * Q_eval * kv_chunk_tokens` (independent of L_k!).
    """
    h_q, l_q, d = q.shape
    h_kv, l_k, _ = k.shape
    assert h_q % h_kv == 0
    assert kv_chunk_tokens % block_size == 0, "kv_chunk_tokens must be a multiple of block_size"
    k_exp = k.repeat_interleave(h_q // h_kv, dim=0).to(torch.float32)
    q_f32 = q.to(torch.float32)

    if query_indices is None:
        query_indices = torch.arange(l_q, device=q.device, dtype=torch.int64)
    q_sub = q_f32[:, query_indices, :]  # [H_q, Q_eval, D]
    q_eval = int(query_indices.numel())
    scale = 1.0 / math.sqrt(float(d))

    # Pass 1: exact online log-sum-exp stats (m_i, l_i)
    m_i = torch.full((h_q, q_eval, 1), float("-inf"), dtype=torch.float32, device=q.device)
    l_i = torch.zeros((h_q, q_eval, 1), dtype=torch.float32, device=q.device)

    for k_start in range(0, l_k, kv_chunk_tokens):
        k_end = min(l_k, k_start + kv_chunk_tokens)
        k_chunk = k_exp[:, k_start:k_end, :]
        k_pos = torch.arange(k_start, k_end, device=q.device).unsqueeze(0)
        causal_ok = k_pos <= query_indices.unsqueeze(1)  # [Q_eval, chunk]

        scores = torch.matmul(q_sub, k_chunk.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~causal_ok.unsqueeze(0), float("-inf"))
        chunk_max = scores.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m_i, chunk_max)
        alpha = torch.where(torch.isfinite(m_new), torch.exp(m_i - m_new), torch.zeros_like(m_new))
        p_unnorm = torch.where(causal_ok.unsqueeze(0), torch.exp(scores - m_new), torch.zeros_like(scores))
        l_i = l_i * alpha + p_unnorm.sum(dim=-1, keepdim=True)
        m_i = m_new

    # Pass 2: stream exact block mass accumulation
    n_blocks = l_k // int(block_size)
    probs_blk = torch.zeros((q_eval, n_blocks), dtype=torch.float32, device=q.device)
    inv_l = torch.where(l_i > 0.0, 1.0 / l_i, torch.zeros_like(l_i))

    for k_start in range(0, n_blocks * block_size, kv_chunk_tokens):
        k_end = min(n_blocks * block_size, k_start + kv_chunk_tokens)
        k_chunk = k_exp[:, k_start:k_end, :]
        k_pos = torch.arange(k_start, k_end, device=q.device).unsqueeze(0)
        causal_ok = k_pos <= query_indices.unsqueeze(1)

        scores = torch.matmul(q_sub, k_chunk.transpose(-2, -1)) * scale
        p_chunk = torch.where(
            causal_ok.unsqueeze(0),
            torch.exp(scores - m_i) * inv_l,
            torch.zeros_like(scores),
        ).mean(dim=0)  # [Q_eval, chunk]

        b_start = k_start // block_size
        b_end = k_end // block_size
        probs_blk[:, b_start:b_end] = p_chunk.view(q_eval, b_end - b_start, block_size).sum(dim=-1)

    valid_blk = _causal_block_mask(query_indices, n_blocks, block_size)
    probs_blk = torch.where(valid_blk, probs_blk, torch.zeros_like(probs_blk))
    block_mass = probs_blk / probs_blk.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return TeacherMassResult(
        mode="streaming",
        query_indices=query_indices,
        block_mass=block_mass,
        outside_pool_mass_ratio=0.0,
        peak_logit_elements=int(h_q * q_eval * min(kv_chunk_tokens, l_k)),
    )


def compute_query_sampled_teacher_block_mass(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    sample_count: int = 32,
    block_size: int = 4,
    kv_chunk_tokens: int = 64,
    seed: int = 42,
) -> TeacherMassResult:
    """Stratified Query-Row Sampling + Streaming accumulation (O(Q_sub * chunk) memory)."""
    l_q = int(q.shape[1])
    min_q = min(l_q - 1, max(block_size * 2, 1))
    valid_q = torch.arange(min_q, l_q, device=q.device, dtype=torch.int64)
    n_take = min(int(sample_count), int(valid_q.numel()))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(int(valid_q.numel()), generator=gen)[:n_take].sort().values.to(q.device)
    sampled_q = valid_q[perm]

    res = compute_streaming_teacher_block_mass(
        q,
        k,
        query_indices=sampled_q,
        block_size=block_size,
        kv_chunk_tokens=kv_chunk_tokens,
    )
    return TeacherMassResult(
        mode="query_sampled",
        query_indices=res.query_indices,
        block_mass=res.block_mass,
        outside_pool_mass_ratio=0.0,
        peak_logit_elements=res.peak_logit_elements,
    )


def compute_candidate_restricted_teacher_block_mass(
    q: torch.Tensor,
    k: torch.Tensor,
    candidate_pool_blocks: torch.Tensor,  # [Q_eval, C_blks] int64
    *,
    query_indices: torch.Tensor,
    block_size: int = 4,
    sink_blocks: int = 4,
    random_negative_blocks: int = 8,
    exact_ref_mass: torch.Tensor | None = None,
    seed: int = 42,
) -> TeacherMassResult:
    """Candidate-Restricted Teacher over Union(Candidate Pool, Sink, Random Negatives).

    If `exact_ref_mass` is provided, computes exact `outside_pool_mass_ratio` (the fraction
    of true teacher attention mass missed outside the restricted candidate set).
    """
    h_q, _, d = q.shape
    h_kv, l_k, _ = k.shape
    k_exp = k.repeat_interleave(h_q // h_kv, dim=0).to(torch.float32)
    q_sub = q.to(torch.float32)[:, query_indices, :]
    q_eval = int(query_indices.numel())
    n_blocks = l_k // int(block_size)
    scale = 1.0 / math.sqrt(float(d))

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    block_mass = torch.zeros((q_eval, n_blocks), dtype=torch.float32, device=q.device)
    outside_ratios: list[float] = []
    max_cand_tokens = 0

    for qi in range(q_eval):
        q_pos = int(query_indices[qi].item())
        q_blk = q_pos // int(block_size)
        if q_blk <= 0:
            continue

        # Union of candidate pool + sink + random negatives strictly < q_blk
        pool_set = set(int(b) for b in candidate_pool_blocks[qi].tolist() if 0 <= int(b) < q_blk)
        for sb in range(min(int(sink_blocks), q_blk)):
            pool_set.add(sb)
        if random_negative_blocks > 0 and len(pool_set) < q_blk:
            rand_ids = torch.randint(0, q_blk, (int(random_negative_blocks) * 2,), generator=gen).tolist()
            for rb in rand_ids:
                pool_set.add(int(rb))
                if len(pool_set) >= min(q_blk, len(candidate_pool_blocks[qi]) + sink_blocks + random_negative_blocks):
                    break

        active_blks = sorted(pool_set)
        active_blk_t = torch.tensor(active_blks, dtype=torch.int64, device=q.device)
        tok_offsets = torch.arange(block_size, dtype=torch.int64, device=q.device)
        active_toks = (active_blk_t.unsqueeze(1) * block_size + tok_offsets.unsqueeze(0)).reshape(-1)
        max_cand_tokens = max(max_cand_tokens, int(active_toks.numel()))

        k_sel = k_exp[:, active_toks, :]  # [H_q, C_toks, D]
        logits = torch.matmul(q_sub[:, qi : qi + 1, :], k_sel.transpose(-2, -1)) * scale
        probs = torch.softmax(logits, dim=-1).mean(dim=0).squeeze(0)  # [C_toks]
        mass_sel = probs.view(len(active_blks), block_size).sum(dim=-1)
        block_mass[qi, active_blk_t] = mass_sel / mass_sel.sum().clamp_min(1e-12)

        if exact_ref_mass is not None:
            captured = float(exact_ref_mass[qi, active_blk_t].sum().item())
            outside_ratios.append(max(0.0, 1.0 - captured))

    outside_ratio = float(sum(outside_ratios) / max(1, len(outside_ratios))) if outside_ratios else 0.0
    return TeacherMassResult(
        mode="candidate_restricted",
        query_indices=query_indices,
        block_mass=block_mass,
        outside_pool_mass_ratio=outside_ratio,
        peak_logit_elements=int(h_q * max_cand_tokens),
    )


def estimate_teacher_memory_and_flops(
    *,
    seq_len: int,
    h_q: int = 16,
    head_dim: int = 256,
    block_size: int = 4,
    query_sample_count: int = 256,
    stream_kv_chunk: int = 4096,
    candidate_pool_tokens: int = 16384,
) -> dict[str, dict[str, float]]:
    """Analytical peak logit memory (MiB) & FLOPs ratio at 32K/64K/128K/256K."""
    l = int(seq_len)
    q_sub = min(l, int(query_sample_count))
    c_tok = min(l, int(candidate_pool_tokens))
    chunk = min(l, int(stream_kv_chunk))
    bytes_f32 = 4.0
    mib = 1024.0 * 1024.0

    exact_flops = 2.0 * h_q * l * l * head_dim
    return {
        "exact_full": {
            "peak_logit_mib": round(h_q * l * l * bytes_f32 / mib, 2),
            "flops_ratio_vs_exact": 1.0,
        },
        "streaming": {
            "peak_logit_mib": round(h_q * q_sub * chunk * bytes_f32 / mib, 2),
            "flops_ratio_vs_exact": round(2.0 * q_sub / l, 5),
        },
        "query_sampled": {
            "peak_logit_mib": round(h_q * q_sub * chunk * bytes_f32 / mib, 2),
            "flops_ratio_vs_exact": round(q_sub / l, 5),
        },
        "candidate_restricted": {
            "peak_logit_mib": round(h_q * q_sub * c_tok * bytes_f32 / mib, 2),
            "flops_ratio_vs_exact": round((q_sub * c_tok) / (l * l), 6),
        },
    }


def run_teacher_mode_comparison(
    q: torch.Tensor,  # [H_q, L, D]
    k: torch.Tensor,  # [H_kv, L, D]
    student_block_logits: torch.Tensor,  # [L, N_blk] differentiable logits from Indexer
    candidate_pool_blocks: torch.Tensor,  # [L, C_blks] int64
    *,
    config: TeacherModeConfig | None = None,
) -> dict[str, Any]:
    """Compare Streaming, Query-Sampled, and Candidate-Restricted against Exact Full Teacher.

    Measures:
      - `max_abs_diff` & `kl_to_exact` on block mass
      - `outside_pool_mass_ratio` (for candidate-restricted leakage)
      - `grad_cosine_vs_exact` (cosine similarity of Indexer gradient vs Exact Full KL gradient)
      - `peak_logit_elements`
    """
    cfg = config or TeacherModeConfig()
    sampled = compute_query_sampled_teacher_block_mass(
        q,
        k,
        sample_count=cfg.query_sample_count,
        block_size=cfg.block_size,
        kv_chunk_tokens=cfg.stream_kv_chunk,
    )
    q_idx = sampled.query_indices

    exact = compute_exact_full_teacher_block_mass(
        q, k, query_indices=q_idx, block_size=cfg.block_size
    )
    streaming = compute_streaming_teacher_block_mass(
        q,
        k,
        query_indices=q_idx,
        block_size=cfg.block_size,
        kv_chunk_tokens=cfg.stream_kv_chunk,
    )
    restricted = compute_candidate_restricted_teacher_block_mass(
        q,
        k,
        candidate_pool_blocks[q_idx],
        query_indices=q_idx,
        block_size=cfg.block_size,
        sink_blocks=cfg.sink_blocks,
        random_negative_blocks=cfg.random_negative_blocks,
        exact_ref_mass=exact.block_mass,
    )

    def _indexer_grad(target_mass: torch.Tensor) -> torch.Tensor:
        logits_leaf = student_block_logits[q_idx].detach().clone().requires_grad_(True)
        valid = _causal_block_mask(q_idx, target_mass.shape[1], cfg.block_size)
        masked_logits = logits_leaf.masked_fill(~valid, -1e9)
        log_p = F.log_softmax(masked_logits, dim=-1)
        loss = -(target_mass * log_p).sum(dim=-1).mean()
        loss.backward()
        return logits_leaf.grad.detach().reshape(-1)

    g_exact = _indexer_grad(exact.block_mass)

    report: dict[str, Any] = {}
    for res in (exact, streaming, sampled, restricted):
        diff = (res.block_mass - exact.block_mass).abs().max().item()
        kl = (
            exact.block_mass
            * (exact.block_mass.clamp_min(cfg.eps).log() - res.block_mass.clamp_min(cfg.eps).log())
        ).sum(dim=-1).mean().item()
        g_cur = _indexer_grad(res.block_mass)
        grad_cos = float(F.cosine_similarity(g_cur.unsqueeze(0), g_exact.unsqueeze(0)).item())
        report[res.mode] = {
            "max_abs_diff_vs_exact": float(diff),
            "kl_from_exact": float(max(0.0, kl)),
            "outside_pool_mass_ratio": float(res.outside_pool_mass_ratio),
            "grad_cosine_vs_exact": grad_cos,
            "peak_logit_elements": int(res.peak_logit_elements),
        }

    report["scaling_256k_projection"] = estimate_teacher_memory_and_flops(seq_len=262144)
    return report
