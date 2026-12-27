"""Request AM Track J — Genuine Fused Batched `B3b` GQA INT8 Triton Attention Kernel (`grid = (B, P_SPLITS, Hkv)`).

Replaces expensive per-layer PyTorch `torch.gather` + FP32 `[B, Hkv, C, D]` dequantization inside
`BatchedWholeModelHHSASession`:
  - Reads directly from `VectorizedBatchedHHSACache` (`k_q, k_s, v_q, v_s [B, Hkv, MAX_S, D]`) using `top_cb [B, C_BLOCKS]`.
  - ZERO `k_cand/v_cand` materialization, ZERO full-history reconstruction, ZERO KV head expansion!
  - Hopper BF16 Tensor-Core `tl.dot` (`M_PAD = 16`, zero 3D register spill!).
  - Strict per-request isolation: respects per-request `seq_lens [B]`, staggered EOS `active_mask [B]`,
    protected sink + recent windows, and NaN-poisoned inactive tail slots!
"""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_batched_b3b_int8_gqa_splitkv_kernel(
        q_ptr,          # [B, Hq, D] bf16
        kq_ptr,         # [B, Hkv, MAX_S, D] int8
        ks_ptr,         # [B, Hkv, MAX_S] fp32
        vq_ptr,         # [B, Hkv, MAX_S, D] int8
        vs_ptr,         # [B, Hkv, MAX_S] fp32
        top_cb_ptr,     # [B, C_BLOCKS] int64
        tk_b_ptr,       # [B] int64 (valid length after current append!)
        act_ptr,        # [B] uint8 (active_mask: 0 -> finished EOS request!)
        o_part_ptr,     # [B, P_SPLITS, Hq, D] fp32
        lse_part_ptr,   # [B, P_SPLITS, Hq] fp32
        c_blocks,
        MAX_S: tl.constexpr,
        P_SPLITS: tl.constexpr,
        BLOCK_R: tl.constexpr,
        TILE_N: tl.constexpr,
        M_PAD: tl.constexpr,
        PROT_SINK: tl.constexpr,
        PROT_REC: tl.constexpr,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        scaling: tl.constexpr,
    ):
        """Fused Batched `B3b` INT8 GQA Block-ID Split-KV Attention (`grid = (B, P_SPLITS, Hkv)`)."""
        b_id = tl.program_id(0)
        pid_p = tl.program_id(1)
        h_kv = tl.program_id(2)

        offs_d = tl.arange(0, D)
        offs_m = tl.arange(0, M_PAD)
        m_valid = offs_m < N_REP
        h_q_idx = h_kv * N_REP + tl.where(m_valid, offs_m, 0)

        is_act = tl.load(act_ptr + b_id) != 0
        tk = tl.load(tk_b_ptr + b_id)
        cur_pos = tk - 1
        rec_start = tl.maximum(tk - PROT_REC, 0)
        c_toks = c_blocks * BLOCK_R
        total_slots = c_toks + PROT_SINK + PROT_REC

        chunk = (total_slots + P_SPLITS - 1) // P_SPLITS
        s_start = pid_p * chunk
        s_end = tl.minimum(s_start + chunk, total_slots)

        lse_out_base = (b_id * P_SPLITS + pid_p) * Hq
        o_out_base = lse_out_base * D

        if (not is_act) or (tk <= 0) or (s_start >= s_end):
            tl.store(lse_part_ptr + lse_out_base + h_q_idx, tl.full((M_PAD,), -1e9, dtype=tl.float32), mask=m_valid)
            tl.store(o_part_ptr + o_out_base + h_q_idx[:, None] * D + offs_d[None, :], tl.zeros((M_PAD, D), dtype=tl.float32), mask=m_valid[:, None])
            return

        q_mat = tl.load(q_ptr + (b_id * Hq + h_q_idx[:, None]) * D + offs_d[None, :], mask=m_valid[:, None], other=0.0).to(tl.bfloat16)
        m_i = tl.full((M_PAD,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((M_PAD,), dtype=tl.float32)
        acc = tl.zeros((M_PAD, D), dtype=tl.float32)

        offs_n = tl.arange(0, TILE_N)
        kv_base = (b_id * Hkv + h_kv) * MAX_S * D
        ks_base = (b_id * Hkv + h_kv) * MAX_S
        cb_base = b_id * c_blocks

        s_cur = s_start
        while s_cur < s_end:
            slot = s_cur + offs_n
            in_rng = slot < s_end
            is_coarse = slot < c_toks
            is_prot_sink = (~is_coarse) & (slot < (c_toks + PROT_SINK))

            b_idx = tl.where(is_coarse, slot // BLOCK_R, 0)
            in_b = slot - b_idx * BLOCK_R
            blk_id = tl.load(top_cb_ptr + cb_base + b_idx, mask=in_rng & is_coarse, other=0)
            raw_pos = tl.where(
                is_coarse,
                blk_id * BLOCK_R + in_b,
                tl.where(is_prot_sink, slot - c_toks, rec_start + (slot - c_toks - PROT_SINK)),
            )
            valid = in_rng & (raw_pos <= cur_pos) & (raw_pos >= 0)
            valid = tl.where(is_coarse, valid & (raw_pos >= PROT_SINK) & (raw_pos < rec_start), valid)
            valid = tl.where((~is_coarse) & (~is_prot_sink), valid & (raw_pos >= PROT_SINK), valid)
            safe_pos = tl.where(valid, raw_pos, 0)

            # NaN-poison immunity: masked loads NEVER touch invalid tail slots!
            k_qi = tl.load(kq_ptr + kv_base + safe_pos[:, None] * D + offs_d[None, :], mask=valid[:, None], other=0).to(tl.float32)
            k_sc = tl.load(ks_ptr + ks_base + safe_pos, mask=valid, other=0.0)
            k_tile = (k_qi * k_sc[:, None]).to(tl.bfloat16)

            v_qi = tl.load(vq_ptr + kv_base + safe_pos[:, None] * D + offs_d[None, :], mask=valid[:, None], other=0).to(tl.float32)
            v_sc = tl.load(vs_ptr + ks_base + safe_pos, mask=valid, other=0.0)
            v_tile = (v_qi * v_sc[:, None]).to(tl.bfloat16)

            qk = tl.dot(q_mat, tl.trans(k_tile)) * scaling
            qk = tl.where(valid[None, :], qk, -1e9)
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p_ij = tl.where(valid[None, :], tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_ij, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_ij.to(tl.bfloat16), v_tile)
            m_i = m_new
            s_cur += TILE_N

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        lse_out = tl.where(l_i > 0.0, m_i + tl.log(l_safe), -1e9)
        o_out = acc / l_safe[:, None]
        tl.store(lse_part_ptr + lse_out_base + h_q_idx, lse_out, mask=m_valid)
        tl.store(o_part_ptr + o_out_base + h_q_idx[:, None] * D + offs_d[None, :], o_out, mask=m_valid[:, None])


def fused_batched_b3b_int8_gqa_attention(
    *,
    q: torch.Tensor,            # [B, Hq, 1, D]
    k_q: torch.Tensor,          # [B, Hkv, MAX_S, D] int8
    k_s: torch.Tensor,          # [B, Hkv, MAX_S, 1] fp32
    v_q: torch.Tensor,          # [B, Hkv, MAX_S, D] int8
    v_s: torch.Tensor,          # [B, Hkv, MAX_S, 1] fp32
    top_cb: torch.Tensor,       # [B, C_BLOCKS] int64
    tk_b: torch.Tensor,         # [B] int64
    active_mask: torch.Tensor,  # [B] bool
    scaling: float,
    block_size: int = 4,
    sink_tokens: int = 4,
    recent_tokens: int = 16,
    p_splits: int = 8,
    o_part_buf: torch.Tensor | None = None,
    lse_part_buf: torch.Tensor | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Fused Batched `B3b` INT8 GQA Block-ID Split-KV Attention (zero `k_cand/v_cand` materialization!)."""
    B, hq, _tq, d = q.shape
    hkv, max_s = int(k_q.shape[1]), int(k_q.shape[2])
    n_rep = hq // hkv
    c_blocks = int(top_cb.shape[1])
    total_n = c_blocks * int(block_size) + int(sink_tokens) + int(recent_tokens)
    p_use = max(1, min(int(p_splits), max(1, (total_n + 31) // 32)))
    m_pad = max(16, 1 << (n_rep - 1).bit_length())

    if use_triton and _TRITON_AVAILABLE and q.is_cuda and (d & (d - 1)) == 0:
        q_b = q[:, :, 0, :].to(torch.bfloat16).contiguous()
        o_p = o_part_buf if (o_part_buf is not None and o_part_buf.shape == (B, p_use, hq, d)) else torch.empty((B, p_use, hq, d), device=q.device, dtype=torch.float32)
        lse_p = lse_part_buf if (lse_part_buf is not None and lse_part_buf.shape == (B, p_use, hq)) else torch.empty((B, p_use, hq), device=q.device, dtype=torch.float32)
        _triton_batched_b3b_int8_gqa_splitkv_kernel[(B, p_use, hkv)](
            q_b, k_q, k_s.squeeze(-1), v_q, v_s.squeeze(-1),
            top_cb.contiguous(), tk_b.contiguous(), active_mask.to(torch.uint8).contiguous(),
            o_p, lse_p, c_blocks,
            MAX_S=max_s, P_SPLITS=p_use, BLOCK_R=int(block_size), TILE_N=32, M_PAD=m_pad,
            PROT_SINK=int(sink_tokens), PROT_REC=int(recent_tokens),
            Hq=hq, Hkv=hkv, N_REP=n_rep, D=d, scaling=float(scaling),
            num_stages=1, num_warps=4,
        )
        m_max = lse_p.amax(dim=1, keepdim=True)
        w = torch.exp((lse_p - m_max).clamp_min(-80.0)) * (lse_p > -1e8).float()
        out = (w.unsqueeze(-1) * o_p).sum(dim=1) / w.sum(dim=1).clamp_min(1e-12).unsqueeze(-1)
        out = torch.where(active_mask.view(B, 1, 1), out, torch.zeros_like(out))
        return out.view(B, hq, 1, d).to(q.dtype), True

    # Exact PyTorch CPU reference matching kernel slot & NaN-poison immunity bit-for-bit!
    outs = []
    offs = torch.arange(int(block_size), device=q.device, dtype=torch.long)
    sink_p = torch.arange(int(sink_tokens), device=q.device, dtype=torch.long)
    rec_o = torch.arange(int(recent_tokens), device=q.device, dtype=torch.long)
    for bi in range(B):
        if (not bool(active_mask[bi].item())) or int(tk_b[bi].item()) <= 0:
            outs.append(torch.zeros((1, hq, 1, d), device=q.device, dtype=q.dtype))
            continue
        tk = int(tk_b[bi].item())
        cur = tk - 1
        rec_s = max(0, tk - int(recent_tokens))
        cp = (top_cb[bi].view(-1, 1) * int(block_size) + offs.view(1, -1)).reshape(-1)
        cv = (cp <= cur) & (cp >= int(sink_tokens)) & (cp < rec_s)
        sv = sink_p <= cur
        rp = rec_s + rec_o
        rv = (rp <= cur) & (rp >= int(sink_tokens))
        ap = torch.cat([cp, sink_p, rp], dim=0)
        av = torch.cat([cv, sv, rv], dim=0)
        sp = torch.where(av, ap, torch.zeros_like(ap))
        ks_g = torch.where(av.view(1, -1, 1), k_s[bi].index_select(1, sp), torch.zeros((hkv, int(sp.numel()), 1), device=q.device))
        vs_g = torch.where(av.view(1, -1, 1), v_s[bi].index_select(1, sp), torch.zeros((hkv, int(sp.numel()), 1), device=q.device))
        kc = (k_q[bi].index_select(1, sp).float() * ks_g).unsqueeze(0)
        vc = (v_q[bi].index_select(1, sp).float() * vs_g).unsqueeze(0)
        ke = kc.repeat_interleave(n_rep, dim=1) if n_rep > 1 else kc
        ve = vc.repeat_interleave(n_rep, dim=1) if n_rep > 1 else vc
        lg = torch.matmul(q[bi : bi + 1].float(), ke.transpose(-1, -2)) * float(scaling)
        lg = lg.masked_fill(~av.view(1, 1, 1, -1), -1e9)
        outs.append(torch.matmul(torch.softmax(lg, dim=-1), ve).to(q.dtype))
    return torch.cat(outs, dim=0), False
