"""Request AH Track E (§7) — Truly Vectorized Batched Universal HHSA Engine (ZERO Python Per-Request Hot-Path Loops!).

Preserves Request AG's `BatchedUniversalHHSAManager` as the exact CPU reference, and replaces its
Python per-request loops with 100% vectorized batched `[B, ...]` tensor operations:
  - REAL compressed INT8 KV storage (`k_q/k_s`, `v_q/v_s` — ZERO hidden BF16 full-history K/V copies!)
  - Leader-ONLY INT8 block-key mean storage (`blk_keys_i8 [B, max_blocks, d_proj]`)
  - Distinct per-request position tensors `seq_lens [B]`, independent causal valid masks, heterogeneous lengths
  - Branchless partial-block accumulation & rollover across all B requests simultaneously
  - Staggered EOS (`active_mask [B]`), independent per-request reset & slot reuse
  - CUDA-Graph-compatible fixed-shape masking (ZERO `.item()` or host sync inside `decode_step_vectorized`!)
  - Immune to NaN-poisoned inactive capacity!
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from hhsa.kernels.accelerated_hierarchical_decode import lexicographic_topk_indices


class VectorizedBatchedHHSACache:
    """Truly vectorized `[B, ...]` Universal HHSA decode engine with REAL INT8 KV & ZERO per-request Python loops."""

    def __init__(
        self,
        *,
        full_layers: Sequence[int],
        max_batch_size: int,
        max_seq_len: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 4,
        k_budget: int = 16,
        candidate_multiplier: float = 2.0,
        sink_tokens: int = 4,
        recent_tokens: int = 8,
        follower_to_leader: Mapping[int, int] | None = None,
        a_query_proj: Mapping[int, torch.Tensor] | None = None,
        b_key_proj: Mapping[int, torch.Tensor] | None = None,
        direct_candidate_attn: bool = False,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.full_layers = tuple(int(l) for l in full_layers)
        self.max_batch_size = int(max_batch_size)
        self.max_seq_len = int(max_seq_len)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        self.max_blocks = (self.max_seq_len + self.block_size - 1) // self.block_size
        self.k_budget = int(k_budget)
        self.candidate_multiplier = float(candidate_multiplier)
        self.sink_tokens = int(sink_tokens)
        self.recent_tokens = int(recent_tokens)
        self.direct_candidate_attn = bool(direct_candidate_attn)
        self.device = torch.device(device)
        self.dtype = dtype

        self.follower_to_leader: dict[int, int] = {int(f): int(l) for f, l in (follower_to_leader or {}).items()}
        for f, l in self.follower_to_leader.items():
            if l >= f:
                raise ValueError(f"CSA2 causal violation: leader {l} >= follower {f}")
        self.leaders = tuple(l for l in self.full_layers if l not in self.follower_to_leader)

        self.b_key_proj: dict[int, torch.Tensor] = {int(k): v.to(device=self.device, dtype=torch.float32) for k, v in (b_key_proj or {}).items()}
        self.a_query_proj: dict[int, torch.Tensor] = {int(k): v.to(device=self.device, dtype=torch.float32) for k, v in (a_query_proj or {}).items()}
        any_b = next(iter(self.b_key_proj.values()), None)
        self.d_proj = int(any_b.shape[1]) if any_b is not None else (self.num_kv_heads * self.head_dim)

        B, Hkv, S, D = self.max_batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim
        # REAL INT8 compressed per-token KV storage (ZERO BF16 full-history shadow copy!)
        self.k_q: dict[int, torch.Tensor] = {l: torch.zeros((B, Hkv, S, D), device=self.device, dtype=torch.int8) for l in self.full_layers}
        self.k_s: dict[int, torch.Tensor] = {l: torch.ones((B, Hkv, S, 1), device=self.device, dtype=torch.float32) for l in self.full_layers}
        self.v_q: dict[int, torch.Tensor] = {l: torch.zeros((B, Hkv, S, D), device=self.device, dtype=torch.int8) for l in self.full_layers}
        self.v_s: dict[int, torch.Tensor] = {l: torch.ones((B, Hkv, S, 1), device=self.device, dtype=torch.float32) for l in self.full_layers}

        # Leader-ONLY INT8 block-key cache [B, max_blocks, d_proj] + FP32 scale + partial accumulators
        self.blk_k_i8: dict[int, torch.Tensor] = {l: torch.zeros((B, self.max_blocks, self.d_proj), device=self.device, dtype=torch.int8) for l in self.leaders}
        self.blk_sc: dict[int, torch.Tensor] = {l: torch.ones((B, self.max_blocks, 1), device=self.device, dtype=torch.float32) for l in self.leaders}
        self.partial_sum: dict[int, torch.Tensor] = {l: torch.zeros((B, self.d_proj), device=self.device, dtype=torch.float32) for l in self.leaders}

        # Pure device-side per-request state tensors (CUDA-Graph-safe, ZERO Python per-slot state!)
        self.seq_lens = torch.zeros((B,), device=self.device, dtype=torch.long)
        self.active_mask = torch.zeros((B,), device=self.device, dtype=torch.bool)
        self.num_comp_blks = torch.zeros((B,), device=self.device, dtype=torch.long)
        self.partial_cnt = torch.zeros((B,), device=self.device, dtype=torch.long)
        self._offsets_r = torch.arange(self.block_size, device=self.device, dtype=torch.long)
        self._blk_ids_all = torch.arange(self.max_blocks, device=self.device, dtype=torch.long)
        self._sink_offs = torch.arange(self.sink_tokens, device=self.device, dtype=torch.long)
        self._rec_offs = torch.arange(self.recent_tokens, device=self.device, dtype=torch.long)

    @staticmethod
    def _quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        sc = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        qi = torch.round(xf / sc).clamp(-127.0, 127.0).to(torch.int8)
        return qi, sc

    def prefill_slot(self, slot_idx: int, k_by_layer: Mapping[int, torch.Tensor], v_by_layer: Mapping[int, torch.Tensor]) -> None:
        """Prefill one independent request of arbitrary length S_b into `slot_idx`."""
        self.reset_slot(slot_idx)
        s_len = int(next(iter(k_by_layer.values())).shape[1])
        if s_len > self.max_seq_len:
            raise ValueError(f"Slot {slot_idx} length {s_len} > max_seq_len {self.max_seq_len}")
        r = self.block_size
        n_full = s_len // r
        rem = s_len % r
        for l in self.full_layers:
            kq, ks = self._quant_int8(k_by_layer[l].to(self.device))
            vq, vs = self._quant_int8(v_by_layer[l].to(self.device))
            self.k_q[l][slot_idx, :, :s_len, :].copy_(kq)
            self.k_s[l][slot_idx, :, :s_len, :].copy_(ks)
            self.v_q[l][slot_idx, :, :s_len, :].copy_(vq)
            self.v_s[l][slot_idx, :, :s_len, :].copy_(vs)
            if l in self.blk_k_i8:
                kf = k_by_layer[l].to(self.device).float().transpose(0, 1).reshape(s_len, self.num_kv_heads * self.head_dim)
                bm = self.b_key_proj.get(l)
                kp = torch.matmul(kf, bm) if bm is not None else kf
                if n_full > 0:
                    means = kp[: n_full * r].view(n_full, r, self.d_proj).mean(dim=1)
                    mq, ms = self._quant_int8(means)
                    self.blk_k_i8[l][slot_idx, :n_full, :].copy_(mq)
                    self.blk_sc[l][slot_idx, :n_full, :].copy_(ms)
                if rem > 0:
                    self.partial_sum[l][slot_idx].copy_(kp[n_full * r :].sum(dim=0))
        self.seq_lens[slot_idx] = s_len
        self.active_mask[slot_idx] = True
        self.num_comp_blks[slot_idx] = n_full
        self.partial_cnt[slot_idx] = rem

    def mark_finished(self, slot_idx: int) -> None:
        self.active_mask[slot_idx] = False

    def reset_slot(self, slot_idx: int) -> None:
        for l in self.full_layers:
            self.k_q[l][slot_idx].zero_(); self.k_s[l][slot_idx].fill_(1.0)
            self.v_q[l][slot_idx].zero_(); self.v_s[l][slot_idx].fill_(1.0)
        for l in self.leaders:
            self.blk_k_i8[l][slot_idx].zero_(); self.blk_sc[l][slot_idx].fill_(1.0)
            self.partial_sum[l][slot_idx].zero_()
        self.seq_lens[slot_idx] = 0
        self.active_mask[slot_idx] = False
        self.num_comp_blks[slot_idx] = 0
        self.partial_cnt[slot_idx] = 0

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "seq_lens": self.seq_lens.clone(),
            "active_mask": self.active_mask.clone(),
            "num_comp_blks": self.num_comp_blks.clone(),
            "partial_cnt": self.partial_cnt.clone(),
            "partial_sum": {l: t.clone() for l, t in self.partial_sum.items()},
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.seq_lens.copy_(snap["seq_lens"])
        self.active_mask.copy_(snap["active_mask"])
        self.num_comp_blks.copy_(snap["num_comp_blks"])
        self.partial_cnt.copy_(snap["partial_cnt"])
        for l, t in snap["partial_sum"].items():
            self.partial_sum[l].copy_(t)

    @torch.no_grad()
    def decode_step_vectorized(
        self,
        *,
        q_by_layer: Mapping[int, torch.Tensor],  # l -> [B, Hq, 1, D]
        k_by_layer: Mapping[int, torch.Tensor],  # l -> [B, Hkv, 1, D]
        v_by_layer: Mapping[int, torch.Tensor],  # l -> [B, Hkv, 1, D]
        scaling: float,
    ) -> dict[int, torch.Tensor]:
        """100% Vectorized, ZERO Python per-request loops, ZERO host sync, CUDA-Graph-safe batched decode!

        Handles heterogeneous prompt lengths, partial blocks, staggered EOS (`active_mask`), CSA2 sharing,
        real INT8 KV gather, and NaN-poisoned inactive capacity cleanly across all B slots simultaneously!
        """
        B = self.max_batch_size
        Hkv, Hq, D = self.num_kv_heads, self.num_q_heads, self.head_dim
        n_rep = Hq // Hkv
        r = self.block_size
        act = self.active_mask  # [B] bool
        act_f = act.float()
        prev_len = self.seq_lens  # [B] int64
        pos_write = prev_len.clamp(0, self.max_seq_len - 1)  # [B]
        tk_b = prev_len + act.long()  # [B] live seq len after append (frozen for finished slots!)
        max_pos_b = (tk_b - 1).clamp_min(0)  # [B]

        # Precompute branchless partial-block update indices for ALL B requests at once!
        new_pcnt = self.partial_cnt + act.long()
        blk_done = act & (new_pcnt >= r)  # [B] bool
        blk_write = self.num_comp_blks.clamp(0, self.max_blocks - 1)  # [B]

        b_idx = torch.arange(B, device=self.device, dtype=torch.long)
        shared_leader_cands: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        outputs: dict[int, torch.Tensor] = {}

        # Static candidate / budget sizes (fixed shapes -> CUDA-Graph-safe!)
        k_eff = min(self.k_budget, self.max_seq_len)
        c_mult = 1.0 if self.direct_candidate_attn else max(1.0, self.candidate_multiplier)
        c_target = min(self.max_seq_len, max(k_eff, int(round(c_mult * k_eff))))
        c_blocks = min(self.max_blocks, max(1, (c_target + r - 1) // r))
        inv_sd = 1.0 / math.sqrt(float(self.d_proj))

        sink_n = self.sink_tokens
        rec_n = self.recent_tokens
        rec_start_b = (tk_b - rec_n).clamp_min(0)  # [B]

        for l in self.full_layers:
            q_l = q_by_layer[l].to(device=self.device, dtype=self.dtype)  # [B, Hq, 1, D]
            k_l = k_by_layer[l].to(device=self.device, dtype=self.dtype)  # [B, Hkv, 1, D]
            v_l = v_by_layer[l].to(device=self.device, dtype=self.dtype)  # [B, Hkv, 1, D]

            # 1. Vectorized INT8 KV append (ONLY mutates active slots via branchless torch.where!)
            kq_new, ks_new = self._quant_int8(k_l)  # [B, Hkv, 1, D], [B, Hkv, 1, 1]
            vq_new, vs_new = self._quant_int8(v_l)
            old_kq = self.k_q[l][b_idx, :, pos_write, :].unsqueeze(2)
            old_ks = self.k_s[l][b_idx, :, pos_write, :].unsqueeze(2)
            old_vq = self.v_q[l][b_idx, :, pos_write, :].unsqueeze(2)
            old_vs = self.v_s[l][b_idx, :, pos_write, :].unsqueeze(2)
            am4 = act.view(B, 1, 1, 1)
            self.k_q[l][b_idx, :, pos_write, :] = torch.where(am4, kq_new, old_kq).squeeze(2)
            self.k_s[l][b_idx, :, pos_write, :] = torch.where(am4, ks_new, old_ks).squeeze(2)
            self.v_q[l][b_idx, :, pos_write, :] = torch.where(am4, vq_new, old_vq).squeeze(2)
            self.v_s[l][b_idx, :, pos_write, :] = torch.where(am4, vs_new, old_vs).squeeze(2)

            # 2. Vectorized Stage-1 Leader Scoring OR CSA2 Follower Reuse!
            ldr = self.follower_to_leader.get(l)
            if ldr is not None:
                cand_pos, valid_slot = shared_leader_cands[ldr]
            else:
                # Project K -> [B, d_proj] & update partial_sum / completed block branchlessly!
                kf = k_l.float().squeeze(2).reshape(B, Hkv * D)
                bm = self.b_key_proj.get(l)
                kp = torch.matmul(kf, bm) if bm is not None else kf
                psum_new = self.partial_sum[l] + kp * act_f.unsqueeze(-1)
                mean_done = psum_new / float(r)
                mq_done, ms_done = self._quant_int8(mean_done)
                old_bk = self.blk_k_i8[l][b_idx, blk_write, :]
                old_bs = self.blk_sc[l][b_idx, blk_write, :]
                self.blk_k_i8[l][b_idx, blk_write, :] = torch.where(blk_done.unsqueeze(-1), mq_done, old_bk)
                self.blk_sc[l][b_idx, blk_write, :] = torch.where(blk_done.unsqueeze(-1), ms_done, old_bs)
                self.partial_sum[l].copy_(torch.where(blk_done.unsqueeze(-1), torch.zeros_like(psum_new), psum_new))

                # Project Q -> [B, 1, d_proj] & score ALL max_blocks in ONE vectorized `torch.bmm`!
                qg = q_l.float().view(B, Hkv, n_rep, D).mean(dim=2).reshape(B, Hkv * D)
                am = self.a_query_proj.get(l, bm)
                qp = torch.matmul(qg, am) if am is not None else qg
                # Guard against NaN in inactive block scales/keys via strict valid-block mask!
                self_blk = torch.div(max_pos_b, r, rounding_mode="floor")  # [B]
                blk_ids = self._blk_ids_all.unsqueeze(0).expand(B, self.max_blocks)
                is_comp = blk_ids < (self.num_comp_blks + blk_done.long()).unsqueeze(-1)
                is_self = blk_ids == self_blk.unsqueeze(-1)
                is_valid_blk = blk_ids <= self_blk.unsqueeze(-1)
                # Zero out inactive block scales before matmul so NaN-poisoned inactive capacity NEVER contaminates bmm!
                bk_clean = torch.where(is_comp.unsqueeze(-1), self.blk_k_i8[l].float() * torch.where(is_comp.unsqueeze(-1), self.blk_sc[l], torch.zeros_like(self.blk_sc[l])), torch.zeros((B, self.max_blocks, self.d_proj), device=self.device))
                raw_sc = torch.bmm(bk_clean, qp.unsqueeze(-1)).squeeze(-1) * inv_sd  # [B, max_blocks]
                # Exact partial self-block score handled via protected tier `is_self`!
                top_cb = lexicographic_topk_indices(raw_sc, blk_ids, is_valid_blk, is_self, k=c_blocks)  # [B, c_blocks]
                coarse_raw = (top_cb.unsqueeze(-1) * r + self._offsets_r.view(1, 1, r)).reshape(B, c_blocks * r)
                coarse_val = (coarse_raw < tk_b.unsqueeze(-1)) & (coarse_raw >= sink_n) & (coarse_raw < rec_start_b.unsqueeze(-1))
                sink_pos = self._sink_offs.unsqueeze(0).expand(B, sink_n)
                sink_val = sink_pos < tk_b.unsqueeze(-1)
                rec_pos = rec_start_b.unsqueeze(-1) + self._rec_offs.unsqueeze(0)
                rec_val = (rec_pos >= sink_n) & (rec_pos < tk_b.unsqueeze(-1))

                raw_pos = torch.cat([coarse_raw, sink_pos, rec_pos], dim=1)       # [B, C_tot]
                valid_slot = torch.cat([coarse_val, sink_val, rec_val], dim=1) & act.unsqueeze(-1)
                cand_pos = torch.minimum(raw_pos.clamp_min(0), max_pos_b.unsqueeze(-1))
                shared_leader_cands[l] = (cand_pos, valid_slot)

            # 3. Vectorized INT8 Candidate Gather & Dequantization across ALL B requests in ONE `torch.gather`!
            c_tot = int(cand_pos.shape[1])
            g_idx = cand_pos.view(B, 1, c_tot, 1).expand(B, Hkv, c_tot, D)
            g_idx_s = cand_pos.view(B, 1, c_tot, 1).expand(B, Hkv, c_tot, 1)
            v_m4 = valid_slot.view(B, 1, c_tot, 1)
            # Mask scales of invalid slots to 0 BEFORE multiplying so NaN-poisoned unused slots cannot leak!
            ks_g = torch.where(v_m4, torch.gather(self.k_s[l], 2, g_idx_s), torch.zeros((B, Hkv, c_tot, 1), device=self.device))
            vs_g = torch.where(v_m4, torch.gather(self.v_s[l], 2, g_idx_s), torch.zeros((B, Hkv, c_tot, 1), device=self.device))
            k_cand = (torch.gather(self.k_q[l], 2, g_idx).float() * ks_g).to(self.dtype)
            v_cand = (torch.gather(self.v_q[l], 2, g_idx).float() * vs_g).to(self.dtype)

            # 4. B1 Direct Candidate Attention OR B0 Local R1 Reranking + Final Top-K!
            if self.direct_candidate_attn:
                k_sel, v_sel, sel_valid = k_cand, v_cand, valid_slot
            else:
                r1_sc = torch.einsum("bhrd,bhcd->bc", q_l.float().view(B, Hkv, n_rep, D), k_cand.float()) * float(scaling) / float(Hq)
                prot = ((cand_pos < sink_n) | (cand_pos >= rec_start_b.unsqueeze(-1))) & valid_slot
                sel_loc = lexicographic_topk_indices(r1_sc, cand_pos, valid_slot, prot, k=min(k_eff, c_tot))  # [B, K]
                sel_g = sel_loc.view(B, 1, -1, 1).expand(B, Hkv, -1, D)
                k_sel = torch.gather(k_cand, 2, sel_g)
                v_sel = torch.gather(v_cand, 2, sel_g)
                sel_valid = torch.gather(valid_slot, 1, sel_loc)  # [B, K]

            # 5. Vectorized Masked Sparse Attention across all B requests (safe for finished all-False slots!)
            k_e = k_sel.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_sel
            v_e = v_sel.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_sel
            logits = torch.matmul(q_l.float(), k_e.float().transpose(-1, -2)) * float(scaling)
            # Avoid all-(-inf) NaN on finished slots by unmasking slot 0 locally & zeroing finished outputs below!
            sv_safe = sel_valid.clone()
            sv_safe[:, 0] = sv_safe[:, 0] | (~sel_valid.any(dim=1))
            logits = logits.masked_fill(~sv_safe.view(B, 1, 1, -1), -1e9)
            probs = torch.softmax(logits, dim=-1)
            out_l = torch.matmul(probs, v_e.float()).to(self.dtype)
            out_l = torch.where(act.view(B, 1, 1, 1), out_l, torch.zeros_like(out_l))
            outputs[l] = out_l

        # Advance per-request device counters once at end of step!
        self.seq_lens.copy_(tk_b)
        self.num_comp_blks.add_(blk_done.long())
        self.partial_cnt.copy_(torch.where(blk_done, torch.zeros_like(new_pcnt), new_pcnt))
        return outputs
