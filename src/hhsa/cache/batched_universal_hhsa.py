"""Request AG Track G (§9) — Genuine Multi-Request Independent Batched Universal HHSA Engine.

Satisfies EVERY §9 correctness contract without claiming whole-model batching prematurely:
  - Independent sequence & cache ownership per request (`req_id` -> dedicated slot `b` in `[0..B-1]`)
  - Distinct prompt lengths (including non-block-aligned `S_b % r != 0` partial blocks!)
  - Independent logical positions, causal valid masks, and sink/recent protection per request
  - Independent leader selections & CSA2 cross-layer candidate sharing per request (ZERO cross-batch leakage!)
  - Staggered EOS completion (finished requests freeze cleanly while active requests keep decoding!)
  - Per-request reset (clearing slot `b` leaves all other slots `b' != b` bitwise untouched!)
  - Exact element-by-element (`b = 0..B-1`) parity against standalone `B = 1` execution!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from hhsa.kernels.accelerated_hierarchical_decode import lexicographic_topk_indices


@dataclass
class _RequestSlotState:
    slot_idx: int
    seq_len: int = 0
    finished: bool = False
    num_completed_blocks: int = 0
    partial_count: int = 0


class BatchedUniversalHHSAManager:
    """Genuine multi-request independent batched HHSA KV + INT8 Block-Key Mean / Asymmetric PCA cache."""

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

        # Static preallocated per-layer KV storage [B, Hkv, S_max, D]
        self.k_cache: dict[int, torch.Tensor] = {
            l: torch.zeros((self.max_batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim), device=self.device, dtype=self.dtype)
            for l in self.full_layers
        }
        self.v_cache: dict[int, torch.Tensor] = {
            l: torch.zeros((self.max_batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim), device=self.device, dtype=self.dtype)
            for l in self.full_layers
        }
        # Leader-ONLY INT8 block-key mean storage [B, max_blocks, d_proj] + FP32 scale [B, max_blocks, 1] + partial_sum [B, d_proj]
        self.blk_keys_i8: dict[int, torch.Tensor] = {
            l: torch.zeros((self.max_batch_size, self.max_blocks, self.d_proj), device=self.device, dtype=torch.int8)
            for l in self.leaders
        }
        self.blk_scales: dict[int, torch.Tensor] = {
            l: torch.ones((self.max_batch_size, self.max_blocks, 1), device=self.device, dtype=torch.float32)
            for l in self.leaders
        }
        self.partial_sum: dict[int, torch.Tensor] = {
            l: torch.zeros((self.max_batch_size, self.d_proj), device=self.device, dtype=torch.float32)
            for l in self.leaders
        }

        self.slots: list[_RequestSlotState] = [_RequestSlotState(slot_idx=i) for i in range(self.max_batch_size)]
        self._leader_cands_by_step: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _project_k_flat(self, layer_idx: int, k_toks: torch.Tensor) -> torch.Tensor:
        # k_toks: [Hkv, T, D] -> [T, d_proj]
        kf = k_toks.transpose(0, 1).reshape(int(k_toks.shape[1]), self.num_kv_heads * self.head_dim).float()
        bm = self.b_key_proj.get(layer_idx)
        return torch.matmul(kf, bm) if bm is not None else kf

    def _project_q_flat(self, layer_idx: int, q_tok: torch.Tensor) -> torch.Tensor:
        # q_tok: [Hq, D] -> [d_proj]
        n_rep = self.num_q_heads // self.num_kv_heads
        qg = q_tok.view(self.num_kv_heads, n_rep, self.head_dim).mean(dim=1).reshape(self.num_kv_heads * self.head_dim).float()
        am = self.a_query_proj.get(layer_idx, self.b_key_proj.get(layer_idx))
        return torch.matmul(qg, am) if am is not None else qg

    def _append_leader_blocks(self, layer_idx: int, slot_idx: int, k_proj: torch.Tensor, prev_len: int) -> None:
        # k_proj: [T, d_proj]
        r = self.block_size
        n_comp = prev_len // r
        p_cnt = prev_len % r
        psum = self.partial_sum[layer_idx][slot_idx]
        for ti in range(int(k_proj.shape[0])):
            psum.add_(k_proj[ti])
            p_cnt += 1
            if p_cnt == r:
                mean_v = psum / float(r)
                sc = (mean_v.abs().amax() / 127.0).clamp_min(1e-8)
                qi = torch.round(mean_v / sc).clamp(-127, 127).to(torch.int8)
                self.blk_keys_i8[layer_idx][slot_idx, n_comp].copy_(qi)
                self.blk_scales[layer_idx][slot_idx, n_comp, 0] = sc
                psum.zero_()
                p_cnt = 0
                n_comp += 1

    def prefill_request(
        self,
        slot_idx: int,
        k_by_layer: Mapping[int, torch.Tensor],  # l -> [Hkv, S_b, D]
        v_by_layer: Mapping[int, torch.Tensor],
    ) -> None:
        """Prefill an independent request of arbitrary length S_b into `slot_idx` without touching any other slot!"""
        self.reset_request(slot_idx)
        s_len = int(next(iter(k_by_layer.values())).shape[1])
        if s_len > self.max_seq_len:
            raise ValueError(f"Request slot {slot_idx} length {s_len} > max_seq_len {self.max_seq_len}")
        for l in self.full_layers:
            self.k_cache[l][slot_idx, :, :s_len, :].copy_(k_by_layer[l].to(device=self.device, dtype=self.dtype))
            self.v_cache[l][slot_idx, :, :s_len, :].copy_(v_by_layer[l].to(device=self.device, dtype=self.dtype))
            if l in self.blk_keys_i8:
                kp = self._project_k_flat(l, k_by_layer[l])
                self._append_leader_blocks(l, slot_idx, kp, prev_len=0)
        st = self.slots[slot_idx]
        st.seq_len = s_len
        st.finished = False
        st.num_completed_blocks = s_len // self.block_size
        st.partial_count = s_len % self.block_size

    def mark_finished(self, slot_idx: int) -> None:
        self.slots[slot_idx].finished = True

    def reset_request(self, slot_idx: int) -> None:
        """Reset ONLY `slot_idx` in-place, leaving all other batch slots bitwise untouched!"""
        for l in self.full_layers:
            self.k_cache[l][slot_idx].zero_()
            self.v_cache[l][slot_idx].zero_()
        for l in self.leaders:
            self.blk_keys_i8[l][slot_idx].zero_()
            self.blk_scales[l][slot_idx].fill_(1.0)
            self.partial_sum[l][slot_idx].zero_()
        self.slots[slot_idx] = _RequestSlotState(slot_idx=slot_idx)

    def decode_step_batch(
        self,
        *,
        slot_indices: Sequence[int],
        q_by_layer: Mapping[int, torch.Tensor],  # l -> [B_act, Hq, 1, D]
        k_by_layer: Mapping[int, torch.Tensor],  # l -> [B_act, Hkv, 1, D]
        v_by_layer: Mapping[int, torch.Tensor],  # l -> [B_act, Hkv, 1, D]
        scaling: float,
    ) -> dict[int, torch.Tensor]:
        """Execute ONE synchronized batched decode step across heterogeneous-length active requests.

        Finished requests (`slots[b].finished == True`) are skipped without mutating their cache and return zeros.
        Every active request executes independent causal positions, independent leader Top-C candidate pools,
        and independent local R1 reranking (mathematically identical to standalone `B = 1`!).
        """
        self._leader_cands_by_step.clear()
        b_act = len(slot_indices)
        r = self.block_size
        n_rep = self.num_q_heads // self.num_kv_heads
        outputs: dict[int, torch.Tensor] = {}

        # Advance logical seq_len snapshot per slot once at end of layer loop
        prev_lens = [self.slots[s].seq_len for s in slot_indices]

        for l in self.full_layers:
            out_l = torch.zeros((b_act, self.num_q_heads, 1, self.head_dim), device=self.device, dtype=self.dtype)
            q_l = q_by_layer[l].to(device=self.device, dtype=self.dtype)
            k_l = k_by_layer[l].to(device=self.device, dtype=self.dtype)
            v_l = v_by_layer[l].to(device=self.device, dtype=self.dtype)

            for bi, s_idx in enumerate(slot_indices):
                st = self.slots[s_idx]
                if st.finished:
                    continue
                p_len = prev_lens[bi]
                tk = p_len + 1
                self.k_cache[l][s_idx, :, p_len : tk, :].copy_(k_l[bi])
                self.v_cache[l][s_idx, :, p_len : tk, :].copy_(v_l[bi])

                # Full retention when tk <= k_budget
                k_eff = min(self.k_budget, tk)
                if k_eff >= tk:
                    ks = self.k_cache[l][s_idx : s_idx + 1, :, :tk, :]
                    vs = self.v_cache[l][s_idx : s_idx + 1, :, :tk, :]
                    if l in self.blk_keys_i8:
                        self._append_leader_blocks(l, s_idx, self._project_k_flat(l, k_l[bi]), prev_len=p_len)
                    out_l[bi : bi + 1] = F.scaled_dot_product_attention(q_l[bi : bi + 1], ks, vs, scale=float(scaling), enable_gqa=(n_rep > 1))
                    continue

                ldr = self.follower_to_leader.get(l)
                sink_n = min(self.sink_tokens, tk)
                rec_start = max(0, tk - self.recent_tokens)

                if ldr is not None:
                    cand_pos, valid_slot = self._leader_cands_by_step[(ldr, s_idx)]
                else:
                    kp = self._project_k_flat(l, k_l[bi])
                    self._append_leader_blocks(l, s_idx, kp, prev_len=p_len)
                    n_comp = tk // r
                    p_cnt = tk % r
                    n_blk = n_comp + (1 if p_cnt > 0 else 0)
                    qp = self._project_q_flat(l, q_l[bi, :, 0, :])
                    inv_sd = 1.0 / math.sqrt(float(self.d_proj))
                    sc_list = []
                    if n_comp > 0:
                        bk_f = self.blk_keys_i8[l][s_idx, :n_comp].float() * self.blk_scales[l][s_idx, :n_comp]
                        sc_list.append(torch.matmul(bk_f, qp) * inv_sd)
                    if p_cnt > 0:
                        pm = self.partial_sum[l][s_idx] / float(p_cnt)
                        sc_list.append((torch.dot(pm, qp) * inv_sd).unsqueeze(0))
                    blk_sc = torch.cat(sc_list, dim=0)
                    blk_ids = torch.arange(n_blk, device=self.device, dtype=torch.long)
                    blk_val = torch.ones((n_blk,), device=self.device, dtype=torch.bool)
                    blk_self = blk_ids == (n_blk - 1)
                    c_target = min(tk, max(k_eff, int(round(self.candidate_multiplier * k_eff))))
                    c_blocks = min(n_blk, max(1, (c_target + r - 1) // r))
                    top_cb = lexicographic_topk_indices(blk_sc, blk_ids, blk_val, blk_self, k=c_blocks)
                    coarse_raw = (top_cb.unsqueeze(-1) * r + torch.arange(r, device=self.device)).reshape(-1)
                    coarse_valid = (coarse_raw < tk) & (coarse_raw >= sink_n) & (coarse_raw < rec_start)
                    sink_pos = torch.arange(sink_n, device=self.device, dtype=torch.long)
                    sink_val = torch.ones((sink_n,), device=self.device, dtype=torch.bool)
                    rec_pos = torch.arange(rec_start, tk, device=self.device, dtype=torch.long)
                    rec_val = rec_pos >= sink_n
                    cand_pos = torch.cat([coarse_raw, sink_pos, rec_pos], dim=0).clamp(0, tk - 1)
                    valid_slot = torch.cat([coarse_valid, sink_val, rec_val], dim=0)
                    self._leader_cands_by_step[(l, s_idx)] = (cand_pos, valid_slot)

                # Local R1 reranking strictly over this request's own KV cache!
                k_cand = self.k_cache[l][s_idx : s_idx + 1, :, cand_pos, :]
                v_cand = self.v_cache[l][s_idx : s_idx + 1, :, cand_pos, :]
                q_g = q_l[bi : bi + 1].float().view(1, self.num_kv_heads, n_rep, self.head_dim)
                r1_sc = (torch.einsum("bhrd,bhcd->bc", q_g, k_cand.float()) * float(scaling) / float(self.num_q_heads)).squeeze(0)
                prot_slot = ((cand_pos < sink_n) | (cand_pos >= rec_start)) & valid_slot
                sel_loc = lexicographic_topk_indices(r1_sc, cand_pos, valid_slot, prot_slot, k=min(k_eff, int(cand_pos.numel())))
                ks = k_cand[:, :, sel_loc, :]
                vs = v_cand[:, :, sel_loc, :]
                out_l[bi : bi + 1] = F.scaled_dot_product_attention(q_l[bi : bi + 1], ks, vs, scale=float(scaling), enable_gqa=(n_rep > 1))

            outputs[l] = out_l

        for bi, s_idx in enumerate(slot_indices):
            st = self.slots[s_idx]
            if not st.finished:
                st.seq_len = prev_lens[bi] + 1
                st.num_completed_blocks = st.seq_len // r
                st.partial_count = st.seq_len % r
        return outputs
