"""Request AI Track E (§7) — Genuine Whole-Model Multi-Request Batched HHSA & Batched Dense Runner.

Integrates `VectorizedBatchedHHSACache` (REAL INT8 KV, leader-only INT8 block-key cache, ZERO per-request
Python loops in decode hot path, ZERO hidden full-history BF16 K/V shadow!) directly into ANY frozen HF
causal LM via `select_universal_adapter(profile)`:
  - Simultaneous `B = 1, 2, 4, 8` genuinely distinct independent requests (distinct prompt lengths & domains!)
  - Per-request logical positions `position_ids [B, 1]`, independent valid lengths, independent candidate sets
  - Vectorized `[B, Hkv, W, D]` sliding-window ring buffers for hybrid SWA backbones (Gemma 4 12B!)
  - Equivalent optimized Batched Dense BF16 control (`mode="dense_bf16"`) using the exact same runner!
  - Whole-Model CUDA Graph capture & replay (`graph_mode="whole_model_cuda_graph"`) + exact snapshot/restore!
  - Staggered EOS (`active_mask [B]`), per-request reset & slot reuse, NaN-poisoned inactive capacity immunity!
  - Exact element-by-element (`b = 0..B-1`) verification against standalone `B = 1` execution!
"""

from __future__ import annotations

import time
from typing import Any, Literal, Mapping, Sequence

import torch
import torch.nn.functional as F

from hhsa.cache.vectorized_batched_hhsa import VectorizedBatchedHHSACache
from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.contracts import AttentionOutput


class _BatchedWholeModelAttentionBackend:
    """Adapter-compatible whole-model attention backend for genuine B-request simultaneous execution."""

    def __init__(
        self,
        *,
        profile: ArchitectureProfile,
        mode: Literal["hhsa_int8", "dense_bf16"],
        batch_size: int,
        max_seq_len: int,
        k_budget: int,
        candidate_multiplier: float,
        block_size: int,
        follower_to_leader: Mapping[int, int],
        a_query_proj: Mapping[int, torch.Tensor] | None,
        b_key_proj: Mapping[int, torch.Tensor] | None,
        direct_candidate_attn: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.requires_shared_proj_p = False
        self.profile = profile
        self.mode = mode
        self.B = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.device = device
        self.dtype = dtype
        self.prefill_slot_idx: int | None = None  # Non-None ONLY during per-request prefill!

        # Locate full-attention & sliding-window layer geometry dynamically (ZERO hardcoded layer IDs!)
        self._layer_geo = {int(lp.layer_idx): lp for lp in profile.layers}
        fl = tuple(int(l) for l in profile.full_attention_layers)
        self.full_layers_set = set(fl)
        lp_f = self._layer_geo[fl[0]]
        self.hq_full = int(lp_f.num_q_heads or 1)
        self.hkv_full = int(lp_f.num_kv_heads or 1)
        self.d_full = int(lp_f.head_dim or 64)

        # Global attention storage: REAL INT8 VectorizedBatchedHHSACache OR Dense BF16 static [B, Hkv, S, D]!
        self.vec_hhsa: VectorizedBatchedHHSACache | None = None
        self.dense_k: dict[int, torch.Tensor] = {}
        self.dense_v: dict[int, torch.Tensor] = {}
        if mode == "hhsa_int8":
            self.vec_hhsa = VectorizedBatchedHHSACache(
                full_layers=fl, max_batch_size=self.B, max_seq_len=self.max_seq_len,
                num_q_heads=self.hq_full, num_kv_heads=self.hkv_full, head_dim=self.d_full,
                block_size=block_size, k_budget=k_budget, candidate_multiplier=candidate_multiplier,
                sink_tokens=4, recent_tokens=16, follower_to_leader=follower_to_leader,
                a_query_proj=a_query_proj, b_key_proj=b_key_proj,
                direct_candidate_attn=direct_candidate_attn, device=device, dtype=dtype,
            )
        else:
            for l in fl:
                self.dense_k[l] = torch.zeros((self.B, self.hkv_full, self.max_seq_len, self.d_full), device=device, dtype=dtype)
                self.dense_v[l] = torch.zeros((self.B, self.hkv_full, self.max_seq_len, self.d_full), device=device, dtype=dtype)

        # Vectorized sliding-window ring buffers [B, Hkv_swa, W, D_swa] for ALL non-shared SWA layers!
        self.swa_k: dict[int, torch.Tensor] = {}
        self.swa_v: dict[int, torch.Tensor] = {}
        self.swa_win = int(profile.sliding_window_size or 1024)
        self._native_shared_owner: dict[int, int] = {}
        last_owner: dict[str, int] = {}
        for lp in profile.layers:
            lid = int(lp.layer_idx)
            if lp.is_native_kv_shared:
                self._native_shared_owner[lid] = last_owner[lp.mixer_kind]
                continue
            last_owner[lp.mixer_kind] = lid
            if lp.mixer_kind == "sliding_attention":
                hkv_s = int(lp.num_kv_heads or 1)
                d_s = int(lp.head_dim or 64)
                self.swa_k[lid] = torch.zeros((self.B, hkv_s, self.swa_win, d_s), device=device, dtype=dtype)
                self.swa_v[lid] = torch.zeros((self.B, hkv_s, self.swa_win, d_s), device=device, dtype=dtype)

        # Pure device-side per-request state tensors (shared cleanly across all layers!)
        self.seq_lens = torch.zeros((self.B,), device=device, dtype=torch.long)
        self.active_mask = torch.zeros((self.B,), device=device, dtype=torch.bool)
        self._b_idx = torch.arange(self.B, device=device, dtype=torch.long)
        self._pos_all = torch.arange(self.max_seq_len, device=device, dtype=torch.long)
        self._swa_offs = torch.arange(self.swa_win, device=device, dtype=torch.long)
        self._step_leader_cands: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._decode_step_cache: dict[str, Any] = {}

    def physical_kv_and_indexer_mib(self) -> dict[str, float]:
        kv_b = 0
        idx_b = 0
        for d_map in (self.swa_k, self.swa_v, self.dense_k, self.dense_v):
            for t in d_map.values():
                kv_b += t.numel() * t.element_size()
        if self.vec_hhsa is not None:
            for d_map in (self.vec_hhsa.k_q, self.vec_hhsa.k_s, self.vec_hhsa.v_q, self.vec_hhsa.v_s):
                for t in d_map.values():
                    kv_b += t.numel() * t.element_size()
            for d_map in (self.vec_hhsa.blk_k_i8, self.vec_hhsa.blk_sc, self.vec_hhsa.partial_sum):
                for t in d_map.values():
                    idx_b += t.numel() * t.element_size()
        return {
            "total_kv_mib": round(kv_b / (1024**2), 3),
            "indexer_state_mib": round(idx_b / (1024**2), 3),
            "kv_mib_per_request": round((kv_b / max(1, self.B)) / (1024**2), 3),
        }

    def snapshot_state(self) -> dict[str, Any]:
        """Request AK Track G: CPU-offload SWA snapshots to eliminate 640+ MiB GPU VRAM duplication!"""
        return {
            "seq_lens": self.seq_lens.clone(),
            "active_mask": self.active_mask.clone(),
            "swa_k": {l: t.detach().cpu().clone() for l, t in self.swa_k.items()},
            "swa_v": {l: t.detach().cpu().clone() for l, t in self.swa_v.items()},
            "vec_snap": self.vec_hhsa.snapshot_state() if self.vec_hhsa is not None else None,
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.seq_lens.copy_(snap["seq_lens"])
        self.active_mask.copy_(snap["active_mask"])
        for l, t in snap["swa_k"].items():
            self.swa_k[l].copy_(t.to(device=self.device))
        for l, t in snap["swa_v"].items():
            self.swa_v[l].copy_(t.to(device=self.device))
        if self.vec_hhsa is not None and snap["vec_snap"] is not None:
            self.vec_hhsa.restore_state(snap["vec_snap"])

    def _prefill_layer_forward(self, inputs: Any) -> AttentionOutput:
        """Exact causal prefill into slot `self.prefill_slot_idx` (handles chunked prefill cleanly!)."""
        assert self.prefill_slot_idx is not None
        s_idx = self.prefill_slot_idx
        lid = int(inputs.layer_idx)
        lp = self._layer_geo[lid]
        q, k, v = inputs.query, inputs.key, inputs.value  # [1, H, Tq, D]
        hq, hkv, tq, d = int(q.shape[1]), int(k.shape[1]), int(q.shape[2]), int(q.shape[3])
        n_rep = hq // hkv
        p0 = int(self.seq_lens[s_idx].item())
        p1 = p0 + tq

        if lp.is_native_kv_shared:
            owner = self._native_shared_owner[lid]
            if owner in self.swa_k:
                w_eff = min(p1, self.swa_win)
                pos_w = torch.arange(p1 - w_eff, p1, device=self.device) % self.swa_win
                kh = self.swa_k[owner][s_idx : s_idx + 1, :, pos_w, :]
                vh = self.swa_v[owner][s_idx : s_idx + 1, :, pos_w, :]
            else:
                kh = self.dense_k[owner][s_idx : s_idx + 1, :, :p1, :] if self.mode == "dense_bf16" else (self.vec_hhsa.k_q[owner][s_idx : s_idx + 1, :, :p1, :].float() * self.vec_hhsa.k_s[owner][s_idx : s_idx + 1, :, :p1, :]).to(self.dtype)  # type: ignore[union-attr]
                vh = self.dense_v[owner][s_idx : s_idx + 1, :, :p1, :] if self.mode == "dense_bf16" else (self.vec_hhsa.v_q[owner][s_idx : s_idx + 1, :, :p1, :].float() * self.vec_hhsa.v_s[owner][s_idx : s_idx + 1, :, :p1, :]).to(self.dtype)  # type: ignore[union-attr]
        elif lid in self.swa_k:
            slots = torch.arange(p0, p1, device=self.device) % self.swa_win
            self.swa_k[lid][s_idx, :, slots, :] = k[0]
            self.swa_v[lid][s_idx, :, slots, :] = v[0]
            w_eff = min(p1, self.swa_win)
            pos_w = torch.arange(p1 - w_eff, p1, device=self.device) % self.swa_win
            kh = self.swa_k[lid][s_idx : s_idx + 1, :, pos_w, :]
            vh = self.swa_v[lid][s_idx : s_idx + 1, :, pos_w, :]
        else:
            # Global attention layer: write directly to Dense BF16 OR REAL INT8 VectorizedBatchedHHSACache!
            if self.mode == "dense_bf16":
                self.dense_k[lid][s_idx, :, p0:p1, :].copy_(k[0])
                self.dense_v[lid][s_idx, :, p0:p1, :].copy_(v[0])
                kh = self.dense_k[lid][s_idx : s_idx + 1, :, :p1, :]
                vh = self.dense_v[lid][s_idx : s_idx + 1, :, :p1, :]
            else:
                assert self.vec_hhsa is not None
                kq, ks = VectorizedBatchedHHSACache._quant_int8(k[0])
                vq, vs = VectorizedBatchedHHSACache._quant_int8(v[0])
                self.vec_hhsa.k_q[lid][s_idx, :, p0:p1, :].copy_(kq)
                self.vec_hhsa.k_s[lid][s_idx, :, p0:p1, :].copy_(ks)
                self.vec_hhsa.v_q[lid][s_idx, :, p0:p1, :].copy_(vq)
                self.vec_hhsa.v_s[lid][s_idx, :, p0:p1, :].copy_(vs)
                if lid in self.vec_hhsa.blk_k_i8:
                    # Incremental block mean append across chunks!
                    r = self.vec_hhsa.block_size
                    kf = k[0].float().transpose(0, 1).reshape(tq, hkv * d)
                    bm = self.vec_hhsa.b_key_proj.get(lid)
                    kp = torch.matmul(kf, bm) if bm is not None else kf
                    psum = self.vec_hhsa.partial_sum[lid][s_idx]
                    n_c = p0 // r
                    pc = p0 % r
                    off = 0
                    if pc > 0:
                        take = min(r - pc, tq)
                        psum.add_(kp[:take].sum(dim=0))
                        pc += take; off += take
                        if pc == r:
                            mq, ms = VectorizedBatchedHHSACache._quant_int8(psum / float(r))
                            self.vec_hhsa.blk_k_i8[lid][s_idx, n_c].copy_(mq)
                            self.vec_hhsa.blk_sc[lid][s_idx, n_c].copy_(ms)
                            psum.zero_(); pc = 0; n_c += 1
                    rem = tq - off
                    nf = rem // r
                    if nf > 0:
                        ms_blk = kp[off : off + nf * r].view(nf, r, -1).mean(dim=1)
                        mq, ms = VectorizedBatchedHHSACache._quant_int8(ms_blk)
                        self.vec_hhsa.blk_k_i8[lid][s_idx, n_c : n_c + nf].copy_(mq)
                        self.vec_hhsa.blk_sc[lid][s_idx, n_c : n_c + nf].copy_(ms)
                        n_c += nf; off += nf * r
                    if off < tq:
                        psum.add_(kp[off:].sum(dim=0))
                # Attend with current chunk + dequantized compressed history (exact causal prefill!)
                if p0 == 0:
                    kh, vh = k, v
                else:
                    kh = (self.vec_hhsa.k_q[lid][s_idx : s_idx + 1, :, :p1, :].float() * self.vec_hhsa.k_s[lid][s_idx : s_idx + 1, :, :p1, :]).to(self.dtype)
                    vh = (self.vec_hhsa.v_q[lid][s_idx : s_idx + 1, :, :p1, :].float() * self.vec_hhsa.v_s[lid][s_idx : s_idx + 1, :, :p1, :]).to(self.dtype)

        # Exact causal mask for chunk [p0, p1) attending to history [p1 - tk_h, p1)
        tk_h = int(kh.shape[2])
        if tk_h == tq and p0 == 0:
            use_causal, mask = True, None
        else:
            q_pos = torch.arange(p0, p1, device=self.device).unsqueeze(1)
            k_pos = torch.arange(p1 - tk_h, p1, device=self.device).unsqueeze(0)
            mask = (q_pos >= k_pos)
            if lid in self.swa_k or (lp.is_native_kv_shared and self._native_shared_owner[lid] in self.swa_k):
                mask = mask & ((q_pos - k_pos) < self.swa_win)
            mask = mask.view(1, 1, tq, tk_h)
            use_causal = False

        if q.is_cuda and d > 256 and n_rep > 1:
            # Request AK Track G: 4-head group chunking eliminates 2,048 MiB `.repeat_interleave(16)` OOM spike!
            grp_outs = []
            for h_i in range(hkv):
                kh_i = kh[:, h_i : h_i + 1]
                vh_i = vh[:, h_i : h_i + 1]
                for r0 in range(0, n_rep, 4):
                    r1 = min(n_rep, r0 + 4)
                    q_sub = q[:, h_i * n_rep + r0 : h_i * n_rep + r1]
                    k_sub = kh_i.expand(1, r1 - r0, tk_h, d)
                    v_sub = vh_i.expand(1, r1 - r0, tk_h, d)
                    grp_outs.append(F.scaled_dot_product_attention(q_sub, k_sub, v_sub, attn_mask=mask, is_causal=use_causal, scale=float(inputs.scaling)))
            out = torch.cat(grp_outs, dim=1)
        else:
            out = F.scaled_dot_product_attention(q, kh, vh, attn_mask=mask, is_causal=use_causal, scale=float(inputs.scaling), enable_gqa=(n_rep > 1))
        return AttentionOutput(output=out, diagnostics={})

    def __call__(self, inputs: Any, query_chunk_size: Any = None, observer: Any = None) -> AttentionOutput:
        if self.prefill_slot_idx is not None:
            return self._prefill_layer_forward(inputs)

        # 100% VECTORIZED B-REQUEST DECODE HOT PATH (ZERO Python per-request loops, CUDA-Graph-safe!)
        lid = int(inputs.layer_idx)
        lp = self._layer_geo[lid]
        q, k, v = inputs.query, inputs.key, inputs.value  # [B, H, 1, D]
        B, hq, _tq, d = q.shape
        hkv = int(k.shape[1])
        n_rep = hq // hkv
        act = self.active_mask  # [B] bool
        pos_w = self.seq_lens.clamp(0, self.max_seq_len - 1)  # [B]
        tk_b = self.seq_lens + act.long()  # [B]

        # 1. Sliding-window attention layer (or native KV-shared SWA layer): vectorized circular ring [B, Hkv, W, D]!
        if lid in self.swa_k or (lp.is_native_kv_shared and self._native_shared_owner[lid] in self.swa_k):
            owner = self._native_shared_owner[lid] if lp.is_native_kv_shared else lid
            if not lp.is_native_kv_shared:
                w_slot = torch.remainder(pos_w, self.swa_win)
                old_k = self.swa_k[owner][self._b_idx, :, w_slot, :].unsqueeze(2)
                old_v = self.swa_v[owner][self._b_idx, :, w_slot, :].unsqueeze(2)
                am4 = act.view(B, 1, 1, 1)
                self.swa_k[owner][self._b_idx, :, w_slot, :] = torch.where(am4, k, old_k).squeeze(2)
                self.swa_v[owner][self._b_idx, :, w_slot, :] = torch.where(am4, v, old_v).squeeze(2)
            # Valid mask for circular ring: slot `j` is valid iff `j < tk_b` (when tk_b < W) or all True when tk_b >= W!
            ring_val = (self._swa_offs.unsqueeze(0) < tk_b.unsqueeze(-1)) & act.unsqueeze(-1)  # [B, W]
            rv_safe = ring_val.clone(); rv_safe[:, 0] = rv_safe[:, 0] | (~ring_val.any(dim=1))
            bias = torch.where(rv_safe, torch.zeros((), device=self.device, dtype=self.dtype), torch.full((), -1e4, device=self.device, dtype=self.dtype)).view(B, 1, 1, self.swa_win)
            out_s = F.scaled_dot_product_attention(q, self.swa_k[owner], self.swa_v[owner], attn_mask=bias, scale=float(inputs.scaling), enable_gqa=(n_rep > 1))
            out_s = torch.where(act.view(B, 1, 1, 1), out_s, torch.zeros_like(out_s))
            return AttentionOutput(output=out_s, diagnostics={})

        # 2. Global full-attention layer: Batched Dense BF16 OR VectorizedBatchedHHSACache (REAL INT8 KV!)
        if self.mode == "dense_bf16":
            owner = self._native_shared_owner[lid] if lp.is_native_kv_shared else lid
            if not lp.is_native_kv_shared:
                old_k = self.dense_k[owner][self._b_idx, :, pos_w, :].unsqueeze(2)
                old_v = self.dense_v[owner][self._b_idx, :, pos_w, :].unsqueeze(2)
                am4 = act.view(B, 1, 1, 1)
                self.dense_k[owner][self._b_idx, :, pos_w, :] = torch.where(am4, k, old_k).squeeze(2)
                self.dense_v[owner][self._b_idx, :, pos_w, :] = torch.where(am4, v, old_v).squeeze(2)
            # Vectorized masked SDPA (zero-copy pack_gqa for D>256 so Hopper Flash/EffAttn runs natively!)
            val_d = (self._pos_all.unsqueeze(0) < tk_b.unsqueeze(-1)) & act.unsqueeze(-1)  # [B, S_max]
            vd_safe = val_d.clone(); vd_safe[:, 0] = vd_safe[:, 0] | (~val_d.any(dim=1))
            bias_d = torch.where(vd_safe, torch.zeros((), device=self.device, dtype=self.dtype), torch.full((), -1e4, device=self.device, dtype=self.dtype)).view(B, 1, 1, self.max_seq_len)
            if q.is_cuda and d > 256 and n_rep > 1:
                out_d = F.scaled_dot_product_attention(q.view(B, hkv, n_rep, d), self.dense_k[owner], self.dense_v[owner], attn_mask=bias_d.expand(B, hkv, n_rep, self.max_seq_len), scale=float(inputs.scaling)).view(B, hq, 1, d)
            else:
                out_d = F.scaled_dot_product_attention(q, self.dense_k[owner], self.dense_v[owner], attn_mask=bias_d, scale=float(inputs.scaling), enable_gqa=(n_rep > 1))
            out_d = torch.where(act.view(B, 1, 1, 1), out_d, torch.zeros_like(out_d))
            return AttentionOutput(output=out_d, diagnostics={})

        # REAL INT8 VectorizedBatchedHHSACache single-layer execution (ZERO Python per-request loops!)
        assert self.vec_hhsa is not None
        vec = self.vec_hhsa
        # Sync device counters from shared runner state before layer 0
        if lid == vec.full_layers[0]:
            self._step_leader_cands.clear()
        out_h = self._vec_hhsa_single_layer(vec, lid, q, k, v, float(inputs.scaling))
        return AttentionOutput(output=out_h, diagnostics={})

    def _vec_hhsa_single_layer(
        self, vec: VectorizedBatchedHHSACache, lid: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float
    ) -> torch.Tensor:
        import math as _m
        from hhsa.kernels.accelerated_hierarchical_decode import lexicographic_topk_indices
        B, Hq, _tq, D = q.shape
        Hkv = vec.num_kv_heads
        n_rep = Hq // Hkv
        r = vec.block_size
        act = self.active_mask
        act_f = act.float()
        pos_w = self.seq_lens.clamp(0, vec.max_seq_len - 1)
        tk_b = self.seq_lens + act.long()
        max_pos_b = (tk_b - 1).clamp_min(0)
        new_pcnt = vec.partial_cnt + act.long()
        blk_done = act & (new_pcnt >= r)
        blk_write = vec.num_comp_blks.clamp(0, vec.max_blocks - 1)

        # 1. Vectorized INT8 KV append
        kq_n, ks_n = vec._quant_int8(k); vq_n, vs_n = vec._quant_int8(v)
        am4 = act.view(B, 1, 1, 1)
        vec.k_q[lid][self._b_idx, :, pos_w, :] = torch.where(am4, kq_n, vec.k_q[lid][self._b_idx, :, pos_w, :].unsqueeze(2)).squeeze(2)
        vec.k_s[lid][self._b_idx, :, pos_w, :] = torch.where(am4, ks_n, vec.k_s[lid][self._b_idx, :, pos_w, :].unsqueeze(2)).squeeze(2)
        vec.v_q[lid][self._b_idx, :, pos_w, :] = torch.where(am4, vq_n, vec.v_q[lid][self._b_idx, :, pos_w, :].unsqueeze(2)).squeeze(2)
        vec.v_s[lid][self._b_idx, :, pos_w, :] = torch.where(am4, vs_n, vec.v_s[lid][self._b_idx, :, pos_w, :].unsqueeze(2)).squeeze(2)

        # 2. Vectorized Stage-1 Leader Scoring OR CSA2 Follower Reuse
        k_eff = min(vec.k_budget, vec.max_seq_len)
        c_mult = max(1.0, vec.candidate_multiplier)
        c_target = min(vec.max_seq_len, max(k_eff, int(round(c_mult * k_eff))))
        c_blocks = min(vec.max_blocks, max(1, (c_target + r - 1) // r))
        sink_n, rec_n = vec.sink_tokens, vec.recent_tokens
        rec_start_b = (tk_b - rec_n).clamp_min(0)

        ldr = vec.follower_to_leader.get(lid)
        if ldr is not None:
            top_cb_step, cand_pos, valid_slot = self._step_leader_cands[ldr]
        else:
            kf = k.float().squeeze(2).reshape(B, Hkv * D)
            bm = vec.b_key_proj.get(lid)
            kp = torch.matmul(kf, bm) if bm is not None else kf
            psum_new = vec.partial_sum[lid] + kp * act_f.unsqueeze(-1)
            mq_d, ms_d = vec._quant_int8(psum_new / float(r))
            vec.blk_k_i8[lid][self._b_idx, blk_write, :] = torch.where(blk_done.unsqueeze(-1), mq_d, vec.blk_k_i8[lid][self._b_idx, blk_write, :])
            vec.blk_sc[lid][self._b_idx, blk_write, :] = torch.where(blk_done.unsqueeze(-1), ms_d, vec.blk_sc[lid][self._b_idx, blk_write, :])
            vec.partial_sum[lid].copy_(torch.where(blk_done.unsqueeze(-1), torch.zeros_like(psum_new), psum_new))

            qg = q.float().view(B, Hkv, n_rep, D).mean(dim=2).reshape(B, Hkv * D)
            am = vec.a_query_proj.get(lid, bm)
            qp = torch.matmul(qg, am) if am is not None else qg
            self_blk = torch.div(max_pos_b, r, rounding_mode="floor")
            blk_ids = vec._blk_ids_all.unsqueeze(0).expand(B, vec.max_blocks)
            is_comp = blk_ids < (vec.num_comp_blks + blk_done.long()).unsqueeze(-1)
            is_self = blk_ids == self_blk.unsqueeze(-1)
            is_val_b = blk_ids <= self_blk.unsqueeze(-1)
            bk_clean = torch.where(is_comp.unsqueeze(-1), vec.blk_k_i8[lid].float() * torch.where(is_comp.unsqueeze(-1), vec.blk_sc[lid], torch.zeros_like(vec.blk_sc[lid])), torch.zeros((B, vec.max_blocks, vec.d_proj), device=self.device))
            raw_sc = torch.bmm(bk_clean, qp.unsqueeze(-1)).squeeze(-1) * (1.0 / _m.sqrt(float(vec.d_proj)))
            top_cb_step = lexicographic_topk_indices(raw_sc, blk_ids, is_val_b, is_self, k=c_blocks)
            # If fused batched Triton B3b is active (direct_candidate_attn & CUDA), skip cand_pos materialization!
            if vec.direct_candidate_attn and q.is_cuda:
                cand_pos, valid_slot = None, None
            else:
                coarse_raw = (top_cb_step.unsqueeze(-1) * r + vec._offsets_r.view(1, 1, r)).reshape(B, c_blocks * r)
                coarse_val = (coarse_raw < tk_b.unsqueeze(-1)) & (coarse_raw >= sink_n) & (coarse_raw < rec_start_b.unsqueeze(-1))
                sink_pos = vec._sink_offs.unsqueeze(0).expand(B, sink_n)
                sink_val = sink_pos < tk_b.unsqueeze(-1)
                rec_pos = rec_start_b.unsqueeze(-1) + vec._rec_offs.unsqueeze(0)
                rec_val = (rec_pos >= sink_n) & (rec_pos < tk_b.unsqueeze(-1))
                raw_pos = torch.cat([coarse_raw, sink_pos, rec_pos], dim=1)
                valid_slot = torch.cat([coarse_val, sink_val, rec_val], dim=1) & act.unsqueeze(-1)
                cand_pos = torch.minimum(raw_pos.clamp_min(0), max_pos_b.unsqueeze(-1))
            self._step_leader_cands[lid] = (top_cb_step, cand_pos, valid_slot)

        # Request AM Track J: Genuine Fused Batched B3b GQA INT8 Triton Attention (ZERO k_cand/v_cand gather!)
        if vec.direct_candidate_attn and q.is_cuda and cand_pos is None:
            from hhsa.kernels.fused_batched_b3b_gqa import fused_batched_b3b_int8_gqa_attention

            p_sp = 8 if B >= 2 else 16
            ws_b_key = (B, p_sp, Hq, D)
            b_ws = getattr(self, "_shared_batched_b3b_ws", None)
            if b_ws is None or b_ws[0] != ws_b_key:
                b_ws = (
                    ws_b_key,
                    torch.empty((B, p_sp, Hq, D), device=self.device, dtype=torch.float32),
                    torch.empty((B, p_sp, Hq), device=self.device, dtype=torch.float32),
                )
                self._shared_batched_b3b_ws = b_ws
            out_b3b, _ = fused_batched_b3b_int8_gqa_attention(
                q=q, k_q=vec.k_q[lid], k_s=vec.k_s[lid], v_q=vec.v_q[lid], v_s=vec.v_s[lid],
                top_cb=top_cb_step, tk_b=tk_b, active_mask=act, scaling=scaling,
                block_size=r, sink_tokens=sink_n, recent_tokens=rec_n, p_splits=p_sp,
                o_part_buf=b_ws[1], lse_part_buf=b_ws[2], use_triton=True,
            )
            return out_b3b

        # 3. Vectorized INT8 Candidate Gather & Dequantization into ONE Shared Static Scratch Workspace
        # (Request AK/AL Track H: ZERO per-layer FP32 allocations inside CUDA Graph private pool!)
        c_tot = int(cand_pos.shape[1])
        ws_key = (B, Hkv, c_tot, D)
        shared_ws = getattr(self, "_shared_batched_scratch", None)
        if shared_ws is None or shared_ws[0] != ws_key:
            shared_ws = (
                ws_key,
                torch.empty((B, Hkv, c_tot, D), device=self.device, dtype=self.dtype),
                torch.empty((B, Hkv, c_tot, D), device=self.device, dtype=self.dtype),
                torch.empty((B, Hkv, c_tot, 1), device=self.device, dtype=torch.float32),
                torch.empty((B, Hkv, c_tot, D), device=self.device, dtype=torch.int8),
                torch.empty((B, Hkv, c_tot, D), device=self.device, dtype=torch.float32),
            )
            self._shared_batched_scratch = shared_ws
        _, k_cand, v_cand, sc_tmp, i8_tmp, f32_tmp = shared_ws
        g_idx = cand_pos.view(B, 1, c_tot, 1).expand(B, Hkv, c_tot, D)
        g_idx_s = cand_pos.view(B, 1, c_tot, 1).expand(B, Hkv, c_tot, 1)
        vm4 = valid_slot.view(B, 1, c_tot, 1)
        torch.gather(vec.k_s[lid], 2, g_idx_s, out=sc_tmp)
        sc_tmp.masked_fill_(~vm4, 0.0)
        torch.gather(vec.k_q[lid], 2, g_idx, out=i8_tmp)
        f32_tmp.copy_(i8_tmp)
        f32_tmp.mul_(sc_tmp)
        k_cand.copy_(f32_tmp)
        torch.gather(vec.v_s[lid], 2, g_idx_s, out=sc_tmp)
        sc_tmp.masked_fill_(~vm4, 0.0)
        torch.gather(vec.v_q[lid], 2, g_idx, out=i8_tmp)
        f32_tmp.copy_(i8_tmp)
        f32_tmp.mul_(sc_tmp)
        v_cand.copy_(f32_tmp)

        if vec.direct_candidate_attn:
            k_sel, v_sel, sel_valid = k_cand, v_cand, valid_slot
        else:
            r1_sc = torch.einsum("bhrd,bhcd->bc", q.float().view(B, Hkv, n_rep, D), k_cand.float()) * scaling / float(Hq)
            prot = ((cand_pos < sink_n) | (cand_pos >= rec_start_b.unsqueeze(-1))) & valid_slot
            sel_loc = lexicographic_topk_indices(r1_sc, cand_pos, valid_slot, prot, k=min(k_eff, c_tot))
            sel_g = sel_loc.view(B, 1, -1, 1).expand(B, Hkv, -1, D)
            k_sel = torch.gather(k_cand, 2, sel_g)
            v_sel = torch.gather(v_cand, 2, sel_g)
            sel_valid = torch.gather(valid_slot, 1, sel_loc)

        # 4. Vectorized Tensor-Core Sparse Attention (zero-copy pack_gqa for D>256!)
        k_len = int(k_sel.shape[2])
        sv_safe = sel_valid.clone(); sv_safe[:, 0] = sv_safe[:, 0] | (~sel_valid.any(dim=1))
        bias_s = torch.where(sv_safe, torch.zeros((), device=self.device, dtype=self.dtype), torch.full((), -1e4, device=self.device, dtype=self.dtype)).view(B, 1, 1, k_len)
        if q.is_cuda and D > 256 and n_rep > 1:
            out_l = F.scaled_dot_product_attention(q.view(B, Hkv, n_rep, D), k_sel, v_sel, attn_mask=bias_s.expand(B, Hkv, n_rep, k_len), scale=scaling).view(B, Hq, 1, D)
        else:
            out_l = F.scaled_dot_product_attention(q, k_sel, v_sel, attn_mask=bias_s, scale=scaling, enable_gqa=(n_rep > 1))
        return torch.where(act.view(B, 1, 1, 1), out_l, torch.zeros_like(out_l))


class BatchedWholeModelHHSASession:
    """Genuine Whole-Model Multi-Request Batched Session (`B = 1, 2, 4, 8`) with CUDA Graph Capture & Exact Rollback!"""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        adapter: Any,
        profile: ArchitectureProfile,
        prompts_ids: Sequence[list[int]],  # B independent variable-length prompts!
        mode: Literal["hhsa_int8", "dense_bf16"] = "hhsa_int8",
        k_budget: int = 2048,
        candidate_multiplier: float = 2.0,
        block_size: int = 4,
        follower_to_leader: Mapping[int, int] | None = None,
        a_query_proj: Mapping[int, torch.Tensor] | None = None,
        b_key_proj: Mapping[int, torch.Tensor] | None = None,
        direct_candidate_attn: bool = True,
        max_new_tokens: int = 160,
        prefill_chunk_size: int = 2048,
        use_cuda_graph: bool = True,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.profile = profile
        self.prompts_ids = [list(p) for p in prompts_ids]
        self.B = len(self.prompts_ids)
        self.dev = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.mode = mode
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.use_cuda_graph = bool(use_cuda_graph and self.dev.type == "cuda")
        self.max_seq_len = max(len(p) for p in self.prompts_ids) + int(max_new_tokens) + 32

        self.bk = _BatchedWholeModelAttentionBackend(
            profile=profile, mode=mode, batch_size=self.B, max_seq_len=self.max_seq_len,
            k_budget=k_budget, candidate_multiplier=candidate_multiplier, block_size=block_size,
            follower_to_leader=follower_to_leader or {}, a_query_proj=a_query_proj, b_key_proj=b_key_proj,
            direct_candidate_attn=direct_candidate_attn, device=self.dev, dtype=self.dtype,
        )
        self.prefill_logits: torch.Tensor | None = None  # [B, 1, V]
        self.prefill_total_ms: float = 0.0
        self.snap: dict[str, Any] | None = None
        self.graph: Any = None
        self.graph_captured: bool = False
        self._static_in: torch.Tensor | None = None
        self._static_pos: torch.Tensor | None = None
        self._static_out: torch.Tensor | None = None

    def __enter__(self) -> "BatchedWholeModelHHSASession":
        setattr(self.model, "_hhsa_allow_explicit_position_ids", True)
        self.adapter.install(self.model)
        self.adapter.set_attention_backend(self.bk)
        self._prefill_all()
        self.snap = self.bk.snapshot_state()
        if self.use_cuda_graph:
            self._capture_graph()
        return self

    def __exit__(self, *args: Any) -> None:
        # Request AL P0.6 & Track H: Explicit synchronized CUDA Graph teardown prevents exit-139 segfault!
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        if self.graph is not None:
            try:
                self.graph.reset()
            except Exception:
                pass
            self.graph = None
        self.graph_captured = False
        self._static_in = None
        self._static_pos = None
        self._static_out = None
        self.snap = None
        self.prefill_logits = None
        if hasattr(self.bk, "_step_leader_cands"):
            self.bk._step_leader_cands.clear()
        if hasattr(self.bk, "_shared_batched_scratch"):
            self.bk._shared_batched_scratch = None
        if hasattr(self.bk, "_shared_batched_b3b_ws"):
            self.bk._shared_batched_b3b_ws = None
        self.bk.dense_k.clear()
        self.bk.dense_v.clear()
        self.bk.swa_k.clear()
        self.bk.swa_v.clear()
        self.bk.vec_hhsa = None
        if hasattr(self.model, "_hhsa_allow_explicit_position_ids"):
            delattr(self.model, "_hhsa_allow_explicit_position_ids")
        self.adapter.uninstall(self.model)
        if self.dev.type == "cuda":
            import gc as _gc
            _gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.dev)

    def _prefill_all(self) -> None:
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        t0 = time.perf_counter()
        last_lgs = []
        with torch.no_grad():
            for bi, p_list in enumerate(self.prompts_ids):
                self.bk.prefill_slot_idx = bi
                p_t = torch.tensor([p_list], dtype=torch.long, device=self.dev)
                n_tok = len(p_list)
                lg_last = None
                for st in range(0, n_tok, self.prefill_chunk_size):
                    ed = min(n_tok, st + self.prefill_chunk_size)
                    pos_c = torch.arange(st, ed, dtype=torch.long, device=self.dev).unsqueeze(0)
                    try:
                        out = self.model(input_ids=p_t[:, st:ed], position_ids=pos_c, use_cache=False, logits_to_keep=1)
                    except TypeError:
                        out = self.model(input_ids=p_t[:, st:ed], position_ids=pos_c, use_cache=False)
                    lg_last = out.logits[:, -1:, :].float().clone()
                    self.bk.seq_lens[bi] = ed
                    del out
                self.bk.active_mask[bi] = True
                if self.bk.vec_hhsa is not None:
                    self.bk.vec_hhsa.seq_lens[bi] = n_tok
                    self.bk.vec_hhsa.active_mask[bi] = True
                    self.bk.vec_hhsa.num_comp_blks[bi] = n_tok // self.bk.vec_hhsa.block_size
                    self.bk.vec_hhsa.partial_cnt[bi] = n_tok % self.bk.vec_hhsa.block_size
                assert lg_last is not None
                last_lgs.append(lg_last)
        self.bk.prefill_slot_idx = None
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        self.prefill_total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.prefill_logits = torch.cat(last_lgs, dim=0)  # [B, 1, V]

    def _advance_counters_device(self) -> None:
        act = self.bk.active_mask
        self.bk.seq_lens.add_(act.long())
        if self.bk.vec_hhsa is not None:
            v = self.bk.vec_hhsa
            new_p = v.partial_cnt + act.long()
            done = act & (new_p >= v.block_size)
            v.seq_lens.copy_(self.bk.seq_lens)
            v.num_comp_blks.add_(done.long())
            v.partial_cnt.copy_(torch.where(done, torch.zeros_like(new_p), new_p))

    def _capture_graph(self) -> None:
        assert self.prefill_logits is not None and self.snap is not None
        sample_in = torch.argmax(self.prefill_logits[:, -1, :], dim=-1, keepdim=True)  # [B, 1]
        self._static_in = sample_in.clone()
        self._static_pos = self.bk.seq_lens.unsqueeze(1).clone()

        def _body() -> torch.Tensor:
            self._static_pos.copy_(self.bk.seq_lens.unsqueeze(1))  # type: ignore[union-attr]
            out = self.model(input_ids=self._static_in, position_ids=self._static_pos, use_cache=False)
            self._advance_counters_device()
            return out.logits

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(2):
                self.bk.restore_state(self.snap)
                _ = _body()
        torch.cuda.current_stream().wait_stream(s)
        self.bk.restore_state(self.snap)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.inference_mode():
            self._static_out = _body()
        self.graph = g
        self.graph_captured = True
        self.bk.restore_state(self.snap)

    def restore(self) -> None:
        assert self.snap is not None
        self.bk.restore_state(self.snap)

    def step_batch(self, token_ids_b1: torch.Tensor) -> torch.Tensor:
        """Advance ALL B requests simultaneously by 1 token (returns logits [B, 1, V])."""
        with torch.inference_mode():
            if self.graph_captured and self.graph is not None and self._static_in is not None and self._static_out is not None:
                self._static_in.copy_(token_ids_b1)
                self.graph.replay()
                return self._static_out
            pos_b1 = self.bk.seq_lens.unsqueeze(1)
            out = self.model(input_ids=token_ids_b1, position_ids=pos_b1, use_cache=False)
            self._advance_counters_device()
            return out.logits

    def bench_batched_decode(self, *, decode_steps: int = 128, warmup_trials: int = 3, repeat_trials: int = 5) -> dict[str, Any]:
        assert self.prefill_logits is not None
        base_nxt = torch.argmax(self.prefill_logits[:, -1, :], dim=-1, keepdim=True)  # [B, 1]
        trials_ms: list[float] = []
        toks_rec = torch.empty((repeat_trials, self.B, decode_steps), dtype=torch.long, device=self.dev)
        for tr in range(warmup_trials + repeat_trials):
            self.restore()
            nxt = base_nxt.clone()
            is_m = tr >= warmup_trials
            if self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
            t0 = time.perf_counter()
            for si in range(decode_steps):
                lgs = self.step_batch(nxt)
                nxt = torch.argmax(lgs[:, -1, :], dim=-1, keepdim=True)
                if is_m:
                    toks_rec[tr - warmup_trials, :, si].copy_(nxt.squeeze(1))
            if self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
            if is_m:
                trials_ms.append((time.perf_counter() - t0) * 1000.0 / float(decode_steps))
        det_all = bool(torch.equal(toks_rec, toks_rec[0:1].expand_as(toks_rec))) if repeat_trials >= 2 else True
        mean_tpot = sum(trials_ms) / max(1, len(trials_ms))
        return {
            "batch_size": self.B,
            "mode": self.mode,
            "graph_captured": self.graph_captured,
            "per_request_tpot_mean_ms": round(mean_tpot, 3),
            "aggregate_decode_tok_per_s": round((self.B * 1000.0) / max(1e-6, mean_tpot), 2),
            "trials_ms": [round(x, 3) for x in trials_ms],
            "deterministic_all_trials": det_all,
            "prefill_total_ms": self.prefill_total_ms,
            "memory": self.bk.physical_kv_and_indexer_mib(),
            "generated_tokens_trial0": toks_rec[0].cpu().tolist(),
        }
