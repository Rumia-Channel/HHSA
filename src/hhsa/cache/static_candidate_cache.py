"""P0-2: GPU-Resident Static Indexer KV Cache & Static Candidate Buffer (CUDA-Graph Safe).

Replaces dynamic `torch.cat`, Python dicts/lists, and host-syncing control flow in single-token
Decode with fixed-shape, static-address GPU buffers updated strictly in-place via GPU-resident
`q_pos` (shape `[1]`, `dtype=torch.long`).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch

from hhsa.core.indexer import (
    IndexerRMSNorm,
    apply_rope_from_positions,
    rms_normalize_no_weight,
)


def _mark_static(t: torch.Tensor) -> None:
    mark = getattr(getattr(torch, "_dynamo", None), "mark_static_address", None)
    if callable(mark):
        try:
            mark(t)
        except Exception:
            pass


class StaticIndexerKVCache:
    """Fixed-shape, static-address Indexer KV cache for CUDA-Graph-capturable Decode."""

    def __init__(
        self,
        *,
        active_layers: Sequence[int],
        max_cache_len: int,
        block_size: int,
        num_k_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        unrot_layers: Sequence[int] = (),
        allocate_block_keys: Sequence[int] | None = None,
    ) -> None:
        self.active_layers: tuple[int, ...] = tuple(int(x) for x in active_layers)
        self.unrot_layers: tuple[int, ...] = tuple(int(x) for x in unrot_layers)
        self.max_cache_len = int(max_cache_len)
        self.block_size = max(1, int(block_size))
        self.max_blocks = (self.max_cache_len + self.block_size - 1) // self.block_size + 1
        self.num_k_heads = int(num_k_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = device

        self._block_keys: dict[int, torch.Tensor] = {}
        self._unrot_block_keys: dict[int, torch.Tensor] = {}
        self._pending_raw: dict[int, torch.Tensor] = {}
        block_key_layers = self.active_layers if allocate_block_keys is None else tuple(int(x) for x in allocate_block_keys)
        block_key_set = set(block_key_layers)
        unknown_block_keys = block_key_set - set(self.active_layers)
        if unknown_block_keys:
            raise ValueError(f"allocate_block_keys contains inactive layers: {sorted(unknown_block_keys)}")
        for lid in self.active_layers:
            pr = torch.zeros(
                (1, self.num_k_heads, self.block_size, self.head_dim),
                dtype=dtype,
                device=device,
            )
            _mark_static(pr); self._pending_raw[lid] = pr
            if lid not in block_key_set:
                continue
            bk = torch.zeros(
                (1, self.num_k_heads, self.max_blocks, self.head_dim),
                dtype=dtype,
                device=device,
            )
            _mark_static(bk); self._block_keys[lid] = bk
        for lid in self.unrot_layers:
            if lid not in self._block_keys:
                raise ValueError(f"unrot_layer {lid} must be in active_layers={self.active_layers}")
            ubk = torch.zeros(
                (1, self.num_k_heads, self.max_blocks, self.head_dim),
                dtype=dtype,
                device=device,
            )
            _mark_static(ubk)
            self._unrot_block_keys[lid] = ubk

    def has_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.active_layers

    def has_bf16_block_cache(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._block_keys

    def has_unrot_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._unrot_block_keys

    def block_keys(self, layer_idx: int) -> torch.Tensor:
        return self._block_keys[int(layer_idx)]

    def unrot_block_keys(self, layer_idx: int) -> torch.Tensor:
        return self._unrot_block_keys[int(layer_idx)]

    def pending_raw(self, layer_idx: int) -> torch.Tensor:
        return self._pending_raw[int(layer_idx)]

    def reset(self) -> None:
        for lid in self.active_layers:
            if lid in self._block_keys: self._block_keys[lid].zero_()
            self._pending_raw[lid].zero_()
        for lid in self._unrot_block_keys:
            self._unrot_block_keys[lid].zero_()

    @torch.no_grad()
    def prefill_layer(
        self,
        layer_idx: int,
        raw_keys: torch.Tensor,
        *,
        k_norm: IndexerRMSNorm | None,
        rope_theta: float,
        rotary_dim: int | None = None,
        pre_pool_k_norm: bool = False,
        rms_norm_eps: float = 1e-6,
    ) -> torch.Tensor:
        """Populate static buffers from a contiguous prefill sequence `[1, Hk, T, D]`."""
        lid = int(layer_idx); bk = self._block_keys.get(lid); pr = self._pending_raw[lid]
        if bk is not None: bk.zero_()
        pr.zero_(); r = self.block_size; b, hk, t_len, d = raw_keys.shape
        if b != 1 or hk != self.num_k_heads or d != self.head_dim:
            raise ValueError(f"Expected raw_keys [1, {self.num_k_heads}, T, {self.head_dim}], got {tuple(raw_keys.shape)}")
        n_full = t_len // r; used = n_full * r; roped: torch.Tensor | None = None
        if n_full > 0:
            blk_slice = raw_keys[:, :, :used, :].view(1, hk, n_full, r, d).to(torch.float32)
            if pre_pool_k_norm: blk_slice = rms_normalize_no_weight(blk_slice, eps=rms_norm_eps)
            pooled = blk_slice.mean(dim=3).to(self.dtype); normed = k_norm(pooled) if k_norm is not None else pooled
            if lid in self._unrot_block_keys: self._unrot_block_keys[lid][:, :, :n_full, :].copy_(normed.detach())
            blk_start_pos = torch.arange(0, used, r, device=self.device, dtype=torch.long).view(1, n_full); roped = apply_rope_from_positions(normed, blk_start_pos, rope_theta, rotary_dim=rotary_dim).detach()
            if bk is not None:
                bk[:, :, :n_full, :].copy_(roped);
        rem = t_len - used
        if rem > 0: pr[:, :, :rem, :].copy_(raw_keys[:, :, used:, :].to(self.dtype))
        if bk is not None: return bk
        if roped is not None: return roped
        return raw_keys.new_empty((1, hk, 0, d))

    @torch.no_grad()
    def decode_update_inplace(
        self,
        layer_idx: int,
        new_raw_key: torch.Tensor,
        q_pos: torch.Tensor,
        *,
        k_norm: IndexerRMSNorm | None,
        rope_theta: float,
        rotary_dim: int | None = None,
        pre_pool_k_norm: bool = False,
        rms_norm_eps: float = 1e-6,
    ) -> torch.Tensor:
        """Branchless, zero-host-sync, CUDA-Graph-safe 1-token update into static buffers."""
        lid = int(layer_idx)
        r = self.block_size
        bk = self._block_keys.get(lid)
        pr = self._pending_raw[lid]

        q_p = q_pos.reshape(1).to(torch.long)
        slot_in_blk = torch.remainder(q_p, r)
        blk_idx = torch.div(q_p, r, rounding_mode="floor")

        pr.index_copy_(2, slot_in_blk, new_raw_key.to(self.dtype))

        blk_slice = pr.view(1, self.num_k_heads, 1, r, self.head_dim).to(torch.float32)
        if pre_pool_k_norm:
            blk_slice = rms_normalize_no_weight(blk_slice, eps=rms_norm_eps)
        pooled = blk_slice.mean(dim=3).to(self.dtype)
        normed = k_norm(pooled) if k_norm is not None else pooled
        if lid in self._unrot_block_keys:
            self._unrot_block_keys[lid].index_copy_(2, blk_idx, normed)
        blk_start_pos = (blk_idx * r).view(1, 1)
        roped = apply_rope_from_positions(
            normed, blk_start_pos, rope_theta, rotary_dim=rotary_dim
        )
        if bk is not None:
            bk.index_copy_(2, blk_idx, roped)
            return bk
        # INT8-only / selective BF16 callers receive current pooled/rotated blocks
        # without allocating or retaining full BF16 `[Hkv,max_blocks,D]` history.
        return roped

    def allocated_bytes(self) -> int:
        total = 0
        for lid in self.active_layers:
            bk = self._block_keys.get(lid)
            pr = self._pending_raw[lid]
            total += (bk.numel() * bk.element_size() if bk is not None else 0) + pr.numel() * pr.element_size()
        for ubk in self._unrot_block_keys.values():
            total += ubk.numel() * ubk.element_size()
        return total


class StaticCandidateBuffer:
    """GPU-resident static-address buffer replacing Python CandidateCache during Decode."""

    def __init__(
        self,
        *,
        leader_layers: Sequence[int],
        rerank_followers: Sequence[int] = (),
        token_budget: int,
        candidate_budget: int,
        block_size: int,
        max_blocks: int,
        device: torch.device,
        follower_to_leader: Mapping[int, int] | None = None,
        token_budget_per_layer: Mapping[int, int] | None = None,
        candidate_budget_per_leader: Mapping[int, int] | None = None,
        strict_explicit_layer_budgets: bool = False,
    ) -> None:
        self.leader_layers: tuple[int, ...] = tuple(int(x) for x in leader_layers)
        self.rerank_followers: tuple[int, ...] = tuple(int(x) for x in rerank_followers)
        self.follower_to_leader: dict[int, int] = {
            int(f): int(l) for f, l in (follower_to_leader or {}).items()
        }
        self.strict_explicit_layer_budgets: bool = bool(strict_explicit_layer_budgets)
        self.inherited_follower_budgets: dict[int, int] = {}
        self.token_budget = int(token_budget)
        self.block_size = max(1, int(block_size))
        self.c_blks = max(1, int(candidate_budget) // self.block_size)
        self.max_blocks = int(max_blocks)
        self.device = device

        if self.strict_explicit_layer_budgets:
            all_layers = sorted(set(self.leader_layers) | set(self.follower_to_leader.keys()))
            k_map_in = {int(k): int(v) for k, v in (token_budget_per_layer or {}).items()}
            c_map_in = {int(k): int(v) for k, v in (candidate_budget_per_leader or {}).items()}
            missing_k = [lid for lid in all_layers if lid not in k_map_in]
            missing_c = [lid for lid in self.leader_layers if lid not in c_map_in]
            if missing_k:
                raise ValueError(
                    f"strict_explicit_layer_budgets=True requires explicit K for ALL layers {all_layers}; missing={missing_k}"
                )
            if missing_c:
                raise ValueError(
                    f"strict_explicit_layer_budgets=True requires explicit C for ALL leaders {list(self.leader_layers)}; missing={missing_c}"
                )
            for fid, lid in sorted(self.follower_to_leader.items()):
                if k_map_in[fid] > c_map_in[lid]:
                    raise ValueError(
                        f"Follower layer {fid} K={k_map_in[fid]} exceeds leader {lid} C={c_map_in[lid]}"
                    )

        self._token_budget_map: dict[int, int] = {}
        self._c_blks_map: dict[int, int] = {}
        self._token_slots: dict[int, torch.Tensor] = {}
        self._pool_slots: dict[int, torch.Tensor] = {}
        self._score_scratch: dict[int, torch.Tensor] = {}
        self._packed_scratch: dict[int, torch.Tensor] = {}
        self._rerank_packed_scratch: dict[int, torch.Tensor] = {}

        for lid in self.leader_layers:
            k_lid = int((token_budget_per_layer or {}).get(lid, self.token_budget))
            c_lid = int((candidate_budget_per_leader or {}).get(lid, candidate_budget))
            if c_lid < k_lid:
                raise ValueError(f"Leader {lid} candidate_budget ({c_lid}) < token_budget ({k_lid})")
            c_blks_lid = max(1, c_lid // self.block_size)
            self._token_budget_map[lid] = k_lid
            self._c_blks_map[lid] = c_blks_lid
            ts = torch.full((1, 1, k_lid), -1, dtype=torch.int32, device=device)
            ps = torch.full((1, 1, c_blks_lid), -1, dtype=torch.int32, device=device)
            sc = torch.full((self.max_blocks,), float("-inf"), dtype=torch.float32, device=device)
            _mark_static(ts)
            _mark_static(ps)
            _mark_static(sc)
            self._token_slots[lid] = ts
            self._pool_slots[lid] = ps
            pk = torch.empty((self.max_blocks,), dtype=torch.int64, device=device)
            _mark_static(pk)
            self._score_scratch[lid] = sc
            self._packed_scratch[lid] = pk

        rerank_set = frozenset(self.rerank_followers)
        for fid in self.rerank_followers:
            k_fid = int((token_budget_per_layer or {}).get(fid, self.token_budget))
            leader_id = self.follower_to_leader.get(fid)
            c_blks_l = self._c_blks_map[leader_id] if leader_id is not None else self.c_blks
            if k_fid > c_blks_l * self.block_size:
                raise ValueError(
                    f"Rerank follower {fid} token_budget ({k_fid}) exceeds leader candidate_budget ({c_blks_l * self.block_size})"
                )
            self._token_budget_map[fid] = k_fid
            ts = torch.full((1, 1, k_fid), -1, dtype=torch.int32, device=device)
            rpk = torch.empty((c_blks_l,), dtype=torch.int64, device=device)
            _mark_static(ts)
            _mark_static(rpk)
            self._token_slots[fid] = ts
            self._rerank_packed_scratch[fid] = rpk

        # Non-rerank shared followers with custom K != leader K get their own fixed-shape slot buffer
        k_override_int = {int(k): int(v) for k, v in (token_budget_per_layer or {}).items()}
        for fid, lid in sorted(self.follower_to_leader.items()):
            if fid not in rerank_set and fid not in k_override_int:
                self.inherited_follower_budgets[fid] = int(self._token_budget_map[lid])
        self._custom_k_shared_followers: tuple[int, ...] = tuple(
            fid
            for fid, lid in self.follower_to_leader.items()
            if fid not in rerank_set
            and int(k_override_int.get(fid, self._token_budget_map[lid]))
            != self._token_budget_map[lid]
        )
        for fid in self._custom_k_shared_followers:
            lid = self.follower_to_leader[fid]
            k_fid = int(k_override_int[fid])
            c_l_tokens = self._c_blks_map[lid] * self.block_size
            if k_fid > c_l_tokens:
                raise ValueError(
                    f"Shared follower {fid} token_budget ({k_fid}) exceeds leader {lid} candidate_budget ({c_l_tokens})"
                )
            self._token_budget_map[fid] = k_fid
            ts = torch.full((1, 1, k_fid), -1, dtype=torch.int32, device=device)
            _mark_static(ts)
            self._token_slots[fid] = ts

    def layer_token_budget(self, layer_idx: int) -> int:
        lid = int(layer_idx)
        if lid in self._token_budget_map:
            return self._token_budget_map[lid]
        if lid in self.follower_to_leader:
            return self._token_budget_map[self.follower_to_leader[lid]]
        return self.token_budget

    def leader_c_blks(self, leader_layer: int) -> int:
        return self._c_blks_map[int(leader_layer)]

    def token_slots_buf(self, leader_layer: int) -> torch.Tensor:
        return self._token_slots[int(leader_layer)]

    def rerank_packed_buf(self, follower_layer: int) -> torch.Tensor:
        return self._rerank_packed_scratch[int(follower_layer)]

    def pool_slots_buf(self, leader_layer: int) -> torch.Tensor:
        return self._pool_slots[int(leader_layer)]

    def score_scratch_buf(self, leader_layer: int) -> torch.Tensor:
        return self._score_scratch[int(leader_layer)]

    def packed_scratch_buf(self, leader_layer: int) -> torch.Tensor:
        return self._packed_scratch[int(leader_layer)]

    def write_leader_result(
        self,
        leader_layer: int,
        *,
        token_slots: torch.Tensor,
        pool_slots: torch.Tensor,
    ) -> None:
        lid = int(leader_layer)
        self._token_slots[lid].copy_(token_slots.view(1, 1, self._token_budget_map[lid]))
        self._pool_slots[lid].copy_(pool_slots.view(1, 1, self._c_blks_map[lid]))

    def read_follower_tokens(self, leader_layer: int) -> torch.Tensor:
        return self._token_slots[int(leader_layer)]

    def has_dedicated_token_buf(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._token_slots

    def reset(self) -> None:
        for lid in self.leader_layers:
            self._token_slots[lid].fill_(-1)
            self._pool_slots[lid].fill_(-1)
            self._score_scratch[lid].fill_(float("-inf"))
        for fid in self.rerank_followers:
            self._token_slots[fid].fill_(-1)
        for fid in self._custom_k_shared_followers:
            self._token_slots[fid].fill_(-1)
