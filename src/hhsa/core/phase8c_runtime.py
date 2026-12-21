"""Phase 8C Whole-Model Holistic Runtime Integration.

Unifies all Phase 8C components into a model-agnostic, CUDA-Graph-ready runtime:
  1. Model-agnostic Adaptive K/C (`AdaptiveBudgetPolicy`) + Leader/Follower pool sharing.
  2. Super-Block 2-Stage Search (`SuperBlockStaticGraphRuntime`) with zero-host-sync
     on-device Full-Scan fallback.
  3. INT8 Tensor Core Indexer (`StaticPrePaddedInt8KeyCache` + `fused_int8_tc_indexer_select`)
     sharing `common_fused_selection_from_packed` (`selection_mode="exact"` as production
     default; `"approx_hierarchical"` experimental with on-device Exact Fallback).
  4. D=512 Sparse Decode + KIVI + Gemma 4 Shared-Projection KV + Proportional RoPE
     (`resolve_d512_splitk_num_splits` defaulting to `splits=32` for A100 H_q=8, K>=2048).
  5. Hybrid 2D Block-Sparse Prefill (`hybrid_prefill_2d`) with Gemma 4 bidirectional spans.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from hhsa.core.int8_indexer import quantize_symmetric_int8
from hhsa.core.layer_adaptive_budget import (
    AdaptiveBudgetPolicy,
    ResolvedAdaptiveBudgets,
    make_deep_weighted_adaptive_policy,
)
from hhsa.core.superblock_search import SuperBlockConfig
from hhsa.kernels.triton_block_sparse_prefill_2d import (
    BlockSparseSchedule2D,
    TritonPrefill2DConfig,
    build_block_sparse_schedule_2d,
    hybrid_prefill_2d,
)
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    KiviSplitKWorkspace,
    allocate_kivi_splitk_workspace,
    build_proportional_rope_cos_sin,
    d512_kivi_shared_kv_sparse_decode,
    resolve_d512_splitk_num_splits,
)
from hhsa.kernels.triton_fused_selection import (
    FusedSelectionOutput,
    SelectionMode,
    direct_expand_block_slots_to_tokens,
    fused_follower_rerank_select_expand,
)
from hhsa.kernels.triton_int8_indexer_selection import (
    StaticPrePaddedInt8KeyCache,
    fused_int8_tc_indexer_select,
)
from hhsa.kernels.triton_superblock_graph import SuperBlockStaticGraphRuntime


@dataclass(frozen=True)
class Phase8CModelTopology:
    """Model-agnostic topology for Qwen3.5, Gemma 4 (E2B/12B/26B), and LFM2.5."""

    total_layers: int
    full_attention_layers: tuple[int, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    d_idx: int
    h_idx: int
    max_seq_len: int
    group_size: int = 4
    attention_k_eq_v: bool = False
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1_000_000.0
    rerank_followers: tuple[int, ...] = ()

    @property
    def leader_for_layer(self) -> dict[int, int]:
        """Group full-attention layers into contiguous groups of `group_size` without hardcoding."""
        leaders: dict[int, int] = {}
        fa = list(self.full_attention_layers)
        gs = max(1, int(self.group_size))
        for i in range(0, len(fa), gs):
            grp = fa[i : i + gs]
            leader = grp[0]
            for lid in grp:
                leaders[lid] = leader
        return leaders

    @property
    def leader_layers(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.leader_for_layer.values())))

    @property
    def follower_to_leader(self) -> dict[int, int]:
        return {lid: ldr for lid, ldr in self.leader_for_layer.items() if lid != ldr}


@dataclass(frozen=True)
class Phase8CRuntimeConfig:
    """Unified configuration for Phase 8C whole-model execution."""

    block_size: int = 4
    mandatory_sink_blocks: int = 4
    selection_mode: SelectionMode = "exact"  # Production default; "approx_hierarchical" is experimental
    use_superblock: bool = True
    use_int8_indexer: bool = True
    tile_size: int = 128
    tile_m_local: int = 16
    super_block_config: SuperBlockConfig = field(default_factory=SuperBlockConfig)
    prefill_2d_config: TritonPrefill2DConfig = field(default_factory=TritonPrefill2DConfig)
    adaptive_policy: AdaptiveBudgetPolicy = field(default_factory=make_deep_weighted_adaptive_policy)
    d512_bits: int = 8
    d512_sink_tokens: int = 16
    d512_recent_window: int = 64
    d512_group_size: int = 32
    d512_splitk_splits: int | None = None
    use_triton: bool = True


class Phase8CHolisticRuntime:
    """Whole-model Phase 8C runtime coordinating Prefill, Selection, Re-ranking, and Decode."""

    def __init__(
        self,
        topology: Phase8CModelTopology,
        config: Phase8CRuntimeConfig | None = None,
        *,
        explicit_k_overrides: Mapping[int, int] | None = None,
        explicit_c_overrides: Mapping[int, int] | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.topology = topology
        self.config = config or Phase8CRuntimeConfig()
        self.device = torch.device(device)
        self.dtype = dtype

        cfg = self.config
        top = self.topology
        self.max_blocks = max(1, (int(top.max_seq_len) + cfg.block_size - 1) // cfg.block_size)

        self.resolved_budgets: ResolvedAdaptiveBudgets = cfg.adaptive_policy.resolve(
            full_attention_layers=top.full_attention_layers,
            follower_to_leader=top.follower_to_leader,
            rerank_followers=top.rerank_followers,
            seq_len=top.max_seq_len,
            block_size=cfg.block_size,
            explicit_k_overrides=explicit_k_overrides,
            explicit_c_overrides=explicit_c_overrides,
        )
        self.resolved_budgets.validate_leader_follower_consistency(
            top.follower_to_leader,
            rerank_followers=top.rerank_followers,
        )

        # Static per-leader candidate pool buffers for CUDA-Graph-safe Leader -> Follower handoff
        self.leader_pool_bufs: dict[int, torch.Tensor] = {
            lid: torch.full(
                (1, 1, max(1, self.resolved_budgets.c_per_leader[lid] // cfg.block_size)),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            for lid in top.leader_layers
        }
        # Static per-follower output token slot buffers
        self.layer_token_bufs: dict[int, torch.Tensor] = {
            lid: torch.full(
                (self.resolved_budgets.k_per_layer[lid],),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            for lid in top.full_attention_layers
        }
        self.layer_rerank_packed_bufs: dict[int, torch.Tensor] = {
            lid: torch.empty(
                (max(1, self.resolved_budgets.c_per_leader[ldr] // cfg.block_size),),
                dtype=torch.int64,
                device=self.device,
            )
            for lid, ldr in top.follower_to_leader.items()
        }

        # Step 1: Model-agnostic Super-Block + Adaptive K/C runtime for Leaders
        self.superblock_runtime: SuperBlockStaticGraphRuntime | None = None
        if cfg.use_superblock:
            self.superblock_runtime = SuperBlockStaticGraphRuntime(
                policy=cfg.adaptive_policy,
                total_layers=top.total_layers,
                leader_layers=list(top.leader_layers),
                leader_for_layer=top.leader_for_layer,
                max_blocks=self.max_blocks,
                d_idx=top.d_idx,
                sb_config=cfg.super_block_config,
                block_size=cfg.block_size,
                max_token_budget=max(self.resolved_budgets.k_per_layer.values()),
                tile_size=cfg.tile_size,
                tile_m_local=cfg.tile_m_local,
                device=self.device,
                dtype=self.dtype,
            )

        # Step 2: Static pre-padded INT8 Indexer key caches for Leaders
        self.int8_caches: dict[int, StaticPrePaddedInt8KeyCache] = {}
        if cfg.use_int8_indexer:
            for lid in top.leader_layers:
                self.int8_caches[lid] = StaticPrePaddedInt8KeyCache(
                    max_blocks=self.max_blocks,
                    h_idx=top.h_idx,
                    d_idx=top.d_idx,
                    token_budget=self.resolved_budgets.k_per_layer[lid],
                    tile_size=cfg.tile_size,
                    tile_m_local=cfg.tile_m_local,
                    device=self.device,
                )

        # Step 3: D=512 KIVI Shared-Projection KV + Proportional RoPE (when head_dim == 512 & k_eq_v)
        self.d512_caches: dict[int, KiviSharedProjectionKVCache] = {}
        self.d512_splitk_ws: KiviSplitKWorkspace | None = None
        self.cos_half_table: torch.Tensor | None = None
        self.sin_half_table: torch.Tensor | None = None
        self.d512_num_splits: int = 1
        if top.head_dim == 512 and top.attention_k_eq_v:
            kivi_cfg = KiviSharedKVConfig(
                head_dim=512,
                partial_rotary_factor=top.partial_rotary_factor,
                h_kv=top.num_key_value_heads,
                sink_tokens=cfg.d512_sink_tokens,
                recent_window=cfg.d512_recent_window,
                group_size=cfg.d512_group_size,
                bits=cfg.d512_bits,
                rope_theta=top.rope_theta,
            )
            for lid in top.full_attention_layers:
                self.d512_caches[lid] = KiviSharedProjectionKVCache(
                    batch_size=1,
                    max_seq_len=top.max_seq_len,
                    config=kivi_cfg,
                    device=self.device,
                    dtype=self.dtype,
                )
            max_k = self.resolved_budgets.max_k
            self.d512_num_splits = (
                int(cfg.d512_splitk_splits)
                if cfg.d512_splitk_splits is not None
                else resolve_d512_splitk_num_splits(top.num_attention_heads, max_k)
            )
            self.d512_splitk_ws = allocate_kivi_splitk_workspace(
                top.num_attention_heads, 512, self.d512_num_splits, self.device
            )
            self.cos_half_table, self.sin_half_table = build_proportional_rope_cos_sin(
                top.max_seq_len,
                head_dim=512,
                partial_rotary_factor=top.partial_rotary_factor,
                theta=top.rope_theta,
                device=self.device,
                dtype=torch.float32,
            )

    @torch.no_grad()
    def prefill_layer(
        self,
        layer_idx: int,
        *,
        q: torch.Tensor,  # [1, H_q, L, D]
        k: torch.Tensor,  # [1, H_kv, L, D]
        v: torch.Tensor,  # [1, H_kv, L, D]
        k_idx_blocks: torch.Tensor,  # [n_blocks, D_idx]
        shared_proj_p: torch.Tensor | None = None,  # [1, H_kv, L, D] raw k_proj(hidden) BEFORE k_norm/v_norm/RoPE (Gemma 4 k_eq_v)
        bidirectional_spans: list[tuple[int, int]] | None = None,
        tile_mask: torch.Tensor | None = None,
        scaling: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Prefill one Full-Attention layer: Hybrid 2D Prefill + Indexer/Super-Block/KIVI state."""
        lid = int(layer_idx)
        seq_len = int(q.shape[2])
        cfg = self.config

        # 1) Hybrid 2D Block-Sparse / Dense SDPA Prefill
        q_bs = cfg.prefill_2d_config.q_block_size
        kv_bs = cfg.prefill_2d_config.kv_block_size
        n_qt = max(1, (seq_len + q_bs - 1) // q_bs)
        n_kvt = max(1, (seq_len + kv_bs - 1) // kv_bs)
        if tile_mask is None:
            tile_mask = torch.tril(torch.ones((n_qt, n_kvt), dtype=torch.bool, device=q.device))
        schedule: BlockSparseSchedule2D = build_block_sparse_schedule_2d(
            tile_mask, seq_len=seq_len, bidirectional_spans=bidirectional_spans
        )
        attn_out, prefill_stats = hybrid_prefill_2d(
            q,
            k,
            v,
            schedule,
            config=cfg.prefill_2d_config,
            scaling=scaling,
            use_triton=cfg.use_triton,
        )

        # 2) Populate Leader Indexer / Super-Block caches
        n_blocks = int(k_idx_blocks.shape[0])
        if lid in self.int8_caches:
            self.int8_caches[lid].prefill_from_float(k_idx_blocks)
        if self.superblock_runtime is not None and lid in self.topology.leader_layers:
            self.superblock_runtime.prefill_superblocks(lid, k_idx_blocks, n_blocks=n_blocks)

        # 3) Populate D=512 KIVI Shared-Projection KV Cache if enabled
        if lid in self.d512_caches:
            if shared_proj_p is None:
                raise ValueError(
                    f"Layer {lid} requires raw shared_proj_p (k_proj output before "
                    "k_norm/v_norm/RoPE) for D=512 KIVI Shared-KV prefill; post-norm/post-RoPE "
                    "key is not a valid substitute"
                )
            expected_p_shape = (int(k.shape[0]), int(k.shape[1]), seq_len, int(k.shape[-1]))
            if tuple(int(x) for x in shared_proj_p.shape) != expected_p_shape:
                raise ValueError(
                    f"Layer {lid}: shared_proj_p shape {tuple(shared_proj_p.shape)} != "
                    f"expected {expected_p_shape}"
                )
            self.d512_caches[lid].prefill_from_shared_proj(shared_proj_p)

        return attn_out, prefill_stats

    @torch.no_grad()
    def select_for_layer(
        self,
        layer_idx: int,
        *,
        q_idx: torch.Tensor,  # [H_idx, D_idx]
        w_idx: torch.Tensor,  # [H_idx]
        k_idx_blocks: torch.Tensor,  # [max_blocks, D_idx] (used by Super-Block / Follower rerank)
        q_pos_buf: torch.Tensor,  # [1] int64
    ) -> FusedSelectionOutput:
        """Zero-host-sync block selection & slot expansion for a Leader or Follower layer."""
        lid = int(layer_idx)
        cfg = self.config
        top = self.topology
        k_tokens = self.resolved_budgets.k_per_layer[lid]
        k_blocks = max(1, k_tokens // cfg.block_size)

        if lid in self.leader_pool_bufs:
            c_tokens = self.resolved_budgets.c_per_leader[lid]
            c_blocks = max(k_blocks, c_tokens // cfg.block_size)
            if self.superblock_runtime is not None:
                sb_out = self.superblock_runtime.select_for_leader(
                    leader_layer=lid,
                    resolved=self.resolved_budgets,
                    q_idx=q_idx,
                    w_idx=w_idx,
                    k_blk_buf=k_idx_blocks,
                    q_pos_buf=q_pos_buf,
                    mandatory_sink_blocks=cfg.mandatory_sink_blocks,
                    selection_mode=cfg.selection_mode,
                    use_triton=cfg.use_triton,
                )
                out = FusedSelectionOutput(
                    sel_block_slots=sb_out.sel_block_slots,
                    pool_block_slots=sb_out.pool_block_slots,
                    token_slots=sb_out.token_slots,
                )
            elif lid in self.int8_caches:
                out, _ = fused_int8_tc_indexer_select(
                    q_idx=q_idx,
                    w_idx=w_idx,
                    k_i8=None,
                    k_scale=None,
                    q_pos_buf=q_pos_buf,
                    k_blocks=k_blocks,
                    c_blocks=c_blocks,
                    token_budget=k_tokens,
                    block_size=cfg.block_size,
                    mandatory_sink_blocks=cfg.mandatory_sink_blocks,
                    selection_mode=cfg.selection_mode,
                    tile_size=cfg.tile_size,
                    tile_m_local=cfg.tile_m_local,
                    pre_padded_cache=self.int8_caches[lid],
                    use_triton=cfg.use_triton,
                )
            else:
                raise RuntimeError(f"Leader layer {lid} has neither SuperBlock nor INT8 Indexer enabled")

            self.leader_pool_bufs[lid].copy_(out.pool_block_slots)
            self.layer_token_bufs[lid].copy_(out.token_slots.flatten())
            return out

        # Follower layer: read Leader's Candidate Pool C without host sync
        ldr = top.follower_to_leader[lid]
        pool_buf = self.leader_pool_bufs[ldr]
        if lid in top.rerank_followers:
            out = fused_follower_rerank_select_expand(
                q_idx=q_idx.view(1, top.h_idx, 1, top.d_idx),
                k_idx=k_idx_blocks.view(1, 1, self.max_blocks, top.d_idx),
                w_idx=w_idx.view(1, top.h_idx, 1),
                pool_block_slots=pool_buf,
                q_pos=q_pos_buf,
                block_size=cfg.block_size,
                token_budget=k_tokens,
                mandatory_sink_blocks=cfg.mandatory_sink_blocks,
                enforce_sink_in_sel=True,
                packed_buf=self.layer_rerank_packed_bufs[lid],
                token_buf=self.layer_token_bufs[lid],
            )
            return out

        # Non-rerank follower: slice Leader's pool directly to follower's K_blocks
        sel_blks = pool_buf.view(-1)[:k_blocks].contiguous()
        tok_slots = direct_expand_block_slots_to_tokens(
            sel_blks,
            q_pos_buf,
            token_budget=k_tokens,
            block_size=cfg.block_size,
            out_tokens=self.layer_token_bufs[lid],
        )
        return FusedSelectionOutput(
            sel_block_slots=sel_blks.view(1, 1, k_blocks),
            pool_block_slots=pool_buf,
            token_slots=tok_slots.view(1, 1, k_tokens),
        )

    @torch.no_grad()
    def decode_layer(
        self,
        layer_idx: int,
        *,
        q: torch.Tensor,  # [1, H_q, 1, D]
        q_idx: torch.Tensor,  # [H_idx, D_idx]
        w_idx: torch.Tensor,  # [H_idx]
        k_idx_blocks: torch.Tensor,  # [max_blocks, D_idx]
        q_pos_buf: torch.Tensor,  # [1] int64
        k_cache: torch.Tensor | None = None,  # [1, H_kv, max_seq, D] (for non-KIVI path)
        v_cache: torch.Tensor | None = None,  # [1, H_kv, max_seq, D] (for non-KIVI path)
        k_norm_weight: torch.Tensor | None = None,  # [512] (for D=512 Shared-KV)
        scaling: float | None = None,
    ) -> tuple[torch.Tensor, FusedSelectionOutput]:
        """Full Decode step for one layer: Selection/Rerank + Sparse Attention (0 host sync)."""
        lid = int(layer_idx)
        sel = self.select_for_layer(
            lid,
            q_idx=q_idx,
            w_idx=w_idx,
            k_idx_blocks=k_idx_blocks,
            q_pos_buf=q_pos_buf,
        )
        slots_1d = sel.token_slots.flatten()

        if lid in self.d512_caches:
            assert self.cos_half_table is not None and self.sin_half_table is not None
            if k_norm_weight is None:
                k_norm_weight = torch.ones((512,), dtype=torch.float32, device=q.device)
            out = d512_kivi_shared_kv_sparse_decode(
                q,
                self.d512_caches[lid],
                slots_1d,
                k_norm_weight,
                self.cos_half_table,
                self.sin_half_table,
                scaling=scaling,
                num_splits=self.d512_num_splits,
                splitk_workspace=self.d512_splitk_ws,
                use_triton=self.config.use_triton,
            )
            return out, sel

        if k_cache is None or v_cache is None:
            raise ValueError(f"Layer {lid} requires k_cache and v_cache when D=512 KIVI is not active")

        scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(int(q.shape[-1])))
        if self.config.use_triton and q.is_cuda:
            from hhsa.kernels.triton_sparse import triton_available, triton_sparse_attention

            if triton_available():
                out = triton_sparse_attention(
                    q,
                    k_cache,
                    v_cache,
                    slots_1d.view(1, 1, -1).to(torch.long),
                    scaling=scale,
                )
                return out, sel

        h_q = int(q.shape[1])
        h_kv = int(k_cache.shape[1])
        n_rep = h_q // h_kv
        slots_l = slots_1d.to(torch.long)
        valid = slots_l >= 0
        safe_slots = slots_l.clamp(min=0)
        k_sel = k_cache.index_select(2, safe_slots)
        v_sel = v_cache.index_select(2, safe_slots)
        if n_rep > 1:
            k_sel = k_sel.repeat_interleave(n_rep, dim=1)
            v_sel = v_sel.repeat_interleave(n_rep, dim=1)
        scores = torch.matmul(q.to(torch.float32), k_sel.to(torch.float32).transpose(-1, -2)) * scale
        scores = scores.masked_fill(~valid.view(1, 1, 1, -1), float("-inf"))
        weights = torch.softmax(scores, dim=-1).to(q.dtype)
        out = torch.matmul(weights, v_sel)
        return out, sel

    def static_data_ptrs(self) -> dict[str, int]:
        """Snapshot all fixed-address static buffer pointers for CUDA-Graph invariance tests."""
        ptrs: dict[str, int] = {}
        for lid, t in self.leader_pool_bufs.items():
            ptrs[f"leader_pool_{lid}"] = int(t.data_ptr())
        for lid, t in self.layer_token_bufs.items():
            ptrs[f"layer_tokens_{lid}"] = int(t.data_ptr())
        for lid, t in self.layer_rerank_packed_bufs.items():
            ptrs[f"rerank_packed_{lid}"] = int(t.data_ptr())
        for lid, cache in self.int8_caches.items():
            for k, v in cache.data_ptrs().items():
                ptrs[f"int8_L{lid}_{k}"] = v
        if self.superblock_runtime is not None:
            for lid in self.topology.leader_layers:
                for k, v in self.superblock_runtime.staging_data_ptrs(lid).items():
                    ptrs[f"sb_L{lid}_{k}"] = v
        if self.d512_splitk_ws is not None:
            ptrs["d512_ws_acc"] = int(self.d512_splitk_ws.partial_acc.data_ptr())
            ptrs["d512_ws_m"] = int(self.d512_splitk_ws.partial_m.data_ptr())
            ptrs["d512_ws_l"] = int(self.d512_splitk_ws.partial_l.data_ptr())
        return ptrs


class Phase8CAdapterBackend:
    """Adapter-compatible AttentionBackendFn bridging `Gemma4Adapter` / `Qwen35Adapter`
    and `IndexerBank` to `Phase8CHolisticRuntime`."""

    # Opt-in flag read by the hybrid adapter: emit the raw shared K/V projection
    # `p = k_proj(hidden)` (before k_norm/v_norm/RoPE) as `AttentionInputs.shared_proj_p`.
    requires_shared_proj_p: bool = True

    def __init__(
        self,
        runtime: Phase8CHolisticRuntime,
        indexer_bank: Any,
        *,
        k_norm_weights: Mapping[int, torch.Tensor] | None = None,
    ) -> None:
        self.runtime = runtime
        self.indexer_bank = indexer_bank
        self.k_norm_weights: dict[int, torch.Tensor] = {
            int(lid): w for lid, w in (k_norm_weights or {}).items()
        }
        self.block_size = int(runtime.config.block_size)
        self.max_blocks = int(runtime.max_blocks)
        self.d_idx = int(runtime.topology.d_idx)
        self.device = runtime.device

        self.k_idx_block_bufs: dict[int, torch.Tensor] = {
            lid: torch.zeros((self.max_blocks, self.d_idx), dtype=torch.float32, device=self.device)
            for lid in runtime.topology.full_attention_layers
        }
        self._pending_raw: dict[int, torch.Tensor] = {
            lid: torch.zeros((1, 1, self.block_size, self.d_idx), dtype=torch.float32, device=self.device)
            for lid in runtime.topology.full_attention_layers
        }
        self._pending_pos: dict[int, torch.Tensor] = {
            lid: torch.zeros((1, self.block_size), dtype=torch.long, device=self.device)
            for lid in runtime.topology.full_attention_layers
        }
        self._pending_count: dict[int, int] = {lid: 0 for lid in runtime.topology.full_attention_layers}
        self._n_blocks: dict[int, int] = {lid: 0 for lid in runtime.topology.full_attention_layers}
        self._prefill_started: dict[int, bool] = {
            lid: False for lid in runtime.topology.full_attention_layers
        }
        self.stats: dict[str, int] = {"prefill_calls": 0, "decode_calls": 0}

    def reset_state(self) -> None:
        for lid in self.runtime.topology.full_attention_layers:
            self.k_idx_block_bufs[lid].zero_()
            self._pending_count[lid] = 0
            self._n_blocks[lid] = 0
            self._prefill_started[lid] = False
            if lid in self.runtime.d512_caches:
                self.runtime.d512_caches[lid].reset()
        self.stats = {"prefill_calls": 0, "decode_calls": 0}

    def _finalize_blocks(self, idx_mod: Any, raw_blocks: torch.Tensor, start_pos: torch.Tensor) -> torch.Tensor:
        from hhsa.core.indexer import apply_rope_from_positions, rms_normalize_no_weight

        blk = raw_blocks.to(torch.float32)
        if getattr(idx_mod.config, "pre_pool_k_norm", False):
            blk = rms_normalize_no_weight(blk, eps=idx_mod.config.rms_norm_eps)
        pooled = blk.mean(dim=3)
        normed = idx_mod.k_norm(pooled) if idx_mod.k_norm is not None else pooled
        roped = apply_rope_from_positions(
            normed, start_pos, idx_mod.config.rope_theta, rotary_dim=idx_mod.config.rotary_dim
        )
        return roped.squeeze(0).squeeze(0).detach()  # [n_new, d_idx]

    @torch.no_grad()
    def __call__(
        self,
        inputs: Any,
        query_chunk_size: int | None = None,
        observer: Any = None,
    ) -> Any:
        from hhsa.core.contracts import AttentionOutput

        lid = int(inputs.layer_idx)
        if getattr(inputs, "kivi_cache", None) is not None:
            raise NotImplementedError(
                "Phase8CAdapterBackend does not support KIVI-backed caches "
                "(AttentionInputs.kivi_cache): decode consumes only full-history key/value "
                "tensors, so an incoming slice would silently miss cached history. Use a "
                "full-history cache or wire the KIVI reference path explicitly."
            )
        q, k, v = inputs.query, inputs.key, inputs.value
        tq = int(q.shape[2])
        if inputs.hidden_states is None:
            raise ValueError("Phase8CAdapterBackend requires inputs.hidden_states for Indexer projections")

        idx_mod = self.indexer_bank.layers[str(lid)]
        q_idx = idx_mod.project_q(inputs.hidden_states, inputs.query_positions)  # [1, H_idx, Tq, D_idx]
        w_raw = idx_mod.project_w(inputs.hidden_states)
        raw_k = idx_mod.project_k_raw(inputs.hidden_states)  # [1, 1, Tq, D_idx]
        r = self.block_size

        if tq > 1:
            if self._prefill_started[lid] or self._n_blocks[lid] > 0 or self._pending_count[lid] > 0:
                raise NotImplementedError(
                    f"Layer {lid}: chunked/multiple prefill is not supported by "
                    "Phase8CAdapterBackend "
                    f"(existing blocks={self._n_blocks[lid]}, pending={self._pending_count[lid]}). "
                    "The Indexer block cache and pending-token buffers are single-request static; "
                    "prefill one contiguous chunk per request and call reset_state() between "
                    "requests."
                )
            n_blks_total = tq // r
            if n_blks_total > self.max_blocks:
                raise ValueError(
                    f"Layer {lid}: prefill length {tq} needs {n_blks_total} blocks, exceeding "
                    f"max_blocks={self.max_blocks} (max_seq_len={self.max_blocks * r})"
                )
            shared_proj_p: torch.Tensor | None = None
            if lid in self.runtime.d512_caches:
                shared_proj_p = getattr(inputs, "shared_proj_p", None)
                if shared_proj_p is None:
                    raise ValueError(
                        f"Layer {lid}: D=512 KIVI Shared-Projection KV requires "
                        "AttentionInputs.shared_proj_p (raw k_proj output before "
                        "k_norm/v_norm/RoPE). Post-norm/post-RoPE key must not be reused as "
                        "the shared projection p."
                    )
                expected_p_shape = (int(k.shape[0]), int(k.shape[1]), tq, int(k.shape[-1]))
                if tuple(int(x) for x in shared_proj_p.shape) != expected_p_shape:
                    raise ValueError(
                        f"Layer {lid}: shared_proj_p shape {tuple(shared_proj_p.shape)} != "
                        f"expected {expected_p_shape}"
                    )
            self.stats["prefill_calls"] += 1
            n_blks = n_blks_total
            used = n_blks * r
            if n_blks > 0:
                blk_view = raw_k[:, :, :used, :].view(1, 1, n_blks, r, self.d_idx)
                bpos = inputs.query_positions[:, 0:used:r]
                k_blks = self._finalize_blocks(idx_mod, blk_view, bpos)
                self.k_idx_block_bufs[lid][:n_blks].copy_(k_blks)
            self._n_blocks[lid] = n_blks

            rem = tq - used
            if rem > 0:
                self._pending_raw[lid][:, :, :rem, :].copy_(raw_k[:, :, used:tq, :].to(torch.float32))
                self._pending_pos[lid][:, :rem].copy_(inputs.query_positions[:, used:tq])
            self._pending_count[lid] = rem

            self._prefill_started[lid] = True
            out_pf, stats_pf = self.runtime.prefill_layer(
                lid,
                q=q,
                k=k,
                v=v,
                k_idx_blocks=self.k_idx_block_bufs[lid][:n_blks],
                shared_proj_p=shared_proj_p,
                scaling=float(inputs.scaling),
            )
            return AttentionOutput(
                output=out_pf.to(q.dtype),
                selected_positions=None,
                diagnostics={"phase8c_mode": stats_pf["mode"], "attn_weights": None},
            )

        k_norm_weight: torch.Tensor | None = None
        if lid in self.runtime.d512_caches:
            shared_proj_p = getattr(inputs, "shared_proj_p", None)
            if shared_proj_p is None:
                raise ValueError(
                    f"Layer {lid}: D=512 KIVI Shared-Projection KV decode requires "
                    "AttentionInputs.shared_proj_p (raw k_proj output before k_norm/v_norm/RoPE)."
                )
            expected_p_shape = (int(k.shape[0]), int(k.shape[1]), 1, int(k.shape[-1]))
            if tuple(int(x) for x in shared_proj_p.shape) != expected_p_shape:
                raise ValueError(
                    f"Layer {lid}: decode shared_proj_p shape {tuple(shared_proj_p.shape)} != "
                    f"expected {expected_p_shape}"
                )
            k_norm_weight = getattr(inputs, "k_norm_weight", None)
            if k_norm_weight is None:
                k_norm_weight = self.k_norm_weights.get(lid)
            if k_norm_weight is None:
                raise ValueError(
                    f"Layer {lid}: D=512 KIVI Shared-Projection KV decode requires "
                    "k_norm_weight (via AttentionInputs.k_norm_weight or Phase8CAdapterBackend(k_norm_weights=...))."
                )
            self.runtime.d512_caches[lid].append_shared_proj_token(shared_proj_p)
        self.stats["decode_calls"] += 1
        pc = self._pending_count[lid]
        self._pending_raw[lid][:, :, pc : pc + 1, :].copy_(raw_k.to(torch.float32))
        self._pending_pos[lid][:, pc : pc + 1].copy_(inputs.query_positions)
        pc += 1
        if pc == r:
            nb = self._n_blocks[lid]
            if nb < self.max_blocks:
                blk_view = self._pending_raw[lid].view(1, 1, 1, r, self.d_idx)
                k_blk = self._finalize_blocks(idx_mod, blk_view, self._pending_pos[lid][:, 0:1])
                self.k_idx_block_bufs[lid][nb : nb + 1].copy_(k_blk)
                self._n_blocks[lid] = nb + 1
                if lid in self.runtime.int8_caches:
                    self.runtime.int8_caches[lid].prefill_from_float(self.k_idx_block_bufs[lid][: nb + 1])
            pc = 0
        self._pending_count[lid] = pc

        w_vec = (
            w_raw[0, :, 0].to(torch.float32)
            if w_raw is not None
            else torch.ones((self.runtime.topology.h_idx,), dtype=torch.float32, device=q.device)
        )
        q_pos_buf = inputs.query_positions[0, -1:].to(torch.int64)
        out_dec, sel = self.runtime.decode_layer(
            lid,
            q=q,
            q_idx=q_idx[0, :, 0, :].to(torch.float32),
            w_idx=w_vec,
            k_idx_blocks=self.k_idx_block_bufs[lid],
            q_pos_buf=q_pos_buf,
            k_cache=(None if lid in self.runtime.d512_caches else k),
            v_cache=(None if lid in self.runtime.d512_caches else v),
            k_norm_weight=k_norm_weight,
            scaling=float(inputs.scaling),
        )
        return AttentionOutput(
            output=out_dec.to(q.dtype),
            selected_positions=sel.token_slots.view(1, 1, -1).to(torch.long),
            diagnostics={"phase8c_mode": "decode", "attn_weights": None},
        )
