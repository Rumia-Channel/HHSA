"""P0-1: Whole-Model StaticCache / CUDA Graph Integration for Hybrid GDN + Full-Attention Models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import StaticCache

from hhsa.adapters.base import AttentionInputs, AttentionOutput
from hhsa.cache.static_candidate_cache import StaticCandidateBuffer, StaticIndexerKVCache
from hhsa.core.indexer import IndexerBank
from hhsa.kernels.triton_dense_static_decode import (
    DEFAULT_NUM_SPLITS as DEFAULT_BF16_NUM_SPLITS,
    _mark_static,
    triton_sparse_static_decode,
)
from hhsa.kernels.triton_fused_selection import (
    direct_expand_block_slots_to_tokens,
    fused_follower_rerank_select_expand,
    fused_leader_score_select_expand,
)
from hhsa.kernels.triton_int8_indexer_selection import (
    StaticPrePaddedInt8KeyCache,
    fused_int8_tc_indexer_select,
)
from hhsa.kernels.triton_kivi_static_graph import (
    KiviSplitKWorkspace,
    allocate_kivi_splitk_workspace,
    triton_kivi_static_sparse_attention,
)
from hhsa.kernels.triton_sparse import triton_available, triton_sparse_attention


@dataclass
class GraphExecutionAudit:
    """Explicit, non-fudgable audit record for CUDA Graph capture and replay."""

    mode: str  # dynamic_eager | static_eager | partial_graph | full_model_graph
    captured: bool
    fallback_to_eager: bool
    graph_replay_count: int
    capture_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "captured": bool(self.captured),
            "fallback_to_eager": bool(self.fallback_to_eager),
            "graph_replay_count": int(self.graph_replay_count),
            "capture_error": self.capture_error,
        }


def snapshot_gdn_states(cache: Any) -> dict[str, torch.Tensor]:
    """Extract cloned CPU FP32 snapshots of all GDN conv_state & recurrent_state tensors."""
    snap: dict[str, torch.Tensor] = {}
    layers = getattr(cache, "layers", None)
    if not layers:
        return snap
    for idx, layer in enumerate(layers):
        conv_states = getattr(layer, "conv_states", None)
        rec_states = getattr(layer, "recurrent_states", None)
        if conv_states is not None:
            if isinstance(conv_states, Mapping):
                for k, v in conv_states.items():
                    if isinstance(v, torch.Tensor):
                        snap[f"L{idx}.conv.{k}"] = v.detach().to(device="cpu", dtype=torch.float32).clone()
            elif isinstance(conv_states, (list, tuple)):
                for k, v in enumerate(conv_states):
                    if isinstance(v, torch.Tensor):
                        snap[f"L{idx}.conv.{k}"] = v.detach().to(device="cpu", dtype=torch.float32).clone()
        if rec_states is not None:
            if isinstance(rec_states, Mapping):
                for k, v in rec_states.items():
                    if isinstance(v, torch.Tensor):
                        snap[f"L{idx}.rec.{k}"] = v.detach().to(device="cpu", dtype=torch.float32).clone()
            elif isinstance(rec_states, (list, tuple)):
                for k, v in enumerate(rec_states):
                    if isinstance(v, torch.Tensor):
                        snap[f"L{idx}.rec.{k}"] = v.detach().to(device="cpu", dtype=torch.float32).clone()
    return snap


def compare_gdn_snapshots(
    ref: Mapping[str, torch.Tensor],
    cand: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Compare two GDN state snapshots and return bit-exact & max_abs_diff metrics."""
    ref_keys = sorted(ref.keys())
    cand_keys = sorted(cand.keys())
    if ref_keys != cand_keys:
        return {
            "keys_match": False,
            "bit_exact": False,
            "max_abs_diff": float("inf"),
            "ref_key_count": len(ref_keys),
            "cand_key_count": len(cand_keys),
        }
    max_diff = 0.0
    for k in ref_keys:
        diff = float((ref[k] - cand[k]).abs().max().item()) if ref[k].numel() > 0 else 0.0
        if diff > max_diff:
            max_diff = diff
    return {
        "keys_match": True,
        "bit_exact": max_diff == 0.0,
        "max_abs_diff": max_diff,
        "key_count": len(ref_keys),
    }


def _sparse_decode_core_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    token_slots: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Exact sparse decode attention over fixed-shape `-1`-padded `token_slots` (CUDA-Graph safe)."""
    if triton_available() and q.is_cuda and k.is_cuda and v.is_cuda:
        return triton_sparse_attention(
            q,
            k,
            v,
            token_slots,
            scaling=scaling,
        )
    b, hq, tq, d = q.shape
    hkv = int(k.shape[1])
    n_rep = hq // hkv
    slots = token_slots[0, 0].to(torch.long)
    valid = slots >= 0
    safe_slots = slots.clamp(min=0)
    k_sel = k.index_select(2, safe_slots)
    v_sel = v.index_select(2, safe_slots)
    if n_rep > 1:
        k_sel = k_sel.repeat_interleave(n_rep, dim=1)
        v_sel = v_sel.repeat_interleave(n_rep, dim=1)
    scores = torch.matmul(q.to(torch.float32), k_sel.to(torch.float32).transpose(-1, -2)) * float(scaling)
    scores = scores.masked_fill(~valid.view(1, 1, 1, -1), float("-inf"))
    weights = F.softmax(scores, dim=-1).to(q.dtype)
    return torch.matmul(weights, v_sel)


def _dense_static_decode_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_pos: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Branchless CUDA-Graph-safe dense decode attention over static KV cache."""
    max_len = int(k.shape[2])
    n_rep = int(q.shape[1]) // int(k.shape[1])
    k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
    pos_idx = torch.arange(max_len, device=q.device, dtype=torch.long)
    mask = (pos_idx <= q_pos.reshape(1)).view(1, 1, 1, max_len)
    return F.scaled_dot_product_attention(
        q, k_exp, v_exp, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=scaling
    )


class _PerLayerDecodeGraphSlot:
    """Captures and replays a single Full-Attention layer's decode subgraph (P0-1 partial_graph)."""

    def __init__(self, layer_idx: int) -> None:
        self.layer_idx = int(layer_idx)
        self.graph: Any = None
        self.static_q: torch.Tensor | None = None
        self.static_h: torch.Tensor | None = None
        self.static_q_pos: torch.Tensor | None = None
        self.static_out: torch.Tensor | None = None
        self.k_ptr: int = -1
        self.v_ptr: int = -1
        self.captured: bool = False
        self.fallback_to_eager: bool = False
        self.capture_error: str | None = None
        self.replay_count: int = 0

    def reset(self) -> None:
        self.graph = None
        self.static_q = None
        self.static_h = None
        self.static_q_pos = None
        self.static_out = None
        self.k_ptr = -1
        self.v_ptr = -1
        self.captured = False
        self.fallback_to_eager = False
        self.capture_error = None
        self.replay_count = 0


class StaticDensePartialGraphBackend:
    """P0-1 ``partial_graph`` backend for Dense BF16 (captures each Full-Attention decode step)."""

    def __init__(self, *, full_attention_layers: Sequence[int]) -> None:
        self.full_attention_layers = tuple(int(x) for x in full_attention_layers)
        self._slots: dict[int, _PerLayerDecodeGraphSlot] = {
            lid: _PerLayerDecodeGraphSlot(lid) for lid in self.full_attention_layers
        }
        self._warmup_remaining: dict[int, int] = {lid: 2 for lid in self.full_attention_layers}

    def reset_state(self, *, warmup_steps: int = 2) -> None:
        for lid, slot in self._slots.items():
            slot.reset()
            self._warmup_remaining[lid] = max(1, int(warmup_steps))

    def get_partial_graph_audit(self) -> GraphExecutionAudit:
        all_captured = bool(self._slots) and all(s.captured for s in self._slots.values())
        any_fallback = any(s.fallback_to_eager for s in self._slots.values())
        total_replays = sum(s.replay_count for s in self._slots.values())
        errors = [
            f"L{s.layer_idx}:{s.capture_error}"
            for s in self._slots.values()
            if s.capture_error is not None
        ]
        return GraphExecutionAudit(
            mode="partial_graph",
            captured=all_captured and not any_fallback,
            fallback_to_eager=any_fallback or not all_captured,
            graph_replay_count=total_replays,
            capture_error="; ".join(errors) if errors else None,
        )

    def __call__(self, inputs: AttentionInputs, query_chunk_size: int | None = None, observer: Any = None) -> AttentionOutput:
        return self.forward(inputs)

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        q, k, v = inputs.query, inputs.key, inputs.value
        lid = int(inputs.layer_idx)
        tq = int(q.shape[2])
        scaling = float(inputs.scaling)

        if tq > 1:
            k_act = k[:, :, :tq, :]
            v_act = v[:, :, :tq, :]
            n_rep = int(q.shape[1]) // int(k_act.shape[1])
            if n_rep > 1:
                k_act = k_act.repeat_interleave(n_rep, dim=1)
                v_act = v_act.repeat_interleave(n_rep, dim=1)
            out = F.scaled_dot_product_attention(
                q, k_act, v_act, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scaling
            )
            return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})

        q_pos = inputs.query_positions.reshape(1).to(torch.long)
        slot = self._slots.get(lid)
        if slot is None or not torch.cuda.is_available() or not q.is_cuda:
            if slot is not None and not slot.fallback_to_eager:
                slot.fallback_to_eager = True
                slot.capture_error = "CUDA device unavailable for partial_graph capture"
            out = _dense_static_decode_core(q, k, v, q_pos, scaling=scaling)
            return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})

        if self._warmup_remaining.get(lid, 0) > 0:
            self._warmup_remaining[lid] -= 1
            out = _dense_static_decode_core(q, k, v, q_pos, scaling=scaling)
            return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})

        if not slot.captured and not slot.fallback_to_eager:
            try:
                slot.static_q = q.clone()
                slot.static_q_pos = q_pos.clone()
                slot.k_ptr = int(k.data_ptr())
                slot.v_ptr = int(v.data_ptr())
                g = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream(device=q.device)
                stream.wait_stream(torch.cuda.current_stream(q.device))
                with torch.cuda.stream(stream):
                    _ = _dense_static_decode_core(slot.static_q, k, v, slot.static_q_pos, scaling=scaling)
                torch.cuda.current_stream(q.device).wait_stream(stream)
                with torch.cuda.graph(g, stream=stream):
                    slot.static_out = _dense_static_decode_core(
                        slot.static_q, k, v, slot.static_q_pos, scaling=scaling
                    )
                slot.graph = g
                slot.captured = True
            except Exception as exc:
                slot.captured = False
                slot.fallback_to_eager = True
                slot.capture_error = f"{type(exc).__name__}: {exc}"

        if slot.captured and slot.graph is not None and int(k.data_ptr()) == slot.k_ptr and int(v.data_ptr()) == slot.v_ptr:
            assert slot.static_q is not None and slot.static_q_pos is not None and slot.static_out is not None
            slot.static_q.copy_(q)
            slot.static_q_pos.copy_(q_pos)
            slot.graph.replay()
            slot.replay_count += 1
            return AttentionOutput(
                output=slot.static_out.clone(),
                selected_positions=None,
                diagnostics={"attn_weights": None},
            )

        out = _dense_static_decode_core(q, k, v, q_pos, scaling=scaling)
        return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})


class StaticFusedSparseBackend:
    """P0-1 + P0-2 CUDA-Graph-safe AttentionBackend for Qwen3.5 / Hybrid models."""

    def __init__(
        self,
        *,
        indexer_bank: IndexerBank,
        full_attention_layers: Sequence[int],
        follower_to_leader: Mapping[int, int] | None,
        max_cache_len: int,
        token_budget: int = 512,
        candidate_budget: int = 2048,
        mandatory_sink_blocks: int = 1,
        enforce_sink_in_sel: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device,
        enable_partial_graph: bool = False,
        partial_graph_warmup: int = 2,
        kivi_num_splits: int = 1,
        kivi_kernel_variant: str = "ref",
        bf16_num_splits: int = DEFAULT_BF16_NUM_SPLITS,
        use_int8_indexer: bool = False,
        num_q_heads: int | None = None,
        head_dim: int | None = None,
        rerank_followers: Sequence[int] = (),
        leader_rel_dist_clamp: Mapping[int, int] | None = None,
        token_budget_per_layer: Mapping[int, int] | None = None,
        candidate_budget_per_leader: Mapping[int, int] | None = None,
        strict_explicit_layer_budgets: bool = False,
        topk_mode: str = "torch_topk",
        l3_temporal_reuse: bool = False,
        temporal_reuse_layers: Sequence[int] | None = None,
        l3_drift_threshold: float = 0.08,
        l3_max_reuse_interval: int = 8,
    ) -> None:
        self.indexer_bank = indexer_bank
        self.full_attention_layers = tuple(int(x) for x in full_attention_layers)
        self.follower_to_leader: dict[int, int] = {
            int(f): int(l) for f, l in (follower_to_leader or {}).items()
        }
        self.leader_layers = tuple(
            lid for lid in self.full_attention_layers if lid not in self.follower_to_leader
        )
        self.rerank_followers: tuple[int, ...] = tuple(int(x) for x in rerank_followers)
        self._rerank_follower_set: frozenset[int] = frozenset(self.rerank_followers)
        for fid in self.rerank_followers:
            if fid not in self.follower_to_leader:
                raise ValueError(
                    f"rerank_follower {fid} must be in follower_to_leader={self.follower_to_leader}"
                )
        self.leader_rel_dist_clamp: dict[int, int] = {
            int(lid): int(dist) for lid, dist in (leader_rel_dist_clamp or {}).items()
        }
        for lid, dist in self.leader_rel_dist_clamp.items():
            if lid not in self.leader_layers:
                raise ValueError(f"leader_rel_dist_clamp layer {lid} must be a leader in {self.leader_layers}")
            if dist <= 0:
                raise ValueError(f"leader_rel_dist_clamp distance must be > 0, got {dist}")
        self._clamp_pos_bufs: dict[int, torch.Tensor] = {
            lid: torch.tensor([[dist]], dtype=torch.long, device=device)
            for lid, dist in self.leader_rel_dist_clamp.items()
        }
        self.indexer_cache_layers: tuple[int, ...] = tuple(
            lid
            for lid in self.full_attention_layers
            if (lid in self.leader_layers or lid in self._rerank_follower_set)
        )
        self.max_cache_len = int(max_cache_len)
        self.token_budget = int(token_budget)
        self.candidate_budget = int(candidate_budget)
        self.mandatory_sink_blocks = int(mandatory_sink_blocks)
        self.enforce_sink_in_sel = bool(enforce_sink_in_sel)
        self.block_size = int(indexer_bank.config.block_size)
        self.dtype = dtype
        self.device = device
        self.enable_partial_graph = bool(enable_partial_graph)
        self.partial_graph_warmup = max(1, int(partial_graph_warmup))
        self.kivi_num_splits = max(1, int(kivi_num_splits))
        self.kivi_kernel_variant = str(kivi_kernel_variant or "ref")
        self.bf16_num_splits = (
            1 << (max(1, int(bf16_num_splits)) - 1).bit_length()
            if int(bf16_num_splits) > 1
            else 1
        )
        self._kivi_splitk_ws: KiviSplitKWorkspace | None = (
            allocate_kivi_splitk_workspace(
                int(num_q_heads), int(head_dim), self.kivi_num_splits, device
            )
            if (self.kivi_num_splits > 1 and num_q_heads is not None and head_dim is not None)
            else None
        )
        self._bf16_scratch_acc: torch.Tensor | None = None
        self._bf16_scratch_m: torch.Tensor | None = None
        self._bf16_scratch_l: torch.Tensor | None = None
        if self.bf16_num_splits > 1 and num_q_heads is not None and head_dim is not None:
            self._bf16_scratch_acc = torch.empty(
                (int(num_q_heads), self.bf16_num_splits, int(head_dim)),
                dtype=torch.float32,
                device=device,
            )
            self._bf16_scratch_m = torch.empty(
                (int(num_q_heads), self.bf16_num_splits),
                dtype=torch.float32,
                device=device,
            )
            self._bf16_scratch_l = torch.empty(
                (int(num_q_heads), self.bf16_num_splits),
                dtype=torch.float32,
                device=device,
            )
            _mark_static(self._bf16_scratch_acc)
            _mark_static(self._bf16_scratch_m)
            _mark_static(self._bf16_scratch_l)

        self.use_int8_indexer: bool = bool(use_int8_indexer)
        if self.use_int8_indexer:
            if self.leader_rel_dist_clamp:
                raise ValueError(
                    "leader_rel_dist_clamp is not supported together with use_int8_indexer=True "
                    "(refusing silent fallback)"
                )
            if int(indexer_bank.config.num_k_heads) != 1:
                raise ValueError(
                    f"use_int8_indexer=True requires MQA Indexer (num_k_heads==1), "
                    f"got num_k_heads={int(indexer_bank.config.num_k_heads)}"
                )

        self.indexer_cache = StaticIndexerKVCache(
            active_layers=self.indexer_cache_layers,
            max_cache_len=self.max_cache_len,
            block_size=self.block_size,
            num_k_heads=int(indexer_bank.config.num_k_heads),
            head_dim=int(indexer_bank.config.head_dim),
            dtype=dtype,
            device=device,
            unrot_layers=tuple(self.leader_rel_dist_clamp.keys()),
            allocate_block_keys=(
                [int(x) for x in (rerank_followers or ())] if bool(use_int8_indexer) else None
            ),
        )
        self.candidate_buf = StaticCandidateBuffer(
            leader_layers=self.leader_layers,
            rerank_followers=self.rerank_followers,
            token_budget=self.token_budget,
            candidate_budget=self.candidate_budget,
            block_size=self.block_size,
            max_blocks=self.indexer_cache.max_blocks,
            device=device,
            follower_to_leader=self.follower_to_leader,
            token_budget_per_layer=token_budget_per_layer,
            candidate_budget_per_leader=candidate_budget_per_leader,
            strict_explicit_layer_budgets=bool(strict_explicit_layer_budgets),
        )
        self.token_budget_per_layer: dict[int, int] = {
            lid: self.candidate_buf.layer_token_budget(lid) for lid in self.full_attention_layers
        }
        self.candidate_budget_per_leader: dict[int, int] = {
            lid: self.candidate_buf.leader_c_blks(lid) * self.block_size for lid in self.leader_layers
        }
        self.int8_caches: dict[int, StaticPrePaddedInt8KeyCache] = {}
        self.topk_mode: str = str(topk_mode or "torch_topk")
        self._radix_workspaces: dict[int, Any] = {}
        if self.use_int8_indexer:
            from hhsa.kernels.triton_exact_topk import allocate_exact_topk_workspace

            for lid in self.leader_layers:
                c_obj = StaticPrePaddedInt8KeyCache(
                    max_blocks=self.indexer_cache.max_blocks,
                    h_idx=int(indexer_bank.config.num_q_heads),
                    d_idx=int(indexer_bank.config.head_dim),
                    token_budget=self.token_budget_per_layer[lid],
                    device=device,
                )
                _mark_static(c_obj.k_i8_pad)
                _mark_static(c_obj.k_scale)
                _mark_static(c_obj.q_i8_pad)
                _mark_static(c_obj.q_scale_pad)
                _mark_static(c_obj.w_pad)
                self.int8_caches[lid] = c_obj
                if self.topk_mode == "exact_triton_radix_hist":
                    rws = allocate_exact_topk_workspace(
                        self.indexer_cache.max_blocks,
                        max(1, self.candidate_budget_per_leader[lid] // self.block_size),
                        device,
                    )
                    _mark_static(rws.hist)
                    _mark_static(rws.meta)
                    _mark_static(rws.counters)
                    _mark_static(rws.out_buf)
                    _mark_static(rws.tie_buf)
                    self._radix_workspaces[lid] = rws
        from hhsa.kernels.triton_l3_temporal_reuse import (
            L3TemporalReuseConfig,
            L3TemporalReuseState,
            UniversalTemporalReuseConfig,
        )

        # Model-agnostic temporal reuse states keyed by calibrated leader layer ID (never hardcoded to L3!)
        self._temporal_reuse_states: dict[int, L3TemporalReuseState] = {}
        if temporal_reuse_layers:
            elig = tuple(sorted(set(int(x) for x in temporal_reuse_layers)))
            ucfg = UniversalTemporalReuseConfig(
                enabled=True,
                eligible_layers=elig,
                cosine_drift_threshold=float(l3_drift_threshold),
                max_reuse_interval=int(l3_max_reuse_interval),
            )
            ucfg.validate(total_leader_layers=len(self.leader_layers))
            for r_lid in elig:
                if r_lid not in self.leader_layers:
                    raise ValueError(f"temporal_reuse_layers={elig} contains non-leader layer {r_lid} (leaders={self.leader_layers})")
                self._temporal_reuse_states[r_lid] = L3TemporalReuseState(
                    h_idx=int(indexer_bank.config.num_q_heads),
                    d_idx=int(indexer_bank.config.head_dim),
                    device=device,
                    cfg=ucfg,
                    layer_idx=r_lid,
                )
        elif bool(l3_temporal_reuse):
            # Backward-compatible Qwen R28 flag: strictly layer 3 only if 3 is a leader
            l3_cfg = L3TemporalReuseConfig(
                enabled=True,
                target_layer=3,
                cosine_drift_threshold=float(l3_drift_threshold),
                max_reuse_interval=int(l3_max_reuse_interval),
            )
            self._temporal_reuse_states[3] = L3TemporalReuseState(
                h_idx=int(indexer_bank.config.num_q_heads),
                d_idx=int(indexer_bank.config.head_dim),
                device=device,
                cfg=l3_cfg,
                layer_idx=3,
            )
        self._l3_reuse_state: L3TemporalReuseState | None = self._temporal_reuse_states.get(3)
        self._audit_counts: dict[str, int] = {
            "prefill_calls": 0,
            "decode_calls": 0,
            "int8_leader_calls": 0,
            "int8_triton_tc_calls": 0,
            "int8_ref_fallback_calls": 0,
            "bf16_leader_calls": 0,
            "rerank_follower_calls": 0,
            "reuse_follower_calls": 0,
            "kivi_decode_calls": 0,
            "bf16_splitk_decode_calls": 0,
            "bf16_unsplit_decode_calls": 0,
            "silent_fallbacks": 0,
        }
        self.gpu_q_pos = torch.zeros((1,), dtype=torch.long, device=device)
        self._partial_slots: dict[int, _PerLayerDecodeGraphSlot] = {
            lid: _PerLayerDecodeGraphSlot(lid) for lid in self.full_attention_layers
        }
        self._partial_warmup_rem: dict[int, int] = {
            lid: self.partial_graph_warmup for lid in self.full_attention_layers
        }

    def reset_state(self) -> None:
        self.indexer_cache.reset()
        self.candidate_buf.reset()
        for st in self._temporal_reuse_states.values():
            st.reset()
        for c_obj in self.int8_caches.values():
            c_obj.reset()
        self.gpu_q_pos.zero_()
        for k in self._audit_counts:
            self._audit_counts[k] = 0
        for lid, slot in self._partial_slots.items():
            slot.reset()
            self._partial_warmup_rem[lid] = self.partial_graph_warmup

    def set_decode_position(self, pos: int) -> None:
        self.gpu_q_pos.fill_(int(pos))

    def get_partial_graph_audit(self) -> GraphExecutionAudit:
        all_captured = bool(self._partial_slots) and all(
            s.captured for s in self._partial_slots.values()
        )
        any_fallback = any(s.fallback_to_eager for s in self._partial_slots.values())
        total_replays = sum(s.replay_count for s in self._partial_slots.values())
        errors = [
            f"L{s.layer_idx}:{s.capture_error}"
            for s in self._partial_slots.values()
            if s.capture_error is not None
        ]
        return GraphExecutionAudit(
            mode="partial_graph",
            captured=all_captured and not any_fallback,
            fallback_to_eager=any_fallback or not all_captured,
            graph_replay_count=total_replays,
            capture_error="; ".join(errors) if errors else None,
        )

    def __call__(self, inputs: AttentionInputs, query_chunk_size: int | None = None, observer: Any = None) -> AttentionOutput:
        return self.forward(inputs)

    def _run_sparse_decode_body(
        self,
        lid: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        hidden_states: torch.Tensor,
        q_pos: torch.Tensor,
        scaling: float,
        kivi_cache: Any = None,
    ) -> torch.Tensor:
        self._audit_counts["decode_calls"] += 1
        if lid in self._rerank_follower_set:
            self._audit_counts["rerank_follower_calls"] += 1
            leader_id = self.follower_to_leader[lid]
            layer_idx_mod = self.indexer_bank.get_layer(lid)
            h_tok = hidden_states[:, :1, :]
            q_idx = layer_idx_mod.project_q(h_tok, q_pos.view(1, 1))
            w_idx = layer_idx_mod.project_w(h_tok)
            raw_k = layer_idx_mod.project_k_raw(h_tok)
            blk_keys = self.indexer_cache.decode_update_inplace(
                lid,
                raw_k,
                q_pos,
                k_norm=layer_idx_mod.k_norm,
                rope_theta=float(layer_idx_mod.config.rope_theta),
                rotary_dim=int(layer_idx_mod.config.rotary_dim),
                pre_pool_k_norm=bool(layer_idx_mod.config.pre_pool_k_norm),
                rms_norm_eps=float(layer_idx_mod.config.rms_norm_eps),
            )
            pool_slots = self.candidate_buf.pool_slots_buf(leader_id)
            fused_follower_rerank_select_expand(
                q_idx,
                blk_keys,
                w_idx,
                pool_slots,
                q_pos,
                block_size=self.block_size,
                token_budget=self.token_budget_per_layer[lid],
                mandatory_sink_blocks=self.mandatory_sink_blocks,
                enforce_sink_in_sel=self.enforce_sink_in_sel,
                packed_buf=self.candidate_buf.rerank_packed_buf(lid),
                token_buf=self.candidate_buf.token_slots_buf(lid).view(-1),
            )
            tok_slots = self.candidate_buf.token_slots_buf(lid)
        elif lid in self.follower_to_leader:
            self._audit_counts["reuse_follower_calls"] += 1
            leader_id = self.follower_to_leader[lid]
            if self.candidate_buf.has_dedicated_token_buf(lid):
                k_f = self.token_budget_per_layer[lid]
                k_f_blks = max(1, k_f // self.block_size)
                pool_slice = self.candidate_buf.pool_slots_buf(leader_id).view(-1)[:k_f_blks]
                expanded = direct_expand_block_slots_to_tokens(
                    pool_slice,
                    q_pos,
                    token_budget=k_f,
                    block_size=self.block_size,
                    out_tokens=self.candidate_buf.token_slots_buf(lid).view(-1),
                )
                tok_slots = expanded.view(1, 1, k_f)
            else:
                tok_slots = self.candidate_buf.read_follower_tokens(leader_id)
        else:
            layer_idx_mod = self.indexer_bank.get_layer(lid)
            h_tok = hidden_states[:, :1, :]
            q_idx = layer_idx_mod.project_q(h_tok, q_pos.view(1, 1))
            w_idx = layer_idx_mod.project_w(h_tok)
            raw_k = layer_idx_mod.project_k_raw(h_tok)
            blk_keys = self.indexer_cache.decode_update_inplace(
                lid,
                raw_k,
                q_pos,
                k_norm=layer_idx_mod.k_norm,
                rope_theta=float(layer_idx_mod.config.rope_theta),
                rotary_dim=int(layer_idx_mod.config.rotary_dim),
                pre_pool_k_norm=bool(layer_idx_mod.config.pre_pool_k_norm),
                rms_norm_eps=float(layer_idx_mod.config.rms_norm_eps),
            )
            if lid in self.int8_caches:
                self._audit_counts["int8_leader_calls"] += 1
                int8_cache = self.int8_caches[lid]
                if self.indexer_cache.has_bf16_block_cache(lid):
                    int8_cache.update_slot_from_float_inplace(
                        blk_keys, q_pos, block_size=self.block_size
                    )
                else:
                    int8_cache.update_slot_from_block_inplace(
                        blk_keys, q_pos, block_size=self.block_size
                    )
                k_l = self.token_budget_per_layer[lid]
                c_l = self.candidate_budget_per_leader[lid]
                w_vec = (
                    w_idx[0, :, 0].to(torch.float32)
                    if w_idx is not None
                    else torch.ones(
                        (int(layer_idx_mod.config.num_q_heads),),
                        dtype=torch.float32,
                        device=q.device,
                    )
                )
                # Model-agnostic selective temporal reuse (applies strictly to calibrated leader layers in _temporal_reuse_states)
                reuse_st = self._temporal_reuse_states.get(lid)
                l3_skip_eager = False
                if reuse_st is not None:
                    skip_flag = reuse_st.evaluate_step_device(q_idx[0, :, 0, :])
                    if not (q.is_cuda and torch.cuda.is_current_stream_capturing()):
                        l3_skip_eager = bool(int(skip_flag.item()) != 0)

                if l3_skip_eager and reuse_st is not None:
                    reuse_st.patch_recent_tokens_inplace(
                        self.candidate_buf.token_slots_buf(lid), q_pos, self.block_size
                    )
                    tok_slots = self.candidate_buf.token_slots_buf(lid)
                else:
                    sel, int8_spec = fused_int8_tc_indexer_select(
                        q_idx=q_idx[0, :, 0, :],
                        w_idx=w_vec,
                        k_i8=None,
                        k_scale=None,
                        q_pos_buf=q_pos,
                        k_blocks=max(1, k_l // self.block_size),
                        c_blocks=max(1, c_l // self.block_size),
                        token_budget=k_l,
                        block_size=self.block_size,
                        mandatory_sink_blocks=self.mandatory_sink_blocks,
                        selection_mode="exact",
                        pre_padded_cache=int8_cache,
                        use_triton=True,
                        topk_mode=self.topk_mode,
                        radix_workspace=self._radix_workspaces.get(lid),
                    )
                    if getattr(int8_spec, "used_triton_kernel", False):
                        self._audit_counts["int8_triton_tc_calls"] += 1
                    else:
                        self._audit_counts["int8_ref_fallback_calls"] += 1
                        if q.is_cuda:
                            self._audit_counts["silent_fallbacks"] += 1
                    if reuse_st is not None and q.is_cuda and torch.cuda.is_current_stream_capturing():
                        skip_b = reuse_st.skip_flag.view(1, 1, 1) != 0
                        prev_pool = self.candidate_buf.pool_slots_buf(lid)
                        prev_tok = self.candidate_buf.token_slots_buf(lid)
                        prev_pool.copy_(torch.where(skip_b, prev_pool, sel.pool_block_slots))
                        prev_tok.copy_(torch.where(skip_b, prev_tok, sel.token_slots.view_as(prev_tok)))
                        reuse_st.patch_recent_tokens_inplace(prev_tok, q_pos, self.block_size)
                    else:
                        self.candidate_buf.pool_slots_buf(lid).copy_(sel.pool_block_slots)
                        self.candidate_buf.token_slots_buf(lid).view(-1).copy_(sel.token_slots.view(-1))
                    tok_slots = self.candidate_buf.token_slots_buf(lid)
            else:
                self._audit_counts["bf16_leader_calls"] += 1
                max_rel_dist = self.leader_rel_dist_clamp.get(lid)
                q_far = None
                k_unrot = None
                if max_rel_dist is not None:
                    q_far = layer_idx_mod.project_q(h_tok, self._clamp_pos_bufs[lid])
                    k_unrot = self.indexer_cache.unrot_block_keys(lid)
                sel = fused_leader_score_select_expand(
                    q_idx,
                    blk_keys,
                    w_idx,
                    q_pos,
                    block_size=self.block_size,
                    token_budget=self.token_budget_per_layer[lid],
                    candidate_budget=self.candidate_budget_per_leader[lid],
                    mandatory_sink_blocks=self.mandatory_sink_blocks,
                    enforce_sink_in_sel=self.enforce_sink_in_sel,
                    score_buf=self.candidate_buf.score_scratch_buf(lid),
                    packed_buf=self.candidate_buf.packed_scratch_buf(lid),
                    token_buf=self.candidate_buf.token_slots_buf(lid).view(-1),
                    q_far=q_far,
                    k_unrot=k_unrot,
                    max_rel_dist=max_rel_dist,
                )
                self.candidate_buf.pool_slots_buf(lid).copy_(sel.pool_block_slots)
                tok_slots = self.candidate_buf.token_slots_buf(lid)
        if kivi_cache is not None and getattr(kivi_cache, "is_static_kivi", False):
            self._audit_counts["kivi_decode_calls"] += 1
            if not (triton_available() and q.is_cuda):
                self._audit_counts["silent_fallbacks"] += 1
            if self.kivi_num_splits > 1 and self._kivi_splitk_ws is None:
                self._kivi_splitk_ws = allocate_kivi_splitk_workspace(
                    int(q.shape[1]), int(q.shape[3]), self.kivi_num_splits, q.device
                )
            from hhsa.kernels.triton_kivi_static_graph_opt import dispatch_kivi_k8v4_attention

            return dispatch_kivi_k8v4_attention(
                self.kivi_kernel_variant,
                q,
                kivi_cache.get_kivi_layer(lid),
                tok_slots,
                scaling=scaling,
                num_splits=self.kivi_num_splits,
                splitk_workspace=self._kivi_splitk_ws,
            )
        if self.bf16_num_splits > 1 and triton_available() and q.is_cuda and k.is_cuda and v.is_cuda:
            self._audit_counts["bf16_splitk_decode_calls"] += 1
            if self._bf16_scratch_acc is None:
                hq_i, d_i = int(q.shape[1]), int(q.shape[3])
                self._bf16_scratch_acc = torch.empty((hq_i, self.bf16_num_splits, d_i), dtype=torch.float32, device=q.device)
                self._bf16_scratch_m = torch.empty((hq_i, self.bf16_num_splits), dtype=torch.float32, device=q.device)
                self._bf16_scratch_l = torch.empty((hq_i, self.bf16_num_splits), dtype=torch.float32, device=q.device)
                _mark_static(self._bf16_scratch_acc)
                _mark_static(self._bf16_scratch_m)
                _mark_static(self._bf16_scratch_l)
            return triton_sparse_static_decode(
                q,
                k,
                v,
                tok_slots,
                scaling=scaling,
                num_splits=self.bf16_num_splits,
                scratch_acc=self._bf16_scratch_acc,
                scratch_m=self._bf16_scratch_m,
                scratch_l=self._bf16_scratch_l,
            )
        if self.bf16_num_splits > 1 and q.is_cuda:
            self._audit_counts["silent_fallbacks"] += 1
        self._audit_counts["bf16_unsplit_decode_calls"] += 1
        return _sparse_decode_core_reference(q, k, v, tok_slots, scaling=scaling)

    def kivi_workspace_bytes(self) -> int:
        return self._kivi_splitk_ws.bytes() if self._kivi_splitk_ws is not None else 0

    def bf16_workspace_bytes(self) -> int:
        total = 0
        for t in (self._bf16_scratch_acc, self._bf16_scratch_m, self._bf16_scratch_l):
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total

    def int8_cache_bytes(self) -> int:
        return sum(int(c.bytes()) for c in self.int8_caches.values())

    def runtime_audit(self, cache: Any = None) -> dict[str, Any]:
        """Return verifiable runtime configuration, dispatch counts, and memory/cache audit."""
        kivi_info: dict[str, Any] = {
            "is_static_kivi": False,
            "zero_bf16_dual_retention": None,
            "mode": "bf16_static",
        }
        if cache is not None and getattr(cache, "is_static_kivi", False):
            zero_dual = True
            for lid in getattr(cache, "full_attention_layers", ()):
                layer = cache.get_kivi_layer(lid)
                if layer.keys is not None or layer.values is not None:
                    zero_dual = False
            kivi_info = {
                "is_static_kivi": True,
                "zero_bf16_dual_retention": zero_dual,
                "mode": getattr(cache, "mode_name", "kivi_static"),
                "memory_breakdown": (
                    cache.detailed_memory_breakdown()
                    if hasattr(cache, "detailed_memory_breakdown")
                    else {}
                ),
            }
        return {
            "backend_class": type(self).__name__,
            "applied_token_budget_per_layer": {
                str(k): int(v) for k, v in sorted(self.token_budget_per_layer.items())
            },
            "applied_candidate_budget_per_leader": {
                str(k): int(v) for k, v in sorted(self.candidate_budget_per_leader.items())
            },
            "mean_token_budget": round(
                sum(self.token_budget_per_layer.values()) / max(1, len(self.token_budget_per_layer)),
                2,
            ),
            "rerank_followers": list(self.rerank_followers),
            "leader_layers": list(self.leader_layers),
            "use_int8_indexer": bool(self.use_int8_indexer),
            "int8_leader_layers": sorted(int(k) for k in self.int8_caches.keys()),
            "bf16_leader_calls": int(self._audit_counts.get("bf16_leader_calls", 0)),
            "bf16_indexer_block_cache_layers": sorted(int(k) for k in getattr(self.indexer_cache, "_block_keys", {}).keys()),
            "bf16_indexer_block_cache_bytes": int(sum(t.numel() * t.element_size() for t in getattr(self.indexer_cache, "_block_keys", {}).values())),
            "bf16_indexer_dual_retention_int8_leaders": sorted(
                int(lid) for lid in self.int8_caches.keys() if int(lid) in getattr(self.indexer_cache, "_block_keys", {})
            ),
            "kivi_num_splits": int(getattr(self, "kivi_num_splits", 16)),
            "kivi_kernel_variant": str(getattr(self, "kivi_kernel_variant", "ref")),
            "topk_mode": str(getattr(self, "topk_mode", "torch")),
            "radix_topk_workspace_bytes": int(sum(w.allocated_bytes() for w in getattr(self, "_radix_workspaces", {}).values())),
            "temporal_reuse_by_layer": {
                str(k): st.telemetry_summary() for k, st in sorted(getattr(self, "_temporal_reuse_states", {}).items())
            },
            "l3_temporal_reuse": (
                self._l3_reuse_state.telemetry_summary() if getattr(self, "_l3_reuse_state", None) is not None else {"enabled": False}
            ),
            "strict_explicit_layer_budgets": bool(getattr(getattr(self, "candidate_buf", None), "strict_explicit_layer_budgets", False)),
            "inherited_follower_budgets": {
                str(k): int(v) for k, v in sorted(getattr(getattr(self, "candidate_buf", None), "inherited_follower_budgets", {}).items())
            },
            "bf16_num_splits": int(self.bf16_num_splits),
            "cache_dtype": str(self.dtype),
            "dispatch_counts": dict(self._audit_counts),
            "memory_bytes": {
                "indexer_bf16_cache_bytes": int(self.indexer_cache.allocated_bytes()),
                "indexer_int8_cache_bytes": int(self.int8_cache_bytes()),
                "kivi_splitk_workspace_bytes": int(self.kivi_workspace_bytes()),
                "bf16_splitk_workspace_bytes": int(self.bf16_workspace_bytes()),
            },
            "kivi_cache_audit": kivi_info,
        }

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        q = inputs.query
        k = inputs.key
        v = inputs.value
        lid = int(inputs.layer_idx)
        tq = int(q.shape[2])
        scaling = float(inputs.scaling)

        if tq > 1:
            self._audit_counts["prefill_calls"] += 1
            if lid in self.indexer_cache_layers:
                layer_idx_mod = self.indexer_bank.get_layer(lid); raw_k = layer_idx_mod.project_k_raw(inputs.hidden_states); prefill_blocks = self.indexer_cache.prefill_layer(
                    lid,
                    raw_k,
                    k_norm=layer_idx_mod.k_norm,
                    rope_theta=float(layer_idx_mod.config.rope_theta),
                    rotary_dim=int(layer_idx_mod.config.rotary_dim),
                    pre_pool_k_norm=bool(layer_idx_mod.config.pre_pool_k_norm),
                    rms_norm_eps=float(layer_idx_mod.config.rms_norm_eps),
                )
                if lid in self.int8_caches:
                    n_blks = tq // self.block_size
                    if n_blks > 0:
                        if self.indexer_cache.has_bf16_block_cache(lid):
                            k_prefill = self.indexer_cache.block_keys(lid)[0, 0, :n_blks]
                        else:
                            k_prefill = prefill_blocks[0, 0, :n_blks]
                        if k_prefill is None: raise RuntimeError("INT8 prefill blocks unavailable; refusing silent fallback")
                        self.int8_caches[lid].prefill_from_float(k_prefill)
            k_act = k[:, :, :tq, :]
            v_act = v[:, :, :tq, :]
            n_rep = int(q.shape[1]) // int(k_act.shape[1])
            if n_rep > 1:
                k_act = k_act.repeat_interleave(n_rep, dim=1)
                v_act = v_act.repeat_interleave(n_rep, dim=1)
            attn_out = F.scaled_dot_product_attention(
                q, k_act, v_act, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scaling
            )
            return AttentionOutput(output=attn_out, selected_positions=None, diagnostics={"attn_weights": None})

        q_pos = inputs.query_positions.reshape(1).to(torch.long)

        if self.enable_partial_graph:
            if kivi_cache is not None and getattr(kivi_cache, "is_static_kivi", False):
                self._audit_counts["silent_fallbacks"] += 1; raise RuntimeError("partial_graph does not support KIVI; refusing silent BF16/KIVI-drop fallback")
            if lid in self.int8_caches:
                self._audit_counts["silent_fallbacks"] += 1; raise RuntimeError("partial_graph + INT8 not supported; refusing silent BF16 path")
            slot = self._partial_slots[lid]
            if not torch.cuda.is_available() or not q.is_cuda:
                if not slot.fallback_to_eager:
                    slot.fallback_to_eager = True
                    slot.capture_error = "CUDA device unavailable for partial_graph capture"
            elif self._partial_warmup_rem[lid] > 0:
                self._partial_warmup_rem[lid] -= 1
            elif not slot.captured and not slot.fallback_to_eager:
                try:
                    slot.static_q = q.clone()
                    slot.static_h = inputs.hidden_states[:, :1, :].clone()
                    slot.static_q_pos = q_pos.clone()
                    slot.k_ptr = int(k.data_ptr())
                    slot.v_ptr = int(v.data_ptr())
                    g = torch.cuda.CUDAGraph()
                    stream = torch.cuda.Stream(device=q.device)
                    stream.wait_stream(torch.cuda.current_stream(q.device))
                    with torch.cuda.stream(stream):
                        _ = self._run_sparse_decode_body(
                            lid, slot.static_q, k, v, slot.static_h, slot.static_q_pos, scaling
                        )
                    torch.cuda.current_stream(q.device).wait_stream(stream)
                    with torch.cuda.graph(g, stream=stream):
                        slot.static_out = self._run_sparse_decode_body(
                            lid, slot.static_q, k, v, slot.static_h, slot.static_q_pos, scaling
                        )
                    slot.graph = g
                    slot.captured = True
                except Exception as exc:
                    slot.captured = False
                    slot.fallback_to_eager = True
                    slot.capture_error = f"{type(exc).__name__}: {exc}"

            if (
                slot.captured
                and slot.graph is not None
                and int(k.data_ptr()) == slot.k_ptr
                and int(v.data_ptr()) == slot.v_ptr
            ):
                assert (
                    slot.static_q is not None
                    and slot.static_h is not None
                    and slot.static_q_pos is not None
                    and slot.static_out is not None
                )
                slot.static_q.copy_(q)
                slot.static_h.copy_(inputs.hidden_states[:, :1, :])
                slot.static_q_pos.copy_(q_pos)
                slot.graph.replay()
                slot.replay_count += 1
                return AttentionOutput(
                    output=slot.static_out.clone(),
                    selected_positions=None,
                    diagnostics={"attn_weights": None},
                )

        out = self._run_sparse_decode_body(
            lid, q, k, v, inputs.hidden_states, q_pos, scaling, kivi_cache=inputs.kivi_cache
        )
        return AttentionOutput(output=out, selected_positions=None, diagnostics={"attn_weights": None})


class FullModelDecodeGraphRunner:
    """Captures and replays a whole-model single-token Decode step with strict audit."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        cache: StaticCache,
        cache_argument: str = "cache",
        device: torch.device,
    ) -> None:
        self.model = model
        self.cache = cache
        self.cache_argument = str(cache_argument)
        self.device = device

        self._graph: Any = None
        self._static_tok: torch.Tensor | None = None
        self._static_cp: torch.Tensor | None = None
        self._static_out_tok: torch.Tensor | None = None
        self.audit = GraphExecutionAudit(
            mode="full_model_graph",
            captured=False,
            fallback_to_eager=False,
            graph_replay_count=0,
            capture_error=None,
        )

    @torch.inference_mode()
    def capture(
        self,
        first_token: torch.Tensor,
        start_pos: int,
        *,
        warmup_steps: int = 2,
    ) -> GraphExecutionAudit:
        """Warm up and capture the full-model decode step into a single CUDA Graph."""
        if not torch.cuda.is_available() or self.device.type != "cuda":
            self.audit = GraphExecutionAudit(
                mode="full_model_graph",
                captured=False,
                fallback_to_eager=True,
                graph_replay_count=0,
                capture_error="CUDA device unavailable for torch.cuda.CUDAGraph capture",
            )
            return self.audit

        self._static_tok = first_token.to(device=self.device, dtype=torch.long).clone()
        self._static_cp = torch.tensor([int(start_pos)], device=self.device, dtype=torch.long)
        self._static_out_tok = torch.empty_like(self._static_tok)

        def _step() -> None:
            kwargs = {
                "input_ids": self._static_tok,
                "cache_position": self._static_cp,
                "use_cache": True,
                "logits_to_keep": 1,
                self.cache_argument: self.cache,
            }
            out = self.model(**kwargs)
            self._static_out_tok.copy_(out.logits[:, -1, :].argmax(dim=-1, keepdim=True))
            self._static_tok.copy_(self._static_out_tok)
            self._static_cp.add_(1)

        try:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(max(1, int(warmup_steps))):
                    _step()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                _step()
            self._graph = g
            self.audit = GraphExecutionAudit(
                mode="full_model_graph",
                captured=True,
                fallback_to_eager=False,
                graph_replay_count=0,
                capture_error=None,
            )
        except Exception as exc:
            self._graph = None
            self.audit = GraphExecutionAudit(
                mode="full_model_graph",
                captured=False,
                fallback_to_eager=True,
                graph_replay_count=0,
                capture_error=f"{type(exc).__name__}: {exc}",
            )
        return self.audit

    @torch.inference_mode()
    def replay(self) -> torch.Tensor:
        if not self.audit.captured or self._graph is None or self._static_out_tok is None:
            raise RuntimeError(
                f"Cannot replay uncaptured CUDA Graph (capture_error={self.audit.capture_error!r})"
            )
        self._graph.replay()
        self.audit.graph_replay_count += 1
        return self._static_out_tok
