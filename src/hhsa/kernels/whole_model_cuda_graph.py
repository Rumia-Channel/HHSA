"""Request W Phase D1 — True Whole-Model Static CUDA Graph Autoregressive Decode Runner.

Captures and replays the ENTIRE multi-layer host LLM (`Gemma4Unified`, `Qwen3.5`, `Qwen3`, `Gemma4 E2B/26B MoE`,
`LFM2.5 MoE`) across consecutive autoregressive decode steps WITHOUT freezing:
  - Python `tk` sequence length
  - Absolute `position_ids` / `cache_position`
  - Active block count (`self_blk = device_pos // r`)
  - Sliding-window circular ring offsets (`slot = device_pos % W`)
  - KIVI quantization group flush threshold (`quant_len_buf`)

Provides BOTH:
  1. `WholeModelHHSAStaticGraphRunner` (Universal HHSA whole-model CUDA Graph)
  2. `WholeModelDenseStaticGraphRunner` (Graph-compatible Native Optimized Dense control under equivalent conditions!)

Strictly fail-explicit: if CUDA Graph capture fails on a host model, records the exact capture error and
refuses silent eager fallback when `require_cuda_graph=True`!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend


@dataclass
class WholeModelGraphStatus:
    captured: bool
    mode: str
    bucket_max_blocks: int
    start_pos: int
    capture_error: str | None
    device_type: str


class WholeModelHHSAStaticGraphRunner:
    """True Whole-Model Autoregressive CUDA Graph Runner for Universal HHSA.

    All mutable decode state lives in fixed-address GPU buffers updated IN-PLACE during every replay:
      - `static_input_ids`: `[1, 1]` int64 token ID copied before each replay (or updated via device argmax!)
      - `static_pos_ids`: `[1, 1]` int64 absolute RoPE position incremented IN-PLACE (`add_(1)`) on GPU
      - `static_cache_pos`: `[1]` int64 cache write position incremented IN-PLACE (`add_(1)`) on GPU
      - `bridge.graph_capture_device_pos`: points directly to `static_cache_pos` (sliding ring `pos % W` live on GPU!)
      - `backend.graph_decode_active = True`, `backend.graph_device_pos = static_cache_pos`
      - `KiviSharedProjectionKVCache.total_len_buf` & `quant_len_buf` updated branchlessly on GPU
      - `UniversalIncrementalBlockIndexerCache` device counters updated branchlessly on GPU
    """

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        profile: ArchitectureProfile,
        backend: UniversalSparseAttentionBackend,
        bridge: UniversalHFCacheBridge,
        start_pos: int,
        bucket_max_blocks: int,
        device: torch.device | str,
    ) -> None:
        self.model = model
        self.profile = profile
        self.backend = backend
        self.bridge = bridge
        self.device = torch.device(device)
        self.start_pos = int(start_pos)
        self.bucket_max_blocks = int(bucket_max_blocks)
        self.carg = profile.cache_argument_name

        # Fixed-address static decode buffers (NEVER reallocated across replays!)
        self.static_input_ids = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.full((1, 1), self.start_pos, device=self.device, dtype=torch.long)
        self.static_cache_pos = torch.full((1,), self.start_pos, device=self.device, dtype=torch.long)
        self.static_logits: torch.Tensor | None = None
        self.static_next_token = torch.zeros((1, 1), device=self.device, dtype=torch.long)

        self.graph: Any = None
        self.graph_phase1: Any = None
        self.mtsa_period: int = max(1, int(getattr(backend, "mtsa_period", 1)))
        self._mtsa_phase1_replays: int = 0
        self.captured: bool = False
        self.capture_error: str | None = None
        self._steps_replayed: int = 0

    def _activate_graph_hooks(self) -> None:
        self.bridge.graph_capture_device_pos = self.static_cache_pos
        self.backend.graph_decode_active = True
        self.backend.graph_device_pos = self.static_cache_pos
        self.backend.graph_bucket_max_blocks = self.bucket_max_blocks
        for ic in self.backend._inc_indexer_caches.values():
            ic.sync_device_counters_from_host()

    def _deactivate_graph_hooks(self) -> None:
        self.bridge.graph_capture_device_pos = None
        self.backend.graph_decode_active = False
        self.backend.graph_device_pos = None
        for ic in self.backend._inc_indexer_caches.values():
            ic.sync_host_counters_from_device()
        # Sync host lengths on static cache after leaving graph mode
        sc = self.bridge.static_cache
        final_len = int(self.static_cache_pos.item())
        for lid, spec in sc.specs.items():
            if spec.kind == "cross_layer_shared_kv":
                continue
            st = sc._storage[lid]
            if spec.kind == "shared_projection_kv" and hasattr(st, "sync_host_lengths"):
                t_len, _q_len = st.sync_host_lengths()
                sc._seq_len_by_layer[lid] = t_len
            elif spec.kind == "sliding_window_kv":
                sc._seq_len_by_layer[lid] = final_len

    def _single_graph_step(self) -> torch.Tensor:
        out = self.model(
            input_ids=self.static_input_ids,
            position_ids=self.static_pos_ids,
            cache_position=self.static_cache_pos,
            use_cache=True,
            **{self.carg: self.bridge},
        )
        logits = out.logits
        # Advance device-side positions IN-PLACE inside the graph so every replay moves forward by +1!
        self.static_pos_ids.add_(1)
        self.static_cache_pos.add_(1)
        torch.argmax(logits[:, -1, :], dim=-1, keepdim=True, out=self.static_next_token)
        return logits

    def reset_position_buffers(self, pos: int) -> None:
        """Reset device-side position counters IN-PLACE (after restoring prefill snapshot!)."""
        self.start_pos = int(pos)
        self.static_pos_ids.fill_(self.start_pos)
        self.static_cache_pos.fill_(self.start_pos)
        self._steps_replayed = 0
        for ic in self.backend._inc_indexer_caches.values():
            ic.sync_device_counters_from_host()

    def capture(
        self,
        *,
        sample_token_id: int = 1,
        prefill_bridge_snap: dict[str, Any],
        prefill_indexer_snaps: dict[Any, dict[str, Any]],
        warmup_iters: int = 2,
        raise_on_failure: bool = False,
    ) -> WholeModelGraphStatus:
        """Capture the whole-model single-token decode graph, restoring exact prefill state afterward!"""
        self._activate_graph_hooks()
        self.static_input_ids.fill_(int(sample_token_id))
        self.reset_position_buffers(self.start_pos)

        def _restore_all() -> None:
            self.bridge.restore_bounded_state(prefill_bridge_snap)
            for rid, isnap in prefill_indexer_snaps.items():
                if rid in self.backend._inc_indexer_caches:
                    self.backend._inc_indexer_caches[rid].restore_bounded_state(isnap)
            self.reset_position_buffers(self.start_pos)

        if self.device.type != "cuda":
            # CPU contract execution: executes the exact device-side branchless graph step path!
            with torch.no_grad():
                lg = self._single_graph_step()
            self.static_logits = lg.detach().clone()
            _restore_all()
            self.captured = False
            self.capture_error = "CPU_DEVICE_NO_CUDA_GRAPH"
            return WholeModelGraphStatus(False, "cpu_graph_contract", self.bucket_max_blocks, self.start_pos, self.capture_error, "cpu")

        try:
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(max(1, int(warmup_iters))):
                    _ = self._single_graph_step()
                    _restore_all()
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)

            # Request AM Track D: Phase-0 full-refresh graph + optional Phase-1 MTSA reuse graph sharing SAME pool (`0 MiB` extra)!
            self.backend.mtsa_active_skip_layers = set()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                self.static_logits = self._single_graph_step()
            self.graph = g
            # If MTSA reuse layers are configured (`mtsa_period >= 2`), capture Phase-1 reuse graph sharing `g.pool()`!
            skip_p1 = set(getattr(self.backend, "mtsa_phase1_skip_layers", set()) or set())
            self.mtsa_period = max(1, int(getattr(self.backend, "mtsa_period", 1)))
            if skip_p1 and self.mtsa_period >= 2:
                self.backend.mtsa_active_skip_layers = skip_p1
                # Warmup Phase-1 path once on live side stream before capture
                with torch.cuda.stream(s), torch.no_grad():
                    _ = self._single_graph_step()
                torch.cuda.current_stream(self.device).wait_stream(s)
                torch.cuda.synchronize(self.device)
                g1 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g1, pool=g.pool()), torch.no_grad():
                    lg1 = self._single_graph_step()
                    assert self.static_logits is not None
                    self.static_logits.copy_(lg1)
                self.graph_phase1 = g1
                self.backend.mtsa_active_skip_layers = set()
            else:
                self.graph_phase1 = None
            # Graph capture executes once during recording; restore exact prefill state cleanly!
            _restore_all()
            self.captured = True
            self.capture_error = None
            return WholeModelGraphStatus(True, "whole_model_cuda_graph", self.bucket_max_blocks, self.start_pos, None, "cuda")
        except Exception as exc:
            _restore_all()
            self.captured = False
            self.capture_error = f"{type(exc).__name__}: {exc}"
            if raise_on_failure:
                raise
            return WholeModelGraphStatus(False, "capture_failed", self.bucket_max_blocks, self.start_pos, self.capture_error, "cuda")

    def step(self, token_id_tensor: torch.Tensor | None = None, *, require_cuda_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute ONE autoregressive decode step (replaying captured CUDA Graph on CUDA!).

        If `token_id_tensor` is None, feeds the previous step's device-side greedy `static_next_token`
        directly (ZERO host round-trip!). Returns `(logits [1, 1, V], next_token [1, 1])`.
        """
        if token_id_tensor is not None:
            self.static_input_ids.copy_(token_id_tensor)
        else:
            self.static_input_ids.copy_(self.static_next_token)

        if self.device.type == "cuda":
            if not (self.captured and self.graph is not None):
                if require_cuda_graph:
                    raise RuntimeError(f"FAIL-CLOSED Phase D1: Whole-model CUDA Graph not captured ({self.capture_error}); silent eager fallback forbidden!")
            if self.graph_phase1 is not None and self.mtsa_period >= 2 and (self._steps_replayed % self.mtsa_period) != 0:
                self.graph_phase1.replay()
                self._mtsa_phase1_replays += 1
            else:
                self.graph.replay()
            self._steps_replayed += 1
            assert self.static_logits is not None
            return self.static_logits, self.static_next_token

        # CPU graph-contract step (executes identical Phase-0 / Phase-1 MTSA schedule!)
        skip_p1 = set(getattr(self.backend, "mtsa_phase1_skip_layers", set()) or set())
        use_p1 = bool(skip_p1 and self.mtsa_period >= 2 and (self._steps_replayed % self.mtsa_period) != 0)
        self.backend.mtsa_active_skip_layers = skip_p1 if use_p1 else set()
        if use_p1:
            self._mtsa_phase1_replays += 1
        with torch.no_grad():
            lg = self._single_graph_step()
        self.backend.mtsa_active_skip_layers = set()
        assert self.static_logits is not None
        self.static_logits.copy_(lg)
        self._steps_replayed += 1
        return self.static_logits, self.static_next_token

    def close(self) -> None:
        self._deactivate_graph_hooks()


class WholeModelDenseStaticGraphRunner:
    """Graph-compatible Native Optimized Dense control under equivalent whole-model CUDA Graph conditions."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        profile: ArchitectureProfile,
        static_hf_cache: Any,
        start_pos: int,
        device: torch.device | str,
    ) -> None:
        self.model = model
        self.profile = profile
        self.cache = static_hf_cache
        self.device = torch.device(device)
        self.start_pos = int(start_pos)
        self.carg = profile.cache_argument_name
        self.static_input_ids = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.full((1, 1), self.start_pos, device=self.device, dtype=torch.long)
        self.static_cache_pos = torch.full((1,), self.start_pos, device=self.device, dtype=torch.long)
        self.static_logits: torch.Tensor | None = None
        self.static_next_token = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.graph: Any = None
        self.captured: bool = False
        self.capture_error: str | None = None

    def _step_fn(self) -> torch.Tensor:
        out = self.model(
            input_ids=self.static_input_ids,
            position_ids=self.static_pos_ids,
            cache_position=self.static_cache_pos,
            use_cache=True,
            **{self.carg: self.cache},
        )
        logits = out.logits
        self.static_pos_ids.add_(1)
        self.static_cache_pos.add_(1)
        torch.argmax(logits[:, -1, :], dim=-1, keepdim=True, out=self.static_next_token)
        return logits

    def capture(self, *, sample_token_id: int = 1, warmup_iters: int = 2, restore_fn: Any = None) -> WholeModelGraphStatus:
        self.static_input_ids.fill_(int(sample_token_id))
        self.static_pos_ids.fill_(self.start_pos)
        self.static_cache_pos.fill_(self.start_pos)
        if self.device.type != "cuda":
            with torch.no_grad():
                self.static_logits = self._step_fn().detach().clone()
            if restore_fn is not None:
                restore_fn()
            self.static_pos_ids.fill_(self.start_pos)
            self.static_cache_pos.fill_(self.start_pos)
            return WholeModelGraphStatus(False, "cpu_dense_contract", 0, self.start_pos, "CPU_DEVICE_NO_CUDA_GRAPH", "cpu")
        try:
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(max(1, int(warmup_iters))):
                    _ = self._step_fn()
                    if restore_fn is not None:
                        restore_fn()
                    self.static_pos_ids.fill_(self.start_pos)
                    self.static_cache_pos.fill_(self.start_pos)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                self.static_logits = self._step_fn()
            if restore_fn is not None:
                restore_fn()
            self.static_pos_ids.fill_(self.start_pos)
            self.static_cache_pos.fill_(self.start_pos)
            self.graph = g
            self.captured = True
            self.capture_error = None
            return WholeModelGraphStatus(True, "whole_model_dense_cuda_graph", 0, self.start_pos, None, "cuda")
        except Exception as exc:
            if restore_fn is not None:
                restore_fn()
            self.captured = False
            self.capture_error = f"{type(exc).__name__}: {exc}"
            return WholeModelGraphStatus(False, "dense_capture_failed", 0, self.start_pos, self.capture_error, "cuda")

    def step(self, token_id_tensor: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if token_id_tensor is not None:
            self.static_input_ids.copy_(token_id_tensor)
        else:
            self.static_input_ids.copy_(self.static_next_token)
        if self.device.type == "cuda" and self.captured and self.graph is not None:
            self.graph.replay()
            assert self.static_logits is not None
            return self.static_logits, self.static_next_token
        with torch.no_grad():
            lg = self._step_fn()
        assert self.static_logits is not None
        self.static_logits.copy_(lg)
        return self.static_logits, self.static_next_token
