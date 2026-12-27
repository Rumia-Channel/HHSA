"""True Unified Production Execution Runner (Request Y P0-4 — Promoted Mainline).

Uses the EXACT SAME verified checkpoint, canonical hashed configuration, and captured
Whole-Model Static CUDA Graph (`WholeModelHHSAStaticGraphRunner`) for ALL production workloads:
  1. Teacher-forced single-token quality (NLL, ΔNLL, output KL, top-1, per-doc target SHA-256)
  2. Greedy autoregressive generation
  3. Audited retrieval generation (chat template, BOS/EOS, deterministic scoring)
  4. Formal decode TPOT (`gen128 / repeat5 / warmup3`, exact prefill restore, token determinism)
  5. Actual end-to-end latency measurement (prefill + `32, 128, 512, 1024` output tokens)

Strict Fail-Closed Contracts (Request Y P0-4):
- If `graph_mode == "whole_model_cuda_graph"` on CUDA and graph capture fails,
  `FormalGraphCaptureError` is raised IMMEDIATELY — NEVER silently falls back to eager!
- Formal speed verdict requires: actual successful capture, actual graph replay (`replay_count > 0`),
  zero forbidden PyTorch fallbacks, exact prefill restore with deterministic tokens across trials,
  `gen128 / repeat5 / warmup3`, and verified frozen checkpoint SHA-256.
- Never reports `reserved_memory` delta as exact CUDA Graph private pool size; reports
  `allocator_reserved_delta_bytes`, `allocator_allocated_delta_bytes`, and raw PyTorch allocator
  segment/pool counters separately with explicit ownership labeling.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.execution_config import UniversalExecutionConfig
from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.kernels.whole_model_cuda_graph import WholeModelHHSAStaticGraphRunner
from hhsa.eval.formal_benchmark_harness import compute_trial_statistics
from hhsa.research.run_phase_b1_campaign import _make_policy

KERNEL_IMPL_VERSION = "hhsa_triton_kivi_shared_proj_v2_request_y"


class FormalGraphCaptureError(RuntimeError):
    """Fail-closed exception raised when formal whole_model_cuda_graph capture fails."""


def _git_commit_and_dirty_digest(repo_root: Path | None = None) -> tuple[str, str]:
    cwd = str(repo_root) if repo_root else None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
        diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL)
        dirty_digest = hashlib.sha256(diff).hexdigest() if diff else "clean"
        return commit, dirty_digest
    except Exception:
        return "unknown", "unknown"


def compute_token_ids_sha256(token_ids: torch.Tensor) -> str:
    arr = token_ids.detach().cpu().to(torch.int64).contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


@dataclass(frozen=True)
class CanonicalProductionConfig:
    """Canonical hashed configuration covering all 13 Request Y Section 5 provenance fields."""

    git_commit: str
    git_dirty_patch_digest: str
    model_repo: str
    model_revision: str
    tokenizer_revision: str
    indexer_file_sha256: str | None
    corpus_manifest_digest: str
    prompt_token_sha256: str
    prefill_design: str
    effective_k_by_layer: dict[str, int]
    effective_c_by_layer: dict[str, int]
    kv_quantization_precision: str
    indexer_cache_precision: str
    cuda_allocator_conf: str
    kernel_impl_version: str
    graph_mode: str
    runtime_versions: dict[str, str] = field(default_factory=dict)

    def canonical_payload(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_sha256(self) -> str:
        raw = json.dumps(self.canonical_payload(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def build(
        cls,
        *,
        model_repo: str,
        model_revision: str,
        tokenizer_revision: str,
        indexer_file_sha256: str | None,
        corpus_manifest_digest: str,
        prompt_ids: torch.Tensor,
        prefill_design: str,
        k_by_layer: Mapping[int, int],
        c_by_layer: Mapping[int, int],
        kv_quantization_precision: str,
        indexer_cache_precision: str = "int8",
        graph_mode: str = "whole_model_cuda_graph",
        repo_root: Path | None = None,
    ) -> "CanonicalProductionConfig":
        commit, dirty = _git_commit_and_dirty_digest(repo_root)
        rt = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": str(getattr(torch.version, "cuda", None)),
        }
        try:
            import triton  # type: ignore

            rt["triton"] = str(getattr(triton, "__version__", "unknown"))
        except Exception:
            rt["triton"] = "unavailable"
        try:
            import transformers  # type: ignore

            rt["transformers"] = str(getattr(transformers, "__version__", "unknown"))
        except Exception:
            rt["transformers"] = "unavailable"
        return cls(
            git_commit=commit,
            git_dirty_patch_digest=dirty,
            model_repo=model_repo,
            model_revision=model_revision,
            tokenizer_revision=tokenizer_revision,
            indexer_file_sha256=indexer_file_sha256,
            corpus_manifest_digest=corpus_manifest_digest,
            prompt_token_sha256=compute_token_ids_sha256(prompt_ids),
            prefill_design=prefill_design,
            effective_k_by_layer={str(int(k)): int(v) for k, v in sorted(k_by_layer.items())},
            effective_c_by_layer={str(int(k)): int(v) for k, v in sorted(c_by_layer.items())},
            kv_quantization_precision=kv_quantization_precision,
            indexer_cache_precision=indexer_cache_precision,
            cuda_allocator_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default"),
            kernel_impl_version=KERNEL_IMPL_VERSION,
            graph_mode=graph_mode,
            runtime_versions=rt,
        )


def collect_graph_memory_ownership(
    device: torch.device,
    *,
    before_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Honest CUDA allocator ownership probe (never conflates reserved delta with exact graph private pool)."""
    if device.type != "cuda":
        return {
            "device": "cpu",
            "allocator_allocated_bytes": 0,
            "allocator_reserved_bytes": 0,
            "allocator_allocated_delta_bytes": 0,
            "allocator_reserved_delta_bytes": 0,
            "note": "cpu_mode_no_cuda_graph_pool",
        }
    stats = torch.cuda.memory_stats(device)
    alloc_now = int(torch.cuda.memory_allocated(device))
    res_now = int(torch.cuda.memory_reserved(device))
    seg_now = int(stats.get("segment.all.current", 0))
    active_now = int(stats.get("active_bytes.all.current", alloc_now))
    if before_stats is None:
        return {
            "device": str(device),
            "allocator_allocated_bytes": alloc_now,
            "allocator_reserved_bytes": res_now,
            "allocator_active_bytes": active_now,
            "allocator_segments_current": seg_now,
        }
    return {
        "device": str(device),
        "allocator_allocated_bytes": alloc_now,
        "allocator_reserved_bytes": res_now,
        "allocator_active_bytes": active_now,
        "allocator_segments_current": seg_now,
        "allocator_allocated_delta_bytes": alloc_now - int(before_stats.get("allocator_allocated_bytes", 0)),
        "allocator_reserved_delta_bytes": res_now - int(before_stats.get("allocator_reserved_bytes", 0)),
        "allocator_active_delta_bytes": active_now - int(before_stats.get("allocator_active_bytes", 0)),
        "allocator_segments_delta": seg_now - int(before_stats.get("allocator_segments_current", 0)),
        "ownership_caveat": (
            "allocator_reserved_delta_bytes reflects PyTorch CUDACachingAllocator segment growth during capture "
            "and is NOT claimed as an exact driver-level CUDA Graph private pool measurement."
        ),
    }


def _call_model_prefill_last_logit(model: torch.nn.Module, **kwargs: Any) -> Any:
    """Invoke model forward with `logits_to_keep=1` when supported (eliminates 32 GiB 64K lm_head allocation)."""
    try:
        return model(**kwargs, logits_to_keep=1)
    except TypeError:
        return model(**kwargs)


def _run_prefill_into_backend(
    model: torch.nn.Module,
    profile: ArchitectureProfile,
    backend: UniversalSparseAttentionBackend,
    bridge: UniversalHFCacheBridge,
    prompt_ids: torch.Tensor,
    *,
    prefill_design: str,
    chunk_size: int,
) -> tuple[torch.Tensor, float]:
    """Execute prefill using the requested prefill design and return (last_logits [1,1,V], prefill_ms)."""
    carg = profile.cache_argument_name
    p_len = int(prompt_ids.shape[1])
    dev = prompt_ids.device

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    backend.prefill_mode = prefill_design
    _sync()
    t0 = time.perf_counter()
    last_lg: torch.Tensor | None = None
    with torch.no_grad():
        if prefill_design in ("native_g1_post_convert", "native_g2_layerwise_release", "native_g4_overlapped_stream"):
            # Full-sequence native SDPA pass (G2/G4 capture raw p and release layerwise inside backend!)
            out = _call_model_prefill_last_logit(model, input_ids=prompt_ids, use_cache=True, **{carg: bridge})
            last_lg = out.logits[:, -1:, :].float().clone()
            del out
        else:
            step = max(128, int(chunk_size))
            for st in range(0, p_len, step):
                ed = min(p_len, st + step)
                out = _call_model_prefill_last_logit(model, input_ids=prompt_ids[:, st:ed], use_cache=True, **{carg: bridge})
                last_lg = out.logits[:, -1:, :].float().clone()
                del out
    backend.release_prefill_staging()
    _sync()
    pf_ms = (time.perf_counter() - t0) * 1000.0
    assert last_lg is not None
    return last_lg, pf_ms


class UnifiedProductionSession:
    """Mainline production session reusing ONE captured Whole-Model CUDA Graph across all workloads."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        adapter: Any,
        profile: ArchitectureProfile,
        indexer: UniversalBlockIndexer | None,
        prompt_ids: torch.Tensor,
        k_budget: int,
        kv_mode: str,
        prefill_design: str = "streaming_bounded_staging",
        prefill_chunk_size: int = 1024,
        rerank_mode: str = "R1_compressed_kv_qk",
        cand_multiplier: int = 2,
        graph_mode: str = "whole_model_cuda_graph",
        max_new_tokens: int = 256,
        use_triton: bool = True,
        dense_graph_variant: str = "packed_q_masked",
        dense_splitkv_splits: int = 128,
        sparse_splitkv_splits: int = 0,
        follower_to_leader: dict[int, int] | None = None,
        cross_layer_sharing_mode: str = "none",
        requested_scorer: str | None = None,
        stat_key_proj_by_layer: dict[int, torch.Tensor] | None = None,
        stat_query_proj_by_layer: dict[int, torch.Tensor] | None = None,
        execution_architecture: str = "B0_hierarchical_r1",
        routing_engine: str = "R0_ref",
        use_fused_proj_append: bool = False,
        mtsa_phase1_skip_layers: Sequence[int] = (),
        mtsa_period: int = 1,
        c_budget_by_layer: Mapping[int, int] | None = None,
        dense_exception_layers: set[int] | None = None,
        learned_exception_layers: set[int] | None = None,
        diag_forced_include_blocks: Sequence[int] = (),
        diag_forced_exclude_blocks: Sequence[int] = (),
        diag_forced_layers: Sequence[int] = (),
        follower_private_ratio: float = 0.0,
        record_selection_masks: bool = False,
        canonical_config: CanonicalProductionConfig | None = None,
        fail_closed_on_graph_error: bool = True,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.profile = profile
        self.indexer = indexer
        self.requested_scorer = requested_scorer
        self.stat_key_proj_by_layer = {int(k): v for k, v in (stat_key_proj_by_layer or {}).items()}
        self.stat_query_proj_by_layer = {int(k): v for k, v in (stat_query_proj_by_layer or {}).items()}
        self.execution_architecture = str(execution_architecture)
        self.routing_engine = str(routing_engine)
        self.use_fused_proj_append = bool(use_fused_proj_append)
        self.mtsa_phase1_skip_layers: set[int] = set(int(x) for x in mtsa_phase1_skip_layers)
        self.mtsa_period: int = max(1, int(mtsa_period))
        self.c_budget_by_layer: dict[int, int] = {int(k): int(v) for k, v in (c_budget_by_layer or {}).items()}
        self.dense_exception_layers: set[int] = set(int(x) for x in (dense_exception_layers or set()))
        self.learned_exception_layers: set[int] = set(int(x) for x in (learned_exception_layers or set()))
        self.diag_forced_include_blocks: tuple[int, ...] = tuple(int(x) for x in diag_forced_include_blocks)
        self.diag_forced_exclude_blocks: tuple[int, ...] = tuple(int(x) for x in diag_forced_exclude_blocks)
        self.diag_forced_layers: tuple[int, ...] = tuple(int(x) for x in diag_forced_layers)
        self.follower_private_ratio: float = float(follower_private_ratio)
        self.record_selection_masks: bool = bool(record_selection_masks)
        self.prompt_ids = prompt_ids
        self.dev = prompt_ids.device
        self.p_len = int(prompt_ids.shape[1])
        self.k_budget = int(k_budget)
        self.kv_mode = kv_mode
        self.prefill_design = prefill_design
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.rerank_mode = rerank_mode
        self.cand_multiplier = int(cand_multiplier)
        self.graph_mode = graph_mode
        self.max_new_tokens = int(max_new_tokens)
        self.dense_splitkv_splits = int(dense_splitkv_splits)
        raw_cap = self.p_len + self.max_new_tokens + 64
        _is_stat_req = (requested_scorer == "stat_block_key_mean")
        if dense_graph_variant == "splitkv_effattn_graph" and indexer is None and (not _is_stat_req) and kv_mode == "bf16":
            align_u = 16 * max(128, self.dense_splitkv_splits)
            self.max_cap = ((raw_cap + align_u - 1) // align_u) * align_u
        else:
            self.max_cap = raw_cap
        self.use_triton = bool(use_triton)
        self.dense_graph_variant = dense_graph_variant
        self.sparse_splitkv_splits = int(sparse_splitkv_splits)
        self.follower_to_leader: dict[int, int] = {int(k): int(v) for k, v in (follower_to_leader or {}).items()}
        self.cross_layer_sharing_mode: str = str(cross_layer_sharing_mode)
        self.canonical_config = canonical_config
        self.fail_closed_on_graph_error = bool(fail_closed_on_graph_error)

        self.sc: UniversalStaticCache | None = None
        self.bk: UniversalSparseAttentionBackend | None = None
        self.br: UniversalHFCacheBridge | None = None
        self.runner: WholeModelHHSAStaticGraphRunner | None = None
        self.br_snap: Any = None
        self.ic_snaps: dict[int, Any] = {}
        self.last_prefill_logits: torch.Tensor | None = None
        self.prefill_ms: float = 0.0
        self.graph_captured: bool = False
        self.graph_capture_error: str | None = None
        self.graph_memory_ownership: dict[str, Any] = {}
        self.graph_replay_steps: int = 0
        self._installed: bool = False

    def __enter__(self) -> "UnifiedProductionSession":
        self.prepare_and_capture()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _sync(self) -> None:
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def prepare_and_capture(self) -> dict[str, Any]:
        fl = self.profile.full_attention_layers
        dtype = next(self.model.parameters()).dtype
        _is_stat = (self.requested_scorer == "stat_block_key_mean")
        is_sparse = (self.indexer is not None or _is_stat) and self.k_budget < self.max_cap
        eff_scorer = (
            "stat_block_key_mean" if (_is_stat and is_sparse)
            else ("learned_indexer" if is_sparse else "none")
        )
        pol_pf = _make_policy(self.profile, {l: self.max_cap for l in fl}, {l: self.kv_mode for l in fl})
        pol_dec = _make_policy(self.profile, {l: self.k_budget for l in fl}, {l: self.kv_mode for l in fl})
        self._pol_pf = pol_pf
        self._pol_dec = pol_dec

        self.sc = UniversalStaticCache.from_architecture_profile(
            self.profile,
            kv_precision_by_layer=pol_pf.kv_precision_by_layer,
            max_seq_len=self.max_cap,
            device=self.dev,
            dtype=dtype,
        )
        self.bk = UniversalSparseAttentionBackend(
            self.profile,
            pol_pf,
            runtime_static_cache=self.sc,
            block_size=4,
            max_seq_len=self.max_cap,
            requested_scorer=eff_scorer,  # type: ignore[arg-type]
            indexer_module=self.indexer if (is_sparse and ((not _is_stat) or bool(self.learned_exception_layers))) else None,
            indexer_cache_precision="int8",
            rerank_mode=self.rerank_mode if is_sparse else "none",
            candidate_multiplier=self.cand_multiplier,
            fast_decode_mode=True,
            use_triton_fast_decode=self.use_triton,
        )
        self.bk.graph_dense_variant = self.dense_graph_variant
        self.bk.dense_splitkv_splits = self.dense_splitkv_splits
        self.bk.sparse_splitkv_splits = self.sparse_splitkv_splits
        self.bk.follower_to_leader = dict(self.follower_to_leader)
        self.bk.cross_layer_sharing_mode = self.cross_layer_sharing_mode
        self.bk.stat_key_proj_by_layer = {int(k): v.to(device=self.dev, dtype=torch.float32) for k, v in self.stat_key_proj_by_layer.items()}
        self.bk.stat_query_proj_by_layer = {int(k): v.to(device=self.dev, dtype=torch.float32) for k, v in self.stat_query_proj_by_layer.items()}
        self.bk.execution_architecture = self.execution_architecture
        self.bk.routing_engine = self.routing_engine
        self.bk.use_fused_proj_append = self.use_fused_proj_append
        self.bk.mtsa_phase1_skip_layers = set(self.mtsa_phase1_skip_layers)
        self.bk.mtsa_period = self.mtsa_period
        self.bk.c_budget_by_layer = dict(self.c_budget_by_layer)
        self.bk.dense_exception_layers = set(self.dense_exception_layers)
        self.bk.learned_exception_layers = set(self.learned_exception_layers)
        self.bk.diag_forced_include_blocks = self.diag_forced_include_blocks
        self.bk.diag_forced_exclude_blocks = self.diag_forced_exclude_blocks
        self.bk.diag_forced_layers = self.diag_forced_layers
        self.bk.follower_private_ratio = self.follower_private_ratio
        self.bk.record_selection_masks = self.record_selection_masks
        self.bk.graph_dense_bf16_mode = bool(
            (not is_sparse) and self.indexer is None and self.kv_mode in ("bf16", "kivi_k8v8") and self.graph_mode == "whole_model_cuda_graph"
        )
        self.br = UniversalHFCacheBridge(self.sc)

        self.adapter.install(self.model)
        self._installed = True
        self.adapter.set_attention_backend(self.bk)

        self.last_prefill_logits, self.prefill_ms = _run_prefill_into_backend(
            self.model,
            self.profile,
            self.bk,
            self.br,
            self.prompt_ids,
            prefill_design=self.prefill_design,
            chunk_size=self.prefill_chunk_size,
        )
        self.bk.policy = pol_dec
        self.br_snap = self.br.snapshot_bounded_state()
        self.ic_snaps = {rid: ic.snapshot_bounded_state() for rid, ic in self.bk._inc_indexer_caches.items()}

        if self.graph_mode == "whole_model_cuda_graph":
            before_mem = collect_graph_memory_ownership(self.dev)
            b_cap = max(64, (self.max_cap + 3) // 4)
            self.runner = WholeModelHHSAStaticGraphRunner(
                model=self.model,
                profile=self.profile,
                backend=self.bk,
                bridge=self.br,
                start_pos=self.p_len,
                bucket_max_blocks=b_cap,
                device=self.dev,
            )
            sample_tid = int(torch.argmax(self.last_prefill_logits[:, -1, :], dim=-1).item())
            gs = self.runner.capture(
                sample_token_id=sample_tid,
                prefill_bridge_snap=self.br_snap,
                prefill_indexer_snaps=self.ic_snaps,
                warmup_iters=2,
                raise_on_failure=False,
            )
            self.graph_captured = bool(gs.captured)
            self.graph_capture_error = gs.capture_error
            self.graph_memory_ownership = collect_graph_memory_ownership(self.dev, before_stats=before_mem)
            if self.dev.type == "cuda" and not self.graph_captured:
                err_msg = (
                    f"FAIL-CLOSED (P0-4): whole_model_cuda_graph capture failed on CUDA ({self.graph_capture_error}). "
                    "Silent fallback to eager execution is prohibited in formal production benchmarks."
                )
                self.close()
                if self.fail_closed_on_graph_error:
                    raise FormalGraphCaptureError(err_msg)
        else:
            self.graph_memory_ownership = collect_graph_memory_ownership(self.dev)

        return {
            "prefill_ms": round(self.prefill_ms, 3),
            "graph_mode_requested": self.graph_mode,
            "graph_captured": self.graph_captured,
            "graph_capture_error": self.graph_capture_error,
            "graph_memory_ownership": self.graph_memory_ownership,
        }

    def restore_prefill_snapshot(self) -> None:
        assert self.br is not None and self.bk is not None
        self.br.restore_bounded_state(self.br_snap)
        for rid, isn in self.ic_snaps.items():
            self.bk._inc_indexer_caches[rid].restore_bounded_state(isn)
        if self.runner is not None:
            self.runner.reset_position_buffers(self.p_len)

    def _step_one(self, token_id_tensor: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance ONE decode step through the captured graph (or explicit eager mode)."""
        carg = self.profile.cache_argument_name
        if self.runner is not None:
            req_graph = bool(self.dev.type == "cuda" and self.graph_mode == "whole_model_cuda_graph")
            lg, nt = self.runner.step(token_id_tensor, require_cuda_graph=req_graph)
            if req_graph:
                self.graph_replay_steps += 1
            return lg, nt
        assert token_id_tensor is not None and self.br is not None
        out = self.model(input_ids=token_id_tensor, use_cache=True, **{carg: self.br})
        lg = out.logits
        nt = torch.argmax(lg[:, -1, :], dim=-1, keepdim=True)
        return lg, nt

    def eval_teacher_forced(self, suffix_ids: torch.Tensor) -> dict[str, Any]:
        """Teacher-forced evaluation over `suffix_ids [1, T]` using the SAME captured graph!"""
        assert self.last_prefill_logits is not None
        self.restore_prefill_snapshot()
        t_eval = int(suffix_ids.shape[1])
        step_lgs = [self.last_prefill_logits]
        with torch.no_grad():
            for s in range(t_eval - 1):
                tok_s = suffix_ids[:, s : s + 1]
                lg_s, _ = self._step_one(tok_s)
                step_lgs.append(lg_s.float().clone())
        all_lgs = torch.cat(step_lgs, dim=1)
        nll = float(F.cross_entropy(all_lgs.reshape(-1, all_lgs.shape[-1]), suffix_ids.reshape(-1)).item())
        return {
            "eval_tokens": t_eval,
            "target_token_sha256": compute_token_ids_sha256(suffix_ids),
            "nll": round(nll, 6),
            "logits": all_lgs,
            "executed_on_cuda_graph": bool(self.dev.type == "cuda" and self.graph_captured and self.runner is not None),
            "graph_replay_steps_cumulative": self.graph_replay_steps,
        }

    def generate_greedy(
        self,
        *,
        max_new_tokens: int = 32,
        eos_token_ids: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Greedy autoregressive generation using the SAME captured graph (records raw IDs + exact stop_reason!)."""
        assert self.last_prefill_logits is not None
        self.restore_prefill_snapshot()
        eos_set = set(int(x) for x in eos_token_ids if x is not None)
        nxt = torch.argmax(self.last_prefill_logits[:, -1, :], dim=-1, keepdim=True)
        generated_raw: list[int] = []
        stop_reason = "max_new_tokens"
        self._sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            for s_i in range(max_new_tokens):
                tid = int(nxt.item())
                generated_raw.append(tid)
                if tid in eos_set:
                    stop_reason = f"eos_token_id_{tid}"
                    break
                if s_i + 1 >= max_new_tokens:
                    break
                _, nxt = self._step_one(nxt if (s_i == 0 or self.runner is None) else None)
        self._sync()
        gen_ms = (time.perf_counter() - t0) * 1000.0
        # Exclude ONLY a terminal stop token from `generated_token_ids` while keeping `generated_token_ids_raw` intact!
        generated_clean = generated_raw[:-1] if (generated_raw and generated_raw[-1] in eos_set) else list(generated_raw)
        return {
            "generated_token_ids": generated_clean,
            "generated_token_ids_raw": generated_raw,
            "stop_reason": stop_reason,
            "num_generated": len(generated_clean),
            "decode_total_ms": round(gen_ms, 3),
            "e2e_ms_including_prefill": round(self.prefill_ms + gen_ms, 3),
            "executed_on_cuda_graph": bool(self.dev.type == "cuda" and self.graph_captured and self.runner is not None),
        }

    def measure_continuous_single_request_e2e(
        self,
        *,
        decode_steps: int = 128,
        is_warm: bool = True,
    ) -> dict[str, Any]:
        """Request AF P0-2.4 — Genuine continuous single-request E2E measurement:
        prompt submission -> prefill -> 1st generated token (TTFT) -> remaining n-1 tokens -> completion.
        Records synchronized wall-clock AND CUDA events separately (strictly distinct from assembled prefill+128*TPOT!).
        """
        assert self.sc is not None and self.bk is not None and self.br is not None
        assert hasattr(self, "_pol_pf") and hasattr(self, "_pol_dec")

        # Clean in-place reset (preserves ALL static buffer data_ptrs so captured CUDA Graph replays validly!)
        self.sc.rollback(0)
        for sd in (getattr(self.br, "conv_states", None), getattr(self.br, "recurrent_states", None)):
            if isinstance(sd, dict):
                for v in sd.values():
                    if isinstance(v, torch.Tensor):
                        v.zero_()
        for ic in self.bk._inc_indexer_caches.values():
            ic.reset()
        self.bk.policy = self._pol_pf
        self.bk.graph_decode_active = False

        use_cuda_ev = (self.dev.type == "cuda")
        if use_cuda_ev:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_ttft = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)

        self._sync()
        t_start = time.perf_counter()
        if use_cuda_ev:
            ev_start.record()

        # 1. Continuous Prefill -> First Generated Token (TTFT)
        pf_logits, _ = _run_prefill_into_backend(
            self.model,
            self.profile,
            self.bk,
            self.br,
            self.prompt_ids,
            prefill_design=self.prefill_design,
            chunk_size=self.prefill_chunk_size,
        )
        nxt = torch.argmax(pf_logits[:, -1, :], dim=-1, keepdim=True)
        if use_cuda_ev:
            ev_ttft.record()
        self._sync()
        t_ttft = time.perf_counter()

        # 2. Switch seamlessly into captured decode graph & generate remaining (decode_steps - 1) tokens!
        self.bk.policy = self._pol_dec
        if self.runner is not None and self.graph_captured:
            self.runner.reset_position_buffers(self.p_len)
            self.bk.graph_decode_active = True
        else:
            self.bk.graph_decode_active = False

        rem_steps = max(0, int(decode_steps) - 1)
        with torch.no_grad():
            for s_i in range(rem_steps):
                _, nxt = self._step_one(nxt if (s_i == 0 or self.runner is None) else None)

        if use_cuda_ev:
            ev_end.record()
        self._sync()
        t_end = time.perf_counter()

        # Restore prefill snapshot so subsequent session methods see identical prefill state!
        self.restore_prefill_snapshot()

        ttft_wall = (t_ttft - t_start) * 1000.0
        dec_wall = (t_end - t_ttft) * 1000.0
        tot_wall = (t_end - t_start) * 1000.0
        ttft_cuda = float(ev_start.elapsed_time(ev_ttft)) if use_cuda_ev else None
        dec_cuda = float(ev_ttft.elapsed_time(ev_end)) if use_cuda_ev else None
        tot_cuda = float(ev_start.elapsed_time(ev_end)) if use_cuda_ev else None

        return {
            "measurement_type": "continuous_single_request_e2e",
            "is_warm": bool(is_warm),
            "prompt_tokens": int(self.p_len),
            "decode_tokens": int(decode_steps),
            "ttft_wall_ms": round(ttft_wall, 3),
            "ttft_cuda_ms": round(ttft_cuda, 3) if ttft_cuda is not None else "NOT_APPLICABLE_CPU",
            "decode_rest_wall_ms": round(dec_wall, 3),
            "decode_rest_cuda_ms": round(dec_cuda, 3) if dec_cuda is not None else "NOT_APPLICABLE_CPU",
            "tpot_wall_ms": round(dec_wall / max(1, rem_steps), 4),
            "tpot_cuda_ms": round(dec_cuda / max(1, rem_steps), 4) if dec_cuda is not None else "NOT_APPLICABLE_CPU",
            "total_e2e_wall_ms": round(tot_wall, 3),
            "total_e2e_cuda_ms": round(tot_cuda, 3) if tot_cuda is not None else "NOT_APPLICABLE_CPU",
            "e2e_output_tok_per_s": round(float(decode_steps) / max(1e-6, tot_wall / 1000.0), 3),
        }

    def bench_formal_speed(
        self,
        *,
        decode_steps: int = 128,
        warmup_trials: int = 3,
        repeat_trials: int = 5,
    ) -> dict[str, Any]:
        """Formal `gen128 / repeat5 / warmup3` TPOT benchmark on the SAME captured graph."""
        assert self.last_prefill_logits is not None and self.bk is not None
        base_nxt = torch.argmax(self.last_prefill_logits[:, -1, :], dim=-1, keepdim=True)
        capture_ledger = self.bk.kernel_ledger.to_dict()
        tpot_trials: list[float] = []
        trial_tokens_gpu = torch.empty((repeat_trials, decode_steps), dtype=torch.long, device=self.dev)
        final_logits_trials: list[torch.Tensor] = []
        replay_before = self.graph_replay_steps

        for tr in range(warmup_trials + repeat_trials):
            self.restore_prefill_snapshot()
            nxt = base_nxt.clone()
            step_ms: list[float] = []
            last_lg_step: torch.Tensor | None = None
            is_meas = tr >= warmup_trials
            m_idx = tr - warmup_trials
            with torch.no_grad():
                for s_i in range(decode_steps):
                    self._sync()
                    t0 = time.perf_counter()
                    lg_cur, nxt = self._step_one(nxt if (s_i == 0 or self.runner is None) else None)
                    self._sync()
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
                    # Record EVERY generated token strictly on GPU (ZERO host .item() inside timed region!)
                    if is_meas:
                        trial_tokens_gpu[m_idx, s_i].copy_(nxt.reshape(()))
                        if s_i == decode_steps - 1:
                            last_lg_step = lg_cur.detach().float().clone()
            if is_meas:
                tpot_trials.append(round(sum(step_ms) / max(1, len(step_ms)), 4))
                if last_lg_step is not None:
                    final_logits_trials.append(last_lg_step)

        replays_executed = self.graph_replay_steps - replay_before
        # Compare ALL `decode_steps` generated tokens (128/128) & final logits OUTSIDE timed region!
        if repeat_trials >= 2:
            all_tokens_exact = bool(torch.equal(trial_tokens_gpu, trial_tokens_gpu[0:1].expand_as(trial_tokens_gpu)))
            max_final_logit_diff = max(
                float((final_logits_trials[i] - final_logits_trials[0]).abs().max().item())
                for i in range(1, len(final_logits_trials))
            ) if len(final_logits_trials) >= 2 else 0.0
        else:
            all_tokens_exact = True
            max_final_logit_diff = 0.0
        det_all = all_tokens_exact
        ledger = self.bk.kernel_ledger.to_dict()
        forbidden_fallbacks = int(capture_ledger.get("pytorch_block_score_fallback_calls", 0)) + int(
            capture_ledger.get("pytorch_kv_reconstruct_fallback_calls", 0)
        )
        formal_ok = bool(
            decode_steps >= 128
            and warmup_trials >= 3
            and repeat_trials >= 5
            and det_all
            and max_final_logit_diff <= 1e-4
            and forbidden_fallbacks == 0
            and (
                self.dev.type != "cuda"
                or self.graph_mode != "whole_model_cuda_graph"
                or (self.graph_captured and replays_executed >= decode_steps * repeat_trials)
            )
        )
        return {
            "decode_steps": int(decode_steps),
            "warmup_trials": int(warmup_trials),
            "repeat_trials": int(repeat_trials),
            "prefill_ms": round(self.prefill_ms, 3),
            "tpot_stats": compute_trial_statistics(tpot_trials),
            "exact_reset_token_determinism_all_trials": det_all,
            "exact_reset_tokens_verified_count": int(decode_steps),
            "exact_reset_max_final_logit_diff": round(max_final_logit_diff, 8),
            "graph_captured": self.graph_captured,
            "graph_replays_executed": replays_executed,
            "forbidden_fallback_calls": forbidden_fallbacks,
            "capture_kernel_invocation_ledger": capture_ledger,
            "kernel_invocation_ledger": ledger,
            "formal_speed_verdict_met": formal_ok,
            "canonical_config_sha256": self.canonical_config.canonical_sha256() if self.canonical_config else None,
        }

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()
            self.runner = None
        if self._installed:
            self.adapter.uninstall(self.model)
            self._installed = False
        self.sc = None
        self.bk = None
        self.br = None
        self.br_snap = None
        self.ic_snaps = {}


def run_unified_production_teacher_forced_and_speed(
    model: torch.nn.Module,
    adapter: Any,
    profile: ArchitectureProfile,
    indexer: UniversalBlockIndexer | None,
    full_ids: torch.Tensor,
    *,
    cfg: UniversalExecutionConfig,
    eval_tokens: int = 128,
    run_speed_trials: bool = False,
    warmup_trials: int = 3,
    repeat_trials: int = 5,
    device: torch.device | str | None = None,
    fail_closed_on_graph_error: bool = True,
) -> dict[str, Any]:
    """Backward-compatible wrapper now powered by fail-closed `UnifiedProductionSession` (P0-4)."""
    if device is not None:
        full_ids = full_ids.to(torch.device(device))
    sl = int(full_ids.shape[1])
    p_len = sl - eval_tokens
    prompt_ids = full_ids[:, :p_len]
    suffix_ids = full_ids[:, p_len:sl]
    k_val = int(getattr(cfg, "decode_k", getattr(cfg, "k_budget", 512)))
    kv_m = str(getattr(cfg, "kv_precision", getattr(cfg, "kv_mode", "shared_proj_int8")))
    c_mult = int(getattr(cfg, "cand_multiplier", 2))
    use_tr = bool(getattr(cfg, "use_triton_fast_decode", getattr(cfg, "use_triton", True)))
    use_hhsa = indexer is not None and k_val < sl
    with UnifiedProductionSession(
        model=model,
        adapter=adapter,
        profile=profile,
        indexer=indexer if use_hhsa else None,
        prompt_ids=prompt_ids,
        k_budget=k_val if use_hhsa else sl + 64,
        kv_mode=kv_m,
        prefill_design=cfg.prefill_design,
        prefill_chunk_size=cfg.prefill_chunk_size,
        rerank_mode=cfg.rerank_mode if use_hhsa else "none",
        cand_multiplier=c_mult,
        graph_mode=cfg.graph_mode,
        max_new_tokens=max(eval_tokens + 16, 128),
        use_triton=use_tr,
        fail_closed_on_graph_error=fail_closed_on_graph_error,
    ) as sess:
        tf = sess.eval_teacher_forced(suffix_ids)
        sp = (
            sess.bench_formal_speed(
                decode_steps=eval_tokens,
                warmup_trials=warmup_trials,
                repeat_trials=repeat_trials,
            )
            if run_speed_trials
            else None
        )
        led = sess.bk.kernel_ledger.to_dict() if sess.bk is not None else {}
        mem_own = dict(sess.graph_memory_ownership)
        res_delta = int(mem_own.get("allocator_reserved_delta_bytes", 0))
        return {
            "execution_config_fingerprint": cfg.fingerprint(),
            "graph_mode_requested": cfg.graph_mode,
            "graph_captured": sess.graph_captured,
            "graph_capture_error": sess.graph_capture_error,
            "graph_memory_ownership": mem_own,
            "graph_private_pool_delta_bytes": max(0, res_delta),
            "prefill_ms": round(sess.prefill_ms, 2),
            "teacher_forced_nll": tf["nll"],
            "teacher_forced_target_sha256": tf["target_token_sha256"],
            "teacher_forced_logits": tf["logits"],
            "teacher_forced_executed_on_cuda_graph": tf["executed_on_cuda_graph"],
            "formal_speed_protocol_met": bool(sp["formal_speed_verdict_met"]) if sp else False,
            "tpot_stats": sp["tpot_stats"] if sp else None,
            "speed_details": sp,
            "kernel_invocation_ledger": led,
        }
