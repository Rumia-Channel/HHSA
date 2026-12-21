"""Optimized Stage B Formal Comparison & Mandatory Audits (#1-#7) on Qwen3.5-9B-Base.

Compares symmetrically optimized Full-Model CUDA Graph arms on A100-SXM4-80GB
(2K / 4K / 8K / 16K / 32K, gen_tokens=128, repeats=5, zero CUPTI):
  1. dense_bf16_hf_static_graph       : Native HF StaticCache + Full-Model CUDA Graph
  2. dense_bf16_triton_splitk_graph   : Fair unpenalized Dense BF16 (Split-K Triton
                                        FlashDecoding, zero 4D mask) + Full-Model Graph
  3. independent_qsa_mode_e           : Independent QSA (8 leaders, K=512, C=2048) Mode E
  4. hhsa_selective_g4_mode_e         : HHSA selective_g4 (4 leaders, K=512, C=2048) Mode E

Includes all 7 mandatory audits:
  - Audit #1: Dense StaticCache 4D attn_mask SDPA dispatch probe & 27.41ms vs 33.84ms analysis
  - Audit #2: Separate JIT warmup & Graph Capture timing, excluded from steady-state Decode
  - Audit #3: Median, P95, Mean, Variance, Std, TTFT, E2E, Peak Allocated/Reserved VRAM,
              and Graph Dedicated Memory
  - Audit #4: Natural prose & Needle/Passkey retrieval parity (Logits, selected positions,
              Main KV & Indexer cache updates, 48-tensor GDN state, 128-step Graph Replay)
  - Audit #5: Partial Graph formally excluded (16K token mismatch in b1b1b23)
  - Audit #6: Explicit non-O(1) complexity discipline note
  - Audit #7: Explicit separation of P0-2 Graph-enablement vs standalone kernel speedup
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, StaticCache

from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.cache.hybrid_static_graph import (
    GraphExecutionAudit,
    StaticFusedSparseBackend,
    compare_gdn_snapshots,
    snapshot_gdn_states,
)
from hhsa.core.indexer import IndexerBank
from hhsa.eval.e2e_benchmark import synthesize_prompt
from hhsa.eval.phase7_portability import HOSTS
from hhsa.kernels.triton_dense_static_decode import (
    StaticDenseTritonGraphBackend,
    triton_dense_static_decode,
)
from hhsa.utils.device import set_seed, synchronize

DEFAULT_F2L: dict[int, int] = {11: 7, 19: 15, 23: 15, 31: 27}
PASSKEY_VALUE: str = "749281"

_PROSE_PARAGRAPHS: tuple[str, ...] = (
    (
        "In large-scale distributed storage systems, maintaining durable state across commodity "
        "hardware requires balancing write amplification, tail latency, and recovery time. "
        "Engineers often separate the write-ahead log from the compacted read-optimized index "
        "so that sequential appends remain predictable even when background compaction saturates "
        "storage bandwidth."
    ),
    (
        "Historical studies of long-context sequence modeling show that memory bandwidth—not "
        "arithmetic throughput—governs autoregressive decoding once the key-value cache exceeds "
        "tens of megabytes. Streaming gigabytes of cached tensors per generated token forces "
        "compute units to stall while waiting on high-bandwidth memory transactions."
    ),
    (
        "Modern hybrid architectures combine linear recurrent layers with periodic full-attention "
        "layers to preserve long-range retrieval without paying quadratic prefill or linear KV "
        "storage across every layer. When paired with static memory layouts and whole-model graph "
        "capture, host launch overhead drops sharply and kernel execution becomes deterministic."
    ),
    (
        "Careful benchmarking requires isolating one-time compilation and graph capture costs from "
        "steady-state token generation, verifying numerical and state parity on identical inputs, "
        "and auditing whether baseline implementations suffer from unintended framework dispatch "
        "penalties such as materialized four-dimensional attention masks."
    ),
)


def _log(t0: float, msg: str) -> None:
    print(f"[StageB-Opt +{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _summarize_samples(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "median": None,
            "p95": None,
            "mean": None,
            "variance": None,
            "std": None,
            "min": None,
            "max": None,
            "values": [],
        }
    sv = sorted(float(x) for x in values)
    n = len(sv)
    med = float(statistics.median(sv))
    mean = float(statistics.mean(sv))
    var = float(statistics.variance(sv)) if n > 1 else 0.0
    std = math.sqrt(var)
    pos = 0.95 * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    p95 = sv[lo] + frac * (sv[hi] - sv[lo])
    return {
        "count": n,
        "median": round(med, 4),
        "p95": round(p95, 4),
        "mean": round(mean, 4),
        "variance": round(var, 6),
        "std": round(std, 4),
        "min": round(sv[0], 4),
        "max": round(sv[-1], 4),
        "values": [round(float(x), 4) for x in values],
    }


def _restore_gdn_states_inplace(cache: Any, snap: Mapping[str, torch.Tensor]) -> int:
    """Restore GDN conv_states & recurrent_states into the CURRENT live tensors of `cache` in-place.

    Traverses `cache.layers` fresh after CUDA Graph capture so even if warmup rebound a tensor
    attribute, we copy into the exact GPU address captured by the CUDA Graph.
    """
    restored = 0
    layers = getattr(cache, "layers", None)
    if not layers:
        return restored
    for idx, layer in enumerate(layers):
        for attr, prefix in (("conv_states", "conv"), ("recurrent_states", "rec")):
            st = getattr(layer, attr, None)
            if st is None:
                continue
            if isinstance(st, Mapping):
                for k, v in st.items():
                    key = f"L{idx}.{prefix}.{k}"
                    if isinstance(v, torch.Tensor) and key in snap:
                        v.copy_(snap[key].to(device=v.device, dtype=v.dtype))
                        restored += 1
            elif isinstance(st, (list, tuple)):
                for k, v in enumerate(st):
                    key = f"L{idx}.{prefix}.{k}"
                    if isinstance(v, torch.Tensor) and key in snap:
                        v.copy_(snap[key].to(device=v.device, dtype=v.dtype))
                        restored += 1
    return restored


def _restore_static_cache_lengths_inplace(cache: Any, seq_len: int) -> int:
    """Restore StaticLayer.cumulative_length in-place (and clear post-prefill KV tail) after capture."""
    restored = 0
    layers = getattr(cache, "layers", None)
    if not layers:
        return restored
    for layer in layers:
        cl = getattr(layer, "cumulative_length", None)
        if isinstance(cl, torch.Tensor):
            cl.fill_(int(seq_len))
            restored += 1
        elif isinstance(cl, int):
            setattr(layer, "cumulative_length", int(seq_len))
            restored += 1
        for attr in ("keys", "values"):
            buf = getattr(layer, attr, None)
            if isinstance(buf, torch.Tensor) and buf.ndim >= 3 and buf.shape[2] > seq_len:
                buf[:, :, seq_len:, :].zero_()
    return restored


def _measure_static_cache_mib(cache: Any) -> float:
    """Measure exact reserved cache bytes (KV + metadata + GDN states; KIVI included)."""
    if getattr(cache, "is_static_kivi", False):
        total_live_bytes = getattr(cache, "total_live_bytes", None)
        if callable(total_live_bytes):
            return round(float(total_live_bytes()) / (1024.0**2), 2)
        detailed = getattr(cache, "detailed_memory_breakdown", None)
        if callable(detailed):
            breakdown = detailed()
            return round(float(breakdown.get("reserved_total_cache_bytes", 0)) / (1024.0**2), 2)
    total_bytes = 0
    seen_ptrs: set[int] = set()
    layers = getattr(cache, "layers", None)
    if not layers:
        return 0.0

    def _add(t: Any) -> None:
        nonlocal total_bytes
        if isinstance(t, torch.Tensor) and t.is_cuda:
            ptr = int(t.data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total_bytes += t.numel() * t.element_size()

    for layer in layers:
        for attr in ("keys", "values", "key_cache", "value_cache", "conv_states", "recurrent_states"):
            obj = getattr(layer, attr, None)
            if isinstance(obj, torch.Tensor):
                _add(obj)
            elif isinstance(obj, Mapping):
                for v in obj.values():
                    _add(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _add(v)
    return round(total_bytes / (1024.0**2), 2)


def _restore_inplace_pairs(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    for live, backup in pairs:
        live.copy_(backup)


def _snapshot_indexer_tail(
    backend: StaticFusedSparseBackend,
    start_blk: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Capture live views + clones for post-prefill Indexer cache tail restoration."""
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for lid in backend.leader_layers:
        pr = backend.indexer_cache.pending_raw(lid)
        pairs.append((pr, pr.detach().clone()))
        if hasattr(backend.indexer_cache, "has_bf16_block_cache") and not backend.indexer_cache.has_bf16_block_cache(lid):
            continue
        bk_tail = backend.indexer_cache.block_keys(lid)[:, :, start_blk:, :]
        pairs.append((bk_tail, bk_tail.detach().clone()))
    return pairs


def _snapshot_main_kv_slice(
    cache: Any,
    full_attn_layers: list[int],
    start_pos: int,
    end_pos: int,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Snapshot newly written Main KV slots `[start_pos:end_pos]` on CPU FP32 for parity check."""
    out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    layers = getattr(cache, "layers", None)
    if not layers:
        return out
    for lid in full_attn_layers:
        layer = layers[lid]
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
            out[lid] = (
                k[:, :, start_pos:end_pos, :].detach().to(device="cpu", dtype=torch.float32).clone(),
                v[:, :, start_pos:end_pos, :].detach().to(device="cpu", dtype=torch.float32).clone(),
            )
    return out


def _compare_kv_slices(
    ref: dict[int, tuple[torch.Tensor, torch.Tensor]],
    cand: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    if sorted(ref.keys()) != sorted(cand.keys()):
        return {"layers_match": False, "max_abs_diff": float("inf")}
    max_k, max_v = 0.0, 0.0
    for lid in ref:
        rk, rv = ref[lid]
        ck, cv = cand[lid]
        dk = float((rk - ck).abs().max().item()) if rk.numel() > 0 else 0.0
        dv = float((rv - cv).abs().max().item()) if rv.numel() > 0 else 0.0
        max_k = max(max_k, dk)
        max_v = max(max_v, dv)
    return {
        "layers_match": True,
        "layer_count": len(ref),
        "k_max_abs_diff": max_k,
        "v_max_abs_diff": max_v,
        "max_abs_diff": max(max_k, max_v),
        "bit_exact": max(max_k, max_v) == 0.0,
    }


def _snapshot_indexer_blocks(
    backend: StaticFusedSparseBackend,
    start_blk: int,
    end_blk: int,
) -> dict[int, torch.Tensor]:
    out: dict[int, torch.Tensor] = {}
    for lid in backend.leader_layers:
        if hasattr(backend.indexer_cache, "has_bf16_block_cache") and not backend.indexer_cache.has_bf16_block_cache(lid):
            continue
        out[lid] = backend.indexer_cache.block_keys(lid)[:, :, start_blk:end_blk, :].detach().to(device="cpu", dtype=torch.float32).clone()
    return out


def _compare_tensor_maps(
    ref: dict[int, torch.Tensor],
    cand: dict[int, torch.Tensor],
) -> dict[str, Any]:
    if sorted(ref.keys()) != sorted(cand.keys()):
        return {"layers_match": False, "max_abs_diff": float("inf")}
    max_d = 0.0
    for lid in ref:
        d = float((ref[lid] - cand[lid]).abs().max().item()) if ref[lid].numel() > 0 else 0.0
        max_d = max(max_d, d)
    return {
        "layers_match": True,
        "layer_count": len(ref),
        "max_abs_diff": max_d,
        "bit_exact": max_d == 0.0,
    }


def _snapshot_selected_slots(backend: StaticFusedSparseBackend) -> dict[int, list[int]]:
    return {
        lid: backend.candidate_buf.token_slots_buf(lid).view(-1).detach().cpu().tolist()
        for lid in backend.leader_layers
    }


def _compare_selected_slots(
    ref: dict[int, list[int]],
    cand: dict[int, list[int]],
) -> dict[str, Any]:
    exact = True
    jaccards: list[float] = []
    for lid in sorted(ref.keys()):
        r_list = ref[lid]
        c_list = cand.get(lid, [])
        if r_list != c_list:
            exact = False
        r_set = {x for x in r_list if x >= 0}
        c_set = {x for x in c_list if x >= 0}
        union = len(r_set | c_set)
        jaccards.append(1.0 if union == 0 else len(r_set & c_set) / union)
    return {
        "exact_match": exact,
        "mean_jaccard": round(sum(jaccards) / max(1, len(jaccards)), 6),
        "min_jaccard": round(min(jaccards) if jaccards else 1.0, 6),
    }


def _compare_logits(ref_fp32: torch.Tensor, cand_fp32: torch.Tensor) -> dict[str, Any]:
    diff = (ref_fp32 - cand_fp32).abs()
    r_top5 = torch.topk(ref_fp32, k=5, dim=-1).indices.view(-1).tolist()
    c_top5 = torch.topk(cand_fp32, k=5, dim=-1).indices.view(-1).tolist()
    return {
        "max_abs_diff": round(float(diff.max().item()), 6),
        "mean_abs_diff": round(float(diff.mean().item()), 6),
        "top1_match": r_top5[0] == c_top5[0],
        "top5_overlap": len(set(r_top5) & set(c_top5)),
    }


class AuditedFullModelGraphRunner:
    """Whole-model CUDA Graph runner with separate init timings, Graph VRAM delta, and optional logit capture."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        cache: StaticCache,
        cache_argument: str,
        device: torch.device,
        vocab_size: int | None = None,
        capture_logits: bool = False,
    ) -> None:
        self.model = model
        self.cache = cache
        self.cache_argument = str(cache_argument)
        self.device = device
        self.capture_logits = bool(capture_logits)
        self.vocab_size = int(vocab_size) if vocab_size is not None else None

        self._graph: Any = None
        self._static_tok: torch.Tensor | None = None
        self._static_cp: torch.Tensor | None = None
        self._static_out_tok: torch.Tensor | None = None
        self._static_logits: torch.Tensor | None = None

        self.jit_warmup_ms: float = 0.0
        self.graph_capture_ms: float = 0.0
        self.graph_dedicated_alloc_mib: float = 0.0
        self.graph_dedicated_reserved_mib: float = 0.0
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
        warmup_steps: int = 3,
    ) -> GraphExecutionAudit:
        self._static_tok = first_token.to(device=self.device, dtype=torch.long).clone()
        self._static_cp = torch.tensor([int(start_pos)], device=self.device, dtype=torch.long)
        self._static_out_tok = torch.empty_like(self._static_tok)
        if self.capture_logits:
            assert self.vocab_size is not None
            self._static_logits = torch.empty(
                (1, self.vocab_size), device=self.device, dtype=torch.float32
            )

        def _step() -> None:
            kwargs = {
                "input_ids": self._static_tok,
                "cache_position": self._static_cp,
                "use_cache": True,
                "logits_to_keep": 1,
                self.cache_argument: self.cache,
            }
            out = self.model(**kwargs)
            last_logits = out.logits[:, -1, :]
            if self._static_logits is not None:
                self._static_logits.copy_(last_logits.float())
            self._static_out_tok.copy_(last_logits.argmax(dim=-1, keepdim=True))
            self._static_tok.copy_(self._static_out_tok)
            self._static_cp.add_(1)

        from hhsa.eval.graph_state_snapshot import restore_cache_and_backend, snapshot_cache_and_backend

        capture_snapshot = None; restore_failed: list[str] = []
        def restore_capture_state() -> bool:
            if capture_snapshot is None: return True
            restore_failed.clear()
            try: restore_cache_and_backend(self.cache, capture_snapshot, backend); return True
            except Exception as restore_exc: restore_failed.append(f"restore failed: {type(restore_exc).__name__}: {restore_exc}"); return False

        try:
            backend = None
            for module in self.model.modules():
                if hasattr(module,"_hhsa_adapter"):
                    adapter = getattr(module,"_hhsa_adapter"); backend = getattr(adapter,"attention_backend",None); break
            capture_snapshot = snapshot_cache_and_backend(self.cache,backend)
            stream = torch.cuda.Stream(device=self.device)
            synchronize(self.device)
            t_w0 = time.perf_counter()
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(max(1, int(warmup_steps))):
                    _step()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            synchronize(self.device)
            self.jit_warmup_ms = (time.perf_counter() - t_w0) * 1000.0

            # Roll back ALL warmup advances (cache, backend, and static token/position cursor) to post-prefill
            if not restore_capture_state():
                raise RuntimeError(restore_failed[-1])
            self.reset_cursor(first_token, int(start_pos))

            # Flush cached blocks from prefill/warmup before capture so torch.cuda.graph's
            # internal empty_cache() does not produce a negative reserved-memory delta.
            gc.collect(); torch.cuda.empty_cache(); synchronize(self.device); alloc_before = torch.cuda.memory_allocated(self.device); res_before = torch.cuda.memory_reserved(self.device); t_c0 = time.perf_counter(); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream): _step()
            synchronize(self.device); self.graph_capture_ms = (time.perf_counter() - t_c0) * 1000.0; alloc_after = torch.cuda.memory_allocated(self.device); res_after = torch.cuda.memory_reserved(self.device); self.graph_dedicated_alloc_mib = (alloc_after - alloc_before) / (1024.0**2); self.graph_dedicated_reserved_mib = (res_after - res_before) / (1024.0**2)
            if not restore_capture_state(): raise RuntimeError(restore_failed[-1])
            self.reset_cursor(first_token, int(start_pos))
            self._graph = g; self.audit = GraphExecutionAudit(mode="full_model_graph",captured=True,fallback_to_eager=False,graph_replay_count=0,capture_error=None)
        except Exception as exc:
            if not restore_capture_state():
                raise RuntimeError(
                    f"CUDA Graph capture failed ({type(exc).__name__}: {exc}) AND state rollback failed "
                    f"({restore_failed[-1] if restore_failed else 'unknown'}); refusing eager fallback on mutated cache"
                ) from exc
            if self._static_tok is not None and self._static_cp is not None:
                self.reset_cursor(first_token, int(start_pos))
            self._graph=None; self.audit=GraphExecutionAudit(mode="full_model_graph",captured=False,fallback_to_eager=True,graph_replay_count=0,capture_error=f"{type(exc).__name__}: {exc}")
        return self.audit

    @torch.inference_mode()
    def reset_cursor(self, token: torch.Tensor, pos: int) -> None:
        assert self._static_tok is not None and self._static_cp is not None
        self._static_tok.copy_(token.to(device=self.device, dtype=torch.long))
        self._static_cp.fill_(int(pos))

    @torch.inference_mode()
    def replay(self) -> torch.Tensor:
        if not self.audit.captured or self._graph is None or self._static_out_tok is None:
            raise RuntimeError(
                f"Cannot replay uncaptured CUDA Graph (capture_error={self.audit.capture_error!r})"
            )
        self._graph.replay()
        self.audit.graph_replay_count += 1
        return self._static_out_tok

    def last_logits_fp32_cpu(self) -> torch.Tensor:
        assert self._static_logits is not None
        return self._static_logits.detach().to(device="cpu", dtype=torch.float32).clone()


@torch.inference_mode()
def run_audit1_dense_dispatch_probe(
    *,
    device: torch.device,
    lengths: list[int],
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_full_layers: int,
    t0: float,
) -> dict[str, Any]:
    """Audit #1: Quantify HF StaticCache 4D attn_mask SDPA penalty vs DynamicCache & Split-K Triton."""
    probe_lengths = [l for l in lengths if l in (4096, 16384, 32768)] or lengths[-2:]
    scale = float(head_dim) ** -0.5
    n_rep = num_q_heads // num_kv_heads
    results: dict[str, Any] = {
        "shape": {
            "Hq": num_q_heads,
            "Hkv": num_kv_heads,
            "D": head_dim,
            "num_full_layers": num_full_layers,
        },
        "lengths": {},
    }

    def _bench_fn(fn: Any, warmup: int = 10, iters: int = 40) -> float:
        for _ in range(warmup):
            fn()
        synchronize(device)
        t_s = time.perf_counter()
        for _ in range(iters):
            fn()
        synchronize(device)
        return (time.perf_counter() - t_s) * 1000.0 / iters

    set_seed(42)
    for seq_len in probe_lengths:
        max_len = seq_len + 144
        q = torch.randn((1, num_q_heads, 1, head_dim), dtype=torch.bfloat16, device=device)
        k_full = torch.randn((1, num_kv_heads, max_len, head_dim), dtype=torch.bfloat16, device=device)
        v_full = torch.randn((1, num_kv_heads, max_len, head_dim), dtype=torch.bfloat16, device=device)
        k_tight = k_full[:, :, :seq_len, :].contiguous()
        v_tight = v_full[:, :, :seq_len, :].contiguous()
        k_full_exp = k_full.repeat_interleave(n_rep, dim=1)
        v_full_exp = v_full.repeat_interleave(n_rep, dim=1)
        k_tight_exp = k_tight.repeat_interleave(n_rep, dim=1)
        v_tight_exp = v_tight.repeat_interleave(n_rep, dim=1)

        q_pos = torch.tensor([seq_len - 1], dtype=torch.long, device=device)
        pos_idx = torch.arange(max_len, device=device, dtype=torch.long)
        bool_mask = (pos_idx <= q_pos).view(1, 1, 1, max_len)
        add_mask = torch.where(
            bool_mask,
            torch.zeros((), dtype=torch.bfloat16, device=device),
            torch.full((), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=device),
        )

        sdpa_support: dict[str, bool] = {}
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            for name, backend_enum, use_mask in (
                ("flash_no_mask", SDPBackend.FLASH_ATTENTION, False),
                ("flash_4d_add_mask", SDPBackend.FLASH_ATTENTION, True),
                ("efficient_no_mask", SDPBackend.EFFICIENT_ATTENTION, False),
                ("efficient_4d_add_mask", SDPBackend.EFFICIENT_ATTENTION, True),
                ("math_4d_add_mask", SDPBackend.MATH, True),
            ):
                try:
                    with sdpa_kernel([backend_enum]):
                        if use_mask:
                            _ = F.scaled_dot_product_attention(
                                q, k_full_exp, v_full_exp, attn_mask=add_mask, scale=scale
                            )
                        else:
                            _ = F.scaled_dot_product_attention(
                                q, k_tight_exp, v_tight_exp, attn_mask=None, scale=scale
                            )
                    synchronize(device)
                    sdpa_support[name] = True
                except Exception:
                    sdpa_support[name] = False
        except Exception:
            sdpa_support["probe_error"] = True

        ref_scores = torch.matmul(q.float(), k_tight_exp.float().transpose(-1, -2)) * scale
        ref_out = torch.matmul(F.softmax(ref_scores, dim=-1), v_tight_exp.float())
        triton_out = triton_dense_static_decode(
            q, k_full, v_full, q_pos, scaling=scale, num_splits=16
        ).float()
        diff = (ref_out - triton_out).abs()

        scratch_acc = torch.empty((num_q_heads, 16, head_dim), dtype=torch.float32, device=device)
        scratch_m = torch.empty((num_q_heads, 16), dtype=torch.float32, device=device)
        scratch_l = torch.empty((num_q_heads, 16), dtype=torch.float32, device=device)

        t_dyn_nomask = _bench_fn(
            lambda: F.scaled_dot_product_attention(
                q, k_tight_exp, v_tight_exp, attn_mask=None, scale=scale
            )
        )
        t_stat_bool = _bench_fn(
            lambda: F.scaled_dot_product_attention(
                q, k_full_exp, v_full_exp, attn_mask=bool_mask, scale=scale
            )
        )
        t_stat_add = _bench_fn(
            lambda: F.scaled_dot_product_attention(
                q, k_full_exp, v_full_exp, attn_mask=add_mask, scale=scale
            )
        )
        t_triton = _bench_fn(
            lambda: triton_dense_static_decode(
                q,
                k_full,
                v_full,
                q_pos,
                scaling=scale,
                num_splits=16,
                scratch_acc=scratch_acc,
                scratch_m=scratch_m,
                scratch_l=scratch_l,
            )
        )

        results["lengths"][str(seq_len)] = {
            "dynamic_tight_no_mask_1layer_ms": round(t_dyn_nomask, 4),
            "dynamic_tight_no_mask_8layer_ms": round(t_dyn_nomask * num_full_layers, 3),
            "static_4d_bool_mask_1layer_ms": round(t_stat_bool, 4),
            "static_4d_bool_mask_8layer_ms": round(t_stat_bool * num_full_layers, 3),
            "static_4d_add_mask_1layer_ms": round(t_stat_add, 4),
            "static_4d_add_mask_8layer_ms": round(t_stat_add * num_full_layers, 3),
            "static_triton_splitk16_1layer_ms": round(t_triton, 4),
            "static_triton_splitk16_8layer_ms": round(t_triton * num_full_layers, 3),
            "sdpa_backend_support": sdpa_support,
            "triton_vs_fp32_ref_max_abs_diff": round(float(diff.max().item()), 6),
            "triton_vs_fp32_ref_mean_abs_diff": round(float(diff.mean().item()), 6),
        }
        _log(
            t0,
            f"Audit#1 L={seq_len} (8-layer proj): dyn_nomask={t_dyn_nomask * num_full_layers:.2f}ms "
            f"stat_4d_add={t_stat_add * num_full_layers:.2f}ms "
            f"triton_splitk16={t_triton * num_full_layers:.2f}ms "
            f"(max_diff={float(diff.max().item()):.5f})",
        )
    return results


def _build_real_text_prompt(
    tokenizer: Any,
    *,
    target_len: int,
    include_needle: bool,
    device: torch.device,
) -> torch.Tensor:
    """Build an exact-length natural prose prompt, optionally with a mid-context passkey needle."""
    if include_needle:
        suffix = (
            "\n\nQuestion: What is the secret verification code for Archive Vault 9B?\n"
            "Answer: The secret verification code for Archive Vault 9B is:"
        )
        needle = (
            f"\n\n[ARCHIVE RECORD 9B] The secret verification code for Archive Vault 9B is: "
            f"{PASSKEY_VALUE}. Record this six-digit code accurately.\n\n"
        )
    else:
        suffix = (
            "\n\nIn summary, the primary engineering lesson from these decades of distributed "
            "systems and long-context sequence modeling is that"
        )
        needle = ""

    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    needle_ids = tokenizer.encode(needle, add_special_tokens=False) if needle else []
    body_budget = target_len - len(suffix_ids) - len(needle_ids)
    assert body_budget > 64, f"target_len={target_len} too small for prompt construction"

    chunks: list[int] = []
    sec = 1
    while len(chunks) < body_budget:
        p = _PROSE_PARAGRAPHS[(sec - 1) % len(_PROSE_PARAGRAPHS)]
        block = f"\nSection {sec}: {p}\n"
        chunks.extend(tokenizer.encode(block, add_special_tokens=False))
        sec += 1
    chunks = chunks[:body_budget]

    if include_needle:
        mid = len(chunks) // 2
        ids = chunks[:mid] + needle_ids + chunks[mid:] + suffix_ids
    else:
        ids = chunks + suffix_ids
    assert len(ids) == target_len
    return torch.tensor([ids], dtype=torch.long, device=device)


@torch.inference_mode()
def run_audit4_parity_and_tasks(
    *,
    model: torch.nn.Module,
    adapter: Qwen35Adapter,
    tokenizer: Any,
    bank: IndexerBank,
    full_attn_layers: list[int],
    num_q_heads: int,
    head_dim: int,
    vocab_size: int,
    cache_argument: str,
    parity_lengths: list[int],
    gen_tokens: int,
    device: torch.device,
    t0: float,
) -> dict[str, Any]:
    """Audit #4: Natural prose + Needle retrieval parity across 128-step Eager vs Graph Replay."""
    results: dict[str, Any] = {
        "gen_tokens": gen_tokens,
        "passkey_target": PASSKEY_VALUE,
        "cases": {},
    }

    arm_specs = (
        ("dense_bf16_triton_splitk_graph", "dense_triton", {}),
        ("independent_qsa_mode_e", "sparse", {}),
        ("hhsa_selective_g4_mode_e", "sparse", DEFAULT_F2L),
    )

    for seq_len in parity_lengths:
        for task_name, include_needle in (("natural_prose", False), ("needle_retrieval", True)):
            prompt = _build_real_text_prompt(
                tokenizer, target_len=seq_len, include_needle=include_needle, device=device
            )
            case_key = f"{task_name}_L{seq_len}"
            results["cases"][case_key] = {}
            max_cache_len = seq_len + gen_tokens + 32

            for arm_name, kind, f2l in arm_specs:
                if kind == "dense_triton":
                    backend: Any = StaticDenseTritonGraphBackend(
                        num_q_heads=num_q_heads, head_dim=head_dim, device=device, num_splits=16
                    )
                else:
                    backend = StaticFusedSparseBackend(
                        indexer_bank=bank,
                        full_attention_layers=full_attn_layers,
                        follower_to_leader=f2l,
                        max_cache_len=max_cache_len,
                        token_budget=512,
                        candidate_budget=2048,
                        mandatory_sink_blocks=1,
                        dtype=torch.bfloat16,
                        device=device,
                    )
                adapter.set_attention_backend(backend)

                # --- Pass 1: Eager StaticCache Reference ---
                if hasattr(backend, "reset_state"):
                    backend.reset_state()
                cache_eager = StaticCache(config=model.config, max_cache_len=max_cache_len)
                out_pre = model(
                    input_ids=prompt,
                    cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache_eager},
                )
                first_tok = out_pre.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()
                tok = first_tok
                eager_tokens: list[int] = []
                eager_logits_0: torch.Tensor | None = None
                eager_logits_last: torch.Tensor | None = None
                raw_logits_dtype: str | None = None
                eager_sel_0: dict[int, list[int]] | None = None
                eager_sel_last: dict[int, list[int]] | None = None

                for step in range(gen_tokens):
                    cp = torch.tensor([seq_len + step], device=device, dtype=torch.long)
                    out_step = model(
                        input_ids=tok,
                        cache_position=cp,
                        use_cache=True,
                        logits_to_keep=1,
                        **{cache_argument: cache_eager},
                    )
                    logits_s = out_step.logits[:, -1, :]
                    if step == 0:
                        raw_logits_dtype = str(logits_s.dtype)
                        eager_logits_0 = logits_s.detach().to(device="cpu", dtype=torch.float32).clone()
                        if kind == "sparse":
                            eager_sel_0 = _snapshot_selected_slots(backend)
                    if step == gen_tokens - 1:
                        eager_logits_last = logits_s.detach().to(device="cpu", dtype=torch.float32).clone()
                        if kind == "sparse":
                            eager_sel_last = _snapshot_selected_slots(backend)
                    tok = logits_s.argmax(dim=-1, keepdim=True)
                    eager_tokens.append(int(tok.item()))

                eager_gdn = snapshot_gdn_states(cache_eager)
                eager_kv = _snapshot_main_kv_slice(
                    cache_eager, full_attn_layers, seq_len, seq_len + gen_tokens
                )
                start_blk = seq_len // int(bank.config.block_size)
                end_blk = (seq_len + gen_tokens) // int(bank.config.block_size) + 1
                eager_idx = (
                    _snapshot_indexer_blocks(backend, start_blk, end_blk)
                    if kind == "sparse"
                    else {}
                )
                del cache_eager
                gc.collect()
                torch.cuda.empty_cache()

                # --- Pass 2: Full-Model CUDA Graph Replay from EXACT step 0 ---
                if hasattr(backend, "reset_state"):
                    backend.reset_state()
                cache_graph = StaticCache(config=model.config, max_cache_len=max_cache_len)
                out_pre_g = model(
                    input_ids=prompt,
                    cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache_graph},
                )
                first_tok_g = out_pre_g.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()

                gdn_post_prefill = snapshot_gdn_states(cache_graph)
                idx_backup = (
                    _snapshot_indexer_tail(backend, start_blk) if kind == "sparse" else []
                )

                runner = AuditedFullModelGraphRunner(
                    model,
                    cache=cache_graph,
                    cache_argument=cache_argument,
                    device=device,
                    vocab_size=vocab_size,
                    capture_logits=True,
                )
                audit = runner.capture(first_tok_g, start_pos=seq_len, warmup_steps=2)
                assert audit.captured and not audit.fallback_to_eager, f"Graph capture failed: {audit}"

                restored_n = _restore_gdn_states_inplace(cache_graph, gdn_post_prefill)
                assert restored_n == len(gdn_post_prefill), (
                    f"GDN restore count mismatch: {restored_n} != {len(gdn_post_prefill)}"
                )
                restored_kv_len = _restore_static_cache_lengths_inplace(cache_graph, seq_len)
                assert restored_kv_len >= len(full_attn_layers), (
                    f"StaticLayer.cumulative_length restore count too small: "
                    f"{restored_kv_len} < {len(full_attn_layers)}"
                )
                _restore_inplace_pairs(idx_backup)
                runner.reset_cursor(first_tok_g, seq_len)

                graph_tokens: list[int] = []
                graph_logits_0: torch.Tensor | None = None
                graph_logits_last: torch.Tensor | None = None
                graph_sel_0: dict[int, list[int]] | None = None
                graph_sel_last: dict[int, list[int]] | None = None

                for step in range(gen_tokens):
                    out_tok = runner.replay()
                    if step == 0:
                        synchronize(device)
                        graph_logits_0 = runner.last_logits_fp32_cpu()
                        if kind == "sparse":
                            graph_sel_0 = _snapshot_selected_slots(backend)
                    if step == gen_tokens - 1:
                        synchronize(device)
                        graph_logits_last = runner.last_logits_fp32_cpu()
                        if kind == "sparse":
                            graph_sel_last = _snapshot_selected_slots(backend)
                    graph_tokens.append(int(out_tok.item()))

                graph_gdn = snapshot_gdn_states(cache_graph)
                graph_kv = _snapshot_main_kv_slice(
                    cache_graph, full_attn_layers, seq_len, seq_len + gen_tokens
                )
                graph_idx = (
                    _snapshot_indexer_blocks(backend, start_blk, end_blk)
                    if kind == "sparse"
                    else {}
                )

                matched = sum(1 for a, b in zip(eager_tokens, graph_tokens) if a == b)
                first_mm = next(
                    (i for i, (a, b) in enumerate(zip(eager_tokens, graph_tokens)) if a != b),
                    None,
                )
                eager_text = tokenizer.decode(
                    [int(first_tok.item())] + eager_tokens, skip_special_tokens=True
                )
                graph_text = tokenizer.decode(
                    [int(first_tok_g.item())] + graph_tokens, skip_special_tokens=True
                )

                arm_entry: dict[str, Any] = {
                    "graph_audit": runner.audit.as_dict(),
                    "raw_logits_dtype": raw_logits_dtype,
                    "logit_capture_buffer_dtype": "torch.float32",
                    "exact_token_match": eager_tokens == graph_tokens,
                    "matched_tokens": matched,
                    "total_tokens": gen_tokens,
                    "first_mismatch_step": first_mm,
                    "step0_logits_parity": _compare_logits(eager_logits_0, graph_logits_0),
                    "last_step_logits_parity": _compare_logits(eager_logits_last, graph_logits_last),
                    "main_kv_update_parity": _compare_kv_slices(eager_kv, graph_kv),
                    "gdn_state_parity": compare_gdn_snapshots(eager_gdn, graph_gdn),
                    "graph_text_preview": graph_text[:240],
                }
                if kind == "sparse":
                    arm_entry["selected_positions_step0"] = _compare_selected_slots(
                        eager_sel_0 or {}, graph_sel_0 or {}
                    )
                    arm_entry["selected_positions_last"] = _compare_selected_slots(
                        eager_sel_last or {}, graph_sel_last or {}
                    )
                    arm_entry["indexer_cache_update_parity"] = _compare_tensor_maps(
                        eager_idx, graph_idx
                    )
                if include_needle:
                    arm_entry["passkey_found_eager"] = PASSKEY_VALUE in eager_text
                    arm_entry["passkey_found_graph"] = PASSKEY_VALUE in graph_text

                results["cases"][case_key][arm_name] = arm_entry
                _log(
                    t0,
                    f"Audit#4 {case_key} {arm_name}: tok={matched}/{gen_tokens} "
                    f"gdn_bit_exact={arm_entry['gdn_state_parity']['bit_exact']} "
                    f"kv_diff={arm_entry['main_kv_update_parity']['max_abs_diff']:.5f}"
                    + (
                        f" passkey_graph={arm_entry['passkey_found_graph']}"
                        if include_needle
                        else ""
                    ),
                )
                del runner, cache_graph, gdn_post_prefill, idx_backup
                gc.collect()
                torch.cuda.empty_cache()

    return results


@torch.inference_mode()
def run_arm_length_benchmark(
    *,
    model: torch.nn.Module,
    arm_name: str,
    backend: Any | None,
    prompt: torch.Tensor,
    cache_argument: str,
    gen_tokens: int,
    repeats: int,
    warmup_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run `repeats` formal measurements for one `(arm, length)` with strict init/steady separation."""
    seq_len = int(prompt.shape[1])
    max_cache_len = seq_len + gen_tokens + warmup_steps + 16
    prefill_cp = torch.arange(seq_len, device=device, dtype=torch.long)

    wall_ms_list: list[float] = []
    cuda_ms_list: list[float] = []
    ttft_ms_list: list[float] = []
    e2e_steady_ms_list: list[float] = []
    e2e_cold_start_ms_list: list[float] = []
    jit_warmup_list: list[float] = []
    graph_capture_list: list[float] = []
    graph_alloc_mib_list: list[float] = []
    graph_res_mib_list: list[float] = []
    static_cache_mib_list: list[float] = []
    peak_alloc_mib_list: list[float] = []
    peak_res_mib_list: list[float] = []
    audits: list[dict[str, Any]] = []

    for rep in range(repeats):
        gc.collect()
        torch.cuda.empty_cache()
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        if backend is not None and hasattr(backend, "reset_state"):
            backend.reset_state()

        cache = StaticCache(config=model.config, max_cache_len=max_cache_len)

        synchronize(device)
        t_p0 = time.perf_counter()
        out_pre = model(
            input_ids=prompt,
            cache_position=prefill_cp,
            use_cache=True,
            logits_to_keep=1,
            **{cache_argument: cache},
        )
        first_tok = out_pre.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()
        synchronize(device)
        ttft_ms = (time.perf_counter() - t_p0) * 1000.0
        static_cache_mib_list.append(_measure_static_cache_mib(cache))

        runner = AuditedFullModelGraphRunner(
            model,
            cache=cache,
            cache_argument=cache_argument,
            device=device,
            capture_logits=False,
        )
        audit = runner.capture(first_tok, start_pos=seq_len, warmup_steps=warmup_steps)
        if not audit.captured or audit.fallback_to_eager:
            raise RuntimeError(
                f"Full-Model CUDA Graph capture failed for {arm_name} L={seq_len} rep={rep}: {audit}"
            )
        jit_warmup_list.append(runner.jit_warmup_ms)
        graph_capture_list.append(runner.graph_capture_ms)
        graph_alloc_mib_list.append(runner.graph_dedicated_alloc_mib)
        graph_res_mib_list.append(runner.graph_dedicated_reserved_mib)

        tok_buf = torch.empty((gen_tokens,), device=device, dtype=torch.long)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        synchronize(device)
        t_d0 = time.perf_counter()
        ev_s.record()
        for step in range(gen_tokens):
            out_tok = runner.replay()
            tok_buf[step] = out_tok.squeeze()
        ev_e.record()
        synchronize(device)
        decode_total_wall_ms = (time.perf_counter() - t_d0) * 1000.0
        decode_total_cuda_ms = float(ev_s.elapsed_time(ev_e))

        wall_ms_per_tok = decode_total_wall_ms / gen_tokens
        cuda_ms_per_tok = decode_total_cuda_ms / gen_tokens
        e2e_steady_ms = ttft_ms + decode_total_wall_ms
        e2e_cold_start_ms = ttft_ms + runner.jit_warmup_ms + runner.graph_capture_ms + decode_total_wall_ms

        wall_ms_list.append(wall_ms_per_tok)
        cuda_ms_list.append(cuda_ms_per_tok)
        ttft_ms_list.append(ttft_ms)
        e2e_steady_ms_list.append(e2e_steady_ms)
        e2e_cold_start_ms_list.append(e2e_cold_start_ms)
        peak_alloc_mib_list.append(torch.cuda.max_memory_allocated(device) / (1024.0**2))
        peak_res_mib_list.append(torch.cuda.max_memory_reserved(device) / (1024.0**2))
        audits.append(runner.audit.as_dict())

        del runner, cache, out_pre, tok_buf
        gc.collect()
        torch.cuda.empty_cache()

    wall_stats = _summarize_samples(wall_ms_list)
    med_wall = wall_stats["median"]
    return {
        "status": "ok",
        "seq_len": seq_len,
        "gen_tokens": gen_tokens,
        "repeats": repeats,
        "decode_wall_ms_per_tok": wall_stats,
        "decode_cuda_event_ms_per_tok": _summarize_samples(cuda_ms_list),
        "decode_tok_s_median": round(1000.0 / max(1e-6, float(med_wall)), 2),
        "ttft_ms": _summarize_samples(ttft_ms_list),
        "e2e_steady_ms": _summarize_samples(e2e_steady_ms_list),
        "e2e_cold_start_ms": _summarize_samples(e2e_cold_start_ms_list),
        "e2e_definition": {
            "e2e_steady_ms": "TTFT + steady-state decode (excludes JIT warmup and CUDA Graph capture; warm-serving latency)",
            "e2e_cold_start_ms": "TTFT + JIT/warmup + CUDA Graph capture + decode (includes full cold-start initialization)",
        },
        "init_timings_excluded_from_decode": {
            "first_repeat_jit_warmup_ms": round(jit_warmup_list[0], 3),
            "steady_repeat_warmup_ms": _summarize_samples(jit_warmup_list[1:] or jit_warmup_list),
            "graph_capture_ms": _summarize_samples(graph_capture_list),
        },
        "memory_mib": {
            "peak_allocated_mib": round(max(peak_alloc_mib_list), 2),
            "peak_reserved_mib": round(max(peak_res_mib_list), 2),
            "static_cache_alloc_mib": round(statistics.median(static_cache_mib_list), 2),
            "graph_dedicated_alloc_mib": round(statistics.median(graph_alloc_mib_list), 2),
            "graph_dedicated_reserved_mib": round(statistics.median(graph_res_mib_list), 2),
        },
        "graph_audit_summary": {
            "all_captured": all(a["captured"] for a in audits),
            "any_fallback_to_eager": any(a["fallback_to_eager"] for a in audits),
            "replays_per_repeat": [a["graph_replay_count"] for a in audits],
        },
    }


def evaluate_quality_gate(
    report: Mapping[str, Any],
    *,
    max_triton_fp32_diff: float = 2e-2,
    max_kv_diff: float = 1e-4,
    max_idx_diff: float = 1e-4,
) -> dict[str, Any]:
    """Explicit quality gate decoupled from process exit status (`process_status: ok`)."""
    failed: list[str] = []

    # 1. Audit #1 Triton Dense numerical parity vs FP32 reference
    a1_lengths = report.get("audit1_dense_dispatch_probe", {}).get("lengths", {})
    a1_ok = bool(a1_lengths)
    for l_key, entry in a1_lengths.items():
        diff = float(entry.get("triton_vs_fp32_ref_max_abs_diff", float("inf")))
        if diff > max_triton_fp32_diff:
            a1_ok = False
            failed.append(f"audit1_triton_diff_exceeded[L={l_key}]: {diff} > {max_triton_fp32_diff}")

    # 2. All benchmark runs captured without Eager fallback
    bench_ok = True
    benches = report.get("stage_b_optimized_benchmarks", {})
    for arm_name, per_len in benches.items():
        for l_key, entry in per_len.items():
            ga = entry.get("graph_audit_summary", {})
            if not ga.get("all_captured", False) or ga.get("any_fallback_to_eager", True):
                bench_ok = False
                failed.append(f"bench_graph_capture_failed[{arm_name}, L={l_key}]")

    # 3. Audit #4 parity & retrieval checks
    cases = report.get("audit4_parity_and_tasks", {}).get("cases", {})
    tok_ok = bool(cases)
    gdn_ok = bool(cases)
    kv_ok = bool(cases)
    sel_ok = bool(cases)
    needle_ok = True
    for case_key, arms in cases.items():
        is_needle = "needle" in case_key
        for arm_name, entry in arms.items():
            ga = entry.get("graph_audit", {})
            if not ga.get("captured", False) or ga.get("fallback_to_eager", True):
                bench_ok = False
                failed.append(f"parity_graph_capture_failed[{case_key}, {arm_name}]")
            if not entry.get("exact_token_match", False):
                tok_ok = False
                failed.append(
                    f"token_mismatch[{case_key}, {arm_name}]: "
                    f"{entry.get('matched_tokens')}/{entry.get('total_tokens')} "
                    f"(first_mismatch={entry.get('first_mismatch_step')})"
                )
            if not entry.get("gdn_state_parity", {}).get("bit_exact", False):
                gdn_ok = False
                failed.append(
                    f"gdn_not_bit_exact[{case_key}, {arm_name}]: "
                    f"max_abs_diff={entry.get('gdn_state_parity', {}).get('max_abs_diff')}"
                )
            kv_diff = float(entry.get("main_kv_update_parity", {}).get("max_abs_diff", float("inf")))
            if kv_diff > max_kv_diff:
                kv_ok = False
                failed.append(f"main_kv_diff_exceeded[{case_key}, {arm_name}]: {kv_diff}")
            if "indexer_cache_update_parity" in entry:
                idx_diff = float(
                    entry["indexer_cache_update_parity"].get("max_abs_diff", float("inf"))
                )
                if idx_diff > max_idx_diff:
                    kv_ok = False
                    failed.append(f"indexer_cache_diff_exceeded[{case_key}, {arm_name}]: {idx_diff}")
            for sel_key in ("selected_positions_step0", "selected_positions_last"):
                if sel_key in entry and not entry[sel_key].get("exact_match", False):
                    sel_ok = False
                    failed.append(
                        f"{sel_key}_mismatch[{case_key}, {arm_name}]: "
                        f"mean_jaccard={entry[sel_key].get('mean_jaccard')}"
                    )
            if is_needle:
                pf_e = bool(entry.get("passkey_found_eager", False))
                pf_g = bool(entry.get("passkey_found_graph", False))
                if not pf_g or pf_e != pf_g:
                    needle_ok = False
                    failed.append(
                        f"needle_passkey_failed[{case_key}, {arm_name}]: "
                        f"eager={pf_e}, graph={pf_g}"
                    )

    checks = {
        "audit1_triton_dense_parity_ok": a1_ok,
        "all_graphs_captured_no_fallback": bench_ok,
        "all_parity_exact_token_match": tok_ok,
        "all_gdn_state_bit_exact": gdn_ok,
        "all_cache_updates_exact": kv_ok,
        "all_selected_positions_exact": sel_ok,
        "all_needle_passkey_graph_found": needle_ok,
    }
    return {
        "passed": len(failed) == 0 and all(checks.values()),
        "checks": checks,
        "failed_checks": failed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/vol/models"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/vol/checkpoints/runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt"),
    )
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384, 32768]
    )
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--parity-lengths", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--parity-gen-tokens", type=int, default=128)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        help="Exit non-zero (2) if quality_gate.passed is False (artifacts are still written first).",
    )
    args = parser.parse_args()

    if args.smoke:
        args.lengths = [4096, 32768]
        args.gen_tokens = 32
        args.repeats = 2
        args.parity_lengths = [4096]
        args.parity_gen_tokens = 32

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.perf_counter()

    host = HOSTS["qwen35-9b"]
    model_dir = args.model_root / host.repo / host.revision
    ckpt_sha256 = _sha256_file(args.checkpoint) if args.checkpoint.exists() else None
    _log(t0, f"Loading Qwen3.5-9B-Base from {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    text_cfg = model.config.get_text_config(decoder=True)
    vocab_size = int(text_cfg.vocab_size)
    num_q_heads = int(text_cfg.num_attention_heads)
    num_kv_heads = int(text_cfg.num_key_value_heads)
    head_dim = int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // num_q_heads))
    full_attn_layers = [
        i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"
    ]

    audit1 = run_audit1_dense_dispatch_probe(
        device=device,
        lengths=args.lengths,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_full_layers=len(full_attn_layers),
        t0=t0,
    )

    bank, _meta = IndexerBank.load_checkpoint(args.checkpoint, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "mode": "smoke" if args.smoke else "formal_stage_b_optimized",
        "gpu_name": torch.cuda.get_device_name(device),
        "model": {
            "repo": host.repo,
            "revision": host.revision,
            "dtype": "bfloat16",
            "full_attention_layers": full_attn_layers,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
        },
        "indexer_checkpoint": {
            "path": str(args.checkpoint),
            "sha256": ckpt_sha256,
            "token_budget_K": 512,
            "candidate_budget_C": 2048,
            "block_size_r": int(bank.config.block_size),
        },
        "protocol": {
            "lengths": args.lengths,
            "gen_tokens": args.gen_tokens,
            "repeats": args.repeats,
            "warmup_steps": args.warmup_steps,
            "timing_method": "wall_clock_and_cuda_event_zero_cupti",
            "excluded_modes": ["partial_graph"],
            "excluded_modes_reason": "Partial Graph exhibited token mismatch at L=16384 on HHSA & Independent QSA in b1b1b23.",
        },
        "audit6_complexity_note": (
            "Near-constant 2K-32K Decode latency is NOT O(1) asymptotic complexity. "
            "Indexer block scoring scales linearly O(L/r) with a small constant factor "
            "(1 KV head, r=4 stride, 4 leaders in selective_g4), keeping scoring time sub-millisecond "
            "through 32K while Main KV attention remains bounded to K=512 tokens."
        ),
        "audit7_p0_2_attribution": {
            "standalone_kernel_speedup_b1b1b23": {
                "L4096": "0.94x (0.4259ms -> 0.4535ms)",
                "L16384": "0.97x (0.4338ms -> 0.4465ms)",
                "L32768": "1.01x (0.4451ms -> 0.4426ms)",
            },
            "graph_enablement_contribution": (
                "P0-2's primary measured value is enabling Whole-Model CUDA Graph capture "
                "(eliminating torch.nonzero, dynamic shapes, and Python dict/host syncs), "
                "which unlocked the 71.885ms -> 16.204ms (4.44x) speedup at 32K rather than "
                "standalone Eager kernel speedup."
            ),
        },
        "audit1_dense_dispatch_probe": audit1,
        "stage_b_optimized_benchmarks": {
            "dense_bf16_hf_static_graph": {},
            "dense_bf16_triton_splitk_graph": {},
            "independent_qsa_mode_e": {},
            "hhsa_selective_g4_mode_e": {},
        },
        "audit4_parity_and_tasks": {},
    }

    # One-time global model JIT compile warmup (fla / causal_conv1d / Triton) excluded from Arm 1 TTFT
    _log(t0, "Running one-time global model JIT warmup (L=512 prefill + 2 decode steps)...")
    synchronize(device)
    t_jit0 = time.perf_counter()
    with torch.inference_mode():
        jit_prompt = synthesize_prompt(512, vocab_size=vocab_size, seed=0, device=device)
        jit_cache = StaticCache(config=model.config, max_cache_len=544)
        jit_out = model(
            input_ids=jit_prompt,
            cache_position=torch.arange(512, device=device, dtype=torch.long),
            use_cache=True,
            logits_to_keep=1,
            **{host.cache_argument: jit_cache},
        )
        jit_tok = jit_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for s in range(2):
            jit_out = model(
                input_ids=jit_tok,
                cache_position=torch.tensor([512 + s], device=device, dtype=torch.long),
                use_cache=True,
                logits_to_keep=1,
                **{host.cache_argument: jit_cache},
            )
            jit_tok = jit_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del jit_prompt, jit_cache, jit_out, jit_tok
    synchronize(device)
    global_jit_compile_ms = round((time.perf_counter() - t_jit0) * 1000.0, 3)
    gc.collect()
    torch.cuda.empty_cache()
    _log(t0, f"Global model JIT warmup finished in {global_jit_compile_ms:.1f} ms")

    report["global_model_jit_compile_ms"] = global_jit_compile_ms

    _log(t0, "=== Arm 1/4: dense_bf16_hf_static_graph (Native HF StaticCache SDPA + Graph) ===")
    for seq_len in args.lengths:
        prompt = synthesize_prompt(seq_len, vocab_size=vocab_size, seed=42, device=device)
        res = run_arm_length_benchmark(
            model=model,
            arm_name="dense_bf16_hf_static_graph",
            backend=None,
            prompt=prompt,
            cache_argument=host.cache_argument,
            gen_tokens=args.gen_tokens,
            repeats=args.repeats,
            warmup_steps=args.warmup_steps,
            device=device,
        )
        report["stage_b_optimized_benchmarks"]["dense_bf16_hf_static_graph"][str(seq_len)] = res
        _log(
            t0,
            f"dense_bf16_hf_static_graph L={seq_len}: "
            f"med={res['decode_wall_ms_per_tok']['median']}ms/tok "
            f"p95={res['decode_wall_ms_per_tok']['p95']}ms "
            f"TTFT={res['ttft_ms']['median']}ms "
            f"PeakAlloc={res['memory_mib']['peak_allocated_mib']}MiB "
            f"GraphMem={res['memory_mib']['graph_dedicated_alloc_mib']}MiB",
        )

    adapter = Qwen35Adapter()
    adapter.install(model)

    _log(t0, "=== Arm 2/4: dense_bf16_triton_splitk_graph (Fair Split-K Triton Dense + Graph) ===")
    dense_triton_backend = StaticDenseTritonGraphBackend(
        num_q_heads=num_q_heads, head_dim=head_dim, device=device, num_splits=16
    )
    adapter.set_attention_backend(dense_triton_backend)
    for seq_len in args.lengths:
        prompt = synthesize_prompt(seq_len, vocab_size=vocab_size, seed=42, device=device)
        res = run_arm_length_benchmark(
            model=model,
            arm_name="dense_bf16_triton_splitk_graph",
            backend=dense_triton_backend,
            prompt=prompt,
            cache_argument=host.cache_argument,
            gen_tokens=args.gen_tokens,
            repeats=args.repeats,
            warmup_steps=args.warmup_steps,
            device=device,
        )
        report["stage_b_optimized_benchmarks"]["dense_bf16_triton_splitk_graph"][str(seq_len)] = res
        _log(
            t0,
            f"dense_bf16_triton_splitk_graph L={seq_len}: "
            f"med={res['decode_wall_ms_per_tok']['median']}ms/tok "
            f"p95={res['decode_wall_ms_per_tok']['p95']}ms "
            f"TTFT={res['ttft_ms']['median']}ms "
            f"PeakAlloc={res['memory_mib']['peak_allocated_mib']}MiB "
            f"GraphMem={res['memory_mib']['graph_dedicated_alloc_mib']}MiB",
        )

    for arm_idx, (arm_name, f2l) in enumerate(
        (("independent_qsa_mode_e", {}), ("hhsa_selective_g4_mode_e", DEFAULT_F2L)), start=3
    ):
        _log(t0, f"=== Arm {arm_idx}/4: {arm_name} ===")
        for seq_len in args.lengths:
            prompt = synthesize_prompt(seq_len, vocab_size=vocab_size, seed=42, device=device)
            max_cache_len = seq_len + args.gen_tokens + args.warmup_steps + 16
            sparse_backend = StaticFusedSparseBackend(
                indexer_bank=bank,
                full_attention_layers=full_attn_layers,
                follower_to_leader=f2l,
                max_cache_len=max_cache_len,
                token_budget=512,
                candidate_budget=2048,
                mandatory_sink_blocks=1,
                dtype=torch.bfloat16,
                device=device,
            )
            adapter.set_attention_backend(sparse_backend)
            res = run_arm_length_benchmark(
                model=model,
                arm_name=arm_name,
                backend=sparse_backend,
                prompt=prompt,
                cache_argument=host.cache_argument,
                gen_tokens=args.gen_tokens,
                repeats=args.repeats,
                warmup_steps=args.warmup_steps,
                device=device,
            )
            report["stage_b_optimized_benchmarks"][arm_name][str(seq_len)] = res
            _log(
                t0,
                f"{arm_name} L={seq_len}: "
                f"med={res['decode_wall_ms_per_tok']['median']}ms/tok "
                f"p95={res['decode_wall_ms_per_tok']['p95']}ms "
                f"TTFT={res['ttft_ms']['median']}ms "
                f"PeakAlloc={res['memory_mib']['peak_allocated_mib']}MiB "
                f"GraphMem={res['memory_mib']['graph_dedicated_alloc_mib']}MiB",
            )
            del sparse_backend
            gc.collect()
            torch.cuda.empty_cache()

    _log(t0, "=== Audit #4: Natural Prose & Needle Retrieval Parity (Eager vs Graph Replay) ===")
    report["audit4_parity_and_tasks"] = run_audit4_parity_and_tasks(
        model=model,
        adapter=adapter,
        tokenizer=tokenizer,
        bank=bank,
        full_attn_layers=full_attn_layers,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        cache_argument=host.cache_argument,
        parity_lengths=args.parity_lengths,
        gen_tokens=args.parity_gen_tokens,
        device=device,
        t0=t0,
    )

    report["process_status"] = "ok"
    report["quality_gate"] = evaluate_quality_gate(report)

    out_path = args.out_dir / "s1_stage_b_optimized.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    gate_str = "PASS" if report["quality_gate"]["passed"] else "FAIL"
    _log(
        t0,
        f"Wrote {out_path} ({out_path.stat().st_size} bytes) | "
        f"process_status=ok | QUALITY_GATE={gate_str} "
        f"(failed={len(report['quality_gate']['failed_checks'])})",
    )
    if args.fail_on_gate and not report["quality_gate"]["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
