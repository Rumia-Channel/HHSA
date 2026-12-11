"""Phase 7 end-to-end sparse benchmark: Dense SDPA vs HHSA dense-mask vs HHSA Triton.

Measures unmodified Dense SDPA and HHSA attention backends through a real host
backbone (``Qwen3Adapter`` or a hybrid adapter resolved by
:func:`hhsa.training.host_loading.load_host_backbone`) with a fixed prompt,
prefill, TTFT, single-token decode, end-to-end generation, peak VRAM, and the
KV/candidate memory breakdown required by ``AGENTS.md`` Section 13.

The harness reports median and p95 latency after a GPU synchronize for every
repetition and records the exact SDPA / Triton availability state.  It never
asserts a speedup: values are measurements, and unavailable arms are recorded
as ``unavailable`` with a reason rather than silently falling back.
"""

from __future__ import annotations

import argparse
import gc
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    DynamicCache,
)

from hhsa.adapters.base import BaseModelAdapter
from hhsa.cache.hf_kivi_cache import (
    KIVI_CACHE_MODES,
    HFKiviDynamicCache,
    make_kivi_cache_for_mode,
)
from hhsa.cache.hybrid_kivi_cache import (
    HybridKiviDynamicCache,
    make_hybrid_kivi_cache_for_mode,
)
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalSparseAttentionBackend,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend
from hhsa.eval.phase7_portability import HOSTS
from hhsa.kernels.triton_sparse import triton_available
from hhsa.training.host_loading import load_host_backbone
from hhsa.utils.device import (
    empty_cache,
    get_device,
    get_environment_info,
    max_memory_allocated,
    max_memory_reserved,
    reset_peak_memory_stats,
    set_seed,
    synchronize,
)
from hhsa.utils.run_log import save_json

DEFAULT_LENGTHS = (2048, 4096, 8192, 16384, 32768)
DEFAULT_GEN_TOKENS = 128
DEFAULT_WARMUP = 5
DEFAULT_REPEATS = 20
DEFAULT_QUERY_CHUNK_SIZE = 256
DEFAULT_TOKEN_BUDGET = 512
DEFAULT_CANDIDATE_BUDGET = 2048
DEFAULT_BLOCK_SIZE = 4
DEFAULT_GROUP_SIZE = 4
DEFAULT_MODEL_REPO = "Qwen/Qwen3-0.6B-Base"
# Phase 0 pinned revision (configs/phase0.yaml); never an implicit moving target.
DEFAULT_MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SPARSE_MODES = ("qsa", "hierarchical", "phase5")
# Wave 1 Step 1c opt-in hybrid runtime (K-1) and BF16 Indexer inference (J3-BF16).
PREFILL_MODES = ("sparse", "dense_sdpa")
INDEXER_DTYPES = ("float32", "bfloat16")
INDEXER_TORCH_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
# Phase 6 Step 3b opt-in real KV replacement (default keeps BF16 `DynamicCache`).
KV_CACHE_MODES = ("bf16",) + tuple(KIVI_CACHE_MODES)
DEFAULT_KIVI_GROUP_SIZE = 64
DEFAULT_KIVI_RECENT_WINDOW = 128
DEFAULT_KIVI_SINK_TOKENS = 4
DENSE_ARM = "dense_sdpa"
DENSE_MASK_ARM = "hhsa_dense_mask"
TRITON_ARM = "hhsa_triton"

DenseFactory = Callable[[], tuple[torch.nn.Module, Any | None]]
HhsaFactory = Callable[[], tuple[torch.nn.Module, Any | None, BaseModelAdapter]]
CacheFactory = Callable[[], Any]


def cache_forward_kwargs(cache_argument: str, cache: Any | None) -> dict[str, Any]:
    """Return the host-specific cache keyword argument for a model forward call.

    In-tree hosts (``Qwen3.5``, ``Gemma 4``) expose the cache as ``cache``; older
    remote-code hosts (``LFM3``) expect ``past_key_values``. The registry's
    ``Host.cache_argument`` is the single source of truth for both this kwarg and
    the output attribute looked up after each call.
    """
    if cache is None:
        return {}
    return {str(cache_argument): cache}


def language_model_config(config: Any) -> Any:
    """Resolve the text sub-config of a multimodal host (e.g. ``Gemma4Config``).

    Multimodal wrappers keep ``vocab_size``/``max_position_embeddings`` on their
    language-model sub-config only, so benchmark geometry must be read there.
    """
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        try:
            text_config = getter(decoder=True)
        except TypeError:  # pragma: no cover - older transformers without decoder=
            text_config = getter()
        if text_config is not None:
            return text_config
    return config


def parse_lengths(raw: Sequence[int] | None) -> list[int]:
    """Validate and normalize benchmark lengths, keeping order and dropping duplicates."""
    if raw is None:
        return list(DEFAULT_LENGTHS)
    lengths: list[int] = []
    for value in raw:
        length = int(value)
        if length < 1:
            raise ValueError(f"length must be positive, got {length}")
        if length not in lengths:
            lengths.append(length)
    if not lengths:
        raise ValueError("at least one benchmark length is required")
    return lengths


def summarize_ms(samples: Sequence[float]) -> dict[str, float]:
    """Return median/p95/mean/min/max for a non-empty latency sample list."""
    if not samples:
        raise ValueError("cannot summarize an empty latency sample")
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95.0)),
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(arr.size),
    }


def synthesize_prompt(
    length: int,
    *,
    vocab_size: int,
    seed: int,
    device: torch.device,
) -> torch.LongTensor:
    """Build a deterministic token-id prompt without downloading any evaluation data."""
    if length < 1:
        raise ValueError(f"length must be positive, got {length}")
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    ids = torch.randint(2, int(vocab_size), (1, int(length)), generator=generator, dtype=torch.long)
    return ids.to(device)


def measure_cache_kv_bytes(cache: DynamicCache) -> tuple[int, int]:
    """Measure K/V tensor bytes and cached sequence length for a ``DynamicCache``."""
    total_bytes = 0
    seq_len = 0
    layers = getattr(cache, "layers", None)
    if layers:
        for layer in layers:
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is not None:
                total_bytes += int(keys.numel() * keys.element_size())
                seq_len = int(keys.shape[-2])
            if values is not None:
                total_bytes += int(values.numel() * values.element_size())
        return total_bytes, seq_len
    # Legacy DynamicCache fallback.
    for key, value in zip(getattr(cache, "key_cache", []), getattr(cache, "value_cache", [])):
        total_bytes += int(key.numel() * key.element_size())
        total_bytes += int(value.numel() * value.element_size())
        seq_len = int(key.shape[-2])
    return total_bytes, seq_len


def _indexer_cache_bytes(adapter: BaseModelAdapter | None, cache: DynamicCache) -> int | None:
    if adapter is None:
        return 0
    caches = getattr(adapter, "_indexer_caches", None)
    if caches is None:
        return None
    state = caches.get(cache)
    return 0 if state is None else int(state.memory_bytes())


def _candidate_cache_peak_bytes(adapter: BaseModelAdapter | None, cache: DynamicCache) -> int | None:
    if adapter is None:
        return 0
    getter = getattr(adapter, "get_candidate_cache", None)
    if getter is None:
        return None
    candidate_cache = getter(cache)
    return 0 if candidate_cache is None else int(candidate_cache.peak_memory_bytes())


def _memory_breakdown(
    cache: DynamicCache | HFKiviDynamicCache, adapter: BaseModelAdapter | None
) -> dict[str, int | float | str | None]:
    if isinstance(cache, (HFKiviDynamicCache, HybridKiviDynamicCache)):
        # Phase 6 Step 3b / Phase 8A Hybrid KIVI: exact resident KIVI bytes (sink + payload +
        # scales + zero points + residual) and the exact BF16 counterfactual. No duplicate BF16.
        live = int(cache.live_bytes())
        uncompressed = int(cache.uncompressed_equivalent_bytes())
        kv_len = max(
            (int(cache.kivi.tokens(layer)) for layer in cache.kivi.layers), default=0
        )
        per_token = (live / kv_len) if kv_len > 0 else None
        out: dict[str, int | float | str | None] = {
            "main_kv_bytes": live,
            "indexer_kv_bytes": _indexer_cache_bytes(adapter, cache),
            "candidate_cache_peak_bytes": _candidate_cache_peak_bytes(adapter, cache),
            "kv_len": kv_len,
            "main_kv_bytes_per_token": per_token,
            "kv_bytes_per_token": per_token,
            "kv_cache_mode": cache.mode_name,
            "kv_cache_live_bytes": live,
            "kv_uncompressed_equivalent_bytes": uncompressed,
            "kv_compression_ratio": (uncompressed / live) if live > 0 else None,
        }
        if isinstance(cache, HybridKiviDynamicCache):
            out["gdn_state_bytes"] = int(cache.gdn_state_bytes())
            out["total_cache_live_bytes"] = int(cache.total_live_bytes())
        return out
    main_kv_bytes, kv_len = measure_cache_kv_bytes(cache)
    indexer_kv_bytes = _indexer_cache_bytes(adapter, cache)
    candidate_peak = _candidate_cache_peak_bytes(adapter, cache)
    kv_bytes_per_token = (main_kv_bytes / kv_len) if kv_len > 0 else None
    return {
        "main_kv_bytes": int(main_kv_bytes),
        "indexer_kv_bytes": indexer_kv_bytes,
        "candidate_cache_peak_bytes": candidate_peak,
        "kv_len": int(kv_len),
        "main_kv_bytes_per_token": kv_bytes_per_token,
        "kv_bytes_per_token": kv_bytes_per_token,
    }


@torch.inference_mode()
def run_generation_once(
    model: torch.nn.Module,
    input_ids: torch.LongTensor,
    *,
    gen_tokens: int,
    device: torch.device,
    adapter: BaseModelAdapter | None = None,
    cache_factory: CacheFactory | None = None,
    cache_argument: str = "cache",
) -> dict[str, Any]:
    """Run one prefill + greedy generation pass and return synchronized timings.

    `cache_factory` is opt-in: `None` keeps the accepted BF16 `DynamicCache` path. Phase 6
    Step 3b passes an `HFKiviDynamicCache` factory so the HHSA arms replace the KV cache
    instead of holding a second BF16 copy next to a quantized payload. `cache_argument`
    selects the host-specific cache kwarg/output attribute (`cache` for Gemma 4 and
    Qwen3.5, `past_key_values` for remote-code LFM3).
    """
    if gen_tokens < 1:
        raise ValueError(f"gen_tokens must be >= 1, got {gen_tokens}")
    cache = cache_factory() if cache_factory is not None else DynamicCache(config=model.config)
    synchronize(device)

    started = time.perf_counter()
    output = model(
        input_ids=input_ids,
        use_cache=True,
        logits_to_keep=1,
        **cache_forward_kwargs(cache_argument, cache),
    )
    # Keep whichever cache the host actually populated (same object for the standard
    # path; the authoritative cache class for remote-code hosts that wrap/replace it).
    returned_cache = getattr(output, cache_argument, None)
    if returned_cache is not None:
        cache = returned_cache
    synchronize(device)
    prefill_end = time.perf_counter()

    next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    synchronize(device)
    ttft_end = time.perf_counter()

    decode_ms: list[float] = []
    for _ in range(gen_tokens - 1):
        step_start = time.perf_counter()
        output = model(
            input_ids=next_token,
            use_cache=True,
            logits_to_keep=1,
            **cache_forward_kwargs(cache_argument, cache),
        )
        returned_cache = getattr(output, cache_argument, None)
        if returned_cache is not None:
            cache = returned_cache
        next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        synchronize(device)
        decode_ms.append((time.perf_counter() - step_start) * 1000.0)
    end = time.perf_counter()

    memory = _memory_breakdown(cache, adapter)
    del cache, output
    return {
        "prefill_ms": (prefill_end - started) * 1000.0,
        "ttft_ms": (ttft_end - started) * 1000.0,
        "e2e_ms": (end - started) * 1000.0,
        "decode_ms": decode_ms,
        "memory": memory,
    }


def _effective_length(length: int, max_positions: int, gen_tokens: int) -> int:
    limit = int(max_positions) - int(gen_tokens)
    if limit < 1:
        raise ValueError(
            f"max_position_embeddings={max_positions} leaves no room for gen_tokens={gen_tokens}"
        )
    return min(int(length), limit)


def benchmark_arm(
    model: torch.nn.Module,
    *,
    lengths: Sequence[int],
    gen_tokens: int,
    warmup: int,
    repeats: int,
    device: torch.device,
    seed: int,
    adapter: BaseModelAdapter | None = None,
    cache_factory: CacheFactory | None = None,
    kv_cache_mode: str = "bf16",
    cache_argument: str = "cache",
) -> dict[str, Any]:
    """Measure one arm across lengths; per-length OOM/errors are recorded, never raised."""
    text_config = language_model_config(model.config)
    max_positions = getattr(text_config, "max_position_embeddings", None)
    if max_positions is None:
        max_positions = max(lengths) + gen_tokens
    max_positions = int(max_positions)
    vocab_size = int(text_config.vocab_size)
    rows: dict[str, Any] = {}
    for length in lengths:
        try:
            effective = _effective_length(length, max_positions, gen_tokens)
        except ValueError as exc:
            rows[str(length)] = {"requested_seq_len": int(length), "status": "invalid", "reason": str(exc)}
            continue

        prompt = synthesize_prompt(effective, vocab_size=vocab_size, seed=seed + int(length), device=device)
        try:
            for _ in range(max(0, int(warmup))):
                run_generation_once(
                    model,
                    prompt,
                    gen_tokens=gen_tokens,
                    device=device,
                    adapter=adapter,
                    cache_factory=cache_factory,
                    cache_argument=cache_argument,
                )
            synchronize(device)
            empty_cache(device)
            reset_peak_memory_stats(device)

            prefill: list[float] = []
            ttft: list[float] = []
            e2e: list[float] = []
            decode: list[float] = []
            memory: dict[str, Any] | None = None
            for _ in range(int(repeats)):
                measured = run_generation_once(
                    model,
                    prompt,
                    gen_tokens=gen_tokens,
                    device=device,
                    adapter=adapter,
                    cache_factory=cache_factory,
                    cache_argument=cache_argument,
                )
                prefill.append(measured["prefill_ms"])
                ttft.append(measured["ttft_ms"])
                e2e.append(measured["e2e_ms"])
                decode.extend(measured["decode_ms"])
                current = measured["memory"]
                if memory is None:
                    memory = current
                else:
                    memory["candidate_cache_peak_bytes"] = _max_or_none(
                        memory["candidate_cache_peak_bytes"], current["candidate_cache_peak_bytes"]
                    )
                    memory["main_kv_bytes"] = max(
                        int(memory["main_kv_bytes"]), int(current["main_kv_bytes"])
                    )
                    memory["indexer_kv_bytes"] = _max_or_none(
                        memory["indexer_kv_bytes"], current["indexer_kv_bytes"]
                    )
                    if "kv_cache_live_bytes" in current:
                        memory["kv_cache_live_bytes"] = max(
                            int(memory["kv_cache_live_bytes"]),
                            int(current["kv_cache_live_bytes"]),
                        )
                        memory["kv_uncompressed_equivalent_bytes"] = max(
                            int(memory["kv_uncompressed_equivalent_bytes"]),
                            int(current["kv_uncompressed_equivalent_bytes"]),
                        )
                        memory["kv_compression_ratio"] = (
                            int(memory["kv_uncompressed_equivalent_bytes"])
                            / int(memory["kv_cache_live_bytes"])
                            if int(memory["kv_cache_live_bytes"]) > 0
                            else None
                        )
                        kv_len = int(memory.get("kv_len", 0))
                        memory["main_kv_bytes_per_token"] = (
                            int(memory["main_kv_bytes"]) / kv_len if kv_len > 0 else None
                        )
                        memory["kv_bytes_per_token"] = memory["main_kv_bytes_per_token"]

            rows[str(length)] = {
                "requested_seq_len": int(length),
                "effective_input_len": int(effective),
                "gen_tokens": int(gen_tokens),
                "warmup": int(warmup),
                "repeats": int(repeats),
                "status": "ok",
                "prefill_ms": summarize_ms(prefill),
                "ttft_ms": summarize_ms(ttft),
                "decode_ms_per_token": summarize_ms(decode) if decode else None,
                "e2e_ms": summarize_ms(e2e),
                "peak_allocated_vram_bytes": max_memory_allocated(device),
                "peak_reserved_vram_bytes": max_memory_reserved(device),
                "memory": memory,
            }
            if kv_cache_mode != "bf16":
                rows[str(length)]["kv_cache_mode"] = kv_cache_mode
                rows[str(length)]["peak_vram_bytes"] = rows[str(length)][
                    "peak_allocated_vram_bytes"
                ]
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            empty_cache(device)
            message = str(exc)
            lowered = message.lower()
            is_oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in lowered
            rows[str(length)] = {
                "requested_seq_len": int(length),
                "effective_input_len": int(effective),
                "gen_tokens": int(gen_tokens),
                "status": "oom" if is_oom else "error",
                "reason": f"{type(exc).__name__}: {message}",
                "prefill_ms": None,
                "ttft_ms": None,
                "decode_ms_per_token": None,
                "e2e_ms": None,
                "peak_allocated_vram_bytes": max_memory_allocated(device),
                "peak_reserved_vram_bytes": max_memory_reserved(device),
                "memory": None,
            }
        empty_cache(device)
    succeeded = any(row.get("status") == "ok" for row in rows.values())
    return {"status": "ok" if succeeded else "error", "lengths": rows}


def _max_or_none(*values: int | None) -> int | None:
    """Return the maximum non-None value, or None when every input is None."""
    present = [int(value) for value in values if value is not None]
    return max(present) if present else None


def _json_safe(value: Any) -> Any:
    """Convert checkpoint metadata into JSON-serializable primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def build_sparse_backend(
    mode: str,
    bank: IndexerBank,
    *,
    core_kernel: str,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
    group_size: int = DEFAULT_GROUP_SIZE,
    follower_mode: str = "reuse",
    layer_mode_overrides: dict[int, str] | None = None,
    follower_to_leader: dict[int, int] | None = None,
    mandatory_sink_blocks: int = 1,
    warmup_full_layers: int = 0,
    fast_runtime: bool = False,
    strict_validation: bool = True,
    prefill_mode: str = "sparse",
) -> Any:
    """Instantiate the requested HHSA backend family with a shared IndexerBank."""
    if prefill_mode not in PREFILL_MODES:
        raise ValueError(f"prefill_mode must be one of {PREFILL_MODES}, got {prefill_mode!r}")
    if prefill_mode != "sparse" and mode != "phase5":
        raise ValueError(
            f"prefill_mode={prefill_mode!r} is only supported with mode='phase5', got {mode!r}"
        )
    if mode == "qsa":
        return IndexedSparseAttentionBackend(
            bank, int(token_budget), core_kernel=core_kernel
        )
    if mode == "hierarchical":
        config = HierarchicalConfig(
            group_size=int(group_size),
            candidate_budget=int(candidate_budget),
            token_budget=int(token_budget),
            warmup_full_layers=int(warmup_full_layers),
            mandatory_sink_blocks=int(mandatory_sink_blocks),
        )
        return HierarchicalSparseAttentionBackend(bank, config, core_kernel=core_kernel)
    if mode == "phase5":
        config = Phase5Config(
            group_size=int(group_size),
            candidate_budget=int(candidate_budget),
            token_budget=int(token_budget),
            warmup_full_layers=int(warmup_full_layers),
            mandatory_sink_blocks=int(mandatory_sink_blocks),
            default_follower_mode=str(follower_mode),
            layer_mode_overrides=dict(layer_mode_overrides) if layer_mode_overrides else None,
            follower_to_leader=dict(follower_to_leader) if follower_to_leader else None,
            fast_runtime=bool(fast_runtime),
            strict_validation=bool(strict_validation),
            prefill_mode=str(prefill_mode),
        )
        return Phase5ReuseBackend(bank, config, core_kernel=core_kernel)
    raise ValueError(f"Unknown sparse mode {mode!r}; expected one of {SPARSE_MODES}")


def _random_indexer_bank(
    adapter: BaseModelAdapter,
    model: torch.nn.Module,
    *,
    device: torch.device,
    block_size: int,
    seed: int,
    indexer_dtype: torch.dtype = torch.float32,
) -> IndexerBank:
    set_seed(seed)
    spec = adapter.get_model_spec(model)
    head_dim = min(64, int(spec.head_dim))
    if head_dim % 2 != 0:
        head_dim -= 1
    config = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=max(2, head_dim),
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=float(spec.rope_theta) if spec.rope_theta is not None else 1_000_000.0,
        block_size=int(block_size),
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(
        spec, config, sparse_layers=adapter.full_attention_layers(model)
    )
    bank.eval().to(device=device, dtype=indexer_dtype)
    return bank


def _load_indexer_bank(
    checkpoint: Path | None,
    adapter: BaseModelAdapter,
    model: torch.nn.Module,
    *,
    device: torch.device,
    block_size: int,
    seed: int,
    indexer_dtype: torch.dtype = torch.float32,
) -> tuple[IndexerBank, dict[str, Any]]:
    if checkpoint is not None:
        bank, metadata = IndexerBank.load_checkpoint(checkpoint, map_location=device)
        bank.eval().to(device=device, dtype=indexer_dtype)
        return bank, dict(metadata)
    bank = _random_indexer_bank(
        adapter,
        model,
        device=device,
        block_size=block_size,
        seed=seed,
        indexer_dtype=indexer_dtype,
    )
    return bank, {"source": "random_init", "quality": "not_evaluated"}


def _triton_runtime(device: torch.device) -> tuple[bool, str | None]:
    if not triton_available():
        return False, "Triton or CUDA is unavailable"
    if device.type != "cuda":
        return False, f"Triton fast path requires a CUDA device, got {device.type}"
    return True, None


def attach_comparisons(report: dict[str, Any]) -> None:
    """Attach measured sparse-vs-Dense-SDPA ratios; never synthesizes missing values."""
    comparison: dict[str, Any] = {}
    dense_rows = report["arms"].get(DENSE_ARM, {}).get("lengths", {})
    for length in report["lengths"]:
        key = str(length)
        dense = dense_rows.get(key)
        entry: dict[str, Any] = {}
        if dense is not None and dense.get("status") == "ok":
            for arm in (DENSE_MASK_ARM, TRITON_ARM):
                row = report["arms"].get(arm, {}).get("lengths", {}).get(key)
                if row is None or row.get("status") != "ok":
                    entry[arm] = None
                    continue
                speedup: dict[str, float | None] = {}
                for metric in ("prefill_ms", "ttft_ms", "e2e_ms", "decode_ms_per_token"):
                    base = dense.get(metric)
                    candidate = row.get(metric)
                    speedup[metric] = (
                        float(base["median"]) / float(candidate["median"])
                        if base is not None and candidate is not None and float(candidate["median"]) > 0
                        else None
                    )
                entry[arm] = {"speedup_vs_dense_sdpa": speedup}
        comparison[key] = entry
    report["comparison"] = comparison


def _default_dense_factory(
    *,
    host: str | None,
    model_repo: str,
    model_revision: str | None,
    model_root: Path | None,
    device: torch.device,
    dtype: torch.dtype,
) -> DenseFactory:
    def factory() -> tuple[torch.nn.Module, Any | None]:
        if host is None:
            local_dir = (
                model_root / model_repo / model_revision
                if model_root is not None and model_revision is not None
                else None
            )
            if local_dir is not None and local_dir.is_dir():
                model = AutoModelForCausalLM.from_pretrained(
                    local_dir,
                    local_files_only=True,
                    dtype=dtype,
                    attn_implementation="sdpa",
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_repo,
                    revision=model_revision,
                    dtype=dtype,
                    attn_implementation="sdpa",
                )
        else:
            if model_root is None:
                raise ValueError(f"host {host!r} requires --model-root with pinned local weights")
            pinned = HOSTS[host]
            model_dir = model_root / pinned.repo / pinned.revision
            if not model_dir.is_dir():
                raise ValueError(f"Pinned weights missing at {model_dir}")
            loader = AutoModelForCausalLM if pinned.remote_code else AutoModelForImageTextToText
            model = loader.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=pinned.remote_code,
                dtype=dtype,
                attn_implementation="sdpa",
            )
        return model.to(device).eval(), None

    return factory


def _default_hhsa_factory(
    *,
    host: str | None,
    model_repo: str,
    model_revision: str | None,
    model_root: Path | None,
    device: torch.device,
    dtype: torch.dtype,
    query_chunk_size: int | None,
    attn_implementation: str = "eager",
) -> HhsaFactory:
    def factory() -> tuple[torch.nn.Module, Any | None, BaseModelAdapter]:
        backbone = load_host_backbone(
            host_key=host,
            model_repo=model_repo,
            model_rev=model_revision,
            model_root=model_root,
            device=device,
            dtype=dtype,
            query_chunk_size=query_chunk_size,
            attn_implementation=attn_implementation,
        )
        return backbone.model.eval(), backbone.tokenizer, backbone.adapter

    return factory


def run_e2e_benchmark(
    *,
    out: Path,
    lengths: Sequence[int] | None = None,
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_REPEATS,
    mode: str = "qsa",
    checkpoint: Path | None = None,
    host: str | None = None,
    model_repo: str = DEFAULT_MODEL_REPO,
    model_revision: str | None = DEFAULT_MODEL_REVISION,
    model_root: Path | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    seed: int = 42,
    query_chunk_size: int | None = DEFAULT_QUERY_CHUNK_SIZE,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
    block_size: int = DEFAULT_BLOCK_SIZE,
    group_size: int = DEFAULT_GROUP_SIZE,
    follower_mode: str = "reuse",
    layer_mode_overrides: dict[int, str] | None = None,
    follower_to_leader: dict[int, int] | None = None,
    mandatory_sink_blocks: int = 1,
    fast_runtime: bool = False,
    strict_validation: bool = True,
    prefill_mode: str = "sparse",
    indexer_dtype: str = "float32",
    kv_cache_mode: str = "bf16",
    kivi_group_size: int = DEFAULT_KIVI_GROUP_SIZE,
    kivi_recent_window: int = DEFAULT_KIVI_RECENT_WINDOW,
    kivi_sink_tokens: int = DEFAULT_KIVI_SINK_TOKENS,
    skip_dense_mask: bool = False,
    skip_dense: bool = False,
    dense_factory: DenseFactory | None = None,
    hhsa_factory: HhsaFactory | None = None,
    indexer_bank: IndexerBank | None = None,
) -> dict[str, Any]:
    """Run the Phase 7 three-arm benchmark and write the JSON artifact to ``out``."""
    if mode not in SPARSE_MODES:
        raise ValueError(f"mode must be one of {SPARSE_MODES}, got {mode!r}")
    if prefill_mode not in PREFILL_MODES:
        raise ValueError(
            f"prefill_mode must be one of {PREFILL_MODES}, got {prefill_mode!r}"
        )
    if prefill_mode != "sparse" and mode != "phase5":
        raise ValueError(
            f"prefill_mode={prefill_mode!r} is only supported with mode='phase5', got {mode!r}"
        )
    if indexer_dtype not in INDEXER_DTYPES:
        raise ValueError(
            f"indexer_dtype must be one of {INDEXER_DTYPES}, got {indexer_dtype!r}"
        )
    if kv_cache_mode not in KV_CACHE_MODES:
        raise ValueError(
            f"kv_cache_mode must be one of {KV_CACHE_MODES}, got {kv_cache_mode!r}"
        )
    if kv_cache_mode != "bf16" and mode != "phase5":
        raise ValueError(
            f"kv_cache_mode={kv_cache_mode!r} is only supported with mode='phase5' "
            f"(Candidate E3 is wired through Phase5ReuseBackend), got {mode!r}"
        )
    if int(kivi_group_size) < 1:
        raise ValueError(f"kivi_group_size must be >= 1, got {kivi_group_size}")
    if int(kivi_recent_window) < 0:
        raise ValueError(f"kivi_recent_window must be >= 0, got {kivi_recent_window}")
    if int(kivi_sink_tokens) < 0:
        raise ValueError(f"kivi_sink_tokens must be >= 0, got {kivi_sink_tokens}")
    if kv_cache_mode in ("kivi_k8v4", "kivi_k4v4") and (
        int(kivi_group_size) < 2 or int(kivi_group_size) % 2 != 0
    ):
        raise ValueError(
            "INT4 KIVI modes require an even kivi_group_size >= 2, got "
            f"{kivi_group_size}"
        )
    bank_dtype = INDEXER_TORCH_DTYPES[str(indexer_dtype)]
    if int(gen_tokens) < 1:
        raise ValueError(f"gen_tokens must be >= 1, got {gen_tokens}")
    if int(warmup) < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if int(repeats) < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    normalized_lengths = parse_lengths(lengths)

    set_seed(seed)
    device = device if device is not None else get_device()
    if dtype is None:
        dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32
    if host is not None:
        if host not in HOSTS:
            raise ValueError(f"Unknown host {host!r}; registered hosts: {sorted(HOSTS)}")
        pinned = HOSTS[host]
        model_repo, model_revision = pinned.repo, pinned.revision
    # Host cache kwarg/output attribute (`cache` for Gemma 4 / Qwen3.5, the legacy
    # `past_key_values` for remote-code LFM3).
    cache_argument = "cache" if host is None else HOSTS[host].cache_argument
    dense_factory = dense_factory or _default_dense_factory(
        host=host,
        model_repo=model_repo,
        model_revision=model_revision,
        model_root=model_root,
        device=device,
        dtype=dtype,
    )
    # Wave 1 fast_runtime requires SDPA so Hugging Face passes attention_mask=None and
    # the adapter's all_valid_mask path stays valid. In-tree hosts can opt in; remote-code
    # backbones (LFM3) only implement eager attention and stay eager.
    hhsa_attn_impl = (
        "sdpa"
        if host is None or (fast_runtime and not HOSTS[host].remote_code)
        else "eager"
    )
    hhsa_factory = hhsa_factory or _default_hhsa_factory(
        host=host,
        model_repo=model_repo,
        model_revision=model_revision,
        model_root=model_root,
        device=device,
        dtype=dtype,
        query_chunk_size=query_chunk_size,
        attn_implementation=hhsa_attn_impl,
    )
    kivi_cache_factory: CacheFactory | None = None
    if kv_cache_mode != "bf16":
        def _make_kivi_cache() -> HFKiviDynamicCache:
            return make_kivi_cache_for_mode(
                str(kv_cache_mode),
                group_size=int(kivi_group_size),
                recent_window=int(kivi_recent_window),
                sink_tokens=int(kivi_sink_tokens),
            )

        kivi_cache_factory = _make_kivi_cache

    report: dict[str, Any] = {
        "phase": 7,
        "harness": "e2e_sparse_benchmark",
        "scope": (
            "Full host-model prefill + greedy decode; includes projections, Indexer, "
            "selection, candidate cache, and KV updates. Random deterministic prompt tokens; "
            "not a quality evaluation."
        ),
        "environment": get_environment_info(device),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "seed": int(seed),
        "batch_size": 1,
        "prompt_source": "deterministic_uniform_token_ids",
        "model_repo": model_repo,
        "model_revision": model_revision,
        "host": host,
        "cache_argument": cache_argument,
        "mode": mode,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "lengths": normalized_lengths,
        "gen_tokens": int(gen_tokens),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "query_chunk_size": query_chunk_size,
        "token_budget": int(token_budget),
        "candidate_budget": int(candidate_budget),
        "block_size": int(block_size),
        "group_size": int(group_size),
        "follower_mode": follower_mode,
        "prefill_mode": str(prefill_mode),
        "indexer_dtype": str(indexer_dtype),
        "kv_cache_mode": str(kv_cache_mode),
        "kivi_group_size": int(kivi_group_size),
        "kivi_recent_window": int(kivi_recent_window),
        "kivi_sink_tokens": int(kivi_sink_tokens),
        "fast_runtime": bool(fast_runtime),
        "strict_validation": bool(strict_validation),
        "layer_mode_overrides": (
            {str(k): str(v) for k, v in sorted(layer_mode_overrides.items())}
            if layer_mode_overrides
            else None
        ),
        "follower_to_leader": (
            {str(k): int(v) for k, v in sorted(follower_to_leader.items())}
            if follower_to_leader
            else None
        ),
        "triton_available": bool(triton_available()),
        "arms": {},
        "comparison": {},
    }

    if not skip_dense:
        dense_model: torch.nn.Module | None = None
        try:
            dense_model, _dense_tokenizer = dense_factory()
            dense_model = dense_model.to(device).eval()
            report["arms"][DENSE_ARM] = benchmark_arm(
                dense_model,
                lengths=normalized_lengths,
                gen_tokens=gen_tokens,
                warmup=warmup,
                repeats=repeats,
                device=device,
                seed=seed,
                cache_argument=cache_argument,
            )
            report["arms"][DENSE_ARM]["attn_implementation"] = str(
                getattr(dense_model.config, "_attn_implementation", "sdpa")
            )
            if kv_cache_mode != "bf16":
                # The Dense SDPA reference arm always keeps the standard BF16 DynamicCache.
                report["arms"][DENSE_ARM]["kv_cache_mode"] = "bf16"
        except Exception as exc:  # Dense SDPA is a comparison arm, not a hard prerequisite.
            report["arms"][DENSE_ARM] = {
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
                "lengths": {},
            }
        finally:
            del dense_model
            gc.collect()
            empty_cache(device)
        save_json(out, report)

    triton_ok, triton_reason = _triton_runtime(device)
    report["triton_runtime"] = triton_reason
    hhsa_model: torch.nn.Module | None = None
    try:
        hhsa_model, _tokenizer, adapter = hhsa_factory()
        if hasattr(adapter, "set_strict_validation"):
            adapter.set_strict_validation(strict_validation)
        hhsa_model = hhsa_model.to(device).eval()
        adapter.install(hhsa_model)
        try:
            bank = indexer_bank
            bank_metadata: dict[str, Any]
            if bank is None:
                bank, bank_metadata = _load_indexer_bank(
                    checkpoint,
                    adapter,
                    hhsa_model,
                    device=device,
                    block_size=block_size,
                    seed=seed,
                    indexer_dtype=bank_dtype,
                )
            else:
                bank = bank.to(device=device, dtype=bank_dtype)
                bank_metadata = {"source": "injected"}
            report["indexer"] = {
                "checkpoint": str(checkpoint) if checkpoint is not None else None,
                "layers": list(bank.layer_indices),
                "block_size": int(bank.config.block_size),
                "head_dim": int(bank.config.head_dim),
                "dtype": str(indexer_dtype),
                "parameter_count": int(bank.parameter_count()),
                "metadata": _json_safe(bank_metadata),
            }
            report["block_size"] = int(bank.config.block_size)

            arm_specs = (
                ((TRITON_ARM, "triton"),)
                if skip_dense_mask
                else ((DENSE_MASK_ARM, "dense_mask"), (TRITON_ARM, "triton"))
            )
            for arm, kernel in arm_specs:
                if kernel == "triton" and not triton_ok:
                    report["arms"][arm] = {
                        "status": "unavailable",
                        "reason": triton_reason,
                        "lengths": {},
                    }
                    continue
                backend = build_sparse_backend(
                    mode,
                    bank,
                    core_kernel=kernel,
                    token_budget=token_budget,
                    candidate_budget=candidate_budget,
                    group_size=group_size,
                    follower_mode=follower_mode,
                    layer_mode_overrides=layer_mode_overrides,
                    follower_to_leader=follower_to_leader,
                    mandatory_sink_blocks=mandatory_sink_blocks,
                    fast_runtime=fast_runtime,
                    strict_validation=strict_validation,
                    prefill_mode=prefill_mode,
                )
                adapter.set_attention_backend(backend)
                effective_cache_factory = kivi_cache_factory
                if kv_cache_mode != "bf16":
                    dec_cfg = (
                        hhsa_model.config.get_text_config(decoder=True)
                        if hasattr(hhsa_model.config, "get_text_config")
                        else hhsa_model.config
                    )
                    ltypes = getattr(dec_cfg, "layer_types", None)
                    if ltypes and any(str(lt) != "full_attention" for lt in ltypes):
                        def _make_hybrid_kivi_cache(
                            _cfg: Any = hhsa_model.config,
                        ) -> HybridKiviDynamicCache:
                            return make_hybrid_kivi_cache_for_mode(
                                str(kv_cache_mode),
                                model_config=_cfg,
                                group_size=int(kivi_group_size),
                                recent_window=int(kivi_recent_window),
                                sink_tokens=int(kivi_sink_tokens),
                            )

                        effective_cache_factory = _make_hybrid_kivi_cache
                report["arms"][arm] = benchmark_arm(
                    hhsa_model,
                    lengths=normalized_lengths,
                    gen_tokens=gen_tokens,
                    warmup=warmup,
                    repeats=repeats,
                    device=device,
                    seed=seed,
                    adapter=adapter,
                    cache_factory=effective_cache_factory,
                    kv_cache_mode=kv_cache_mode,
                    cache_argument=cache_argument,
                )
                report["arms"][arm]["core_kernel"] = kernel
                report["arms"][arm]["backend"] = type(backend).__name__
                if kv_cache_mode != "bf16":
                    report["arms"][arm]["kv_cache_mode"] = kv_cache_mode
                report["arms"][arm]["attn_implementation"] = str(
                    getattr(hhsa_model.config, "_attn_implementation", "unknown")
                )
                if hasattr(backend, "runtime_stats"):
                    report["arms"][arm]["runtime_stats"] = dict(backend.runtime_stats)
                attach_comparisons(report)
                save_json(out, report)
                del backend
        finally:
            adapter.uninstall(hhsa_model)
    finally:
        del hhsa_model
        gc.collect()
        empty_cache(device)

    attach_comparisons(report)
    save_json(out, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for ``python -m hhsa.eval.e2e_benchmark``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--length",
        dest="lengths",
        type=int,
        action="append",
        default=None,
        help="Context length (repeatable). Default: 2048 4096 8192 16384 32768.",
    )
    parser.add_argument("--gen-tokens", type=int, default=DEFAULT_GEN_TOKENS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--mode", choices=SPARSE_MODES, default="qsa")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host", choices=tuple(HOSTS), default=None)
    parser.add_argument("--model", dest="model_repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--revision", dest="model_revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda", "xpu"), default=None)
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float32"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-chunk-size", type=int, default=DEFAULT_QUERY_CHUNK_SIZE)
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--candidate-budget", type=int, default=DEFAULT_CANDIDATE_BUDGET)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    parser.add_argument("--follower-mode", choices=("reuse", "reindex"), default="reuse")
    parser.add_argument(
        "--reuse-layers",
        type=str,
        default=None,
        help="Comma-separated layer indices to override to 'reuse' mode (for phase5 selective reuse).",
    )
    parser.add_argument(
        "--follower-to-leader",
        type=str,
        default=None,
        help=(
            "Explicit selective follower->leader mapping as 'follower:leader,...' "
            "(e.g. '11:7,19:15,23:15,31:27'). Overrides uniform --group-size partitioning."
        ),
    )
    parser.add_argument("--mandatory-sink-blocks", type=int, default=1)
    parser.add_argument(
        "--prefill-mode",
        choices=PREFILL_MODES,
        default="sparse",
        help=(
            "Wave 1 Step 1c (K-1) opt-in hybrid Prefill: 'sparse' (accepted default) or "
            "'dense_sdpa' (exact causal Dense SDPA Prefill with an identically populated "
            "IndexerKVCache, Decode still sparse). 'dense_sdpa' requires --mode phase5 and "
            "takes effect together with --fast-runtime."
        ),
    )
    parser.add_argument(
        "--indexer-dtype",
        choices=INDEXER_DTYPES,
        default="float32",
        help=(
            "Wave 1 Step 1c (J3-BF16) opt-in Indexer inference dtype: 'float32' (accepted "
            "default) or 'bfloat16' (halves IndexerKVCache bytes; RoPE/norm/score math stays "
            "FP32)."
        ),
    )
    parser.add_argument(
        "--kv-cache-mode",
        choices=KV_CACHE_MODES,
        default="bf16",
        help=(
            "Phase 6 Step 3b opt-in main KV cache: 'bf16' (accepted default, standard "
            "DynamicCache) or a KIVI mode ('kivi_k8v8', 'kivi_k8v4', 'kivi_k4v4') that "
            "replaces the HHSA arms' DynamicCache with HFKiviDynamicCache. The Dense SDPA "
            "reference arm always keeps the BF16 DynamicCache. Requires --mode phase5."
        ),
    )
    parser.add_argument(
        "--kivi-group-size",
        type=int,
        default=DEFAULT_KIVI_GROUP_SIZE,
        help="KIVI time-group size for Keys / head-dim group for INT4 Values.",
    )
    parser.add_argument(
        "--kivi-recent-window",
        type=int,
        default=DEFAULT_KIVI_RECENT_WINDOW,
        help="Newest tokens kept in their original dtype by the KIVI cache.",
    )
    parser.add_argument(
        "--kivi-sink-tokens",
        type=int,
        default=DEFAULT_KIVI_SINK_TOKENS,
        help="First tokens kept in full precision by the KIVI cache.",
    )
    parser.add_argument(
        "--fast-runtime",
        action="store_true",
        default=False,
        help=(
            "Opt in to the Wave 1 B1/A2 Phase 5 fast runtime (compact block slots, no "
            "[B, Tq, Tk] masks, no scalar syncs). Defaults to off, with an automatic "
            "fallback to the general path for padded/packed inputs, batch > 1, block-size 1, "
            "or adaptive sharing."
        ),
    )
    parser.add_argument(
        "--no-strict-validation",
        action="store_true",
        default=False,
        help=(
            "Skip the per-step CandidateCache GPU-CPU torch.equal value checks and the "
            "position-contiguity probe (shape/request/chunk checks stay enforced). "
            "Opt-in only; defaults to strict validation."
        ),
    )
    parser.add_argument(
        "--skip-dense-mask",
        action="store_true",
        default=False,
        help="Skip the reference hhsa_dense_mask arm and benchmark only dense_sdpa vs hhsa_triton.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        lengths = parse_lengths(args.lengths)
    except ValueError as exc:
        parser.error(str(exc))
    if args.gen_tokens < 1:
        parser.error("--gen-tokens must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.token_budget < 0:
        parser.error("--token-budget must be >= 0")
    if args.candidate_budget < args.token_budget:
        parser.error("--candidate-budget must be >= --token-budget")
    if args.block_size < 1:
        parser.error("--block-size must be >= 1")
    if args.group_size < 1:
        parser.error("--group-size must be >= 1")
    if args.query_chunk_size <= 0:
        parser.error("--query-chunk-size must be positive")
    if args.fast_runtime and args.mode != "phase5":
        parser.error("--fast-runtime requires --mode phase5")
    if args.prefill_mode != "sparse" and args.mode != "phase5":
        parser.error(f"--prefill-mode {args.prefill_mode} requires --mode phase5")
    if args.kv_cache_mode != "bf16" and args.mode != "phase5":
        parser.error("--kv-cache-mode kivi_* requires --mode phase5")
    if args.kivi_group_size < 1:
        parser.error("--kivi-group-size must be >= 1")
    if args.kivi_recent_window < 0:
        parser.error("--kivi-recent-window must be >= 0")
    if args.kivi_sink_tokens < 0:
        parser.error("--kivi-sink-tokens must be >= 0")
    if args.kv_cache_mode in ("kivi_k8v4", "kivi_k4v4") and (
        args.kivi_group_size < 2 or args.kivi_group_size % 2 != 0
    ):
        parser.error("INT4 KIVI modes require an even --kivi-group-size >= 2")

    prefer = args.device
    try:
        device = get_device(prefer)
    except RuntimeError as exc:
        parser.error(str(exc))
    dtype = None
    if args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float32":
        dtype = torch.float32
    if args.host is not None:
        pinned = HOSTS[args.host]
        if args.model_root is None:
            parser.error(f"--host {args.host} requires --model-root")
        args.model_repo, args.model_revision = pinned.repo, pinned.revision

    layer_mode_overrides: dict[int, str] | None = None
    if args.reuse_layers:
        try:
            layer_mode_overrides = {
                int(part.strip()): "reuse"
                for part in str(args.reuse_layers).split(",")
                if part.strip()
            }
        except ValueError as exc:
            parser.error(f"Invalid --reuse-layers {args.reuse_layers!r}: {exc}")

    follower_to_leader: dict[int, int] | None = None
    if args.follower_to_leader:
        try:
            follower_to_leader = {}
            for tok in str(args.follower_to_leader).split(","):
                tok = tok.strip()
                if not tok:
                    continue
                f_str, l_str = tok.split(":", 1)
                follower_to_leader[int(f_str.strip())] = int(l_str.strip())
        except ValueError as exc:
            parser.error(f"Invalid --follower-to-leader {args.follower_to_leader!r}: {exc}")

    report = run_e2e_benchmark(
        out=args.out,
        lengths=lengths,
        gen_tokens=args.gen_tokens,
        warmup=args.warmup,
        repeats=args.repeats,
        mode=args.mode,
        checkpoint=args.checkpoint,
        host=args.host,
        model_repo=args.model_repo,
        model_revision=args.model_revision,
        model_root=args.model_root,
        device=device,
        dtype=dtype,
        seed=args.seed,
        query_chunk_size=args.query_chunk_size,
        token_budget=args.token_budget,
        candidate_budget=args.candidate_budget,
        block_size=args.block_size,
        group_size=args.group_size,
        follower_mode=args.follower_mode,
        layer_mode_overrides=layer_mode_overrides,
        follower_to_leader=follower_to_leader,
        mandatory_sink_blocks=args.mandatory_sink_blocks,
        fast_runtime=bool(args.fast_runtime),
        strict_validation=not bool(args.no_strict_validation),
        prefill_mode=str(args.prefill_mode),
        indexer_dtype=str(args.indexer_dtype),
        kv_cache_mode=str(args.kv_cache_mode),
        kivi_group_size=int(args.kivi_group_size),
        kivi_recent_window=int(args.kivi_recent_window),
        kivi_sink_tokens=int(args.kivi_sink_tokens),
        skip_dense_mask=bool(args.skip_dense_mask),
    )
    for arm, data in report["arms"].items():
        print(f"[Phase 7] {arm}: {data['status']}")
    print(f"[Phase 7] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
