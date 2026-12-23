"""Request W P0-3 — Single Authoritative Production Execution Configuration & Fingerprint.

Guarantees that quality evaluation (teacher-forced tq=1 and greedy generation), synthetic retrieval,
formal decode TPOT benchmarking, and independent-process memory verification ALL execute the EXACT
SAME model, prefill policy, decode policy, cache precision, kernel backend, graph mode, and K/C budgets!
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Literal

from hhsa.kernels.streaming_prefill import PrefillDesign


@dataclass(frozen=True)
class UniversalExecutionConfig:
    """Immutable single source of truth shared across quality, retrieval, speed, and memory runners."""

    model_repo: str
    model_revision: str
    tokenizer_revision: str
    attn_implementation: str = "sdpa"
    indexer_checkpoint_sha256: str = "NONE"
    prefill_design: PrefillDesign = "streaming_bounded_staging"
    prefill_chunk_size: int = 1024
    prefill_k_policy: Literal["dense_full", "sparse_k"] = "dense_full"
    decode_k: int = 512
    candidate_multiplier: float = 2.0
    block_size: int = 4
    kv_precision: str = "shared_proj_int8"
    indexer_precision: Literal["fp32", "bf16", "int8"] = "int8"
    indexer_summary_mode: Literal["mean", "mean_plus_var"] = "mean"
    rerank_mode: Literal["none", "R1_compressed_kv_qk"] = "R1_compressed_kv_qk"
    fast_decode_mode: bool = True
    use_triton_fast_decode: bool = True
    graph_mode: Literal["eager", "whole_model_cuda_graph"] = "eager"
    zero_copy_sliding_decode: bool = True
    sink_tokens: int = 4
    recent_tokens: int = 16
    allocator_conf: str = ""

    def resolved_allocator_conf(self) -> str:
        return self.allocator_conf or os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["allocator_conf"] = self.resolved_allocator_conf()
        d["config_fingerprint_sha256"] = self.fingerprint()
        return d

    def fingerprint(self) -> str:
        d = asdict(self)
        d["allocator_conf"] = self.resolved_allocator_conf()
        payload = json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def assert_matches(self, other: "UniversalExecutionConfig", *, context: str = "") -> None:
        fp_a, fp_b = self.fingerprint(), other.fingerprint()
        if fp_a != fp_b:
            raise AssertionError(
                f"P0-3 ExecutionConfig mismatch ({context}): {fp_a[:16]} != {fp_b[:16]}\n"
                f"  A={self.to_dict()}\n  B={other.to_dict()}"
            )
