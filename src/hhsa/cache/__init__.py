"""State caches for HHSA hierarchical candidate pools, sparse execution, and Phase 6 KV optimization."""

from hhsa.cache.candidate_cache import CandidateCache, CandidatePoolEntry
from hhsa.cache.compressed_kv_cache import (
    CompressedKVBackend,
    CompressedKVCache,
    CompressedKVConfig,
)
from hhsa.cache.quantized_kv_cache import (
    QuantizedKVBackend,
    QuantizedKVCache,
    QuantizedKVConfig,
    QuantizedTensor,
    dequantize_kv_tensor,
    quantize_kv_tensor,
)
from hhsa.cache.shared_kv_cache import (
    SharedKVBackend,
    SharedKVCache,
    SharedKVConfig,
    build_kv_donor_map,
)

__all__ = [
    "CandidateCache",
    "CandidatePoolEntry",
    "CompressedKVBackend",
    "CompressedKVCache",
    "CompressedKVConfig",
    "QuantizedKVBackend",
    "QuantizedKVCache",
    "QuantizedKVConfig",
    "QuantizedTensor",
    "SharedKVBackend",
    "SharedKVCache",
    "SharedKVConfig",
    "build_kv_donor_map",
    "dequantize_kv_tensor",
    "quantize_kv_tensor",
]
