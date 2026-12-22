# Target A Readiness Report — Gemma 4 E2B (Precursor) & Gemma 4 12B Unified QAT (`google/gemma-4-12B-it-qat-q4_0-unquantized`)

**Verification Scope:** CPU-only real-module verification using pinned `transformers==5.24.0` (`Gemma4ForCausalLM`, `Gemma4UnifiedForCausalLM`), `$0.00` Compute, zero large weight downloads.  
**Regression Test Suite:** `tests/test_target_a_gemma4_e2b_12b_contracts.py` & `tests/test_universal_discovery_and_calibration.py` (**30/30 passed**).

---

## 1. Structural Differences: Gemma 4 E2B vs Gemma 4 12B Unified QAT

| Property | **Gemma 4 E2B QAT** (`6befbaca...`, Precursor) | **Gemma 4 12B Unified QAT** (`b6ed8627...`, **FINAL TARGET A**) |
|---|---|---|
| HF Architecture / `model_type` | `Gemma4ForConditionalGeneration` (`gemma4` / `gemma4_text`) | `Gemma4UnifiedForConditionalGeneration` (`gemma4_unified` / `gemma4_unified_text`, Encoder-free) |
| Total / Global / SWA Layers | `35` total (`7` Global `[4,9,14,19,24,29,34]`, `28` SWA `w=512`) | `48` total (`8` Global `[5,11,17,23,29,35,41,47]`, `40` SWA `w=1024`) |
| Global Geometry (`Hq, Hkv, D`) | `Hq=8, Hkv=1 (MQA), D=512`, `scaling=1.0` | `Hq=16, Hkv=1 (MQA), D=512`, `scaling=1.0` |
| SWA Geometry (`Hkv, D`) | `Hkv=1, D=256` | `Hkv=8, D=256` (heterogeneous per-layer!) |
| **`attention_k_eq_v` (Shared Raw K/V Proj)** | **`False`** (separate `k_proj` and `v_proj`) | **`True`** (`v_proj=None`; raw `p=k_proj(h)` shared → `k_norm`+Proportional RoPE vs scale-free `v_norm`, **`K != V`**!) |
| **`num_kv_shared_layers` (Native Cross-Layer KV)** | **`20`** (trailing layers share KV natively; PLE=`256`) | **`0`** (no cross-layer KV sharing; PLE=`0`) |
| Context Limit / Modalities | `131,072` (128K), Text / Image / Audio (separate towers) | **`262,144` (256K)**, Text / Image / Video / Audio (Encoder-free Unified, `use_bidirectional_attention="vision"`) |
| **Checkpoint Format Reality** | BF16 `qat-q4_0-unquantized` (`10.21 GB`, `quantization_config=None`) — **NOT real Q4_0 runtime** | BF16 `qat-q4_0-unquantized` (`23.92 GB`, `quantization_config=None`) — **NOT real Q4_0 runtime** |

> **Why E2B Alone Cannot Prove Target A:** E2B is the planned low-cost precursor to validate Gemma 4 `D=512` MQA, `scaling=1.0`, Proportional RoPE (`0.25, theta=1e6`), native KV-sharing pass-through, and QAT BF16 → real `Q4_0` Indexer portability on GPU (not yet GPU-executed!) — **and even after E2B GPU validation, E2B CANNOT validate `gemma4_unified`, `attention_k_eq_v=True` (`Shared-Projection KV Cache`), `SWA H_kv=8`, or 256K context**, which MUST be tested on 12B itself!

---

## 2. Mandatory CPU Tiny Real-Module Verification Results (`8/8 PASSED`)

All 8 mandatory contracts were verified on real `transformers 5.24.0` `Gemma4ForCausalLM` (E2B geometry) and `Gemma4UnifiedForCausalLM` (12B Unified geometry) in `tests/test_target_a_gemma4_e2b_12b_contracts.py`:

1. **Dense Parity at `K=C=S`**: Exact match (`atol=1e-4, rtol=1e-4`) between Native Eager, `Gemma4Adapter` Dense, and `OracleAttentionBackend(K=S)` on BOTH E2B (`num_kv_shared_layers=2`) and 12B Unified (`attention_k_eq_v=True`).
2. **Prefill / Decode Consistency**: Incremental cache decode matches full-prompt prefill to `atol=1e-4` on BOTH E2B and 12B Unified.
3. **KV Cache Consistency**: Verified `DynamicCache`, `StaticCache`, and **`KiviSharedProjectionKVCache` (`D=512`, both INT8 `relL2 < 0.025` and real packed INT4 `relL2 < 0.15`, `compression_ratio_vs_std_bf16 > 1.0`)**.
4. **Incremental Append**: Verified BOTH `append_shared_proj_token` (eager) and `append_shared_proj_token_graph_safe` (branchless `O(G)` packed INT4/INT8 append) match full prefill!
5. **Position Handling (Proportional RoPE)**: Verified `partial_rotary_factor=0.25, theta=1e6` yields exact `64` rotated angles and `192` exact-identity `nope` angles (`cos=1.0, sin=0.0` at `atol=0.0`).
6. **Mask Correctness (`O(T)` 256K-Scalable `MultimodalSpanIndex`)**: Verified `partition_boundary_safe_blocks` NEVER crosses `<text|image|video|audio>`, distinct `vision_span_ids` (even adjacent back-to-back images!), or packed document boundaries; `MultimodalSpanIndex` uses only `3.0 MiB` at `T=262,144` (zero dense `[B,T,T]` 64 GiB allocation, zero `.item()` host sync) and preserves bidirectional attention strictly inside each distinct vision/video span while keeping text, audio, and cross-document attention strictly causal.
7. **Shared KV Semantics (`attention_k_eq_v=True`)**: Directly proved on live `Gemma4Unified` layer 2 (`v_proj=None`) that reconstructed `K = Rope(k_norm(p))` and `V = v_norm(p)` satisfy **`max|K - V| > 0.1`** (`K != V`!), while `d512_kivi_shared_kv_sparse_decode` matches exact native `K/V` attention under `scaling=1.0`.
8. **Model-Specific Norm/Scale & Frozen Backbone Checksum**: Verified `scaling=1.0`, `v_norm` scale-free (`with_scale=False`), and bit-exact parameter SHA-256 invariance across install/eval/uninstall.

---

## 3. Real `Q4_0` Runtime Feasibility (Strict Separation from `qat-q4_0-unquantized`)

- `google/gemma-4-12B-it-qat-q4_0-unquantized` stores **BF16 weights (`22.28 GiB`)** extracted after QAT fake-quantization. Running it in PyTorch BF16 does **NOT** test real 4-bit inference!
- **Real `Q4_0` / W4A16 Execution Pathways for Future GPU Approval:**
  1. **`torchao` (`int4_weight_only` / Q4_0 group-32 pack)** inside PyTorch/Triton: cleanest integration with `Gemma4Adapter` + CUDA Graph + `KiviSharedProjectionKVCache` (preserves full Python/Triton hook surface!).
  2. **`vLLM` / `compressed-tensors` W4A16 Marlin**: highest throughput for serving; requires custom AttentionBackend plugin wrapping HHSA Indexer + D512 Shared-Proj kernel.
  3. **Official `GGUF Q4_0` (`llama.cpp`)**: reference Q4_0 quality baseline (`~6.8 GiB` weights), requires C++/CUDA custom attention integration for HHSA.
- **Recommended First GPU Path (Phase 10A):** Validate 3-way parity on **E2B** (`BF16 non-QAT` vs `qat-q4_0-unquantized BF16` vs `torchao int4/Q4_0 real quantized`), testing whether an Indexer distilled on `qat-q4_0-unquantized` transfers cleanly to real `Q4_0` or requires **frozen real-`Q4_0` Indexer re-distillation** (`AGENTS.md §12.4`)!

---

## 4. Next-GPU Execution Commands & Cost Plan for E2B and 12B QAT (Awaiting Future Approval)

| Stage | Target Model | Scope & Exact Command | Est. H100 Time (`$4.99/hr`) | Est. Cost |
|---|---|---|---:|---:|
| **10A-1** | `gemma4-e2b-qat` (`10.2 GB`) | Real-weight Gate 0 Dense parity + Prefill/Decode + D=512 KIVI GPU parity (`PYTHONPATH=src python -m hhsa.eval.phase7_portability gemma4-e2b-qat --model-root /root/work/models ...`) | `~12 min` | **`$1.00`** |
| **10A-2** | `gemma4-e2b-qat` (3 forms) | BF16 vs `qat-q4_0-unquantized` vs real `torchao Q4_0` × Dense/HHSA + E2B Indexer 8K→64K distillation + 128K speed/VRAM + real-Q4_0 transfer check | `~45 min` | **`$3.75`** |
| **10A-3** | `gemma4-12b-qat` (`23.9 GB`) | Real-weight Gate 0 Dense parity + `attention_k_eq_v=True` D=512 Shared-Proj KIVI (INT8 vs packed INT4) GPU benchmark + `UniversalCalibrator` curve collection on `train_corpus_v2` (64K/128K/256K) | `~35 min` | **`$2.90`** |
| **10B** | `gemma4-12b-qat` (256K MM) | Modality-aware 7-stage Text/Image/Video/Audio Indexer distillation + 256K real low-bit formal evaluation | `~3–5 hr` | **`$15–$25`** |
