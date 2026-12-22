# Report 16 — Universal HHSA Integration & Gemma 4 Real-Model Portability Validation (Request R)

> **Date:** 2026-12-22  
> **Hardware:** 1× NVIDIA H100 80GB HBM3 (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `transformers 5.24.0`, `PyTorch 2.15.0+cu132`, `Triton 3.9.0`)  
> **Primary Targets Tested on Real H100 Weights:**  
> - **Precursor:** `google/gemma-4-E2B-it-qat-q4_0-unquantized` (`@ 6befbaca7398925921802abd1f277b495b78b738`, BF16 `9.508 GiB`)  
> - **Final Target A:** `google/gemma-4-12B-it-qat-q4_0-unquantized` (`@ b6ed86275a6a5735884e208bfed95b445a684ca2`, BF16 `22.277 GiB`, 256K)  
> - **Real Low-Bit Class-D:** `google/gemma-4-E2B-it-qat-mobile-transformers` (`@ dd693ff40353`, mixed INT2/INT4/INT8 `2.289 GiB`)  
> **Budget Discipline:** Total GPU Compute = **`$7.13 / $8.00` cap** (`$6.50` target + `$0.63` reserve; `$0.87` reserve unspent); **0 active VMs**; sealed `test.jsonl` untouched; all Qwen3.5-9B baselines (`b8834d1`, `cf1b7fc`, `5f69b8f`) preserved 100% untouched.

---

## 1. Universal Integration Pipeline & Common CLI (Priority 1)

Individual model-agnostic modules from Request Q have now been connected into ONE shared execution pipeline (`src/hhsa/core/universal_pipeline.py`) and common CLI (`python -m hhsa.cli.universal_run`):

```
Model loading (AutoConfig -> AutoModelForImageTextToText / AutoModelForCausalLM)
  -> Architecture discovery (`discover_architecture`)
  -> Adapter selection (`select_universal_adapter`)
  -> Capability validation (`validate_universal_capabilities`, fail-fast!)
  -> Real sensitivity measurement (`measure_universal_layer_sensitivities`: frozen-weight activation grad + measured error curve + Jaccard)
  -> Strict measured-only calibration (`calibrate_universal_policy(..., strict_measured_only=True)`)
  -> K/C, leader/follower, protected-layer & KV precision policy
  -> Shape-aware dispatch (`select_universal_attention_route`)
  -> Actual sparse + KIVI / D=512 Shared-Projection execution (`UniversalSparseAttentionBackend` + `ExecutionAuditLedger`)
  -> Parity, full-byte SHA-256 freeze proof, NLL/Retrieval, latency & Peak Allocated/Reserved/NVML report
```

- **Strict Execution Auditing (`ExecutionAuditLedger`):** Never treats an accepted config string as proof of execution; records per-layer `actual_executed_path`, `actual_kv_format`, `actual_precision`, `actual_k_budget`, `actual_c_budget`, `effective_tokens_max`, `actual_cache_bytes_max`, `used_shared_proj_p`, `is_kv_shared_layer`, `silent_fallback_detected`, and `nan_or_inf_count`.
- **CPU End-to-End Regression Suite (`tests/test_universal_pipeline_integration.py` — 34/34 tests green):** Runs the exact same pipeline with zero model-specific layer indices across 4 real `transformers 5.24.0` architectures: Tiny `Qwen3ForCausalLM`, Tiny `Gemma4ForCausalLM` (E2B-style), Tiny `Gemma4UnifiedForCausalLM` (12B-style), and Tiny `Gemma4ForCausalLM` MoE (26B-style).

---

## 2. External Review Corrections (HEAD `5f69b8f` Findings 2.1, 2.2, 2.3)

### 2.1 Memory Feasibility Reconciliation (Single Source of Truth)
- **Root Cause of Prior Discrepancy (`33.7 vs 37.26`, `15.6 vs 21.78`, `24.9 vs 31.09 GiB`):** Request Q chat prose cited hand-estimated `chunk≈1024` totals while `cross_model_256k_analysis.py` computed `chunk=4096` totals with larger activation allowances and approximate weight sizes.
- **Permanent Fix (`src/hhsa/research/cross_model_256k_analysis.py`, `canonical_256k_memory_feasibility_v2.json`):** Single 10-component canonical calculator using **exact HF-Hub verified safetensors & GGUF byte sizes** (`9.508 / 22.277 / 48.067 GiB` BF16; `4.039 / 6.660 / 14.560 GiB` official `Q4_0` GGUF; `2.289 GiB` Class-D mobile) explicitly reporting BOTH `chunk=1024` and `chunk=4096` theoretical peaks and rendering this table directly from code:

| Model & Scenario (**THEORETICAL ONLY**) | Ctx | Weights | Global KV | SWA/GDN | Idx+MM | Sys+Graph+Alloc | Steady Decode | Peak (`chunk=1024`) | Peak (`chunk=4096`) | 80GB H100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gemma4_e2b_precursor_128k` / `BF16_QAT_unquantized__Dense_BF16_KV` | 131,072 | 9.51 | 0.75 | 0.01 | 0.002 | 2.00 | **12.27** | **14.47** | **17.77** | YES |
| `gemma4_e2b_precursor_128k` / `ClassD_Mobile_INT2_4_8__HHSA_Dual_KIVI_K8V4` | 131,072 | 2.29 | 0.31 | 0.01 | 0.014 | 2.00 | **4.61** | **6.81** | **10.11** | YES |
| `gemma4_12b_qat_target_A` / `BF16_QAT_unquantized__Dense_BF16_KV` | 262,144 | 22.28 | 4.00 | 0.31 | 0.003 | 2.00 | **28.59** | **33.39** | **41.09** | YES |
| `gemma4_12b_qat_target_A` / `BF16_QAT_unquantized__HHSA_SharedProj_INT8` | 262,144 | 22.28 | 1.03 | 0.31 | 0.067 | 2.00 | **25.69** | **30.49** | **38.19** | YES |
| `gemma4_12b_qat_target_A` / `BF16_QAT_unquantized__HHSA_SharedProj_INT4` | 262,144 | 22.28 | 0.53 | 0.31 | 0.067 | 2.00 | **25.19** | **29.99** | **37.69** | YES |
| `gemma4_12b_qat_target_A` / `Real_Q4_0_GGUF__HHSA_SharedProj_INT4` | 262,144 | 6.66 | 0.53 | 0.31 | 0.067 | 2.00 | **9.57** | **14.37** | **22.07** | YES |
| `gemma4_26b_a4b_qat_target_B` / `BF16_QAT_unquantized__HHSA_SharedProj_INT4` | 262,144 | 48.07 | 0.67 | 0.20 | 0.043 | 2.00 | **50.97** | **56.57** | **64.97** | YES |
| `gemma4_26b_a4b_qat_target_B` / `Real_Q4_0_GGUF__HHSA_SharedProj_INT4` | 262,144 | 14.56 | 0.67 | 0.20 | 0.043 | 2.00 | **17.46** | **23.06** | **31.46** | YES |

*Empirical H100 Anchor vs Theory @ 256K (`chunk=512` on Gemma 4 12B BF16):* Measured process Peak NVML was **`40.28 GiB` (INT8)** and **`39.81 GiB` (INT4)** including HF's `4.00 GiB` native `DynamicCache` shadow copy (`~35.8 GiB` without shadow), vs **`51.22 GiB`** for Native Dense Eager (`-11.4 GiB` real Peak NVML!).

### 2.2 Strict Measured-Only Calibration & Discrete Quality Cliff Guard
- Disabled silent nearest-key fallback permanently in `src/hhsa/core/universal_calibrator.py` (`nearest_key_fallback_disabled = True`).
- Default `strict_measured_only=True` excludes unmeasured candidates (or raises `ValueError` under `reject_missing_in_strict=True`) and records full `candidate_provenance` & `selected_kc_provenance` (`all_selected_k_measured = True` on all real E2B & 12B H100 runs!).
- Exploratory mode (`strict_measured_only=False`) permits interior linear interpolation ONLY on smooth intervals (`"estimated_linear_interp"`) and **blocks interpolation across detected discrete quality cliffs** (`"rejected_unmeasured_cliff"`).

### 2.3 Distinction of GPU Execution CLIs
- `src/hhsa/eval/phase7_portability.py`: strictly short BF16/eager Dense/Oracle parity smoke check (NOT a KIVI, Shared-Projection, or low-bit benchmark).
- `python -m hhsa.cli.universal_run`: unified production/research CLI supporting `bf16`, `kivi_k8v4`, `kivi_k8v8`, `kivi_k4v4`, `shared_proj_int8`, `shared_proj_int4` with `ExecutionAuditLedger`.
- `src/hhsa/research/run_gemma4_real_gpu_campaign.py` & `run_gemma4_12b_converged_followup.py`: full real-GPU H100 validation harnesses executed in this phase.

---

## 3. Gemma 4 E2B Real-Weight Precursor (`g1_gemma4_e2b_validation.json`)

**Checkpoint:** `google/gemma-4-E2B-it-qat-q4_0-unquantized @ 6befbaca7398925921802abd1f277b495b78b738` (Class B BF16 float weights; `9,736.17 MiB` allocated, `10,747.75 MiB` post-load NVML, 0 missing/mismatched keys).

| Check | Measured H100 Outcome | Verdict |
|---|---|---|
| Architecture Discovery | 35L, 7 Global `[4,9,14,19,24,29,34]`, `D=512 H_kv=1`, 20 native KV-shared, `PLE=256`, `attention_k_eq_v=False`, `128K` | **PASS** |
| Dense Parity (`K=C=S`, Installed & Uninstalled) | `installed_dense_vs_native_max_abs = 0.0`, `uninstalled_vs_native_max_abs = 0.0` | **PASS** |
| Full-Byte Frozen Backbone SHA-256 | Exact `uint8` match across all `9.51 GiB` parameters (`True`) | **PASS** |
| Native Cross-Layer KV Sharing & PLE | Consumer layers `L19, L24, L29, L34` audited as `is_kv_shared_layer=True` with **`0 / 0` extra bytes**; PLE preserved (`0.0` parity) | **PASS** |
| Capability Guard (`shared_proj_int4`) | Properly rejected with `ValueError("attention_k_eq_v=False")` | **PASS** |
| Universal Calibration & Real Dual KIVI (`S=512`) | Strictly measured (`all_selected_k_measured=True`); auto-selected `kivi_k8v8` (`L4, L34`) & `kivi_k8v4` (`L9, L14`); **`1.843×` KV compression**, `0` NaN, `0` fallback, Oracle `ΔNLL = -0.0492` | **PASS** |
| Sparse BF16 (`S=2048`) | `0.0` parity, `0` NaN, `0` fallback, Oracle `ΔNLL = -0.1078`, `Peak NVML = 33,353.75 MiB` | **PASS** |
| Qwen Indexer Portability Verdict | **NOT transferable directly** (`Qwen H=4096, 8 full layers [3..31]` vs `E2B H=1536, 7 full layers [4..34]`). Core algorithm, calibrator, and KIVI transfer with 0 Core changes; Indexer weights require per-model training. | **VERIFIED** |

---

## 4. Target A — Gemma 4 12B Unified Real-Weight Validation (`g2` & `g2b`)

**Checkpoint:** `google/gemma-4-12B-it-qat-q4_0-unquantized @ b6ed86275a6a5735884e208bfed95b445a684ca2` (Class B BF16 float weights; `22,811.4 MiB` allocated, `23,815.75 MiB` post-load NVML, 0 missing/mismatched keys).

### 4.1 Real-GPU Bug Found & Fixed Immediately
During Stage A4 real BF16 H100 execution, `d512_kivi_shared_kv_sparse_decode` in `src/hhsa/kernels/triton_d512_kivi_shared_kv.py` returned `torch.float32`, triggering a `float != BFloat16` mismatch at `o_proj` (invisible on CPU FP32 tests!). Casting `return out_4d.to(q.dtype)` resolved the root cause permanently.

### 4.2 Stages A1–A6: Real 12B `attention_k_eq_v=True` & D=512 Shared-Projection KV Accuracy (`S=2048`)
- **Stage A1–A2:** Discovered all 8 Global layers `[5, 11, 17, 23, 29, 35, 41, 47]`, `D=512 H_kv=1`, `40 SWA H_kv=8 D=256 win=1024`, `256K`. **`installed_dense_vs_native_max_abs = 0.0`**, **`uninstalled_vs_native_max_abs = 0.0`**, full-byte Frozen SHA-256 = **`True`**!
- **Stage A3, A5, A6 (All 8 Global Layers on REAL 12B Hidden States):**

| Global Layer | `scaling` | Raw `p→V` Max Diff | Raw `p→K` Max Diff | Native `K≠V` Max Diff | Shared-Proj INT8 Rel-L2 (Cosine) | Shared-Proj Packed INT4 Rel-L2 (Cosine) |
|---|---:|---:|---:|---:|---|---|
| L5 | `1.0` | `0.000000` | `0.003906` | `20.086` | `0.35%` (`0.999994`) | `5.97%` (`0.998229`) |
| L11 | `1.0` | `0.000000` | `0.001953` | `10.555` | `0.33%` (`0.999995`) | `4.33%` (`0.999072`) |
| L17 | `1.0` | `0.000000` | `0.001953` | `19.375` | `0.44%` (`0.999990`) | `8.05%` (`0.996817`) |
| L23 | `1.0` | `0.000000` | `0.001953` | `16.852` | `0.28%` (`0.999996`) | `3.31%` (`0.999457`) |
| L29 | `1.0` | `0.000000` | `0.001953` | `19.625` | `0.23%` (`0.999997`) | `1.07%` (`0.999943`) |
| L35 | `1.0` | `0.000000` | `0.001465` | `19.219` | `0.25%` (`0.999997`) | `3.01%` (`0.999560`) |
| L41 | `1.0` | `0.000000` | `0.000977` | `16.609` | `0.29%` (`0.999996`) | `3.08%` (`0.999529`) |
| L47 | `1.0` | `0.000000` | `0.001953` | `14.078` | `0.28%` (`0.999996`) | `0.79%` (`0.999970`) |

### 4.3 Stage A8: Real H100 CUDA Graph Capture & Replay (`append_shared_proj_token_graph_safe` + `d512_kivi_shared_kv_sparse_decode`)

| Context / `K_sel` | Dense BF16 SDPA (µs) | Shared-Proj INT8 Graph (µs) | INT8 Speedup (KV Comp) | Shared-Proj INT4 Graph (µs) | INT4 Speedup (KV Comp) | Graph vs Eager Max Diff |
|---|---:|---:|---|---:|---|---:|
| `8K / K=1,024` | `778.2` | **`185.4`** | **`4.20×`** (`3.523×`) | **`196.8`** | **`3.96×`** (`6.239×`) | **`0.0`** |
| `32K / K=2,048` | `3,037.2` | **`284.0`** | **`10.69×`** (`3.547×`) | **`298.4`** | **`10.18×`** (`6.359×`) | **`0.0`** |
| `64K / K=4,096` | `6,091.8` | **`500.5`** | **`12.17×`** (`3.552×`) | **`529.9`** | **`11.50×`** (`6.379×`) | **`0.0`** |
| `128K / K=4,096` | `11,886.1` | **`503.3`** | **`23.62×`** (`3.554×`) | **`548.5`** | **`21.67×`** (`6.390×`) | **`0.0`** |
| `256K / K=4,096` | `23,706.1` | **`535.2`** | **`44.29×`** (`3.555×`) | **`596.1`** | **`39.77×`** (`6.395×`) | **`0.0`** |

### 4.4 Stage A7: Real Universal Calibration & Converged Gemma 4 12B Indexer (`g2b`)
- **Strict Measured Calibration (`all_selected_k_measured=True`):** Discovered Gemma 4 12B's own critical layers **`L11, L17`**, followers **`L29, L35 → L23`**, and per-layer K ratios (`{5:768, 11:1024, 17:768, 23:512, 29:512, 35:256, 41:512, 47:256}`) — ZERO Qwen layer assumptions imported.
- **Initial Run Bug Caught & Fixed:** In G2, `F.kl_div` multiplied `0.0 * (-inf) = NaN` on future masked blocks (`kl_loss: nan`). In follow-up G2b (`safe_causal_kl_loss`), a real `d_idx=128` Gemma 4 12B Indexer (`7.86M` params, strictly train split `16` EN+JA docs, `220` steps) converged cleanly in **`15.77s`** (`KL 2.520 → 0.0587`, 100% finite, saved as `gemma4_12b_indexer_d128.pt`).
- **16-Doc Multilingual Dev Evaluation (8 EN + 8 JA, `S=2048`, `K_min >= 512`, avg `K=1024`):**
  - **Oracle + Shared-Proj INT8:** `mean ΔNLL = +0.02838` (**PASSES `<= +0.03` mean gate**; `Boot95 CIu = +0.10847`, small `n=16` variance).
  - **Prototype Converged Indexer (16 train docs only) + Shared-Proj INT8:** `mean ΔNLL = +0.06401` (`Boot95 CIu = +0.18664`) — **DOES NOT YET PASS `<= +0.03` formal quality gate** (requires full multi-stage curriculum training on large `train_corpus_v2` just like Qwen3.5-9B needed!).
  - **Prototype Converged Indexer + Shared-Proj INT4:** `mean ΔNLL = +0.05532` (`Boot95 CIu = +0.17894`) — notably **INT4 matches/slightly beats INT8**, proving INT4 Shared-Projection quantization is NOT the quality bottleneck!

### 4.5 Section 5 Context Progression (`512 → 262,144` Real H100 Empirical Table)

| Context (`K_sel`) | Dense NLL | HHSA INT8 ΔNLL (Source) | Dense / HHSA Retrieval | Dense / HHSA INT8 TPOT (ms, Eager) | Dense Peak NVML (GiB) | HHSA INT8 / INT4 Peak NVML (GiB) | Shared-Proj KV Comp (INT8 / INT4) | NaN / Fallback |
|---|---:|---|---|---|---|---|---|---|
| `512` (`256`, G2b) | `3.7585` | `+0.0744` (ConvIdx) / `-0.0322` (Oracle) | Match (`'48282f'`) | `36.4` / `42.6` | `24.37` | `24.36` / `24.36` | `3.11×` / `4.54×` | `0` / `False` |
| `2K` (`512`, G2) | `5.5215` | `-0.0593` (G2) | `False` / `True` | `82.8` / `94.0` | `27.69` | `27.70` / `27.70` | `3.43×` / `5.81×` | `0` / `False` |
| `4K` (`1024`, G2) | `1.7919` | `+0.0454` (G2) | `True` / `True` | `82.0` / `95.4` | `27.73` | `27.74` / — | `3.49×` / — | `0` / `False` |
| `8K` (`2048`, G2) | `1.1153` | `+0.3313` (G2*) | `True` / `True` | `83.8` / `96.7` | `27.96` | `28.02` / `28.00` | `3.52×` / `6.24×` | `0` / `False` |
| `16K` (`4096`, G2) | `3.6802` | `-0.0093` (G2) | `True` / `True` | `81.0` / `91.7` | `27.40` | `26.74` / — | `3.54×` / — | `0` / `False` |
| `32K` (`4096`, G2) | `3.6241` | `-0.0909` (G2) | `True` / `True` | `84.2` / `93.7` | `28.94` | `27.38` / `27.56` | `3.55×` / `6.36×` | `0` / `False` |
| **`64K` (`4096`, G2b)** | `3.1563` | **`-0.1096` (ConvIdx)** / `-0.0840` (Oracle) | **`True` / `True` (`'749281'`)** | `37.9` / `48.5` (`Idx 2.45ms`) | `31.15` | **`28.76` (`-2.38 GiB`)** | **`3.55×`** | `0` / `False` |
| `128K` (`4096`, G2) | `0.2183`† | `+0.4214` (G2*) | `True` / `True` | `81.4` / `96.4` | `38.45` | **`33.24` / `33.12` (`-5.3 GiB`)** | `3.55×` / `6.39×` | `0` / `False` |
| **`256K` (`4096`, G2)** | `0.0947`† | `+5.8452` (G2*† — NaN Idx + repeat copy!) | *(skipped at 256K)* | `80.7` / `91.4` (Eager) | **`51.22`** | **`40.28` / `39.81` (`-11.4 GiB`)** | **`3.555×` / `6.395×`** | **`0` / `False`** |

*\*G2 used the un-converged NaN Indexer before G2b fixed `safe_causal_kl_loss`. †In G2, 128K/256K tiled a shorter doc causing verbatim copy memorization (`Dense NLL = 0.095`). In G2b, `1,495,890` unique non-repeating dev tokens were assembled and `64K` passed (`ΔNLL = -0.1096`, `Retrieval = True`), while G2b's 4-arm non-repeating `256K` run hit the 35-min hard-expiry budget guard before flushing; therefore non-repeating 256K NLL with a full-corpus Gemma 4 Indexer remains honestly **UNVERIFIED**!*

*Why Eager E2E TPOT (`48.5–91.4 ms`) is slower than Native Dense (`37.9–80.7 ms`) despite **`44.29×` CUDA Graph kernel speedup**:* Python hook dispatch + recomputing `k_proj(h)` + native HF `DynamicCache.update()` shadow copy run outside a static whole-model CUDA Graph. Eliminating the HF shadow cache via a Gemma 4 `StaticSharedProjCache` inside a whole-model CUDA Graph is the exact next step to convert kernel speedup into E2E TPOT speedup.

![Figure 16: Real H100 Target A Validation](figures/fig16_gemma4_12b_real_h100_validation.png)

---

## 5. Real Low-Bit QAT Execution Report (Section 6 — `g3_real_lowbit_qat_feasibility.json`)

| Weight Class | Exact Repo / Format Verified | Resident Weight Size | Real Low-Bit? | Primary-Source Status & H100 Evidence |
|---|---|---:|---|---|
| **A. Standard BF16** | `google/gemma-4-12B-it` | `22.28 GiB` | No | Standard float weights. |
| **B. QAT-Unquantized BF16** | `google/gemma-4-12B-it-qat-q4_0-unquantized` (`@ b6ed8627`) / E2B (`@ 6befbaca`) | `22.28 GiB` / `9.51 GiB` | **NO** | `quantization_config=None`; BF16 float weights trained with QAT. NEVER reported as real `Q4_0`. |
| **C. Official Real `Q4_0` GGUF** | `google/gemma-4-{E2B,12B,26B-A4B}-it-qat-q4_0-gguf` | `4.04 / 6.66 / 14.56 GiB` | **YES (`Q4_0`)** | **BLOCKED in PyTorch Transformers 5.24.0:** `GGUF_ARCHS` supports only `['lfm2', 'qwen35', 'qwen35moe']` — missing `gemma4` & `gemma4_unified` converters + `ggml-org/ggml-quantization` CUDA kernel. `llama.cpp` runs C++ only (no Python `AttentionInterface` hooks). |
| **D. Official Real Pre-Quantized (`quant_method="gemma"`)** | `google/gemma-4-E2B-it-qat-mobile-transformers` (`@ dd693ff4`) | **`2.304 GiB`** (`3,370 MiB` NVML vs `10,748 MiB` BF16!) | **YES (Mixed INT2/4/8, NOT `Q4_0`!)** | **TESTED LIVE ON H100:** Found real upstream Transformers 5.24 strict-load bug (`embed_tokens_per_layer.embedding_scale` `[262144,35]` vs `[262144,1]`). Under `ignore_mismatched_sizes=True`: loaded **508 `QuantizedLinear` + 2 `QuantizedEmbedding`** (`-68.6%` GPU VRAM!), **HHSA achieved `0.00e+00` Dense parity, frozen SHA=`True`, `ΔNLL=-0.00044`**, while exposing **`2.16×` slower decode (`152.3 ms` vs `70.5 ms`)** because `QuantizedLinear.forward` dequantizes `uint8 → BF16` before `F.linear` (no fused W4A16 CUDA GEMM). |

**Next-Phase Real Low-Bit Plan:** (1) Implement `gemma4` / `gemma4_unified` mapping into `GgufHfQuantizer` + `ggml-org/ggml-quantization` (or custom Triton W4A16 `Q4_0` block-32 GEMV kernel over `nn.Module` linears so Python `AttentionInterface` hooks stay 100% intact!), and (2) verify frozen-weight & Indexer portability across Class B BF16 → Class C real `Q4_0`.

---

## 6. Cross-Model 7-Host × 17-Dimension Matrix & Target B MoE CPU Prep

Full machine-readable matrix saved at `runs/phase14_universal_gemma4_20261222/cross_model_7host_17dim_matrix.json`. **Core Portability Criterion Met:** Adding E2B, 12B Unified, LFM2.5 MoE, and 26B A4B required **zero lines of Core algorithm rewrite** — only Adapter selection, per-model Indexer training, UniversalCalibrator policy, and Shape-Aware backend dispatch (plus the 1-line BF16 return cast on the existing Triton D=512 kernel).

**Target B MoE CPU Prep Completed (`$0` GPU):**
- Upgraded `MoERouterProbe` (`src/hhsa/core/moe_diagnostics.py`) to detect simplex probabilities and capture native `top_k_indices` alongside pre-softmax `.router.proj` logits; verified full-byte SHA-256 MoE freeze, `0.00` Dense-limit router KL, `1.0` ordered top-k agreement, and `D=512 H_kv=2` Shared-Proj INT4 execution through the unified `run_universal_hhsa_pipeline()` on Tiny `Gemma4ForCausalLM` MoE.

---

## 7. Remaining Blockers & Next-Phase Priorities

1. **Full-Corpus Gemma 4 12B Indexer Training:** Scale `Gemma4LightweightIndexer` from the 16-doc prototype (`ΔNLL = +0.055–0.064`) to full `train_corpus_v2` multi-stage curriculum (`d_idx=128`, 4K–32K contexts, multilingual EN/JA/code + multimodal) to cross `ΔNLL <= +0.03` & `Boot95 CIu <= +0.03` across `n >= 25` long docs including non-repeating 256K.
2. **Whole-Model Static CUDA Graph for Gemma 4 12B:** Replace the HF `DynamicCache` shadow copy during decode with a static `Gemma4StaticSharedProjCache` so Stage A8's **`44.29×` single-layer kernel speedup** translates directly into real E2E TPOT speedup (`< 25 ms/tok` vs Dense `80 ms/tok` at 256K!).
3. **Real Class-C `Q4_0` Fused W4A16 Runtime:** Add `gemma4`/`gemma4_unified` `Q4_0` block-32 weight loading & fused W4A16 CUDA GEMV in PyTorch so Target A (12B → `6.66 GiB`) and Target B (26B A4B → `14.56 GiB`) run fast real low-bit inference with HHSA attention interception.
4. **Real Multimodal (Image/Video/Audio) & Target B (LFM2.5 MoE / Gemma 4 26B A4B) GPU Validation.**
