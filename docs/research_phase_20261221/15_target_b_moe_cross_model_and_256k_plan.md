# Target B (MoE & Gemma 4 26B A4B), Cross-Model Generalization Matrix & 256K Execution Plan

**Machine-Readable Artifacts:** `runs/phase13_model_agnostic_realignment_20261221/cross_model_and_256k_feasibility.json`  
**Regression Suites:** `tests/test_target_b_moe_and_gemma4_26b_contracts.py` & `tests/test_universal_discovery_and_calibration.py` (**30/30 passed**).

---

## 1. Target B — MoE Compatibility (`LFM2.5-8B-A1B` Precursor & `Gemma 4 26B A4B QAT`)

### 1.1 Architectural Comparison
| Property | **LFM2.5-8B-A1B-Base** (`6cfb83b0...`, Precursor) | **Gemma 4 26B A4B QAT** (`f1e06dc5...`, **FINAL TARGET B**) |
|---|---|---|
| Total / Active Params | `~8.3B` / `~1.5B` | `~26B` / `~4B` |
| Layer Mix | `24` total (`6` Full-Attn `{2,6,10,14,18,21}` + `18` Short-Conv) | `30` total (**`5` Global `{5,11,17,23,29}`** + `25` SWA `w=1024`) |
| Global Geometry | `Hq=32, Hkv=8 (GQA-4)` | **`Hq=16, Hkv=2 (GQA-8), D=512, attention_k_eq_v=True, scaling=1.0`** |
| MoE Topology | `32` Experts, `Top-4` | **`128` Experts, `Top-8`** |
| Context / Modalities | `128,000` (128K), Text-only | **`262,144` (256K)**, Text / Image / Video (no native audio) |

### 1.2 CPU Tiny Real-Module MoE Verification (`test_target_b_moe_and_gemma4_26b_contracts.py`)
- **Router / Expert / Gate Parameter Freeze (Full-Byte Bit-Exact):** `compute_moe_frozen_checksum(model)` hashes every raw byte (`view(torch.uint8)`) of every Router, Expert, and Gate tensor (zero sampling; verified by 1-element bit-flip detection test!) across install, Dense, Sparse, and uninstall on a real 10-layer `transformers 5.24` `Gemma4ForCausalLM` MoE (`enable_moe_block=True, num_experts=8, top_k_experts=2`, 5 Global layers `D=512, H_kv=2, attention_k_eq_v=True`).
- **Zero Router Drift at Dense Limit (`K=C=S`):** `MoERouterProbe` hooked all 10 `.router.proj` pre-softmax logits; at `K=S`, **`router_logits_kl < 1e-6`, `top1_agreement = 1.0`, `topk_set_jaccard = 1.0`, `topk_ordered_exact_match_rate = 1.0`** across all 10 layers!
- **Sparse Error Propagation Metrics Implemented:** `compare_moe_routing()` measures `router_logits_kl`, `router_logits_l2`, `top1_agreement`, `topk_set_jaccard`, `topk_set_exact_match_rate`, `topk_ordered_exact_match_rate`, `routing_margin`, `expert_load_balance_cv`, and `rare_expert_activation_drift` on arbitrary MoE hosts without hardcoding.
- **5-Global-Layer Independent Adaptive Budgets:** Verified via `UniversalCalibrator` that architectures with `<= 5` Global layers (`[5,11,17,23,29]`) automatically keep layers independent unless Jaccard exceeds `0.90`, assigning per-layer `K_l` and `shared_proj_int8/4` KV precision strictly on layers with `k_eq_v_shared_proj=True` and `D=512`.
- **Analytical MoE × Lookahead Parallel Overlap (`THEORETICAL ONLY — GPU unverified`):**
  - On **Gemma 4 26B A4B** (`full_attention_layers=[5,11,17,23,29]` → exact gaps `[5,5,5,5]` × `~120 µs` = `600 µs` window per Global transition vs `~253 µs` lookahead Indexer + KV prefetch with `1.15×` HBM contention), double-buffered 2-stream execution can theoretically hide **`100%` of the 4 interior Global Indexer/prefetch transitions (`~1,012 µs/token`)**.
  - On **LFM2.5-8B-A1B** (`full_attention_layers=[2,6,10,14,18,21]` → exact gaps **`[3,3,3,3,2]`** × `~85 µs` = `[255,255,255,255,170] µs` vs `~190 µs` lookahead), theoretically hides **`~929 µs/token`** (`97.9%`, with the final `18→21` 2-layer transition bounded at `170 µs`). Both require real CUDA/HIP Stream profiling under memory contention!

---

## 2. 7-Model Cross-Model Generalization Matrix (Honest Status Separation)

| Model | Arch Disc. | Adapter | Dense Parity | Sparse Quality | Auto Calib | KV Comp | Kernel | Real Q4_0 | Multimodal | 256K Ready |
|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-0.6B** | CPU | **GPU** | **GPU** | **GPU** (`[T1,T2]`) | CPU | **GPU** | **GPU** | Un | Un | Un |
| **Qwen3.5-9B** | CPU | **GPU** | **GPU** | **GPU** (dev 128K 4/4) | **GPU** | **GPU** | **GPU** | Un | Un | Impl |
| **LFM3-1.7B** | CPU | **GPU** | **GPU** | **GPU** (`[T4]`) | CPU | Impl | **GPU** | Un | Un | Un |
| **LFM2.5-8B-A1B** | CPU | Impl | CPU | Un | CPU | Impl | Impl | Un | Un | Un |
| **Gemma 4 E2B** | CPU | CPU | CPU | Un | CPU | CPU | CPU | Un | CPU | Un |
| **Gemma 4 12B (A)** | CPU | CPU | CPU | Un | CPU | CPU | CPU | Un | CPU | Impl |
| **Gemma 4 26B (B)** | CPU | CPU | CPU | Un | CPU | CPU | CPU | Un | CPU | Impl |

*(Legend: **GPU** = GPU-Verified; **CPU** = CPU-Verified on real HF tiny modules; **Impl** = Implemented; **Un** = Unsupported / GPU real-weight pending. Algorithm portability is model-agnostic; trained Indexer checkpoints are strictly per-model and NOT cross-architecture transferable.)*

---

## 3. Theoretical 256K (`N = 262,144`) & Real Low-Bit Memory Feasibility

*(All 256K numbers below are **THEORETICAL** calculations with chunked prefill `chunk=4096` + `expandable_segments:True`; measured H100 anchor is `Qwen3.5-9B @ 128K`: Arm E steady NVML `21.83 GiB`, Peak NVML `36.89 GiB`.)*

| Target Model @ **256K** | Backbone Format | KV Mode | Weights | Global KV | SWA/GDN | Indexer | **Steady Decode** | **Peak Prefill** | **32GB** | **80GB** | **192GB** |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **Target A: 12B** | BF16 QAT-unquant | Dense BF16 | `22.28` | `4.000` | `0.313` | `0.000` | `28.09` | `40.59` | No | **Yes** | **Yes** |
| **Target A: 12B** | BF16 QAT-unquant | Shared-Proj INT4 | `22.28` | `0.600` | `0.313` | `0.064` | `24.76` | `37.26` | No | **Yes** | **Yes** |
| **Target A: 12B** | **Real `Q4_0`** | **Shared-Proj INT4** | `6.80` | `0.600` | `0.313` | `0.064` | **`9.28`** | **`21.78`** | **Yes** | **Yes** | **Yes** |
| **Target B: 26B A4B** | BF16 QAT-unquant | Dense BF16 | `48.50` | `5.000` | `0.195` | `0.000` | `55.20` | `69.20` | No | Tight | **Yes** |
| **Target B: 26B A4B** | **Real `Q4_0`** | Dense BF16 | `14.60` | `5.000` | `0.195` | `0.000` | `21.30` | `35.30` | No | **Yes** | **Yes** |
| **Target B: 26B A4B** | **Real `Q4_0`** | **Shared-Proj INT4** | `14.60` | `0.750` | `0.195` | `0.040` | **`17.09`** | **`31.09`** | Border | **Yes** | **Yes** |

*(All values GiB.)*

**256K Execution Blueprint:**
1. **Prefill:** Chunked prefill (`chunk=4096`) + Online LSE Streaming Teacher for Indexer distillation (eliminating 4 TiB full attention matrix materialization) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (mandatory per R20 fragmentation proof!).
2. **Real Low-Bit Priority:** On 80GB H100/A800, Target A fits in both BF16 (`37.3 GiB`) and real `Q4_0` (`21.8 GiB`), whereas **Target B (`26B A4B`, 128 experts) critically benefits from real `Q4_0` (`69.2 → 31.1 GiB`)**, leaving `>45 GiB` headroom for 256K activation chunks, CUDA Graph capture, and double-buffered MoE Lookahead!

![7-Model Readiness Matrix and 256K Low-Bit Memory Feasibility](figures/fig15_cross_model_capability_and_256k_memory_feasibility.png)

---

## 4. Updated Next-Phase Execution Roadmap (Aligned to Original Mission)

1. **Next GPU Phase 1 (`~$3–$5`, E2B + LFM2.5 Precursor):** Real-weight Gate 0 + QAT BF16 vs real `Q4_0` (`torchao`) 3-form comparison on **Gemma 4 E2B** + real-weight MoE Router preservation & Lookahead profiling on **LFM2.5-8B-A1B**.
2. **Next GPU Phase 2 (`~$5–$8`, Target A 12B Unified 256K):** Real-weight Gate 0 + `D=512 Shared-Projection KV` (INT8 vs packed INT4) Triton GPU parity/speed + `UniversalCalibrator` curve collection on `train_corpus_v2` + Text/Image/Audio mask verification on **Gemma 4 12B QAT**.
3. **Next GPU Phase 3 (`~$15–$25`, Target A & Target B 256K Completion):** Modality-aware Indexer distillation on **12B QAT** (real `Q4_0`, 256K Text/Image/Video/Audio) → Global 5-layer independent adaptive distillation + MoE × Lookahead on **26B A4B QAT** (real `Q4_0`, 256K Text/Image/Video) → single-shot R31 clustered confirmatory evaluation!
