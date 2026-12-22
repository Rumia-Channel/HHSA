# Model-Specific Dependency Audit & Portability Remediation (`src/hhsa/`, 166 Files)

**Audit Script:** `src/hhsa/research/model_dependency_audit.py`  
**Machine-Readable Output:** `runs/phase13_model_agnostic_realignment_20261221/model_dependency_audit.json`  
**Policy:** Existing Qwen3.5-9B research scripts, artifacts, and `b8834d1` / `cf1b7fc` baselines are preserved 100% untouched for historical reproducibility. All new portability infrastructure isolates model specifics cleanly out of Core.

---

## 1. Classification Across All 166 Python Files (`A–F`)

| Category | File Count | Role & Rule | Representative Modules |
|---|---:|---|---|
| **A. Completely Model-Agnostic Core** | **94** | Zero model-name checks, arbitrary layer IDs/counts/head dims, arbitrary GQA/MQA/MHA | `core/contracts.py`, `core/architecture_discovery.py`, `core/universal_calibrator.py`, `core/modality_boundary.py`, `core/moe_diagnostics.py`, `core/auto_budget_calibrator.py`, `core/indexer.py`, `core/oracle.py`, `core/sparse_attention.py`, `cache/static_candidate_cache.py` |
| **B. Adapter-Isolated Model Specifics** | **4** | All HF module paths, KV cache aliases, `attention_k_eq_v`, native KV sharing, MoE/SWA/GDN hooks isolated here | `adapters/base.py`, `adapters/qwen3.py`, `adapters/hybrid.py` (`Qwen35Adapter`, `Lfm3Adapter`, `Lfm25MoEAdapter`, `Gemma4Adapter`) |
| **C. Hardware-Specific Backend** | **14** | Triton/CUDA/ROCm shape-specialized kernels behind shape-aware dispatcher | `kernels/universal_attention_dispatch.py`, `kernels/triton_d512_kivi_shared_kv.py`, `kernels/triton_kivi_static_graph.py`, `kernels/triton_kivi_static_graph_opt.py`, `kernels/triton_kivi_static_graph_r25.py`, `kernels/triton_exact_topk.py`, `kernels/triton_int8_indexer_selection.py` |
| **D. Model-Specific Research Artifacts** | **44** | Preserved untouched for historical reproducibility of Phases 0–7 & R1–R32 | `research/r1..r31*.py`, `eval/s1_*`, `eval/s2_*`, `eval/s3_*`, `eval/r14..r29*.py` |
| **E. Auto-Calibrated / CLI Defaults** | **8** | Parameters that MUST be supplied by `UniversalCalibrator` (never hardcoded in Core) | `eval/p8b_formal_gate.py` (`DEFAULT_MODEL_KEY`, `DEFAULT_F2L` CLI defaults), `eval/phase7_portability.py` (`HOSTS` registry), `training/hierarchical_distillation.py` |
| **F. Portability Blockers (Audited & Remediated)** | **2** *(legacy aliases)* | Identified blockers remediated via universal interfaces while keeping backward-compatible legacy aliases | `kernels/triton_l3_temporal_reuse.py` (`UniversalTemporalReuseConfig` added), `cache/hybrid_static_graph.py` (`temporal_reuse_layers` added) |

---

## 2. Specific Hardcoded Dependencies Found & Remediation Status (`BLK-1` – `BLK-5`)

| ID | Hardcoded Model-Specific Dependency Found | Impact on Target A (`12B`) & Target B (`26B A4B`) | Concrete Remediation Implemented (CPU-Verified) |
|---|---|---|---|
| **BLK-1** | `triton_l3_temporal_reuse.py:22` (`ALLOWED_TEMPORAL_REUSE_LAYERS={3}`) & `hybrid_static_graph.py` (`lid==3`) | On Gemma 4 12B (`[5,11,17,23,29,35,41,47]`), 26B (`[5,11,17,23,29]`), and LFM2.5 (`[2,6,10,14,18,21]`), layer 3 is NOT a global full-attention layer! | Added `UniversalTemporalReuseConfig(eligible_layers=...)` and `StaticFusedSparseBackend(..., temporal_reuse_layers=...)` keyed by arbitrary calibrated leader IDs (still rejecting uniform blanket reuse!). Legacy `L3TemporalReuseConfig` retained strictly for R28 test compatibility. |
| **BLK-2** | `triton_kivi_static_graph_r25.py:660` (`d == 256`, `n_rep == 4`) & `triton_kivi_static_graph_opt.py` (`opt_v2` D=256 focus) | Target A/B Global layers use **`D=512`**, **MQA (`H_kv=1`)** / **GQA-8 (`H_kv=2`)**, and **`attention_k_eq_v=True`**! | Built `kernels/universal_attention_dispatch.py`: pure shape-aware routing across `D ∈ {64,128,256,512}`, MQA/GQA/MHA, dual KIVI, and `d512_shared_proj_kivi` (`triton_d512_kivi_shared_kv.py`). `opt_v2`/`r25` fire ONLY on exact `D=256` geometry match. |
| **BLK-3** | `adapters/hybrid.py:_guard_text_forward` unconditionally rejects `attention_mask`, `pixel_values`, `input_features`, `mm_token_type_ids` | Blocks multimodal Text/Image/Video/Audio inputs and Gemma 4's native bidirectional vision attention mask! | Added `allow_multimodal_inputs: bool = False` opt-in mode on `_HybridAdapter`/`Gemma4Adapter` (preserving strict text guard by default) + `core/modality_boundary.py` (`partition_boundary_safe_blocks` + `build_gemma4_multimodal_attention_mask`). |
| **BLK-4** | `phase7_portability.py:HOSTS` omitted Gemma 4 12B, 26B A4B, and LFM2.5 MoE; no universal discovery or MoE router diagnostics | Cannot register/discover Target A/B or diagnose MoE router drift without ad-hoc scripts | Added `core/architecture_discovery.py` (inspecting config + live `nn.Module` + explicit `CapabilityMatrix`), `Lfm25MoEAdapter`, `core/moe_diagnostics.py` (`MoERouterProbe` + checksum), and registered `gemma4-12b-qat`, `gemma4-26b-a4b-qat`, `lfm25-8b-a1b` in `HOSTS`. |
| **BLK-5** | `eval/r27_hybrid_calibrate.py:37` (`QWEN_LAYERS`, `QWEN_F2L`) and manual L11/L31 references in Qwen eval scripts | Cannot automatically derive `K/C`, topology (`independent` vs `shared`), protected layers, KV precision, or reuse eligibility on new architectures | Built `core/universal_calibrator.py` (`calibrate_universal_policy`) with ZERO hardcoded layer IDs — verified by metamorphic index-permutation & sensitivity-inversion tests across 5/8/12-layer architectures (`tests/test_universal_discovery_and_calibration.py`). |
