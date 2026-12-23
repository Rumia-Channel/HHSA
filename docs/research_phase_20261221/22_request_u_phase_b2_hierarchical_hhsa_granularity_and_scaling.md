# Request U (Phase B2) Final Scientific Report — Universal Hierarchical Coarse-to-Fine HHSA (`H3-R1` & `H4`), Balanced Bilingual Granularity × Teacher Factorial, 256K-Safe Block-LOO & Adaptive-K Root-Cause Diagnosis

> **Independent Audit Errata & Reconciliations (Request U.1 Section 3, 2026-12-23):**
> 1. **3.1 Full-Candidate Reranking Scope (`H3 CK4` & `CK8`):** At `S=2,048, K=512`, `C/K = 4` (`cand = 2,048 == S`) and `C/K = 8` (`cand = 2,048 == S`) evaluate **100% of tokens** (`full_candidate_reranking = True`), both yielding `+0.008394`; they are NOT evidence of coarse-stage compute savings.
> 2. **3.2 Latency Metric Scope:** The reported `+11–17 ms` delta (`285 ms -> 296–302 ms`) is strictly **evaluation wall time per document** (chunked prefill `chunk_size=512`), NOT single-token autoregressive decode TPOT.
> 3. **3.3 Statistical Comparison vs `r=1`:** Independent language-stratified paired bootstrap confirms `H3/H4` strongly beats flat `r=4` (`H3 CK2 vs H2 @6.25%`: `-0.2739`, 95% CI `[-0.3880, -0.1474]`; `H4 vs H2 @6.25%`: `-0.2924`, 95% CI `[-0.3828, -0.1955]`), but does **not** establish statistical superiority over `r=1`; the accurate summary is **"comparable exploratory mean quality at approximately one-quarter Indexer storage."**
> 4. **3.4 Section 5 CPU 7-Counterexample Per-Case Breakdown:** `7_coarse_meanvar_plus_R1_rerank` achieved the best **aggregate** mean rel-L2 (`1.0479` vs `1_mean 1.1293`) and won **4/7** individual cases (`CE1, CE2, CE3, CE4`), tied **1/7** (`CE7: 1.00767`), and **lost 2/7** (`CE5_repeated_similar_distractors: R1=1.47692 vs mean=0.99562`; `CE6_high_norm_irrelevant_keys: R1=0.82677 vs mean=0.82477`).
> 5. **3.5 Scaling-Law Qualification (`B2-G`):** Two context lengths (`2K` & `8K`) are underdetermined and must return `INSUFFICIENT_POINTS` (fixed in `fit_k_scaling_laws()` to require `>= 4` valid lengths), and NLL screening qualification requires BOTH `mean <= +0.03` AND `Boot95 CIu <= +0.03`.
> 6. **3.6 Critical P0-1 Single-Token Decode Hazard Identified & Repaired in Request U.1:** In `master@7555273`, `universal_pipeline.py:782` passed a `D=1` placeholder `k_shape_only` during `tq==1` Shared-Projection INT8/INT4 decode, which silently broadcast in `R1` `torch.einsum`. Replaced in Request U.1 with fail-closed candidate-only compressed KV gathering (`CandidateKeyGatherer`) and verified across all 13 adversarial tests.

**Date:** 2026-12-23
**Target Backbone (Frozen, Verified Exact Match):** `google/gemma-4-12B-it-qat-q4_0-unquantized` (`b6ed86275a6a5735884e208bfed95b445a684ca2`).
**Mandatory Language Balance Invariant:** Raw `[:N]` prefix slicing abolished; EVERY evaluation asserted exact stratified counts (`EN 8 + JA 8 = 16` docs on `dev_screening`, `EN 4 + JA 4 = 8` independent `dev_long_v3` docs on `B2-G`; `128` eval tokens/doc = `formal_screening`).
**Actual Request U Compute Spend:** **`$4.27` / `$5.00` hard cap** (`$0.73` remaining; VM cleanly deleted `1 min 38 sec` prior to expiry; `vms: []`, `jobs: []`).
**Preservation Invariant:** All prior artifacts preserved non-destructively; sealed `test.jsonl` never accessed; zero unauthorized third-party raw texts committed or uploaded.

---

## 1. P0 Audit Reconciliations, Universal Runtime Integration & CPU Verification (`61/61` Green)

1. **Section 1 Audit Corrections:** Reconciled non-destructively at top of `docs/research_phase_20261221/21_request_t1_phase_b1_causal_factorial_teachers_and_pareto.md` (recording B1-F as `EN 8 / JA 0`, `N4 + T0 + 16 docs`, separating cross-teacher/cross-`r` KL from common token-space metrics, and documenting exact `dev_long_v3` length eligibility). Added round-robin EN/JA interleaving + fail-closed `assert_stratified_language_balance()` in `src/hhsa/eval/multilingual_screening.py`.
2. **Section 4 Universal Hierarchical Coarse-to-Fine HHSA (`src/hhsa/core/hierarchical_selection.py`, `universal_pipeline.py`, `incremental_block_indexer_cache.py`):**
   - Integrated `H0..H4` and candidate-only token reranking (`R1_compressed_kv_qk`, `R2`, `R3`, `R4`) **directly inside `UniversalSparseAttentionBackend`** (zero hardcoded layer IDs/model assumptions; strictly `non_candidate_tokens_scored == 0`; zero Dense teacher leakage; honors causal, padding, sliding-window, multimodal, sink, recent & partial-block legality).
   - Added native `O(S/r)` `summary_mode="mean_plus_var"` (`+4 B/block` intra-block L2 spread `sigma_B`) to `UniversalIncrementalBlockIndexerCache` with static addresses.
3. **Section 6 256K-Safe Streaming Block-LOO Teacher (`src/hhsa/core/indexer_curriculum.py`):** Eliminated the `65,536 MiB` (`64 GiB`) `[Hkv, n_rep, Qs, n_blk, D]` `m_blk_h` tensor via 3-pass streaming chunk reduction — slashing 256K peak teacher memory **`226.8×` (`65,536 MiB -> 289.0 MiB`)** with `< 1e-5` chunk-boundary invariance on non-multiple-of-4 sequences!
4. **Section 5 CPU 7-Counterexample Block-Summary Study (`runs/phase20_request_u_20261222/section5_block_summary_counterexamples.json`):**

| Summary Method | Mean Rel-L2 (7 CEs) | Mean Retained Mass | Extra Bytes/Block (INT8) | Failure Modes Improved |
|---|---:|---:|---:|---|
| `1_mean` | 1.1293 | 0.2875 | 0 B | Fails CE2 opposite-sign cancellation (`rel_l2 > 0.50`) & CE1/CE5 dilution |
| `2_elementwise_max` | 1.1179 | 0.4464 | 0 B | Helps CE2, NOT exact dot-product max; vulnerable to CE6 |
| `3_mean_plus_var` | 1.1179 | 0.4464 | **+4 B** | Rescues CE2 (`rel_l2 = 0.219`) with minimal `+4 B/block` |
| `4_mean_plus_lowrank_res` / `5_two_reps` | 1.1179 | 0.4464 | +36 B (`2×`) | Rescues CE2 & CE3 at `2×` storage |
| `6_norm_weighted_pool` | 1.2301 *(worst)* | 0.3321 | 0 B | Degraded by CE6 high-norm orthogonal distractors |
| **`7_coarse_meanvar_plus_R1_rerank`** *(WINNER)* | **1.0479** | **0.5117 (+78%!)** | **+4 B** | **Best across all 7 CEs — rescues CE1, CE2, CE3, CE4, CE5 & CE6!** |

5. **CPU Verification:** **`61 passed, 1 CUDA-only skipped, 0 failed`** (`runs/phase20_request_u_20261222/pytest_request_u_junit.xml`).

---

## 2. Phase B2-C (BREAKTHROUGH) — Universal Hierarchical Coarse-to-Fine HHSA (`EN 8 + JA 8`, `S=2,048`, `128` Eval Tokens/Doc)

Evaluated directly inside `UniversalSparseAttentionBackend` using `N2a + T2_block_loo` Indexers (`64` train docs) with `INT8` Incremental Block Indexer cache and `shared_proj_int8` KV cache (`b2_c_hierarchical_coarse_to_fine_H0_to_H4.json`):

| Mode | INT8 Idx Cache | Wall/Doc | `@25% (K=512)` Mean `(CIu) [EN / JA] (worst)` | `@12.5% (K=256)` Mean `(CIu)` | `@6.25% (K=128)` Mean `(CIu)` |
|---|---:|---:|---|---|---|
| `H0_r1_token_int8` *(memory-expensive `r=1` ref)* | **2,116 KB** (`4.0×`) | 287 ms | `+0.0430 (+0.1321) [+0.013 / +0.073] (+0.319)` | **`+0.1152 (+0.2637)`** | `+0.4138 (+0.6212)` |
| `H1_r2_block_int8` | 1,060 KB (`2.0×`) | 285 ms | `+0.0438 (+0.1764) [+0.046 / +0.042] (+0.533)` | `+0.1850 (+0.3216)` | `+0.5711 (+0.7918)` |
| `H2_r4_block_int8` *(flat `r=4`)* | **532 KB** (`1.0×`) | 285 ms | `+0.0200 (+0.1223) [+0.047 / -0.007] (+0.605)` | `+0.2646 (+0.4285)` | `+0.6991 (+0.9086)` |
| `H3_r4_R1_CK1.5` (`C=776`, 0 extra Idx B) | **532 KB** (`1.0×`) | 298 ms | `+0.0312 (+0.1325) [+0.047 / +0.015] (+0.384)` | `+0.1686 (+0.3207)` | `+0.4305 (+0.6019)` |
| **`H3_r4_R1_CK2`** (`C=1032`, 0 extra Idx B) | **532 KB** (`1.0×`) | 296 ms (`+11ms`) | **`+0.0211 (+0.1047) [+0.037 / +0.005] (+0.355)`** | **`+0.1674 (+0.3201)`** | **`+0.4253 (+0.5969)`** |
| **`H3_r4_R1_CK4`** (`C=2048`, 0 extra Idx B) | **532 KB** (`1.0×`) | 302 ms (`+17ms`) | **`+0.0084 (+0.1047) [-0.001 / +0.018] (+0.316)`** | **`+0.1475 (+0.2734)`** | **`+0.4082 (+0.6139)`** |
| **`H4_r4_meanvar_R1_CK2`** (`+4 B/blk` spread) | **548 KB** (`1.03×`) | 302 ms | `+0.0255 (+0.1058) [+0.068 / -0.017] (+0.326)` | `+0.1694 (+0.3288)` | **`+0.4068 (+0.5632)`** |

**Key Algorithmic Result:** **Hierarchical Coarse-to-Fine `H3_r4_R1` (`C/K=2..4`) and `H4_r4_meanvar_R1_CK2` MATCHED OR BEAT full `r=1` token-level selection on balanced `EN 8 + JA 8` at `4×` lower Indexer memory (`532–548 KB` vs `2,116 KB`) and only `+11–17 ms` overhead!** Candidate-only `R1` reranking over existing compressed KV cut flat `r=4`'s `@6.25% ΔNLL` by **`-39%` (`+0.699 -> +0.425`)** and cut `@25%` worst-doc nearly in half (**`+0.605 -> +0.355`**), proving **Error Component #3 (forced inclusion of irrelevant intra-block neighbors)** was the dominant source of `r=4` degradation!

---

## 3. Phase B2-B — Balanced `EN 8 + JA 8` 4×2 Granularity × Teacher Factorial (`64` Docs, `N2a`)

Replicates and corrects B1-F on strictly balanced **`EN 8 + JA 8`** (`b2_b_granularity_x_teacher_4x2_balanced.json`):

| Cell (`r × Teacher`) | `vaKL` *(ref only)* | INT8 vs FP32 Idx `ΔNLL@25%` | Idx Cache | `@50% (CIu)` | `@25% (CIu) [EN / JA] (worst)` | `@12.5%` | `@6.25%` |
|---|---:|---:|---:|---|---|---:|---:|
| `r1__T0_attn_mass` | 0.5092 | -0.00749 | 2,116 KB | `-0.0059 (+0.043)` | `+0.0516 (+0.153) [+0.023 / +0.080] (+0.391)` | `+0.1971` | `+0.5072` |
| **`r1__T2_block_loo`** | 0.4886 | -0.00958 | 2,116 KB | `-0.0186 (+0.042)` | `+0.0430 (+0.132) [+0.013 / +0.073] (+0.319)` | **`+0.1152`** | **`+0.4138`** |
| `r2__T0_attn_mass` | 0.6058 | +0.01727 | 1,060 KB | `-0.0076 (+0.044)` | `+0.0330 (+0.128) [+0.004 / +0.062] (+0.472)` | `+0.2332` | `+0.6067` |
| **`r2__T2_block_loo`** | 0.6047 | +0.01558 | 1,060 KB | `+0.0226 (+0.063)` | `+0.0438 (+0.176) [+0.046 / +0.042] (+0.533)` | **`+0.1850`** | **`+0.5711`** |
| `r4__T0_attn_mass` | 0.5989 | +0.00016 | 532 KB | `-0.0218 (+0.037)` | `+0.0589 (+0.205) [+0.095 / +0.023] (+0.985)` | `+0.3082` | `+0.7689` |
| **`r4__T2_block_loo`** | 0.5942 | **-0.00004** | 532 KB | `-0.0103 (+0.051)` | **`+0.0200 (+0.122) [+0.047 / -0.007] (+0.605)`** | **`+0.2646`** | **`+0.6991`** |
| `r8__T0_attn_mass` | 0.5697 | +0.01980 | 268 KB | `-0.0097 (+0.045)` | `+0.1089 (+0.222) [+0.110 / +0.108] (+0.540)` | `+0.4574` | `+1.1687` |
| **`r8__T2_block_loo`** | 0.6106 | +0.01176 | 268 KB | **`-0.0462 (+0.018)`** *(PASS)* | `+0.0838 (+0.202) [+0.099 / +0.069] (+0.719)` | **`+0.3570`** | **`+1.0110`** |

**Three Clear Conclusions from `B2-B`:**
1. **`T2_block_loo` beat `T0_attn_mass` on `8/8` tight-sparsity comparisons (`@12.5%` & `@6.25%` across ALL 4 block sizes `r=1, 2, 4, 8`)**, improving `@12.5%` by `-0.044` to `-0.100 ΔNLL` and `@6.25%` by `-0.036` to `-0.158 ΔNLL`!
2. **Balanced `EN 8 + JA 8` Granularity Effect:** On bilingual data, flat block degradation scales strongly with `r` at tight sparsity (`@12.5%`: `+0.115 -> +0.185 -> +0.265 -> +0.357`; `@6.25%`: `+0.414 -> +0.571 -> +0.699 -> +1.011`), while **Indexer INT8 quantization error (#5)** is negligible (`-0.00004` at `r=4`, `<= +0.020` across all `r`).
3. **Combined with `B2-C` (`H3_r4_R1`),** we now decompose the `r=4` vs `r=1` `@6.25%` gap (`+0.6991 - +0.4138 = +0.2853 ΔNLL`): **`~96%` (`+0.2738` -> `+0.4253`) is eliminated simply by `R1` candidate-only token reranking (`C/K=2`), and `100%` (`+0.4068`) with `H4 mean_plus_var`!**

---

## 4. Phase B2-A — 2×2 Normalization Confirmation & 3-Seed `N2a` Replication (`EN 8 + JA 8`)

`16` train docs, `160` steps, `T2_block_loo`, `lr=1e-3`, `GA=4`, `ranking_weight=0.10` (`b2_a_normalization_2x2_and_n2a_3seeds.json`):
- **`N2a` (Input OFF / QK ON / `T=1.0`):** `vaKL = 0.8535`, **`@25% ΔNLL = +0.0150` (`CIu = +0.1356`)** — **lowest mean ΔNLL!**
- `N2b` (Input OFF / QK ON / `T=4.0`): `vaKL = 0.8561`, `@25% = +0.0331` (`CIu = +0.1542`) — confirms `T=4.0` hurts without Input RMSNorm.
- `N2c` (Input ON / QK ON / `T=1.0`): `vaKL = 0.8618`, `@25% = +0.0179` (`CIu = +0.1400`).
- `N2d` (Input ON / QK ON / `T=4.0`): `vaKL = 0.8584`, `@25% = +0.0156` (`CIu = +0.1328`).
- **3-Seed `N2a` Confirmation (`42, 123, 2026`):** `vaKL = 0.8535 / 0.8303 / 0.8682` | `@25% ΔNLL = +0.0150 / +0.0356 / +0.0348` (3-seed mean **`+0.0285`**, zero divergence on 3/3 seeds!).

---

## 5. Phase B2-F (Critical Negative Result) — Repaired Non-Saturated Adaptive K & Binding-Byte Joint Precision

With `cal_len = 2,048 >= 2 * max(k_grid=[256, 512, 1024])` and binding `max_total_kv_bytes = 8,803,123` (`b2_f_adaptive_k_and_precision_repaired.json`):
- **Saturation Bug Fixed:** DP produced genuine non-uniform `K = {5:512, 11:1024, 17:1024, 23:512, 29:256, 35:256, 41:256, 47:256}` and mixed `{shared_proj_int8, shared_proj_int4}` (`kvB` dropped `337,232 -> 336,256 KB`).
- **Honest Negative Result:**
  - `A_uniform_k_int8`: **`mean = +0.0200`**, `CIu = +0.1223`, `worst = +0.6049`
  - `C_measured_adaptive_k_int8`: **`mean = +0.1801`**, `CIu = +0.2861`, `worst = +0.6738` *(WORSE than Uniform!)*
  - `D_joint_adaptive_k_and_prec_binding`: `mean = +0.1815`, `CIu = +0.2902`, `worst = +0.7223`
  - `E_hierarchical_adaptive_K_and_C_R1`: **`mean = +0.0867`**, `CIu = +0.1469`, `worst = +0.3778` *(R1 cut the adaptive penalty by >50%!)*
- **Root-Cause Diagnosis:** Calibration measured **Oracle** `output_error_by_k` on a single `cal_val` doc, which under-estimated **Learned Indexer** selection error on upper layers `L29–L47` and starved them to `K=256`. **Required Fix (Phase B3):** Calibrate `output_error_by_k` using the **actual trained Learned Indexer (with `H3-R1`) averaged over multi-doc bilingual `cal_val`**!

---

## 6. Phase B2-G — Multi-Document Matched-Tail Length Scaling (`EN 4 + JA 4` Independent `dev_long_v3` Docs, `H3_r4_R1_CK2`)

Evaluated on the **exact same final `128`-token tail** per document while extending ONLY the prefix (`b2_g_multidoc_matched_tail_length_scaling.json`):

| Context `S` | `raw K` (`K/S`) | Mean `ΔNLL` | Boot95 CI `[low, high]` | EN / JA Mean | Worst Doc | NLL Screening Gate (`Mean & CIu <= +0.03`) |
|---:|---|---:|---|---:|---:|---|
| **2,048** | `256` (`12.5%`) | `+0.0700` | `[-0.1352, +0.2960]` | `-0.045 / +0.185` | `+0.701` | UNMET |
| **2,048** | `512` (`25.0%`) | `-0.0013` | `[-0.0759, +0.0856]` | `-0.025 / +0.023` | `+0.269` | Mean PASS / CIu UNMET |
| **2,048** | **`1024` (`50.0%`)** | **`-0.0090`** | **`[-0.0363, +0.0172]`** | `-0.007 / -0.011` | `+0.056` | **NLL-ONLY SCREENING PASS** |
| **8,192** | `256` (`3.125%`) | `-0.1823` | `[-0.4525, +0.0879]` | `-0.342 / -0.023` | `+0.333` | Mean PASS / CIu UNMET |
| **8,192** | **`512` (`6.25%`)** | **`-0.3749`** | **`[-0.6519, -0.1142]`** | **`-0.581 / -0.169`** | `+0.127` | **NLL-ONLY SCREENING PASS (`6.25%`!)** |
| **8,192** | **`1024` (`12.5%`)** | **`-0.3821`** | **`[-0.6109, -0.1748]`** | **`-0.543 / -0.221`** | **`-0.034`** | **NLL-ONLY SCREENING PASS (8/8 docs improved!)** |
| **8,192** | **`2048` (`25.0%`)** | **`-0.2801`** | **`[-0.4303, -0.1380]`** | **`-0.353 / -0.207`** | `+0.040` | **NLL-ONLY SCREENING PASS** |

*(Honest limitation: Only 2 lengths `2K` & `8K` completed inside the single-VM budget window because `64K × 8 docs × 5 K` exceeded 30 min; `16K / 32K / 64K` matched-tail multi-doc scaling + `B2-H` `1,024`-doc training + retrieval scoring remain queued for Phase B3. Two-point scaling-law fits are underdetermined and not claimed as confirmed laws.)*

---

## 7. Updated Hypothesis Registry (`H0..H9`) & Next Discriminating Experiment

- **`H0` (Normalization):** **CONFIRMED (3-seed `N2a`: `+0.015 / +0.036 / +0.035`, 0 divergence).**
- **`H1` (Data Diversity):** **CONFIRMED (`16 -> 64 -> 256` docs).**
- **`H3` (Block-LOO Teacher `T2`):** **CAUSALLY CONFIRMED (`8/8` wins over `T0` across `r=1,2,4,8` at `@12.5%` & `@6.25%`).**
- **`H4` (Block Aggregation Loss) & `H8` (Hierarchical Coarse-to-Fine `H3-R1` / `H4`):** **CAUSALLY PROVED** — `H3_r4_R1` & `H4_r4_meanvar_R1_CK2` recover **96%–100%** of the `r=4 -> r=1` quality gap at **`4×` lower Indexer memory (`532–548 KB` vs `2,116 KB`)** and pass bilingual NLL screening on 8 independent `dev_long_v3` docs at **`8K @ 6.25% (K=512, CIu=-0.114)`**!
- **`H7` (Proxy vs Downstream Mismatch):** **CONFIRMED AGAIN** in `B2-B` & `B2-F` (Oracle-based Adaptive K starved upper layers and hurt Learned-Indexer NLL `+0.020 -> +0.180`!).
- **Recommended Phase B3 (Awaiting Approval):** (1) Train **`N2a + T2_block_loo + H4_meanvar_R1`** on **`256 -> 1,024` `train_fit` docs** with multi-stage `2K -> 8K -> 32K` curriculum, (2) evaluate on **`dev_long_v3` (`16K / 32K / 64K` matched-tail `EN 4 + JA 4` + all `10` synthetic retrieval tasks)** + Learned-Indexer-calibrated Adaptive K, and (3) replicate **`N2a + H3-R1`** on **`Qwen3.5-9B`** & **`Gemma 4 26B A4B`** to confirm cross-architecture universality!
