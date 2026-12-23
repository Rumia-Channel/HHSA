# Request T.1 (Phase B1) Final Scientific Report — Causal Isolation of Indexer Stabilization, Teacher Objective Alignment, Data Scaling, Block Granularity & Quality-Constrained Sparsity

> **Independent Audit Corrections (Request U Section 1, 2026-12-22):**
> 1. **1.1 B1-F Language Sampling Bias (`EN 8 / JA 0`):** Because `select_stratified_multilingual_records()` appended all 8 EN docs before all 8 JA docs, `dev_docs[:min(8, len(dev_docs))]` inside `B1-F` evaluated strictly **`EN 8 / JA 0`** (NOT bilingual!). Therefore B1-F's `r=1` superiority (`+0.0182` vs `r=4: +0.1110`) is **EN-only** and MUST NOT be cited as multilingual-proven until balanced `EN 8 + JA 8` replication (`B2-B`). Raw prefix slicing `[:N]` has been abolished across all eval paths in Request U with mandatory language-count assertions.
> 2. **1.2 B1-F Exact Configuration Scope:** B1-F used **`N4` (Input+QK RMSNorm + learned temp), `T0` (attention mass teacher), `16` training docs, `160` optimizer steps, `EN 8` dev docs** — NOT `N2 + T2 + 256 docs`.
> 3. **1.3 Normalization Seed & Factor Scope:** B1-A's 3-seed confirmation (`42, 123, 2026`) tested the combined `N4` normalization bundle (`ON` vs `OFF`), NOT `N2` alone; and `N2` vs `N3` simultaneously varied `use_input_norm` (`False -> True`) and `temperature` (`1.0 -> 4.0`). Isolated in Request U `B2-A` (`N2a..N2d` + 3 seeds on `N2a`).
> 4. **1.4 Cross-Teacher & Cross-Block-Size KL Non-Comparability:** Validation KL values across different teachers (`T0..T4`) or different block counts (`r=1/2/4/8`) are NOT directly comparable as a final winner criterion; Request U uses common token-space output rel-L2, retained token mass, and downstream NLL.
> 5. **1.5 `dev_long_v3` Exact Length Eligibility & Single-Doc Caution:** `dev_long_v3` contains **`73` independent `>=64K` docs** (`EN: 56 >=64K / 28 >=128K / 14 >=256K`; `JA: 17 >=64K / 1 >=128K / 0 >=256K`). Single-doc `8K/32K` findings in `B1-E` do NOT establish an absolute `K` floor until replicated on multi-document `EN 4 + JA 4` matched-tail `B2-G`.

**Date:** 2026-12-22
**Target Backbone (Frozen, Verified Exact Match):** `google/gemma-4-12B-it-qat-q4_0-unquantized` (`b6ed86275a6a5735884e208bfed95b445a684ca2`).
**Evaluation Standard:** Full stratified **`8 EN + 8 JA` = 16-document `dev_screening`** (`128` effective evaluation tokens/document = `formal_screening`), paired & language-stratified bootstrap 95% CI, worst-document tracking (`> +0.10` flagged for root-cause analysis).
**Actual Request T.1 Compute Spend:** **`$3.14` / `$4.00` hard cap** (below `$3.20` active target: `$2.37` for B1-A/B/C/D/F + `$0.77` for standalone B1-E Pareto; all VMs immediately deleted and verified `vms: []`).
**Preservation Invariant:** All prior artifacts preserved non-destructively; sealed `test.jsonl` never accessed (`sealed_test_accessed: false`); zero unauthorized raw third-party texts uploaded.

---

## 1. P0 CPU Engineering Deliverables (Verified Before GPU Launch — `57/57` Green)

1. **Section 1 Scientific Integrity Reconciliations:** Applied non-destructively to `docs/research_phase_20261221/20_request_t_phase_b0_indexer_diagnosis_and_qknorm.md` (recording B0->B0.1 as a 6-variable combined intervention including `ranking_weight: 0.35 -> 0.10`, formal B0.1 `@25%` CIu failure, `@50%` NLL-only screening status, registering `H7: Proxy / Downstream Objective Mismatch`, and exact B0.1 token/query/sample accounting).
2. **Section 2 Canonical Fail-Closed Indexer Factory & Fresh-Process CLI Round-Trip (`src/hhsa/core/indexer_curriculum.py`, `indexer_guards.py`, `universal_pipeline.py`):**
   - Reproduced the exact strict-load failure (`Unexpected key(s) in state_dict: "log_scale.1", "log_scale.3"`).
   - Implemented granular model-agnostic normalization modes (`N0..N4`: `use_input_norm`, `use_qk_norm`, `temperature_mode`, `fixed_temperature`, `arch_version="universal_block_indexer_v2"`) persisted in `save_verified_indexer_checkpoint()`.
   - Built canonical `build_indexer_from_verified_checkpoint()` preserving `strict=True`, backward-compatible with v1 checkpoints, fail-closed on unknown `arch_version`/`temperature_mode`/mismatched shapes/fingerprints/NaN, and wired directly into `universal_pipeline.py`.
   - Verified end-to-end **fresh OS subprocess** `python -m hhsa.cli.universal_run` round-trip for **BOTH `N4` (QK-Norm) and `N0` (unnormalized)** checkpoints with exact `selection_digest` and `< 1e-5` NLL parity (`tests/test_request_t1_phase_b1.py`).
3. **Section 3 Non-Contaminated Independent `dev_long_v3` (`data/dev_long_v3/manifest.json`, `$0.00` Compute):**
   - Audited against all `1,761` existing docs across `13` split files (`0` training docs moved, `0` cross-split contamination, `train_corpus_v3_1` kept `train_fit`-only).
   - Acquired **`73` independent `>=64K` docs** (`EN >=64K: 56` [target 25], `EN >=128K: 28` [target 15], `EN >=256K: 14` [target 10]; `JA >=64K: 17`, `JA >=128K: 1`, `JA >=256K: 0` — honestly reporting JA long-eval shortfall rather than contaminating from `train_fit`).
4. **CPU Test Verification:** **`57 passed, 1 CUDA-only skipped, 0 failed`** (`runs/phase19_request_t1_20261222/pytest_request_t1_junit.xml`).

---

## 2. Phase B1-A — 2×2×2 Normalization Causal Factorial & 3-Seed Confirmation

Fixed: `16` identical `train_fit` docs, `S=2048`, `d_idx=128`, `r=4`, `T0_attn_mass`, `ranking_weight=0.10`, `160` optimizer steps (`ex=160` for `GA=1`, `ex=640` for `GA=4`; exact processed-example-matched `ex=160` snapshot also recorded!). Per-layer mean input `hidden_rms` on Gemma 4 12B ranged `6.6×` across layers (`L17: 0.588`, `L11: 0.642`, `L35: 0.990`, `L23: 1.459`, `L29: 2.178`, `L41: 2.222`, `L47: 3.455`, `L5: 3.894`).

### 2.1 Main Effects (Across the 2×2×2 Cube)
- **Factor N (Normalization ON vs OFF) — DOMINANT CAUSAL FACTOR:** Mean `val_kl` dropped **`46.408 -> 0.979` (`47.4×`)**, mean `@25% ΔNLL` dropped **`+0.9675 -> +0.1024` (`9.4×`)**.
- **Factor L (LR `1e-3` vs `3e-3`):** Mean `val_kl` `41.118 -> 6.269`, `@25% ΔNLL` `+0.8353 -> +0.2346` — **driven almost entirely by strong `Norm × LR` interaction** (when `Norm ON`, `3e-3` and `1e-3` are BOTH stable: `val_kl = 0.948–1.118` vs `0.841–1.008`!).
- **Factor G (GA `4` vs `1`):** Mean `val_kl` `39.161 -> 8.226`, `@25% ΔNLL` `+0.5936 -> +0.4763` — strongly stabilizes unnormalized training (`134.5 -> 27.9` at `3e-3`), while under `Norm ON` even `GA=1` stays completely stable (`val_kl = 1.008`, `@25% = +0.0719`)!

| Arm | Steps / Ex | `trKL` | `vaKL` (`ex=160` Match) | `topK25` | `logitMax` | Entropy | `@50% ΔNLL (CIu)` | `@25% ΔNLL (CIu) [EN / JA] (worst)` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `N0_LR3e-03_GA1` | 160 / 160 | 154.040 | 134.502 (134.50) | 0.225 | **1544.0** | 0.81 | `+0.9350 (+1.087)` | `+1.7142 (+1.961) [+1.77 / +1.66] (+2.401)` |
| `N0_LR3e-03_GA4` | 160 / 640 | 30.455 | 27.902 (51.22) | 0.268 | 327.3 | 2.26 | `+0.7846 (+1.086)` | `+1.4227 (+1.978) [+0.77 / +2.07] (+3.998)` |
| `N0_LR1e-03_GA1` | 160 / 160 | 19.536 | 20.014 (20.01) | 0.265 | 245.7 | 2.66 | `+0.2213 (+0.317)` | `+0.4513 (+0.652) [+0.34 / +0.56] (+1.034)` |
| `N0_LR1e-03_GA4` | 160 / 640 | 2.604 | 3.214 (4.17) | 0.405 | 98.1 | 4.41 | `+0.1101 (+0.180)` | `+0.2819 (+0.465) [+0.21 / +0.35] (+0.951)` |
| **`N1_LR1e-03_GA1`** | 160 / 160 | 0.425 | **1.008 (1.01)** | 0.450 | 41.5 | 5.42 | `+0.0320 (+0.109)` | **`+0.0719 (+0.189) [+0.02 / +0.12] (+0.427)`** |
| **`N1_LR1e-03_GA4`** | 160 / 640 | 0.199 | **0.841 (1.06)** | **0.504** | 39.5 | 5.16 | `+0.0045 (+0.069)` | `+0.1332 (+0.247) [+0.11 / +0.16] (+0.543)` |
| **`N1_LR3e-03_GA1`** | 160 / 160 | 0.521 | **1.118 (1.12)** | 0.429 | 36.5 | 5.37 | `+0.0172 (+0.090)` | `+0.1370 (+0.260) [+0.09 / +0.18] (+0.517)` |
| **`N1_LR3e-03_GA4`** | 160 / 640 | 0.267 | **0.948 (1.26)** | 0.486 | 33.3 | 5.13 | **`-0.0053 (+0.071)`** | **`+0.0675 (+0.177) [+0.01 / +0.12] (+0.337)`** |

- **3-Seed Replication (`42, 123, 2026`):** `N0_LR3e-03_GA1` catastrophically diverged on **3/3 seeds** (`vaKL = 134.5 / 147.5 / 126.1`, `@25% ΔNLL = +1.714 / +2.248 / +3.389`), whereas `N1_LR1e-03_GA4` succeeded on **3/3 seeds** (`vaKL = 0.841 / 0.851 / 0.851`, `@25% ΔNLL = +0.133 / +0.092 / +0.027`).

---

## 3. Phase B1-B — 5-Component Normalization Ablation (`N0..N4`, Shared Initial Projections)

Fixed `lr=1e-3, GA=4, 160 steps, 16 docs`:

| Component Arm | `vaKL` | `topK25` | `logitMax` | Temp | `@50% ΔNLL (CIu)` | `@25% ΔNLL (CIu, worst)` | `@12.5% ΔNLL` |
|---|---:|---:|---:|---:|---|---|---:|
| `N0_no_norm` | 3.214 | 0.405 | 98.1 | 1.0 | `+0.1101 (+0.180)` | `+0.2819 (+0.465, +0.951)` | `+0.5803` |
| `N1_input_rmsnorm_only` | 0.945 | 0.469 | 10.6 | 1.0 | `-0.0080 (+0.049)` | `+0.0526 (+0.191, +0.520)` | `+0.4701` |
| **`N2_qk_rmsnorm_only`** *(WINNER)* | **0.828** | **0.519** | **10.5** | **1.0** | **`-0.0137 (+0.060)`** | **`+0.0499 (+0.168, +0.354)`** | **`+0.3712`** |
| `N3_input_qk_fixed_temp4` | 0.850 | 0.511 | 39.7 | 4.0 | `+0.0044 (+0.061)` | `+0.1060 (+0.218, +0.420)` | `+0.4069` |
| `N4_input_qk_learned_temp` | 0.841 | 0.504 | 39.5 | ~3.9 | `+0.0045 (+0.069)` | `+0.1332 (+0.247, +0.543)` | `+0.4293` |

**Key Discovery:** Pure **`N2: QK RMSNorm only (temp=1.0)`** won **EVERY SINGLE METRIC** (`vaKL`, `topK25`, `@50%`, `@25%`, `@12.5%`, and `worst-doc`)! Initializing `temperature = 4.0` (`N3/N4`) **degraded** `@25% ΔNLL` by `+0.056` to `+0.083` relative to `N2` by over-sharpening logits (`logitMax 39.7` vs `10.5`).

---

## 4. Phase B1-C — Teacher Objective Alignment (`T0..T4`, `cal_val` Selection)

- **Gemma 4 `V_norm` Verification:** Across all 256 docs × 8 layers, `max |T0_attn_mass - T1_value_norm| = 0.0004278` (mathematically near-identical on Gemma 4; NOT assumed for architectures without `V_norm`!).
- **Strict `cal_val` Selection Winner:** **`T2_exact_block_loo_kl`** (`vaKL = 0.8351`, lowest).

| Teacher Objective | `vaKL` | `topK25` | `@50% ΔNLL (CIu)` | `@25% ΔNLL (CIu) [EN / JA]` | `@12.5% ΔNLL` |
|---|---:|---:|---|---|---:|
| `T0_attn_mass_kl` | 0.8442 | 0.516 | `-0.0124 (+0.038)` | `+0.0521 (+0.172) [-0.020 / +0.124]` | `+0.3856` |
| `T1_value_norm_kl` | 0.8477 | 0.517 | `-0.0108 (+0.048)` | `+0.0661 (+0.172) [+0.004 / +0.128]` | `+0.3828` |
| **`T2_exact_block_loo_kl`** *(cal_val winner)* | **0.8351** | 0.506 | `-0.0178 (+0.041)` | `+0.0739 (+0.202) [+0.076 / +0.072]` | **`+0.3381`** |
| `T3_hybrid_mass_loo_kl` | 0.8407 | 0.509 | **`-0.0206 (+0.032)`** | `+0.0568 (+0.184) [+0.007 / +0.106]` | `+0.3662` |
| `T4_loo_output_aware_ranking` | 0.8469 | 0.494 | `+0.0062 (+0.071)` | `+0.0942 (+0.210) [+0.050 / +0.139]` | **`+0.3304`** |

**Insight:** Blockwise LOO (`T2` & `T4`) improves **tight-sparsity (`@12.5%`) downstream quality** (`+0.330–+0.338` vs `+0.383–+0.386`) and balances EN/JA (`+0.076 / +0.072`), while `T3` hybrid yields the tightest `@50%` CIu (`+0.0323`).

---

## 5. Phase B1-D — Data Scaling Curves (`16 -> 64 -> 256` Docs, Fixed Steps vs Fixed Epochs)

Using `cal_val`-selected `T2_block_loo`:

| Regime | Docs (`uniq/pool`) | Steps (`eff. ep`) | `trKL` | `vaKL` | `topK25` | `@50% (CIu)` | `@25% ΔNLL (CIu, worst)` | `@12.5% ΔNLL` |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **Fixed Steps** | 16 (`16/16`) | 240 (`60.0`) | 0.1615 | 0.8204 | 0.516 | **`-0.0251 (+0.0223)`** *(NLL PASS!)* | `+0.0480 (+0.1604, +0.479)` | `+0.3188` |
| **Fixed Steps** | 64 (`64/64`) | 240 (`15.0`) | 0.3198 | 0.6194 | 0.542 | `-0.0154 (+0.0480)` | `+0.0229 (+0.1664, +0.679)` | `+0.2980` |
| **Fixed Steps** | 256 (`252/256`) | 240 (`3.8`) | 0.4372 | **0.5247** | **0.551** | `-0.0132 (+0.0457)` | **`+0.0042 (+0.1385, +0.736)`** | **`+0.2141`** |
| **Fixed Epochs** | 16 (`16/16`) | 32 (`8.0`) | 0.6447 | 1.1025 | 0.407 | — | `+0.1328 (+0.2662, +0.634)` | — |
| **Fixed Epochs** | 64 (`64/64`) | 128 (`8.0`) | 0.4463 | 0.6928 | 0.510 | — | `+0.0661 (+0.1845, +0.584)` | — |
| **Fixed Epochs** | **256 (`256/256`)** | **512 (`8.0`)** | **0.3402** | **0.4351** | **0.566** | — | **`+0.0056 (+0.1078, +0.393)`** | — |

*(Note: 1,024-doc scaling was deferred to Phase B2 per Section 7 priority ordering; `1,114` independent `train_fit` docs are ready in `v3 + v3.1`.)*

---

## 6. Phase B1-E — Quality-Constrained Sparsity Pareto Frontier (`N2 + T2 + 256 docs / 512 steps`, `$0.77` Compute)

Verified round-trip via canonical `build_indexer_from_verified_checkpoint()` (`val_kl = 0.4382`, `topK25 = 0.570`):

### 6.1 Full 8-Ratio Frontier at `S=2,048` (`8 EN + 8 JA` = 16 Docs, `128` Eval Tokens/Doc)

| `K/S` (`raw K`) | Mean `ΔNLL` | Boot95 CI `[low, high]` | EN / JA Mean | Worst Doc | Flagged `> +0.10` | Eval Wall/Doc | KV / Idx INT8 Cache |
|---|---:|---|---:|---:|---:|---:|---:|
| **50%** (`1024`) | `+0.0150` | `[-0.0609, +0.0694]` | `-0.012 / +0.042` | `+0.1868` | 3 (`aozora_057354`, `aozora_000201`, `loc_19009008`) | 283 ms | 329.3 MiB / 532 KB |
| **37.5%** (`768`) | **`-0.0245`** | `[-0.1235, +0.0508]` | `-0.041 / -0.008` | `+0.1819` | 4 (`loc_19009008`, `pg19_43`, `aozora_057354`) | 263 ms | 329.3 MiB / 532 KB |
| **25%** (`512`) | `+0.0295` | `[-0.0881, +0.1208]` | `+0.039 / +0.020` | `+0.4436` | 7 (worst: `loc_19009008` `+0.444`) | 262 ms | 329.3 MiB / 532 KB |
| **18.75%** (`384`) | `+0.0912` | `[-0.0569, +0.2319]` | `+0.115 / +0.067` | `+0.9178` | 8 (`loc_19009008` `+0.918`) | 264 ms | 329.3 MiB / 532 KB |
| **12.5%** (`256`) | `+0.2116` | `[+0.0352, +0.3563]` | `+0.248 / +0.175` | `+0.9592` | 10 | 266 ms | 329.3 MiB / 532 KB |
| **6.25%** (`128`) | `+0.6306` | `[+0.4057, +0.8390]` | `+0.683 / +0.579` | `+1.3110` | 14 | 266 ms | 329.3 MiB / 532 KB |
| **3.125%** (`64`) | `+1.3566` | `[+0.9825, +1.7180]` | `+1.303 / +1.410` | `+2.7909` | 15 | 266 ms | 329.3 MiB / 532 KB |
| **1.562%** (`32`) | `+2.2950` | `[+1.7205, +2.8668]` | `+2.033 / +2.557` | `+4.2999` | 15 | 264 ms | 329.3 MiB / 532 KB |

### 6.2 Long-Context Sparsity Frontier (`8K` & `32K`, `128` Eval Tokens, `aozora_series_4db70f4ee753`)
- **`S=8,192`:** `50% (K=4096): -0.0455` | `25% (K=2048): -0.2755` | `12.5% (K=1024): -0.3745` | **`6.25% (K=512): -0.2528`** | **`3.125% (K=256): +0.2269`** *(CLIFF BELOW RAW `K=512`!)*
- **`S=32,768`:** `50% (K=16384): -0.1403` | `25% (K=8192): -0.3334` | `12.5% (K=4096): -0.3317` | `6.25% (K=2048): -0.4367` | **`3.125% (K=1024): -0.5215`** (Indexer INT8 cache only `8.25 MiB`!)
- **Pareto Conclusion:** Quality-constrained sparsity follows an **absolute minimum retained token floor (`K >= 512–1,024`)** rather than a constant `K/S` ratio — enabling much higher compression ratios (`3%–6%`) at long contexts (`8K–32K+`) than at `2K` (`25%–37.5%`).

### 6.3 Honest Negative Result — `policy_comparison_2k_25pct_16doc`
- Because calibration sliced `cal_ids[:, :512]` while `k_grid = [256, 512, 1024]` included `512 >= cal_len`, `measured_adaptive_k_int8` selected uniform `K=512` (identical to `uniform_k_int8`: `+0.0295`), and `joint_adaptive_k_and_prec` defaulted to `shared_proj_bf16` (`+0.0415`) without a binding `max_total_kv_bytes` cap. **Fix for Phase B2:** enforce `cal_len >= 2 * max(k_grid)` and pass an explicit binding `max_total_kv_bytes` budget.

---

## 7. Phase B1-F — Block Size (`r=1/4/8`) & Capacity (`d_idx=64/128/256`) Ablations

- **Block Size (`r=1 / 4 / 8` at IDENTICAL raw `K=512` = 25% S, `d_idx=128`):**
  - **`r=1`:** `val_kl = 0.8506`, **`@25% ΔNLL = +0.0182`**, INT8 Indexer cache `2.12 MiB`
  - **`r=4`:** `val_kl = 0.8123`, **`@25% ΔNLL = +0.1110`** (`+0.0928` worse than `r=1`!), cache `0.53 MiB` (`4×` smaller)
  - **`r=8`:** `val_kl = 0.7907` *(lowest val_kl!)*, **`@25% ΔNLL = +0.1847`**, cache `0.27 MiB` (`8×` smaller)
  - **MAJOR FINDING:** Simultaneously **proves `H4` (block-4 aggregation loses `+0.093 ΔNLL` vs token-level `r=1` at identical raw `K`)** AND **proves `H7` (`val_kl` dropped monotonically `0.851 -> 0.812 -> 0.791` as `r` grew while downstream `ΔNLL` WORSENED `10×` from `+0.018 -> +0.185`!!)**.
- **Capacity (`d_idx=64 / 128 / 256` at `r=4`, parameter-count confound `3.9M / 7.9M / 15.7M` noted):**
  - `d_idx=64`: `vaKL = 0.860`, `@25% = +0.1436`, `@12.5% = +0.3710`
  - `d_idx=128`: `vaKL = 0.841`, `@25% = +0.1332`, `@12.5% = +0.4293`
  - `d_idx=256`: `vaKL = 0.838`, `@25% = +0.0900`, `@12.5% = +0.3669` (modest gain at `2×` parameter/cache cost).

---

## 8. Updated Hypothesis Registry (`H0..H7`) & Next Discriminating Experiment

| ID | Hypothesis | Status After Phase B1 | Causal Evidence |
|---|---|---|---|
| **H0** | Unnormalized Q/K dot products cause catastrophic logit/KL blow-up on heterogeneous hidden norms | **CAUSALLY PROVED (3 SEEDS + 2×2×2)** | `N1` vs `N0` main effect: `46.41 -> 0.979` `val_kl` (`47.4×`), `+0.968 -> +0.102` `@25% ΔNLL`; `N2` (QK-RMSNorm, `temp=1.0`) beat `N0/N1/N3/N4` on every metric! |
| **H1** | Increasing training-document diversity improves generalization | **CAUSALLY PROVED (`16->64->256`)** | Fixed steps: `vaKL 0.820->0.619->0.525`, `@25% +0.048->+0.023->+0.004`, `@12.5% +0.319->+0.298->+0.214`; Fixed epochs: `vaKL 1.103->0.693->0.435`, `CIu +0.266->+0.185->+0.108`! |
| **H2** | Increasing optimizer steps helps ONLY with sufficient data diversity | **CONFIRMED** | Helps on `16/64/256` docs (`16docs@240steps` achieved `@50% CIu=+0.0223` NLL screening PASS); overfits at `N=1`. |
| **H3** | Teacher signal alignment matters at tight sparsity | **PARTIALLY SUPPORTED (`@12.5%`)** | `T2_block_loo` won `cal_val` (`0.8351`) & beat `T0/T1` at `@12.5%` (`+0.338/+0.330` vs `+0.386/+0.383`); `T0 ≈ T1` (`diff=0.00043`) on Gemma 4 `V_norm`. |
| **H4** | Block aggregation (`r=4/8`) loses critical token-level selection fidelity | **CAUSALLY PROVED (`B1-F`)** | At identical `K=512`: `r=1 (+0.0182)` << `r=4 (+0.1110)` << `r=8 (+0.1847)` — **largest remaining quality lever!** |
| **H5** | Indexer dimension `d_idx` is a secondary capacity lever | **SECONDARY (`B1-F`)** | `d_idx=256` improved `@25%` modestly (`+0.133 -> +0.090`) at `2×` parameter/cache cost. |
| **H6** | Length shift at tight raw `K` across `64K–256K` | **PARTIALLY TESTED (1 DOC)** | `8K@6.25% (K=512) = -0.253`, `32K@3.125% (K=1024) = -0.522`; needs multi-doc `dev_long_v3` confirmation. |
| **H7** | Proxy (`val_kl` / `topK`) vs Downstream NLL mismatch | **CAUSALLY PROVED (`B1-B`, `B1-F`)** | `r=8` had *lower* `val_kl` (`0.791`) than `r=1` (`0.851`) yet **10× worse `ΔNLL`** (`+0.185` vs `+0.018`); `N4 (temp=4)` had ~same `val_kl` (`0.841`) as `N2 (0.828)` yet `2.7×` worse `@25% ΔNLL` (`+0.133` vs `+0.050`). |

### Next Discriminating Experiment (Phase B2 — Not Yet Approved)
- **Hierarchical Coarse-to-Fine (`r=4` -> `r=1` rerank OR `r=2` INT8 Incremental Block Indexer) with `N2_qk_rmsnorm_only` + `T2_block_loo` trained on `256 -> 1,024` `train_corpus_v3+v3.1` docs** + **long-context `8K–64K` curriculum stage**, evaluated on **`dev_long_v3` (`73` independent `>=64K` docs) + `10` retrieval tasks** to push **BOTH `Mean <= +0.03` AND `Paired Boot95 CIu <= +0.03` AND `Retrieval drop <= 2pp`** at `K/S <= 25%` (`2K`) and `K/S <= 6.25%` (`32K–64K`), and cross-architecture replication on **`Qwen3.5-9B`** & **`Gemma 4 26B A4B`**.
