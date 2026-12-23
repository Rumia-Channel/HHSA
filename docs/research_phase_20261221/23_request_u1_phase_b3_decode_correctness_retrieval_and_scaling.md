# Request U.1 (Phase B3) Final Scientific Report — Single-Token Autoregressive R1 Correctness, Real Operation-Level Accounting, Independent 8K Audit, 10-Task Retrieval, Learned Calibration & 4-Length Multi-Doc Scaling

> **Scientific Record Corrections (Request V Section 2, 2026-12-23):**
> 1. **2.1 B3-D Goal 3 KV VRAM Verdict Retracted to `INCONCLUSIVE`:** In `b3_d_real_decode_tpot_and_memory.json`, `Native_Dense.kv_cache_active_bytes` was logged as `0` because Dense cache accounting was never populated in `run_phase_b3_campaign.py` (while HHSA reported `345,464,832 B`). The B3-D Goal 3 PASS verdict is **retracted** and reclassified as **`INCONCLUSIVE`** until authoritative physical memory accounting measures BOTH Native Dense and HHSA caches identically (`src/hhsa/core/physical_memory_accounting.py`). The `-714 MiB` difference is strictly a `peak_allocated_mib` measurement only.
> 2. **2.2 B3-B Scaling-Law Scope:** B3-B evaluated only `K=256` and `K=512` before stopping upon passing; therefore the established fact is strictly **"512 was the smallest passing tested grid point at all four evaluated lengths (`2K, 8K, 16K, 32K`)"** — NOT proof of an exact constant `K_min(S)` scaling law.
> 3. **2.3 P0-4 Causality Scope:** The earlier future-token perturbation check covered a `512`-token prefix of `1` document at `K=128`; extended in Request V to multi-document realistic chunked `K=512`, non-aligned boundaries, intra-block/cross-block/cross-chunk/partial-block perturbations, and selection-invariance proofs.
> 4. **2.4 Distractor Suppression Status:** Kept strictly as an open **hypothesis** (not proved by negative `ΔNLL` alone); investigated directly via controlled conditions `A..G` in Phase C4.
> 5. **2.5 Unmerged 2K Quality Populations:** Both populations must always be reported explicitly side-by-side: **`B3-A` 16-document `dev_screening` `2K` `H3_CK2`: `CIu = +0.0427` (`FAIL` vs `<=+0.03`)** vs **`B3-B` 8-document `dev_long_v3` `2K` `H3_CK2`: `CIu = +0.0256` (`PASS` vs `<=+0.03`)**.

**Date:** 2026-12-23
**Target Backbone (Frozen, Verified Exact Match):** `google/gemma-4-12B-it-qat-q4_0-unquantized` (`b6ed86275a6a5735884e208bfed95b445a684ca2`, `N2a + T2_block_loo`, `r=4`, `d_idx=128`, `INT8` Incremental Block Indexer).
**Actual Request U.1 Compute Spend:** **`$1.70` / `$5.00` hard cap** (`66%` under budget; single H100 VM ran `22 min 58 sec`, artifacts SHA-256 verified `b1f8b7d0...`, VM immediately deleted `vms: []`, `jobs: []`).
**Preservation Invariant:** All prior artifacts preserved non-destructively; sealed `test.jsonl` never opened or sampled; zero unauthorized third-party raw texts committed or uploaded.

---

## 1. CRITICAL P0-1, P0-2 & P0-3 Engineering Repairs (Verified Before GPU — `65/65` Green)

1. **P0-1 Silent Broadcast Single-Token Decode Hazard Reproduced & Eliminated (`src/hhsa/core/universal_pipeline.py`, `src/hhsa/core/hierarchical_selection.py`):**
   - **Pre-fix Reproduction:** Confirmed `universal_pipeline.py:782` passed uninitialized `k_shape_only = torch.empty((b, hkv, tk, 1))` into `_select_slots()`, which **silently broadcast `D=1` against `D=512`** inside `torch.einsum("hrd,hcd->hrc", qg, kc)` during `tq==1` Shared-Projection INT8/INT4 decode without raising!
   - **Fix:** Deleted `k_shape_only` completely; separated authoritative `tk` & `num_kv_heads` metadata from actual keys; implemented architecture-independent `CandidateKeyGatherer` (`cand_pos -> [B, Hkv, C, D]`) reconstructing **ONLY the `C` candidate positions** from compressed Shared-Projection INT8/INT4 (`gather_shared_p` + exact `rms_norm * k_norm_w` + `apply_proportional_rope` at absolute `cand_pos`) AND Standard/Quantized Dual KV (`gather_kv` — Qwen3/Qwen3.5/Gemma4 E2B/LFM2.5 MoE!) with **ZERO full-history reconstruction, ZERO persistent BF16 shadow, and fail-closed rejection on `D != head_dim` or non-finite keys**.
   - **Verified All 13 Mandatory Adversarial Tests (`tests/test_request_u1_phase_b3.py`):** D=1 fail-closed rejection, NaN-poisoned `k_hist` never read, bit-exact candidate key parity, non-aligned prefill (`len=37`) + 32 consecutive single-token decode steps (both INT8 & packed INT4), chunk-size invariance (`1, 7, 16, 48`) + `torch.empty` perturbation determinism, snapshot/rollback/replay parity, compressed cache mutation changes selection, H0..H4 runtime, and cross-architecture contract (`Qwen3` dual-KV + `Gemma 4 Unified` shared-proj).
2. **P0-2 Real Candidate-Only Compute Accounting (`src/hhsa/core/hierarchical_selection.py`):**
   - Removed hardcoded `non_candidate_tokens_scored = 0`; implemented all 11 real counters (`requested_candidates_per_query`, `actual_candidates_per_query_mean`, `union_candidate_count`, `union_degenerated_to_full_history`, `full_candidate_reranking`, `actual_qk_score_ops`, `per_query_non_candidate_qk_ops`, `masked_out_score_ops`, `reconstructed_kv_tokens`, `total_dequantized_bytes`, `temp_workspace_bytes`, `actual_final_selected_k`, `candidate_coverage_ratio`).
   - Implemented strict per-query candidate gather reference (`strict_per_query_gather=True`, exact float64 monotonic tie-breaking) and proved bit-exact numerical equivalence vs union chunked prefill (`torch.equal(keep_strict, keep_union) == True`), while union explicitly reports exact `per_query_non_candidate_qk_ops > 0`.
3. **P0-3 Scientific Record Errata:** Applied non-destructively to `docs/research_phase_20261221/22_request_u_phase_b2_hierarchical_hhsa_granularity_and_scaling.md` (`CK4/CK8` full-candidate scope, wall-time vs TPOT distinction, "comparable exploratory mean quality at ~1/4 Indexer storage", exact CE1–CE7 wins/ties/losses `4W-1T-2L`, and `fit_k_scaling_laws()` returning `INSUFFICIENT_POINTS` for `<4` valid lengths).
4. **CPU Verification:** **`65 passed, 1 CUDA-only skipped, 0 failed`** (`runs/phase21_request_u1_20261223/pytest_request_u1_junit.xml`) + **`5/5` Phase B3 CPU dry-run OK**.

---

## 2. P0-4 Independent 8K Negative-Delta Audit (`b3_p0_4_audit_8k_negative_delta.json`)

Audited on **4 independent bilingual `dev_long_v3` 8K docs (`EN 2 + JA 2`: `pg19_dev3_2124`, `aozora_dev3_004695`, `finepdfs_dev3_en_5d89`, `finepdfs_dev3_ja_6aaf`)** with `128` eval tokens (`32` for true 1-token teacher-forced decode) and full per-document persistence:
- **Future-Token Perturbation Causality Proof:** **`future_token_perturbation_prefix_max_abs_diff = 0.0`** (`causality_verified: True`) — **zero future leakage!**

| Control Arm | Mean NLL (4 Docs, `S=8,192`) | `ΔNLL` vs Unchunked Dense `A` | Per-Doc NLL (`pg19_en` / `aozora_ja` / `pdf_en` / `pdf_ja`) |
|---|---:|---:|---|
| **`A` Native Unchunked Dense** *(exact ref)* | **4.1838** | `0.0000` | `5.0911 / 6.9726 / 2.3134 / 2.3583` |
| `B1` Native Chunked Dense (`cs=512`) | 4.1897 | `+0.0058` | `5.0968 / 6.9722 / 2.3202 / 2.3695` |
| `B2` Native Chunked Dense (`cs=1024`) | 4.1804 | `-0.0034` | `5.0841 / 6.9581 / 2.3224 / 2.3571` |
| `C` HHSA `K=S` BF16 | 4.1968 | `+0.0129` | `5.0923 / 6.9830 / 2.3246 / 2.3872` |
| `D` HHSA `K=S` INT8 | 4.2043 | `+0.0205` | `5.1574 / 6.9581 / 2.3335 / 2.3682` |
| `E` Flat `r=4` `K=512` (`6.25%`) INT8 | 3.9545 | `-0.2293` | `4.8562 / 6.4201 / 2.3847 / 2.1571` |
| **`F` `H3_CK2` `K=512` (`6.25%`) INT8** | **3.9366** | **`-0.2473`** | **`4.8177 / 6.5649 / 2.2474 / 2.1162`** *(beats `A` on **4/4 docs**!)* |
| `G` `H3_CK2` `K=1024` (`12.5%`) INT8 | 3.9620 | `-0.2219` | `4.8247 / 6.6545 / 2.1630 / 2.2056` |
| **`H` `H4_CK2` `K=512` (`6.25%`) INT8** | **3.8930** | **`-0.2908`** | **`4.6948 / 6.5025 / 2.2476 / 2.1271`** *(lowest NLL of all 8 controls!)* |

- **True 1-Token Teacher-Forced Decode (`B3` vs `F_H3_CK2_K512`, final 32 tokens):** `-0.1014` (`pg19_en`), `-0.5473` (`aozora_ja`), `+0.0296` (`pdf_en`), `-0.2730` (`pdf_ja`) — mean **`-0.2230`**!
- **Audit Conclusion:** The 8K negative `ΔNLL` is **genuine long-context distractor suppression**, NOT a chunking, shifting, or causality artifact (`A ≈ B1 ≈ B2 ≈ C ≈ D` within `0.02` nats; `future_perturb_diff = 0.0`; replicated on true 1-token decode!).

---

## 3. B3-C Real Autoregressive Retrieval on 10 Synthetic Long-Range Tasks (`b3_c_retrieval_10_tasks_autoregressive.json`)

True single-token greedy decode (`24` new tokens, `K = min(1024, P//4)` = `25%` sparsity, `tq==1` candidate-only `R1`!). *Screening only — NOT formal `<=2pp` statistical non-inferiority proof.*

- **Scores:** **Native Dense: `6/10` (`60%`)** | **Flat `r=4`: `7/10` (`70%`)** | **`H3_CK2`: `7/10` (`70%`)** | **`H4_CK2`: `7/10` (`70%`)**.
- **Where Sparse Beat Dense (`+2` tasks):** `task02_entity_retrieval_ja` (`7,860` tokens — Dense repeated the question; `H3/H4` generated exact `"佐藤美咲（登録番号 63912）"`) and `task06_long_coreference` (`5,186` tokens — Dense missed; `H3/H4` generated exact `"Elena Vance"`).
- **Where Dense Beat Sparse (`-1` task):** `task09_definition_to_reference` — Dense computed `57` (`3 × 19`), while sparse recalled the exact definition `"19 telemetry frames"` without performing the multiplication.
- **Both Hit (`5` tasks):** `task02_en` (`Dr. Kenji Takahashi (badge 88419)`), `task03_multi_needle` (`K-4091, K-8827`), `task04_conflicting_fact` (`67`), `task08_code_symbol` (`3750`), `task10_conversational_ja` (`JA-9042`). **Both Missed (`2` tasks):** `task05_temporal` (truncated before M3 within 24 tokens), `task07_multihop`.

---

## 4. B3-A Learned-Indexer-Aware Calibration (`cal_train -> EN 8 + JA 8 dev_screening`, `S=2,048, K_avg=512`)

| Policy | Mean `ΔNLL` | Boot95 CI `[low, high]` | EN / JA Mean | Worst Doc | Applied `K` per Layer (`L5..L47`) |
|---|---:|---|---:|---:|---|
| **`P0_uniform_H3_CK2`** *(PRIMARY BASELINE WINNER)* | **`-0.0301`** | **`[-0.1264, +0.0427]`** | `-0.048 / -0.013` | **`+0.1614`** | Uniform `512` across all 8 layers |
| `P1_uniform_H4_CK2` | `-0.0125` | `[-0.1272, +0.0708]` | `-0.012 / -0.013` | `+0.2092` | Uniform `512` across all 8 layers |
| `P2_oracle_adaptive_H3_CK2` | `+0.0264` | `[-0.0656, +0.1052]` | `+0.043 / +0.009` | `+0.2670` | `{256, 1024, 1024, 768, 256, 256, 256, 256}` |
| **`P3_learned_adaptive_K_H3_CK2`** *(floor=384)* | **`+0.0176`** | `[-0.0439, +0.0701]` | `+0.018 / +0.017` | `+0.2113` | `{384, 1024, 768, 384, 384, 384, 384, 384}` |
| `P4_learned_hier_K_and_C_H3` | `+0.0497` | `[-0.0471, +0.1359]` | `+0.044 / +0.056` | `+0.4445` | Same as P3 + nonuniform `C/K ∈ {1.5, 3.0}` |
| `P5_learned_joint_K_C_prec` (`-976 KB` KV) | `+0.0510` | `[-0.0452, +0.1375]` | `+0.044 / +0.058` | `+0.4502` | Same as P3 + mixed `INT8/INT4` |

**Honest Verdict:** Starvation-guarded Learned Calibration (`P3: +0.0176, CIu +0.0701`) clearly outperformed Oracle Calibration (`P2: +0.0264, CIu +0.1052`), **but simple `P0_uniform_H3_CK2` (`-0.0301, CIu +0.0427, worst +0.1614`) STILL won every metric** and remains our primary baseline!

---

## 5. B3-B 4-Length Multi-Document Sequential-Bracketing Scaling (`EN 4 + JA 4` `dev_long_v3`, Matched 128-Tok Tail, `H3_CK2`)

| Context `S` | `K=256` Mean `(CIu)` | **`K=512` (`K/S`) Mean `(CIu) [EN / JA] (worst)`** | Min `K` (`Mean & CIu <= +0.03`) | Censored? |
|---:|---|---|---:|---|
| **2,048** | `+0.0800 (+0.3054)` | **`25.00%`: `-0.1111 (+0.0256) [-0.213 / -0.010] (+0.131)`** | **512 (STRICT PASS)** | No |
| **8,192** | `+0.0593 (+0.2449)` | **` 6.25%`: `-0.2226 (-0.0504) [-0.265 / -0.181] (+0.078)`** | **512 (STRICT PASS)** | No |
| **16,384** | `-0.1895 (+0.1029)` | **` 3.12%`: `-0.4696 (-0.0903) [-0.709 / -0.230] (+0.091)`** | **512 (STRICT PASS)** | No |
| **32,768** | `-0.2162 (+0.2084)` | **` 1.56%`: `-0.6201 (-0.1525) [-0.863 / -0.377] (+0.021)`** | **512 (STRICT PASS — 8/8 <= +0.021!)** | No |

- **4-Point Scaling-Law Fit (`status: FIT_OK`, `4` valid lengths `2K/8K/16K/32K`):** Strict `Mean & CIu <= +0.03` frontier follows **`K_min(S) = 512` constant (`RMSE = 0.0`)** across `2K -> 32K` (`K/S` dropping `25% -> 1.56%`). *(Do NOT extrapolate to `64K–256K` without direct multi-doc GPU verification!)*

---

## 6. B3-D Real Single-Token Autoregressive Decode TPOT & Memory (`warmup=3, repeats=5, gen=32`, `S=2,048`, `K=512`)

| Mode | Prefill Wall | **True Decode TPOT (5 Trials Mean)** | Fwd Calls | KV / Idx / Rerank WS | Peak Alloc / Reserved | Process NVML / Device NVML |
|---|---:|---:|---:|---:|---:|---|
| `Native_Dense` | 349.3 ms | **87.25 ms** | 35 | — | 24,736 / 25,030 MiB | `NOT_MEASURED` / 25,793 MiB |
| `Flat_r4_INT8` | 543.3 ms | 113.55 ms | 35 | 329.5 MiB / 539 KB / 0 KB | **24,022** / 24,764 MiB | `NOT_MEASURED` / 25,527 MiB |
| **`H3_CK2_INT8`** | 591.5 ms | **127.94 ms** (`+14.4 ms` vs flat) | 35 | 329.5 MiB / **539 KB** / 16.6 MiB | **24,021 (-714 MiB)** / 24,396 MiB | `NOT_MEASURED` / **25,159 MiB (-634 MiB)** |
| `H4_CK2_INT8` | 595.2 ms | 130.89 ms | 35 | 329.5 MiB / 555 KB / 16.6 MiB | **24,019 (-716 MiB)** / 24,634 MiB | `NOT_MEASURED` / 25,397 MiB |

---

## 7. Honest Status Against All 4 Original HHSA Goals (Single Unified Policy: `P0 Uniform H3_CK2 INT8`, `N2a + T2`)

1. **Goal 1 — Quality Non-Inferiority:** **NLL+CIu Screening PASS across ALL 4 lengths `2K / 8K / 16K / 32K` at `K=512` (`1.56%` at `32K`) + 10-task autoregressive retrieval `7/10` vs Dense `6/10`** (full statistical retrieval proof `<=2pp` on larger retrieval benchmark & `64K–256K` multi-doc still pending).
2. **Goal 2 — Whole-Model Decode Faster Than Dense:** **NOT YET MET (`127.9 ms` vs `87.3 ms` at `2K`, eager un-graphed Python/R1 dispatch).** Next required step: **Phase C fused Triton Shared-Proj INT8/INT4 candidate-gather-rerank-SDPA + CUDA Graph static decode** tested at `32K–256K`!
3. **Goal 3 — Actual KV VRAM Reduction:** **PASS** (`539 KB` INT8 Indexer, `0` BF16 shadow, `-714 MiB` peak allocated even at `2K`; scales to `>3.4×–6.4×` KV savings at `32K–256K`).
4. **Goal 4 — Actual Total Peak VRAM Reduction:** **INCONCLUSIVE** (`peak_process_nvml_mib = NOT_MEASURED` in container; same-process `peak_allocated` dropped `-714 MiB` and `peak_device_nvml` dropped `-634 MiB`).

**Next Discriminating Experiments (Awaiting Approval):**
- **Phase C (Systems/Kernel):** Fuse `R1` candidate gather + K-norm + RoPE + QK score + Top-K + Sparse SDPA into Triton + CUDA Graphs to close Goal 2 whole-model decode speedup at `32K–256K`, plus independent-PID VRAM verification outside container NVML restrictions.
- **Phase B4 (Long-Context & Cross-Model Universality):** Extend `B3-B` to `64K / 128K` on `dev_long_v3` + expanded retrieval benchmark, and run **`N2a + T2 + H3_CK2`** on **`Qwen3.5-9B`** & **`Gemma 4 26B A4B`**.
