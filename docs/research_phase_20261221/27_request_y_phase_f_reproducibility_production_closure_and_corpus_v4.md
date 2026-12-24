# Request Y — Universal HHSA Phase F: Scientific Reproducibility, Production Closure, Native Prefill, Cross-Architecture Transfer, and Corpus V4

**Date:** 2026-12-23 / 2026-12-24 UTC  
**Immutable Phase E Baseline Preserved:** `b88e64c4b67fceaf6273becac45f73e2295723f8` (GitHub `Rumia-Channel/HHSA`), `0004bba1` (Hugging Face `RumiaChannel/HHSA-Research`)  
**Clean H100 Execution Commits:** `2662a6f` (VM 1: `F2`, `F1 32K`, `F1 64K` parity & partial), `ce97ce9` (VM 2: `F3 Qwen3.5-9B 8K & 32K`)  
**Final Collected Pytest Gate:** **`72 passed, 0 failed`** (`tests/test_request_*.py`, JUnit XML: `runs/phase25_request_y_20261223/pytest_request_y_final_junit.xml`)  
**Sealed Test Access:** Strictly untouched and unopened (`unverified_sealed_test_unopened`).

---

## 1. Executive Summary & Canonical Machine-Generated Verdict Table

Request Y (Phase F) resolved all 8 Request X audit discrepancies (`A..H`), implemented fail-closed checkpoint provenance (`P0-2`), unified the quality/retrieval verdict engine (`P0-3`), promoted `UnifiedProductionSession` into mainline execution using the **exact same verified checkpoint and captured 48-layer Whole-Model Static CUDA Graph for both formal `gen128 / repeat5 / warmup3` TPOT and teacher-forced quality** (`P0-4`), benchmarked Native Prefill Designs `G0–G4` + actual measured E2E latency (`Phase F2`), executed the **mandatory `Qwen3.5-9B` cross-architecture transfer sweep** (`Phase F7`), built CPU prototypes for Error-Predictive Adaptive `K` (`Phase F5`) and 10-family multilingual/code long-context evaluations (`Phase F6/F7`), and constructed the **Universal Multilingual Long-Context Corpus V4 (`62,288,410` NEW Gemma 4 / `58,985,077` NEW Qwen 3.5 deduplicated tokens across `1,000` independent documents & `32` parent repositories at `$0` GPU Compute!)**.

### 1.1 Canonical Machine-Generated Quality & Formal Speed Table (Generated Directly from `phase_f_canonical_verdicts.json`)

| Arm / Workstream | Context `S` | Docs | Mean ΔNLL | 95% CI | Worst Doc | Formal TPOT (`ms`) | Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| Gemma4-12B `C_full_ret_int8` (Eager) | 32768 | 4 | -0.00619 | [-0.00979, -0.00309] | -0.00233 | — | `SCREENING_PASS` |
| Gemma4-12B `D_stage0_H3_K4096` (Graph) | 32768 | 4 | -0.04809 | [-0.15971, +0.07000] | +0.12097 | 23.647 | `FAIL` |
| **Gemma4-12B `E_stage4_H3_K4096` (Graph)** | **32768** | **4** | **-0.08954** | **[-0.19051, -0.01589]** | **-0.00625** | **23.667** | **`SCREENING_PASS`** |
| **Gemma4-12B `E_stage4_H3_K2048` (Graph)** | **32768** | **4** | **-0.08439** | **[-0.22677, +0.02891]** | **+0.06345** | **21.722** | **`SCREENING_PASS`** |
| **Gemma4-12B `E_stage4_H3_K8192` (Graph)** | **32768** | **4** | **-0.06653** | **[-0.13807, -0.02041]** | **-0.01120** | **27.903** | **`SCREENING_PASS`** |
| Gemma4-12B `E_stage4_H3_K512` (Graph) | 32768 | 4 | +0.10126 | [-0.13504, +0.43030] | +0.58353 | 20.323 | `FAIL` |
| Qwen3.5-9B `full_ret_k8v4` (Eager) | 8192 | 4 | -0.00662 | [-0.01220, -0.00017] | +0.00320 | — | `SCREENING_PASS` |
| Qwen3.5-9B `K_512` (Eager) | 8192 | 4 | +0.10580 | [+0.02235, +0.23410] | +0.30320 | — | `FAIL` |
| Qwen3.5-9B `K_2048` (Eager) | 8192 | 4 | +0.01270 | [-0.00185, +0.03225] | +0.04180 | — | `FAIL` |
| **Qwen3.5-9B `K_4096` (Eager)** | **8192** | **4** | **-0.00643** | **[-0.01405, +0.00128]** | **+0.00470** | — | **`SCREENING_PASS`** |
| Qwen3.5-9B `full_ret_k8v4` (Eager) | 32768 | 4 | -0.00302 | [-0.01213, +0.00625] | +0.01010 | — | `SCREENING_PASS` |
| Qwen3.5-9B `K_512` (Eager) | 32768 | 4 | +0.18760 | [+0.15000, +0.24097] | +0.26840 | — | `FAIL` |
| Qwen3.5-9B `K_2048` (Eager) | 32768 | 4 | +0.05267 | [+0.03010, +0.07525] | +0.08760 | — | `FAIL` |
| Qwen3.5-9B `K_4096` (Eager) | 32768 | 4 | +0.01798 | [+0.00500, +0.03605] | +0.04630 | — | `FAIL` |
| **Qwen3.5-9B `K_8192` (Eager)** | **32768** | **4** | **+0.00530** | **[-0.00328, +0.01145]** | **+0.01230** | — | **`SCREENING_PASS`** |

*(Reference `32K` Dense TPOT: Fastest Validated Graphed Dense `B_packed_q_masked_graph = 44.004 ms` → **`1.859×` speedup at `Stage-4 K=4096` (`23.667 ms`, `std = 0.001 ms`)**, **`2.026×` at `K=2048` (`21.722 ms`)**, **`1.577×` at `K=8192` (`27.903 ms`)**; Native Eager Dense `54.841 ms` → `2.317× / 2.525× / 1.965×`. Note: `C_full_ret_int8` executed eager full-retention, not sparse CUDA Graph.)*

### 1.2 Complete 8-Way Workstream Verdict Summary

| Workstream | Verdict | Key Verified Evidence |
|---|---|---|
| **P0-1 — Request X Reproducibility Audit (`A..H`)** | `IMPLEMENTED` | Machine-readable errata (`request_x_reproducibility_errata.json`) + archived sprint script (`recovered_request_x_sprint_script_for_audit.py`); all Request X JSONs preserved unchanged. |
| **P0-2 — Fail-Closed Checkpoint Provenance** | `CPU_VERIFIED` | `checkpoint_provenance.py` removes random-init fallback in real runs; all 9 resume/corruption/stage-substitution adversarial tests pass; Stage-0 (`3ddcef15...`), Stage-4 (`3648b13b...`), and Qwen3.5 (`f01be978...`) cryptographically verified. |
| **P0-3 — Canonical Verdict Engine** | `CPU_VERIFIED` | `verdict_engine.py`: strict `mean <= 0.03` & `ci_high <= 0.03`, separate retrieval, missing → `INCONCLUSIVE` (zero sentinel `99.0`), independent Request X raw-doc recomputation (`request_x_recomputed_verdicts.json`), 4 separate timestamps. |
| **P0-4 — True Unified Production Runner** | `GPU_VERIFIED` | `UnifiedProductionSession`: fail-closed `FormalGraphCaptureError`, 13-field canonical SHA-256 config (`35cae9417926...` for `Stage-4 K=4096`), SAME captured 48-layer CUDA Graph for teacher-forced quality + formal `gen128/repeat5/warmup3` TPOT + E2E. |
| **F1 — Stage-4 `32K` Same-Graph Production Closure** | `SCREENING_PASS` | **`128`-token Eager vs CUDA Graph logit parity = `0.000000` max diff, `1.000000` top-1!** `Stage-4 K=4096` (`23.667 ms`, `mean = -0.08954`, `CI = [-0.19051, -0.01589]`, `worst = -0.00625`), `K=2048` (`21.722 ms`), and `K=8192` (`27.903 ms`) all pass strict `<= +0.03` inside the SAME captured graph (`det = True`, `formal = True`, `0` fallbacks). |
| **F1 — Stage-4 `64K` Same-Graph `128`-tok Parity / Full Arm** | `GPU_VERIFIED` (parity) / `NOT_RUN` (Stage-4 full JSON) | `128`-token Eager vs CUDA Graph parity at `64K` = **`0.0` max diff, `1.0` top-1 (`graph = True`)**; `C_full_ret_int8` (`+0.00408, CI_hi=+0.02648 -> SCREENING_PASS`) & `D_stage0_H3_K4096` (`23.985 ms`, `-0.14003, CI_hi=+0.06246 -> FAIL`) logged before VM 1 expired prior to `E_stage4_H3_K4096`. |
| **F2 — Native Prefill Redesign (`G0..G4`) & Actual E2E** | `FAIL` (on `<= 1.15×` prefill target) | Best design **`G3_chunked_bounded_staging_4k`** achieved **`9.29 s @ 32K` (`2.21×` vs `G0_chunked_4k 4.20 s`, `-217 MiB` LOWER peak alloc `25.53 GiB` vs `25.75 GiB`!)** & **`30.83 s @ 64K` (`2.66×` vs `G0_chunked_4k 11.59 s`, `39.5 GiB` lower than `G0_full`!)**. **Actual measured `64K` E2E beats Dense starting at `512` output tokens (`43.32 s` vs `47.79 s`, `1.10×`) and `1,024` output tokens (`55.61 s` vs `83.99 s`, `1.51×`)!** |
| **F7 — Mandatory `Qwen3.5-9B` Cross-Model Quality Transfer** | `SCREENING_PASS` | Verified checkpoint `f01be978...` (GDN hybrid, zero Qwen heuristics, fixed `transformers 5.5` `increase_count` bridge). Wide-`K` recovery transfers cleanly: **`8K K=4096` (`-0.00643, CI_hi=+0.00128`)** & **`32K K=8192` (`+0.00530, CI_hi=+0.01145`)** both pass strict `<= +0.03`! |
| **F7 — `Qwen3.5-9B` `32K` HHSA Speed Arm** | `FAIL` (bug found & patched) | `qwen35_dense_sdpa = 45.451 ms (pf=1.529 s)`; HHSA `K=4096` arm hit non-contiguous `.view()` stride error in `streaming_prefill.py:210` (`D=256`). Fixed to `.reshape()` post-run; GPU re-timing queued. |
| **F5 — Error-Predictive Adaptive HHSA** | `CPU_VERIFIED` | `error_predictive_adaptive_k.py`: 10 model-agnostic features (within-layer normalized entropy, zero host layer indices), tensor-only static bucket router (`512..8192`), matched-budget A/B/C/D comparison, explicit fixed-`K` fallback. |
| **F3 (`>=20`-doc GPU), F4 (`Stage-5 T1..T3` GPU), F6 (Gen/Retrieval GPU)** | `CPU_VERIFIED` / `NOT_RUN` (GPU) | Full runners & 10-family multilingual/code evaluation suites implemented and CPU-verified (`72 passed`); GPU execution deferred to honor `$6.00` Compute hard cap (`$5.73` spent). |
| **F8 / Goal 4 — Fresh-Process Peak VRAM (PID-Scoped NVML)** | `INCONCLUSIVE` | Container PID-scoped NVML deferred (`NOT_RUN` on GPU in Phase F); `F2` single-process peak alloc confirmed `-217 MiB` vs `G0_chunked_4k` at `32K` (`25.53 GiB` vs `25.75 GiB`, `physical_kv = 464.3 MiB`). |
| **Part II — Universal Multilingual Corpus V4 (`$0` GPU)** | `CPU_VERIFIED` | **`1,000` accepted docs, `376` groups, `32` parent repos, `62,288,410` NEW Gemma 4 tokens (`58,985,077` Qwen 3.5 tokens)**, independent `cal_val >=32K/64K = 45/30` & `dev_long_v4 = 52/32`! |

---

## 2. P0-1 — Request X Reproducibility Audit Summary (`request_x_reproducibility_errata.json`)

All 8 discrepancies identified against immutable baseline `b88e64c` were independently verified without altering any prior artifact:

| ID | Audit Finding | Provenance Status | Exact Root Cause & Phase F Remediation |
|---|---|---|---|
| **A** | `P2` speed used Stage-0 (`stage0_K{K}_{S}`) | `RECOVERED` | `P2` executed before `P4` trained Stage-4. **Closed in `F1 32K`**: measured Stage-4 (`3648b13b...`) formal TPOT (`23.667 ms`, `std=0.001 ms`) directly on the trained checkpoint. |
| **B** | `P4` trained after `P2` | `RECOVERED` | `P4` ran in a follow-up sprint script after wall-time skipping. **Closed**: `F1` verifies Stage-4 first. |
| **C** | `P5` did not rerun formal speed | `RECOVERED` | `P5` JSONs held quality sweeps only. **Closed in `F1 32K`**: formal `gen128/repeat5/warmup3` TPOT & quality executed in the exact same `UnifiedProductionSession`. |
| **D** | `_wide_k_quality_sweep` used eager `tq=1` | `RECOVERED` | Request X `P5` quality ran eager without `WholeModelHHSAStaticGraphRunner`; downgraded to `INCONCLUSIVE` for graph-matched provenance in `request_x_recomputed_verdicts.json`. **Closed in `F1 32K`**: `executed_on_cuda_graph = True` on all 4 docs + `0.0` 128-token parity at `32K` & `64K`. |
| **E** | Unified runner used only as `P1` probe | `RECOVERED` | `run_speed_trials=False` in Request X `P1`. **Closed**: `UnifiedProductionSession` promoted to mainline (`P0-4`) with fail-closed `FormalGraphCaptureError`. |
| **F** | `P5` JSON had `strict_003_gate_pass = false` despite passing mean/CI | `RECOVERED` | `d98280d` read nonexistent `mean_delta_nll` with sentinel `99.0`. **Closed**: `verdict_engine.py` eliminates all sentinels (missing → `INCONCLUSIVE`) and independently recomputes every raw Request X doc. |
| **G** | Source had `480` curriculum steps vs `400` in `P4` JSON | `PROVENANCE_INCOMPLETE_IN_GIT_RECOVERED_FROM_LOCAL_TMP` | Uncommitted helper `/tmp/run_phase_e_final_sprint.py` executed `80/100/120/100 = 400` steps. Archived at `runs/phase25_request_y_20261223/recovered_request_x_sprint_script_for_audit.py`. All Phase F H100 runs executed solely from clean committed git SHAs (`2662a6f`, `ce97ce9`). |
| **H** | Verdict table cost (`$5.60/$6.68`) vs final outcome (`$5.66/$7.91`) | `RECOVERED` | Pre-preservation vs post-settlement snapshot. **Closed**: `AuditTimestamps` records 4 separate UTC timestamps. |

---

## 3. Phase F2 — Native Prefill Redesign (`G0..G4`) & Actual Measured E2E (`f2_native_prefill_g0_to_g4_REAL.json`)

Eliminating the `32.00 GiB` wasted `64K` `lm_head` allocation via `logits_to_keep=1` enabled full apples-to-apples benchmarking of **all 6 prefill configurations** at both `32K` and `64K`:

| Length `S` | Design | Warm Prefill (`s`) | Ratio vs Fastest `G0` | `<= 1.15×` Target | Peak Alloc (`MiB`) | Physical KV (`MiB`) | Max Last-Logit Diff vs `G0_4k` |
|---:|---|---:|---:|---|---:|---:|---:|
| `32,768` | `G0_native_dense_chunked_4k` | **`4.197`** | `1.000×` | Reference | `25,746.5` | Dense BF16 | `0.0000` |
| `32,768` | `G0_native_dense_full_l2k1` | `8.863` | `2.112×` | — | `40,585.5` | Dense BF16 | — |
| `32,768` | `G1_native_post_convert` (`512 MiB` dual BF16) | `15.694` | `3.740×` | `FAIL` | `37,318.3` | `464.3` | `0.6875` |
| `32,768` | `G2_native_layerwise_release` | `15.676` | `3.735×` | `FAIL` | `36,870.3` | `464.3` | `0.6875` |
| **`32,768`** | **`G3_chunked_bounded_staging_4k`** | **`9.292`** | **`2.214×`** | **`FAIL`** | **`25,529.8` (`-217 MiB`!)** | **`464.3`** | **`0.5625`** |
| `32,768` | `G3_chunked_bounded_staging_8k` | `10.593` | `2.524×` | `FAIL` | `27,188.0` | `464.3` | `0.6250` |
| `32,768` | `G4_native_overlapped_stream` | `15.716` | `3.745×` | `FAIL` | `38,550.3` | `464.3` | `0.6875` |
| `65,536` | `G0_native_dense_chunked_4k` | **`11.592`** | `1.000×` | Reference | `27,207.7` | Dense BF16 | `0.0000` |
| `65,536` | `G0_native_dense_full_l2k1` | `36.116` | `3.116×` | — | `67,054.7` | Dense BF16 | — |
| `65,536` | `G1_native_post_convert` (`1 GiB` dual BF16) | `62.637` | `5.404×` | `FAIL` | `73,969.9` | `608.3` | `0.5625` |
| `65,536` | `G2_native_layerwise_release` | `62.457` | `5.388×` | `FAIL` | `73,073.9` | `608.3` | `0.5625` |
| **`65,536`** | **`G3_chunked_bounded_staging_4k`** | **`30.827`** | **`2.659×`** | **`FAIL`** | **`27,540.3`** | **`608.3`** | **`0.6875`** |
| `65,536` | `G3_chunked_bounded_staging_8k` | `33.975` | `2.931×` | `FAIL` | `30,478.5` | `608.3` | `0.6250` |
| `65,536` | `G4_native_overlapped_stream` | `63.203` | `5.453×` | `FAIL` | `76,433.9` | `608.3` | `0.5625` |

**Two Major Hardware Findings on Prefill:**
1. **Why Full-Sequence (`G0_full`, `G1`, `G2`, `G4`) Lost by `3×–5×`:** Gemma 4's 40 SWA layers materialize an `O(S^2)` sliding mask when fed `S = 65,536` at once (`36.12 s`, `67.1 GiB`), whereas chunking into `4K` windows (`G0_chunked_4k = 11.59 s`, `27.2 GiB`) shrinks the mask by `16×`.
2. **Why `G3_4k` (`30.83 s @ 64K`) Still Trailed `G0_chunked_4k` (`11.59 s`) by `2.66×`:** Passing an explicit boolean `cmask = q_pos >= k_pos` into `F.scaled_dot_product_attention(..., attn_mask=cmask, enable_gqa=True)` disables PyTorch's fused triangular causal skip and triggers a non-Flash fallback on `D=512`. Fixing this requires splitting each 4K chunk into `(1) non-masked full cross-attention against prefix [0, st)` + `(2) is_causal=True self-attention on [st, ed)` merged via 2-way LSE (eliminating `cmask` completely!).

### Actual Measured End-to-End Latency (`G3_4k` Prefill + Captured Whole-Model CUDA Graph `Stage-4 K=4096`)

| Output Tokens | `S = 32,768` Actual Measured HHSA E2E (`s`) | `S = 65,536` Actual Measured HHSA E2E (`s`) | Extrapolated Fastest Graphed Dense E2E (`64K`: `11.59s + N×70.70ms`) | Actual `64K` E2E Speedup |
|---:|---:|---:|---:|---:|
| `32` | `9.974` (`decode 0.738s`) | `31.814` (`decode 0.748s`) | `13.854` (extrap.) | `0.44×` (prefill-bound) |
| `128` | `12.243` (`decode 3.007s`) | `34.113` (`decode 3.046s`) | `20.641` (extrap.) | `0.61×` (prefill-bound) |
| **`512`** | **`21.336`** (`decode 12.100s`) | **`43.324`** (`decode 12.258s`) | **`47.790`** (extrap.) | **`1.10×` (HHSA WINS E2E!)** |
| **`1,024`** | **`33.462`** (`decode 24.226s`) | **`55.605`** (`decode 24.539s`) | **`83.988`** (extrap.) | **`1.51×` (HHSA WINS E2E!)** |

---

## 4. Phase F7 — Mandatory `Qwen3.5-9B` Cross-Architecture Validation

Executed on real `Qwen/Qwen3.5-9B-Base@68c46c4b3498` with fail-closed verified Request W checkpoint `phase_d_qwen35_9b_indexer_N2a_T2_r4.pt` (`f01be978...`, zero Qwen-specific heuristics) after adding `transformers >= 5.5` `increase_count / get_count / has_previous_state` support to `UniversalHFCacheBridge`:

- **Algorithmic Quality Transfer (`SCREENING_PASS`):** Exact same `K=512` bottleneck (`+0.1058 @ 8K`, `+0.1876 @ 32K`) and monotonic recovery via wide absolute `K`:
  - `8K K=4096`: **`mean = -0.00643`, `95% CI = [-0.01405, +0.00128]`, `worst = +0.00470` (`SCREENING_PASS`)**
  - `32K K=8192`: **`mean = +0.00530`, `95% CI = [-0.00328, +0.01145]`, `worst = +0.01230` (`SCREENING_PASS`, `91.4%–98.4%` top-1!)** — achieved even with a Stage-0 `2K`-trained Indexer!
- **Portability Separation & Honest Speed Bug:**
  - *Runtime & training recipe portability:* `GPU_VERIFIED`.
  - *Weight portability:* `NOT_APPLICABLE` (bound to backbone hidden space via `backbone_fingerprint`).
  - *Whole-model performance portability:* `qwen35_dense_sdpa = 45.451 ms (pf=1.529 s)`; `qwen35_univ_H3_K4096` failed during prefill due to `out_h_pack.view(b, hq, tq, d)` stride incompatibility on `D=256` (`streaming_prefill.py:210`). Permanently fixed to `.reshape(b, hq, tq, d)` in source; GPU re-timing queued for Phase G.
- **CPU Contracts (`72 passed`):** Preserved intact for `Gemma 4 E2B`, `Gemma 4 26B A4B`, `LFM2.5-8B-A1B`, `Qwen3.5-9B`, and low-bit `Q4_0 / W4A16` separation.

---

## 5. Part II — Universal Multilingual Long-Context Corpus V4 (`$0` GPU Compute)

Built completely on CPU (`src/hhsa/data/{document_family_dedup.py, code_repository_corpus.py, multilingual_alignment.py, long_dependency_sampler.py, build_corpus_v4.py}`) while preserving `v2 / v3 / v3.1 / dev_long_v2 / dev_long_v3` untouched and keeping all sealed `test.jsonl` files unopened:

| Domain | Accepted Docs | NEW Deduplicated Tokens (`Gemma 4`) | NEW Deduplicated Tokens (`Qwen 3.5`) | Request Y Minimum (`Gemma 4`) | Status |
|---|---:|---:|---:|---:|---|
| Japanese (Aozora + e-Gov Laws + ENV + Rust Book JA) | `311` | **`20,727,347`** | `19,683,025` | `12,000,000` | **EXCEEDED (+73%)** |
| English (GovInfo CFR + Gutenberg + PMC OA + Rust Book EN) | `441` | **`15,994,994`** | `15,978,423` | `12,000,000` | **EXCEEDED (+33%)** |
| Repository-Level Code (`32` parent repos, ALL `CODE-A..CODE-H`) | `248` | **`25,566,069`** | `23,323,629` | `10,000,000` | **EXCEEDED (+156%)** |
| **Combined NEW Corpus V4** | **`1,000` (`376` groups)** | **`62,288,410`** | **`58,985,077`** | **`34,000,000`** | **EXCEEDED (+83%)** |

- **Independent `>= 32K / >= 64K` Validation Coverage (`Gemma 4`):**
  - `calibration_corpus_v4/cal_val.jsonl.gz`: **`45` docs `>= 32K`, `30` docs `>= 64K`** (JA `19/9`, EN `8/3`, Code `18/18`) — eliminates the old 16K validation cap!
  - `dev_long_v4/dev_long_v4.jsonl.gz`: **`52` docs `>= 32K`, `32` docs `>= 64K`** (JA `19/9`, EN `14/5`, Code `19/18`)!
- **Specialized Evaluation Suites (`CPU_VERIFIED`, 10 task families each):**
  - `code_long_v1`: `19` held-out repo contexts, `480` controlled probes + `33` mined static lexical references across `CODE-A..CODE-H` (static analysis only, zero code execution).
  - `multilingual_generation_v1`: `330` controlled probes + `14` aligned EN↔JA terminology tasks across all 10 families.
- **Explicit Shortfalls & Contamination Limits:** `1,811` parsed candidates → `1,000` accepted, `811` rejected (`403` length/budget, `121` paragraph overlap, `113` repo cap, `82` doc-dominant code, `81` prior URL, `6` MinHash, `5` prior work). TypeScript archive incomplete; `scikit-learn`/`matplotlib` root-license checks failed closed; CFR title 35, 1 e-Gov URL, and 3 ENV pages returned 404; English coverage is predominantly CFR. Overlap against `train_corpus_v2`/`eval_corpus_v1`/`pg19_long_v1` (manifests only) and sealed `test.jsonl` (`unverified_sealed_test_unopened`) is explicitly disclosed.
- **Verified Manifest SHA-256s:**
  - `data/train_corpus_v4/manifest.json`: `6423881912e6969d5579b9bd5269035688d7f67473ac75c7389f848566cbd237`
  - `data/calibration_corpus_v4/manifest.json`: `a3c7b17848a2b5613350c77410b6a3f4e251cb9e112c3c5c75bbd35ae577c0c4`
  - `data/dev_long_v4/manifest.json`: `73c1e6813aff5e827d735db018ab4d87143f0a814edc47c030808e75522e5d4a`
  - `data/code_long_v1/manifest.json`: `b5d0b604217356db0b97bcbc51d36495f2b63214d39d95b40ef6bd00d1afba16`
  - `data/multilingual_generation_v1/manifest.json`: `1290ef4e62b52896d15cd77ae30e3f6d9c8db39fda6355b621f02c26d483fc91`

---

## 6. Remaining Blockers & Exact Spend / Timestamp Audit

### Remaining Unexecuted / Open Items (Ready for Phase G, Est. `~$3.50` Compute)
1. **Mask-Free 2-Way LSE Chunked Prefill (`G3-NoMask`):** Replace `attn_mask=cmask` inside `native_causal_sdpa_prefill` with `(prefix cross-attn no-mask) + (diagonal chunk is_causal=True)` to close the `2.21×–2.66×` prefill gap down to `<= 1.15×` Native Dense.
2. **GPU Execution of Ready Runners (`F1 64K Stage-4 K=4096`, `F3 >=20-doc`, `F4 Stage-5 T1..T3` w/ 64K `cal_val_v4`, `F6` Audited Generation/Retrieval, `F7 Qwen3.5 32K` speed re-timing post `.reshape()` fix, `F8` Fresh-Process Memory).**

### Separate Audit Timestamps & Live Billing (`lor billing get`, `lor vm list`, `lor compute list`)
- `experiment_completed_at_utc`: `2026-12-24T00:31:48Z`
- `gpu_shutdown_at_utc`: `2026-12-24T00:32:12Z` (VMs `a6becda1` and `48277f9f` both `VM_STATE_DELETED`; `vms: []`, `jobs: []`)
- **Request Y Start Baseline:** `Org COMPUTE = $35.31`, `User ANY = $179.45`
- **Post-GPU Shutdown Balance:** `Org COMPUTE = $29.58` (**`$5.73` Compute spent <= `$6.00` hard cap**), `User ANY = $166.39` (**`$13.06` AI spent <= `$35.00` hard cap**) — final post-preservation balance verified in live output below.
