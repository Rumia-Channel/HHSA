# Request AJ Monograph — 128K Same-Configuration Validation, Strong Dense Revalidation, Cross-Layer Information Recovery, and Controlled Retrieval Causality

**Date:** 2026-12-25  
**Base Immutable Baseline:** GitHub `1006e4b7b61bc0f522efbbe3841f433d628772a1` | Hugging Face `cc565245bd475d410c4e902895fc5b27ccc0c581`  
**Primary Frozen Hardware & Model:** Single NVIDIA H100 80GB HBM3 (`PyTorch 2.15.0+cu132`, `Triton 3.9.0`, `transformers 5.24.0`), `google/gemma-4-E4B-it` (`GEMMA4_REPO` / pinned `GEMMA4_REV`, 48 layers: 40 SWA + 8 MQA-1 `D=512` global layers `[5, 11, 17, 23, 29, 35, 41, 47]`).  
**Primary Frozen 128K HHSA Configuration (`A1`):** Whole-Model CUDA Graph, `B3b_tensorcore_block_id_triton`, Centered `P2` `PCA-128` calibrated strictly on `cal8` balanced families (`sha = a0e3208db2ae965a`), 4 CSA2 leaders `[5, 17, 29, 41]`, `r = 4`, `C = 4096` (`cand_multiplier = 2`, `k_budget = 2048`), `shared_proj_int8` KV, `B = 1`, `S = 131,072`, native SWA preserved.  
**Observed Live Spend:** Org Compute **`$2.87 <= $3.00` hard cap** (`$11.50 -> $8.63`); AI Model (`User ANY`) **`<= $18.00` hard cap**; active VMs/jobs **`0`**.

---

## Executive Answer & Strict 4-Goal Dashboard (Deliverables B & J)

> **Headline Finding:** Challenging the Dense baseline with a Split-KV partition sweep (`P ∈ {32, 64, 128, 256, 512}`) and **counterbalanced `128K` rounds** at locked `1980 MHz` (`std = 0.001–0.006 ms`) **OVERTHREW Request AI's apparent `128K B = 1` `B3b_C4K` speed advantage.** Request AI's `20.079 ms (std = 0.640 ms)` Dense number at `128K` was inflated by clock/thermal variance and sub-optimal `P = 128`. Retuned **Strongest Validated Dense Split-KV (`P* = 256`) runs at `18.9302 ms` mean (`18.9315 ms` median)**, whereas frozen primary **`A1` (`B3b_C4K_4L`) runs at `18.9723 ms` mean (`18.9765 ms` median) — `0.9978×` (`+0.042 ms` SLOWER, `FAIL` on Goal 2)**. Meanwhile, under the exact same `128K` configuration, **`A1` passed `128K` natural-document `ΔNLL` across 6 strictly clean single natural `dev` docs (`-0.3375` mean, `95% CI [-0.7118, -0.0474]`, worst `+0.0284`)**, cut static KV by **`-63.1%` (`2,432.0 -> 897.9 MiB`)**, reduced PyTorch peak allocated VRAM by **`-1,320 MiB`** and device NVML by **`-1,256 MiB`** (`process_nvml_used_mib = None` in container PID namespace -> Goal 4 remains `INCONCLUSIVE`). Independently, **Track D achieved an exact single-edge & single-block double-dissociation proof** under BOTH `B0` AND `B3b` via actual executed CUDA-Graph block IDs: **unsharing ONLY Edge 3 (`L29 -> L35`)** is the unique single-edge repair recovering `VAL_43272`, and **block `6949` alone is both necessary (`D9`) and sufficient (`D8`)** at equal budget!

| Original HHSA Goal (`128K`, `B = 1`, Exact Same Frozen Config `A1 = B3b_C4K_4L` vs `A0 = Strong Dense P*=256`) | Original Threshold | Measured Result | Honest Status |
|---|---|---|---|
| **Goal 1a — Quality Non-Inferiority (`128K` Natural `ΔNLL`)** | `ΔNLL <= +0.01`, `95% CI_hi <= +0.01` across clean single natural docs | `6` clean single natural `dev` docs (`3 EN + 3 JA`, `pos=131,072`, `0` train/cal overlap, `0` eligible `128K` Code docs): **Mean `-0.3375`, Median `-0.1426`, `95% CI [-0.7118, -0.0474]`, Worst `+0.0284`**, all 6 LODO means `[-0.4107, -0.1730]` | **`PASS (EN+JA 6-doc panel; Code 128K N=0 gap noted)`** |
| **Goal 1b — `128K` Retrieval Non-Inferiority** | `<= 2 pp` retrieval drop across full suite | `2/2` paired `128K` tasks passed (`F1` EN Narrative `REF_1321A`, `F2` JA Terminology `CODE_1332J`: `EM=True` on both `A0` & `A1`; `F4` Code `A0=True`, `A1` cut at `$3.00` compute cap) | **`SCREENING / INCONCLUSIVE` (N=2 paired != statistical `<= 2 pp` proof)** |
| **Goal 2 — Faster Whole-Model `B = 1` Decode than Strongest Dense** | `TPOT(HHSA) < TPOT(Strongest Dense)` | Counterbalanced 10-trial pooled: **`A0 Dense (P*=256) = 18.9302 ms` (med `18.9315`)** vs **`A1 B3b_C4K_4L = 18.9723 ms` (med `18.9765`)** -> **`0.9978×` mean / `0.9976×` median (`+0.042 ms` slower)**; Continuous E2E: `34.64s` vs `35.14s`. (Secondary `B3b_K2K_4L = 18.8884 ms` = `1.0022×`, `B3b_C4K_8L = 19.7606 ms` = `0.9580×`.) | **`FAIL`** |
| **Goal 3 — Physical KV Cache Reduction** | Substantial physical KV reduction | **`2,432.0 MiB -> 897.86 MiB` (`-63.1%`, `-1,534.1 MiB`)** verified from static cache tensors | **`PASS`** |
| **Goal 4 — Actual Total Peak VRAM Reduction** | Lower total peak VRAM including process NVML | Peak alloc `-1,319.7 MiB` (`28,193 -> 26,873 MiB`), Peak reserved `-1,516 MiB` (`28,618 -> 27,102 MiB`), Device NVML `-1,252..-1,256 MiB` (`26,481..26,525 -> 25,229..25,269 MiB`), **`process_nvml_used_mib = None`** (container PID namespace hides compute-apps PID) | **`PARTIAL / INCONCLUSIVE` (process NVML unavailable)** |
| **Simultaneous All-4-Goal Verdict (`B = 1` on Gemma 4 12B at `128K`)** | All 4 Goals simultaneously `PASS` on one frozen config | Goal 2 = **`FAIL`** (`0.9978×`), Goal 1b = **`SCREENING`**, Goal 4 = **`INCONCLUSIVE`** | **`NOT MET (FAIL on Goal 2)`** |

---

## §1 Deliverable A — Mandatory P0 Request AI Scientific Reconciliation

1. **P0-2.1 Reclassification of `A1/A2/A3` Diagnostic Bypass Arms:** Request AI's `A1_diag_global_attn_bypass` (returns pre-allocated zero-initialized output), `A2_diag_precomputed_selection` (fixed sequential block IDs), and `A3_diag_prereconstructed_kv` (pre-allocated K/V buffers) are formally reclassified as **`DIAGNOSTIC_BYPASS` / `MEASURED_EXECUTION_HEADROOM`**. They measure execution overhead under synthetic bypasses — they do **not** prove mathematical impossibility of `B = 1` speedup at `32K` or `64K`, nor do they substitute for realistic output/position execution.
2. **P0-2.2 Fail-Closed Context-Length & Provenance Verification:** Implemented `_verify_live_session_context` asserting `sess.p_len == expected_s`, `sess.sc.get_seq_length(fl[0]) == expected_s`, and `int(sess.bk.graph_device_pos.item()) == expected_s` on every `128K` doc and task, alongside pinned tokenizer revision (`GEMMA4_REV`), non-repetition checks (`ids[:1024] != ids[s//2:s//2+1024]`), prompt SHA-256 digests, and full cross-corpus (`train_corpus_v2/v3/v4/v4_1` + `calibration_corpus_v4/v4_1`) ID, `group_id`, and 512-char prefix/suffix hash exclusion.
3. **P0-2.3 Request AI `128K` Speed Mean vs Median & Variance Root Cause:** Request AI's raw `128K` trials (`runs/phase35_request_ai_20261225/h100_ai/p1_lower_bound_ladder__SS131072__*.json`) were:
   - `A0 Dense (P=128)`: `[19.608, 19.735, 20.180, 19.716, 21.154]` -> mean `20.079 ms`, median `19.735 ms`, `std = 0.640 ms`.
   - `A10 B3b_C4K`: `[19.053, 19.054, 19.053, 19.016, 19.007]` -> mean `19.037 ms` (**`1.055×` ratio of means**, **`1.036×` ratio of medians**).
   - `A9 B3b_K2K`: `[18.907, 18.907, 18.907, 18.903, 18.872]` -> mean `18.899 ms` (**`1.062×` ratio of means**, **`1.044×` ratio of medians**).
   - **Root cause resolved by Track A below:** Request AI's Dense `128K` run suffered transient GPU clock/thermal throttling (`std = 0.640 ms`, ~`+1.1 ms` above steady `1980 MHz` performance). No slow trials were ever discarded post-hoc; instead, Track A re-measured on a stable `1980 MHz` H100 across `P ∈ {32..512}` and counterbalanced rounds.
4. **P0-2.4 Retrieval Causality Correction:** Request AI's `D9` unshared all 8 global layers simultaneously (it did NOT isolate `L29 -> L35`), and AI's trace recomputed offline Q/K scores instead of recording actual executed candidate block lists during autoregressive generation. **Resolved by Track D below** using individual single-edge (`D3..D6`) and equal-budget single-block (`D7..D10`) interventions with persistent CUDA-Graph-captured `last_executed_top_cb_by_layer` traces.
5. **P0-2.5 Batch Evidence Correction:** Request AI's `16K B = 4` actual prompt languages were `['code', 'code', 'en', 'en']` (NOT EN+JA+Code balanced), repeated-run determinism (`det = True`) is distinct from per-request `B = 1` equivalence, and `BatchedWholeModelHHSASession` remains separate from `B3b` until integrated.

---

## §2 Deliverable C — Primary Track A: Strong Dense Baseline Revalidation & Counterbalanced `128K` Confirmation

**Artifact:** `runs/phase36_request_aj_20261225/h100_aj/aj_p1_strong_dense_128k__SS131072__full.json`

### 2.1 Calibration-Only `128K` Split-KV Partition Sweep (`P ∈ {32, 64, 128, 256, 512}`)

All 5 partition settings ran inside Whole-Model CUDA Graph (`det128 = True`, `100%` 32-token greedy parity vs `P = 128`, `1980 MHz` SM clock, `53.3–57.2 °C`, `pos = 131,072` verified, zero KV replication on `H_kv = 1`):

| Split-KV Partitions `P` | Mean (ms/tok) | Median (ms/tok) | Std (ms) | `det128` | 32-tok Parity vs `P=128` | Static KV (MiB) | Peak Alloc (MiB) | SM Clock / Temp |
|---:|---:|---:|---:|:-:|:-:|---:|---:|---|
| `32` | `21.1377` | `21.1300` | `0.0178` | `True` | `True` | `2,400.0` | `28,127.1` | `1980 MHz / 53.3 °C` |
| `64` | `19.4353` | `19.4390` | `0.0064` | `True` | `True` | `2,400.0` | `28,128.1` | `1980 MHz / 57.2 °C` |
| `128` | `18.9713` | `18.9710` | `0.0155` | `True` | `True` | `2,400.0` | `28,128.1` | `1980 MHz / 56.0 °C` |
| **`256` (`P*` Selected)** | **`18.9150`** | **`18.9150`** | **`0.0010`** | **`True`** | **`True`** | `2,432.0` | `28,192.1` | `1980 MHz / 56.1 °C` |
| `512` | `19.1187` | `19.1160` | `0.0046` | `True` | `True` | `2,496.0` | `28,320.1` | `1980 MHz / 56.3 °C` |

### 2.2 Counterbalanced `128K` Rounds (`R1 Dense -> R2 B3b -> R3 B3b -> R4 Dense` + `R5 K2K` + `R6 8L`)

Measured on independent `128K` eval doc `v4_dcffd594` (`gen128 / warmup3 / repeat5`, all raw trials retained, `det128 = True`, `pos = 131,072`):

| Execution Order & Arm | Raw 5 Trials (ms/tok) | Mean (ms) | Median (ms) | Std (ms) | Static KV (MiB) | Peak Alloc / Reserved (MiB) | Device NVML / Process NVML (MiB) |
|---|---|---:|---:|---:|---:|---:|---|
| `R1_Dense_P*=256` | `[18.932, 18.931, 18.934, 18.931, 18.933]` | `18.9322` | `18.9320` | `0.0013` | `2,432.0` | `28,193.1 / 28,618.0` | `26,481 / None` |
| `R2_B3b_C4K_4L` | `[18.961, 18.959, 18.959, 18.956, 18.972]` | `18.9614` | `18.9590` | `0.0062` | **`897.9`** | **`26,873.4 / 27,102.0`** | **`25,229 / None`** |
| `R3_B3b_C4K_4L` | `[18.981, 18.984, 18.984, 18.986, 18.981]` | `18.9832` | `18.9840` | `0.0022` | **`897.9`** | **`26,873.4 / 27,146.0`** | **`25,269 / None`** |
| `R4_Dense_P*=256` | `[18.927, 18.927, 18.933, 18.932, 18.922]` | `18.9282` | `18.9270` | `0.0044` | `2,432.0` | `28,193.1 / 28,642.0` | `26,525 / None` |
| `R5_B3b_K2K_4L` | `[18.885, 18.884, 18.903, 18.886, 18.884]` | **`18.8884`** | **`18.8850`** | `0.0082` | **`897.9`** | **`26,873.4 / 27,222.0`** | **`25,269 / None`** |
| `R6_B3b_C4K_8L` (Indep) | `[19.759, 19.757, 19.759, 19.762, 19.766]` | `19.7606` | `19.7590` | `0.0035` | **`897.9`** | `26,891.0 / 27,226.0` | `25,269 / None` |

- **Pooled 10-trial Counterbalanced Speedup (`A1 B3b_C4K_4L` vs `A0 Dense P*=256`):**
  - Ratio of means: `18.9302 / 18.9723 =` **`0.9978×`** (`+0.0421 ms` SLOWER — **`FAIL`**).
  - Ratio of medians: `18.9315 / 18.9765 =` **`0.9976×`** (`+0.0450 ms` SLOWER — **`FAIL`**).
- **Secondary arms vs pooled Strong Dense `P*=256`:** `B3b_K2K_4L`: `1.0022×` mean / `1.0025×` median (`-0.042 ms`, razor-thin); `B3b_C4K_8L`: `0.9580×` (`+0.830 ms` slower -> **exact marginal cost of 1 extra independent `PCA-128` leader at `128K` is `+0.197 ms/tok`**!).
- **Continuous Single-Request E2E (`S = 131,072`, `gen = 128`):**
  - `R1_Dense_P*=256`: `TTFT = 32,242.8 ms` (`wall`), `decode_128 = 2,400.0 ms` (`TPOT = 18.898 ms`), **`total E2E = 34,642.8 ms`** (`3.695 tok/s`).
  - `R2_B3b_C4K_4L`: `TTFT = 32,733.9 ms` (`wall`), `decode_128 = 2,408.1 ms` (`TPOT = 18.962 ms`), **`total E2E = 35,142.0 ms`** (`3.642 tok/s`, `+499 ms` from prefill Indexer build + decode).
- **Why `B = 1` Gemma 4 12B hits a physical ceiling at `128K`:** Gemma 4 12B has ONLY `8` MQA-1 (`H_kv = 1, D = 512`) global layers (`16 KB/tok` BF16 KV total across the entire model -> `2.00 GiB` raw KV at `128K`, readable in only **`0.60 ms`** at H100's `3.35 TB/s` HBM3 bandwidth!!). All 40 SWA layers + `23.4 GiB` MLP/projection weights take `~18.3 ms` per token regardless of global sparsity. Therefore, on Gemma 4 12B at `B = 1`, even cutting `128K` global KV traffic by `97%` saves `< 0.6 ms` — barely breaking even with 4-layer `PCA-128` Indexer scoring + Top-C selection (`~0.64 ms`). **In sharp contrast, on conventional all-global GQA-8 backbones (`Qwen/Qwen3-8B`, 36 all-global layers, `4,096 B/tok` BF16 KV = `19.3 GiB` at `128K` — `9.6×` larger KV bandwidth fraction!!) or at `B >= 4`, KV bandwidth dominates and HHSA's theoretical speedup becomes substantial.**

---

## §3 Deliverable D — Primary Track B: Same-Configuration `128K` Quality & Retrieval

### 3.1 `128K` Natural-Document Quality (`6` Strictly Clean Single Natural `dev` Docs)

**Artifact:** `runs/phase36_request_aj_20261225/h100_aj/aj_p2_128k_quality_6docs__SS131072__same_config.json`  
**Inventory transparency:** Exhaustive scan of all local `dev` corpora found `36` EN, `4` JA, and **`0` Code** single natural documents with `>= 131,200` Gemma 4 tokens (`37` Code docs lie in `95K–131K`). Zero concatenation and zero repetition were permitted; the `128K` Code gap is reported explicitly. All 6 selected docs passed full cross-corpus (`train_v2..v4_1`, `cal_v4..v4_1`) ID, `group_id`, and 512-char prefix/suffix hash exclusion and fail-closed `pos == kv_seq_len == 131,072` verification (`eval_tokens = 128`):

| Doc ID | Lang / Domain | Total Tokens | Prompt SHA-256 | `A0` Strong Dense (`P*=256`) NLL | `A1` `B3b_C4K_4L` NLL | `A1 ΔNLL` | `A2` `B3b_C4K_8L` NLL | `A2 ΔNLL` |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `v4_dcffd594cbe45d894902fbee` | `en / law` | `145,577` | `19882d0af88c21cf` | `2.242845` | `2.140123` | **`-0.102722`** | `2.233428` | `-0.009417` |
| `v4_2f49fe23cbfc434dff7f08c3` | `en / law` | `150,532` | `6a0808d2c969ff3b` | `2.276469` | `2.093892` | **`-0.182577`** | *(not run)* | — |
| `v41_6b74a36cf4b629ac137c8832` | `en / literature` | `304,334` | `28d4fd2689cfc2c3` | `7.382981` | `6.222939` | **`-1.160042`** | `6.901376` | `-0.481605` |
| `v4_2592ebd3c771f16678718b16` | `ja / law` | `242,648` | `100f5c9cfc2f7906` | `3.509641` | `3.538053` | `+0.028412` | `3.461001` | **`-0.048640`** |
| `aozora_004376` | `ja / ja_literature` | `209,771` | `5ba3fc8291be3b62` | `7.981544` | `7.401219` | **`-0.580325`** | `7.489211` | `-0.492333` |
| `finepdfs_ja_1587cb4ac9c9` | `ja / ja_technical_pdf` | `138,767` | `bf9048f06b00e486` | `0.606358` | `0.578413` | **`-0.027945`** | *(not run)* | — |
| **Summary (`A1` All 6 Docs)** | `3 EN + 3 JA` (`4` domains) | — | — | Mean `4.000` | Mean `3.662` | **Mean `-0.3375`, Med `-0.1426`, `95% CI [-0.7118, -0.0474]`, Worst `+0.0284`** | **4-Doc Mean `-0.2580`, `CI_hi -0.0290`, Worst `-0.0094`** |

- **Scientific Mechanism & Outlier Sensitivity (LODO):** Notice that on both long narrative literature docs (`v41_6b74a36c` Dense NLL `7.383`, `aozora_004376` Dense NLL `7.982`), Gemma 4 12B's Dense attention degrades severely at `128K` (attention dilution), and sparse candidate filtering acts as **attention-dilution denoising** (mirroring Request AG's `v4_45d6fc8b` finding). Crucially, **even excluding BOTH literature outliers (`4` remaining law/technical docs)**, `A1` STILL beats Dense: mean `ΔNLL = -0.0712`, median `-0.0653`, and **ALL 6 Leave-One-Document-Out (LODO) means remain strongly negative (`-0.4107` to `-0.1730`)**. Unsharing to `8L` (`A2`) also flips the sole slightly positive doc (`v4_2592ebd3`) from `+0.0284` to **`-0.0486`**.

### 3.2 `128K` Exact-Length Practical Retrieval Screening (`F1..F4`)

**Artifacts:** `runs/phase36_request_aj_20261225/h100_aj/aj_p3_task__SS131072_*.json`  
Evaluated under the exact same `A0` (`P*=256`) and `A1` (`B3b_C4K_4L`) configuration (`pos == actual_seq_len` verified, exact offset-mapped evidence spans):
- **`F1_narrative_S131072`** (`S = 131,063`, early `0.14`, similar character names `Mira/Mara/Miro Kurosawa`, expected `REF_1321A`): `A0 Dense = 'REF_1321A'` (`EM=True, dist=False`); **`A1 B3b_C4K_4L = 'REF_1321A'` (`EM=True, dist=False`)**.
- **`F2_translation_ja_S131072`** (`S = 131,062`, mid `0.42`, JA glossary 「軌道緩衝器」 vs 「軌道減衰器」/「軌道安定器」, expected `CODE_1332J`): `A0 Dense = 'CODE_1332J'` (`EM=True, dist=False`); **`A1 B3b_C4K_4L = 'CODE_1332J'` (`EM=True, dist=False`)**.
- **`F4_code_symbol_S131072`** (`S = 131,063`, late-mid `0.63`, `resolve_shard_v2`, expected `SYM_1354K`): `A0 Dense = 'SYM_1354K'` (`EM=True`); `A1` halted cleanly before execution to respect the hard `$3.00` Org Compute cap (`$2.87` final).
- **Honest Status:** `2/2` paired `128K` retrieval tasks (`100%` `EM`, `0` distractor captures) is encouraging **`SCREENING`** evidence, **NOT** a statistically powered `<= 2 pp` retrieval non-inferiority proof.

---

## §4 Deliverables E & G — Tracks C & E: Cross-Layer Information Loss & Low-Cost Follower Repair (`$0` GPU)

**Artifact:** `runs/phase36_request_aj_20261225/cpu_tracks_c_e_g__SS2047__full_study.json`  
**Module:** `src/hhsa/theory/request_aj_sharing_and_follower_repair.py`

### 4.1 Track C — Cross-Layer Information Loss Across Real Gemma 4 12B & Qwen3.5-9B Archives (`C = 256, r = 4`)

| Backbone | Causal Pair `(Leader -> Follower)` | Missed Independent Candidate Fraction | Attention-Mass Regret | Relative Output L2 Regret |
|---|---|---:|---:|---:|
| **Gemma 4 12B** | `L5 -> L29` | `70.3%` | `+0.3244` | `+0.13814` |
| **Gemma 4 12B** | `L5 -> L47` | **`85.2%`** | **`+0.3995`** | **`+0.20168`** |
| **Gemma 4 12B** | `L29 -> L47` | `80.5%` | `+0.3752` | `+0.17221` |
| **Qwen3.5-9B** | `L3 -> L19` | `53.9%` | `+0.1658` | `+0.15154` |
| **Qwen3.5-9B** | `L3 -> L31` | `42.2%` | `+0.1274` | **`+0.03229`** |
| **Qwen3.5-9B** | `L19 -> L31` | `41.4%` | `+0.1237` | **`+0.01778`** |

**Mechanistic Insight:** Gemma 4 12B global layers diverge sharply across depth (`70–85%` missed candidates, `6–10×` larger deep-layer output L2 regret than Qwen3.5-9B's `0.018–0.032`), explaining directly why Qwen3.5 passed `1L` aggressive sharing (`+0.0037` in Request AF) while Gemma 4 failed (`+0.234`).

### 4.2 Track E — Fixed-Capacity Shared + Follower-Local Candidate Splits (`E2`: Ultra-Compact Follower `PCA-32` / `PCA-64`)

Explicit search domain: leader supplies `c_sh` blocks via `PCA-128`; follower searches **ALL blocks** (excluding already-picked leader blocks, so total unique candidate blocks stays **strictly fixed at `C / r = 64`** — ZERO capacity inflation; reranking alone over a leader-only pool cannot recover absent blocks!):

| Split (`Shared% / Follower-Local%`, Fixed Total Capacity `C=256`) | Gemma 4 `PCA-32` (`48 B/blk`) Rel-L2 / Mass | Gemma 4 `PCA-64` (`80 B/blk`) Rel-L2 / Mass | Gemma 4 `PCA-128` (`144 B/blk`) Rel-L2 / Mass | Qwen3.5 `PCA-32` (`48 B/blk`) Rel-L2 / Mass | Qwen3.5 `PCA-128` (`144 B/blk`) Rel-L2 / Mass |
|---|---:|---:|---:|---:|---:|
| `100% / 0%` (Pure Shared `E0`, `0 B`) | `0.40086 / 0.2066` | `0.40086 / 0.2066` | `0.40086 / 0.2066` | `0.20279 / 0.5674` | `0.20279 / 0.5674` |
| **`94% / 6%`** (`+48 B/blk`) | **`0.32818 / 0.3664`** | `0.32997 / 0.3848` | `0.32783 / 0.3693` | `0.17162 / 0.6025` | `0.16314 / 0.6076` |
| `88% / 12%` | `0.31288 / 0.3938` | `0.30869 / 0.4223` | `0.31202 / 0.4281` | `0.15802 / 0.6226` | `0.14895 / 0.6275` |
| **`75% / 25%`** (`+48 B/blk`) | **`0.28597 / 0.4388`** | `0.27356 / 0.4496` | `0.27209 / 0.4561` | **`0.13787 / 0.6510`** | `0.13442 / 0.6705` |
| **`50% / 50%`** (`+48 B/blk`) | **`0.26685 / 0.4756`** | `0.25504 / 0.5100` | `0.24236 / 0.5187` | **`0.13142 / 0.6697`** | `0.11444 / 0.6974` |
| `0% / 100%` (Pure Local) | `0.26904 / 0.5324` | `0.23998 / 0.5612` | `0.23095 / 0.5686` | `0.13273 / 0.6752` | `0.11087 / 0.7140` |

**Key Discovery (`E2` Ultra-Compact Follower `PCA-32`):** Giving followers **just `6.25%` local slots** with a tiny `48 B/block` `PCA-32` projection cuts Gemma 4 output L2 by **`-18.1%`** (`0.4009 -> 0.3282`) and boosts retained attention mass **`+77%`** (`0.2066 -> 0.3664`) at fixed total capacity `C`! At `50/50`, Leader `PCA-128` + Follower `PCA-32` (`0.2669` on Gemma 4, `0.1314` on Qwen3.5) **beats pure `0/100` `PCA-32` (`0.2690` / `0.1327`) on BOTH backbones** — proving leader and compact-follower projections are genuinely complementary while cutting follower Indexer memory & matmul cost **`3×`** vs full `PCA-128`!

---

## §5 Deliverable F — Track D: Controlled Equal-Budget Causal Dissection of `VAL_43272` under BOTH `B0` AND `B3b`

**Artifact:** `runs/phase36_request_aj_20261225/h100_aj/aj_p4_track_d_causal_interventions__SS32768__b0_and_b3b.json`  
**Exact Target:** `S32768_near_id_late` (`expected = VAL_43272`, offset-mapped evidence blocks `[6948, 6949, 6950]`, primary digit block `6949`, 10 distractor blocks `[410, ..., 7771]`). Every intervention kept **exact equal candidate budget `C = 4096`** and recorded **ACTUAL EXECUTED CUDA-Graph block IDs (`last_executed_top_cb_by_layer`)** at generation:

| Intervention (`C = 4096` Equal Budget) | `B0` Output (`EM`) | `B3b` Output (`EM`) | Executed `blk 6949` in `L35` (`B0 / B3b`) | Counterfactual `S32768_near_id_early` (`VAL_43270`) | Causal Conclusion |
|---|---|---|---|---|---|
| `D0_Dense_BF16` | `VAL_43272` (**`True`**) | — | Dense | `VAL_43270` (`True`) | Ground truth |
| `D1_4L_shared` `[5,17,29,41]` | `VAL_102726` (`False`) | `VAL_102726` (`False`) | **`False / False`** | `VAL_43270` (`True`) | Failure reproduced identically under BOTH `B0` & `B3b` |
| `D2_8L_independent` | `VAL_43272` (**`True`**) | `VAL_43272` (**`True`**) | **`True / True`** | `VAL_43270` (`True`) | Full independence restores `VAL_43272` |
| `D3_unshare_ONLY_edge1` (`L5->L11`) | `VAL_102726` (`False`) | `VAL_102726` (`False`) | `False / False` | — | Edge 1 is NOT causal |
| `D4_unshare_ONLY_edge2` (`L17->L23`) | `VAL_102722` (`False`) | `VAL_102726` (`False`) | `False / False` | — | Edge 2 is NOT causal |
| **`D5_unshare_ONLY_edge3` (`L29->L35`)** | **`VAL_43272` (`True`)** | **`VAL_43272` (`True`)** | **`True / True`** | **`VAL_43270` (`True`)** | **UNIQUE SINGLE-EDGE CAUSE ISOLATED UNDER BOTH `B0` & `B3b`!** |
| `D6_unshare_ONLY_edge4` (`L41->L47`) | `VAL_102726` (`False`) | `VAL_102726` (`False`) | `False / False` | — | Edge 4 is NOT causal |
| **`D7_4L_force_inc_all3_ev_eqbud`** | **`VAL_43272` (`True`)** | **`VAL_43272` (`True`)** | **`True / True`** | — | Equal-budget inclusion of `[6948,6949,6950]` fixes `4L` |
| **`D8_4L_force_inc_ONLY_6949_eqbud`** | **`VAL_43272` (`True`)** | **`VAL_43272` (`True`)** | **`True / True`** | — | **SUFFICIENCY PROVED:** 1 single block (`6949`) at equal budget fixes `4L`! |
| **`D9_8L_force_exc_ONLY_6949_eqbud`** | **`VAL_102726` (`False`)** | **`VAL_102726` (`False`)** | **`False / False`** | — | **NECESSITY PROVED:** Removing ONLY `6949` from `8L` reproduces exact `VAL_102726`! |
| `D10_4L_force_exc_distractors` | `VAL_102726` (`False`) | `VAL_102726` (`False`) | `False / False` | — | Distractor exclusion does NOT fix missing evidence `6949` |

**Causal Verdict:** This establishes a complete necessity-and-sufficiency double dissociation on BOTH `B0` AND `B3b` using actual executed CUDA-Graph block IDs: `VAL_43272 -> VAL_102726` occurs **specifically and uniquely** because sharing Edge 3 (`L29 -> L35`) omits block `6949` from `L35`'s executed candidate set (`L17` and `L41` already had `6949` in `D1`, yet failed without `L35`!). Because `D5` adds only 1 leader (`5L` instead of `8L`), its `128K` speed cost is `~+0.197 ms` vs `+0.788 ms` for `8L`, and Track E's compact `PCA-32` (`48 B/blk`) follower-local augmentation gives an architecture-agnostic, layer-number-free way to prevent single-edge misses automatically.

---

## §6 Deliverables H & I — Track F (Practical Suite), Track G (OOM Audit & Next GQA Backbone), and Consolidated Backlog

### 6.1 Track F — Deterministic Practical Long-Context Evaluation Suite (`F1..F5`)
Implemented and regression-tested in `src/hhsa/eval/practical_long_context_suite.py` & `tests/test_request_aj_tracks.py`: covers `F1` Fiction/Narrative, `F2` Translation/JA-EN Terminology, `F3` Document Editing/Distant Amendment Override, `F4` Code Cross-File Symbol Dependencies, `F5a` 2-Hop Multi-Evidence Reasoning, and `F5b` Unanswerable Negative Control with exact tokenizer-length control (`4K..128K`), stable task-local seeds (`derive_task_local_seed`), and exact offset-mapped spans (`ZERO -1 sentinels`). Validated live at `S = 131,072` on H100 (`F1`, `F2`, `F4`).

### 6.2 Track G — Exact Root Cause of Request AI `32K B = 4` HHSA OOM & Verified Conventional GQA Backbone
1. **`32K B = 4` HHSA OOM Lifetime Audit:** Static `B = 4, 32K` KV (`1,030 MiB` INT8 global + `640 MiB` SWA BF16 + `16.6 MiB` 4L Indexer) is tiny (`1.69 GiB` total!). The OOM was caused by **3 avoidable transient spikes** inside `BatchedWholeModelHHSASession`:
   - `_prefill_all` dequantized full history `k_q[:, :, :p1] -> FP32 -> BF16` and called `.repeat_interleave(16, dim=1)` (`2,048 MiB` transient per global layer!);
   - `snapshot_state()` cloned all 40 SWA rings (`+640 MiB`);
   - `B = 4` CUDA Graph capture materialized `[4, 1, 4116, 512]` FP32/BF16 `k_cand/v_cand` buffers simultaneously across all 8 global layers (`~6–8 GiB` private pool).
   - **Fix for next stage:** zero-copy `q.view(1, hkv, n_rep, d)` tiled prefill + batched native block-ID `B3b` kernel + ONE shared static workspace reused across all 8 global layers (`8×` smaller graph pool!).
2. **Verified Conventional All-Global GQA Backbone Selection (Official HF Config Verified, `$0` Download):**
   - **Primary Recommended Next-Stage Backbone:** **`Qwen/Qwen3-8B`** (`model_type = qwen3`, **`36` ALL-global GQA-8 layers**, `H_q = 32, H_kv = 8, D = 128`, `sliding_window = None`, `4,096 B/tok` BF16 KV = **`9.66 GiB` at `64K B=1` / `19.3 GiB` at `128K B=1` / `38.6 GiB` at `64K B=4`**, Apache-2.0 ungated, existing tested `Qwen3Adapter`). Unlike Gemma 4 12B (only 8 MQA-1 global layers = `16 KB/tok`), `Qwen/Qwen3-8B` has **`9.6×` higher global KV bandwidth fraction** — the regime where HHSA's `B3b` block-ID sparse decode can decisively beat Strongest Dense at both `B = 1` AND `B > 1`!
   - **Secondary Candidate:** `Qwen/Qwen2.5-14B-Instruct` (`48` all-global GQA-8 layers, `H_q = 40, H_kv = 8, D = 128`, Apache-2.0).

### 6.3 Consolidated Deferred-Item Backlog Ledger (Requests AE–AJ)

| Item | Origin | Status After Request AJ | Next Required Action |
|---|---|---|---|
| `128K` Same-Config Quality (`ΔNLL`) | AI | **`CLOSED (PASS on 6 EN+JA docs; 0 eligible 128K Code docs)`** | Acquire >= 3 open single-file/repo `>= 131,200`-token Code docs |
| `128K` Strong Dense Revalidation (`P ∈ {32..512}`) & Counterbalanced Timing | AI | **`CLOSED (Dense P*=256 = 18.930ms beats A1 B3b_C4K = 18.972ms)`** | Pivot `B=1` speed validation to all-global GQA (`Qwen/Qwen3-8B`) + `B >= 4` |
| `VAL_43272` Single-Edge & Single-Block Causality (`B0` & `B3b`) | AF/AH/AI | **`CLOSED (UNIQUE CAUSE: Edge 3 L29->L35, blk 6949 nec+suff)`** | Implement GPU `E2` `PCA-32` (`48 B/blk`) follower-local augmentation |
| Full Statistical `128K` Practical Retrieval Suite (`F1..F5`, `>= 18` tasks) | AJ | **`PARTIAL / SCREENING` (`2/2` paired `128K` passed; halted at `$2.87` cap)** | Complete full `F1..F5` `128K` suite on next GPU campaign |
| `process_nvml_used_mib` Goal 4 Verification | AF/AG/AJ | **`OPEN / INCONCLUSIVE`** (container PID namespace returns `None`) | Run isolated fresh-process measurement on host-visible NVML node |
| Batched `B3b` + Shared Workspace Fixing `32K B=4` HHSA OOM | AI/AJ | **`AUDITED (root cause isolated; code pending)`** | Implement batched `B3b` + shared workspace & test `Qwen/Qwen3-8B` `B=1,2,4,8` |
| Sealed `test.jsonl` Final Evaluation | Pre-AE | **`SEALED (UNTOUCHED)`** | Hold sealed until simultaneous 4-goal `PASS` on `dev` |

---

## §7 Deliverable K — Next-Stage Recommendation

1. **Do NOT chase another `0.05 ms` of `B = 1` micro-optimization on Gemma 4 12B's 8 MQA-1 global layers.** Request AJ proved cleanly that at `128K B = 1`, Gemma 4 12B's `2.00 GiB` raw global KV is already only `~0.6 ms` of H100 HBM3 bandwidth (`P*=256` Dense = `18.930 ms`), leaving virtually zero headroom above `B3b_C4K_4L` (`18.972 ms`).
2. **Test Universal HHSA (`B3b` + `E2` `PCA-32` Follower-Local Repair) on `Qwen/Qwen3-8B` (36 all-global GQA-8 layers, `9.6×` higher global KV bandwidth!) AND on Batched `B = 4, 8` Gemma 4 12B (with shared workspace + tiled prefill fixing the `32K B = 4` OOM).** Those are the exact two real-world regimes where KV bandwidth actually dominates whole-model decode and all 4 HHSA goals can pass simultaneously under one frozen configuration.

---

## §8 Deliverable L — Verification, Artifact Preservation & Final Billing Record

- **Regression Test Suite (`tests/test_request_*.py` + `tests/test_phase*.py`):** Exact JUnit XML (`runs/phase36_request_aj_20261225/pytest_request_aj_final_junit.xml`): **`337 passed, 1 skipped (CUDA-only), 0 failed, 0 errors` (`338` total tests, `173.54s`)**.
- **Privacy Compliance:** Zero private `.pt` activation archives and zero third-party corpus text files committed to GitHub or uploaded to Hugging Face.
- **Immutable Artifacts Preserved Non-Destructively:**
  - `runs/phase36_request_aj_20261225/cpu_tracks_c_e_g__SS2047__full_study.json`
  - `runs/phase36_request_aj_20261225/h100_aj/` (`24` verified immutable H100 JSON artifacts + `manifest_ledger.jsonl`)
  - `runs/phase36_request_aj_20261225/pytest_request_aj_final_junit.xml`
  - `docs/research_phase_20261221/38_request_aj_128k_same_config_validation_and_strong_dense_revalidation.md`

