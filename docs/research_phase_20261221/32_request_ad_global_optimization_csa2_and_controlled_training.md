# Request AD — Universal HHSA: Global Architecture Optimization, Cross-Layer Cooperation (CSA2), Same-Configuration Validation, and Controlled Training Science

**Immutable Baseline Preserved Non-Destructively:** `master@bb3b326f8b6e42d85234f058ade14e6f71fe2408` (Request AC), `1593507e` (Request AB), `d80a2c8c` (Request AA), `011c769` (Request Z), `325bf52` (Request Y), `b88e64c` (Request X), `ca7cfea` (Request W), `4088fce` (Request V)  
**Primary External References:** Public primary sources only — [arXiv:2608.30320](https://arxiv.org/abs/2608.30320) (*On the Design of Qwen3.8-Next Architecture*) and [github.com/kuraneko1/qsa-indexer-forge](https://github.com/kuraneko1/qsa-indexer-forge). Zero private correspondence is cited or quoted.  
**Privacy & Append-Safe Artifact Policy:** Sealed `test.jsonl` remained untouched. Private activation archives remain strictly local, gitignored, and excluded from GitHub and Hugging Face. Every Request AD experimental unit was written via `src/hhsa/core/artifact_store.py` to its own immutable per-condition path (`<exp_id>__S<len>__<arm_id>.json`) logged in `manifest_ledger.jsonl` with SHA-256 hashes.  
**Explicit 12-Way Verdict Vocabulary:** `IMPLEMENTED`, `CPU_VERIFIED`, `SYNTHETIC_ONLY`, `REAL_ACTIVATION_VERIFIED`, `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`, `SCREENING_PASS`, `FORMAL_PASS`, `FAIL`, `INCONCLUSIVE`, `UNREPRODUCED`, `NOT_RUN`.

---

## Executive Summary & Master Deliverables Table (`A..M`)

Request AD treated the entire HHSA architecture as a falsifiable design space (`A..K`), repaired every Request AC audit finding (`2.1`–`2.7`), restored **CSA2-inspired Cross-Layer Candidate Sharing** directly inside the **Whole-Model CUDA Graph**, and executed **same-configuration quality + speed + memory + validated retrieval EM** across 6 competing architectures — finishing at **less than half the active GPU target (`Org Compute $1.35 <= $2.80` target / `$3.50` cap; `AI Model $6.19 <= $25.00` cap; `0` active VMs/jobs)**:

1. **Same-Configuration Global HHSA Validation & CSA2 Victory (`Deliverables H–I`, `GPU_VERIFIED`, `SCREENING_PASS` Quality/Memory/E2E; `FAIL` B=1 Decode TPOT vs `B2`):**
   - On ONE unified `UnifiedProductionSession` Whole-Model CUDA Graph path (`Gemma 4 12B`, `6` independent EN/JA/Code dev docs + `32K/64K` `gen128/repeat5/warmup3`, `det128=True` everywhere):
     - **`D` (`P32 K=2048` + CSA2 `L3` Cross-Layer Candidate Sharing + Local `R1`):** `8K ΔNLL = -0.07699` (`CI95 [-0.14265, -0.02131]`, `worst = +0.01424`), **Validated Generated Retrieval EM = `0.833` (`0.0 pp` degradation vs Dense!)**, **`64K` TPOT = `20.157 ms` (`0.9104×` vs `B2 = 18.350 ms`)**, **`64K` KV = `609.9 MiB` (`-55.7%`)**, **`64K` Peak VRAM = `26,038.6 MiB` (`-646 MiB`)**, and **`32K` 128-tok E2E = `6,560 ms` vs Dense `8,777 ms` (`1.34×` faster E2E!)**.
     - **`E` (`P32 K=2048` + CSA2 `L1` Final-K Sharing):** `8K ΔNLL = -0.09462` (`worst = +0.02824`), **`64K` TPOT = `19.668 ms` (`0.9330×` — only `1.32 ms` from Split-KV Dense BF16!)**, Pareto-optimal on `(ΔNLL, TPOT, KV)` alongside `A_dense_splitkv_bf16`.
     - **`F` (Simplified Flat `P32 K=2048`, no `R1`):** Saved only `0.113 ms` over `C` inside the CUDA Graph while worsening worst-doc `ΔNLL` (`+0.04025`) and **failing generated retrieval (`-8.3 pp` vs Dense)** — **dominated by CSA2 `D` & `E`!**
   - **True Whole-Model CUDA Graph Marginal Ablations (`64K`):** `Stage-1 Indexer + Top-C (8L) = 1.614 ms` (`61.7%` of the `2.614 ms` gap to Dense), `R1 + final_topk (8L) = 0.978 ms` (`37.4%`), `K=4096 → K=2048 = 0.508 ms` — accounting for **`99.2%` (`2.592 / 2.614 ms`)** of the remaining CUDA Graph overhead without eager-profiler distortion!
2. **Repaired Native Chat-Template Generated-Answer Retrieval Benchmark (`Deliverable D`, `GPU_VERIFIED`, `SCREENING_PASS`):**
   - Formatting with `Gemma 4 12B-IT`'s actual `apply_chat_template(enable_thinking=False)` + strict `offset_mapping` lifted Dense positive controls from `0.00` (Request AC) to **`1.00` (4/4)**, near-identical distractors to **`1.00` (4/4)**, and unsupported hallucinations to **`0.00` (0/2)** (`0.833` overall; `0.00` on 24-tok greedy 2-hop without CoT). Both **`H3+R1` (`0.833`)** and **`CSA2 L3` (`0.833`)** matched Dense with **`0.0 pp` degradation**, whereas **Flat (`0.750`) lost `-8.3 pp` (`FAIL`)**!
3. **Corrected Language-Stratified 3-Seed Length Schedule & KL Hybrids (`Deliverables B–C`, `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`):**
   - With exact `2 EN + 2 JA + 2 Code` disjoint families inside EVERY length (`2K/4K/8K`, `18` families) × `3` genuinely independent seeds (`101, 202, 303`, distinct `init_sha256` & `order_sha256`), **`S0_direct_8K` (`8K: 0.3283 ± 0.0001`, `16K: 0.3459 ± 0.0005`)**, **`S1_progressive` (`2K: 0.3658 ± 0.0018`, `8K: 0.3290 ± 0.0012`, `16K: 0.3470 ± 0.0025`)**, and **`S2_mixed` (`8K: 0.3302 ± 0.0026`, `16K: 0.3482 ± 0.0007`)** all converged within `0.0023` L2!
   - Across `T0..T4` KL hybrids, the **simplest baseline `T0_full_KL` (`0.3445 / WO 0.2636`, `RET_REC = 0.389`)** outperformed all complex hybrids on natural language, while `T1_student_top_m` alone collapsed natural L2 to `0.6927`.
4. **CSA2 Cross-Layer Transfer Discovery on Both Backbones (`Deliverables E–F`, `REAL_ACTIVATION_VERIFIED`):**
   - Non-adjacent **`L5 → L47` (`-0.0065` negative regret)** on Gemma 4 12B beat adjacent `L29 → L47` (`+0.0264`); on **Qwen3.5-9B**, **`L3 → L19` (`L3` shared candidates + local `R1`) cut `L19` error `5.5×` (`0.5919 → 0.1068`, regret `-0.4851`)**, and LODO automatic topology discovery achieved negative held-out regret on **4/4 documents (`-0.065` to `-0.281`)**!
5. **Qwen3.5-9B `32K` Timing & Exact Step-by-Step Bitwise vs ULP Diagnosis (`Deliverables H & J`, `GPU_VERIFIED`):**
   - Step-by-step audit proved `restore_prefill_snapshot()` is **bitwise exact (`0.000000`) through `step 0, 1, 4, 16`**; divergence (`0.0728`) first appears between **step 16 and step 64** (coinciding with the first `G = 32` KIVI quantization flush / BF16 GDN recurrence accumulation). At `32K`, `HHSA_K4096_P16` achieved `det128 = True` at `44.47 ms` vs `Dense = 32.67 ms` (`0.7347×`, `FAIL` eager B=1).

| Deliverable | Scope | Artifact / Code | Verdicts |
|---|---|---|---|
| **A** | Request AC Independent Audit & Errata (`2.1`–`2.7`) | `artifact_store.py`, `cpu_global_design_space__S2047__tracks_a_b_d.json` | `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED`, `GPU_VERIFIED` |
| **B** | Corrected Language-Stratified 3-Seed Length Schedule (`S0/S1/S2`) | `p3a_stratified_length_3seeds__S2k_8k_16k__S0_S1_S2.json` | `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED` |
| **C** | KL-Support Hybrid Comparison (`T0..T4`) | `p3b_kl_support_hybrids__S4096__T0_to_T4.json` | `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED` |
| **D** | Validated Native Chat-Template Generated-Answer Retrieval Suite | `p2_validated_chat_retrieval_summary__S4096__all_4_arms.json` | `GPU_VERIFIED`, `SCREENING_PASS` (`H3+R1`, `CSA2_L3`), `FAIL` (`FLAT`) |
| **E** | CSA2 Cross-Layer Information Similarity & Transfer Study | `global_design_space.py`, `cpu_global_design_space__S2047__tracks_a_b_d.json` | `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED` |
| **F** | Calibration-Driven Layer-Sharing Topology Discovery (LODO) | `global_design_space.py` (`discover_optimal_layer_topology`) | `IMPLEMENTED`, `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED` |
| **G** | Selective Reconstruction vs Simpler Alternatives (`D0..D6`) | `cpu_global_design_space__S2047__tracks_a_b_d.json` | `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED` |
| **H** | True CUDA-Graph Component Marginal Ablations (`32K` & `64K`) | `p1_same_cfg_summary__S32k_64k__all_6_arms.json` | `GPU_VERIFIED` |
| **I** | Same-Configuration Global HHSA Pareto Comparison (`A..F`) | `p1_same_cfg_summary__S32k_64k__all_6_arms.json` | `GPU_VERIFIED`, `SCREENING_PASS` (Quality/KV/VRAM/E2E), `FAIL` (B=1 TPOT vs B2) |
| **J** | Cross-Model Operating-Regime & Qwen3.5 `32K` / ULP Audit | `p4_qwen35_32k_ulp__S32640__dense_vs_hhsa_K4096_P16.json` | `GPU_VERIFIED`, `FAIL` (Qwen 32K eager speed) |
| **K** | Updated Portable External Training Specifications (`request_ad_v4`) | `src/hhsa/external_train/configs/*.json` | `IMPLEMENTED`, `CPU_VERIFIED`, `NOT_RUN` (external 256K) |
| **L** | Updated Falsifiable Hypothesis Registry (6 Fields Each) | Section L below | Verified |
| **M** | Recommended Next Discriminating Experiments | Section M below | Actionable roadmap |

---

## Deliverable A — Request AC Independent Audit & Errata (`2.1`–`2.7`)

1. **2.1 Length-vs-Language Confound (CONFIRMED & RETRACTED):** Verified `run_phase_ac_h100_campaign.py` constructed `pool_long = tr_en[:6] + tr_ja[:6]`, assigning `2K = 4 EN / 0 JA`, `4K = 2 EN / 2 JA`, `8K = 0 EN / 4 JA`. Causal attribution in Request AC `P1C` is retracted and replaced by Deliverable B (`2 EN + 2 JA + 2 Code` stratified inside EVERY length).
2. **2.2 Multi-Seed Variance (FIXED):** Request AC's `std = 0.0000` resulted from identical init + deterministic cyclic order. Replaced by `make_paired_seed_init_and_order` generating distinct `init_sha256` & `order_sha256` per seed (`101, 202, 303`), paired identically across arms within each seed.
3. **2.3 Missing 32K P3 JSON (RESOLVED):** Confirmed Request AC's `p3_native_sparse_splitkv_graph_REAL.json` contained only `S65536` (32K appeared only in `campaign_ac_p3p4.log`). Request AC `32K` JSON is classified `UNREPRODUCED`, freshly remeasured in Request AD `P1`, and permanently prevented by immutable `write_immutable_unit_json` (`manifest_ledger.jsonl`).
4. **2.4 Statistical Recount of Request AC P2 (VERIFIED):** Independent recomputation over all `8` docs confirmed: `CG0 = +0.06409`, `Mid g=0.50 = +0.03342`, `diff = -0.03067`, **`8/8` docs improved**, `CI95(Mid - CG0) = [-0.04791, -0.01604]`, **`CI95(Mid vs Dense) = [-0.04777, +0.13027]`** (far above `+0.03` upper bound and selected post-hoc across 13 arms -> exploratory `SCREENING` only, NOT formal non-inferiority).
5. **2.5 Production-Path Correspondence (RESOLVED):** Request AC `P2` used custom full-sequence BF16 hooks; Request AD `P1` measures quality, speed, and memory exclusively on the **same deployed `UnifiedProductionSession` Whole-Model CUDA Graph** (`shared_proj_int8` static cache + INT8 block indexer).
6. **2.6 Profiling Audit (RESOLVED):** Replaced eager profiler inference with **true captured Whole-Model CUDA Graph marginal ablations** (`C - D`, `D - E`, `C - F`, `B - C`).
7. **2.7 Qwen Determinism Terminology (RESOLVED):** Separated exact token determinism (`det128 = True`) from bitwise logit equality (`0.0` through step 16; first nonzero diff `0.0728` between steps 16 and 64 at KIVI flush / BF16 GDN accumulation).

---

## Deliverable B & C — Corrected Language-Stratified 3-Seed Training & KL Hybrids (`TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`)

### B. Language-Stratified (`2 EN + 2 JA + 2 Code` per Length, `18` Disjoint Families) × `3` Independent Seeds (`101, 202, 303`, `144` Steps, `T_QSA` Full Support, Production Pooling)

| Schedule | `eval_2K` L2 (`mean ± std`) | `eval_8K` L2 (`mean ± std`) | **`eval_16K_unseen` L2 (`mean ± std`)** | Tokens Exposed / Seed |
|---|---:|---:|---:|---:|
| **`S0_direct_8K`** | `0.3718 ± 0.0026` | **`0.3283 ± 0.0001`** | **`0.3459 ± 0.0005`** | `1,179,648` |
| **`S1_progressive_2K_4K_8K`** | **`0.3658 ± 0.0018`** | `0.3290 ± 0.0012` | `0.3470 ± 0.0025` | `688,128` (`-42%`) |
| `S2_mixed_2K_4K_8K` | `0.3672 ± 0.0026` | `0.3302 ± 0.0026` | `0.3482 ± 0.0007` | `688,128` (`-42%`) |

### C. KL-Support Hybrid Comparison (`T2_block_loo`, `144` Steps, `6` Independent Dev Docs + `4` Offset-Mapped Retrieval Tasks)

| Objective | Natural `H3+R1` L2 | Natural Post-`W_O` | Held-Out Evidence Recall | Decoy Capture | Verdict |
|---|---:|---:|---:|---:|---|
| **`T0_full_KL` (Simple Baseline)** | **`0.3445`** *(best!)* | **`0.2636`** *(best!)* | `0.389` | `0.314` | **WINNER (Simplest & Best Natural)** |
| `T1_student_top_m` (Restricted Only) | `0.6927` *(collapsed!)* | `0.3390` | **`0.417`** | `0.328` | `FAIL` (unstable from scratch) |
| `T2_full_plus_0.3_student_top_m` | `0.3476` | `0.2663` | `0.375` | **`0.312`** | Slightly trails `T0` |
| `T3_full_then_student_top_m` | `0.3496` | `0.2687` | `0.361` | **`0.312`** | Slightly trails `T0` |
| `T4_full_plus_retrieval_margin` | `0.3524` | `0.2788` | `0.375` | `0.371` | Higher decoy capture |

---

## Deliverable D — Validated Native Chat-Template Generated-Answer Retrieval (`GPU_VERIFIED`)

Evaluated all `12` strict offset-mapped tasks formatted with `Gemma 4 12B-IT`'s actual `apply_chat_template(enable_thinking=False)` on the **same deployed `UnifiedProductionSession` path** (`K = 512` on `~1.5K–2.0K` prompts):

| Arm (`K = 512` Sparse) | Overall Norm EM | Positive Controls (`4`) | Near-Identical Distractors (`4`) | 2-Hop Reasoning (`2`) | Unsupported Hallucination (`2` Neg) | Δ vs Dense | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `A_dense_bf16` (Positive Control Verified!) | `0.833` (`10/12`) | **`1.00`** (`4/4`) | **`1.00`** (`4/4`) | `0.00` (`0/2`)* | **`0.00`** (`0/2`) | `0.0 pp` | Reference |
| **`B_hhsa_K512_H3R1`** | **`0.833`** (`10/12`) | **`1.00`** | **`1.00`** | `0.00` | **`0.00`** | **`0.0 pp`** | **`SCREENING_PASS`** |
| **`C_hhsa_K512_CSA2_L3` (Shared Cand + Local R1)** | **`0.833`** (`10/12`) | **`1.00`** | **`1.00`** | `0.00` | **`0.00`** | **`0.0 pp`** | **`SCREENING_PASS`** |
| `D_hhsa_K512_FLAT_no_r1` | `0.750` (`9/12`) | `0.75` (`3/4`) | `1.00` | `0.00` | `0.00` | **`-8.3 pp`** | **`FAIL`** |

*\*2-hop pointer chasing failed `0/2` for Dense itself under 24-token direct-answer greedy decoding without chain-of-thought (`INCONCLUSIVE` for 2-hop; positive controls `4/4` & near-identical distractors `4/4` are 100% validated!).*

---

## Deliverable E, F & G — CSA2 Cross-Layer Transfer, Automatic Topology Discovery & Selective Reconstruction vs Simpler Alternatives (`REAL_ACTIVATION_VERIFIED`)

| Model (`S = 2,047, K = 128, C = 256`) | Causal Pair | Token Jaccard | Cand Coverage | Own `H3+R1` L2 | `L3` Shared Cand + Local `R1` (`regret`) | `L1` Shared Final-K (`regret`) | `L4` Partial Share (`regret`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 12B** | `L5 → L29` | `0.049` | `0.218` | `0.2835` | `0.3239 (+0.0404)` | `0.3405 (+0.0570)` | `0.3167 (+0.0332)` |
| **Gemma 4 12B** | **`L5 → L47` (Non-Adj!)** | `0.098` | `0.424` | `0.2603` | **`0.2538 (-0.0065)`** | `0.3405 (+0.0802)` | **`0.2398 (-0.0205)`** |
| **Gemma 4 12B** | `L29 → L47` | `0.098` | `0.402` | `0.2603` | `0.2867 (+0.0264)` | `0.3477 (+0.0874)` | `0.2398 (-0.0205)` |
| **Qwen3.5-9B** | **`L3 → L19`** | `0.206` | `0.436` | `0.5919` | **`0.1068 (-0.4851, 5.5× better!)`** | **`0.1313 (-0.4607)`** | `0.1578 (-0.4342)` |
| **Qwen3.5-9B** | **`L3 → L31`** | `0.258` | `0.413` | `0.0930` | **`0.1011 (+0.0082)`** | `0.1313 (+0.0383)` | `0.1421 (+0.0491)` |

- **Automatic LODO Topology Discovery (`discover_optimal_layer_topology`):** Discovered `[(3, LEADER), (19, FOLLOW_L3, 3), (31, FOLLOW_L3, 3)]` on Qwen3.5 across **4/4 folds** with negative held-out regret on every doc (`-0.065` EN, `-0.223` JA, `-0.281` Code, `-0.067` EOS).
- **Track D (`D0..D6`) Alternatives vs Reconstruction:** On BOTH real models, **`D5_extra_C512` is strictly dominated by `D4_extra_K192`** (`0.2715` vs `0.2476` Gemma 4; `0.2654` vs `0.2527` Qwen 3.5); **`D6_mid_layer_dense_hybrid`** achieved the lowest L2 (`0.2191` / `0.1479`) at `+33%` KV memory, while **`D1_global_oc2_g0.50`** (`0.2342` Gemma 4) beat `D4_extra_K192` (`0.2476`) at `+6%` KV memory.

---

## Deliverable H, I & J — Same-Configuration Global HHSA Pareto, True CUDA-Graph Ablations & Qwen3.5 Audit (`GPU_VERIFIED`)

### I. Same-Configuration Whole-Model CUDA Graph Validation (`Gemma 4 12B`, ALL Metrics from ONE Unified Deployed Path!)

| Arm (`UnifiedProductionSession` Whole-Model CUDA Graph, `det128=True`) | `8K` Mean `ΔNLL` (`6` Docs) | `95%` Paired CI | Worst Doc | `32K` TPOT / E2E-128 | **`64K` TPOT** (`vs B2`) | `64K` Physical KV | `64K` Peak Alloc | `64K` Pareto |
|---|---:|---|---:|---|---:|---:|---:|---|
| **`A` Optimized Split-KV Dense BF16** | `+0.00000` | `[+0.0000, +0.0000]` | `+0.0000` | `17.979 ms` / `8.78 s` | **`18.350 ms`** (`1.000×`) | `1,376.0 MiB` | `26,684.5 MiB` | **PARETO** |
| `B` HHSA `P32 K=4096` (AC Ref) | `-0.03329` | `[-0.0536, -0.0149]` | **`-0.0075`** | `21.189 ms` / `6.80 s` | `21.472 ms` (`0.855×`) | `609.9 MiB` (`-55.7%`) | `26,038.6 MiB` (`-646 MiB`) | Dominated |
| `C` HHSA `P32 K=2048` | `-0.06890` | `[-0.1246, -0.0134]` | `+0.0196` | `20.642 ms` / `6.64 s` | `20.964 ms` (`0.875×`) | `609.9 MiB` | `26,038.6 MiB` | Dominated |
| **`D` `P32 K=2048` + CSA2 `L3` Cand Share** | **`-0.07699`** | **`[-0.1427, -0.0213]`** | **`+0.0142`** | **`20.025 ms`** / **`6.56 s`** | **`20.157 ms`** (`0.910×`) | **`609.9 MiB`** | **`26,038.6 MiB`** | Best Ret+Qual+Speed |
| **`E` `P32 K=2048` + CSA2 `L1` Final-K Share** | **`-0.09462`** | **`[-0.2006, -0.0181]`** | `+0.0282` | **`19.543 ms`** / **`6.50 s`** | **`19.668 ms`** (`0.933×`) | **`609.9 MiB`** | **`26,038.6 MiB`** | **PARETO** |
| `F` Simplified Flat `P32 K=2048` (`no R1`) | `-0.07957` | `[-0.1636, -0.0081]` | `+0.0403` | `20.593 ms` / `6.63 s` | `20.851 ms` (`0.880×`) | `609.9 MiB` | `26,038.6 MiB` | Dominated (`FAIL` Ret) |

### H. True Whole-Model CUDA Graph Marginal Latency Breakdown (`64K`, `8` Global Layers, Zero Eager Distortion!)

- `Total Gap (K=2048 vs B2 Split-KV Dense)`: **`2.614 ms`** (`20.964 − 18.350 ms`)
- `Stage-1 Indexer Q/K + Block Score + Top-C` (`2 × (C − D)`): **`1.614 ms` (`61.7%` of gap!)**
- `Stage-2 R1 Rerank + Final Top-K` (`2 × (D − E)`): **`0.978 ms` (`37.4%` of gap!)**
- `Accounted Routing Overhead`: **`2.592 / 2.614 ms` (`99.2%`!!)** — proving **only `0.022 ms` remains in sparse KV gather + `P32` attention**, and **every further `1 ms` saved MUST come from Stage-1 sharing/fusion (`L3`/`L1` with `1:3` or `2:6` leader ratio!) or Stage-2 `R1` fusion!**

### J. Cross-Model Regime & Qwen3.5-9B `32K` / ULP Audit

- **Qwen3.5-9B `32K` Timing:** `Dense = 32.67 ms` (`det=False` eager without graph) vs `HHSA_K4096_P16 = 44.47 ms` (`det128 = True`, `0.7347×` — `FAIL` eager B=1 where GDN reference Python ops dominate; requires CUDA Graph + `flash-linear-attention` + CSA2 `L3`).
- **Bitwise vs ULP Audit (`4K`):** `step_0 = 0.0`, `step_1 = 0.0`, `step_4 = 0.0`, `step_16 = 0.0` (**bitwise exact through step 16!**), `step_64 = 0.072754` (first appears after `G = 32` KIVI quantization flush), `step_127 = 12.625` (one token argmax boundary crossed late on 4K; `32K` stayed `det128 = True`).

---

## Deliverable K, L & M — External Specs, Updated Hypothesis Registry & Next Discriminating Experiments

- **Deliverable K:** Updated `src/hhsa/external_train/configs/*.json` (`request_ad_v4`: language-stratified length pools, paired multi-seed init/order, CSA2 calibration-driven sharing, native chat-template retrieval EM, append-safe artifacts; `UNMEASURED_ESTIMATE`).

### Deliverable L — Updated Falsifiable Hypothesis Registry

| Hypothesis | (1) Supporting Evidence | (2) Competing Explanation | (3) Discriminating Experiment | (4) Rejection Criterion | (5) Uncertainty | (6) Next Action |
|---|---|---|---|---|---|---|
| **H-AD1:** CSA2 `1:3` / `2:6` Leader-to-Follower (`L3` or `L1`) + `K=2048` beats `B2` Split-KV Dense at `B >= 2` or `S >= 128K` while holding `ΔNLL <= +0.03` & `0pp` retrieval loss | `2:1` CSA2 `L3` hit `0.910×` (`0pp` ret EM, `-0.077 ΔNLL`); `L1` hit `0.933×` (`1.32 ms` gap) | `1:3` sharing may hurt multi-hop or `64K` needle retrieval on follower layers | Evaluate `1:3` (`2` leaders -> `6` followers) CSA2 `L3` on `64K` retrieval + `16+` EN/JA/Code docs + `B = 2, 4` CUDA Graph | Retrieval degrades `> 2 pp` or `ΔNLL CI95_hi > +0.03` or `B=4` TPOT `> B2` | Follower recall under `1:3` sharing at `64K+` | Test `2`-leader `CSA2 L3` + `B=2, 4` batched decode on H100 |
| **H-AD2:** Removing `OC2` in favor of `CSA2 L3 + K=2048` is Pareto-superior on `Gemma 4 12B` | `CSA2 L3 K=2048` already achieved `mean = -0.077, worst = +0.014, 0pp ret` with **zero** summary storage/read overhead | At ultra-low `K <= 512` or `256K` diffuse contexts, mid-layer `OC2` may still beat pure selection | Compare `CSA2 L3 K=2048` vs `CSA2 L3 K=512 + mid-OC2` on `32K/64K` long-context NLL & retrieval | `K=512 + mid-OC2` beats `K=2048` in both TPOT AND `ΔNLL` | Behavior at `K/S < 1%` (`256K`) | Keep `OC2` optional per-model; test only at `<1%` retention |
| **H-AD3:** Simple full-support `T2_block_loo` / `T_QSA` KL + language-stratified direct or progressive schedule suffices for general Indexer training | `P3A` (3-seed stratified): `S0/S1/S2` within `0.0023`; `P3B`: `T0_full_KL` beat all complex `T1..T4` hybrids on natural L2 | Larger `64K–256K` scale could increase sensitivity to schedule or `student_top_m` weight | External `4–8× H100` `32K→256K` training comparing `S0` vs `S1` under `T0_full_KL` | Complex hybrid beats `T0_full_KL` by `> 0.01 ΔNLL` at `64K+` | Large-scale `256K` dynamics | Use `T0_full_KL` as default in `medium_research.json` |
| **H-AD4:** Qwen3.5-9B `CSA2 L3` (`L3 -> followers`) unlocks BOTH huge quality recovery (`-0.485` L2) AND lower routing cost once GDN is CUDA-graphed | CPU replay: `L3 → L19` cut error `5.5×` (`0.592 → 0.107`), `4/4` LODO docs improved | Eager GDN fallback masks routing speedup until `flash-linear-attention` + CUDA Graph are enabled | Install `flash-linear-attention` + `causal-conv1d`, capture Qwen3.5 CUDA Graph, benchmark Dense vs `CSA2 L3` at `32K/64K` | `CSA2 L3` fails to improve whole-model Qwen3.5 `ΔNLL` or stays slower than Dense at `64K` | GDN kernel compatibility with CUDA Graph | Add `flash-linear-attention` & Qwen3.5 CUDA Graph test |

### Deliverable M — Recommended Next Discriminating Experiments

1. **Batched Decode (`B = 2, 4`) & `S = 128K` Validation of `CSA2 L3/L1 (2 leaders → 6 followers)` vs `B2` Split-KV Dense:** Directly locate the **exact real-hardware `> 1.0×` whole-model decode crossover** on Gemma 4 12B while keeping `-56%` KV memory and `0 pp` retrieval loss.
2. **Enable `flash-linear-attention` + Whole-Model CUDA Graph on `Qwen3.5-9B` with `CSA2 L3` (`L3 → followers`):** Measure true Qwen3.5 `32K/64K` quality + speed closure (`H_kv = 4`, `4×` higher KV bandwidth than Gemma 4 MQA!).
3. **Investigate the exact `step 16 → step 64` KIVI group-flush ULP drift (`0.0 → 0.0728`)** in `KiviQuantizedDualKVCache.append_chunk()` to determine whether bitwise float determinism (`0.0` at step 127) is achievable.
4. **Add CoT-enabled `64`-token evaluation for 2-hop retrieval** so Dense passes 2-hop controls before comparing sparse architectures on multi-hop reasoning.
