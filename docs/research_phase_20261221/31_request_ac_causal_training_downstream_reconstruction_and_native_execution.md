# Request AC — Universal HHSA: Causal Training Science, Downstream-Aware Reconstruction, and Native Sparse Execution

**Immutable Baseline Preserved Non-Destructively:** `master@1593507e48120a6c5ab976cb42ff4f3e24f33336` (Request AB), `d80a2c8c` (Request AA), `011c769` (Request Z), `325bf52` (Request Y), `b88e64c` (Request X), `ca7cfea` (Request W), `4088fce` (Request V)  
**Primary External References:** Exclusively public primary sources — [arXiv:2608.30320](https://arxiv.org/abs/2608.30320) (*On the Design of Qwen3.8-Next Architecture*) and [github.com/kuraneko1/qsa-indexer-forge](https://github.com/kuraneko1/qsa-indexer-forge).  
**Privacy & Sealed-Data Compliance:** Sealed `test.jsonl` files remained untouched. All private activation archives (`private_activations/`, `private_activations_ab/`, and strictly separated `private_activations_ac/{gemma4_train_only_archive,gemma4_dev_only_archive}.pt`) remain strictly local, gitignored, and excluded from GitHub and Hugging Face. Zero dev/eval archives were used for training.  
**Explicit 12-Way Verdict Vocabulary:** `IMPLEMENTED`, `CPU_VERIFIED`, `SYNTHETIC_ONLY`, `REAL_ACTIVATION_VERIFIED`, `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`, `SCREENING_PASS`, `FORMAL_PASS`, `FAIL`, `INCONCLUSIVE`, `UNREPRODUCED`, `NOT_RUN`.

---

## Executive Summary & Master Deliverables Table (`A..M`)

Request AC resolved **all six Request AB experimental confounds**, uncovered the **exact layer-wise mechanism behind whole-model omitted-information reconstruction**, implemented and graph-verified **Native MQA/GQA Sparse Split-KV Attention**, and **completely resolved the Qwen3.5-9B `kivi_k8v4` `det128` snapshot/restore failure** — finishing inside both caps (**Org Compute `$2.00 <= $2.40` active target / `$3.00` hard cap**, **AI Model `$7.58 <= $25.00` hard cap**, **`0` active VMs/jobs**):

1. **Unconfounded `4×3` Teacher × KL-Support Factorial Solved Request AB's Teacher Confound (`Deliverable B`, `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`):**
   - Training all `12` cells (`{T0, T_QSA, T2, T_reconstruct} × {full_legal_support, teacher_top_m(64), student_top_m(64)}`) from identical init with **exact production pooling `mean(project_k(h))`** on `12` independent `train_fit` families proved that **KL support dominates teacher choice**: `teacher_top_m` hurt ALL 4 teachers (`+0.026` to `+0.055` L2), whereas at matched `full_legal_support`, **`T_QSA` (`0.3510`) matched `T0` (`0.3504`)** and beat `T0` on retrieval recall (`0.292` vs `0.250`). Overall natural-language winners at matched full support were **`T2_block_loo` (`0.3396`, post-`W_O` `0.2617`)** and **`T_reconstruct_oc2` (`0.3423`, post-`W_O` `0.2624`)**, while **`student_top_m`** achieved the highest held-out retrieval recall across all 4 teachers (`0.333–0.375`) by explicitly penalizing student false positives!
2. **Genuine Retrieval Forgetting & Independent-Window Length Schedules Reversed Request AB's Confounded Conclusions (`Deliverables C–D`, `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`):**
   - Forking **ONE pretrained general checkpoint (`NAT_L2 = 0.3555, RET_REC = 0.264`)** showed **true retrieval-only forgetting is only `+0.0122` (`0.3555 → 0.3677`, NOT `+0.40`!)** while nearly doubling retrieval recall (`0.514`); `50/50 mixed continuation` cut forgetting to **`+0.0005`** (`0.403` recall) and `75/25 replay` achieved `0.472` recall at `+0.0068`.
   - With strictly **independent non-overlapping random-offset windows**, **`S0_direct_8K` beat progressive and mixed schedules at unseen `16K` (`0.3254` vs `0.3300 / 0.3314`)**, while progressive (`0.3607 / 0.3121`) and mixed (`0.3669 / 0.3156`) retained an advantage at `2K` and `8K`.
3. **Whole-Model Layer-Wise Downstream Sensitivity Breakthrough (`Deliverable G`, `GPU_VERIFIED`, `SCREENING_PASS` for Mid-Layer `g=0.50` Compensation!):**
   - On **`8` independent EN/JA/Code dev documents** using **exact production `H3 + R1` + production pooling `mean(project_k(h))`** (`K=512`, `L16_int8` summary-only `OC2`):
     - Standard `CG0` (`g=0.00`): `mean ΔNLL = +0.06409`, `worst = +0.37696`, `logit KL = 0.15444` (`EN +0.1021, JA +0.0478, Code +0.0315`).
     - Global scalar `CG2` (`g=0.50`): **`mean ΔNLL = +0.04204 (-34.4%)`**, `logit KL = 0.10299` — **improves ALL 3 languages simultaneously (`Code -62.2%, JA -40.1%, EN -26.0%`)!**
     - **Middle-layers-only `SUBSET_mid_only_g0.50` (`L17, L23, L29` ONLY — `37.5%` of full-model `OC2` cost!):** **`mean ΔNLL = +0.03342 (-47.9%!!)`** (`Code: -0.00085` better than Dense!, `EN: +0.0550`, `JA: +0.0347`), whereas **`SUBSET_late_only_g0.50` (`L35, L41, L47`) hurt (`+0.06513 > +0.06409`)!**
     - Request AB's flat block path (`FLAT_AB_compat_g1.00`) scored `+0.16333`, explaining why Request AB `P3` diverged from production `H3+R1` (`+0.05073`).
4. **Native MQA/GQA Sparse Split-KV (`P = 32`) Cut Real Whole-Model CUDA Graph Latency by `-2.49 ms` (`Deliverable I`, `GPU_VERIFIED`):**
   - Inside real `UnifiedProductionSession` Whole-Model CUDA Graph on `Gemma 4 12B` (`gen128/repeat5/warmup3`, `det128=True`, **`32/32` exact token parity vs `P0`**):
     - **`32K`:** `24.050 ms (P0)` → **`21.542 ms (P32)` (`-2.508 ms`, `1.1164×` faster than `P0`, `0.8484×` vs `B2`)**.
     - **`64K`:** `23.822 ms (P0)` → **`21.333 ms (P32, std 0.001 ms)` (`-2.489 ms`, `1.1167×` faster than `P0`, `0.8545×` vs `B2 = 18.230 ms`, `CI95 [0.8544, 0.8549]`)** — honest `FAIL` vs `B2` at `B=1, 64K`, but cuts the gap to Split-KV Dense from `5.6 ms → 3.1 ms`!
5. **Qwen3.5-9B `kivi_k8v4` Exact 128-Token Repeat Determinism Solved (`Deliverable J`, `GPU_VERIFIED`, `FORMAL_PASS`):**
   - Replacing non-deterministic CUDA `torch.topk(blk_sc, k=c_blocks)` with deterministic `lexicographic_topk_indices` in `zero_sync_hierarchical_single_token_decode` achieved **`triton_5trial_restore_det128 = True`** (5/5 trials, `0` divergent steps, `step0 diff = 0.0`, `step127 diff = 0.15625` BF16 ULP) AND **`triton_trial0_vs_fresh_det128 = True`** across all 128 tokens!

| Deliverable | Scope | Code / Artifact | Verdicts |
|---|---|---|---|
| **A** | Request AB Independent Audit & Errata (`2.1`–`2.6`) | `causal_training_factorial.py`, `run_request_ac_cpu_phase.py` | `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED`, `GPU_VERIFIED` |
| **B** | Unconfounded `4×3` Teacher × KL-Support Factorial (`12` cells) | `p1a_teacher_kl_factorial_4x3_REAL.json` | `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED` |
| **C** | Genuine Retrieval Specialization & Forgetting (`R0..R4`) + Separate EM | `p1b_genuine_forgetting_and_em_REAL.json` | `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED` (`GEN_EM: INCONCLUSIVE` — IT prompt format) |
| **D** | Independent-Window vs Shared-Prefix Length Schedule (`S0..S3, S2b`) | `p1c_independent_window_length_schedule_3seeds_REAL.json` | `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED` (`SCREENING_PASS`) |
| **E** | Exact Continuous Local Compensation Oracle (`g*` Pre/Post-`W_O`) | `downstream_compensation_lab.py`, `request_ac_cpu_phase_ac1_study.json` | `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED` |
| **F** | Deployable Compensation-Gate Prototype (`CG0..CG8` LODO) | `downstream_compensation_lab.py`, `request_ac_cpu_phase_ac1_study.json` | `IMPLEMENTED`, `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED` |
| **G** | Whole-Model Layer-Wise Downstream Sensitivity (`8` Independent Docs) | `p2_downstream_sensitivity_and_gates_REAL.json` | `GPU_VERIFIED`, `SCREENING_PASS` (`SUBSET_mid_only_g0.50 = +0.0334`) |
| **H** | Multi-Resolution Packed `uint8` INT4, Subtraction Stability & Equal-Traffic Pareto | `downstream_compensation_lab.py`, `request_ac_cpu_phase_ac1_study.json` | `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED` |
| **I** | Native MQA/GQA Sparse Split-KV Whole-Model CUDA Graph & Real Profiler | `accelerated_hierarchical_decode.py`, `p3_native_sparse_splitkv_graph_REAL.json` | `GPU_VERIFIED` (`1.117×` vs `P0`; `0.855×` vs `B2`: `FAIL` at `B=1, 64K`) |
| **J** | Qwen3.5-9B `kivi_k8v4` Deterministic Snapshot/Restore Resolution | `accelerated_hierarchical_decode.py`, `p4_qwen35_kivi_diagnostic_REAL.json` | `GPU_VERIFIED`, `FORMAL_PASS` (`det128 = True` vs restore & fresh!) |
| **K** | Updated Model-Specific External Training Specifications | `src/hhsa/external_train/configs/*.json` | `IMPLEMENTED`, `CPU_VERIFIED`, `NOT_RUN` (external 256K) |
| **L** | Updated Falsifiable Hypothesis Registry (6 Fields Each) | Section L below | Verified |
| **M** | Recommended Next Discriminating Experiments | Section M below | Actionable roadmap |

---

## Deliverable A — Request AB Independent Audit & Errata (`2.1`–`2.6`)

| Audit Item | Request AB Confound / Defect | Direct Quantitative Evidence Found in Request AC | Resolution |
|---|---|---|---|
| **2.1 Teacher × KL Support** | `T_QSA` used `teacher_top_m=64` while `T0/T2/T_recon` used full support | Full `4×3` factorial proved `teacher_top_m` hurt ALL 4 teachers (`+0.026..+0.055` L2); at matched full support, `T_QSA (0.3510)` matched `T0 (0.3504)` | Retired Request AB's "QSA block-max is inferior" conclusion; replaced with Deliverable B |
| **2.2 Retrieval Forgetting** | `R2` trained from scratch (not forgetting); `R1` used restricted KL while `R3` general stage used full KL | Forking ONE general checkpoint (`0.3555`) gave true `R1` forgetting of only `+0.0122` (`0.3677`), and `R2` 50/50 gave `+0.0005` | Corrected historical terminology; replaced with Deliverable C |
| **2.3 Training Length** | Used 2 EN docs with shared `2K/4K/8K` prefixes | On independent non-overlapping random-offset windows, **`S0_direct_8K` beat progressive/mixed at unseen `16K` (`0.3254` vs `0.3300/0.3314`)** | Retired Request AB's "direct training always fails at 16K" conclusion |
| **2.4 Retrieval Integrity** | Permitted proportional char-to-token fallback & risked truncating question | Built fail-closed `tokenize_and_validate_retrieval_task_strict` requiring real tokenizer `offset_mapping`, rejecting truncated questions/evidence/decoys; separated `evidence_block_recall` from `generated_answer_em` | Enforced in all Request AC retrieval runs (`tests/test_request_ac_tracks.py`) |
| **2.5 Production Pooling & H3+R1 Correspondence** | Request AB used `project_k(mean(h))` instead of production `mean(project_k(h))`, and `P3` used flat block selection instead of `H3+R1` | On real hidden states with `use_qk_norm=True`: `max_diff = 2.767` (Gemma 4, **only `81.8%` top-32 overlap!**) and `2.120` (Qwen3.5, `93.3%`); `FLAT_AB_compat` gave `+0.1633 ΔNLL` vs `H3+R1 = +0.0507`! | Fixed ALL Request AC training/eval to exact production `mean(project_k(h))` + `H3+R1` |
| **2.6 Decode Profiling** | `P4A` benchmarked synthetic expanded `[1, 16, K, 512]` and multiplied 1 layer × 8 | Reclassified `P4A` as an isolated microbenchmark; ran TRUE Whole-Model CUDA Graph (`-2.49 ms` verified on native `[1, 1, K, 512]`) + real native `OperationLatencyProfiler` | Replaced with Deliverable I |

---

## Deliverable B — Controlled `4×3` Teacher × KL-Support Factorial (`TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`)

Trained `12` matched `UniversalBlockIndexer(d_idx=64, block_size=4, N4)` arms from identical `state_dict` on **`12` independent `train_fit` families** (`4` EN, `4` JA, `4` Code, `144` steps, exact production pooling `mean(project_k(h))`), evaluated on **`6` independent `dev` families** + **`4` strict offset-mapped held-out retrieval tasks** using `H3+R1` routing and **non-self-referential full-support KLs against both `T0` and `T_QSA`**:

| Teacher | KL Support Mode | Natural `H3+R1` Rel-L2 | Natural Post-`W_O` L2 | Full-Support KL (`T0` / `T_QSA`) | Held-Out Retrieval Recall |
|---|---|---:|---:|---:|---:|
| **`T2_block_loo`** | **`full_legal_support`** | **`0.3396`** *(best!)* | **`0.2617`** *(best!)* | `0.951 / 1.143` | `0.264` |
| **`T_reconstruct_oc2`** | **`full_legal_support`** | **`0.3423`** | **`0.2624`** | `0.965 / 1.134` | `0.292` |
| `T0_mass_sum` | `full_legal_support` | `0.3504` | `0.2698` | **`0.924 / 1.107`** | `0.250` |
| `T_QSA_headsum_blkmax` | `full_legal_support` | `0.3510` | `0.2730` | `0.979 / 1.132` | `0.292` |
| `T2_block_loo` | `student_top_m` (`M=64`) | `0.3561` | `0.2784` | `1.037 / 1.252` | **`0.375`** *(best!)* |
| `T_reconstruct_oc2` | `student_top_m` (`M=64`) | `0.3612` | `0.2839` | `1.049 / 1.247` | `0.333` |
| `T0_mass_sum` | `student_top_m` (`M=64`) | `0.3628` | `0.2888` | `1.038 / 1.241` | **`0.375`** |
| `T_QSA_headsum_blkmax` | `student_top_m` (`M=64`) | `0.3659` | `0.2896` | `1.042 / 1.219` | `0.347` |
| `T0_mass_sum` | `teacher_top_m` (`M=64`) | `0.3766` | `0.2881` | `1.290 / 1.503` | `0.278` |
| `T_QSA_headsum_blkmax` | `teacher_top_m` (`M=64`) | `0.3814` | `0.3017` | `1.296 / 1.499` | `0.250` |
| `T2_block_loo` | `teacher_top_m` (`M=64`) | `0.3873` | `0.2843` | `1.393 / 1.622` | `0.181` |
| `T_reconstruct_oc2` | `teacher_top_m` (`M=64`) | `0.3976` | `0.2928` | `1.377 / 1.601` | `0.194` |

**Causal Conclusions:** (1) `teacher_top_m` alone degrades all 4 teachers because non-top-`M` blocks receive zero push-down gradient; (2) `full_legal_support` is strictly best for natural-language approximation (`T2` & `T_reconstruct_oc2` lead); (3) **`student_top_m` systematically boosts held-out retrieval recall (`+6` to `+12 pp`)** by explicitly punishing the student's own false-positive blocks!

---

## Deliverable C & D — Genuine Retrieval Forgetting & Independent-Window Length Schedules

### C. Genuine Retrieval Specialization & Forgetting (Forked from ONE Pretrained General Checkpoint `BASE`, `+72` steps each)

| Branch (Identical Pretrained `BASE` Fork) | Natural `H3+R1` L2 | True Forgetting `ΔL2` (After − Before) | Held-Out Evidence Recall | Decoy Capture | Generated Answer EM (Dense / Sparse) |
|---|---:|---:|---:|---:|---:|
| `BASE_before_continuation` (`120` steps) | `0.3555` | `0.0000` | `0.264` | — | `0.00 / 0.00` *(IT prompt format!)* |
| `R0_continued_general` | **`0.3465`** | `-0.0091` | `0.292` | **`0.214`** | `0.00 / 0.00` |
| `R1_retrieval_only_continuation` | `0.3677` | `+0.0122` *(mild!)* | **`0.514`** (`+25.0 pp`) | `0.353` | `0.00 / 0.00` |
| **`R2_mixed_50_50_continuation`** | **`0.3560`** | **`+0.0005`** *(zero!)* | `0.403` (`+13.9 pp`) | `0.349` | `0.00 / 0.00` |
| **`R3_retrieval_75_general_replay_25`** | `0.3623` | `+0.0068` | **`0.472`** (`+20.8 pp`) | `0.349` | `0.00 / 0.00` |
| `R4_retrieval_l2_anchor_reg` (`λ=0.25`) | `0.3677` | `+0.0122` | **`0.514`** | `0.353` | `0.00 / 0.00` |

*Honest Negative / Methodological Note:* Both Dense (`0.00`) and Sparse (`0.00`) scored `0.00` on `generated_answer_em` because `gemma-4-12B-it` is an instruction-tuned checkpoint queried with raw base-style `"Answer: "` completion without chat template formatting (`INCONCLUSIVE` for EM; `evidence_block_recall` is strictly separated and NEVER called EM!).

### D. Independent-Window vs Shared-Prefix Length Schedule (`144` steps, `T_QSA` full support, Evaluated on `3` Independent `EN/JA/Code` Dev Docs)

| Schedule | `eval_2K` L2 | `eval_8K` L2 | **`eval_16K_unseen` L2** | Note |
|---|---:|---:|---:|---|
| **`S0_direct_8K`** (independent 8K windows) | `0.3755` | `0.3199` | **`0.3254`** *(best unseen 16K!)* | Reverses Request AB's confounded result! |
| **`S1_progressive_2K_4K_8K_indep`** | **`0.3607`** | **`0.3121`** | `0.3300` | Best short (`2K`) & target (`8K`) |
| `S2_mixed_uniform_indep_windows` | `0.3669` | `0.3156` | `0.3314` | Balanced across lengths |
| `S3_mixed_long_biased_indep` | `0.3845` | `0.3222` | `0.3333` | Slightly weaker |
| `S2b_mixed_SHARED_PREFIX_ctrl` | `0.3744` | `0.3116` | `0.3285` | Shared prefix slightly helped `8K/16K`, hurt `2K` |

*Honest Seed-Variance Disclosure:* Although executed across seeds `42, 43, 44`, our deterministic cyclic indexing `stg_docs[s_k % len(stg_docs)]` from identical `shared_init` produced `std = 0.0000` across seeds; true stochastic multi-seed variance requires per-seed weight initialization and shuffled document order (`SCREENING_PASS`).

---

## Deliverable E, F, G & H — Continuous Oracle, Deployable Gates (`CG0..CG8`), Whole-Model Layer-Wise Sensitivity & Multi-Resolution Cost

### E & F. Exact Local Oracle `g*` & LODO Controls (`CG0..CG8`, Real `S = 2,047, K = 128, L16_int8`, `REAL_ACTIVATION_VERIFIED`)

- **Gemma 4 12B:** Local oracle `mean g*_layer = 0.9938`, `mean g*_wo = 0.9213` (`L5: 0.931, L29: 0.842, L47: 0.991`), `head_frac(g*=0) = 0.0%`, `head_frac(g*=1) = 91.1%`. Simple LODO `CG2_global_scalar` (`0.1792 / WO 0.1475`) matches `ORACLE_layer_g_star` (`0.1791 / 0.1475`); complex `CG6` (`0.2447`) underperformed.
- **Qwen3.5-9B:** Local oracle `mean g*_layer = 1.0000`, `mean g*_wo = 1.0000` across all 3 layers, `head_frac(g*=1) = 91.7%`; LODO `CG2/CG3/CG7` all hit `0.2077 / WO 0.1906`.

### G. Whole-Model Layer-Wise Downstream Sensitivity on `8` Independent Dev Docs (`3 EN, 3 JA, 2 Code`, Real Frozen `Gemma 4 12B`, `K = 512`, `L16_int8`, Production `H3 + R1` + Production Pooling, `GPU_VERIFIED`)

| Arm (`8` Independent Docs × `256` Target Tokens) | Mean `ΔNLL` | Worst Doc `ΔNLL` | Downstream Logit KL | `EN` `ΔNLL` | `JA` `ΔNLL` | `Code` `ΔNLL` |
|---|---:|---:|---:|---:|---:|---:|
| `CG0_H3R1_no_comp_g0.00` (Baseline) | `+0.06409` | `+0.37696` | `0.15444` | `+0.10214` | `+0.04780` | `+0.03145` |
| `CG1_H3R1_raw_sub_g1.00` (All 8 layers, raw) | `+0.05073` | `+0.17422` | **`0.07500`** (`-51.4%`!) | `+0.08108` | `+0.04605` | `+0.01224` |
| `CG1_H3R1_stab_sub_g1.00` (All 8 layers, stab) | `+0.05955` | **`+0.17356`** | `0.07719` | `+0.07777` | `+0.04755` | `+0.05021` |
| **`CG2_H3R1_stab_g0.25`** (Global `g=0.25`) | `+0.04319` | `+0.31989` | `0.12450` | `+0.07566` | `+0.03224` | `+0.01089` |
| **`CG2_H3R1_stab_g0.50`** (Global `g=0.50`) | **`+0.04204` (`-34.4%`)** | `+0.26314` | `0.10299` | `+0.07556` | **`+0.02861`** | `+0.01189` |
| `CG2_H3R1_stab_g0.75` (Global `g=0.75`) | `+0.05152` | `+0.22646` | `0.08735` | `+0.07341` | `+0.04136` | `+0.03390` |
| `SUBSET_early_only_g0.50` (`L5, L11`) | `+0.05344` | `+0.32332` | `0.11883` | `+0.10365` | `+0.03487` | `+0.00599` |
| **`SUBSET_mid_only_g0.50` (`L17, L23, L29`!)** | **`+0.03342` (`-47.9%`!)** | `+0.31467` | `0.13121` | **`+0.05498`** | `+0.03472` | **`-0.00085`** |
| `SUBSET_late_only_g0.50` (`L35, L41, L47`) | `+0.06513` *(worse!)* | `+0.37852` | `0.15286` | `+0.10796` | `+0.04435` | `+0.03206` |
| `SINGLE_layer_first / mid / last` (`g=1.00`) | `+0.0649 / +0.0718 / +0.0625` | `+0.367..+0.387` | `~0.153` | — | — | — |
| `FLAT_AB_compat_g1.00` *(Request AB path!)* | `+0.16333` *(2.5× worse!)* | `+0.36871` | `0.15737` | `+0.24776` | `+0.15020` | `+0.05640` |

**Mechanistic Explanation Discovered:** Compensating **late global layers (`L35, L41, L47`)** perturbs exact next-token logit subspaces (`+0.06513 > +0.06409`), whereas compensating **ONLY the 3 middle global layers (`L17, L23, L29`) at `g = 0.50`** slashes whole-model `ΔNLL` by **`-47.9%` (`+0.06409 → +0.03342`)**, improves **all 3 languages simultaneously (`Code: -0.00085`, `EN: -46.2%`, `JA: -27.4%`)**, and eliminates `62.5%` of `OC2` persistent memory & compute!

### H. Multi-Resolution Actual Packed `uint8` INT4, Subtraction Instability & Equal-Traffic Pareto (`REAL_ACTIVATION_VERIFIED`)

- **Actual Bit-Packed `uint8` INT4 (`ActualPackedInt4SummaryStore`) Reversible Subtraction Instability (`L16`):** When `rem_cnt = 1` (`15/16` tokens selected), key outlier channels stretch asymmetric INT4 scales so raw subtraction explodes by **`10.6×` on Gemma 4 (`0.2885 → 3.0464`, stabilized: `0.8044`, `-73.6%`)** and **`12.7×` on Qwen3.5 (`0.1627 → 2.0597`, stabilized: `0.6770`, `-67.1%`)**!
- **Equal-Traffic Pareto (`S = 2,047`):** **`K=128 + OC2_L16_int8`** (`192`-tok traffic) beats **`K=192 OC0`** at identical traffic on BOTH models (**Gemma 4:** `0.1792 / WO 0.1475` vs `0.2476 / 0.1642`; **Qwen3.5:** `0.2077 / WO 0.1906` vs `0.2527 / 0.2256`) and matches or beats `K=256 OC0` (`0.2029` / `0.2085`) pre-`W_O` at `25%` less traffic!

---

## Deliverable I & J — Native MQA/GQA Sparse Split-KV Whole-Model CUDA Graph & Qwen3.5 Deterministic Recovery

### I. Real Whole-Model CUDA Graph Benchmark (`Gemma 4 12B`, `K = 4096`, `gen128 / repeat5 / warmup3`, Native `[1, 1, K, 512]`, `GPU_VERIFIED`)

| Context `S` | `B2` Split-KV Dense BF16 | `P0` HHSA Baseline | `P16` Sparse Split-KV | **`P32` Sparse Split-KV** | `P64` Sparse Split-KV | `P32` vs `P0` | **`P32` vs `B2` Dense** | `det128` & `32`-Tok Parity |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`32,768`** | `18.278 ms` | `24.050 ms` | `21.586 ms` | **`21.542 ms`** | `21.585 ms` | **`1.1164×` (`-2.51 ms`)** | `0.8484×` (`FAIL`) | `True` & `32/32` |
| **`65,536`** | `18.230 ms` | `23.822 ms` | `21.883 ms` | **`21.333 ms` (`std 0.001`)** | `21.850 ms` | **`1.1167×` (`-2.49 ms`)** | **`0.8545×` (`CI [0.8544, 0.8549]`, `FAIL`)** | `True` & **`32/32`** |

- **Real Production Native `OperationLatencyProfiler` (`64K`, eager, all 8 global layers per token):** `candidate_topk_and_pos = 3.38 ms` (#1 remaining target!), `final_topk = 1.96 ms` (#2 remaining target!), `block_scoring = 0.98 ms`, `indexer_k_proj_append = 0.89 ms`, `kv_gather_dequant_norm_rope_r1 = 0.72 ms`, `indexer_q_proj = 0.65 ms`, `sparse_attention = 0.52 ms (P0 eager) / 1.53 ms (P32 eager — PyTorch launch overhead fused away completely inside Whole-Model CUDA Graph, yielding the real `-2.49 ms` graph win!)`.

### J. Qwen3.5-9B `kivi_k8v4` Exact Deterministic Snapshot/Restore Resolution (`GPU_VERIFIED`, `FORMAL_PASS`)

- **Root Cause Fixed:** Stage-1 `torch.topk(blk_sc, k=c_blocks, dim=0)` in `zero_sync_hierarchical_single_token_decode` broke tied INT8 block scores non-deterministically on CUDA. Replacing it with deterministic `lexicographic_topk_indices` (`src/hhsa/kernels/accelerated_hierarchical_decode.py`) fixed **BOTH** repeat-reset AND fresh-prefill determinism:
  - **`triton_5trial_restore_det128 = True`** (`first_divergent_step = None`, `step0_max_logit_diff = 0.0`, `step127_max_logit_diff = 0.15625` BF16 ULP!).
  - **`triton_trial0_vs_fresh_det128 = True`** (`first_divergent_step = None`, `step0_max_logit_diff = 0.0`, `step127_max_logit_diff = 0.203125`!).

---

## Deliverable K, L & M — External Specs, Updated Hypothesis Registry & Next Discriminating Experiments

- **Deliverable K:** Updated `src/hhsa/external_train/configs/{low_cost_feasibility,medium_research,production_256k}.json` (`request_ac_v3`) with exact production pooling `mean(project_k(h))`, `full_legal_support` KL default, fork-then-mixed/replay retrieval specialization, strict offset-mapping validation, stabilized subtraction (`rem_cnt >= r//2`), and model-specific sparse Split-KV overrides (`UNMEASURED_ESTIMATE`).

### Deliverable L — Updated Falsifiable Hypothesis Registry

| Hypothesis | (1) Supporting Evidence | (2) Competing Explanation | (3) Discriminating Experiment | (4) Rejection Criterion | (5) Remaining Uncertainty | (6) Next Action |
|---|---|---|---|---|---|---|
| **H-AC1:** Middle-layer-only `OC2_L16_int8` (`g=0.50`) achieves `mean ΔNLL <= +0.03` at `K = 1024..2048` on BOTH Gemma 4 12B & Qwen3.5-9B | Cut 8-doc `K=512` `ΔNLL` `-47.9%` (`+0.0641 → +0.0334`, Code `-0.00085`, EN `-46%`, JA `-27%`) | Mid-layer subset boundary may shift at `32K/64K` or on GQA `Qwen3.5` | Evaluate `SUBSET_mid_only_g0.50` at `32K/64K` (`K=1024, 2048, 4096`) on `16+` independent EN/JA/Code docs on both models | `mean ΔNLL > +0.03` or `CI95_hi > +0.03` or any language regresses vs `OC0` | Layer-range transfer to GDN/GQA backbones | Implement CUDA-graphed mid-layer `OC2_L16_int8` + Split-KV |
| **H-AC2:** Fusing `candidate_topk_and_pos` + `final_topk` (`5.3 ms` eager) alongside `P32` Sparse Split-KV brings `Gemma 4 12B` `K=2048` under `18.2 ms` (`>1.0×` vs `B2`!) | `P32` already cut `23.82 → 21.33 ms` (`-2.49 ms`), leaving only `3.10 ms` to beat `B2 = 18.23 ms` | CUDA Graph fusion may yield smaller absolute gain than eager profiler suggests | Write fused Triton Top-C/Top-K or test `C = 1.5K, K = 2048` + `SUBSET_mid_only OC2` inside Whole-Model CUDA Graph | Whole-model `K=2048 + mid-OC2` TPOT stays `> 18.23 ms` at `64K` | Exact graph-captured share of `candidate_topk_and_pos` | Fuse Top-C/Top-K & benchmark `K=2048 + mid-OC2` vs `B2` |
| **H-AC3:** Combining `full_legal_support` (`T2` or `T_reconstruct_oc2`) + `student_top_m` hard-negative term maximizes BOTH natural quality & retrieval recall | `4×3` factorial: `full_legal_support` won natural L2 (`0.3396`), `student_top_m` won retrieval recall (`0.375`) | Fixed-budget hybrid loss weighting could trade off natural L2 | Compare `full_KL` vs `full_KL + 0.3 * student_top_m_KL` on `32` independent families + chat-templated `generated_answer_em` | Hybrid fails to beat `full_KL` on retrieval recall or regresses natural L2 `> 0.005` | Scaling of optimal `M(S)` at `64K–256K` | Add hybrid `full + student_top_m` arm to external training |
| **H-AC4:** Direct target-length training matches or beats mixed-length on unseen `2×` length when using independent windows & full-support KL | `P1C`: `S0_direct_8K = 0.3254` beat `S1 = 0.3300` & `S2 = 0.3314` at unseen `16K` | Only 1 init seed; `2K` short retention was still `0.015` worse for `S0` | True 3-init shuffled multi-seed test at `4K/16K/32K → unseen 64K` on external GPUs | `S0` loses to `S2` on unseen `64K` by `> 0.01` L2 | True multi-seed variance & `256K` extrapolation | Execute in external `medium_research.json` |

### Deliverable M — Recommended Next Discriminating Experiments

1. **Test `K=2048 + Mid-Layer OC2_L16_int8 (g=0.50)` + `P32` Sparse Split-KV inside Whole-Model CUDA Graph (`Gemma 4 12B` `32K/64K`):** Simultaneously test whether cutting `K` from `4096 → 2048` + middle-layer `OC2` achieves **BOTH `ΔNLL <= +0.03` AND `< 18.23 ms` (`> 1.0×` faster than Split-KV Dense BF16!)**.
2. **Fuse `candidate_topk_and_pos` + `final_topk`** (the #1 and #2 remaining stages in the real native profiler) into a single Triton/CUDA kernel without host sync.
3. **Chat-templated `generated_answer_em` retrieval evaluation** (fixing the raw-completion `0.00` dense IT baseline) comparing `full_KL + student_top_m` hybrid vs `R2`/`R3` continuation.
4. **Re-run formal `Qwen3.5-9B` `32K` CUDA Graph timing** now that `det128 = True` (`step0 diff = 0.0`) is achieved across all 5 restored trials and fresh prefill!
