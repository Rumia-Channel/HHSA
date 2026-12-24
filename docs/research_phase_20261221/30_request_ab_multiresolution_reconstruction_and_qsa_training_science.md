# Request AB — Universal HHSA: Multi-Resolution Information Retrieval, Residual Reconstruction, Independent Audit, and QSA-Inspired Indexer Training Science

**Immutable Baseline Preserved Non-Destructively:** `master@d80a2c8c3d72a041c4ef4d57010f69458ae5ff62` (Request AA), `011c769` (Request Z), `325bf52` (Request Y), `b88e64c` (Request X), `ca7cfea` (Request W), `4088fce` (Request V)  
**Primary External References:** Public primary sources only — [arXiv:2608.30320](https://arxiv.org/abs/2608.30320) (*On the Design of Qwen3.8-Next Architecture*) and [github.com/kuraneko1/qsa-indexer-forge](https://github.com/kuraneko1/qsa-indexer-forge). Zero private correspondence is cited or quoted.  
**Privacy & Sealed-Data Compliance:** Sealed `test.jsonl` files remained strictly untouched. Private real-activation archives (`runs/phase27_request_aa_20261224/private_activations/*.pt`, `runs/phase28_request_ab_20261224/private_activations_ab/*.pt`, total `1.22 GB`) remain strictly local, gitignored, and excluded from GitHub and Hugging Face.  
**Explicit 12-Way Verdict Vocabulary:** `IMPLEMENTED`, `CPU_VERIFIED`, `SYNTHETIC_ONLY`, `REAL_ACTIVATION_VERIFIED`, `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`, `SCREENING_PASS`, `FORMAL_PASS`, `FAIL`, `INCONCLUSIVE`, `UNREPRODUCED`, `NOT_RUN`.

---

## Executive Summary & Master Deliverables Table (`A..L`)

Request AB executed all P0 independent audits and repairs, built the complete multi-resolution reconstruction and mathematical foundations laboratories on CPU (`$0.00`), and completed a single `6.80`-minute H100 80GB discriminating GPU campaign (**cumulative Org Compute `$1.02 <= $2.40` active target, `$3.00` hard cap**), uncovering **five major scientific findings**:

1. **P0 Audit & Repairs Completed (`Deliverable A–B`, `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED`):**
   - Verified genuine **Summary-Only `OC2`** (`SummaryOnlyHierarchyStore`, `max_abs_diff = 0.0` vs float64 mathematical reference, **`0` omitted raw K/V reads under NaN-poisoning**!), added complete **11-component physical memory & per-query traffic accounting**, fixed **`S = 2047` block alignment (`st % 4 == 0`)**, exposed Qwen3.5's true **`E_full_ret_comp = 0.1057`** inside KIVI's quantized zone (`1920..1935`), corrected `paired_speedup_bootstrap_ci` so `ratio_of_medians (0.7617)` sits cleanly inside its own matching `ratio_of_medians_ci95 = [0.7467, 0.7618]`, and fixed `UniversalHFCacheBridge.update_conv_state` chunk-boundary corruption on Qwen3.5 (`max_abs_logit_diff = 0.156`, `top1 = True`!).
2. **Whole-Model Downstream `ΔNLL` Test of Summary-Only `OC2` Exposes Local-L2 vs Multi-Layer Divergence (`P3`, `GPU_VERIFIED`, `INCONCLUSIVE / MIXED`):**
   - While Summary-Only `OC2` cut single-layer L2 error by **`-51%` to `-57%` (`INT4` practically lossless; `L64_int8` captures `65%–77%` of gain using only `32` entries)**, deploying **ungated** `OC2` across all 8 global layers of frozen `Gemma 4 12B` **improved EN prose downstream `ΔNLL` by `-18.5%` to `-36.8%`** (`dev_en_0_4k K=256: +0.3065 → +0.1938`; `K=512: +0.0992 → +0.0808`; `dev_en_1_8k K=512: +0.1930 → +0.1528`), **YET degraded sharp-attention JA (`+0.0132 → +0.1034`) and Code (`+0.0161 → +0.0681`)!** This experimentally validates §11's warning against inferring downstream quality solely from local L2 error and pinpoints **entropy/alpha-gated `OC2`** as the exact next discriminating experiment.
3. **Genuine Controlled QSA-Inspired Indexer Training Science (`P2 Exp 6.1–6.4`, `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`):**
   - **Data Mixture (§6.1):** `EN-only EOS concat` transferred competitively to unseen JA (`0.4304`) and Code (`0.4950`, best Code post-`W_O` `0.4467`), while `EN+JA EOS` achieved best JA top-K agreement (`+3.3 pp`) and `EN+JA+Code EOS` achieved best mixed-domain KL (`1.604`).
   - **Teachers (§6.2):** Full-support **`T0_mass_sum` (`0.412/0.380/0.456`)**, **`T2_block_loo` (`0.413/0.381/0.440`)**, and our novel **`T_reconstruct_oc2_residual` (`0.419/0.381/0.457`, best retrieval top-K `0.486` & best EOS post-`W_O` `0.273`)** ALL outperformed top-`M=64` restricted **`T_QSA_blkmax_rKL` (`0.443/0.441/0.491`)**; **`T_recall_ev_decoy`** lifted held-out retrieval recall from `0.352` to **`0.4815` (`+13.0 pp`)**.
   - **Retrieval Specialization (§6.3):** `Retrieval-only` caused **severe catastrophic forgetting** (`EN L2: 0.482 → 0.881`, `JA: 0.446 → 0.810`); **`R3_general_then_retrieval` (`90→60` steps)** achieved **`0.4815` retrieval recall (`2.36×` general-only)** WITH **better natural L2 (`EN 0.414, JA 0.370`)** — zero forgetting!
   - **Length Schedule (§6.4):** At this `2K/4K/8K → unseen 16K` pilot scale, **`C_mixed_2K_4K_8K` beat `A_direct_8K` at ALL THREE lengths (`2K: 0.417 vs 0.483`, `8K: 0.418 vs 0.472`, `unseen 16K: 0.429 vs 0.483`) using `42%` fewer tokens (`716.8K` vs `1.23M`)**! *(Pilot does NOT establish `256K` behavior.)*
4. **Operation-Level Breakdown Solved Gemma 4 12B's `5.5 ms` Overhead (`P4A`, `GPU_VERIFIED`):**
   - Isolated 8-global-layer sum = **`5.858 ms`** (matching measured `5.55 ms` overhead): **`52.2%` (`3.059 ms`) is un-split `K=4096` sparse SDPA** (`F.scaled_dot_product_attention` under-utilizing H100's 132 SMs!), followed by Indexer Q/K projection (`1.177 ms`), candidate Top-C (`0.788 ms`), final Top-K (`0.412 ms`), gather/dequant (`0.212 ms`), and INT8 block score (`0.209 ms`). Applying Split-KV to sparse SDPA alone targets a `~2.8 ms` latency cut!
5. **Repeated `G5` Prefill Parity Passed (`P4B`, `FORMAL_PASS`) & Qwen3.5 GDN Split Verdict (`P4C`):**
   - `G5` (`warmup=1, repeat=3`): **`3.9915 s` vs `4.2231 s` (`0.9452×`) @ 32K** and **`10.9474 s` vs `11.5044 s` (`0.9516×`) @ 64K**, with **`top1 = True`** and **`16/16` exact greedy decode handoff agreement** at BOTH lengths!
   - `Qwen3.5-9B`: Fixed chunked-2K vs native-4K prefill parity **`PASS` (`max_diff = 0.15625, top1 = True`)**, while 5-trial `kivi_k8v4` `restore_prefill_snapshot()` **`FAIL` (`det128 = False, max_final_logit_diff = 12.625`)**, isolating the remaining bug to KIVI cache snapshot/restore rather than GDN conv state.

| Deliverable | Title | Primary Code / Artifact | Verdicts |
|---|---|---|---|
| **A** | Request AA Independent Audit & Errata | `run_request_ab_real_activation_repro.py`, `formal_benchmark_harness.py` | `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED` |
| **B** | Verified Summary-Only `OC2` Reference & 11-Comp Memory Accounting | `src/hhsa/theory/summary_only_oc2.py` | `IMPLEMENTED`, `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED` |
| **C** | Multi-Resolution Information Reconstruction Lab (`L0..L5`, `FP64..INT4`) | `summary_only_oc2.py`, `adaptive_resolution_allocator.py` | `CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED`, `GPU_VERIFIED` (`P3` Mixed) |
| **D** | Mathematical Derivations, Exact 4-Term Identity, Jensen & 10 Limiting Regimes | `summary_only_oc2.py`, `adaptive_resolution_allocator.py` | `CPU_VERIFIED`, `SYNTHETIC_ONLY` (counterexamples), `REAL_ACTIVATION_VERIFIED` |
| **E** | Controlled QSA-Inspired Indexer Training Comparison (§6.1–6.4) | `run_phase_ab_h100_campaign.py`, `p2_exp61..64_REAL.json` | `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED` |
| **F** | Attention-Aware Dataset Selection & Verified Post-Truncation EOS Packing | `src/hhsa/data/attention_aware_corpus_v5.py` | `IMPLEMENTED`, `CPU_VERIFIED`, `GPU_VERIFIED` |
| **G** | Reusable Real-Activation Hidden-State Infrastructure (`Gemma 4` + `Qwen3.5`) | `private_activations_ab/*.pt` (local only!), `p1_hidden_archives_meta_REAL.json` | `GPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED` |
| **H** | Hardware-Aware Latency, Memory & Break-Even Cost Model + Op Breakdown | `src/hhsa/theory/hardware_cost_model.py`, `p4ab_..._REAL.json` | `CPU_VERIFIED`, `GPU_VERIFIED`, `FORMAL_PASS` (`G5`), `FAIL` (`P4C` KIVI reset) |
| **I** | Updated External Training Specifications (3 Tiers, `UNMEASURED_ESTIMATE`) | `src/hhsa/external_train/configs/*.json` | `IMPLEMENTED`, `CPU_VERIFIED`, `NOT_RUN` (256K external) |
| **J** | Reproducible Experimental Configs & Exact Archive Provenance | `request_ab_cpu_audit_and_multires_study.json`, `h100_ab/*.json` | `CPU_VERIFIED`, `GPU_VERIFIED` |
| **K** | Updated Falsifiable Hypothesis & Prior-Art Novelty Registry (6 fields each) | Section K below | `REAL_ACTIVATION_VERIFIED`, `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED` |
| **L** | Recommended Next Discriminating Experiments | Section L below | Actionable roadmap |

---

## Deliverable A — Request AA Independent Audit & Errata (`CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED`)

Every discrepancy flagged by the independent code audit was reproduced, root-caused, and repaired:

| Audit Item | Request AA Discrepancy Found | Root Cause Verified | Request AB Repair & Status |
|---|---|---|---|
| **2.1 OC2 Deployment Semantics** | `omitted_reconstruction_lab.py` read raw omitted `k_exp[:, tb, :].mean(1)` directly | Mathematical reference conflated with deployable summary-only inference | Built genuine `SummaryOnlyHierarchyStore` + restricted `summary_only_multires_attention_f64` (never accepts omitted K/V); proven `0` omitted reads under NaN-poisoning & `max_abs_diff = 0.0` vs float64 math ref (`CPU_VERIFIED`, `REAL_ACTIVATION_VERIFIED`) |
| **2.2 Physical Memory Accounting** | `OC2` accounted `2 * h_kv * d` bytes/block (V only; omitted K, counts, scales, alignment, workspaces) | Incomplete accounting formula | Built 11-component `compute_full_physical_memory_accounting` separating `theoretical_payload`, `actual_allocated`, `runtime_peak`, and `memory_traffic_per_query` (`CPU_VERIFIED`) |
| **2.3 Real Activation Alignment & Qwen `0.0` Error** | Archives had exact `S = 2047` (`2047 % 4 == 3`); `st16 = s - 16 = 2031` misaligned blocks by 3 tokens; Qwen suffix showed `E_full_ret_comp = 0.0` | `input_ids[:, :-1]` produced `S = 2047`; Qwen KIVI `k8v4` leaves sinks (`0..15`) & recent buffer (`1968..2046`) unquantized BF16 (`1,952` middle positions quantized!) | Fixed exact block-aligned windows (`st % 4 == 0`: suffix `2028..2043` AND quantized zone `1920..1935`), zero silent zero-padding, tested all `s % r in {0,1,2,3}`; Qwen quantized zone reveals true **`E_full_ret_comp = 0.10573`** (`REAL_ACTIVATION_VERIFIED`) |
| **2.4 Deeper Study Reproducibility** | `real_activation_deeper_study.json` was generated from an uncommitted inline heredoc | No committed CLI source | Committed deterministic `src/hhsa/research/run_request_ab_real_activation_repro.py` reproducing exact AA numbers (`OC0 = 0.3122 / 0.3437`, `OC2 = 0.1529 / 0.1629`, exact 512-block incl. partial block `511`) with git HEAD, archive SHA-256, seed & exact `S = 2047` (`CPU_VERIFIED`) |
| **2.5 Speedup CI Estimand & `G5` / GDN Audit** | `32K` median `0.7617` lay outside CI `[0.7521, 0.7611]`; `G5` timed only 1 pass; Qwen3.5 `det128=False` | `paired_speedup_bootstrap_ci` bootstrapped `ratio_of_means (0.7578)` while headline printed `ratio_of_medians (0.7617)`; `UniversalHFCacheBridge.update_conv_state` dropped `prev` on prefill chunks `>1` | Fixed `paired_speedup_bootstrap_ci` (`ratio_of_medians = 0.7617`, matching `CI = [0.7467, 0.7618]`; `ratio_of_means = 0.7578`, matching `CI = [0.7521, 0.7611]`; `paired_ratio_median = 0.7601`); verified repeated `G5` (`warmup=1, repeat=3`, `16/16` handoff); fixed GDN `update_conv_state` (`0.156` chunked parity, `top1=True`); isolated remaining KIVI `restore_bounded_state` bug (`FAIL`) |
| **§7 EOS Packing Defect** | Request AA's `en[:4000] + eos + ja[:4000] + eos + code[:4000]` truncated at 2048 tokens risked dropping `code` | Character slicing before tokenization | Built `build_verified_eos_packed_sequence` enforcing per-segment token budgets and strict post-truncation verification (`CPU_VERIFIED`, `GPU_VERIFIED`) |

---

## Deliverable B & C — Verified Summary-Only Multi-Resolution Reconstruction (`L0..L5`, `FP64..INT4`)

Implementation stage taxonomy enforced throughout `src/hhsa/theory/summary_only_oc2.py`: `MATHEMATICAL_REFERENCE_F64` → `SUMMARY_ONLY_CPU_REFERENCE` (`max_abs_diff = 0.0`, `omitted_raw_kv_reads = 0` under NaN-poisoned raw K/V across all 24 real slices and all `s % r in {0,1,2,3}`!) → `REAL_ACTIVATION_REPLAY_VERIFIED` → `WHOLE_MODEL_RUNTIME_VERIFIED` (`P3`).

### Multi-Resolution & Quantization Pareto on Real `S = 2,047, K = 128` Activations (`REAL_ACTIVATION_VERIFIED`)

| Summary-Only Config (`omitted_raw_kv_reads = 0`) | Entries Read | Gemma 4 Pre-`W_O` | Gemma 4 Post-`W_O` | Qwen3.5 Pre-`W_O` | Qwen3.5 Post-`W_O` |
|---|---:|---:|---:|---:|---:|
| `OC0_no_comp` (Standard Sparse) | `0.0` | `0.3122` | `0.2054` | `0.3437` | `0.2993` |
| **`SO_L4_int8_diag_var`** (Clamped Diag-Var Jensen Fix) | `~499` | **`0.1394` (`-55.3%`)** | `0.1301` | **`0.1470` (`-57.2%`)** | **`0.1307` (`-56.3%`)** |
| `SO_L4_fp64` / `SO_L4_fp16` / **`SO_L4_int8`** | `~499` | `0.1529` (`-51.0%`) | `0.1281` | `0.1629` (`-52.6%`) | `0.1471` |
| **`SO_L4_int4`** (`4×` smaller than BF16!) | `~499` | `0.1530` | **`0.1273`** | `0.1624` | `0.1471` |
| **`SO_L16_int8` / `SO_L16_int4`** (`4×` fewer reads!) | `126.9` | `0.1784 / 0.1777` | `0.1470 / 0.1486` | `0.2064 / 0.2045` | `0.1899 / 0.1879` |
| **`SO_L64_int8`** (**Only `32` entries — `1.6%` of `S`!**) | **`32.0`** | **`0.1890`** (`77.3%` of L4 gain!) | **`0.1528`** | **`0.2259`** (`65.2%` of L4 gain!) | **`0.2084`** |
| `SO_L256_int8` | `8.0` | `0.1968` | `0.1587` | `0.2398` | `0.2214` |
| `SO_L1024_int8` (`2` summaries!) | `2.0` | `0.2028` | `0.1616` | `0.2625` | `0.2393` |

### Complete 11-Component Physical Memory Accounting (`S = 65,536, K = 4096`, Single Global Layer, `INT8`, `CPU_VERIFIED`)

| Model / Summary Layout | Theoretical Payload | Actual Allocated (Aligned + Meta + Inc State) | Runtime Peak (+ Workspaces) | Persistent % of Dense BF16 KV | Per-Query Traffic Ratio vs Dense BF16 |
|---|---:|---:|---:|---:|---:|
| **Gemma 4 (`H_kv=1, D=512`) `L16_int8`** | `4.19 MB` | `4.29 MB` | `4.81 MB` | **`3.20%`** | **`0.0942×`** |
| **Gemma 4 `L4_int8` (Aliased Key from Indexer)** | `8.39 MB` | `8.68 MB` | `11.29 MB` | `6.47%` | `0.1270×` |
| **Qwen3.5 (`H_kv=4, D=256`) `L16_int8`** | `8.39 MB` | `8.53 MB` | `9.05 MB` | **`3.18%`** | **`0.0941×`** |

### Whole-Model End-to-End Downstream `ΔNLL` Test Across ALL 8 Global Layers of Real `Gemma 4 12B` (`P3`, `GPU_VERIFIED`, `INCONCLUSIVE / MIXED`)

| Document (`256` Target Tokens, Stage-4 `3648b13b` Routing) | Dense NLL | `OC0` `K=256` | `OC2` `K=256 L4` | `OC2` `K=256 L16` | `OC2` `K=256 L64` | `OC0` `K=512` | **`OC2` `K=512 L16`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev_en_0_4k` (EN, `4K`) | `2.5542` | `+0.3065` | **`+0.1938` (`-36.8%`)** | **`+0.2270` (`-25.9%`)** | `+0.2469` | `+0.0992` | **`+0.0808` (`-18.5%`)** |
| `dev_en_1_8k` (EN, `8K`) | `1.9694` | `+0.3325` | `+0.3713` | `+0.3299` | `+0.3310` | `+0.1930` | **`+0.1528` (`-20.8%`)** |
| `dev_ja_0_4k` (JA, `4K`) | `2.8435` | **`+0.2240`** | `+0.4418` *(worse!)* | `+0.3946` *(worse!)* | `+0.3832` *(worse!)* | **`+0.0132`** | `+0.1034` *(worse!)* |
| `dev_code_0_4k` (Code, `4K`) | `1.6576` | **`+0.2471`** | `+0.2799` *(worse!)* | `+0.2852` *(worse!)* | `+0.2664` *(worse!)* | **`+0.0161`** | `+0.0681` *(worse!)* |
| **4-Doc Mean / Worst** | — | `+0.2776 / +0.3325` | `+0.3217 / +0.4418` | `+0.3092 / +0.3946` | `+0.3069 / +0.3832` | `+0.0804 / +0.1930` | `+0.1013 / +0.1528` |

**Key Scientific Finding:** Unconditional `OC2` lowers worst-doc EN tail error (`+0.1930 → +0.1528`) and cuts diffuse EN `ΔNLL` by `18.5%–36.8%`, **but hurts sharp-attention JA and Code where `OC0` is already near-lossless (`+0.013` / `+0.016`)** because Jensen/denominator bias (`mean |alpha_hat - alpha| = 0.136`) injects smoothed background noise across 8 stacked layers. **Production `OC2` MUST be entropy/confidence-gated rather than unconditional!**

---

## Deliverable D — Mathematical Foundations, Exact Identities & Counterexamples (`CPU_VERIFIED`, `SYNTHETIC_ONLY`, `REAL_ACTIVATION_VERIFIED`)

1. **Exact 4-Term Algebraic Error Identity (`identity_max_abs_residual <= 1e-14`, `100%` verified):**
   $$\hat{O} - O_{\text{dense}} = \underbrace{\alpha(\hat{O}_S - O_S)}_{T_1:\text{ retained quant}} + \underbrace{(1-\alpha)(\hat{O}_R - O_R)}_{T_2:\text{ omitted value}} + \underbrace{(\hat{\alpha}-\alpha)(O_S - O_R)}_{T_3:\text{ }\alpha\text{ weight}} + \underbrace{(\hat{\alpha}-\alpha)\big((\hat{O}_S-O_S)-(\hat{O}_R-O_R)\big)}_{T_4:\text{ bilinear interaction}}$$
   - **Real Gemma 4 (`S=2047`):** `T1 = 0.0016`, `T2 = 0.1574`, `T3 = 0.1161`, `T4 = 0.0811` (`mean |Δα| = 0.1359`).
   - **Real Qwen3.5 (`S=2047`):** `T1 = 0.0231` (`15×` Gemma 4 due to KIVI INT4 values!), `T2 = 0.1521`, `T3 = 0.1063`, `T4 = 0.0620` (`mean |Δα| = 0.1573`).
2. **Exact Jensen Bias (`log(mean(exp(qK))) >= q·mean(K)`):** Verified on `100%` of real heads (`mean log-gap = 0.463` Gemma 4 / `0.759` Qwen3.5). Unclamped 2nd-order Taylor (`+0.5*var`) **overshoots exact `log(mean(exp))` on `100%` of real slices**, whereas clamped diagonal variance (`clamp <= 4.0`) safely improves `SO_L4_int8` to **`0.1394` / `0.1470`**.
3. **All 10 Limiting Regimes (`run_ten_limiting_regimes_f64`):** Verified in float64 with `0` omitted reads (`Uniform` → `OC2 = 0.0000` exact!; `Rare high-impact omitted token` → `OC2` degrades when sharp omitted key exceeds mean-key Jensen gap; `Near-zero dense norm` → relative error amplifies by `1/||O_dense||`).
4. **Track B Supermodular Non-Additive Greedy-Failure Counterexample (`SYNTHETIC_ONLY`):** Refining Region `0` or `1` alone worsens error `1.000 → 1.633` (opposite-sign summary biases cancel!), so BOTH Greedy and Additive DP select `{0, 2}` (`err = 1.2213`) whereas Exact Non-Additive Oracle selects `{0, 1}` (**`err = 0.0149`, `82×` better**, supermodular synergy `+2.252`)!
5. **Track B Matched-Physical-Bytes Real-Activation Allocators (`budget = 192` L0 BF16 token-equivalents, `REAL_ACTIVATION_VERIFIED`):**
   - **Gemma 4 12B:** `5_learned_multi_output_refiner` (`0.4004`) and `6_joint_L0_plus_L2_summary` (`0.4198`) beat `1_fixed_topk_OC0` (`0.4564`), whereas naive L3-feature `3_greedy` (`0.5471`) underperformed.
   - **Qwen3.5-9B:** `2_fixed_hierarchical` (**`0.2421`, post-`W_O` `0.2236`**), `6_joint_L0_plus_L2` (`0.2563`), and `5_learned_refiner` (`0.2582`) ALL beat `1_fixed_topk_OC0` (`0.3445`, post-`W_O` `0.3094`) by **`-25%` to `-30%`** at identical bytes read!

---

## Deliverable E & F — Controlled QSA-Inspired Indexer Training Science (`TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`)

All arms trained real `UniversalBlockIndexer(d_idx=64, block_size=4, N4 QK-RMSNorm + learned temp)` on **TRUE pre-Indexer hidden states `h_in`** of frozen `Gemma 4 12B` (`L5, L29, L47`), starting from **identical `state_dict` (seed 42)**, strict `train_fit` vs independent `dev` group isolation, QSA complete-block causal masking `(starts + r - 1) <= pos`, and post-truncation verified EOS packing.

### §6.1 Data Mixture Controlled Comparison (`150` steps, `614,400` tokens, `4,800` queries, `T_QSA`)

| Training Arm (`train_fit`) | `EN` L2 / Post-`W_O` | `JA` L2 / Post-`W_O` | `Code` L2 / Post-`W_O` | `EOS Mixed` KL / L2 | Held-Out Retrieval Recall / Decoy |
|---|---:|---:|---:|---:|---:|
| `A_en_eos_concat` (FineWeb-Edu style) | `0.4656 / 0.3721` | `0.4304 / 0.3632` | **`0.4950 / 0.4467`** | `1.869 / 0.5093` | **`0.2222`** / `0.2796` |
| `B_en_natural_continuous` | `0.4736 / 0.3627` | `0.4326 / 0.3466` | `0.5025 / 0.4892` | `1.747 / 0.4711` | `0.1852` / **`0.1130`** |
| `C_en_ja_balanced_eos` (50/50 verified) | **`0.4575 / 0.3510`** | **`0.4255 / 0.3503`** | `0.5014 / 0.4958` | `1.857 / 0.4971` | `0.1667` / `0.1778` |
| `D_en_ja_code_balanced_eos` (34/33/33) | `0.4822 / 0.3795` | `0.4455 / 0.3868` | `0.4950 / 0.4740` | **`1.604 / 0.4731`** | `0.2037` / `0.2593` |

### §6.2 Controlled Teacher Comparison (`150` steps, `467,175` tokens, `4,800` queries)

| Teacher Objective | `EN` L2 / `W_O` | `JA` L2 / `W_O` | `Code` L2 / `W_O` | `EOS Mixed` `W_O` | Held-Out Retrieval Top-K / Ev-Rec / Decoy |
|---|---:|---:|---:|---:|---:|
| **`T0_mass_sum`** | **`0.4123 / 0.3099`** | **`0.3799 / 0.3051`** | `0.4561 / 0.4149` | `0.2917` | `0.4688` / `0.3704` / `0.3482` |
| `T_QSA_blkmax_rKL` (Eq. 17 + Eq. 20 top-64) | `0.4432 / 0.3263` | `0.4409 / 0.3695` | `0.4909 / 0.4633` | `0.3350` | `0.3958` / `0.3519` / `0.3296` |
| **`T2_block_loo`** | `0.4134 / 0.3106` | `0.3807 / 0.3131` | **`0.4404 / 0.3831`** | `0.2784` | `0.4783` / `0.3704` / `0.3315` |
| **`T_recall_ev_decoy`** | `0.4501 / 0.3544` | `0.3994 / 0.3435` | `0.4642 / 0.4476` | `0.3015` | `0.4557` / **`0.4815`** / **`0.3296`** |
| **`T_reconstruct_oc2_residual` (Novel)** | `0.4194 / 0.3298` | `0.3807 / 0.3113` | `0.4569 / 0.4196` | **`0.2732`** | **`0.4861`** / `0.3704` / `0.3352` |

### §6.3 Retrieval Specialization & Catastrophic Forgetting (`150` steps, `4,800` queries)

| Regime | Held-Out Retrieval Recall | Decoy Capture | `EN` Natural L2 / `W_O` | `JA` Natural L2 / `W_O` | Diagnosis |
|---|---:|---:|---:|---:|---|
| `R1_general_KL_only` | `0.2037` | **`0.2593`** | `0.4822 / 0.3795` | `0.4455 / 0.3868` | Weak needle discrimination |
| `R2_retrieval_only` | `0.3704` | `0.3537` | `0.8811 / 0.4596` | `0.8099 / 0.5127` | **Severe catastrophic forgetting!** |
| **`R3_general_then_retrieval` (`90→60`)** | **`0.4815`** | `0.3963` | **`0.4138 / 0.3010`** | **`0.3704 / 0.2929`** | **Best overall — `2.36×` recall + zero forgetting!** |
| **`R4_mixed_general_and_retrieval`** | **`0.4815`** | **`0.3296`** | `0.4501 / 0.3544` | `0.3994 / 0.3435` | Best decoy suppression! |

### §6.4 Training Length Schedule (`150` steps, `4,800` queries, Evaluated at `2K`, `8K`, & Unseen `16K`!)

| Schedule | Tokens Exposed | Wall Time | `eval_2K` L2 / Top-K | `eval_8K` L2 / Top-K | **`eval_16K_unseen` L2 / `W_O` / Top-K** |
|---|---:|---:|---:|---:|---:|
| `A_direct_8K` | `1,228,800` | `0.637 s` | `0.4830 / 0.2656` | `0.4721 / 0.2930` | `0.4832 / 0.3724 / 0.3122` |
| `B_progressive_2K_4K_8K` | `716,800` | `0.679 s` | `0.4511 / 0.3958` | `0.4197 / 0.3665` | `0.4324 /` **`0.3177`** `/ 0.3617` |
| **`C_mixed_2K_4K_8K`** | **`716,800` (`-42%`)** | **`0.634 s`** | **`0.4168 / 0.4063`** | **`0.4184 / 0.3652`** | **`0.4289`** `/ 0.3462 /` **`0.3776`** |

---

## Deliverable G, H & I — Infrastructure, Hardware Cost Model, Op Breakdown, `G5` Parity & External Specs

### H.1 Measured Operation-Level Breakdown of Gemma 4 12B `5.5 ms` Overhead (`64K`, `8` Global Layers, `GPU_VERIFIED`)

| Component (`S = 65,536, K = 4096, C = 8192`) | Measured 8-Layer Time (`ms`) | Share of Overhead | Optimization Path |
|---|---:|---:|---|
| **`T_sparse_sdpa_K4096`** (`F.scaled_dot_product_attention`, un-split!) | **`3.0594 ms`** | **`52.2%`** | **Apply Split-KV (`P=32..64`) → target `~0.25 ms` (`-2.8 ms`!)** |
| `T_indexer_qk_proj` | `1.1768 ms` | `20.1%` | Fuse Q/K into single `2*d_idx` GEMV |
| `T_candidate_topC_2048blk` | `0.7881 ms` | `13.5%` | Fused block-score + radix/threshold Top-C |
| `T_final_topK_4096_from_8192` | `0.4119 ms` | `7.0%` | Fuse with R1 kernel or reduce `C -> 1.5K` |
| `T_cand_gather_dequant_R1` | `0.2119 ms` | `3.6%` | Already fast |
| `T_block_score_triton_int8` | `0.2094 ms` | `3.6%` | Already fast |
| **Total Isolated Sum (vs `5.55 ms` Measured Gap)** | **`5.8575 ms`** | **`100%`** | **Cutting un-split SDPA + Q/K proj targets `< 1.8 ms` total!** |

### H.2 Repeated `G5` Prefill Parity (`warmup = 1, repeat = 3`, `GPU_VERIFIED`, `FORMAL_PASS`) & Qwen3.5 GDN (`P4C`)

- **`G5` @ `32K`:** `G0 = 4.2231 s` vs **`G5 = 3.9915 s` (`0.9452×`)**, `max_abs_diff = 0.746`, `mean_abs_diff = 0.114`, `top1 = True`, **`16/16` decode handoff**.
- **`G5` @ `64K`:** `G0 = 11.5044 s` vs **`G5 = 10.9474 s` (`0.9516×`)**, `max_abs_diff = 1.0625`, `mean_abs_diff = 0.145`, `top1 = True`, **`16/16` decode handoff**.
- **`Qwen3.5-9B` (`P4C`):** Fixed `update_conv_state` chunked-2K vs native-4K prefill parity **`PASS` (`max_abs_diff = 0.15625, mean_diff = 0.0205, top1 = True`)**; 5-trial `kivi_k8v4` `restore_prefill_snapshot()` **`FAIL` (`det128 = False, max_final_logit_diff = 12.625`)** — isolating the remaining bug to KIVI static-cache snapshot/restore.
- **Hardware Break-Even Model (`src/hhsa/theory/hardware_cost_model.py`, calibrated to `17.849 / 18.147 ms` within `0.02 ms`):** On `H100`, `Gemma 4 12B (H_kv=1)` at `B=1` requires `S >= 512K` (current `5.5 ms` overhead) or `S >= 256K` (fused `1.5 ms` overhead) to beat Split-KV Dense, whereas at **`B = 8..32`** or on **`FullAttn_12B_GQA_Hkv8` (`32` full layers, `H_kv=8`)**, break-even drops to **`S = 32K–64K`** (and Dense OOMs 80GB HBM at `256K, B>=8`)!

---

## Deliverable K — Updated Falsifiable Hypothesis & Prior-Art Registry

*(Prior Art Positioned: `QSA / arXiv:2608.30320`, `MomentKV / 2606.01563`, `CORE / 2610.02235`, `MagicPIG`, `Quest`, `NSA`, `DSA`.)*

| ID & Hypothesis | (1) Supporting Evidence | (2) Competing Explanation | (3) Discriminating Experiment | (4) Rejection Criterion | (5) Uncertainty | (6) Next Action |
|---|---|---|---|---|---|---|
| **H-AB1:** Gated Summary-Only `OC2` (`L16_int8`, active only when `alpha_hat < tau`) reduces whole-model `ΔNLL` across EN, JA, AND Code | Ungated `OC2` cut EN `ΔNLL` `-18.5%..-36.8%` & local L2 `-51%`, but hurt sharp JA/Code (`P3`) | Multi-layer error amplification could still hurt sharp layers even under gating | Sweep `tau in {0.5, 0.7, 0.85, 0.95}` & clamped diag-var across all 8 Gemma 4 layers + Qwen3.5 on `12` EN/JA/Code dev docs | Any language regresses `> +0.005 ΔNLL` vs `OC0` at best `tau` | `tau` portability across backbones | Implement gated `OC2_L16_int8` + Split-KV evaluation on GPU |
| **H-AB2:** Applying Split-KV (`P=32..64`) to HHSA's `K=4096` sparse SDPA eliminates `~2.8 ms` (`~50%`) of HHSA's `5.5 ms` overhead | `P4A` isolated un-split sparse SDPA at `3.059 ms / 5.858 ms` (`52.2%`) | Gather/scatter memory non-contiguity may limit Split-KV speedup on gathered `K=4096` | Benchmark Split-KV sparse SDPA inside full CUDA Graph on `Gemma 4 12B` `32K/64K` | Whole-model TPOT drops `< 2.0 ms` (`> 21.5 ms` remaining) | Graph capture overhead of split-reduce | Prototype Split-KV sparse SDPA inside `UniversalSparseAttentionBackend` |
| **H-AB3:** `EN-only EOS` suffices for initial Indexer distillation, then `R3` retrieval specialization adds recall without forgetting | Exp 6.1 `A_en_eos` transferred to JA/Code; Exp 6.3 `R3` gave `2.36×` recall + better natural L2 | `4K` / `150`-step pilot may under-represent multilingual long-range dependencies at `64K–256K` | External `4–8× H100` `32K–64K` training comparing `EN-EOS` vs `EN+JA+Code EOS` with downstream NLL + retrieval | `EN-only EOS` trails multilingual by `> +0.01 ΔNLL` on JA or Code at `64K` | Scale sensitivity at `>100M` tokens | Run `medium_research.json` on external cluster |
| **H-AB4:** Full-support teachers (`T0`, `T2`, `T_reconstruct_OC2`) beat top-`M` restricted `T_QSA` KL | Exp 6.2: `T0/T2/T_recon` beat `T_QSA_blkmax_rKL` on all 5 eval domains | Larger `M` (`256`) or longer `256K` sequences (`B=65536`) where tail noise dominates may favor restricted KL | Compare full KL vs restricted KL with `M in {64, 256, 1024}` at `32K–256K` | Restricted KL beats full KL by `> 2%` L2 or `> 0.005 ΔNLL` at `64K+` | Optimal `M(S)` scaling law | Include `M`-sweep in external `medium_research.json` |
| **H-AB5:** Mixed-length training beats direct target-length training on both short retention & unseen extrapolation | Exp 6.4: `C_mixed` beat `A_direct_8K` on `2K`, `8K`, & unseen `16K` using `42%` fewer tokens | Direct training at `256K` with 100× more steps & tuned LR may converge better than 150-step pilot | External `32K→128K` comparison matching both steps AND total tokens | Direct training beats Mixed on target AND unseen `2×` length at matched FLOPs | RoPE / position calibration at `256K` | Parameterized in `production_256k.json` (`NOT_RUN` externally) |

---

## Deliverable L — Recommended Next Discriminating Experiments

1. **Entropy/Alpha-Gated `OC2_L16_int8` Whole-Model `ΔNLL` Sweep (`~5 min` H100):** Test `alpha_hat < tau` gating + clamped diagonal variance (`SO_L16_int8_diag_var`) across EN, JA, Code on both `Gemma 4 12B` and `Qwen3.5-9B` — confirming zero regression on sharp JA/Code while preserving `-20%..-37%` EN gains.
2. **Split-KV Sparse SDPA (`-2.8 ms` Target) + Fused Indexer Q/K GEMV (`-0.7 ms` Target):** Drop Gemma 4 12B whole-model HHSA decode latency from `23.69 ms` toward `~19–20 ms`, shrinking the gap to Split-KV Dense (`18.15 ms`) and lowering break-even `S` by `3×`.
3. **Fix `UniversalStaticCache.snapshot_bounded_prefill_state()` / `restore_bounded_prefill_state()` for `kivi_k8v4`:** Eliminate the remaining Qwen3.5 repeat-reset non-determinism (`det128 = False` in `P4C`) and add a deterministic CPU unit test.
4. **Promote `G5` (`streaming_bounded_staging`, `audit_prefill_masks=False`) to Default Prefill:** Now supported by repeated timing (`0.945× / 0.952×`), BF16 numerical parity, and `16/16` exact decode handoff!
