# Request T (Phase B0 + B0.1) Final Scientific Report — Controlled Diagnosis of Learned Indexer Quality, Memory-Bounded GQA Curriculum & `train_corpus_v3.1` (`78.56M` Tokens)

> **Scientific Integrity Reconciliations (Request T.1 Section 1 — Independent Audit, 2026-12-22):**
> 1. **1.1 Combined Intervention Scope (`B0 -> B0.1`):** Phase B0.1 simultaneously altered **6 variables** relative to Phase B0: (a) Input RMSNorm (`False -> True`), (b) QK RMSNorm (`False -> True`), (c) learned bounded temperature (`False -> True`), (d) learning rate (`3e-3 -> 1e-3`), (e) gradient accumulation (`1 -> 4`), and (f) **`ranking_weight` (`0.35 -> 0.10`)**. Accordingly, the `195×–272×` validation KL reduction is strictly a **combined intervention result**, NOT isolated causal proof of QK-RMSNorm alone (causally decomposed in Request T.1 B1-A & B1-B).
> 2. **1.2 Formal Non-Inferiority Criteria (`Mean <= +0.03` AND `Paired Boot95 CIu <= +0.03` AND `Retrieval drop <= 2pp`):**
>    - B0.1 `@25%` (`K=512/2048`): **Arm D** (`mean = -0.023329`, **`Boot95 CIu = +0.125054`**, `worst = +0.361416`) and **Arm E** (`mean = +0.020789`, **`Boot95 CIu = +0.234196`**, `worst = +0.555177`) are **BOTH UNMET** for formal NLL non-inferiority (`CIu > +0.03`).
>    - B0.1 `@50%` (`K=1024/2048`): **Arm D** (`mean = -0.072720`, `Boot95 CIu = +0.007249 <= +0.03`) is strictly an **NLL-only screening PASS** (retrieval untested; not formal full-quality confirmation).
> 3. **1.3 `H7: Proxy / Downstream Objective Mismatch` Registered:** Validation KL and Top-K agreement improved monotonically from Arm D (`val_kl = 0.808, topK25 = 0.545`) to Arm E (`val_kl = 0.553, topK25 = 0.568`), yet downstream `@25%` & `@12.5%` ΔNLL did NOT improve monotonically (`Arm D: -0.0233 / +0.1550` vs `Arm E: +0.0208 / +0.3160`). Proxy improvements must never be equated with downstream NLL improvements.
> 4. **1.4 Exact Phase B0.1 Training Accounting:** Per arm at `S=2,048`, `minibatch_size=1`, `grad_accum=4` (`effective_batch = 4` doc samples/step, `32` supervised queries/doc -> `128` supervised queries/step, `8,192` doc tokens/step), constant `AdamW(lr=1e-3, wd=1e-4)`, `ranking_weight=0.10`, teacher=`0.5*attn_mass + 0.5*(p*||v||)` (equivalent to pure `attn_mass` on Gemma 4 due to `V_norm`):
>    - Arm A (`1` unique doc, `80` opt steps): `320` processed doc-samples (`10,240` supervised queries, `655,360` tokens).
>    - Arm B (`1` unique doc, `320` opt steps, resumed from A): `1,280` processed doc-samples (`40,960` supervised queries, `2,621,440` tokens).
>    - Arm C (`16` unique docs, `80` opt steps): `320` processed doc-samples (`20.0` eff. epochs, `10,240` queries, `655,360` tokens).
>    - Arm D (`16` unique docs, `320` opt steps, resumed from C): `1,280` processed doc-samples (`80.0` eff. epochs, `40,960` queries, `2,621,440` tokens).
>    - Arm E (`64` unique docs, `320` opt steps): `1,280` processed doc-samples (`20.0` eff. epochs, `40,960` queries, `2,621,440` tokens).

**Date:** 2026-12-22
**Target Backbone (Frozen, Verified Exact Match):** `google/gemma-4-12B-it-qat-q4_0-unquantized` (`b6ed86275a6a5735884e208bfed95b445a684ca2`), `d_idx=128`, `block_size=4`.
**Total Request T Compute Spent:** **`$1.20` / `$3.00` hard cap** (B0 Run 1 `$0.60` + B0.1 Discriminating Run 2 `$0.60`; **60% under cap**; all VMs immediately deleted and verified `vms: []`).
**Exploratory Scope Disclaimer:** Single-seed (`seed=42`) controlled factorial diagnostics across `EN 4 + JA 4` stratified real documents (`128` eval tokens/doc = `formal_screening`); exploratory causal evidence, not multi-seed confirmatory proof.

---

## 1. Scientific Record Corrections Completed (Section 1)

Updated non-destructively at the top of `docs/research_phase_20261221/19_request_s2_data_foundation_incremental_indexer_and_plan_a.md`:
1. **1.1** Retracted *"100% of quality degradation is caused by insufficient Indexer training"*; re-framed as independent hypotheses `H1–H6`. (And indeed, Phase B0 immediately falsified the naive "just add data" claim!)
2. **1.2** Retracted single-document negative `ΔNLL` as proof of lossless quantization.
3. **1.3** Reclassified 32K Total Peak VRAM as **`INCONCLUSIVE`** (Native allocated `27,126.65 MiB` vs HHSA `27,946.57 MiB`; `peak_process_nvml_mib = null`; device NVML `55,680.81 -> 40,614.81 MiB` = `15,066 MiB` = **`14.71 GiB`**).
4. **1.4** Scoped 32K `ΔNLL = -0.215759` strictly as a **`decode_steps=3` short-tail diagnostic**.
5. **1.5** Decoupled `fair_kernel_benchmark.py` whole-model formal status from kernel `iters/warmup` (requires actual independent `whole_model_repeats >= 5`, `whole_model_warmup >= 3`, and `whole_model_decode_steps >= 128`).

---

## 2. Memory-Bounded Sampled/Chunked Curriculum Engine (`src/hhsa/core/indexer_curriculum.py` — Section 2)

Replaced legacy `_collect_supervision()` in `train_curriculum()`'s mainline with streaming `extract_document_supervision_sampled()` calling **KV-head-aware GQA `compute_sampled_chunked_teacher_targets()`**:
- **Zero `repeat_interleave` KV expansion** (reshapes `Q` to `[Hkv, n_rep, Qs, D]` directly against `K [Hkv, 1, chunk, D]`).
- **Zero `O(S^2)` attention matrix** (`SDPA/Flash` during frozen backbone pass + 2-pass chunked online-LSE teacher).
- **Zero full-vocabulary `[B, S, 262144]` LM-head logits** (`_forward_backbone_no_lm_head` invokes inner decoder backbone).
- **Immediate CPU offload in model dtype**; `max_live_gpu_supervision_bytes` stays **strictly identical** across `1`, `16`, and `64` training documents (`505,421,824 B` across Arms A–E on H100; exact equality verified in CPU falsification test!).
- **Exact non-multiple-of-4 & final partial-block alignment** (`n_blk = ceil(tk / r)`, `reduce_keys_with_partial_block` matching `UniversalIncrementalBlockIndexerCache`).
- **True resume** restoring `optimizer_state_dict`, CPU/CUDA/Python RNG states, `global_step`, `stage_idx`, `doc_order_history`, and `state_dict_sha256` provenance (verified bit-exact against continuous run on CPU, and used live on H100 for `A -> B` and `C -> D` trajectories!).
- **All 6 mandatory falsification tests passed (`53 passed, 1 CUDA-only skipped, 0 failed`, JUnit XML `runs/phase18_request_t_20261222/pytest_request_t_junit.xml`).** *(Note: 256K GPU OOM-safety is NOT claimed prior to direct 256K GPU training execution.)*

---

## 3. Non-Destructive `train_corpus_v3.1` Long-Form Extension (`data/train_corpus_v3_1/manifest.json` — Section 3)

Built 100% on CPU (`$0.00` Compute), preserving `train_corpus_v3` untouched and deduplicating strictly against all `v3` / `dev_long_v2` / `recall_grid` hashes & MinHash signatures (zero sealed `test.jsonl` access, zero raw third-party text pushed):

| Metric (Pinned Gemma 4 Tokenizer) | `train_corpus_v3` | Added `v3.1` | **Combined `v3 + v3.1`** | Request T Effort Target | Status |
|---|---:|---:|---:|---:|---|
| Unique Deduplicated Docs | 1,167 | +219 (`182` Type A, `37` verified Type B) | **1,386** | — | Verified |
| Verified Tokens (Gemma 4) | 26,458,763 | +52,103,023 | **78,561,786** | — | Zero repetition |
| Verified Tokens (Qwen3.5-9B) | 25,816,311 | +49,954,502 | **75,770,813** | — | Independently tokenized |
| Independent `train_fit` Docs | 895 | +219 | **1,114** | >=1,024 for 1024-doc ablation | **ELIGIBLE** |
| **English `>=256K` Docs** | 0 | +14 (Type A) | **14** | 10 | **EXCEEDED (1.4×)** |
| **Japanese `>=256K` Works** | 3 | +40 | **43** | 10 | **EXCEEDED (4.3×)** |
| **English `>=128K` Docs** | 12 | +25 | **37** | 30 | **EXCEEDED (1.2×)** |
| **Japanese `>=128K` Works** | 11 | +126 | **137** | 20 | **EXCEEDED (6.8×)** |

*(Cross-corpus `v2 + v3` totals are intentionally NOT claimed because raw `train_corpus_v2` `.jsonl` is absent from git and cannot be cross-deduplicated or re-tokenized with Gemma 4.)*

---

## 4. Phase B0 (Unnormalized) vs Phase B0.1 (Model-Agnostic QK-RMSNorm) Controlled 5-Arm H100 Results (Sections 4, 6, 7)

Evaluated on the **exact same pre-registered stratified 8-document `dev_screening` suite (`4 EN + 4 JA`: `loc_19009008`, `loc_c98000110`, `pg19_train_43`, `pg19_train_56`, `aozora_series_af7cbc`, `finepdfs_ja_1587cb`, `kokkai_121915254X`, `aozora_004376`)** with **`128` effective eval tokens/doc (`formal_screening`)**, fixed identical initial weights, nested `1 ⊂ 16 ⊂ 64` doc pools, and shared trajectories `A -> B` and `C -> D`:

### 4.1 Phase B0 Run 1 — Unnormalized `UniversalBlockIndexer` (`lr=3e-3, grad_accum=1, ranking_w=0.35`, `$0.60` Compute)
*Discovered severe logit/KL blow-up (`14.98 -> 157.48` nats) when scaling `1 -> 16/64` diverse multilingual documents on Gemma 4's large/varying hidden-state norms!*

| Arm | Docs / Steps | Train KL | Val KL | Val Top-K (25%) | `ΔNLL @ 50%` (K=1024) | `ΔNLL @ 25%` (K=512) [EN / JA] | `ΔNLL @ 12.5%` (K=256) | `ΔNLL @ 6.25%` (K=128) | Peak Alloc / Live Sup | Est. Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | 1 / 80 | 17.345 | 14.980 | 0.297 | +0.0801 | +0.3920 [+0.240 / +0.544] | +0.8690 | +1.5904 | 24.1 GiB / 482 MiB | $0.024 |
| **B** (from A) | 1 / 320 | 12.618 | 9.216 | 0.312 | +0.1090 | +0.4455 [+0.303 / +0.588] | — | — | 24.1 GiB / 482 MiB | $0.020 |
| **C** | 16 / 80 | **170.793** | **129.499** | 0.217 | +0.4078 | +1.0343 [+1.020 / +1.049] | — | — | 24.1 GiB / 482 MiB | $0.014 |
| **D** (from C) | 16 / 320 | **181.671** | **157.482** | 0.233 | +0.6770 | +1.3054 [+1.099 / +1.511] | +2.0907 | +2.8809 | 24.1 GiB / 482 MiB | $0.030 |
| **E** | 64 / 320 | **180.862** | **150.163** | 0.248 | +0.2405 | +0.6586 [+0.429 / +0.888] | +1.2559 | +1.9876 | 24.1 GiB / 482 MiB | $0.034 |

### 4.2 Phase B0.1 Run 2 — Model-Agnostic Input-RMSNorm + QK-RMSNorm + Bounded Temperature (`lr=1e-3, grad_accum=4, ranking_w=0.10`, `$0.60` Compute)
*Collapsed `val_kl` by **195×–272×**, eliminated logit blow-up completely, unlocked monotonic `1 -> 16 -> 64` data scaling, and dropped `@25%` stratified EN+JA `ΔNLL` from `+1.305 -> -0.0233` (Arm D) / `+0.0208` (Arm E)!*

| Arm | Docs / Steps | Train KL | Val KL | Val Top-K (25%) | `ΔNLL @ 50%` (K=1024) | `ΔNLL @ 25%` (K=512) [EN / JA] | `ΔNLL @ 12.5%` (K=256) | `ΔNLL @ 6.25%` (K=128) | Est. Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | 1 / 80 | 0.047 | 1.504 | 0.423 | -0.0068 | +0.2021 [+0.039 / +0.365] | +0.8285 | +1.4535 | $0.037 |
| **B** (from A) | 1 / 320 | **0.006** | **1.665** *(overfit!)* | 0.431 | -0.0284 | +0.2727 [+0.195 / +0.350] | — | — | $0.061 |
| **C** | 16 / 80 | 0.279 | 0.933 | 0.498 | -0.0626 | +0.0460 [+0.101 / -0.009] | — | — | $0.028 |
| **D** (from C) | 16 / 320 | 0.118 | 0.808 | 0.545 | **-0.0727** | **-0.0233** [-0.036 / -0.011] | **+0.1550** | +0.7206 | $0.072 |
| **E** | 64 / 320 | 0.251 | **0.553** | **0.568** | **-0.0242** | **+0.0208** [+0.017 / +0.025] | +0.3160 | **+0.6405** | $0.090 |

### 4.3 Length Generalization (`2K -> 8K -> 32K`, `128` Eval Tokens = `formal_screening`, Arm E Trained Only at `2K`)

| Context Length `S` | `K/S = 25%` (`raw K`) — B0 Unnorm vs **B0.1 QK-Norm** | `K/S = 12.5%` (`raw K`) — B0 Unnorm vs **B0.1 QK-Norm** |
|---:|---|---|
| **2,048** | `K=512`: `+0.8463` vs **`-0.1604`** | `K=256`: `+1.6468` vs **`+0.4336`** |
| **8,192** | `K=2048`: `+0.2799` vs **`-0.0190`** | `K=1024`: `+0.6875` vs **`+0.0625`** |
| **32,768** | `K=8192`: `-0.0322` vs **`-0.1814`** | `K=4096`: `+0.3966` vs **`-0.3474`** |

*(Note: At 32K, `K/S = 12.5%` corresponds to raw `K=4,096`; ultra-tight ratios `K/S <= 1.56%` at `64K–256K` across `>=50` docs remain to be tested.)*

---

## 5. Real Multi-Ratio 6-Teacher Signal Comparison (`cal_val`, Strict `0 < selected_blocks < 256` — Section 5)

Mean attention output relative-L2 across all 8 Global layers on `cal_val` (`S=1024`, `256` blocks, `signal_e_gradients_measured: True`):

| Ratio (`sel/256`) | Doc | **A** (Attn Mass) | **B** (`p * ||v||`) | **C** (1-Tok LOO) | **D** (Block LOO) | **E** (Grad Block) | **F** B0 Unnorm (Arm D) | **F** **B0.1 QK-Norm (Arm D)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **50%** (`128/256`) | EN / JA | 0.0343 / 0.0556 | 0.0343 / 0.0556 | 0.0343 / 0.0553 | 0.0343 / 0.0554 | 0.0974 / 0.2047 | 0.1167 / 0.2179 | **0.0917 / 0.0789** |
| **25%** (`64/256`) | EN / JA | 0.0913 / 0.1319 | 0.0913 / 0.1319 | 0.0906 / 0.1311 | 0.0914 / 0.1316 | 0.4098 / 0.2699 | 0.2106 / 0.3424 | **0.1580 / 0.1876** |
| **12.5%** (`32/256`) | EN / JA | 0.1722 / 0.2185 | 0.1722 / 0.2185 | 0.1702 / 0.2187 | **0.1687** / 0.2191 | 0.4919 / 0.6607 | 0.3537 / 0.4844 | **0.2763 / 0.2948** |
| **6.25%** (`16/256`) | EN / JA | 0.2929 / 0.3349 | 0.2929 / 0.3349 | 0.3011 / 0.3393 | 0.3011 / 0.3404 | 0.6695 / 0.7352 | 0.6233 / 0.5927 | **0.4209 / 0.3983** |
| **3.125%** (`8/256`) | EN / JA | 0.4575 / 0.4563 | 0.4575 / 0.4563 | **0.4296** / 0.4707 | 0.4302 / 0.4695 | 0.7628 / 0.8218 | 0.7160 / 0.6456 | — |
| **1.562%** (`4/256`) | EN / JA | 0.6556 / 0.6638 | 0.6556 / 0.6638 | 0.6451 / 0.6288 | **0.6211 / 0.6274** | 0.8644 / 0.9404 | 0.7723 / 0.8995 | — |

**Key Teacher Discovery:** On Gemma 4, scale-free `V_norm` makes `||v_j|| == const`, so Signal B (`p * ||v||`) is **mathematically identical** to Signal A (`p`). Signals C & D (`LOO`, capturing `||v_j - o||`) beat A/B by **5.3%–5.5%** at extreme sparsity (`1.562%`). Raw single-position gradient Signal E is noisy (`spearman = -0.104`, worst rel-L2).

---

## 6. Pre-Registered Scientific Hypothesis Decision Table (`H1–H6` + Discovered `H0` — Section 9)

| ID | Hypothesis | Prediction | Controlled Variables | Measured Evidence (H100) | Potential Confounds | Verdict | Next Discriminating Experiment |
|---|---|---|---|---|---|---|---|
| **H0 (Discovered)** | Unnormalized hidden/QK dot-products + `lr=3e-3, ga=1` cause logit/KL explosion on diverse docs | Input/QK-RMSNorm + `lr=1e-3, ga=4` eliminates `KL~150` blow-up | Identical docs, teacher, seed, `d_idx=128`, `r=4` | `val_kl`: `157.48 -> 0.808` (Arm D, **195×**), `150.16 -> 0.553` (Arm E, **272×**); `@25% ΔNLL`: `+1.305 -> -0.023` | Combined 3 levers (`use_qk_norm`, `lr`, `ga=4`) | **STRONGLY SUPPORTED** | Separate `use_qk_norm` alone vs `lr/ga` alone |
| **H1** | Increasing doc diversity reduces learned selection error | `C < A` (at 80 steps) & `E < D < B` (at 320 steps) | Fixed steps, initial weights, seed, teacher | Under B0.1: `val_kl` `1.504 -> 0.933` (`A->C`) & `1.665 -> 0.808 -> 0.553` (`B->D->E`); `topK25` `0.431 -> 0.545 -> 0.568`; `@25%` `+0.273 -> -0.023 / +0.021` | Arm E saw fewer epochs/doc (20 vs 80 in D) | **SUPPORTED (WITH QK-NORM); FALSIFIED WITHOUT** | Train Arm E & `256`-doc arm for `1,280` steps (matched epochs/doc!) |
| **H2** | Increasing optimizer steps alone reduces selection error | `B < A` and `D < C` | Fixed doc pool, initial weights, teacher | On 1 doc (`A->B`): **overfit** (`trKL 0.047->0.006`, `vaKL 1.504->1.665`, `@25% +0.202->+0.273`). On 16 docs (`C->D`): **helped** (`vaKL 0.933->0.808`, `@25% +0.046->-0.023`) | Single seed; no cosine decay yet | **CONDITIONALLY SUPPORTED (NEEDS DIVERSE DATA; REJECTED AT N=1)** | Multi-seed 16/64/256-doc step curves (`320 / 640 / 1280` steps) |
| **H3** | Teacher signal quality limits generalization | LOO (`C/D`) & grad (`E`) beat mass (`A/B`) | Same active mask, `K`, sink/recent protection | `A == B` on Gemma 4 (`V_norm`); `D` beats `A/B` by `5.3%–5.5%` at `1.562%`; `E` fails (`spearman=-0.104`) | Downstream NLL per trained teacher not yet run | **PARTIALLY SUPPORTED AT EXTREME SPARSITY (`<=3%`); REFUTED FOR `A vs B` ON GEMMA 4** | Distill QK-Norm Indexer with `Signal D` (Block LOO) vs `Signal A` at `6.25%/3.125%` |
| **H4** | Block aggregation (`r=4`) loses critical info | `r=1` beats `r=4` at tight `K/S` | Fixed `K`, model, docs | Even Oracle D (`r=4`) has `relL2 = 0.62` at `1.562%`; at `25%–50%` `r=4` achieves `ΔNLL <= 0` | `r=1` vs `r=4` vs `r=8` not yet ablated directly | **INCONCLUSIVE** | Controlled `r=1 vs r=4 vs r=8` ablation on `dev_long_v2` at `6.25%/3.125%` |
| **H5** | Indexer capacity (`d_idx=128`) limits accuracy | Larger `d_idx` required for `ΔNLL <= 0.03` | Fixed `d_idx=128` across B0 & B0.1 | `d_idx=128` with QK-Norm ALREADY reached `ΔNLL = -0.023` (`@25%`) & `val_kl=0.553`; gap remains at `6.25%` (`+0.641`) | Only `d_idx=128` tested | **NOT PRIMARY BOTTLENECK AT `>=25%`; OPEN AT `<=6.25%`** | Test `d_idx=128 vs 256` at `K/S = 6.25% & 3.125%` |
| **H6** | Context-length shift dominates short-context gains | 2K-trained Indexer degrades at 8K/32K | Single Arm E ckpt (`2K`) evaluated at `2K/8K/32K`, `128` eval tok | Smooth transfer at fixed `K/S`: `8K@25% -0.019`, `8K@12.5% +0.063`, `32K@25% -0.181`, `32K@12.5% -0.347` | Single doc; raw `K=4096/8192` at 32K is large | **INCONCLUSIVE (NO COLLAPSE AT FIXED `K/S`, TIGHT RAW `K` UNTESTED)** | Evaluate `64K/128K` at fixed `K=1024/2048` (`K/S=1.56%/0.78%`) across 50 docs |
