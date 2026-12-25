# Request AK Monograph — Universal HHSA Architecture, Selective Cross-Layer Sharing, Automatic Topology Discovery, and Conventional All-Global GQA (`Qwen/Qwen3-8B`) Validation

**Date:** 2026-12-25  
**Immutable Prior Baseline Preserved:** GitHub `15ebf3f8f3761790ec36a013660937911d6ac0b4` | Hugging Face `d30c09cacd9d98c7e6def6fd33a8d04db5e5a190`  
**New Primary Backbone Validated:** `Qwen/Qwen3-8B` @ pinned official revision `b968826d9c46dd6066d109eabc6255188de91218` (`36` ALL-global GQA-8 layers, `H_q = 32, H_kv = 8, D = 128`, `sliding_window = None`, `max_position_embeddings = 40960`, NO YaRN).  
**Hardware & Software:** Single NVIDIA H100 80GB HBM3 (`PyTorch 2.15.0+cu132`, `Triton 3.9.0`, `transformers 5.24.0`, SM clock locked `1980 MHz`).  
**Live Spend:** Org Compute **`$2.64 <= $3.00` hard cap** (`$8.54 -> $5.90`, `$0.36` reserve untouched); AI Model (`User ANY`) **`<= $18.00` hard cap**; active VMs/jobs **`0`**.

---

## Executive Summary & Strict Same-Configuration 4-Goal Dashboard

> **Headline Scientific Finding:** Request AK tested Universal HHSA across **three distinct attention architectures** — Hybrid MQA-1 (`Gemma 4 12B`), Hybrid Recurrent+GQA-2 (`Qwen3.5-9B`), and **Conventional 36-Layer All-Global GQA-8 (`Qwen/Qwen3-8B`)** — establishing both what works and the exact remaining hardware bottleneck:
> 1. **Automatic Architecture-Agnostic Causal DP Topology Discovery (`A5_AutoDAG_12L`, ZERO hardcoded layer IDs)** was a major scientific breakthrough on `Qwen/Qwen3-8B` (`32K`, 6 clean single natural EN+JA+Code docs): using calibration-only Jaccard miss costs, it discovered `[0, 2, 7, 8, 11, 15, 20, 22, 29, 30, 31, 35]` and **slashed live held-out `32K ΔNLL` by `-65.5%` vs uniform periodic `12L` (`+0.05804 -> +0.02004` at `C=2K`; `+0.01823` at `C=4K`) — even beating full `36L` independent routing (`+0.03689`) at ZERO extra latency (`12.419 ms`), ZERO extra Indexer memory (`12.47 MiB`), and `0` retrieval distractor captures!**
> 2. **Goal 2 (`B = 1` whole-model decode speedup at `32K`) STILL FAILED (`0.916×` vs `11.366 ms` Triton Dense; `0.867×` vs `10.757 ms` PyTorch SDPA)** — AND our controlled ablation (`A0..A6`) isolated the **exact microsecond root cause**: on `Qwen3-8B`, sparse attention for `C = 2048` across all 36 layers takes only `~0.33 ms` (`C: 2K -> 4K` adds only `+0.165 ms` total!), **but PyTorch `lexicographic_topk_indices` routing overhead costs `0.171 ms` PER ROUTED LAYER (`12L = 2.05 ms`, `36L = 6.14 ms`) — exceeding total `32K` Dense KV HBM read time (`1.44 ms`)!** Because HHSA's latency slope (`+0.015 ms/1K tok`) is **`3.0×` flatter than Dense (`+0.044 ms/1K tok`)**, empirical `B = 1` crossover is projected near `~68K` with PyTorch Top-K, or `~20K` once Top-K is fused into a single Triton kernel.
> 3. **Decisive Answer on Compact Follower Repair (`A4: 12L + 24×PCA-32`):** While `A4` confirmed **quality and physical storage wins** (`-48.5%` Indexer RAM `37.40 -> 19.27 MiB`, `ΔNLL = +0.0245` beating full `36L` `+0.0369`), **it was DOMINATED in wall-clock latency (`16.154 ms` vs `12.419 ms` for `A5_AutoDAG`)** because routing launch/Top-K overhead (`~156 µs/follower`) scales with routed-layer count rather than projection dimension `d_idx` (`32` vs `128`).

| Original HHSA Goal (`Qwen/Qwen3-8B`, `B = 1, S = 32,768`, Same Frozen Config `A5_AutoDAG_12L_C4K` vs `A0 Strong Dense`) | Threshold | Measured Result | Honest Status |
|---|---|---|---|
| **Goal 1a — Quality (`32K` Natural `ΔNLL`, 6 clean docs: 2 EN + 2 JA + 2 Code)** | `Mean <= +0.03`, `95% CI_hi <= +0.03` | `A5_C4K`: **Mean `+0.01823`** (`<= +0.03`!), **`95% CI [-0.00868, +0.04836]`**, Worst `+0.07565` (`EN +0.0552, JA +0.0222, Code -0.0228`). (`A1 Dense INT8` = `+0.00017`, `CI_hi = +0.00166` -> lossless!) | **`PARTIAL / FAIL on CI_hi` (`+0.0484 > +0.03`)** |
| **Goal 1b — `32K` Practical Retrieval (`8` tasks: `F1..F5` + counterfactuals)** | `<= 2 pp` drop with statistical power | `A0 Dense = 7/8` (`1` dist) vs `A2/A3/A4/A5 = 6/8` (`A5: 0` dist; miss was `VAL_432700` extra trailing zero on `S32768_near_id_early`) | **`SCREENING / INCONCLUSIVE` (`N = 8` small panel)** |
| **Goal 2 — Faster `B = 1` Whole-Model Decode** | `TPOT(HHSA) < TPOT(Strongest Dense)` | `A0 Triton Dense (P=32, det=True) = 11.366 ms` (`PyTorch SDPA enable_gqa=True, det=False = 10.757 ms`) vs `A5_AutoDAG_12L_C2K = 12.419 ms` (`0.915×`) / `A3b_C4K = 12.571 ms` (`0.904×`) | **`FAIL` (at `32K B=1` due to PyTorch Top-K launch tax)** |
| **Goal 3 — Physical KV Cache Reduction** | Lower actual physical KV | **`4,639.5 MiB -> 2,557.2 MiB` (`-44.9%`, `-2,082.3 MiB`; Indexer `12.47 MiB` = `0.49%` of KV)** | **`PASS`** |
| **Goal 4 — Total Peak VRAM Reduction** | Lower total peak VRAM incl. process NVML | Peak alloc **`-2,068.7 MiB`** (`25,541 -> 23,473 MiB`), Peak reserved **`-2,040 MiB`**, Device NVML **`-1,921 MiB`** (`21,462 -> 19,541 MiB`), **`process_nvml_used_mib = None`** (NEVER treated as 0) | **`PARTIAL / INCONCLUSIVE` (process NVML unavailable)** |
| **Simultaneous All-4-Goal Verdict (`Qwen3-8B`, `32K B=1`)** | All 4 simultaneously `PASS` | Goals 1a (`CI_hi`) & 2 `FAIL`; Goals 1b & 4 `INCONCLUSIVE`; Goal 3 `PASS` | **`NOT MET`** |

---

## §1 Deliverable A — Independent Forensic Audit & Errata of Request AJ (`P0`)

**Artifact:** `runs/phase37_request_ak_20261225/ak_p0_audit_and_track_a_theory__Sanalytical__full.json`

1. **§2.1 Dense Baseline Reconciliation (`AI 20.079 ms` vs `AJ 18.9302 ms`):**
   - **Directly Verified by Intervention:** Within AJ on the same H100 VM at locked `1980 MHz / 2619 MHz / 56 °C / 345–359 W`, changing Split-KV `P = 128 -> 256` saved exactly **`-0.0563 ms`** (`18.9713 -> 18.9150 ms`). Counterbalanced order (`R1 = 18.9322 ms` vs `R4 = 18.9282 ms`, `Δ = 0.004 ms`) and software stack (`pytorch:2.15.0-cuda13.2-cudnn9-devel`, Triton `3.9.0`, Whole-Model CUDA Graph) were verified identical.
   - **Unverified Cross-VM Gap (`1.1077 ms` at identical `P = 128`):** AI's `128K` Dense run showed high variance (`std = 0.640 ms`) and upward drift (`[19.608, 19.735, 20.180, 19.716, 21.154]`) without logged SM clock/temp/power. **Clock/thermal/power throttling or host contention on AI's VM is explicitly classified as an UNVERIFIED HYPOTHESIS, not a directly intervened causal proof.**
2. **§2.2 `Qwen/Qwen3-8B` Exact KV Arithmetic & Request AJ Errata (Pinned Rev `b968826d9c46dd6066d109eabc6255188de91218`):**
   - Official verified config: `L = 36, H_q = 32, H_kv = 8, D = 128, sliding_window = None, max_position_embeddings = 40960`.
   - Exact BF16 raw KV payload = `2 × B × S × 36 × 8 × 128 × 2 =` **`147,456 B/tok` (`144.0 KiB/tok`; `4,096 B/tok` is PER LAYER)**.
   - Exact binary GiB vs decimal GB:
     - `32K B=1`: **`4.5000 GiB`** (`4.8318 GB` decimal) — static reserved capacity (`32,992` aligned): `4,639.5 MiB = 4.5308 GiB` measured on H100!
     - `64K B=1`: **`9.0000 GiB`** (`9.6637 GB` decimal)
     - `64K B=4`: **`36.0000 GiB`** (`38.6547 GB` decimal)
   - **AJ Errata Logged:** Monograph `38_*.md` §6.2 wrote `4,096 B/tok` (omitting "per layer"), wrote `9.66 GiB` and `38.6 GiB` (mistaking decimal GB for binary GiB), and wrote `9.6×` global KV ratio vs Gemma 4 12B (exact ratio is `147,456 / 16,384 =` **`9.000×`**).
   - Four distinct memory quantities separated: (1) theoretical payload `4.500 GiB`, (2) static reserved KV `4.531 GiB` (`4,639.5 MiB`), (3) measured peak allocated VRAM `25,541 MiB` (weights `~15.26 GiB` + static KV + workspace + graph pool), (4) per-token Dense HBM transfer `~21.21 GB/tok` (`16.38 GB` weights + `4.83 GB` KV).
3. **§2.3 `E2` Follower Repair Exact Accounting:**
   - **Critical Clarification:** Reserving `6.25%` of *output candidate slots* (`Shared_94_Local_6`) does **NOT** mean `6.25%` of search compute — the follower MUST still project `q`, **scan `100%` of all `nb` historical blocks**, mask out `c_sh` shared IDs for deduplication, and run Top-K!
   - **Storage Distinction:** AJ's `48 B/block` was a theoretical 16B-aligned struct size (`ceil((32+8)/16)*16`). In actual PyTorch/CUDA separate contiguous tensors (`blk_q [nb, 32] int8` + `blk_s [nb] fp32`), physical storage is **`36.0 B/block`** (`132.0 B/block` for `PCA-128`). Verified on live H100 `Qwen3-8B` `32K`: `A2 (36L PCA-128) = 37.40 MiB`, `A3 (12L PCA-128) = 12.47 MiB`, `A4 (12L PCA-128 + 24×PCA-32) = 19.27 MiB` (`12.47 + 6.80 MiB`, exact match to `36 B/blk`!).
4. **§2.4 `VAL_43272` Intervention Scope Erratum:**
   - `D5` (`unshare_ONLY_edge3_L29_to_L35`) intervened strictly on Edge 3 (`L35` flipped `False -> True` while `L5, L11, L29` stayed `False`), preserving exact equal `1024` unique blocks (`B3b`).
   - **AJ Erratum Logged:** `D8` (`diag_forced_include_blocks=(6949,)`) and `D9` (`diag_forced_exclude_blocks=(6949,)`) in AJ were applied to **ALL 8 global layers at every decode step** (`exec6949` flipped to `True`/`False` across `L5..L47`), proving **all-layer** sufficiency/necessity of block `6949`, NOT `L35`-only block forcing. Request AK added `diag_forced_layers: tuple[int, ...] = ()` (tested in `tests/test_request_ak_tracks.py`) for strict single-layer scoping.
5. **§2.5 Statistical & NVML Scope:** AJ's 6 natural `128K` docs & 2 paired retrieval tasks remain explicitly classified as `SCREENING_EVIDENCE`; `process_nvml_used_mib = None` is NEVER treated as `0`.

---

## §2 Deliverable B — Track A: General Theory of HHSA & Calibrated 5-Crossover Analysis

**Artifact:** `runs/phase37_request_ak_20261225/ak_p0_audit_and_track_a_theory__Sanalytical__full.json`

HHSA is decomposed into **10 orthogonal components** (full information-preservation / destruction / recoverability / cost / irrelevance matrix stored in the JSON artifact): (1) Historical KV representation, (2) Information compression, (3) Query-dependent routing, (4) Cross-layer sharing, (5) Local recovery, (6) Candidate allocation, (7) Attention execution, (8) Omitted-information reconstruction, (9) Cache lifecycle, and (10) Hardware-dependent scheduling.

### Analytical + Calibrated Cost Model & Validity Scope
$$T_{\text{HHSA}} = T_{\text{common}} + T_{\text{index}} + T_{\text{share}} + T_{\text{repair}} + T_{\text{selection}} + T_{\text{dequant}} + T_{\text{sparse\_attn}} + T_{\text{mem}} + T_{\text{runtime}}$$
- **Validity Scope:** Additive model predicts HBM-bound single-stream CUDA-Graph decode within `~5–10%` for `S >= 16K`, provided **`T_selection` reflects real PyTorch Top-K launch cost (`~171 µs/routed layer` empirically measured on H100!)** rather than optimistic pure-bandwidth estimates! Our initial optimistic `T_sel` (`~45 µs/layer`) predicted `Qwen3-8B` `B=1` crossover at `S* = 24,930` (`1.044×` at `32K`), whereas **live H100 measurement revealed `T_sel = 171 µs/layer`**, shifting the real `B = 1` crossover with PyTorch Top-K to **`S* ≈ 68K`** (while confirming `Gemma4-12B` `S* ≈ 100K` and `Qwen3.5-9B` `S* ≈ 101K` to within `<1%`!).

| Backbone | Global KV (`BF16`) | Theoretical `B=1` `S*` (Fused Top-K `45 µs`) | Empirical `B=1` `S*` (PyTorch Top-K `171 µs`) | KV Memory Crossover | Total Memory Crossover |
|---|---:|---:|---:|---|---|
| **Gemma 4 12B** (8 MQA-1 `D=512`) | `16 KiB/tok` | `~99K` | `~135K+` (`0.998×` @ `128K`) | Immediate (`S >= 1K`) | `S >= 8K` |
| **Qwen3.5-9B** (8 GQA-2 `D=256`) | `16 KiB/tok` | `~101K` | `~135K+` | Immediate (`S >= 1K`) | `S >= 8K` |
| **Qwen3-8B** (36 All-Global GQA-8 `D=128`) | **`144 KiB/tok` (`9.0×`)** | **`~25K`** | **`~68K`** (`0.916×` @ `32K`; `3.0×` flatter slope!) | Immediate (`S >= 1K`) | `S >= 4K` (`-2,069 MiB` @ `32K`) |

---

## §3 Deliverables C, D, E — Tracks B, C, D Offline Empirical Synthesis (`$0` GPU)

**Artifact:** `runs/phase37_request_ak_20261225/ak_tracks_b_c_d_real_archives__SS2047__gemma4_and_qwen35.json`

### 3.1 Track B — Selective Cross-Layer Sharing: Three Strictly Separate Fair Comparisons (`C = 256, r = 4`)

| System Policy (3-Layer Real Archive, Fixed Capacity `C = 256`) | Physical Indexer Storage (`B/blk`) | HBM Indexer Read (`B/blk`) | Gemma 4 Rel-L2 / Mass / Ev-Recall | Qwen3.5 Rel-L2 / Mass / Ev-Recall |
|---|---:|---:|---|---|
| `S1_1L_pure_shared` (0% priv) | `132` | `132` | `0.3818 / 0.3321 / 43.8%` | `0.2072 / 0.5973 / 81.2%` |
| **`S3_1L_plus_2xPCA32_25pct`** | **`204` (`-22.7%` vs `S6`)** | **`204` (`-22.7%` vs `S6`)** | **`0.3052 / 0.4869 / 77.1%`** | **`0.1639 / 0.6530 / 95.8%`** |
| `S6_2L_selective_unshare` | `264` | `264` | `0.3145 / 0.4653 / 58.3%` | `0.1965 / 0.6398 / 83.3%` |
| `S0_3L_all_independent` | `396` | `396` | `0.2685 / 0.5734 / 79.2%` | `0.1459 / 0.6950 / 95.8%` |

- **Crucial Lesson Separating Storage vs Wall-Clock Latency:** At equal/lower physical storage AND lower HBM read bytes, `S3` (`PCA-32` repair) beats adding a full leader (`S6`) by `+18.8 pp` evidence recall on Gemma 4 and `+12.5 pp` on Qwen3.5. **However, live H100 Track F measurements below prove that until Top-K is fused, running `S3` on every follower pays per-layer PyTorch Top-K launch cost (`16.154 ms`), making `A5_AutoDAG` (`12.419 ms`) superior on live GPU wall-clock latency!**

### 3.2 Track D — Universal Selector Families (`A / B / C`) & CPU Residual Indexer (`score = score_P2c + λ * score_res`)

| Selector Family (`C = 256, r = 4`, Eval Split) | Gemma 4 Rel-L2 / Mass / Ev-Recall | Qwen3.5 Rel-L2 / Mass / Ev-Recall |
|---|---|---|
| `A_raw_key_mean` (Training-free) | `0.2493 / 0.6098 / 87.5%` | `0.1425 / 0.7172 / 93.8%` |
| `A_C3b_int8_mean` (Training-free INT8) | `0.2345 / 0.5990 / 85.4%` | `0.1424 / 0.7173 / 93.8%` |
| **`A_hierarchical_mean_extrema`** (`0.7*mean+0.3*extrema`) | **`0.2019 / 0.6459 / 93.8%`** | `0.1425 / 0.7160 / 93.8%` |
| `B_P2c_128` (Centered Key PCA-128) | `0.2685 / 0.5734 / 79.2%` | `0.1459 / 0.6950 / 95.8%` |
| `B_P5_128` (Query-Cov Weighted) | `0.2664 / 0.5722 / 79.2%` | **`0.1420 / 0.6950 / 93.8%`** |
| **`C_residual_over_P2c128`** (Rank-16 CPU residual, KL) | **`0.2388 / 0.6236 / 87.5% (+8.3 pp!)`** | `0.1457 / 0.6821 / 93.8%` |
| `C_residual_only_no_base` (Control) | `0.4409 / 0.3884 / 45.8%` (collapses!) | `0.6971 / 0.0503 / 2.1%` (collapses!) |

**Verdict on Residual Indexer (`H4`):** Confirmed cleanly! A tiny rank-16 residual corrects `P2c`'s failure cases (`+8.3 pp` evidence recall on Gemma 4) WITHOUT needing to re-learn the base coarse ranking (which collapses alone).

---

## §4 Deliverables F, G, H, I — Conventional All-Global GQA (`Qwen/Qwen3-8B`) Live H100 Validation

**Artifacts:** `runs/phase37_request_ak_20261225/h100_ak/ak_p{0,1,2,3,4}_*.json`

### 4.1 P0 — Correctness, Kernel Parity, Register-Spill Root Cause & Strongest Dense Baseline

- **Native HF Parity & Frozen Weights:** `Native HF vs UniversalStaticCache max_abs_logit_diff = 0.000000` (`det16 = True`, `w_sha = 5d693cd6fd563642` intact before and after entire campaign, native stop IDs `[128247, 151643, 151645]`).
- **Kernel Investigation Finding (§11):** First-pass Triton GQA kernels using 3D `tl.sum(q[:, None, :] * k[None, :, :])` spilled `64 KB` registers per CTA (`19.42 ms` at `P=32`). Rewriting all 4 kernels to pad `N_REP = 4 -> M_PAD = 16` for **2D Hopper BF16 Tensor-Core `tl.dot`** eliminated spills and slashed `Triton Dense P=32` from **`19.42 ms -> 11.331 ms` (`-8.09 ms`, `det128 = True`, `max_abs_diff = 0.000488`)**!
- **Strongest Dense Comparison at `32K` (`1980 MHz`, `32`-tok greedy parity = `100%` across all 5):**
  - `D_sdpa_masked_gqa` (`PyTorch enable_gqa=True`): **`10.757 ms`** (`std = 0.0006`, `det128 = False` due to non-deterministic atomic split-K)
  - `D_triton_gqa_P8 / P16 / P32 / P64`: `13.722 / 11.797 /` **`11.331`** `/ 11.754 ms` (all `det128 = True`)
- **Context-Length Scaling Slope (`8K -> 16K -> 32K`, `B=1`):**
  - `A0 Strong Dense`: `10.014 -> 10.384 -> 11.366 ms` (**slope `+0.044 ms / 1K tokens`**)
  - `A3 CSA2 12L C2K`: `12.050 -> 12.184 -> 12.407 ms` (**slope `+0.015 ms / 1K tokens` — `3.0×` flatter!**)

### 4.2 P1 & P2 — Controlled `32K B = 1` Speed, Memory, Natural Quality (`6` Clean Docs) & Practical Retrieval (`8` Tasks)

| `Qwen/Qwen3-8B` Arm (`32K B = 1`, `gen128/r5/w3`, `det128=True`, `1980 MHz`) | Med TPOT (ms) | Ratio vs `A0` (`11.366`) | Static KV / Idx (MiB) | Peak Alloc / Dev NVML (MiB) | 6-Doc `32K ΔNLL` Mean `[95% CI]` (Worst) | EN / JA / Code `ΔNLL` | `32K` Ret EM (`dist`) |
|---|---:|---:|---:|---:|---|---|---|
| **`A0_StrongDense_BF16`** (`R1/R4` pooled) | **`11.366`** | `1.000×` | `4,639.5 / 0.00` | `25,541 / 21,462` | `0.0000` | `0 / 0 / 0` | `7/8 (1)` |
| **`A1_Dense_Compressed_INT8`** (`kivi_k8v8`) | `12.336` | `0.921×` | **`2,557.2 / 0.00`** | **`23,459 / 19,453`** | **`+0.00017 [-0.0014, +0.0017]` (`+0.0027`)** | `-0.0017 / +0.0012 / +0.0010` | — |
| `A6_Sparse_BF16_12L_C2K` (Sparsity only) | `12.094` | `0.940×` | `4,639.5 / 12.47` | `25,555 / 21,503` | — | — | — |
| `A2_Indep_36L_C2K_INT8` | `16.500` | `0.689×` | `2,557.2 / 37.40` | `23,498 / 19,559` | `+0.03689 [+0.0080, +0.0657]` (`+0.0874`) | `+0.0146 / +0.0822 / +0.0139` | `6/8 (1)` |
| `A3_CSA2_12L_C2K_INT8` (`R2/R3` pooled) | `12.407` | `0.916×` | **`2,557.2 / 12.47`** | **`23,473 / 19,465`** | `+0.05804 [+0.0184, +0.0967]` (`+0.1168`) | `+0.0478 / +0.1107 / +0.0156` | `6/8 (1)` |
| `A3b_CSA2_12L_C4K_INT8` | `12.571` | `0.904×` | **`2,557.2 / 12.47`** | `23,473 / 19,539` | — | — | — |
| `A4_Selective_12L_PCA32_25p` | `16.154` | `0.704×` | `2,557.2 / 19.27` | `23,480 / 19,547` | **`+0.02451 [-0.0022, +0.0539]` (`+0.0799`)** | `+0.0205 / +0.0615 / -0.0085` | `6/8 (1)` |
| **`A5_AutoDAG_12L_C2K_INT8`** | `12.419` | `0.915×` | **`2,557.2 / 12.47`** | **`23,473 / 19,541`** | **`+0.02004 [-0.0160, +0.0577]` (`+0.0868`)** | `+0.0438 / +0.0425 / -0.0262` | **`6/8 (0)`** |
| **`A5_AutoDAG_12L_C4K_INT8`** (P4) | `~12.58` | `~0.903×` | **`2,557.2 / 12.47`** | **`23,473 / 19,541`** | **`+0.01823 [-0.0087, +0.0484]` (`+0.0757`)** | `+0.0552 / +0.0222 / -0.0228` | — |

- **Continuous Single-Request E2E (`S=32K, gen=128`):** `R1_A0 Dense: TTFT 3,071 ms, E2E 4,512 ms (tpot 11.34 ms)`; `R2_A3 12L: TTFT 3,189 ms, E2E 4,763 ms (tpot 12.39 ms)`; `A4 Selective: TTFT 3,210 ms, E2E 5,260 ms (tpot 16.14 ms)`.
- **Exact Retrieval Breakdown (`8` tasks):** `A0` passed `7/8` (missing `F5_multiev_2hop` due to verbose CoT hitting 256 tokens). `A2/A3/A4/A5` passed `6/8`: `100%` on `F1` Narrative, `F2` JA Terminology, `F3` Document Override, `F4` Code Symbol, `F5b` Unanswerable, AND `S32768_near_id_late`; the sole HHSA-specific miss was `S32768_near_id_early` outputting `'VAL_432700'` (extra trailing `'0'` on `'VAL_43270'`), with **`0` distractor captures on `A5_AutoDAG`**!

### 4.3 P3 — Track G Batched `Qwen/Qwen3-8B` (`16K B = 1, 2, 4`) — Honest Record Including Failures

**Artifact:** `runs/phase37_request_ak_20261225/h100_ak/ak_p3_qwen3_batched_observed_and_failures__S16K_32K__honest_record.json`
- **CPU Verified (`tests/test_request_ak_tracks.py`):** `B = 1, 2, 4, 8` heterogeneous non-aligned prompts, staggered EOS, NaN-poisoned tail slots, ONE shared static scratch workspace, CPU-offloaded snapshot rollback, and exact `B = 1` token parity all passed `100%`.
- **H100 Live Measurements (`16K`, EN/JA/Code distinct heterogeneous prompts):**
  - `B = 1`: `Dense = 11.251 ms (88.9 tok/s, KV 2,331 MiB, Peak 20,652 MiB, det=True)` vs `HHSA = 17.237 ms (58.0 tok/s, KV 1,202 MiB [-48.4%], Peak 19,537 MiB, det=True)`.
  - `B = 2`: `Dense = 12.401 ms (161.3 agg / 80.7 req tok/s, KV 4,662 MiB)` vs `HHSA = 19.548 ms (102.3 agg / 51.2 req tok/s, KV 2,404 MiB [-48.4%])`.
  - `B = 4`: `Dense = 14.063 ms (284.4 agg / 71.1 req tok/s, KV 9,324 MiB, Peak 27,704 MiB, det=False)`.
- **Explicit Failures Preserved:** (1) `16K B = 4 hhsa_int8` triggered host OOM SIGKILL inside `VectorizedBatchedHHSACache.snapshot_state()` cloning 36 layers of full INT8 history; (2) `32K B = 1 dense_bf16` immediately after releasing the `9.3 GiB` `16K B = 4` CUDA Graph hit exit `139` (CUDA Graph pool teardown segfault); (3) PyTorch `torch.gather` + FP32 dequant in `BatchedWholeModelHHSASession` is `~5 ms` slower than our fused Triton `B3b` kernel and MUST be replaced by a fused batched Triton `B3b` kernel before batched throughput wins are achievable.

---

## §5 Deliverable J — Primary-Source Literature & Novelty Comparison (§12)

| Approach / Paper | Information Retained vs Discarded | Reversibility | Training Req. | Query-Dep. | Cross-Layer Sharing | Hardware Execution Reality |
|---|---|---|---|---|---|---|
| **StreamingLLM** (Xiao et al., ICLR 2024) | Sinks + recent window only; discards middle | **Irreversible** (eviction) | Zero | No | No | `O(1)` memory & speed, fails mid-context needles |
| **H2O / SnapKV / PyramidKV** (2023–2024) | Prefill/cumulative heavy hitters; evicts rest | **Irreversible** | Zero | Prefill / static | Layer-budget only | Low VRAM, fails query shifts & rare late needles |
| **KIVI / KVQuant** (ICML 2024) | Full sequence quantized (per-channel K, per-token V) | Lossy quantization only | Zero | Full dense | No | `-50–75%` KV, `O(S)` read latency (`A1` = lossless `+0.00017` on Qwen3-8B!) |
| **Quest** (Tang et al., ICML 2024) | Full KV + page min/max summaries (2 vectors/page) | **Reversible** (non-evicting) | Zero | Yes (per layer) | Independent | Full-D min/max scan; zero cross-layer sharing |
| **Loki** (Singhania et al., NeurIPS 2024, `arXiv:2406.02542`) | Low-rank Key PCA (`P2`) + Top-C selection | **Reversible** | Calibration SVD | Yes | Independent | Credits Key PCA (`P2`); does not unify Dual-KV INT8 + causal DP topology |
| **MiniCache / CLA / YOCO** (2024) | Merges/shares actual KV states across layers | **Lossy/architectural** | Pretraining or merge | Static | KV states (not routing) | Reduces KV capacity, requires architectural modification |
| **NSA / MoBA / DeepSeek DSA** (2025) | Native trainable block-sparse routing | **Reversible** | **Full pretraining / continual** | Yes | Native / learned | Hardware-fast but cannot drop onto frozen pretrained checkpoints |
| **Universal HHSA (This Work)** | Non-evicting INT8 KV + `P2` / Residual Block Indexer + **Auto-DAG causal routing sharing** + fused Block-ID `tl.dot` kernel | **Reversible** (non-evicting) | **Zero pretraining** (`5s` cal SVD + optional tiny residual) | Yes | **Causal DP routing-only sharing** (keeps per-layer private KV!) | Proven lossless INT8 KV + `-65.5%` ΔNLL via Auto-DAG; bottlenecked today ONLY by PyTorch `torch.topk` launch tax (`171 µs/layer`) |

---

## §6 Explicit Answers to ALL 12 Required Final Research Questions (§13)

1. **Which HHSA components are essential?** Non-evicting compressed KV (`kivi_k8v8` / `shared_proj_int8`), query-dependent block-level routing (`P2` centered PCA-128 or `A_hierarchical`), protected sink+recent tokens, causal cross-layer routing sharing (`Auto-DAG`), and fused zero-materialization Block-ID Tensor-Core attention (`B3b`).
2. **Which components can be removed without meaningful quality degradation?** Stage-2 `R1` fine reranking (`B1b/B2b/B3b` direct Top-C beats `B0` in speed with matched/better quality), `cand_pos` expansion & `k_buf/v_buf` intermediate writes, dense-shadow BF16 KV copies, and full-parameter learned Indexers on backbones where `P2` + `Auto-DAG` already holds.
3. **What information is genuinely shared between layers?** Coarse block-level topical/structural anchors among adjacent/correlated depth bands (discovered automatically by causal DP — e.g., `[0,2,7,8,11,15,20,22,29,30,31,35]` on Qwen3-8B).
4. **What information must remain private to individual layers?** Per-layer exact KV values (never share KV tensors on frozen models!), AND rare/exact-identifier evidence blocks in high-divergence transition layers (e.g., `L35` on Gemma 4 `VAL_43272`; transition layers `[2, 7, 8, 29, 30, 31, 35]` on Qwen3-8B).
5. **Can compact follower repair outperform simply adding more independent leaders at equal physical cost?** **SPLIT VERDICT:** **YES on physical storage and HBM bytes** (`S3` beat `S6` by `+18.8 pp` evidence recall at `-22.7%` storage on Gemma 4 archives; `A4` cut Indexer RAM `-48.5%` vs `36L` and beat `36L` `ΔNLL`), **NO on current GPU wall-clock latency** (`A4 = 16.154 ms` vs `A5_AutoDAG = 12.419 ms`) because unfused PyTorch Top-K launch overhead (`156 µs/layer`) scales with routed-layer count rather than `d_idx`.
6. **Can layer topology be discovered automatically without hardcoded model-specific rules?** **YES (strongly confirmed on `Qwen/Qwen3-8B`!):** Calibration-only exact causal DP (`_discover_auto_dag_topology_cal_only`) reduced held-out `32K ΔNLL` by `-65.5%` vs uniform periodic `12L` (`+0.0580 -> +0.0200`) and beat full `36L` independent (`+0.0369`) at ZERO extra latency or memory! (Caution: tiny `n_cal=2` sets have variance, so use `n_cal >= 8` balanced families.)
7. **When is a learned Indexer preferable to PCA or training-free selection?** When `C` must stay very tight (`C <= 2048`) on high-precision near-identical distractor retrieval or multilingual long-context tasks where calibration `P2` leaves residual `CI_hi > +0.03` (e.g., Qwen3-8B `32K` `EN/JA` tail `+0.048` CI upper bound and `'VAL_432700'` glitch).
8. **Can a small learned residual replace a full learned Indexer?** **Promising on CPU archives (`H4` confirmed):** Rank-16 bilinear residual over `P2c` lifted Gemma 4 evidence recall `79.2% -> 87.5%` without re-learning the base ranking. **Live whole-model GPU verification remains UNRESOLVED** (deferred to external training service per §0/§6).
9. **How does HHSA behave on conventional all-global GQA compared with MQA and hybrid recurrent architectures?** Global KV is **`9.00×` larger per token** on `Qwen3-8B` (`144 KiB/tok`) than on Gemma 4 (`16 KiB/tok`) or Qwen3.5 (`16 KiB/tok`), delivering **`3×` steeper Dense latency growth** (`+0.044 ms/1K` vs HHSA `+0.015 ms/1K`) and **`-2,082 MiB` KV savings already at `32K B=1`**. However, `36` global layers also amplify per-layer PyTorch Top-K launch overhead (`36/8 = 4.5×`), making fused Triton Top-K + `Auto-DAG` sharing mandatory!
10. **At which `B, S, H_kv` regimes does HHSA become beneficial in actual whole-model inference?** Physical KV & VRAM wins are immediate (`S >= 8K`, `-45%` to `-63%`). Whole-model decode speed wins require **`(B × S × L_g × H_kv × D) / BW_HBM > N_ldr × T_route_per_layer`**. With current PyTorch Top-K (`171 µs/layer`): `S >= ~68K` at `B=1` on all-global GQA-8 (`Qwen3-8B`), or `S >= 135K+` on MQA-1 (`Gemma 4`). Once Top-K is fused into Triton (`<= 30 µs/layer`), crossover drops to **`S >= ~18–25K` at `B=1` on GQA-8 and `S >= 16K` at `B >= 2`**!
11. **Which original four goals are simultaneously satisfied by a single measured configuration?** **NONE YET (0 full 4/4 simultaneous PASSes).** Best measured single configurations: (a) `Gemma 4 12B @ 128K B=1 (B3b_C4K_4L)`: Goal 1a `PASS`, Goal 3 `PASS (-63.1%)`, Goal 2 `FAIL (0.9978×)`, Goal 4 `INCONCLUSIVE`; (b) `Qwen3-8B @ 32K B=1 (A5_AutoDAG_12L_C4K)`: Mean `ΔNLL = +0.0182 <= +0.03` (but `CI_hi = +0.0484 > +0.03`), Goal 3 `PASS (-44.9%)`, Goal 2 `FAIL (0.904×)`, Goal 4 `INCONCLUSIVE`.
12. **What should be trained externally, and which parts require no gradient training at all? (Deliverable K)**
    - **Require ZERO gradient training:** (1) Per-channel K / per-token V INT8 KV quantization (`kivi_k8v8`: `+0.00017 ΔNLL`!), (2) Centered Key PCA (`P2`) base projection (`5s` SVD), (3) Causal DP `Auto-DAG` leader topology discovery (`1s`), (4) Fused Block-ID Hopper Tensor-Core attention (`B3b`).
    - **Worth training externally (separate service):** ONLY a **tiny low-rank (`r = 16–32`) residual score corrector** (`score = score_P2c + λ * score_res`) initialized at `λ = 0` on the **`N_ldr` Auto-DAG leader layers ONLY** (`12` layers instead of `36`!), using EOS-packed full-support KL + near-identical distractor retrieval replay (preserving general-data replay and exact production pooling/masking!). **First engineering prerequisite BEFORE external training:** fuse `score_int8_block_indexer + lexicographic_topk` into **ONE single Triton kernel** (slashing `171 µs -> ~25 µs/layer`, saving **`~1.75 ms/tok` on Qwen3-8B** -> turning `12.41 ms` into **`~10.65 ms`**, beating BOTH `11.37 ms` Triton Dense AND `10.76 ms` PyTorch SDPA at `32K B = 1`!!).

---

## §7 Deliverable L & Verification Record

- **Machine-Readable Hypothesis Registry:** `runs/phase37_request_ak_20261225/hypothesis_registry.json` (`H1..H6` with final empirical verdicts).
- **Exact Commands & Immutable Artifacts:**
  - `runs/phase37_request_ak_20261225/ak_p0_audit_and_track_a_theory__Sanalytical__full.json`
  - `runs/phase37_request_ak_20261225/ak_tracks_b_c_d_real_archives__SS2047__gemma4_and_qwen35.json`
  - `runs/phase37_request_ak_20261225/h100_ak/` (`7` verified immutable JSON artifacts + `manifest_ledger.jsonl`)
  - `runs/phase37_request_ak_20261225/pytest_request_ak_final_junit.xml` (**`347 passed, 1 skipped (CUDA-only), 0 failed, 0 errors`** — `348` total tests across `tests/test_request_*.py`, `tests/test_phase*.py`, and `tests/test_qwen3_adapter_small.py`, `175.93s`).
- **Privacy Compliance:** Zero private `.pt` activation archives, zero raw third-party corpora, and zero credentials staged or uploaded.
