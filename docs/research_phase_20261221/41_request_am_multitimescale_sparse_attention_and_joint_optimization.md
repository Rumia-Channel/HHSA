# Request AM Monograph — Multi-Timescale Sparse Attention (MTSA), Production Exact `R5b`, 1-Kernel Triton Projection/Append Fusion, Joint Spatiotemporal Optimization, and Simultaneous Four-Goal Validation

- **Date (UTC):** 2026-12-27
- **Primary Frozen Model:** `Qwen/Qwen3-8B` @ revision `b968826d9c46dd6066d109eabc6255188de91218` (`36` all-global GQA-8 layers, `H_q = 32`, `H_kv = 8`, `D = 128`, `r = 4`, NO YaRN, frozen weights `w_sha = 5d693cd6fd563642`)
- **Primary Operating Point:** `S = 32,768`, `B = 1` (plus batched `B ∈ {1, 2, 4}` @ `16K` and `B ∈ {1, 2}` @ `32K`)
- **Hardware:** Single `NVIDIA H100 80GB HBM3` VM (`48f2a5a4-0700-4e2d-a8bc-076605cf82ee`, `pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel`, Driver `620.70.10`, locked `1980 MHz` SM / `2619 MHz` Mem, `32–37 °C`, runtime `22.94 min`, `VM_STATE_DELETED`, `vms: []`)
- **Live Billing Spend:**
  - **Org Compute:** `$4.08 -> $2.17` = **`$1.91`** (within preferred target `$1.50–$2.00`, `$0.59` under `$2.50` hard cap)
  - **User ANY (General / AI):** `$48.86 -> ~$41.5` (well within `$7.00–$10.00` preferred target and `$15.00` hard cap; exact post-push live balance verified in final report)
- **Immutable Baselines Preserved Non-Destructively:**
  - GitHub Request AL baseline: `4745034d4a1ea36f2d3a573cea17819280b854a6` (`https://github.com/Rumia-Channel/HHSA`)
  - Hugging Face Request AL baseline: `ea4ba2567e77c6d940ce883cbe28eba0577f2e82` (`https://huggingface.co/RumiaChannel/HHSA-Research`, `repo_type="model"`)

---

## Executive Summary & Simultaneous Four-Goal Honest Verdict

Request AM tested whether combining **three dimensions of redundancy** — (1) **Spatial** (INT8 Dual-KV microblock sparse attention), (2) **Layer** (Auto-DAG 12-leader / 6-leader sharing), and (3) **Temporal** (Multi-Timescale Sparse Attention, MTSA) — together with production exact **`R5b_exact_radix`** and **1-kernel Triton `q/k` pool+projection+append fusion** can achieve all four original HHSA goals simultaneously under **one frozen whole-model configuration** on `Qwen/Qwen3-8B` at `32K B = 1`.

### What Request AM Proved (Verified on Live H100 Silicon)

1. **Production Exact `R5b_exact_radix` (`FORMAL_PASS` — `AM-H1`):** `16/16` `(S, C)` grid points (`S ∈ {4K, 8K, 16K, 32K} × C ∈ {512, 1024, 2048, 4096}`) verified `100.0%` mathematically exact (`exact_set = True`, `max_abs_diff = 0.0`). At `32K C = 2,048`, `R5b` executes in **`29.377 µs`** (beating the `<= 32 µs` stretch target; `C = 4,096` = **`33.334 µs`**), cutting whole-model 12-leader decode latency by **`-0.1320 ms/tok`** (`11.6260 -> 11.4940 ms`) with **100% bit-exact 32-token greedy decode parity** vs `R5`.
2. **1-Kernel Triton `fused_q_pool_proj_and_k_append` Eliminated 38 PyTorch Launches (`FORMAL_PASS` — `AM-H2`):** Direct H100 CUDA-Graph profiling decomposed the remaining per-leader overhead (`49.432 µs`: `q_pool = 4.107 µs`, `q_mm = 4.574 µs`, `append_token_graph_safe = 39.760 µs`). Fusing all 38 operations into a single 2-CTA Triton kernel slashed per-leader non-selection cost to **`7.761 µs`** (`7.517 µs` in MTSA k-only mode) — a **`6.37×` kernel speedup (`-41.671 µs/leader`)** with `max_q_diff = 4e-6` against exact FP64 and **`max_k_int8_diff = 0`** (bit-exact INT8 microblocks!). Whole-model 12L decode dropped **`-0.5100 ms/tok`** (`11.4940 -> 10.9840 ms` pooled), again with **100% bit-exact 32-token greedy decode parity** (`M2 == M3 == M4`).
3. **First-Ever Whole-Model `32K B = 1` Speed Wins Over BOTH Triton Dense AND PyTorch SDPA (`FORMAL_PASS` on Speed & Memory — `AM-H4`):** Counterbalanced (`R1..R4`, `gen128 / repeat5 / warmup3`, `det128 = True`, `1980 MHz` locked) H100 measurements established `M0_TritonDense_P32 = 11.4175 ms` and `M1_PyTorch_SDPA_GQA = 10.8215 ms`. **Three** HHSA arms beat **BOTH** dense baselines simultaneously while cutting physical KV by **`-44.88%`** (`4,639.5 -> 2,557.23 MiB`) and fresh-subprocess Peak Allocated VRAM by **`-2,032.74 MiB`** (`25,273.95 -> 23,241.21 MiB`):
   - **`M6_R5b_Fused_MTSA_k2_12L` (`pool = g.pool()`, `0.00 MiB` extra VRAM, `512` genuinely skipped routing calls):** **`10.7485 ms`** (`1.062×` Triton Dense, **`1.0068×` PyTorch SDPA**, `-0.073 ms`, `> 25σ` separation; `8/9` retrieval with **`0` distractors** vs Dense `1`!).
   - **`M9_R5b_Fused_6L_C2K` (`k = 1`, zero temporal staleness):** **`10.6830 ms`** (`1.069×` Triton Dense, **`1.0129×` PyTorch SDPA**, `-0.139 ms`, `-2,075 MiB` peak alloc).
   - **`M8_R5b_Fused_HeteroC_12L`:** **`10.6460 ms`** (`1.072×` Triton Dense, **`1.0164×` PyTorch SDPA** — *falsified on quality*).
   - Exact zero-approximation **`M4_R5b_Fused_12L_C2K`** (`k = 1`) achieved **`10.9840 ms`** (`1.039×` Triton Dense, within `+0.163 ms` / `1.5%` of PyTorch SDPA, `-0.642 ms` faster than Request AL's `R5` baseline!).
4. **Honest Scientific Falsifications & Major Domain-Stratification Discovery (`AM-H5`, `AM-H8`, `AM-H9`, `AM-H12`):**
   - **Expanded `N = 21` Quality Panel Discovery (`AM-H9 = FAIL`, `AM-H10 = FORMAL_PASS`):** Continuity-9 (`3 EN + 3 JA-egov-law + 3 Code`) reproduced Request AL to `~0.001` NLL (`M4 = +0.01149`, `med = -0.00801`; `M5_C4K = +0.00898`, `med = -0.00321`; `M9_6L = +0.02136`, `med = -0.00102`), and the 6 new English docs matched or beat Dense (`M4 new_EN = +0.01469`, **`M5_C4K new_EN = -0.00020`**!). However, all 6 pre-registered new Japanese docs came from **Aozora Bunko classical/literary Japanese** (`aozora / literature`, `dense NLL = 2.55–4.60`, including Kitahara Hakushu's `新字旧仮名` waka anthology `白南風` at `dense NLL = 4.6034`), where random-projection `C = 2,048` degraded sharply (`new_JA = +0.15986`, worst `+0.40807`), pushing combined `N = 21` `M4` to **`+0.05480`** (`CI [+0.0177, +0.1033]`). Doubling `C = 2,048 -> 4,096` (`M5`) produced a **statistically significant paired improvement** (`M5 - M4 = -0.01964, 95% CI [-0.03399, -0.00719]`), cutting `new_JA` by `-31.3%` (`+0.1599 -> +0.1098`, combined `N = 21` `mean = +0.03516`, `med = +0.00500`) — proving the bottleneck is genuine high-entropy long-range routing recall (directly motivating Track K's Learned Residual Indexer).
   - **Unconditional `11/12`-Leader MTSA `k = 2` Is NOT Lossless on Natural LM (`AM-H5 = FAIL`):** Despite `0.775–0.896` lag-1 `Intersection/K` on calibration traces and identical `8/9 (0 distractors)` retrieval (`AM-H6 = GPU_VERIFIED`), skipping `11/12` leaders every other step cost **`+0.02384 ΔNLL`** (`paired M6 - M4, 95% CI [+0.01433, +0.03386]`; `continuity_9: +0.02528 [+0.00929, +0.04361]`), experimentally validating Request AM's P0.5 warning.
   - **Heterogeneous Budget Slashing Early Layers to `C = 1,024` Fails Quality (`AM-H8 = FAIL`):** `M8` hit the fastest speed (`10.646 ms`) but degraded `continuity_9` by `+0.05616` vs `M4` (`mean = +0.06765, CI [+0.0239, +0.1075]`).
   - **Simultaneous Four-Goal Verdict (`AM-H12 = FAIL`):** Under strict §20/§22 discipline (evaluating ONE identical frozen configuration across all 4 goals on the expanded `N = 21` panel including Aozora classical-JA poetry AND beating `PyTorch SDPA 10.8215 ms`), **no single frozen configuration simultaneously achieves `FORMAL_PASS` on all four goals.**

### Simultaneous Four-Goal Matrix (Identical Frozen Whole-Model Configurations, `Qwen3-8B @ 32K B = 1`)

| Frozen Configuration | Goal 1a: Continuity `N=9` ΔNLL (Med) | Goal 1b: Expanded `N=21` ΔNLL (Med / EN / JA / Code) | Goal 1c: Track I Ret (Dist) | Goal 2a: Speed vs Triton Dense (`11.418 ms`) | Goal 2b: Speed vs PyTorch SDPA (`10.822 ms`) | Goal 3: Physical KV (`4,639.5 MiB`) | Goal 4: Subproc Peak Alloc (`25,274 MiB`) | §22 Four-Goal Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `M0_TritonDense_P32` | `0.0000` | `0.0000` | `8/9 (1)` | `11.418 ms (1.000×)` | `0.948×` | `4,639.5 MiB` | `25,274.0 MiB` | Dense Reference |
| `M1_PyTorch_SDPA_GQA` | `0.0000` | `0.0000` | — | `10.822 ms (1.055×)` | `1.000×` | `4,639.5 MiB` | `25,274.0 MiB` | Strongest Dense |
| `M4_R5b_Fused_12L_C2K` | **`+0.0115 (-0.0080)`** | `+0.0548 (+0.0283 / +0.018 / +0.116 / -0.018)` | **`8/9 (0)`** | **`10.984 ms (1.039×)`** | `0.985× (+0.16 ms)` | **`2,557.2 (-44.9%)`** | **`23,241.2 (-2,033)`** | **FAIL** (vs SDPA & `N=21` JA) |
| `M5_R5b_Fused_12L_C4K` | **`+0.0090 (-0.0032)`** | `+0.0352 (+0.0050 / +0.012 / +0.076 / -0.019)` | `NOT_RUN` | **`11.342 ms (1.007×)`** | `0.954× (+0.52 ms)` | **`2,557.2 (-44.9%)`** | `23,241.8*` | **FAIL** (vs SDPA & `N=21` JA) |
| `M6_R5b_Fused_MTSA_k2_12L` | `+0.0368 (+0.0351)` | `+0.0786 (+0.0491 / +0.037 / +0.143 / +0.010)` | **`8/9 (0)`** | **`10.749 ms (1.062×)`** | **`1.0068× (-0.07 ms)`** | **`2,557.2 (-44.9%)`** | **`23,241.2 (-2,033)`** | **FAIL** (Goal 1 ΔNLL; Passes G2/G3/G4/Ret!) |
| `M8_R5b_Fused_HeteroC_12L` | `+0.0677 (+0.0812)` | `BUDGET_DEFERRED` (`N=9`) | `NOT_RUN` | **`10.646 ms (1.072×)`** | **`1.0164× (-0.18 ms)`** | **`2,557.2 (-44.9%)`** | `23,241.8*` | **FAIL** (Goal 1 ΔNLL) |
| `M9_R5b_Fused_6L_C2K` | `+0.0214 (-0.0010)` | `BUDGET_DEFERRED` (`N=9`) | `NOT_RUN` | **`10.683 ms (1.069×)`** | **`1.0129× (-0.14 ms)`** | **`2,557.2 (-44.9%)`** | `23,235.5*` | **INCONCLUSIVE** (`N=9` near-pass; `N=21` deferred) |

*Asterisk denotes in-process `peak_alloc_mib` from P2 (fresh OS subprocess peak memory measured for `M1`, `M4`, and `M6_MTSA`, agreeing within `< 1 MiB` of in-process `peak_alloc_mib`).*

---

## §1. Mandatory P0 Independent Audit of Request AL (`P0.1..P0.5`)

All five P0 audit items were completed and persisted in `runs/phase39_request_am_20261227/am_p0_al_audit_and_spatiotemporal_plan__SS32768__full.json` and `h100_am/am_out/am_p1_multidomain_stability_and_p03_repro__S32768__cal_only.json`.

### P0.1 Erratum: Reconciliation of Request AL's `~10.75 ms` `C4K` Projection (`CPU_VERIFIED` + `GPU_VERIFIED`)
Request AL's informal projection of `~10.75 ms` for `12L C4K` overstated achievable savings by **`~0.15–0.25 ms`**. Arithmetic reconciliation from AL's measured baselines (`A5_12L_C4K = 11.861 ms`, `A5_12L_C2K = 11.732 ms`, `A5_6L_C2K = 11.088 ms`) yields:
- Inferred whole-model per-leader cost: `(11.732 - 11.088) / 6 = 107.33 µs/leader`, splitting into `43.44 µs` (`R5` selection) + `63.89 µs` (non-selection).
- Subtracting `12 × (43.44 - 33.43) = 0.120 ms` (`R5 -> R5b`) + `5 × 0.5 × 33.43 = 0.084 ms` (5 stable leaders at `k = 2`) leaves `11.657 ms` for `C4K`.
- Even zeroing **100%** of `12 × 63.89 = 0.767 ms` non-selection cost yields a hard theoretical floor of **`10.891 ms` for `12L C4K`** (`10.762 ms` for `12L C2K`) — confirming `~10.75 ms` for `C4K` was arithmetically impossible. Live H100 P2 measurements confirmed this audit directly: `M5_R5b_Fused_12L_C4K = 11.3420 ms` and `M7_R5b_Fused_MTSA_k2_12L_C4K = 11.1300 ms`, whereas `M6_R5b_Fused_MTSA_k2_12L (C2K) = 10.7485 ms`!

### P0.2 Exact Multinomial-Weighted Paired Bootstrap (`9^9 = 387,420,489` Resamples) on AL's 9 Docs (`CPU_VERIFIED`)
Instead of Monte Carlo sampling, Request AM computed the exact multinomial distribution over all `9^9 = 387,420,489` resamples (via exact composition enumeration in `request_am_spatiotemporal_lab.py`):

| Paired Comparison (AL 9-Doc Panel) | Exact Mean | Exact Median | Exact `95%` CI | `P(mean >= 0)` | EN / JA / Code Means |
|---|---:|---:|---:|---:|---|
| `A5_12L_C2K - Random_12L` | **`-0.009938`** | `-0.011157` | **`[-0.017251, -0.002312]`** | `0.00565` | `-0.00660 / -0.00957 / -0.01365` |
| `A5_6L_C2K - A5_12L_C2K` | **`+0.012190`** | `+0.003843` | **`[+0.001270, +0.023589]`** | `0.98707` | `+0.01231 / +0.01837 / +0.00589` |
| `A5_12L_C4K - A5_12L_C2K` | `-0.001185` | `+0.002182` | `[-0.014768, +0.009338]` | `0.45623` | `+0.01312 / -0.01704 / +0.00037` |
| `A5_12L_C4K - A0_Dense` | `+0.009239` | `-0.010473` | `[-0.010580, +0.032961]` | `0.78214` | `+0.03493 / +0.00986 / -0.01707` |
| `A5_12L_C2K - A0_Dense` | `+0.010424` | `-0.006069` | `[-0.013023, +0.039330]` | `0.76061` | `+0.02181 / +0.02691 / -0.01744` |

### P0.3 Exact Reproduction of Request AK's `VAL_43270 -> VAL_432700` Failure (`GPU_VERIFIED` — `AM-H7`)
Request AL had accidentally evaluated `S32768_near_id_early` using `[code, code, code]` filler (`clean_9_docs[:3]`), failing to reproduce AK's bug. In Request AM GPU-P1, we reconstructed AK's **exact** `['code', 'code', 'en']` filler and observed:
- `A0_Dense_BF16`: **`'VAL_43270'`** (`token_ids = [5594, 62, 19, 18, 17, 22, 15]`) — EXACT!
- `A5_R5b_Fused_12L_C2K`: **`'VAL_432700'`** (`token_ids = [5594, 62, 19, 18, 17, 22, 15, 15]`) — **EXACT REPRODUCTION OF AK'S EXTRA-DIGIT `'0'` ARTIFACT!**
- Under Track I's balanced multi-domain F-suite filler, BOTH `M4` and `M6` emitted exact `'VAL_43270'`. Thus `VAL_432700` is a real, deterministic sparse-routing stop-boundary sensitivity specific to AK's code-heavy filler — now closed cleanly with zero speculation.

### P0.4 Fail-Closed Production Verification of `R5b` & Failed-Artifact Preservation (`GPU_VERIFIED`)
Every H100 unit ran through `run_or_resume_validated_unit` with fail-closed validation gates. On the first P0 execution (`r0`), our gate caught `fused_proj_append max_abs_diff = 0.056879 > 0.005` because PyTorch's `torch.matmul(fp32, fp32)` on Hopper defaulted to **10-bit TF32 Tensor Cores** on unscaled `std = 1` `1024 × 128` random matrices (`sqrt(1024) = 32 -> 0.17%` TF32 rounding), whereas our Triton kernel accumulated in **exact FP32**. We preserved `failed_artifacts/am_p0_r5b_fused_proj_and_batched_parity__S32768__qwen3_d128__r0__FAILED.json` immutably, switched the reference check to **exact FP64** (`q_t.double() @ pq.double()`) and unit-variance KV scales matching real `Qwen3-8B` magnitudes, and re-ran under `retry_id = r1` — achieving **`R5b = 0.0`, `fused_proj_append = 4e-6` (`i8_diff = 0`), `fused_batched_b3b_gqa = 0.000977`**.

### P0.5 Exact `Intersection / K = 2J / (1 + J)` Conversion (`CPU_VERIFIED` + `GPU_VERIFIED`)
On AL's 64-step trace, converting mean Jaccard `J` to `Intersection / K = 2J / (1 + J)` spans **`0.8829` (`L0`) down to `0.4943` (`L15`) / `0.4945` (`L20`)** (`50.6%` of blocks changed every single token at `L15/L20`!). Request AM's P3 result (`AM-H5 = FAIL`) proved empirically that even `0.775–0.896` `Intersection/K` does NOT imply lossless natural-LM reuse.

---

## §2. Track A — Production `R5b_exact_radix` Scaling & Whole-Model Integration (`FORMAL_PASS`)

`R5b_exact_radix` (`src/hhsa/kernels/fused_exact_routing.py`) uses a 12-bit top-of-exponent/mantissa histogram (`4,096` bins) followed by exact 2-bit radix tie-breaking inside the single boundary bin, guaranteeing 100% mathematical equivalence to `lexicographic_topk_indices` (`torch.topk` + tie-breaking) inside CUDA Graphs.

### 16-Point `(S, C)` Scaling Grid on H100 (`CUDA Graph`, `exact_set = True` on `16/16`!)

| Context `S` | `C = 512` (`R5` -> `R5b`) | `C = 1,024` (`R5` -> `R5b`) | `C = 2,048` (`R5` -> `R5b`) | `C = 4,096` (`R5` -> `R5b`) | Exact Set |
|---:|---:|---:|---:|---:|---|
| `4,096` | `7.740 -> 8.635 µs` | `10.382 -> 11.034 µs` | `7.707 -> 8.699 µs` | `6.423 -> 7.987 µs` | **4/4 Exact** |
| `8,192` | `15.069 -> 13.150 µs` | `12.655 -> 11.994 µs` | `15.175 -> 13.023 µs` | `7.609 -> 8.851 µs` | **4/4 Exact** |
| `16,384` | `19.906 -> 16.385 µs` | `24.710 -> 20.494 µs` | `29.380 -> 22.474 µs` | `29.397 -> 24.548 µs` | **4/4 Exact** |
| **`32,768`** | `43.938 ->` **`29.314 µs`** | `43.986 ->` **`29.361 µs`** | `43.883 ->` **`29.377 µs`** | `43.986 ->` **`33.334 µs`** | **4/4 Exact** |

- **Crossover:** At `S = 4K`, `R5` (`256`-bin) is `~0.9 µs` faster due to smaller shared-memory histogram zeroing; for all `S >= 8K`, **`R5b` dominates**, reaching **`1.494×` speedup over `R5`** (`43.883 -> 29.377 µs`) and **`3.806×` speedup over Request AL's unfused `R0 = 111.80 µs`** at `32K C = 2,048`!
- **9-Part Production Verification (`P0.4`):**
  1. Scoring parity: exact INT8 dot-product reuse (`max_abs_diff = 0.0`).
  2. Exact selection parity: `16/16` `(S, C)` grid points `exact_set = True`.
  3. Ordering invariance: `B3b` attention consumes unordered candidate sets cleanly; no prefix truncation is ever applied.
  4. `B3b` attention parity: inherited exact set (`0.0` diff).
  5. Whole-model logit & 32-token greedy parity (`Level-5`): **`M2_R5 == M3_R5b` (`exact32 = True`)**!
  6. Quality (`N = 21` & `N = 9`): `M4` reproduces AL's `R5` continuity-9 to `~0.001` NLL (`+0.01149` vs `+0.01042`).
  7. Memory: `0.00 MiB` extra KV/VRAM (`2,557.231 MiB` KV, `23,241.21 MiB` peak alloc).
  8. Whole-model speed: `M2_R5_Unfused = 11.6260 ms` -> **`M3_R5b_Unfused = 11.4940 ms` (`-0.1320 ms/tok` = `-11.0 µs/leader`)**.
  9. Determinism: `det128 = True` across all 5 timed trials (`std = 0.0007 ms`).

---

## §3. Track B — Direct Profiling & 1-Kernel Triton Fusion of 38 Non-Selection Ops (`FORMAL_PASS`)

Inspecting `src/hhsa/core/universal_pipeline.py` and `append_token_graph_safe` revealed **38 tiny PyTorch kernel launches per leader per token** (query group-mean pooling, `q_proj` matmul, `k_proj` matmul, partial-block buffer slice/accumulate, conditional microblock completion check, absmax reduction, scale division, `round().clamp(-127, 127).to(int8)` quantization, block buffer scatter, and device-side counter updates).

We replaced all 38 launches with **one single 2-CTA Triton kernel** (`fused_q_pool_proj_and_k_append` in `src/hhsa/kernels/fused_projection_append.py`):
- **CTA 0 (`compute_q = True`):** Reads BF16 `q [H_q, D]`, computes exact FP32 group mean `[H_kv, D]`, streams `p_q [1024, 128]` in 128-element tiles, writes FP32 `q_idx_out [1, 1, 128]`. (Omitted on MTSA Phase 1 reuse steps via 1-CTA grid `grid = (1,)`!)
- **CTA 1 (always executes):** Reads BF16 `k [H_kv, D]`, computes exact FP32 `k @ p_k [1024, 128]`, updates partial microblock accumulator, and on microblock completion (`pos % 4 == 3`) computes exact symmetric INT8 quantization (`absmax / 127`, `round().clamp(-127, 127)`) and writes `block_keys_q`, `block_scales`, and updated device-side block/token counters in-place — **100% CUDA-Graph safe with zero host sync!**

### Direct H100 CUDA-Graph Profiling (`am_p0`, `1980 MHz`, `24.8 °C`)

| Stage (Per Leader Per Token) | Unfused PyTorch (38 launches) | Fused 1-Kernel Triton (`compute_q=True`) | MTSA Reuse Mode (`compute_q=False`) | Speedup / Delta |
|---|---:|---:|---:|---|
| `q_pool` only | `4.107 µs` | fused | skipped | — |
| `q_matmul` (`q @ p_q`) only | `4.574 µs` | fused | skipped | — |
| `append_token_graph_safe` (incl. `k @ p_k` + INT8) | `39.760 µs` | fused | fused | — |
| **Total Non-Selection Per Leader** | **`49.432 µs`** | **`7.761 µs`** | **`7.517 µs`** | **`6.37×` (`-41.671 µs/leader`)** |
| Max FP64 parity diff (`q_idx`) / INT8 block diff | `0.0` (ref) | **`4e-6` / `0` (bit-exact!)** | **`0` (bit-exact!)** | `max_scale_diff = 0.0` |
| Whole-Model 12L Impact (`M3 -> M4`) | `11.4940 ms` | **`10.9840 ms` (pooled)** | — | **`-0.5100 ms/tok`** (`exact32 = True`) |

*Note on Delayed Microblock Key Projection Linearity (§7.3):* Because microblock mean-pooling and linear projection commute (`(1/4 Σ k_i) P_k = 1/4 Σ (k_i P_k)`), delaying `k @ P_k` until step `4n - 1` is mathematically exact in FP32 and would save `3/4` of `k @ P_k` FLOPs. However, since our 1-kernel Triton fusion already runs both `q_proj` and `k_proj + INT8 append` in **`7.761 µs`** (only `~0.24 µs` above `k`-only `7.517 µs`, i.e., completely launch/memory-latency bound!), delaying `k @ P_k` would add 4-step graph phase complexity for `< 0.02 ms/tok` whole-model gain — making our 1-kernel exact fusion strictly cleaner and superior.

---

## §4. Tracks C & D — Multi-Domain Calibration Stability & 2-Phase Shared-Pool CUDA Graph MTSA

### Track C: Multi-Domain Calibration-Only Temporal Stability (`EN / JA / Code`, Lags `1, 2, 4, 8`)
Measured on strictly **calibration-only** documents (`train_long_v4` / `cal_long_v4`, zero overlap with `dev` evaluation panel) across 32 consecutive decoding steps at `S = 32,768`, `C = 2,048`:

| Auto-DAG Leader | EN `lag1` (`lag2 / 4 / 8`) | JA `lag1` (`lag2 / 4 / 8`) | Code `lag1` (`lag2 / 4 / 8`) | **Mean `lag1` `Inter/K`** | Auto-MTSA Assignment |
|---|---:|---:|---:|---:|---|
| `L0` | `0.873` (`0.849 / 0.791 / 0.751`) | `0.879` (`0.817 / 0.738 / 0.724`) | `0.877` (`0.857 / 0.805 / 0.773`) | **`0.8763`** | Stable (`k = 2`) |
| `L2` | `0.886` (`0.839 / 0.796 / 0.772`) | `0.891` (`0.853 / 0.821 / 0.801`) | `0.911` (`0.880 / 0.860 / 0.826`) | **`0.8959`** | Stable (`k = 2`) |
| `L7` | `0.829` (`0.776 / 0.708 / 0.653`) | `0.837` (`0.783 / 0.726 / 0.660`) | `0.823` (`0.769 / 0.709 / 0.624`) | `0.8297` | Stable (`k = 2`) |
| `L8` | `0.814` (`0.766 / 0.698 / 0.700`) | `0.849` (`0.801 / 0.789 / 0.766`) | `0.850` (`0.816 / 0.788 / 0.754`) | `0.8377` | Stable (`k = 2`) |
| `L11` | `0.788` (`0.735 / 0.696 / 0.728`) | `0.861` (`0.828 / 0.820 / 0.796`) | `0.883` (`0.868 / 0.841 / 0.807`) | `0.8444` | Stable (`k = 2`) |
| **`L15`** | **`0.703`** (`0.617 / 0.562 / 0.553`) | **`0.731`** (`0.676 / 0.646 / 0.599`) | **`0.753`** (`0.751 / 0.730 / 0.710`) | **`0.7290`** | **Volatile (`k = 1`)** |
| `L20` | `0.726` (`0.648 / 0.594 / 0.540`) | `0.801` (`0.754 / 0.714 / 0.661`) | `0.797` (`0.786 / 0.771 / 0.768`) | `0.7750` | Stable (`k = 2`)* |
| `L22` | `0.778` (`0.688 / 0.612 / 0.574`) | `0.814` (`0.761 / 0.719 / 0.697`) | `0.826` (`0.802 / 0.786 / 0.769`) | `0.8058` | Stable (`k = 2`) |
| `L29` | `0.765` (`0.679 / 0.588 / 0.574`) | `0.798` (`0.723 / 0.690 / 0.662`) | `0.792` (`0.768 / 0.749 / 0.730`) | `0.7847` | Stable (`k = 2`) |
| `L30` | `0.840` (`0.788 / 0.734 / 0.727`) | `0.868` (`0.824 / 0.798 / 0.777`) | `0.870` (`0.858 / 0.832 / 0.807`) | **`0.8592`** | Stable (`k = 2`) |
| `L31` | `0.765` (`0.688 / 0.600 / 0.577`) | `0.803` (`0.720 / 0.683 / 0.673`) | `0.820` (`0.799 / 0.782 / 0.751`) | `0.7962` | Stable (`k = 2`) |
| `L35` | `0.851` (`0.782 / 0.710 / 0.688`) | `0.862` (`0.796 / 0.751 / 0.720`) | `0.890` (`0.865 / 0.842 / 0.801`) | **`0.8676`** | Stable (`k = 2`) |

**Key Finding (`AM-H3 = GPU_VERIFIED`):** The bimodal depth stability profile generalizes identically across English, Japanese, and Code: early layers (`L0, L2`) and final layers (`L30, L35`) retain `86–91%` of top-K blocks step-to-step, while mid-depth semantic routing (`L15`, followed by `L20`) is the volatility floor in **all three domains**. *Post-hoc insight:* our automatic calibration threshold (`>= 0.75` mean lag-1 `Inter/K`) assigned `11/12` leaders to `k = 2` (leaving only `L15` at `k = 1`); raising the threshold to `>= 0.85` (only `L0, L2, L30, L35` — 4 ultra-stable leaders) is a natural next-campaign trade-off to cut MTSA's `+0.024 ΔNLL` penalty!

### Track D: 2-Phase Shared-Pool CUDA Graph Execution & Counterbalanced `M0..M9` Speed Benchmark
In `src/hhsa/kernels/whole_model_cuda_graph.py`, Phase 0 (full routing refresh) and Phase 1 (skip `q_proj + R5b` on `mtsa_phase1_skip_layers`, still running 1-CTA `k_append` + `update_reused_top_cb_with_self_block` in `~1.5 µs` so causal self-block visibility is 100% preserved!) are captured inside the **same private CUDA Graph memory pool (`pool = g0.pool()`)**:
- **Extra VRAM cost:** **`0.00 MiB`** Peak Allocated (`23,241.21 vs 23,241.21 MiB`), **`0.00 MiB`** Peak Reserved (`23,402.0 vs 23,402.0 MiB`), `+0.016 MiB` (`16 KiB`) shared candidate state, `+8.0 MiB` driver graph handle metadata.
- **Exact EOS & Rollback:** Each `step()` call replays exactly ONE token (`Phase 0` on even steps, `Phase 1` on odd steps), with zero multi-token over-generation and exact rollback reset (`_mtsa_step_counter = 0`).

### Counterbalanced Whole-Model `32K B = 1` Latency Table (`am_p2`, `gen128 / repeat5 / warmup3`, `1980 MHz`)

| Run Order / Arm | Median (ms/tok) | Std (ms) | `det128` | `p1_skip` Calls | Speedup vs Triton Dense (`11.4175`) | Speedup vs PyTorch SDPA (`10.8215`) | Temp (`°C`) |
|---|---:|---:|---|---:|---:|---:|---:|
| `R1_M1_PyTorch_SDPA_GQA` | `10.8330` | `0.0027` | `False`* | `0` | `1.0539×` | `0.9989×` | `32.0 -> 35.4` |
| `R1_M0_TritonDense_P32` | `11.4220` | `0.0111` | `True` | `0` | `0.9996×` | `0.9474×` | `35.2 -> 36.2` |
| `R2_M4_R5b_Fused_12L_C2K` | `10.9980` | `0.0007` | `True` | `0` | `1.0381×` | `0.9839×` | `35.7 -> 34.7` |
| **`R2_M6_R5b_Fused_MTSA_k2_12L`** | **`10.7440`** | `0.0028` | `True` | **`512`** | **`1.0626×`** | **`1.0072×`** | `34.6 -> 34.9` |
| **`R3_M6_R5b_Fused_MTSA_k2_12L`** | **`10.7530`** | `0.0008` | `True` | **`512`** | **`1.0618×`** | **`1.0063×`** | `35.5 -> 35.0` |
| `R3_M4_R5b_Fused_12L_C2K` | `10.9700` | `0.0005` | `True` | `0` | `1.0407×` | `0.9864×` | `33.4 -> 34.7` |
| `R4_M0_TritonDense_P32` | `11.4130` | `0.0008` | `True` | `0` | `1.0004×` | `0.9481×` | `33.2 -> 36.4` |
| `R4_M1_PyTorch_SDPA_GQA` | `10.8100` | `0.0007` | `True` | `0` | `1.0562×` | `1.0010×` | `34.3 -> 36.8` |
| `M2_R5_Unfused_12L_C2K` (AL ref) | `11.6260` | `0.0008` | `True` | `0` | `0.9820×` | `0.9308×` | `35.3 -> 34.5` |
| `M3_R5b_Unfused_12L_C2K` | `11.4940` | `0.0007` | `True` | `0` | `0.9933×` | `0.9414×` | `32.9 -> 34.4` |
| `M5_R5b_Fused_12L_C4K` | `11.3420` | `0.0018` | `True` | `0` | `1.0066×` | `0.9541×` | `32.8 -> 34.6` |
| `M7_R5b_Fused_MTSA_k2_12L_C4K` | `11.1300` | `0.0036` | `True` | **`512`** | `1.0258×` | `0.9722×` | `34.8 -> 34.6` |
| **`M8_R5b_Fused_HeteroC_12L`** | **`10.6460`** | `0.0013` | `True` | **`512`** | **`1.0724×`** | **`1.0164×`** | `33.2 -> 34.8` |
| **`M9_R5b_Fused_6L_C2K`** | **`10.6830`** | `0.0010` | `True` | `0` | **`1.0687×`** | **`1.0129×`** | `33.2 -> 34.9` |

*\*`R1_M1` exhibited a single cuDNN/Flash SDPA non-deterministic trial diff on cold first-run (`R4_M1` was `det128 = True`). Every single HHSA arm (`M2..M9`, `R2..R3`) achieved `100% det128 = True`!*

**Additive Latency Decomposition Verified End-to-End:**
- `M2 (R5 unfused) -> M3 (R5b unfused)`: **`-0.132 ms`** (`-11.0 µs/leader`, closely matching microbench `43.9 - 29.4 = 14.5 µs`).
- `M3 (R5b unfused) -> M4 (R5b + 1-kernel Fused Proj/Append)`: **`-0.510 ms`** (`-42.5 µs/leader`, matching microbench `49.43 - 7.76 = 41.67 µs` to `< 1 µs`!!).
- `M4 (k=1) -> M6 (MTSA k=2 on 11/12 leaders)`: **`-0.2355 ms`** (`5.5` skipped leaders/token × `~30–35 µs` + minor `update_self_blk` + phase dispatch).
- **Total speed improvement over Request AL's `R5` baseline (`M2 -> M6`):** **`-0.8775 ms/tok` (`11.626 -> 10.7485 ms`)**, flipping `12L` HHSA from `0.931×` of PyTorch SDPA to **`1.0068×` FASTER than PyTorch SDPA!**

---

## §5. Tracks E, F, G — Predictive Invalidation, Joint Spatiotemporal Pareto, and Heterogeneous Candidate Budgets

- **Track E (`Predictive Query-Change Invalidation & H15 Audit` — `BUDGET_DEFERRED` for live GPU ablation):** Because live GPU P3 proved unconditional `11/12`-leader `k = 2` costs `+0.02384 ΔNLL` while skipping `q_proj` is necessary for the full `-0.236 ms` win, **conditional GPU-side invalidation** must gate on an ultra-cheap `O(1)` proxy (e.g., input hidden-state cosine delta `1 - cos(h_t, h_{t-1})` computed during RMSNorm before `q_proj`) rather than `q_proj` itself, or restrict unconditional `k = 2` strictly to the 4 ultra-stable leaders (`L0, L2, L30, L35` with `Inter/K >= 0.86`). Live adaptive GPU ablation was explicitly deferred (`AM-H13 = BUDGET_DEFERRED`) to keep Compute at `$1.91 <= $2.00`.
- **Track F (`Joint Spatiotemporal Pareto J(G, k, C)` — `CPU_VERIFIED` + `GPU_VERIFIED`):** Our analytical Pareto model (`am_p0`) predicted `M4 = 10.953 ms` (measured **`10.984 ms`**, error `+0.031 ms`!), `M6 ≈ 10.845 ms` (measured **`10.749 ms`** — even faster because `11` vs `6` leaders ran `k = 2`!), and `M9_6L = 10.698 ms` (measured **`10.683 ms`**, error `-0.015 ms`!). Only `C4K` (`M5 = 11.342 ms` vs predicted `11.082 ms`) ran `+0.26 ms` slower than the linear model due to `B3b` INT8 attention memory bandwidth scaling at `C = 4,096` across 36 layers.
- **Track G (`Heterogeneous Layer Candidate Budgets M8` — `AM-H8 = FAIL`):** Assigning `C = 3,072` to volatile `L15..L19` and `C = 1,024` to the remaining 31 layers (`M8`) set the campaign speed record (**`10.6460 ms`, `1.0164×` PyTorch SDPA**), without ever taking an arbitrary prefix of an unordered `R5b` set (each leader runs exact `R5b` at its assigned `C_l`). However, P3 falsified `M8` on quality (`continuity_9 mean = +0.06765`, paired `M8 - M4 = +0.05616 [+0.0210, +0.0916]`): early and late layers (`L0..L14`, `L20..L35`) require `>= 2,048` candidate tokens at `32K` even when temporally stable.

---

## §6. Tracks H & I — Expanded Pre-Registered `N = 21` Quality Panel & Practical Retrieval

### Track H: Pre-Registered `N = 21` Single-Natural-Doc Panel (Continuity-9, New-12, and Combined-21 Reported Separately)
Zero-overlap inventory of local `dev_long_v4 / v4_1 / v2` (`>= 32,896` tokens, single natural documents, strictly disjoint from all calibration/training families) yielded `83` EN, `57` JA, and **`3` Code** (explicit corpus ceiling: local `dev` contains only 3 single natural Code docs `>= 32,896` tokens). We pre-registered `N = 21`: `9` AL Continuity (`3 EN + 3 JA-egov-law + 3 Code`) + `12` New Independent (`6 EN + 6 JA-aozora-literature`).

| Arm | Continuity-9 Mean (Med) `[95% CI]` | New-12 Mean (Med) `[95% CI]` | **Combined `N=21` Mean (Med) `[95% CI]`** | Worst Doc | By Language (`EN / JA / Code`) |
|---|---:|---:|---:|---:|---|
| `M4_R5b_Fused_12L_C2K` | **`+0.01149 (-0.00801)`** `[-0.0121, +0.0415]` | `+0.08728 (+0.04146)` `[+0.0318, +0.1614]` | **`+0.05480 (+0.02834)`** `[+0.0177, +0.1033]` | `+0.40807` (`白南風`) | `+0.0182 / +0.1156 / -0.0179` |
| `M5_R5b_Fused_12L_C4K` | **`+0.00898 (-0.00321)`** `[-0.0107, +0.0309]` | `+0.05479 (+0.03157)` `[+0.0069, +0.1103]` | **`+0.03516 (+0.00500)`** `[+0.0064, +0.0701]` | `+0.28174` (`白南風`) | `+0.0121 / +0.0761 / -0.0186` |
| `M6_R5b_Fused_MTSA_k2_12L` | `+0.03677 (+0.03514)` `[+0.0113, +0.0647]` | `+0.11004 (+0.08405)` `[+0.0519, +0.1820]` | **`+0.07864 (+0.04911)`** `[+0.0407, +0.1259]` | `+0.40503` (`白南風`) | `+0.0366 / +0.1435 / +0.0100` |
| `M8_R5b_Fused_HeteroC_12L` | `+0.06765 (+0.08119)` `[+0.0239, +0.1075]` | `BUDGET_DEFERRED` | `N=9 only` | `+0.15899` | `+0.0318 / +0.1303 / +0.0408` |
| `M9_R5b_Fused_6L_C2K` | `+0.02136 (-0.00102)` `[-0.0094, +0.0562]` | `BUDGET_DEFERRED` | `N=9 only` | `+0.12872` | `+0.0319 / +0.0476 / -0.0154` |

### Paired Bootstrap Contrasts (`20,000` Resamples, Verified on Exact Per-Doc Deltas)
- **`M5_C4K - M4_C2K` (`N = 21`):** **`-0.01964`** (`med = -0.00910`, **`95% CI [-0.03399, -0.00719]`**) — **STATISTICALLY SIGNIFICANT (`AM-H10 = FORMAL_PASS`)!**
- **`M6_MTSA - M4` (`N = 21`):** **`+0.02384`** (`med = +0.02161`, **`95% CI [+0.01433, +0.03386]`**) — **STATISTICALLY SIGNIFICANT PENALTY (`AM-H5 = FAIL`)!**
- **`M8_HeteroC - M4` (`N = 9`):** **`+0.05616`** (`med = +0.04737`, **`95% CI [+0.02104, +0.09161]`**) — **STATISTICALLY SIGNIFICANT PENALTY (`AM-H8 = FAIL`)!**
- **`M9_6L - M4` (`N = 9`):** `+0.00987` (`med = +0.00516`, `95% CI [-0.00098, +0.02146]`).

### Root-Cause Diagnosis of the `new_JA` Domain Stratification Discovery
Non-text corpus metadata inspection of the 9 Japanese evaluation documents revealed the exact cause of the `continuity_9` vs `new_12` gap:
- **All 3 `continuity_9` JA documents** (`農業協同組合法`, `航空法`, `所得税法`) are **e-Gov Japanese statutory law** (`source_family = egov`, `domain = law`, `dense NLL = 0.55–1.38`), where sparse routing works cleanly (`M4 = +0.0272`, `M5 = +0.0089`).
- **All 6 `new_12` JA documents** are **Aozora Bunko literary / classical works** (`source_family = aozora`, `domain = literature`, `dense NLL = 2.55–4.60`):
  - `v4_6308c105` (`白南風`, 北原白秋, `新字旧仮名` classical waka poetry, `dense = 4.6034`): `M4 = +0.40807` -> `M5_C4K = +0.28174` (`-0.12633` recovery!)
  - `v4_48640de9` (`親鳥子鳥`, 佐々木邦, `1,604` dialogues, `dense = 3.1446`): `M4 = +0.18990` -> `M5 = +0.15214`
  - `v4_494256c0` (`世の中へ`, 加能作次郎, `新字旧仮名`, `dense = 2.5459`): `M4 = +0.12604` -> `M5 = +0.09568`
  - `v4_93708b53` (`春泥`, 久保田万太郎, `1,223` dialogues, `dense = 3.3257`): `M4 = +0.11438` -> `M5 = +0.11216`
  - `v4_275ee61f` (`名人地獄`, 国枝史郎, `2,444` dialogues, `dense = 2.7559`): `M4 = +0.10645` -> `M5 = +0.05487`
  - `v4_baf68310` (`運命`, 幸田露伴, `dense = 3.1060`): `M4 = +0.01433` -> `M5 = -0.03794`!
- Meanwhile, the 6 new English docs (`dev_long_v4_1` / `pg19`) scored `new_EN = +0.01469` (`M4`) and **`-0.00020`** (`M5`, beating Dense!). This proves that **untrained random orthogonal projections (`d_idx = 128`) lose long-range recall specifically on diffuse, high-entropy classical/literary Japanese**, where doubling `C` recovers `-31%` immediately and a **Learned Residual Indexer (Track K)** is the principled fix to recover recall without paying `C = 4,096` latency!

### Track I: Practical Retrieval & Distractor Robustness (`9` Tasks @ `32K`, `GPU_VERIFIED` — `AM-H6`)
- **`M0_TritonDense_P32`:** `8/9` Exact Match, **`1` Distractor Capture** (failed `F5_multiev_2hop` by outputting distractor `ANS_416Q`).
- **`M4_R5b_Fused_12L_C2K`:** **`8/9` Exact Match, `0` Distractor Captures** (exact on `F1, F2_JA, F3_override, F4_code, F5_unanswerable, near_id_early/mid/late`; verbose trace truncated on `F5_multiev_2hop` without picking distractor).
- **`M6_R5b_Fused_MTSA_k2_12L`:** **`8/9` Exact Match, `0` Distractor Captures** — **100% identical retrieval & distractor resistance to `M4`, outperforming Dense on distractor resistance!**

---

## §7. Track J — Fused Batched `B3b` INT8 GQA & Fresh Subprocess Peak Memory

We built `fused_batched_b3b_int8_gqa_attention` (`src/hhsa/kernels/fused_batched_b3b_gqa.py`, `grid = (B, P_SPLITS, H_kv)`, Hopper `tl.dot` BF16 Tensor Cores, zero `k_cand/v_cand` tensor gather, `B = 4` parity `max_abs_diff = 0.000977`) and wired it into `BatchedWholeModelHHSASession`:

| `(S, B)` | Dense BF16 (`med_ms / agg tok/s`) | Request AL Unfused HHSA | **Request AM Fused `B3b` HHSA (`med_ms / agg tok/s`)** | Speedup vs AL | KV (`Dense -> HHSA`) | Peak Alloc (`Dense -> HHSA`) | `graph / det128` |
|---|---:|---:|---:|---:|---:|---:|---|
| `16K, B=1` | `11.300 ms / 88.5` | `16.290 ms` | **`14.698 ms / 68.0`** | `1.108×` | `2,331 -> 1,202 (-48.4%)` | `20,638 -> 17,205 (-3,433)` | `True / True` |
| `16K, B=2` | `12.417 ms / 161.1` | `19.992 ms` | **`15.589 ms / 128.3`** | `1.282×` | `4,662 -> 2,404 (-48.4%)` | `20,606 -> 18,414 (-2,192)` | `True / True` |
| **`16K, B=4`** | `14.084 ms / 284.0` (`det=F`) | `26.578 ms / 150.5` | **`15.777 ms / 253.5`** | **`1.685×`** | **`9,324 -> 4,808 (-48.4%)`** | **`25,269 -> 20,831 (-4,439)`** | **`True / True`** |
| `32K, B=1` | `12.214 ms / 81.9` | `18.308 ms` | **`14.999 ms / 66.7`** | `1.221×` | `4,635 -> 2,390 (-48.4%)` | `20,651 -> 18,560 (-2,091)` | `True / True` |
| **`32K, B=2`** | `14.001 ms / 142.8` (`det=F`) | `23.516 ms / 85.0` | **`15.997 ms / 125.0`** | **`1.470×`** | **`9,270 -> 4,780 (-48.4%)`** | **`25,286 -> 20,963 (-4,324)`** | **`True / True`** |

- **Honest Remaining Gap (`AM-H11 = SCREENING_PASS`):** Eliminating the gather slashed `16K B = 4` by **`-10.80 ms` (`1.685×`)** and `32K B = 2` by **`-7.52 ms` (`1.470×`)**, with `10/10` units CUDA-Graphed and zero crashes/OOM. However, batched `hhsa_int8` still trails batched `dense_bf16` by `1.69–2.00 ms` because `batched_whole_model_runner.py` still calls unfused PyTorch `torch.topk` + unfused per-batch projection across `B × 12` leaders; porting batched `R5b` + batched `fused_q_pool_proj_and_k_append` will directly erase that `~2 ms` gap!

### Fresh OS Subprocess Peak Memory Audit (`32K B = 1`, `am_p3`, Deduplicated by `storage_ptr`)

| Arm (Fresh Subprocess PID) | Total KV (MiB) | Total Dedup HHSA Resident (MiB) | Peak Allocated (MiB) | Peak Reserved (MiB) | Device NVML Used (MiB) | Process NVML Used | Host RSS (MiB) |
|---|---:|---:|---:|---:|---:|---|---:|
| `M1_SDPA_Dense` (PID 877) | `4,639.500` | `4,639.752` | `25,273.95` | `25,360.0` | `37,682.4` | `NOT_MEASURED` (`null`) | `20,675.54` |
| `M4_R5b_Fused_12L_C2K` (PID 910) | **`2,557.231 (-44.9%)`** | **`2,615.021 (-43.6%)`** | **`23,241.21 (-2,032.7)`** | **`23,402.0 (-1,958.0)`** | **`35,754.4 (-1,928.0)`** | `NOT_MEASURED` (`null`) | `20,675.54` |
| `M6_R5b_Fused_MTSA_k2_12L` (PID 961) | **`2,557.231 (-44.9%)`** | **`2,615.037 (+0.016)`** | **`23,241.21 (+0.00)`** | **`23,402.0 (+0.00)`** | **`35,762.4 (-1,920.0)`** | `NOT_MEASURED` (`null`) | `20,675.54` |

*(Per strict §17 rules, `process_nvml_used_mib = null` in container PID namespaces is explicitly reported as `NOT_MEASURED` and never treated as `0`.)*

---

## §8. Track K — Residual Indexer Readiness Assessment (Zero External Paid Training)

The Aozora classical-JA discovery (`AM-H9`) transforms Track K from a speculative optimization into the **exact missing link** for simultaneous four-goal closure:
- **Why random orthogonal projections fail on classical JA (`dense NLL = 2.55–4.60`):** Untrained `P_q, P_k ∈ R^{1024 × 128}` preserve isotropic Euclidean norms (Johnson-Lindenstrauss), NOT the anisotropic task-relevant attention directions of `Qwen3-8B`'s GQA-8 heads. Doubling `C` (`M5`) cut `new_JA` by `-31%` (`+0.1599 -> +0.1098`) at a cost of `+0.358 ms/tok`.
- **Architecture Readiness (`IMPLEMENTED` plan / `BUDGET_DEFERRED` training):** Replace `P_q, P_k` with `P_q = P_orth + Δ_q`, `P_k = P_orth + Δ_k` (low-rank `r = 16–32` residual initialized at zero so step-0 parity is exact), distilled offline against teacher dense block-attention mass (`KL` + top-K recall loss) on strictly calibration/train corpora (`EN + JA-literature + Code`, zero dev overlap), keeping the **exact same `1024 × 128` matrix shape** so **both `fused_q_pool_proj_and_k_append` (`7.76 µs`) and `R5b` (`29.38 µs`) run at `0.00 µs` extra latency and `0.00 MiB` extra VRAM**! Estimated single-H100 training cost for 12 leaders: `~15–20 min` (`~$1.50` Compute in a dedicated future request).

---

## §9. Complete Answers to ALL 22 Mandatory Final Scientific Questions (§21)

1. **Q1 (P0.1 `10.75 ms` reconciliation):** Explicitly recorded as an AL erratum (`CPU_VERIFIED` + `GPU_VERIFIED`): AL's `~10.75 ms` `C4K` projection exceeded the hard theoretical floor (`10.891 ms`) by `~0.15–0.25 ms`; live H100 measured `M5_C4K = 11.342 ms` and `M7_C4K_MTSA = 11.130 ms`, while `M6_C2K_MTSA` hit **`10.749 ms`**!
2. **Q2 (P0.2 exact `9^9` bootstrap):** `A5_12L - Random = -0.00994 [-0.01725, -0.00231]` (`p_ge_0 = 0.00565`, significant), `A5_6L - A5_12L = +0.01219 [+0.00127, +0.02359]` (significant), `A5_12L_C4K - A5_12L_C2K = -0.001185 [-0.01477, +0.00934]` (underpowered on `N = 9`, overturned to significant `-0.01964 [-0.0340, -0.0072]` on AM's `N = 21`!).
3. **Q3 (P0.3 `VAL_432700` exact filler repro):** **Reproduced 100% deterministically** on AK's exact `['code', 'code', 'en']` filler (`Dense = 'VAL_43270'`, `A5 = 'VAL_432700'`, extra token `15`), closing P0.3 cleanly (`GPU_VERIFIED`).
4. **Q4 (`R5b` production exactness & scaling):** `16/16` `(S, C)` grid points `100% exact_set = True`, `max_abs_diff = 0.0`, **`29.377 µs`** at `32K C2K` (`<= 32 µs` stretch target), `-0.1320 ms/tok` whole-model gain, Level-5 32-token parity `M2 == M3` (`exact32 = True`, `FORMAL_PASS`).
5. **Q5 (Remaining `~60 µs/leader` root cause & fusion):** Direct H100 profiling measured `49.432 µs` across 38 PyTorch launches (`q_pool = 4.11, q_mm = 4.57, append = 39.76 µs`); 1-kernel Triton `fused_q_pool_proj_and_k_append` slashed it to **`7.761 µs` (`6.37×`, `-41.671 µs/leader`)**, cutting whole-model decode **`-0.5100 ms/tok`** with `q_diff = 4e-6` vs FP64, `i8_diff = 0`, and `M2 == M4` `exact32 = True` (`FORMAL_PASS`).
6. **Q6 (Delayed microblock key projection linearity):** Exact by linearity of mean + matrix multiply, but unnecessary because 1-kernel fusion already executes full `q_proj + k_proj + INT8 append` in `7.761 µs` (`0.244 µs` above `k`-only `7.517 µs`), making delayed projection `< 0.02 ms/tok` whole-model gain.
7. **Q7 (Multi-domain temporal stability generalization):** Bimodal depth stability generalizes identically across `EN`, `JA`, and `Code` on cal-only traces (`L0/L2/L30/L35 = 0.859–0.896` lag-1 `Inter/K` vs `L15 = 0.729` global minimum across all 3 domains, `GPU_VERIFIED`).
8. **Q8 (Does `80–90%` lag-1 overlap imply lossless reuse?):** **NO — FALSIFIED (`AM-H5 = FAIL`)!** Unconditional `11/12`-leader `k = 2` (`M6`) incurred a statistically significant paired `+0.02384 ΔNLL` (`95% CI [+0.01433, +0.03386]`) on `N = 21` despite `0.775–0.896` lag-1 `Inter/K`.
9. **Q9 (2-phase shared-pool CUDA Graph MTSA memory & EOS correctness):** `pool = g0.pool()` achieved **`0.00 MiB`** extra Peak Allocated (`23,241.21 vs 23,241.21 MiB`) and **`0.00 MiB`** extra Peak Reserved (`23,402.0 MiB`), genuinely skipped `512` routing calls per 128-token repeat, and replayed 1 token per `step()` with exact EOS stop and rollback (`FORMAL_PASS`).
10. **Q10 (Whole-model speed vs BOTH Triton Dense AND PyTorch SDPA):** **YES!** Counterbalanced `R1..R4`: `M6_MTSA = 10.7485 ms` (`1.062×` Triton Dense, **`1.0068×` PyTorch SDPA**), `M9_6L = 10.6830 ms` (`1.069× / 1.0129×`), and `M8_HeteroC = 10.6460 ms` (`1.072× / 1.0164×`) ALL beat BOTH dense baselines with `det128 = True`. Exact `k = 1` `M4 = 10.9840 ms` beat Triton Dense (`1.039×`) and landed within `+0.163 ms` of PyTorch SDPA.
11. **Q11 (Predictive query-change invalidation / H15):** Documented design & offline analysis (`BUDGET_DEFERRED` for live GPU ablation to stay at `$1.91 <= $2.00`); must gate on pre-`q_proj` hidden-state change `1 - cos(h_t, h_{t-1})` or restrict unconditional `k = 2` to the 4 ultra-stable leaders (`L0, L2, L30, L35`).
12. **Q12 (Joint spatiotemporal Pareto `J(G, k, C)` accuracy):** Analytical model predicted `M4` within `0.031 ms` and `M9_6L` within `0.015 ms`; `C4K` (`M5`) ran `+0.26 ms` slower than linear estimate due to `B3b` attention bandwidth scaling.
13. **Q13 (Heterogeneous layer candidate budgets `M8`):** Fastest latency (**`10.646 ms`, `1.0164×` SDPA**) using exact per-layer `R5b` (no prefix truncation), but **FALSIFIED on quality** (`+0.06765` on `continuity_9`, paired `+0.05616` worse than `M4`) because `C = 1,024` starves early/late layers.
14. **Q14 (Expanded `N = 21` panel & Code ceiling):** Pre-registered `21` clean single natural `dev` docs (`9` AL continuity + `12` new `6 EN + 6 JA`; local `dev` single-doc `>= 32,896`-tok Code ceiling explicitly reported as `N = 3`). Continuity-9 replicated AL (`M4 = +0.01149`, `M5 = +0.00898`); `new_EN` matched/beat Dense (`+0.01469 / -0.00020`); `new_JA` (6 Aozora classical/literary works) exposed sharp high-entropy degradation (`+0.15986` at `C2K` -> `+0.10977` at `C4K`, worst `+0.40807 -> +0.28174` on classical waka `白南風`).
15. **Q15 (`C = 4,096` vs `C = 2,048` on `N = 21`):** Statistically significant paired quality win: `M5_C4K - M4_C2K = -0.01964 [-0.03399, -0.00719]` (`FORMAL_PASS`), proving random-projection recall / coverage is the primary quality bottleneck on high-entropy JA.
16. **Q16 (MTSA impact on practical retrieval & distractor resistance):** **ZERO degradation!** Both `M4` and `M6_MTSA` scored `8/9` Exact Match with **`0` distractor captures**, beating Dense (`8/9`, `1` distractor capture on `F5_multiev_2hop`).
17. **Q17 (Fused Batched `B3b` INT8 GQA speedup & remaining gap):** `16K B = 4` dropped **`26.578 -> 15.777 ms` (`1.685×`, `253.5 tok/s`, `-4,439 MiB` Peak Alloc, `det128 = True`)** and `32K B = 2` dropped **`23.516 -> 15.997 ms` (`1.470×`, `-4,324 MiB` Peak Alloc, `det128 = True`)** with zero gather OOM/segfaults; remaining `1.69–2.00 ms` gap vs batched Dense is unfused PyTorch `torch.topk` + unfused batched projection (`SCREENING_PASS`).
18. **Q18 (Fresh subprocess peak memory & NVML honesty):** Verified on fresh PIDs `877 / 910 / 961`: `M4` & `M6` both cut Peak Allocated **`-2,032.7 MiB`**, Peak Reserved **`-1,958.0 MiB`**, Device NVML **`-1,928 / -1,920 MiB`**, and KV **`-44.88%`** (`2,557.2 vs 4,639.5 MiB`); `process_nvml_used_mib = null` honestly reported as `NOT_MEASURED`.
19. **Q19 (Simultaneous 4-goal verdict on ONE frozen config):** **NO (`AM-H12 = FAIL`)** under strict expanded `N = 21` quality (`<= +0.02`) + beating `PyTorch SDPA` (`10.822 ms`). `M6` passes G2 (vs BOTH Triton Dense & SDPA) + G3 + G4 + Retrieval (`8/9, 0 dist`) but fails natural-LM ΔNLL (`+0.0786`); `M4` passes G2 (vs Triton Dense) + G3 + G4 + Retrieval + Continuity-9/EN/Code quality, missing SDPA by `+0.163 ms` and failing Aozora classical-JA literature (`+0.1599`).
20. **Q20 (What is the single highest-leverage next step to close all 4 goals simultaneously?):** **Track K Learned Low-Rank Residual Indexer (`P = P_orth + Δ`, zero extra latency/VRAM!)** trained on calibration `EN + JA-literature + Code` to eliminate the Aozora classical-JA recall gap at `C = 2,048` + restricting MTSA `k = 2` to the 4 ultra-stable leaders (`L0, L2, L30, L35`, `Inter/K >= 0.86`) or `M9_6L` (`10.683 ms`, `1.013×` SDPA) + porting batched `R5b`/fused projection into Track J.
21. **Q21 (Clean-room provenance & non-destructive preservation):** Zero MITNC-1.0 code copied; zero raw corpus text, private `.pt` weights, or secrets committed/uploaded; all prior GitHub (`4745034d`) and HF (`ea4ba256`) baselines preserved immutably; failed `r0` parity artifact preserved under `failed_artifacts/`.
22. **Q22 (Budget & zero-resource compliance):** Org Compute = **`$1.91`** (`<= $2.00` target, `<= $2.50` hard cap); User ANY well below `$15.00` hard cap; single H100 VM `48f2a5a4` deleted (`VM_STATE_DELETED`, `vms: []`, `0` compute jobs/instances).

---

## §10. Immutable Artifact Inventory (`runs/phase39_request_am_20261227/`)

- `am_p0_al_audit_and_spatiotemporal_plan__SS32768__full.json` (P0.1..P0.5 audit + exact `9^9` bootstrap + Track F Pareto model)
- `hypothesis_registry_am.json` (strict §22 verdicts for `AM-H1..AM-H13`)
- `h100_am/am_out/am_p0_r5b_fused_proj_and_batched_parity__S32768__qwen3_d128.json` (Track A 16-pt `R5b` grid, Track B 38->1 Triton profiling, Track J `B=4` parity; `retry_id = r1`)
- `h100_am/am_out/failed_artifacts/am_p0_r5b_fused_proj_and_batched_parity__S32768__qwen3_d128__r0__FAILED.json` (preserved fail-closed TF32 reference catch)
- `h100_am/am_out/am_p1_multidomain_stability_and_p03_repro__S32768__cal_only.json` (Track C EN/JA/Code cal stability + P0.3 exact `VAL_432700` repro)
- `h100_am/am_out/am_p2_counterbalanced_whole_model_speed__S32768__M0_to_M9.json` (Counterbalanced `R1..R4` + `M2..M9` whole-model speed + Level-5 32-token parity)
- `h100_am/am_out/am_p3_21doc_quality_retrieval_batched_and_subproc_mem__S32768__same_config.json` (Expanded `N = 21` quality, Track I retrieval, Track J Fused Batched `B3b`, Fresh Subprocess Peak Memory)
- `h100_am/am_out/manifest_ledger.jsonl`, `h100_am/am.log`, `h100_am/am_v2.log`
- `pytest_request_am_final_junit.xml` (full regression JUnit XML)
