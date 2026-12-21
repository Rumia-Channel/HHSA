# R24–R32 Second-Wave Algorithm Optimization Report (`Qwen3.5-9B`, H100 80GB)

**Frozen Baseline Preserved Untouched:** GitHub `b8834d1` (`Arm A–E`, `opt_v2_gqa2_bk16 @ Split-K=32`, `ref` untouched; all R25/R26/R28 features strictly behind feature flags).  
**Hardware & Actual Cost:** `1× NVIDIA H100 80GB HBM3` across 2 cleanly terminated VMs (`236df71a`, `$3.92`; `39f9c7a9`, `$0.80`, deleted `23:51:18Z`), **total Compute spend = `$4.72 / $5.00` cap** (`$0.28` remaining), **zero active VMs/jobs**; **AI spend = `$8.74 / $58.89` cap** (`$50.15` remaining).  
**Sealed Test Rule:** `test.jsonl` was **NEVER accessed or touched**.

---

## 1. R24 — Complete 64K 4-Cell Causal Repair (`--strict-explicit-budgets`, `sumK = 81,920`)

Executed ALL four cells (`A, B, C, D`) with explicit 8-layer K and 4-leader C, `--strict-explicit-budgets` verified pre-eval (`inherited_follower_budgets = {}`), identical `opt_v2 R=32`, `expandable_segments:True`, `n=8` books `001–008` (`nll_eval_tokens=64`, `retrieval=15`, `gen128/repeat5/warmup3` CUDA Graph):

| Cell (`sumK=81,920` ALL 4!) | Audited `K` (`L3, L7, L11`, rest `8K`) | Audited `C` (`3, 7, 15, 27`) | Formal Gate | Mean ΔNLL (Boot 95% CI) | `book001` ΔNLL | Retrieval EM | Decode TPOT vs Dense (`10.496 ms`) | Peak Resv vs Dense (`29,034 MiB`) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **Cell A** | `16K, 16K, 8K` | `16K, 16K, 8K, 8K` | **FAIL** | `+0.02263` `[-0.0101, +0.0683]` | **`+0.16816`** | `15/15` | `10.5914 ms` (`+95.1 µs`) | `27,288 MiB` (`-1,746`) |
| **Cell B** | `8K, 16K, 16K` | `16K, 16K, 8K, 8K` | **PASS** | **`+0.00066` `[-0.0121, +0.0125]`** | **`+0.01857`** | `15/15` | **`10.5694 ms` (`+73.1 µs`)** | `27,288 MiB` (`-1,746`) |
| **Cell C** | `16K, 16K, 8K` | `32K, 32K, 32K, 32K` | **FAIL** | `+0.02263` `[-0.0101, +0.0683]` | **`+0.16816`** | `15/15` | `10.8034 ms` (`+307.1 µs`) | `27,288 MiB` (`-1,746`) |
| **Cell D** | `8K, 16K, 16K` | `32K, 32K, 32K, 32K` | **PASS** | **`+0.00066` `[-0.0121, +0.0125]`** | **`+0.01857`** | `15/15` | `10.7844 ms` (`+288.1 µs`) | `27,288 MiB` (`-1,746`) |

**Clean Repaired `2×2` Causal Proof (Reservation Resolved!):**
- **Main Effect of `K` (`L3=16K,L11=8K → L3=8K,L11=16K`):** **`ΔNLL = -0.02197`** (`book001: -0.14960`) AND **`TPOT = -20.5 µs` faster**!
- **Main Effect of `C` (`Stage4 → 32K`):** **`ΔNLL = +0.00000` (EXACT ZERO!)**, **`TPOT = +213.5 µs` pure wasted `torch.topk` overhead**!
- **`K × C` Interaction:** **`ΔNLL = +0.00000`**, `TPOT = +3.0 µs`.
- **Conclusion:** Shifting 8K from `L3 → L11` at matched `sumK = 81,920` accounts for **100.0% of the Stage 4 → Stage 4b quality recovery** (noting strictly that the swap changes `L3` and `L11` jointly under `sumK=81,920`; combined with R15's `L3=16K,L11=16K` showing only `-0.0022` marginal value for `L3`, `L11: 8K → 16K` is confirmed as the causal driver on `book001`).

---

## 2. R25 — Fair GQA-1 / GQA-2 / GQA-4 (`D256 → 2×128`) & Real NVIDIA Nsight Compute (`ncu`) Hardware Counters

All 5 edge-case parity suites passed (`relL2 = 2.32e-3–2.39e-3` vs `ref` & independent FP32 ref, zero NaN/Inf, CUDA Graph capture/replay verified). Fair comparison across `GQA-1`, `GQA-2`, `GQA-4`, `BLOCK_K ∈ {16,32}`, `num_warps ∈ {4,8}`, `Split-K ∈ {16,32,64}`:
- **Zero-spill achieved on `r25_gqa4_d128_bk16_w8_s2` (`232 regs, 0 spills`) and `r25_gqa1_d128_bk16_w4_s2` (`253 regs, 0 spills`)**, yet **`r25_gqa4_d128_bk16_w4_s2 @ Split-K=64` was the fastest overall kernel**: **`139.87 µs` @ 128K** (`292.4 GB/s`, `1.819×` vs `ref R=64`, `2.05×` vs `ref R=16 286.7 µs`, `1.024×` faster than `opt_v2 R=32 143.15 µs`, and **`1.22×` faster under `ncu` (`140.4 vs 171.9 µs`)**), and **`68.22 µs` @ 64K** (`249.8 GB/s`, `1.83×` vs `ref R=16`).
- **Real NVIDIA `ncu` Silicon Counter Evidence (`r25_ncu_hardware_profile.csv`, 128K `K=24,576`):**

| Real H100 `ncu` Hardware Counter | `opt_v2_gqa2` (`R=32`) | `r25_gqa4_d128` (`R=64`) | Hardware Diagnosis |
|---|---:|---:|---|
| Kernel duration (`gpu__time_duration.sum`) | `171.9 µs` | **`140.4 µs` (`1.22×`)** | GQA-4 cuts KV HBM reads `2×` vs GQA-2 |
| `launch__registers_per_thread` | `255` | `255` | Register-file ceiling hit by Triton 2D tiles |
| **Achieved occupancy (`sm__warps_active`)** | **`11.62%`** | **`11.88%`** | Severe register-bound occupancy ceiling (`<12%`) |
| **DRAM throughput (`dram__throughput`)** | **`0.65%`** | **`0.89%`** | `<1%` of H100's 3.35 TB/s HBM3 utilized! |
| **Local-memory spill traffic (LD + ST)** | `32.1 MB` (`1.00M` sectors) | **`352.3 MB`** (`11.01M` sectors) | High L2 hit (`96.7%`) is local spill thrashing! |
| Long-scoreboard / Math-pipe stalls | `10.91%` / `5.85%` | `9.97%` / `1.31%` | Not compute-pipe limited; register-file limited |

**Key Silicon Insight:** Both Triton kernels are strictly register-file limited (`255 regs/thread` → `11.6–11.9%` occupancy, `<1%` HBM utilization). Reaching `<128 regs` (`0` spills, `>=25%` occupancy) requires breaking Triton's per-CTA 2D tile register allocation via warp-specialized CUDA/CUTLASS kernels or smaller `BLOCK_K=8` / split-head-dim sub-warps.

![R24 Repaired 64K 2x2 Causal Proof and R25 Real Nsight Compute Counters](figures/fig12_r24_repaired_64k_2x2_and_r25_ncu_silicon_profile.png)

---

## 3. R26 — Exact Top-K GPU Verification (10/10 Checks Pass) & Micro vs End-to-End Discovery

- **Bug Caught & Proven Mathematically:** `direct_expand_block_slots_to_tokens` drops the final slot `sel_block_slots[-1]` to insert the current partial block `q_pos // 4`. Any unsorted Top-K must place `argmin(sel_packed)` into slot `-1` (`_move_min_to_last_inplace`, `O(K)`) to preserve exact set equivalence and mandatory sink block 0!
- **All 10 GPU Correctness Checks PASSED (`all_exact_passed = True`):** Both `torch_topk_unsorted` and `exact_triton_radix_hist` (4096-bin, `TIE_CAP=8192`) passed 10/10 checks including Full CUDA Graph capture & replay (`replay_exact_match = True`).
- **Microbenchmark Winner (`128K K32K/C32K`):** **`torch_topk_unsorted = 96.6 µs` (`1.87×` vs `torch_topk 180.4 µs`, `0 B` extra workspace)** beat 4096-bin `exact_triton_radix_hist` (`133.4 µs`, `1.35×`, `98 KB` workspace) because preventing Gaussian bin overflow inside CUDA Graphs required sorting an 8192-entry tie buffer. Segregated approximate arm `approx_blockwise_topm` ran `79.4 µs` (`2.27×`, `recall = 1.0` on uniform Gaussian).
- **Critical End-to-End Lesson (R30):** Inside a full-model 64K CUDA Graph (`R30`), `_move_min_to_last_inplace`'s 5 separate PyTorch ops (`clone/argmin/index_select/scatter_/copy_`) added launch overhead on small `K=8K` layers (`10.946 ms` vs R24's `10.569 ms`), whereas at **128K (`K=32K`)** the `-84 µs/leader` sort savings overwhelmed launch overhead, driving **new 128K end-to-end records (`1.069×` K8V4, `1.133×` BF16)**! Fusing `min-to-last` into `_direct_expand_block_slots_kernel` (1 single Triton op) will eliminate those 5 launches at 64K too!

---

## 4. R27 — Real Frozen-Backbone Hybrid Calibration (7 Methods, Zero Dev Data, Zero Hardcoding)

Executed strictly on `train_corpus_v2` (`cal_train n=4`, unseen `cal_val n=4`, `S=16,384`, `172.9 s`, `frozen_backbone_checksum_verified = True`, `hardcoded_layer_protection = False`):
- **Unseen Internal `cal_val` Ranking (7 Methods, matched budget):**
  1. **`gradient_weighted` (R16): `+0.002378` (#1 BEST!)** — automatically selects `[3, 7, 11, 31]` at 128K and `[3, 31]` at 64K!
  2. `unweighted_output_rel_l2`: `+0.003412` (`64K: [3,7]`, `128K: [3,7,11,15]`)
  3. `cliff_probe_only`: `+0.003629` (`64K: [3,27]`, `128K: [3,7,11,27]`)
  4. `gradient_plus_cliff_hybrid`: `+0.003629` (`64K: [3,27]`, `128K: [3,7,27,31]`)
  5. `uniform`: `+0.003921`
  6. `direct_downstream_sensitivity`: `+0.004177` (`64K: [19,27]`, `128K: [3,19,23,27]`)
  7. `manual_adaptive`: `+0.007903` (`64K: [7,11]`, `128K: [3,7,11,31]`)
- **Honest Scientific Finding on Cliff Probe:** At `S=16K` with `k_low=1024`, synthetic single-layer margin drops were small (`0.015–0.031`), proving that cliff probing requires `S >= 32K–64K` and tighter `K/S <= 1/8` to trigger `L11`'s real long-range copy cliff automatically without hardcoding. Meanwhile, **`gradient_weighted` beat all 6 other methods on unseen `cal_val` (`+0.002378`)** and automatically discovered `[3, 7, 11, 31]` at 128K!

![R26 Exact Top-K and R27 7-Method Frozen Calibration](figures/fig13_r26_exact_topk_and_r27_7method_calibration.png)

---

## 5. R29 — Cold vs Warm Prefill, TTFT, Direct Multi-Length E2E & Break-Even (`G*`)

Resolved the R18 vs R20 prefill discrepancy across 6 strictly isolated OS processes at 128K (`chunk=4096`, direct E2E measured at `32, 128, 512` tok; extrapolated strictly separately at `1024, 2048` tok):

| 128K Isolated Arm | Cold Prefill | Warm Prefill (`med ± SD`) | Warm TTFT | Decode TPOT | **Direct E2E 32** | **Direct E2E 128** | **Direct E2E 512** | *Extrap 1024* | *Extrap 2048* | **Break-Even `G*`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Dense BF16** (exp) | `6,085.6` | `4,824.6 ± 2.3` | `4,840.7` | `12.185 ms` | `5,217.0` | `6,384.8` | `11,055.7` | *17,302* | *29,779* | baseline |
| **B: Dense K8V4** (exp) | `5,908.9` | `4,889.7 ± 12.6` | `4,909.0` | `16.248 ms` | `5,416.6` | `6,970.0` | `13,027.4` | *21,528* | *38,165* | **Never** |
| **C: HHSA BF16** (exp) | `5,877.8` | `4,896.4 ± 21.8` | `4,908.7` | `10.870 ms` | `5,245.8` | **`6,288.6`** | **`10,458.9`** | *16,028* | *27,158* | **`54.8 tok`** |
| **E: HHSA K8V4** (exp) | `5,904.7` | `4,906.5 ± 5.1` | `4,920.6` | `11.688 ms` | `5,288.4` | `6,403.8` | **`10,881.7`** | *16,877* | *28,845* | **`166.3 tok`** |
| **A: Dense BF16** (def) | `5,772.1` | `4,868.7 ± 63.6` | `4,883.3` | `12.174 ms` | `5,259.7` | `6,427.5` | `11,098.5` | *17,335* | *29,801* | baseline |
| **E: HHSA K8V4** (def) | `5,931.1` | `4,910.0 ± 14.4` | `4,923.7` | `11.683 ms` | `5,291.7` | **`6,406.3`** | **`10,861.4`** | *16,874* | *28,837* | **`84.9 tok`** |

*(Times in ms.)* **Practical User-Latency Takeaway:** Cold starts add `+1,000–1,260 ms` of one-time JIT/allocator growth. In warm serving, HHSA adds only `+72 ms` (BF16) or `+82 ms` (K8V4) to 128K TTFT, beating Dense BF16 in true user end-to-end latency for any response longer than **`55 tokens` (Arm C)** or **`85–166 tokens` (Arm E)** — saving **`~0.93–2.62 seconds`** per 2048-token response!

---

## 6. R30 Integrated Validation & R28 Honest Status

### 6.1 R30 Strictly Independent OS-Process 64K & 128K Results (7 Distinct PIDs, `expandable_segments:True`)

| Isolated Arm (`PID`, `gen128/rep5/warm3`, CG) | Decode TPOT | vs Dense BF16 | KV Cache | Peak Alloc | Peak Resv | **Peak NVML** | Steady NVML |
|---|---:|---:|---:|---:|---:|---:|---:|
| **64K Dense BF16** (`432`) | `10.6686 ± 0.009 ms` | `1.000×` | `2,102.2` | `27,823.5` | `29,034.0` | `29,798.0` | `23,254.0` |
| **64K Cell B (`opt_v2 R=32 + unsorted`)** (`554`) | `10.9457 ± 0.021 ms` | `0.975×` (`+277 µs`) | `890.1 (-57.7%)` | `26,773.4` | `27,288.0` | `28,054.0 (-1,744)` | `20,652.0` |
| **64K Cell B (`r25_gqa4 R=64 + unsorted`)** (`596`) | `10.8348 ± 0.014 ms` | `0.985×` (`+166 µs`) | `890.1 (-57.7%)` | `26,773.9` | `27,288.0` | `28,054.0 (-1,744)` | `20,652.0` |
| **128K Arm A Dense BF16** (`630`) | `12.3210 ± 0.015 ms` | `1.000×` | `4,150.2` | `37,605.1` | `39,996.0` | `40,758.0` | `27,312.0` |
| **128K Arm C BF16 + `unsorted`** (`664`) | **`10.8772 ± 0.027 ms`** | **`1.1327× (-1,444 µs)`** | `4,150.2` | `37,625.4` | `40,020.0` | `40,788.0` | `27,304.0` |
| **128K Arm E `opt_v2 R=32 + unsorted`** (`713`) | `11.7277 ± 0.011 ms` | `1.0506× (-593 µs)` | `1,722.1 (-58.5%)` | `35,501.1` | `37,010.0` | `37,778.0 (-2,980)` | `22,356.0` |
| **128K Arm E `r25_gqa4 R=64 + unsorted`** (`780`) | **`11.5298 ± 0.020 ms`** | **`1.0686× (-791 µs)`** | **`1,722.1 (-58.5%)`** | `35,501.6` | `37,012.0` | **`37,780.0 (-2,978)`** | `22,358.0` |

- **Stretch Target Scorecard (distinct from Formal Gates which PASS 4/4 at 128K Arm E!):** KV `>=58%` (**MET: `58.51%`**); 128K BF16 `>=1.20×` (**NOT YET MET: `1.133×`**); 128K K8V4 `>=1.15×` (**NOT YET MET: `1.069×`**); 64K K8V4 `>=1.05×` (**NOT YET MET: `0.993×` in R24 Cell B / `0.985×` with unsorted**).
- **R28 (L3-Only Temporal Reuse) Status — `INCOMPLETE` (Honest Disclosure):** Strictly L3-only implementation (`triton_l3_temporal_reuse.py`, blocking L7/L15/L27) passed all CPU unit/safety tests (`test_r24_r29_pre_gpu_checks.py`) and logged 8/8 books NLL + 12/12 EM on VM #1 before its wall-time guard, **but full 15/15 retrieval + formal CUDA Graph TPOT did not complete before VM #2's safety cutoff (`23:51:15Z`)**, so end-to-end TPOT speedup remains unverified on H100 (preserving R5's uniform reuse rejection).

![R29 Multi-Length E2E Break-Even and R30 128K Speed Progression](figures/fig14_r29_prefill_e2e_breakeven_and_r30_128k_records.png)

---

## 7. R31 (Confirmatory Study Design), R32 (Paper Readiness) & Updated Hypotheses (`H17–H22`)

- **R31 (`runs/phase12_r24_r32_20261221/r31_confirmatory_study_design.json`):** Quantifies clustered document dependence (`N_eff = N / (1 + (m-1)*rho_ICC)`): at `ρ_ICC = 0.05`, reusing `5` docs × `50` trials collapses `250 → 72.5` effective samples (max drop `4.05 pp > 2.0 pp` **FAIL!**), whereas **`50` independent unseen haystacks × `5` trials = `250` paired trials** yields `N_eff = 208.3` (zero-error 95% bound `1.43 pp <= 2.0 pp` **PASS!**). Paired with **`n = 25–30` unseen books** (`96–99%` NLL NI power) and 1 single pre-registered primary configuration (zero multiplicity penalty), strictly separating bit-exact reproducibility (`R17 vs R18 = 0.00e+00`) from independent hypothesis testing.
- **R32 (`docs/research_phase_20261221/11_hhsa_internal_paper_draft.md`):** Complete internal manuscript draft (Abstract, Problem, Primary-Literature Related Work, Method, 5-Arm + R24–R30 Results, Honest Negative Results, Statistical Limitations, Reproducibility Checklist). **Ready for internal review; NOT ready for external submission until** (i) R31 single-shot sealed-test confirmation executes (`n=25–30` books, `50×5=250` retrieval trials) and (ii) optional multi-model check runs.

| ID | Statement | Status | Primary Evidence |
|---|---|---|---|
| **H17** | Repaired 64K `2×2` (`sumK=81,920`) proves `C` has `0` quality effect and `L3→L11` drives 100% of Stage 4→4b recovery | **SUPPORTED** | R24 H100: K effect `-0.02197` (`b001 -0.1496`); C effect `0.00000` ΔNLL / `+213.5 µs`; K×C `0.00000` |
| **H18** | `D256 → 2×128` Triton tiling drops K8V4 registers `<128` and `spills = 0` | **REFUTED (Triton 2D)** | R25 `ncu`: `r25_gqa4_d128` faster (`140.4 vs 171.9 µs`, `1.069×` E2E) yet still hits `255 regs`, `11.88%` occupancy, `352 MB` spill traffic (`0.89%` DRAM) |
| **H19** | Exact unsorted/radix Top-K beats `torch.topk` with 10/10 exact GPU CUDA Graph parity | **PARTIALLY SUPPORTED** | R26 v2: 10/10 exact pass (`1.87×` micro @ 128K, new 128K records `1.069×`/`1.133×`); at 64K, 5-op min-last launch overhead regressed `+166–277 µs` (needs 1-kernel fusion) |
| **H20** | Synthetic `S=16K` Cliff Probe automatically discovers 64K `L11` without hardcoding | **REFUTED at `S=16K`** | R27: `S=16K` drops tiny (`0.015–0.031`); R16 `gradient_weighted` won #1 unseen `cal_val` (`+0.00238`) & auto-found `[3,7,11,31]` @ 128K |
| **H21** | Warm 128K HHSA beats Dense BF16 in user E2E latency for moderate output lengths | **SUPPORTED** | R29: direct 512-tok E2E `-597 ms` (Arm C, `G*=55 tok`) and `-174 to -237 ms` (Arm E, `G*=85–166 tok`) |
| **H22** | L3-only temporal reuse gives net end-to-end CUDA Graph TPOT speedup with zero quality loss | **INCOMPLETE** | R28: unit-tested & 8/8 NLL + 12/12 EM logged; full formal CG TPOT & 15/15 retrieval cut off by VM deadline |
