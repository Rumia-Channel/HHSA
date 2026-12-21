# R18–R23 Complete Arm E Validation, 5-Arm Controlled Ablation, Independent OS-Process Memory Confirmation, Statistical Audit & Next-Kernel Research

**Model (Frozen Backbone, bit-exact verified):** `Qwen/Qwen3.5-9B-Base@68c46c4b3498877f3ef123c856ecfde50c39f404` (`L=32`, Full-Attention `[3,7,11,15,19,23,27,31]`, `Hq=16`, `Hkv=4`, `D=256`, 4-leader topology `3,7,15,27`)  
**Indexer Checkpoint:** `arm8a_indexer.pt` (`SHA-256: 6e3c07399056e4e87093cde68430f4114c878b5ff0786271db350375929d070a`)  
**Hardware & Budget:** `1× NVIDIA H100 80GB HBM3` (`VM: 52474ff7-8b8c-4122-a4d5-e0f622f5da6c`, `33m 59s`, cleanly deleted at `12:53:34Z`, **actual Compute spend = `$2.77 / $3.00` cap**, zero active VMs/jobs).  
**Preserved Artifacts:** `runs/phase11_r18_r21_h100_20261221/` & Hugging Face `RumiaChannel/HHSA-Research` (non-destructive, SHA-256 verified).  
**Sealed Test Rule:** `test.jsonl` was **NEVER accessed or touched**.

---

## 1. R18 — Complete 128K Arm E Validation & Independent 4-Goal Verdict

Executed **fresh in the same session** alongside **Arm A (`Dense BF16`)** under identical model revision, checkpoint, corpus (`pg19_long_v1/dev.jsonl`, `n=8` books `001–008`, `nll_eval_tokens=64`, `retrieval_trials=15`, `gen128/repeat5/warmup3`, Full-Model CUDA Graph, `expandable_segments:True`), with `--strict-explicit-budgets` asserting before evaluation:
- `applied K = {3:32768, 7:32768, 11:32768, 15:16384, 19:16384, 23:16384, 27:16384, 31:32768}` (`sum K = 196,608`, `inherited_follower_budgets = {}`)
- `applied C = {3:32768, 7:32768, 15:16384, 27:32768}` (`sum C = 114,688`)
- `kivi_kernel_variant = opt_v2`, `kivi_num_splits = 32`, `zero_bf16_dual_retention = True`, `silent_fallbacks = 0`, `int8_ref_fallback_calls = 0`, `graph_captured_all = True`.
- **Cross-Session Numerical Reproducibility vs R17:** `max |R18 − R17| = 0.00e+00` on ALL 8 books for BOTH Arm A (vs R17 Step 1) and Arm E (vs R17 Step 2) across two independent H100 VMs!

### Independent 4-Goal Verdicts for Complete 128K Arm E (`formal_gate_passed = True`)

| Original HHSA Goal | Pre-Registered Criterion | R18 Same-Session Arm E vs Arm A | R20 Isolated OS-Process Confirmation (`expandable_segments:True`) | Independent Verdict |
|---|---|---|---|---|
| **Goal #1: Quality Non-Inferiority** | `ΔNLL <= +0.03`, Boot 95% CIu `<= +0.03`, Ret drop `<= 2.0 pp`, Frozen Backbone | **`ΔNLL = +0.003362`**, **Boot 95% CI `[-0.014069, +0.025758]`**, **t 95% CI `[-0.0229, +0.0297]`**, **Ret `15/15` vs `15/15` (`0.0 pp`)** | *(same configuration; bit-exact `0.00e+00` vs R17)* | **PASS (dev formal gate)** *(confirmatory proof still requires unseen `n>=20` books & `N>=200` retrieval trials per R22)* |
| **Goal #2: Decode TPOT Faster than Dense** | `gen128 / repeat5 / warmup3`, Full-Model CUDA Graph | **`11.7080 ± 0.0068 ms`** vs **`12.1289 ± 0.0164 ms`** (**`-420.9 µs`**, **`1.0359×` faster**) | **`11.6922 ± 0.0158 ms`** vs **`12.1267 ± 0.0194 ms`** (**`-434.5 µs`**, **`1.0372×` faster**) | **PASS** |
| **Goal #3: Actual KV Cache VRAM Reduction** | Real quantized static KV storage vs Dense BF16 | **`1,722.06 MiB`** vs **`4,150.25 MiB`** (**`-2,428.19 MiB` / `-58.51%`**, `2.452×` compression) | **`1,722.1 MiB`** vs **`4,150.2 MiB`** (payload `1,538.2` + meta `128.2` + sink/ring `6.1` + GDN `49.5 MiB`) | **PASS** *(isolated via Arm B as KIVI-driven; Indexer adds `18.03 MiB`)* |
| **Goal #4: Actual Total Peak VRAM Reduction** | Peak Allocated, Peak Reserved, **Peak NVML**, and Steady NVML | Alloc **`-2,104.0 MiB`**, Reserved **`-2,986.0 MiB`**, Steady NVML **`-4,956.0 MiB`** | Alloc **`-2,104.0 MiB`**, Reserved **`-2,986.0 MiB`**, **Peak NVML `-2,980.0 MiB`** (`40,758→37,778`), Steady NVML **`-4,956.0 MiB`** | **PASS under `expandable_segments:True`** *(FAIL on PyTorch default allocator: `+74 MiB` reserved / `+84 MiB` Peak NVML due to slab fragmentation!)* |

---

## 2. R19 — Complete 5-Arm Controlled Ablation at 128K (`A / B / C / D / E`)

Added **Arm C (`HHSA BF16 + INT8 + Split-K=16`)** matched to Arm E's exact R16 Grad K/C (`sumK=196,608, sumC=114,688`), yielding a complete `2×2` Quantization (`BF16` vs `K8V4`) × Sparsity (`Dense` vs `HHSA`) factorial plus Calibration (`Stage 3` vs `R16 Grad`):

| 128K Arm (`n=8` books `001–008`, `64` eval tok, R20 isolated TPOT/VRAM) | **Decode TPOT (ms)** | **vs Dense BF16** | **KV Cache (MiB)** | **Peak NVML (MiB)** | **Mean ΔNLL (Boot 95% CI)** | **Retrieval EM** |
|---|---:|---:|---:|---:|---:|---:|
| **A: Dense BF16** | `12.1267 ± 0.0194` | `1.000×` (`0 µs`) | `4,150.2` | `40,758.0` | `0.00000` | `15/15` |
| **B: Dense + K8V4** *(100% dense, `opt_v2 R=32`)* | **`16.4200 ± 0.0326`** | **`0.739×` (`+4,293 µs`)** | **`1,722.1`** | **`37,686.0`** | `+0.00168` `[-0.0011, +0.0045]` | `15/15` |
| **C: HHSA BF16 + INT8** *(matched R16 Grad K/C)* | **`10.9298 ± 0.0132`** | **`1.110×` (`-1,197 µs`)** | `4,150.2` | `40,788.0` | **`-0.00042`** `[-0.0189, +0.0229]` | `15/15` |
| **D: HHSA K8V4 + INT8 (Stage 3 Auto)** | `11.6927 ± 0.0113` | `1.037×` (`-434 µs`) | `1,722.1` | `37,780.0` | `+0.00737` `[-0.0107, +0.0305]` | `15/15` |
| **E: HHSA K8V4 + INT8 (R16 Grad)** | **`11.6922 ± 0.0158`** | **`1.037×` (`-435 µs`)** | **`1,722.1`** | **`37,778.0`** | **`+0.00336`** **`[-0.0145, +0.0256]`** | **`15/15`** |

### Six Separated Causal Effects
1. **KV Quantization Effect**: In Dense (`B − A`), K8V4 costs `+0.00168` ΔNLL and **`+4,293.3 µs` (`+35.4%`)** while saving `-2,428.1 MiB` KV / `-3,072 MiB` Peak NVML. In Matched Sparse (`E − C`, exact same K & C), K8V4 costs `+0.00378` ΔNLL and only **`+762.4 µs` (`+7.0%`)** while saving `-2,428.1 MiB` KV / `-3,010 MiB` Peak NVML.
2. **Sparse Selection Effect**: In BF16 (`C − A`), HHSA sparse selection + INT8 Indexer achieves **`-0.00042` ΔNLL** (virtually lossless) and **`-1,196.9 µs` (`1.110×` faster)** with `+30.0 MiB` Peak NVML overhead.
3. **Combined Sparsity + Indexer + Kernel Difference in K8V4 (`E − B`, explicitly NOT attributed to sparse selection alone)**: **`-4,727.8 µs` (`1.404×` faster than `Dense + K8V4`)**, `+0.00168` ΔNLL, `+92.0 MiB` Peak NVML.
4. **Quantization × Sparsity Interaction `(E − B) − (C − A)`**:
   - **TPOT Interaction = `-3,530.9 µs` (massive synergistic speedup!)** — sparse selection saves **`3.95×` more latency under K8V4 (`-4,728 µs`) than under BF16 (`-1,197 µs`)**, explaining why K8V4 alone fails Goal #2 (`+35.4%` slowdown) while HHSA + K8V4 achieves all 4 goals simultaneously.
   - **NLL Interaction = `+0.00210` nats** (small super-additive quantization × sparsity error).
5. **Indexer + Workspace Overhead**: `18.03 MiB` INT8 block cache + `0.76 MiB` Split-K scratch (`+20.0–20.6 MiB` peak allocated).
6. **Whole Calibration Policy Effect (`E − D`)**: **`ΔNLL = -0.00401`, Boot 95% CI `[-0.00659, -0.00127]`** (7/8 books improved), speed-neutral (`-0.5 µs`), memory-neutral (`-2 MiB`). **Caveat (R22):** Arm D and Arm E match `sumK=196,608` and `sumC=114,688`, but shift BOTH `K` (`L15: 32K→16K`, `L31: 16K→32K`) AND `C` (`L15: 32K→16K`, `L27: 16K→32K`); therefore `E − D` strictly measures the whole gradient-calibration policy effect rather than an isolated K-only intervention.

![Complete 5-Arm 128K Validation and Causal Decomposition](figures/fig9_r18_r19_five_arm_128k_decomposition.png)

---

## 3. R20 — Strictly Independent OS-Process Memory Confirmation (7 Distinct PIDs, 10 ms NVML Polling)

Every arm ran in its own fresh OS subprocess (`distinct_pids = True`: `802, 836, 943, 978, 1012, 1046, 1080`) on identical prompt `pg19_validation_001` (`L=131,072`) with a 10 ms background `pynvml` polling thread separating **Peak NVML** (prefill peak) from **Steady NVML** (post-decode):

| Isolated OS Process (`PID`, Allocator) | **Peak Alloc** | **Peak Resv** | **Peak NVML (Proc / Dev)** | **Steady NVML (Proc)** | **Weights** | **KV Payload** | **Quant Meta** | **Indexer** | **WS** | **Graph** | **Temp Alloc** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Dense BF16** (`802`, expandable) | `37,605.1` | `39,996.0` | `40,758 / 41,234` | `27,312.0` | `17,988.1` | `4,150.2` | `0.0` | `0.00` | `0.00` | `0.00` | `15,466.7` |
| **B: Dense K8V4** (`836`, expandable) | `35,481.1` | `36,924.0` | `37,686 / 38,162` | `22,284.0` | `17,988.1` | `1,538.2` | `128.2` | `0.00` | `0.50` | `0.00` | `15,770.4` |
| **C: HHSA BF16** (`943`, expandable) | `37,625.7` | `40,020.0` | `40,788 / 41,264` | `27,304.0` | `17,988.1` | `4,150.2` | `0.0` | `18.03` | `0.76` | `0.00` | `15,468.5` |
| **D: HHSA K8V4 St3** (`978`, expandable) | `35,501.2` | `37,012.0` | `37,780 / 38,256` | `22,358.0` | `17,988.1` | `1,538.2` | `128.2` | `18.10` | `0.76` | `0.00` | `15,772.1` |
| **E: HHSA K8V4 R16** (`1012`, expandable) | **`35,501.1`** | **`37,010.0`** | **`37,778 / 38,254`** | **`22,356.0`** | `17,988.1` | `1,538.2` | `128.2` | `18.03` | `0.76` | `0.00` | `15,772.1` |
| **A: Dense BF16** (`1046`, **default**) | `37,615.9` | `42,928.0` | `43,686 / 44,162` | `31,256.0` | `17,999.0` | `4,150.2` | `0.0` | `0.00` | `0.00` | `0.00` | `15,466.7` |
| **E: HHSA K8V4 R16** (`1080`, **default**) | `35,511.9` | **`43,002.0 (+74)`** | **`43,770 (+84) / 44,246`** | `29,380.0` | `17,999.0` | `1,538.2` | `128.2` | `18.03` | `0.76` | `0.00` | `15,772.1` |

*(All values MiB. K8V4 arms also hold `6.12 MiB` BF16 sink/ring buffer and `49.50 MiB` GDN recurrent state inside `kv_cache_total = 1,722.1 MiB`.)*

**Root-Cause Resolution of R7's `+86 MiB` Reserved Anomaly:** Even in **completely isolated OS processes**, PyTorch's default caching allocator fragments KIVI prefill temporary slabs (`temp_alloc = 15,772 vs 15,467 MiB`), pushing `Peak Reserved` up `+74 MiB` and `Peak NVML` up **`+84 MiB`** despite `-2,104 MiB` lower peak allocation. Enabling `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` eliminates virtual slab fragmentation entirely, delivering verified **isolated-process reductions of `-2,104 MiB` Peak Allocated, `-2,986 MiB` Peak Reserved, `-2,980 MiB` Peak NVML, and `-4,956 MiB` Steady NVML**!

![R20 Strictly Independent OS-Process Memory Confirmation](figures/fig10_r20_isolated_os_process_memory_11components.png)

---

## 4. R21 — 64K Causal Repair Status & Scientific Reservation

- **Code Repair Implemented & Verified (`88f1b3c`):** Added `strict_explicit_layer_budgets=True` to `StaticCandidateBuffer`, `StaticFusedSparseBackend`, and `--strict-explicit-budgets` to `p8b_formal_gate.py`. Whenever any full-attention layer or leader is omitted, OR applied `K/C` mismatches requested `K/C`, OR any implicit follower inheritance occurs, evaluation aborts **BEFORE** running a single NLL/retrieval/speed step (verified by `tests/test_r18_r21_pre_gpu_checks.py` and live on H100 in R18 & R19!).
- **64K 4-Cell GPU Re-Execution Deferred Under Budget Priority:** Priorities 1–3 (`R18`, `R20`, `R19`) consumed `$2.77 / $3.00` Compute cap, leaving `$0.23` (insufficient for the 4-cell 64K re-run `~$0.65`). In strict compliance with budget discipline and scientific honesty: **the formal 4-cell 64K GPU re-execution (`Cell A_true, B, C_true, D`) was NOT run**, and **100% L11 causal attribution remains strictly provisional until that matched 4-cell control completes.**

---

## 5. R22 — Scientific & Statistical Audit (Zero Sealed-Test Access)

- **Arm E vs Arm A (`n=8` books `001–008`, `64` eval tok):** Mean `ΔNLL = +0.003362`, `SD = 0.03145`, `SE = 0.01112`, Boot 95% CI `[-0.01447, +0.02562]` (R18 summary seed: `[-0.01407, +0.02576]`), parametric paired t 95% CI `[-0.02293, +0.02966]`, one-sided NI t-test `p = 0.02389`.
- **Leave-One-Book-Out (LOBO):** Mean `ΔNLL` ranges `[-0.00641, +0.00815]`; dropping `book002` yields `-0.00641` (`CIu +0.0046`), while dropping favorable `book004` or `book007` nudges `n=7` Boot CIu to `+0.0313` — underscoring why `n=8` lacks confirmatory margin.
- **Multiple Comparisons (`m=5` vs Arm A on reused dev set):** Raw `p_NI = 0.02389` becomes **`p_Holm = 0.07166`** (`p_Bonf = 0.11944`) after Holm–Bonferroni correction across the 5 evaluated dev-set comparisons.
- **NLL Power Analysis (`σ_Δ = 0.03145`, one-sided `α=0.05`, margin `+0.03`):** Current `n=8` has **`69.4%` power** at true `Δ=+0.0034` (`49.1%` at true `Δ=+0.010`). Reaching `80% / 90%` power requires **`n = 11–18` / `14–24` independent books** (`n >= 20–25` recommended for a future single-shot confirmatory run on unseen books).
- **Retrieval Non-Inferiority Design (`15/15 != 2.0 pp` proof):** Exact Clopper–Pearson 95% lower bound on `15/15` is **`78.2%` two-sided (`81.9%` one-sided)** — still statistically compatible with up to **`18.1–21.8 pp` true accuracy drop**! Certifying `<= 2.0 pp` drop with 0 errors requires at minimum **`N >= 149` (one-sided 95%) / `N >= 183` (two-sided 95%)** independent trials; accounting for `1–2%` discordant rate, our designed future confirmatory protocol specifies **`N = 250` paired independent trials** (`10 depths × 5 needle schemas × 5 unseen haystacks`, analyzed by paired Newcombe/Tango 95% CI, estimated `~$5.50` H100 cost, NOT run in this budget).

![R22 Statistical Audit: LOBO, Power Curve, and Retrieval NI Sample Size](figures/fig11_r22_statistical_audit_and_power.png)

---

## 6. R23 — Next-Generation Kernel & Algorithm Research (CPU-Only; Zero GPU Runs)

Preserving `opt_v2_gqa2_bk16 @ R=32` as the formal baseline, `src/hhsa/research/r23_next_kernel_and_algo_research.py` verified four CPU-only algorithmic prototypes for the next GPU research phase:
1. **Zero-Spill GQA-4 + `D256 → 2×128` Register-Tiled K8V4 Kernel:** Exact CPU parity verified (`relL2 = 2.19e-7`, `max_abs = 2.38e-7` vs full-D SDPA), cutting KV HBM reads by `2.0×` vs `opt_v2` and targeting `<= 128 regs/thread` (`0` spills, `R=64` → `4×64 = 256 CTAs` on H100). **Hypothesis discipline:** `255 regs/thread` + spills is treated strictly as a leading bottleneck hypothesis requiring Nsight Compute / SASS stall profiling on GPU; **`>=1.15×` speedup is strictly a future research target, NOT a measured claim.**
2. **Exact-Equivalence Partial / Hierarchical 2-Stage Top-K:** Verified **25/25 (`100%`) exact set equivalence** against global `torch.topk` across continuous AND heavily tied quantized scores using deterministic packed-int64 tie-breaking + linear `kthvalue` / chunked quantile-lower-bound pruning, laying the foundation for a fused INT8-score 128-bin histogram Top-K eliminating `torch.topk`'s `+226 µs` sorting cost.
3. **Layer-Selective Temporal Reuse (R12 Narrow Deployment):** Using real R7 Stage 6 telemetry (`L3: 75.5%`, `L7: 25.0%`, `L15: 1.6%`, `L27: 21.0%` at `δ=0.08`), restricting reuse strictly to `L3` projects `~71.5 µs/token` net saving with zero exposure to volatile `L15` (gated on predicated CUDA Graph launch with zero host-device sync).
4. **Hybrid Gradient + Synthetic Cliff-Probe Calibration:** Combines real R16 9B gradient weights `w_l` (protecting `L31` @ 128K) with a `~15s` synthetic delayed-copy margin-drop probe (protecting `L7/L11` @ 64K) on `train_corpus_v2` with zero dev leakage (illustrative CPU prototype selects `[11, 7]` @ 64K and `[11, 7, 3, 31]` @ 128K; real GPU probe deferred to next approved GPU phase).

---

## 7. Updated Hypothesis Registry (`H1–H16`)

| ID | Statement | Status | Evidence |
|---|---|---|---|
| **H1–H12** | Prior R1–R17 hypotheses | Preserved (see `06`, `09`) | R7–R17 |
| **H13** | Complete 128K Arm E passes all 4 pre-registered formal gates simultaneously in one frozen run | **SUPPORTED (dev formal)** | R18 H100: `formal_gate_passed=True`, `ΔNLL=+0.00336`, `CIu=+0.0258`, `15/15`, `TPOT -421 µs`, KV `-58.5%`, Peak NVML `-2,980 MiB` *(confirmatory unseen test still required)* |
| **H14** | R7's `+86 MiB` reserved increase was cross-arm allocator history | **REFUTED** | R20 isolated PIDs (`1046, 1080`): default allocator STILL shows `+74 MiB` reserved / `+84 MiB` Peak NVML in isolated processes; root cause is PyTorch default slab fragmentation, fully fixed by `expandable_segments:True` (`-2,980 MiB` Peak NVML) |
| **H15** | Sparsity × K8V4 yields a large synergistic TPOT interaction | **SUPPORTED** | R19+R20 5-Arm factorial: `(E−B)−(C−A) = -3,530.9 µs` (`3.95×` larger latency saving under K8V4 than BF16) |
| **H16** | `15/15` retrieval & `n=8` dev NLL suffice for confirmatory statistical proof | **REFUTED** | R22 audit: `15/15` allows up to `18.1–21.8 pp` drop (`N>=149–250` needed); `n=8` has `69.4%` power & `p_Holm=0.072` (`n>=20` unseen books needed) |
