# R7 & R9-A Scientific Integrity Audit: First H100 Validation, Dual Advisory Critique & Updated Verdicts (2026-12-21)

**Hardware & Cost Audit:** `1 × NVIDIA H100 80GB HBM3` (`hhsa-r7-h100`, VM `e279daa5-9173-4ccd-9570-6f7fc5dbb835`), live wall runtime **`28m 49s`** (`06:16:15Z → 06:45:04Z`), **exact Compute spend = `$2.40 USD`** (`$84.10 → $81.70`, Target `<= $7.00`, Hard Cap `$10.00`), VM **permanently deleted** (`lor vm list = []`, `lor compute list = []`).  
**Reproducible Audit Script & Artifacts:** `src/hhsa/research/r9_scientific_integrity_audit.py` → `runs/research_phase_20261221/r9a_scientific_integrity_audit.json`, raw H100 runs preserved intact under `runs/phase9_r7_h100_20261221/` (tarball SHA-256 `db11d65f55bf7556a0089c30db9621aa7f0eaa428e25ecaa4b6c85e2920fddb2`).  
**Independent Advisory Reviews Incorporated:** `anthropic/claude-opus-5-5` (confounds, statistical power, reserved VRAM, baseline reconciliation) and `openai/gpt-6.3-astra` (exact Triton KIVI/INT8 line-level performance bottlenecks). **All pre-registered acceptance criteria remain untouched.**

---

## 1. Transparent Experimental Limitations & Implementation vs Execution Separation

1. **Stage 2 Calibration Limitation (`K-only` vs Post-Review `Joint K/C`):** The live H100 Stage 2 calibration (`stage2_arm8a_train_v2_curves_64k.json`) ran on HEAD `b85d604/3e6b849`, which swept only the smallest feasible $C \ge K$ (`k_only_smallest_feasible_c` baseline) — **NOT** full Joint $(K, C)$ coverage. Following external code review, `p1_collect_train_corpus_v2_curves.py` has been upgraded separately on CPU with explicit `--measurement-mode {k_only, joint_kc}`, exact `(layer, K, C, sample_id)` lookup with zero cross-C substitution, and `calibrate_joint_kc_from_bundle()`. Existing R7 H100 artifacts are preserved intact and explicitly labeled `k_only` baseline.
2. **Kernel Environment (`fla` vs `causal_conv1d`):** `flash-linear-attention` (`fla`) WAS installed on the H100 VM (fast Triton GDN kernels active for BOTH Dense & HHSA); `causal_conv1d` had no prebuilt wheel and fell back to PyTorch identically for BOTH arms (within-run Dense-vs-HHSA Δ is matched, while absolute TPOT and `%` ratios carry this caveat).
3. **Missing `Dense + K8V4` Control Arm:** Goal #3 (`-57.7% / -58.5%` KV VRAM reduction) comes from KIVI quantization, NOT the sparse selection component of HHSA. A `Dense + K8V4` control arm is scheduled in the next GPU matrix.

---

## 2. Complete Condition Diff: Stage 4 vs Stage 4b (Exposing Three-Way Confounding!)

| Dimension | Stage 4 (`stage4_64k_formal_auto_k8v4_int8`) | Stage 4b (`stage4b_64k_causal_manual_L7L11_k8v4_int8`) | Confound Impact |
|---|---|---|---|
| **Classification** | Pre-registered `train_corpus_v2` Auto policy (`k_only` baseline) | **EXPLORATORY / POST-HOC dev run** (chosen *after* inspecting Stage 4 per-book dev errors!) | Stage 4b is **NOT** an independent confirmatory proof |
| **Effective `K` per layer** (`sum=81,920`) | `L3=16K, L7=16K, L11=8K, rest=8K` | `L3=8K, L7=16K, L11=16K, rest=8K` | Changed BOTH `L3 (-8K)` and `L11 (+8K)` |
| **Effective `C` per leader** | **`{3:16K, 7:16K, 15:8K, 27:8K}` (`sum=49,152`)** | **`{3:32K, 7:32K, 15:32K, 27:32K}` (`sum=131,072`, 2.67× larger!)** | **CRITICAL CONFOUND (Opus 5.5):** `C` changed alongside `K` — cannot isolate L3→L11 from C-expansion without a clean 2×2 test! |
| **Books / Needle / Speed** | Identical 8 books (`001–008`), 15 trials, `gen128/rep5/warmup3` CUDA Graph | Identical 8 books (`001–008`), 15 trials, `gen128/rep5/warmup3` CUDA Graph | Matched evaluation harness |
| **Measured TPOT (`HHSA vs Dense`)** | `11.0506` vs `10.6695 ms` (`+381.1 µs`) | `11.2775` vs `10.6750 ms` (`+602.5 µs`) | Stage 4b's `+226.9 µs` extra latency over Stage 4 aligns with its `2.67×` larger `C` pools! |

---

## 3. Per-Document Paired ΔNLL, Sensitivity (`excl. book001`), Leave-One-Book-Out & Power Audit

| Book ID (`pg19_validation_*`) | Stage 4 (64K Auto, `C=8K/16K`) | Stage 4b (64K Post-Hoc `L7/L11`, `C=32K`) | Stage 5 (128K Auto, `B=196,608`) |
|---|---:|---:|---:|
| `001_bfb98bc955` | **`+0.299008`** | `-0.014912` | `-0.019635` |
| `002_03927e9d14` | `+0.008861` | `-0.001480` | **`+0.102080`** |
| `003_daeac7e052` | `-0.007699` | `-0.011461` | `+0.019493` |
| `004_bc2797f46e` | `+0.092164` | `+0.074418` | `+0.022482` |
| `005_1dc64c7249` | `-0.029898` | `-0.012473` | `+0.031831` |
| `006_de32b3713d` | `-0.038193` | `-0.030709` | `-0.016499` |
| `007_05ff17da7b` | `+0.009578` | `+0.006378` | `+0.014298` |
| `008_ce6b7e1629` | `-0.076322` | `-0.087179` | `+0.000486` |
| **8-Book Mean / SD / SE** | `+0.03219 / 0.1183 / 0.0418` | `-0.00968 / 0.0445 / 0.0157` | `+0.01932 / 0.0382 / 0.0135` |
| **Student-t 95% CI** | `[-0.06674, +0.13112]` | `[-0.04690, +0.02755]` *(narrowly <=0.03)* | `[-0.01259, +0.05122]` |
| **Bootstrap 95% CI (`B=10,000`)** | `[-0.02982, +0.11614]` (`P>0.03: 0.476`) | `[-0.03889, +0.02005]` (`P>0.03: 0.004`) | `[-0.00259, +0.04660]` (`P>0.03: 0.191`) |
| **Excluding `book001` (`n=7`)** | **`-0.00593`** (`bootCI [-0.0392, +0.0324]`) | `-0.00894` (`bootCI [-0.0416, +0.0251]`) | `+0.02488` (`bootCI [+0.0029, +0.0533]`) |
| **80%-Power MDE (`n=8`, 256 tok)** | **`0.1364 nats/tok`** (`4.5× > 0.03`!) | **`0.0513 nats/tok`** (`1.7× > 0.03`!) | **`0.0440 nats/tok`** (`1.5× > 0.03`!) |

- **Leave-One-Book-Out (LOBO) Summary (`r9a_scientific_integrity_audit.json`):** In Stage 4, dropping ONLY `book001` flips mean ΔNLL from `+0.0322` to `-0.0059`. In Stage 5, dropping ONLY `book002` drops mean ΔNLL from `+0.0193` to `+0.0075` (with `bootCI95_hi = +0.0191 <= 0.03`!). In Stage 4b, dropping `book008` (`-0.0872`) raises mean ΔNLL to `+0.0014` (`bootCI95_hi = +0.0309`, `tCI95_hi = +0.0345`).
- **Statistical Power Honesty:** With `n = 8` books (`32` tokens/book = `256` tokens), `MDE80` (`0.044–0.136`) exceeds the `0.03` margin; the JSON explicitly tags CIs `exploratory_diagnostic_only_NOT_statistical_non_inferiority_proof`. Stage 4b's `-0.0097` CI spans `0` (NOT evidence of "beating Dense"). Similarly, `0/30` needle misses (`15/15` @ 64K + `15/15` @ 128K) still allows an upper failure rate up to **`~10%`** (rule of three `3/30`) on a single passkey format; we do NOT claim V4 is universally proven lossless.

---

## 4. Formal TPOT Repeat Statistics, Allocated vs Reserved Peak VRAM & Independent 4-Goal Verdicts

| Metric | Stage 4 (64K Auto) | Stage 4b (64K Post-Hoc `L7/L11, C=32K`) | Stage 5 (128K Auto) |
|---|---|---|---|
| **Dense TPOT 5-repeat med / std (`ms`)** | `10.6695` / `0.0061` | `10.6750` / `0.0061` | `12.3183` / `0.0061` |
| **HHSA TPOT 5-repeat med / std (`ms`)** | `11.0506` / `0.0838` (`+381.1 µs`) | `11.2775` / `0.0113` (`+602.5 µs`) | `12.7133` / `0.0070` (`+395.0 µs`) |
| **KV Cache VRAM (`Dense → HHSA`)** | `2,102.3 → 890.1 MiB` (`-57.7%`, `+9.0` idx) | `2,102.3 → 890.1 MiB` (`-57.7%`) | `4,150.3 → 1,722.1 MiB` (`-58.5%`, `+18.1` idx) |
| **Peak VRAM `allocated` (`Dense → HHSA`)** | `27,834.4 → 26,784.1 MiB` (**`-1,050.3 MiB, -3.77%`**) | `27,834.4 → 26,784.1 MiB` (**`-1,050.4 MiB, -3.77%`**) | `37,615.9 → 35,511.8 MiB` (**`-2,104.1 MiB, -5.59%`**) |
| **Peak VRAM `reserved` (`Dense → HHSA`)** | `30,542 → 30,578 MiB` (**`+36 MiB` HIGHER!**) | `30,542 → 30,578 MiB` (**`+36 MiB` HIGHER!**) | `42,854 → 42,940 MiB` (**`+86 MiB` HIGHER!**) |
| **Goal #1 Quality (Strict)** | **FAIL** (`+0.0322`, `CIu +0.117`) | **PASS (Exploratory / Post-Hoc)** (`-0.0097`, `CIu +0.020`) | **FAIL Strict / PASS Screen** (`+0.0193`, `CIu +0.047`) |
| **Goal #2 Faster-than-Dense TPOT** | **FAIL** (`+381 µs`) | **FAIL** (`+603 µs`) | **FAIL** (`+395 µs`) |
| **Goal #3 Actual KV Cache Reduction** | **PASS (via KIVI)** (`-57.7%`) | **PASS (via KIVI)** (`-57.7%`) | **PASS (via KIVI)** (`-58.5%`) |
| **Goal #4 Actual Total Peak VRAM Cut** | **INCONCLUSIVE** (`allocated PASS -3.8%`, `reserved FAIL +36 MiB`) | **INCONCLUSIVE** (`allocated PASS -3.8%`, `reserved FAIL +36 MiB`) | **INCONCLUSIVE** (`allocated PASS -5.6%`, `reserved FAIL +86 MiB`) |

---

## 5. Standalone Kernel vs End-to-End Reconciliation & R4 Failure Analysis
- **Why standalone microbenchmarks (`8×185 + 4×382 ≈ 3.0 ms` @ 64K) do NOT simply add to Dense `10.67 ms`:** (1) Dense itself spends `~1.65 ms` (64K) / `~3.30 ms` (128K) on full attention, (2) microbenchmarks used eager CUDA-event launches (including host/launch overhead removed inside Full-Model CUDA Graph), and (3) Stage 4 used smaller heterogeneous `K` & `C` (`49K` total `C`). **Accordingly, we drop any naive subtraction claim (`10.24 ms / -13.4%`)**: anchored on historical BF16 HHSA (`11.55 vs 12.34 ms`, `-6.5%` @ 128K; `10.90 vs 10.70 ms`, `+1.8%` @ 64K), bringing KIVI K8V4 to BF16 kernel parity realistically targets **`~11.5 ms` (`~-6.5%`) at 128K**, while 64K requires **both** KIVI kernel optimization AND INT8 selection optimization (see `07_r10_k8v4_kernel_optimization.md`)!
- **R4 Model Residuals:** Peak `allocated` VRAM cuts (`3.77%` / `5.59%`) directionally confirmed R4's `H_kv=4` predictions (`4.5%` / `6.6%`, over-predicted cut by `16–19%` relative). Decode TPOT predictions (`10.68 / 11.06 ms`) were **falsified (`+374 / +1,658 µs` residuals; `HYP-R4-1` REJECTED)** because R4 extrapolated A100 bandwidth-bound KIVI scaling (`0.58×` BF16) to H100 HBM3 (`3.35 TB/s`), where `triton_kivi_static_sparse_attention` instead ran **`2.21×–2.65×` slower than BF16**!
