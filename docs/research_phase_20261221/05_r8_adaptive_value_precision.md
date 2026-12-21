# R8 Research Report: Adaptive Value Precision & The Delayed-Importance Irreversibility Problem (2026-12-21)

**Reproducible Code & Artifact:** `src/hhsa/research/r8_adaptive_value_precision.py` → `runs/research_phase_20261221/r8_adaptive_value_precision.json`  
**Figure:** `runs/research_phase_20261221/figures/r8_adaptive_value_precision.png`  
**Compute Spent:** `$0.00` (CPU reference & analytical systems cost model).

---

## 1. Motivation & The Irreversibility Problem

R3 discovered a sharp regime inversion: on diffuse/heavy-tail attention, sparsity dominates quantization (`1.04–2.64` vs `0.10`), whereas on **sharp needle retrieval (`low_entropy_needle`)**, sparse selection error drops to `0.0042` while **per-token V4 Value quantization (`0.1011`) becomes 24× larger than sparsity**.

Crucially, adaptive Value precision faces a fundamental **information-theoretic irreversibility constraint**:
> If token $j$ appears unimportant during prefill (low prefill attention score) and is therefore compressed to V4 ($\hat{v}_{j,4} = Q_4(v_j)$) while discarding its FP16/BF16 value vector, then when a later decode step $t$ unexpectedly queries token $j$ (e.g., delayed needle retrieval or sudden early re-reference), **the rounding error $e_j = v_j - \hat{v}_{j,4}$ is permanently lost and CANNOT be reconstructed by decode-time importance promotion**.

---

## 2. Primary-Source Prior-Art Audit & Novelty Assessment

| Prior Work & Primary Source | Core Value-Precision Mechanism | Handles Delayed-Surprise Irreversibility? | Systems / CUDA-Graph Cost |
|---|---|---|---|
| **KIVI** (`arXiv:2402.02750`) | Per-channel Key + per-token Value (`2–4` bit) + recent FP16 residual window | **No** (older tokens permanently low-bit) | Zero branching, CUDA-Graph-friendly |
| **KVQuant** (`arXiv:2401.18079`) | Non-uniform sensitivity-weighted quant + `1%` sparse FP16 outlier matrix (CSR/COO) | **Partial** (rescues extreme outliers only, not normal-range needles) | `+0.04 B/elem` CSR indices + `+35%` irregular scatter kernel overhead, breaks static graph |
| **MiKV** (`arXiv:2402.18096`) & **ZipCache** (`arXiv:2405.14256`) | Importance-aware mixed precision (keep prefill-salient tokens at higher bit-width, rest low-bit) | **NO** — catastrophically exposed to irreversibility on delayed needles | Requires prefill attention scores (conflicts w/ FlashAttn) + token precision map + `+25%` warp divergence |
| **GEAR** (`arXiv:2403.05527`) | Low-bit base + sparse outlier + rank-$r$ SVD residual correction on $E = V - \hat{V}_q$ | **Partial** (rescues correlated outlier error; fails on full-rank Gaussian rounding noise!) | `+140 ms` prefill SVD @ 128K + `+18%` decode matmul overhead |
| **SKVQ** (`COLM 2024`, `arXiv:2405.06219`) & **FAQ** (`arXiv:2403.04643`) | Sliding-window recent FP16 + channel reorder / quality-adaptive per-layer bit-width | Per-layer V8 protects whole layer from irreversibility | Static per-layer dispatch is zero-branching & Graph-native |

**Honest Novelty Assessment:** Per-layer mixed precision (FAQ) and outlier/salience/SVD schemes (KVQuant, MiKV, ZipCache, GEAR) all exist in 2024 literature. What is **HHSA-specific and practically decisive** is combining our **R2/R3 layer-sensitivity discovery** (in 3:1 GDN hybrids like Qwen3.5-9B, retrieval/induction criticality concentrates in just **2 of 8 full-attention layers**, L7 & L11) with **Layer-Adaptive `K8V8` / `K8V4`** — achieving **zero-branching, CUDA-Graph-native immunity to delayed-surprise irreversibility** on protected layers for only **`+128 MiB`** at 128K!

---

## 3. Seven-Candidate Single-Layer & 8-Layer Non-Oracle Equal-Memory Controls (`[CPU Synthetic Reference]`)

*(All kernel & prefill latency numbers below are **analytical estimates**, NOT GPU measurements. The single-layer protected arm is explicitly labeled an **oracle upper bound** — we do NOT claim L7 & L11 are empirically proven sufficient for delayed needles!)*

| # | Single-Layer Strategy (`S=1024, D=256`) | Diffuse Rel-L2 | Prefill Needle | **Delayed-Surprise Needle** | **30× Value-Outlier Needle** | Est. K8+V VRAM @128K (vs 4,096 MiB) | Est. Kernel Ovh vs V4 | CUDA Graph Native? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `Uniform V4` (`K8V4`) | `0.1115` | `0.1078` | `0.1116` | `0.3688` | **`1,584 MiB` (`-61.3%`)** | `+0%` | Yes |
| 2 | `Uniform V8` (`K8V8`) | `0.0065` | `0.0063` | `0.0065` | `0.0224` | `2,096 MiB` (`-48.8%`) | `+0%` | Yes |
| 3 | `Oracle Protected-Layer Upper Bound` *(oracle!)* | `0.1115` | `0.0063` | `0.0065` *(oracle!)* | `0.0224` | `1,712 MiB` (`-58.2%`) | `+0%` | Yes |
| 4 | `Block-Adaptive Range` (top 25% V8) | `0.0951` | `0.0912` | `0.0943` | `0.0224` | `1,716 MiB` (`-58.1%`) | `+22%` *(est)* | No |
| 5 | `Value Outlier FP16` (KVQuant 1%) | `0.0919` | `0.0914` | `0.0936` | `0.0302` | `1,625 MiB` (`-60.3%`) | `+35%` *(est)* | No |
| 6 | `Importance-Aware Mixed` (MiKV/ZipCache 25%) | `0.0971` | `0.0063` | **`0.1116` (IRREVERSIBLE FAIL)** | **`0.3688` (FAIL)** | `1,728 MiB` (`-57.8%`) | `+25%` *(est)* | No |
| 7 | `GEAR Low-Rank Residual` (rank-8 SVD) | `0.1073` | `0.1041` | `0.1078` *(6.7% energy)* | `0.0118` | `1,648 MiB` (`-59.8%`) | `+18%` *(est)* | Yes |

### 3.1 Non-Oracle 8-Layer Equal-Memory Controls (`2/8` V8 Layers = `1,712 MiB` @ 128K) & Train-Only Selector
To remove oracle leakage, we evaluate **fixed, random, alternative, worst-case unprotected, and train-only selected** 2-of-8 layer policies (`select_v8_layers_train_only`, zero eval leakage!) across 3 test-time delayed-needle distributions:

| 8-Layer Policy (Equal Memory = `1,712 MiB` for 2/8 V8) | `S1`: In-Dist (`80%` on L7/L11) | `S2`: Shifted (`70%` on L23/L27 — **wrong layer ID!**) | `S3`: Uniform All 8 Layers | **Worst-Case Unprotected Layer** |
|---|---:|---:|---:|---:|
| `Uniform V4` (`0/8`, `1,584 MiB`) | `0.1116` | `0.1116` | `0.1116` | `0.1116` |
| `Uniform V8` (`8/8`, `2,096 MiB`) | `0.0065` | `0.0065` | `0.0065` | **`0.0065`** *(only guaranteed worst-case!)* |
| `Oracle Upper Bound` (`2/8`, knows needle layer) | `0.0065` | `0.0065` | `0.0065` | `0.0065` *(non-implementable oracle)* |
| `Fixed L7/L11` (`2/8`) & `Train-Only Selector` (`{7, 11}`) | **`0.0275`** *(4.1× < V4)* | **`0.1011` (WORSE than random!)** | `0.0853` | **`0.1116`** *(unprotected V4 miss!)* |
| `Alt Pair {L3, L27}` (`2/8`) | `0.1032` | `0.0695` | `0.0853` | `0.1116` |
| `Alt Pair {L15, L31}` (`2/8`) | `0.1053` | `0.1011` | `0.0853` | `0.1116` |
| `Random 2-of-8 Mean` (`C(8,2)=28` pairs) | `0.0853` | `0.0853` | `0.0853` | `0.1116` |

**Honest R8 Conclusion (Reconciled with R7):** Layer-Adaptive V4/V8 is **highly sensitive to critical-layer identification**: it cuts expected error 4.1× in-distribution (`S1`) yet underperforms random selection under deep-layer shift (`S2: 0.1011 vs 0.0853`), and EVERY partial V4/V8 scheme retains `0.1116` worst-case error on unprotected layers. Meanwhile, R7 observed `0/30` needle misses under uniform `K8V4` (allowing up to `~10%` failure rate by the rule of three on 1 passkey format), so R8 remains a well-characterized fallback rather than an urgent Qwen3.5-9B blocker.
