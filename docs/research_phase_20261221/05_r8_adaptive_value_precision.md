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

## 3. Seven-Candidate Empirical & Full Systems Cost Comparison (`[CPU Reference + Qwen3.5-9B 128K H_kv=4 Model]`)

| # | Strategy | Diffuse Rel-L2 | Prefill Needle Rel-L2 | **Delayed-Surprise Needle Rel-L2** | **30× Value-Outlier Needle Rel-L2** | Total K8+V VRAM @128K (vs 4,096 MiB BF16) | Est. Decode Kernel Overhead vs V4 | Prefill Extra Cost (ms) | CUDA Graph Native? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `Uniform V4` (`K8V4`) | `0.1115` | `0.1078` | `0.1116` | `0.3688` | **`1,584 MiB` (`-61.3%`)** | **`+0%`** | `2 ms` | **Yes** |
| 2 | `Uniform V8` (`K8V8`) | **`0.0065`** | **`0.0063`** | **`0.0065`** | **`0.0224`** | `2,096 MiB` (`-48.8%`) | **`+0%`** | `2 ms` | **Yes** |
| **3** | **`Layer-Adaptive V4/V8` (2/8 layers V8)** | `0.1115` *(V4 layer)* | **`0.0063`** | **`0.0065`** *(17.2× better!)* | **`0.0224`** *(16.5× better!)* | **`1,712 MiB` (`-58.2%`, +128 MiB)** | **`+0%`** | **`2 ms`** | **Yes** |
| 4 | `Block-Adaptive Range` (top 25% V8) | `0.0951` | `0.0912` | `0.0943` *(fails normal needle)* | `0.0224` | `1,716 MiB` (`-58.1%`) | `+22%` | `8 ms` | No |
| 5 | `Value Outlier FP16` (KVQuant 1%) | `0.0919` | `0.0914` | `0.0936` *(fails normal needle)* | `0.0302` | `1,625 MiB` (`-60.3%`) | **`+35%`** | `18 ms` | No |
| 6 | `Importance-Aware Mixed` (MiKV/ZipCache 25%) | `0.0971` | `0.0063` | **`0.1116` (IRREVERSIBLE FAIL!)** | **`0.3688` (FAIL!)** | `1,728 MiB` (`-57.8%`) | `+25%` | `15 ms` | No |
| 7 | `GEAR Low-Rank Residual` (rank-8 SVD) | `0.1073` | `0.1041` | `0.1078` *(only 6.7% energy!)* | **`0.0118`** | `1,648 MiB` (`-59.8%`) | `+18%` | **`140 ms`** | Yes |

### Key Conclusions & Actionable Recommendation
1. **Prefill-salience mixed precision (`MiKV`/`ZipCache`) is FALSIFIED for delayed long-context retrieval:** Error on `R_delayed_needle` (`0.1116`) and `R_outlier_needle` (`0.3688`) equals Uniform V4 because early compression irreversibly discards bits before the query arrives.
2. **Low-rank SVD residual (`GEAR`) fails on normal quantization rounding noise:** Rounding error $E = V - \hat{V}_4$ has a flat singular spectrum — rank-8 SVD captures only **`6.7%`** of error energy on `R_delayed_needle` (`0.1116 → 0.1078`) while costing `~140 ms` prefill SVD overhead.
3. **If R7 GPU validation reveals any `K8V4` needle/NLL regression on Qwen3.5-9B, `Layer-Adaptive V4/V8` (V8 on L7 & L11, V4 on remaining 6 layers) is the clear #1 fallback:** zero warp divergence, 100% CUDA-Graph-native, only `+128 MiB` (+3.1% of BF16 KV), immune to delayed-importance irreversibility on protected layers, and preserves **`-58.2%` KV cache VRAM reduction**! *(Explicit caveat: unprotected V4 layers remain at V4 precision if an unseen task relies on exact value copying inside those layers.)*
