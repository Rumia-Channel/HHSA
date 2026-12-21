# R3 & R4 Research Report: Sparsity × Quantization Interaction & H100 Dense Crossover Model (2026-12-21)

**Reproducible Code & Artifacts:**
- R3 script & JSON: `src/hhsa/research/r3_sparsity_quant_interaction.py` → `runs/research_phase_20261221/r3_interaction_analysis.json`
- R4 script & JSON: `src/hhsa/research/r4_dense_crossover.py` → `runs/research_phase_20261221/r4_crossover_analysis.json`
- Figures: `runs/research_phase_20261221/figures/r3_quant_sparsity_interaction.png`, `runs/research_phase_20261221/figures/r4_dense_crossover_and_amdahl.png`

---

## Part I — R3: Sparsity × Quantization Interaction (`[CPU Reference]`, $S=1024, K=128, D=128, H=8$)

### 1.1 Complete 9-Arm × 7-Distribution Matrix (Mean Attention Output Relative L2 Error vs FP32 Dense)

*(Distinct IDs `R3-A..R3-H` preserve existing P3 A–G protocol labels untouched.)*

| Stress Distribution | `R3-B1` Dense K8V4 | `R3-B2` Dense K4V4 | `R3-C` HHSA BF16+BF16Idx | `R3-D` HHSA BF16+INT8Idx | `R3-E` HHSA K8V4+BF16Idx | **`R3-F` HHSA K8V4+INT8Idx** | **`R3-H` HHSA K4V4+INT8Idx** | INT8 Idx Jaccard | Triangle Residual $I_{\text{K8V4+I8}}$ | Bound Tightness (Emp/Bound) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Isotropic Gaussian | `0.099` | `0.132` | `2.417` | `2.417` | `2.431` | **`2.431`** | `2.436` | `1.000` | `-0.257` (sub-add) | `0.055` (18× loose) |
| Heavy-Tail Student-t | `0.102` | `0.125` | `1.038` | `1.038` | `1.048` | **`1.048`** | `1.062` | `1.000` | `-0.114` (sub-add) | `0.080` (13× loose) |
| 50× Key Outliers | `0.098` | `0.197` | `1.474` | `1.477` | `1.481` | **`1.483`** | `1.501` | `0.960` | `-0.303` (sub-add) | `0.153` (6.5× loose) |
| **Low-Ent Needle** | **`0.101`** | **`0.113`** | **`0.004`** | **`0.004`** | **`0.101`** | **`0.101`** | **`0.113`** | **`1.000`** | **`-0.004`** | **`0.220` (4.5× loose)** |
| High-Ent Diffuse | `0.100` | `0.100` | `2.639` | `2.634` | `2.658` | **`2.653`** | `2.653` | `0.980` | `-0.506` (sub-add) | `0.035` (28× loose) |
| Near-Tie Top-K | `0.099` | `0.099` | `1.692` | `1.692` | `1.703` | **`1.703`** | `1.704` | `1.000` | `-0.204` (sub-add) | `0.036` (28× loose) |
| Extreme Value Norms | `0.099` | `0.136` | `1.930` | `1.930` | `1.940` | **`1.940`** | `1.874` | `1.000` | `-0.159` (sub-add) | **`0.0041` (244× loose)** |

### 1.2 Four Scientific Conclusions from R3
1. **Regime Inversion (Sparsity vs V4 Dominance):** On diffuse/outlier/heavy-tail layers, sparse truncation (`1.04–2.64`) dwarfs KV quantization (`0.10–0.20`). **On sharp needles (`low_entropy_needle`), this inverts completely:** sparse error is only `0.0042`, while **V4 per-token quantization (`0.1011`) is 24× larger than sparsity**! Moving `K8 → K4` adds only `+0.0114` (`0.1011 → 0.1125`) — except under `50× Key Outliers` where Dense K4V4 degrades `0.098 → 0.197` (**2.0× worse** than K8V4!). **Actionable Design Rule:** Keep **`K8V4` first** (completely absorbs 50× outlier keys), and monitor exact-copying needle heads under V4 on GPU (`P3a`).
2. **Sub-Additive Triangle Residual (Vector Cancellation, Not Factorial ANOVA):** Across ALL 7 stress distributions, $I = \|E_{\text{joint}}\| - (\|E_{\text{sparse}}\| + \|E_{\text{kv}}\| + \|E_{\text{idx}}\|) < 0$, confirming expected vector cancellation / sub-additive combination rather than super-additive blowup.
3. **INT8 Indexer Ranking Fidelity & Split-K Precision:** Symmetric per-row INT8 Indexer retains **`Jaccard = 0.960–1.000`** even under 50× outliers. Split-K FP32 LSE reduction across $R \in \{1, 4, 8, 16, 32\}$ stays within `< 10^{-5}` Rel-L2 of single-pass attention. Across 8 stacked residual layers with `LayerNorm` and `25×` key outliers, hidden-state divergence grows **sub-linearly (`0.19 → 0.34`)**, with `K8V4+INT8` tracking `BF16` within `< 0.02`.
4. **Worst-Case Bounds Are Vacuously Loose (`4.5×–244×`):** Standard triangle + Lipschitz softmax upper bounds multiply global $\|V\|_{\max}$ by global $\|\Delta\text{logit}\|_\infty$, ignoring concentration and cancellation. Practical safety certification MUST rely on empirical calibration and formal GPU gates, not worst-case triangle inequalities.

---

## Part II — R4: H100 Dense Crossover & Non-Double-Counted Performance Model

### 2.1 Calibrated Non-Double-Counted H100 SXM5 Model (`<= 13.9 µs` Residual on All 5 Measured Anchors)
Anchored strictly on measured H100 medians (`Qwen3.5-9B`, `B=1`, CUDA Graph, Split-K=16; **caveat:** historical H100 runs used short speed tier `gen32/repeat2`, NOT formal `gen128/repeat5/warmup3`!):
- **Dense BF16 (`[Measured Historical GPU]`):** `64K = 10.703 ms`, `128K = 12.355 ms` →
  - **Non-Attention Backbone Floor:** $T_{\text{backbone}} = \mathbf{9.051\text{ ms}}$ (24 GDN layers + 32 FFNs + LM head + projections + norms; invariant to $S$!).
  - **Dense Full-Attention Slope (8 layers, verified $H_{kv}=4, D=256$ → `32,768 B/tok` = `2,048 MiB` per 64K):** $a_{\text{dense}} = \mathbf{0.02521\text{ }\mu\text{s/tok}}$ (`1.652 ms` per `+64K` tokens → **`1,300 GB/s`** achieved HBM3 bandwidth, ~39% of 3.35 TB/s peak!).
- **HHSA BF16 Split-K=16 (`[Measured Historical GPU]`):** Fitted across 5 measured points (`64K K8K=10.835`, `64K K10K=10.899`, `128K K16K=11.238`, `128K K24K=11.547`, `128K K32K=11.913 ms`) with **max residual `13.9 µs` (`0.12%`)**:
  $$T_{\text{HHSA}}(S, \bar{K}, C) = 9051 + 1379.3 + 0.00130\,S + 0.03463\,\bar{K} + 0.00126\,C \;\; [\mu\text{s}].$$
  Notice that gathered sparse BF16 reads cost `0.03463 µs/tok` (`1.37×` per-token cost of contiguous Dense `0.02521 µs/tok`), while fixed HHSA orchestration (`proj + Top-C/K + Split-K reduce + extra graph launches`) adds `1,379 µs`.

### 2.2 Non-Double-Counted 11-Component Decomposition (`µs/step`, Exclusive Scopes)

| Exclusive Component | 64K Dense BF16 | 64K HHSA BF16 (`K=10K`) | 64K HHSA K8V4+INT8 *(Est ±20%)* | 128K Dense BF16 | 128K HHSA BF16 (`K=24K`) | 128K HHSA K8V4+INT8 *(Est ±20%)* |
|---|---:|---:|---:|---:|---:|---:|
| 1. Non-Attention Backbone (24 GDN + 32 FFN + Head) | `9,050.9` | `9,050.9` | `9,050.9` | `9,050.9` | `9,050.9` | `9,050.9` |
| 2. Dense Contiguous KV Scan (8 full-attn layers) | `1,652.1` | `0.0` | `0.0` | `3,304.2` | `0.0` | `0.0` |
| 3. Indexer Q/K/W Projections & Block Update | `0.0` | `320.0` | `185.6` | `0.0` | `320.0` | `185.6` |
| 4. Indexer $O(S)$ Leader Block Scan (4 leaders) | `0.0` | `85.2` | `49.4` | `0.0` | `170.4` | `98.8` |
| 5. Top-C/Top-K Selection & Follower Rerank | `0.0` | `451.3` | `451.3` | `0.0` | `492.6` | `492.6` |
| 6. Sparse Gather & Attention Compute (`8 layers`) | `0.0` | `354.6` | `205.7` | `0.0` | `851.1` | `493.6` |
| 7. KIVI Dequantization & Group-Scale Metadata | `0.0` | `0.0` | `85.0` | `0.0` | `0.0` | `85.0` |
| 8. Split-K=16 Partial LSE Reduction (8 layers) | `0.0` | `220.0` | `220.0` | `0.0` | `220.0` | `220.0` |
| 9. Extra Graph Launches & Barrier Overhead | `0.0` | `429.3` | `429.3` | `0.0` | `429.3` | `429.3` |
| **Total Decode TPOT (`ms/tok`)** | **`10.703`** | **`10.911`** *(meas `10.899`)* | **`10.677`** *(`-0.24%`)* | **`12.355`** | **`11.533`** *(meas `11.547`)* | **`11.056`** *(`-10.5%`)* |

### 2.3 Answers to All 8 R4 Questions
1. **Exact µs reduction needed to beat Dense at 64K Strict:** **`> 196.4 µs`** (`> 24.6 µs/layer` across 8 layers, or `> 49.1 µs/leader`). Analytical projection indicates K8V4 + INT8 Indexer saves `~234 µs` (`±20%`), sitting right at the crossover boundary (`[GPU-Required]`).
2. **Upper bound on $\bar{K}$ to stay faster than Dense at 128K (`C=65,536`, BF16 Split-K=16):** **`K_mean <= 48,307` tokens** (`36.9%` of 128K).
3. **Optimal Split-K count $R^*$:** With verified $H_{kv}=4$ at $B=1$, $R=1$ launches only `4` threadblocks (`3.0%` of H100's 132 SMs!), explaining the measured 24.6 ms → 11.55 ms cliff. **`R = 16`–`32`** achieves `48.5%–97.0%` SM occupancy with only `256–512 KiB` workspace; `P3` will sweep `R ∈ {4, 8, 16, 32}` for KIVI!
4. **KIVI K8V4 bandwidth vs dequantization break-even:** Analytical break-even is **`K_mean ≈ 5,844` tokens** (consistent with A100 32K measured K8V4 beating BF16 by `-376 µs`).
5. **When does the Indexer bottleneck?** At fixed `K=8,192`, the $O(S)$ Indexer scan overtakes sparse attention only above **`S ≈ 219K` tokens** (and for proportional `K = 0.156 S`, Indexer remains `< 4%` of attention at all $S$).
6–8. **Amdahl Ceiling & Total Peak VRAM Floor (`Primary B=1` vs Independent Scenarios, Verified $H_{kv}=4$):**

| Scenario | Primary Contract? | KV Share of Peak VRAM | Est. Total Peak VRAM Cut (K8V4) | Dense Peak VRAM (GiB) | Attn Share of Dense TPOT | Amdahl Theoretical Max Speedup |
|---|---|---:|---:|---:|---:|---:|
| **Primary `B=1` BF16 Unchunked 64K** | **YES** | **`7.2%`** | **`4.5%`** (`~1.24 GiB`) | `27.78` | `15.4%` | **`1.182×`** |
| **Primary `B=1` BF16 Unchunked 128K** | **YES** | **`10.6%`** | **`6.6%`** (`~2.48 GiB`) | `37.59` | `26.7%` | **`1.365×`** |
| Chunked Prefill `B=1` BF16 128K | Independent | `17.7%` | `11.0%` | `22.55` | `26.7%` | `1.365×` |
| W4A16 + Chunked `B=1` 128K | Independent | `37.9%` | **`23.5%`** | `10.54` | `51.6%` | **`2.065×`** |
| Batched `B=8` Chunked BF16 128K | Independent | `61.6%` | **`38.2%`** | `51.92` | `69.7%` | **`3.296×`** |
| Batched `B=16` Chunked BF16 64K | Independent | `61.2%` | **`37.9%`** | `52.31` | `66.2%` | **`2.956×`** |
| Long Context `256K` Chunked `B=1` | Independent | `30.1%` | **`18.7%`** | `26.55` | `42.2%` | `1.729×` |
| Gemma 4 12B Q4 Chunked `B=1` 128K | Independent | `15.4%` | `9.5%` | `10.16` | `38.2%` | `1.619×` |
