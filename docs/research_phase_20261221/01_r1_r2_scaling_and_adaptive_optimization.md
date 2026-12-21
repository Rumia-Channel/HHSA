# R1 & R2 Research Report: Attention Budget Scaling Law & Automatic Budget Optimization (2026-12-21)

**Reproducible Code & Artifacts:**
- R1 script & JSON: `src/hhsa/research/r1_scaling_law.py` → `runs/research_phase_20261221/r1_scaling_analysis.json`
- R2 script & JSON: `src/hhsa/research/r2_budget_optimization.py` → `runs/research_phase_20261221/r2_optimization_analysis.json`
- Figures: `runs/research_phase_20261221/figures/r1_scaling_law_and_layer_amr.png`, `runs/research_phase_20261221/figures/r2_proxy_validation_and_pareto.png`

---

## Part I — R1: Attention Budget Scaling Law ($K_{\min}(S)$)

### 1.1 Rigorous Definition & Grid-Censoring Distinction
For a fixed frozen model $M$, evaluation corpus $\mathcal{D}$, and quality constraint $\mathcal{Q}(\Delta\text{NLL} \le \epsilon, \text{CI}_{95,\text{upper}} \le \epsilon, \Delta\text{EM} \le 2\text{ pp})$ with $\epsilon = 0.03$:
- **True continuous minimum budget:** $$K_{\min}(S; \mathcal{Q}) = \inf\{K \in [1, S] : \mathcal{Q}(S, K)\ \text{holds}\}.$$
- **Observed discrete upper bound:** $$\hat{K}_{\min}^{\text{obs}}(S) = \min\{K \in \mathcal{G}_{\text{tested}}(S) : \mathcal{Q}(S, K)\ \text{holds}\}.$$
- **Censoring bracket:** If $K_{\text{fail}}^{-}(S)$ is the largest tested budget below $\hat{K}_{\min}^{\text{obs}}(S)$ that failed $\mathcal{Q}$, then the true unobserved $K_{\min}(S)$ lies in the interval $(K_{\text{fail}}^{-}(S),\, \hat{K}_{\min}^{\text{obs}}(S)]$. Treating $\hat{K}_{\min}^{\text{obs}}(S)$ as exact biases scaling exponents upward whenever $\mathcal{G}_{\text{tested}}$ is coarse (e.g., powers of 2).

### 1.2 Extracted Historical Qwen3.5-9B Brackets (`40` formal-gate arm-length rows, `[Measured Historical GPU]`)

| Context Length $S$ | Books $n$ | Uniform No-Clamp Screening Bracket $(K_{\text{fail}}^{-}, \hat{K}_{\min}]$ | Uniform Screening $K/S$ | Uniform Strict PASS $\hat{K}_{\min}$ | Best incl. Adaptive Screening $\bar{K}$ | Best incl. Adaptive Strict $\bar{K}$ | Confounds Noted |
|---:|---:|---|---:|---:|---:|---:|---|
| **16,384** | 9 | $(-, 2048]$ *(4-book ablation passed at 1024)* | 12.5% | **2,048** | 2,048 | **2,048** | `stage0` ckpt |
| **32,768** | 9 | $(-, 2048]$ | 6.25% | **8,192** *(4096 CIu=`0.03083`)* | 2,048 | **8,192** | `stage0` ckpt |
| **65,536** | 9 | $(14336, 16384]$ | 25.0% | **16,384** | 7,168 | **10,240** *(15.6%)* | `stage3`/`arm8a` |
| **131,072** | 4 | $(16384, 32768]$ | 25.0% | **NOT MET** *(32K CIu=`0.03395`)* | 24,576 *(18.8%)* | **NOT MET** | `arm8a`/`arm8c`, $n=4$ books |

### 1.3 Hypothesis Model Comparison (`H1–H6`) on Uniform Screening Upper Bounds

| Hypothesis | Formula | Fitted Params | $R^2$ | RMSE (tok) | LOOCV RMSE (tok) | Forward Extrap Err (fit 16–64K → 128K) | Unverified 256K Extrap | Unverified 512K Extrap | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **H1 Constant** | $c$ | `13,312` | `0.000` | `12,666` | `16,888` | **`-79.2%`** | `13,312` | `13,312` | **FALSIFIED** |
| **H2 Log** | $a\log_2 S + b$ | `10650, -151757` | `0.884` | `4,320` | `10,765` | **`-35.4%`** | `39,936` | `50,586` | **Disfavored** |
| **H3 Sqrt** | $a\sqrt{S} + b$ | `140.8, -19310` | `0.954` | `2,717` | `5,890` | `-17.0%` | `52,757` | `82,608` | Plausible (underpredicts) |
| **H4 Power** | $a S^\alpha$ | `0.00716, α=1.303` | `0.968` | `2,256` | `35,969` | `+217.9%` *(unstable on $n=3$)* | `82,298` | `203,061` | Overfits $n=4$ |
| **H5 Linear** | $a S + b$ | `0.285, -4185` | **`0.975`** | **`1,989`** | **`3,517`** | **`+9.4%`** | `70,469` | `145,123` | **Best current fit** |
| **H6 Proportional** | $a S$ | `0.240` | `0.938` | `3,143` | `4,221` | `-16.7%` | `62,838` | `125,675` | Competitive 1-param |

**Scientific Caution:** With only $n=4$ discrete lengths, coarse $2\times$ grid censoring, checkpoint lineage shifts, and $n=4$ vs $n=9$ books at 128K, **no universal scaling law can be claimed yet**. Mechanistically, however, Qwen3.5-9B's 3:1 GDN hybrid architecture explains *why* $K_{\min}(S)$ grows much faster than $O(\log S)$: its 24 GDN layers absorb local context, leaving the 8 full-attention layers carrying diffuse, long-range aggregation (Oracle AMR@8K drops to `0.521–0.77` at 128K, with top-5 blocks carrying `<10%` of mass!).

### 1.4 Required GPU Measurement Matrix to Resolve `H3` vs `H5/H6` (`[GPU-Required]`)
- **Fixed checkpoint:** `arm8a` (SHA `6e3c0739...`) AND `arm8c` (SHA `7480590f...`), zero lineage mixing.
- **Fixed corpus:** Identical 8 PG-19 dev books (`001–008`, all $\ge 131,072$ tokens), eliminating the $n=4$ vs $n=9$ variance confound.
- **Dense $S \times K$ grid:** $S \in \{16\text{K}, 32\text{K}, 64\text{K}, 96\text{K}, 128\text{K}\}$ × matched adaptive & uniform $K/S \in \{6.25\%, 10\%, 12.5\%, 15.6\%, 20\%, 25\%\}$ (Tier `$60` stage `R1_matched_scaling_16k_128k`).

---

## Part II — R2: Automatic Attention Budget Optimization

### 2.1 Exact Coupled Leader/Follower Joint `(K, C)` Formulation
Let full-attention layers partition into $G$ disjoint Leader-Follower groups $\{g_1, \dots, g_G\}$, where leader $\ell_g$ chooses candidate pool $C_{\ell_g} \in \mathcal{C}_g$ and each member $m \in g$ (leader + followers) chooses $K_m \in \mathcal{K}_m$ subject to $K_m \le C_{\ell_g}$. We solve:
$$\min_{\{C_{\ell_g}, K_m\}} \sum_{g=1}^{G} \sum_{m \in g} E_m(K_m, C_{\ell_g}) \quad \text{s.t.} \quad \sum_m K_m \le B_K,\;\; \sum_{g=1}^G C_{\ell_g} \le B_C,\;\; \sum_m L_m(K_m, C_{\ell_g}) \le B_{\text{lat}},\;\; K_m \le C_{\ell_g}.$$
Because groups are coupled **only** through the scalar resource budgets $(B_K, B_C, B_{\text{lat}})$, **`solve_coupled_leader_follower_dp`** enumerates feasible group triples $(C_{\ell_g}, K_{\ell_g}, \{K_f\})$ and runs exact DP across $g=1\dots G$, guaranteeing **exact global optimality** even on nonconvex, non-monotonic error surfaces in `O(G · |B_K| · |B_C| · M_g)` (`6.16 ms` on Qwen3.5-9B's 4 groups, matching HiGHS MILP `solve_coupled_leader_follower_milp` to **`0.00000000` absolute gap**!).

### 2.2 Answers to All 8 R2 Research Questions

1. **Does Output Rel-L2 predict final ΔNLL? (`[CPU Real-Data Experiment]` on trained tiny 8-layer hetero-LM, strictly internal `train_corpus_v2` split: 32 fit docs, 12 `cal_train` docs, 12 unseen `cal_val` docs):**
   - Partially, with an **important failure mode**: Spearman $\rho = 0.438$ ($p=0.0047$), Kendall $\tau = 0.351$, Pearson $r = 0.200$. Because unweighted `output_rel_l2` ignores downstream `o_proj` / residual-stream gain, on `cal_val` (`S=128`) `dp_output_rel_l2` (`ΔNLL=+0.334`) actually **underperformed Uniform (`+0.296`)** by over-allocating to the diffuse low-impact trap layer L7 (mirroring Qwen3.5 L31!). On unseen 2× length (`S=256`), `dp_output_rel_l2` beat Uniform (`+0.170` vs `+0.225`), while `dp_true_dnll` achieved **`+0.0349` (6.4× lower than Uniform!)**. **Implication:** Auto-calibration should weight local output error by downstream sensitivity (`||o_proj(Δo)||` or single-layer `cal_train` ΔNLL)!
2. **Are Attention Entropy and AMR valid proxies?**
   - **`entropy_norm` FAILS completely** ($\rho = -0.002, p = 0.990$).
   - **`1 - AMR` ($\rho = 0.459, p = 0.0029$) and `KL(p_sparse || p_dense)` ($\rho = 0.489, p = 0.0014$)** slightly outperform unweighted `output_rel_l2` in rank correlation, yet suffer the exact same **L31 diffuse-trap failure** on Qwen3.5-9B (`diag_root_cause_64k_128k.json`: L31 has lowest `AMR@8K=0.521` but knockout relief `-0.0037` vs L11's `-0.4119`!).
3. **Limits of ignoring cross-layer error propagation:**
   - Ratio `actual_joint_ΔNLL / sum(single_layer_ΔNLL)` ranged **`0.865–1.023`** (`~8–14%` non-additive error). Additive separability is a useful first-order approximation for optimization, NOT an exact predictor of absolute joint ΔNLL.
4. **Impact of Shared-C Leader/Follower constraints & (5) Error from independent K vs C optimization (`[CPU Reference on Qwen 64K 8-Layer Surface]`, `B_K=81,920`, `B_C=131,072`):**

| Method | Total $K$ | Total $C$ | Weighted Total Error | Est. Attn+Sel Lat (µs) | Gap vs Global Opt (MILP) | Runtime (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Uniform `K=8192, C=32768` | 65,536 | 131,072 | `0.09596` | `733.8` | **`+156.21%`** | `0.02` |
| Manual Adaptive 64K Strict | 81,920 | 131,072 | `0.05494` | `819.0` | **`+46.69%`** | `0.01` |
| Marginal-Gain Greedy (fixed `C=32K`) | 81,920 | 131,072 | `0.04601` | `819.0` | **`+22.85%`** | `0.22` |
| Separable DP (fixed `C=32K`) | 81,920 | 131,072 | `0.04601` | `819.0` | **`+22.85%`** | `0.18` |
| **Coupled Joint `(K, C)` DP** | **81,920** | **122,880** | **`0.03745`** | **`815.7`** | **`0.00%`** | **`6.16`** |
| **Coupled Joint `(K, C)` MILP** | **81,920** | **122,880** | **`0.03745`** | **`815.7`** | **`0.00%`** | `17.36` |
| Latency-Aware Joint DP (`<= 700 µs`) | 69,632 | 98,304 | `0.04675` | `692.9` | `+24.82%` *(15% faster)* | `118.86` |
| Traffic-Capped Joint DP (`C <= 64K`) | 81,920 | 65,536 | `0.04765` | `694.5` | `+27.23%` *(-50% C)* | `2.34` |

6. **Greedy vs Exact Optimality Gap:** On convex fixed-C curves, Marginal-Gain Greedy matches Separable DP (`0%` gap), while on nonconvex induction-cliff curves (proven in `test_r2_coupled_leader_follower_dp_matches_milp_exactly_on_nonconvex_surface` & `auto_budget_calibrator.py`) Greedy can get stuck; because Coupled Joint DP takes only `6.16 ms` for 8 layers, **Coupled Joint DP should replace both Greedy and MILP as the default production solver** (simple, fast, globally exact!).
7. **Quality / Latency / Memory Pareto Frontier:** Plotted in `r2_proxy_validation_and_pareto.png` (explicitly labeling estimated analytical H100 latency and distinguishing read traffic MiB/step from resident KV VRAM!).
8. **Generalization to unseen documents & lengths:** Validated on disjoint `cal_val` docs and unseen 2× length (`S=256`) inside `train_corpus_v2`; real 9B generalization from `train_corpus_v2` → `pg19_long_v1 dev` remains `[GPU-Required]` (`P2`).
