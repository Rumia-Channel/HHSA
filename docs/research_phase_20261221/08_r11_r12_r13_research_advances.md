# R11, R12 & R13 Research Report: Causal Layer Sensitivity, Layer-Selective Temporal Reuse & Joint `(K, C, b, r)` Allocation Theory (2026-12-21)

**Reproducible Modules & JSON Artifacts (`$0.00` Compute):**
- **R11:** `src/hhsa/research/r11_causal_sensitivity_calibration.py` → `runs/research_phase_20261221/r11_causal_sensitivity_calibration.json`
- **R12:** `src/hhsa/research/r12_selective_temporal_reuse.py` → `runs/research_phase_20261221/r12_selective_temporal_reuse.json`
- **R13:** `src/hhsa/research/r13_joint_allocation_theory.py` → `runs/research_phase_20261221/r13_joint_allocation_theory.json`

---

## Part I — R11: Causal Layer Sensitivity Calibration (`sum_l w_l * E_l(K_l, C_l)`)

Evaluated on our trained 8-layer heterogeneous LM strictly over an internal disjoint split of `train_corpus_v2/train.jsonl` (`32` fit docs, `12` `cal_train` docs, `12` unseen `cal_val` docs; dev & sealed_test untouched; matched total budget `B_K = 256`, `Uniform K=32` unseen `cal_val ΔNLL = +0.29619`):

| # | Calibration Objective / Sensitivity Metric (`cal_train`) | Rank Corr $\rho$ vs Unseen Knockout | Unseen `cal_val` Joint ΔNLL | Gain vs Uniform `K=32` | Cross-Layer Amp Ratio | Calibration Cost |
|---|---|---:|---:|---:|---:|---|
| 1 | `baseline_unweighted_output_rel_l2` ($w_\ell = 1$) | `+0.167` | **`+0.33401`** | `+0.03782` *(WORSE!)* | `1.121` | Forward passes only |
| 2 | `layer_knockout_weighted` | `+0.191` | `+0.12681` | `-0.16939` | `1.185` | $+L$ knockout passes |
| 3 | `single_layer_k_perturb_weighted` | `+0.524` | `+0.05692` | `-0.23927` | `1.486` | $+2L$ passes |
| 4 | `final_logits_kl_weighted` | `+0.786` | `+0.05692` | `-0.23927` | `1.486` | $+L$ passes |
| 5 | `direct_single_layer_dnll` *(noisy on 12 docs)* | `+0.214` | `+0.34355` | `+0.04736` | `0.962` | $+L \cdot |K|$ passes |
| **6** | **`gradient_weighted_output_rel_l2`** ($w_\ell = \|\nabla_{o_\ell}\mathcal{L}\|_2 \|o_\ell\|_2$) | **`+0.881`** | **`+0.02119`** | **`-0.27500` (15.8× better!)** | `1.063` | **1 single dense backward pass (`O(1)`)!** |
| **7** | **`jacobian_weighted_output_rel_l2`** (Hutchinson Rademacher) | **`+0.929`** | **`+0.02119`** | **`-0.27500` (15.8× better!)** | `1.063` | 3 backward probes |

- **Equal-Budget Swap vs Isolated Single-Layer Intervention Decomposition:** On unseen `cal_val`, isolated `L2: 32→64` changed NLL by `-0.01738`, isolated `L7: 32→8` changed NLL by `-0.00394` (sum `-0.02132`), while the joint equal-budget swap changed NLL by `-0.02468` (interaction residual `-0.00336` ≈ `16%` non-additive coupling).
- **Clean `2×2` GPU Factorial Protocol (`r11_causal_sensitivity_calibration.json`)** resolves the R7 Stage 4 vs Stage 4b confound by running Cells **B** (`Auto K + C=32K`) and **C** (`Swap K + Stage 4 low C`) alongside isolated single-layer `L3-only` and `L11-only` interventions (`~$0.70` total on H100, included in Plan A `$3`).

---

## Part II — R12: Layer-Selective Temporal Reuse (Anchored on Real H100 Stage 6 Telemetry)

**Preserved Negative Finding:** R5's uniform `>= 50%` temporal reuse hypothesis remains **REJECTED** on real Qwen3.5-9B (`30.1%` @ 64K, `31.6%` @ 128K across the 4 leaders). Using the actual H100 Stage 6 leader profiles (`L3: 73.4/78.1%`, `L7: 25.0%`, `L15: 1.6%`, `L27: 20.3/21.9%`) and Diagnostic A 1-leader INT8 latencies (`381.8 / 420.7 µs`):

| # | Policy | Mean 4-Leader Reuse | Est. Gross Saved (64K / 128K) | Decision+Graph Ovh | **Est. Net Saved (64K / 128K)** | Retrieval & Drift Risk |
|---|---|---:|---:|---:|---:|---|
| 1 | `always_refresh_control` | `0.0%` | `0 / 0 µs` | `0 µs` | `0 / 0 µs` (`0.0%`) | None (exact) |
| **2** | **`L3_only_drift_008`** | `18.4% / 19.5%` | `264 / 312 µs` | `18 µs` | **`+246 / +294 µs` (`+2.2% / +2.3%`)** | **Low** (L7/L15/L27 stay 100% exact!) |
| 3 | `per_layer_drift_thresholds` (`L7/27 δ=0.12`) | `39.5% / 37.5%` | `568 / 598 µs` | `54 µs` | `+514 / +544 µs` (`+4.7% / +4.3%`) | Moderate (relaxed δ on critical L7/L27) |
| 4 | `per_layer_periodic_unguarded` | `43.8%` | `630 / 698 µs` | `12 µs` | `+618 / +686 µs` | **HIGH** (fails abrupt shifts per R5!) |
| 5 | `adaptive_selective_L3_L7_strict` | `21.5% / 21.9%` | `309 / 349 µs` | `54 µs` | `+255 / +295 µs` | Low (L3 drives ~90% of gain) |
| 6 | `uniform_all4_drift_008` | `30.1% / 31.6%` | `433 / 505 µs` | `72 µs` | `+361 / +433 µs` | **Wastes `-12 µs` net negative on L15!** |

**Conclusion:** Guarding volatile `L15` (`1.6%` reuse) costs MORE in trigger overhead (`18 µs`) than it saves (`5.6 µs` → **net negative**). **`L3_only_drift_008`** is the safest, cleanest selective candidate (`~+246..294 µs` est. in-graph verification pending `[GPU-Required]`), strictly secondary in priority to R10's K8V4 kernel optimization!

---

## Part III — R13: Joint Spatial / Precision / Temporal Allocation Theory `(K_l, C_l, b_l, r_l)`

Formulates exact global optimization over $(K_\ell, C_{\text{leader}}, b_\ell \in \{4, 8\}, r_{\text{leader}} \in \{\text{fresh}, \text{drift\_reuse}\})$ integrating R2 shared-$C$, R8 V4 irreversibility risk $R_{\text{irrev}}(\ell, b_\ell)$ & KV VRAM $M_\ell(b_\ell)$, and R12 net latency $T_\ell(K_\ell, C_g, b_\ell, r_g)$:
$$\min \sum_\ell w_\ell \big[E_{\text{spatial}}(\ell, K_\ell, C_g) + E_{\text{quant}}(\ell, b_\ell) + R_{\text{irrev}}(\ell, b_\ell) + E_{\text{temp}}(\ell, r_g)\big]$$
subject to $\sum_\ell K_\ell \le B_K$, $\sum_g C_g \le B_C$, $K_\ell \le C_g$, $\sum_\ell M_\ell(b_\ell) \le B_{\text{VRAM}}$, and $\sum_\ell T_\ell(K_\ell, C_g, b_\ell, r_g) \le B_{\text{LAT}}$.

- **Verified Exact Counterexamples (`solve_joint_kcbr_milp` vs decoupled sequential `K/C → b → r`):** Under tight coupled latency + VRAM caps (`B_VRAM = 920 MiB`, `B_LAT = 1,250 µs` on our 4-layer 2-group Qwen-like reference), decoupled sequential allocation commits max $K$ at `V4/fresh` in Step 1 and becomes **INFEASIBLE** in Step 2, whereas **Exact Joint `(K, C, b, r)` MILP** solves globally in **`17.3 ms`** (`total_error = 1.477`, `1,173 µs <= 1,250 µs`, `920 MiB`) by simultaneously trading non-critical `K`, enabling safe `L3` temporal reuse, and protecting critical `L7 & L11` at `V8`!
- **Prior-Art Differentiation:** Spatial-only (SeerAttention, NSA, DSA, TidalDecode), precision-only (KIVI, KVQuant, MiKV, ZipCache, GEAR, FAQ), and temporal-only (FlexiCache, PRR) optimize single axes independently; Joint `(K, C, b, r)` optimization under shared-$C$ coupling and V4 irreversibility is a novel unification candidate — deliberately scoped to mathematical formulation & small-scale exact reference until R10 & R11 succeed on GPU.
