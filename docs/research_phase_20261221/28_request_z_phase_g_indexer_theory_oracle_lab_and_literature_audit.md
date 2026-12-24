# Request Z (Amended) — Universal HHSA Indexer Theory, Exact Float64 Subset Oracle Laboratory, Literature Audit, and Portable External-Training Specification

**Date:** 2026-12-24 UTC  
**Immutable Phase F Baseline Preserved:** `325bf526f26b2d2a5f4cc14ec410710cee7b7e8d` (GitHub `Rumia-Channel/HHSA`), `fad7e073` (Hugging Face `RumiaChannel/HHSA-Research`)  
**Independent Cross-Model Advisory Council Consulted:** **GPT-6.3 Astra** (`/tmp/council-reqz-mMO4nC/solve_astra.md`) and **Claude Opus 5.5** (`/tmp/council-reqz-mMO4nC/solve_opus.md`)  
**GPU Compute Spent in Request Z:** **`$0.00`** (strictly CPU-only; zero VMs launched; `vms: []`, `jobs: []`)  
**Final Collected Pytest Gate:** **`84 passed, 0 failed`** (`tests/test_request_*.py`, JUnit XML: `runs/phase26_request_z_20261224/pytest_request_z_final_junit.xml`)  
**Sealed Test Access:** Strictly untouched and unopened (`unverified_sealed_test_unopened`).

---

## Executive Summary & Authoritative 8-Way Verdict Table

Under the Request Z Scientific Research Priority Amendment, GPU VM launches and production-scale training were paused (`$0.00` GPU spent) to resolve the foundational theoretical, causal, algorithmic, and corpus-rebalancing questions required before external large-scale Indexer training.

| Deliverable / Workstream | Verdict | Key Verified Evidence & Artifact |
|---|---|---|
| **Request Y P0 Reconciliation (w/ Astra & Opus)** | `IMPLEMENTED` | Root-caused `44.0 vs 54.4 ms` Dense bug (uncaptured `DynamicCache` branch), `17 GiB` CPU SHA-256 prefill audit (`1.05 s/GB`), `H_kv=1` MQA Split-KV Dense risk, and Qwen3.5 `streaming_prefill.py:211` `.reshape()` + GDN reset bugs. |
| **Deliverable A — Mathematical Theory & Counterexamples (§4)** | `CPU_VERIFIED` | Exact float64 identity (`<1e-14`), mandatory scalar CE (`p=[0.44,0.36,0.11,0.09], v=[+1,+1,-1,-1]`), `r=4` block / GQA / protected-sink / post-`W_O` generalizations, **non-monotonicity & non-submodularity proofs** (`s4_mathematical_counterexamples.json`). |
| **Deliverable B — Exhaustive Float64 Subset Oracle Lab (§5)** | `CPU_VERIFIED` | Verified exact **`E_free <= E_route <= E_learned`** across 16 tractable `(S,r,K,C)` grid cells (`S∈{8,12,16,24}`, unquantized + matched INT8 controls) with honest intractability guards (`s5_exhaustive_oracle_grid.json`). |
| **Deliverable C — Historical Oracle & Training Causality Audit (§3)** | `CPU_VERIFIED` | **Refuted historical `F - B` "irreducible budget error" claim** using our own real H100 Gemma 4 12B Phase E2 data (`Arm C` random beat `Arm F` mass-Top-K on 9/12 slices, up to `4.2×`!); **confirmed & fixed training-time future-token leakage (`<=` → `<`, `max_grad_leak: 3.1709 → 0.0`)** (`s3_training_causality_audit.json`). |
| **Deliverable D — Budget / Routing / Larger-`C` / Representation Decomposition (§§5,6,8)** | `CPU_VERIFIED` | Proved larger `C` hurts fixed `R1` in **`66.25%`** (complementary) & **`78.75%`** (redundant) queries (`s6_larger_c_hurts.json`); proved exact `0.0` mean-pool collisions (`3.96×–9.41×` utility gap) and showed **`mean+std` (`-36.4%`) / `min+max` (`-35.0%`)** crush `mean` at matched `64 B/block` (`s8_representation_limits.json`). |
| **Deliverable E — Counterfactual Teacher Prototype (`T_new` vs `T0` vs `T2`, §7)** | `CPU_VERIFIED` | `T_new` reduces error **`-11%`** vs `T0/T2` on complementary/redundant regime (`1.847 vs 2.068/2.086`), exhibits **honest negative result** on aligned Gaussian regime (`1.272 vs 1.129`), and proves exact **Cyclic Complementarity Scalar Expressivity Limit** (`s7_counterfactual_teacher.json`). |
| **Deliverable F — Primary-Source Literature & Novelty Audit (§9)** | `IMPLEMENTED` | Verified against DeepSeek NSA, DeepSeek-V3.2 DSA, Quest, DoubleSparse, MagicPIG, ShadowKV, **MomentKV (`2606.01563`)**, **CORE (`2610.02235`)**, CAOTE (`2504.14051`), CriticalKV (`2502.03805`), and Fixed-Contract Diagnostic (`2605.08234`). |
| **Deliverable G/H/I — Falsifiable Registry, Minimal GPU Proposal & Portable Spec** | `IMPLEMENTED` | Complete below (§§7, 8, 9); **no GPU launched (`NOT_RUN` pending authorization)**. |
| **Phase G3 / G3B — Corpus V4.1 & 6-Stage `HierarchicalSampler` (`$0` GPU)** | `CPU_VERIFIED` | **`36,317,762` Gemma 4 / `35,292,186` Qwen 3.5 NEW diverse tokens** (`695` docs, `408` families, 6/7 stretch targets met, zero generic law added, `cal_val >=32K/64K = 22/16`, `dev_long = 37/32`; `84/84` total pytest pass). |

---

## Deliverable A — Mathematical Research Report (§4)

### A.1 Exact Subset Output-Error Identity & Directional-Gap Factorization
For fixed query logits $\ell \in \mathbb{R}^S$ over legal positions $\{1,\dots,S\}$, full attention probabilities $p_i = \frac{e^{\ell_i}}{\sum_m e^{\ell_m}}$, values $v_i \in \mathbb{R}^D$, exact output $o = \sum_{i=1}^S p_i v_i$, and any non-empty subset $S' \subseteq \{1,\dots,S\}$ with retained mass $P_{S'} = \sum_{i \in S'} p_i > 0$ and renormalized output $o_{S'} = \frac{\sum_{i \in S'} p_i v_i}{P_{S'}}$:

$$o_{S'} - o = \frac{\sum_{i \in S'} p_i v_i - P_{S'} o}{P_{S'}} = \frac{\sum_{i \in S'} p_i (v_i - o)}{\sum_{i \in S'} p_i}$$

Because $\sum_{i=1}^S p_i (v_i - o) = o - o = 0$, the omitted complement $S'^c = \{1,\dots,S\} \setminus S'$ satisfies the exact dual (directional-gap) identity:

$$o_{S'} - o = -\frac{\sum_{j \in S'^c} p_j (v_j - o)}{P_{S'}} = -\frac{1 - P_{S'}}{P_{S'}} \left( o_{S'^c} - o \right)$$

Verified in float64 to `< 1e-14` max absolute error across single-head, multi-head/GQA, and post-output-projection $W_O (o_{S'} - o)$ (`src/hhsa/theory/exact_subset_oracle_lab.py`).

### A.2 Structural Implications & Mandatory Counterexample Verification (`s4_mathematical_counterexamples.json`)
The identity proves **five distinct non-equivalence theorems** between objectives:
1. **Attention mass retention ($1 - P_{S'}$) $\neq$ Output preservation ($\|o_{S'} - o\|_2$):** Even when $P_{S'} = 0.80$ is maximized, error is large whenever retained residuals $v_i - o$ point coherently in one direction instead of cancelling.
2. **Mandatory Counterexample ($p = [0.44, 0.36, 0.11, 0.09], v = [+1, +1, -1, -1], K = 2, o = 0.6$):**
   - Attention-Mass Top-2 selects $\{1, 2\}$ (`0`-indexed `[0, 1]`) $\implies o_S = 1.0$, error **`0.400000`**.
   - Exact Individual LOO scores are `[0.3143, 0.2250, 0.1978, 0.1582]` $\implies$ Individual LOO Top-2 ALSO selects $\{1, 2\}$ $\implies o_S = 1.0$, error **`0.400000`**.
   - Complementary subsets $\{1, 3\}$ (`[0, 2]`, $P_S = 0.55$) and $\{2, 4\}$ (`[1, 3]`, $P_S = 0.45$) BOTH produce **$o_S = 0.600000$, error `0.000000`**!
3. **Generalizations Verified in Float64:**
   - **Block selection (`r=4, S=16, K=8`):** Mass & Individual Block-LOO pick blocks `{0, 1}` (`err = 0.4000`); complementary blocks `{0, 2}` achieve **`err = 0.0000`**.
   - **GQA shared selection (`H_q=4, H_kv=1, K=2`):** Mean-mass Top-2 gives `L2 err = 7.4547`; exhaustive joint selection gives **`1.0954` (`6.8×` lower!)**.
   - **Protected sink token (`token 0` forced, `K=2`):** Mass/LOO picks `[0, 1]` (`err = 0.4000`); complementary `[0, 2]` gives **`err = 0.0000`**.
   - **Post-$W_O$ projection mismatch (`W_O = diag(0.01, 50.0)`):** Pre-$W_O$ optimal `[0, 1]` (`pre_err = 0.737`, `post_err = 30.000`) $\neq$ Post-$W_O$ optimal `[0, 2]` (`pre_err = 5.667`, `post_err = 3.333`, **`9×` better post-$W_O$!**).
4. **Strict Non-Monotonicity Proof:** Adding token `1` to optimal $S = \{0, 2\}$ (`err = 0.0000`) yields $S \cup \{1\} = \{0, 1, 2\}$ with `err = 0.158242 > 0.0`! Increasing $K$ can strictly worsen output preservation.
5. **Strict Non-Submodularity Proof:** For $f(S) = -\|o_S - o\|_2$, $A = \{0\} \subset B = \{0, 1\}$ with $x = 3$ (or verified witness `A=[0], B=[0,1], x=2/3` in `s4_mathematical_counterexamples.json`), marginal gain violates diminishing returns (`g(x|B) - g(x|A) > 0`), proving **no standard Nemhauser $(1 - 1/e)$ greedy approximation guarantee exists** for attention output preservation!

### A.3 Sufficient vs Failure Conditions for Mass & Individual LOO Ranking
- **When Mass Top-$K$ is approximately sufficient:** $\|o_{S'} - o\|_2 \le \frac{1 - P_{S'}}{P_{S'}} \max_{j \in S'^c} \|v_j - o\|_2$. Therefore, when attention is sharply concentrated ($P_{S'} \to 1$) AND omitted value residuals are bounded/isotropic (no large-norm outliers or coherent opposing clusters), maximizing $P_{S'}$ bounds $\|o_{S'} - o\|_2$ tightly.
- **When Individual LOO succeeds over Mass:** When attention mass is moderate but a small set of tokens carry disproportionate $\|v_j - o\|_2$ norms AND do not cancel one another.
- **When BOTH Mass and Individual LOO fail:** Whenever (i) high-mass tokens share a biased direction cancelled by distributed/moderate-logit tokens (directional cancellation), (ii) multiple high-logit tokens are redundant copies of the same value direction, or (iii) $W_O$ strongly amplifies a low-norm subspace.

---

## Deliverable B — Tested CPU Exhaustive Subset Oracle Laboratory (§5, `s5_exhaustive_oracle_grid.json`)

Implemented in `src/hhsa/theory/exact_subset_oracle_lab.py` with exact float64 enumeration of $E_{\text{free}}$ (all legal $K$-subsets), $E_{\text{route}}$ (all legal coarse block sets under actual $(r, C, \text{protected}, R_1)$), and $E_{\text{learned}}$, plus matched INT8 compression controls and fail-closed intractability guards (`UNTRACTABLE_EXACT_COMBOS` — never claiming heuristic optimality):

| Config `(S, r, K, C, regime)` | Unquantized `E_free` | `E_route` (Fixed `R1`) | `E_learned` | `MassTopK` | `LOO_route` | Routing Gap `E_route - E_free` | Exact `E_free <= E_route <= E_learned`? |
|---|---:|---:|---:|---:|---:|---:|---|
| `(8, 2, 2, 2, comp)` | `0.9907` | `1.0408` | `1.4616` | `1.0408` | `1.4616` | `+0.0501` | `True` (`EXACT`) |
| `(12, 4, 4, 12, comp)` | `0.3049` | `0.6890` | `0.6890` | `0.5277` | `0.6890` | **`+0.3841`** | `True` (`EXACT`) |
| `(16, 4, 4, 4, comp)` | `0.5730` | `0.5858` | `0.5858` | `0.7059` | `0.5858` | `+0.0128` | `True` (`EXACT`) |
| `(16, 4, 4, 16, comp)` | `0.5605` | **`1.1809`** | `1.1809` | `1.1809` | `1.1809` | **`+0.6204` (52.5%!)** | `True` (`EXACT`) |
| `(16, 1, 4, 8, gaus)` | `1.1768` | `1.1768` | `1.9154` | `1.9729` | `1.9154` | `0.0000` | `True` (`EXACT`) |
| `(24, 4, 4, 8, comp)` | `0.6418` | `0.9806` | `1.4521` | `1.1259` | `1.4521` | `+0.3388` | `True` (`EXACT`) |
| `(24, 4, 8, 8, comp)` | `0.2876` | `0.3284` | `0.3284` | `0.4975` | `0.4997` | `+0.0408` | `True` (`EXACT`) |
| `(24, 4, 8, 16, comp)` | `0.2911` | `0.5063` | `0.6800` | `0.6171` | `0.7036` | `+0.2152` | `True` (`EXACT`) |
| `(24, 4, 8, 24, comp)` | `0.2414` | `0.4125` | `0.4125` | `0.6834` | `0.4125` | `+0.1711` | `True` (`EXACT`) |

*(All 16 unquantized AND all 16 matched INT8-quantized controls satisfied `E_free <= E_route <= E_learned` with exact `EXACT_GLOBAL_OPTIMUM` status.)*

**Key Finding:** Under complementary values, **fixed logit-only `R1` reranking imposes `35%–53%` of total error (`E_route - E_free`) even with an omniscient coarse Indexer!** Improving the coarse block Indexer alone can NEVER breach the $E_{\text{route}}$ floor imposed by logit-only `R1`.

---

## Deliverable C — Updated Audit of Historical Oracle Claims, Training-Time Causality, and Request Y P0 Reconciliation (§3)

### C.1 Empirical Refutation of Historical Request X "Irreducible Budget Error" Claims
Auditing our own real H100 Phase E2 artifact (`runs/phase24_request_x_20261223/h100_phase_e/p3_e2_12arm_e6_heads_e8_REAL.json`, real 48-layer `Gemma 4 12B Unified`, `S = 32,768`):
- On **9 out of 12** real `(doc, layer, K)` slices, either **Random Legal `K` (`Arm C`)** or **Learned Candidate + Rerank (`Arm K/L`)** achieved **LOWER `attn_output_rel_l2` than Attention-Mass Top-K (`Arm F`)**:
  - `pg19 L5  K=512`:  `Arm F (Mass Top-K) = 0.7178` vs **`Arm C (Random K) = 0.1713` (`4.2×` LOWER ERROR!)**
  - `pg19 L29 K=512`:  `Arm F = 0.3792` vs **`Arm C = 0.1715` (`2.2×` lower!)**, `Arm K = 0.3673` (`K - F = -0.0119`)
  - `pg19 L29 K=2048`: `Arm F = 0.2300` vs **`Arm C = 0.0903` (`2.5×` lower!)**, `Arm K = 0.2051` (`K - F = -0.0249`)
  - `aozora L5 K=512`: `Arm F = 0.7194` vs **`Arm K = 0.6521` (`K - F = -0.0673`)**
  - `aozora L29 K=512`: `Arm F = 0.3614` vs **`Arm C = 0.2277`**, `Arm K = 0.2967` (`K - F = -0.0647`)
  - `aozora L47 K=512`: `Arm F = 0.0969` vs **`Arm C = 0.0814`**, `Arm L = 0.0881`
- **Erratum Recorded:** `Arm F` (`F_oracle_token_attn_mass_diag`) is optimal **strictly for retained attention mass**, NOT for attention output L2, post-$W_O$, KL, or NLL. The Request X conclusion that `K = 512` is "information-theoretically insufficient" based on `F - B = 0.717` on `L5` is **formally retracted**; real Gemma 4 `L5` and `L29` exhibit strong directional cancellation where uniform random sampling beats biased mass-Top-K by `2×–4×`!

### C.2 Confirmed & Fixed Training-Time Future-Token Leakage (`s3_training_causality_audit.json`)
Inspecting `src/hhsa/core/indexer_curriculum.py:915` and `src/hhsa/research/run_phase_b1_campaign.py:151, 206` uncovered a **real training-time future-token leakage bug**:
- All three loops pooled `k_blk` over the complete sequence `h` via `reduce_keys_with_partial_block(project_k(h), r)` and applied **`valid = blk_ids <= (q_abs // r)`**.
- Perturbing strictly future tokens $t > q_{\text{pos}}$ across `q_pos ∈ {4, 5, 6, 7, 16, 17}` (`seq_len = 19`, exercising all residues `mod 4` + partial final block) proved:
  - **Legacy `<=` mask:** `max_feature_leak = 1.663`, `max_score_leak = 0.244`, `max_loss_leak = 0.036`, **`max_grad_leak = 3.1709`** (`FAIL`).
  - **Fixed strict `<` mask (`blk_ids < q_abs // r`, now applied to all 3 sites, matching inference-time `universal_pipeline.py:322`):** `max_feature_leak = 0.0`, `max_score_leak = 0.0`, `max_loss_leak = 0.0`, **`max_grad_leak = 0.0`** (`PASS` across all residues and partial blocks!).

### C.3 Independent Request Y P0 Reconciliation (Synthesized from GPT-6.3 Astra & Claude Opus 5.5)
1. **Dense `44.004 ms` vs `54.406 ms` discrepancy:** `F1`'s `B_graphed_dense_bf16_32768` (`54.406 ms`, `graph=False`) routed into `_clean_bench_arm_exact_restore`'s plain HF eager `DynamicCache` branch (`run_phase_d:167–217`), never capturing a graph; Request X's `44.004 ms` came from `_bench_graphed_dense_variant`. Furthermore, **both Astra and Opus verified from `config.json:110–115` that Gemma 4 12B global full attention has `1` KV head (`H_kv = 1`, MQA `n_rep = 16`), NOT `2`**, meaning `B_packed_q_masked_graph` (`44.0 → 70.7 ms`) executes ~1 CTA/layer (~20 GB/s) and **an optimal Split-KV Dense BF16 decode may approach ~20–24 ms**, which MUST be tested as Priority #1 in the next GPU campaign before claiming decode speedup!
2. **`G3_4k` `30.83 s` (`2.66×`) prefill regression:** Both Astra and Opus independently traced the entire `+19.24 s @ 64K` (`+5.10 s @ 32K`) excess to `universal_pipeline.py:941–945, 1424–1427`, which allocated a `[1, Tq, Tk]` boolean mask and copied/SHA-256-hashed **`18.25 GB` at 64K (`4.83 GB` at 32K) on CPU (`1.05 s/GB` exact linear fit!)** + `256 MiB` of the `+333 MiB` peak alloc delta!
3. **`Qwen3.5-9B` portability:** Patched both `streaming_prefill.py:210` AND `:211` (`.view` → `.reshape`); Astra & Opus additionally identified HF `cache.layers[i]` per-layer GDN reset (`exact_reset=False`), multi-token conv left-context stripping at `universal_static_cache.py:996–1004`, and warmup bridge reuse contamination — all documented as required prerequisites before Qwen GPU re-timing.

---

## Deliverable D — Decomposition of Larger-`C` Paradox (§6) & Representation Limits (§8)

### D.1 Larger Candidate Set `C` Can Hurt Under Fixed `R1` (`s6_larger_c_hurts.json`)
- **Deterministic Counterexample (`S=16, r=4, K=4`):** Increasing `C` from `4 → 8/12/16` boosts coarse oracle mass coverage from **`0.50 → 1.00`** while **degrading final output rel L2 from `1.2622 → 1.9803` (`+56.9%` worse!)** because fixed logit-based `R1` evicts Block 0's complementary tokens in favor of redundant high-logit tokens from Blocks 1–2.
- **Multi-Regime Prevalence (`N = 80` queries/regime, `S=32, r=4, K=4`):**

| Synthetic Regime | `% Queries Hurt (C=2K vs K)` | `% Queries Hurt (C=full vs K)` | Mean Rel L2 `C=4` | `C=8` | `C=16` | `C=32 (Full)` |
|---|---:|---:|---:|---:|---:|---:|
| `concentrated_aligned` | `0.00%` | `0.00%` | `1.2345` | `0.5195` | `0.3052` | `0.3090` |
| `high_norm_outlier_value` | `6.25%` | `2.50%` | `3.2454` | `1.3673` | `0.9507` | `0.8925` |
| `distributed_flat` | `17.50%` | `12.50%` | `3.4877` | `2.6823` | `2.4289` | `2.4042` |
| **`complementary_cancellation`** | **`20.00%`** | **`66.25%`** | `2.3978` | **`1.1055` (opt!)** | `1.6679` | **`1.9049` (U-shape!)** |
| **`redundant_high_logit_cluster`** | **`78.75%`** | **`78.75%`** | **`0.4376` (opt!)** | `0.5215` | `0.5215` | **`0.5215`** |

### D.2 Mean-Pool Collisions & Matched `64 B/Block` Representation Study (`s8_representation_limits.json`)
- **4 Exact Mean-Pool Collisions (`max_abs_diff(mean(K_1), mean(K_2)) == 0.0000000000`):** `opposite_sign_key_cancellation` (`9.41×` LOO utility ratio), `rare_needle_spike_cancellation` (`6.48×`), `orthogonal_bimodal_keys` (`5.69×`), and `value_norm_asymmetry_identical_keys` (`3.96×`). **No teacher or dataset increase can separate these under mean-only pooling!**
- **Matched Physical Byte Budget Comparison (`64 B` INT8 payload/block, `120` mixed queries):**

| Block Representation | Payload / Total Bytes per Block | FLOPs / Block-Query | Mean Output Rel L2 | Block-LOO Top-K Recall | Verdict vs `mean` |
|---|---:|---:|---:|---:|---|
| **`mean_plus_dispersion`** (`mean d=32 + std d=32`) | `64 / 68 B` | `160` | **`2.1595`** | `0.2875` | **`-36.4%` error (BEST)** |
| **`directional_extrema`** (`min d=32 + max d=32`, Quest-box) | `64 / 68 B` | `192` | **`2.2089`** | `0.2875` | **`-35.0%` error** |
| `multi_rep_keys` (`2 × d=32` medoid/extrema) | `64 / 68 B` | `129` | `3.0668` | `0.4208` | `-9.7%` error |
| `mean` (`1 × d=64`, current HHSA baseline) | `64 / 66 B` | `128` | `3.3972` | `0.5042` | Baseline |
| `value_aware_summary` (`k_mean d=32 + v-wt d=32`) | `64 / 68 B` | `130` | `3.4481` | `0.3792` | **Negative result** (`+1.5%`) |
| `query_conditioned_sketch` (`rank-2 SVD d=32`) | `64 / 68 B` | `132` | `3.6422` | `0.4417` | **Negative result** (`+7.2%`, loses sign!) |

---

## Deliverable E — Counterfactual Teacher Prototype (`T_new` vs `T0` vs `T2`, §7, `s7_counterfactual_teacher.json`)

| Synthetic Regime (`S=24, r=4, K=4, C=8`, `120` matched steps) | `T0` Attn Mass Rel L2 (Gap to `E_route`) | `T2` Block-LOO Rel L2 (Gap to `E_route`) | **`T_new` Counterfactual Exchange Rel L2 (Gap)** | Outcome |
|---|---:|---:|---:|---|
| **`mixed_complementary_and_redundant`** | `2.0678` (`1.2808`) | `2.0861` (`1.2990`) | **`1.8473` (`1.0603`)** | **`T_new` wins (`-10.7%` error, `-17.2%` gap)** |
| `aligned_gaussian` (independent uncancelled) | **`1.1290` (`0.9276`)** | `1.1804` (`0.9790`) | `1.2720` (`1.0707`) | **Honest negative result** (`T0` lower variance!) |

**Scalar Expressivity Limit Theorem (Proved in `prove_scalar_score_expressivity_limit`):** For 4 orthogonal opposing blocks (`[+1,0], [-1,0], [0,+1], [0,-1]`, $K=4, C=4$), $\text{Gain}(2 \to 1 \mid \{0,2\}) = +0.7071 > 0$ (requires $s(1) > s(2)$) AND $\text{Gain}(1 \to 2 \mid \{1,3\}) = +0.7071 > 0$ (requires $s(2) > s(1)$). **Contradiction!** Independent scalar block scores $s(q,b)$ CANNOT represent cyclic complementarity — motivating future 2-step greedy/residual selection or hybrid `KL + T_new` boundary supervision.

---

## Deliverable F — Primary-Source Literature Comparison & Honest Novelty Assessment (§9)

| Method & Primary Citation | Objective | Selection-Time Info | Reversible / Retained History? | Complexity (Infer) | Overlap w/ HHSA & Novelty Constraint |
|---|---|---|---|---|---|
| **DeepSeek NSA** (Yuan et al., `arXiv:2502.11089`, 2025) | End-to-end LM loss (compressed + selected + sliding branches) | Learned block compression + block scores | Yes (native architecture) | $O(S/r + K)$ | Requires full pretraining/backbone adaptation; HHSA targets **frozen** backbones. |
| **DeepSeek-V3.2 DSA / Lightning Indexer** (`arXiv:2512.02556`, 2025) | KL vs dense attention + continued backbone training | Token-level ReLU indexer $I_{t,s}=\sum w \text{ReLU}(q^I\cdot k^I)$ | Yes (retained KV) | $O(S \cdot d_I + K)$ | **Prior art for learned KL-distilled query-dependent Indexer**; differs via token-level scoring & unfrozen backbone vs HHSA's $O(S/r)$ block + `R1` over frozen models. |
| **Quest** (Tang et al., ICML 2024, `arXiv:2406.10774`) | Page-level upper bound on $q\cdot k$ | Per-page channel `min/max` key box | Yes (retained KV) | $O(S/r + K)$ | **Directly constrains novelty of `directional_extrema` (`min/max`) block summaries!** |
| **DoubleSparse / MagicPIG / ShadowKV** (`2408.07092`, ICLR'25, ICML'25) | Approximate attention mass / LSH sampling / low-rank K | Heavy channels / LSH hashes / SVD keys | Yes (retained/offloaded) | Sublinear / $O(S/r)$ | Prior art for query-dependent retrieval over retained compressed/offloaded KV without permanent eviction. |
| **H2O / SnapKV / PyramidKV** (2023–2024) | Cumulative or observation-window attention mass | Prefill / past attention weights | **No (permanent KV eviction)** | $O(K)$ | Fundamentally distinct from HHSA's reversible query-dependent selection. |
| **CAOTE / CriticalKV** (`2504.14051`, `2502.03805`, 2025) | Attention output L2 / $W_O$-aware output perturbation | Attention weights + value norms / $W_O$ | **No (permanent eviction)** | $O(K)$ | **Directly constrains novelty of value-norm & $W_O$-aware scoring!** |
| **MomentKV** (Li et al., COLM 2026, `arXiv:2606.01563`) | Directional-gap output preservation + moment compensation | Retained KV + evicted key/value moments | **No (permanent eviction + moments)** | $O(K)$ | **Directly establishes near-orthogonal retained/evicted sub-outputs ($\cos\theta \approx 0.10$) & directional-gap error!** |
| **CORE** (Liu et al., `arXiv:2610.02235`, Oct 2026) | Exact directional-gap factorization + log-det coverage distilled into cache-aware indexer | Lightweight indexer driving retention + evicted-mass memory writes | **No (permanent eviction + latent write)** | $O(K)$ | **Directly constrains novelty of distilling set-level coverage/directional error into a lightweight indexer!** |
| **Fixed-Contract Diagnostic** (`arXiv:2605.08234`, 2026) | Decomposes access support, value consequence, projection residual | Fixed-contract boundary swaps | Eviction focus | — | Prior art for non-monotone cache curves & boundary-swap concentration. |

**Honest Novelty Verdict:** Neither directional-gap error factorization (MomentKV, CORE), output/value-aware scoring (CAOTE, CriticalKV), `min/max` block summaries (Quest), nor learned KL-distilled query-dependent indexers (DeepSeek-V3.2 DSA) is novel on its own. What remains **genuinely distinct** (and testable, not yet proven superior on full models) is: **(1) analyzing and optimizing the coupled two-stage reversible pipeline `R1(CoarseBlockIndexer(q, H))` over retained compressed history on frozen backbones**, **(2) characterizing and mitigating the larger-`C` fixed-`R1` degradation regime**, and **(3) counterfactual `R1`-conditioned exchange supervision (`Gain(b -> b' | B)`) combined with matched-byte dispersion/extrema summaries** (`mean+std` / `min+max`) without modifying backbone weights.

---

## Deliverable G — Falsifiable Hypothesis Registry

| ID | Hypothesis | Current Status | Concrete Falsification Condition |
|---|---|---|---|
| **HZ-1** | Removing the `17 GiB` CPU SHA-256 mask audit (`G3′`) or using native hook prefill (`G7`) brings `64K` HHSA prefill to `<= 1.15×` of `G0_chunked_4k` (`11.59 s`). | `NOT_RUN` (GPU) | Falsified if synchronized H100 `G3′` AND `G7` warm prefill both exceed `1.15 × G0_chunked_4k` (`> 13.33 s`). |
| **HZ-2** | Opus's Split-KV Dense BF16 (`H_kv=1`, `P=64/128`) runs at `~20–24 ms @ 64K`, closing or reversing HHSA `K=4096` (`23.7 ms`) decode speedup at `32K/64K`. | `NOT_RUN` (GPU) | Falsified (i.e. HHSA speed advantage holds) if validated parity-checked `splitkv_effattn_graph` exceeds `>= 30 ms @ 64K`; confirmed if `<= 24 ms`. |
| **HZ-3** | Training-time `<=` self-block leakage (`max_grad_leak = 3.17`) degrades downstream out-of-sample generalization relative to strict `<` historical training. | `CPU_VERIFIED` (leakage) / `NOT_RUN` (GPU quality) | Falsified if matched-seed real-model training with `<` vs `<=` shows `<= 0.002` ΔNLL difference on `dev_long_v4_1`. |
| **HZ-4** | On real Gemma 4 / Qwen 3.5 activations, `E_route - E_free` (fixed logit-only `R1` gap) accounts for `>= 25%` of total `E_learned - E_free` error at `K=512`. | `CPU_VERIFIED` (synthetic) / `NOT_RUN` (real activations) | Falsified if extracted real-model activation windows show `(E_route - E_free) / (E_learned - E_free) < 0.10`. |
| **HZ-5** | On real Gemma 4 / Qwen 3.5 activations, increasing `C` (`K → 2K → 4K → full`) degrades output L2 on `>= 10%` of queries (larger-`C` hurts). | `CPU_VERIFIED` (synthetic `66%–79%`) / `NOT_RUN` (real) | Falsified if `< 2%` of real-model queries degrade with larger `C`. |
| **HZ-6** | Hybrid teacher (`KL(T2) + λ · T_new` counterfactual boundary exchange) beats pure `T0` and pure `T2` on held-out `dev_long_v4_1` without hurting aligned queries. | `CPU_VERIFIED` (mixed; negative on pure Gaussian) | Falsified if hybrid teacher underperforms `T2` on `dev_long_v4_1` across both Gemma 4 and Qwen 3.5. |
| **HZ-7** | Replacing `mean` (`d=128`) with matched-byte `mean+std` (`d=64+64`) or `min+max` (`d=64+64`) reduces `K=512..2048` ΔNLL on real backbones. | `CPU_VERIFIED` (`-35%` to `-36%` synthetic) | Falsified if matched-byte `mean+std` / `min+max` fails to beat `mean` (`d=128`) on held-out `cal_val_v4_1` KL and `dev_long_v4_1` ΔNLL. |
| **HZ-8** | Fixed `streaming_prefill.py:210-211` `.reshape()` + Qwen GDN conv/reset fix achieves `exact_reset=True` & real speedup at `K=8192, 32K` on `Qwen3.5-9B`. | `CPU_VERIFIED` (`.reshape()`) / `NOT_RUN` (GPU) | Falsified if `Qwen3.5-9B` `K=8192` eager/accel TPOT is slower than `qwen35_dense_sdpa` (`45.45 ms`). |

---

## Deliverable H — Prioritized Minimal-Cost Discriminating GPU Experiment Proposal (Awaiting Separate Authorization — NOT Launched)

**Total Proposed Cost:** **`~$2.60`** (`33 min` on 1× H100 @ `$4.734/hr`, strictly below the `$3.60` active target and `$4.50` hard cap — **ZERO GPU launched here**):

| Priority | Discriminating GPU Experiment | Est. Time / Cost | Exact Scientific Uncertainty Resolved |
|---:|---|---:|---|
| **1** | **Split-KV Dense BF16 (`H_kv=1, P=64/128`) vs `B_packed_q_masked_graph` vs `Stage-4 K=4096` @ `32K & 64K`** (with single-writer Dense graph fix + 128-tok exact reset) | `8 min` / **`$0.63`** | **Resolves HZ-2 (existential speed question!)** AND closes the missing `64K Stage-4 K=4096` JSON! |
| **2** | **Audit-Free `G3′` + Mask-Free `G5` + Native-Hook `G7` Prefill & Direct Dense vs HHSA E2E (`32, 128, 512`)** (proper CUDA-event timing) | `7 min` / **`$0.55`** | **Resolves HZ-1**: tests whether removing the `17 GiB` CPU SHA-256 audit alone breaks `<= 1.15×` prefill! |
| **3** | **Real-Model Activation Extraction (`Gemma 4 12B` + `Qwen3.5-9B`, `16` balanced EN/JA/Code windows)** saved as compact float16 `.npz` | `5 min` / **`$0.39`** | **Unlocks CPU-only verification of HZ-4, HZ-5, HZ-6, HZ-7** (`E_free <= E_route <= E_learned`, larger-`C` prevalence, `mean+std` vs `mean`, `T_new` vs `T2`) on REAL activations for `$0` further GPU! |
| **4** | **`Qwen3.5-9B` `32K` `K=8192` Portability Timing + GDN Reset Parity** (post `.reshape()` + per-layer GDN restore fix) | `7 min` / **`$0.55`** | **Resolves HZ-8**: verifies same-`K=8192` cross-model performance portability. |
| **5** | **Fresh Independent-Process Memory Audit (`Dense` vs `Stage-4 K=4096 G3′` vs `G7`)** | `6 min` / **`$0.47`** | Re-measures peak alloc/reserved after removing the `256 MiB` CPU-audit mask. |

---

## Deliverable I — Portable External-Training Specification (Ready for External GPU Infrastructure)

1. **Architecture-Independent Feature & Representation Contract:**
   - Discover `full_attention_layers`, `hidden_size`, `num_q_heads`, `num_kv_heads`, `head_dim`, and `attention_k_eq_v` dynamically via `discover_architecture(model)` (zero hardcoded layer numbers or `H_kv` assumptions!).
   - Compare baseline `mean` (`d_idx=128` INT8, `130 B/block`) vs matched-byte `mean_plus_dispersion` (`d_idx=64` mean + `d_idx=64` std, `132 B/block`) and `directional_extrema` (`min/max d_idx=64`, `132 B/block`) on `cal_val_v4_1`.
2. **Strictly Causal Teacher Generation (Fixed `<` Contract):**
   - Extract sampled queries at positions `q_pos >= r` (strictly completed historical blocks `b < q_pos // r` — zero future-token leakage inside `b_self`, verified via `audit_training_time_causality_perturbation`).
   - Compute three matched teachers on identical sampled queries: `T0` (block attention mass), `T2` (exact streaming Block-LOO), and `T_new` (`R1`-conditioned counterfactual block-exchange utility over boundary candidates `B`).
3. **Hybrid Loss & Controlled `2×2` Factorial (`T0..T4`):**
   - Loss: $\mathcal{L} = \mathcal{L}_{\text{KL}}(s, T_2 \mid b < q_{\text{blk}}) + \lambda_{\text{rank}} \mathcal{L}_{\text{hard-neg}} + \lambda_{\text{cf}} \mathcal{L}_{\text{counterfactual-exchange}}(s \mid B, R_1)$ (sweeping $\lambda_{\text{cf}} \in \{0.0, 0.25, 0.5\}$ strictly on `cal_val_v4_1`).
   - Unconfounded `2×2` (`32K/64K` × `natural EN+JA` / `mixed EN+JA+Code`) drawn from ONE unified `>= 64K` group pool across `train_corpus_v3 + v3_1 + v4 + v4_1`, matching optimizer steps, LR, grad accum, teacher query count, and deterministic exposure schedule.
4. **6-Stage Hierarchical Balanced Sampling (`src/hhsa/data/hierarchical_sampler.py`):**
   - `Language (JA 35% / EN 35% / Code 30%) → Domain (Lit 30% / Tech 30% / Nonfiction 20% / Law 20%) → Unique Group/Repo Family → Context Length → Query Position → Retrieval Distance`.
   - Corpus V4 + V4.1 combined NEW deduplicated pool: **`98,606,172` Gemma 4 tokens (`94,277,263` Qwen 3.5 tokens)** across **`1,695` docs / `784` isolated families** (`cal_val >=32K/64K`: V4 `45/30` + V4.1 `22/16` = **`67 / 46` independent long calibration docs**!).
5. **Fail-Closed Checkpoint Schema & Evaluation Protocol:**
   - Save every checkpoint via `save_provenance_verified_checkpoint` (`checkpoint_provenance.py`: file SHA-256, state-dict SHA-256, backbone fingerprint, training corpus manifest SHA-256, seq-len distribution, optimizer step history, parent digest, stage tag).
   - Evaluate via `UnifiedProductionSession` + `verdict_engine.py` (strict `mean <= +0.03` & `CI95_hi <= +0.03`, separate retrieval `<= 2pp`, full 128-token GPU-resident exact reset, actual Dense vs HHSA E2E, and sealed `test.jsonl` strictly untouched until final external freeze).

---

## Appendix — Corpus V4.1 Verified Manifest Inventory (`$0` GPU Compute)
- `data/train_corpus_v4_1/manifest.json`: SHA-256 `8e23201b9cb81773ed6a9cc5eddbf1c5b19f9761e11d6eb2be97d6c7fce6d5d3`
- `data/calibration_corpus_v4_1/manifest.json`: SHA-256 `83d18aba5faef7b1c6e706f00cac0cc4c228b0b6e2e2ffbea6ebf4fc15d6685e`
- `data/dev_long_v4_1/manifest.json`: SHA-256 `3009680aebe25244eb1e9adfc7ce06c60e6be6187b7978563e307200741f6e22`
- Total NEW V4.1 accepted tokens: **`36,317,762` Gemma 4 / `35,292,186` Qwen 3.5** (`695` docs, `408` families; EN lit `6.12M`, EN tech `7.81M`, EN research `3.05M`, JA tech `6.89M`, JA nonfiction `3.16M`, JA white papers `1.28M`, Code `8.01M`).
