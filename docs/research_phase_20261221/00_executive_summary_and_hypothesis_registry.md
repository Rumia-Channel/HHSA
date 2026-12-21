# HHSA Research Phase — Executive Summary, Master 9-Field Hypothesis Registry & Negative Findings (2026-12-21)

**Status:** CPU-Verified Research Phase Complete (`$0.00` new Compute; zero GPU/VM launched; sealed test untouched).  
**Evidence Labels Used Throughout:**
- `[Measured Historical GPU]` — Recorded in preserved artifacts under `runs/phase8_lor_h100/` or `runs/phase8_modal/`.
- `[CPU Real-Data Experiment]` — Executed locally on canonical `~/HHSA_artifacts/datasets/train_corpus_v2/train.jsonl` (strictly internal train/val split; never `dev` or `sealed_test`).
- `[CPU Synthetic / Reference]` — Executed locally via deterministic CPU PyTorch/SciPy reference implementations.
- `[Theoretical / Analytical Estimate]` — Derived from calibrated Roofline/Amdahl/error models; carries explicit uncertainty bands.
- `[GPU-Required / Unverified]` — Requires future approved GPU run; NOT claimed as measured.

---

## 1. Executive Research Summary Against the Four Unchanged HHSA Objectives

All four original HHSA objectives remain unchanged and are evaluated **independently** and **simultaneously**:

| # | Original Objective | Preserved Historical State `[Measured Historical GPU]` | New Research Phase Insight (`R1–R6`) | Status / Path to Simultaneous Achievement |
|---|---|---|---|---|
| **1** | **Quality non-inferiority** (`ΔNLL <= +0.03`, Boot95 CI upper `<= +0.03`, retrieval drop `<= 2.0 pp`, Frozen Backbone) | **64K Strict PASS** (`arm8a`, meanK=10,240: `ΔNLL=-0.00115`, `CIu=+0.02809`, `EM=15/15`). **128K Screening PASS only** (`meanK=24,576`: `+0.02422, CIu=+0.04368`; `K=32,768`: `+0.01752, CIu=+0.03395`, `n=4` books). | **R1**: Constant $K$ is falsified; hybrid 3:1 GDN full-attn layers need growing $K(S)$ (~15–25% of $S$). **R2**: Unweighted `output_rel_l2` & `entropy` misallocate to low-impact diffuse layers (e.g., L31); downstream sensitivity weighting + **Coupled Joint `(K,C)` DP** cuts weighted error `-22.9%` vs independent K and `-46.7%` vs manual adaptive at identical budget. **R3**: K8V4 + INT8 Indexer is sub-additive with sparsity (`Jaccard 0.96–1.00`), but V4 dominates sharp-needle error (`0.101` vs `0.004`). | **128K Strict PASS & K8V4+INT8 quality `[GPU-Required]`** (`P1+P3a`, `~$6.9` on H100). |
| **2** | **Faster-than-Dense decode TPOT** | **128K Faster-than-Dense** (`11.55 vs 12.34 ms`, `-6.5%`, Split-K=16). **64K +196 µs slower** (`10.90 vs 10.70 ms`, `+1.8%`). | **R4**: Non-double-counted H100 model (fit residual `<= 13.9 µs` across all 5 anchors) proves 64K needs `>196 µs` saved (`>24.6 µs/layer`); K8V4 + INT8 Indexer analytically projects `-234 µs` (`10.68 vs 10.70 ms`), while 128K stays faster up to `meanK <= 48.3K`. **R5**: Device-side $O(D)$ Query-Drift reuse saves `+64%` selection FLOPs (`~155 µs` @ 64K, `~271 µs` @ 128K, **7/7 adversarial pass**). | **64K crossover with K8V4+INT8 `[GPU-Required]`**; Amdahl ceiling at `B=1` BF16 is `1.18×` (64K) / `1.37×` (128K). |
| **3** | **Actual KV cache VRAM reduction** (strictly distinct from K read-budget reduction!) | Historical BF16 runs had **0% KV VRAM reduction** (`2,099.2 MiB` Dense == HHSA). Historical `"KV -37.5%"` was K read-budget only (`audit_erratum_20261221.json`). | **P0 + Prior**: `HybridKiviStaticCache` zero dual-retention (`keys is None and values is None`), conditional no-BF16 leader cache for INT8 (`bf16_leader_calls == 0`), D512 real packed INT4 (`append_shared_proj_token_graph_safe`, `O(G)`). K8V4 cuts active full-attention KV bytes by **~62%** (`0.38×`). | **CPU-verified; GPU live VRAM measurement `[GPU-Required]`** (`P3a`). |
| **4** | **Actual total Peak VRAM reduction** | Historical BF16 runs had **~0% Peak VRAM reduction** (`27.8 GiB` @ 64K, `37.6 GiB` @ 128K). | **R4 (Verified $H_{kv}=4$ Ceiling)**: At **Primary `B=1` BF16 Unchunked Prefill**, full-attention KV (`2.0 / 4.0 GiB`) is `7.2–10.6%` of Peak VRAM (`27.8 / 37.6 GiB`) → K8V4 cuts Peak VRAM by **`~4.5–6.6%`** (`1.24–2.48 GiB`). Unlocking large Peak VRAM reduction (`18.7–38.2%`) requires **Chunked Prefill** + **W4A16/Q4_0** (`23.5%`) or **`B >= 8`** (`38.2%`). | **Modest real cut at `B=1` (`~1.2–2.5 GiB`) `[GPU-Required]`**; large cut requires chunked/W4A16/batching. |

---

## 2. Master Research Hypothesis Registry (All 9 Required Fields per Hypothesis)

### `HYP-R1-1`: Constant Attention Budget Scaling ($K_{\min}(S) = c$)
1. **Hypothesis:** A fixed token budget $K = c$ (e.g., $K=2048$ or $4096$) preserves $\Delta\text{NLL} \le +0.03$ across $S \in [16\text{K}, 128\text{K}]$ on Qwen3.5-9B.
2. **Rationale:** Classical sparse-attention intuition assumes each query attends to only $O(1)$ salient tokens independent of context length.
3. **Supporting evidence:** At 16K, Uniform $K=2048$ passes Strict Gate (`ΔNLL=+0.01486, CIu=+0.02804`); at 32K, Uniform $K=2048$ still passes Screening (`+0.01581`).
4. **Falsifying evidence:** `[Measured Historical GPU]` At 64K, Uniform $K=4096$ fails catastrophically (`+0.0926..+0.0968`), $K=8192$ (`+0.0346..+0.0472`), $K=12,288$ (`+0.0321`), and $K=14,336$ (`+0.0318`) all fail; at 128K, $K=16,384$ fails (`+0.0319`). Fit $R^2 = 0.0$, forward extrapolation error `-79.2%` to `-84.7%`.
5. **Evaluation method:** Paired PG-19 dev NLL + bootstrap CI across $S \in \{16\text{K}, 32\text{K}, 64\text{K}, 128\text{K}\}$.
6. **Pass criteria:** Single $K \le 4096$ achieves $\Delta\text{NLL} \le +0.03$ and CI upper $\le +0.03$ at 64K and 128K.
7. **Rejection criteria:** Any $S \le 128\text{K}$ where $K \ge 8192$ fails $\Delta\text{NLL} \le +0.03$.
8. **Current confidence:** **REJECTED / FALSIFIED (High confidence, >99%)** for Qwen3.5-9B hybrid architecture.
9. **Additional experiment cost required:** `$0` (already falsified on measured GPU data).

### `HYP-R1-2`: Logarithmic Budget Scaling ($K_{\min}(S) = a \log_2 S + b$)
1. **Hypothesis:** $K_{\min}(S)$ scales logarithmically with context length $S$.
2. **Rationale:** Hierarchical tree/logarithmic memory retrieval models predict $O(\log S)$ active context blocks.
3. **Supporting evidence:** Fits 16K–32K transitions smoothly.
4. **Falsifying evidence:** `[Measured Historical GPU]` Underpredicts 128K Uniform passing $K$ by **`-35.4%`** (forward extrapolation) and Adaptive passing `meanK` by **`-63.9%`**; Uniform LOOCV RMSE = `10,765` tok (vs `3,517` for Linear).
5. **Evaluation method:** Forward-extrapolation error (fit 16K–64K → predict 128K) and LOOCV RMSE in `r1_scaling_law.py`.
6. **Pass criteria:** Forward extrapolation error within `±15%` and lower LOOCV RMSE than $\sqrt{S}$ / linear.
7. **Rejection criteria:** Systematic underprediction `> 30%` on largest observed $S$.
8. **Current confidence:** **STRONGLY DISFAVORED / PROVISIONALLY REJECTED (85% confidence)** on Qwen3.5-9B; requires matched-checkpoint 5-length sweep to finalize.
9. **Additional experiment cost required:** `~$10.0` (H100 `R1_matched_scaling_16k_128k`, included in Tier `$60`).

### `HYP-R1-3`: Sublinear Power/Sqrt ($K \propto S^\alpha, \alpha \approx 0.5$) vs Proportional Linear ($K \approx c \cdot S$) Scaling
1. **Hypothesis:** Under matched checkpoint + layer-adaptive calibration, true continuous $K_{\min}(S)$ scales sublinearly ($\alpha < 1$, e.g. $\sqrt{S}$) rather than fixed fraction $K/S \approx 0.20\text{--}0.25$.
2. **Rationale:** Historical Uniform-K screening passes (`2K/2K/16K/32K`) look linear (`H5 R²=0.975, K≈0.285 S - 4185`; `H6 K/S≈0.24`), but suffer from 4 confounds: `n=4` points, coarse $2\times$ grid censoring (`(16K, 32K]` at 128K), checkpoint switches (`stage0→stage3→arm8a`), and `n=4` vs `n=9` books at 128K.
3. **Supporting evidence:** Manual adaptive already lowered 64K Strict from `16,384` (`25%`) to `10,240` (`15.6%`); `H3 sqrt` achieves $R^2=0.954$ (`fwd err -17%`) on Uniform.
4. **Falsifying evidence:** Even Manual Adaptive `meanK/S` rose from `15.6%` (64K Strict) to `18.8%` (128K Screen), and `H5 linear` beats `H3 sqrt` in LOOCV (`3,517` vs `5,890` tok) on current data.
5. **Evaluation method:** Matched single-checkpoint (`arm8a`) evaluation across 5 lengths `{16K, 32K, 64K, 96K, 128K}` on identical 8 PG-19 dev books (`001–008`) with dense K grid.
6. **Pass criteria:** Fitted power exponent 95% CI lies strictly below `1.0` ($\alpha_{\text{upper}} < 0.85$) and `H3`/`H4(α<1)` beats `H5` in LOOCV.
7. **Rejection criteria:** Fitted $\alpha \ge 0.90$ across 5 matched lengths (proving hybrid full-attention layers require a near-constant fraction of $S$).
8. **Current confidence:** **OPEN / UNRESOLVED (40% for sublinear, 60% for near-linear on 3:1 GDN hybrids)**.
9. **Additional experiment cost required:** `~$10.0` (`R1_matched_scaling_16k_128k`, Tier `$60`).

### `HYP-R2-1`: Raw Attention Entropy & Unweighted Layer-Local Proxies Predict Downstream ΔNLL
1. **Hypothesis:** Layer-local `entropy_norm`, `1 - AMR`, and unweighted `output_rel_l2` reliably rank per-layer sparse budgets for minimizing whole-model ΔNLL.
2. **Rationale:** Standard proxy calibration assumes larger local attention distortion implies larger end-to-end NLL degradation.
3. **Supporting evidence:** `[CPU Real-Data Experiment]` On trained tiny LM (`train_corpus_v2` internal split), `output_rel_l2` ($\rho=0.438, p=0.0047$), `1 - AMR` ($\rho=0.459, p=0.0029$), and `KL` ($\rho=0.489, p=0.0014$) correlate positively with unseen `cal_val` ΔNLL; at 2× unseen length (`S=256`), `dp_output_rel_l2` beats Uniform (`+0.170` vs `+0.225`).
4. **Falsifying evidence:** `[Measured Historical GPU + CPU Real-Data]` `entropy_norm` FAILS completely ($\rho=-0.002, p=0.990$). On real Qwen3.5-9B (`diag_root_cause_64k_128k.json`), L31 has the **lowest AMR@8K (`0.521`)** yet **near-zero knockout ΔNLL relief (`-0.0037`)**, while L7/L11 have higher AMR (`0.86–0.88`) yet dominate ΔNLL (`-0.389 / -0.412`). On `cal_val` (`S=128`), unweighted `dp_output_rel_l2` (`+0.334`) **loses to Uniform** (`+0.296`) by over-allocating to the diffuse trap layer L7, whereas `dp_true_dnll` cuts 2×-length ΔNLL 6.4× (`+0.035` vs `+0.225`).
5. **Evaluation method:** Spearman $\rho$, Kendall $\tau$, and joint out-of-sample ΔNLL on disjoint `train_corpus_v2` internal splits + Qwen3.5-9B P2 6-way formal ablation.
6. **Pass criteria:** Proxy achieves $\rho \ge 0.75$ and beats Uniform & Manual Adaptive on unseen documents at equal budget.
7. **Rejection criteria:** $\rho < 0.50$ or proxy-calibrated policy underperforms Uniform at matched budget.
8. **Current confidence:** **`entropy_norm` FALSIFIED (>99%); unweighted `output_rel_l2` PARTIALLY FALSIFIED (75%)** — needs downstream sensitivity / Jacobian / `||o_proj(Δo)||` weighting or single-layer ΔNLL calibration!
9. **Additional experiment cost required:** `~$9.0` (`P1a/b + P2a/b`, Tier `$20`) to test `output_rel_l2` vs sensitivity-weighted auto-calibration on real Qwen3.5-9B.

### `HYP-R2-2`: Coupled Joint `(K, C)` Leader-Follower DP Beats Independent K & Manual Adaptive
1. **Hypothesis:** Exploiting HHSA's Leader-Follower group structure via Exact Coupled Joint `(K, C)` DP (`solve_coupled_leader_follower_dp`) achieves exact global optimality (matching MILP to `0.000000` in `<10 ms`) and substantially beats fixed-C independent optimization and manual heuristics.
2. **Rationale:** Shared leader pools couple follower error to leader $C_\ell \ge \max(K_\ell, K_f)$; fixing $C=32\text{K}$ wastes candidate budget on easy groups while starving critical follower pairs.
3. **Supporting evidence:** `[CPU Reference on Historical Qwen 64K Surfaces]` Exact `0.00000000` optimality gap vs HiGHS MILP in `6.16 ms` (vs `17.36 ms` MILP); reduces total weighted error by **`-22.85%`** vs Separable DP/Greedy (fixed `C=32K`) and **`-46.69%`** vs Manual Adaptive at identical `B_K=81,920` while using *less* total `C` (`122,880 < 131,072`) and lower estimated latency (`815.7 < 819.0 µs`).
4. **Falsifying evidence:** On real GPU, if actual follower pool error $E_f(K, C)$ is nearly flat for $C \ge 2K$, coupling gain will be smaller than modeled here.
5. **Evaluation method:** Measure 2D `(K, C)` curves on `train_corpus_v2` (`P1a`) and compare Coupled Joint DP vs Manual Adaptive vs Uniform in `P2`.
6. **Pass criteria:** Coupled Joint DP beats Uniform and matches/beats Manual Adaptive at equal budget on PG-19 dev without touching dev during calibration.
7. **Rejection criteria:** Coupled Joint DP worse than Manual Adaptive by `> 0.005` ΔNLL at matched budget.
8. **Current confidence:** **HIGH (95% mathematically; 70% empirical GPU transferability)**.
9. **Additional experiment cost required:** `~$9.0` (included in `P1+P2`, Tier `$20`).

### `HYP-R3-1`: Sparse + KIVI K8V4 + INT8 Indexer Compound Error Is Sub-Additive (No Nonlinear Blowup)
1. **Hypothesis:** Combining HHSA sparsity + KIVI `K8V4` + INT8 Indexer produces sub-additive (or nearly additive) output error and high INT8 ranking fidelity (`Jaccard >= 0.95`), EXCEPT in ultra-sharp low-entropy needle regimes where V4 quantization dominates sparsity.
2. **Rationale:** Quantization noise is roughly zero-mean and nearly orthogonal to sparse tail truncation error; symmetric per-row INT8 preserves top-K block rankings unless logits are degenerate.
3. **Supporting evidence:** `[CPU Reference, 9-arm x 7-dist]` Across all 7 stress distributions (incl. 50× persistent key outliers & near-tie Top-K boundaries), INT8 Indexer achieves `Jaccard = 0.960–1.000`, compound interaction term $I \in [-0.506, -0.004]$ (strictly sub-additive!), and 8-layer residual propagation grows sub-linearly (`0.19 → 0.34`, tracking BF16 within `<0.02`). **Crucial caveat discovered:** On `low_entropy_needle`, V4 quantization error (`0.1011`) is **24× larger** than sparse error (`0.0042`), while K4 adds only `+0.0114` over K8!
4. **Falsifying evidence:** Real Qwen3.5-9B 128K needle retrieval or NLL could still fail if V4 per-token quantization distorts exact digit-copying value heads (untested on GPU at 64K–128K!).
5. **Evaluation method:** Formal Gate (`P3a` K8V4 + INT8 Indexer at 64K/128K; `P3b` K4V4 only if K8V4 passes).
6. **Pass criteria:** `P3a` passes Strict Quality Gate (`ΔNLL <= +0.03`, `CIu <= +0.03`, needle drop `<= 2.0 pp`) with zero silent fallbacks.
7. **Rejection criteria:** Needle EM drops `> 2.0 pp` or `ΔNLL` regresses `> +0.01` vs BF16 HHSA.
8. **Current confidence:** **MODERATE-HIGH (75% for K8V4+INT8 NLL; 60% for K8V4 needle exact-copying; 40% for K4V4)**.
9. **Additional experiment cost required:** `~$4.2` (`P3a`, Tier `$10`) + `~$4.2` (`P3b`, Tier `$40`).

### `HYP-R3-2`: Worst-Case Analytical Triangle + Lipschitz Softmax Bounds Are Practically Tight
1. **Hypothesis:** Standard triangle-inequality + Lipschitz softmax error bounds accurately predict practical sparse+quantized attention error.
2. **Rationale:** Often cited in theoretical papers to certify quantization/sparsity safety.
3. **Supporting evidence:** Holds mathematically as a valid upper bound (`empirical / bound <= 1.0` in 100% of trials).
4. **Falsifying evidence:** `[CPU Reference]` Tightness ratio `empirical / bound` is **`0.220` (4.5× loose) on needle**, **`0.035` (28× loose) on diffuse**, and **`0.0041` (244× loose) on extreme value norms**! Vacuously loose for engineering decisions.
5. **Evaluation method:** Direct empirical-to-bound ratio across 7 stress distributions in `r3_sparsity_quant_interaction.py`.
6. **Pass criteria:** Tightness ratio `>= 0.5` across realistic distributions.
7. **Rejection criteria:** Tightness ratio `< 0.25` (4×+ loose) across majority of regimes.
8. **Current confidence:** **FALSIFIED / REJECTED (High confidence, >95%)** — worst-case bounds are vacuously loose; use variance-based or empirical calibration instead.
9. **Additional experiment cost required:** `$0` (already falsified on exact CPU reference).

### `HYP-R4-1`: K8V4 + INT8 Indexer Crosses Dense BF16 at 64K Strict Budget (`10.70 ms` H100)
1. **Hypothesis:** Enabling KIVI `K8V4` Split-K=16 + Triton INT8 TC Indexer cuts `> 196.4 µs/step` on H100 at 64K (`meanK=10,240`), flipping HHSA from `+1.8%` slower (`10.90 ms`) to faster than Dense BF16 (`10.70 ms`).
2. **Rationale:** Calibrated H100 Roofline model (`<= 13.9 µs` residual on 5 anchors) projects K8V4 saves `~149 µs` on gathered KV bandwidth (minus `~85 µs` dequant/meta → net `~64 µs`) and INT8 Indexer saves `~170 µs` (`proj + scan`) → total `~234 µs` (`10.677 ms < 10.703 ms`), subject to `±20%` analytical uncertainty.
3. **Supporting evidence:** `[Measured Historical GPU]` A100 32K KIVI Graph (`s1_kivi_graph_bench.json`) measured K8V4 beating BF16 HHSA by `-376 µs` (`15.92 vs 16.29 ms`).
4. **Falsifying evidence:** On H100 SXM5 (higher HBM3 bandwidth `3.35 TB/s` vs A100 `2.0 TB/s`), dequant ALU / group-scale uncoalesced metadata overhead could shrink K8V4's net latency gain below `196 µs`, leaving 64K marginally slower than Dense unless paired with R5 temporal reuse!
5. **Evaluation method:** Formal `gen128/repeat5/warmup3` CUDA-Graph benchmark on H100 (`P3a`).
6. **Pass criteria:** `HHSA K8V4+INT8 TPOT < Dense BF16 TPOT` at 64K Strict budget (`< 10.70 ms`).
7. **Rejection criteria:** `HHSA K8V4+INT8 TPOT >= Dense BF16 TPOT` at 64K under verified Triton TC + KIVI dispatch.
8. **Current confidence:** **MODERATE (55% with K8V4+INT8 alone; 75% if combined with device-side R5 temporal reuse)**.
9. **Additional experiment cost required:** `~$4.2` (`P3a`, Tier `$10`).

### `HYP-R4-2`: Simultaneous Large Total Peak VRAM Reduction (`>= 15%`) at Primary `B=1` BF16 Unchunked Prefill
1. **Hypothesis:** KV quantization alone reduces Total Peak VRAM by `>= 15%` at `B=1`, BF16 weights, unchunked prefill on Qwen3.5-9B (`64K–128K`).
2. **Rationale:** Goal #4 seeks actual total Peak VRAM reduction alongside Goal #3 (KV VRAM reduction).
3. **Supporting evidence:** K8V4 shrinks full-attention KV cache VRAM itself by **~62%** (`~1.24–2.48 GiB` at 64K–128K under verified $H_{kv}=4$).
4. **Falsifying evidence:** `[Measured Historical GPU + Exact Byte Accounting]` On Qwen3.5-9B (3:1 GDN hybrid, 8 full-attention layers, verified $H_{kv}=4, D=256$), BF16 weights (`16.8 GiB`) + unchunked prefill activations (`9.0–16.8 GiB`) account for **`89.4–92.8%`** of Peak VRAM (`27.8–37.6 GiB`), capping KV-only Total Peak VRAM reduction at **`4.5–6.6%`**! Large (`18.7–38.2%`) Total Peak VRAM savings occur ONLY under **Chunked Prefill + W4A16/Q4_0** (`23.5%`), **Long Context 256K Chunked** (`18.7%`), or **Batched Serving `B=8..16`** (`37.9–38.2%`).
5. **Evaluation method:** Exact PyTorch peak-allocated VRAM accounting in `P3a` (`B=1` unchunked vs chunked prefill).
6. **Pass criteria:** Total Peak VRAM drops `>= 15%` at `B=1` BF16 unchunked.
7. **Rejection criteria:** Exact byte floor proves KV share `<= 11%` of Peak VRAM under `B=1` BF16 unchunked.
8. **Current confidence:** **FALSIFIED / REJECTED (>99%)** for `>= 15%` at `B=1` BF16 unchunked (true ceiling is `4.5–6.6%`, i.e., `~1.24–2.48 GiB` real positive reduction); **SUPPORTED** for chunked + W4A16 or `B >= 8`.
9. **Additional experiment cost required:** `$0` for byte-floor proof; `~$4.2` (`P3a`) to measure exact `~0.6–1.2 GiB` live reduction on H100.

### `HYP-R5-1`: Unguarded Periodic / Blind Temporal Selection Reuse Preserves Quality Under Distribution Shifts
1. **Hypothesis:** Blind previous-step reuse (`previous_reuse`) or fixed-interval periodic refresh (`periodic_full`, $\tau=4$) safely reduces Indexer cost without catastrophic errors.
2. **Rationale:** Prior work (PRR 2026) observes ~68% average step-to-step overlap in smooth decode.
3. **Supporting evidence:** Passes `steady_narrative` positive control (`periodic_full`: `+56.6%` FLOP savings).
4. **Falsifying evidence:** `[CPU Adversarial Falsification]` Across 7 adversarial decode scenarios, `previous_reuse` fails **6/7** (`worst_AMR_loss = 1.000`, `RelL2 = 1.543`), and `periodic_full` / `partial_cand` / `layer_dep_stable` fail **4/7** (`sudden_topic_shift`, `long_range_needle_retrieval`, `sudden_early_rereference`, `abrupt_entropy_collapse` with **`worst_AMR_loss = 1.000`**, `RelL2 = 1.679`) whenever shifts fall off $\tau$-boundaries! Pool-only confidence fails needle retrieval (`AMR_loss = 0.739`), and EMA score smoothing fails slow drift & entropy collapse (`RelL2 = 0.391`, 5/7) due to score lag!
5. **Evaluation method:** 7-scenario adversarial falsification suite (`r5_temporal_reuse_study.py`).
6. **Pass criteria:** `7/7` pass (`max_AMR_loss <= 0.05` and `max_RelL2 <= 0.15`).
7. **Rejection criteria:** Any catastrophic needle/topic-shift miss (`AMR_loss > 0.10`).
8. **Current confidence:** **FALSIFIED / REJECTED (>99%)** for unguarded periodic, blind reuse, pool-only confidence, and lossy EMA skipping.
9. **Additional experiment cost required:** `$0` (falsified on CPU).

### `HYP-R5-2`: Full-Scan Confidence Triggers Yield Net Speedup
1. **Hypothesis:** Checking full block-score confidence/margin to decide whether to reuse selection speeds up decoding.
2. **Rationale:** Common fallacy in heuristic sparse-attention design: ignoring the cost of the trigger itself.
3. **Supporting evidence:** None (maintains 100% quality only because it does full work).
4. **Falsifying evidence:** `[CPU Accounting + R4 H100 Model]` `confidence_refresh_full_scan` achieves **`0.00%` net selection FLOP savings** and causes a **`-103 µs` (64K) to `-188 µs` (128K) NET SLOWDOWN** (`-0.94%` to `-1.63%` E2E TPOT)!
5. **Evaluation method:** Explicit FLOP/byte & H100 latency accounting (`StepCostAccounting`).
6. **Pass criteria:** Positive net selection FLOP and latency savings after trigger overhead.
7. **Rejection criteria:** Net saving `<= 0`.
8. **Current confidence:** **FALSIFIED / REJECTED (100% — mathematical identity)**.
9. **Additional experiment cost required:** `$0`.

### `HYP-R5-3`: Device-Side $O(D)$ Query-Drift & AIMD Reuse Pass All 7 Adversarial Modes With Modest Positive H100 Gain
1. **Hypothesis:** A device-side $O(D)$ cosine query-drift guard (`1 - cos(q_t, q_ref) > 0.08`, `max_interval=8`, always unioning newly completed blocks & pinning mandatory sinks) — or its AIMD variant — passes all 7 adversarial scenarios while delivering positive net H100 savings (`~155 µs` @ 64K, `~271 µs` @ 128K) IF AND ONLY IF CPU-GPU host sync is eliminated.
2. **Rationale:** Comparing $q_t$ vs $q_{\text{ref}}$ costs only $O(H_{\text{idx}} D_{\text{idx}}) = 1024$ FLOPs (`< 0.1 µs`), catches orthogonal shifts/needles/re-references immediately, while `max_interval=8` bounds cumulative slow drift and newly-completed-block union protects brand-new decode tokens.
3. **Supporting evidence:** `[CPU Adversarial Falsification]` Both `5_query_drift_008` (**7/7 PASS**, `+64.2%` net selection FLOP savings, `worst_AMR_loss = 0.0008`, `worst_RelL2 = 0.0023`) and `6_adaptive_aimd` (**7/7 PASS**, `+61.2%` net FLOP savings, `worst_AMR_loss = 0.0001`, `worst_RelL2 = 0.0012`) survive ALL 7 adversarial modes!
4. **Falsifying evidence:** (1) Real LLM query hidden states may exhibit much higher step-to-step cosine drift (`> 0.08` every step!), collapsing reuse fraction toward `0%`; (2) Existing repo `TemporalDecodePoolCache.query_drift` copies `query_hidden` to CPU (host sync kills CUDA Graph gains!); (3) Even at 70% reuse, E2E H100 TPOT gain is **modest (`1.4%–2.3%`)** due to the 9.05 ms backbone floor!
5. **Evaluation method:** Step 1: Collect real Qwen3.5-9B decode telemetry with `SelectionHistoryRecorder` on GPU (`0` model change, `~$1`). Step 2: Implement zero-sync device-side predicated kernel only if real consecutive drift `<= 0.08` on `>= 50%` of steps!
6. **Pass criteria:** Real LLM reuse fraction `>= 50%`, zero PG-19 ΔNLL / needle regression, net H100 TPOT gain `>= 100 µs/step`.
7. **Rejection criteria:** Real LLM reuse fraction `< 30%`, or needle EM drops `> 1 pp`, or graph branch overhead erases net latency saving.
8. **Current confidence:** **PROVISIONALLY PROMISING BUT UNVERIFIED ON REAL LLM WEIGHTS (45% confidence of real H100 E2E win)**.
9. **Additional experiment cost required:** `~$1.0` telemetry pass (piggybacked on `P3a`) before any CUDA kernel investment.

---

## 3. Summary of Negative Findings & Rejected Hypotheses

We explicitly document **6 major negative findings** so future work never wastes GPU budget chasing disproven assumptions:
1. **Constant-$K$ sparsity is FALSIFIED on Qwen3.5-9B** (`HYP-R1-1`): 3:1 GDN hybrids push diffuse global aggregation onto the 8 full-attention layers, requiring growing $K(S)$ (`2K → 8K → 10K–16K → 24K–32K` across `16K → 128K`).
2. **Raw Attention Entropy is a WORTHLESS layer-allocation proxy** (`HYP-R2-1`, $\rho=-0.002, p=0.990$), and **unweighted `1 - AMR` / `output_rel_l2` can lose to Uniform** when diffuse low-impact layers (like Qwen3.5 L31, `AMR@8K=0.521`, knockout `-0.0037`) steal budget from critical induction layers (L7/L11).
3. **Worst-case triangle + Lipschitz softmax error bounds are VACUOUSLY LOOSE (`4.5×–244×`)** (`HYP-R3-2`) and should not be used to size KV bit-widths or sparse budgets.
4. **In sharp-needle regimes, V4 quantization (`0.101`) is 24× larger than sparse error (`0.004`)** (`HYP-R3-1`), meaning K8 vs K4 is secondary to protecting V4 accuracy on retrieval heads.
5. **Total Peak VRAM reduction at Primary `B=1` BF16 unchunked prefill is physically capped at `~4.5–6.6%` (`1.24–2.48 GiB`)** (`HYP-R4-2`) because weights + unchunked prefill activations comprise `89–93%` of peak VRAM; large (`19–38%`) Peak VRAM wins require chunked prefill + W4A16/Q4_0 or `B >= 8`.
---

## 4. Live H100 R7 & R9–R13 Hypothesis Updates (Reconciled with Opus 5.5 & Astra Reviews, 2026-12-21)

- **`HYP-R1-1` (Qualified Scope):** Constant-$K$ sparsity ($K \le 4096$) is disproven **on Qwen3.5-9B PG-19 dev across tested checkpoints (`16K→128K`)** — NOT claimed as a universal law across all models or tasks.
- **`HYP-R2-1` (Updated with R7 Confound & R11 Breakthrough):** Unweighted `output_rel_l2` proxy ≠ downstream quality (`R2`'s `-46.69%` is proxy-objective only). In R7, Stage 4 (Auto `L3=16K, L11=8K, C={8K,16K}`) failed (`+0.0322`) while post-hoc Stage 4b (`L7/L11=16K, C=32K`) passed (`-0.0097`), **but K and C changed together** (confounded; clean `2×2` GPU test designed in R11). On CPU (`r11_causal_sensitivity_calibration.py`), **gradient-weighted `output_rel_l2`** ($w_\ell = \|\nabla_{o_\ell}\mathcal{L}\|_2\|o_\ell\|_2$, 1 dense backward pass) raised layer rank correlation $\rho = 0.167 \to 0.881$ and cut unseen `cal_val` ΔNLL **15.8× (`+0.3340 → +0.0212`)**.
- **`HYP-R4-1` (`K8V4 + INT8` Beats Dense at 64K on H100): REJECTED / FALSIFIED ON LIVE H100.** Measured `+381 µs` slower at 64K (`11.051 vs 10.670 ms`) and `+395 µs` slower at 128K (`12.713 vs 12.318 ms`). Diagnostic A proved `triton_kivi_static_sparse_attention` ran **`2.21×–2.65×` slower than BF16** (`184.8/410.1 µs` vs `83.7/154.8 µs`), while `Split-K R* = 16` was confirmed.
- **`HYP-R4-2` (Total Peak VRAM Floor): DIRECTIONALLY CONFIRMED ON ALLOCATED / FAIL ON RESERVED.** Live H100 Peak `allocated` VRAM dropped `-3.77%` (`-1,050 MiB` @ 64K) and `-5.59%` (`-2,104 MiB` @ 128K), whereas Peak `reserved` VRAM rose `+36 / +86 MiB` → **Goal #4 marked `INCONCLUSIVE`** until reserved/NVML peak also drops.
- **`HYP-R5-3` (Uniform `>= 50%` Temporal Reuse): REJECTED ON LIVE H100 (`Stage 6`).** Real Qwen3.5-9B overall 4-leader reuse at `δ=0.08` was **`30.1%` (64K) / `31.6%` (128K)** (`L3: 73–78%`, `L7: 25%`, `L15: 1.6%`, `L27: 20–22%`), failing our pre-registered `50%` uniform Go/No-Go gate.
- **NEW `HYP-R7-1` (R10 Kernel Parity Makes 128K Faster than Dense Simultaneously with KV Compression):**
  1. *Hypothesis:* Optimizing `triton_kivi_static_graph_opt.py` (V1 quantized fast-path + V2 GQA-2 head sharing) to match BF16 sparse decode speed (`~155 µs/layer` @ 128K) makes 128K `HHSA K8V4 + INT8` beat Dense BF16 (`< 12.32 ms`, targeting historical BF16 anchor `~11.5 ms`) simultaneously with `-58%` KV compression.
  2. *Rationale:* Diagnostic A + Astra audit identified `BLOCK_K=16`, 3-way sink/ring/quant loads, `lane//2` double V4 loads, and 4× repeated GQA dequant as the line-level causes of KIVI's `2.65×` slowdown.
  3. *Supporting evidence:* Historical BF16 HHSA already achieved `11.55 vs 12.34 ms` (`-6.5%`) at 128K; V1 & V2 match reference parity on CPU.
  4. *Falsifying evidence:* In-graph INT8 selection overhead (`torch.topk`) or register spills at `BLOCK_K=32` could cap net recovery below `395 µs`.
  5. *Evaluation method:* Plan A (`$3`) H100 micro-benchmark + `nsys` in-graph profile → Plan B (`$5`) 128K confirmatory formal gate.
  6. *Pass criteria:* `HHSA K8V4+INT8 TPOT < Dense BF16 TPOT` at 128K (`gen128/rep5/warmup3`) with numerical parity and zero silent fallbacks.
  7. *Rejection criteria:* Optimized kernels remain `>= 12.32 ms` on H100 after `nsys` tuning.
  8. *Current confidence:* **60%** (unverified on H100 silicon).
  9. *Additional cost required:* `$3–$5` (Plan A / B, requires new user GPU approval).
- **NEW `HYP-R12-1` (L3-Only Selective Temporal Reuse):** Guarding ONLY stable leader `L3` (`73–78%` reuse) saves an estimated `~246–294 µs` (`~2.2–2.3%` E2E, pending in-graph H100 check) while keeping critical leaders `L7/L15/L27` 100% fresh (`$0` priority ahead of R10/R11; test in Plan C `$10`).
- **NEW `HYP-R13-1` (Joint `(K, C, b, r)` Allocation Beats Decoupled Sequential Pipeline):** Verified via exact MILP counterexample on 4-layer 2-group reference (`r13_joint_allocation_theory.py`: decoupled infeasible at `B_LAT=1250 µs` where Joint MILP finds feasible optimum in `17.3 ms`); large-scale implementation explicitly deferred behind R10 & R11.

