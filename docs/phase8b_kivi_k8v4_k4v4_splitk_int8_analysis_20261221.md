# P2 KIVI K8V4 / K4V4 + Split-K + INT8: cost, error, Roofline analysis

**2026-12-21. No GPU launch, no new measurements, no new claim that HHSA+KIVI is faster.**
This note separates **(M)** prior measured results, **(F)** formulas verified on synthetic
numbers, **(E)** analytical estimates, and **(U)** unverified hypotheses.  Reusable
formulas are in `src/hhsa/core/kivi_cost_model.py`; synthetic checks in
`tests/test_kivi_cost_model.py`.  Current-session P2 does not require hardware.  Existing
results are preserved.  Latency without measurement is `analytical_estimate_not_measured`;
memory formula values are not peak VRAM measurements; `measured=false`.

## 1. Notation and scope

Per generated token, per full-attention layer unless marked `model`:

- `S`: current context KV length (Dense reads `S`; HHSA/KIVI reads `K`).
- `K_l`: selected token budget per layer; `C_l`: candidate-pool budget for a leader;
  `K=min(K_l,S)`.  Adaptive K/C uses arbitrary layer ids + actual per-layer `K_l,C_l`,
  not Qwen-specific constants.  Leader/follower reuse reduces selection work but does
  not make uniform `K` correct.
- `D`: `head_dim`; `Hq`,`Hkv`: query / KV heads; `D_idx`,`H_idx`: Indexer head
  dimension/count; `B`: block size; `R`: Split-K partitions (`kivi_num_splits`, currently
  also `bf16_num_splits` for BF16); `L_full`: number of full-attention layers.
- `a_dense`: BF16/FP16 K/V bytes read per KV token per layer `2D·dtype_bytes·Hkv`.
  Here `dtype_bytes=2` for BF16.  KIVI `a_kivi` per KV token:

```text
K8V4: key_bits=8, value_bits=4 → key_bytes + value_bytes = (8+4)/8 D Hkv = 1.5 D Hkv
K4V4: key_bits=4, value_bits=4 → key_bytes + value_bytes = (4+4)/8 D Hkv = 1.0 D Hkv
```

Scale/zero-point metadata (KIVI per-channel K + per-token V groups, plus KIVI sink /
residual BF16, Indexer scales, `k_scale`, `q_scale`, etc.) is **not** one universal
scalar.  `kivi_metadata_bytes_per_kv_token` is an explicitly supplied estimate per KV
token per KV head; actual reserved + streamed metadata comes from
`HybridKiviStaticCache.detailed_memory_breakdown()`, `memory_breakdown`, `memory_bytes`,
`quant_metadata_bytes`, `indexer_cache_bytes`, `kv_cache_bytes`, `peak_vram_mib`,
`peak_vram_reserved_mib`, `cuda_graph_mem_delta_mib`, `splitk_workspace_bytes`.
KIVI key/value payload savings do not imply total cache or peak VRAM savings.
**Zero BF16 K/V dual retention applies to KIVI full-attention layers; GDN conv/recurrent
state remains; sink/residual BF16 retention must still be counted.**  No inference about
GDN, sliding-window, prefill, training, model projections, CPU scheduling, quality
repair, or CUDA Graph overhead unless separately measured.

## 2. Attention-output error for K8V4 / K4V4

Let full-precision original selected-token output `A(K_S,V_S)`, original full attention
`A(K_full,V_full)`, original K-selected sparse output `A_S=A(K_S,V_S)`, and KIVI output
`A_q=A(Q_K K_S,Q_V V_S)` (selection key quantization also changes which `K_S,V_S`
tokens are chosen; below separate pure K/V quantization from selection).

For vector output per query/head in any norm (usually relative L2 / NLL downstream):

```text
E_sparse = A_S - A(K_full,V_full)
E_KIVI_quant_on_fixed_S = A_q_on_S - A_S
E_total = A_q_on_S - A(K_full,V_full)

E_total = E_sparse + E_KIVI_quant_on_fixed_S       [algebraic telescoping]
||E_total|| <= ||E_sparse|| + ||E_KIVI_quant_on_fixed_S||  [triangle bound]
```

If `S_q` is selected using quantized scores rather than original top-K `S`, compare
`A(Q_K K_S,Q_V V_S)` under `S_q` to original `A(K_S,V_S)` under `S`; use
`S_q=S` for **quantization error on fixed Sparse Selection**, or original top-K `S`
for **Sparse Selection + Quantization total**.  These are different baselines and
must not be conflated.  Observed `ΔNLL`, `ΔOutputRelL2`, PPL, bootstrap CI, retrieval
change are downstream outcomes, not implied by payload bit width.

**K8V4:** key error is generally lower than K4V4 due to INT8 K payload; value remains
INT4 in both.  **K4V4:** key + value are both INT4; key-score noise, value
reconstruction error, output error, and top-K changes need separate measurement.
Neither `8/4` nor `4/4` alone proves output non-inferiority.  K4V4 can have lower
quality than K8V4, but no size/speed/quality ordering across real models is claimed
here.  KIVI key is per-channel quantized, value per-token quantized; scales/zero-points
and sink/residual retention affect actual error.  Calibration here uses
**Attention Output Relative L2** K/C budgets, which can help reduce HHSA sparse
selection error but cannot remove KIVI K/V quantization error.  Auto K/C +
KIVI K8V4 + INT8 + Split-K all-full condition must be measured; INT8 Indexer speedup
must not be attributed to KIVI `K8V4`, and KIVI speedup must not be attributed to
INT8 Indexer.

### When top-K selection changes

Original scores `s_i`, quantized scores `s_i^q=s_i+δ_i`.  Let `S`=original top-K,
`S_q`=quantized top-K.  At a K-th boundary `i=K`, excluded `j=K+1`, original margin
`m=s_i-s_j>0`.  A specific swap `i` out / `j` in occurs iff

```text
s_i^q < s_j^q  ⇔  m < δ_j - δ_i.
```

If `|δ_i|,|δ_j| ≤ ε`, then `|δ_j-δ_i| ≤ ε_i+ε_j`; a conservative
**no-swap sufficient condition at the boundary** is

```text
m > δ_j - δ_i             [exact boundary condition]
m > ε_i + ε_j             [uniform sufficient condition |δ|≤ε]
m > 2ε                    [single uniform ε for i,j]
```

A global condition `min over K-th boundary margins > max quantization noise` ensures
no K-th boundary crossing, but crossings inside/outside top-K can occur simultaneously;
exact top-K equality iff all relevant order inequalities are preserved.  Small output
error can tolerate selection changes; large margin does not guarantee output error
small.  Selection noise can be amplified if retained value vectors differ.  **K8V4
usually faces noise level `ε_K8V4`; K4V4 faces `ε_K4V4`; expected `ε_K4V4 >= ε_K8V4`
is a hypothesis, not a proof for arbitrary inputs.**  Actual conditions must inspect
`score_gap`, quantization `δ`, `S_q∩S`, output Δ, per-layer Δ.  Shared HHSA candidate
re-ranking, mandatory sinks, current blocks, leader/follower pool sharing, clamps,
Block granularity, and `B` can change margins; INT8 Indexer **exact** refers to
integer scoring after quantized keys/queries, **not** exact full-precision selection.

### INT8 Indexer contribution

INT8 Indexer replaces BF16 block-key scoring with quantized K/Q + scales.  Let original
block score `m`, INT8 approximation `m_int8=m+η`, `|η|≤ε_int8`.  The same K-th
margin + noise analysis applies with `ε_topK = ε_int8_indexer`; Indexer keys drive
selection. KIVI K/V quantization perturbs output *after* `S` is chosen (and can separately
change `S` if Indexer reads KIVI K) but does **not** add KIVI K noise to block-score `m`
unless it actually enters Indexer scoring. Add independent output error
`E_total = E_sparse + E_KIVI_quant_on_fixed_S + E_selection_from_Indexer` rather than
conflating sources. Reduced Indexer byte reads
(`BF16 D_idx` → `INT8 D_idx + scale`) are only a **memory-transfer hypothesis**;
only exact integer accumulation inside `fused_int8_tc_indexer_select` does not imply
INT8 tensor-core speedup.  Current implementation rejects `leader_rel_dist_clamp`
with `use_int8_indexer` rather than silently ignoring it.  Runtime
`int8_leader_calls > 0`, `silent_fallbacks == 0`, `dispatch_counts`, `int8_cache_bytes`,
`memory_bytes`, no `bf16_leader_calls` fallback substitution on intended INT8 leaders,
and no BF16 KIVI dual retention must be checked.  INT8 Indexer `Q`/`K` staging,
scales, padding, tensor-core shape `D_idx`, `H_idx`, `B` constraints are implementation
details not inferred by this cost model.

## 3. Split-K

Split-K partitions the `K` selected keys (and associated values) across `R`; each
partition computes local `(m_r,l_r,acc_r)`, then reduction uses log-sum-exp:

```text
m = max_r m_r
l = Σ_r l_r exp(m_r - m)
acc = Σ_r acc_r exp(m_r - m)
out = acc / l
```

Mathematical output equals unsplit; actual FP32/FP16 accumulation order and scaling
lead to numerical differences; **Split-K does not change `K`, `C`, KIVI K/V quantization,
Indexer selection, or output-error reduction from those sources.**  Current KIVI
workspace per layer:

```text
partial_acc [Hq,R,D] FP32
partial_m   [Hq,R]   FP32
partial_l   [Hq,R]   FP32

W(R) = 4 Hq R (D + 2) bytes
W(R) = Hq R (D + 2) FP32 elements
```

Representative Hq=16,D=512: `W(4)=143,360 B`, `W(8)=286,720 B`,
`W(16)=573,440 B`, `W(32)=1,146,880 B` per layer.  **(F synthetic arithmetic, not
peak VRAM.)**  Split-K read/write streaming estimate `2W`, or actual measured traffic;
not every workspace byte is necessarily read/written for short K.  `R=4/8/16/32`
trades reduction parallelism + accuracy vs extra workspace + reduction work.  Higher R
can help hide K-scan latency but adds `W(R)` reserved memory + reduction traffic;
H100 actual `R*` depends on K, D, Hq, KV mode, context K per layer, CUDA Graph, GPU.
`R=1` has lower workspace but less Split-K parallelism.  `R` does not change K/C
break-even from K/V payload alone unless measured extra reduction time/traffic or
reserved-workspace pressure removes a bottleneck.  Same conditions for BF16
Split-K `bf16_num_splits`, KIVI `kivi_num_splits`, actual Split-K dispatch counts.

## 4. Operation + memory-transfer cost per full-attention layer

Per generated token:

```text
FLOPs_Dense = 4 S D Hq                         [QKᵀ + P·V; multiply + accumulate = 2 FLOPs each]
FLOPs_HHSA  = 4 K D Hq + FLOPs_selection + FLOPs_dequant + FLOPs_scaling + FLOPs_splitK_reduce
FLOPs_KIVI  = FLOPs_HHSA_with_KIVI_KV + FLOPs_KIVI_unpack + FLOPs_scale + FLOPs_zero_point
```

Q/K/V projections + output projection + LM head + other full model + GDN/sliding layers
are excluded here.  `FLOPs_selection`, `FLOPs_scaling`, etc. are estimates or measured
overlays; lower K reducing `4KD Hq` does not prove total model FLOPs speedup.
Sparse selection itself can cost `O(S?)`, `O(C?)`, `O(C·D_idx·H_idx?)`, or reuse leader
pools depending implementation; **current HHSA reads `C_blocks` scoring + K expansion,
not necessarily `O(S)`, but exact cost requires runtime measurement.**  Simple implemented
scoring estimate uses `C_blocks·D_idx·H_idx`; Candidate `C` is pool count, not K.
Leader layers pay selection; followers reuse; re-ranking followers pay re-ranking, not
full leader-pool construction.  Model aggregation needs per-layer roles + K/C +
follower_to_leader, not `L_full × leader worst case`.

Memory **read/streaming** estimate:

```text
Bytes_Dense_attention = a_dense × S
Bytes_HHSA_attention  = a_dense × K                         [BF16 HHSA]
Bytes_KIVI_attention  = a_kivi × K + KV_metadata_bytes_read
```

Memory components listed separately:

```text
Main KV read per token  + quant scale/zero-point read
+ sink/residual BF16 K/V read + INT8/BF16 Indexer cache read + Indexer scales
+ KIVI Split-K W read + W write (or measured traffic)
+ output KV writes (query token new K/V, append/quantization write, sink/residual flush)
```

**Reserved cache** differs from per-token reads:

```text
KIVI reserved per layer = quant payload reserved + quant metadata reserved
                         + sink/residual reserved + Split-K W(R) + GDN state separately
```

Current `kv_cache_bytes`, `kv_cache_mib`, `main_kv_cache_bytes`, `quant_metadata_bytes`,
`indexer_cache_bytes`, `kivi_splitk_workspace_bytes`, `split_k_workspace_bytes`,
`peak_vram_mib`, `peak_vram_reserved_mib`, `cuda_graph_mem_delta_mib`, `memory_breakdown`
are outputs when measured; empty/`None` means unmeasured, not zero.  Major total VRAM
reduction needs actual peak allocated + reserved vs Dense on same model/context/K/C,
not just cache byte formula.  Frozen Backbone + no BF16 KIVI dual retention must be
checked separately.  CUDA Graph capture pools + static cache + Split-K + INT8 + KIVI
buffers can make peak VRAM differ from steady-state reserved cache.

## 5. Roofline + break-even + speedup conditions

For scenario `X`, per full-attention layer per generated token:

```text
F_X = measured or estimated FLOPs
B_X = measured or estimated bytes moved
T_compute_X = F_X / F_peak
T_memory_X  = B_X / BW_mem
T_X         = max(T_compute_X,T_memory_X) + unmodeled_measured_overhead
```

`F_peak` must match actual dtype + INT8 tensor-core vs FP32/BF16 instructions;
`BW_mem` actual device + cache locality.  `memory_bound`, `compute_bound`,
`roofline_time`, `roofline_speedup_vs_dense`, current code's
`compute_bound_estimate`, `memory_bound_estimate`, `roofline_time_ms_estimate`,
`speedup_vs_dense_estimate` are **(E)**, not **(M)**.  Actual `TPOT`, `tokens/s`,
`TTFT`, `E2E`, `prefill_ms`, `tpot_ms`, `e2e_ms_median`, `e2e_ms`, peak memory,
warmup/repeats `gen_tokens=128`, `repeats=5`, Full-Model CUDA Graph replay override
Roofline.  `TTFT` includes prefill + first token; `TPOT` decode per generated token;
`E2E` separate; do not sum double counts.  Dense `S` vs HHSA `K` attention scaling
already affects `FLOPs` + bytes but HHSA overhead means `K/K_total` reduction in KV
cache alone is not TPOT speedup.

**Memory-transfer break-even K/V context length**, per layer with no other changes:

```text
A = a_dense
F(K,R,C,D_idx,...) = K·a_scenario + FixedScenarioOverhead_per_token
Solve A S* = F     →     S* = F / A
```

More explicitly scenario KV+metadata+overhead `F=K·a_scenario + FixedOverhead`.
- Uniform BF16 HHSA, no extra overhead, `a_scenario=a_dense`, `K/K?`: `S*=K`.
- Uniform KIVI K8V4, no extra overhead: `S*=K (1.5D Hkv)/(2D Hkv·dtype_bytes=4D Hkv)`
  `=3K/8`; K4V4 `S*=K/4`.  K8V4 break-even `S*=3K/8`, K4V4 `S*=K/4`, not `S*=K`;
  KIVI can help at shorter S than BF16 but actual overhead moves `S*` up.
- If `F <= 0`, `S*=0`; otherwise `S*=F/A`, **not `F/A - K`**.  If FLOPs dominate,
  memory-only `S*` does not imply end-to-end speedup; if Indexer/Split-K/KIVI
  overhead dominates, `S*` moves upward; if K/V saving is insufficient, speedup at
  any tested S is not guaranteed.  `S*_FLOPs`, `S*_memory`, `S*_E2E` differ.
- `K` break-even conditions per layer: `a_dense S > K a_scenario + FixedScenarioOverhead`
  [memory]; `4KD Hq + HHSAOverhead < 4SD Hq` or `K < S - HHSAOverhead/(4D Hq)`
  [attention FLOPs] but HHSA selection can dominate; total model speedup requires
  `T_X(S) < T_Dense(S)`, quality gates, actual K/C per layer, measured R*.
- `R` break-even `R*` cannot be inferred from `W(R)` formula alone; requires measured
  stage1 + reduction time + streaming + occupancy + cache conditions.  Larger R only
  helps if serial K scanning limits latency + hardware has resources + extra workspace
  + reduction cost does not erase gain.

**Conditions where HHSA+KIVI can be faster:** Dense attention memory/FLOPs dominate;
`K_l < S`; per-layer `K_l,C_l` allocated where output error reduction per K/latency/
memory justifies cost; KIVI payload + metadata + sink/residual + Indexer + Split-K
overhead < saved Dense KV reads + saved attention FLOPs + other saved time; Split-K
`R*` removes actual bottleneck; INT8 reduces Indexer bytes + kernel time without
losing acceptable top-K/output quality; CUDA Graph + static shape + no silent
fallback; peak memory reduction doesn't impose slower operations; accuracy gates
remain satisfied.  **Conditions where it cannot:** small S, K≈S, K not reduced,
selection + quantization + reduction overhead dominates, compute-bound already,
metadata/sink/residual/GDN/workspace offsets payload savings, KIVI output error
fails, INT8 selection changes fail, BF16 dual retention remains, graph capture or
dispatch falls back, peak total VRAM rises, only cache percentage not total time/VRAM
checked.  Formal speed + quality + memory + stable CUDA Graph must hold
**simultaneously**; pareto frontier can report quality/latency/memory tradeoffs but
cannot manufacture measured points.

## 6. Consistency check against verified historical measurements

No synthetic estimate is relabeled measured.  `check_against_historical()` checks
shared numeric keys with explicit tolerance; it does not convert units, rescale S,
match K/C, or verify experimental controls.  Caller must align metric, scenario,
model/checkpoint, context, K/C, Split-K, INT8/KIVI mode, quality, memory, hardware,
warmup, repeats, generated tokens, prefill/decode, source log + SHA.  Mismatches are
findings, not permission to discard hard runs.  `ParetoPoint.*_measured` flags must
reflect actual provenance; estimated latency source remains
`analytical_estimate_not_measured`; missing latency is not assumed zero.

### Previously verified **(M)** results (not current P2 results)

| Source + exact scope | Measured result | Cross-check / limit |
|---|---|---|
| Phase8B Qwen3.5-9B H100 64K arm8a Manual Adaptive meanK=10,240 + SplitK16 vs Dense BF16; strict NLL + Needle + TPOT | ΔNLL `-0.001155`, boot95 `[-0.030729,+0.028086]`, Needle `15/15`, TPOT `10.90 ms`, Dense `10.70 ms`; strict PASS; mean K `10,240`, KV `-37.5%` vs K=16,384 historical baseline in status | Historical BF16+SplitK, not KIVI K8V4/K4V4; current model `arm8a`,64K,9 books,15 trials; no new rerun; memory claim scope as recorded |
| Phase8B Qwen3.5-9B H100 128K arm8a `K=32,768/C=131,072`, SplitK16 vs Dense | ΔNLL `+0.017524`, boot95 upper `+0.0339` historical field, Needle `15/15`, TPOT `11.91`, Dense `12.37 ms`, speedup `1.04x`; screening+faster, **not strict** | `+0.017524 <= .03` point but CI upper `+0.0339 > .03`; CI upper `.03` strict not met; no current expanded 8-book replacement; no post-hoc book exclusion |
| Phase8B BF16 SplitK16 vs legacy unsplit K `4K/8K/16K` 128K + K4K; historical H100 | K4K `13.69→10.39`, K8K `17.47→10.80`, K16K `24.63→11.22`, K4K `1.19x` vs Dense `12.34`, K8K `1.14x`, K16K `1.10x`, SplitK `1.32x–2.26x` speedups, numerical FP32 parity `<=4.47e-8` kernel test scope | BF16 not KIVI; not current KIVI run; speedup scopes not all Dense TPOT; preserved |
| Phase6 Gate6 Qwen3-0.6B 32K K8V4 measured | KIVI K8V4 quality `ΔP5 +0.00005`, Needle `15/15`; Peak allocated `3.547 GiB`, saving `-34.6%`, `1.38x` Decode, `1.31x` E2E vs Dense `3.555→3.547` recorded peak + earlier Dense `5.436→3.555`, `1.38x`/`1.31x` source variants | Historical Qwen3-0.6B + KIVI K8V4, not Qwen3.5 + KIVI + INT8 + Adaptive + full-model current; verify original log + memory baseline when comparing; no double counting inconsistent `3.555` vs `5.436` Dense snapshots |
| Phase6 Gate6 Qwen3-0.6B 32K K4V4 measured | K4V4 `ΔP5 +0.00065`, Needle `15/15`; Peak `3.122 GiB`, saving `-42.6%`, `1.39x` Decode, `1.31x` E2E; another recorded `1.39x` + `-42.6%` and `1.41x` E2E + `-42.6%` variants require source precision | Historical K4V4, not K8V4; output quality + speed + VRAM per tested scope; no current model claim; reconcile exact source JSON rather than merging rounded rows |

### Current HHSA KIVI harness historical consistency outputs to check on approved GPU

K8V4 + K4V4 `R∈{4,8,16,32}` sweep, then staged **A** Dense BF16; **B** HHSA BF16 +
Split-K; **C** + Adaptive K/C; **D** + INT8 Indexer; **E** + KIVI K8V4; **F** +
INT8 + KIVI K8V4; **G** K4V4 if needed.  Fixed eval + K/C + same checkpoint + `S`;
compare `output_rel_l2`, `ΔNLL`, `PPL`, `bootstrap_ci95`, `Needle`, `TTFT`, `TPOT`,
`tokens_per_sec`, `E2E`, Main KV, Indexer, quant metadata, sink/residual, GDN,
Split-K W, `peak_vram_allocated`, `peak_vram_reserved`, `cuda_graph`, `S*`, `R*`.
Theoretical K8V4 vs K4V4 memory reduction `a_dense - a_kivi` is not measured total
VRAM reduction.  No result is asserted until run artifacts are checked + saved.

## 7. Counterexamples and failure conditions

1. `K < S`, KIVI bytes/token lower, total E2E slower because Indexer + Split-K +
   metadata + selection + quantization cost exceeds saved KV reads.
2. `K≈S`, no sparse reduction; KIVI adds quantization + metadata + reduction and can
   increase memory + latency.
3. Main KV reduced but `keys` / `values` are non-`None`, indicating BF16 dual retention;
   `live_bytes` only not enough. `bf16_reserved_kv_bytes` + `bf16_active_kv_bytes` are
   counterfactual uncompressed-equivalent sizes, **not** actual BF16 K/V buffers. `quant_metadata`,
   sink/residual, Split-K, Indexer, CUDA Graph reserved bytes may erase peak savings.
4. `silent_fallbacks >0`, `bf16_leader_calls` on intended INT8, BF16 path on KIVI,
   `kivi_decode_calls=0`, `int8_leader_calls=0`, `kivi_num_splits` not applied,
   dispatch counts contradict requested mode.
5. Top-K selection changed by quantization noise despite small K/V payload saving;
   boundary `m < δ_j-δ_i` / `m < 2ε`, output error + retrieval loss; K8V4 better than
   K4V4 cannot be inferred.
6. Split-K `R` increases workspace + reduction traffic without reducing serial scan;
   accumulation numeric drift; `R=1` lower resource but slower; `R` does not offset
   KIVI quantization error or selection changes.
7. Quality passes point ΔNLL but bootstrap CI upper fails `.03`, retrieval drop >
   `2.0 pp`, one hard book fails, PPL etc. fails; K/C allocator optimizing only
   proxy output error doesn't imply formal quality + speed + VRAM Pareto point.
8. Calibration used dev/test/sealed test, other corpus, post-hoc book removal,
   hardcoded model-specific K/C or layer ids, ignored actual per-layer K/C + C sharing,
   cross-layer effects, measured-latency + memory constraints, or claimed
   unconditional global optimality.  Verified P1 greedy counterexample applies.
9. **Correctness negative:** any CPU/synthetic condition not measured on real GPU;
   any historical speedup not matching current `R`, `K/C`, `S`, KIVI mode, INT8,
   hardware, graph, warmup, repeats, generated tokens, model, scope, quality +
   memory conditions.
10. **Simple-regression negative:** accidentally converting QAT-unquantized BF16
    checkpoint into Q4_0, KIVI K8V4 confusion with real Q4_0 Backbone, D512 /
    Gemma4Unified / KV sharing assumption, frozen-Backbone violation.

## 8. Reproducibility

```bash
PYTHONPATH=src pytest -q tests/test_kivi_cost_model.py tests/test_auto_budget_calibrator.py \
  tests/test_hybrid_kivi_cache.py tests/test_kivi_static_graph.py
python -m hhsa.eval.p1_auto_budget_calibrate ...  # only if measured train_corpus_v2 curves + approval
```

`estimate_layer_decode_cost(scenario,CostConfig(...))`, `break_even_context_len(...)`,
`roofline_speedup_vs_dense(...)`, `check_against_historical(...)`.  `scenario` values
include `dense_bf16`, `hhsa_bf16`, `hhsa_kivi_k8v4`, `hhsa_kivi_k4v4`,
`hhsa_kivi_k8v4_int8`, `hhsa_kivi_k4v4_int8`, `hhsa_kivi_k8v4_int8_adaptive`,
`hhsa_kivi_k4v4_int8_adaptive`.  Outputs always `measured=false` from estimator;
measured comparison uses caller provenance + verified raw artifacts.  Run
`run_speed_measurement_for_arm(... kv_mode=kivi_k8v4|kivi_k4v4, kivi... )` names in
repo are `kv_mode`, `kivi_num_splits`, `use_int8_indexer`, `budget_policy_json`,
`kivi_num_splits` harness + `memory_breakdown`, `runtime_audit`,
`zero_bf16_dual_retention`.  CLI `kv_mode` name `--kv-mode`, KIVI splits
`--kivi-num-splits`, INT8 `--use-int8-indexer`, policy `--budget-policy-json`;
`--kv-mode` value `kivi_k8v4` (not `k8v4`); KIVI `K8V4` describes cache not CLI
mode.  No test requires GPU to verify formula arithmetic; real output checks require
approved Compute.
