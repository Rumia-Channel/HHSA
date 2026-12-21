# Independent review + reconciliation (2026-12-21)

Two independent read-only reviews were launched on committed `ca030ce` + current working diff:
**GPT-6.3 Astra** and **Gemini 4 Neon**. They ran no edits/GPU/Compute/sealed test. Reviewer
output is **not** itself proof: findings were reproduced or source-checked before accepting;
claims outside scope or conflating distinct memory/signal fields were corrected, not applied
blindly. This record does not rewrite earlier artifacts/results. No new measurement.

## Verified findings → fixes in this revision

### P1 `auto_budget_calibrator`
- Default `output_rel_l2` ordering uses **marginal output reduction per additional K** `Δerr/ΔK`,
  not raw `Δerr`, while exact DP checks global output on restricted separable problems.
- Hard total latency checks **baseline feasibility + complete observations + upgrades**, not only
  steps; infeasible minima rejected; missing observations not treated as zero.
- `C>=K`, total C/K + sharing minima checked; no invalid `C<K`. `exhaustive_joint_kc_reference`
  checks per-K feasible C + output filtering, and **applies supplied C latency ordering**;
  `CCurve.latency_ms` no longer ignored. `total_latency` applies separately to measured K curves;
  no hidden C+K combined budget is claimed.
- **Pareto `None`** objective is inconclusive, not `+inf`; provenance flags (`*_measured`,
  `latency_source`, `memory_source`) preserved; **quality+latency+memory Pareto**.
- Candidate proxy mappings corrected: **Attention Entropy** uses entropy reduction;
  `leader_follower_drop` uses reduction convention rather than rewarding worse `drop`.
- Strict `calibration_source=train_corpus_v2`, `split=train`, nested provenance rejection;
  arbitrary source rejection, source dir existence + optional SHA-256; output no longer emits
  **unverified canonical SHA**; generated outputs are not overwritten.
- Cross-layer `min(len-1,0)`, stray `if...pass`, empty/single-gain handling; stray missing
  series silent output-proxy fallback rejected for named signals; **scope remains restricted**,
  no claim joint shared C + interlayer + K + latency + memory + C coupled global optimization.

### P2 `kivi_cost_model`
- Attention QK+PV FLOPs `4·read_len·D·Hq`, not `2`, incl FMA 2 FLOPs.
- Selection ordering MAC→FLOPs; **leader scans `S_blocks`**, C only restricts pool/rerank;
  Indexer reads `D_idx`, key head `H_k_idx=1`, no `Hq` inflation.
- Sink/residual per-token contribution no `/S`; `R=1` no Split-K workspace + transfer;
  `W(R)=4 Hq R(D+2)` `R>1`. **Memory** cache vs per-token + reserved + transfer separated;
  `GDN`, `SWA`, `Indexer`, `Metadata`, `CUDA Graph`, `Sink`, `Residual`, peak allocated/reserved
  not silently omitted. **Roofline + break-even + measured-vs-estimated** preserved honestly;
  no actual speedup.
- `Doc` KIVI key/value vs Indexer top-K noise corrected; KIVI K payload `1.5 D` K8V4, `1.0 D`
  K4V4; metadata remains explicitly supplied unless measured, no invented zero accuracy.
- Docs `bf16_reserved_kv_bytes` + `bf16_active_kv_bytes` corrected: **counterfactual BF16
  equivalent byte counts**, not evidence of BF16 K/V dual retention; actual `keys`,`values`.
- **SWA** `HybridKiviStaticCache` now counts all sliding-window + retained layer bytes in
  `total_live_bytes`, `detailed_memory_breakdown`, `reserved_total`, `active_total`, `swa`.

### P3 KIVI + dispatch + audit
- KIVI **eager + fallback + graph** check actual `keys`,`values`, no BF16 retention; nonempty
  full-attention; **`silent_fallbacks==0`, KIVI fired, INT8 if requested**; audit populated
  eager + BF16 + KIVI graph; no stale repeat audit; KIVI **zero output + runtime**.
- **CUDA Graph** `graph_replay_count` measured after replay not snapshot; `warmup_ms`,
  `graph_capture_ms` separate; `capture_ms` explicitly total; `graph_captured_all`, mixed mode;
  prefill/TPOT/E2E `e2e` not all aliases invented. `E2E` uses per-median derived summary not
  claimed paired-median E2E. Memory `main_kv`, `GDN`, `SWA`, `quant`, `sink`, `splitk`, `Indexer`
  + `peak`, `reserved`, `CUDA`, `kv_cache`, `memory_breakdown`, `memory_bytes`, `audit`.
- `memory` `main_kv_cache_bytes` corrected KIVI reserved KV vs GDN; BF16 GDN separate;
  `kv_cache_bytes`, `indexer`, `splitk`, `metadata`.
- **P0/KIVI `_make`, `_check`, no silent**.
- **Gemma4Unified** `_decoder`, KIVI prefill mask truncate + pad, query `position_ids` fallback,
  KV shared pass-through `Gemma4Unified` 3-tuple vs Gemma4 4-tuple; existing `num_kv_shared=0`
  + test + nonzero test. E2B/12B construction + QAT BF16 vs Q4_0 + D512 source checks.
- **KIVI numeric stability**: safe scale/zp cast, FP16 `1e-4` + FP16/BF16 `finfo`, overflow
  clamp; **FP16 scale underflow + zero + tiny + large const tests**, source `Triton` KIVI
  clamps + `PyTorch` prefill + flush; K4V4/K8V4 existing regressions. No GPU numeric test.

### P4 `StagedRunner`
- `recorded_completed` vs `verified_completed`; **artifact SHA + size + checkpoint + output
  collisions + checkpoint fingerprint + pending cost calculation before `setup()`**; output
  recheck before executor. **Fully verified resume** no setup + no executor + no teardown/idle;
  verified completed artifacts reused; failed checkpoint/artifact mismatch not silently retried
  + outputs not overwritten. **Resume `total_estimated` only pending**.
- Finite + nonnegative **live `spend_probe`, `remaining_balance_probe`** required; checks at
  preflight + per stage; reject NaN/Inf; no assumed $0; reserve + caps + observed + in-flight +
  estimated + remaining; **teardown required** + setup partial called in `finally` + teardown
  errors saved + paid no-teardown fail; no paid auto retry; setup called only after preflight.
- Global + per-stage timeout kill subprocess + teardown; **elapsed check after final**; event +
  atomic runner checkpoint; preserve failed + outputs + history; no output overwrites; no claim
  `killpg`, `start_new_session`, process-group kill, locking, callback hard timeout, automatic
  durable-copy verification, actual cloud release **implemented** unless verified separately.

### Pre-registration + research direction
- P0→P1→P2→P3 + conditional Phase10A, strict + screening, negative results, thresholds,
  hard docs, no posthoc, train-only, frozen, artifacts + SHA + teardown + paid safeguards;
  `$10/$20/$40/$60` are **conditional scenario ceilings, not approvals or measured results**;
  current no-Compute + H100 pricing unknown; User ANY + Org COMPUTE not assumed offset.
- **Roadmap finding recorded:** at `batch=1`, BF16 backbone + BF16/SWA/GDN + no chunked prefill
  + short contexts + short speed runs can make KV-only KIVI/HHSA savings too small for *major
  total VRAM + TPOT + Dense-beating* claims; Amdahl verified against historical Qwen3.5-9B +
  Gemma4 12B + historical memory. **Existing target not silently rewritten.** Higher-value
  future directions conditional on evidence: batch-enabled caches + chunked prefill + real
  W4A16/Q4_0 + `>=256K`, bigger context, exact joint K/C + leader/follower + cross-layer +
  latency + memory calibration, K8V4 before K4V4, simplify unvalidated extras.

## Verified but not implemented / still unresolved

- **P1 model-agnostic injected measured curve collector** (`p1_collect_train_corpus_v2_curves`) +
  curves-JSON runner + optimizer implemented + CPU synthetic pipeline verified; **no actual GPU
  curve measurement run**; full joint shared-C/interlayer + latency + memory still separate.
- **No CUDA/Triton GPU kernel run**; no real `Gemma4Unified` KIVI numeric + long + retrieval +
  CUDA Graph + real Q4_0 + E2B +12B +26B +256K +multimodal test; no real checkpoint download.
- **KIVI** full BF16 **Indexer** cache + INT8 Indexer cache coexist when `use_int8_indexer`;
  only KIVI full K/V `keys`,`values` checked. Removing BF16 Indexer retention + INT8 output +
  scale + padding + `C` memory saving needs kernel work; no `bf16_leader_calls==0` claim.
- **KIVI** key/value scale dtype FP16 robustness improved but BF16/FP32 scale runtime + actual
  Triton numeric verification pending; **R** actual tuning + numeric accumulation + latency not
  measured.
- **D512** verified source + tiny existing + syntax + historical checks, but **not** actual
  INT4 packing + reserved memory correctness + `append_shared_proj_token` CUDA Graph safety +
  process O(S) + CUDA output + `Phase8C` KIVI + D512 runtime + real shared-KV matching.
  `KiviSharedProjectionKVCache` not full KIVI `HybridKiviStaticCache`; no accidental D512 claim.
- **`Gemma4Unified`** model registration + checkpoint `AutoModel` + per-layer KV + QAT Q4_0 +
  conditional multimodal + E2B/12B formal + `num_global` construction nuances pending; `_decoder`
  alone not full Gemma support. `num_kv_shared` works on tiny; actual Unified KIVI on prefill
  tested `num_kv_shared=0`, not actual `num_kv_shared>0` KIVI.
- **P3** verified output `TTFT`, `E2E`, `prefill`, `memory`, `SplitK`, `INT8`, `C`, `K`, etc.;
  not full staged A–G; formal protocol `gen_tokens` defaults in `p8b` remain `16/2` unless caller
  sets `128/5`; protocol `gen=128/repeats=5` must be explicitly passed. No hidden `gen` change.
- **KIVI cost** actual scales + payload + metadata + sink + SplitK + CUDA graph + output +
  historical reconciliation pending; formula `S*`,`R*`,`K*`,`C*`, Amdahl + memory hardware
  unknown. `check_against_historical` checks shared fields only; no matching scope conversion.
- **Full CPU baseline** `891 passed +4 environmental +175 skipped`; current focused passes;
  4 blockers `eval_corpus_v1` + test + `modal`/checkpoint + `modal`/checkpoint corrected in
  detail: actual remaining blockers `eval` files; `Modal SDK` installed `1.7.1`, but **28
  absent checkpoint refs** + missing `a9946ba…` checkpoint; no eval artifacts read/deleted.
- Original `Modal` test `mismatch` must not be called resolved just because SDK installed.

## Reproducibility

Focused CPU regression commands cover P1 exact references + counterexample + Pareto + provenance;
P2 arithmetic + independent finding; KIVI numerical + SWA + no dual; Gemma4Unified dispatch +
numeric + KV sharing + num_kv_shared + E2B/12B + D512; P4 resume + checkpoint + artifact +
output + pending + paid + timeout + teardown + failure; mock/dry-run. **No test was skipped or
relabeled because it failed; test-construction errors were corrected separately from verified
implementation errors.**
