# Pre-registration: P0 → P1 → P2 → P3 + conditional Phase 10A (2026-12-21)

**Status: pre-registration only. No GPU/Compute/VM launch; no stage has run under this document;
no real-model result is implied. No historical protocol/result is changed.** Freeze this file +
its SHA-256 + repo commit + checkpoint SHA + corpus SHA + pinned revisions + commands + runtime
image + exact K/C + runner config **before** any approved GPU experiment. Deviations require a
new run directory + appended amendment **before results are inspected**, never post-hoc threshold,
book, candidate, layer, or hypothesis exclusion. Existing valid results may be reused only with
matching fingerprint, checkpoint, data, config, source, hardware protocol, run + SHA evidence.
Unfinished/interrupted outputs are retained; no output artifact or historical log is overwritten.

**Session rule update:** current scope no new GPU; prior original +$100 session budgets are not
authorization. Any paid Compute requires explicit current user approval + stage budget + reserve
+ live billing verification. **Current no-new-Compute session observed spend = $0.** AI-model
spend separate. Live remaining balance checked at run start + each stage; if unavailable **halt
paid execution**; no real-money charges; no automatic purchases; no paid retry. Spend caps:
`session_compute_cap_usd`, `session_spend_cap_usd`, `cost_ceiling_usd`,
`approved_cost_ceiling_usd`, `minimum_reserve_usd`; include VM + GPU + model + subagents +
Council + in-flight + unreflected charges in actual report. Budget gates evaluated by caller +
runner `spend_probe`, `remaining_balance_probe`, `observed_spend_usd`, not inferred.

## Shared frozen protocol

- **Backbone completely frozen**; no Backbone training, checkpoint mutation, teacher retraining,
  QAT changes, quantization conversion, calibration on dev/test, test peeking. No real **Q4_0**
  claim from `QAT q4_0-unquantized` BF16 artifacts. KIVI K8V4 = Main KV key8/value4;
  K4V4=key4/value4; `K8V4` not `Q4_0`. INT8 Indexer Exact separate; BF16 KIVI dual retention
  forbidden; `zero_bf16_dual_retention=true`; `silent_fallbacks=0`; no silent fallback; GDN +
  sliding + sink/residual + Indexer + Split-K + CUDA Graph memory retained separately.
- **Same checkpoint + revision + SHA**, tokenizer + revision, model adapter, `scaling`, D512,
  Proportional RoPE, KV sharing, dtype BF16 native + KIVI mode, context length, prompts,
  documents, generated tokens, K/C per arbitrary layer, `C` per leader, `K_total`, rerank
  followers, `leader_rel_dist_clamp`, `kivi_num_splits`, `bf16_num_splits`, `use_int8_indexer`,
  `budget_policy`, `kv_mode`, `block_size`, `num_q_heads`, `head_dim`, cache len, `max_pos`,
  `scaling`, `C`, `K`, `L`, `R`, `D`, `S`, `B`, Full-Model CUDA Graph + capture/replay,
  warmup `3`, `gen_tokens=128`, `repeats=5`, `speed_gen_tokens=128`, `speed_repeats=5`,
  prefill/`TTFT`, `TPOT`, `prefill_ms`, `tpot_ms`, `tokens_per_sec`, `E2E`, `e2e_ms_median`,
  `e2e_ms`, `TTFT`, `prefill`, `tpot`, `e2e`, `memory`, `splitk`, `int8`, `kivi`, `kv`,
  `cache`, `vram`, `reserved`, `workspace`, `graph`, `audit`, `fallback`, `runtime`, `sha`.
- **Quality**: paired per-document **ΔNLL per token**, `ΔNLL`, perplexity `PPL`, per-book
  bootstrap 95% CI, `Bootstrap_95`, retrieval (`Needle`) accuracy + absolute retrieval drop pp,
  per-layer **Attention Output Relative L2** `output_rel_l2`, original calibration metric,
  `ΔNLL` / `PPL` / retrieval / speed + memory **Pareto frontier**, historical baselines.
  `ParetoPoint.measured`, `latency_measured`, `memory_measured`, `latency_source`, `memory_source`
  honest; theoretical estimates `measured=false`, `analytical_estimate_not_measured`, never
  relabelled measured. No synthetic test claimed real-model quality.
- **Formal unchanged thresholds** for strict evaluation:
  - `max_paired_delta_nll_nats_per_token = 0.03`;
  - `max_paired_bootstrap_ci95_upper_nats_per_token = 0.03`;
  - `max_retrieval_absolute_drop_pp = 2.0`;
  - `ΔNLL <= +0.03`, Bootstrap 95% CI upper `<= +0.03`, Needle retrieval drop `<=2.0 pp`;
  - Dense non-inferiority + faster-than-Dense + minimum measured `TPOT`, + major KV +
    **total peak VRAM** reduction + Frozen + stable Full-Model CUDA Graph simultaneously;
  - Primary P1 objective Attention Output Relative L2; `train_corpus_v2`, no dev/sealed test;
  - P2 quality targets **minimum mean K** meeting quality + **minimum measured TPOT**, without
    relaxing unchanged ΔNLL/CI/retrieval; keep hard documents; no post-hoc exclusions; report
    screening PASS separately from strict PASS; preserve negative + failed runs.
- **Conditional P3 extra targets** `KIVI K8V4 + K4V4 if needed`, INT8 Indexer Exact,
  Split-K `R∈{4,8,16,32}` plus sensible GPU/K/D tuned `R`, Split-K4/8/16/32 sweep, `R*`;
  `KIVI K8V4 + Split-K + INT8 + Adaptive K/C + Selective Re-rank + Full-Model CUDA Graph +
  Static Cache + frozen backbone` one unified configuration.
- **Memory accounting** per layer + total: Main KV `kv_cache_bytes`, `kv_cache_mib`,
  `main_kv_cache_bytes`, `quant_metadata_bytes`, `kivi_quant_metadata`, `reserved_metadata`,
  `reserved_payload`, `reserved_sink_ring`, `sink_residual`, `kivi_sink_residual`,
  `bf16_reserved_kv_bytes`, `bf16_active_kv_bytes`, `kivi`, KIVI cache, `indexer_cache_bytes`,
  `indexer_cache_mib`, `indexer_int8_cache_bytes`, `indexer_bf16_cache_bytes`, `int8_cache_bytes`,
  `kivi_splitk_workspace_bytes`, `splitk_workspace_bytes`, `bf16_splitk_workspace_bytes`,
  `split_k_workspace_bytes`, `kivi_splitk`, `splitk`, `cuda_graph_mem_delta_mib`, `cuda_graph`,
  `cuda_graph_bytes`, `peak_vram_mib`, `peak_vram_reserved_mib`, `peak_allocated`, `peak_reserved`,
  `Peak Allocated/Reserved VRAM`, `memory_breakdown`, `memory_bytes`, `GDN`, `SWA`, `GDN_state`,
  `gdn_state_bytes`, `sink`, `residual`, `metadata`, `workspace`, `Indexer`, `KV`, `kv_cache`,
  `mem`, `memory`, `cache`, `reserved`, `allocated`, `vram`, `dispatch`, `counts`, `audit`.
- **No silent fallback**: assert requested INT8 not `bf16_leader_calls`, KIVI
  `kivi_decode_calls`, `int8_leader_calls`, KIVI mode, Split-K `kivi_num_splits` applied,
  selected layer ids, `rerank`, `leader`, `follower`, `applied_token_budget_per_layer`,
  `applied_candidate_budget_per_leader`, `mean_token_budget`, `cache_dtype`, `graph_replay`,
  `capture`, `replay`, `audit`, `runtime`, `silent`, `fallback`, `dispatch`. Dispatch counts
  must match requested run; graph capture + replay count; restored checkpoint + cache + backend
  state; no test-data logs rewritten; no check a weakened because output inconvenient.

## P0 — existing checkpoint + tests + runtime audit

**Hypothesis:** current implemented P0/P3 runtime changes preserve native BF16 behavior and
correctly fire applied K/C, INT8, KIVI, Split-K, re-ranking, cache dtype, graph, memory + no
fallback without silent drops; current P0 historical `arm5==arm7` erratum remains accurate;
P0 source test + historical results aren't rewritten.

**Required preflight before paid work:** read `AGENTS.md`, `STATUS.md`, current diff + commit;
secret scan; checkpoint path + SHA-256 + `IndexerBank` architecture + checkpoint blocked full
attention + checkpoint `num_layers`, checkpoint `K/C`, pinned revision; `train_corpus_v2`,
`eval_corpus` `pg19_long_v1` **dev only** + SHA; no `sealed test`, `eval_corpus_v1 test`,
recall F1/F2; recover required artifacts + verify SHA; disk + RAM + VRAM; CPU + tiny real
checks + pure tests; exact environment image + pinned torch/triton/transformers + `fla` +
CUDA; **full repo test suite passes + short verification run**; shortest smoke of full setup
check loss? P0 doesn't train; synthetic shortest P0 smoke + actual short run. Check checkpoint
save/resume if training proposed, not P0. No GPU time before code ready. No test itself looks
wrong silently; correct openly + reason or ask owner if requirement change.

**Commands** for approved run constructed separately; **not launched**:
`python -m pytest -q tests`; `python -m pytest -q tests/test_p0_runtime_audit_and_int8_kivi.py
tests/test_p8b_formal_gate.py tests/test_p8b_16k_32k_ablation.py
tests/test_hybrid_kivi_cache.py tests/test_kivi_static_graph.py tests/test_gemma4_unified_adapter.py`
then short real P0 `runtime_audit`, `memory_breakdown`, `zero_bf16_dual_retention`.

**Stop:** full tests or short verification fail; checkpoint SHA or data SHA mismatch; silent
fallback; intended feature not dispatched; BF16 KIVI retention; cache graph mismatch; runtime
audit contradictory; no VM spend while fixing code; no test reduction.

## P1 — model-agnostic automated layer-wise K/C calibration

**Primary method + signal:** `Attention Output Relative L2` `output_rel_l2`, discrete
marginal-gain + greedy baseline; **not hardcoded Qwen / Gemma layer ids**; model actual layer
ids + full-attention + leader/follower + rerank + `follower_to_leader`; K per layer + C per
leader; total K budget + optional C + measured latency + memory; K/C vs output error per layer;
`K` + `C`; `K/C` `K_total`, `mean_k`, `minimum K`, `minimum TPOT`; marginal quality per K/latency;
quality/latency/memory Pareto. **Conditions + verified counterexample:** greedy not globally
optimal for nonconvex + coupled + C + leader/follower + cross-layer; exact references exhaustive
+ dynamic programming + integer MILP for restricted separable K; exhaustive joint K/C restricted;
**no claim current shared Leader/Follower K+C + cross-layer + latency + memory joint global
optimization**. Latency absent = estimated/unmeasured, not measured. Manual Adaptive Uniform
baselines preserved. 
**Candidate signals** AMR, Attention Entropy, KL, Value-Aware Output Error,
Leader/Follower sharing candidate drop, Cross-layer error propagation, marginal per K,
marginal per latency; `arm8a` + `arm8c`, independent check. 
**Candidate signal ranking** only with empirical output-error + downstream NLL/retrieval +
speed + memory checks; no overfitting. No scoring fabrication.

**Data:** **`train_corpus_v2`, only** calibration source `calibration_source=train_corpus_v2`,
split `train`; canonical doc `total_docs=1215`, `total_tokens=16479215`, recovered `train.jsonl`
SHA `de6f2103…`, `train_dataset_sha=80af45e0…`, tokenizer pinned + revision; verify hash.
Reject dev/test/sealed/eval/other corpus + train_corpus_v1 + pg19 + recall; no calibration on
dev/test; final eval held out. `p1_auto_budget_calibrate` accepts measured curves only; **not
claim curves already measured**. Curve collection itself restricted `train_corpus_v2`, fixed
K/C grids + C grids per actual layer; `K`,`C`,`K_total`, eval-span + calibration samples + K/C
candidate grids + source fingerprint + no test peeking; `train_corpus_v2` content inspected
only as calibration source. `sample`/`hard documents` no exclusion. 

**Ablation** `fair_ablation_protocol`: same checkpoint + corpus + K/C + S + evaluation +
retrieval + speed + memory + warmup + repeats + `gen_tokens=128` + `repeats=5` + Dense + 
Frozen + graph + hardware + budget. `Uniform` + `Manual Adaptive` + `Auto output_rel_l2` +
optional other P1 signals + `Auto + KIVI` P3; per-arm fresh cache + backend reset; no cross-arm
output contamination; `resume` verified artifacts; no duplicate run. **Success**: measured
Auto output error + formal strict + speed + memory vs Uniform + Manual + baselines + no 
regressions per unchanged criteria; otherwise report negative. **Stop**: source violation,
curve mismatch, missing measured curve when measured latency claimed, budget over, test failure;
no hardcoded per-model constants; no test-only output fitting; no dev/test calibration.

## P2 — Arm8a + Arm8c Uniform / Manual / Auto Adaptive 6-way + KIVI separate

**P2 exact six-way matrix per model + length + same budget + policy `K_total`, `mean_k`, `K/C`**:
1. `Arm8a + Uniform`
2. `Arm8a + Manual Adaptive`
3. `Arm8a + Auto Adaptive` (`Auto output_rel_l2`, K/C generated only train)
4. `Arm8c + Uniform`
5. `Arm8c + Manual Adaptive`
6. `Arm8c + Auto Adaptive`.
P1 signal ablations are extra, not substitutes. `Arm8a`, `Arm8c`, output-distill `arm8c`,
checkpoint separate + verified; same `K_total`, evaluation + quality + speed + memory + K/C per
layer + KIVI `off` + INT8 `off` + Dense BF16 baseline. `K` + `C`. No best post-hoc selection
without pre-registered criteria; report **minimum mean K** meeting quality + **minimum measured
TPOT** + simultaneous candidates + Pareto + failed arms. `manual`, `uniform`, `auto`, `K/C`,
`K_total`. Existing historical not counted as current reproduction unless exact fingerprint.

**Length protocol**:
- **64K** `length=65536`, `n_books=9`, `retrieval_trials=15`, strict paired NLL + bootstrap
  `n_resamples`, `bootstrap seed`, `nll_eval_tokens`, `eval span`, Needle + hard books + Dense
  + `max_wall`, no post-hoc removal. Report existing baselines + `Dense`, `HHSA`, `KIVI`.
- **128K** `length=131072`, `max_pos`, legacy **4-book `001–004`, 32 eval tokens**, Needle15
  continuity AND pre-registered **expanded 8-book `001–008`, 64 eval tokens**, Needle15 formal
  Gate 8B-L5; book eligibility `>=131072 + eval span`, verified; not `000`; no test peeking;
  no excluded hard books. Both legacy + expanded. `Pg19_long_v1/dev` only + verified SHA;
  no `sealed_test`. Longer eval span/additional nonoverlapping **dev** documents allowed only
  pre-registered, no post-hoc sample expansion after seeing results. Known current only legacy
  4-book historical; expanded not current result.
- `Arm8a` 64K Strict historical `meanK=10240`, arm8a+Adaptive etc. `K/C`. Baselines preserved.

**Success**: 64K Strict remains/maintains + TPOT <=Dense + major KV + total VRAM + minimum K;
128K Strict passes + Dense-faster + KV/VRAM + minimum K + retrieval; `TPOT`, `prefill`, `TTFT`,
`E2E`, `tokens_per_sec`, `PPL`, `NLL`, CI, memory + quality not trade unreported. **Stop** no
silent test relaxing; no exclusion; no matching historical relabel; no Dense slowdown hidden;
no failure in one length hidden by other.

## P3 — KIVI K8V4 + K4V4 + Split-K + INT8 full integration staged A–G

**Hypothesis** one unified arbitrary-layer-adaptive K/C + Selective Re-rank + INT8 Indexer
Exact + KIVI + optimized Split-K + Static Cache + Full-Model CUDA Graph + Frozen Backbone can
simultaneously satisfy quality + Dense-faster + KV reduction + total VRAM + stable replay.
**Conditions + falsification** listed P2 + KIVI output-error + top-K + Split-K + memory Roofline
analysis + verified counterexamples; any individual reduction not total. No claim implemented
tests = measured. `K8V4`, `K4V4`, `KIVI_K8V4`, `kivi_k8v4`, `kivi_k4v4`, `kivi`.

**Staged A–G identical everything except named addition**:
- **A** Dense BF16 native StaticCache + Full-Model CUDA Graph if supported + same conditions
- **B** HHSA BF16 + Split-K + `bf16_num_splits`
- **C** B + Adaptive K/C per arbitrary layer + C sharing + auto policy + optional `marginal`
- **D** C + INT8 Indexer Exact + INT8 K/Q + scale + no BF16 Indexer silent fallback
- **E** C + KIVI K8V4 + `kivi_num_splits` + no BF16 KIVI dual retention + KIVI metadata +
  sink/residual + splitK + KV + GDN + graph memory; `C` no INT8 unless F
- **F** C + INT8 Indexer + KIVI K8V4 + all
- **G** K4V4 if needed + all (K8V4 vs K4V4 `key_bits`, `value_bits`, output error + speed +
  memory + quality tradeoff; K8V4 first)
- `SplitK R∈{4,8,16,32}` `num_splits` sweep `kivi_num_splits`, `bf16_num_splits`, `R*`;
  `num_splits` doesn't change K/C; `Split-K` numeric reduction error + `partial_acc`, `m`, `l`
  + output; `SplitK` workspace `W(R)=4 Hq R(D+2)` + reduce read/write; `R=1` baseline.
- `INT8`, `KIVI`, `K8V4`, `K4V4`, `K8V4K4V4`, `SplitK`, `FullKV`, `DualRetention`, `Metadata`,
  `Workspace`, `Graph`, `Capture`, `Replay`, `CUDA`, `Triton`, `Static`, `Cache`, `R`, `K`, `C`.

**Formal speed protocol** `gen_tokens>=128`, `repeats>=5`, `gen_tokens=128`, `repeats=5`,
warmup `3`, sufficient prefill + decode + `TTFT`, `TPOT`, `prefill`, `E2E`, `e2e`, `tokens/s`,
`tokens_per_sec`, `E2E_ms`, `prefill_ms`, `tpot_ms`, `e2e_ms`, `Prefill`, `Decode`, 
`memory`, `peak`, `reserved`, `KV`, `Indexer`, `Metadata`, `SplitK`, `Graph`, `VRAM`.
Prefill separately; TPOT prefill excludes capture + warmup; TPOT `tpot_ms`, `TPOT`, 
`Dense TPOT`, `Dense_prefill`, `Dense_E2E`, `e2e_ms_median`; `TTFT` + `prefill`; 
`tpot` `e2e` `tokens_per_sec`. CUDA Graph warmup + capture excluded + reported separately
`capture_ms`, `cuda_graph_mem_delta_mib`, `graph_replay_count`, `graph_capture`, `graph_audit`;
no capture amortization silently included. `TTFT`, `E2E`, `gen`, `repeats`, `repeat`, 
`warmup`, `cache`, `cold`, `warm`, `median`, `p95`, `std`, `CI`. No speed claim if warmup
or repeats shortened + failure; no post-hoc fastest-run filtering; `silent_fallbacks` hard fail.

**Memory protocol** `memory_breakdown`, `memory_bytes`, `kv_cache`, `kv_cache_bytes`,
`kv_cache_mib`, `main_kv_cache_bytes`, `quant_metadata_bytes`, `kivi_quant`, `kivi_metadata`,
`kivi_payload`, `kivi`, `sink`, `residual`, `ring`, `recent`, `sink_residual`, `gdn`, `GDN`,
`swa`, `SWA`, `sliding`, `indexer`, `int8`, `scale`, `zero_point`, `k_scale`, `q_scale`, 
`v_scale`, `k_zero`, `v_zero`, `kq`, `vq`, `kq_s`, `kq_z`, `vq_s`, `vq_z`, `splitk`, `m`, `l`,
`partial`, `workspace`, `cuda_graph`, `peak`, `allocated`, `reserved`, `peak_vram_mib`, 
`peak_vram_reserved_mib`, `mem`, `memory`, `cache`, `vram`, `bytes`, `dispatch`, `audit`; 
compare reserved + active + peak allocated + reserved + cache component + CUDA Graph component;
explicitly verify **zero uncompressed BF16 KV dual retention** `keys is None`, `values is None`,
`no BF16 keys/values`, `KIVI` no retained full BF16 K/V; `uncompressed BF16 KV dual retention`
not satisfied by claiming `live_bytes` lower. `bf16_reserved_kv_bytes` + `bf16_active_kv_bytes`
are **counterfactual uncompressed-equivalent byte fields**, not actual BF16 buffers; do not
require them to equal zero. No claim GDN removed. Report `Dense` + HHSA KV + total `VRAM`, `KV -X%`,
`VRAM -X%`, `K/C`, `S`, `L`, `SplitK`, `R`, `KIVI`, `INT8`, `QAT`. 

**Quality + speed + memory + CUDA + strict + Frozen**. **Stop** any failed condition; 
no silent removal; no speed-only result; no only-cache result; no quality-only result; no 
total VRAM hide; no test data read; no historical result change. `K8V4` + `K4V4` only proceed
if safeguards already verified. Formal staged A–G runs only approved GPU after P0 P1 P2 + 
pre-registration + checkpoint + data + tests + budget + dry-run + mock failure. P3 output 
artifacts saved raw + summary + logs + per-arm + per-layer + book + trial + `memory`, `runtime`,
`audit`, `silent`, `fallback`, `config`, `fingerprint`, `sha`, `revision`, `checkpoint`, 
`env`, `hardware`, `time`, `failure`, `error`, `negative`. 

## Conditional Phase 10A Gemma 4 E2B → 12B QAT (no current run)

**Only if** current P0/P1/P2/P3 verified + budget comfortably inside current Compute cap +
additional **explicit budget approval** + separate frozen protocol. `Gemma4Unified` `D512`
`shared raw projection`, `attention_k_eq_v`, K/V `k_norm`, `v_norm`, `k_eq_v`, `v_proj`, 
Proportional RoPE, `scaling=1`, KV sharing. 
**E2B pinned QAT-unquantized** `google/gemma-4-E2B-it-qat-q4_0-unquantized` @ `6befbaca…`;
`attention_k_eq_v=false`, `num_kv_shared_layers=20`, `num_hidden_layers=35`, `full_attention`
`[4,9,14,19,24,29,34]`, `num_attention_heads=8`, `num_key_value_heads=1`, `global_head_dim=512`,
`max_pos=131072`, `model_type=gemma4`. 
**12B pinned QAT-unquantized** `google/gemma-4-12B-it-qat-q4_0-unquantized` @ `b6ed8627…`;
`gemma4_unified`, `gemma4_unified_text`, 48L, `[5,11,17,23,29,35,41,47]`, `Hq16`, `Hkv1`,
`num_key_value_heads=8` sliding + `num_global_key_value_heads=1` full, `num_kv_shared=0`, 
`attention_k_eq_v=true`, `D=512`, `max_pos=262144`, `model_type`, `QAT`, **not real Q4_0**. 
Freeze `QAT unquantized BF16 vs real low-bit Q4_0` + `QAT provenance vs runtime`. **12B large,
256K full distillation, 26B A4B, real Q4_0, real weights, actual Q4_0, multimodal formal** 
all require separate decision; no scope creep. 
P4 test exact Dense match + all-candidate + no quant + D512 + shared raw P + K/V norm + 
Proportional RoPE + KV sharing + `scaling=1` + E2B/12B contrast + `Gemma4Unified` + QAT 
distinction. Formal E2B smoke only after approval; proposed small conditional E2B test not run.
No full Gemma4Unified KIVI + CUDA + Full Model + real weight inference claimed. 

## `StagedRunner` P0→P1→P2→P3 requirements + mechanics

- **Integrated runner** `src/hhsa/eval/staged_runner.py`, topologically ordered `Stage`
  `P0`,`P1`,`P2`,`P3`; caller injects correctly constructed **actual full** commands + output
  artifacts + working directory + checkpoint + corpus + policy. Dry-run `runner.run(dry_run=True)`
  / CLI `python -m hhsa.eval.staged_runner --stages-json ... --run-dir ...`.
  `build_phase10a_stages` absent rather than pretending incomplete command templates. 
  CPU dry-run + mocks + adversarial checks test P0-P3 runner mechanics only, **not actual
  P1 calibration, P2 evaluation, P3 integration commands**. 
- **Stage `depends_on`, duplicate run prevention, `run_id`, `run_fingerprint`** + stage
  fingerprint incl command, artifacts, dependency, timeout, cost, metadata; `fingerprint_config`
  checkpoint + data + model + protocol + K/C + source + hardware + runtime + git commit + 
  splitk + `R` + INT8 + KIVI + `kv_mode` + `budget_policy` + `context`. Required config
  mismatch => new run dir; no `run_id` duplicate. 
- **Resume checkpoint** runner `stages`, per-stage `status`, `attempts`, `stage_fingerprint`, 
  `artifacts` name/path/sha256/bytes, `completed`, `failed`, `current`, `error`, `started`, 
  `completed_at`, `failed_at`; atomic runner state; verified completed stages skipped only if
  artifacts + bytes + SHA + fingerprint match; `resume`, no `overwrite`, `no-delete`, output
  name collision fail; partial failed outputs preserved + inspected before retry; failed output
  retry cannot blindly overwrite; `resume=false` doesn't erase; `runner_state`, `events`. 
- **Artifact preservation** `artifacts/`, `logs`, `runs`, raw JSON + summary + checkpoint + 
  figure + table + report; every required output saved + SHA + size + source + config + 
  run fingerprint + commit + revision + checkpoint + data + hardware; outputs copied to durable
  storage + verify arrival + SHA **before** VM teardown; outputs must include checkpoint copy
  if checkpoint generated; no deletion prior artifacts; `log` uniquely created per attempt; no
  `checkpoint`, `run`, `artifact`, `file`, `dir`, `output`, `result`, `report`, `log`, `plot`, 
  `figure`, `table`, `manifest`, `ledger`, `summary`, `raw`, `checkpoint`, `model`, `data`.
- **Timeout** per-stage `timeout_s`, `global_timeout_s`, max wall `max_wall_s`, kill subprocess
  on timeout, teardown in `finally`; no next stage after timeout/failure; per-stage/global 
  deadlines + time checks; no idle GPU; `no silent retry`. **Failure** stops downstream; 
  output `failed_stage`, `error`, `attempts`, `events`; no automatic paid retry; preserve 
  failed logs + outputs + negative results; report `resume`, inspect, correct pre-GPU only 
  off-GPU; don't burn GPU on code fix + retest cycle. 
- **Cost** stage `estimated_cost_usd`; sum estimated + observed + current spend + in-flight + 
  unreflected <= `cost_ceiling_usd` + `session_compute_cap_usd`; `approved_cost_ceiling_usd`;
  stop at staged guardrails; `budget_usd`, `cost_limit_usd`, `hard_spend_cap`, `no real money`;
  `minimum_reserve_usd`; `remaining_balance_probe` + `spend_probe`; spend probe failure halt;
  `checkpoint`, `test`, `approval`, `pre_registration`. External `lor billing get`, `lor billing
  usage list`, `lor vm list`, `lor compute list`, `lor session usage`, per-model vs Compute 
  billing source checked where available; organization `Org COMPUTE`, `User ANY`, model usage 
  not conflated; no automatic purchase; no `real-money`; `Compute`, `GPU`, `VM`, `model`, 
  `subagent`, `Council`, `AI`, `USD`, `reserve`, `expiry`, `credit`, `balance`, `spent`, 
  `remaining`, `cost`, `price`, `budget`, `cap`, `limit`, `cumulative`. 
- **Teardown** `setup` returns resource only after resource acquisition; `teardown(resource,
  success,error)` always called once in `finally` if setup succeeded, success + all failures; 
  stop VM + all subagents + background + jobs + shells + screen + GPU instance + expired; no 
  auto-exit without preserved outputs; verify VM released `VM_STATE_DELETED`, no active VMs/jobs,
  no other people's work disturbed; `teardown_error` marks failed; no claim release without 
  verification; `resource`, `cleanup`, `release`, `stop`, `delete`, `terminate`, `kill`, 
  `shutdown`, `release`, `released`. 

## GPU cost scenarios + stop conditions (information only; no approval/spend)

Separate re-check actual **User ANY + Org COMPUTE billing rules + whether charges can offset
each other; User ANY + Org COMPUTE not assumed interchangeable**; **H100 actual current rate**
unknown; last repo plan cited H100 80GB `$4.99/hr`, not verified current cloud price.  GPU
image `docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel`, H100 80GB, pinned env, 
checkpoint + corpus transfer + output transfer + reserve. **Full tests + P0 short + short small
full-setup verification before scaling**; P0→P1→P2→P3 sequential not parallel on one GPU; no 
large sweep before short full run. Conditions P4 separate. 
Detailed **10 / 20 / 40 / 60 USD plans** in `docs/gpu_experiment_plans_20261221.md`, clearly
**scenarios not approvals or claims**, with checkpoints, reserve `R`, `+$5 Compute observed
session baseline`, current approval requirements, expected outcomes + stop. No **Compute spend** 
in current session; no actual measured speedup + saving inferred. 
Stop at 80/90% original +$100 if applicable, **current +$5 cumulative**, explicit current 
session `+$5`, user provided `+$50 AI`, `~$36 remaining AI`, observed `~$13.84`, `+$100`, 
`+$80`, `+$90`, `+$500`, min reserve `$350`, no spend if tracking fails; current research 
stricter cap overrides older. No exceed. `4-stage scenario caps include everything`. 

## Formal output + `Pareto` + historical reconciliation

Output raw per-arm per-length results + strict + screening + speed + VRAM + KV + `Indexer` + 
metadata + SplitK + CUDA + K/C + `S*`, `R*`, `K*`, `C*`, break-even + falsified hypotheses +
negative + failure + unknown + source. `S*` memory/context break-even not actual result. 
`Roofline` `measured=false` estimate vs measured runtime; `H100`, `GPU`, `Dense`, `HHSA`,
`KIVI`, `INT8`, `K8V4`, `K4V4`, `K8V8`, `SplitK`, `R`, `R*`, `K`, `C`, `S`, `D`, `D_idx`, 
`H_idx`, `Hq`, `Hkv`, `B`. `check_against_historical` compares caller-verified raw logs only; 
no unit invention + no hiding inconsistency. 
**Result artifact `artifact`, `pdf`, `markdown`, `json`, `csv`, `plot`, `figure`, `table`.**
No plot needed if no measured output. Summary `docs`, `STATUS`, `ledger`, `protocol`, `commit`, 
`push`, `git`, `repo`, `HEAD`, `remote`, `huggingface`, `artifacts`, `RumiaChannel`, 
`HHSA-Research`, `Rumia-Channel`, `HHSA`, `master`. Commit + push per logical change; 
pre-registration commit + pushed before paid GPU in original discipline. No result artifacts 
from this document. 
