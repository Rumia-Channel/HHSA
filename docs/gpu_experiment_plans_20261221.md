# GPU experiment scenarios: $10 / $20 / $40 / $60 (not approved, not measured)

**No GPU has been started. No current-session Compute spend. No price, outcome, speedup, memory
saving, or quality result in these scenarios is verified.** They are conditional execution plans,
not claims. **Current no-new-GPU scope remains; explicit user approval + live balance + budget +
pre-registration SHA + checkpoint/data SHA + full tests + short verification + teardown are
required.** New spend in current session = **0 USD**. No real-money. No paid retry. No launch if
any condition in `docs/phase8b_p0_p4_protocol_20261221.md` fails. Strictly separate
**implemented / executed / verified / estimated / hypothesis / historical measured**.

## Costing basis (unknown actual rate)

- Candidate GPU **H100 80GB**, one VM, no other container; disk `512 GiB`, RAM `64 GiB`, CPU
  `8`; image `docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel`, pinned environment;
  pinned checkpoint + `train_corpus_v2` + dev + verified artifacts downloaded from
  `RumiaChannel/HHSA-Research`; checkpoint + data + source + output transfer time + reservation
  + setup + teardown included in wall time + cost envelope.
- **Last repository proposal cited `$4.99 USD/hr`, but current pricing is unknown.** Tables use
  scenario ceilings, not actual cost. If verified rate `h`, worst-case GPU hours `X/h`;
  at `$4.99`, `hours = X / 4.99`, **conditional**. Credits + cloud invoice + reserved minimums
  + disk + transfer + model + agent + subagent + Council + in-flight + unreflected charges
  require reconciliation. **Do not convert User ANY model credits to Compute unless verified.**
  **Reserve `minimum_reserve_usd`, `$350` original if applicable, current conditions rechecked.**
- **User ANY + Org COMPUTE** billing sources + rules + possible offsetting checked live;
  `lor billing get`, `lor billing usage`, `lor vm list`, `lor compute list`,
  `lor session usage`, per-model + Compute reporting where available. Current observed
  Compute `$84.10 Org COMPUTE`, User ANY `$447.64`; actual available balance recheck at run.
- **Current user session cap Compute +$5 observed; any scenario >$5 or previous session +$100
  scale requires explicit current approval.** `X=10/20/40/60` here are *scenario spend ceilings*,
  not current permission. **Stop at X**, not overshoot. Cost checks per stage + global + cloud
  hard-stop + reserve + live `spend_probe` + `remaining_balance_probe`; no spend tracking => halt.
  **No idle VM**: complete code + tests + verified artifacts + inputs first; stop VM immediately
  when waiting on coding/fix/review/upload/discussion; checkpoint outputs off VM + verify + 
  release + `VM_STATE_DELETED`. **No GPU test-and-fix loops**; all correctness + CPU tests + 
  dry-run + mocks + pre-registration + budget + approval before start. Preserve `logs`, `runs`, 
  `artifacts`, `results`, `checkpoint`, `figures`, `raw`, `metrics`, `audit`, `summary`. 
- **Shared evaluation protocol** references P0 full + short + checkpoint; P1 train-only; P2 
  64K +128K correct evaluation; P3 unchanged `ΔNLL +0.03`, `CI +0.03`, Needle retrieval 
  `2pp`, Dense + speed + memory + CUDA + strict criteria. Formal P2 `64K n_books9 15`; 
  128K legacy4 + expanded8 + hard books; P3 `gen128`, `repeats5`, `warmup3`, Full-Model Graph;
  no test peeking + no post-hoc exclusions + no shortening + no relaxation + no silent fallback. 
- **Conditional early stop + success + fallback** described per scenario. `X` scenario only if 
  previous gates passed; no scenario automatically runs next; no automatic retry. 

## Scenario `$10` — P0 + shortest real verification + conditional E2B smoke

**Ceiling** `X=10`; conditional GPU-hours `X/rate`, not measured. **Approval:** at least `$10`
incremental + reserve + live + CPU ready. **Goal** shortest real P0/P4 check, not research 
conclusion. 
**Required checkpoint** verified Qwen `arm8a` OR pinned E2B QAT-unquantized `6befbaca…`, 
checkpoint + revision + tokenizer + model SHA; Qwen checkpoint can run P0 separate; no HHSA 
checkpoint invention. 
**Preparation** `full CPU 891/4 environmental reconciliation`, P0 `106`, P1 `21`, P2 `7`, 
runner `9`, relevant `70` recorded current checks **not** substitutes; full tests rerun. 
**Phases**
1. **P0** actual runtime `kv`, K/C, INT8, KIVI K8V4 + SplitK `R=4/8/16/32` shortest shared 
   smoke; `kv_mode=kivi_k8v4`; `use_int8_indexer`; verify `K`, `C`, `silent=0`; 
   `memory`, `runtime`, `cache`, `graph`, `keys/values`, `quant`, `split`, `audit`, 
   `applied`, `dispatch`, `fallback`, `silent`, `metadata`, `workspace`. Frozen checkpoint 
   before/after. 
2. **P4 conditional** tiny real E2B short Dense + HHSA + no quantization + numeric match + D512 
   small `Gemma4Unified` if `model_type=gemma4`, note E2B **not** `Gemma4Unified` + 
   E2B `attention_k_eq_v=false`, `kv_shared20`, `num_layers35`, `full_attention[4,9,14,19,24,29,34]`;
   pinned E2B QAT BF16 not Q4_0. `Dense` + HHSA `K=C=S+1` `S8`,`D512`, `scaling1`, `RoPE`, 
   KV norm + `k_proj`, `v_norm`, `v_proj`, `sink`, `sample`. 
3. **Short generated smoke** if separately safe `gen_tokens=8` first; formal `gen_tokens=128` 
   **not** claimed; no long. Save raw outputs + logs + SHA; stop if failure. 
**Expected scientific value** confirm real dispatch + runtime + adapter, not speed/quality. 
**Not included** P1 measured curves, P2, full P3 A–G, K4V4, 12B, Q4_0, 256K, 26B. 
**Success** P0 conditions + tiny checks + artifacts + output preserved + teardown + 
`zero_bf16_dual_retention` `if KIVI`. **Failure stop**. **Next** reassess `$20`. 

## Scenario `$20` — P0 + short P1/P2/P3 KIVI K8V4 pipeline + split sweep

**Ceiling** `X=20`; **approval** `+$10 over scenario1` or explicit `$20`, reserve + live. 
**Conditions** `$10` passed + P1 measured curve collection prepared + verified K/C grids. 
**Phases**
1. Re-run P0 `silent`, `memory`, `runtime`, `audit`, `graph`, KIVI K8V4 + SplitK + INT8 
   CUDA Graph. 
2. **P1** short real `train_corpus_v2` measured curves for K `[k_min,...]`, C `[c_min,...]`, 
   output `output_rel_l2`, optional `latency_ms`, `memory_bytes`, `attention_mass_recall`, 
   `attention_entropy`, `kl_divergence`, `value_aware_output_error`, `leader_follower_drop`, 
   `cross_layer`, `kv`, `metadata`, `splitk`, `int8`, `kivi`, `C`, `K`. Source only 
   `train_corpus_v2`; discover actual layers + roles; output `k_per_layer`,`c_per_leader`; 
   output `policy.json` + fingerprint + SHA + source + `mean_k` + `K_total`; no dev/test. 
3. **P2 short six-way smoke** `Arm8a` or `Gemma` + `Uniform` + `Manual` + `Auto`, but full 
   six-way `Arm8a/Arm8c` only if checkpoint + `arm8c` + time permits; **not relabel short 
   smoke strict P2**. `64K` shortened `n_books`? **Stop condition says no post-hoc shortening**; 
   formal P2 excluded; use short **non-gating** smoke pre-registered not formal 64K. 
4. **P3 K8V4 short** `kivi_k8v4`, `kivi_num_splits` `4`, `8`, `16`, `32`, INT8, Adaptive K/C 
   from P1 `budget_policy`, B HHSA + C etc. short Full-Model CUDA Graph + `gen=8` smoke before 
   formal `gen128`. **No formal staged A–G**. 
**Success** short pipeline artifact + actual quality outputs **reported negative if not pass**, 
SplitK numeric + timing + memory preliminary `measured=short-screen not formal`, artifacts 
safe + teardown. **Not claim P1 calibration quality / P2 strict / P3 full A–G / speedup**. 
**Failure** any silent + dual retention + numeric graph + artifact + budget + checkpoint + 
test + data + time + K/C mismatch => stop + recover off-VM + resume verified checkpoint. 
**Next `$40`.** 

## Scenario `$40` — formal P1 + P2 + P3 K8V4 Split-K INT8 on Qwen baseline

**Ceiling** `X=40`; **approval** `$40`, no overshoot + reserve + current tested rate + stage 
allocation. **Conditions** `$20`, full P0, `train_corpus_v2`, `arm8a`, `arm8c`, verified 
checkpoint + dataset + protocol SHA + environment + approved `R`, K/C + `S` + latency + 
memory + budget + output. **Budget split recommended only if pre-approved:** P0 `$2`, P1 `$4`, 
P2 `$14`, P3 `$16`, teardown `$4`; **not measured**. 
**Phases**
1. **P0** verified full + runtime + short + checkpoint + data + memory + CUDA; save. 
2. **P1** actual train-only automated layer-wise calibration for `arm8a`,`arm8c`, candidate 
   signals `output_rel_l2`,AMR,Entropy,KL,Value-Aware,Leader/Follower,Cross,Marginal K,
   Marginal Latency; token + optional latency + memory where measured; `64K`,`128K`, K/C 
   policy + `mean_k`, `K_total`, `Pareto`, `train` + no test. Reuse verified measured curves 
   only matching. 
3. **P2 formal six-way** `Arm8a`+`Arm8c` `Uniform`+`Manual`+`Auto`, choose scope according to 
   remaining pre-registered `$X`, not claim all if stop. `64K strict` + `128K` legacy + 
   expanded if budget; same K/C `K_total`; `minimum K`, `minimum TPOT`; `Arm8a`+`Arm8c`, 
   output `strict`, `screening`, `failed`. 
4. **P3 KIVI K8V4 + Split-K + INT8 + Adaptive + Selective + FullGraph + Frozen + Static** 
   `R=4,8,16,32`, `R*`, `K8V4`, `SplitK`, `INT8`, `kv_cache`, `metadata`, `workspace`, 
   `memory`, `peak`, `CUDA`, `graph`, `TTFT`, `TPOT`, `E2E`, `tokens`, `quality`, 
   `Dense`, `KV`, `VRAM`, `K/C`, `L`, `S`, `D`, `B`, `R`, `K`, `C`. Staged **A** + **B** + 
   **C** + **D** + **F** pre-registered **F = C+INT8+KIVI K8V4**; not necessarily full A–G 
   unless remaining `$X`. **Quality + Dense + memory + reserve + workspace + graph + 
   silent + no dual retention + output**. 
**Success** formal results pass/fail honestly; Pareto `measured=true` only actual; report 
actual per-model + Compute + remaining + failed + unknown + next. **Not included** K4V4 unless 
noted, Gemma12B, Q4_0, 256K, 26B, full A–G, multimodal. **Failure** no scope creep; preserve + 
teardown + report shortfall + `X spent + remaining + reason + next`. **Next `$60`.** 

## Scenario `$60` — full pre-registered P0→P1→P2→P3 + K8V4/K4V4 + conditional E2B

**Ceiling** `X=60`; **approval** `$60`, reserve + live + current rate + checkpoint + data + 
full test + output + teardown + no auto purchase. **Conditions** `$40`, separate P4 `$10` 
smoke result, protocol + checkpoint + `K/C` + `R` + `S` + budgets + measured source + tested 
D512 + Unified + QAT + adapter + cache + graph. 
**Phases**
1. **P0** complete saved verified audit. 
2. **P1** train-only calibration + candidate comparison + quality + latency + memory Pareto + 
   fair ablation + exact outputs + verified reproducibility. 
3. **P2 formal** `64K` + `128K`, six-way `arm8a/arm8c`, expanded + legacy, strict + speed + 
   memory + `min K`, `min TPOT`, `K/C`, `S*`, `R*`, `mean_k`, Pareto, no failed post-hoc. 
4. **P3 full staged `A` `B` `C` `D` `E` `F` + `G K4V4` if needed** `K8V4` + `K4V4`, 
   optimized Split-K `R∈{4,8,16,32}` + `R*`, INT8 + Adaptive + Selective + Static + Full-Model 
   CUDA + Frozen + `memory` + quant + `sink` + `GDN` + `SWA` + `Indexer` + `SplitK` + 
   `CUDA graph` + peak + total + KV + quality + `gen128` + `repeats5`. 
5. **Conditional Phase10A E2B** short + verified real-weight `google/gemma-4-E2B-it-qat-q4_0-
   unquantized` @ `6befbaca…`, text-only, `D512`, shared P, K/V norm, Proportional RoPE, 
   KV sharing `num_kv_shared_layers=20`, `attention_k_eq_v=false`, `num_layers35`, `D512`, 
   full attention `[4,9,14,19,24,29,34]`, `Hq8`, `Hkv1`, `S`, `K`, `C`, `R`, K8V4? 
   Requirement says check KIVI conditions + separate `Gemma4Unified` 12B `k_eq_v`, `D512`, 
   `num_kv_shared=0`, `num_layers48`, full `[5,11,17,23,29,35,41,47]`, `Hq16`, `Hkv1`, 
   `attention_k_eq_v`, `model_type=gemma4_unified`, `QAT-unquantized`, **not real Q4_0**. 
   **Conditional E2B only**, no 12B large, no Q4_0, no 256K full, no 26B; no accidental 
   source hardcoding; no checkpoint mutation. 
**Success** honest P0-P4 + conditional outputs + Pareto + failed + negative + falsified + 
verified vs estimated + `memory + speed + quality + CUDA + Frozen + KV + VRAM + minK + 
minTPOT`, artifacts + SHA + `HEAD`, output verified off-VM + upload + SHA + teardown + 
spend + reserve. **Stop at `X`** + no formal output invented if stage not run. **Failure** 
partial salvage `resume` + checkpoint + preserve + no next stage + no output overwrite + 
report + remaining + next. **Next** separate budget + conditional 12B + real Q4_0 + expanded 
research only if justified + Pareto highest value, not budget consumption. 
