# Phase 10A preparation: Gemma 4 E2B → 12B QAT (2026-12-21)

**Scope:** low-cost implementation, source/config audit, architecture contract checks, and experiment
planning. **No Compute spend, no paid VM/GPU, no model-weight download, no real-weight smoke test,
and no quality/latency/VRAM result is claimed.** Statements below distinguish **Implemented** (code
exists), **Source-verified** (read from pinned upstream source or official metadata), **Prior verified**
(an earlier run records a check on other code/scope), **Unverified**, and **Recommended**. Existing
results are preserved. Current session Compute cap for any later Compute: cumulative **$5 USD**;
anything more requires user approval. This document does not silently relax older budget documents.

## 1. Models, revisions, access, license

All model cards/configs were queried anonymously by **pinned Git revision**; revision-pinned public
metadata/card fetching succeeded. No token was printed. No weights were fetched. Recommended loading
must pin the revision and verify SHA-256 before use. `QAT` below means quantization-aware-training
provenance, not a claim that weights are already integer-quantized.

| Model | Pinned revision | Purpose here | Runtime / artifact distinction |
|---|---|---|---|
| `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` | architecture baseline / lower-cost E2B lineage | BF16 `model.safetensors`; `quantization_config=None`; **not QAT** |
| `google/gemma-4-E2B-it-qat-q4_0-unquantized` | `6befbaca7398925921802abd1f277b495b78b738` | recommended first real-weight E2B smoke if approved | BF16 QAT checkpoint; `quantization_config=None`; **unquantized QAT checkpoint (Q4_0 provenance), not Q4_0 tensor runtime** |
| `google/gemma-4-12B-it-qat-q4_0-unquantized` | `b6ed86275a6a5735884e208bfed95b445a684ca2` | deferred Phase 10A 12B QAT real-weight verification | BF16 QAT checkpoint; `quantization_config=None`; **unquantized QAT checkpoint (Q4_0 provenance), not real Q4_0 runtime** |
| `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` | `f1e06dc520982d9b9edd76859fdb7ab209449949` | optional later budget decision only | BF16 QAT checkpoint; deferred, not in current scope |

Official model card states **license `apache-2.0`**, authors Google DeepMind, and license link
<https://ai.google.dev/gemma/docs/gemma_4_license>. Apply both that Gemma 4 license and repository
metadata, and retain copyright/notice requirements. Public read access observed does not replace
reviewing the linked license terms. No claim of commercial-use clearance beyond the stated license.

**Artifact reality, not Q4_0 inference:** official tree lists one `model.safetensors`; config `dtype`
is `bfloat16`, `quantization_config=None`. The repository name `q4_0-unquantized`, model-card phrase
“Unquantized QAT checkpoints (Q4_0): Half-precision weights extracted from the QAT pipeline,” and QAT
provenance do **not** mean Q4_0 payloads. Separate official `GGUF` Q4_0, `compressed-tensors` w4a16,
or other low-bit repositories are required for real low-bit Backbone execution. Those are not checked
here. HHSA backend KIVI K8V4/K4V4 compresses **Main KV Cache**, not frozen Backbone weights. INT8
Indexer Exact compresses **Indexer keys**, not model weights.

## 2. Pinned architecture: E2B verified baseline

Source-verified from revision-pinned `google/gemma-4-E2B-it` config and Transformers `v5.24.0`
`modeling_gemma4.py`. E2B QAT-unquantized has matching geometry.

- Root `model_type="gemma4"`; `Gemma4ForConditionalGeneration`; decoder `Gemma4TextModel`.
- Text-only HHSA uses `model.model` for `gemma4_text`, or `model.model.language_model` for `gemma4`.
- `num_hidden_layers=35`; `hidden_size=1536`; `num_attention_heads=8`; `vocab_size=262144`.
- Full-attention layer ids read from `layer_types`, not hardcoded by this P4 change:
  `[4, 9, 14, 19, 24, 29, 34]`.
- Full attention `num_global_key_value_heads=1`; `num_key_value_heads=1`; `num_kv_shared_layers=20`.
  `num_kv_shared_layers=20` in E2B means later layers reuse/share K/V according to native Gemma 4 KV
  sharing; it is **not** `attention_k_eq_v`. E2B `attention_k_eq_v=False`.
- Full attention `global_head_dim=512`; sliding `head_dim` differs; `scaling=1.0`, not `1/sqrt(D)`.
- Full-attention Proportional RoPE uses `partial_rotary_factor=0.25`, `rope_theta=1,000,000`;
  sliding attention has separate local RoPE. `sliding_window=512` on pinned E2B (12B uses 1024).
- `max_position_embeddings=131,072`; model-card summary says E2B context window 128K.
- Native per-layer embeddings (PLE), hybrid sliding + full attention, MQA/GQA, and KV sharing remain
  native. HHSA replaces post-cache attention math only on full-attention layers; it does not bypass
  native K/V projection/norm/RoPE or other mixers. Backbone parameters remain **frozen** in proposed
  checks unless separately approved.

E2B `num_kv_shared_layers=20`, `attention_k_eq_v=false`, `D=512`, Proportional RoPE checks in this
repository's existing tests do **not** prove real-weight accuracy. In particular E2B cannot by itself
verify 12B `attention_k_eq_v`, `gemma4_unified`, `SWA KV Heads=8`, `Hkv=1`, or `num_kv_shared_layers=0`.

## 3. Pinned architecture: Gemma 4 12B QAT

Source-verified from revision-pinned official `config.json`, model card, and Transformers
`modeling_gemma4_unified.py`. This is implementation readiness, **not runtime verification**.

- Root `model_type="gemma4_unified"`; text `model_type="gemma4_unified_text"`;
  `architectures=["Gemma4UnifiedForConditionalGeneration"]`.
- `Gemma4UnifiedForConditionalGeneration.model` is `Gemma4UnifiedModel`;
  `.model.language_model` is `Gemma4UnifiedTextModel`. `Gemma4UnifiedForCausalLM` text-only uses
  `.model`. Both conditional/text root model types are accepted by `Gemma4Adapter._decoder()`.
- 48 layers; hidden size 3840; 16 Q heads; `num_attention_heads=16`; intermediate size 15360;
  vocabulary 262144; `dtype=bfloat16`; `max_position_embeddings=262144`.
- Full attention `[5, 11, 17, 23, 29, 35, 41, 47]` (8); remaining 40 are `sliding_attention`.
- Full attention (`global_head_dim`, `num_global_key_value_heads`, `D`, `Hkv`) `[512, 1, 512, 1]`;
  sliding `head_dim=256`, `num_key_value_heads=8`. `num_kv_shared_layers=0`, `kv_shared=0`.
- `attention_k_eq_v=True` on full attention. Native `k_proj` exists; `v_proj` is `None`; raw shared
  projection `p=k_proj(x)`. `k_norm` + Proportional RoPE produce K; `v_norm` (no RoPE / no scale in
  upstream `v_norm` construction) produces V; **final K and V need not be equal**. KV shape projected
  from `num_kv_heads * head_dim`, here one shared K/V head of dimension 512 for full attention.
- `scaling=1.0`. Full attention Proportional RoPE `partial_rotary_factor=0.25`, `rope_theta=1,000,000`;
  sliding RoPE `rope_theta=10,000`, sliding window 1024. `hidden_size_per_layer_input=0`.
- `sliding_window=1024`; `use_bidirectional_attention="vision"`, which requires separate multimodal
  mask checks and does not alter the proposed **text-only** smoke. Official 12B multimodal support
  does not mean current HHSA `_guard_text_forward` supports images/audio/video; it rejects multimodal
  inputs. Vision/audio encoders need not be loaded for a text-only test but artifact loading scope
  must be chosen deliberately.
- No experts in pinned 12B config; `enable_moe_block=False`. No Q4_0 config. Frozen Backbone target.

### Gemma4Unified implementation finding

**Implemented:** `Gemma4Adapter._decoder()` previously accepted only `gemma4` / `gemma4_text`.
It now accepts:

- `gemma4_unified` → `model.model.language_model`
- `gemma4_unified_text` → `model.model`
- existing `gemma4` / `gemma4_text` remain supported.

Dispatch-only tests were added. Upstream `Gemma4UnifiedTextAttention` names and tensor projections
were source-checked. **CPU verified:** `Gemma4UnifiedForCausalLM` tiny construction; native Dense +
HHSA-paired finite-output checks; `Gemma4UnifiedForConditionalGeneration` tiny construction;
`Gemma4UnifiedModel` + `Gemma4UnifiedTextModel`; `_decoder()` conditional/text resolution; repo
`Gemma4Unified` + existing Gemma4 + D512/Phase8C CPU regression tests. **Not verified:** numeric Dense
parity, real D512 shape, KIVI/CUDA Graph, full Unified suite, real weights; real-weight checks only
after approval.

### Other adapter gaps to verify, not silently patch

- `Gemma4Adapter.get_model_spec()` reads config fields shared with Gemma 4, but pinned Unified uses
  `per_layer_config`, `global_head_dim`, `num_global_key_value_heads`, `num_key_value_heads`, and
  per-layer `num_key_value_heads`. Correct per-full-attention-layer KV selection must be tested;
  `Gemma4Adapter._full_attention_layer_config()` helps but has not been GPU/CPU verified on Unified.
- `model_family` remains `"gemma4"`; tests currently check `model_family=="gemma4"`. Whether Lor /
  repo model registration maps `model_type="gemma4_unified"` to `Gemma4Adapter`, checkpoint loading
  `AutoModel` vs `Gemma4UnifiedForCausalLM`, tokenizer/processor selection, cache layout, and mask
  construction for Unified must be verified. `Gemma4UnifiedTextModel` still accepts legacy
  `past_key_values` alias in upstream but HHSA passes `cache`.
- `_guard_text_forward` accepts `DynamicCache` / `StaticCache`, and `HybridKiviStaticCache` subclasses
  `StaticCache`; actual cache-layer key/value `None`, quantized layout, static allocation, CUDA Graph,
  `cache_position`, `query_positions`, `valid_mask`, `tk`, and `q_pos` on Unified remain unverified.
- Text guard intentionally rejects multimodal, padded, unpacked, non-default-position, or extra-arg
  requests. That limitation is explicit, not a silent fallback.

## 4. D512 Shared-Projection KV Decode readiness

**Source-verified / implemented (not re-run now):**

- `hhsa/kernels/triton_d512_kivi_shared_kv.py` implements `KiviSharedProjectionKVCache`,
  `append_shared_proj_token`, `d512_kivi_shared_kv_sparse_decode`, fixed-address reset, sink,
  KIVI-quantized prefix, BF16 residual ring, single `p`, K/V reconstruction, `scaling`, Split-K,
  Proportional RoPE, D=512 tiling, `resolve_d512_splitk_num_splits`, and online-softmax merge.
- `hhsa/adapters/hybrid.py::_shared_proj_from_hidden` reproduces raw `p=k_proj(hidden)`, checks query
  length, uses module `k_proj`, and obtains `k_norm.weight` when required; it returns `None` unless
  `use_alternative_attention` and K/V projection are present; KV-shared layers safely return `None`.
- `hhsa/core/phase8c_runtime.py` contains `d512_caches`, D512 dispatch, `append_shared_proj_token`;
  `p8c` verification scripts exist. **Prior verified** repository status records Phase8C D512 +
  `p8c_whole_model_gpu_verify`, not current Unified/12B testing.
- `hhsa/cache/hybrid_kivi_static_cache.py::HybridKiviStaticCache` KIVI K8V4/K4V4 path explicitly
  rejects any retained uncompressed BF16 `keys` / `values`; `p8b_formal_gate._make_eval_cache`
  supports `kivi_k8v4` / `kivi_k4v4`. This is **ordinary dual-K/V KIVI**, distinct from
  `KiviSharedProjectionKVCache` single-projection shared-KV research, unless explicitly wired.
- `StaticFusedSparseBackend`, Split-K `kivi_num_splits`, `bf16_num_splits`, INT8 Indexer Exact,
  applied K/C, runtime dispatch audits, `runtime_audit`, and `zero_bf16_dual_retention` are partially
  implemented. No current-session test proves the complete unified configuration.

**Required current check:** CPU numerical checks on D=512 where possible; on approved GPU, paired
Dense vs HHSA, native shared projection equivalence before KIVI quantization, KIVI K8V4 vs K4V4,
INT8 Indexer Exact, Split-K sweep `4/8/16/32`, re-ranking, selected layer ids, cache dtype, CUDA Graph
capture/replay, zero uncompressed BF16 dual retention, no silent fallback, allocation metadata,
reserved/payload/metadata/sink/ring bytes, graph memory, peak allocated/reserved VRAM, and restoration.
Do not confuse source presence with executed verification.

## 5. Auto Layer-Adaptive K/C portability

**Implemented:** `hhsa/core/auto_budget_calibrator.py`, model-agnostic, no hardcoded layer indices.
Layer ids are read from supplied curves. Candidate K per arbitrary layer; C per inferred or supplied
leader; leader/follower `follower_to_leader`, `rerank_followers`, arbitrary model shapes. Required
C >= K sharing; `C_per_leader` key schema. `num_hidden_layers`, full-attention ids, Hq/Hkv/D come from
model config in proposed runner, not Qwen constants. Latency curves are optional measured inputs.
No claim that Qwen3.5-9B optima transfer.

**Primary signal:** per-layer **Attention Output Relative L2 Error** (`output_rel_l2`; aliases
`attention_output_relative_l2`, `relative_l2`, `rel_l2`) at a specified K/C operating point. K
upgrades are ordered by measured discrete marginal output-error reduction. Candidate comparisons:
Attention Mass Recall (AMR), Attention Entropy, KL Divergence, Value-Aware Output Error,
Leader/Follower sharing candidate drop, Cross-layer error propagation, marginal quality per additional
K, marginal quality per additional latency. Optimization minimizes output error under total token
budget (`sum K_l`), with optional total C budget and hard total measured-latency budget. Discrete
greedy marginal allocation does **not** assert global optimality; some proposed statistical candidate
proxies require empirical validation.

**P1 calibration runner:** `hhsa/eval/p1_auto_budget_calibrate.py`. Only `calibration_source`
`train_corpus_v2`, `split="train"`; rejects dev/test/sealed/eval/other-corpus provenance, other
corpus directories, `train_corpus_v1`, `pg19_long_v1`, recall F1/F2. `train_corpus_v2` identity:
1,215 docs, 16,479,215 tokens; recovered `train.jsonl` SHA-256
`de6f2103317619a4c34205d048f5932390cf5b24812bcfae67471d8d0d0baab4`, matching repo manifest
`train_jsonl_sha256`; canonical reconstruction `train_dataset_sha` value
`80af45e0eabe7fe23cd3fe0eea71de1a7d3fb642040bf2a13276a47bf86a9c73`. Original `data/train_corpus_v2`
contains a verified manifest; recovered artifact at `~/HHSA_artifacts/datasets/train_corpus_v2` has
matching `train.jsonl`. The latter value is the repo manifest's `train_dataset_sha`, while
`train_jsonl_sha256` hashes the recovered JSONL file itself. **The runner accepts measured curves; it does not claim curves have been
collected from `train_corpus_v2`, nor invoke GPU measurement itself.** Full CPU tests `16/16` passed
for the pure optimizer/P1 synthetic cases, not real-model calibration.

Output policy JSON for `p8b_formal_gate --budget-policy-json`:

```json
{"k_per_layer": {"4": 8192}, "c_per_leader": {"4": 16384},
 "method": "attention_output_relative_l2_discrete_marginal_greedy",
 "calibration_source": "train_corpus_v2", "split": "train"}
```

`p8b_formal_gate` merges explicit CLI `layer_k_override` / `layer_c_override`; those explicit values
win over JSON. It passes `kv_mode`, `kivi_num_splits`, `bf16_num_splits`, `use_int8_indexer`, applied
K/C, runtime `kv_mode`, speed `e2e_ms_median`, `tokens_per_sec`, `cuda_graph_mem_delta_mib`, memory
fields, `runtime_audit`, fingerprint. (Exact field completeness must still be checked by test.)
Dense reference remains native BF16 StaticCache; HHSA `kv_mode=bf16|kivi_k8v4|kivi_k4v4`.
KIVI full attention layers only; GDN/linear state retained. Zero BF16 full-KV dual retention checks
apply to KIVI full-attention K/V, not GDN recurrent/conv states. Frozen Backbone must be asserted.

## 6. Conditional Phase 10A experiment plan

**No step below has run in this session. No results are inferred from Qwen3.5-9B.** All calibration
and evaluation are train-only calibration + pre-registered dev evaluation; sealed test, recall F1/F2,
train_corpus_v1, eval_corpus_v1 test, pg19_long_v1 test are excluded. Preserve **screening PASS vs
strict PASS**, **implemented vs executed vs verified**, synthetic vs real-model E2E. Formal quality
thresholds must not be changed post-hoc; hard books are not dropped. Preserve negative results.

### Gate 10A-P0: environment and tiny CPU tests

1. Re-read `AGENTS.md`, `STATUS.md`, pinned revision, checkpoint SHA, license, disk, framework
   versions. Run `python -m pytest` on current CPU suite **once torch/pytest are installed**, then new
   Unified tiny construction, `Gemma4Adapter`, `Gemma4Unified`, D512, KIVI, P0/P3/P4 tests.
2. Verify checkpoint is BF16 QAT **unquantized**, not Q4_0. Frozen backbone snapshot hashes before /
   after; no optimizer, no checkpoint mutation; no teacher/retraining unless separately scoped.
3. Real-weight smoke uses `google/gemma-4-E2B-it-qat-q4_0-unquantized` pinned `6befbaca…`, text-only,
   no extra multimodal inputs. First paired Dense + HHSA short prompt + few decode tokens at eager;
   short `train_corpus_v2`-only calibration if separately approved; then CUDA Graph replay + KIVI +
   INT8 + Split-K if P0/P3 checks pass. Assert no silent fallback, no BF16 dual retention, graph
   replay count, `silent_fallbacks==0`, dispatch counts actual firing, `kivi_num_splits`.
4. Stop on architecture/config mismatch; do not silently substitute `Gemma4Adapter`, `StaticCache`,
   BF16, Qwen, Q4_0, other checkpoint, shorter evaluation, or test data.

### Gate 10A-P1/P2: E2B quality + speed + VRAM at 64K / 128K

Pre-register common model revision, prompts/documents from permitted dev, token counts, NLL
`delta_nll`, bootstrap CI, retrieval drop, Dense baseline, identical K/C, selected-layer masks,
Split-K, INT8/KIVI modes, warmup `>=3`, `gen_tokens>=128`, `repeats>=5`, max Cache length, dtype,
frozen backbone, Dense vs HHSA, Full-Model CUDA Graph. Start short/small before scale. Conditional
64K/128K E2B smoke only if **all** required current P0/P1/P3 checks are green. Report implemented,
executed, verified separately; include failures, negative results, unresolved issues, not only best run.

### Gate 10A-12B: deferred real-weight verification

Only after explicit budget approval and E2B success:

1. Load `google/gemma-4-12B-it-qat-q4_0-unquantized` pinned `b6ed8627…`, text-only first.
2. Verify `gemma4_unified` / `gemma4_unified_text`, per-layer full-attention KV shapes, `D=512`,
   `Hkv=1`, `attention_k_eq_v`, shared `p`, k_norm/RoPE + v_norm K/V difference, `scaling=1`,
   `num_kv_shared_layers=0`, `sliding_window`, full-attention `[5,11,17,23,29,35,41,47]`, proportional
   RoPE, no silent fallback, frozen Backbone.
3. Run Auto K/C on `train_corpus_v2` only (no Qwen constants); compare Uniform / Manual Adaptive /
   Auto Adaptive, Dense BF16, HHSA BF16+SplitK, +Adaptive, +INT8, +KIVI K8V4, +INT8+KIVI K8V4,
   K4V4 if needed; preserve prior artifacts. K8V4/K4V4 Main KV + KIVI Split-K + INT8 Indexer +
   Full-Model CUDA Graph + optimized Split-K `4/8/16/32`, Split-K workspace, quant metadata,
   Indexer cache, main KV, sink/residual, GDN states, Split-K workspace, CUDA Graph memory, total
   peak allocated/reserved VRAM. Speed `TTFT`, `TPOT`, `tokens/s`, `E2E`, `prefill`, quality
   non-inferiority, major KV + total VRAM reduction. No real Q4_0 claim unless separately tested.
4. Do not launch 12B large runs, 256K full distillation, 26B A4B, multimodal formal evaluation, or
   actual Q4_0 verification under the current scope. 12B max context 262,144 does not mean evaluation.

## 7. Storage and VRAM estimates (not measurements)

### Disk

Verified pinned artifact sizes (bytes, decimal GiB in parentheses; disk reports GiB):

- 12B `model.safetensors`: **23,919,549,408 B** (22.26 GiB); `README`, tokenizer, processor,
  configs, templates ~0.06 GiB; approximately **22.3 GiB checkpoint + processor/tokenizer**.
- E2B QAT-unquantized `model.safetensors`: **10,208,852,878 B** (9.51 GiB); plus tokenizer/processor
  ~0.03 GiB; approximately **9.5 GiB checkpoint + processor/tokenizer**. Original non-QAT E2B has
  10,246,621,918 B. Exact repo artifact SHA must be checked before download.
- Recommend free **≥50 GiB** per E2B experimental copy and **≥64 GiB** per 12B experimental copy;
  **2× checkpoint size** minimum for cache + temporary re-download, plus outputs; protect existing
  checkpoints. No artifacts were added.

### VRAM components and simple theoretical KV math

Do not equate checkpoint disk size with runtime VRAM. Required runtime measurements: Backbone BF16
weights, activations/prefill workspace, native SWA + full KV, GDN `conv_states` + `recurrent_states`,
HHSA Indexer BF16/INT8 caches + padded buffers + metadata, candidate pools, KIVI `kq/vq` payloads,
`kq_s/z`, `vq_s/z`, sink + residual ring, quant `scale`/zero-point, Split-K `partial_acc` + `m/l`,
CUDA Graph private pools, capture persistent tensors, allocated vs reserved, peak allocated vs peak
reserved. `memory_breakdown`, `memory_bytes`, `kv_cache_mib`, `indexer_cache_mib`, `kivi_cache_audit`
and runtime fields are only reliable when populated by an actual run; no current numbers exist.

**12B full-attention BF16 KV**, for `L_full=8`, `D=512`, `Hkv=1`, K+V=2, BF16=2 bytes:

```text
bytes_per_token = 8 * 2 * 1 * 512 * 2 = 16,384 B/token = 16 KiB/token
64K   = 65,536 tokens   → 1.00 GiB
128K  = 131,072 tokens  → 2.00 GiB
256K  = 262,144 tokens  → 4.00 GiB
```

These are **theoretical full-attention KV only**, not HHSA K reduction (which changes what HHSA reads,
not necessarily native full KV unless explicitly paired with a compressed cache), not SWA KV, not GDN
states, not Indexer/HHSA metadata, not KIVI actual bytes, not CUDA Graph, not activations, not
Backbone. SWA capacity per layer is bounded by `sliding_window=1024`, but per-layer KV heads/dim
differ (`Hkv=8`, `D=256`); actual SWA reservation must be read from Transformers / cache, not invented.
No reliable one-number total VRAM estimate can be made without runtime measurement. On an 80 GiB
GPU, 22.26 GiB BF16 Backbone weights leave **~57.7 GiB before overhead** in a naive subtraction;
this is **not** a feasibility proof. An 80 GiB GPU (e.g. H100 80GB) is a recommended *starting
configuration*, subject to actual reservation test, not a verified requirement; smaller GPUs may work
with weight/context limits after measurement. No hardware purchase or cloud rate is authorized.

## 8. Recommended budget envelope (approval required, no spend made)

Current authorized new Compute **≤$5 cumulative**, no currently reserved spend. Any approval beyond
$5 must be explicit. Recommended sequence for a later estimate:

1. CPU tests / tiny Unified construction: **$0 Compute**; only already-approved model usage if any.
2. If separately approved, one short E2B real-weight smoke on one 80 GiB GPU; re-check live cloud
   pricing, download time/cost, disk, reserved image time. Last verified repo proposal cited H100
   80 GiB **$4.99/hr**, but current price is unknown. A practical estimate to request is **$3–$10
   incremental** for download + smoke + teardown, **not a promise**; ask approval because current
   Compute authorization is only $5. A longer E2B 64K/128K A/B would need a fresh cost envelope.
3. 12B QAT, 256K full distillation, 26B A4B, multimodal formal tests, real Q4_0, larger Split-K
   sweeps, or broad staged A–G at scale are **deferred** pending P0/P1/P3 + P4 E2B success and
   explicit new budget. Estimated cost cannot be stated honestly without current price and measured
   runtime; no GPU-hours are booked.

## 9. Exact next actions (no Compute)

1. Install test dependencies only in an approved local/CPU environment; run pure + tiny Unified CPU
   tests. Verify `Gemma4Adapter` per-layer Unified KV `num_key_value_heads`, `global_head_dim`, and
   native `k_proj` output; verify tokenizer + checkpoint class + cache argument for
   `Gemma4UnifiedForConditionalGeneration` / `Gemma4UnifiedForCausalLM`.
2. Re-run all `p8b` P0/P3 harness tests; test `kv_mode`, `kivi_num_splits`, `use_int8_indexer`,
   `budget_policy_json`, `runtime_audit`, `memory_breakdown`, `zero_bf16_dual_retention`, `e2e_ms`
   / `e2e_ms_median`, `tokens_per_sec`, `prefill`, `tpot`, `TTFT`, `VRAM`, `CUDA Graph`, Split-K,
   INT8, `run_speed_measurement_for_arm`, `run_evaluation`. Reconcile naming inconsistencies instead
   of reporting success.
3. Produce synthetic train-only **measured** curve test for `p1_auto_budget_calibrate`; verify source
   rejection and `p8b_formal_gate` policy loading. Source correctness of optimizer does not equal
   `train_corpus_v2` measurement.
4. Create a separate pre-registration doc before any approved GPU run, with exact commands, checkpoint
   SHA, revision, corpus SHA, protocols, thresholds, runtime, cost ceiling, artifact preservation,
   teardown, upload verification. Commit & push only reviewed changes; do not overwrite historical
   artifacts or claim GPU verification.
