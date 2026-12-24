# Request Z (Phase G): Technical & Scientific Advisory, Panelist B (Claude Opus)

Repo: `/home/k_kubota/HHSA` @ `325bf52`. This review was read-only. No `test.jsonl` file was opened. The only GPU-free check I ran was a CPU SHA-256 throughput microbenchmark in `/tmp`.

Labels: **[V]** = verified in code, JSON or logs. **[D]** = derived by arithmetic from verified numbers. **[G]** = a guess or hypothesis that a cheap probe must confirm.

---

## 0. Headline findings (read these first)

1. **[V] Q1 root cause.** In Request Y, "B_graphed_dense_bf16" was not a graph. It was a second run of HF eager dense. `_clean_bench_arm_exact_restore` sends every `use_hhsa=False` call down a plain-HF `DynamicCache` branch (`run_phase_d_h100_campaign.py:167-217`). That branch never reads `use_whole_model_graph`, `fast_decode_mode` or `prefill_design`, and `graph_status` keeps its initial value `{"captured": False}` (`:163`). The JSON confirms it: B reports `cache_class=DynamicCache`, `logical_bytes=872087872` and `captured=False`, all identical to arm A (54.41 ms vs 54.84 ms). Request X used a different helper, `_bench_graphed_dense_variant` (`run_phase_e_h100_campaign.py:106-201`). That helper builds `UniversalStaticCache` plus the backend with `graph_dense_bf16_mode=True` and `graph_dense_variant="packed_q_masked_graph"` (`:130-131`), then captures `WholeModelHHSAStaticGraphRunner`.
2. **[D] The "fastest validated dense" (44.0 ms @32K, 70.7 ms @64K) is itself a weak baseline.** On Gemma-4-12B the full layers have **1 KV head**, not 2: `config.json` has `num_global_key_value_heads=1`, and the Request X SDPA probe recorded `q_shape [1,1,16,512]`. The packed-Q masked decode therefore hands CUTLASS mem-efficient attention a single 16-row query tile per layer, and the whole context is streamed by about one CTA. The measured slope is (70.70−44.00) ms / 32K tokens / 8 layers ≈ 3.3 ms per layer per 32K tokens ≈ **20 GB/s**, which is single-SM bandwidth. A split-KV (flash-decoding) dense decode would read 64 MiB per layer per 32K in roughly 25–40 µs. Bandwidth arithmetic puts an optimal graphed dense TPOT at about 20–21 ms @32K/64K, while HHSA K=4096 is 23.5–23.7 ms. HHSA's decode-speed claim could therefore disappear against a correct dense kernel. Phase G must measure this with the split-KV dense arm in §1.3. I have not measured it, so it is an estimate.
3. **[V+D] G3's 2.66× slowdown and +333 MiB come from the per-chunk audit, not from attention.** Every full-layer prefill chunk materialises a `[1, Tq, Tk]` bool causal mask (`universal_pipeline.py:943-945`). It then copies the mask to the host, converts it to uint8 and SHA-256-hashes it (`_selection_digest`, `:340-341`, called at `:1426`), plus three `.item()` syncs (`:1424-1427`). The bytes hashed at 64K/4K chunks sum to Σ tq·tk·8 layers = **18.25 GB**, and 4.83 GB at 32K. The observed excess over G0 is 19.24 s and 5.10 s: **1.054 s/GB and 1.056 s/GB**. The ratio 3.77 matches the predicted 3.78. The same model predicts G3-8k within about 1 s at both lengths. The +333 MiB equals the extra 256 MiB `valid` mask ([1,4096,65408] bool) plus the `~isfinite(out)` and `sum` temporaries. The `breakdown_ms` fields (`sdpa_ms=17 ms`) are host-only `perf_counter` timings without sync, so they are meaningless. Removing the audit (I call this design G3′) changes no numerics. It should bring G3 to about G0 + 5–10%, which passes 1.15× with no new kernel.
4. **[V] Qwen3.5 `exact_reset=False` root cause.** `_snapshot_hf_dense_cache` reads `cache.conv_states` and `cache.recurrent_states` at the cache root (`run_phase_d:97-98`). In transformers 5.x these states live per layer, in `cache.layers[i].conv_states[state_idx]` / `.recurrent_states[state_idx]` (`LinearAttentionLayer`). The snapshot is therefore empty, the GDN states are never restored, and trials 2–8 start from contaminated recurrent state.
5. **[V] Changing `.view` to `.reshape` at `streaming_prefill.py:210` fixes the crash but is not sufficient.** Four further problems remain:
   - (a) `:211` still uses `.view` on a padded LSE slice. It works only while `n_rep·tq % 32 == 0`.
   - (b) The 2-pass prefill in `_clean_bench_arm_exact_restore` (`:237-251`) reuses one bridge (`:232`) without clearing GDN `_recurrent_states` or `_conv_states`. Pass 2 starts from pass 1's final recurrent state, so the HHSA arm's cache is built from a wrong initial state.
   - (c) The bridge's `update_recurrent_state` and `update_conv_state` replace dict entries with fresh `.clone()`s (`universal_static_cache.py:1003,1007,1011`). That pattern is not safe under CUDA Graph: replays would read a frozen pre-capture tensor. Qwen whole-model graph must stay out of scope until this is fixed.
   - (d) The bridge's prefill `update_conv_state` returns only the new chunk, with no left context. Under chunked prefill the causal conv at each chunk boundary is zero-padded (k−1 tokens per boundary). This holds for the transformers 5.24 semantics in `modeling_qwen3_5.py:584-596`. [G] It is version-dependent, so check it on the H100 image.

---

## Q1. The 23.6% dense discrepancy and the correct baseline

### 1.1 Exact code path [V]

| | Request X P2 `B_packed_q_masked_graph` | Request Y F1 `B_graphed_dense_bf16_32768` |
|---|---|---|
| Helper | `_bench_graphed_dense_variant` (`run_phase_e:106`) | `_clean_bench_arm_exact_restore` (`run_phase_d:129`) |
| Branch | static cache + backend, `bk.graph_dense_bf16_mode=True` (`:130`) | `if not use_hhsa:` (`:167`), plain `model(...)` with HF `DynamicCache` |
| Graph | `WholeModelHHSAStaticGraphRunner.capture` (`:153-154`) | never constructed; `graph_status` from `:163` |
| Decode attention | `universal_pipeline.py:809-856`, packed-Q `[1,1,16,512]` SDPA + additive mask in graph | HF sdpa eager per step |
| Prompt | 32768 | 32640 (=32768−128) |
| TPOT | 44.004 ms | 54.406 ms (≈ arm A 54.841 ms) |

The F1 comment at `run_phase_f:179` says "Fastest Validated Graphed Dense (B_packed_q_masked_graph)", but `:189-196` calls the wrong helper. The selection at `:197-198` then compared eager against eager.

`UnifiedProductionSession` cannot run the dense graph either. It never sets `bk.graph_dense_bf16_mode=True`, and its default `dense_graph_variant="packed_q_masked"` (`unified_production_runner.py:271`, assigned at `:349`) lacks the `_graph` suffix used by the dispatch at `universal_pipeline.py:824/846`. The suffix mismatch happens to fall through to the packed path, but the mode flag is missing.

Side note [V/G]: arm A ran 81.1 ms in Request X and 54.8 ms in Request Y on the same code path. HF eager decode is launch/CPU-bound: 32K→64K adds only about 5 ms, and Request X's std is 1.45 ms against 0.28 ms in Y. The difference is a host confound (CPU model, background load, library version) that cannot be determined from the artifacts. Conclusion: **never compare TPOT across sessions or machines. Pair within the same process and interleave.**

### 1.2 Fix (apply on CPU before any GPU time)

1. Make the helper fail closed. In `_clean_bench_arm_exact_restore`, at the top:
   ```python
   if use_whole_model_graph and not use_hhsa:
       raise ValueError("dense graph not implemented in this helper; use bench_dense_graph_same_runner()")
   ```
   Also add `assert arm["whole_model_graph_status"]["captured"]` wherever an arm name contains "graph".
2. Run dense through the **same** `UnifiedProductionSession` and runner as HHSA, so that SWA rings, embeddings, MLPs, lm_head and graph launch overhead are identical. Only the 8 full layers then differ.
   - In `prepare_and_capture`, add `self.bk.graph_dense_bf16_mode = (self.indexer is None and self.kv_mode == "bf16")`.
   - Change the default to `dense_graph_variant="packed_q_masked_graph"`.
   - Construct the dense session with `indexer=None, kv_mode="bf16", k_budget=max_cap`, the **same `max_new_tokens`** as the HHSA arms (packed-dense attends the whole `cap`, so cap must match), the same prompt slice, `graph_mode="whole_model_cuda_graph"` and `fail_closed_on_graph_error=True`.
   - Validate it: 128 greedy tokens and teacher-forced logits from the graphed dense arm against HF eager dense on the same prompt. Report the first divergence step and the logit max-diff. "Validated" means `captured ∧ exact_reset(all 128) ∧ parity-vs-HF reported`.
3. Add the split-KV dense arm (§1.3) as variant `splitkv_effattn_graph`. Select the fastest validated arm with `min(median)` over arms that pass the gates.
4. Confound controls for every TPOT comparison:
   - same process, same `PYTORCH_CUDA_ALLOC_CONF`, same `p_len` and cap, same timing method;
   - interleave arms in ABAB order (or at least run all arms back to back after one shared warm-up);
   - record `nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw` before and after each arm, plus CPU model, `nproc`, torch/transformers/triton versions and the git dirty digest;
   - report paired speedups only between arms from the same session.

### 1.3 Split-KV dense decode for D=512, Hkv=1 (pure PyTorch, graph-safe, about 40 LOC)

Mem-efficient attention is the only fused SDPA kernel that accepts D=512 (FA2 and cuDNN stop at ≤256). Split-K can be expressed by folding KV splits into the batch dimension and merging with LSE:

```python
# inside the graph_dense branch (universal_pipeline.py ~809), hkv == 1 on Gemma-4 full layers
P = self._dense_splits                     # e.g. 128; allocate cap as a multiple of 16*P
L = cap // P
kP = st["k"].view(P, 1, L, d)               # [1,1,cap,d] contiguous -> free view (only valid for hkv==1)
vP = st["v"].view(P, 1, L, d)
qP = q.view(1, 1, n_rep, d).expand(P, 1, n_rep, d).contiguous()     # P*16*512*2B = 2 MiB
bias = torch.where(pgrid <= slot, 0.0, -1e4).to(q.dtype).view(P, 1, 1, L).expand(P, 1, n_rep, L)
o, lse, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
    qP, kP, vP, bias, True, 0.0, False, scale=float(inputs.scaling))
lse = lse[..., :n_rep].float()              # LSE is padded to a multiple of 32 on the M axis
m = lse.amax(0, keepdim=True); w = (lse - m).exp()                  # [P,1,n_rep]
out = (w.unsqueeze(-1) * o.float()).sum(0) / w.sum(0).unsqueeze(-1)  # [1,n_rep,d]
out_d = out.view(1, hq, 1, d).to(q.dtype)
```

- Use a finite −1e4 bias, not −inf. Fully masked splits then get `w = exp(≈−1e4) = 0` with no NaN poisoning. Gemma 4 uses `scaling=1.0` with QK-norm, so |score| ≪ 1e4.
- [G] Check whether the efficient kernel accepts the expanded bias without materialising it. If not, materialise `[P,1,n_rep,L]` once (P·16·L·2 B = 1 MiB at 32K). Keep `L % 16 == 0` to avoid alignment copies.
- Expected cost [D]: 8 layers × 64 MiB ≈ 0.2 ms of HBM time plus about 8 small kernels per layer. Expected TPOT ≈ HHSA K=512 floor (20.2 ms) ±0.5 ms. **This must be measured (about 1 min of GPU per length).** If it lands at about 20.5 ms, HHSA's decode claim at 32K/64K becomes "memory savings, not speed". The report must say so plainly.

---

## Q2. Native prefill: why G3 is slow, and how to design G5/G6/G7

### 2.1 Why G3_4k = 30.83 s (2.66×) and +333 MiB [V+D]

- The adapter routes only the 8 full-attention layers to HHSA (`hybrid.py:300-322`). The 40 SWA layers stay native.
- For each full layer and each chunk:
  1. `valid = q_pos[...,None] >= key_positions[...,None,:]` → `[1,tq,tk]` bool (`universal_pipeline.py:945`). This is 255.5 MiB at the last 64K chunk and is the main part of the +333 MiB.
  2. After attention: `keep_mask.sum(-1).max().item()`, `keep_mask[0,-1].sum().item()`, `_selection_digest(keep_mask)` = `.cpu()` + `.to(uint8)` + `.numpy().tobytes()` + SHA-256 on host, and `(~isfinite(out)).sum().item()` (`:1424-1427`).
- Bytes hashed = Σ_chunks tq·tk × 8 layers. At 64K/4K: 4096·(4096·120 + 65408)·8 = 18.25 GB. At 32K/4K: 4.83 GB.
- Fit: excess wall time / hashed GB = 19.24/18.25 = **1.054 s/GB** and 5.10/4.83 = **1.056 s/GB**.
- Cross-check: G3-8k is predicted at 64K as 11.6 + 19.3 GB × 1.05 ≈ 31.9 s (observed 33.97 s), and at 32K as ≈10.2 s (observed 10.59 s). G1/G2/G4 (full-sequence, tq = tk = 65408 → 34 GB hashed) explain the 62 s runs.
- Local check: on this sandbox CPU, cast + `tobytes` + SHA-256 alone runs at 0.30 GB/s, so about 1 GB/s on the H100 host including D2H is plausible.
- The same tax is in every HHSA prefill since Phase D, including Request X's 45 s @64K and the dense-graph helper's 15.9 s. It also sits on the dual-KV (Qwen) branch (`:1265-1363` → `:1424`).

**Fix (G3′):** this is the single most valuable P2 change and it is numerically a no-op.
- On the dense-prefill branches (`:1087-1200` and `:1265-1363`), do not build `valid`. Pass `keep_mask=None`.
- Set `eff_tokens = sel_tok_last = tk` analytically and `digest = f"dense_causal:{tk-tq}:{tq}:{tk}"`.
- Replace `nan_inf` with a device accumulator `self._prefill_nonfinite += (~torch.isfinite(out)).sum()` and read it once in `release_prefill_staging()`.
- Gate the full audit behind `self.audit_prefill_masks=False`.
- CPU test: G3 and G3′ must give **bitwise-identical** last logits, static caches and indexer caches on a tiny model.

Prediction [D]: G3′ @64K ≈ 11.6 s + about 0.3–1 s (extra K-projection in `_shared_proj_from_hidden`, staging copies, INT8 write, indexer append). That is roughly 1.03–1.10×, which **passes ≤1.15×**. Peak ≈ G0 − ~1 GiB: no 256 MiB mask, and no HF `repeat_kv` of K/V to 16 heads (2 GiB at 64K).

Why G0 repeats K/V [V]: `transformers/integrations/sdpa_attention.py:42-51` in the local 5.24 venv uses native GQA on CUDA only when `attention_mask is None and D ≤ 256`. With a chunked-prefill mask and D=512, it always calls `repeat_kv`. The same file's comment says masked GQA on CUDA falls back to the MATH kernel.

That matters for G3's own call, `native_causal_sdpa_prefill` (bool mask + `enable_gqa=True` + D=512). [G] It might be dispatching to MATH, but G3's peak memory (+333 MiB) rules out MATH's `[1,16,4096,65536]` score materialisation, and the audit arithmetic leaves no unexplained time. Most likely this torch build handles it efficiently, but the U1 probe (§5) must confirm it before relying on G3′. If the probe says MATH, use G5.

### 2.2 G5: mask-free 2-part attention with exact LSE merge

Use G5 if G3′'s masked `enable_gqa` SDPA dispatch turns out to be slow. Probe that first (§5, U1). This is G3′ with `native_causal_sdpa_prefill:89-109` replaced, which today builds a `[Tq,Tk]` bool mask and calls SDPA with `enable_gqa=True`.

Definitions: q ∈ [1,Hq,T,D], history K_h/V_h = staging[:, :, :P], current K_c/V_c = staging[:, :, P:P+T], R = Hq/Hkv (16 on Gemma full layers).

- **Part 1 (prefix, no mask):** pack-GQA `q_p = q.contiguous().view(1, Hkv, R·T, D)`. Row r·T+t of KV head g is Q-head g·R+r at query t, which matches HF `repeat_kv`'s `h // R` mapping. Call `aten._scaled_dot_product_efficient_attention(q_p, K_h, V_h, None, True, 0.0, False, scale=s)`. This gives o₁ and ℓ₁, and K/V are read once with zero repeat. With Hkv=1 and R·T = 65536 rows, there are about 1–2K query tiles, so occupancy is fine.
- **Part 2 (current chunk, causal):** K_c/V_c `repeat_interleave(R, 1)` costs only 64 MiB each at T=4096. Call `aten._sdpa_efficient(q, K_c', V_c', None, True, 0.0, True, scale=s)`. Square T×T means top-left causal equals bottom-right causal. This gives o₂ and ℓ₂. Do not pack Part 2: packed rows mix positions, so `is_causal` on the packed M axis would be wrong.
- **Shape fixes:** `o₁ = o₁.reshape(1,Hq,T,D)`. The output is a transposed BMHK view, so use `.reshape`, never `.view`. `ℓ₁ = ℓ₁[..., :R*T].reshape(1,Hq,T)` and `ℓ₂ = ℓ₂[..., :T]`. LSE is padded to a multiple of 32 on M.
- **Exact merge** (natural-log LSE of scaled logits, same `scale` in both calls):

$$o=\frac{e^{\ell_1-m}o_1+e^{\ell_2-m}o_2}{e^{\ell_1-m}+e^{\ell_2-m}},\; m=\max(\ell_1,\ell_2)\quad\Longleftrightarrow\quad o=o_2+\sigma(\ell_1-\ell_2)\,(o_1-o_2)$$

  In code: `w = torch.sigmoid(l1 - l2).unsqueeze(-1)`, then `out = (o2.float() + w*(o1.float() - o2.float())).to(bf16)`. When P = 0, return o₂.
- **Exactness:** this matches one softmax up to fp32 merge rounding, plus one extra bf16 rounding of o₁ and o₂. It is not bitwise identical to G0, and neither is G0 across chunk sizes. Measure the noise floor as `max|logit(G0_c4k) − logit(G0_c8k)|`. The F2 JSON shows 0.56–0.69 for all HHSA designs against G0, and that has never been calibrated against a G0-vs-G0 floor.
- **D=512 compatibility:** only EFFICIENT_ATTENTION and MATH accept D=512 (Request X probe, `p2_strong_dense...json:/metrics/sdpa_backend_probe`). Flash (FA2, ≤256) and cuDNN (≤256) do not. The aten op signature is `(q,k,v,attn_bias,compute_log_sumexp,dropout_p=0.,is_causal=False,*,scale=None) → (out,lse,seed,offset)`. It needs last-dim contiguity and `D % 8 == 0`.
- **Memory:** transients are the Part 2 repeat (128 MiB) and fp32 merge temporaries (about 3×128 MiB). Do the merge in place on o₂ to cut that. The total is still below HF's 2 GiB `repeat_kv`.
- **Staging:** the full-history BF16 K and V staging (1.07 GiB at 64K) duplicates what G0's `DynamicCache` holds, so it is not extra relative to G0. It is still avoidable at half the cost because Gemma 4 has K=V: stage only `v = rmsnorm(p)` [1,1,S,512] and form `k = rope(v · k_norm_w)` per history tile on the fly. That is about 0.5 GiB at 64K, and RoPE/norm costs O(S) per chunk. Release in `release_prefill_staging()` with `del` (already done) and never keep it into decode.

### 2.3 G6: offset-aware fused causal Triton kernel at D=512. **Do not spend Phase G money on this.**

- A D=512 FA-forward does not fit cleanly on SM90. With BLOCK_M=64 the fp32 O accumulator alone is 128 KB of registers per CTA (spills), and a 64×512 K/V tile in bf16 is 64 KB each, which leaves no room for pipelining.
- Workable variants all cost efficiency: BLOCK_M=32, or splitting D_v across 2 CTAs (QKᵀ computed twice).
- "Offset-aware" just means `q_pos = P + m`, masking only diagonal tiles and skipping tiles with `k_start > q_end`.
- Expected throughput is at or below CUTLASS mem-eff, which is already the G0 kernel. The win is unlikely and the build–debug loop is GPU-expensive. Allow it only if the CPU `TRITON_INTERPRET=1` tests pass and it costs ≤1 min of GPU microbench.

### 2.4 G7: native HF attention plus a parallel compressed cache (the most robust ≤1.15× design)

- Keep the adapter **uninstalled** during prefill and run exactly the G0 code path (HF `DynamicCache`, chunk 4096, `logits_to_keep=1`).
- Register hooks on the 8 full layers:
  - `self_attn.k_proj` forward hook: output p [B,T,Hkv·D] (raw, pre-norm, pre-RoPE). View it as [B,Hkv,T,D] and write it into `KiviSharedProjectionKVCache` via the existing `prefill_chunk/commit_shared_proj_write` (INT8, bounded per chunk). This also removes the duplicate K-projection in `_shared_proj_from_hidden` (`hybrid.py:75`).
  - `self_attn` forward pre-hook with kwargs: take `hidden_states` and call `append_indexer_keys_chunked(...)`.
- After the last chunk, copy the SWA tail into the static rings at slot `pos % W` for pos ∈ [p_len−(W−1), p_len). Set static/indexer lengths, then `del past_key_values`. That is the "immediate release": BF16 history only ever exists inside HF's own cache, as in G0. Then install the adapter and capture the graph.
- Invariants to assert:
  1. Last prefill logits are **bitwise equal** to G0 (diff == 0.0). This is the strongest exactness evidence available.
  2. The ring layout matches what the bridge would have built. Run a CPU test with tiny W=16 and a prompt of more than 3W.
  3. 128-token eager-vs-graph parity is 0.0.
  4. ΔNLL on the 4 docs stays within noise of G3′.
- Expected: G0 × 1.02–1.05. Peak ≈ G0 + INT8 cache (≈0.5 GiB @64K) + indexer cache.

### 2.5 Timing and memory protocol for P2

- Wall time (authoritative):
  ```python
  torch.cuda.synchronize(); t0 = perf_counter(); e0.record(); <prefill>; e1.record(); torch.cuda.synchronize()
  wall = perf_counter() - t0; gpu = e0.elapsed_time(e1)
  ```
  Flag any run with `wall − gpu > 5%` as host-stalled. The audit tax would have shown up this way.
- Per-component breakdown: record `torch.cuda.Event(enable_timing=True)` pairs into preallocated lists around SDPA, INT8 write and indexer append. Never call `perf_counter` without a sync, and resolve the events after the final sync. Delete or rename the current `breakdown_ms`; it is misleading.
- Memory: warm rep 2 after `reset_peak_memory_stats`. Report `peak_alloc − weights_alloc` and `max_memory_reserved`. Claim the final memory numbers only from fresh processes (P7).
- Skip `G0_full` at 64K: it is known (36 s, 67 GB) and caused the OOM in `close_f.log`. Skip G1/G2/G4.

---

## Q3. 128-token GPU-resident exact-reset verification and direct E2E

Issues found in `unified_production_runner.py` and `whole_model_cuda_graph.py`:

1. **[V] The determinism check is partial.** `bench_formal_speed` compares only the first 8 tokens of the timed trials (`:516-523`), and never compares against eager. Bugs that appear after token 8, such as the KIVI group flush, the indexer block completion every 4 tokens, or the partial-block boundary when `p_len % 4 ≠ 0`, can escape.
2. **[V] The fallback ledger check is vacuous under graph.** `kernel_ledger` is Python-side, and replays run no Python. `forbidden_fallbacks == 0` is therefore trivially true for graph arms (`:525-527`). Use the ledger snapshot taken **during capture** (warm-up plus capture pass) as the authoritative fallback evidence.
3. **[V] A latent crash.** `runner.step(..., require_cuda_graph=False)` on CUDA without a captured graph falls through to `self.graph.replay()` on `None` (`whole_model_cuda_graph.py:206-210`). Raise explicitly.
4. **[V] The bounded snapshot design is sound for Gemma:**
   - SWA ring cloned and `copy_` restored (`universal_static_cache.py:622-625`, `:659-662`);
   - KIVI sink/ring plus host and device lengths;
   - indexer partial sums plus host and device counters (`incremental_block_indexer_cache.py:346-360`);
   - `reset_position_buffers` re-syncs device counters from host after restore (`whole_model_cuda_graph.py:128-135`).

   It relies on the invariant that regions below the prefill frontier are append-only. Two parts are not covered by any test:
   - The SWA ring wrap is not exercised by 128 (or 512) tokens because W=1024. Add a CPU test with W=16, ≥3 resets and more than 2W decode steps.
   - Regions at or above the frontier (`block_keys[nb:]`, quantized groups ≥ `quant_len`) are rewritten each trial and must be deterministic. Triton top-k uses atomics (`kernels/triton_exact_topk.py`). Check that ties cannot reorder candidates in a way that changes the output.
5. **[V] Graph memory numbers are not interpretable.** `graph_memory_ownership` deltas in the same process are meaningless (`allocator_reserved_delta_bytes = −2.2 GB` in F1). P7 must use fresh processes.

### Verification protocol (keeps timed loops clean)

- Trial order per arm: `V0 (verify) → W×3 (warm-up) → T×5 (timed) → V1 (verify)`, with `restore_prefill_snapshot()` and a device sync before every trial.
- In V trials only, after each `runner.step`, run `tok_buf[s].copy_(runner.static_next_token.view(()))` into a preallocated `torch.empty(128, dtype=long, device)` buffer. The extra kernel is never inside timed trials.
- At the end of a V trial, clone `static_logits`. Take a **state digest**: for each mutable buffer (SWA rings, `sink_p/ring_p`, `total_len_buf/quant_len_buf`, written quantized slices `[quant_len_prefill : quant_len_prefill+128+G]`, indexer `partial_sum/partial_sq_sum`, `block_keys[nb : nb+33]`, counter buffers, `static_pos_ids/static_cache_pos`), store a clone. Compare with `torch.equal` on GPU; only the Python bool crosses to host.
- Pass conditions:
  - `torch.equal(tok_V0, tok_V1)`, `torch.equal(logits_V0, logits_V1)`, and all state digests equal.
  - Post-restore check before T1 and after T5: live bounded buffers `torch.equal` the snapshot tensors (restore idempotence).
  - `tok_V0 == eager-session 128 greedy tokens`, and teacher-forced logits max-diff eager vs graph == 0.0. This already holds at 32K/64K for K=4096.
  - Timed trials: keep the first-8-token check, which costs no extra kernel beyond the existing `.item()`.
- Timing: keep per-step `sync + perf_counter` for formal TPOT (consistent with all prior numbers). Also report trial-level CUDA-event TPOT (`e0` before step 0, `e1` after step 127, one sync) for both arms. The per-step sync adds about 10–20 µs per step to every arm equally.

### P4: direct Dense vs HHSA E2E

- Run one 512-token greedy generation per arm and record a CUDA event after steps 32, 128 and 512. Report E2E(n) = prefill_wall + event-measured decode(n). These are real measurements from one run, not extrapolations, and they save about 2/3 of the time compared with three separate runs.
- Arms at 32K and 64K:
  - Dense: G0 chunked-4k prefill + best validated dense graph (packed vs split-KV).
  - HHSA: G3′ or G7 prefill + Stage-4 K=4096 graph.
- Same prompt, same cap, same process. The earlier F2 "E2E" numbers include the 19 s audit tax and had no dense counterpart.

---

## Q4. Qwen3.5-9B 32K K=8192 portability

Is `.reshape` at `:210` sufficient? **For the crash, yes.** For a clean result, no. Fix all of these:

1. **`streaming_prefill.py:211`:** `lse_h_pack[:, :, :n_rep*tq].view(b,hq,tq,1)` fails when `n_rep·tq % 32 ≠ 0` (padded LSE stride). Qwen (n_rep=4, chunk 2048, last chunk 1920) happens to be safe; any tq not divisible by 8 crashes. Change it to `.reshape`.
2. **`run_phase_d:232-251`, 2-pass prefill on one bridge.** `sc.reset()` and indexer reset do not touch `br._conv_states/_recurrent_states/_state_counts`. On pass 2, GDN chunk-0 receives `initial_state = pass-1 final state`. The cache used by the timed HHSA decode is then wrong (TPOT is unaffected, correctness is not). Create a new `UniversalHFCacheBridge(sc)` per pass, or clear the three dicts.
3. **`universal_static_cache.py:993-1011`:** `update_recurrent_state` and the decode branch of `update_conv_state` reassign dict entries to fresh clones. Eager mode works. **Graph mode would freeze GDN state:** the graph reads the tensor that was in the dict at capture, while replays write into a graph-pool clone that the dict now points to; restore then `copy_`s into that clone, which the graph never reads. Fix by copying in place when shape and dtype match:
   ```python
   cur = self._recurrent_states.get(key)
   if cur is not None and cur.shape == x.shape and cur.dtype == x.dtype: cur.copy_(x)
   else: self._recurrent_states[key] = x.detach().clone()
   ```
   Note that 5.24's decode conv path, `causal_conv1d_update`, already updates `conv_state` in place (`modeling_qwen3_5.py:236-248`). Until this fix exists **and** 128-token eager-vs-graph parity is 0.0 on Qwen, report Qwen speed as "accelerated eager (Triton fast decode), not graphed". The F3 code already says this at `run_phase_f:1172`.
4. **Chunked-prefill conv left context.** The bridge's prefill `update_conv_state` returns `hidden_states` only. HF 5.24 expects `cat([conv_state, new])` and slices `[-seq_len:]` after the conv (`modeling_qwen3_5.py:584-596`). Every 2048-chunk boundary therefore zero-pads k−1=3 tokens of the causal conv in every GDN layer, on both HHSA arms and FULL_INT8. The dense reference uses HF's own cache, so this biases ΔNLL slightly. [G] Verify the H100 image's transformers version first: the line numbers in `close_f_v2.log` differ from the local 5.24. Fix by returning `torch.cat([prev, hidden_states], -1)` when `prev` exists, and add a CPU test comparing bridge-chunked and HF-chunked logits on a tiny Qwen3.5 config.
5. **Dense `exact_reset=False`.** Fix `_snapshot_hf_dense_cache` / `_restore_hf_dense_cache`:
   - Iterate `cache.layers`.
   - For layers with `keys`: keep the current logic.
   - For `LinearAttentionLayer` and `LinearAttentionAndFullAttentionLayer`: snapshot `{i: t.clone()}` for each `conv_states[i]` and `recurrent_states[i]` whose `is_*_initialized[i]` is true, plus the `has_previous_state` flags, and restore with `copy_`.
   - Keep the old root-attribute path for older transformers versions.
6. **K mismatch.** F3's speed arm used K=4096 (`run_phase_f:1160`), but Qwen passes quality only at K=8192 @32K. Phase G must time K=8192.
7. **Token-length assertion.** Docs are filtered by Gemma token count (`min_gemma4_tokens`) but tokenised by Qwen with `max_length=32768`. Assert `input_ids.shape[1] == 32768` per doc, or `[:, -sl:]` silently shortens.
8. **The audit tax (§2.1) also applies to Qwen's dual-KV prefill** (about 5 s per prefill pass at 32K). Apply G3′ there too.

---

## Q5. Budget and execution plan ($3.60 active, $4.50 hard cap)

### Before any GPU time (CPU only, $0)

1. Implement and unit-test: G3′ (bitwise-equal test), dense-graph routing plus the fail-closed asserts, the split-KV dense variant (CPU fallback path uses math with an explicit LSE reference), G5 merge (test against a fp32 single-softmax reference on CPU via the math path), G7 hooks plus ring layout test, the Qwen fixes 1–5, and V-trial verification.
2. Run `run_phase_f_cpu_dry_run`-style full-pipeline dry runs with tiny random Gemma4/Qwen3.5 configs **with every Phase G unit enabled**. The F3 `.view` crash would have been caught here.
3. Pre-build the per-unit cost table from measured Phase F timings (below). Write every result as one JSONL line per (unit, arm, doc) with `fsync`. Resume key: `(unit, arm, doc_id, seq_len, ckpt_sha, canonical_cfg_sha)`.

### GPU timeline (estimates; Phase F measurements in brackets)

| # | Unit (atomic per doc/arm) | Est. min | Notes |
|---|---|---|---|
| U0 | Boot, env manifest, Gemma download+load (start Qwen download **in background**) | 5.0 | [F0 est. 4] |
| U1 | SDPA backend probe on exact G3/G5/split-KV shapes + `torch.profiler` kernel names for one 64K chunk | 0.5 | Decides whether G5 is needed |
| P4a | Dense TPOT @32K: packed-graph, split-KV-graph, HHSA K4096 graph, interleaved, V-trials, parity vs HF eager | 3.0 | p_len=32640 for all |
| P1 | 64K Stage-4 K=4096 same-graph: 4 docs (dense ref with 4k chunks ~23 s/doc + HHSA G3′ session ~18 s/doc) + formal speed + V-trials | 4.0 | ~7 min without G3′ |
| P4b | Dense TPOT @64K (packed, split-KV) + E2E 32/128/512 @32K & 64K (one 512-tok run per arm) | 4.5 | |
| P2 | 64K: G0_c4k, G3′, G5, G7 (2 reps each, event + wall timing, last-logit diff incl. G0_c4k vs G0_c8k noise floor) | 3.0 | Drop G1/G2/G4/G0_full/G6 |
| P5 | Audited retrieval | 3.0 | [G] size unknown; cap by guard |
| — | Exit the Gemma process (frees GPU) | | |
| P3 | Qwen3.5 32K: load (prefetched) + dense eager (fixed snapshot) + HHSA K=8192 eager-fast (fixed bridge) + 128-tok determinism | 3.5 | Quality already SCREENING_PASS |
| P7 | Fresh-process memory: 4 subprocesses (G0, dense-graph, HHSA G3′/G7 K4096, HHSA idle) @64K | 3.0 | Weights from page cache |
| Z | Artifact sync to durable storage, verify checksums, teardown | 2.0 | Sync also after every unit |
| | **Total** | **≈31.5 min ≈ $2.49** | +25% contingency → ≈39 min ≈ $3.10 |

Ordering logic:
- The high-value, low-risk Gemma units run first: P4a then P1. G3′ is numerically identical, so P1 does not depend on P2's outcome.
- New code (G5, G7, split-KV) is isolated per arm with `try/except` and a per-arm timeout, so a failure records `FAILED(reason)` and moves on.
- Models are grouped to avoid reloads. P7 runs after the main process exits.

**Wall-time guard (fixes the over-pessimistic Request X P7 skip):**
- `deadline = instance_start + hard_cap_seconds − reserve`, with `reserve = 150 s` for sync and teardown, anchored to the instance creation time passed from the launcher (not script start).
- Before each doc or arm, `pred = 1.25 × EMA(measured cost of this unit)`. For the first item, use the Phase F measurement × 1.5. Skip with `SKIPPED_BUDGET` if `now + pred > deadline`.
- Wrap the whole script in `timeout --signal=TERM` set to the hard cap minus 3 min, with a SIGTERM handler that flushes JSONL.
- Stop launching new units at the $3.60 mark. Spend the margin up to $4.50 only on finishing an in-progress mandatory unit.

### Stage-5 factorial (T0..T4): it is **not** confound-free [V]

`long_context_curriculum.py:64-103` vs the F5 runner `run_phase_f:~905-915`:

- **Two inconsistent definitions.** For example, T1 is 8 docs / 64 queries / 160 steps in `CONTROLLED_STAGE5_ARMS` but 6 / 48 / 100 in the F5 runner, and T3 differs as well. Keep a single source of truth.
- **T1 vs T2 change length *and* corpus** (legacy v3 vs v4+v3). Fix: same document pool, with only the truncation length different.
- **T3 changes length schedule, domain mix (+30% code), LR schedule (1.2e-4→8e-5 vs 1e-4), queries per step (32–64 vs 64) and doc count together.** Its effect cannot be attributed to code.
- **T4 changes queries (128), docs (4), LR (9e-5) and mixture (code) together with "hard-query" sampling.**
- **What is matched is unstated.** Steps are matched, but tokens and FLOPs are not (64K steps process 2× tokens). State it, e.g. "matched supervised-query count".
- **One seed per arm, 4 eval docs:** there is no estimate of training variance, and doc-bootstrap CIs ignore seed noise.
- **The eval docs are the 4 Request-X exploratory docs**, already used for many decisions, which adds selection bias. Use fresh dev_long_v4 docs fixed before training, and held-out code docs that are disjoint from `train_v4`.
- **Checkpoint selection on `cal_val`** must use the same rule and step grid for every arm.
- **Clean design:** a 2×2 of length {32K, 64K} × mixture {EN+JA, EN+JA+Code}, with identical LR schedule, steps, queries per step, doc pool (same docs truncated) and seeds. Treat hard-query sampling (T4) as a separate single-factor contrast against the matching 2×2 cell.

Budget verdict: even one 64K arm costs several minutes of GPU. **Defer Stage-5 to the next request.** Phase G's money buys the baseline and prefill corrections that decide whether the paper's speed claims stand at all.

---

## Scientific cautions to put in the Phase G report

- Request Y's reported decode speedups (vs 54.4 ms) are inflated by about 24% compared with Request X's real graph baseline (44.0 ms). Against a correctly parallelised D=512 dense decode, they may fall to ≤1× (§0.2). Report memory savings separately from speed.
- The SCREENING_PASS gate uses mean ΔNLL. Several arms show **negative ΔNLL together with poor top-1 and KL**, for example Stage-0 32K pg19 K=512: ΔNLL −0.069, top-1 0.49, KL 0.78. Negative ΔNLL with large KL is not "better than dense". Add KL and top-1 non-inferiority bounds to the verdict engine before Phase G verdicts.
- `max_last_logit_diff_vs_g0` of 0.56–0.69 for all HHSA prefills is reported without a G0-vs-G0 noise floor. G7 should give 0.0 and make the issue moot.
