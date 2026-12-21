# Independent Adversarial Review — `/home/k_kubota/HHSA` (Read-Only)

**Bottom line:** Two core roadmap premises fail basic Amdahl/VRAM arithmetic on Qwen3.5-9B and Gemma 4 12B at `batch=1`, and **15+ concrete bugs** (verified live on CPU against HEAD `ca030ce` + current uncommitted working tree) break `Gemma4Unified`+KIVI prefill, KIVI numerical stability, P1 calibration optimality, cost modeling, INT8 memory savings, and formal-gate auditing. **Do not spend GPU budget on P1–P3/12B until P0/adapter/KIVI blockers are fixed and the `batch=1` VRAM/TPOT objective is reframed.**

---

## 1. Broken Roadmap Premises (System-Level Falsification)

1. **Amdahl wall on `batch=1` BF16-weight 64K–128K TPOT & Peak VRAM (Qwen3.5-9B & Gemma 4 12B):**
   - **Measured H100 Qwen3.5-9B evidence** (`runs/phase8_lor_h100/p8b_64k_c3_arm8a_adaptive_mean10k_splitk16/` & `p8b_128k_c3_arm8a_k32k_splitk16/p8b_formal_gate_summary.json`):
     - **64K:** Dense `peak_vram_mib = 27,820.9`, `kv_cache_mib = 2,099.2` (**7.5%** of Peak VRAM). HHSA `meanK=10.2K` had `kv_cache_mib = 2,099.2` (**0% KV cache reduction**) and `peak_vram_mib = 27,846.2` (**+25.3 MiB higher than Dense**).
     - **128K:** Dense `peak_vram_mib = 37,602.4`, `kv_cache_mib = 4,147.2` (**11.0%** of Peak VRAM). Prefill activations added `+9.8 GiB` from 64K→128K vs `+2.05 GiB` KV.
     - **Max possible KIVI Peak VRAM saving at `B=1`:** Compressing Main KV by ~60% (K8V4) cuts total Peak VRAM by **≤4.5% (64K) – 6.6% (128K)** on Qwen3.5-9B, and on Gemma 4 12B (`L_full=8, Hkv=1, D=512` → `16 KiB/tok` = `1.0 GiB` @64K / `2.0 GiB` @128K vs `22.3 GiB` BF16 weights) by **≤2.5–4%**. Requiring "major total Peak VRAM reduction" at `B=1` with BF16 weights + unchunked prefill is physically impossible—Phase 6's `-42.6%` came from Qwen3-0.6B (1.2 GB weights, 28/28 full-attn layers), which does not transfer to 9B/12B hybrid models.
     - **TPOT ceiling:** Dense TPOT grew only `+1.67 ms` (`10.70 → 12.37 ms`) from 64K→128K (+2 GiB KV). All 8 full-attn layers' Dense KV scan is only `~1.7 ms` @64K (16% of TPOT) and `~3.3 ms` @128K (27%). On `K=16K` BF16 (`~0.4 ms` KV read), KIVI K8V4 saves **≤0.25 ms (~2% TPOT)**—easily erased by dequant/metadata/Split-K overhead.
   - **Historical inconsistency:** `STATUS.md:69` and `docs/phase8b_kivi_...md:302` report `"KV -37.5%"` for 64K `meanK=10,240`, conflating selected **K-read budget** (`10240/16384`) with KV cache VRAM (`0%` saved). Every H100 Phase 8B speed run used `gen_tokens=24..32, repeats=1..2` (not protocol `128 / 5`). In Phase 6 32K JSONs (`e2e_bench_qwen3_06b_p5_triton_kivi_k{8,4}v4_s42.json`), TTFT was **0.896× (11.5% slower than Dense)**, and K4V4 beat K8V4 decode by only **+0.7%** (`1.388×` vs `1.379×`), showing decode was not key-bandwidth-limited.
   - **Implication:** HHSA+KIVI delivers major system VRAM/TPOT wins on 9B/12B hybrids only with **`B >= 8–32`**, **real W4A16/Q4_0 weights**, **chunked prefill**, or **`>=256K` context**—yet `KiviStaticCacheLayer` (`hybrid_kivi_static_cache.py:106`) and `StaticIndexerKVCache` hard-reject `B != 1`, and real Q4_0 is unimplemented.

---

## 2. Verified High-Severity Code & Math Failures (Live CPU-Reproduced)

### A. `Gemma4Adapter` vs Actual `transformers 5.24.0` `modeling_gemma4_unified.py`
1. **Prefill HARD CRASH on real 12B class `Gemma4UnifiedForConditionalGeneration` (both `sdpa` & `eager`) + `Gemma4UnifiedForCausalLM` (`eager`) with `HybridKiviStaticCache`:**
   - `KiviStaticCacheLayer.get_mask_sizes()` (`hybrid_kivi_static_cache.py:273`) returns `(max_cache_len, 0)`. `Gemma4UnifiedModel.forward` (`modeling_gemma4_unified.py:1182`, `use_bidirectional_attention="vision"`) always builds a 4D mask `[1, 1, Tq, max_cache_len]`, while `KiviStaticCacheLayer.update()` returns `key` of length `tk = Tq`. `hybrid.py:110` runs `.expand(batch, tq, tk)` → reproduced `RuntimeError: expanded size (32) must match existing size (128)`.
2. **HARD CRASH on `Gemma4Unified` whenever `num_kv_shared_layers > 0`:**
   - `Gemma4Adapter.install()` (`hybrid.py:362`) unconditionally installs `_passthrough_kv_shared_inputs` (6 positional args, returns 4-tuple with `per_layer_inputs`), whereas `Gemma4UnifiedTextModel.forward` (`modeling_gemma4_unified.py:644`) passes 4 positional args and unpacks a 3-tuple → reproduced `TypeError: missing 1 required positional argument: 'logits_to_keep'`. Missed by `test_gemma4_unified_adapter.py` only because `num_kv_shared_layers=0`.
3. **Silent wrong `query_positions` on `StaticCache` without explicit `cache_position` kwarg:**
   - `Gemma4UnifiedTextModel.forward` computes `position_ids` from `cache.get_seq_length()` and never passes `cache_position`. `hybrid.py:117-120` falls back to `key_positions[:, -tq:] = [[max_cache_len - 1]]` → reproduced `[[60,61,62,63]]` on 4-token prefill and `[[63]]` on step-4 decode (`max_cache_len=64`), corrupting Indexer RoPE/causal masking.
4. **Registration/QAT gaps:** `gemma4-12b-qat` is absent from `HOSTS` (`phase7_portability.py:35`); `load_host_backbone` loads full `AutoModelForImageTextToText` (including vision/audio towers). Docs correctly flag `*-qat-q4_0-unquantized` as BF16 (`quantization_config=None`), not Q4_0.

### B. KIVI K8V4/K4V4, Numerical Stability, INT8 Indexer, Split-K & D512
5. **KIVI FP16 scale underflow → `0.0` → `NaN`/`Inf` quantization corruption** (`quantized_kv_cache.py:155,176,237`; `triton_kivi_static_graph.py:159-160,254,302`):
   - `clamp_min(1e-8).to(float16)` underflows to exact **`0.0`** (FP16 min positive subnormal is `2^-24 ≈ 5.96e-8`). Reproduced: constant/zero/tiny-range (`Δ=5e-6 → Δ/255=1.96e-8`) groups yield `scale_fp16=0.0` and `(x - zp)/0.0 = NaN/Inf` (undefined `uint8` cast in Triton `_rint_f32`). Also BF16 values `>65504` (e.g. `70000`) overflow `zp_fp16` to `inf` → non-finite dequant output. Fix: clamp `>= 1e-4` (or `torch.finfo(float16).tiny` = `6.1e-5` after cast) and store scale/zp in `bfloat16`/`float32`.
6. **`HybridKiviStaticCache` omits ALL sliding-window KV bytes** (`hybrid_kivi_static_cache.py:483,528,550`):
   - `total_live_bytes()` / `detailed_memory_breakdown()` sum only `KiviStaticCacheLayer` + `LinearAttentionCacheLayerMixin`. Reproduced on 12B-like config: `40,960 B` of `StaticSlidingWindowLayer` omitted (`0 B` reported); on 12B (40 SWA layers, `Hkv=8, D=256, W=1024`), ~320 MiB is invisible.
7. **INT8 Indexer dual-retains BF16 + INT8 caches, ignores `enforce_sink_in_sel`, and misses fallbacks** (`hybrid_static_graph.py:411-460,586-630,826`):
   - `use_int8_indexer=True` STILL allocates and updates full BF16 `StaticIndexerKVCache` on every leader PLUS `StaticPrePaddedInt8KeyCache` + `CommonSelectionWorkspace` (reproduced: `2,368 B BF16 + 2,284 B INT8`, **~2× Indexer VRAM** instead of saving memory).
   - `StaticFusedSparseBackend` never increments `silent_fallbacks` when `fused_int8_tc_indexer_select` falls back to CPU/PyTorch **FP64** matmul (`triton_int8_indexer_selection.py:116`), hardcodes `TC_BLOCK_M=16` (fails if `H_idx > 16`), and `enable_partial_graph=True` omits `kivi_cache=` (`:826-833`), silently bypassing KIVI.
   - `approx_hierarchical` (`triton_fused_selection.py:1101-1103`) computes **both** `approx_top_c` and full `exact_top_c` every step, making it strictly slower than `exact`.
8. **`KiviSharedProjectionKVCache` (D512) under-reports INT4 memory by 1.93× & isn't graph-safe/wired** (`triton_d512_kivi_shared_kv.py:195-204,260-305,344-348`; `phase8c_runtime.py:599,717`):
   - Allocates `bits=4` unpacked in `int8` (1 B) and scales in `float32` (4 B), but `memory_bytes()` claims `0.5 B` and `2 B` (reproduced: reports `365,568 B` vs `704,528 B` actual). `append_shared_proj_token` uses Python `while` + `torch.arange` (not CUDA-Graph safe). `Phase8CAdapterBackend` raises `NotImplementedError` on `kivi_cache` and re-quantizes full INT8 history every 4 tokens (`O(S)`). `StaticFusedSparseBackend` does not wire D512 shared-KV at all.

### C. `kivi_cost_model.py` & KIVI/Roofline Analysis (Still Broken in Working Tree)
9. **Four concrete math bugs** (even after concurrent working-tree edit fixing `4*read_len*D*Hq`):
   - **Leader Indexer scans `S_blocks`, not `C_blocks`** (`kivi_cost_model.py:145-154`): uses `C_blocks` (only true for rerank followers!), underestimating leader scan by `S/C` (**8×** at S=128K, C=16K) and omitting the `O(S)` term in `break_even_context_len` (`:208-246`; true solve is `S* = (K·a_kivi + F_fixed)/(A - s_idx)`). Also `selection_flops` counts MACs (2× low).
   - **Indexer bytes multiplied by `H_idx`** (`:152,154`): actual Indexer keys are MQA (`H_k_idx=1`), overestimating Indexer cache reads by up to **16×**.
   - **`sink_residual_bytes` divided by `S`** (`:171`): yields `4.125 B` instead of `540,672 B` for 132 tokens at S=128K (**131,072× too small**).
   - **`kivi_metadata_bytes_per_kv_token` defaults to `0.0`** (actual reserved is `D/8` B/tok per `Hkv` for `G=64` FP16 scale+zp; sparse random loads in `triton_kivi_static_graph.py:423-432` can stream up to `4D` B of K metadata per token!). `KIVI_K8V4_INT8_ADAPTIVE` produces identical cost to `KIVI_K8V4_INT8`.
   - **Doc error-model conflation** (`docs/phase8b_kivi_...md:117`): writes `ε_total = ε_KIVI_K + ε_int8` for top-K selection noise, conflating Indexer keys (which drive top-K) with KIVI Main-KV keys (which never enter block selection).

### D. `auto_budget_calibrator.py` & `p1_auto_budget_calibrate.py` (Still Broken in Working Tree)
10. **Default `signal="output_rel_l2"` fails even on strictly convex non-uniform grids** (`auto_budget_calibrator.py:253,373-392`): ranks moves by raw `Δerr` instead of `Δerr / ΔK`. Reproduced on 3 strictly convex layers with geometric grid `(1,2,4)`, budget `6`: greedy picks `{0:4,1:1,2:1}` (`err=2.41`) vs DP `{0:2,1:2,2:2}` (`err=2.14`).
11. **`exhaustive_joint_kc_reference` picks invalid `C < K`** (`:1027-1055`, even after working-tree `max(C)>=max(K)` check): reproduced returns `K=8, C=2`.
12. **`CCurve.latency_ms` ignored in latency budget & `predicted_latency_ms`** (`:537-548,619-628`): reproduced selects `C=8` (`99 ms`) under `latency_budget_ms=5.0` and reports `predicted_latency_ms=1.5`.
13. **`_pareto_dominates` violates its docstring** (`:677-683,706-724`): maps `None` to `+inf`, so reproduced `ParetoPoint(q=0.8, lat=999)` dominates and drops `ParetoPoint(q=0.8, lat=None)`.
14. **Inverted/misindexed signals & missing P1 curve collector:** `leader_follower_drop` (`:268`) uses `lower_is_better=False` (rewards *worse* drop); `attention_entropy` (`:259`) rewards rising entropy; `cross_layer_coupling` (`:511-525`) indexes K-steps by `range(len(layers))`. In `p1_auto_budget_calibrate.py`, a bare JSON list `[...]` still bypasses provenance checks and gets stamped `train_corpus_v2/train` (reproduced); `data/train_corpus_v2/train.jsonl` is absent locally; **no GPU curve-collection script exists anywhere in the repo**.

### E. `p8b_formal_gate.py` & `staged_runner.py`
15. **`p8b_formal_gate.py` hardcoding & audit gaps:** hardcodes `DEFAULT_MODEL_KEY="qwen35-9b"` (`:71,2008`) and `DEFAULT_F2L={11:7,19:15,23:15,31:27}` (`:90,1980-1989`—crashes on Gemma 4); defaults `speed_gen_tokens=16, speed_repeats=2` (protocol says `128 / 5`); hardcodes `A100_80GB_USD_PER_SEC` (`:84`); `bf16` mode reports `gdn_state_bytes=0` (folded into `main_kv_cache_bytes`); `cuda_graph_mem_delta_mib` measures pre-warmup instead of `runner.graph_dedicated_*_mib`; `runner.capture()` mutates cache by 4 tokens without rollback; `bf16_leader_calls==0` is unchecked with `use_int8_indexer`; and `--skip-speed` skips **all** dispatch/dual-retention checks (NLL/retrieval never audit).
16. **`staged_runner.py` operational bugs:** `subprocess_executor` (`:169-173`) uses `Popen` without `start_new_session=True` / `killpg` (orphans GPU child processes on timeout); per-stage reserve check (`:303`) subtracts full `total_estimated` instead of remaining stages; `resume=False` (`:273`) wipes `runner_state.json` before checking output collisions (`:285`); `started_at` (`:305`) uses stale `previous` (records `completed_at`); zero actual P0–P3 commands/billing/VM teardown callbacks are wired.

---

## 3. Implemented vs Verified Status

| Component | Implemented | CPU-Verified | GPU-Verified (Current Code) | Key Missing / Broken |
|---|---|---|---|---|
| P0 Runtime Audit / INT8 / KIVI Split-K | Partial | Partial (mocked) | **No** | BF16+INT8 dual retention; FP16 scale underflow; partial_graph skips KIVI |
| P1 Auto K/C Optimizer + Curve Collector | Optimizer only | Synthetic only | **No** | **No curve collector**; convex non-uniform bug; C latency/joint `C<K`/Pareto bugs |
| P2 6-Way `arm8a`/`arm8c` + `p8b_formal_gate` | Qwen-only | Unit tests | **No** (hist. BF16 only) | Hardcoded Qwen9B/F2L; `gen=16,rep=2`; no audit on NLL/retrieval |
| P3 Staged A–G (`K8V4/K4V4+INT8+SplitK`) | Partial | No E2E | **No** | Not wired into `StagedRunner`; Amdahl ceiling at `B=1` |
| P4 `Gemma4Unified` + D512 + QAT Q4_0 | Adapter stub | Tiny `num_kv_shared=0` | **No** | Crashes w/ KIVI on `ConditionalGeneration` & `num_kv_shared>0`; Q4_0 absent |

---

## 4. Prioritized Recommendations (Implement / Simplify / Defer + Cost)

| Action | Priority | Item | Eng Cost | GPU Cost |
|---|---|---|---|---|
| **IMPLEMENT** | **P0 (Now)** | Fix KIVI FP16 scale underflow (`>=1e-4` or BF16/FP32 scale), `hybrid.py` KIVI mask slicing (`mask[..., :tk]`) + `Gemma4Unified` 3-tuple `_maybe_slice_kv_shared_inputs` + `cache_position` fallback, and SWA bytes in `HybridKiviStaticCache`. | 0.5 day | $0 |
| **IMPLEMENT** | **P0 (Now)** | Remove BF16 Indexer dual-retention when `use_int8_indexer=True`; fix `p8b_formal_gate` audits (run on NLL/retrieval, check `bf16_leader_calls==0`, remove Qwen9B hardcoding, fix `gen=128,rep=5` & `runner.graph_dedicated_*_mib`); fix `staged_runner` `killpg` + remaining-cost reserve check. | 1 day | $0 |
| **IMPLEMENT** | **P1** | Fix `auto_budget_calibrator` (`Δerr/ΔK` or exact DP—for 8 layers × 6 K-values, **exact DP takes <1 ms!** Why use suboptimal greedy at all?), fix `C>=K`, C latency, Pareto `None`, and build an actual `train_corpus_v2` curve-harvesting script. | 1 day | ~$2–4 (H100) |
| **SIMPLIFY** | **P1** | Replace 9 unvalidated P1 candidate signals with **2**: `output_rel_l2` (exact DP on `K`, joint DP/search on `(K,C)`) + optional `latency_ms` constraint. Delete broken `approx_hierarchical` (strictly slower than `exact`). Fix `kivi_cost_model.py` (`S_blocks`, `H_k_idx=1`, remove `/S` on sink/residual, add model-level Amdahl floor). | 0.5 day | $0 |
| **IMPLEMENT** | **P2 (High-ROI Pivot)** | Reframe P3 VRAM/TPOT goal around **batched serving (`B=8–32`)** and/or **chunked prefill** (or **real W4A16 weights**), where KV cache actually dominates VRAM/TPOT on 9B/12B hybrids. Run one clean H100 P0+P3 smoke (staged A/B/C/D/F, `K8V4` first) before any 6-way P2 matrix. | 1–2 days | ~$5–10 (approved) |
| **DEFER** | **Later** | **K4V4** (until K8V4 beats BF16 TPOT without quality drop), **D512 `KiviSharedProjectionKVCache`** (needs true INT4 bit-packing + Triton CUDA-Graph append before wiring), **Gemma 4 12B/26B/256K** (until E2B/Qwen P0+P3 pass and real W4A16/Q4_0 runtime exists). | — | $0 now |

**Grounded high-value novelty worth pursuing (over current ungrounded items):**
1. **Exact DP/MILP for layer-wise `(K, C)` with leader/follower coupling** (8–16 full-attn layers is tiny; eliminates greedy suboptimality completely at zero runtime cost).
2. **Batch-enabled (`B > 1`) `HybridKiviStaticCache` + chunked prefill + real W4A16 backbone** (the only regime where KIVI KV compression yields >25% Peak VRAM & >1.3× TPOT on hybrid 9B/12B models).
3. **Group-coalesced KIVI K-metadata loading** (currently sparse random token gathers read up to `4D` B of K scale/zp per token—exceeding the `1.5D` K8V4 payload; block-aligned KIVI group size `G = k * block_size` with block-level metadata reuse directly fixes KIVI decode bandwidth).