# R10 Technical Report: KIVI K8V4 Split-K Kernel Optimization & Next-Step `$3 / $5 / $10` GPU Plans (2026-12-21)

**Reference Implementation Preserved 100% Untouched:** `src/hhsa/kernels/triton_kivi_static_graph.py`  
**Two New Independent Optimized K8V4 Split-K Variants:** `src/hhsa/kernels/triton_kivi_static_graph_opt.py`  
- Variant 1: `triton_kivi_k8v4_opt_v1_quant_fastpath` (`BLOCK_K=32`, quantized-only fast-path predicate, single `D/2` packed V4 load + paired nibble unpack, zero BF16 re-round, `num_warps/num_stages` tuning)  
- Variant 2: `triton_kivi_k8v4_opt_v2_gqa_2head` (`2 Q heads / CTA` sharing ONE KV head → halves KV HBM loads & dequant ALU instructions, `128 CTAs` at `R=16` = 97% H100 SM occupancy!)  
**Empirical H100 Anchor (`diag_h100_kivi_splitk_micro_attribution.json`):**  
- **64K (`K=10,240`, Split-K=16):** BF16 = `83.65 µs/layer` vs K8V4 = `184.83 µs/layer` (`2.21× slower`; provisional break-even target `< 109.4 µs/layer`, assumes 8-layer additivity — must be verified in-graph!).  
- **128K (`K=24,576`, Split-K=16):** BF16 = `154.75 µs/layer` vs K8V4 = `410.11 µs/layer` (`2.65× slower`; provisional break-even target `< 360.7 µs/layer`).  
- **INT8 Selection Pipeline (`fused_int8_tc_indexer_select`):** `381.79 µs/leader` (64K) / `420.74 µs/leader` (128K).  
**Honesty Clause:** Source analysis & CPU parity tests CANNOT prove GPU speedup. All H100 latencies for Variants 1 & 2 remain **`[GPU-Required / Unverified]`** until benchmarked live on H100.

---

## 1. Comprehensive 17-Dimension Hardware & Triton Bottleneck Audit (Verified with Astra)

| # | Dimension | Reference `triton_kivi_static_graph.py` Bottleneck | Fix in `triton_kivi_static_graph_opt.py` (V1 / V2) |
|---|---|---|---|
| 1 | **Serial Softmax Loop Iterations (`BLOCK_K`)** | Caps `BLOCK_K=16` (`:980–981`) vs BF16's `BLOCK_N=64` → **4× more dependent serial online-softmax steps** (40 vs 10 @ 64K; 96 vs 24 @ 128K). | V1 raises `BLOCK_K=32` (halving serial loop deps; sweep `{16, 32}` on H100 to guard register spills). |
| 2 | **INT4 Unpack Instruction Count** | `:693–724` indexes packed uint8 bytes by `lane // 2`, logically loading each packed byte twice, shifting/masking, then re-rounding BF16→FP32. | Loads `HALF_D = D/2` packed uint8 bytes ONCE; unpacks low `(p & 0xF)` and high `((p >> 4) & 0xF)` nibbles directly in FP32 registers (zero BF16 re-round!). |
| 3 | **Dequantization Arithmetic** | Separate K & V BF16 re-rounds (`:645–648, 720–724`) + redundant per-element math. | Pure FP32 FMA (`code * sc + zp`) directly feeding dot-product & V accumulation. |
| 4 | **Memory Coalescing** | K8 is contiguous along `D=256` (coalesced), but 3-way sink/ring/quant conditional loads fire inside every tile even when 100% of slots are quantized. | Quantized-only fast-path predicate (`any_non_quant = tl.max(...) > 0`) skips sink & ring loads completely on 98%+ of tiles! |
| 5 | **Vectorized Load** | `BLOCK_D=256` uint8 K loads vectorize, while V4 `lane // 2` broke clean contiguous `D/2` loads. | Contiguous `offs_hd = tl.arange(0, D/2)` uint8 loads enable clean 128-bit coalesced transactions. |
| 6 | **Register Pressure** | `[16, 256]` FP32 tile = 32 regs/thread with 4 warps; naive `BLOCK_K=64` risks register spilling! | V1 uses `[32, 128]` split `acc_lo/acc_hi` & V2 keeps `BLOCK_K=16` with 2 Q-heads to stay below 128-reg spill cliff (must verify with `ptxas`/Nsight on H100!). |
| 7 | **Occupancy** | 16 Q-heads × 16 splits = 256 CTAs (2 waves on 132-SM H100); `R=32` regresses (`412 vs 410 µs`). | V2 launches `8 pairs × 16 splits = 128 CTAs` (**97% of 132 SMs in 1 exact wave!**). |
| 8 | **Warp Divergence** | Per-slot `is_sink / is_ring / is_quant` masking executes all 3 branches on every tile. | Tile-uniform `if any_non_quant:` hoists sink/ring out of the quantized hot path (zero warp divergence on quantized tiles!). |
| 9 | **Shared Memory & Pipelining (`num_stages`)** | No explicit `num_stages` in `:1039–1076` (Triton defaults). | Exposes `num_stages` (`1/2/3`) & `num_warps` (`4/8`) for H100 `cp.async` pipelining sweep. |
| 10 | **Tensor Core Utilization** | Decode `B=1, Tq=1` is GEMV (arithmetic intensity ~1–2 FLOP/B) — memory/ALU bound, NOT Tensor Core bound (`H_q/H_kv = 4 < 16` MMA M-tile). | V2's 2-head GQA sharing doubles arithmetic intensity per loaded KV byte without wasting 75% padded MMA lanes. |
| 11 | **Gather Pattern** | Indirect `token_slots` gather along sequence axis; adjacent 4 tokens inside each `r=4` micro-block are contiguous! | Contiguous `r=4` slots hit the same K8 quantization group (`group_size=64`) and L1/L2 cache line. |
| 12 | **Redundant Metadata Loads** | Loads `[BLOCK_K, 256]` FP16 K-scales & zero-points for every token even though `group_size=64` shares 1 scale across up to 64 tokens. | L1 cache coalesces shared group-scale addresses across contiguous `r=4` tokens; future V3 can pre-group by `k_grp`. |
| 13 | **Scale / Zero-Point Layout** | `kq_s` / `kq_z` `[1, Hkv, G, D]` FP16 (aligned along D); `vq_s` / `vq_z` `[1, Hkv, S, D/G]` FP16. | Identical memory layout preserved (100% backward-compatible with `HybridKiviStaticCache`, zero extra VRAM!). |
| 14 | **Split-K Reduction Overhead** | Stage 2 reduction over `R=16` is tiny (~5–8 µs); saturation at `R=16` confirmed empirically (`410 vs 412 µs` at `R=32`). | Reuses exact `KiviSplitKWorkspace` FP32 LSE reduction. |
| 15 | **GQA Reuse (`H_q=16, H_kv=4`)** | Reference kernel repeats EVERY K8/V4 gather & dequant **4×** for the 4 Q heads sharing one KV head! | **V2 processes 2 Q heads per CTA**, cutting KV loads & dequant ALU **in half** (can extend to 4 Q heads/CTA at `R=32`). |
| 16 | **INT8 Indexer Selection Bottleneck (`382–421 µs/leader`)** | Astra found `triton_int8_indexer_selection.py` only fuses score+pack; the bottleneck is multi-op PyTorch Q-quant + **global INT64 sorted `torch.topk`** (`triton_fused_selection.py:1106–1122`). | Next GPU kernel priority #2: replace global INT64 `torch.topk` with exact radix/histogram top-K + fused Q quantization (target `-50..120 µs/leader`). |
| 17 | **CUDA Graph Overhead** | Capturing static workspace + zero host syncs preserves exact replay; reserved VRAM rose `+36/+86 MiB` due to PyTorch caching allocator fragmentation during prefill/graph transition. | Add `torch.cuda.empty_cache()` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` verification in next GPU gate to verify **both** allocated & reserved peak VRAM drop! |

---

## 2. Next-Step Tiered GPU Experiment Plans (`$3 / $5 / $10` on 1× H100 VM @ `$4.99/hr`)

*(Remaining Org COMPUTE balance = `$81.70`; R7 spent `$2.40`, leaving `$7.60` within the original `$10` conditional window — **NO GPU will be launched without your explicit new approval!**)*

| Plan | Budget Cap | Wall Time on 1× H100 (`$4.99/hr`) | Exact Experiments Executed | Decision Gate / Scientific Payoff |
|---|---:|---:|---|---|
| **Plan A (`$3`)** | **`$3.00`** | ~30 min *(incl. 5m boot/model)* | 1) **R10 Kernel Micro-Bench + `nsys` In-Graph Profile**: Benchmark `ref` vs `opt_v1` (`BLOCK_K=16/32`, `warps=4/8`, `stages=1/2`) vs `opt_v2_gqa2` at 64K & 128K + numerical parity + CUDA Graph replay.<br>2) **R11 `2×2` De-Confounding Cells B & C** (64K, 8 books, `~7 min`): isolate `L3→L11` K-swap vs `C={8K,16K}→32K`! | Proves whether `opt_v1`/`opt_v2` crosses `< 109.4 / < 360.7 µs/layer` AND resolves the Stage 4 vs 4b confound cleanly! |
| **Plan B (`$5`)** | **`$5.00`** | ~50 min | All of Plan A + **128K Confirmatory Formal Gate** (`gen128/rep5/warmup3`, **best R10 kernel**, **R11 gradient-weighted `train_corpus_v2` calibration**, `Dense BF16` + **`Dense + K8V4` control** + `HHSA K8V4 + INT8`, measuring BOTH **allocated & reserved/NVML peak VRAM** + **50 needle trials**)! | **Direct shot at simultaneous 4/4 PASS at 128K** with proper `Dense+K8V4` control, reserved-VRAM proof, and zero post-hoc selection bias! |
| **Plan C (`$10`)** | **`$10.00`** | ~95 min | All of Plan B + **Reduced Joint `(K, C)` `train_corpus_v2` Sweep** (`--measurement-mode joint_kc --explicit-kc-pairs`) + **64K Confirmatory Gate** + **L3-only R12 live H100 A/B** + **128K `n>=16` fresh dev books** (if added) / `arm8c` head-to-head! | Full confirmatory multi-length scientific package across 64K & 128K with true Joint `(K, C)` provenance! |
