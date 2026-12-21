# Quantization-Aware Hierarchical Sparse Attention for Long-Context Hybrid Language Models: Causal Ablations, Kernel Co-Design, and Allocator-Level Memory Verification

> **STATUS: INTERNAL RESEARCH MANUSCRIPT (DRAFT v1.0 — DO NOT DISTRIBUTE OR SUBMIT EXTERNALLY)**  
> **Codebase Snapshot:** `Rumia-Channel/HHSA` (`master`, frozen baseline `b8834d1`, second-wave optimization `24c93ad+`)  
> **Primary Model (Frozen Backbone):** `Qwen/Qwen3.5-9B-Base@68c46c4b3498877f3ef123c856ecfde50c39f404`  
> **Artifacts Archive:** `RumiaChannel/HHSA-Research` (Hugging Face, SHA-256 verified)

---

## Abstract

Serving long-context hybrid large language models (combining linear recurrent layers with periodic full-attention layers) at 64K–128K tokens requires simultaneously reducing KV-cache footprint, total GPU peak memory, and per-token decode latency without modifying frozen backbone weights or degrading long-range retrieval and perplexity. Prior approaches typically optimize one axis at the expense of another: KV quantization (e.g., KIVI K8V4) reduces KV memory by `>58%` yet slows single-batch 128K decode by `+35.4%` (`12.13 → 16.42 ms/tok` on NVIDIA H100) due to per-token dequantization overhead, whereas BF16 sparse attention accelerates decode (`1.110×`) while leaving KV and peak VRAM unreduced.

We present **HHSA (Hierarchical Hybrid Sparse Attention)** and conduct a causally decomposed empirical study across a five-arm controlled matrix (**Dense BF16**, **Dense K8V4**, **HHSA BF16+INT8**, **HHSA K8V4+INT8 [unweighted]**, and **HHSA K8V4+INT8 [gradient-weighted]**) on frozen `Qwen3.5-9B` (`1× H100 80GB`, Full-Model CUDA Graph, `gen128/repeat5/warmup3`). Our five-arm factorial isolates six distinct causal effects: (i) KV quantization alone (`+4,293 µs`, `-58.5%` KV, `+0.00168` ΔNLL); (ii) sparse selection + INT8 Indexer in BF16 (`-1,197 µs`, `1.110×`, `-0.00042` ΔNLL); (iii) a **`-3,531 µs` synergistic Quantization × Sparsity interaction**, showing sparse attention recovers `3.95×` more latency under K8V4 than under BF16; (iv) GQA-shared Split-K Triton K8V4 kernel co-design (`1.22×–1.58×` over reference K8V4); (v) frozen-backbone activation-gradient layer budget allocation (`w_l = ||∇_{o_l} L||_2 · ||o_l||_2`), cutting 128K ΔNLL in half (`+0.00737 → +0.00336`, `7/8` books improved, paired Boot 95% CI `[-0.0141, +0.0258] <= +0.030`); and (vi) PyTorch CUDA allocator fragmentation, proven via 7 independent OS processes with 10 ms NVML peak polling (`+84 MiB` Peak NVML under default allocator vs **`-2,980 MiB` Peak NVML** under `expandable_segments:True`). We also report negative results honestly — including uniform temporal reuse rejection (`30–32%` overall vs `50%` target), first-order gradient blindness to discrete 64K induction cliffs, and statistical power limits of small dev evaluations (`n=8` books, `15/15` retrieval) — and specify a pre-registered clustered confirmatory study design (`n=25–30` unseen books, `50×5=250` retrieval trials) prior to unsealing `test.jsonl`.

---

## 1. Research Problem & Scope

Long-context autoregressive inference on hybrid architectures such as `Qwen3.5-9B` (24 Gated DeltaNet recurrent layers + 8 Full-Attention layers `[3,7,11,15,19,23,27,31]` with `Hq=16, Hkv=4, D=256`) faces four simultaneous systems constraints under a **Frozen Backbone** requirement (zero backbone weight fine-tuning):
1. **Quality Non-Inferiority:** Paired document-level $\Delta\text{NLL} \le +0.03$, paired cluster-bootstrap 95% CI upper $\le +0.03$, and exact-match retrieval degradation $\le 2.0\text{ pp}$.
2. **Faster-than-Dense Decode TPOT:** Measured strictly under Full-Model CUDA Graph replay (`gen128 / repeat5 / warmup3`), without omitting selection or dequantization overhead.
3. **Actual KV Cache VRAM Reduction:** Physical reduction in reserved and active GPU KV storage, with verified zero dual retention of uncompressed BF16 KV tensors.
4. **Actual Total Peak VRAM Reduction:** Physical reduction across `Peak Allocated`, `Peak Reserved`, `Peak NVML` (continuous polling), and `Steady NVML` — explicitly separating transient prefill spikes from decode steady state.

Critically, achieving any subset of 3 goals is straightforward (e.g., `Dense + K8V4` satisfies Goals 1, 3, 4 while failing Goal 2 by `+35.4%`; `HHSA BF16+INT8` satisfies Goals 1, 2 while failing Goals 3, 4). Simultaneous satisfaction of all four requires co-designing **block-sparse selection**, **quantized KV storage**, **GQA-aware Triton kernels**, **layer-sensitive budget allocation**, and **CUDA allocator configuration** — and isolating the causal contribution of each component rather than conflating KIVI's memory savings with sparsity.

---

## 2. Related Work & Honest Novelty Positioning

We distinguish our contributions strictly from prior primary literature:
- **KV Cache Quantization:** KIVI (Liu et al., ICML 2024) introduced asymmetric per-channel Key and per-token Value 2-bit/4-bit quantization with a recent-token residual buffer. We adopt KIVI's static K8V4 storage format (`group_size=64`, `sink=4`, `recent=32`) directly; **KV memory reduction (`-58.5%`) is attributed to KIVI, NOT claimed as an HHSA sparsity contribution.** Our empirical contribution is demonstrating KIVI's `+35.4%` dense 128K decode slowdown and proving that HHSA sparsity + GQA-shared Split-K kernels eliminate that slowdown via a `-3,531 µs` Quantization × Sparsity synergy.
- **Query-Aware Sparse Attention & Page Selection:** Quest (Tang et al., ICML 2024), StreamingLLM (Xiao et al., ICLR 2024), H2O (Zhang et al., NeurIPS 2023), SnapKV (Li et al., NeurIPS 2024), and NSA (Yuan et al., 2025) select critical KV pages/tokens dynamically or statically. Unlike training-from-scratch native sparse attention (NSA), HHSA operates strictly on a **frozen pretrained backbone** by training only lightweight block-level MQA Indexer projections (`~18 MiB` INT8 block cache at 128K) with 4-leader/4-follower topology sharing.
- **Non-Uniform Layer Budget Allocation:** PyramidKV (Cai et al., 2024) and Ada-KV (Feng et al., 2024) allocate non-uniform KV budgets across layers/heads via heuristic monotonic schedules or local attention entropy. We show on `Qwen3.5-9B` that attention sensitivity is **non-monotonic** (peaks at early `L3/L7/L11` and final `L31`, troughs at middle `L15/L19/L23`), and formalize frozen-backbone activation-gradient sensitivity (`w_l = ||∇_{o_l} L||_2 · ||o_l||_2`) alongside synthetic retrieval-cliff probing (R27).
- **Split-K FlashDecoding & GQA:** FlashDecoding (Dao et al., 2023) and GQA (Ainslie et al., EMNLP 2023) parallelize decoding over KV length and group query heads. Our kernel engineering (R10/R14/R25) specifically addresses the high register pressure (`255 regs/thread`) and 4-bit nibble unpacking bottleneck of **sparse indirect-indexed K8V4 gather-dequantize attention** on NVIDIA Hopper (`H100`, 132 SMs).

---

## 3. Method & Mathematical Formulation

### 3.1 Hierarchical 4-Leader INT8 Indexer & Block-Sparse Selection
Partition sequence positions $[0, T)$ into contiguous blocks of size $B=4$. For leader layers $\mathcal{L}_{\text{lead}} = \{3, 7, 15, 27\}$ (with follower mapping $11 \mapsto 7$, $\{19, 23\} \mapsto 15$, $31 \mapsto 27$), a lightweight MQA Indexer computes symmetric per-block INT8 keys $\hat{k}_{l,b} \in \mathbb{Z}_8^{d_{\text{idx}}}$ with FP32 scales $s^k_{l,b}$. At decode step $t$, query $q^{\text{idx}}_{l,t}$ is quantized per-head to INT8 and scored via Triton INT8 Tensor Core GEMM:
$$u_{l,b}(t) = \sum_{h=1}^{H_{\text{idx}}} w_{l,h}(t)\,\mathrm{ReLU}\!\left(s^q_{l,h}\, s^k_{l,b}\, \langle \hat{q}_{l,h}(t), \hat{k}_{l,b}\rangle\right)$$
Mandatory attention sink blocks $[0, S_{\text{sink}})$ receive $+\infty$ priority; causal invalid blocks ($b \ge \lfloor t/B\rfloor$) receive $-\infty$. Deterministic tie-breaking packs $(\mathrm{ord\_f32}(u_{l,b}), \neg b)$ into a 64-bit integer key. Each leader selects top-$C_l/B$ candidate blocks (`C_l >= max_{f in group(l)} K_f`), slices its top-$K_l/B$ blocks, and expands them into static device slot buffers (`token_slots [1, 1, K_l]`) always preserving the current partial block $\lfloor t/B\rfloor$.

### 3.2 Gradient-Weighted & Hybrid Layer Budget Allocation
Given a total full-attention token budget $\sum_{l \in \mathcal{L}} K_l = B_{\text{tot}}$ and feasible per-layer candidate budgets $C_l \ge K_l$, unweighted proxy calibration minimizes $\sum_l E_l(K_l, C_l)$ where $E_l = \|o^{\text{sparse}}_l - o^{\text{dense}}_l\|_2 / \|o^{\text{dense}}_l\|_2$. To align local attention distortion with downstream cross-entropy loss $\mathcal{L}$ **without modifying backbone weights**, we capture activation gradients wrt frozen attention outputs $o_l$ on `train_corpus_v2`:
$$w_l = \mathbb{E}_{x \sim \mathcal{D}_{\text{cal}}}\!\left[\|\nabla_{o_l} \mathcal{L}(x)\|_2 \cdot \|o_l(x)\|_2\right]$$
and solve the discrete knapsack $\min_{\{K_l, C_l\}} \sum_{l \in \mathcal{L}} w_l E_l(K_l, C_l)$ subject to $\sum_l K_l \le B_{\text{tot}}$ and $C_{\text{lead}(l)} \ge K_l$. Because first-order local gradients measure smooth slope rather than discrete copy-head collapse, R27 augments this objective with a train-only synthetic delayed-copy margin-drop probe $\Delta m_l$:
$$s_l(K_l) = (1-\lambda)\,\tilde{w}_l \tilde{E}_l(K_l) + \lambda\,\widetilde{\Delta m}_l(K_l)$$

### 3.3 Quantization-Aware K8V4 Triton Kernel Co-Design & Exact Top-K
- **Reference (`ref`):** 1 Q head/CTA (`16 × R`), `BLOCK_K=16`, loads K8/V4 independently per Q head.
- **Frozen Baseline (`opt_v2`):** 2 Q heads/CTA (`8 × R`), tile-uniform quantized fast path (`any_non_quant`), vectorized `D/2` uint8 V4 nibble unpack. At `R=32` (`256 CTAs` on 132 H100 SMs), reaches `106.1 µs` @ 64K (`1.22×` vs `ref R=16`) and `238.3 / 221.7 µs` @ 128K (`1.47×–1.58×`), hitting `255 regs/thread` (`6–96` spills).
- **Second-Wave `R25` (`r25_gqa{1,2,4}_d128`):** Splits `D=256 → 2×128` sequential K/V register tiles so `[BLOCK_K, 256]` is never live simultaneously, fairly benchmarking GQA-1 vs GQA-2 vs GQA-4 across `R ∈ {16, 32, 64}`.
- **Second-Wave `R26` (Exact Top-K):** Eliminates unnecessary `O(C log C)` sorting when `K == C` via `O(K)` minimum-to-last swap (preserving `direct_expand_block_slots_to_tokens`'s partial-block overwrite invariant!) and evaluates a CUDA-Graph-safe 2048-bin Triton exact radix-histogram Top-K against `torch.topk`.

---

## 4. Experimental Protocol & Frozen Baselines (`b8834d1`)

All formal measurements use identical `Qwen/Qwen3.5-9B-Base@68c46c4b`, Indexer `arm8a_indexer.pt` (`SHA-256: 6e3c0739...`), `pg19_long_v1/dev.jsonl` (`n=8` books `001–008` satisfying `>= 131,072` tokens), `nll_eval_tokens=64` (128K), `retrieval_trials=15` (`depths=[0.1,0.3,0.5,0.7,0.9]`), `gen128/repeat5/warmup3`, Full-Model CUDA Graph, and `--strict-explicit-budgets` pre-evaluation verification. All five arms (**A–E**) were verified across strictly independent OS processes (`R20`, 7 distinct PIDs, 10 ms `pynvml` polling) under both `expandable_segments:True` and PyTorch's default allocator.

### 4.1 Verified Five-Arm 128K Ablation (`b8834d1` Frozen Baseline)
- **Arm A (Dense BF16):** `TPOT = 12.1267 ms`, `KV = 4,150.2 MiB`, `Peak Alloc = 37,605.1`, `Peak Resv = 39,996.0`, `Peak NVML = 40,758.0`, `Steady NVML = 27,312.0 MiB`.
- **Arm B (Dense + K8V4, 100% dense):** `TPOT = 16.4200 ms (+35.4% SLOWER)`, `KV = 1,722.1 MiB (-58.5%)`, `Peak NVML = 37,686.0 (-3,072 MiB)`, `ΔNLL = +0.00168`, `15/15` EM.
- **Arm C (HHSA BF16 + INT8, matched R16 K/C):** `TPOT = 10.9298 ms (-9.9% / 1.110× FASTER)`, `KV = 4,150.2 MiB`, `Peak NVML = 40,788.0 (+30 MiB)`, `ΔNLL = -0.00042`, `15/15` EM.
- **Arm D (HHSA K8V4 + INT8, Stage 3 Auto):** `TPOT = 11.6927 ms (-3.6%)`, `KV = 1,722.1 MiB`, `Peak NVML = 37,780.0 (-2,978 MiB)`, `ΔNLL = +0.00737` (`Boot CIu +0.0305–0.0308`, marginal FAIL), `15/15` EM.
- **Arm E (HHSA K8V4 + INT8, R16 Grad):** **`TPOT = 11.6922 ms (-3.6% / 1.037×)`**, **`KV = 1,722.1 MiB (-58.5%)`**, **`Peak NVML = 37,778.0 (-2,980 MiB)`**, **`ΔNLL = +0.00336` (`Boot CIu +0.0258 <= +0.030`, PASS)**, **`15/15` EM** — **4/4 formal dev gates PASSED simultaneously** (`0.00e+00` cross-session NLL reproducibility vs R17!).

### 4.2 Second-Wave Empirical Results (`R24–R30`, Live H100)
- **Repaired 64K `2×2` Causal Proof (`R24`, `--strict-explicit-budgets`, `sumK = 81,920`):** Shifting 8K from `L3 → L11` improved 8-book ΔNLL by **`-0.02197`** (`book001: -0.14960`, `Cell B: +0.00066, CI [-0.0121, +0.0125]`) and reduced TPOT by `-20.5 µs`, whereas expanding `C` from Stage4 to `32K` had **exact `0.00000` ΔNLL impact** and added **`+213.5 µs`** pure sorting latency (`K × C` interaction = `0.00000`). Under `expandable_segments:True`, 64K isolated Peak NVML also dropped `-1,744 MiB` (`29,798 → 28,054 MiB`).
- **Real Silicon Hardware Profiling (`R25`, NVIDIA `ncu`):** `r25_gqa4_d128 @ Split-K=64` passed 5/5 edge cases (`relL2 = 2.32e-3`) and accelerated 128K K8V4 kernel time `171.9 → 140.4 µs` (`1.22×` under `ncu`), lifting isolated 128K Arm E end-to-end decode speedup to **`1.0686×` (`11.53 vs 12.32 ms`, `-791 µs/tok`)** while preserving `-58.5%` KV and `-2,978 MiB` Peak NVML. Real `ncu` counters confirmed both `opt_v2` and `r25_gqa4_d128` remain register-file bound (`255 regs/thread`, `11.6–11.9%` achieved occupancy, `0.65–0.89%` DRAM utilization, `32–352 MB` local spill traffic).
- **Exact GPU Top-K (`R26` + `R30`):** Adding an `O(K)` minimum-to-last guard to preserve `direct_expand_block_slots_to_tokens`'s partial-block overwrite invariant enabled `torch_topk_unsorted` and 4096-bin `exact_triton_radix_hist` to pass 10/10 GPU exactness checks including CUDA Graph replay. At 128K, `torch_topk_unsorted` (`1.87×` micro) pushed isolated Arm C BF16 to **`1.1327×` (`10.88 vs 12.32 ms`, `-1,444 µs/tok`)** and Arm E K8V4 to **`1.0686×`**.
- **7-Method Frozen Calibration (`R27`, `train_corpus_v2` only):** R16 `gradient_weighted` ranked **#1 on unseen internal `cal_val` (`+0.00238` ΔNLL)**, outperforming unweighted `output_rel_l2` (`+0.00341`), `S=16K` synthetic cliff probe (`+0.00363`), uniform (`+0.00392`), direct NLL sensitivity (`+0.00418`), and manual `L7/L11` (`+0.00790`).
- **Cold/Warm Prefill & Multi-Length E2E (`R29`):** Warm 128K TTFT overhead is only `+72 ms` (Arm C) and `+82 ms` (Arm E), breaking even in true user E2E latency at **`G* = 54.8 tokens` (Arm C)** and **`84.9–166.3 tokens` (Arm E)** (direct 512-token E2E: `-597 ms` Arm C, `-174 to -237 ms` Arm E; Arm B `Dense K8V4` never breaks even: `+1,972 ms` slower at 512 tok).

---

## 5. Honest Negative Results & Statistical Limitations

1. **Default CUDA Allocator Fragmentation (H14):** Even in completely isolated OS processes (`PIDs 1046, 1080`), PyTorch's default caching allocator fragments KIVI prefill slabs, raising `Peak Reserved` by `+74 MiB` and `Peak NVML` by `+84 MiB`. Goal #4 passes **specifically under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`-2,980 MiB` Peak NVML)**.
2. **Uniform Temporal Reuse Rejected (R5/R7 Stage 6):** Real H100 telemetry showed `30–32%` overall reuse (`L3: 75.5%`, `L7: 25.0%`, `L15: 1.6%`, `L27: 21.0%`), falsifying uniform `>=50%` reuse.
3. **Arm D vs Arm E Joint K+C Shift:** Arm E shifts both `K` (`L15→L31`) and `C` (`L15:32K→16K`, `L27:16K→32K`), so `E − D = -0.00401` measures whole-policy calibration rather than an isolated K-only intervention.
4. **Statistical Power & Multiple Comparisons (`R22` / `R31`):**
   - Re-running the same 8 dev books (`R17 vs R18 = 0.00e+00`) verifies numerical reproducibility, NOT independent statistical evidence.
   - Across `m=5` dev comparisons vs Arm A, Arm E's raw NI `p = 0.0239` becomes `p_Holm = 0.0717`; `n=8` has `69.4%` power (`n=25–30` unseen books required for `>=95%` power).
   - `15/15` retrieval has Clopper–Pearson 95% lower bound `78.2%` (compatible with up to `21.8 pp` drop) and is NOT proof of `<= 2.0 pp` non-inferiority. Under haystack correlation `ρ_ICC=0.05`, reusing 5 haystacks × 50 trials collapses `N_eff` to `72.5` (insufficient); our R31 confirmatory design specifies **`50` independent unseen haystacks × `5` trials = `250` paired trials** (`N_eff = 208.3`, certifying `<= 2.0 pp`).

---

## 6. Reproducibility Checklist & Outstanding Experiments

- [x] Pinned backbone revision (`Qwen/Qwen3.5-9B-Base@68c46c4b`), verified bit-exact frozen checksum.
- [x] Indexer checkpoint SHA-256 (`6e3c0739...`) & corpus SHA-256 (`dev.jsonl: ae8ed233...`, `train.jsonl: de6f2103...`).
- [x] Zero-fallback, zero-dual-retention, and strict explicit K/C pre-evaluation runtime audits.
- [x] All raw JSON/JSONL artifacts & `.tar.gz` archives pushed to GitHub (`Rumia-Channel/HHSA`) and Hugging Face (`RumiaChannel/HHSA-Research`) with remote SHA-256 checks.
- [ ] **Outstanding Experiment 1:** Single-shot pre-registered confirmatory evaluation on sealed `test.jsonl` (`n=25–30` unseen books, `50×5=250` clustered retrieval trials, 1 primary frozen configuration) — strictly deferred until algorithm optimization freezes.
- [ ] **Outstanding Experiment 2:** Multi-model generalization (Gemma 4 / 26B / 256K context) — deferred per project scope.
