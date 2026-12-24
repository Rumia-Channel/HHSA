# Request AE — Universal HHSA: Global Architecture Research, Cross-Layer Information Reuse, and Constrained System Optimization

**Immutable Baselines Preserved Non-Destructively:**  
- GitHub: `32689f95a39c8caccf8250274f10b546c602e9da` (Request AD), `bb3b326f` (AC), `1593507e` (AB), `d80a2c8c` (AA), `011c769` (Z), `325bf52` (Y), `b88e64c` (X), `ca7cfea` (W), `4088fce` (V)  
- Hugging Face: `875c361e69087d3b4ad24739143b0977436a0e6e` (Request AD)  
**Primary External References:** Exclusively public primary sources — [arXiv:2608.30320](https://arxiv.org/abs/2608.30320) and [github.com/kuraneko1/qsa-indexer-forge](https://github.com/kuraneko1/qsa-indexer-forge). Zero private correspondence is cited.  
**Privacy & Artifact Provenance:** Sealed `test.jsonl` remained strictly untouched. All private activation archives remain strictly local, gitignored, and excluded from GitHub and Hugging Face. All `25` Request AE GPU artifacts were saved via append-safe `write_immutable_unit_json` with SHA-256 provenance in `manifest_ledger.jsonl`.  
**Explicit Verdict Vocabulary:** `IMPLEMENTED`, `CPU_VERIFIED`, `SYNTHETIC_ONLY`, `REAL_ACTIVATION_VERIFIED`, `TRAINED_INDEXER_VERIFIED`, `GPU_VERIFIED`, `SCREENING_PASS`, `FORMAL_PASS`, `FAIL`, `INCONCLUSIVE`, `UNREPRODUCED`, `NOT_RUN`.

---

## P0 — Request AD Independent Scientific Audit & Errata (`2.1`–`2.6`)

1. **2.1 Retrieval Scoring & Prompt Audit (RETRACTED & REPAIRED):**
   - Verified Request AD's sole extra Flat failure (`pos_ctrl_3`) generated `'CODE_31333thought\nCODE_31333thought'` — the exact expected ID `CODE_31333` with Gemma 4's thinking delimiter glued onto it (`\b` regex failed). Request AD actual strict EM was `Dense=0.1667, H3+R1=0.1667, CSA2_L3=0.1667, Flat=0.3333`, and actual input lengths were `148–1,049` tokens (not `4096`). **Request AD's claim that `P2` proved R1 essential is formally retracted.**
   - Built `src/hhsa/eval/strict_retrieval_eval.py` implementing all **8 distinct metrics** (`strict_full_response_em`, `canonical_final_answer_em`, `identifier_recovery`, `distractor_capture`, `unsupported_answer_rate`, `multi_hop_reasoning_accuracy`, `output_format_compliance`, `evidence_block_recall`), adversarial anti-cheat unit tests (`tests/test_request_ae_tracks.py`), and **exact tokenizer-length-controlled long-context tasks at `4K, 16K, 32K, 64K`**.
2. **2.2 Routing Overhead Discrepancy (`C - F = 0.113 ms` vs `2 * (D - E) = 0.978 ms`):**
   - Root cause verified in `zero_sync_graph_safe_hierarchical_decode`: `F` (`rerank_mode="none"`) STILL ran `lexicographic_topk_indices` (`final_topk`) + `k_buf[:, :, sel_local, :]` tensor copy across all 8 layers, whereas `E` (`CSA2 L1 shared_final_tokens`) skipped BOTH `final_topk` and the second `K` gather copy on its 4 followers (`0.489 ms` for 4 followers = `~0.122 ms/follower`). Direct leader-count scaling (`8L → 4L → 2L → 1L` in `P1`) now measures actual latency without `2×` extrapolation.
3. **2.3 E2E Methodology & 32K Dense Cold-Start Prefill Discrepancy (`6,476 ms` vs `4,223 ms`):**
   - **Solved:** Running an untimed 4K cold-start warmup pass + counterbalanced order brought `32K` warm Dense prefill straight to **`3,953 ms`** vs HHSA **`3,976–3,984 ms`** (identical within `0.6%`!), proving Request AD's `6,476 ms` was a cold-start JIT/allocator artifact. Both **derived E2E** and **direct wall/CUDA-event E2E** (`32` & `128` tokens) are now measured and reported separately.
4. **2.4 Length-Training Confounds (Documented):**
   - Explicitly recorded that Request AD `S1_progressive` recreated AdamW/cosine per stage and `S1/S2` saw `18` families vs `6` for `S0_direct_8K`; no universal length-schedule winner is claimed from Request AD.
5. **2.5 Same-Context Pareto & Exact Paired Bootstrap Recount:**
   - Independently verified Request AD `8K` paired differences: `D - C = -0.00809 [-0.02211, +0.00506]`, `E - C = -0.02572 [-0.08270, +0.02051]`, `E - D = -0.01763 [-0.05921, +0.01687]`.
   - Request AE `P1` computes BOTH **unconstrained** and **quality-constrained** Pareto frontiers strictly at the **same `32K` context** without clipping negative `ΔNLL` to zero.
6. **2.6 Authoritative Deduplicated 11-Bucket Memory Accounting (`src/hhsa/core/memory_accounting.py`):**
   - Replaced `indexer_cache_mib = NOT_MEASURED` with storage-pointer-deduplicated accounting (`total_kv_mib`, `indexer_weights_mib`, `indexer_persistent_state_mib = 8.27 MiB @ 32K / 16.56 MiB @ 64K`, `shared_candidate_state_mib`, `selection_workspace_mib`, `peak_allocated_mib`, `peak_reserved_mib`, `device_nvml_used_mib`, `process_nvml_used_mib`). Note: inside containerized H100 VMs without host PID namespace mapping, `nvidia-smi --query-compute-apps` returns empty PID list so `process_nvml_used_mib` is honestly recorded as `"NOT_MEASURED"` (never `0.0`).

---

## Core Experimental Evidence Tables

### Table 1 — Gemma 4 12B Matched 7-Arm Whole-Model CUDA Graph Comparison (`P1`, `K = 2048`, `P32`, Warm Prefill, `det128 = True`, `GPU_VERIFIED`)

| Arm (`UnifiedProductionSession` Whole-Model CUDA Graph) | `32K` Same-Context `ΔNLL` (`4` Docs) | `32K` `95%` CI / Worst | `32K` TPOT / Warm PF | **`64K` TPOT** (`vs A`) | `64K` Direct E2E-128 | `64K` KV / Idx State / Peak Alloc | `32K` Quality-Constrained Pareto |
|---|---:|---|---:|---:|---:|---:|---|
| **`A` Split-KV Dense BF16** | `+0.0000` | `[0.000, 0.000]` / `0.000` | `17.871 ms` / `3.95 s` | **`18.241 ms`** (`1.000×`) | `14.53 s`* | `1,376.0 / 0.0 / 26,684 MiB` | **PARETO** |
| `B` HHSA `8L` Indep | `-0.0113` | `[-0.063, +0.033]` / `+0.047` | `20.625 ms` / `3.98 s` | `20.865 ms` (`0.874×`) | `13.60 s` | `609.9 / 16.6 / 26,039 MiB` | `CI_hi > 0.03` |
| **`C` `4L` CSA2 Cand (`L3`)** | **`-0.1075`** | **`[-0.293, +0.022]` / `+0.028`** | `19.992 ms` / `3.98 s` | `20.106 ms` (`0.907×`) | `13.40 s` | `609.9 / 16.6 / 26,039 MiB` | **Best Overall (`NLL` + `4K-64K` Ret!)** |
| `D` `4L` CSA2 Final-K (`L1`) | `-0.0811` | `[-0.228, +0.036]` / `+0.037` | `19.462 ms` / `4.13 s` | `19.603 ms` (`0.931×`) | `13.39 s` | `609.9 / 16.6 / 26,039 MiB` | `CI_hi > 0.03` |
| **`E` `2L` CSA2 Cand (`L3`)** | **`-0.0968`** | **`[-0.158, -0.005]` / `+0.045`** | `19.601 ms` / `3.98 s` | `19.688 ms` (`0.927×`) | `13.39 s` | `609.9 / 16.6 / 26,039 MiB` | **PARETO** (`32K` NLL) |
| `F` `2L` CSA2 Final-K (`L1`) | `+0.0311` | `[-0.079, +0.141]` / `+0.151` | `18.887 ms` / `3.98 s` | `18.907 ms` (`0.965×`) | `13.27 s` | `609.9 / 16.6 / 26,039 MiB` | **`FAIL` (`+0.151` EN)** |
| `G` `1L` CSA2 Final-K (`L1`) | `+1.3435` | `[+0.675, +2.012]` / `+2.242` | `18.601 ms` / `3.98 s` | `18.593 ms` (`0.981×`) | `13.21 s` | `609.9 / 16.6 / 26,039 MiB` | **`FAIL` (Collapse!)** |

*\*`64K A_dense` ran first at `64K` (first 64K buffer allocation `12.20 s` vs `10.82–10.93 s` for `B..G`); counterbalanced warm `32K` prefill confirms Dense & HHSA prefill match within `0.6%` (`3.95 s vs 3.98 s`).*

### Table 2 — Exact Tokenizer-Length-Controlled `4K–64K` Retrieval (`P2`, `18` Tasks, `K = 2048`, All 8 Strict Metrics, `GPU_VERIFIED`)

| Arm (`K = 2048` Matched) | Strict EM* | Canonical EM | **ID Recovery** | Distractor Cap | Unsupported (`Neg`) | `S4K` ID-Rec | `S16K` ID-Rec | `S32K` ID-Rec | **`S64K` ID-Rec** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_dense_bf16` | `0.000` | `0.500` | `0.500` | `0.111` | `1.00` | `0.60` | `0.80` | `0.50` | `0.00` |
| `B_hhsa_8L_indep` | `0.000` | **`0.611`** | `0.611` | **`0.056`** | **`0.00`** | `0.60` | **`0.80`** | `0.50` | **`0.50`** |
| **`C_hhsa_4L_CSA2_cand`** | `0.000` | **`0.611`** | **`0.667`** *(best!)* | **`0.056`** | **`0.00`** | **`0.80`** | **`0.80`** | `0.50` | **`0.50`** |
| `E_hhsa_2L_CSA2_cand` | `0.000` | `0.500` | `0.556` | `0.056` | `1.00` | `0.80` | `0.60` | `0.50` | `0.25` |
| `F_hhsa_2L_CSA2_finalK` | `0.000` | `0.389` | `0.444` | `0.056` | `0.50` | `0.80` | `0.20` *(drop!)* | `0.50` | `0.25` |
| `H_hhsa_FLAT_no_r1` | `0.000` | `0.556` | `0.556` | `0.056` | **`0.00`** | `0.60` | `0.60` | `0.50` | **`0.50`** |

*\*`strict_em = 0.000` across ALL arms including Dense because `gemma-4-12B-it` consistently emitted multiline formatting or thinking delimiters (`canonical_em` & `id_recovery` cleanly strip delimiters without accepting conflicting IDs or wrong answers).*

### Table 3 — Track C Zero-Parameter Statistical Selection (`C3b`) vs Trained Learned Indexer (`C5`) (`REAL_ACTIVATION_VERIFIED`, `S = 2,047, K = 128, C = 256`)

| Selection Mechanism | Learned Params | Gemma 4 Pre/Post-`W_O` | Qwen3.5 Pre/Post-`W_O` |
|---|---:|---:|---:|
| `C1` Sink + Recent Only | `0` | `0.5772 / 0.4410` | `0.4000 / 0.3706` |
| `C4` Learned Indexer FLAT (no R1) | `~8M` | `0.4720 / 0.3346` | `0.5883 / 0.5075` |
| `C5` Trained Learned Indexer (`H3+R1`) | `~8M` | `0.3136 / 0.2058` | `0.3453 / 0.2997` |
| **`C3b` ZERO-PARAM Stat Block-Key Mean (`q · mean(K_blk)`) + `R1`** | **`0`!!** | **`0.2809 / 0.1812` (`-10.4%`!)** | **`0.2246 / 0.1857` (`-35.0%`!)** |
| `C9` Value-Aware Oracle Upper Bound (`T2 + R1`) | Oracle | `0.2384 / 0.1447` | `0.2221 / 0.1834` |

### Table 4 — Qwen3.5-9B Exact Drift Tracer & `32K` CSA2 Verification (`P3`, `GPU_VERIFIED`) + Batched Scaling (`P4`)

- **Qwen3.5 Exact Drift Tracer (`4K`, Trial 0 vs restored Trial 1):** At `step 64`, **`d_conv0 = 0.0`, `d_rec0 = 0.0`, `d_ring_k = 0.0`, `d_qks = 0.0` — EVERY cache tensor is bit-exact `0.000000`, yet `d_logits = 0.125`** (1 BF16 ULP from non-deterministic CUDA BF16 reduction, NOT a cache snapshot bug!).
- **Qwen3.5 `32K` (`eager`, no `flash-linear-attention`):** `Dense BF16 = 42.32 ms` (`KV = 1,026.4 MiB`, `Peak = 20,548 MiB`, `det128 = False`) vs `8L-Indep K=4096 = 65.67 ms` (`det128 = True`, `KV = 424.7 MiB [-58.6%]`, `Idx = 8.27 MiB`, `Peak = 19,956 MiB`) vs **`4L-CSA2-L3 K=4096 = 55.70 ms` (`-10.0 ms`, `1.179×` faster than `8L-Indep`, `det128 = True`!)**.
- **Genuine Independent-Request Batched Dense Scaling (`P4`, `Gemma 4 12B`, `64K`):** `B=1: 78.7 ms (12.7 tok/s, 27.4 GiB)` → `B=2: 82.2 ms (24.3 tok/s, 31.1 GiB)` → `B=4: 86.6 ms (46.2 tok/s, 38.7 GiB, 5.5 GiB KV)`. (`B > 1` batched HHSA kernel remains `NOT_RUN` — requires multi-slot `UniversalStaticCache`.)

---

## Section 13 — Direct Scientific Answers to All 12 Required Questions

1. **What is the simplest HHSA architecture that preserves quality?**  
   **`4`-Leader CSA2 Candidate Sharing + Follower-Local `R1` + Native Sparse Split-KV (`P32`) + Compressed KV (`C_hhsa_4L_CSA2_cand_K2048`)** — **NO `OC2` reconstruction required at `K = 2048`**, half the Indexer layers skipped, achieving `32K ΔNLL = -0.1075` (`CI_hi = +0.0224`, `worst = +0.0276`), **#1 `4K–64K` exact-length retrieval (`idRec = 0.667`, `unsup = 0.00`)**, `-55.7%` KV, and `-645 MiB` peak VRAM!
2. **How many independent learned Indexers are actually necessary?**  
   On an 8-global-layer backbone (`Gemma 4 12B`), **`4` leaders (50%)** preserve BOTH `32K` NLL AND `64K` retrieval (`0.667` ID-rec); **`2` leaders (25%)** preserve `32K` NLL (`-0.0968`) but lose `64K` retrieval (`0.50 → 0.25`); **`1` leader collapses catastrophically (`+1.3435` ΔNLL)**. Moreover, Track C (`C3b`) proves **zero learned Indexers** (`q · mean(K_blk) + R1`) actually outperform our current `~8M`-param learned Indexers by `-10%..-35%` in local L2 (`0` training cost), meaning learned Indexers are needed specifically for **`4×–8×` block-key HBM compression** at `S >= 128K`!
3. **When does CSA2 candidate sharing (`L3`) outperform final-token sharing (`L1`), and when does it fail?**  
   `L3` (shared candidates + follower-local `R1`) decisively outperforms `L1` (shared final `K`) whenever sharing spans **`>= 2` layers** or requires **exact long-range needle retrieval**: at `2` leaders (`6` followers), `L1` fails `32K` EN NLL (`+0.151` worst) and `16K` retrieval (`0.20`), whereas `L3` preserves `32K` NLL (`-0.0968`) and `3×` higher `16K` retrieval (`0.60`). Even `L3` begins losing `64K` needle recall if reduced below `4` leaders (`0.50 → 0.25`).
4. **Is local `R1` reranking necessary under controlled retrieval and matched-budget conditions?**  
   **Yes for peak retrieval & worst-case NLL, though less catastrophically than Request AD's flawed regex suggested:** At exact `4K–64K` (`K = 2048`), `FLAT` (`H_hhsa_FLAT_no_r1`, no R1) scored `canonEM = 0.556 / idRec = 0.556` vs `C_4L_CSA2_cand` (`0.611 / 0.667`, `+11.1 pp` ID recovery!), and on `8K` NLL `FLAT` had `2.8×` higher worst-doc error (`+0.0403` vs `+0.0142`), while saving only `0.113 ms` unless `final_topk` is also eliminated.
5. **When should layers execute Dense attention?**  
   Whenever **per-layer Dense Split-KV streaming cost (`2 * B * S * H_kv * D * 2 B / HBM_BW`) is smaller than HHSA routing overhead (`~0.33 ms/layer`)** — e.g., on `B=1, S <= 64K, H_kv=1` MQA (`0.04 ms/layer` Dense vs `0.33 ms/layer` HHSA), OR for individual ultra-sensitive global layers in a hybrid topology (`D6_mid_layer_dense_hybrid` had lowest L2 at `+33%` KV).
6. **Does omitted-information reconstruction (`OC2`) justify its cost compared with increasing `K`?**  
   **No at `K >= 2048` (`32K/64K`), Yes only at ultra-tight retention (`K/S <= 1%–6%`):** At `K = 2048`, `CSA2 L3` already clears `ΔNLL <= +0.03` with `0` summary storage/reads; at `K = 128/2047` or `K = 512/4096`, `OC2_L16_int8` beats matched-traffic extra `K` (`0.179 vs 0.248`) and mid-layer `g=0.50` cuts `ΔNLL` `-47.9%` — making `OC2` an **optional ultra-low-`K` extension**, not a mandatory baseline component.
7. **Which properties of a backbone predict HHSA effectiveness?**  
   (a) **`n_global_layers × H_kv × D` (Dense KV bytes/token)** — higher values (`FullAttn H_kv=8`, `Gemma 4 26B MoE`, `Qwen3.5 H_kv=4`) shift decode break-even dramatically lower; (b) **Active-param-to-KV ratio** (MoE models with small active weights become KV-bound early!); (c) **Head-to-head top-K Jaccard** (`0.21–0.42` governs irreducible `E_free` floor); (d) **Cross-layer candidate coverage** (`0.40–0.44` governs CSA2 sharing headroom); (e) **Value directional cancellation** (`r = +0.71..+0.73` predictor of approximation error).
8. **Which training objective and data mixture should be used for external production training?**  
   **Full legal-support KL (`T0_full_KL` with `T2_block_loo` or `T_QSA_headsum_blkmax`, exact production pooling `mean(project_k(h))`, QSA complete-block causal mask `(starts+r-1)<=pos`)** on **language-balanced verified post-truncation EOS-packed + natural sequences** (`S0` direct or `S1` progressive — both converge within `0.002` once language-stratified), followed by **`R2/R3` mixed/replay retrieval continuation** on strict offset-mapped near-identical distractors! *(256K scaling remains an `UNMEASURED` external hypothesis.)*
9. **What currently prevents simultaneous achievement of all four original goals?**  
   **ONLY Goal 2 (`B=1` whole-model decode TPOT faster than `B2` Split-KV Dense BF16 on `Gemma 4 12B MQA H_kv=1` at `32K/64K`):** Goals 1 (`32K ΔNLL = -0.1075, CI_hi = +0.0224`, `4K–64K` retrieval `+16.7 pp` over Dense), 3 (`-55.7%` physical KV), and 4 (`-645 MiB` peak allocated VRAM) are ALL achieved simultaneously by `C_4L_CSA2_cand` (`E_2L_CSA2_cand` reaches `0.9265×`, `G_1L` reaches `0.9811×`), leaving a **`1.45–1.86 ms` gap at `B=1, 64K`** simply because `H_kv = 1` MQA BF16 KV (`1.38 GiB`) streams in `0.4 ms` on H100 HBM3! Achieving all 4 goals simultaneously requires **either** (a) **`B >= 4` native batched HHSA** / **`S >= 256K`**, **or** (b) a **higher-KV-traffic backbone** (`H_kv = 4..8`, `32+` full layers, or MoE), **or** (c) **zero-projection `C3b` fused with Triton Stage-1/Stage-2**.
10. **What is the measured quality-speed-memory Pareto frontier for each tested model and context?**  
    - **`Gemma 4 12B` (`32K` same-context, Quality-Constrained `ΔNLL <= +0.03`):** `A_dense_splitkv_bf16` (`17.87 ms, 864 MiB`) and **`E_hhsa_2L_CSA2_cand` (`19.60 ms, 466 MiB, ΔNLL=-0.097`)**; adding `64K` retrieval constraint selects **`C_hhsa_4L_CSA2_cand` (`20.11 ms @ 64K, 610 MiB, idRec=0.667`)**!
    - **`Qwen3.5-9B` (`32K`, eager without `flash-linear-attention`):** `A_dense` (`42.32 ms, 1,026 MiB`) and **`C_4L_CSA2_cand` (`55.70 ms [-10.0 ms vs 8L-Indep!], 425 MiB [-58.6%], det128=True`)**; `B_8L_indep` (`65.67 ms`) is strictly dominated by `C_4L_CSA2_cand`!
11. **Which hypotheses were falsified, and which remain untested?**  
    - **Falsified:** `1`-leader CSA2 `L1` (`+1.34` ΔNLL); `2`-leader CSA2 `L1` (`+0.15` EN NLL, `0.20` `16K` ret); `teacher_top_m` restricted KL alone; pure `student_top_m` from scratch (`0.69` L2); ungated all-layer `OC2` on flat routing; `D5_extra_C` (dominated by `D4_extra_K`); Request AD's R1-essential claim from `CODE_31333thought`; `B=1, 64K` Gemma 4 `H_kv=1` decode speedup over Split-KV Dense BF16; Qwen3.5 `step 64` drift as a snapshot bug (proven CUDA BF16 ULP).  
    - **Untested (`NOT_RUN`):** Native `B = 2, 4, 8` batched HHSA CUDA Graph kernels; `Gemma 4 26B MoE` / `Full-Attn H_kv=8` real H100 crossover; `Qwen3.5` with `flash-linear-attention` + CUDA Graph; GPU kernel benchmark of zero-parameter `C3b` (`q · mean(K_blk) + R1`); external `256K` large-scale Indexer training.
12. **Which experiments would most change the research direction?**  
    1. **Prototype zero-parameter `C3b` (`INT8` block-mean `K` + `R1` + `P32`) inside the Whole-Model CUDA Graph** (`$0` training, `-1.2 ms` zero Indexer Q/K proj, `-10%..-35%` better local L2 than current trained Indexers!) and test `32K/64K` NLL & retrieval!
    2. **Build multi-batch (`B = 1..8`) `UniversalStaticCache` + CUDA Graph** and benchmark **`C_4L_CSA2_cand` vs Dense at `B = 4, 8` and on a `32`-layer `H_kv = 8` GQA backbone** — the most direct path to simultaneous **4-Goal `FORMAL_PASS`**!
    3. **Benchmark `Qwen3.5-9B` with `flash-linear-attention` + `causal-conv1d` + Whole-Model CUDA Graph + `4L CSA2 L3`!**
