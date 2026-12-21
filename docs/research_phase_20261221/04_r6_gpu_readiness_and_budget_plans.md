# R6 Report: GPU Experiment Readiness, CLI Verification, Remaining Blockers & Live-Priced `$10–$60` Plans (2026-12-21)

**Reproducible Code & Artifact:** `src/hhsa/eval/p8b_gpu_pipeline.py` → `runs/research_phase_20261221/r6_gpu_readiness_audit.json`  
**Compute Spent:** **`$0.00`** (`lor vm list` = `[]`, `lor compute list` = `[]`; NO GPU/VM launched).

---

## 1. Local Recovered Assets — 100% SHA-256 Verified (Sealed Test Untouched)

| Asset | Local Path | Size | Verified SHA-256 | Status |
|---|---|---:|---|---|
| `arm8a` Indexer | `~/HHSA_artifacts/runs_c1_c3/arm8a_64k128k_ranking_h100/indexer.pt` | Verified | `6e3c07399056e4e87093cde68430f4114c878b5ff0786271db350375929d070a` | **MATCHES H100 MANIFESTS** |
| `arm8c` Indexer | `~/HHSA_artifacts/runs_c4/arm8c_64k128k_output_h100/indexer.pt` | Verified | `7480590fec6dfdaac3fb39ecb44be4aa77665276d678a13d7c30aaa6ac383e4c` | **MATCHES H100 MANIFESTS** |
| `train_corpus_v2` | `~/HHSA_artifacts/datasets/train_corpus_v2/train.jsonl` | 1,215 docs | `de6f2103317619a4c34205d048f5932390cf5b24812bcfae67471d8d0d0baab4` | **CANONICAL SHA MATCH** |
| `pg19_long_v1 dev` | `~/HHSA_artifacts/datasets/pg19_long_v1/dev.jsonl` | 9 books (`8 >= 128K`) | `ae8ed233b98df3fc8618d11282eb655b64880ebdcc0750aa11db2defe74fb22b` | **MATCHES LOR H100 RUNS** |
| `sealed_test` | *(NEVER ACCESSED)* | — | — | **UNTOUCHED (hard path guard)** |

---

## 2. Subsystem GPU Readiness Matrix (`CPU-Verified` vs `GPU-Required`)

| Subsystem | Status | Verification Evidence |
|---|---|---|
| 1. P0 Formal Provenance Allowlist & CLI Overrides (`calibration_provenance`, `p1_auto_budget_calibrate --formal`, `p8b_formal_gate`) | **CPU-Verified** | Unified fail-closed allowlist; checkpoint/revision cross-check; manual overrides rejected or explicitly reclassified `hybrid_manual_ablation` + revalidated (`test_p0_research_phase_hardening.py`). |
| 2. Formal / Screening / Smoke Tier Separation (`gen128/repeat5/warmup3`) | **CPU-Verified** | Formal defaults enforced; non-formal runs cannot emit `formal_gate_passed=True` (schema raises). |
| 3. CUDA Graph Snapshot/Restore & Capture Rollback | **CPU-Verified / GPU-Required** | `AliasRef` memoization preserves `data_ptr()` & shared aliases; `capture()` rolls back cache/backend + cursor. Real GPU graph replay parity remains `[GPU-Required]`. |
| 4. INT8 Indexer Conditional No-BF16 Cache & Fallback Audit | **CPU-Verified / GPU-Required** | `num_k_heads==1` & `leader_rel_dist_clamp` pre-check guards; explicit `used_triton_kernel` / `fallback_reason` / `bf16_leader_calls==0` / dual-retention checks. Real Triton INT8 TC launch on H100 remains `[GPU-Required]`. |
| 5. D512 Packed INT4 Graph-Safe Append (`O(G)`) | **CPU-Verified / GPU-Required** | Bit-exact parity vs prefill & independent reference across odd lengths, rollovers, sink=0/4, ring wrap, BF16/FP32 + `allocated_resident_bytes()`. Real CUDA Graph capture on Gemma 4 12B remains `[GPU-Required]`. |
| 6. Real `StagedRunner` P0→P3 CLI Integration | **CPU-Verified (incl. P0 Producer & Semantic Gate)** | Executable `hhsa.eval.p0_gpu_gate` writes `p0_gate_report.json` (fails closed on CPU under `--mode gpu`), all 11 stages validated against REAL `argparse` parsers (`--n-books 8`, `--max-wall-s 3300/6600`, `--model-root /vol/models`, common book preselection across lengths), and `validate_stage_semantic_gate()` blocks downstream stages (`P3b`) if `P0`/`P3a` fails or is incomplete! |
| 7. P1 Real-Model GPU Curve Collection Harness (`p1_collect_train_corpus_v2_curves`) | **EXPLICIT GPU-SIDE BLOCKER (1 remaining loop)** | Provenance-linked bundle serializer `collect_curves_bundle_with_callback()` + full Qwen follower-topology (`{11:7,19:15,23:15,31:27}`) round-trip (`collect → p1_auto_budget_calibrate --formal → calibration_provenance → p8b_formal_gate`) are **CPU-verified**, **HOWEVER** the live HuggingFace frozen-backbone GPU forward-pass loop inside `main()` still raises `NotImplementedError` on CUDA and MUST be wired before launching `P1a/P1c` on GPU (~40 lines reusing `p8b_formal_gate.load_model_and_checkpoint`). |
| 8. Real Qwen3.5-9B Backbone Weights on GPU Box | **GPU-Required** | Needs HF download on GPU VM (`Qwen/Qwen3.5-9B-Base`, pinned rev `68c46c4b3498877f3ef123c856ecfde50c39f404`, ~18 GB, ~3–5 min). |
| 9. R5 Temporal Selection Reuse | **CPU-Verified (Feature-Flagged OFF)** | 7-mode adversarial benchmark + `SelectionHistoryRecorder` ready; GPU telemetry check (`~$1`) gates any CUDA kernel work. |

---

## 3. Exact Live-Priced `$10 / $20 / $40 / $60` GPU Plans (`lor vm limits` & `lor compute clusters` 2026-12-21)

**Verified Live Rates (Read-Only Query 2026-12-21):**
- **Lor GPU VM (`H100 80GB`, 8 vCPU, 64 GiB RAM, 512 GiB disk):** `$4.29 + 8×$0.02358 + 64×$0.007992 =` **`$4.990/hr`** (`max 24h`).
- **Lor GPU VM (`A100-80GB`, 8 vCPU, 64 GiB RAM, 512 GiB disk):** `$2.69 + $0.700 =` **`$3.390/hr`**.
- **Lor Compute Cluster (`H100 80GB`, `gke-asia-northeast3-h100` / `europe-west-2`):** **`$4.00/GPU-hr`** non-preemptible / **`$2.00/GPU-hr`** preemptible (cheaper for batch jobs; VM preferable for interactive single-GPU debugging & instant artifact copy).
- **Available Org COMPUTE Bucket:** **`$84.10`** untouched (expires `2027-01-19`).

| Plan Tier | Cap | Wired Stages (`p8b_gpu_pipeline.py`) | Est. H100 VM Cost (`$4.99/hr`) | Reserve Headroom | Primary Scientific Payoff |
|---|---:|---|---:|---:|---|
| **`tier_10_usd`** | `$10` | `P0_gpu_gate` + `P1a/b (arm8a)` + **`P3a (arm8a Auto + K8V4 + INT8, 64K/128K formal)`** | **`$6.87`** *(~1.4 hr)* | `$3.13` | **Fastest simultaneous 4-goal shot:** live GPU parity, real `train_corpus_v2` calibration, 64K Dense-crossover test, real K8V4 KV/Peak VRAM measurement, + piggybacked R5 telemetry! |
| **`tier_20_usd`** | `$20` | Tier `$10` + **`P2a (Manual BF16)` + `P2b (Auto BF16)`** | **`$14.35`** *(~2.9 hr)* | `$5.65` | Adds **fair matched-budget BF16 ablation** (Manual vs Auto on `arm8a`) isolating R2 calibration gain from K8V4/INT8 gain. |
| **`tier_40_usd`** | `$40` | Tier `$20` + **`P1c/d + P2c (arm8c Auto K8V4+INT8)` + `P3b (K4V4+INT8)`** | **`$24.38`** *(~4.9 hr)* | `$15.62` | Completes **`arm8a` vs `arm8c` head-to-head**, tests **`K4V4`** (only if K8V4 passes), and leaves `$15.6` reserve for Split-K `{4,8,16,32}` sweep & chunked-prefill VRAM verification. |
| **`tier_60_usd`** | `$60` | Tier `$40` + **`R1_matched_scaling_16k_128k` (5 lengths × 8 identical books)** | **`$34.36`** *(~6.9 hr)* | `$25.64` | Resolves **R1 Scaling Law (`H3 sqrt` vs `H5 linear`)** cleanly on matched `arm8a` + 8 books, with `$25+` reserve for Phase 10A **Gemma 4 E2B / 12B QAT** smoke & parity! |

**Pre-Launch Safety Protocol:** Before any future approved GPU run, run `verify_local_assets()` + `validate_pipeline_cli_flags()` + `StagedRunner(..., dry_run=True)` locally, copy every stage output back to durable storage (`~/HHSA_artifacts` + HF `RumiaChannel/HHSA-Research`) BEFORE VM teardown, and enforce hard `cost_ceiling_usd` + `teardown` callback.
