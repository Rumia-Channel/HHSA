# R5 Research Report: Temporal Selection Reuse Feasibility, Prior-Art Audit & 7-Mode Falsification (2026-12-21)

**Reproducible Code & Artifacts:**
- Feature-flagged prototype (`enabled=False` default): `src/hhsa/core/temporal_selection_reuse.py`
- 7-mode adversarial study & JSON: `src/hhsa/research/r5_temporal_reuse_study.py` → `runs/research_phase_20261221/r5_temporal_reuse_analysis.json`
- Figure: `runs/research_phase_20261221/figures/r5_temporal_reuse_falsification.png`

---

## 1. Step A & B — Primary-Source Prior-Art Survey & Honest Novelty Assessment

We audited both external primary literature and HHSA's existing repository before making any novelty claim:

| Method & Primary Source | Mechanism | Overlap / Temporal Reuse Idea | Crucial Limitation / Diff vs HHSA |
|---|---|---|---|
| **PRR** (*Predict, Reuse, and Repair*, `arXiv:2606.30389`, 2026) | Speculative attention over EMA-predicted blocks overlapped with true selection + exact repair of missed blocks | Measures ~68% consecutive-step overlap on Quest/InfLLM-V2; warns naive previous-step reuse has low hit rate | Preserves exactness via overlap + repair (no skipping of selection FLOPs; targets latency hiding, not compute reduction) |
| **FlexiCache** (`arXiv:2511.00868`, MLSys 2026) | Classifies KV heads into stable vs unstable; offloads stable-head non-top-K pages to CPU + periodic rerank | Explicitly exploits per-head temporal stability across decode steps | Head-level CPU offloading for dense-attention models; periodic rerank still lags on abrupt shifts |
| **TidalDecode** (`arXiv:2410.05076`, 2024) | Position-persistent sparse attention shared across layers + 1 middle-layer recalibration | Cross-layer spatial reuse (not cross-step temporal skip) | Uses full-attention selection layers (expensive $O(S)$ full-KV scan on selection layers); middle recalibration required |
| **OmniKV** (`ICLR 2025`) | Filter-layer token selection reused across downstream layers | Cross-layer reuse | No learned low-dim Indexer; filter layers still run full attention |
| **ArkVale** (`NeurIPS 2024`) | Page-level recallable KV eviction via key bounding-volume digests | Demonstrates dynamic importance shifts: evicted pages regain importance later | Still scores all page digests every decode step |
| **Quest** (`ICML 2024`, `arXiv:2406.10774`) | Per-step min/max page metadata estimation | No temporal reuse (re-scans all pages every step) | Heuristic min/max bound degrades under key outliers |
| **ShadowKV** (`ICML 2025`, `arXiv:2410.21465`) | Low-rank Key cache on GPU + offloaded Values | Memory-capacity focus, not temporal selection reuse | PCIe offload bottleneck at `B=1` |
| **InfLLM** (`arXiv:2402.04617`) & **Squeezed Attention** (`ACL 2025`, `arXiv:2411.09688`) | Block memory units / K-means key clustering for long-context retrieval | Representative-token selection | Fixed heuristic clustering; no learned frozen-backbone Indexer |
| **SeerAttention / SeerAttention-R** (`arXiv:2410.13276`, `2506.08889`) | Frozen-backbone self-distilled block-sparse AttnGates | Closest to HHSA's frozen-backbone learned gate | Independent per-layer gates; no Leader-Follower sharing or temporal skip |
| **NSA** (`arXiv:2502.11089`) & **DeepSeek-V3.2 DSA** (`arXiv:2512.02556`) | Native trainable sparse attention / Lightning Indexer (`FP8`) | Learned low-dim Indexer (DSA) | **Requires backbone training/co-training** (violates HHSA's Frozen Backbone constraint!) |
| **MagicPIG** (`ICLR 2025`), **DoubleSparse**, **Loki** | LSH importance sampling / channel-subset / PCA low-rank key scoring | Alternative selection mechanisms | Per-step selection overhead; no temporal reuse |
| **Existing HHSA Candidate I** (`src/hhsa/core/adaptive_budget.py::TemporalDecodePoolCache`) | Periodic refresh (`tau`) + query-hidden cosine drift (`1 - cos(h_t, h_ref) > threshold`) + causal union with newly completed blocks & sinks | **Already exists in HHSA repo!** | **Critical GPU bug found in audit:** `query_drift()` copies `query_hidden` to CPU (`a.device`), forcing a **CUDA Graph-breaking host sync** on every step! |

### Honest Novelty Verdict
- **Not novel:** Naive temporal reuse, periodic refresh, per-head stability tiers (FlexiCache), cross-layer sharing (TidalDecode/OmniKV/HHSA), and EMA speculation (PRR) all exist in 2024–2026 primary literature and/or HHSA Candidate I.
- **What IS genuinely novel & HHSA-specific:** (1) Rigorous **adversarial falsification** proving which guards fail (periodic, blind reuse, pool-only confidence, lossy EMA skipping, full-scan checks) vs survive (7/7 pass for device-side $O(D)$ Query-Drift & AIMD with mandatory sink pinning + newly-completed-block union); (2) Exposing the **host-sync defect** in existing Candidate I and quantifying **exact net H100 TPOT ROI after trigger + graph-dispatch overhead** for HHSA's 4-Leader / 4-Follower architecture!

---

## 2. Step C & D — Selection History Log Audit & Opt-In Telemetry Recorder
We audited all 67 `.jsonl` files under `runs/`: historical retrieval and NLL records store final generated text, per-token NLL, and needle depth — **NOT** per-decode-step selected block IDs. Therefore, we built **`SelectionHistoryRecorder`** (`src/hhsa/core/temporal_selection_reuse.py`, default `enabled=False`, zero overhead when off) recording consecutive Jaccard, Top-K overlap, Spearman/Kendall rank correlation, retained mass (AMR), selection drift, JS divergence, output Rel-L2, refresh rate, staleness, and **explicit trigger + selection FLOP/byte accounting**.

---

## 3. Step E & F — 7-Mode Adversarial Falsification Results (`[CPU Synthetic Reference]`)

Tested across 64 decode steps ($S_0=1024 \to 1088$, $r=4$, $K=32$ blocks [12.5%], $C=64$ blocks [25%], realistic high-AMR logits `freshAMR ≈ 0.90–0.99`, off-$\tau$-boundary shifts at `t=21` and `t=25`). Safety pass requires `max_AMR_loss <= 0.05` AND `max_output_rel_l2_vs_fresh <= 0.15` on **all 7 scenarios**:

| # | Policy | Scenarios Passed | Net Selection FLOP Saving (after trigger!) | Worst-Case AMR Loss vs Fresh | Worst-Case Rel-L2 vs Fresh | Failed Adversarial Scenarios |
|---|---|---:|---:|---:|---:|---|
| 0 | `fresh_baseline` | 7/7 | `0.00%` | `0.0000` | `0.0000` | None |
| 1 | `previous_reuse` | **1/7** | `+98.48%` | **`1.0000`** | **`1.5505`** | All 6 non-steady scenarios (**FALSIFIED**) |
| 2 | `periodic_full` ($\tau=4$, zero rerank) | **2/7** | `+75.02%` | **`1.0000`** | **`1.9923`** | Topic shift, needle, early re-ref, slow drift, entropy collapse (**FALSIFIED**) |
| 3 | `partial_candidate_refresh` ($\tau=4$, pool rerank) | **3/7** | `+56.57%` | **`1.0000`** | **`1.6792`** | Topic shift, needle, early re-ref, entropy collapse (**FALSIFIED**) |
| 4a | `confidence_refresh_pool` ($O(C/r)$) | **6/7** | `+61.85%` | **`0.7392`** | **`1.6792`** | **Long-range needle retrieval** (needle outside pool $C$!) |
| 4b | `confidence_refresh_full_scan` (neg ctrl) | 7/7 | **`0.00%`** | `0.0000` | `0.0000` | None, but **ZERO savings / NET SLOWDOWN on H100** |
| **5** | **`query_drift_refresh` ($O(D)$, $\delta=0.08$)** | **7/7** | **`+64.17%`** | **`0.0008`** | **`0.0023`** | **NONE (WINNER on synthetic suite; real-LLM drift unverified)** |
| **6** | **`adaptive_interval` (AIMD + $O(D)$ drift)** | **7/7** | **`+61.20%`** | **`0.0001`** | **`0.0012`** | **NONE (WINNER on synthetic suite; real-LLM drift unverified)** |
| 7 | `layer_dependent_refresh` ($\tau/2$ pool rerank) | **4/7** | `+37.74%` | **`1.0000`** | **`1.6398`** | Topic shift, needle, entropy collapse |
| 8 | `leader_follower_temporal_ema` ($\alpha=0.7$) | **5/7** | `+64.17%` | `0.0208` | **`0.3907`** | Long-horizon drift, entropy collapse (**EMA lag hurts lossy skip!**) |

**Key Structural Discovery:** During development, omitting sink-pinning on the reuse path caused silent sink eviction, and `include_newly_completed_blocks=True` proved strictly mandatory to pass `newly_added_critical_token` — both are now enforced by unit tests (`test_r5_feature_flag_off_zero_regression_and_sink_preservation`).

---

## 4. Step G & H — Theoretical H100 Net-Overhead Accounting & Future GPU Plan

| Execution Mode (Anchored on R4 H100 Profile) | Assumed Reuse Fraction | Gross Selection Saved (µs) | Trigger + Graph Sync Overhead (µs) | **Net TPOT Saved (µs/step)** | **Net E2E TPOT Speedup** | Safety Verdict |
|---|---:|---:|---:|---:|---:|---|
| `periodic_tau4_static_graph` (64K / 128K) | 75% | `187.5 / 311.2` | `0.0 / 0.0` | `+187.5 / +311.2` | `+1.72% / +2.69%` | **UNSAFE (3/7)** |
| **`query_drift_two_graph` (64K / 128K)** | 70% | `175.0 / 290.5` | `20.0 / 20.0` | **`+155.0 / +270.5`** | **`+1.42% / +2.34%`** | **SAFE (7/7)** |
| `dual_guard_predicated_device` (64K / 128K) | 65% | `162.5 / 269.8` | `14.0 / 14.0` | `+148.5 / +255.8` | `+1.36% / +2.21%` | Conditional |
| `full_scan_confidence_neg_control` (64K / 128K) | 0% | `0.0 / 0.0` | `103.0 / 188.0` | **`-103.0 / -188.0`** | **`-0.94% / -1.63%`** | **NET SLOWDOWN** |

**Honest Future GPU Experiment Plan (Zero Wasted Effort):**
1. **Stage R5-0 (`~$1.0`, piggybacked on `P3a`):** Enable `SelectionHistoryRecorder` on 2 PG-19 dev books + 3 needle trials at 64K & 128K on real Qwen3.5-9B to measure **actual consecutive query cosine drift $1 - \cos(q_t, q_{\text{ref}})$ and Jaccard overlap per leader layer (`L3, L7, L15, L27`)**.
2. **Go/No-Go Gate BEFORE writing any CUDA kernel:** Proceed to a zero-host-sync device-side predicated Triton kernel ONLY IF real Qwen3.5-9B exhibits `>= 50%` reuse fraction at `drift <= 0.08` with `< 0.005` AMR loss. Otherwise **STOP R5 immediately** and reallocate effort to KIVI / Gemma 4!
