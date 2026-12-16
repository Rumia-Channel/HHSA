# Phase 8B/8C 現行設計 完成セッション計画（2026-12-15）

- 作成日: 2026-12-15
- 対象HEAD: `1f6019d`
- Modal 残高: **$11.29 USD**（ユーザー報告、2026-12-15 19:22 JST / 10:22:49 UTC）
- 実効予算ガード: `configs/modal/gpu_profiles.yaml` の `remaining_balance_usd=11.29`, `minimum_reserve_usd=1.50`。新規runは `(残高 - スナップショット後支出 - 候補run最大コスト) >= 1.50` を満たす場合のみ起動可能。

## 1. 目的とスコープ

Phase 8A 基盤は概ね完了、Phase 8B/8C は「実装済み・GPU smoke 済みだが、正式 Gate と実モデル統合が未完」の状態にある。本セッションでは **残高 $11.29 の範囲内で現行 Phase 8B/8C 設計を完成可能なところまで持っていく** ことを目的とし、以下を必須成果物とする。

1. `p8b_16k_32k_ablation`（arm0〜arm7: Dense / BF16 HHSA / Adaptive K/C / INT8 Indexer / Super-block / D=256 K8V4 / 2D Sparse Prefill）の実モデル GPU 完走と dev 構成選定。
2. **Gate 8B-L2/L3**: 16K / 32K での Dense 対照 paired ΔNLL（書籍単位 bootstrap 95% CI・PPL）と複数回 Needle 検索非劣性の正式 dev 評価。
3. **Gate 8B-Teacher**: Streaming Dense / Query Row Sampling / Candidate-restricted の 3 方式について、64K / 128K 実モデル（Qwen3.5-9B）での忠実度・ピークメモリ・学習コスト比較。
4. **Phase 8C 実モデル統合検証**: 上記アブレーションによる実 9B での INT8/2D Prefill/K8V4/Adaptive の品質・TTFT/TPOT・VRAM 実測、および `p8c_whole_model_gpu_verify` 再検証と契約テスト。
5. 再現性・台帳: `STATUS.md` / `docs` / `cost_ledger` / `checkpoint_ledger` / manifest の更新、未追跡成果物の整理、次セッション手順の明記。

### 明示的な非目標（今回の $11.29 では実施しない）

- 64K 以降の本蒸留（64K stage の学習、256K 本蒸留）
- Gemma 4 12B / 26B 実重みのダウンロード・統合・マルチモーダル評価（Phase 10A〜10C）
- Phase 8D の非同期 Lookahead 並列実行、Phase 8E の LFM2.5 MoE 実証
- Phase 9 / 11 の 256K 統合・Context Extrapolation

## 2. 事前登録した仮説と合否基準

### H8B-L2/L3（16K/32K 品質）
- **H**: `arm3_stage0`（8K末）を起点とする選択的 g4 HHSA は、16K/32K の PG-19 dev で Dense 比 ΔNLL 平均 <= 0.03 nats/token（書籍単位 paired bootstrap 95% CI 上限 <= 0.03）かつ Needle 検索の絶対低下 <= 2.0 pp を満たす。K2048/C8192 または Ablation で選ばれた最良構成を対象とする。
- **判定**: 両方を満たせば Gate 8B-L2（16K） / L3（32K）合格とする。満たさなければ不合格として数値を記録し、K 拡張（K4096）や追加蒸留なしで改善可能かは追加診断として区別する。**閾値は事後変更しない。**

### H8B-Teacher
- **H**: 2-pass Streaming LSE Teacher は、サンプルした query 行上で Exact Full Teacher と数値一致（max_abs_diff <= 1e-5）し、64K/128K でも O(L) メモリで計算可能。Query Row Sampling は忠実度を維持しつつ計算量を Q_sub/L に削減できる。Candidate-restricted は outside-pool mass と grad cosine を明示的に測定し、bias が小さければ採択、大きければ不採用として記録する。
- **判定**: 64K/128K の実測（時間・Peak VRAM・忠実度）を保存し、256K 本蒸留に採用する Teacher 方式と根拠を決定すること。

### H8C（実モデル統合）
- **H**: 実 Qwen3.5-9B 上で INT8 Indexer / Adaptive K/C / Super-block / K8V4 / 2D Sparse Prefill を統合したアブレーションが、品質劣化を閾値内に抑えつつ TTFT または Peak VRAM を改善する。少なくとも dense 対照と同じ protocol で比較可能な実測値を得る。`p8c_whole_model_gpu_verify` は変更後も `all_passed: true` を維持する。
- **判定**: 個別技術の採否は `Arm7SelectionCriteria`（既存閾値）に従い、逸脱は記録。Gate 8C の完全達成（256K TTFT短縮・実 Gemma4 12B/26B E2E）は今回の予算では未達として明記する。

## 3. 予算計画（A100-80GB 約 $0.000994/s = $0.0596/min）

| 用途 | 予定 timeout | 最大コスト | 備考 |
|---|---:|---:|---|
| 新規/修正コードの単体テスト（A10） | 600s | ~$0.24 | 新規テスト + 既存契約テスト |
| p8b ablation smoke（16K 数 arm） | 360s | ~$0.36 | 実バグ早期検出 |
| p8b ablation full（16K/32K, arm0〜7） | 900s | ~$0.89 | 必要なら resume で分割 |
| formal gate 16K/32K（9 books + 15 trials） | 1200s | ~$1.19 | 超過時は resume |
| Teacher 3-mode benchmark（64K/128K） | 900s | ~$0.89 | 必要なら resume |
| Phase 8C whole-model verify 再実行 | 240s | ~$0.24 | 変更後確認 |
| 予備（再実行・修正検証） | - | ~$2.00 | |
| **合計目安** | | **~$5.8** | 残高 $11.29、最低予備 $1.50 を維持 |

各 run 後は `runs/phase8_modal/cost_ledger.jsonl` と `cost_ledger_volume.jsonl` の実績を確認し、残高ガードの再計算値を記録する。

## 4. 実施順序

1. 予算ガード改訂（`scripts/modal/app.py`, `configs/modal/gpu_profiles.yaml`, `tests/test_modal_infra.py`）— 完了。
2. 並列実装: p8b runner 修正 / formal gate evaluator / Teacher benchmark / Phase 8C runtime 契約監査。
3. Modal 上で新規コードのテスト（A10）→ p8b smoke → p8b full → 結果確認。
4. p8b の Arm7 選定に基づき formal gate を 16K/32K で実行 → Gate 8B-L2/L3 判定。
5. Teacher 3-mode benchmark を 64K/128K で実行 → 方式選定。
6. Phase 8C runtime 修正後の `p8c_whole_model_gpu_verify` 再実行。
7. 成果物回収・SHA 記録・`STATUS.md` / `docs/long_context_curriculum_gad_9b_plan.md` / `docs/phase8b_8c_execution_plan.md` 更新・台帳同期・コミット。

## 5. 記録規律

- 実測値・理論値・仮説・未確認を区別する。
- sealed test（`data/pg19_long_v1/test.jsonl`, `data/eval_corpus_v1/test.jsonl`, recall `F1/F2`）は使用しない。
- 失敗 run も削除せず、コスト台帳・manifest を保全する。
- 新規の untracked 成果物は容量・ライセンス・再現性を確認して必要なものをコミットする。


## 6. 2026-12-15 実行結果と現在地

### 6.1 実行一覧（A100 80GB / A10、すべて Modal 実行・ローカル回収済み）

| run_id | experiment | status | wall | 推定コスト | 備考 |
|---|---|---:|---:|---:|---|
| `p8b_8c_unit_tests_20261215T110933Z` | 新規/修正テスト（A10） | failed | 19.9s | $0.007933 | 追加テストの `import pytest` 欠落のみ。修正後再実行 |
| `p8b_8c_unit_tests_20261215T111048Z` | 新規/修正テスト（A10） | **ok** | 19.7s | $0.007864 | **55 passed in 9.46s**（新規 Phase 8B/8C テスト含む） |
| `p8b_16k_32k_ablation_smoke_20261215T111146Z` | 16K ablation smoke | **ok** | 104.3s | $0.103614 | Dense + arm1 + arm3、L=16K |
| `p8b_16k_32k_ablation_coverage_smoke_20261215T111443Z` | 残arm coverage smoke | failed | 127.0s | $0.126212 | arm2/4/5成功、arm6（2D Prefill）で StaticCache の full K/V 長さ不一致 |
| `p8b_16k_32k_ablation_coverage2_20261215T111808Z` | 修正後 coverage smoke | **ok** | 119.3s | $0.118590 | arm6（`k/v[:, :, :tq, :].contiguous()` 修正後）と arm1_k2048 成功 |
| `p8b_16k_32k_ablation_full_20261215T112106Z` | 16K/32K full ablation | **ok** | 662.8s | $0.658761 | 4 books、全arm + 動的Arm7。詳細は 6.2 |
| `p8b_formal_gate_16k_32k_20261215T113436Z` | Gate 8B-L2/L3 formal dev | **ok** | 836.9s | $0.831798 | 9 books、K2048/K4096、15 needle trials/長、graph速度。詳細は 6.3 |
| `p8c_teacher_modes_bench_smoke_20261215T114943Z` | Teacher bench smoke | failed | 79.1s | $0.078593 | Q/K capture は成功（48.5s）。その後 shape unpack バグ。修正済み・再実行待ち |

- **2026-12-15 セッション新規支出（Function推定）**: **$1.933365**（8 run、うち失敗3件）。
- 台帳全体（80件）: Function推定累計 **$19.593164**（Volume台帳 **$19.693401**）。ユーザー報告残高 **$11.29** からの推定残額は **約 $9.36**（実ダッシュボード残高は未確認）。

### 6.2 Phase 8B 16K/32K staged ablation（`p8b_16k_32k_ablation_full`）

- 条件: Qwen3.5-9B-Base、`arm3_stage0_L8192`、Selective g4 (`11:7,19:15,23:15,31:27`、L11/L23 re-rank)、4 PG-19 dev books、`nll_eval_tokens=32`、`gen_tokens=16`、`speed_repeats=2`、**eager decode wall-clock timing**（custom backend は Python 状態を持つため CUDA Graph 不使用と明記）。
- **Arm7 の動的選定結果**: `adaptive_kc=adopted`, `int8_exact=adopted`, `kivi_k8v4=adopted`, `superblock_search=rejected`, `sparse_prefill_2d=rejected`。
  - → 選定構成 `arm7_best_k1024` / `arm7_best_k2048` = **Adaptive K/C + INT8 Indexer Exact + D=256 K8V4**。
- **結果（ΔNLL vs Dense、Needle は全arm 1.0）**:

| arm | L16K ΔNLL | L32K ΔNLL | L16K TTFT/TPOT (ms) | L32K TTFT/TPOT (ms) | KV live (MiB) L16K/L32K |
|---|---:|---:|---|---|---|
| arm0 Dense | +0 | +0 | 1354.1 / 39.60 | 2946.6 / 39.47 | 563 / 1075 |
| arm1 HHSA BF16 K1024 | +0.012402 | +0.057179 | 1515.9 / 52.09 | 3739.1 / 48.02 | 563 / 1075 |
| arm2 Adaptive K/C | +0.018827 | +0.035125 | 1524.6 / 49.16 | 3750.9 / 48.07 | 563 / 1075 |
| arm3 INT8 Exact | +0.016436 | +0.055370 | 1525.4 / 48.94 | 3725.8 / 49.67 | 563 / 1075 |
| arm4 Super-block | +0.012730 | +0.070097 | 1529.9 / 52.44 | 3715.8 / 52.51 | 563 / 1075 |
| arm5 K8V4 | +0.013295 | +0.052205 | 1391.7 / 50.25 | 2933.7 / 50.69 | 264.44 / 472.44 |
| arm6 2D Sparse Prefill | +0.049777 | +0.197552 | 2033.9 / 48.01 | 4097.9 / 48.56 | 563 / 1075 |
| arm1 K2048 | +0.012202 | +0.033381 | 1533.1 / 48.40 | 3735.1 / 48.00 | 563 / 1075 |
| arm7 K1024 (Adaptive+INT8+K8V4) | +0.013295 | +0.052205 | 1386.0 / 49.55 | 2950.2 / 50.21 | 264.44 / 472.44 |
| **arm7 K2048 (Adaptive+INT8+K8V4)** | **+0.006207** | **+0.032086** | 1370.5 / 49.89 | 2946.6 / 50.89 | 264.44 / 472.44 |

- 解釈:
  - 4 books では 16K は全採用候補（arm6除く）が ΔNLL <= 0.03。32K は BF16 単体の arm1 K1024 が +0.0572 と厳しいが、Adaptive/INT8/K8V4 と K2048 の組合せで +0.0321 まで低下し、**K8V4 は NLL を微改善しつつ TTFT を約 0.8s 短縮・KV を約 56% 削減**（16K: 563→264.4 MiB、32K: 1075→472.4 MiB）。
  - **Super-block は不採用**: 16K では INT8 比 NLL -0.0037 だが TPOT +3.5ms、32K では NLL +0.0147・TPOT +2.84ms。
  - **2D Sparse Prefill は不採用**: 32K で ΔNLL +0.1976、TTFT も Dense より +1.15s 悪化（16K/32K の 9B D=256 では tile 近似の品質・速度とも不利）。将来の実装改善候補として失敗記録を保全。
  - eager timing のため TPOT は Graph 計測より大きい（参考: formal gate の graph TPOT は K2048 で 18.2ms@16K / 18.3ms@32K）。

### 6.3 Gate 8B-L2/L3 formal dev evaluation（`p8b_formal_gate_16k_32k`）

- 条件: PG-19 dev **9 books**、`nll_eval_tokens=32`、custom RULER-style needle/passkey **15 trials/長**（5 depths × 3 repeats、公式 RULER ではない）、Dense Native BF16 vs Selective g4 BF16（K2048/C8192、K4096/C16384）、graph decode/VRAM 計測。事前登録基準: 書籍単位 paired ΔNLL **平均 <= 0.03** かつ **bootstrap 95% CI 上限 <= 0.03**、検索絶対低下 <= 2.0 pp、sealed test 不使用。

| 長さ | arm | Dense NLL | HHSA NLL | ΔNLL mean | bootstrap 95% CI | t 95% CI | Needle (Dense/HHSA) | 判定 |
|---|---|---:|---:|---:|---|---|---|---|
| 16K | K2048/C8192 | 2.214898 | 2.229760 | +0.014862 | [-0.000382, 0.028040] | [-0.003156, 0.032880] | 15/15 / 15/15 | **PASS** |
| 16K | K4096/C16384 | 2.214898 | 2.219379 | +0.004481 | [-0.002601, 0.011634] | [-0.004472, 0.013433] | 15/15 / 15/15 | **PASS** |
| 32K | K2048/C8192 | 1.961653 | 1.977466 | +0.015813 | [-0.005311, 0.036020] | [-0.010349, 0.041976] | 15/15 / 15/15 | **FAIL（CI上限>0.03）** |
| 32K | K4096/C16384 | 1.961653 | 1.976349 | +0.014696 | [-0.001005, 0.030831] | [-0.005430, 0.034822] | 15/15 / 15/15 | **FAIL（CI上限 0.030831 > 0.03）** |

- **総合判定（JSON の `formal_gate_passed`）**: **False**（`gate_outcome=failed`）。**Gate 8B-L2 (16K) は合格**、**Gate 8B-L3 (32K) は事前登録した strict CI 上限基準で不合格**。ただし 32K の点推定 ΔNLL は K2048 +0.0158 / K4096 +0.0147 と **AGENTS.md §13 の平均基準（<= 0.03、CI併記）は満たす**。CI 上限が 0.0308 と僅差で超過した原因は 9 書籍の書籍間分散（std 0.0262、per-book Δ は -0.0227〜+0.0478）。**閾値は事後変更しない**。次セッションで追加の事前登録 dev 評価（例: より多くの書籍・トークン数、別予算）を行うか、不合格記録として確定するかを判断する。
- **graph 速度・VRAM（代表条件）**: 16K Dense 1353.8ms/15.67ms/tok/20500.8MiB、K2048 1397.6/18.18/20523.1、K4096 1369.2/21.02/20541.4。32K Dense 2905.4ms/16.88ms/tok/23000.0MiB、K2048 2914.1/18.35/23025.4、K4096 2911.2/21.17/23043.7。HF→HHSA の速度優位はこの BF16 BF16-KV・32K 以下条件では未確認（KIVI 併用時の速度・VRAM は 6.2 参照）。

### 6.4 Teacher 3-mode benchmark（実装・smoke 結果）

- `src/hhsa/eval/p8c_teacher_modes_bench.py` を実装（streaming exact / query_sampled / Indexer Top-C candidate-restricted、忠実度・KL・outside-pool mass・grad cosine・時間・Peak VRAM、64K/128K 実モデル Q/K capture、256K 解析+合成 sanity）。テスト `tests/test_p8c_teacher_modes_bench.py` は A10 単体テストで合格（CUDA smoke 含む）。
- smoke run（`p8c_teacher_modes_bench_smoke_20261215T114943Z`）: **Q/K capture は成功**（layer 3、8K tokens、Q=(1,16,8192,256), K=(1,4,8192,256), H=(1,8192,4096)、48.5s）。その後 mode 実行部で `q.shape` の leading batch 次元 unpack ミスにより失敗。**batch 次元 `squeeze(0)` を修正済み**（未再実行）。
- **Gate 8B-Teacher の正式 64K/128K 比較は未完了**。次セッションで smoke 再実行 → 64K/128K 本実行を行う。

### 6.5 Phase 8C 契約修正・検証

- **二重 Norm/RoPE バグを一次資料で確認**: transformers v5.24.0 `Gemma4TextAttention.forward`（`attention_k_eq_v=true` は `v_proj=None`・`value_states=key_states=k_proj(hidden)` の後、`key=RoPE(k_norm(p))`, `value=v_norm(p)` を AttentionInterface に渡す）に対し、旧 `Phase8CAdapterBackend` は post-RoPE の `key` を共有射影 `p` として渡していた。check2 は `attention_k_eq_v=False`、check3 は直接注入のため未検出だった。
- **修正**: `AttentionInputs.shared_proj_p`（後方互換 optional、raw `k_proj(hidden)`）、`_HybridAdapter` の `requires_shared_proj_p` opt-in 経路、`Phase8CAdapterBackend` の D512 prefill で raw p 必須化、KIVI 入力・複数 Prefill の fail-safe guard、D512 Adapter decode の `NotImplementedError`（KiviSharedProjectionKVCache の append API 未実装のため）。新規契約テスト 8 件は A10 単体テストで合格。
- **未実施**: 修正後の `p8c_whole_model_gpu_verify` 再実行、`attention_k_eq_v=True` の実重み/GPU whole-model 検証、D512 Adapter decode の本実装。

### 6.6 次セッションの最小タスク

1. Teacher benchmark: smoke 再実行（shape 修正確認）→ 64K/128K 本実行（`p8c_teacher_modes_bench`、timeout 900s）。256K は解析推定+合成 sanity。
2. Gate 8B-L3 の扱いを決定: 事前登録 strict CI 基準では不合格として記録するか、**事前に** 追加 dev 評価プロトコル（追加予算 K8192、別の未使用 dev 分割、トークン数増）を登録して再検証するか。閾値変更・sealed test 使用は禁止。
3. `p8c_whole_model_gpu_verify` 再実行と、Phase 8C全体ランタイム（`Phase8CAdapterBackend` 経由の D512 decode 含む）の実モデル E2E 検証。
4. 未コミットの事前データ・旧run成果物の整理（`data/pg19_long_v1`, `data/train_corpus_v2`, `data/recall_grid_v2`, `results/` 等）。
5. STATUS 更新・台帳同期は本セッションで実施済み。


### 6.7 2026-12-16 Teacher smoke 再実行（成功）

- **run**: `p8c_teacher_modes_bench_smoke_20261215T215402Z`（A100 80GB、status **ok**、133.9s、Function推定 **$0.133055**）。
- Q/K capture 成功: layer 3、8K tokens、Q=(16,8192,256), K=(4,8192,256), H=(1,8192,4096)、capture 73.8s。
- smoke 結果（8K、streaming 16 rows / query_sampled 8 rows）:
  - `streaming` vs exact（同 16 rows）: max_abs_diff **1e-8**、KL **-2e-8**、peak logits 1,048,576。
  - `query_sampled` vs exact（同 8 rows）: max_abs_diff **1e-8**、KL **-1e-8**、peak logits 524,288。
  - `candidate_restricted`（real Indexer Top-C 2048 blocks、8 rows）: outside_pool_mass_ratio **0.0**（8K では C=2048 blocks=8192 tokens が全ブロックを覆うため。64K/128K で初めて有意な outside mass を測れる）、grad_cosine **0.977067**、KL **0.00107**、max_abs_diff 0.0313、peak logits 131,008。
  - 参考 wall time（1 repeat、初回 allocation 含む）: streaming 364.0ms、query_sampled 10.7ms、exact 11.2-22.9ms、restricted 28.6ms。**初回 streaming 計測は cold allocation の影響を含むため、64K/128K 本実行では mode 別ウォームアップを追加してから計測する**。
- 次: 64K/128K 本実行（`p8c_teacher_modes_bench`、timeout 900s、`--include-synthetic-256k`）で Gate 8B-Teacher の方式を決定する。


### 6.8 2026-12-16 Gate 8B-Teacher 本実行（64K/128K + 合成256K）

- **run**: `p8c_teacher_modes_bench_20261215T220408Z`（A100 80GB、status **ok**、87.9s、Function推定 **$0.087405**、`--repeats 2`・mode別warmup後）。初回 full run `p8c_teacher_modes_bench_20261215T215808Z`（$0.088028、85.1s）は warmup不足のためタイミングを参考値として保全し、本節は再実行結果を示す。
- Q/K capture: layer 3、128K tokens（train_corpus_v2 最長非評価文書 `train_pg19_00001_44646625a4a8` の先頭128K）、Q=(16,131072,256), K=(4,131072,256), H=(1,131072,4096)、50.8s。64K は 128K prefix の causal slice。
- **忠実度（同一 query rows 上の exact との比較）**:
  - `streaming`（128 rows）: 64K max_abs_diff **4e-8** / KL ~0、128K **3e-8** / KL ~0。
  - `query_sampled`（32 rows）: 64K **2e-8**、128K **4e-8** / KL ~0。**数値整合は完全**。
  - `candidate_restricted`（real Indexer Top-C 2048 blocks = 8192 tokens、32 rows）:
    - 64K: outside_pool_mass_ratio **0.185834**、max_abs_diff 0.0402、KL 3.153、grad_cosine **0.983273**、peak_logits 134,016。
    - 128K: outside_pool_mass_ratio **0.210621**、max_abs_diff 0.0337、KL 3.494、grad_cosine **0.984731**、peak_logits 134,016。
    - → **C=2048 blocks の candidate-restricted teacher は 64K/128K で約 19〜21% の teacher mass を欠落**させる。grad cosine は高いが KL は大きく、単独 Teacher としては不採用（または C 拡大・補正/重み付けが必要）。
- **コスト・メモリ（wall-clock中��値, mode別warmup込み）**:
  - 64K: streaming 128 rows **23.65ms** / query_sampled 32 rows **16.37ms**（1.45x）/ exact-on-128-rows 11.39ms / exact-on-32-rows 8.54ms / candidate_restricted 36.42ms。peak VRAM 5.10〜6.12 GiB（captured Q/K/H を含む）。
  - 128K: streaming **47.24ms** / query_sampled **32.48ms**（1.46x）/ exact-on-128 22.62ms / exact-on-32 16.94ms / candidate_restricted 40.88ms。peak VRAM 6.50〜8.61 GiB。
  - 所見: 2-pass Streaming は **メモリ削減（logits は chunk 依存）** のための方式であり、Q_sub が小さい場合は Exact on sampled rows の方が高速。**Query Row Sampling は Q=128→32 で wall time 1.45x の短縮**（4x の行数比に対し固定オーバーヘッドが支配的）。256K の完全 Dense は logits **4 TiB** で不可能、streaming/query-sampled は logit peak を 2 MiB（解析値）に抑えられる。
- **合成 256K sanity（実モデルではない）**: streaming 32 rows 62.5ms / peak VRAM 13.16 GiB、query_sampled 32 rows 64.7ms / 13.17 GiB。`synthetic_random_bf16_tensors_NOT_real_model` と明記。
- **Gate 8B-Teacher 判定（Lead）**: 数値整合・省メモリ・学習コスト比較の必須項目は完了。**256K 本蒸留の Teacher は 2-pass Streaming を主方式、Query Row Sampling を計算量削減の併用候補として採用**。Candidate-restricted は単独使用せず、outside-pool 20% の補正またはより大きい候補集合・混合方式の独立アブレーションを経てから判断する。


### 6.9 2026-12-16 Phase 8C 再検証（契約修正後）

- **Whole-model GPU verify 再実行**: `p8c_whole_model_gpu_verify_20261215T220708Z`（A100 80GB、ok、50.1s、$0.049757、内部 wall 21.1s）。**`all_passed=true`**。
  - Exact Fallback CUDA Graph: under-C / post-Top-M shortage とも exact bit-for-bit、sink 保全。
  - tiny Gemma4 (`attention_k_eq_v=False`, native KV sharing layers [1,2,3]): Dense-limit prefill max diff **8.6e-7**、decode 2.59e-6 以下、bidirectional mask Triton vs SDPA **1.43e-6**、static pointers invariant。
  - D512 splites=32 error separation: sparsity-only rel-L2 0.326847、INT8 quant-only 0.004948 / INT4 0.091234、10-step Graph replay max diff 0.0、Triton launch spy で silent fallback なし。
- **Triton/CUDA GPU smoke 再実行**: `p8c_triton_gpu_smoke_20261215T220849Z`（A100 80GB、ok、35.4s、$0.035181）。
  - **Step4 2D Prefill の `52bbe64` IEEE FP32 修正後**: full-tile Gemma4 mask parity **2e-6**（修正前 2.342e-3 から大幅改善、従来の懸念は解消）。
  - **ただし速度は修正前と大きく変化**: 8K sparse Triton **0.9545ms** vs dense SDPA 0.6614ms（**0.693x = 遅い**）、16K **1.842ms** vs 2.1948ms（**1.192x**）。修正前の 3.6x/6.3x は非 IEEE 精度（TF32等）に依存した見かけの値であり、**FP32 精度保全下では 8K〜16K で Dense SDPA に対する明確な優位なし**。p8b 9B 実モデルでの arm6 不採用（品質・速度とも悪化）と整合。
  - Step2 INT8 Indexer: score 0.0219ms vs BF16 0.0736ms（**3.36x**）、fused exact 0.4914 vs 1.0747ms（**2.19x**）、approx 0.6958ms（1.55x）。
  - Step1 Super-block: 現行 smoke 条件では exact/approx とも fallback flag=1（2段未発動）、速度差 1.005x/1.003x。Step5 Teacher smoke は従来通り（streaming/query sampled 一致、candidate restricted outside mass 0.696）。
- **Phase 8C の現在地**: 数値一致・whole-model 契約・INT8/D512/Split-K は良好。一方 **2D Block-Sparse Prefill は IEEE FP32 下で速度優位が未確立**、Super-block は fallback 条件の再設計が必要、実 Gemma4 12B/26B での E2E は未実施。Gate 8C（256K TTFT 短縮・実モデル E2E）は未達として維持。


### 6.10 2026-12-16 Gate 8B-L3 追加検証（事前登録 K8192/C32768）

- **事前登録**: 実行前に [phase8b_l3_followup_protocol_20261216.md](phase8b_l3_followup_protocol_20261216.md) を作成（commit `5b5c79b`）。9 PG-19 dev books、15 custom needle trials、既存 strict 基準（平均 ΔNLL <= 0.03 かつ bootstrap 95% CI 上限 <= 0.03）、閾値変更なし、追加高予算アームの follow-up と明記。
- **run**: `p8b_formal_gate_l3_k8192_20261215T221126Z`（A100 80GB、status **ok**、377.4s、Function推定 **$0.375120**）。
- **結果（L=32768, 9 books, K8192/C32768）**:
  - Dense book_mean NLL 1.961626（PPL 7.110880）
  - HHSA K8192/C32768 book_mean NLL 1.964794（PPL 7.133443）
  - **ΔNLL +0.003168**、書籍単位 paired bootstrap 95% CI **[-0.009540, 0.015952]**、paired t 95% CI [-0.012960, 0.019295]
  - Needle 15/15（Dense 15/15、drop 0 pp）、paired 入力 SHA 一致、9 books/15 trials 完備
  - **strict 基準合格 → `formal_gate_passed=true` / `gate_outcome=passed`**
  - graph speed: Dense prefill 2835.5ms / TPOT **16.80ms/tok** / peak 22946.2MiB、HHSA prefill 2831.5ms / TPOT **26.91ms/tok** / peak 22972.9MiB（KV 1075MiB）。**品質は合格だが Decode は Dense より 60% 遅く、高予算（K/L=25%）の非効率な構成**。
- **Gate 8B-L3 の記録**: 主要アーム K2048/K4096 は strict CI 不合格のまま保全。**追加の高予算 K8192/C32768 であれば同一 strict 基準を満たす**（L3 補助構成合格）。実運用の標準構成は、次段の 64K/256K 学習・Adaptive K/C 設計で速度と品質のトレードオフを再評価する。閾値・データ・sealed test は変更していない。

### 6.11 2026-12-16 2D Sparse Prefill `tl.dot` 精度別ベンチマーク（Phase 8C）

- 動機: §6.9 で IEEE FP32 強制後の Step4 2D Prefill が 8K 0.693x / 16K 1.192x と振るわなかったため、`TritonPrefill2DConfig.dot_precision`（`ieee` / `tf32x3` / `tf32`）を追加し、同一 Step4 検証（L=1024 parity + L=8K/16K benchmark、D=64, H=8/2）で比較した。
- 実行: `p8c_prefill2d_tf32x3_20261215T222104Z`（A100, ok, 13.4s, $0.013299）、`p8c_prefill2d_tf32_20261215T222212Z`（A100, ok, 12.2s, $0.012123）。既存 `p8c_triton_gpu_smoke_20261215T220849Z` の ieee 値を併記。

| precision | full-tile parity max diff | 8K sparse ms (vs dense) | 16K sparse ms (vs dense) | 8K/16K peak VRAM MiB |
|---|---:|---|---|---|
| `ieee` | 2e-6 | 0.9545 (0.693x) | 1.842 (1.192x) | 68.4 / 128.6 (dense 76.6 / 129.1) |
| **`tf32x3`** | **1e-6** | **0.4117 (1.616x)** | **0.8106 (2.722x)** | 52.1 / 112.4 (dense 60.4 / 112.9) |
| `tf32` | 2.442e-3 | 0.1807 (3.724x) | 0.3492 (6.297x) | 52.1 / 112.4 |

- **結論**: `tf32x3` は FP32 級の parity（1e-6）を維持しつつ **8K 1.62x / 16K 2.72x** の速度改善と VRAM 削減を達成（A100）。`tf32` 単発は最速だが parity 2.4e-3 と大きいため、FP32 参照が要求される検証には不適。デフォルトは移植性のため `ieee` のまま、A100/H100 の高速運用には `tf32x3` を推奨設定とする。D=64 合成ベンチの結果であり、D=256 実 9B 形状での確認と Gate 8C の 256K TTFT 実測は別途必要。
- 追記: p8b の 2D Prefill arm6 は IEEE 設定のまま 32K 品質 +0.1976 と不採用。tf32x3 は速度を改善するが、選択品質の劣化（q-tile 単位の粗い候補選択）は別問題として残る。

### 6.12 2026-12-16 2D Sparse Prefill の実 9B 形状（D=256, Hq=16, Hkv=4）検証

- 実行: `p8c_prefill2d_d256_tf32x3_20261215T222517Z`（ok, 26.8s, $0.026601）、`p8c_prefill2d_d256_ieee_20261215T222621Z`（ok, 31.9s, $0.031708）。

| precision | parity (D=256) | 8K sparse vs dense | 16K sparse vs dense | peak VRAM (8K/16K) |
|---|---:|---|---|---|
| `ieee` | 2e-6 | 10.51ms vs 3.72ms (**0.354x**) | 19.00ms vs 11.81ms (**0.622x**) | 409.1 / 889.4 MiB (dense 473.6 / 890.4) |
| `tf32x3` | 4e-6 | 60.16ms vs 3.06ms (**0.051x**) | 120.74ms vs 11.40ms (**0.094x**) | 409.1 / 889.4 MiB |

- **重要な負の結果**: D=64 では tf32x3 が 1.62x/2.72x と有効だったが、**実 9B 形状 D=256 では ieee が Dense の 0.35x/0.62x、tf32x3 は 0.05x/0.09x と著しく低速**（tf32x3 は D=256 で register/spill やコンパイル設定の影響と推定）。現在の naive 2D Prefill カーネルは D=256 で Dense SDPA を置き換えられない。
- これは p8b 実 9B の arm6（2D Sparse Prefill）が 16K/32K で TTFT 悪化・品質劣化し不採用となった実測と整合する。**Gate 8C の 256K TTFT 短縮に向けては、D=256/512 対応のタイル設計（D 分割・BLOCK_M/N 調整・num_warps、または FlashAttention 型の"Q-tile × KV-tile"再設計）が必須**。p8b の品質劣化は tile 候補選択の粗さに起因する別問題として残る。
- 当面の運用: `hybrid_prefill_2d` の dense 閾値（16K）を下回る場合と、D>=256 の本線では **Dense SDPA を維持**する。

### 6.13 2026-12-16 2D Sparse Prefill 最適化（D-chunk + 64x64タイル + tf32x3）と 32K〜256K スケーリング

- 実装: `TritonPrefill2DConfig` に `d_chunk_size` を追加し、D 出力チャンクごとに CTA を分割する D-chunk カーネル（`_triton_block_sparse_prefill_2d_dchunk_kernel`）を実装。`TritonPrefill2DConfig.a100_performance()` に検証済み設定（64x64 tile, d_chunk=64, tf32x3）を追加。
- 実行（すべて A100 80GB、D=256, Hq=16, Hkv=4、合成ランダム入力、parity は L=1024 full-tile Gemma4 mask）:
  - `p8c_prefill2d_d256_dchunk_tf32x3_20261215T222946Z`（ok, 16.8s, $0.016670）: 32x32 + d_chunk64 tf32x3 → 8K 9.75ms (0.313x) / 16K 16.94ms (0.680x)。
  - `p8c_prefill2d_d256_dchunk64_tf32x3_20261215T223134Z`（ok, 15.4s, $0.015351）: 64x64 + d_chunk64 tf32x3 → 8K 7.38ms (0.432x) / 16K 15.27ms (0.833x)。
  - `p8c_prefill2d_d256_32k64k_20261215T223253Z`（ok, 24.2s, $0.024014）: **32K 30.05ms vs 45.53ms (1.515x)**、**64K 57.42ms vs 187.82ms (3.271x)**。
  - `p8c_prefill2d_d256_128k256k_20261215T223413Z`（ok, 81.8s, $0.081341）: **128K 124.36ms vs 919.79ms (7.396x)**、**256K 251.25ms vs 3793.41ms (15.098x)**、peak VRAM 13,386 vs 13,402 MiB。
- **parity**: 全条件で full-tile Gemma4 mask parity **1e-6**（FP32 入力）；出力 finite。
- **考察**: D=256 では 16K までは Dense が速く、**32K を超えると 2D Sparse が優位**（64x64 + D-chunk + tf32x3）。256K では 15x のカーネル単体高速化。Gate 8C の 256K TTFT 短縮に向けたカーネル側の前提は確保。
- **未達・注意**: (1) 本結果は合成テンソル・カーネル単体の測定であり、実 9B/Gemma4 のモデル全体 TTFT/品質ではない。(2) 現在の `Phase8BAblationAttentionBackend` の arm6 は旧設定（32x32, ieee, d_chunkなし）のままなので、この最適化をモデル経路へ配線して再評価する必要がある。(3) p8b arm6 の 32K 品質劣化 (+0.1976) は q-tile 候補選択の粗さに起因し、カーネル高速化では解決しない。tile 選択の改善（より細かい q-tile / 層別予算 / 候補多様性）が別途必要。

### 6.14 2026-12-16 2D Sparse Prefill D=512（Gemma 4 12B Global 形状）スケーリング

- 実行: `p8c_prefill2d_d512_32k128k_20261215T223705Z`（A100 80GB、ok、88.1s、$0.087573）。形状: Hq=8, Hkv=1, D=512（Gemma 4 12B Global 8層と同型、合成ランダム入力）、d_chunk=64, 64x64 tile, tf32x3。

| seq_len | sparse ms | dense SDPA ms | speedup | sparse peak VRAM MiB | dense peak VRAM MiB |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 50.33 | 197.17 | **3.917x** | 1,397.4 | 2,165.4 |
| 65,536 | 101.46 | 919.69 | **9.065x** | 3,254.3 | 4,278.3 |
| 131,072 | 204.43 | 4,029.77 | **19.713x** | 6,457.6 | 8,505.6 |

- **parity**: full-tile Gemma4 mask **1e-6**（L=1024, FP32 入力）、出力 finite。
- **意味**: D=512（Gemma 4 12B/26B の Global head_dim=512）でも、D-chunk + 64x64 + tf32x3 により 32K で 3.9x、128K で 19.7x のカーネル単体高速化と VRAM 削減を確認。D=256 より早くから優位（D が大きいほど Dense のコストが増える）。
- **注意**: 合成入力・カーネル単体・単一層相当の測定であり、実 Gemma 4 重み、双方向画像マスクを含むモデル全体 E2E、256K 実測、品質は未検証。`TritonPrefill2DConfig.a100_performance()` を Phase 10A の Prefill 経路へ配線する際の有力候補。

### 6.15 2026-12-16 最適化 2D Prefill の実 9B モデル評価（arm6、64x64 tile + d_chunk + tf32x3）

- 実装: `p8b_16k_32k_ablation.py` に `--prefill-2d-optimized`（`TritonPrefill2DConfig.a100_performance()`）と `--prefill-keep-kv-tiles` を追加。arm6 の 2D Prefill を 64x64 tile・d_chunk=64・tf32x3・keep 32 tiles（2048 tokens/q-tile）で実 9B 評価。
- run: `p8b_arm6_prefill2d_opt_eval_20261215T224119Z`（A100 80GB、ok、249.4s、$0.247874）。4 PG-19 dev books、咲外部 dense を同一 run で測定。

| length | arm | mean NLL | ΔNLL vs dense | Needle | TTFT ms | TPOT eager ms | tile sparsity |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16K | Dense | 2.07560 | 0 | 1.0 | 1381.1 | 59.30 | 0 |
| 16K | arm6 opt | 2.11370 | **+0.038095** | 1.0 | 2144.0 | 71.46 | 88.26% |
| 32K | Dense | 1.89634 | 0 | 1.0 | 2938.2 | 58.49 | 0 |
| 32K | arm6 opt | 1.97272 | **+0.076376** | 1.0 | 4332.1 | 70.04 | 93.94% |

- 比較: 旧 arm6（32x32, keep32=1024 tokens, ieee）は 16K +0.0498 / 32K +0.1976。最適化構成で品質は改善（+0.0381 / +0.0764）したが **依然 0.03 基準を超過**。TTFT も Dense より遅い（16K +763ms、32K +1394ms）。
- **原因**: p8b の tile mask は q-tile 64〜128 rows が 32 KV tiles（2048 tokens）を共有する粗い選択であり、active tile 比率が 12.5%（16K）と高く、カーネル自体は速くても mask 構築・active tile 数・選択品質のトレードオフで Dense に勝てない。Step4 の 1% 超疎 mask での 15x/19.7x はカーネル性能の上限を示すが、モデル品質を保つ tile 選択（K≈1024-2048 tokens）では 2D 共有の粗さが効く。
- **結論**: 16K/32K では 2D Sparse Prefill を採用しない（Dense SDPA 維持）。64K 以上での crossover 検証、および q-tile 共有を細粒度化/層別化する選択アルゴリズムの研究が次段の課題。

### 6.16 2026-12-16 Gate 8B-L4 (64K) 正式 dev 評価（不合格）

- 事前登録: [phase8b_l4_64k_protocol_20261216.md](phase8b_l4_64k_protocol_20261216.md)（commit `adcea23`）。9 PG-19 dev books、15 custom needle trials、strict 基準（平均・CI上限 <=0.03）、arm3_stage0。
- run: `p8b_formal_gate_64k_20261215T224744Z`（A100 80GB、ok、778.3s、Function推定 **$0.773582**）。

| 長さ | arm | Dense NLL | HHSA NLL | ΔNLL mean | bootstrap 95% CI | Needle (Dense/HHSA) | 判定 |
|---|---|---:|---:|---:|---|---|---|
| 64K | K4096/C16384 | 2.087564 | 2.180155 | **+0.092591** | [-0.009537, 0.253101] | 15/15 / 15/15 | **FAIL**（mean>0.03, CI上限>0.03） |
| 64K | K8192/C32768 | 2.087564 | 2.131888 | **+0.044324** | [-0.027418, 0.147406] | 15/15 / 15/15 | **FAIL**（mean>0.03, CI上限>0.03） |

- 速度（graph）: Dense prefill 7329.5ms / TPOT 19.67ms/tok / peak 27,837 MiB、K4096 7307.6ms / 21.83ms / 27,872 MiB、K8192 7333.8ms / 27.78ms / 27,890 MiB（KV live 2099 MiB）。
- **解釈**: 8K 学習済み `arm3_stage0` のゼロショット 64K 外挿は、K8192 でも平均 ΔNLL +0.0443 と 0.03 基準を超え、書籍間分散も大きい（CI 幅 0.17）。16K/32K で観測された以上に 32K→64K の外挿ギャップが顕在化しており、**64K ステージの蒸留（または L11/L23 re-rank 等の局所最適化）なしに 256K 本蒸留へ進めない**ことを示す。
- **次**: 64K stage 蒸留（既存 curriculum の Stage 3/4 相当、`arm3_stage2_L32768` から 64K 24 steps）を実行し、同一 64K protocol で再評価する。

### 6.17 2026-12-16 64K Stage 蒸留（arm3 Stage 3）と 64K Gate 再評価（不合格）

- 実行: `s3_gad_9b_arm3_64k_stage_20261215T232257Z`（A100 80GB、ok、450.1s、$0.447390）。arm3 step 160 から同一 config/data/loss で Stage 3（L=65536, 24 steps）を継続。step 161–184、13.2s/step、VRAM 25.68 GiB、tokens_seen 4,173,734、backbone_preserved=true。stage3 checkpoint SHA-256 `22c27acd...`。
  - 初回3試行は strict-resume の後方互換不足（旧 trainer_state に `restrict_kl_mode` なし、`max_tokens`、3→4 stage の `stage_tokens`/`stage_fingerprints`）で失敗。既存 stage の完全一致を保ったまま loss の既定値と tail stage/horizon の拡張のみ許可する修正を実装し再実行（失敗4件は保全: $0.050912, $0.047822, $0.052739, $0.333088）。
  - 64K recall buckets cache (`ab9fb9c3072d...`) を Volume に新規保存（初回 build 272.6s、以降 hit）。
- **64K Gate 再評価**: `p8b_formal_gate_64k_stage3_20261215T233225Z`（A100 80GB、ok、767.1s、$0.762358）。9 PG-19 books、K4096/C16384 と K8192/C32768、15 needle trials、strict 基準。

| arm | Dense NLL | HHSA NLL | ΔNLL mean | bootstrap 95% CI | Needle (Dense/HHSA) | 判定 |
|---|---:|---:|---:|---|---|---|
| K4096/C16384 | 2.087564 | 2.184065 | **+0.096500** | [-0.005380, 0.251930] | 15/15 / 15/15 | **FAIL** |
| K8192/C32768 | 2.087564 | 2.130648 | **+0.043084** | [-0.026247, 0.146086] | 15/15 / 15/15 | **FAIL** |

- **比較**: 蒸留前（stage0）は K4096 +0.092591、K8192 +0.044324。蒸留後は K4096 +0.096500、K8192 +0.043084 と **ほぼ改善せず**（K8192 で -0.0012 のみ）。24 steps・0.2x LR・1.57M tokens の 64K 追加蒸留では 64K 外挿品質は回復しなかった。
- **速度**: Dense prefill 7150ms / TPOT 19.78ms/tok、K4096 7142ms / 21.97ms/tok、K8192 7149ms / 27.94ms/tok。
- **次**: 64K での L11/L23 re-rank（128K で大きな改善）を同一プロトコルで検証する。それでも不足なら 64K stage の学習量・loss 設計・L7/L27 対策の見直しが必要。

### 6.18 2026-12-16 64K L11/L23 Re-ranking follow-up（不合格）

- 事前登録: [phase8b_l4_64k_protocol_20261216.md](phase8b_l4_64k_protocol_20261216.md) §5。`p8b_formal_gate --rerank-followers 11 23`、stage3 checkpoint、9 PG-19 books、K4096/K8192、15 needle trials、strict 基準。
- run: `p8b_formal_gate_64k_stage3_rerank_20261215T235022Z`（A100 80GB、ok、755.7s、$0.751046）。

| arm | Dense NLL | HHSA NLL | ΔNLL mean | bootstrap 95% CI | Needle | 判定 |
|---|---:|---:|---:|---|---|---|
| K4096/C16384 + L11/L23 rerank | 2.087535 | 2.184292 | **+0.096757** | [-0.008503, 0.262488] | 15/15 / 15/15 | **FAIL** |
| K8192/C32768 + L11/L23 rerank | 2.087535 | 2.134743 | **+0.047207** | [-0.024313, 0.150521] | 15/15 / 15/15 | **FAIL** |

- **結果**: 64K では L11/L23 rerank は改善せず（rerank なし K4096 +0.0965 / K8192 +0.0431 に対して +0.0968 / +0.0472）。128K で有効だった rerank が 64K で効かない理由は、stage3 蒸留後の follower 特性または候補プール/予算設計の違いと推定。**Gate 8B-L4 (64K) は不合格**。
- **現在地**: 64K は (a) 8K 学習済み stage0、(b) 64K 24-step 追加蒸留 stage3、(c) L11/L23 rerank のいずれでも平均 ΔNLL 0.03 を満たさない。64K 以降（128K/256K）へ進むには、64K stage の学習量・loss 設計（Ranking/Output Distill・層別予算等）や 64K 用の data/curriculum 見直しが必要。現予算での 64K 追加試行はここで停止する。

### 6.19 2026-12-16 64K High-Budget K/C Follow-up（Gate 8B-L4 strict 合格）

- 事前登録: [phase8b_l4_64k_protocol_20261216.md](phase8b_l4_64k_protocol_20261216.md) §6（残高 $4.57 報告後にスナップショット更新、閾値・データ変更なし）。
- run: `p8b_formal_gate_64k_stage3_highbudget_20261216T103938Z`（A100 80GB、ok、788.2s、$0.783402）。stage3 checkpoint `22c27acd...`、9 PG-19 dev books、15 needle trials。

| arm | Dense NLL | HHSA NLL | ΔNLL mean | bootstrap 95% CI | t 95% CI | Needle | 判定 |
|---|---:|---:|---:|---|---|---|---|
| K16384/C65536 | 2.087535 | 2.077856 | **-0.009679** | [-0.028610, 0.011257] | [-0.034933, 0.015575] | 15/15 | **PASS** |
| K32768/C65536 | 2.087535 | 2.083911 | **-0.003624** | [-0.013528, 0.007214] | [-0.016700, 0.009451] | 15/15 | **PASS** |

- 速度: Dense prefill 6492.5ms / TPOT 19.35ms/tok、K16384 6397.2ms / 38.42ms、K32768 6578.3ms / 60.77ms。peak VRAM 27,837 / 27,872 / 27,891 MiB。
- **意味**: 64K Gate 8B-L4 は **高予算 K16384/C65536（25% トークン選択）または K32768/C65536（50%）で strict 合格**。64K の品質はフル候補プール＋大 K で回復する。ただし TPOT が Dense の約2.0x/3.1x であり、速度 Pareto は未達（Phase 8C/Adaptive K で改善対象）。低予算 K4096/K8192 の不合格は保全。
- **次**: K と C の効果を分離（K8192/C65536、K12288/C65536）。C 拡大のみで低 K が合格するか確認する。

### 6.20 2026-12-16 64K K/C 分離 Follow-up（C 拡大は無効、K16384 が閾値）

- run: `p8b_formal_gate_64k_stage3_kc_isolate_20261216T105904Z`（A100 80GB、ok、759.6s、$0.754921）。§6.19 の追加アームと同一 protocol（閾値変更なし）。

| arm | Dense NLL | HHSA NLL | ΔNLL mean | bootstrap 95% CI | Needle | 判定 |
|---|---:|---:|---:|---|---|---|
| K8192/C65536 | 2.087564 | 2.130648 | +0.043084 | [-0.026247, 0.146086] | 15/15 | FAIL |
| K12288/C65536 | 2.087564 | 2.119704 | +0.032140 | [-0.025383, 0.113251] | 15/15 | FAIL |

- K8192/C65536 は K8192/C32768（+0.043084、mean 2.130648）と**数値完全一致** → **C=32768→65536 は無効**、K8192 の選択結果は変わらない。
- K12288 は +0.03214 で 0.03 をわずかに超えるが、K16384 は -0.009679 で合格。**合格に必要な K は (12288, 16384]**。
- 書籍別: `pg19_validation_001_bfb98bc955` の大劣化（K8192 +0.4159 / K12288 +0.3183 / K16384 -0.0261）が低 K の平均・CI を支配。K16384 で解消。他書籍は ±0.05 以内。**特定書籍依存の閾値**であり、適応 K の好対象。
- 速度: K8192 TPOT 27.23ms (1.41x)、K12288 32.90ms (1.70x)、K16384 38.42ms (1.98x) vs Dense 19.35-19.38ms。prefill は 6.4-6.7s でほぼ同等。
- **結論**: Gate 8B-L4 (64K) は T=12288 以下では不合格、K16384/C65536 で strict 合格。次は (a) K14336 等で最小合格点を詰める、(b) 128K への拡張、(c) 64K 高速化（KIVI/INT8/2D Prefill 融合）が候補。

### 6.21 2026-12-16 64K 最小合格 K 追試（K14336 は不合格、閾値 (14336,16384]）

- run: `p8b_formal_gate_64k_stage3_k14336_20261216T111500Z`（A100 80GB、ok、585.5s、$0.581881）。事前登録 §8、stage3 checkpoint、9 books/15 trials、strict 基準変更なし。
- **K14336/C65536**: Dense 2.087535、HHSA 2.119343、**ΔNLL +0.031807**、bootstrap 95% CI [-0.020176, 0.108354]、Needle 15/15 → **不合格**。
- `pg19_validation_001_bfb98bc955` の劣化 +0.3078 が主因（K8192 +0.4159、K12288 +0.3183、K14336 +0.3078、K16384 -0.0261）。他書籍は ±0.071 以内。
- 速度: TPOT 36.86ms vs Dense 19.84ms (1.86x)、prefill 7264.5 vs 7264.9ms。
- **結論**: 64K Gate 8B-L4 の合格は **K16384/C65536（25% トークン選択、ΔNLL -0.009679、CI [-0.028610, 0.011257]）** が現時点の最小確認点。K を 1 冊の難書籍の必要ブロック集合が取れる閾値まで増やす必要があり、これは適応 K / 層別予算の重要な研究対象。
- 予算: 2026-12-16 19:35 報告残高 $4.57 に対し、本夜 3 run 支出 **$2.120204**、推定残高 **約 $2.45**。$1.50 予備を確保し、有料 run はここで停止。

### 6.22 2026-12-17 128K 探索スクリーニング（stage3 高予算・stage0 低 K ともに平均 0.03 未達）

- 事前登録: [phase8b_l5_128k_screen_protocol_20261217.md](phase8b_l5_128k_screen_protocol_20261217.md)。残高は Modal billing summary から推定 $2.42（2026-12-17 01:30 JST）、ユーザーの aggressive continuation 指示を受け予備費を一時 $0.50 に変更。128K eligible books は **001, 002, 003, 004 の 4 冊**（006 は非 eligible; 事前想定を訂正）。
- run1: `p8b_formal_gate_128k_screen_20261216T163102Z`（ok、660.1s、$0.656061）— stage3 + **K16384/C131072** + L11/L23 rerank。
  - Dense 2.090749 / HHSA 2.124804、**ΔNLL +0.034056**、bootstrap 95% CI [0.016447, 0.063535]、Needle 10/10（drop 0）→ **FAIL**（mean 0.03 を +0.004056 超過）。
  - 書籍別: 001 +0.0246、002 +0.0781、003 +0.0198、004 +0.0137。
  - 速度: Dense prefill 16393.9ms / TPOT 24.34ms / peak 37,610 MiB、HHSA 16575.1ms / 39.31ms / 37,670 MiB。
- run2: `p8b_formal_gate_128k_screen_stage0_20261216T164407Z`（ok、732.0s、$0.727562）— stage0 + **K4096/C16384** + L11/L23 rerank（No Clamp）。
  - Dense 2.090779 / HHSA 2.135124、**ΔNLL +0.044344**、bootstrap 95% CI [-0.045485, 0.136659]、Needle 10/10 → **FAIL**。
  - 書籍別: 001 -0.0784、002 +0.1720、003 +0.0531、004 +0.0306。
  - 速度: Dense prefill 16656.8ms / TPOT 24.35ms / peak 37,610 MiB、HHSA 16587.5ms / **22.43ms**（0.92x、Dense より高速）/ 37,669 MiB。
- **解釈**: 同一 4 books で stage3 + 高予算は stage0 低 K より品質が良い（+0.0341 vs +0.0443）が、いずれも平均 0.03 未達。低 K 構成は 128K で TPOT が Dense を上回る（22.43 vs 24.35ms）が、book 002 の大劣化（+0.17〜+0.08）が支配的。128K の品質ゲートには 128K 蒸留/curriculum、または L23/L27 等の層別対策・適応 K が必要。過去の「+0.0268」は別 book 集合（001/002/004/006）の点推定値であり、現行 eligible 4 冊では再現しなかった。
- 支出: $0.656061 + $0.727562 = **$1.383623**。推定残高 $2.42 − $1.383623 = **約 $1.04**（予備 $0.50）。
