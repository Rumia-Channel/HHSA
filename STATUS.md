# HHSA Research Status

## Current phase
Phase 4 — CSA2 型階層検索・層間候補共有と再ランキング（Backbone・Main KV・Indexer 重みすべて固定 / zero-shot）（**Gate 4 合格（3 seeds: `42, 43, 44`, `r=4, K=512`）**: **標準採用 `g=2, C=2048 (4K)`**［`N=2048` 100 文書 `Δdense=+0.0026±0.0001`, `Δp3=+0.0000±0.0000`, `Ret=1.0000` / `N=4096` 64 文書 `Δdense=+0.0094±0.0001 <= 0.03`, `Δp3=+0.0005±0.0001 <= 0.03`, **`PoolCR=0.9803 >= 0.95`**, **`PoolMR=0.9868 >= 0.95`**, 適格クエリ検索対象数削減 `1.146x` vs QSA（`4.59x` vs `r=1`）, **`Ret@4K=1.0000 (15/15)`** / 未学習長 `N=8192` 12 文書 `Δdense=+0.0196 <= 0.03`, `Δp3=+0.0022`, `PoolMR=0.9514 >= 0.95`, 検索削減 `1.394x`, `Ret@8K=0.7556±0.1018`］および **高圧縮通過オプション `g=2, C=1024 (2K)`**［`N=4096` `Δdense=+0.0126±0.0003`, `Δp3=+0.0037±0.0003`, `PoolMR=0.9532 >= 0.95`, **`PoolCR=0.8896`**, 検索削減 **`1.401x` vs QSA（`5.61x` vs `r=1`）**, **`Ret@4K=1.0000 (15/15)`**］の両構成が全 3 seeds で Gate 4 を満たし `CandidateCache` 解放後残留 `0 bytes`。一方 Stage A 探索で固定周期 `g>=4`（例: `g=4, C=2048`）は `L04–L27` の全層で `PoolMR>=0.9836` にもかかわらず `G0: L00->L03` のみ `PoolMR=0.7034` に低下して `Δp3=+0.0356 > 0.03` で不合格。参照実装は Dense-mask のため実測速度向上は Phase 7 まで未確定、`N=16384/32768` は Arc A770 + WDDM 保護のため `blocked`。AGENTS.md に従い Gate 4 完了時点で停止し、Phase 5 移行のユーザー承認待ち）

## Completed tasks (with evidence)
1. **Phase 0 基盤・基準モデル完了**（`1fab371`, `177667c`, `99b80dd`, `5f96f39`, `79041b2`）
   - 環境固定: Python `3.14.7`, `torch==2.15.0+xpu`, `triton-xpu==3.9.0`, `transformers==5.24.0`, `datasets==5.2.0`, `accelerate==1.16.0`, `huggingface-hub==2.4.0`, `pytest==9.2.0`（[pyproject.toml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/pyproject.toml), [uv.lock](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/uv.lock), [requirements.lock.txt](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/requirements.lock.txt)）。GPU: Intel Arc A770 Graphics (`16,706,793,472` bytes VRAM, Windows-11)。
   - モデル・データピン留め: `Qwen/Qwen3-0.6B-Base` (`revision=da87bfb608c14b7cf20ba1ce41287e8de496c0cd`)、[data/eval_corpus_v1/](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/eval_corpus_v1/manifest.yaml)（`dataset_sha=64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812`, `dev=100`, `test=100` 未使用保持）、[data/train_corpus_v1/](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/train_corpus_v1/manifest.yaml)（`train_dataset_sha=e1d0b416d3dfedbdb2a0c404a0e4bb0bb2265d0c5443c657b10b95faaa0b6bff`, `977` 文書・`7,520,037` tokens）。
   - Core 契約・Streaming Observer・Dense-mask 参照カーネル・`Qwen3Adapter`（無改造 `eager` と `max |ΔNLL|=0.0` 一致）および Phase 0 基準値を保存（[runs/phase0_baseline_qwen3_0.6b/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase0_baseline_qwen3_0.6b/manifest.yaml)）。
2. **Phase 1 Oracle Sparse Attention + 層間共有診断完了（Gate 1 合格）**（`0781c78`, `f0ac8f0`, `ac4814b`, `9557214`）
   - 全 28 層 `block_oracle_sum` (`r=4, K=512`) を選定し `O1–O4`・Retrieval EM `1.0` を確認（[runs/phase1_oracle/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/manifest.yaml)）。Phase 4 用層間候補共有診断を保存（[runs/phase1_oracle/cross_layer_diag.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/cross_layer_diag.json)）。
3. **Phase 2 DSA 型 `r=1` 学習可能 Indexer 完了（Gate 2 合格, 3 seeds）**（`a9e0e6a`–`c14d89b`）
   - `r=1, K=512, Q=4, K=1, d=64`, パラメータ数 `9,293,424`, Indexer KV BF16 `3,584 bytes/token`。5M tokens (`2K->4K`) 学習を 3 seeds (`42, 43, 44`) で実施し、全 seed Gate 2 合格（[runs/phase2_indexer/summary_3seeds_5m_v2.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase2_indexer/summary_3seeds_5m_v2.json)）。
4. **Phase 3 QSA 型 `r=4` 学習可能 Indexer 完了（Gate 3 合格, 3 seeds）**（`a63e007`–`7720b87`）
   - `r=4, K=512, Q=4, K=1, head_dim=128, partial_rotary_factor=0.5 (rotary_dim=64), pre_pool_k_norm=true, teacher_pool=sum`, パラメータ数 `18,472,048`, Indexer KV BF16 `1,792 bytes/token`（`2.00x` 削減）、累計 5M tokens (`2K->4K`) を全 3 seeds (`42, 43, 44`) で完了し Gate 3 合格（[runs/phase3_qsa/summary_3seeds_5m.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase3_qsa/summary_3seeds_5m.json)）。
5. **Phase 4 CSA2 型 `CandidateCache`・階層検索バックエンド・Adapter 配線と 10 件の検証テスト実装**（`bc5d7b1`）
   - [src/hhsa/cache/candidate_cache.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/cache/candidate_cache.py)（`request_id`, `query_positions`, `query_doc_ids` 厳格隔離・チャンク再結合・グループ終端での即時破棄とバイト数計測）、[src/hhsa/core/hierarchical_indexer.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/hierarchical_indexer.py)（動的 `build_layer_search_schedule`, `extract_candidate_pool_from_mask`, `map_candidate_pool_to_block_slots`（重複候補除去含む）, `select_topk_blocks_from_candidates`, `HierarchicalEvalDiagnostics`, `HierarchicalSparseAttentionBackend`）、[src/hhsa/core/indexer.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/indexer.py)（GQA 対応 `TokenIndexer.score_candidates`）、[src/hhsa/core/compressor.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/compressor.py)（`block_segment_ids` による packed 文書セグメント分離）、[src/hhsa/core/sparse_attention.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/sparse_attention.py)（共通ブロック準備・コア計算ヘルパ抽出）、[src/hhsa/core/contracts.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/contracts.py)（`AttentionInputs.request_id`）、[src/hhsa/adapters/qwen3.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/adapters/qwen3.py)（`CandidateCache` と `request_context` 配線）。
   - [tests/test_hierarchical_indexer.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/tests/test_hierarchical_indexer.py) にキャッシュ隔離と破棄・`g=1`/`C>=N` 一致・未来ブロック非漏洩因果性・パディング/packed/バッチ隔離・論理/物理順列不変性・重複/空集合/端数/境界・クエリ分割不変性・Prefill/Decode (`DynamicCache`, ragged 左パディング, 2 リクエスト並列隔離)・Pool Recall と削減率診断・Arc A770 XPU スモークの **10 件（全体 81 件）**を実装し全合格。
6. **Phase 4 評価ハーネス・Stage A `(g, C)` 探索・Stage B 3-seed 完全検証（ゼロショット階層検索）**（`271d656`, `d7b182d`, `33ed205`, `208a25d`, `6e7da0d`, `c1e1333`, `224cf62`, `70a8135`）
   - [configs/phase4.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/configs/phase4.yaml) および [src/hhsa/eval/hierarchical_eval.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/hierarchical_eval.py) で Phase 3 チェックポイント（`p3_r4_qsa_5m_s{42,43,44}`）を変更せずそのまま用い、Dense・Oracle・独立 QSA（`g=1`）・Recent・Random と同一データ・同一予算 `K=512` でペア比較。
   - Stage A（`seed=42`, [screen_grid_s42.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/screen_grid_s42.json)）で `C >= N` 一致（`N=2048/4096` ともに `Δp3=+0.0000`）を確認後、`g in {2,4,7} x C in {1024,2048,4096}` を `2K/4K/8K` で網羅探索。`g=2, C=2048` と `g=2, C=1024` が Gate 4 基準を通過し、`g>=4` の失敗要因が全層均一劣化ではなく `G0: L00->L03`（`PoolMR=0.7034`）の局所ボトルネックであることを層別診断で特定（`L04–L27` はすべて `PoolMR >= 0.9836`）。
   - Stage B（`seeds=42, 43, 44` Full Dev + 8K + Retrieval）で `p4_g2_c2048_s{42,43,44}` および `p4_g2_c1024_s{42,43,44}` の全 6 本が `status: passed` を達成し、集計結果を [runs/phase4_hierarchical/summary_3seeds.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/summary_3seeds.json) に保存。

## Last commands and test results
- **最終コード編集後の全テストスイート（コミット `bc5d7b1` 時点、Python/テスト本体は以降不変）**:
  - `uv run pytest -v` → **81 passed in 24.93s**（0 failed, 0 skipped; XPU スモーク・評価コーパス整合性テスト含む）
- **Phase 4 評価コマンドと結果**:
  - Stage A Screen Grid（`seed=42`, `2K/4K/8K` + `C >= N` 一致確認）:
    `uv run python -m hhsa.eval.hierarchical_eval --config configs/phase4.yaml --mode screen-grid --seed 42` → exit 0（[screen_grid_s42.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/screen_grid_s42.json), `cc_end=0`）
  - Stage B Full + 8K（`g=2, C=2048`, `seeds=42, 43, 44`）:
    `uv run python -m hhsa.eval.hierarchical_eval --config configs/phase4.yaml --mode full --group-size 2 --candidate-budget 2048 --seed {42,43,44}` → exit 0（[s42](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/p4_g2_c2048_s42/manifest.yaml), [s43](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/p4_g2_c2048_s43/manifest.yaml), [s44](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/p4_g2_c2048_s44/manifest.yaml) すべて `status: passed`）
  - Stage B Full + 8K（`g=2, C=1024`, `seeds=42, 43, 44`）:
    `uv run python -m hhsa.eval.hierarchical_eval --config configs/phase4.yaml --mode full --group-size 2 --candidate-budget 1024 --seed {42,43,44}` → exit 0（[s42](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/p4_g2_c1024_s42/manifest.yaml), [s43](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/p4_g2_c1024_s43/manifest.yaml), [s44](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/p4_g2_c1024_s44/manifest.yaml) すべて `status: passed`）
  - 3-seed 集計生成:
    `uv run python -m hhsa.eval.hierarchical_eval --config configs/phase4.yaml --mode aggregate --configs g2_c2048 g2_c1024` → exit 0（[runs/phase4_hierarchical/summary_3seeds.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/summary_3seeds.json)）
  - `test.jsonl` 未使用整合性検証（Python `hashlib`）:
    [data/eval_corpus_v1/test.jsonl](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/eval_corpus_v1/test.jsonl) SHA-256 = `f042cae31fd07fbe8f63774b8941fde2e5055ae160b7b3e64bac7fd62140bb3b`（Phase 0 凍結以降完全不変、`mtime=1795519016.210951`）

## Accepted baseline / comparison run IDs
- **Phase 0 / Phase 1 / Phase 2 参照ベースライン**:
  - `phase0_baseline_qwen3_0.6b` / `n4096` / `n8192`（無改造 Dense SDPA / Dense Adapter 基準）
  - `phase1_oracle_all_block_oracle_sum_r4_K512_n4096`（Gate 1 構成 `r=4, K=512`）および `phase1_cross_layer_diag`（Phase 4 用候補共有診断）
  - `p2_r1_5m_v2_s{42,43,44}`（Gate 2 採用構成: `r=1, K=512, d=64`, パラメータ `9,293,424`, Indexer KV `3,584 BF16 B/tok`, 5M `2K->4K`）

- **Phase 3 Gate 3 採用構成（`p3_r4_qsa_5m_s{42,43,44}`, `r=4, K=512, d=128, rotary=0.5, pre_pool_k_norm=true, sum`, パラメータ `18,472,048`, Indexer KV `1,792 BF16 B/tok`, 5M tokens `2K->4K`）**
  1. **同一データ・同一予算（`K=512`）比較表（3-seed 平均 ± 標本標準偏差）**:

     | 長さ (文書数 / eval tok) | 手法 | NLL | PPL | `Δtotal` vs Dense | `Δsparsity` | `Δidx` | KL | `MassRec_el` (`p05`) | `CandRec_el` (`p05`) [Block / Tok] | 検索対象数 (削減率) | Ret EM (`15試行`) |
     |---|---|---|---|---|---|---|---|---|---|---|---|
     | `N=2048` (`100` / `204,700`) | Dense Adapter | `2.0147` | `7.499` | `0.0000` | `—` | `—` | `—` | `—` | `—` | `—` | `—` (`SDPA: 1.0`) |
     | | Oracle `r=1` | `2.0157` | `7.506` | `+0.0010` | `+0.0010` | `0.0000` | `—` | `0.9792` | `—` | `1280.0` (`1.00x`) | `—` |
     | | Oracle `r=4 sum` | `2.0164` | `7.512` | `+0.0017` | `+0.0017` | `0.0000` | `—` | `0.9665` | `—` | `319.4` (`4.01x`) | `—` |
     | | Oracle `r=4 max` | `2.0167` | `7.514` | `+0.0020` | `+0.0020` | `0.0000` | `—` | `0.9652` | `—` | `319.4` (`4.01x`) | `—` |
     | | Phase 2 Learned `r=1` (3 seeds) | `2.0164 ± 0.0001` | `7.511 ± 0.001` | `+0.0016 ± 0.0001` | `+0.0010` | `+0.0007 ± 0.0001` | `0.0895` | `0.9717` (`0.9193`) | `0.8276` (`0.7018`) | `1280.0` (`1.00x`) | `1.0000 ± 0.0000` |
     | | **Phase 3 Learned `r=4` QSA (3 seeds)** | **`2.0174 ± 0.0001`** | **`7.519 ± 0.001`** | **`+0.0026 ± 0.0001`** | **`+0.0017`** | **`+0.0009 ± 0.0001`** | **`0.0767`** | **`0.9579`** (`0.8818`) | **`0.8238`** (`0.6903`) / `0.7367` | **`319.37` (`4.01x`)** | **`1.0000 ± 0.0000`** |
     | | Recent (`K=512`) | `3.4241` | `30.694` | `+1.4093` | `—` | `—` | `—` | `0.3165` | `—` | `—` | `—` |
     | | Random `r=4` | `3.5020` | `33.182` | `+1.4873` | `—` | `—` | `—` | `0.5351` | `—` | `319.4` (`4.01x`) | `—` |
     | `N=4096` (`64` / `262,080`) | Dense Adapter | `2.1616` | `8.685` | `0.0000` | `—` | `—` | `—` | `—` | `—` | `—` | `—` (`SDPA: 1.0`) |
     | | Oracle `r=1` | `2.1650` | `8.715` | `+0.0034` | `+0.0034` | `0.0000` | `—` | `0.9570` | `—` | `2304.0` (`1.00x`) | `—` |
     | | Oracle `r=4 sum` | `2.1691` | `8.750` | `+0.0074` | `+0.0074` | `0.0000` | `—` | `0.9335` | `—` | `575.4` (`4.00x`) | `—` |
     | | Oracle `r=4 max` | `2.1692` | `8.751` | `+0.0076` | `+0.0076` | `0.0000` | `—` | `0.9316` | `—` | `575.4` (`4.00x`) | `—` |
     | | Phase 2 Learned `r=1` (3 seeds) | `2.1671 ± 0.0002` | `8.733 ± 0.002` | `+0.0055 ± 0.0002` | `+0.0034` | `+0.0021 ± 0.0002` | `0.1065` | `0.9438` (`0.8554`) | `0.7691` (`0.6139`) | `2304.0` (`1.00x`) | `1.0000 ± 0.0000` |
     | | **Phase 3 Learned `r=4` QSA (3 seeds)** | **`2.1705 ± 0.0002`** | **`8.763 ± 0.001`** | **`+0.0089 ± 0.0002`** | **`+0.0074`** | **`+0.0015 ± 0.0002`** | **`0.0921`** | **`0.9215`** (`0.8053`) | **`0.7658`** (`0.6010`) / `0.6552` | **`575.37` (`4.00x`)** | **`1.0000 ± 0.0000`** |
     | | Recent (`K=512`) | `3.8344` | `46.268` | `+1.6728` | `—` | `—` | `—` | `0.2960` | `—` | `—` | `—` |
     | | Random `r=4` | `4.9910` | `147.084` | `+2.8294` | `—` | `—` | `—` | `0.3916` | `—` | `575.4` (`4.00x`) | `—` |
     | `N=8192` (`12` 均衡 / `98,292`, 未学習長) | Dense Adapter | `1.9064` | `6.728` | `0.0000` | `—` | `—` | `—` | `—` | `—` | `—` | `—` (`SDPA: 1.0`) |
     | | Oracle `r=1` | `1.9129` | `6.773` | `+0.0065` | `+0.0065` | `0.0000` | `—` | `0.9324` | `—` | `4352.0` (`1.00x`) | `—` |
     | | Oracle `r=4 sum` | `1.9204` | `6.824` | `+0.0140` | `+0.0140` | `0.0000` | `—` | `0.9002` | `—` | `1087.4` (`4.00x`) | `—` |
     | | Oracle `r=4 max` | `1.9209` | `6.827` | `+0.0146` | `+0.0146` | `0.0000` | `—` | `0.8977` | `—` | `1087.4` (`4.00x`) | `—` |
     | | Phase 2 Learned `r=1` (3 seeds) | `1.9191 ± 0.0001` | `6.815 ± 0.000` | `+0.0128 ± 0.0001` | `+0.0065` | `+0.0063 ± 0.0001` | `0.2566` | `0.9076` (`0.7745`) | `0.6774` (`0.4303`) | `4352.0` (`1.00x`) | `0.5778 ± 0.2037` |
     | | **Phase 3 Learned `r=4` QSA (3 seeds)** | **`1.9238 ± 0.0003`** | **`6.847 ± 0.002`** | **`+0.0174 ± 0.0003`** | **`+0.0140`** | **`+0.0034 ± 0.0003`** | **`0.2049`** | **`0.8794`** (`0.7210`) | **`0.6715`** (`0.3990`) / `0.5626` | **`1087.37` (`4.00x`)** | **`0.7778 ± 0.0770`** |
     | | Recent (`K=512`) | `3.6474` | `38.375` | `+1.7410` | `—` | `—` | `—` | `0.2902` | `—` | `—` | `—` |
     | | Random `r=4` | `6.0471` | `422.904` | `+4.1408` | `—` | `—` | `—` | `0.2905` | `—` | `1087.4` (`4.00x`) | `—` |

  2. **Seed 別内訳（Phase 3 5M Full Eval + Retrieval + Peak VRAM alloc）**:
     - `seed=42` (`p3_r4_qsa_5m_s42`):
       - `N=2048`: `NLL=2.0173`, `Δtotal=+0.0025 [+0.0020, +0.0031]`, `Δidx=+0.0008 [+0.0004, +0.0012]`, `Δ vs P2 r=1=+0.0010`, `KL=0.0767`, `MassRec=0.9580`, `CandRec=0.8240`, `Ret=1.0000 (15/15)`, VRAM=`2,048,140,800 B`
       - `N=4096`: `NLL=2.1704`, `Δtotal=+0.0087 [+0.0076, +0.0101]`, `Δidx=+0.0013 [+0.00002, +0.0026]`, `Δ vs P2 r=1=+0.0035`, `KL=0.0918`, `MassRec=0.9218`, `CandRec=0.7663`, `Ret=1.0000 (15/15)`, VRAM=`2,052,351,488 B`
       - `N=8192`: `NLL=1.9241`, `Δtotal=+0.0178 [+0.0127, +0.0231]`, `Δidx=+0.0038 [-0.0019, +0.0096]`, `Δ vs P2 r=1=+0.0050`, `KL=0.2110`, `MassRec=0.8786`, `CandRec=0.6647`, `Ret=0.7333 (11/15; depth 0.1/0.3/0.5/0.7/0.9 = 0.67/1.0/0.33/0.67/1.0)`, VRAM=`2,323,523,584 B`
     - `seed=43` (`p3_r4_qsa_5m_s43`):
       - `N=2048`: `NLL=2.0173`, `Δtotal=+0.0026 [+0.0021, +0.0031]`, `Δidx=+0.0009 [+0.0005, +0.0013]`, `Δ vs P2 r=1=+0.0009`, `KL=0.0770`, `MassRec=0.9578`, `CandRec=0.8235`, `Ret=1.0000 (15/15)`
       - `N=4096`: `NLL=2.1706`, `Δtotal=+0.0090 [+0.0078, +0.0104]`, `Δidx=+0.0015 [+0.0002, +0.0030]`, `Δ vs P2 r=1=+0.0034`, `KL=0.0927`, `MassRec=0.9210`, `CandRec=0.7649`, `Ret=1.0000 (15/15)`
       - `N=8192`: `NLL=1.9235`, `Δtotal=+0.0172 [+0.0127, +0.0216]`, `Δidx=+0.0032 [-0.0023, +0.0081]`, `Δ vs P2 r=1=+0.0043`, `KL=0.1977`, `MassRec=0.8794`, `CandRec=0.6787`, `Ret=0.7333 (11/15; depth 0.1/0.3/0.5/0.7/0.9 = 1.0/1.0/0.0/0.67/1.0)`
     - `seed=44` (`p3_r4_qsa_5m_s44`):
       - `N=2048`: `NLL=2.0175`, `Δtotal=+0.0028 [+0.0023, +0.0033]`, `Δidx=+0.0011 [+0.0006, +0.0015]`, `Δ vs P2 r=1=+0.0011`, `KL=0.0765`, `MassRec=0.9580`, `CandRec=0.8240`, `Ret=1.0000 (15/15)`
       - `N=4096`: `NLL=2.1707`, `Δtotal=+0.0090 [+0.0078, +0.0106]`, `Δidx=+0.0016 [+0.0003, +0.0031]`, `Δ vs P2 r=1=+0.0035`, `KL=0.0919`, `MassRec=0.9218`, `CandRec=0.7664`, `Ret=1.0000 (15/15)`
       - `N=8192`: `NLL=1.9237`, `Δtotal=+0.0174 [+0.0122, +0.0225]`, `Δidx=+0.0033 [-0.0025, +0.0089]`, `Δ vs P2 r=1=+0.0046`, `KL=0.2059`, `MassRec=0.8802`, `CandRec=0.6710`, `Ret=0.8667 (13/15; depth 0.1/0.3/0.5/0.7/0.9 = 1.0/1.0/0.67/0.67/1.0)`

  3. **失敗事例・アブレーション全記録（`seed=42`, 非削除保持）**:
     - `p3_r4_sum_1m_s42`（1M @ 2K, `d=64`, `sum`, `grad_accum=1`）: Screen `N=2048 Δtotal=+0.0172 (Δidx=+0.0149), KL=0.1742, MassRec=0.9452, CandRec=0.7466, Ret@2K=0.9333 (14/15)`; `N=4096 Δtotal=+0.0389, Ret@4K=0.2000 (3/15)`（`status: failed`）。
     - `p3_r4_max_1m_s42`（1M @ 2K, `d=64`, `max`, `grad_accum=1`）: Screen `N=2048 Δtotal=+0.0209 (Δidx=+0.0187), KL=0.1930, MassRec=0.9405, CandRec=0.7047, Ret@2K=0.8000 (12/15)`; `N=4096 Δtotal=+0.0477, Ret@4K=0.1333 (2/15)`（`status: failed`）。
     - `p3_r4_sum_5m_s42`（5M, `d=64`, `sum`）: Full `N=2048 Δtotal=+0.0067 (Δidx=+0.0050), Ret@2K=1.0000 (15/15)`; `N=4096 Δtotal=+0.0218 (Δidx=+0.0144), Ret@4K=0.9333 (14/15)`（Gate 3 `failed`）; `N=8192 Δtotal=+0.0403, Ret@8K=0.2000 (3/15)`。
     - `p3_r4_d128_sum_1m_s42`（1M @ 2K, `d=128, rotary=1.0, grad_accum=4, 123 steps`）: Screen `N=2048 Δtotal=+0.0308 (Δidx=+0.0285), KL=0.2385, Ret@2K=0.5333 (8/15)`; `N=4096 Ret@4K=0.1333 (2/15)`（Fast-Screen 未通過、`status: failed`）。
     - `p3_r4_qsa_1m_s42`（1M @ 2K 段階評価, `d=128, rotary=0.5, pre_pool_k_norm=true, grad_accum=1`）: Screen `N=2048 Δtotal=+0.0087 (Δidx=+0.0064), KL=0.1147, MassRec=0.9516, CandRec=0.7835, Ret@2K=1.0000 (15/15)`; 未学習 `N=4096 Δtotal=+0.0159 (Δidx=+0.0090), Ret@4K=0.9333 (14/15)`（`manifest_screen.yaml` は未学習 4K のため `failed` 判定だが 1M Fast-Screen 基準は全通過、その後 5M Stage 2 へ継続）。

- **Phase 4 Gate 4 採用構成（`p4_g2_c2048_s{42,43,44}` および高圧縮通過オプション `p4_g2_c1024_s{42,43,44}`, zero-shot ゼロ追加学習）**
  1. **同一データ・同一予算（`K=512, r=4`）Full 3-seed 比較表（平均 ± 標本標準偏差）**:

     | 長さ (文書数) | 手法 | NLL | PPL | `Δdense` | `Δp3` vs 独立QSA | `MassRec` (`p05`) | `PoolCR` (`p05`) | `PoolMR` (`p05`) | 検索対象数 (対QSA / 対r=1) | Ret EM (`15試行`) | CandCache Peak/End |
     |---|---|---|---|---|---|---|---|---|---|---|---|
     | `N=2048` (`100`) | Dense Adapter | `2.0147` | `7.499` | `0.0000` | `—` | `—` | `—` | `—` | `—` | `—` (`SDPA: 1.0`) | `—` |
     | | Oracle `r=4 sum` | `2.0164` | `7.512` | `+0.0017` | `—` | `0.9665` | `—` | `—` | `319.4` (`—` / `4.01x`) | `—` | `—` |
     | | Phase 3 独立 QSA (`g=1`) | `2.0174 ± 0.0001` | `7.519 ± 0.001` | `+0.0026 ± 0.0001` | `0.0000` | `0.9579` (`0.8818`) | `—` | `—` | `319.37` (`1.00x` / `4.01x`) | `1.0000 ± 0.0000` | `—` |
     | | **Phase 4 `g=2, C=2048`** (`C>=N`) | **`2.0174 ± 0.0001`** | **`7.519 ± 0.001`** | **`+0.0026 ± 0.0001`** | **`+0.0000 ± 0.0000`** | `0.9579` (`0.8818`) | `1.0000` (`1.0000`) | `1.0000` (`1.0000`) | `319.37` (`1.000x` / `4.01x`) | **`1.0000 ± 0.0000`** | `4.72 MB` / `0 B` |
     | | **Phase 4 `g=2, C=1024`** | **`2.0177 ± 0.0002`** | **`7.521 ± 0.001`** | **`+0.0030 ± 0.0002`** | **`+0.0004 ± 0.0002`** | `0.9575` (`0.8801`) | `0.9594` (`0.8346`) | `0.9864` (`0.9434`) | **`276.57` (`1.155x` / `4.63x`)** | **`1.0000 ± 0.0000`** | `3.41 MB` / `0 B` |
     | | Recent / Random `r=4` | `3.4241` / `3.5020` | `30.694` / `33.182` | `+1.4093` / `+1.4873` | `—` | `0.3165` / `0.5351` | `—` | `—` | `—` / `319.4` | `—` | `—` |
     | `N=4096` (`64`) | Dense Adapter | `2.1616` | `8.685` | `0.0000` | `—` | `—` | `—` | `—` | `—` | `—` (`SDPA: 1.0`) | `—` |
     | | Oracle `r=4 sum` | `2.1691` | `8.750` | `+0.0074` | `—` | `0.9335` | `—` | `—` | `575.4` (`—` / `4.00x`) | `—` | `—` |
     | | Phase 3 独立 QSA (`g=1`) | `2.1705 ± 0.0002` | `8.763 ± 0.001` | `+0.0089 ± 0.0002` | `0.0000` | `0.9215` (`0.8053`) | `—` | `—` | `575.37` (`1.00x` / `4.00x`) | `1.0000 ± 0.0000` | `—` |
     | | **Phase 4 `g=2, C=2048`** | **`2.1711 ± 0.0001`** | **`8.768 ± 0.001`** | **`+0.0094 ± 0.0001`** | **`+0.0005 ± 0.0001`** | **`0.9216`** (`0.8054`) | **`0.9803`** (`0.9029`) | **`0.9868`** (`0.9419`) | **`502.11` (`1.146x` / `4.59x`)** | **`1.0000 ± 0.0000`** | `12.85 MB` / `0 B` |
     | | **Phase 4 `g=2, C=1024`** | **`2.1743 ± 0.0003`** | **`8.796 ± 0.003`** | **`+0.0126 ± 0.0003`** | **`+0.0037 ± 0.0003`** | `0.9204` (`0.8030`) | `0.8896` (`0.6982`) | **`0.9532`** (`0.8587`) | **`410.64` (`1.401x` / `5.61x`)** | **`1.0000 ± 0.0000`** | `7.47 MB` / `0 B` |
     | | Recent / Random `r=4` | `3.8344` / `4.9910` | `46.268` / `147.084` | `+1.6728` / `+2.8294` | `—` | `0.2960` / `0.3916` | `—` | `—` | `—` / `575.4` | `—` | `—` |
     | `N=8192` (`12`, 未学習長) | Dense Adapter | `1.9064` | `6.728` | `0.0000` | `—` | `—` | `—` | `—` | `—` | `—` (`SDPA: 1.0`) | `—` |
     | | Oracle `r=4 sum` | `1.9204` | `6.824` | `+0.0140` | `—` | `0.9002` | `—` | `—` | `1087.4` (`—` / `4.00x`) | `—` | `—` |
     | | Phase 3 独立 QSA (`g=1`) | `1.9238 ± 0.0003` | `6.847 ± 0.002` | `+0.0174 ± 0.0003` | `0.0000` | `0.8794` (`0.7210`) | `—` | `—` | `1087.37` (`1.00x` / `4.00x`) | `0.7778 ± 0.0770` | `—` |
     | | **Phase 4 `g=2, C=2048`** | **`1.9260 ± 0.0004`** | **`6.862 ± 0.003`** | **`+0.0196 ± 0.0004`** | **`+0.0022 ± 0.0003`** | `0.8795` (`0.7212`) | `0.9199` (`0.7087`) | **`0.9514`** (`0.8411`) | **`780.01` (`1.394x` / `5.58x`)** | `0.7556 ± 0.1018` | `29.62 MB` / `0 B` |
     | | **Phase 4 `g=2, C=1024`** | **`1.9312 ± 0.0021`** | **`6.897 ± 0.014`** | **`+0.0248 ± 0.0021`** | **`+0.0074 ± 0.0022`** | `0.8776` (`0.7161`) | `0.7951` (`0.5092`) | `0.9094` (`0.7563`) | **`669.06` (`1.625x` / `6.50x`)** | `0.7556 ± 0.1018` | `15.86 MB` / `0 B` |
     | | Recent / Random `r=4` | `3.6474` / `6.0471` | `38.375` / `422.904` | `+1.7410` / `+4.1408` | `—` | `0.2902` / `0.2905` | `—` | `—` | `—` / `1087.4` | `—` | `—` |

     - 注記: Phase 1 [cross_layer_diag.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/cross_layer_diag.json) の `N=4096, d=1` 予測値は `C=2048`: `CandRec=0.9717 (p05=0.8711), MassRec=0.9877`、`C=1024`: `CandRec=0.8433 (p05=0.6387), MassRec=0.9549` であり、Phase 4 学習済み Indexer 実測値（`PoolCR=0.9803 / PoolMR=0.9868` および `PoolCR=0.8896 / PoolMR=0.9532`）と極めて整合。

  2. **Seed 別ペア 95% 信頼区間と Peak VRAM（Full Dev + 8K）**:
     - `p4_g2_c2048`（Peak VRAM `2,048,140,800 B` [2K], `2,052,351,488 B` [4K], `2,315,069,440 B` [8K]）:
       - `seed=42`: `4K: Δdense=+0.0093 [+0.0080,+0.0108], Δp3=+0.0006 [+0.0003,+0.0009], Ret=1.0`; `8K: Δdense=+0.0200 [+0.0143,+0.0261], Δp3=+0.0022 [+0.0011,+0.0034], Ret=0.7333 (11/15)`
       - `seed=43`: `4K: Δdense=+0.0096 [+0.0082,+0.0111], Δp3=+0.0006 [+0.0003,+0.0009], Ret=1.0`; `8K: Δdense=+0.0196 [+0.0140,+0.0255], Δp3=+0.0024 [+0.0008,+0.0041], Ret=0.8667 (13/15)`
       - `seed=44`: `4K: Δdense=+0.0094 [+0.0080,+0.0110], Δp3=+0.0004 [+0.0001,+0.0007], Ret=1.0`; `8K: Δdense=+0.0193 [+0.0136,+0.0248], Δp3=+0.0019 [+0.0007,+0.0034], Ret=0.6667 (10/15)`
     - `p4_g2_c1024`（Peak VRAM `2,048,140,800 B` [2K], `2,052,351,488 B` [4K], `2,301,306,880 B` [8K]）:
       - `seed=42`: `4K: Δdense=+0.0126 [+0.0108,+0.0146], Δp3=+0.0039 [+0.0029,+0.0052], Ret=1.0`; `8K: Δdense=+0.0243 [+0.0173,+0.0315], Δp3=+0.0065 [+0.0038,+0.0092], Ret=0.7333 (11/15)`
       - `seed=43`: `4K: Δdense=+0.0123 [+0.0105,+0.0144], Δp3=+0.0033 [+0.0023,+0.0045], Ret=1.0`; `8K: Δdense=+0.0271 [+0.0191,+0.0359], Δp3=+0.0099 [+0.0055,+0.0151], Ret=0.8667 (13/15)`
       - `seed=44`: `4K: Δdense=+0.0129 [+0.0110,+0.0151], Δp3=+0.0039 [+0.0028,+0.0052], Ret=1.0`; `8K: Δdense=+0.0230 [+0.0160,+0.0302], Δp3=+0.0057 [+0.0033,+0.0082], Ret=0.6667 (10/15)`

  3. **Stage A `(g, C)` 網羅スクリーン・失敗条件・局所ボトルネック診断（`seed=42`, [screen_grid_s42.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase4_hierarchical/screen_grid_s42.json)）**:
     - `g=4, C=1024`: `2K Δp3=+0.0250 (Ret=1.0)`; `4K Δdense=+0.0677, Δp3=+0.0608 (Ret=0.9333)`（不合格）; `8K Δp3=+0.0591 (Ret=0.3333)`
     - `g=4, C=2048`: `4K Δdense=+0.0425, Δp3=+0.0356 (PoolCR=0.9785, PoolMR=0.9735, Ret=1.0000)`（不合格）; `8K Δp3=+0.0311 (Ret=0.5333)`
       - **原因特定**: `L04–L27`（グループ `G1..G6`）の全後続層では `PoolMR = 0.9836–0.9966` とほぼ損失ゼロであった一方、`G0` 末尾の **`L00 -> L03` のみ `PoolMR = 0.7034`（`mass_rec = 0.6426`）**へ急落したことが全劣化の原因（浅層固有のパターン遷移、`cross_layer_diag` の予測通り）。
     - `g=4, C=4096`: `8K Δdense=+0.0204, Δp3=+0.0027, PoolMR=0.9826, red=1.23x, Ret=0.7333`（`4K` 以下では非活性）
     - `g=7`: `C=1024`（`2K Δp3=+0.0548, Ret=0.9333`; `4K Δp3=+0.1327, Ret=0.6667`）、`C=2048`（`4K Δp3=+0.0761, Ret=0.8000`）、`C=4096`（`8K Δp3=+0.0062, Ret=0.4000`）と長間隔固定共有では品質・検索ともに不合格。

  4. **理論計算量外挿（AGENTS.md §9 式に基づく理論値・実測速度改善ではない）**:
     - 単一 Query あたりスコア対象数（`L=28, r=4`、`G*N/r + (L-G)*min(C/r, N/r)` vs 独立 QSA `L*N/r` / `r=1` `L*N`）:
       - `g=2, C=2048`: `N=16384` で `64,512 vs 114,688`（**`1.778x`** vs QSA / **`7.11x`** vs `r=1`）、`N=32768` で `121,856 vs 229,376`（**`1.882x`** vs QSA / **`7.53x`** vs `r=1`）
       - `g=2, C=1024`: `N=16384` で `60,928 vs 114,688`（**`1.882x`** vs QSA / **`7.53x`** vs `r=1`）、`N=32768` で `118,272 vs 229,376`（**`1.939x`** vs QSA / **`7.76x`** vs `r=1`）

## Open issues and blockers
1. **実測速度改善の未確定と計算・メモリ内訳の分離**
   - 参照実装は PyTorch Dense-mask（AGENTS.md §3.3）であるため、検索スコア対象数削減（`1.146x / 1.394x` for `C=2048`、`1.401x / 1.625x` for `C=1024` vs Phase 3 QSA）および理論長文外挿（`16K/32K`）を実測ウォールクロック高速化として主張しない。実測速度・KV 転送・CandidateCache コストを含めた評価は Phase 7 で検証する。
   - グループサイズ `g=2` 採用時、解放設定により評価終了後 `CandidateCache` 残存は全ラン `0 bytes`、ピークは 1 グループ分のみ（`C=2048` で `12.85 MB` @ 4K / `29.62 MB` @ 8K、`C=1024` で `7.47 MB` @ 4K / `15.86 MB` @ 8K）。
2. **ディスプレイ共有 GPU（Intel Arc A770 + Windows WDDM）と未計測領域**
   - ローカル GPU 保護制約により、`N=16384 / 32768` の実測評価は未実施（`blocked` / `null`）。
3. **固定間隔 `g>=4` における浅層（`L00`）の非類似性と適応／非均一設計の余地**
   - `g=4, C=2048` が `L04–L27` では `PoolMR >= 0.9836` を維持しつつ `L00->L03` のみで失敗した事実は、浅層を共有から外す、あるいは適応判定／最終 Top-K 再利用の適用層を選別する **Phase 5** の直接的な根拠となっている。
4. **未学習 `N=8192` 検索と未使用分割**
   - `N=8192` Retrieval EM は `0.7556 ± 0.1018`（Phase 3 独立 QSA `0.7778 ± 0.0770` と同水準、`depth=0.1/0.5` の一部不安定さが残存）。[data/eval_corpus_v1/test.jsonl](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/eval_corpus_v1/test.jsonl)（100 文書）は引き続き完全に未使用で保持。Phase 5–7 は未導入。

## Next smallest task
Phase 4（Gate 4 合格）で作業を停止し、上記結果・アブレーション・診断知見をユーザーへ報告して承認を待つ。承認後の次の最小タスクは **Phase 5（最終 Top-K の直接再利用と適応共有）**: Phase 1/4 の層別診断（特に `L04–L27` の高い層間 Pool Mass Recall と `L00` 付近の独自性）を踏まえ、まず隣接する 1 組の層で `Full Search / Reindex / Reuse（前層最終 Top-K 直接再利用）` を同一データ・同一予算下で比較し、Oracle 教師分布を推論時に使わない適応共有条件・判定コスト・再検索率・品質差を検証して、合格した層だけで再利用を有効化すること。
