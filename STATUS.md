# HHSA Research Status

## Current phase
Phase 3 — QSA 型 `r=4` 学習可能 Micro-block Indexer（Backbone 完全凍結）（**Gate 3 合格（3 seeds: `42, 43, 44`, 累計 5M tokens `2K->4K`）**: 全 28 層 `r=4, K=512, head_dim=128, partial_rotary_factor=0.5 (rotary_dim=64), pre_pool_k_norm=true, teacher_pool=sum` 構成が、`N=2048`（100 文書）および `N=4096`（64 文書）において全 3 seeds で NLL 劣化 `Δtotal <= 0.03`（実測平均 `+0.0026 ± 0.0001` / `+0.0089 ± 0.0002`）、Indexer 追加誤差 `Δidx`（`+0.0009` / `+0.0015`、`N=4096` では Phase 2 `r=1` の `+0.0021` 未満）、Needle Retrieval EM **`1.0000`（`15/15`）**、適格クエリの検索対象数削減 **`4.01x / 4.00x`**（`319.4 / 1280.0`, `575.4 / 2304.0`）、Indexer KV キャッシュ容量 **`1,792` BF16 bytes/token**（Phase 2 `r=1` `3,584 B/tok` 比 `2.00x` 削減、Main KV は非圧縮）、Recent/Random 対照の大幅上回り、および `backbone_preserved=true` を達成。未学習文脈長 `N=8192`（12 均衡文書）でも `Δtotal=+0.0174 <= 0.03`・Retrieval EM **`0.7778 ± 0.0770`**（Phase 2 `r=1` `0.5778 ± 0.2037` を上回り、ただし depth=0.5/0.7 は非単調）。参照実装は PyTorch Dense-mask のため実測速度改善は Phase 7 まで未確定。`N=16384/32768` はディスプレイ共有 GPU 保護のため `blocked`。AGENTS.md に従い Gate 3 完了時点で停止し、Phase 4 移行のユーザー承認待ち）

## Completed tasks (with evidence)
1. **Phase 0 基盤・基準モデル完了**（`1fab371`, `177667c`, `99b80dd`, `5f96f39`, `79041b2`）
   - 環境固定: Python `3.14.7`, `torch==2.15.0+xpu`, `triton-xpu==3.9.0`, `transformers==5.24.0`, `datasets==5.2.0`, `accelerate==1.16.0`, `huggingface-hub==2.4.0`, `pytest==9.2.0`（[pyproject.toml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/pyproject.toml), [uv.lock](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/uv.lock), [requirements.lock.txt](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/requirements.lock.txt)）。GPU: Intel Arc A770 Graphics (`16,706,793,472` bytes VRAM, Windows-11)。
   - モデル・データピン留め: `Qwen/Qwen3-0.6B-Base` (`revision=da87bfb608c14b7cf20ba1ce41287e8de496c0cd`)、[data/eval_corpus_v1/](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/eval_corpus_v1/manifest.yaml)（`dataset_sha=64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812`, `dev=100`, `test=100` 未使用保持）、[data/train_corpus_v1/](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/train_corpus_v1/manifest.yaml)（`train_dataset_sha=e1d0b416d3dfedbdb2a0c404a0e4bb0bb2265d0c5443c657b10b95faaa0b6bff`, `977` 文書・`7,520,037` tokens）。
   - Core 契約・Streaming Observer・Dense-mask 参照カーネル・`Qwen3Adapter`（無改造 `eager` と `max |ΔNLL|=0.0` 一致）および Phase 0 基準値を保存（[runs/phase0_baseline_qwen3_0.6b/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase0_baseline_qwen3_0.6b/manifest.yaml)）。
2. **Phase 1 Oracle Sparse Attention + 層間共有診断完了（Gate 1 合格）**（`0781c78`, `f0ac8f0`, `ac4814b`, `9557214`）
   - 全 28 層 `block_oracle_sum` (`r=4, K=512`) を選定し `O1–O4`・Retrieval EM `1.0` を確認（[runs/phase1_oracle/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/manifest.yaml)）。Phase 4 用層間候補共有診断を保存（[runs/phase1_oracle/cross_layer_diag.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/cross_layer_diag.json)）。
3. **Phase 2 DSA 型 `r=1` 学習可能 Indexer 完了（Gate 2 合格, 3 seeds）**（`a9e0e6a`–`c14d89b`）
   - `r=1, K=512, Q=4, K=1, d=64`, パラメータ数 `9,293,424`, Indexer KV BF16 `3,584 bytes/token`。5M tokens (`2K->4K`) 学習を 3 seeds (`42, 43, 44`) で実施し、全 seed Gate 2 合格（[runs/phase2_indexer/summary_3seeds_5m_v2.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase2_indexer/summary_3seeds_5m_v2.json)）。
4. **Phase 3 QSA 型 `r=4` Micro-block 圧縮・選択・蒸留モジュールの実装と前検証**（`a63e007`, `9ac9201`）
   - [src/hhsa/core/compressor.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/compressor.py)（RoPE 前平均プーリング・未完了末尾ブロック非漏洩マスク・packed 文書境界分離・`sum`/`max` 教師集約）、[src/hhsa/core/selector.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/selector.py)（末尾トークン数控除後の Top-K ブロック選択・論理位置降順 tie-break）、[src/hhsa/core/indexer.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/indexer.py)（部分 RoPE `partial_rotary_factor`・トークン単位プーリング前 RMS 正規化 `pre_pool_k_norm`・`IndexerKVCache.update_blocks` の均一/ragged 逐次キャッシュ整合）、[src/hhsa/core/sparse_attention.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/sparse_attention.py)、[src/hhsa/training/distillation.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/training/distillation.py)、[src/hhsa/eval/indexer_eval.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/indexer_eval.py)、[configs/phase3.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/configs/phase3.yaml)。
   - [tests/test_block_indexer.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/tests/test_block_indexer.py) に Dense 極限一致・未来ブロック非漏洩因果性・パディング/packed/バッチ隔離・論理/物理順列不変性・境界 `K=0..10` と Phase 1 `block_oracle_sum` 完全一致・chunked/unchunked 勾配完全一致（`sum`/`max`）・Backbone 不変性・Prefill/Decode (`DynamicCache`, uniform および左パディング ragged) 一致・検索対象削減率診断・`head_dim=64/128` および `partial_rotary_factor=0.5 / pre_pool_k_norm=True` 契約（100 倍外れ値不変性含む）・Intel Arc A770 XPU スモークの **12 件（全体 71 件）**を実装し全合格。
5. **統制アブレーション・失敗原因特定・公式 QSA 整合設計の確定（1M → 5M, 3 seeds）**（`7af1ca8`, `dce3d8a`, `95d4023`, `831b0b8`, `b705f23`, `a2da99f`, `3c11eba`）
   - **統制 1M `sum` vs `max` 比較（`d=64`, `seed=42`）**: 同一 1M @ `2048` 学習条件で `teacher_pool=sum`（`p3_r4_sum_1m_s42`）が `max`（`p3_r4_max_1m_s42`）を `N=2048/4096` の全指標（NLL, KL, CandRec, MassRec, Ret@2K/4K）で一貫して上回ったため、`sum` を採用。
   - **失敗事例 1（`p3_r4_sum_5m_s42`: `d=64, rotary=1.0`, 5M `seed=42`）**: `N=2048/4096` NLL（`+0.0067 / +0.0218 <= 0.03`）・`Ret@2K=1.0000` は合格したが、`Ret@4K=0.9333`（`14/15`, depth=0.1 で `"72487."` と末尾 1 桁欠落）で **Gate 3 不合格**（[manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase3_qsa/p3_r4_sum_5m_s42/manifest.yaml)）。診断により、(i) 4 トークン平均プーリングに対し `head_dim=64`（`H_k=1`）がランク飽和（`erank=58–60/64`）して L16–L19 のピークスコアが `4–5 nats` 低下し境界ブロック `b105` を落としたこと、(ii) `pre_pool_k_norm` 無しでは同一ブロック内ノルム差により代表方向が不安定になることを特定。
   - **失敗事例 2（`p3_r4_d128_sum_1m_s42`: `d=128, rotary=1.0, grad_accum=4`, 1M `seed=42`）**: `grad_accum=4`（Stage 1 最適化ステップ `489 -> 123` に 1/4 削減）を同時に適用したため `d=128`（パラメータ 2 倍の `18.47M`）が著しく学習不足（`KL=0.2385`, `Δidx=+0.0285`, `Ret@2K=0.5333`）となり Fast-Screen Gate で停止（[manifest_screen.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase3_qsa/p3_r4_d128_sum_1m_s42/manifest_screen.yaml)）。
   - **読み取り専用 12 条件要因分解診断（`train_corpus_v1` のみ）**: 一次資料（`Qwen4ExpTextQSAIndexer` の `indexer_head_dim=128`, `rotary_dim=64` 即ち `partial_rotary_factor=0.5`）および `pre_pool_k_norm=true` と `grad_accum=1` を独立比較し、`d=128 + partial_rotary_factor=0.5 + pre_pool_k_norm=true + grad_accum=1` が `2K/4K/8K` の全てで最良（旧 `d=64` 比 KL `-19.4% / -38.8% / -40.1%`）であることを確認。
   - **修正 1M → 5M 3-seed 検証（`p3_r4_qsa_{1m,5m}_s{42,43,44}`）**: Fast-Screen（`p3_r4_qsa_1m_s42`）で `N=2048 Δidx=+0.0064`, `Ret@2K=1.0000 (15/15)` へ劇的改善したのを確認後、Stage 2（`+4M @ 4096`）を全 3 seeds で完了。全 3 seeds で [s42 manifest](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase3_qsa/p3_r4_qsa_5m_s42/manifest.yaml), [s43 manifest](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase3_qsa/p3_r4_qsa_5m_s43/manifest.yaml), [s44 manifest](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase3_qsa/p3_r4_qsa_5m_s44/manifest.yaml) が `status: passed`、`backbone_preserved=true` を達成。3-seed 集計を [runs/phase3_qsa/summary_3seeds_5m.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase3_qsa/summary_3seeds_5m.json) に保存。

## Last commands and test results
- 統制 1M `sum` vs `max`（`d=64, s42`）:
  - `uv run python -m hhsa.training.distillation --config configs/phase3.yaml --block-size 4 --teacher-pool {sum,max} --max-tokens 1000000 --seed 42 --run-id p3_r4_{sum,max}_1m_s42 --eval-every-tokens 500000` → exit 0
  - `uv run python -m hhsa.eval.indexer_eval --config configs/phase3.yaml --checkpoint runs/phase3_qsa/p3_r4_{sum,max}_1m_s42/indexer.pt --run-dir runs/phase3_qsa/p3_r4_{sum,max}_1m_s42 --scope screen` → exit 0
- `d=64` 5M 失敗ラン（`s42`）:
  - `uv run python -m hhsa.training.distillation --config configs/phase3.yaml --run-id p3_r4_sum_5m_s42 --max-tokens 4000000 --seq-len 4096 --grad-accum-steps 2 --lr 5e-4 --eval-every-tokens 2000000 --max-step-seconds 25.0 --seed 42 --resume-checkpoint runs/phase3_qsa/p3_r4_sum_1m_s42/indexer.pt` → exit 0
  - `uv run python -m hhsa.eval.indexer_eval --config configs/phase3.yaml --checkpoint runs/phase3_qsa/p3_r4_sum_5m_s42/indexer.pt --run-dir runs/phase3_qsa/p3_r4_sum_5m_s42 --scope full --include-8k` → exit 0（Gate 3 `failed`: `Ret@4K=0.9333`）
- `d=128, grad_accum=4` 1M 失敗ラン（`s42`）:
  - `uv run python -m hhsa.training.distillation --config configs/phase3.yaml --run-id p3_r4_d128_sum_1m_s42 --max-tokens 1000000 --seed 42 --eval-every-tokens 500000` → exit 0
  - `uv run python -m hhsa.eval.indexer_eval --config configs/phase3.yaml --checkpoint runs/phase3_qsa/p3_r4_d128_sum_1m_s42/indexer.pt --run-dir runs/phase3_qsa/p3_r4_d128_sum_1m_s42 --scope screen` → exit 0（Fast-Screen Gate 不通過）
- 最終 QSA 構成（`d=128, partial_rotary_factor=0.5, pre_pool_k_norm=true`, `seeds=42, 43, 44`）:
  - Stage 1（`1M @ 2048, grad_accum=1`）: `uv run python -m hhsa.training.distillation --config configs/phase3.yaml --run-id p3_r4_qsa_1m_s{42,43,44} --max-tokens 1000000 --seed {42,43,44} --eval-every-tokens 500000` → exit 0（全 seed `1,001,472 tokens`, `489 steps`, `backbone_preserved=true`, Peak VRAM alloc `2,200,156,160 B`, 時間 `990.02s / 961.73s / 957.86s`）
  - Stage 1 Fast-Screen（`s42`）: `uv run python -m hhsa.eval.indexer_eval --config configs/phase3.yaml --checkpoint runs/phase3_qsa/p3_r4_qsa_1m_s42/indexer.pt --run-dir runs/phase3_qsa/p3_r4_qsa_1m_s42 --scope screen` → exit 0（Fast-Screen 基準すべて大幅上回り）
  - Stage 2（`+4M @ 4096, grad_accum=2, lr=5e-4`）: `uv run python -m hhsa.training.distillation --config configs/phase3.yaml --run-id p3_r4_qsa_5m_s{42,43,44} --max-tokens 4000000 --seq-len 4096 --grad-accum-steps 2 --lr 5e-4 --eval-every-tokens 2000000 --max-step-seconds 25.0 --seed {42,43,44} --resume-checkpoint runs/phase3_qsa/p3_r4_qsa_1m_s{42,43,44}/indexer.pt` → exit 0（全 seed 累計 `5,003,264 tokens`, Stage 2 `489 steps`, `backbone_preserved=true`, Peak VRAM alloc `2,282,479,616 B`, 時間 `6379.62s / 6389.96s / 6400.53s`）
  - Full + 8K 評価（`s42, s43, s44`）: `uv run python -m hhsa.eval.indexer_eval --config configs/phase3.yaml --checkpoint runs/phase3_qsa/p3_r4_qsa_5m_s{42,43,44}/indexer.pt --run-dir runs/phase3_qsa/p3_r4_qsa_5m_s{42,43,44} --scope full --include-8k` → exit 0（全 3 seed で `manifest.yaml status: passed`）
- 3-seed 集計生成 → [runs/phase3_qsa/summary_3seeds_5m.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase3_qsa/summary_3seeds_5m.json)（exit 0）
- **最終コード編集後の全テストスイート**: `uv run pytest -v` → **71 passed in 23.60s**（0 failed, 0 skipped; Python テスト本体はコミット `9ac9201` 以降未変更、`data/eval_corpus_v1/test.jsonl` SHA-256 `f042cae31fd07fbe8f63774b8941fde2e5055ae160b7b3e64bac7fd62140bb3b` 未使用保持を確認済み）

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

## Open issues and blockers
1. **実測速度改善の未確定とパラメータ・KV キャッシュのトレードオフ**
   - 現在の実装はアルゴリズム検証用の PyTorch Dense-mask 参照実装であり（AGENTS.md §3.3）、実測スループット向上は Phase 7 の Sparse Gather / Kernel 最適化後に検証予定。
   - 実測・計算上の指標分離: 適格クエリあたりスコア計算対象数は **`4.01x / 4.00x`** 削減（`1280.0 -> 319.37` / `2304.0 -> 575.37`）、Indexer KV キャッシュは **`2.00x`** 削減（`3,584 -> 1,792 BF16 bytes/token`）、理論上の Indexer 内積 MAC 数は `256*N -> 128*N`（`2.00x` 削減）。一方、公式 QSA に合わせた `head_dim=128` 採用により Indexer 射影パラメータ数は `9,293,424 -> 18,472,048`（約 2 倍）へ増加しており、Phase 2 との比較時は計算量・KV 容量・パラメータ数の差を明記する。Main Attention の Q/K/V/O 射影および KV キャッシュは非圧縮で完全保持。
2. **ディスプレイ共有 GPU（Intel Arc A770 + Windows WDDM）と未計測領域**
   - ローカル GPU 保護制約により、`N=16384 / 32768` の評価および 20M tokens 拡張は未実施（`blocked` / `null`）。
3. **未学習文脈長（`N=8192`）の検索改善と残存非単調性**
   - `r=4` QSA により `N=8192` Retrieval EM は Phase 2 `r=1`（`0.5778 ± 0.2037`）から `0.7778 ± 0.0770`（`0.7333 / 0.7333 / 0.8667`）へ改善し、距離 `>4096` の `depth=0.1`（`0.8889`）・`0.3`（`1.0000`）が大きく向上したが、`depth=0.5`（`0.3333`）および `depth=0.7`（`0.6667`）に一部取りこぼしが残存。8K 以上の完全保証には `seq_len=8192` での蒸留またはさらなる学習・Phase 4/7 以降の検証が必要。
4. **未使用分割・未導入機能**
   - [data/eval_corpus_v1/test.jsonl](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/eval_corpus_v1/test.jsonl)（100 文書）は引き続き完全に未使用で保持。CSA2 型階層検索・候補共有（Phase 4）、最終 Top-K 再利用（Phase 5）、KV 共有/圧縮/量子化（Phase 6）、カーネル最適化（Phase 7）は未導入。

## Next smallest task
Phase 3（Gate 3 合格）で作業を停止し、上記結果・失敗事例・未解決事項をユーザーへ報告して承認を待つ。承認後の次の最小タスクは **Phase 4（CSA2 型階層検索・層間候補共有）**: Phase 1 の [runs/phase1_oracle/cross_layer_diag.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/cross_layer_diag.json) を踏まえ、`g` 層グループ先頭の全体ブロック検索で生成した候補プール `C`（論理位置）を同一リクエスト・文書・Query 位置限定でグループ内後続層へ受け渡し再ランキングする `CandidateCache` および階層検索ロジックを最小モジュールとして実装し、候補キャッシュ隔離・因果性・破棄および独立 QSA（Phase 3）・Dense 対照との品質/候補 Recall/計算量比較を行うこと。
