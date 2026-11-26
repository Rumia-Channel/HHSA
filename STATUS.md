# HHSA Research Status

## Current phase
Phase 2 — DSA 型 `r=1` 学習可能 Token Indexer（Backbone 完全凍結）（**Gate 2 合格（3 seeds: `42, 43, 44`, 累計 5M tokens `2K->4K`）**: 全 28 層 `r=1, K=512` 学習可能 Indexer が、`N=2048`（100 文書）および `N=4096`（64 文書）において 3 seeds すべてで NLL 劣化 `Δtotal <= 0.03`（実測平均 `+0.0016` / `+0.0055`）、Needle Retrieval EM `1.0000`（`15/15`）、Recent/Random 対照大幅上回り、および `backbone_preserved=true` を達成。未学習文脈長 `N=8192` では NLL `Δtotal=+0.0128 <= 0.03` を満たす一方、Retrieval EM は `0.5778 ± 0.2037` で深さ依存低下を確認。`N=16384/32768` はディスプレイ共有 GPU 保護のため `blocked`。条件に従い Phase 2 完了時点で停止し、Phase 3 移行のユーザー承認待ち）

## Completed tasks (with evidence)
1. **Phase 0 基盤・基準モデル完了**（`1fab371`, `177667c`, `99b80dd`, `5f96f39`, `79041b2`）
   - 環境固定: Python `3.14.7`, `torch==2.15.0+xpu`, `triton-xpu==3.9.0`, `transformers==5.24.0`, `datasets==5.2.0`, `accelerate==1.16.0`, `huggingface-hub==2.4.0`, `pytest==9.2.0`（[pyproject.toml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/pyproject.toml), [uv.lock](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/uv.lock), [requirements.lock.txt](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/requirements.lock.txt)）。GPU: Intel Arc A770 Graphics (`16,706,793,472` bytes VRAM, Windows-11)。
   - モデル・データピン留め: `Qwen/Qwen3-0.6B-Base` (`revision=da87bfb608c14b7cf20ba1ce41287e8de496c0cd`)、[data/eval_corpus_v1/](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/eval_corpus_v1/manifest.yaml)（`dataset_sha=64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812`, `dev=100`, `test=100` 未使用保持）。
   - Core 契約・Streaming Observer・Dense-mask 参照カーネル・`Qwen3Adapter`（無改造 `eager` と `max |ΔNLL|=0.0` 一致）および Phase 0 基準値を保存（[runs/phase0_baseline_qwen3_0.6b/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase0_baseline_qwen3_0.6b/manifest.yaml)）。
2. **Phase 1 Oracle Sparse Attention + 層間共有診断完了（Gate 1 合格）**（`0781c78`, `f0ac8f0`, `ac4814b`, `9557214`）
   - [configs/phase1.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/configs/phase1.yaml), [src/hhsa/core/oracle.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/oracle.py), [tests/test_oracle.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/tests/test_oracle.py), [runs/phase1_oracle/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/manifest.yaml)。
   - 全 28 層 `block_oracle_sum` (`r=4, K=512`) を Gate 1 構成として選定し、`N=2048` / `4096` / `8192` で品質基準合格・`O1–O4` 評価を完了。
   - Phase 4 設計資料として層間候補共有診断を保存（[src/hhsa/eval/cross_layer_diag.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/cross_layer_diag.py), [runs/phase1_oracle/cross_layer_diag.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/cross_layer_diag.json), [manifest_cross_layer_diag.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/manifest_cross_layer_diag.yaml)）。
3. **Phase 2 DSA 型 `r=1` Indexer モジュール・KL 蒸留・学習前不変条件テスト**（`a9e0e6a`, `d6c3563`）
   - [configs/phase2.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/configs/phase2.yaml), [src/hhsa/core/selector.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/selector.py), [src/hhsa/core/indexer.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/indexer.py), [src/hhsa/core/sparse_attention.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/sparse_attention.py), [src/hhsa/adapters/qwen3.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/adapters/qwen3.py)（`IndexerKVCache`）, [src/hhsa/training/distillation.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/training/distillation.py), [src/hhsa/eval/indexer_eval.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/indexer_eval.py), [tests/test_indexer.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/tests/test_indexer.py)。
   - モデル非依存 `TokenIndexer`（独立射影 `Q=4, K=1, d=64`, ReLU + 複数ヘッド集計, FP32 RMSNorm 入力正規化 + `softplus` 正重み, 総パラメータ数 `9,293,424`, Indexer KV BF16 `3,584 bytes/token`）。
   - 学習開始前に Dense 極限一致・厳密因果性・padding/packed/バッチ隔離・論理/物理順列不変性・KL 補助損失の有限値と勾配・Backbone 完全凍結不変性・Prefill vs 逐次 Decode（KV Cache・`IndexerKVCache` 隔離含む）を単体/結合テストで検証（`tests/test_indexer.py` 12 件）。
4. **Eval 非重複 Train Corpus 構築**（`a81ed69`）
   - [src/hhsa/training/train_corpus.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/training/train_corpus.py), [data/train_corpus_v1/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/train_corpus_v1/manifest.yaml)。
   - `train_dataset_sha=e1d0b416d3dfedbdb2a0c404a0e4bb0bb2265d0c5443c657b10b95faaa0b6bff`, `977` 文書・`7,520,037` tokens（`en`: 338 文書 / 2,506,358 tok, `ja`: 272 文書 / 2,512,196 tok, `code`: 367 文書 / 2,501,483 tok; 4K ウィンドウ `1,306` 件）。`eval_corpus_v1` の `dev+test` SHA-256 `200` 件の完全除外を `test_train_corpus_disjoint_from_eval_if_present` で確認。
5. **失敗事例・原因特定と段階的予算拡張（1M v1 失敗 → v2 構造修正 → 5M `2K->4K` 3-seed 検証）**（`a81ed69`, `d6c3563`, `34e4c85`, `77e174b`, `a7eb7b9`）
   - **失敗事例 v1（`p2_r1_1m_s42`）**: 入力無正規化 + 無制約 `w_proj` の 1M @ `2048` 学習は Gate 2 **不合格**（[manifest_screen.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase2_indexer/p2_r1_1m_s42/manifest_screen.yaml) `status: failed`）。診断により、Qwen3-0.6B の `hidden_states` RMS ノルムが層間で 65 倍成長（`L00: 0.22 -> L26: 14.52`）し、深層で `w_proj` が負値化・`ReLU(q·k)` 同点 `0.0` 崩壊を起こしたことを特定。
   - **修正 1M アブレーション（`p2_r1_1m_v2_s42`）**: FP32 RMSNorm + `softplus` 正重み（`positive_head_weights=true`）+ 層毎平均損失を導入し、`N=2048` の KL（`0.3752 -> 0.1743`）・`Δidx`（`0.0180 -> 0.0080`）を半減させたが、1M @ `2048` 時点では `N=4096` 検索が未到達のため [manifest_screen.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase2_indexer/p2_r1_1m_v2_s42/manifest_screen.yaml) `status: failed`（`Ret@2K=0.7333`, `Ret@4K=0.2667`）。
   - **段階拡張 5M（`1M @ 2048 -> +4M @ 4096`, `seeds=42, 43, 44`）**: 事前設定の 1M → 5M 計画に従い Stage 2（`seq_len=4096`, `lr=5e-4`, `grad_accum=2`, 累計 `5,003,264` tokens）を実施。全 3 seed で [manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase2_indexer/p2_r1_5m_v2_s42/manifest.yaml), [s43](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase2_indexer/p2_r1_5m_v2_s43/manifest.yaml), [s44](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase2_indexer/p2_r1_5m_v2_s44/manifest.yaml) が `status: passed`、`backbone_preserved=true` を達成。3-seed 集計を [runs/phase2_indexer/summary_3seeds_5m_v2.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase2_indexer/summary_3seeds_5m_v2.json) に保存。

## Last commands and test results
- `uv run python -m hhsa.training.distillation --config configs/phase2.yaml --run-id p2_r1_1m_v2_s{42,43,44} --max-tokens 1000000 --seed {42,43,44} --eval-every-tokens 500000` → exit 0（全 seed `1,001,472 tokens`, `123 steps`, `backbone_preserved=true`, Peak VRAM alloc `2,127,257,600 B`, Stage 1 学習時間 `948.20s / 950.80s / 908.28s`）
- `uv run python -m hhsa.training.distillation --config configs/phase2.yaml --run-id p2_r1_5m_v2_s{42,43,44} --max-tokens 4000000 --seq-len 4096 --grad-accum-steps 2 --lr 5e-4 --eval-every-tokens 2000000 --max-step-seconds 25.0 --seed {42,43,44} --resume-checkpoint runs/phase2_indexer/p2_r1_1m_v2_s{42,43,44}/indexer.pt` → exit 0（全 seed 累計 `5,003,264 tokens`, Stage 2 `489 steps`, `backbone_preserved=true`, Peak VRAM alloc `2,135,678,976 B`, 学習時間 `6945.24s / 6910.84s / 6420.96s`）
- `uv run python -m hhsa.eval.indexer_eval --config configs/phase2.yaml --checkpoint runs/phase2_indexer/p2_r1_5m_v2_s{42,43,44}/indexer.pt --run-dir runs/phase2_indexer/p2_r1_5m_v2_s{42,43,44} --scope full --include-8k` → exit 0（全 3 seed で `eval_full.json` / `retrieval.json` / `manifest.yaml` 保存）
- 3-seed 集計生成 → [runs/phase2_indexer/summary_3seeds_5m_v2.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase2_indexer/summary_3seeds_5m_v2.json) 保存（exit 0）
- **最終コード編集・実験後の全テストスイート**: `uv run pytest -v` → **59 passed in 36.75s**（0 skipped, 0 failed）
  - `test_core_reference.py` (9), `test_eval_harness.py` (4), `test_indexer.py` (12), `test_oracle.py` (26), `test_qwen3_adapter_small.py` (6), `test_qwen3_real_model.py` (2)

## Accepted baseline / comparison run IDs
- **Phase 0 / Phase 1 参照ベースライン**:
  - `phase0_baseline_qwen3_0.6b` (`N=2048` SDPA `dev` 100 文書 NLL=`2.0145`, PPL=`7.4970`, Retrieval EM=`1.0`)
  - `phase0_baseline_qwen3_0.6b_n4096` (`N=4096` SDPA `dev` 64 文書 NLL=`2.1613`, PPL=`8.6826`, Retrieval EM=`1.0`)
  - `phase0_baseline_qwen3_0.6b_n8192` (`N=8192` SDPA `dev` 34 文書 NLL=`2.2480`, PPL=`9.4684`, Retrieval EM=`1.0`)
  - `phase1_oracle_all_block_oracle_sum_r4_K512_n4096`（Gate 1 構成 `r=4, K=512`）および `phase1_cross_layer_diag`（Phase 4 用候補共有統計）

- **Phase 2 Gate 2 採用構成（`p2_r1_5m_v2_s{42,43,44}`, `r=1, K=512`, 全 28 層, 5M tokens `2K->4K`）**
  1. **三者比較・3-seed 平均 ± 標本標準偏差**（同一評価分割・条件、`Dense Adapter` / `Oracle r=1` / `Learned r=1` / `Recent` / `Random r=1`）:

     | 長さ (文書数 / eval tok) | 手法 | NLL (mean ± std) | PPL (mean ± std) | `Δtotal` vs Dense | `Δsparsity` (Oracle-Dense) | `Δidx` (Learned-Oracle) | KL mean | `MassRec_el` (`p05`) | `CandRec_el` (`p05`) | Retrieval EM (`15試行`) | Peak VRAM alloc |
     |---|---|---|---|---|---|---|---|---|---|---|---|
     | `N=2048` (`100` / `204,700`) | Dense Adapter | `2.0147` | `7.499` | `0.0000` | `—` | `—` | `—` | `—` | `—` | `—` (`Phase0 SDPA: 1.0`) | `—` |
     | | Oracle (`r=1, K=512`) | `2.0157` | `7.506` | `+0.0010` | `+0.0010` | `0.0000` | `—` | `0.9792` | `—` | `—` | `—` |
     | | **Learned (`r=1, K=512`, 3 seeds)** | **`2.0164 ± 0.0001`** | **`7.511 ± 0.001`** | **`+0.0016 ± 0.0001`** | **`+0.0010`** | **`+0.0007 ± 0.0001`** | **`0.0895 ± 0.0002`** | **`0.9717 ± 0.0000`** (`0.9193`) | **`0.8276 ± 0.0005`** (`0.7018`) | **`1.0000 ± 0.0000`** (`15/15`) | `2.01 GB` (`2,011,440,640 B`) |
     | | Recent (`K=512`) | `3.4241` | `30.694` | `+1.4093` | `—` | `—` | `—` | `0.3165` | `—` | `—` | `—` |
     | | Random (`r=1, K=512`) | `5.4801` | `239.873` | `+3.4654` | `—` | `—` | `—` | `0.4603` | `—` | `—` | `—` |
     | `N=4096` (`64` / `262,080`) | Dense Adapter | `2.1616` | `8.685` | `0.0000` | `—` | `—` | `—` | `—` | `—` | `—` (`Phase0 SDPA: 1.0`) | `—` |
     | | Oracle (`r=1, K=512`) | `2.1650` | `8.715` | `+0.0034` | `+0.0034` | `0.0000` | `—` | `0.9570` | `—` | `—` | `—` |
     | | **Learned (`r=1, K=512`, 3 seeds)** | **`2.1671 ± 0.0002`** | **`8.733 ± 0.002`** | **`+0.0055 ± 0.0002`** | **`+0.0034`** | **`+0.0021 ± 0.0002`** | **`0.1065 ± 0.0001`** | **`0.9438 ± 0.0002`** (`0.8554`) | **`0.7691 ± 0.0007`** (`0.6139`) | **`1.0000 ± 0.0000`** (`15/15`) | `2.02 GB` (`2,015,651,328 B`) |
     | | Recent (`K=512`) | `3.8344` | `46.268` | `+1.6728` | `—` | `—` | `—` | `0.2960` | `—` | `—` | `—` |
     | | Random (`r=1, K=512`) | `7.0214` | `1120.324` | `+4.8597` | `—` | `—` | `—` | `0.2967` | `—` | `—` | `—` |
     | `N=8192` (`12` 均衡 / `98,292`, 未学習長) | Dense Adapter | `1.9064` | `6.728` | `0.0000` | `—` | `—` | `—` | `—` | `—` | `—` (`Phase0 SDPA: 1.0`) | `—` |
     | | Oracle (`r=1, K=512`) | `1.9129` | `6.773` | `+0.0065` | `+0.0065` | `0.0000` | `—` | `0.9324` | `—` | `—` | `—` |
     | | **Learned (`r=1, K=512`, 3 seeds)** | **`1.9191 ± 0.0001`** | **`6.815 ± 0.000`** | **`+0.0128 ± 0.0001`** | **`+0.0065`** | **`+0.0063 ± 0.0001`** | **`0.2566 ± 0.0137`** | **`0.9076 ± 0.0015`** (`0.7745`) | **`0.6774 ± 0.0071`** (`0.4303`) | **`0.5778 ± 0.2037`** | `2.27 GB` (`2,269,702,144 B`) |
     | | Recent (`K=512`) | `3.6474` | `38.375` | `+1.7410` | `—` | `—` | `—` | `0.2902` | `—` | `—` | `—` |
     | | Random (`r=1, K=512`) | `7.8896` | `2669.491` | `+5.9833` | `—` | `—` | `—` | `0.1847` | `—` | `—` | `—` |

  2. **Seed 別内訳（5M v2 Full Eval + Retrieval）**:
     - `seed=42` (`p2_r1_5m_v2_s42`):
       - `N=2048`: `NLL=2.0163`, `Δtotal=+0.0015 [+0.0011, +0.0020]`, `Δidx=+0.0006 [+0.0003, +0.0009]`, `MassRec=0.9717`, `CandRec=0.8281`, `Ret=1.0000 (15/15)`
       - `N=4096`: `NLL=2.1669`, `Δtotal=+0.0052 [+0.0044, +0.0061]`, `Δidx=+0.0019 [+0.0012, +0.0026]`, `MassRec=0.9440`, `CandRec=0.7698`, `Ret=1.0000 (15/15)`
       - `N=8192`: `NLL=1.9191`, `Δtotal=+0.0128 [+0.0091, +0.0166]`, `Δidx=+0.0062 [+0.0033, +0.0093]`, `MassRec=0.9090`, `CandRec=0.6837`, `Ret=0.4000 (6/15; depth 0.1/0.3/0.5=0.0, 0.7/0.9=1.0)`
     - `seed=43` (`p2_r1_5m_v2_s43`):
       - `N=2048`: `NLL=2.0164`, `Δtotal=+0.0017 [+0.0013, +0.0021]`, `Δidx=+0.0007 [+0.0004, +0.0010]`, `MassRec=0.9717`, `CandRec=0.8276`, `Ret=1.0000 (15/15)`
       - `N=4096`: `NLL=2.1673`, `Δtotal=+0.0056 [+0.0047, +0.0065]`, `Δidx=+0.0023 [+0.0015, +0.0031]`, `MassRec=0.9438`, `CandRec=0.7690`, `Ret=1.0000 (15/15)`
       - `N=8192`: `NLL=1.9192`, `Δtotal=+0.0129 [+0.0090, +0.0167]`, `Δidx=+0.0063 [+0.0031, +0.0096]`, `MassRec=0.9059`, `CandRec=0.6697`, `Ret=0.5333 (8/15; depth 0.1/0.3/0.5=0.33/0.0/0.33, 0.7/0.9=1.0)`
     - `seed=44` (`p2_r1_5m_v2_s44`):
       - `N=2048`: `NLL=2.0164`, `Δtotal=+0.0017 [+0.0013, +0.0021]`, `Δidx=+0.0007 [+0.0004, +0.0010]`, `MassRec=0.9716`, `CandRec=0.8272`, `Ret=1.0000 (15/15)`
       - `N=4096`: `NLL=2.1672`, `Δtotal=+0.0055 [+0.0047, +0.0065]`, `Δidx=+0.0022 [+0.0015, +0.0029]`, `MassRec=0.9436`, `CandRec=0.7684`, `Ret=1.0000 (15/15)`
       - `N=8192`: `NLL=1.9191`, `Δtotal=+0.0127 [+0.0092, +0.0163]`, `Δidx=+0.0062 [+0.0034, +0.0093]`, `MassRec=0.9078`, `CandRec=0.6789`, `Ret=0.8000 (12/15; depth 0.1/0.3/0.5=1.0/0.67/0.33, 0.7/0.9=1.0)`

  3. **学習曲線・検証推移サマリ**（詳細ログ: `runs/phase2_indexer/*/train_curve.jsonl`）:
     - Stage 1 (`2K`): 初期 step=1 train KL `4.8258 / 4.8321 / 4.9846` → 500K val KL `0.2363 / 0.2367 / 0.2431`（`CandRec ~0.713/0.713/0.706`） → 1.00M val KL `0.1743 / 0.1709 / 0.1724`（`val_nll=2.1560 / 2.1543 / 2.1564`, `CandRec=0.7477 / 0.7515 / 0.7506`, `MassRec=0.9583 / 0.9594 / 0.9590`）。
     - Stage 2 (`4K` へ再開): 再開 step=1 train KL `0.4217 / 0.3697 / 0.3815` → 3.00M 累計 val KL `0.1298 / 0.1323 / 0.1348`（`CandRec=0.7495 / 0.7488 / 0.7477`） → 5.00M 累計 val KL `0.1061 / 0.1058 / 0.1063`（`val_nll=2.0423 / 2.0425 / 2.0429`, `CandRec=0.7678 / 0.7670 / 0.7664`, `MassRec=0.9468 / 0.9466 / 0.9465`）。

  4. **失敗・中間アブレーション記録** (`seed=42`, Screen 12 文書):
     - `p2_r1_1m_s42` (`failed`): `N=2048` `Δtotal=+0.0187`, `Δidx=+0.0180`, `KL=0.3752`, `CandRec=0.7043`, `Ret=0.4667` (`7/15`); `N=4096` `Δtotal=+0.0541`（`> 0.03`）, `Δidx=+0.0511`, `KL=0.6813`, `CandRec=0.5683`, `Ret=0.0667` (`1/15`)。
     - `p2_r1_1m_v2_s42` (`failed` at 1M @ 2K): `N=2048` `Δtotal=+0.0087`, `Δidx=+0.0080`, `KL=0.1743`, `CandRec=0.7477`, `Ret=0.7333` (`11/15`); `N=4096` `Δtotal=+0.0287`, `Δidx=+0.0257`, `KL=0.4225`, `CandRec=0.6208`, `Ret=0.2667` (`4/15`)。

## Open issues and blockers
1. **未学習文脈長（`N=8192`）での Needle Retrieval 劣化（深さ 0.1–0.5）**
   - `2K -> 4K`（最大距離 4,095）までの蒸留では、`N=8192` の距離 `<= 4096`（`depth=0.7, 0.9`）は全 3 seed で EM `1.0000` を維持するが、距離 `> 4096`（`depth=0.1, 0.3, 0.5`）では RoPE 位相・長距離スコアが未学習のため EM が `0.0–1.0` にばらつき平均 `0.5778 ± 0.2037` に低下する。`8K` 以上の長文検索を保証するには `seq_len=8192` を含む学習ステージまたは 20M tokens 拡張が必要（ローカル環境でも予算範囲で検討可、あるいは RTX 5090 等で実施可）。
2. **ディスプレイ共有 GPU（Windows WDDM / Intel Arc A770）と未計測領域**
   - ローカル GPU 保護上限維持のため、`N=16384 / 32768` の実測評価は未実施（`blocked` / `null`）。また Indexer 導入に伴い BF16 `3,584 bytes/token` の Indexer Key キャッシュが追加され、参照実装は Dense-mask のため実測速度改善は未確定（Phase 7 で Sparse Gather / Kernel 最適化後に測定予定）。
3. **診断指標（`mass_recall_eligible` / `candidate_recall_eligible`）と品質判定の分離**
   - Phase 2 の主目的である `r=1` 検索器学習は、訓練長 `N=2048 / 4096` で NLL・Retrieval 基準を大幅に上回って達成。一方 `N=4096` の `mass_recall_eligible` は `0.9438`（診断目標 `0.95` より `-0.0062`）、`candidate_recall_eligible` は `N=2048/4096` で `0.8276 / 0.7691`（Top-512 一致率）に留まっており（`Oracle` 自体の `r=1` `mass_recall_el` も `N=4096` で `0.9570`）、これは 20M 拡張や Sparse Adaptation ではなく Phase 3 のブロック化や Phase 4 の候補共有設計で注視すべき基礎特性として記録する。
4. **未使用分割・未導入機能**
   - `data/eval_corpus_v1/test.jsonl`（100 文書）は引き続き完全に未使用で保持中。QSA 型圧縮（`r=4`）、CSA2 型階層共有、KV 共有・圧縮・量子化は本 Phase では未導入。

## Next smallest task
Phase 2（Gate 2 合格）で作業を停止し、上記結果・失敗事例・未解決事項をユーザーへ報告して承認を待つ。承認後の次の最小タスクは **Phase 3（QSA 型 `r=4` 学習可能ブロック Indexer）**: RoPE 前平均プーリング圧縮を `src/hhsa/core/indexer.py`（または拡張モジュール）に導入し、単体テスト（因果性・未来ブロック非漏洩・境界処理・勾配・Backbone 不変性）を追加した上で、Phase 2 `r=1` と同一予算（`K=512`, `1M -> 5M`, `seeds=42, 43, 44`）・同一評価データ条件で品質およびスコア計算対象数（`N` → `N/4`）を比較すること。
