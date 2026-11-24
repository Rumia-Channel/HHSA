# HHSA Research Status

## Current phase
Phase 1 — Oracle Sparse Attention（学習なし）（**Gate 1 合格**: 全28層 `block_oracle_sum` `r=4, K=512` を選定し、`N=2048` (100文書)・`N=4096` (64文書)・`N=8192` (12文書) で事前登録の NLL 差 `<= 0.03` および Retrieval 低下 `<= 2pp` を満たし、層間候補共有診断を完了。`N=16384/32768` はディスプレイ共有 GPU 保護のため `blocked`。Phase 2 へはユーザー承認待ちで未着手）

## Completed tasks (with evidence)
1. **Phase 0 基盤・基準モデル完了**（`1fab371`, `177667c`, `99b80dd`, `5f96f39`, `79041b2`）
   - 環境固定: Python `3.14.7`, `torch==2.15.0+xpu`, `triton-xpu==3.9.0`, `transformers==5.24.0`, `datasets==5.2.0`, `accelerate==1.16.0`, `huggingface-hub==2.4.0`, `pytest==9.2.0`（[pyproject.toml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/pyproject.toml), [uv.lock](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/uv.lock), [requirements.lock.txt](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/requirements.lock.txt)）。GPU: Intel Arc A770 Graphics (`16,706,793,472` bytes VRAM, Windows-11)。
   - モデル・データピン留め: `Qwen/Qwen3-0.6B-Base` (`revision=da87bfb608c14b7cf20ba1ce41287e8de496c0cd`)、`data/eval_corpus_v1/`（`dataset_sha=64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812`, `dev=100`, `test=100` 未使用保持）。
   - Core 契約・Streaming Observer・Dense-mask 参照カーネル・`Qwen3Adapter`（無改造 `eager` と `max |ΔNLL|=0.0` 一致）および Phase 0 基準値を保存（[runs/phase0_baseline_qwen3_0.6b/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase0_baseline_qwen3_0.6b/manifest.yaml)）。
2. **Phase 1 Oracle モジュール実装・診断高速化・26件単体/結合テスト**（`0781c78`, `f0ac8f0`）
   - [configs/phase1.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/configs/phase1.yaml), [src/hhsa/core/oracle.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/oracle.py), [tests/test_oracle.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/tests/test_oracle.py)。
   - Token Oracle / Block Oracle (sum/max) / 末尾未完了ブロック必須参照＋予算控除 / Recent / 因果 Stateless Random 対照・Dense 極限一致・因果性・論理/物理順列不変・Prefill/Decode 一致をテストで固定。
   - `OracleDiagnostics.record_chunk` の XPU デバイス上リダクション＋疎層のみ `teacher_a` 計算への最適化により、XPU 上の 4K 評価を安定・高速化（表示停止なし）。
3. **Phase 1 O1–O3 スクリーニングマトリクス**（`f0ac8f0`, [runs/phase1_oracle/o1_results.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/o1_results.json), [o2_results.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/o2_results.json), [o3_results.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/o3_results.json)）
   - **O1** (`N=2048`, 層別12文書): Dense-Adapter NLL=`2.1473`（`Δsdpa=-0.0001`）。全28層 `K=512` では `token_oracle r=1` `Δadapt=+0.0007`, `block_oracle_sum r=4` `Δadapt=+0.0023` (`95% CI [+0.0016, +0.0032]`, `mass_rec_el=0.9655`), `block_oracle_max r=4` `+0.0021`。対照 `recent K=512` `+1.3299`, `random r=1 K=512` `+3.4401`, `random r=4 K=512` `+1.4530`。
   - **O2** (`N=4096, K=512`, 全28層, 12文書): Dense-Adapter NLL=`2.0382`（`Δsdpa=+0.0003`）。`r=1/2/4/8/16` の `Δadapt` は `+0.0029 / +0.0037 / +0.0067 / +0.0104 / +0.0125`、`mass_rec_el` は `0.9593 / 0.9492 / 0.9370 / 0.9244 / 0.9124`（`r=4` まで `95% CI` 上限も `<= 0.0095 <= 0.03`）。対照 `recent K=512` `+1.6220`, `random r=4 K=512` `+2.8391`。
   - **O3** (`N=4096, r=4, K=512`, 12文書): `1層(L14)` `-0.0001`, `7層均等` `+0.0008`, `14層均等` `+0.0025`, `14層前半` `+0.0047`, `14層後半` `+0.0012`, `25層(L0-L2スキップ)` `+0.0047` (`mass_rec_el=0.9471`), `全28層` `+0.0067` (`0.9370`)。全28層構成 `all_block_oracle_sum_r4_K512` を Gate 1 候補として選定。
4. **Full-dev 確証 NLL + Retrieval + O4 長文脈 + 層間候補共有診断**（`ac4814b` + 今回マイルストーン）
   - [runs/phase1_oracle/full_dev_confirm.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/full_dev_confirm.json), [retrieval_oracle.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/retrieval_oracle.json), [manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/manifest.yaml)。
   - [runs/phase1_oracle/o4_results.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/o4_results.json), [manifest_o4_n8192.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/manifest_o4_n8192.yaml), [manifest_o4_n16384.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/manifest_o4_n16384.yaml), [manifest_o4_n32768.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/manifest_o4_n32768.yaml)。
   - [src/hhsa/eval/cross_layer_diag.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/cross_layer_diag.py), [runs/phase1_oracle/cross_layer_diag.json](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/cross_layer_diag.json), [manifest_cross_layer_diag.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase1_oracle/manifest_cross_layer_diag.yaml)。

## Last commands and test results
- `uv run python -m hhsa.eval.oracle_eval --stage o1` → exit 0 (`O1` 19設定 × 12文書)
- `uv run python -m hhsa.eval.oracle_eval --stage o2_o3` → exit 0 (`O2` 9設定 + `O3` 7設定 × 12文書)
- `uv run python -m hhsa.eval.oracle_eval --stage confirm` → exit 0 (`dev` 全体: `N=2048` 100文書 / `N=4096` 64文書 × 4設定 + Retrieval)
- `uv run python -m hhsa.eval.cross_layer_diag --token-budget 512 --block-size 4` → exit 0（静Dense / 動Sparse、`N=2048` 12文書 stride=2・`N=4096` 6文書 stride=4、`d=1,2,4,7` × `C=2K,4K,8K,16K`）
- `uv run python -m hhsa.eval.oracle_eval --stage o4` → exit 0（`N=8192` 層別12文書 + Retrieval；`N=16384/32768` は `19.4s/doc * 3 > 35.0s` ガードにより `blocked` 記録）
- **最終コード編集後の全テスト実行**: `uv run pytest -v` → **47 passed in 19.87s** (0 skipped, 0 failed)
  - `test_core_reference.py` (9), `test_eval_harness.py` (4), `test_oracle.py` (26), `test_qwen3_adapter_small.py` (6), `test_qwen3_real_model.py` (2)

## Accepted baseline / comparison run IDs
- **Phase 0 対照ベースライン（参照用）**:
  - `phase0_baseline_qwen3_0.6b` (`N=2048`, SDPA `dev` 100文書 NLL=`2.0145`, PPL=`7.4970`, Retrieval EM=`1.0`)
  - `phase0_baseline_qwen3_0.6b_n4096` (`N=4096`, SDPA `dev` 64文書 NLL=`2.1613`, PPL=`8.6826`, Retrieval EM=`1.0`)
  - `phase0_baseline_qwen3_0.6b_n8192` (`N=8192`, SDPA `dev` 34文書 NLL=`2.2480`, PPL=`9.4684`, Retrieval EM=`1.0`)
- **`phase1_oracle_all_block_oracle_sum_r4_K512_n4096`**（Gate 1 採用構成、`r=4, K=512`, 全28層, `status=passed`）
  - **`N=2048` (full `dev` 100文書, 204,700 tok)**:
    - Dense-Adapter: NLL=`2.0147`, PPL=`7.499` (`Δsdpa=+0.0002`)
    - Oracle (`r=4, K=512`): NLL=**`2.0164`**, PPL=**`7.512`**, `Δadapt=` **`+0.0017`** (`95% CI [+0.0013, +0.0021]`), `Δsdpa=+0.0019` (`[+0.0015, +0.0024]`), `mass_rec_el=0.9665`, `eff_tok_el=510.50`, Retrieval EM=**`1.0`** (`15/15`, 低下 `0.0 pp`)
    - 対照 (`N=2048` 100文書): `token_oracle r=1 K=512` (`Δadapt=+0.0010`, `mass_rec_el=0.9792`), `recent K=512` (`Δadapt=+1.4093`, PPL=`30.694`, `mass_rec_el=0.3165`)
  - **`N=4096` (full `dev` 64文書, 262,080 tok)**:
    - Dense-Adapter: NLL=`2.1618`, PPL=`8.687` (`Δsdpa=+0.0005`)
    - Oracle (`r=4, K=512`): NLL=**`2.1691`**, PPL=**`8.750`**, `Δadapt=` **`+0.0073`** (`95% CI [+0.0065, +0.0082]`), `Δsdpa=+0.0078` (`[+0.0069, +0.0087]`), `mass_rec_el=0.9335`, `eff_tok_el=510.50`, Retrieval EM=**`1.0`** (`15/15`, 低下 `0.0 pp`)
    - 対照 (`N=4096` 64文書): `token_oracle r=1 K=512` (`Δadapt=+0.0032`, `mass_rec_el=0.9570`), `recent K=512` (`Δadapt=+1.6727`, PPL=`46.270`, `mass_rec_el=0.2961`)
- **`phase1_oracle_o4_n8192`** (`N=8192`, 層別12/34適格文書, `98,292` tok, `status=passed`)
  - Dense-Adapter: NLL=`1.9064`, PPL=`6.728` (`Δsdpa=+0.0003`)
  - Oracle (`r=4, K=512`): NLL=**`1.9204`**, PPL=**`6.824`**, `Δadapt=` **`+0.0140`** (`95% CI [+0.0101, +0.0176]`), `Δsdpa=+0.0143` (`[+0.0103, +0.0179]`), `mass_rec_el=0.9002`, `eff_tok_el=510.50`, Retrieval EM=**`1.0`** (`15/15`)
- **`phase1_oracle_o4_n16384` / `phase1_oracle_o4_n32768`** (`status=blocked`): 全メトリクス `null`（`N=8192` Oracle 平均 `19.4 s/doc` により次段予測 `> 35.0s` ガードでスキップ）
- **`phase1_cross_layer_diag`**（`r=4, K=512`, `status=passed`）
  - `N=4096` 動的疎化後 (`dynamic_sparse_observation`, 6文書 stride=4):
    - `C=4K (2048 tok)`: `d=1` CandRecall **`0.9717`** (`p05=0.8711`) / MassRecall **`0.9877`** (`p05=0.9452`), `d=2` `0.9691` (`0.8613`) / `0.9864` (`0.9461`), `d=4` `0.9641` (`0.8477`) / `0.9770` (`0.9349`), `d=7` `0.9535` (`0.8164`) / `0.9754` (`0.9232`)
    - `C=2K (1024 tok)` `d=1`: CandRecall `0.8433` (`p05=0.6387`), MassRecall `0.9549` (`p05=0.8616`)。`L02->L03` で最小 Jaccard (`0.3942`)・低 `C=2K` CandRecall (`0.7674`, `L14->L15` は `0.8558`) を観測。`N=4096` の `static_dense_observation` と同傾向（`d=1, C=4K`: CandRecall `0.9752`, MassRecall `0.9918`）。
    - 注記: `N=2048` の `C>=4K` は文脈長 `2048` で飽和するため `Candidate/Mass Recall = 1.0`。

## Open issues and blockers
1. **Oracle 診断の解釈境界（AGENTS.md §7, §3.3）**
   - 本結果は教師 Dense Attention 確率を用いる検索誤差なしの診断であり、学習可能 Indexer 導入後の真の品質上限や実推論高速化の証明ではない（Dense-mask 実装は計算省略を行わない）。
   - `mass_recall_eligible` は `N=2048` で `0.9665` だが `N=4096` (`0.9335`)・`N=8192` (`0.9002`) で診断目標値 `0.95` を下回る一方、NLL・Retrieval の品質基準は余裕をもって合格している（AGENTS.md §13 に従い品質判定と診断指標を分離して記録）。
2. **ディスプレイ共有 GPU（Windows WDDM / Intel Arc A770）と長文未計測領域**
   - `N=16384/32768` の Oracle NLL・Retrieval は単文書処理時間安全上限（`35.0 s/doc`）超過予測のため `blocked`（`null`）。`O4` の `N=8192` NLL は `34` 適格文書中 層別均衡 `12` 文書での評価。
3. **検証データ・学習の未実施事項**
   - `test` 分割（100 文書）は最終評価用に未使用のまま保持中。学習可能 Indexer（Phase 2–3）・階層共有（Phase 4–5）は未実装。

## Next smallest task
Phase 2（DSA 型 `r=1` 学習可能 Indexer）の設計・最小実装（`src/hhsa/core/indexer.py` での独立 Q/K 射影と ReLU 集計スコア、および因果性・KL 補助損失勾配・Backbone 凍結不変性の単体テスト）に着手すること（※学習トークン予算 `1M→5M→20M` を伴う実験の実行可否・開始承認を得た上で進行）。
