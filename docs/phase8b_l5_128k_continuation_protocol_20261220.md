# Phase 8B-L4/L5 (64K/128K) 続行実験 事前登録プロトコル（2026-12-20, Lor H100 80GB）

- 作成日時: 2026-12-20（実行前・事前登録）
- 起点コミット: `aedacc9`（`feat(gate): add --leader-rel-dist-clamp (L7 clamp8k) to formal gate`）
- 実行環境: Lor GPU VM `NVIDIA H100 80GB HBM3` (`torch==2.15.0+cu132`, `triton==3.9.0`, `transformers==5.24.0`, `fla==0.6.2`)
- 厳守事項:
  - 評価は `data/pg19_long_v1/dev.jsonl` のみを使用（9 冊全本の `prompt_token_ids_sha256` / `continuation_token_ids_sha256` が既存 Modal 実行記録と完全ビット一致することを検証済み）。
  - `sealed_test`（`data/pg19_long_v1/test.jsonl`, `data/eval_corpus_v1/test.jsonl`, `recall_grid` F1/F2）は一切評価に使用しない。
  - 合否基準は既存の事前登録基準を無変更で維持する（平均 ΔNLL `<= 0.03` nats/token、正式 Gate では書籍単位 paired bootstrap 95% CI 上限 `<= 0.03`、識別可能 Needle 検索低下 `<= 2.0 pp`）。

## 1. 起点の課題整理（`aedacc9` 時点）

1. **64K Gate 8B-L4**: 高予算 `K16384/C65536` では strict 合格（ΔNLL `-0.009679`, CI `[-0.028610, +0.011257]`）だが、Decode TPOT が Dense の約 2×（`38.42 vs 19.35 ms/tok`）。低〜中予算 `K4096/K8192/K14336` は不合格（`+0.0965 / +0.0431 / +0.0318`）。
2. **128K 探索スクリーニング（4 eligible books: 001–004）**:
   - `stage3 + K16384/C131072 + L11/L23 rerank`: ΔNLL `+0.034056`（FAIL, TPOT `39.31 vs 24.34 ms`）。
   - `stage0 + K4096/C16384 + L11/L23 rerank`: ΔNLL `+0.044344`（FAIL）だが **TPOT `22.43 vs 24.35 ms`（Dense 比高速）**。
3. **未実行の即効検証（`aedacc9`）と根本原因**:
   - `aedacc9` で実装された `--leader-rel-dist-clamp 7:8192`（L7 clamp8k）の 128K screen が未実行。
   - 層別適応予算（`token_budget_per_layer` / `candidate_budget_per_leader`: 既存 `StaticFusedSparseBackend` 対応済み）が `p8b_formal_gate` 未配線。
   - `arm3` Stage 3 は 64K 24 steps・減衰後低 LR・Full KL のみ・`C=2048`・128K 学習 0 step であり、長距離 RoPE 外挿（軸 A）および Top-K 選択境界（軸 C）が十分に最適化されていない。

## 2. 事前登録した仮説と実験計画（1 変数ずつ検証）

### 実験 B0: ベースライン再現検証（Lor H100 上の再現チェックポイント確認）
- gitignore により未同梱のバイナリチェックポイントを同一固定データ（SHA 完全一致検証済み `train_corpus_v1`, `train_corpus_v2`, `recall_grid_v2`）・同一 config・seed=42 で再構築（`r2_qwen35_9b_5m_s42` → `arm3` Stage 0–3）。
- 128K 4 冊（`stage0` K4096/C16384 + L11/L23 rerank、および `stage3` K16384/C131072 + L11/L23 rerank）の基準値を同一 H100・同一コード上で取得し、対照基準とする。

### 実験 B1: `aedacc9` 直接続行 — L7 clamp8k (`--leader-rel-dist-clamp 7:8192`) の 128K 単独効果検証
- **仮説 H-B1**: `stage0 + K4096/C16384 + L11/L23 rerank` および `stage3 + K16384/C131072 + L11/L23 rerank` に対し `--leader-rel-dist-clamp 7:8192` のみを追加すると、L7 の 128K RoPE 距離崩壊が緩和され、4 冊平均 ΔNLL が改善する。
- **比較対照**: 実験 B0 の clamp なし同一チェックポイント・同一 K/C・同一 4 冊（001–004）・同一 10 Needle 試行。
- **判定**: スクリーニング合格基準は平均 ΔNLL `<= 0.03` かつ Needle 低下 `<= 2.0 pp`（bootstrap 95% CI 併記）。

### 実験 B2: 層別適応予算（Layer-Adaptive K/C, H4）の 128K 単独効果検証
- **仮説 H-B2**: 既知のボトルネック深層（`L23, L27, L31`）へ多めの予算（`K=8192`）を配分し、浅層（`L3, L7, L11, L15`）を絞る（`K=2048` 等、平均 K ≒ 4096–5120 維持）ことで、同一平均予算の一様 K より ΔNLL を改善しつつ Decode TPOT を Dense 並み以下に抑えられる。
- **実装**: `p8b_formal_gate.py` へ `--layer-k-override` / `--layer-c-override` を追加（`StaticFusedSparseBackend` 既存引数の配線、ユニットテスト追加）。
- **比較対照**: 同一チェックポイント・同一 clamp/rerank 下の一様 K4096/C16384（および K8192/C32768）。

### 実験 C1: 64K→128K 選択率整合 Top-K Ranking + 広プール GAD 蒸留（`arm8a_64k128k_kl_ranking_c16k`）
- **仮説 H-C1**: `stage0` チェックポイントから新規 cosine LR (`5e-5 -> 5e-6`) で `64K (48 steps) -> 128K (40 steps)` の 2 段階蒸留を、広候補プール (`C=16384`) ＋ Teacher Top-K Ranking Loss (`topk_blocks=1024`, `include_teacher_topk_outside_pool=true`) ＋ Recall Loss で実施すると、
  1. **64K Gate 8B-L4（9 books, 15 trials, strict CI `<= 0.03`）** を低〜中予算 **`K4096/C16384` または `K8192/C32768`** で合格（従来の K16384 依存を打破）、
  2. **128K Gate 8B-L5（4 books, 10–15 trials）** を低〜中予算 **`K4096/C16384` または `K8192/C32768`**（および L11/L23 rerank / Layer-Adaptive K 併用）で平均 ΔNLL `<= 0.03`・Needle 非劣性を達成し、**Dense より高速な TPOT と品質非劣性の同時成立（Pareto 改善）**を実現する。
- **比較対照**: 同一 H100 上の Dense Native BF16、および `arm3` Stage 0 / Stage 3 チェックポイント（同一評価プロトコル・同一 9 冊/4 冊・同一 Needle 試行）。

### 実験 D（条件付き・時間/予算内での次段推進）: Phase 8C D512 Shared-Projection KV Decode 実装 & Phase 10A Gemma 4 E2B 実重み先行検証
- 実験 B〜C の結果を確定・保全した上で、残時間と予算内で `KiviSharedProjectionKVCache` incremental append API + `Phase8CAdapterBackend` D512 decode の実装・GPU テスト、および Gemma 4 E2B の実重み Phase 10A 検証へ進む。
