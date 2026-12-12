# Phase 8C: Qwen3.5-9B-Base 長文カリキュラム蒸留（8K→16K→32K→64K）＋ GAD／Recall Distillation 設計書・費用見積もり

- 作成日: 2026-12-12
- 起点チェックポイント: `runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt`（4K 蒸留済み、`block_size=4`, 21.1M params / 84.42 MB FP32, SHA-256 `a9946ba24b26412bfb36eb5cbc313c001e838a52d76ec5272bffae989bd02c98`）
- 対象ホスト: `Qwen/Qwen3.5-9B-Base`（revision `68c46c4b3498877f3ef123c856ecfde50c39f404`、Full Attention 8 層 `[3, 7, 11, 15, 19, 23, 27, 31]`、GDN 24 層は凍結・無改変）
- 保全ポリシー: `sealed_test`（`data/pg19_long_v1/test.jsonl`、`data/eval_corpus_v1/test.jsonl`、`recall_grid` の `F1`/`F2`）は学習・設定選定・探索に一切使用せず未使用のまま保全する。

## 1. 既存実装の再利用と 64K 対応アップグレード（重複実装なし）

既存の Phase 8B 実装をそのまま再利用し、64K 長文蒸留で OOM 原因となっていた `O(T^2)` マスク・Attention 行列実体化のみを `src/hhsa/training/gad_recall_distillation.py` へ opt-in 拡張として統合した。

| コンポーネント | 再利用元 | 今回の追加・拡張（重複なし） |
| --- | --- | --- |
| GAD Leader/Follower 学習ループ | `src/hhsa/training/gad_recall_distillation.py` (`GADRecallDistillationBackend`) | `use_streaming_teacher=True` 時に SDPA (`is_causal=True`) ＋ 2-pass **Streaming LSE** (`compute_streaming_block_teacher_probs`) ＋ **Active-Row Subsetting**（`kl_rows ∪ question_rows` のみ Teacher/Score/Pool 計算）を実行。`[B, Hq, Tq, Tk]` および `[B, Tq, N_blk]` の全行列実体化を完全排除。 |
| 損失関数（KL / Answer Mass / Decoy Margin / Restricted KL） | `src/hhsa/training/recall_distillation.py` & `src/hhsa/core/indexer.py` | 変更なし（完全再利用）。既存 Dense 経路との FP32 損失・勾配一致（`< 1e-5`）を単体テストで検証済み。 |
| 厳密再開・凍結検証 | `src/hhsa/training/distillation.py` (`trainer_state.pt`, `verify_frozen_backbone`) | 変更なし（完全再利用）。`--init-checkpoint`（重みのみ warm start）と `--resume`（optimizer/scheduler/RNG/cursor 厳密再開）を区別。 |
| カリキュラム・アーム設定 | `configs/gad_recall_distill_qwen35_9b.yaml` | 8K→16K→32K→64K の 4 段階と Matched Ablation 5 アーム（arm 単位で `group_size` / `follower_to_leader` 上書き対応）を事前登録。 |
| 学習データ・合成課題 | `src/hhsa/training/train_corpus.py`, `src/hhsa/recall_grid/cli.py` | FineWeb-Edu / PG-19 `train` / 8K–64K Recall Grid の拡張方針と汚染防止契約を §3 に定義。 |

## 2. 段階的カリキュラムと Matched Ablation 設計

### 2.1 カリキュラム構成（8K → 16K → 32K → 64K）
- 起点: `r2_qwen35_9b_5m_s42/indexer.pt`（4K 蒸留済み）から `--init-checkpoint` で開始。
- Optimizer: AdamW (`lr=5e-5`, `min_lr_ratio=0.1`, `warmup_ratio=0.1`, `betas=(0.9, 0.95)`, `weight_decay=0.01`, `grad_clip=1.0`, `batch_size=1`)。
- `kl_rows=2048`（全質問トークンは常に包含）、`k_chunk_blocks=1024`（4,096 key tokens/chunk）、`query_chunk_size=128`（64K 時 `64`）、`attn_implementation="sdpa"`。
- 4 段階合計 **4.19M tokens**:
  1. Stage 1 (`8,192`): 64 steps（524,288 tokens）
  2. Stage 2 (`16,384`): 64 steps（1,048,576 tokens）
  3. Stage 3 (`32,768`): 32 steps（1,048,576 tokens）
  4. Stage 4 (`65,536`): 24 steps（1,572,864 tokens）

### 2.2 効果分離のための Matched Ablation（同一初期値・同一 seed・同一トークン予算・1 変数ずつ変更）

| アーム名 | 共有構成 | 合成比率 | 損失構成 | 分離対象 |
| --- | --- | ---: | --- | --- |
| `arm0_len_only_indep8l_kl` | Independent 8L (`g=1`) | 0% | KL のみ | **系列長延長単独**の効果（GAD・Recall なし） |
| `arm1_len_gad_g4_kl` | Selective g4 (`{11:7, 19:15, 23:15, 31:27}`) | 0% | KL のみ | `arm0` 比較で **GAD 階層共有** の効果 |
| `arm2_mix_gad_g4_kl` | Selective g4 | 30% | KL のみ | `arm1` 比較で **Recall Grid データ混合** の効果 |
| `arm3_mix_gad_g4_recall` | Selective g4 | 30% | KL + Answer Mass (`λ=0.3`) + Decoy Margin (`μ=0.1, m=2.0`) | `arm2` 比較で **Recall Loss** の効果 |
| `arm4_mix_gad_g4_recall_rkl` | Selective g4 | 30% | Arm 3 + Restricted KL (`Top-128 blk`) | `arm3` 比較で **Restricted KL** の効果（Stage 3/4 向け） |

※ 全 5 アームをいきなり 64K まで回さず、まず **Probe（8K+16K）** で実測スループット・VRAM・収束を確認し、次に **16K/32K Matched Screen**（例: `arm0` vs `arm1` vs `arm2` vs `arm3`）で勝ち筋を特定してから、最良構成のみを 64K フルカリキュラムへ進める。

## 3. 学習データ構成と厳格な汚染防止契約

### 3.1 目標トークン混合比（拡張学習コーパス `train_corpus_v2`）
既存の `data/train_corpus_v1`（Wikipedia EN/JA + CodeParrot、計 7.52M tokens）を保持したまま、別バージョン `data/train_corpus_v2` を構築する：
- **一般文・長文自然テキスト（70%）**:
  - 既存 Wikipedia EN (10%) / Wikipedia JA (15%) / CodeParrot (10%)
  - **FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, `split="train"`): 15%
  - **PG-19 `train`** (`deepmind/pg19`, `split="train"` のみ): 20%（長文 16K–64K ウィンドウの主要供給源）
- **Recall Grid 合成課題（30%、`arm2` 以降）**:
  - `hhsa.recall_grid.cli gen --split train` で 8K / 16K / 32K / 64K の英語・日本語課題を生成（背景文書は `train` 分割のみ）。

### 3.2 汚染防止ルール（ゼロ混入保証）
1. **PG-19 分離**: `deepmind/pg19` の `split="train"` のみ取得し、`data/pg19_long_v1/dev.jsonl` および `data/pg19_long_v1/test.jsonl` の全 `text_sha256`・`doc_id`・書籍タイトルを除外リストに登録（`test.jsonl` の本文は人間・モデルが閲覧せずハッシュ照合のみ）。
2. **既存評価コーパス分離**: `data/eval_corpus_v1/{dev,test}.jsonl` の全 `text_sha256` を除外（`train_corpus.py` 既存ロジック継承）。
3. **Recall Grid 分離**: `gad_recall_distillation.py` の `split == "train"` 強制チェックにより、`dev`/`test`/`E`/`V`/`F1`/`F2` はローダーが即座に拒否する。
4. **RULER・その他評価専用ベンチマーク**: 学習データへの混入を全面禁止。

## 4. 計算量・VRAM・スループット・費用見積もり（Modal A100-80GB）

Modal `a100_80gb` プロファイル（GPU `$0.000747/s` + CPU 8 cores `$0.0001048/s` + RAM 64 GiB `$0.00014208/s` = **\$0.0009939/s ≈ \$3.58/hr**）での事前見積もり（Probe で実測較正する）：

- **静的 VRAM**: Qwen3.5-9B-Base BF16 凍結重み (~18.0 GiB) ＋ IndexerBank FP32 + Grad + AdamW (~0.34 GiB) ＋ CUDA/SDPA/FLA 作業領域 (~2.5 GiB) = **約 20.8 GiB**。
- **Streaming Teacher 計算量（2-pass LSE, 8 full-attn 層, `Hq=16, D=256, kl_rows=2048`）**: `4 * 8 * 16 * 2048 * T * 256` FLOPs（全行列実体化なし、Teacher ピーク VRAM は 64K でも **~16–32 MiB**）。

| 段階 | 系列長 `T` | Steps / Tokens | 推定 Peak VRAM | Teacher FLOPs / step | 推定速度 (tok/s) | 推定 GPU 時間 | 推定 Function 費用 (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 | 8,192 | 64 / 524K | ~23–25 GiB | 2.2 TFLOPs | 5,500–8,000 | 70–95s (+30s 起動) | \$0.10–\$0.12 |
| Stage 2 | 16,384 | 64 / 1.05M | ~25–28 GiB | 4.4 TFLOPs | 6,500–8,600 | 125–160s | \$0.12–\$0.16 |
| Stage 3 | 32,768 | 32 / 1.05M | ~29–33 GiB | 8.8 TFLOPs | 6,500–8,200 | 130–160s | \$0.13–\$0.16 |
| Stage 4 | 65,536 | 24 / 1.57M | ~36–44 GiB | 17.6 TFLOPs | 5,700–7,700 | 205–275s | \$0.20–\$0.27 |
| **計（1 アーム完走）** | **8K→64K** | **184 / 4.19M** | **≤ 44 GiB** | — | — | **~9.5–12.0 min** | **\$0.55–\$0.71** |

### 最初の学習プローブ設計（ハード上限 ≤ \$0.50 USD）
- **実験 ID**: `s3_gad_9b_probe`（`configs/modal/experiments.yaml` に事前登録、`timeout_s=450`、最大 Function 費用上限 **\$0.4472 USD**、付随費用込みで **\$0.50 USD 以内**）。
- **内容**: 既存 `data/train_corpus_v1` ＋ 既存 `recall_grid/train_{en,ja}_8k_s42.jsonl.gz` を用い、`arm3_mix_gad_g4_recall` で `8K × 16 steps (131K tok)` → `16K × 16 steps (262K tok)`（計 32 steps / 393K tokens、推定実行時間 ~120–160s、推定費用 **\$0.12–\$0.18 USD**）を実行。
- **検証項目**: 実測 Peak VRAM、実測 tokens/sec、Step あたり Teacher 時間、NaN/Inf ゼロ、凍結 Backbone SHA-256 不変、Leader Pool Recall 推移、`trainer_state.pt` 保存。これに基づき 32K/64K 本学習の正確な時間・費用を再計算する。

## 5. 蒸留後の評価・速度検証計画（`dev` のみ、`sealed_test` 保留）

1. **K512 / K1024 / K2048 品質回復評価と Adaptive K/C 決定**:
   - `s2_long_quality_ablation.py`（`block_size=4` 統一・Sink 修正済み）を用い、32K / 64K / 128K の PG-19 `dev` および Recall Grid `dev_V` で `K=512 / 1024 / 2048` の Paired ΔNLL・AMR・Evidence Recall を比較し、各長さで目標品質を満たす最小 `K/C`（Adaptive K/C テーブル）を決定する。
2. **128K における Independent 8L vs Selective g4 の分離評価**:
   - 同一 128K PG-19 `dev` 上で、`arm0`（Independent 8L）と `arm1/arm3`（Selective g4）および Block-4 Oracle を比較し、長文蒸留後に **Indexer 選択誤差** と **Selective Sharing 劣化** がそれぞれどれだけ縮小したかを定量分離する。
3. **K 拡張後の Decode 実測速度評価**:
   - `s1_kivi_graph_long_128k.py`（Full-Model CUDA Graph + KIVI K8V4/K4V4）で、決定した Adaptive K（`K512 / K1024 / K2048`）の 32K / 64K / 128K Decode ms/tok と対 Dense 速度比を実測し、品質改善と高速化の両立を確認する。
