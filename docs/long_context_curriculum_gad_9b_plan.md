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

### 2.2 効果分離のための Matched Ablation（同一初期値・同一 seed・同一トークン予算）

| アーム名 | 共有構成 | 合成比率 | 損失構成 | 分離対象 |
| --- | --- | ---: | --- | --- |
| `arm0_len_only_indep8l_kl` | Independent 8L (`g=1`) | 0% | KL のみ | **系列長延長単独**の効果（GAD・Recall なし） |
| `arm1_len_gad_g4_kl` | Selective g4 (`{11:7, 19:15, 23:15, 31:27}`) | 0% | KL のみ | `arm0` 比較で **GAD＋Selective Sharing 構造の複合効果** |
| `arm2_mix_gad_g4_kl` | Selective g4 | 30% | KL のみ（`λ_ans=0, μ_mar=0`） | `arm3` と **合成課題を含むデータ列・順序・予算を完全一致**させた対照群 |
| `arm3_mix_gad_g4_recall` | Selective g4 | 30% | KL + Answer Mass (`λ=0.3`) + Decoy Margin (`μ=0.1, m=2.0`) | `arm2` 比較で **Recall Loss 単独の効果**を純粋分離 |
| `arm4_mix_gad_g4_recall_restricted_kl` | Selective g4 | 30% | Arm 3 + **Restricted KL** (`Top-128 blk`、Top-K 上で再正規化した Forward KL `KL(p_teacher \|\| q_indexer)` であり Reverse KL `KL(q \|\| p)` ではない) | `arm3` 比較で **Restricted KL** 単独の効果を分離 |

※ **記述統一メモ**: `arm4` は **Restricted KL**（`restrict_kl: true`、`compute_restricted_kl_loss` による Top-K ブロック集合 $S_q \cap V_q$ 上の Forward KL）であり、Reverse KL ではない。誤読防止のためアーム名を `arm4_mix_gad_g4_recall_restricted_kl` に統一した。
※ **QSA v2 公開学習レシピの参考整理**: QSA v2 の公開レシピ（合成比率 80〜100%、学習時 `K=2048`、正解・Decoy 全範囲ラベル、Restricted KL）は次段階（32K スクリーニング後の高合成比／Restricted KL 拡張）の有力候補として参照するが、今回の `arm2` vs `arm3` 短縮スクリーニングでは **30% 混合対照条件を変更せず**、`train_summary.json` に **Step 比率**（`actual_synthetic_step_ratio`）と **実トークン比率**（`actual_synthetic_token_ratio`）を区別して記録する。また各ステージ（8K / 16K / 32K）終了時に `stage_checkpoints/stage{i}_L{seq_len}_indexer.pt` を自動保存する。

## 3. 学習データ構成・v1 長さ監査・厳格な汚染防止契約

### 3.0 `train_corpus_v1` の非反復長文系列数監査（実測）
`build_train_token_windows` は文書境界を跨いで連結せず単一文書から非重複ウィンドウを切り出す仕様である。`data/train_corpus_v1/train.jsonl`（計 977 文書、7.52M tokens）の文書長分布を実測した結果：
- `>= 8,192` tokens: **303 文書**（8K 学習に十分）
- `>= 16,384` tokens: **96 文書**（16K 学習に十分）
- `>= 32,768` tokens: **15 文書のみ**（Stage 3 の 32 steps に対して不足・反復が発生）
- `>= 65,536` tokens: **2 文書のみ**（Stage 4 の 24 steps に対して大幅不足）

したがって、`v1` は 8K/16K プローブには十分だが、**32K/64K 本番カリキュラムには `train_corpus_v2`（FineWeb-Edu + PG-19 `train` + 各長さに整合した Recall Grid）の構築が必須**である。CPU 構築スクリプト `scripts/build_train_corpus_v2.py` および多ドメイン対応 `build_train_token_windows` を整備済み。

### 3.1 `train_corpus_v2` 構築結果・実データ配分（Qwen3.5-9B 実トークナイザ計測済）
- `train_dataset_sha`: `80af45e0eabe7fe23cd3fe0eea71de1a7d3fb642040bf2a13276a47bf86a9c73`
- `train_jsonl_sha256`: `de6f2103317619a4c34205d048f5932390cf5b24812bcfae67471d8d0d0baab4`
- 合計: **1,215 文書 / 16,479,215 実トークン**、非重複ウィンドウ数 **8K: 1,471 / 16K: 528 / 32K: 190 / 64K: 75**（全 4 段階の必要 step 64/64/32/24 に対し 3.1×〜23× の非反復余裕を確保）。
- **正式全アーム（`arm0`〜`arm4`）で `train_corpus_v2` を共通基盤として採用**することで、`arm0`/`arm1` の 32K/64K 系列不足とデータ拡張効果の交絡を完全に排除する。

| ドメイン | ソース・Revision | ライセンス | Subset SHA-256 (先頭12) | 文書数 | 実トークン数 (比率) | 非重複 Window (8K / 16K / 32K / 64K) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `en` | `wikimedia/wikipedia` (`20231101.en`, `b04c8d1ceb2f`) | `cc-by-sa-3.0` | `0c56ee799a1b` | 338 | 2,518,966 (15.3%) | 142 / 19 / 0 / 0 |
| `ja` | `wikimedia/wikipedia` (`20231101.ja`, `b04c8d1ceb2f`) | `cc-by-sa-3.0` | `46364cadc69a` | 272 | 2,149,307 (13.0%) | 142 / 38 / 4 / 0 |
| `code` | `codeparrot/codeparrot-clean-valid` (`4db92d2ec0c1`) | `mit,apache-2.0,bsd,isc,unlicense` | `23f8da0d3eb9` | 356 | 2,641,386 (16.0%) | 157 / 51 / 9 / 1 |
| `fineweb_edu` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `87f09149ef47`) | `odc-by` | `0101a0b7c804` | 209 | 3,001,852 (18.2%) | 296 / 62 / 7 / 1 |
| `pg19_train` | `emozilla/pg19` (`split=train`, `d2f3c93e25bc`) | `apache-2.0` (PG PD) | `b21390112660` | 40 | 6,167,704 (37.4%) | 734 / 358 / 170 / 73 |
| **一般文合計** | — | — | `80af45e0eabe` | **1,215** | **16,479,215 (100%)** | **1,471 / 528 / 190 / 75** |

- **Qwen3.5-9B 実トークナイザ版 Recall Grid v2（`data/recall_grid_v2/`, 全 1,920 items solver 検証合格）**:
  - 8K: EN 30 docs (`7,779–7,791` doc tok, SHA `a6e9a44a427b`) / JA 30 docs (`7,779–7,787` doc tok, SHA `e72651fbdc82`)
  - 16K: EN 15 docs (`15,957–15,978` doc tok, SHA `3faec4409ad5`) / JA 15 docs (`15,961–15,977` doc tok, SHA `82f482ca0778`)
  - 32K: EN 7 docs (`32,326–32,341` doc tok, SHA `c742320e07ed`) / JA 8 docs (`32,330–32,344` doc tok, SHA `e6af215716ec`)
  - 64K: EN 4 docs (`65,062–65,092` doc tok, SHA `3d32974cfad4`) / JA 4 docs (`65,067–65,084` doc tok, SHA `43f825d9587b`)
  - `match_synthetic_to_stage: true`（下限 `0.75 * seq_len`）により、各ステージは対応長の合成課題のみを参照し、実消費トークン数も一般文ウィンドウの 98.5%〜99.8% で一致する。

### 3.2 汚染防止ルールおよび実測監査結果（ゼロ混入保証）
1. **評価・Sealed Test 照合対象（計 225 文書インデックス化、`test.jsonl` 本文は非表示）**: `data/eval_corpus_v1/{dev,test}.jsonl`、`data/pg19_long_v1/{dev,test}.jsonl`、`data/recall_grid/dev_{E,V}_{en,ja}_4k8k_s42.jsonl.gz`。
2. **実測除外件数**:
   - 完全一致 SHA-256 (`exact_hash`): **0 件**
   - PG-19 URL / Gutenberg ebook ID 一致 (`pg19_url_or_ebook_id`): **0 件**
   - PG-19 同一書籍・異版タイトル検出（正規化タイトル一致＋重要語 Jaccard ≥ 0.60）: **4 件を事前除外**
   - 12-word Shingle 近似重複検出（評価文書との共有 ≥ 3 shingle）: **11 件を事前除外**（v1 code 由来）
   - 学習内近似重複 (`near_dup_internal`): **0 件**
3. **Recall Grid 分離**: `split == "train"` 強制チェックと `filler_split=train` 分割により評価用フィラーとの混入ゼロ。RULER 等の評価専用ベンチマークは全面禁止。

## 4. 計算量・VRAM・スループット・費用見積もり（プローブ実測較正済み・Modal A100-80GB）

Modal `a100_80gb` プロファイル（GPU `$0.000747/s` + CPU 8 cores `$0.0001048/s` + RAM 64 GiB `$0.00014208/s` = **\$0.0009939/s ≈ \$3.58/hr**）。

### 4.1 `s3_gad_9b_probe` 実測結果（`s3_gad_9b_probe_20261212T085017Z`, 2026-12-12）
- **構成**: `probe_v1_8k16k_gad_recall`（`configs/gad_recall_distill_qwen35_9b_probe.yaml`、v1 + 8K/16K Recall Grid、正式 `arm3` とは明確に区別）。
- **全体実績**: 32 steps / 353,471 tokens 完走（exit 0）、`container_wall_s = 274.23s`（うち初期化・トークナイズ ~160.2s、学習ループ `114.01s`、Step 1 Triton/FLA JIT `50.29s`）、**Function 費用 `\$0.2725 USD`**（上限 `\$0.4472 USD`・付随費込 `\$0.50 USD` 以内）。`backbone_preserved = true`、NaN/Inf 0 件。

| Stage | 実行 Steps / Tokens | 定常 tok/s（全Step） | 定常 Step 時間 | Teacher 時間（比率） | Peak VRAM (Alloc / Resv) | Mean KL | Synth Ans / Margin | Mean Grad Norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 0 (8K) | 16 / 115,503 | **4,910** (1,601) | 1.457s (Step1: 50.29s) | **0.390s** (26.7%) | **18.83 / 18.95 GiB** | 0.2788 | 0.930 / 1.522 | 3.930 |
| Stage 1 (16K) | 16 / 237,968 | **5,824** (5,824) | 2.554s | **0.772s** (30.2%) | **19.81 / 20.01 GiB** | 0.3902 | 0.968 / 1.577 | 6.145 |

※ 16K Stage の合成 4 サンプル（8,306 / 8,772 / 9,478 / 14,804 tok）はすべて 8K Stage と非重複だが、実トークナイザ長が 8,192 を超過した `8k` 生成ファイル由来サンプルが 3 件含まれた。本番 v2 では `min_syn_len = int(seq_len * 0.75)`（16K なら > 12,288 tok）へ厳格化する。

### 4.2 プローブ実測に基づく 8K→64K 較正見積もり（A100-80GB）
- **VRAM スケーリング**: 8K (`18.83 GiB`) → 16K (`19.81 GiB`) の増分は **+0.98 GiB** に過ぎず、32K (~22 GiB)・64K (~26 GiB) でも A100-80GB に極めて大きな余裕がある。
- **速度・時間スケーリング**: Teacher 時間（`0.390s -> 0.772s`, 1.98x）および本体時間（`1.067s -> 1.782s`, 1.67x）とも系列長に対しほぼ線形。固定オーバーヘッド（モデル読込＋コーパス前処理＋Step1 JIT）は約 **210s**（`\$0.21`）。

| 段階 | 系列長 `T` | Steps / Tokens | 較正 Peak VRAM | 較正 Teacher 時間/step | 較正定常速度 (tok/s) | 較正 GPU 時間 | 較正 Function 費用 (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定起動・JIT | — | — | — | — | — | ~210s | \$0.21 |
| Stage 1 | 8,192 | 64 / 524K | **18.8 GiB**（実測） | **0.39s**（実測） | **4,910**（実測） | ~93s | \$0.09 |
| Stage 2 | 16,384 | 64 / 1.05M | **19.8 GiB**（実測） | **0.77s**（実測） | **5,824**（実測） | ~163s | \$0.16 |
| Stage 3 | 32,768 | 32 / 1.05M | ~22–23 GiB | ~1.54s | ~5,900–6,300 | ~165–178s | \$0.16–\$0.18 |
| Stage 4 | 65,536 | 24 / 1.57M | ~26–29 GiB | ~3.09s | ~5,700–6,200 | ~250–275s | \$0.25–\$0.27 |
| **計（1 アーム完走）** | **8K→64K** | **184 / 4.19M** | **≤ 29 GiB** | — | — | **~14.7–15.3 min** | **\$0.87–\$0.91**（付随費込 ~\$0.95–\$1.05） |

### 4.3 `arm2` vs `arm3` 8K→16K→32K 短縮スクリーニング & 32K/128K `dev` 品質評価結果（2026-12-12 実測）
- **CPU 前処理キャッシュ & Volume 転送**: `scripts/build_gad_prep_cache.py` により `general_docs_fb1a13216732c356c2dc8adb.pt`（1,215 文書 / 16.48M tok）および `recall_buckets_422abccf2591b5d793163e87.pt`（1,440 items / 26.98M tok）を事前構築し `/vol/data/prep_cache` へ転送。両アームとも `hit=true`（`arm2`: `11.90s + 9.94s`、`arm3`: `1.98s + 2.40s`）。
- **データ列・予算のビット完全一致検証**:
  - `overall_data_fingerprint`: **`8b275545dce4810efb7a63f7bf7ca3d86917387ba1d74b6b211b97c25aace39e`**（`arm2`/`arm3` 完全一致、160 steps / `2,603,853` 実トークン、Stage 別 fingerprint も全 3 段階一致）。
  - 合成 30% の **Step 比率 vs 実トークン比率**（両アーム完全一致）: 全体 **Step 29.38% (`47/160`) / 実トークン 30.79% (`801,613 / 2,603,853`)**（Stage 0 8K: `25.00% / 24.15%`、Stage 1 16K: `31.25% / 30.76%`、Stage 2 32K: `34.38% / 34.10%`）。
  - 各ステージ末チェックポイント（`stage0_L8192`, `stage1_L16384`, `stage2_L32768`）を Modal Volume に保存済み。`backbone_preserved = true`。Peak VRAM: 8K `18.83 GiB` → 16K `19.81 GiB` → 32K `21.77 GiB`。
- **費用実績（A100-80GB Function 推定合計 `\$1.9226 USD` ≤ 承認上限 `\$2.20 USD`）**:
  - `arm2` 学習 (`s3_gad_9b_arm2_32k_screen_20261212T093259Z`): `602.79s` / `\$0.5991`
  - `arm3` 学習 (`s3_gad_9b_arm3_32k_screen_20261212T094405Z`): `584.94s` / `\$0.5814`
  - `base` 評価 (`s3_dev_eval_base_32k128k_20261212T095509Z`): `211.42s` / `\$0.2101`（128K PG-19 2冊は同一設定の `s2_long_quality_ablation_128k_followup_20261212T080443Z` で完全照合済み）
  - `arm2` 評価 (`s3_dev_eval_arm2_32k128k_20261212T095940Z`): `304.83s` / `\$0.3030`
  - `arm3` 評価 (`s3_dev_eval_arm3_32k128k_20261212T100532Z`): `230.50s` / `\$0.2291`
- **32K / 128K `dev` 品質比較（Sink 修正済み Selective g4、PG-19 2 冊 + custom retrieval `mk_niah`/`decoy`）**:

| 長さ | K/C 予算 | チェックポイント | Paired ΔNLL (b0 / b1) | PG-19 AMR (L / F) | Evidence Recall (`mk_niah` / `decoy`) |
| ---: | --- | --- | ---: | ---: | ---: |
| 32K | K512/C2048 | `base_4k` | `+0.1121` (`+0.1368` / `+0.0873`) | `0.5076` (`0.5213` / `0.4938`) | `0.625` (`0.75` / `0.50`) |
| 32K | K512/C2048 | `arm2` (KL) | `+0.1334` (`+0.1758` / `+0.0909`) | **`0.5185`** (`0.5340` / `0.5029`) | **`0.8125`** (`0.875` / `0.75`) |
| 32K | K512/C2048 | `arm3` (KL+Recall) | `+0.1272` (`+0.1560` / `+0.0983`) | `0.5165` (`0.5328` / `0.5001`) | **`0.8125`** (`0.875` / `0.75`) |
| 32K | K2048/C8192 | `base_4k` | `+0.0516` (`+0.0600` / `+0.0432`) | `0.6577` (`0.6659` / `0.6496`) | `0.9375` (`0.875` / `1.00`) |
| 32K | K2048/C8192 | `arm2` (KL) | `+0.0447` (`+0.0651` / `+0.0243`) | **`0.6735`** (`0.6793` / `0.6678`) | **`1.000`** (`1.00` / `1.00`) |
| 32K | K2048/C8192 | `arm3` (KL+Recall) | **`+0.0414`** (`+0.0580` / `+0.0248`) | `0.6720` (`0.6782` / `0.6658`) | **`1.000`** (`1.00` / `1.00`) |
| 128K | K512/C2048 | `base_4k` | `+0.3077` (`+0.2804` / `+0.3350`) | `0.2941` (`0.3275` / `0.2607`) | — |
| 128K | K512/C2048 | `arm2` (KL) | `+0.3024` (`+0.2820` / `+0.3228`) | **`0.3071`** (`0.3438` / `0.2705`) | `0.500` (`0.50` / `0.50`) |
| 128K | K512/C2048 | `arm3` (KL+Recall) | **`+0.2916`** (`+0.2459` / `+0.3373`) | `0.3056` (`0.3429` / `0.2684`) | `0.500` (`0.50` / `0.50`) |
| 128K | K2048/C8192 | `base_4k` | **`+0.1934`** (`+0.1949` / `+0.1918`) | `0.4053` (`0.4390` / `0.3715`) | — |
| 128K | K2048/C8192 | `arm2` (KL) | `+0.2400` (`+0.2660` / `+0.2139`) | **`0.4262`** (`0.4645` / `0.3880`) | `0.750` (`0.75` / `0.75`) |
| 128K | K2048/C8192 | `arm3` (KL+Recall) | `+0.2351` (`+0.2503` / `+0.2199`) | `0.4230` (`0.4615` / `0.3845`) | `0.750` (`0.75` / `0.75`) |

- **解釈**:
  1. **32K 学習範囲内では大幅改善**: Evidence Recall は K512 で `0.625 → 0.8125` (+0.1875)、K2048 で `0.9375 → 1.000` に到達。PG-19 AMR も全条件で上昇し、32K K2048 ΔNLL は `+0.0516 → +0.0414`（約 20% 改善）。
  2. **Recall Loss 単独効果 (`arm3` vs `arm2`)**: 全 4 条件（32K/128K × K512/K2048）で一貫して `arm3` の Paired ΔNLL が `arm2` を上回った（`-0.0032`〜`-0.0108`）。一方 Evidence Recall は同率、AMR は `-0.0015`〜`-0.0032` と微差。30% 混合（47 synthetic steps）かつ Full-context KL 支配下では Recall Loss の寄与がまだ弱い。
  3. **128K 外挿の課題**: 128K AMR は両アームで `+0.012`〜`+0.021` 改善したにもかかわらず、128K K2048 ΔNLL は `+0.1934 → +0.2351/+0.2400` へ悪化。Full-context Forward KL（`restrict_kl: false`）が 32K 全域のテール分布合わせに容量を割き、Top-K 境界の鋭さと 128K 外挿性を損ねている可能性が高い。次は **`arm4`（Restricted KL = Top-K Forward KL + Recall Loss）** の 32K 対照検証（および必要に応じて合成比率引き上げ／64K 延長）を優先するのが合理的である。

### 4.4 `arm4`（Restricted Forward KL＋Recall Loss）32K 対照 & `arm3` ステージ別 128K 悪化点診断（2026-12-12 実測）
- **厳密一致検証**: `s3_gad_9b_arm4_32k_screen_20261212T112940Z` は `arm3` と完全に同一の親チェックポイント・データ Fingerprint（`8b275545dce4810efb7a63f7bf7ca3d86917387ba1d74b6b211b97c25aace39e`）・学習率（`5e-5`）・実トークン数（`2,603,853` / 160 steps）で `restrict_kl: true`（`restrict_topk_blocks: 128`）のみを変更。`mean_grad_norm` が大幅安定化（`arm3` `5.19/5.30/8.38` → `arm4` `4.27/4.03/4.84`、最終 step `2.10`）、32K 学習速度も `+12.8%` 向上（`6,966 tok/s`）。
- **費用実績（Function 合計 `\$0.8171 USD` ≤ 承認上限 `\$1.00 USD`、Dashboard 実績 `\$11.43` 基準で累積推定 `\$12.25 ≤ \$13.00`）**:
  - `arm4` 学習 (`s3_gad_9b_arm4_32k_screen_20261212T112940Z`): `526.78s` / `\$0.5236`
  - `arm4` 32K/128K 評価＋`arm3` 8K/16K 128K 診断（1 コンテナ統合 `s3_dev_eval_arm4_32k128k_20261212T114519Z`）: `295.32s` / `\$0.2935`
- **`arm4` vs `arm3` / `base_4k` 比較（Sink 修正済み Selective g4）**:

| 長さ | K/C 予算 | `base_4k` | `arm3` (Full KL+Recall) | `arm4` (Restricted KL+Recall) |
| ---: | --- | --- | --- | --- |
| 32K | K512/C2048 | ΔNLL `+0.1121` / AMR `0.5076` / EvRec `0.625` | ΔNLL `+0.1272` / AMR `0.5165` / EvRec **`0.8125`** | ΔNLL **`+0.1026`** / AMR `0.5147` / EvRec `0.750` |
| 32K | K2048/C8192 | ΔNLL `+0.0516` / AMR `0.6577` / EvRec `0.9375` | ΔNLL **`+0.0414`** / AMR `0.6720` / EvRec **`1.000`** | ΔNLL `+0.0420` / AMR `0.6664` / EvRec **`1.000`** |
| 128K | K512/C2048 | ΔNLL `+0.3077` / AMR `0.2941` | ΔNLL `+0.2916` / AMR `0.3056` / EvRec `0.500` | ΔNLL **`+0.2634`** / AMR `0.3059` / EvRec `0.500` |
| 128K | K2048/C8192 | ΔNLL **`+0.1934`** / AMR `0.4053` | ΔNLL `+0.2351` / AMR `0.4230` / EvRec `0.750` | ΔNLL `+0.2234` / AMR `0.4177` / EvRec `0.750` |

- **`arm3` ステージ別 128K 悪化点診断（PG-19 `dev` 2 冊）**:

| ステージ | 累積 Step / 学習長 | 128K K512 ΔNLL (AMR) | 128K K2048 ΔNLL (AMR) |
| --- | --- | ---: | ---: |
| `base_4k`（親） | 0 steps / 4K | `+0.3077` (`0.2941`) | `+0.1934` (`0.4053`) |
| `arm3_stage0_L8192` | 64 steps / 8K | **`+0.2538`** (`0.2991`) | **`+0.1725`** (`0.4175`) |
| `arm3_stage1_L16384` | 128 steps / 16K | `+0.2975` (`0.3078`) | `+0.2412` (`0.4217`) |
| `arm3_stage2_L32768` | 160 steps / 32K | `+0.2916` (`0.3056`) | `+0.2351` (`0.4230`) |

- **重要知見**:
  1. **Restricted KL の効果とトレードオフ**: `arm4`（`restrict_topk_blocks=128`, K512 相当）は 32K K512 で唯一 `base_4k` を上回り（`+0.1121 → +0.1026`）、128K K512（`+0.2634`）・128K K2048（`+0.2234`）とも `arm3` を明確に改善。一方、Top-128 外のブロックが一般文 KL 勾配から外れる影響により、32K K512 Evidence Recall は `0.8125 → 0.750`、K2048 AMR は `-0.005` 低下した（`restrict_topk_blocks` を K2048 相当の `512` または Teacher Top-K との和集合へ拡張する余地がある）。
  2. **128K 悪化点の特定**: `arm3` の Stage 0（8K, 64 steps）は 128K K512（`+0.3077 → +0.2538`）・K2048（`+0.1934 → +0.1725`）の両方で **`base_4k` を明確に改善** していた。悪化が起きたのは **Stage 1（16K, steps 65–128）** であり（`K2048: +0.1725 → +0.2412`）、高 LR 帯での 16K 長時間更新による過適合・スコア較正崩れが主因と特定された。

### 4.5 `arm4` Stage 0 / Stage 1 評価 & `arm3` / `arm4` 全ステージ最良チェックポイント選定（2026-12-12 実測）
- **実行実績**: `s3_dev_eval_arm4_stages_128k32k_20261212T120619Z`（`container_wall_s = 229.85s`、**Function 費用 `\$0.2284 USD`** ≤ 承認上限 `\$0.30 USD` 付随費込）。`arm4` の Stage 0（8K）・Stage 1（16K）の 128K および 32K の全 4 条件がすべて完走・保存された（最後の追加枠 `arm3_stage0` 32K のみ subprocess 220s timeout で打切り）。
- **`arm3` / `arm4` 全ステージ比較（Sink 修正済み Selective g4、PG-19 `dev` 2 冊 + 32K custom retrieval）**:

| チェックポイント | 累積 Step / 学習長 | 128K K512 ΔNLL (AMR) | 128K K2048 ΔNLL (AMR) | 32K K512 ΔNLL (AMR / EvRec) | 32K K2048 ΔNLL (AMR / EvRec) |
| --- | --- | ---: | ---: | ---: | ---: |
| `base_4k`（親） | 0 / 4K | `+0.3077` (`0.2941`) | `+0.1934` (`0.4053`) | `+0.1121` (`0.5076` / `0.625`) | `+0.0516` (`0.6577` / `0.9375`) |
| **`arm3_stage0_L8192`** | 64 / 8K | **`+0.2538`** (`0.2991`) | **`+0.1725`** (`0.4175`) | —（未測） | —（未測） |
| `arm3_stage1_L16384` | 128 / 16K | `+0.2975` (`0.3078`) | `+0.2412` (`0.4217`) | — | — |
| `arm3_stage2_L32768` | 160 / 32K | `+0.2916` (`0.3056`) | `+0.2351` (`0.4230`) | `+0.1272` (`0.5165` / **`0.8125`**) | **`+0.0414`** (`0.6720` / **`1.000`**) |
| **`arm4_stage0_L8192`** | 64 / 8K | `+0.2603` (`0.2998`) | `+0.1916` (`0.4108`) | **`+0.0749`** (`0.5099` / `0.750`) | `+0.0528` (`0.6600` / **`1.000`**) |
| `arm4_stage1_L16384` | 128 / 16K | `+0.2796` (`0.3077`) | `+0.2076` (`0.4160`) | **`+0.0743`** (`0.5141` / `0.750`) | `+0.0463` (`0.6653` / **`1.000`**) |
| `arm4_stage2_L32768` | 160 / 32K | `+0.2634` (`0.3059`) | `+0.2234` (`0.4177`) | `+0.1026` (`0.5147` / `0.750`) | `+0.0420` (`0.6664` / **`1.000`**) |

- **最良チェックポイント選定と発見**:
  1. **128K 最良**: **`arm3_stage0_L8192`**（128K K512 **`+0.2538`**、128K K2048 **`+0.1725`**、`base_4k` 比で K512 `-0.0539` / K2048 `-0.0209` と全チェックポイント中トップ）。
  2. **32K・128K 総合バランス最良（全項目計測済み）**: **`arm4_stage0_L8192`**（128K K512 `+0.2603`・128K K2048 `+0.1916` ともに `base_4k` 改善、32K K512 **`+0.0749`** [`-33.2%`]、32K K2048 EvRec **`1.000`**）。32K K2048 ΔNLL 重視なら **`arm4_stage1_L16384`**（32K K512 **`+0.0743`**・K2048 `+0.0463`・EvRec `1.000`）。
  3. **共通傾向**: `arm3`・`arm4` ともに **Stage 0（8K）が 128K 外挿のピーク** であり、Stage 1（16K）以降で 128K K2048 ΔNLL が悪化（`arm3`: `+0.1725 → +0.2412`、`arm4`: `+0.1916 → +0.2076 → +0.2234`）。さらに `arm4_stage0` が 128K K2048 で `arm3_stage0` に及ばなかった主因は、固定 `restrict_topk_blocks=128`（K512 相当・Student Top-K のみ）により順位 129–512 のブロックが KL 勾配から除外された点にある。

### 4.6 並行 CPU 設計：損失関数改善と Stage 1+ 低 LR 継続蒸留の分離アーム（実装・単体テスト済み、GPU 未起動）
既存評価の結果確認まで新規蒸留は起動せず、以下 3 機能を `src/hhsa/training/recall_distillation.py`・`src/hhsa/training/gad_recall_distillation.py`・`configs/gad_recall_distill_qwen35_9b.yaml` に実装し、損失関数変更と LR 変更を別アームへ厳密分離した（`pytest` 47/47 合格）。

1. **学習時 K 連動の可変 `restrict_topk_blocks`**:
   - `build_loss_config` に `restrict_k_tokens` および `restrict_topk_blocks: "auto"` を追加し、`block_size`（`r=4`）に応じて `max(2, K // r)` を自動算出（例: K=512 → 128 ブロック、K=2048 → 512 ブロック）。
2. **`Student Top-K ∪ Teacher Top-K` 上での Restricted Forward KL（`restrict_kl_mode: "union_topk"`）**:
   - `compute_restricted_kl_loss(..., mode="union_topk")` により $S_t = (\mathrm{TopK}_{\mathrm{student}}(k) \cup \mathrm{TopK}_{\mathrm{teacher}}(k)) \cap V_t$ 上で再正規化 Forward KL を計算。Student Top-K 外に落ちた高確率 Teacher ブロック（重要ブロック）へ正の引き上げ勾配を維持しつつ、誤選択した Student 高スコアブロックへも抑制勾配を与える。
3. **Stage 1 以降の低 LR 継続蒸留（`stage_lr_multipliers`）**:
   - `resolve_stage_lr_multipliers` / `stage_lr_multiplier_for` によりステージ別倍率（例: `[1.0, 0.2, 0.2, 0.2]`）を適用し、Stage 0（8K）の良好な更新を維持したまま Stage 1（16K）以降の過適合・128K 較正崩れを抑制する。
4. **分離アーム設計（`configs/gad_recall_distill_qwen35_9b.yaml`、全アーム同一データ列・親チェックポイント）**:
   - `arm4b_k_linked_restricted_kl`: `arm4` と同一 LR・`student_topk` のまま `restrict_k_tokens=2048`（512 blocks）のみ変更 → **可変 K 連動単独の効果を分離**。
   - `arm5a_union_restricted_kl_k512`: `arm4` と同一 LR・128 blocks のまま `restrict_kl_mode=union_topk` のみ変更 → **Union KL 単独の効果を `arm4` 対照で分離**。
   - `arm5b_union_restricted_kl_k2048`: `arm4b` と同一 LR・512 blocks のまま `restrict_kl_mode=union_topk` のみ変更 → **K2048 予算下での Union KL 効果を分離**。
   - `arm6a_low_lr_stage1plus_arm3`: `arm3` と完全同一損失のまま `stage_lr_multipliers=[1.0, 0.2, 0.2, 0.2]` のみ変更 → **Stage 1+ 低 LR 単独の効果を `arm3` 対照で分離**。
   - `arm6b_low_lr_stage1plus_arm4`: `arm4` と完全同一損失のまま `stage_lr_multipliers=[1.0, 0.2, 0.2, 0.2]` のみ変更 → **Stage 1+ 低 LR 単独の効果を `arm4` 対照で分離**。

### 4.7 Option A 補完評価：`arm3_stage0` vs `arm4_stage0` の K512/K1024/K2048 比較・未使用 `dev` 書籍再現性・Decode 実測速度 & `arm6a` 継続学習検証（2026-12-13 実測）
- **実行実績**: `s3_dev_eval_stage0_ksweep_speed_20261213T022131Z`（A100-80GB、`status=ok`、`container_wall_s = 322.11s`、**Function 費用 `\$0.3201 USD`** ≤ 承認上限 `\$0.40 USD` 付随費込）。
- **`arm3_stage0_L8192` vs `arm4_stage0_L8192`（32K / 128K × K512 / K1024 / K2048、PG-19 `dev` 2 冊 `001`/`002` + 32K retrieval）**:

| 長さ | K/C 予算 | `base_4k` ΔNLL (AMR / EvRec) | `arm3_stage0_L8192` ΔNLL (AMR / EvRec) | `arm4_stage0_L8192` ΔNLL (AMR / EvRec) | CUDA Graph Decode 速度 (vs Dense) |
| ---: | --- | --- | --- | --- | --- |
| 32K | Dense BF16 | — | — | — | `17.143 ms/tok` (`1.000x`) |
| 32K | K512/C2048 | `+0.1121` (`0.5076` / `0.625`) | `+0.0837` (`0.5124` / **`0.8125`**) | **`+0.0749`** (`0.5099` / `0.750`) | **`16.478 ms/tok` (`1.040x`)** |
| 32K | K1024/C4096 | — | `+0.1087` (`0.5783` / `0.8125`) | **`+0.1037`** (`0.5780` / `0.8125`) | `17.146 ms/tok` (`1.000x`) |
| 32K | K2048/C8192 | `+0.0516` (`0.6577` / `0.9375`) | **`+0.0491`** (**`0.6676`** / **`1.000`**) | `+0.0528` (`0.6600` / **`1.000`**) | `18.576 ms/tok` (`0.923x`) |
| 128K | Dense BF16 | — | — | — | `24.578 ms/tok` (`1.000x`) |
| 128K | K512/C2048 | `+0.3077` (`0.2941`) | **`+0.2538`** (`0.2991`) | `+0.2603` (`0.2998`) | **`16.570 ms/tok` (`1.483x`)** |
| 128K | K1024/C4096 | — | `+0.2694` (`0.3486`) | **`+0.2305`** (`0.3468`) | `17.280 ms/tok` (`1.422x`) |
| 128K | K2048/C8192 | `+0.1934` (`0.4053`) | **`+0.1725`** (**`0.4175`**) | `+0.1916` (`0.4108`) | **`18.706 ms/tok` (`1.314x`)** |

- **未使用 PG-19 `dev` 書籍（`pg19_validation_003_daeac7e052` *Blackwood's Edinburgh Magazine Vol. 56*, 32K）での再現性確認**:
  - `K512/C2048`: `base_4k` `+0.0426` → **`arm3_stage0` `+0.0330`**（`-0.0096` 改善）
  - `K1024/C4096`: `base_4k` `-0.0468` → `arm3_stage0` `-0.0173`（ともに Dense より低 NLL）
  - `K2048/C8192`: `base_4k` `-0.0103` → **`arm3_stage0` `-0.0232`**（`-0.0129` 改善、Dense を上回る）
  - 2 冊平均 AMR（`002`+`003`）も全 K で向上（K512 `0.3859→0.3917`、K1024 `0.4718→0.4774`、K2048 `0.5728→0.5795`）。
- **Adaptive K/C 予算と速度・品質の両立**:
  - **128K**: **`K2048/C8192` が最適解**（Dense 比 **`1.314x` 高速** [`18.71 vs 24.58 ms/tok`] かつ `arm3_stage0` で ΔNLL **`+0.1725`**・AMR `0.4175`）。`K1024/C4096` は `K2048` 比で `1.43 ms/tok` しか速くならない一方 `arm3_stage0` の ΔNLL が `+0.097` 悪化するため、128K 標準予算は `K2048/C8192` を採用する。
  - **32K**: 速度優先なら `K512/C2048`（`1.040x`、ΔNLL `+0.075–0.084`、EvRec `0.8125`）、精度・検索重視なら `K2048/C8192`（`0.923x`、ΔNLL `+0.0491`、EvRec `1.000`）。
- **`arm6a` の `arm3_stage0` からの厳密継続可否調査**:
  - Modal Volume 上の `s3_gad_9b_arm3_32k_screen_20261212T094405Z/stage_checkpoints/stage0_L8192_indexer.pt` は **重みのみ（weights-only）** であり、同 run の `trainer_state.pt` は最終 Step 160 で上書き済みのため、**Optimizer State（AdamW `exp_avg`/`exp_avg_sq`/`step`）・Scheduler State・RNG State を保持した厳密継続は既存ファイルからは不可能**。
  - `--init-checkpoint` による Stage 1（16K→32K）からの Warm Start で 8K を省略した場合（節約 `~$0.10 USD`）に生じる厳密差異は、(1) AdamW 1次/2次モーメントの 0 初期化、(2) Cosine LR 位相の step 0 リセット（厳密継続なら step 65 は `3.875e-5 × 0.2 = 7.75e-6` から減衰）、(3) RNG の seed 42 リセット、(4) `overall_data_fingerprint` が Stage 1–2 のみになる点の 4 項目。完全なビット厳密対照を優先する場合は `arm6a_low_lr_stage1plus_arm3` を 8K から通し実行する（8K 追加分は ~100s ≈ `\$0.10 USD`）。

### 4.8 `arm6a`（Stage 1+ 低 LR 0.2x）8K→16K→32K 通し学習・Stage 0 一致検証・128K / 未使用書籍評価（2026-12-13 実測）
- **実行実績と費用（追加費用上限 `\$1.00 USD`・累積上限 `\$14.00 USD` 厳守）**:
  - 学習: `s3_gad_9b_arm6a_32k_screen_20261213T024501Z`（A100-80GB、`status=ok`、`container_wall_s = 614.04s`、Function 費用 **`\$0.6103 USD`**）。`backbone_preserved = true`、実消費トークン数 `2,603,853`（160 steps）、`overall_data_fingerprint = 8b275545dce4810efb7a63f7bf7ca3d86917387ba1d74b6b211b97c25aace39e`（`arm3` と完全一致）。
  - 各ステージ末 `trainer_state`（Optimizer / Scheduler / RNG State）保存: `stage0_L8192_trainer_state.pt`（SHA-256 `40b567b9...`）、`stage1_L16384_trainer_state.pt`（`14d197f6...`）、`stage2_L32768_trainer_state.pt`（`ccbd5dc2...`）を全 3 ステージ末で Modal Volume へ保存完了。
  - 評価: `s3_dev_eval_arm6a_128k_unseen_20261213T025829Z`（A100-80GB、`container_wall_s = 261.90s`、Function 費用 **`\$0.2603 USD`**）。`arm6a_stage1` / `arm6a_stage2` の 128K・32K 評価および未使用書籍 `base_4k` / `arm3_stage0`（2 冊完了）+ `arm6a_stage1`（1 冊目完了）を保存した直後、`app.py` 側 250s サブプロセス上限に到達して終了（**合計 Function 費用 `\$0.8706 USD`**、付随費込みでも `\$1.00 USD` 以内を維持するため再実行せず終了）。
- **Stage 0 終了時（Step 64 / 8K）重みの `arm3` 一致検証**:
  - ファイル SHA-256 は非一致（`arm3`: `d4a66f0e...` vs `arm6a`: `fd83abd0...`）だが、原因は CUDA/cuBLAS 並列リダクションの浮動小数点非決定性（FP32 の 1–3 ULP 差）および PyTorch zip アーカイブメタデータである。
  - 全 48 テンソルでキー一致・完全一致 9/48 テンソル・**`max_abs_diff = 3.967e-07`**（`layers.31.q_proj.weight`）・**`mean_abs_diff = 2.948e-09`**。Step 1–64 のテレメトリ最大差も `lr = 0.0`、`mean_kl = 1.91e-07`、`mean_answer_loss = 2.55e-08`、`mean_margin_loss = 4.34e-07`、`grad_norm = 5.72e-05` であり、Step 65 開始時点で `kl = 0.326159`・`grad_norm = 4.9911` が一致した状態から `lr` のみが正確に `0.2000x`（`3.875e-5 → 7.750e-6`）へ分岐した（Stage 0 の微小数値差 `~4e-7` は存在するが、実質的に同一初期点からの Stage 1+ 0.2x LR 比較とみなせる）。
- **128K / 32K 品質比較（PG-19 `dev` `001`/`002` + 32K retrieval、EM=1.0）**:

| チェックポイント | Stage / LR 倍率 | 128K K512 ΔNLL (AMR) | 128K K2048 ΔNLL (AMR) | 32K K512 ΔNLL (AMR / EvRec) | 32K K2048 ΔNLL (AMR / EvRec) |
| --- | --- | --- | --- | --- | --- |
| `base_4k` | 親 4K | `+0.3077` (`0.2941`) | `+0.1934` (`0.4053`) | `+0.1121` (`0.5076` / `0.625`) | `+0.0516` (`0.6577` / `0.9375`) |
| **`arm3_stage0_L8192`** | 8K / 1.0x | **`+0.2538`** (`0.2991`) | **`+0.1725`** (`0.4175`) | **`+0.0837`** (`0.5124` / `0.8125`) | `+0.0491` (`0.6676` / `1.000`) |
| `arm3_stage1_L16384` | 16K / 1.0x | `+0.2975` (`0.3078`) | `+0.2412` (`0.4217`) | — | — |
| `arm3_stage2_L32768` | 32K / 1.0x | `+0.2916` (`0.3056`) | `+0.2351` (`0.4230`) | `+0.1272` (`0.5162` / `0.8125`) | **`+0.0414`** (`0.6720` / `1.000`) |
| **`arm6a_stage1_L16384`** | 16K / **0.2x** | **`+0.2563`** (`0.2997`) | `+0.1991` (`0.4159`) | — | — |
| **`arm6a_stage2_L32768`** | 32K / **0.2x** | `+0.2650` (`0.3004`) | `+0.1944` (`0.4164`) | `+0.0924` (`0.5134` / `0.8125`) | `+0.0534` (`0.6664` / `1.000`) |

- **未使用 PG-19 `dev` 書籍（`001`/`002` を厳密除外した `000` *The Making of Arguments* & `003` *Blackwood's*、32K）**:
  - **Book `003` (*Blackwood's*)**: `base_4k` K512 `+0.0426` / K2048 `-0.0103` → **`arm3_stage0` K512 `+0.0330` / K2048 `-0.0232`**（両 K で改善、AMR も `0.3997→0.4074` / `0.6044→0.6112`）。
  - **Book `000` (*The Making of Arguments*)**: `base_4k` K512 `+0.1111` (AMR `0.3787`) / K2048 `+0.0252` (AMR `0.5465`) に対し、`arm3_stage0` は AMR 改善（`0.3841` / `0.5536`）も ΔNLL は `+0.1361` / `+0.0437` と微悪化。`arm6a_stage1` は K512 **`+0.1191`**（AMR **`0.3860`**）で `arm3_stage0` 比 `-0.0170` 回復（K2048 `+0.0465` / AMR **`0.5544`**）。
- **結論と示唆**:
  1. Stage 1+ の低 LR（`0.2x`）は、`arm3` の 128K 退行を **16K 末で K512 94% 削減（`+0.2975 → +0.2563`）・K2048 61% 削減（`+0.2412 → +0.1991`）**、**32K 末で K512 70% 削減（`+0.2916 → +0.2650`）・K2048 65% 削減（`+0.2351 → +0.1944`）** し、32K K512 も `+0.1272 → +0.0924` へ改善した。
  2. 一方で、0.2x LR でも 128K 絶対値で `arm3_stage0`（`+0.2538` / `+0.1725`）を上回ることはできず、Stage 1+ の 128K 退行は高 LR が主因（6〜9 割）であるものの、残余ドリフトは損失設計（固定 K 予算・Full-history KL とのミスマッチ）に起因する。
  3. 今後は全ステージで保存した `stage0_L8192_trainer_state.pt` により厳密継続が可能であり、次の一手は **`arm4b` / `arm5b`（K2048 連動 + Union Top-K Restricted KL）** との分離比較または `arm3_stage0` のそのままの採用判断となる。

### 4.9 暫定最良保全 & `arm6a_stage0` 起点の損失関数分岐継続設計（CPU 準備完了・GPU 未起動）
- **暫定最良チェックポイント保全**:
  - **`arm3_stage0_L8192`**（`/vol/runs/phase8_modal/s3_gad_9b_arm3_32k_screen/s3_gad_9b_arm3_32k_screen_20261212T094405Z/stage_checkpoints/stage0_L8192_indexer.pt`、SHA-256 `d4a66f0e070f5ee7ca0a04e7752ca6c331e04ed5c9cfc951a296820fdfb411b7`）を暫定最良チェックポイント（128K K512 `+0.2538` / K2048 `+0.1725`、32K K512 `+0.0837` / K2048 `+0.0491`・EvRec `1.000`）として保全し、以降の実験では変更・上書きしない。
- **共通起点からの厳密分岐継続設計（Optimizer / Scheduler / RNG / データ順序 / Stage 1+ 0.2x LR を完全固定、損失関数のみ変更）**:
  - 共通起点: `arm6a_stage0` の `stage0_L8192_trainer_state.pt`（Step 64 / `518,431` tok）＋ `stage0_L8192_indexer.pt`（SHA-256 `fd83abd0303fed96c4bfaf40156f06e5acf4dcfdc1c0bc4cfca3dbaafa532077`）。
  - 実装・検証済み機能: `gad_recall_distillation.py` / `distillation.py` に `--resume-indexer-checkpoint`（`--expect-checkpoint-sha256` と `opt_steps`/`tokens_seen`/`backbone_sha` の一致検証を強制）および `--allow-loss-branch`（`arm`・`loss_config` 以外の全設定・データ順序・LR スケジュール・RNG・Optimizer を厳密検証）を追加し、今後のステージ末 `trainer_state.pt` も自己整合保存へ修正（`pytest` 37/37 合格＋実 `arm6a_stage0` ファイルでの Pre-Flight 検証合格）。
  - **3 アーム比較（まず Stage 1 = 16K 末・Step 128 まで実行し、128K K512/K2048 で改善が確認できた構成のみ 32K へ延長）**:
    1. **Full KL（対照・再利用）**: 既存 `arm6a_stage1_L16384`（128K K512 `+0.2563` / AMR `0.2997`、128K K2048 `+0.1991` / AMR `0.4159`）。追加学習コスト `\$0.00`。
    2. **`arm6c_low_lr_rkl512_student`**（`s3_gad_9b_arm6c_s1_branch`）: **Student Top-512 blocks Restricted Forward KL**（`restrict_k_tokens=2048` → `512 blocks @ r=4`、`restrict_kl_mode=student_topk`）。
    3. **`arm6d_low_lr_rkl512_union`**（`s3_gad_9b_arm6d_s1_branch`）: **Student Top-512 ∪ Teacher Top-512 blocks Restricted Forward KL**（`restrict_k_tokens=2048` → `512 blocks @ r=4`、`restrict_kl_mode=union_topk`）。
- **費用見積もり（A100-80GB、GPU 未起動）**:
  - **Phase 1（16K 末までの 2 分岐学習 + 128K K512/K2048 同時評価）**:
    - `s3_gad_9b_arm6c_s1_branch`（64 steps @ 16K, ~240s, `timeout_s=360`）: Function 約 **\$0.24 USD**（上限 \$0.36）
    - `s3_gad_9b_arm6d_s1_branch`（64 steps @ 16K, ~240s, `timeout_s=360`）: Function 約 **\$0.24 USD**（上限 \$0.36）
    - `s3_dev_eval_arm6cd_s1_128k`（`arm6c_stage1` + `arm6d_stage1` 128K K512/K2048 を 1 コンテナで評価, ~160s, `timeout_s=260`）: Function 約 **\$0.16 USD**（上限 \$0.26）
    - **Phase 1 小計**: Function 約 **\$0.64 USD**（付随費込み目安 **\$0.72–\$0.75 USD**）。
  - **Phase 2（条件付き：16K 末で `arm6a_stage1` / `arm3_stage0` 比改善が確認された 1 構成のみ 32K へ延長）**:
    - Stage 2 厳密継続（Steps 129–160, 32 steps @ 32K, ~220s）: Function 約 **\$0.22 USD**
    - 32K 末の 128K + 32K 評価（~180s）: Function 約 **\$0.18 USD**
    - **Phase 2 小計**: Function 約 **\$0.40 USD**（付随費込み目安 **\$0.45 USD**）。

### 4.10 Phase 1 実行結果：`arm6c` / `arm6d` 厳密分岐継続（Stage 1）と 128K 品質比較（2026-12-13）
- **実行方式（案 B：同一コンテナ逐次実行 + Triton JIT キャッシュ共有 + 8 step 途中保存）**:
  - 初回単独実行 `s3_gad_9b_arm6c_s1_branch_20261213T034025Z` は Step 65 の Triton/FLA JIT（`76.98s`）により Step 90/128 でタイムアウト（`277.57s`, Function **\$0.2759 USD**）。
  - 対策として `src/hhsa/training/run_loss_branch_pair.py` を新設し、共通 `TRITON_CACHE_DIR=/tmp/hhsa_triton_cache` を共有する 1 コンテナ内で `arm6c`・`arm6d` を個別サブプロセスとして実行（`--save-every-steps 8`、`timeout_s=660`）。
  - **ペア学習完了**: `s3_gad_9b_arm6cd_s1_pair_20261213T040320Z`（A100-80GB、`status=ok`、`container_wall_s = 567.27s`、Function **\$0.5638 USD**）。
    - `arm6c_low_lr_rkl512_student`: `302.74s`（Step 65 `51.81s`）、`stage1_L16384_indexer.pt`（SHA-256 `83536789...`）+ `stage1_L16384_trainer_state.pt`（`05e66f4a...`）保存完了。
    - `arm6d_low_lr_rkl512_union`: `255.59s`（Step 65 `4.24s` — JIT 共有により **47.6s 短縮**）、`stage1_L16384_indexer.pt`（SHA-256 `fd6dc02f...`）+ `stage1_L16384_trainer_state.pt`（`04b1894b...`）保存完了。
    - **厳密分岐検証**: 両アームとも `strict_resume=true` / `allow_loss_branch=true` / `backbone_preserved=true`、`opt_steps=128`、`tokens_seen=1,559,602`、`overall_data_fingerprint = 8b275545dce4810efb7a63f7bf7ca3d86917387ba1d74b6b211b97c25aace39e` 完全一致、Step 65 の `lr = 7.750000e-06`・`follower_mean_kl = 0.31869639` がビット一致した状態から損失関数のみが分岐。
  - **128K 品質評価完了**: `s3_dev_eval_arm6cd_s1_128k_20261213T041509Z`（A100-80GB、`status=ok`、`container_wall_s = 181.34s`、Function **\$0.1802 USD**）。
  - **Phase 1 合計 Function 費用**: `$0.2759 + $0.5638 + $0.1802 =` **\$1.0199 USD**（付随費約 10% 込み目安 **~\$1.12 USD** <= 上限 `\$1.15 USD`、累積推定 **~\$14.77 USD** <= 上限 `\$15.00 USD`）。
- **128K PG-19 `dev` 品質比較（`001`/`002`、Sink 修正済み Selective g4）**:

| チェックポイント | Stage 1 損失 / LR | 128K K512 ΔNLL (↓) | 128K K512 AMR (↑) | 128K K2048 ΔNLL (↓) | 128K K2048 AMR (↑) |
| --- | --- | --- | --- | --- | --- |
| `base_4k` | 親 4K | `+0.3077` | `0.2941` | `+0.1934` | `0.4053` |
| **`arm3_stage0_L8192`（暫定最良）** | 8K 末 / Full KL | **`+0.2538`** | `0.2991` | **`+0.1725`** | **`0.4175`** |
| `arm3_stage1_L16384` | 16K / Full KL / 1.0x | `+0.2975` | `0.3078` | `+0.2412` | `0.4217` |
| **`arm6a_stage1_L16384`（対照）** | 16K / **Full KL** / 0.2x | **`+0.2563`** | `0.2997` | `+0.1991` | `0.4159` |
| **`arm6c_stage1_L16384`** | 16K / **Student Top-512 RKL** / 0.2x | `+0.2697` (`+0.0134` vs 6a) | `0.2996` | **`+0.1941`** (`-0.0050` vs 6a) | `0.4152` |
| **`arm6d_stage1_L16384`** | 16K / **Union Top-512 RKL** / 0.2x | `+0.2696` (`+0.0133` vs 6a) | `0.3006` | `+0.2079` (`+0.0088` vs 6a) | `0.4156` |

- **判定（損失関数単独効果 & Phase 2 保留）**:
  1. `arm6c`（Student Top-512 RKL）は `arm6a_stage1`（Full KL）比で 128K K2048 ΔNLL をわずかに改善（`+0.1991 → +0.1941`, `-0.0050`）した一方、K512 は悪化（`+0.2563 → +0.2697`, `+0.0134`）。
  2. `arm6d`（Union Top-512 RKL）は `arm6a_stage1` 比で K512（`+0.2696`）・K2048（`+0.2079`）ともに悪化。
  3. いずれも暫定最良 **`arm3_stage0_L8192`（K512 `+0.2538` / K2048 `+0.1725`）を更新できなかった**。Stage 1 の 128K K2048 退行は Full KL vs Restricted KL の違いだけでは解消せず、16K 合成データ比率または Recall 補助損失（`answer_loss` / `margin_loss`）による自然長文分布からのドリフトが主因である可能性が高い。
  4. **Phase 2（32K 延長）は保留**し、`arm3_stage0_L8192` を暫定最良チェックポイントとして維持する。

### 4.11 暫定最良 `arm3_stage0_L8192` に対する 128K 構造的アブレーション & `arm6e` CPU 設計（2026-12-13）
- **実行実績と費用（追加上限 `\$0.60 USD`・累積上限 `\$16.00 USD` 厳守）**:
  - `s3_dev_eval_arm3_s0_structural_128k_20261213T054338Z`（A100-80GB、`status=ok`、`container_wall_s = 341.80s`、Function 費用 **\$0.3397 USD**、付随費約 10% 込み目安 **~\$0.37 USD** <= 上限 `\$0.60 USD`、累積推定 **~\$15.14 USD** <= 上限 `\$16.00 USD`）。
  - 評価書籍: **完全未使用 PG-19 `dev` 書籍 2 冊**（`004` *The Truth About Woman* / `006` *The Golden Bough*、32K/128K いずれも未評価）＋ **既存標準 2 冊**（`001`/`002`）の計 4 冊。`004`/`006` では `base_4k` の Selective g4 K2048/K4096 も同コンテナで計測し再現性を検証。
- **128K エンドツーエンド Paired ΔNLL・AMR・Recall（`arm3_stage0_L8192`、4 冊平均 / 標準 `001-002` / 未使用 `004-006`）**:

| アーム（`arm3_stage0_L8192`） | 4 冊 ΔNLL (↓) | 標準 `001/002` | 未使用 `004/006` | AMR (All / L / F) | Candidate Recall (L / F) | Final Sel Recall (L / F) |
| --- | --- | --- | --- | --- | --- | --- |
| `hhsa_g4_k2048_c8192` (Selective g4) | **`+0.1042`** | **`+0.1725`** | **`+0.0360`** | `0.4159` (`0.4309` / `0.4008`) | `0.5762` / `0.4890` | `0.3158` / `0.2592` |
| `hhsa_indep8l_k2048_c8192` (Indep 8L) | `+0.1225` | `+0.2028` | `+0.0423` | `0.4667` (All 8L) | `0.6128` | `0.3484` |
| `oracle_8l_blk4_k2048` (Block-4 Oracle) | `+0.0463` | `+0.0232` | `+0.0695` | `0.6416` | — | — |
| `hhsa_g4_k4096_c16384` (Selective g4) | **`+0.0818`** | **`+0.1459`** | **`+0.0177`** | `0.4899` (`0.5044` / `0.4755`) | `0.6338` / `0.5596` | `0.3347` / `0.2840` |
| `hhsa_indep8l_k4096_c16384` (Indep 8L) | `+0.0953` | `+0.1499` | `+0.0407` | `0.5436` (All 8L) | `0.6753` | `0.3709` |
| `oracle_8l_blk4_k4096` (Block-4 Oracle) | `+0.0225` | `+0.0098` | `+0.0353` | `0.7286` | — | — |

- **未使用 128K 書籍（`004` / `006`）での `base_4k` 比較**:
  - `base_4k` Selective g4: K2048 `+0.0289`（`004`: `+0.0957`, `006`: `-0.0379`、AMR `0.4103`）、K4096 `+0.0154`（`004`: `+0.0842`, `006`: `-0.0533`、AMR `0.4809`）。
  - `arm3_stage0` は `004`/`006` でも ΔNLL が極めて低く（K2048 `+0.0360`, K4096 `+0.0177`、`004` K4096 は `+0.0842 → +0.0811` で優位）、AMR は両 K で `base_4k` を上回った（`0.4103 → 0.4159`, `0.4809 → 0.4899`）。高難度書籍（`001`/`002`）での大幅改善（`+0.1934 → +0.1725`）を維持しつつ、未使用長文でも低劣化を再現。
- **同一 Hidden State・Q/K/V 上での Oracle 比較による選択誤差 vs Sharing 誤差の厳密分解（Dense 軌跡上、4 冊平均）**:

| 予算 | 対象層 | Oracle AMR | Indep 8L AMR | Selective g4 AMR | **選択誤差 (AMR / L2)** | **Sharing 誤差 (AMR / L2)** | Indep CRec / FRec | g4 CRec / FRec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **K2048/C8192** | 全 8 層 | `0.6782` | `0.5006` | `0.4541` | **`0.1776` (79.3%) / `+0.1060` (72.2%)** | `0.0465` (20.7%) / `+0.0409` (27.8%) | `0.6198` / `0.3550` | `0.5346` / `0.2902` |
| **K2048/C8192** | Leader 4 層 | `0.6620` | `0.4588` | `0.4588` | `0.2032` / `+0.1233` | `0.0000` / `0.0000` | `0.5758` / `0.3160` | `0.5758` / `0.3160` |
| **K2048/C8192** | Follower 4 層 | `0.6944` | `0.5424` | `0.4495` | `0.1520` (62.1%) / `+0.0888` (52.1%) | `0.0929` (37.9%) / `+0.0818` (47.9%) | `0.6637` / `0.3940` | `0.4933` / `0.2645` |
| **K4096/C16384** | 全 8 層 | `0.7555` | `0.5680` | `0.5208` | **`0.1875` (79.9%) / `+0.0933` (73.8%)** | `0.0472` (20.1%) / `+0.0332` (26.2%) | `0.6798` / `0.3764` | `0.5997` / `0.3118` |
| **K4096/C16384** | Follower 4 層 | `0.7701` | `0.6109` | `0.5165` | `0.1592` (62.8%) / `+0.0830` (55.6%) | `0.0944` (37.2%) / `+0.0664` (44.4%) | `0.7229` / `0.4163` | `0.5627` / `0.2872` |

- **構造的診断の核心**:
  1. **主因は選択誤差（約 79–80% AMR / 72–74% 出力 L2）**: 同一 Hidden State 上で、Oracle と Independent 8L の差（選択誤差）が全層誤差の約 8 割を占める。特に Candidate Pool（`C=8192` で 57.6%〜66.4%）から最終選択（`K=2048` で 31.6%〜39.4%）への絞り込み精度がボトルネック。
  2. **Selective g4 の実害は End-to-End ΔNLL では逆転**: Follower 層単体では Sharing 誤差が約 38%（AMR）存在するものの、End-to-End ΔNLL では Selective g4 が Independent 8L を両 K で上回った（K2048: `+0.1042` vs `+0.1225`、K4096: `+0.0818` vs `+0.0953`）。したがって **Sharing 構造の変更ではなく Indexer 選択精度の改善（および予算 K の拡張）が最優先**。
- **次期蒸留候補 `arm6e_low_lr_kl_only`（CPU 設計完了・GPU 学習保留）**:
  - `configs/gad_recall_distill_qwen35_9b.yaml` に `arm6e_low_lr_kl_only`、`configs/modal/experiments.yaml` に `s3_gad_9b_arm6e_s1_branch`（`timeout_s=400`, `--save-every-steps 8`）を追加し CPU 検証完了。
  - `arm6a_stage0` `trainer_state` を起点とし、同一データ列（`synthetic_ratio=0.3`）・Full KL・Stage 1+ `0.2x` 低 LR を完全維持したまま、**Recall Loss のみ無効化（`lambda_answer=0.0, mu_margin=0.0`）** して Stage 1（Step 128）まで分岐継続する設計（見込み Function 費用 `~$0.30 USD`、GPU 起動はユーザー承認まで保留）。

### 4.12 `arm6e_low_lr_kl_only`（Recall Loss 除去）Stage 1 分岐学習・128K 4 冊評価 & Selection-Error 目的関数 CPU 設計（2026-12-13）
- **実行実績と費用（追加上限 `\$0.65 USD`・累積上限 `\$16.00 USD` 厳守）**:
  - 学習: `s3_gad_9b_arm6e_s1_branch_20261213T055627Z`（A100-80GB、`status=ok`、`container_wall_s = 309.29s`、Function **\$0.3074 USD**）。`backbone_preserved=true`、`overall_data_fingerprint = 8b275545...` 完全一致、`mean_answer_loss = 0.0`、`mean_margin_loss = 0.0`、`mean_kl = 0.4071`。
  - 評価: `s3_dev_eval_arm6e_s1_128k_20261213T060314Z`（A100-80GB、`status=ok`、`container_wall_s = 158.99s`、Function **\$0.1580 USD**）。4 冊（`004`/`006`/`001`/`002`）での K2048/K4096 Selective g4 Paired ΔNLL・AMR・同一 Hidden State 出力 Rel-L2 を計測。
  - **追加費用合計**: Function **\$0.4654 USD**（付随費約 10% 込み推定 **~\$0.51 USD** <= 上限 `\$0.65 USD`、累積推定 **~\$15.65 USD** <= 上限 `\$16.00 USD`）。
- **128K 4 冊比較（`arm3_stage0_L8192` vs `arm6e_stage1_L16384`、Selective g4）**:

| 指標（128K Selective g4） | `arm3_stage0` (K2048) | `arm6e_stage1` (K2048) | `arm3_stage0` (K4096) | `arm6e_stage1` (K4096) |
| --- | --- | --- | --- | --- |
| 4 冊平均 ΔNLL (↓) | **`+0.1042`** | `+0.1139` (`+0.0097`) | `+0.0818` | **`+0.0723`** (`-0.0095`) |
| 標準 `001`/`002` ΔNLL (↓) | **`+0.1725`** | `+0.1924`（`arm6a`: `+0.1991`） | `+0.1459` | **`+0.1429`** (`-0.0030`) |
| 未使用 `004`/`006` ΔNLL (↓) | `+0.0360` | `+0.0353` (`-0.0007`) | `+0.0177` | **`+0.0018`** (`-0.0159`) |
| End-to-End AMR All (L / F) | `0.4159` (`0.4309`/`0.4008`) | `0.4162` (`0.4301`/`0.4024`) | `0.4899` (`0.5044`/`0.4755`) | `0.4934` (`0.5079`/`0.4788`) |
| Same-HS 出力 Rel-L2 (g4 / Indep) | `0.2870` / `0.2461` | `0.2857` / `0.2444` | `0.2262` / `0.1930` | `0.2254` / `0.1924` |
| Same-HS Selection Err (AMR / L2) | `0.1776` / `+0.1060` | `0.1761` / `+0.1042` | `0.1875` / `+0.0933` | `0.1857` / `+0.0925` |

- **判定（既存 KL / Recall Loss 重み調整の終了）**:
  1. 主力予算 K2048 では `arm6e_stage1` は `arm3_stage0` を更新できず（4 冊 `+0.1042 → +0.1139`、標準 `+0.1725 → +0.1924`）、`arm6a_stage1`（`+0.1991`）からの回復幅も `-0.0067` に留まった。
  2. 同一 Hidden State 上の Attention 出力 Rel-L2 および Selection Error は K2048・K4096 ともに `< 1%` の微変（`0.2870 → 0.2857`, `0.2262 → 0.2254`）であり、Recall Loss 除去だけでは Selection Error ボトルネックを解消できないことが確定。
  3. 方針どおり **既存 KL / Recall Loss の重み調整はここで終了** し、`arm3_stage0_L8192` を K2048 暫定最良として保全する。
- **Selection-Error 直接削減目的関数の CPU 設計完了（GPU 未起動）**:
  - 設計書 `docs/selection_error_objectives_design.md`、実装 `src/hhsa/training/selection_objectives.py`、CPU 単体テスト `tests/test_selection_objectives.py`（3/3 合格）を作成。
  - **Teacher Top-K Ranking Loss**（Teacher 質量重み付き正例 vs Student ハード負例 LogSumExp 境界マージン、追加計算 `< 2%`）および **Attention Output Distillation**（凍結 SDPA 出力 `out_full` に対する中点 $\theta_i$ Log-Sigmoid ゲート付き Relative-L2 蒸留、Value-aware、追加時間 `+15〜25%`）を設計。

### 4.13 `arm7a`（KL + Teacher Top-K Ranking）／`arm7b`（KL + Attention Output Distill）Stage 1 分岐比較（2026-12-13）
- **統合・勾配到達検証**:
  - `src/hhsa/training/gad_recall_distillation.py` のストリーミング経路へ `compute_teacher_topk_ranking_loss`・`compute_attention_output_distill_loss` を独立統合。Follower 層では Full KL を `in_leader_pool_c` 上に厳密維持したまま、Ranking / Output Distill の評価集合を `scoring_pool_c = (pool_c | t_ext_mask) & blk_elig_c` へ拡張し、**Teacher 重要ブロックが Candidate Pool `C_l` 外にある場合でも Leader・Follower 双方の Indexer へ非ゼロ有限勾配が届くこと** を CPU 単体テスト（`tests/test_selection_objectives.py`、4/4 合格）で検証。
  - `arm6a_stage0` `trainer_state`（SHA-256 `fd83abd0...`）を共通起点に、Stage 1 `0.2x` 低 LR・Recall Loss 無効（`lambda_answer=0.0, mu_margin=0.0`）・同一データ列（`overall_data_fingerprint = 8b275545...`）を維持し、既存 `arm6e_stage1`（Full KL のみ）を対照として再利用。
- **実行実績と費用（追加上限 `\$1.50 USD`・累積上限 `\$17.50 USD` 厳守）**:
  - 学習: `s3_gad_9b_arm7ab_s1_pair_20261213T062432Z`（A100-80GB、`container_wall_s = 711.02s`、Function **\$0.7067 USD**）。ラッパー終了間際に 700s timeout となったが、**両アームとも Step 128・`tokens_seen=1,559,602`・`status=ok`・`backbone_preserved=true` で完走し最終 `indexer.pt` / `trainer_state.pt` / `train_summary.json` を完全保存**（Volume commit 済み）。
    - `arm7a_low_lr_kl_ranking`（`lambda_ranking=0.5`, `sha=e917631ddd16`）: `259.85s`、`step_s(excl65)=3.02s`（`arm6e` 比 `+1.7%`）、`ranking_loss: 0.3697 → 0.3567`、`grad_norm mean=6.25`。
    - `arm7b_low_lr_kl_output`（`lambda_output=5.0`, `output_rows=128`, `sha=386d376aaa63`）: `293.94s`（JIT 共有により Step 65 `5.98s`）、`step_s(excl65)=4.48s`、`output_loss: 0.0186 → 0.0193`、`grad_norm mean=67.43`（`max=115.29`、clip=1.0 による強いクリッピング発生）。
    - 厳密分岐一致: 両アームとも Step 65 の `lr=7.750000e-06`・`mean_kl=0.326159`・`follower_mean_kl=0.318696` がビット一致。
  - 評価: `s3_dev_eval_arm7ab_s1_128k_20261213T064010Z`（A100-80GB、`status=ok`、`container_wall_s = 275.94s`、Function **\$0.2742 USD**）。1 コンテナで `arm7a`・`arm7b` の 128K 4 冊（`004`/`006`/`001`/`002`）K2048/K4096 を一括計測。
  - **追加費用合計**: Function **\$0.9809 USD**（付随費約 10% 込み推定 **~\$1.08 USD** <= 上限 `\$1.50 USD`、累積推定 **~\$16.73 USD** <= 上限 `\$17.50 USD`）。
- **128K 4 冊比較（Selective g4、`004`/`006`/`001`/`002`）**:

| 指標（128K Selective g4） | `arm3_stage0` (K2048 最良) | `arm6e_stage1` (対照 / K4096 最良) | `arm7a_stage1` (KL + Ranking) | `arm7b_stage1` (KL + Output) |
| --- | --- | --- | --- | --- |
| **K2048** 4 冊 ΔNLL (↓) | **`+0.1042`** | `+0.1139` | `+0.1145` | `+0.1168` |
| **K2048** 標準 `001/002` / 未使用 `004/006` | **`+0.1725`** / `+0.0360` | `+0.1924` / `+0.0353` | `+0.1947` / **`+0.0344`** | `+0.1960` / `+0.0375` |
| **K2048** E2E AMR (All / L / F) | `0.4159` (`0.4309`/`0.4008`) | **`0.4162`** (`0.4301`/`0.4024`) | `0.4160` (`0.4303`/`0.4017`) | `0.4144` (`0.4290`/`0.3998`) |
| **K4096** 4 冊 ΔNLL (↓) | `+0.0818` | **`+0.0723`** | `+0.0799` | `+0.0792` |
| **K4096** 標準 `001/002` / 未使用 `004/006` | `+0.1459` / `+0.0177` | `+0.1429` / **`+0.0018`** | `+0.1569` / `+0.0029` | **`+0.1363`** / `+0.0221` |
| **K4096** E2E AMR (All / L / F) | `0.4899` (`0.5044`/`0.4755`) | `0.4934` (`0.5079`/`0.4788`) | **`0.4935`** (`0.5081`/`0.4789`) | `0.4909` (`0.5062`/`0.4757`) |
| **K2048** Same-HS 出力 Rel-L2 (g4 / Indep) | `0.2870` / `0.2461` | `0.2857` / `0.2444` | **`0.2844`** / **`0.2440`** | —（E2E L7/L11 AMR 低下） |
| **K2048** Same-HS Selection Err (AMR / L2) | `0.1776` / `+0.1060` | `0.1761` / `+0.1042` | **`0.1757`** / **`+0.1040`** | — |
| **K2048** Same-HS **L7** (g4 AMR / Rel-L2 / Sel L2) | — | `0.4529` / `0.3667` / `+0.2300` | **`0.4562`** / **`0.3613`** / **`+0.2248`** | — |
| **K2048** Same-HS **L11** (g4 AMR / Rel-L2 / Sh L2) | — | `0.3449` / `0.4784` / `+0.2686` | **`0.3479`** / **`0.4747`** / **`+0.2635`** | — |

- **判定**:
  1. **`arm7a`（KL + Ranking）は Hard Top-K Same-HS で正しい方向に改善**: 全層 `g4_rel_l2`（`0.2857 → 0.2844`）、Selection Error（`0.1761 → 0.1757`）、および最重ボトルネックの **L7**（`g4_rel_l2 0.3667 → 0.3613`, `-0.0054`）・**L11**（`g4_rel_l2 0.4784 → 0.4747`, `-0.0037`）を一貫して改善し、追加計算コストも `+1.7%` と極めて軽量。
  2. **ただし 128K End-to-End ΔNLL では未更新**: `arm7a`・`arm7b` ともに K2048（`+0.1145`/`+0.1168` vs `arm3_stage0` `+0.1042`）・K4096（`+0.0799`/`+0.0792` vs `arm6e` `+0.0723`）で暫定最良を更新できなかった（`arm7b` は K4096 標準 2 冊のみ `+0.1363` で最良だが、未使用 2 冊と全層 AMR が低下）。
  3. **主因の切り分け**: 16K・64 step・`0.2x` 低 LR の微小更新予算では重み移動量そのものが小さく（特に `arm7b` は `lambda_output=5.0` の勾配ノルム `~67` が KL 勾配を圧迫）、128K（32,768 ブロック）での L7/L11 Final Selection Recall（`~12.3%` / `~9.6%`）を劇的に引き上げるには、単なる Stage 1 の 64 step 損失追加ではなく **（a）より長いステップ／32K 学習長での Ranking 蒸留**、または **（b）Indexer 容量・表現力（head 数 / 特徴設計）や L7/L11 の構造的見直し** が必要。
  4. **暫定最良チェックポイントの保全（変更なし）**: K2048 暫定最良＝`arm3_stage0_L8192`、K4096 暫定最良＝`arm6e_stage1_L16384` を維持。

### 4.14 L7/L11 構造的診断（128K Local Oracle 介入 ＋ Fixed-HS Overfit Probe ＋ 容量拡張設計）（2026-12-13）
- **実行実績と費用（追加上限 `\$0.60 USD`・累積上限 `\$17.50 USD` 厳守、新規蒸留未起動）**:
  - 実装: `src/hhsa/eval/s3_l7_l11_structural_diag.py`、CPU 単体テスト `tests/test_l7_l11_structural_diag.py`（7/7 合格）、容量拡張設計 `docs/l7_l11_capacity_expansion_design.md`。
  - Modal 実行: `s3_diag_l7_l11_oracle_overfit_20261213T075502Z`（A100-80GB、`status=ok`、`container_wall_s = 268.51s`、Function **\$0.2669 USD**；初回起動失敗 `21.64s` / `\$0.0215 USD` を含めた診断合計 Function **\$0.2884 USD**、付随費約 10% 込み推定 **~\$0.32 USD** <= 上限 `\$0.60 USD`、累積推定 **~\$17.05 USD** <= 上限 `\$17.50 USD`）。
- **128K Local Oracle 介入結果（`arm3_stage0_L8192`、PG-19 `dev` 4 冊 `004`/`006`/`001`/`002`、既存 `hhsa_g4`・`oracle_8l` 基準再利用）**:

| 構成（128K 4 冊） | K2048 4 冊 ΔNLL (`001/002` / `004/006`) | K2048 All AMR (L7 / L11 / L15 / L27) | K4096 4 冊 ΔNLL (`001/002` / `004/006`) | K4096 All AMR (L7 / L11 / L15 / L27) |
| --- | --- | --- | --- | --- |
| `hhsa_g4`（既存基準） | `+0.1042` (`+0.1725` / `+0.0360`) | `0.4159` (`0.433`/`0.310`/`0.517`/`0.254`) | `+0.0818` (`+0.1459` / `+0.0177`) | `0.4899` (`0.496`/`0.389`/`0.622`/`0.313`) |
| `l7_only_full_oracle`（L11はL7 Idx維持） | `+0.0854` (`+0.1406` / `+0.0303`) | `0.4545` (`0.748`/`0.327`/`0.520`/`0.245`) | `+0.0899` (`+0.1806` / `-0.0008`) | `0.5313` (`0.816`/`0.398`/`0.614`/`0.315`) |
| `l11_oracle_in_l7_idx_pool`（L11 Final Selのみ） | `+0.0883` (`+0.1575` / `+0.0191`) | `0.4387` (`0.433`/`0.443`/`0.540`/`0.245`) | **`+0.0271`** (`+0.0508` / `+0.0033`) | `0.5185` (`0.496`/`0.566`/`0.638`/`0.305`) |
| `l11_oracle_pool_idx_sel`（L11 PoolのみOracle） | `+0.0914` (`+0.1439` / `+0.0389`) | `0.4610` (`0.433`/`0.628`/`0.548`/`0.237`) | `+0.0664` (`+0.1244` / `+0.0085`) | `0.5371` (`0.496`/`0.712`/`0.635`/`0.314`) |
| `l11_only_full_oracle`（L11 Pool+Sel双方） | **`+0.0733`** (`+0.1310` / `+0.0157`) | `0.4723` (`0.433`/`0.742`/`0.538`/`0.235`) | `+0.0582` (`+0.1240` / `-0.0077`) | `0.5505` (`0.496`/`0.829`/`0.625`/`0.312`) |
| `l7_l11_both_full_oracle`（L7+L11双方） | `+0.1131` (`+0.1925` / `+0.0337`) | `0.5151` (`0.748`/`0.749`/`0.546`/`0.239`) | `+0.0668` (`+0.1206` / `+0.0130`) | `0.5919` (`0.816`/`0.833`/`0.640`/`0.307`) |
| `oracle_8l_blk4`（既存8層上限） | `+0.0463` (`+0.0232` / `+0.0695`) | `0.6416` | `+0.0225` (`+0.0098` / `+0.0353`) | `0.7286` |

- **Fixed-HS Overfit Probe 結果（`train_corpus_v2` `train_en_00043_ce29b79e726f`, `L=16384`, `M=1024`, 300 AdamW steps）**:
  - **L7**: `current_4h_1k_d128_from_ckpt` で KL `0.4582 → 0.0482`、Top-64 Recall `0.635 → 0.859`、**AMR/Oracle `0.864 → 0.987`**。`expand_8h_1k_d128` は `0.856 / 0.987`（増分なし）、`expand_4h_1k_d256` は `0.892 / 0.993`、`expand_8h_2k_d256` は `0.897 / 0.994`。
  - **L11**: `current_4h_1k_d128_from_ckpt` で KL `0.5121 → 0.0396`、Top-64 Recall `0.641 → 0.884`、**AMR/Oracle `0.863 → 0.990`**。`expand_8h_1k_d128` は `0.884 / 0.991`、`expand_4h_1k_d256` は `0.898 / 0.993`、`expand_8h_2k_d256` は `0.937 / 0.997`。
  - **L15（健全対照）**: `current_4h_1k_d128_from_ckpt` で KL `0.4673 → 0.0354`、Top-64 Recall `0.654 → 0.912`、**AMR/Oracle `0.873 → 0.994`**。
- **診断から確定した構造的結論**:
  1. **表現容量不足は否定**: 現行 `4H/1K/d128` は 16K 上で L7/L11 とも Teacher Oracle 質量の **98.7%〜99.0%** を再現でき、`arm3_stage0` 初期重みのままでも 16K では `0.863〜0.864` を維持している。したがって **L7/L11 の容量拡張（Head 4→8 / Dim 128→256）は現時点では不要**。
  2. **L11 の Final Selection / Mode E 盲目コピーが最大の局所ボトルネック**: K4096 では L7 の既存候補プール `C_7` の中で L11 自身が Final Top-K を選ぶだけで ΔNLL が `+0.0818 → +0.0271`（`-0.0547`、8層 Oracle `+0.0225` に肉薄）へ劇的に改善し、下流の L15/L19/L23 AMR も `+0.01〜+0.02` 底上げされる。K2048 でも `l11_only_full_oracle`（`+0.0733`, `-0.0309`）が `l7_only`（`+0.0854`, `-0.0188`）を上回る。
  3. **128K での16倍長外挿ギャップ＋L27 劣化が全体の残差**: L11 に 100% Oracle Pool `C_11` を渡しても現行 Indexer の 128K Final Selection Recall は `0.527`（16K の `0.884` から急落）に留まり、さらに L7/L11 双方を Oracle 化しても **L27（AMR `0.239〜0.307`）と L31（`0.418〜0.478`）はほぼ無変化**であるため、L7/L11 単独改修だけでは 8 層 Oracle（`+0.0463` / `+0.0225`）へ届かない。

### 4.15 Mode E + L11 限定 Follower Re-ranking 実装・128K 品質／CUDA Graph Decode 速度検証および Indexer 限定 RoPE 長文外挿 CPU 設計（完了・2026-12-13）

- **実装と検証範囲**:
  - Mode E (`StaticFusedSparseBackend`) を維持しつつ、**L11 のみ**自身の Indexer Key Cache (`+1` 層) を保持し、L7 の Candidate Pool `C_7` 内を Triton 融合カーネル (`_fused_rerank_pool_and_pack_decode_kernel` / `fused_follower_rerank_select_expand`) で再スコアして L11 独自の Final Top-K を決定する 100% 静的形状・CUDA Graph 互換パスを実装 (`src/hhsa/kernels/triton_fused_selection.py`, `src/hhsa/cache/static_candidate_cache.py`, `src/hhsa/cache/hybrid_static_graph.py`, `tests/test_l11_follower_rerank.py` 2/2 passed)。
  - Modal 実行:
    - Run 1 (`s3_eval_l11_rerank_128k_20261213T084941Z`): `torch.inference_mode()` 由来の `restore_shared_prefill_state` in-place 例外で失敗 (`143.69s`, Function **\$0.1428 USD**)。`torch.no_grad()` へ修正。
    - Run 2 (`s3_eval_l11_rerank_128k_20261213T085708Z`): A100-80GB、`timeout_s=215` (subprocess 155s 上限) で Book 1–2 (`pg19_validation_004`, `pg19_validation_006`) の全 5 アーム品質評価と **128K Full-Model CUDA Graph Decode 速度比較全 6 構成**を完了して永続保存 (`container_wall_s=165.56s`, Function **\$0.1646 USD**)。
    - 本タスク合計 Function **\$0.3074 USD**（付随費約 10% 込み推定 **~\$0.338 USD** <= 上限 `\$0.40 USD`、累積推定 **~\$17.39 USD** <= 上限 `\$17.50 USD`）。残予算保護のため 3 回目再実行は行わず、`001`/`002` 2 冊および単体 CUDA-event micro-cost 分解は未計測のまま記録。
- **128K 品質比較（未使用 PG-19 `dev` 2 冊 `004`/`006`、既存 Mode E g4 基準と比較）**:

| Checkpoint / 構成 (`004`/`006` 2 冊, 128K) | K2048 ΔNLL (vs g4) | K2048 All AMR / L11 AMR | K2048 L11 FinalSelRec | K4096 ΔNLL (vs g4) | K4096 All AMR / L11 AMR | K4096 L11 FinalSelRec |
| --- | --- | --- | --- | --- | --- | --- |
| `base_4k` Mode E g4 (参考: `s2_ablation_unseen_128k_base_4k.json`) | `+0.0289` (`+0.0957`/`-0.0379`) | `0.4103` / `0.3586` | `0.0861` | `+0.0154` (`+0.0842`/`-0.0533`) | `0.4809` / `0.4186` | `0.1014` |
| `arm3_stage0` Mode E g4 (`004`/`006` ΔNLL; 4 冊 AMR は 4.16 参照) | `+0.0360` (`+0.1095`/`-0.0375`) | (4 冊: `0.4159` / `0.3099`) | (4 冊: `0.0941`) | `+0.0177` (`+0.0811`/`-0.0457`) | (4 冊: `0.4899` / `0.3887`) | (4 冊: `0.1134`) |
| `arm3_stage0` **+ L11 Re-rank** | **`+0.0291`** (`-0.0069`) | **`0.4320`** / **`0.4584`** | **`0.2160`** | **`+0.0066`** (`-0.0111`) | **`0.5069`** / **`0.5557`** | **`0.2763`** |
| `arm3_stage0` L11 Oracle-in-`C_7` (上限参考) | `+0.0191` | `0.4322` / `0.4697` | `0.2309` | `+0.0033` | `0.5094` / `0.5726` | `0.3122` |
| `arm6e_stage1` Mode E g4 (基準) | `+0.0353` (`+0.1110`/`-0.0404`) | `0.4156` / `0.3547` | `0.0886` | **`+0.0018`** (`+0.0649`/`-0.0614`) | `0.4923` / `0.4304` | `0.1037` |
| `arm6e_stage1` **+ L11 Re-rank** | **`+0.0326`** (`-0.0027`) | **`0.4333`** / **`0.4598`** (`+0.105`) | **`0.2184`** (`2.47x`) | `+0.0031` (`+0.0013`) | **`0.5103`** / **`0.5596`** (`+0.129`) | **`0.2790`** (`2.69x`) |

- **128K Full-Model CUDA Graph Decode 速度・追加メモリ（A100-80GB、`graph=True`、`std <= 0.006 ms/tok`）**:
  - **K2048/C8192**: `mode_e_g4` = **`18.350 ms/tok`** (`54.50 tok/s`) / **`mode_e_l11_rerank` = `18.559 ms/tok`** (`53.88 tok/s`, **`+0.209 ms/tok` / `+1.14%`**) / `mode_e_5leader` = `18.618 ms/tok` (`53.71 tok/s`, `+0.268 ms/tok` / `+1.46%`)。
  - **K4096/C16384**: `mode_e_g4` = **`21.153 ms/tok`** (`47.27 tok/s`) / **`mode_e_l11_rerank` = `21.425 ms/tok`** (`46.67 tok/s`, **`+0.272 ms/tok` / `+1.29%`**) / `mode_e_5leader` = `21.488 ms/tok` (`46.54 tok/s`, `+0.335 ms/tok` / `+1.58%`)。
  - **L11 追加メモリコスト ($L=131,072$)**: Indexer Key Cache (`N_blk=32,768`, `H_k=1`, `d=128`, BF16) = **`+8.00 MiB`** (`32.00 -> 40.00 MiB`; 5-Leader と同一、モデル本体 8 層 Full-Attention KV Cache `4,096 MiB` の **`+0.195%`**)。静的ワークスペース (`token_slots` + `rerank_packed`) は **`< 0.05 MiB`**。
  - **重要結論**: 既存の学習済み L11 Indexer 重みをそのまま使うだけで、`C_7` 内の **L11 Oracle-in-Pool 質量の 97.0〜97.6%**、**Final Selection Recall の 88.5〜93.5%** をすでに回収できており、Decode オーバーヘッドはわずか **`+1.14%〜+1.29%` (`+0.21〜+0.27 ms/tok`)** に収まる（5-Leader より `0.06 ms/tok` 高速）。
- **Indexer 限定 RoPE スケーリング・長文外挿 CPU 設計**: `docs/indexer_rope_length_extrapolation_design.md` を作成。相対距離 ($\Delta p$)・候補数/競合希釈 ($N_{\text{blk}}$)・選択率 ($K/L$) の 3 軸分離診断プロトコルと、YaRN/NTK 非前提の 7 候補比較（位置距離クランプ/対数圧縮、partial RoPE/NoPE、2-Head RoPE + 2-Head NoPE ハイブリッド、32K/64K 低選択率 Ranking 蒸留など）を整理済み。

### 4.16 L11 Re-ranking 4 冊確定・同一 Hidden State 長文外挿 3 軸診断および L11 単体 micro-cost 計測（完了・2026-12-13）

- **実行実績**: `s3_eval_l11_rerank_001_002_and_3axis_20261213T094615Z`（A100-80GB、`status=ok`、`container_wall_s = 146.05s`、Function **\$0.1452 USD**、付随費約 10% 込み推定 **~\$0.160 USD** <= 追加上限 `\$0.65 USD`、累積推定 **~\$17.55 USD** <= 累積上限 `\$18.50 USD`）。
- **保存済み JSON 照合結果（`base_4k` vs `arm3_stage0` 基準値の訂正）**:
  - `s2_ablation_unseen_128k_base_4k.json` は `base_4k`（`004`/`006` K2048 ΔNLL `+0.0289`, All AMR `0.4103`, L11 AMR `0.3586`）であり、`arm3_stage0` の 4 冊基準は `s2_ablation_L131072.json`（K2048 ΔNLL `+0.1042`, All AMR `0.4159`, L11 AMR `0.3099`, FinalSelRec `0.0941`; K4096 ΔNLL `+0.0818`, All AMR `0.4899`, L11 AMR `0.3887`, FinalSelRec `0.1134`）。4.15 表を訂正済み。
- **128K 4 冊平均（`001`/`002`/`004`/`006` 確定値）**:

| Checkpoint / 構成（128K 4 冊平均） | K2048 4 冊 ΔNLL (`001/002` / `004/006`) | K2048 All AMR / L11 AMR | K2048 L11 FinalSelRec | K4096 4 冊 ΔNLL (`001/002` / `004/006`) | K4096 All AMR / L11 AMR | K4096 L11 FinalSelRec |
| --- | --- | --- | --- | --- | --- | --- |
| `arm3_stage0` Mode E g4 (基準) | `+0.1042` (`+0.1725` / `+0.0360`) | `0.4159` / `0.3099` | `0.0941` | `+0.0818` (`+0.1459` / `+0.0177`) | `0.4899` / `0.3887` | `0.1134` |
| `arm3_stage0` **+ L11 Re-rank** | `+0.1020` (`+0.1748` / `+0.0291`) | `0.4371` / `0.4282` | `0.2183` (`2.32x`) | **`+0.0297`** (`+0.0527` / `+0.0066`) | `0.5154` / `0.5453` | `0.2747` (`2.42x`) |
| `arm3_stage0` L11 Oracle-in-`C_7` (参考) | `+0.0883` (`+0.1575` / `+0.0191`) | `0.4387` / `0.4431` | `0.2428` | `+0.0271` (`+0.0508` / `+0.0033`) | `0.5185` / `0.5660` | `0.3259` |
| `arm6e_stage1` Mode E g4 (基準) | `+0.1139` (`+0.1924` / `+0.0353`) | `0.4162` / — | — | `+0.0723` (`+0.1429` / `+0.0018`) | `0.4934` / — | — |
| `arm6e_stage1` **+ L11 Re-rank** | **`+0.0879`** (`+0.1432` / `+0.0326`) | **`0.4390`** / **`0.4318`** | **`0.2213`** | `+0.0321` (`+0.0612` / `+0.0031`) | **`0.5178`** / **`0.5480`** | **`0.2765`** |
| `oracle_8l_blk4` (8 層上限参考) | `+0.0463` | `0.6416` | `1.0000` | `+0.0225` | `0.7286` | `1.0000` |

- **同一 Hidden State 3 軸長文外挿診断（`L7, L11, L15, L27`、2 冊 × 4 step = 8 クエリ、128K、`arm3_stage0`）**:
  1. **軸 A（相対位置距離 $\Delta p$、$N_{\text{blk}}=2048$・選択率 6.25% 固定）が最大劣化要因**: `[0, 8K)` で `Rec=0.5532 / AMR/Oracle=0.835 / Rel-L2=0.2028` だった精度が、`[32K, 40K)` で `Rec=0.3706 / 0.540 / Rel-L2=0.4577`、`[96K, 104K)` で `0.3591 / 0.516 / 0.4232`、`[120K, 128K)` で `0.3481 / 0.587 / 0.4338` へ急落。フル 128K K2048 の距離バケット別 Recall も `[0,8K): 0.409` → `[8K,32K): 0.221` → `[32K,64K): 0.217` → `[64K,128K]: 0.117`。なお **ReLU ゼロ化率は `0.0000〜0.0005`** であり、負値クリップ崩壊ではなく OOD 位相による順位歪みが主因。
  2. **L7 特有の RoPE 距離外挿崩壊を Zero-Shot クランプで直接実証**: フル 128K で相対距離を $\Delta p \le 8{,}192$ にクランプ（Zero-Shot）すると、**L7 のみ** K2048 で `Rec: 0.117 → 0.267`（**2.28×**）、`Rel-L2: 0.385 → 0.272`（**-29.4%**）、K4096 で `Rec: 0.153 → 0.297`（**1.94×**）、`Rel-L2: 0.326 → 0.214`（**-34.4%**）へ劇的に改善。逆に L11/L15/L27 はハードクランプで悪化（L11 K2048 `Rec 0.460 → 0.319`）。
  3. **軸 B（候補数 $N_{\text{blk}}$、選択率 6.25%・128K スパン固定）は Recall へほぼ無影響**: $N_{\text{blk}} = 2048 \to 32768$（16×）で Selection Recall は `0.3652 → 0.3646 → 0.3657 → 0.3654 → 0.3661` と完全フラット。
  4. **軸 C（選択率 $K/L$、フル 128K 固定）は単調な第 2 要因**: `1.56% (K2048) → 3.12% (K4096) → 6.25% (K8192) → 12.5% → 25.0%` で `Rec = 0.2967 → 0.3189 → 0.3661 → 0.4372 → 0.5401`、`Rel-L2 = 0.2863 → 0.2353 → 0.1886 → 0.1289 → 0.0800`。
- **L11 単体 CUDA-event micro-cost（A100-80GB, $L=131,072$, median）**:
  - Indexer Key Cache 増分: **`+8.007 MiB`** (`32.028 → 40.035 MiB`)、CandidateBuffer 増分: `24 KiB` (K2048) / `48 KiB` (K4096)。
  - 非融合個別時間: Candidate Gather **`0.024 ms`**、Re-score **`0.141 ms`**、Top-K＋Expand **`0.071 ms`** (K2048) / **`0.075 ms`** (K4096)。
  - 融合 Triton Gather+Re-score+Pack: **`0.039 ms`**（非融合 `0.165 ms` 比 **4.2× 高速**）。本番 `fused_l11_rerank_select_expand` E2E は **`0.171 ms`** (K2048) / **`0.173 ms`** (K4096) で、Full 5-Leader 走査（**`0.312 ms`**）より **`0.141 ms` 高速**。

### 4.17 L7 限定 Zero-Shot 相対距離クランプ＋L11 Re-ranking 実装・4 冊評価および原因分析（完了・2026-12-13）

- **実装と数学的等価性検証**:
  - `StaticIndexerKVCache` に `unrot_layers=(7,)`（Post-Pool・Post-Norm・Pre-RoPE ブロック鍵 $\tilde{k}[b]$ を L7 限定保持）を追加し、`triton_fused_selection.py` に CUDA-Graph 対応の `_fused_score_rel_clamp_and_pack_decode_kernel` を実装。近傍ブロック ($p_q - b \cdot r \le D_{\max}$) は $\langle R(p_q)\tilde{q}, R(b \cdot r)\tilde{k}[b]\rangle$、遠方ブロック ($p_q - b \cdot r > D_{\max}$) は $\langle R(D_{\max})\tilde{q}, \tilde{k}[b]\rangle \equiv \langle R(p_q)\tilde{q}, R(p_q - D_{\max})\tilde{k}[b]\rangle$ を 1 ブロック 1 キャッシュ読み出しで計算（絶対 Position ID クランプではなく厳密な相対距離クランプであり、Backbone および L7 以外の Indexer RoPE は一切未変更）。
  - CPU ユニットテスト `tests/test_l7_rel_dist_clamp.py`（`4 passed`）および A100 128K GPU 監査で先行 3 軸診断の FP32 参照式との一致を確認（`clamp8k`: Top-C 重複 `99.90%` / Top-K 重複 `99.80%`、`clamp16k`: Top-C `99.95%` / Top-K `100.00%`；Dense パリティ差 `0.000036`）。
- **実行実績とコスト**:
  - 本評価: `s3_eval_l7_clamp_128k_20261213T100613Z`（Function `\$0.2255` / 付随費込み推定 `~\$0.248`、`004` 8/8＋全 6 構成 CUDA Graph 速度＋`006` 5/8）。
  - 補完評価: `s3_eval_l7_clamp_128k_resume_20261213T102303Z`（`status=ok`, `container_wall_s=157.82s`, Function **\$0.1569 USD** / 付随費約 10% 込み推定 **~\$0.173 USD** <= 追加上限 `\$0.25 USD`、累積推定 **~\$17.97 USD** <= 累積上限 `\$18.50 USD`、`001` 8/8＋`002` 8/8 完走、`006` 残 3 アーム手前で wall guard 正常終了）。これにより **`arm3_stage0` 全条件および `arm6e_stage1 clamp8k K2048` の 4 冊平均が確定**。
- **128K 4 冊品質比較（`001`/`002`/`004`/`006`、L11 Re-ranking 併用）**:

| 構成（L11 Re-rank 併用） | K/C | 4 冊 ΔNLL (`001` / `002` / `004` / `006`) | Dense L1 誤差 | All AMR | L7 CandRec | L11 FinSelRec |
| --- | --- | --- | --- | --- | --- | --- |
| `arm3_stage0` `none` | K2048/C8192 | `+0.1020` (`+0.1461` / `+0.2034` / `+0.1142` / `-0.0559`) | `0.2576` | `0.4371` | `0.3076` | `0.2183` |
| `arm3_stage0` **`clamp8k`** | K2048/C8192 | **`+0.0735`** (`+0.0038` / `+0.2153` / `+0.1143` / `-0.0396`) | **`0.2415`** | `0.4669` | **`0.5739`** (`1.87x`) | **`0.3746`** (`1.72x`) |
| `arm3_stage0` `clamp16k` | K2048/C8192 | `+0.1107` (`+0.1399` / `+0.1968` / `+0.1241` / `-0.0181`) | `0.2455` | `0.4689` | `0.5646` (`1.84x`) | `0.3595` (`1.65x`) |
| `arm3_stage0` `none` | K4096/C16384 | **`+0.0297`** (`-0.0808` / `+0.1863` / `+0.0592` / `-0.0459`) | `0.2075` | `0.5154` | `0.4038` | `0.2747` |
| `arm3_stage0` **`clamp8k`** | K4096/C16384 | `+0.0567` (`+0.0198` / `+0.1841` / `+0.0654` / `-0.0427`) | **`0.1921`** | **`0.5474`** | **`0.6332`** (`1.57x`) | **`0.4057`** (`1.48x`) |
| `arm3_stage0` `clamp16k` | K4096/C16384 | `+0.0544` (`+0.0098` / `+0.1858` / `+0.0611` / `-0.0393`) | **`0.1902`** | `0.5473` | `0.6292` (`1.56x`) | `0.3996` (`1.45x`) |
| `arm6e_stage1` `none` | K2048/C8192 | `+0.0879` (`+0.0930` / `+0.1933` / `+0.0997` / `-0.0345`) | — | `0.4390` | `0.3136` | `0.2213` |
| `arm6e_stage1` **`clamp8k`** | K2048/C8192 | **`+0.0769`** (`+0.0010` / `+0.2345` / `+0.1111` / `-0.0390`) | — | **`0.4685`** | **`0.5835`** (`1.86x`) | **`0.3778`** (`1.71x`) |

- **書籍別・トークン別 NLL 差分および層別ボトルネック原因分析**:
  1. **K2048 では `clamp8k` が 4 冊 ΔNLL の過去最良を更新 (`+0.1020 → +0.0735`, -27.9%)**: 特に `001` では `+0.1461 → +0.0038`（`arm6e` は `+0.0930 → +0.0010`）へ劇的改善し、トークン別でも Tok#25 (`-2.589`), Tok#16 (`-1.329`), Tok#24 (`-0.702`) の大幅エラーが解消。`clamp8k` は `clamp16k`（`+0.1107`）を明確に上回る。
  2. **K4096 で符号付き ΔNLL が `+0.0297 → +0.0567` に見える主因は `001` の 2 トークンにおける `none` 側の偶然負バイアス**: `none` は `001` で Tok#28 (`none-dense = -1.860`)・Tok#15 (`-1.324`) により偶然 Dense を大きく下回っていた（`001` ΔNLL `-0.0808`）。`clamp8k` により L7/L11 が修正され Dense 忠実度（`mean |NLL - Dense|`）は **`0.2075 → 0.1921`**（`001` 単体は **`0.168 → 0.091`** と半減）へ明確に改善した一方、この偶然負バイアスが解消された結果として符号付き ΔNLL のみ上昇した。
  3. **`002` (`+0.215` / `+0.184`) と `004` (`+0.114` / `+0.065`) で ΔNLL が残る主因は深層 `L27`・`L23` の残存ギャップ**: L7/L11 修正後の 4 冊平均 AMR と Oracle 差は `L7` (`0.5505`, gap `0.197`)・`L11` (`0.5547`, gap `0.193`) が `L3/L15` 水準へ回復した一方、最大ボトルネックは **`L27`（K2048 AMR `0.2393`, Oracle gap `0.2322`; K4096 `0.3061`, gap `0.2796`）** と **`L23`（Follower of L15, K2048 AMR `0.3760`, gap `0.2176`, 特に `002` で `0.2658`）** へ完全に移行。`002` の Tok#9（`none-dense = +1.906`、1 トークンだけで書籍 ΔNLL の約 1/3）も L7/L11 修正では解消されない。
- **128K Full-Model CUDA Graph Decode 速度・追加キャッシュ容量**:
  - K2048: `none 18.638` → `l7clamp8k 18.701 (+0.063 ms/tok, +0.34%)` / `l7clamp16k 18.689 (+0.051 ms/tok, +0.27%)`。
  - K4096: `none 21.497` → `l7clamp8k 21.556 (+0.059 ms/tok, +0.27%)` / `l7clamp16k 21.563 (+0.066 ms/tok, +0.31%)`。
  - 追加キャッシュ容量: $L=131,072$ で **`+8,388,864 bytes` (`+8.0002 MiB`)** vs `l11_rerank_none`（`40.0020 → 48.0022 MiB`）。

### 4.18 L23 Re-ranking・L27 局所 Oracle 介入診断および L31 波及分析（完了・2026-12-13）

- **実行実績とコスト**:
  - 実行 ID: `s3_diag_l23_l27_128k_20261213T123456Z`（`status=ok`, `container_wall_s=164.609s`, `32/32` レコード完走 = 16 アーム × PG-19 dev `002`/`004`、`arm3_stage0`, `L=131,072`）。
  - Function 実績費用: **\$0.1636 USD**（付随費約 10% 込み推定 **~\$0.180 USD** ≤ 追加上限 `\$0.30 USD`、累積推定 **~\$18.15 USD** ≤ 累積上限 `\$18.50 USD`、台帳累積 **\$17.33 USD**）。
- **128K 2 冊平均（`002` / `004`）診断結果**:

| バジェット（基準） | アーム | `002` / `004` ΔNLL | 2 冊 ΔNLL (`vs Base`) | L1 誤差 | Exact KL | Top-1 一致 | L23 AMR (`FRec`) | L27 AMR (`CRec`/`FRec`) | L31 AMR (`CRec`/`FRec`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **K2048** (`L7c8k+L11r`) | `base` | `+0.2153` / `+0.1143` | `+0.1648` (`+0.0000`) | `0.2969` | `0.0992` | `0.859` | `0.3310` (`0.2874`) | `0.2090` (`0.4276`/`0.2642`) | `0.4202` (`0.5132`/`0.3097`) |
| K2048 | **`l23_rerank`** | `+0.2145` / `+0.0889` | **`+0.1517`** (**`-0.0131`**) | `0.2911` | `0.0880` | `0.875` | **`0.3937`** (`0.4007`) | `0.2109` (`0.4293`/`0.2659`) | `0.4200` (`0.5100`/`0.3092`) |
| K2048 | `l23_oracle_in_pool` | `+0.1937` / `+0.0910` | `+0.1424` (`-0.0224`) | `0.2798` | `0.0829` | `0.891` | `0.4479` (`0.5577`) | `0.2145` (`0.4352`/`0.2691`) | `0.4212` (`0.5137`/`0.3094`) |
| K2048 | `l27_pool_oracle` | `+0.2060` / `+0.1063` | `+0.1561` (`-0.0086`) | `0.2669` | `0.0796` | `0.875` | `0.3310` (`0.2874`) | `0.2666` (`1.0000`/`0.3713`) | `0.4590` (`0.8520`/`0.4188`) |
| K2048 | `l27_final_oracle` | `+0.1735` / `+0.1015` | `+0.1375` (`-0.0272`) | `0.2383` | `0.0752` | `0.875` | `0.3310` (`0.2874`) | `0.2860` (`0.4276`/`0.4276`) | `0.4723` (`0.5095`/`0.4496`) |
| K2048 | **`l27_full_oracle`** | `+0.1109` / `+0.0972` | **`+0.1041`** (**`-0.0607`**) | `0.2245` | `0.0589` | `0.891` | `0.3310` (`0.2874`) | `0.4349` (`1.0000`/`1.0000`) | **`0.4912`** (`0.8530`/`0.5130`) |
| K2048 | `l23_rerank_l27_final_oracle` | `+0.1614` / `+0.0802` | `+0.1208` (`-0.0440`) | `0.2366` | `0.0654` | **`0.906`** | `0.3937` (`0.4007`) | `0.2887` (`0.4293`/`0.4293`) | `0.4697` (`0.5095`/`0.4499`) |
| K2048 | `l23_oracle_l27_full_oracle` | `+0.0796` / `+0.0800` | **`+0.0798`** (**`-0.0850`**) | **`0.2095`** | **`0.0495`** | `0.891` | `0.4479` (`0.5577`) | `0.4400` (`1.0000`/`1.0000`) | `0.4956` (`0.8574`/`0.5205`) |
| **K4096** (`NoC+L11r`) | `base` | `+0.1863` / `+0.0592` | `+0.1228` (`+0.0000`) | `0.2356` | `0.0630` | `0.906` | `0.4143` (`0.3166`) | `0.2693` (`0.4869`/`0.2787`) | `0.4731` (`0.5503`/`0.3203`) |
| K4096 | **`l23_rerank`** | `+0.1720` / `+0.0306` | **`+0.1013`** (**`-0.0215`**) | `0.2255` | `0.0584` | `0.906` | **`0.4831`** (`0.4268`) | `0.2688` (`0.4879`/`0.2787`) | `0.4718` (`0.5483`/`0.3182`) |
| K4096 | `l23_oracle_in_pool` | `+0.1441` / `+0.0397` | `+0.0919` (`-0.0309`) | `0.2226` | `0.0546` | **`0.938`** | `0.5584` (`0.6317`) | `0.2741` (`0.4896`/`0.2809`) | `0.4726` (`0.5499`/`0.3185`) |
| K4096 | `l27_pool_oracle` | `+0.1553` / `+0.0571` | `+0.1062` (`-0.0166`) | `0.1948` | `0.0476` | `0.922` | `0.4143` (`0.3166`) | `0.3334` (`1.0000`/`0.3798`) | `0.5181` (`0.8976`/`0.4206`) |
| K4096 | `l27_final_oracle` | `+0.1603` / `+0.0417` | `+0.1010` (`-0.0217`) | `0.1837` | `0.0421` | `0.922` | `0.4143` (`0.3166`) | `0.3852` (`0.4869`/`0.4869`) | `0.5425` (`0.5506`/`0.4774`) |
| K4096 | **`l27_full_oracle`** | `+0.1051` / `+0.0436` | **`+0.0744`** (**`-0.0484`**) | `0.1611` | `0.0341` | `0.922` | `0.4143` (`0.3166`) | `0.5558` (`1.0000`/`1.0000`) | **`0.5790`** (`0.8974`/`0.5596`) |
| K4096 | `l23_rerank_l27_final_oracle` | `+0.1332` / `+0.0241` | `+0.0787` (`-0.0441`) | `0.1660` | `0.0399` | `0.922` | `0.4831` (`0.4268`) | `0.3859` (`0.4879`/`0.4879`) | `0.5414` (`0.5500`/`0.4761`) |
| K4096 | `l23_oracle_l27_full_oracle` | `+0.0597` / `+0.0257` | **`+0.0427`** (**`-0.0801`**) | **`0.1382`** | **`0.0296`** | `0.922` | `0.5584` (`0.6317`) | `0.5592` (`1.0000`/`1.0000`) | `0.5812` (`0.9024`/`0.5643`) |

- **確定した重要知見**:
  1. **L23 実運用 Re-ranking は Zero-Shot で即効性が高い**: `l23_rerank` 単独（+8 MiB・約 +0.17 ms/tok、追加学習ゼロ）で K2048 ΔNLL `-0.0131`（KL `0.0992 → 0.0880`, -11.3%）、K4096 ΔNLL `-0.0215`（KL `0.0630 → 0.0584`, -7.3%）を達成し、`C_15` 内 Oracle 上限（`-0.0224` / `-0.0309`）の **58%〜70%** を既存 `arm3_stage0` 重みだけで回収。特に `004` では実運用 `l23_rerank` が `l23_oracle_in_pool` を上回る（K2048 `+0.0889` vs `+0.0910`, K4096 `+0.0306` vs `+0.0397`）。
  2. **L27 は Pool 誤差と Final Selection 誤差が「相乗ボトルネック」**: `l27_pool_oracle` 単独（K2048 `-0.0086` / K4096 `-0.0166`）や `l27_final_oracle` 単独（`-0.0272` / `-0.0217`）よりも、`l27_full_oracle`（`-0.0607` / `-0.0484`）が両者の単純和（`-0.0358` / `-0.0383`）を大きく上回る。理由は L27 Indexer が 128K で Pool 選出（`CRec 0.428 / 0.487`）と Pool 内順位付け（Pool Oracle 下でも `FRec 0.371 / 0.380`）の双方で劣化しているため。
  3. **L27 介入は Follower である L31 を強く引き上げる（高整合共有）**: `l27_pool_oracle` で L31 `CRec` が `0.513 → 0.852` (K2048) / `0.550 → 0.898` (K4096) へ急上昇し、`l27_full_oracle` では L31 AMR が **`0.4202 → 0.4912` (+0.0710)** / **`0.4731 → 0.5790` (+0.1059)**、L31 `FRec` も `0.310 → 0.513` / `0.320 → 0.560` へ大幅改善。L27→L31 共有構造自体は極めて健全であり、L31 独立化や L31 Re-ranking より **L27 自体の選択精度改善** が最優先。
  4. **L23 と L27 の併用はほぼ完全に可算的（わずかに超可算的）**: `l23_rerank + l27_final_oracle` の ΔNLL 改善は K2048 `-0.0440`（単独和 `-0.0403`, 非加法的 `-0.0037`）・K4096 `-0.0441`（単独和 `-0.0432`, `-0.0009`）。`l23_oracle + l27_full_oracle` では K2048 ΔNLL が `+0.1648 → +0.0798`（**-51.6%**, KL 半減 `0.0992 → 0.0495`）、K4096 ΔNLL が `+0.1228 → +0.0427`（**-65.2%**, KL 半減 `0.0630 → 0.0296`）まで低下。

### 4.19 128K 局所最適化の区切り：L23 Re-ranking 4 冊確定・速度・L27 クランプ棄却および K 予算別暫定最良構成（完了・2026-12-13）

- **実行実績とコスト**:
  - 実行 ID: `s3_eval_l23_final_and_l27_clamp_128k_20261213T130744Z`（`container_wall_s=225.085s`, Function **\$0.2237 USD** / 付随費 10% 込み推定 **~\$0.246 USD** ≤ 追加上限 `\$0.35 USD`、累積推定 **~\$18.40 USD** ≤ 累積上限 `\$18.50 USD`、台帳累積 **\$17.56 USD**）。
  - 優先順（P1: `001`/`006` 4 冊補完 → P2: CUDA Graph 速度 → P3: `002` L27 クランプ 4 アーム）の全 12 レコード＋速度 2 構成を完走・永続化（`004` L27 クランプ手前で 210s サブプロセス制限終了）。
- **4 冊確定結果（`001`/`002`/`004`/`006`, `arm3_stage0`, `L=131,072`）**:

| バジェット | 構成 | 4 冊 ΔNLL (`001`/`002`/`004`/`006`) | Dense L1 / Exact KL / Top-1 | L23 AMR (`FRec`) | CUDA Graph Decode | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| **K2048/C8192** | **`L7 Clamp8K + L11 Re-rank`** | **`+0.0734`** (`+0.0038`/`+0.2153`/`+0.1143`/`-0.0397`) | **`0.2415`** / **`0.0958`** / **`0.898`** | `0.3760` (`0.2986`) | **`18.701 ms/tok`** | **K2048 暫定最良（採用）** |
| K2048/C8192 | `L7 Clamp8K + L11+L23 Re-rank` | `+0.0942` (`+0.0939`/`+0.2145`/`+0.0889`/`-0.0203`) | `0.2572` / `0.1106` / `0.891` | `0.4260` (`0.3844`) | `18.922 ms/tok` (`+0.221 ms`) | `001` 悪化により不採用 |
| K4096/C16384 | `No Clamp + L11 Re-rank` | `+0.0297` (`-0.0808`/`+0.1863`/`+0.0592`/`-0.0459`) | `0.2075` / `0.0609` / `0.906` | `0.4658` (`0.3300`) | `21.497 ms/tok` | 従来基準 |
| **K4096/C16384** | **`No Clamp + L11+L23 Re-rank`** | **`+0.0268`** (`-0.0783`/`+0.1720`/`+0.0306`/`-0.0172`) | **`0.1961`** / **`0.0591`** / **`0.914`** | **`0.5248`** (`0.4133`) | **`21.754 ms/tok`** (`+0.257 ms`) | **K4096 暫定最良（dev 4 冊点推定値；正式非劣性は未確定）** |

- **L27 8K/16K ハードクランプの限定的 E2E 検証（`002`, 不採用確定）**:
  - `l23_rerank`（L27 クランプなし：`K2048 +0.2145`, `K4096 +0.1720`）に対し、L27 クランプは全条件で E2E ΔNLL・L1 誤差を悪化（K2048 `l27c8k +0.2259`, `l27c16k +0.2333`; K4096 `l27c8k +0.2009`, `l27c16k +0.2157`）。先行 3 軸診断と整合して **L27 Zero-Shot ハードクランプは棄却**。
- **128K 局所最適化の区切り宣言**:
  - 以上をもって `Qwen3.5-9B-Base` 128K 上の局所ヒューリスティック最適化を終了し、**K2048 暫定最良 = `arm3_stage0` + `L7 Clamp8K + L11 Re-rank`（4 冊 ΔNLL `+0.0734`, `18.701 ms/tok`）**、**K4096 暫定最良 = `arm3_stage0` + `No Clamp + L11+L23 Re-rank`（4 冊 ΔNLL `+0.0268`, `21.754 ms/tok`）** として凍結する。

## 5. 蒸留後の評価・速度検証計画（`dev` のみ、`sealed_test` 保留）

1. **K512 / K1024 / K2048 品質回復評価と Adaptive K/C 決定**:
   - `s2_long_quality_ablation.py`（`block_size=4` 統一・Sink 修正済み）を用い、32K / 64K / 128K の PG-19 `dev` および Recall Grid `dev_V` で `K=512 / 1024 / 2048` の Paired ΔNLL・AMR・Evidence Recall を比較し、各長さで目標品質を満たす最小 `K/C`（Adaptive K/C テーブル）を決定する。
2. **128K における Independent 8L vs Selective g4 の分離評価**:
   - 同一 128K PG-19 `dev` 上で、`arm0`（Independent 8L）と `arm1/arm3`（Selective g4）および Block-4 Oracle を比較し、長文蒸留後に **Indexer 選択誤差** と **Selective Sharing 劣化** がそれぞれどれだけ縮小したかを定量分離する。
3. **K 拡張後の Decode 実測速度評価**:
   - `s1_kivi_graph_long_128k.py`（Full-Model CUDA Graph + KIVI K8V4/K4V4）で、決定した Adaptive K（`K512 / K1024 / K2048`）の 32K / 64K / 128K Decode ms/tok と対 Dense 速度比を実測し、品質改善と高速化の両立を確認する。
