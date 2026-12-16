# Gate 8B-L4 (64K) 事前登録プロトコル — 2026-12-16

- 作成日: 2026-12-16（実行前）
- 対象: `Qwen/Qwen3.5-9B-Base` @ `68c46c4b...`、`arm3_stage0_L8192` indexer checkpoint
- 位置づけ: 16K (L2 合格)・32K (L3: K2048/K4096 strict fail、K8192 高予算 follow-up 合格) に続く段階的長文拡張。64K は 256K 本蒸留へ向けた次段 Gate 8B-L4 として事前登録する。

## 1. 仮説

**H-L4-64K**: PG-19 dev 9 books・64K コンテキストにおいて、Selective g4 BF16 HHSA（K8192/C32768、および比較対照として K4096/C16384）は、Dense Native BF16 に対して以下を満たす。
- 書籍単位 paired ΔNLL 平均 <= 0.03 nats/token
- 書籍単位 paired bootstrap 95% CI 上限 <= 0.03 nats/token
- custom needle/passkey 検索の絶対低下 <= 2.0 pp

K4096/K8192 の両方を同一プロトコルで評価し、stric 基準を満たす最小予算を記録する。

## 2. 事前登録した評価プロトコル（既存 formal gate と同一、変更なし）

- データ: PG-19 `dev` 9 books（`data/pg19_long_v1/dev.jsonl`; 9冊すべて 64K tokens 以上を確認済み）。
- NLL: 各 book の先頭 65,536 tokens を prompt、続く 32 tokens の平均 NLL。Dense と HHSA で同一 prompt/continuation。
- 検索: custom RULER-style needle/passkey 15 trials/長（5 depths × 3 repeats）。公式 RULER ではない。
- 対照: Dense Native BF16 vs HHSA Selective g4 BF16、`arm3_stage0_L8192`、K4096/C16384 と K8192/C32768。
- 検定: 書籍単位 paired bootstrap 95% CI（10,000 resamples）、paired t 95% CI、PPL 併記。
- 合否: 平均 ΔNLL <= 0.03 かつ bootstrap CI 上限 <= 0.03 かつ retrieval drop <= 2.0 pp、9 books/15 trials 完備、paired 入力 SHA 一致。
- 禁止: 閾値の事後変更、sealed test (`test.jsonl`) の使用、評価ベンチマークデータの学習利用。

## 3. 実行計画

- 新 preset `p8b_formal_gate_64k`: A100 80GB、timeout 1400s、`--lengths 65536 --budget-specs 4096:16384 8192:32768 --n-books 9 --nll-eval-tokens 32 --retrieval-trials 15 --max-new-tokens 24 --bootstrap-resamples 10000 --speed-gen-tokens 24 --speed-repeats 2 --max-wall-s 1250 --resume`。
- 想定: 約 800〜1200 秒、Function 推定 約 $0.80〜$1.20（64K prefill が 32K の約4倍）。`--resume` で途中再開可能。
- 結果は `runs/phase8_modal/p8b_formal_gate_64k/<run_id>/` に保存し、`STATUS.md` と completion plan に追記して commit & push する。
- 結果が不合格でも閾値は変更せず、64K の K 拡張や 64K 蒸留の必要性を記録する。

## 4. 64K Stage 蒸留 follow-up（2026-12-16 事前登録）

### 背景
- §3 の 64K Gate 評価（run `p8b_formal_gate_64k_20261215T224744Z`）で、8K 学習済み `arm3_stage0` は K4096 ΔNLL +0.092591、K8192 +0.044324 と不合格。64K 外挿には 64K stage 蒸留が必要と判断した。

### 実施内容（事前登録）
- `arm3_mix_gad_g4_recall` の Stage 3（64K、24 steps）を、既存 `arm3_32k_screen` の step 160（32K stage 完了）trainer_state から **同一構成・同一データ順・同一 loss（KL + Answer Mass + Decoy Margin）** で継続する。新規アーキテクチャ・loss の変更は行わない。
- 開始点: `/vol/runs/phase8_modal/s3_gad_9b_arm3_32k_screen/s3_gad_9b_arm3_32k_screen_20261212T094405Z/{trainer_state.pt,indexer.pt}`、indexer SHA-256 `2452f34f47a9169c56ec148554f5bacd9959867069fc5e5d81040fff45696a9a` を `--expect-checkpoint-sha256` で検証。
- データ: config の recall_train_files 全 8 ファイル（8K–64K en/ja）。`match_synthetic_to_stage: true` により 64K stage は 64K recall buckets を使用。general docs は既存 `/vol/data/prep_cache` を再利用。
- コマンド: `hhsa.training.gad_recall_distillation --config configs/gad_recall_distill_qwen35_9b.yaml --arm arm3_mix_gad_g4_recall --host qwen35-9b --model-root /vol/models --prep-cache-dir /vol/data/prep_cache --recall-train-file ...(8 files)... --resume .../trainer_state.pt --resume-indexer-checkpoint .../indexer.pt --expect-checkpoint-sha256 2452... --run-dir {out_dir} --max-tokens 4194304 --max-opt-steps 184 --save-every-steps 8 --seed 42`。
- A100 80GB、timeout 1100s。成功後、`stage3_L65536_indexer.pt` を保存し、**同一 64K Gate プロトコル**（9 PG-19 books、K4096/K8192、15 needle trials、strict 基準）で再評価する。
- 合否: 64K Gate の strict 基準（平均・CI 上限 <= 0.03、retrieval drop <= 2 pp）を満たせば Gate 8B-L4 合格。満たさなければ学習量・loss 設計の追加検討が必要として記録。

### 64K Stage 蒸留 実行結果（2026-12-16）

- 初回試行 3件は strict-resume 互換性不足で失敗（`restrict_kl_mode` 欠落、`max_tokens`、`stage_tokens`/`stage_fingerprints` の 3→4 stage 拡張）。後方互換正規化（既存stageの完全一致を維持しつつ tail stage 追加・horizon 拡張のみ許可）を実装して再実行。
  - 失敗 run: `s3_gad_9b_arm3_64k_stage_20261215T230728Z`（$0.050912）、`...230946Z`（$0.047822）、`...231209Z`（$0.052739）、`...231451Z`（$0.333088、cache build 272.6s の後 fingerprint mismatch）。
- **成功 run**: `s3_gad_9b_arm3_64k_stage_20261215T232257Z`（A100 80GB、ok、450.1s、$0.447390）。
  - 再開元: arm3 step 160（32K stage 完）、indexer SHA `2452f34f...` 一致。
  - step 161–184（Stage 3, L=65536, 24 steps、t_step 13.2s、VRAM 25.68 GiB、t_teach 5.0s）、step161のみ初回 63.5s（compile）。
  - 学習後: `tokens_seen=4,173,734`、`opt_steps=184`、`backbone_preserved=true`。
  - 保存: `stage3_L65536_indexer.pt` SHA-256 `22c27acd6b322241b1d09b78b156ac8473c2e179d37f2597c35c0c14bbae2177`、final `indexer.pt` SHA-256 `6c4e80d6a8efa2d33c81384b038b84eb7755d139a3bf02bddbda407ee2a16a34`。
  - 64K recall buckets cache を Volume に新規保存（key `ab9fb9c3072d...`、以降 hit）。
- 次: `stage3_L65536_indexer.pt` を arm3_stage0 と差し替えて、同一 64K Gate プロトコル（9 books, K4096/K8192, 15 trials, strict CI）で再評価する（preset `p8b_formal_gate_64k_stage3`）。

## 5. 64K L11/L23 Re-ranking follow-up（2026-12-16 事前登録）

### 背景
- 64K では stage0 K8192 +0.044324、stage3（24 steps）でも +0.043084 と厳しい。128K では L11/L23 follower re-ranking が大幅改善（K4096: +0.0818 → +0.0297、L23 追加で +0.0268）しており、64K でも同様の効果が期待できる。

### 実施内容（事前登録）
- `p8b_formal_gate` に `--rerank-followers 11 23` を追加し、64K で **stage3 checkpoint + L11/L23 re-ranking** を評価する。K4096/C16384 と K8192/C32768 の 2 アーム、9 PG-19 dev books、15 needle trials、strict 基準（平均・CI上限 <=0.03、retrieval drop <= 2 pp）は既存と同一。データ・閾値・sealed test 方針は変更しない。
- preset `p8b_formal_gate_64k_stage3_rerank`（A100 80GB、timeout 1400s、max_wall 1250s、想定 ~$0.75）。
- 結果: strict 合格なら Gate 8B-L4 を「L11/L23 re-ranking 付き 64K 構成」で合格として記録（re-ranking なしの primary 結果は不合格として併記）。不合格なら 64K の更なる学習・構造改善が必要として記録。

## 6. 64K High-Budget K/C Follow-up（2026-12-16 19:35 JST 事前登録）

### 背景
- 64K の現時点の最良は stage3 + K8192/C32768 の **ΔNLL +0.043084（CI [-0.026247, 0.146086]）**。K4096 は +0.096500、rerank は +0.047207 で改善せず。
- 予算拡大（選択トークン数増）だけで 64K 品質が回復するかを切り分ける。

### 事前登録内容
- チェックポイント: `stage3_L65536_indexer.pt`（SHA `22c27acd...`、前回 64K 評価と同一）。9 PG-19 dev books、15 needle trials、K/C は以下の 2 追加アーム、同時実行の Dense Native BF16 を対照。
  - `hhsa_g4_k16384_c65536`（token budget 16384 = 64K の 25%、C=65536 = 全候補）
  - `hhsa_g4_k32768_c65536`（token budget 32768 = 64K の 50%、C=65536 = 全候補）
- 合否基準: 既存 strict 基準から**変更なし**（平均 ΔNLL <= 0.03 かつ bootstrap 95% CI 上限 <= 0.03、identifiable retrieval drop <= 2.0 pp、9 books/15 trials 完備）。
- 目的: 予算拡大のみで strict 合格する最小 K/C を確認し、64K の品質上限と TPOT/VRAM コストを記録する。高予算アーム（25%/50% トークン選択）が合格した場合は、品質回復の存在証明・適応予算の目標値として記録し、Pareto 採用は別途判断する。不合格なら予算拡大では不十分であり、64K 学習/loss/curriculum の見直しが必要と結論する。
- preset `p8b_formal_gate_64k_stage3_highbudget`（A100 80GB、timeout 1400s、max_wall 1250s、想定 ~$0.75-0.90）。

### §6 実行結果（2026-12-16 20:00 JST 追記）
- run: `p8b_formal_gate_64k_stage3_highbudget_20261216T103938Z`（A100 80GB、ok、788.2s、$0.783402）。
- **K16384/C65536**: Dense NLL 2.087535、HHSA 2.077856、**ΔNLL -0.009679**、bootstrap 95% CI **[-0.028610, 0.011257]**、t CI [-0.034933, 0.015575]、Needle 15/15（drop 0）→ **strict 合格**。
- **K32768/C65536**: HHSA 2.083911、**ΔNLL -0.003624**、bootstrap 95% CI **[-0.013528, 0.007214]**、t CI [-0.016700, 0.009451]、Needle 15/15 → **strict 合格**。
- 速度: Dense prefill 6492.5ms / TPOT 19.35ms/tok / peak 27,837 MiB、K16384 6397.2ms / 38.42ms / 27,872 MiB、K32768 6578.3ms / 60.77ms / 27,891 MiB（KV live 2099 MiB）。
- **64K Gate 8B-L4 は高予算 K16384/C65536（25% トークン選択）または K32768/C65536（50%）で strict 合格**。低予算 K4096/K8192 の不合格結果は保全。高予算は品質合格だが TPOT が Dense の約2.0x/3.1x で Pareto ではない。
- **次**: K と C の寄与を切り分ける（K8192/C65536 と K12288/C65536）。C=32768→65536 の拡大が効いた可能性があり、より低 K で合格できるかを確認する。

## 7. 64K K/C 分離 Follow-up（2026-12-16 20:05 JST 事前登録）

### 背景
- 64K の結果: K4096/C16384 +0.0965、K8192/C32768 **+0.043084（不合格）**、K16384/C65536 **-0.009679（合格）**、K32768/C65536 **-0.003624（合格）**。不合格→合格で K（8192→16384）と C（32768→65536 = 全候補プール）の両方が変化しており、どちらが品質回復の主因か未分離。

### 事前登録内容
- チェックポイント・データ・検定・閾値は §6 から**変更なし**: `stage3_L65536_indexer.pt`、9 PG-19 dev books、15 needle trials、平均 ΔNLL <=0.03 かつ bootstrap 95% CI 上限 <=0.03、retrieval drop <=2.0 pp。
- 追加 2 アーム（同時実行の Dense Native BF16 を対照）:
  - `hhsa_g4_k8192_c65536`（K は不合格時と同一 8192、C のみ全候補 65536 に拡大）
  - `hhsa_g4_k12288_c65536`（中間 K 12288 = 18.75%、C 全候補）
- 目的: (a) C 拡大のみで K8192 が合格するか（decode コスト最小の合格構成）、(b) 合格に必要な最小 K を特定する。K8192/C65536 が合格すれば TPOT は K16384 より低く、64K の実用構成に近づく。不合格なら K 拡大が主因と判断する。
- preset `p8b_formal_gate_64k_stage3_kc_isolate`（A100 80GB、timeout 1400s、max_wall 1250s、想定 ~$0.75-0.85）。

### §7 実行結果（2026-12-16 20:15 JST 追記）
- run: `p8b_formal_gate_64k_stage3_kc_isolate_20261216T105904Z`（A100 80GB、ok、759.6s、$0.754921）。

| arm | Dense NLL | HHSA NLL | ΔNLL mean | bootstrap 95% CI | Needle | 判定 |
|---|---:|---:|---:|---|---|---|
| K8192/C65536 | 2.087564 | 2.130648 | **+0.043084** | [-0.026247, 0.146086] | 15/15 | **FAIL** |
| K12288/C65536 | 2.087564 | 2.119704 | **+0.032140** | [-0.025383, 0.113251] | 15/15 | **FAIL** |

- **K8192/C65536 は K8192/C32768（+0.043084、mean NLL 2.130648）と数値完全一致**。K8192 では C を全候補に拡大しても選択結果・品質は不変であり、**C 拡大は主因ではない**。
- **K12288（18.75%）は平均 +0.032140 と 0.03 をわずかに超え、strict 不合格**。K16384（25%）で **-0.009679** へ急改善し合格。**合格に必要な K は 12288 超〜16384 以下**。
- 書籍別内訳: 低 K の平均悪化は主に 1 冊（`pg19_validation_001_bfb98bc955`、Canterbury Tales）の大劣化（K8192 +0.4159、K12288 +0.3183、K16384 -0.0261）に起因し、K16384 で解消。他書籍は概ね ±0.05 以内。特定書籍の長距離依存/反復構造が K 閾値を決めている可能性があり、書籍・層別適応 K の研究候補。
- 速度: Dense prefill 6680.8ms / TPOT 19.38ms/tok、K8192 6646.6ms / 27.23ms、K12288 6647.0ms / 32.90ms。
- **結論**: 64K Gate 8B-L4 の合格は K16384/C65536（25% トークン）以上で達成。C 拡大単独では不十分。TPOT は K8192 で 1.41x、K16384 で 1.98x（いずれも 1.0x 超 = Dense より遅い）。

## 8. 64K 最小合格 K 確認（K14336/C65536、2026-12-16 20:20 JST 事前登録）

### 背景
- §7 で K12288/C65536 = +0.032140（不合格）、K16384/C65536 = -0.009679（合格）。合格閾値は (12288, 16384]。

### 事前登録内容
- 追加 1 アーム `hhsa_g4_k14336_c65536`（K=22%、C 全候補）＋同時実行 Dense 対照。stage3 checkpoint、9 PG-19 dev books、15 needle trials、strict 基準（平均・CI上限 <=0.03、retrieval drop <=2 pp）は §6 から変更なし。
- 目的: 合格閾値を (12288, 16384] からさらに絞り、最小合格 K と TPOT を確認する。K14336 が不合格なら閾値は (14336, 16384]。
- preset `p8b_formal_gate_64k_stage3_k14336`（A100 80GB、timeout 1100s、max_wall 950s、想定 ~$0.50-0.60）。

### §8 実行結果（2026-12-16 20:35 JST 追記）
- run: `p8b_formal_gate_64k_stage3_k14336_20261216T111500Z`（A100 80GB、ok、585.5s、$0.581881）。
- **K14336/C65536**: Dense NLL 2.087535、HHSA 2.119343、**ΔNLL +0.031807**、bootstrap 95% CI **[-0.020176, 0.108354]**、t CI [-0.052458, 0.116073]、Needle 15/15 → **不合格**（平均 0.03 を +0.0018 超過）。
- 書籍別: `pg19_validation_001_bfb98bc955` が依然 **+0.3078**（K8192 +0.4159 / K12288 +0.3183 / K14336 +0.3078 / K16384 -0.0261）。当該書籍の大劣化が K14336 不合格の主因。他書籍は -0.071〜+0.061。
- 速度: Dense prefill 7264.9ms / TPOT 19.84ms、K14336 7264.5ms / 36.86ms（1.86x）。
- **結論**: 64K Gate 8B-L4 の合格閾値は **(14336, 16384]**。K16384/C65536 が現時点の最小合格確認点（ΔNLL -0.009679、TPOT 38.42ms）。
