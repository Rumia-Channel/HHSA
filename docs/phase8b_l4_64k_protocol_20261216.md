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
