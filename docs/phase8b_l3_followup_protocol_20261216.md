# Gate 8B-L3 (32K) 追加検証プロトコル（K8192/C32768）— 2026-12-16 事前登録

- 作成日: 2026-12-16（実行前）
- 対象: `Qwen/Qwen3.5-9B-Base` @ `68c46c4b...`、`arm3_stage0_L8192` indexer checkpoint（SHA-256 `d4a66f0e070f5ee7ca0a04e7752ca6c331e04ed5c9cfc951a296820fdfb411b7`）
- 実行ツール: `hhsa.eval.p8b_formal_gate`（既存の事前登録済み Gate 実装をそのまま使用）

## 1. 背景

2026-12-15 の formal gate run `p8b_formal_gate_16k_32k_20261215T113436Z` で、

- L=16384: K2048/C8192 ΔNLL +0.014862 (bootstrap 95% CI [-0.000382, 0.028040])、K4096/C16384 +0.004481 (CI [-0.002601, 0.011634]) → **Gate 8B-L2 合格**。
- L=32768: K2048/C8192 ΔNLL +0.015813 (CI [-0.005311, 0.036020])、K4096/C16384 +0.014696 (CI [-0.001005, 0.030831]) → 平均は 0.03 以下だが **事前登録した strict CI 上限基準 (<=0.03) では不合格**（K4096 は 0.030831 と僅差超過）。

閾値・評価データ・CI 算出法は一切変更しない。L3 の残存失敗要因が「予算不足」か「9書籍の書籍間分散」かを切り分けるため、**より大きい予算 K8192/C32768 を同一プロトコルで追加評価する**。

## 2. 仮説

**H-L3-K8192**: L=32768 において K8192/C32768（全ブロック候補 C=全32K、Top-K=8192 tokens = 25%）を用いると、9 PG-19 dev books 上の paired ΔNLL 平均が下がり、書籍単位 paired bootstrap 95% CI 上限が 0.03 以下となる。

## 3. 事前登録した合否基準（既存 formal gate と同一、変更なし）

- データ: PG-19 `dev` 9 books、`nll_eval_tokens=32`（各 book の先頭32Kを prompt、続く32 tokens を NLL 評価）。
- 検索: custom RULER-style needle/passkey 15 trials（5 depths × 3 repeats）、公式 RULER ではない。
- 対照: Dense native BF16 vs HHSA Selective g4 BF16 K8192/C32768。
- 合格条件: `ΔNLL 平均 <= 0.03` かつ `書籍単位 paired bootstrap 95% CI 上限 <= 0.03` かつ `検索絶対低下 <= 2.0 pp`、paired 入出力 SHA 一致、9 books / 15 trials 完備。
- `sealed_test` は使用しない。閾値は変更しない。

## 4. 位置づけ

- 本検証は **追加の高予算アームによる follow-up** であり、K2048/K4096 の結果を置き換えない。K2048/K4096 は strict CI 不合格のまま保全する。
- K8192/C32768 で strict 合格が出た場合は「L3 補助構成（高予算）で合格」と記録し、速度・VRAM の不利も併記する。
- 不合格の場合は L3 strict 不合格を確定し、閾値変更や sealed test 使用は行わない。

## 5. 実行計画

- 新 preset `p8b_formal_gate_l3_k8192`: A100 80GB、timeout 1200s、`--lengths 32768 --budget-specs 8192:32768 --n-books 9 --nll-eval-tokens 32 --retrieval-trials 15 --max-new-tokens 24 --bootstrap-resamples 10000 --speed-gen-tokens 24 --speed-repeats 2 --max-wall-s 1000 --resume`。
- 想定: 約 350〜550 秒、Function 推定 約 $0.35〜$0.55（A100 80GB、既存 dense arm も同一 fingerprint で再計算される）。
- 結果: `runs/phase8_modal/p8b_formal_gate_l3_k8192/<run_id>/` に保存し、終了後に `STATUS.md` / `docs/phase8b_8c_completion_plan_20261215.md` を更新して commit & push する。
