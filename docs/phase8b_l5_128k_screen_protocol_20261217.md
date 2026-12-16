# Phase 8B-L5 (128K) 探索スクリーニング 事前登録プロトコル（2026-12-17）

- 作成日時: 2026-12-17 01:30 JST（実行前）
- 位置づけ: **探索スクリーニング（pre-Gate）**。64K Gate 8B-L4 が stage3 + 高予算 K16384/C65536 で strict 合格したことを受け、次の段階 128K の品質・速度・VRAM を 4 冊で確認する。正式 Gate ではなく、128K への外挿可能性を最初に測る。
- 対象: `Qwen/Qwen3.5-9B-Base`、`arm3_stage3_L65536` indexer checkpoint（SHA `22c27acd...`、64K Gate 合格構成）。

## 1. 仮説

**H-L5-screen**: 64K Gate 合格構成（stage3、高予算）を 128K に外挿した **K16384/C131072（全候補プール、選択トークン 12.5%）＋ L11/L23 follower re-ranking** は、Dense Native BF16 に対して 128K でも平均 ΔNLL <= 0.03 を維持し、Needle 検索を低下させない。
- 128K では `pg19_long_v1/dev` のうち 128K トークン以上を持つのは 4 冊（過去 128K 評価で使用した 001/002/004/006 と想定。実行時に `select_eligible_books` が選ぶ最初の 4 冊で確定）。
- 過去 128K 探索（stage0、4 冊）: K4096/C32768 + L7 clamp + L11/L23 rerank が平均 +0.0268（参考値、strict CI 未達）。今回は stage3（64K 蒸留済み）で K を 4 倍・C を全候補に拡大する。

## 2. 事前登録した評価設定（formal gate 実装を共用、探索条件）

- 長さ: `131072` のみ。
- アーム: Dense Native BF16（対照） vs HHSA Selective g4 BF16 `K16384/C131072` + `--rerank-followers 11 23`。
- 評価: `--n-books 4`、`--nll-eval-tokens 32`、`--retrieval-trials 10`（5 depths、custom RULER-style needle/passkey、公式 RULER ではない）、`--max-new-tokens 24`、`--bootstrap-resamples 10000`、`--speed-gen-tokens 24`、`--speed-repeats 1`、`--max-wall-s 1250`、`--resume`。
- 判定（スクリーニング）: (a) 4 books の paired NLL と 10 retrieval trials が完備、(b) paired prompt/continuation SHA 一致、(c) **平均 ΔNLL <= 0.03**（AGENTS §13。bootstrap 95% CI と t CI を併記）、(d) identifiable retrieval drop <= 2.0 pp。strict CI 上限 <= 0.03 は 4 冊では厳しいため**参考記録**とし、正式 Gate 判定には使わない。
- 合否の扱い: スクリーニング合格なら 128K 正式 Gate（同一 4 冊・15 trials・strict 基準）または 128K 学習/curriculum のどちらに進むか次段で判断。不合格なら 128K 外挿には 128K 蒸留/curriculum が必要と記録。いずれも sealed test (`test.jsonl`) は不使用。
- 注意: 結果が良くても 4 冊・探索条件であり、採用や 256K 進行の根拠には正式 Gate と追加反復が必要。閾値の事後変更は禁止。

## 3. 予算・実行

- 2026-12-17 01:30 JST の `modal billing summary --json`: 今月の credits applied $27.58 / 月次上限 $30.00 → 残高推定 **約 $2.42**。
- ユーザー指示「ガンガン進めちゃっていいよ」を受け、予備費を一時的に $1.50 → **$0.50** に変更（操作上の予備であり研究合否基準ではない）。
- preset `p8b_formal_gate_128k_screen`（A100 80GB、timeout 1400s、max_wall 1250s、最大コスト $1.39、想定 ~$0.8-1.2）。
- 実行後は manifest/summary/records を回収し、`STATUS.md`・completion plan・handoff に追記して commit & push する。
