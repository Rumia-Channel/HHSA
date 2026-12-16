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

## 4. §3 実行結果（2026-12-17 01:45 JST 追記）
- run: `p8b_formal_gate_128k_screen_20261216T163102Z`（A100 80GB、ok、660.1s、$0.656061）。
- 実行時に確定した 128K eligible books は **4 冊: 001, 002, 003, 004**（006 は本条件で非 eligible。§1 の 001/002/004/006 想定は誤りだったため記録を訂正）。
- **stage3 + K16384/C131072 + L11/L23 rerank**: Dense NLL 2.090749、HHSA 2.124804、**ΔNLL +0.034056**、bootstrap 95% CI **[0.016447, 0.063535]**、t CI [-0.013207, 0.081318]、Needle 10/10（drop 0）→ **スクリーニング不合格**（平均 0.03 を +0.004056 超過）。
- 書籍別 ΔNLL: 001 +0.0246、002 +0.0781、003 +0.0198、004 +0.0137（002 が最大）。
- 速度: Dense prefill 16393.9ms / TPOT 24.34ms / peak 37,610 MiB、HHSA prefill 16575.1ms / TPOT 39.31ms / peak 37,670 MiB（KV live 4147 MiB）。128K でも 80GB に収まり完走。

## 5. Stage0 低 K 128K スクリーニング Follow-up（2026-12-17 01:50 JST 事前登録）

### 背景
- §3 は stage3 + 高予算 K16384/C131072 で +0.034056（不合格）。一方、過去の 128K dev 探索では **stage0 + K4096/C16384 + No Clamp + L11/L23 rerank** が別 4 冊（001/002/004/006）で +0.0268（点推定）だった。
- 64K stage3 蒸留が 128K 外挿を悪化させた可能性、および 128K では K16384 ほどの高予算が不要な可能性を切り分ける。低 K 構成が使えれば TPOT も Dense 並み以下（過去 21.75ms/tok 参考値）になる。

### 事前登録内容
- チェックポイントを `stage0_L8192_indexer.pt`（SHA `d4a66f0e...`）に変更し、**K4096/C16384 + L11/L23 rerank（No Clamp）** を、§2 と同一の 4 eligible books（001–004）・10 needle trials・32 NLL tokens・24 gen・speed repeats 1・same screening criteria（平均 ΔNLL <=0.03、retrieval drop <=2pp、CI併記）で評価する。
- 目的: (a) stage0 低 K が 001–004 の 4 冊で平均 <=0.03 を満たすか、(b) TPOT/Prefill/VRAM が Dense に対してどうか。合格なら 128K の候補構成として記録（正式 Gate は別途）。
- preset `p8b_formal_gate_128k_screen_stage0`（A100 80GB、timeout 1050s、max_wall 900s、想定 ~$0.55-0.65）。残高推定 $2.42 − $0.656061 = **約 $1.76**、予備 $0.50 維持。

### §5 実行結果（2026-12-17 02:00 JST 追記）
- run: `p8b_formal_gate_128k_screen_stage0_20261216T164407Z`（A100 80GB、ok、732.0s、$0.727562）。
- **stage0 + K4096/C16384 + L11/L23 rerank**: Dense NLL 2.090779、HHSA 2.135124、**ΔNLL +0.044344**、bootstrap 95% CI **[-0.045485, 0.136659]**、t CI [-0.119012, 0.207701]、Needle 10/10 → **スクリーニング不合格**（平均 0.03 を +0.014344 超過）。
- 書籍別 ΔNLL: 001 -0.0784、002 +0.1720、003 +0.0531、004 +0.0306（001 の負バイアスは再現、002 が大劣化）。
- 速度: Dense prefill 16656.8ms / TPOT 24.35ms / peak 37,610 MiB、HHSA prefill 16587.5ms / TPOT **22.43ms**（Dense 比 0.92x = 速い）/ peak 37,669 MiB（KV live 4147 MiB）。
- **§3/§5 まとめ**: 同一 4 books（001–004）で stage3 + K16384/C131072 + rerank = **+0.034056**、stage0 + K4096/C16384 + rerank = **+0.044344**。64K stage3 + 高予算は 128K でも品質を改善するが 0.03 未達。低 K は TPOT が Dense より速い（22.43 vs 24.35ms）ため有望だが、book 002 の +0.172 等の層別/長距離ギャップが課題。**128K には 128K 蒸留/curriculum または L27/L23 等の追加対策が必要**。
