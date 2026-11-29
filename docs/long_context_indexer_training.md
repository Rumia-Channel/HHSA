# 長文 Indexer 蒸留：27B QSA の先行実装と HHSA への導入仕様

状態: **研究計画・未実装・未検証**。既存 Phase 5 の合格構成と成果物は変更しない。
目的: Phase 7 のモデル移植後、16K 以降の検索精度低下を、データ・損失・予算・文脈長の観点から切り分ける。Phase 6 の Main KV 圧縮は本仕様の対象外。GPU レンタル・予算超過・次段階への移行は既存の承認ルールに従う。

## 1. 一次資料（コミュニティ QSA、公式 Qwen の学習レシピとは区別）

公開実装 kuraneko1/qsa-indexer-forge の確認 revision: `9eb7192828ebc6234a892d718fc775b3df648596`。
以下は固定 revision を参照する。

- [基本蒸留](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/docs/training.md)
- [v2 の研究記録](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/docs/research-v2.md)
- [64K 学習の実装と実測](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/docs/training-64k-mixup.md)
- [v2 再現手順](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/docs/training-v2.md)
- [生成器・採点器](https://github.com/kuraneko1/qsa-indexer-forge/tree/9eb7192828ebc6234a892d718fc775b3df648596/scripts/recall_grid)
- [16K config](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/configs/recall-16k-300b.yaml)、[64K config](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/configs/mixup-64k.yaml)
- [Indexer 実装](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/qsa/indexer.py)、[学習ループ](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/qsa/train_indexer.py)
- [公開 v2 BF16/FP32 Indexer](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16/tree/a3df8f4dae7b5e889eb2f34d52929204c255a079)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)、[PG-19](https://huggingface.co/datasets/deepmind/pg19)

外部実装を参考にする際はライセンス・NOTICE を確認し、流用箇所の来歴を保存する。無断で他リポジトリへ push しない。

## 2. 先行研究の実際の条件（HHSA の採用値ではない）

対象 Qwen/Qwen3.8-27B revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`。
64 層中 full attention 16 層（3,7,...,63）、GDN 48 層は変更しない。BF16 backbone 凍結、FP32 Indexer 52,434,944 params。r=4、4 query heads、1 key head、d=128、RoPE=64、K=2048（実装の現在ブロック追加規則に注意）。pre/post-pool RMSNorm、mean key pooling、ReLU head sum、1/sqrt(d) scale。教師は attention probability の head sum 後に block max pooling、L1 正規化。HHSA の Softplus / sum teacher と同一ではない。

| 段階 | データ | 長さ・steps | 名目 token 数 |
|---|---|---|---|
| text v1 | FineWeb-Edu sample-10BT | 16K × 600 相当 | 9.83M |
| MM2 v1 | 同コーパス＋合成 OCR・表・図形画像、mm_ratio=0.5 | 16K × 300 | 4.92M |
| v2 300b | 合成 recall-grid 80%・FineWeb-Edu 20% | 16K × 300 | 4.92M |
| v2 mix64k | PG-19 train を背景にした合成課題 100% | 64K × 300 | 19.66M |

名目合計約39.32M。実トークン数とは区別する（履歴の warm start・端数・padding 等）。初期学習のデータ列・optimizer/RNG 状態は完全保存されておらず、bit-exact 再学習は保証されない。

FineWeb-Edu 公開再現 config の revision は `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`、subset=sample-10BT。streaming、EOS 連結、文書をまたいだ固定長切り出し、学習 skip_docs=0、評価=50000。元 run の完全なデータ固定を意味しない。HHSA では既存の文書隔離契約を維持し、EOS 連結方式は別対照とする。

300b: 200 文書×3 問の生成候補から先頭240問、Python 標準ライブラリ背景、seed=1001、密度0.6、FineWeb 60系列。設定の70/30ではなく実測80/20。正解・偽レコードの先頭 token をラベル化。AdamW lr=5e-5、betas=(0.9,0.95)、clip=1、seed=0、lambda_answer=0.3、mu_margin=0.1、margin=2.0、full KL。

mix64k: PG-19 train の本を使用、300問（100背景文書×3問）、生成 seed 2026111700〜2026111724。全レコード token をラベル化。問題内訳 pointer86、revision71、code41、guid31、ingredients20、binding19、join16、quantities16。探索セットの誤り頻度から重みを決定。lr=5e-5、lambda=0.3、mu=0.3、margin=2、restrict_kl=true、kl_rows=4096（全質問位置＋ランダム文書位置）、loss_chunk=2048。backbone は凍結のまま sparse forward 中の Q/K による教師を使用（通常の全層 dense forward 教師と区別）。A100 80GB 1枚、300 step 5.26h、peak 78,732 MiB。これは HHSA の必要時間・メモリの予測値ではない。

評価: PG-19 validation/test の本を題名 hash で分割（E=41冊、V=49冊、F1/F2=各30冊）、学習書籍と分離。128K rg-V 240問、Q8_0、FP16 KV、thinking off、同一 A100/engine/K=2048: v1=169、300b=191、v2=215、Dense=227。v2 の Dense 差は残る。F は未使用、v2 の一般文 PPL・分布外・画像長文の評価は未完。先行研究の数値を HHSA の実測として記録しない。

## 3. HHSA の導入順序

1. 現在の Qwen3 Phase 5 checkpoint・設定・dev/test を保全する。Qwen3.5/LFM3 は Dense parity → Oracle → 独立 learned Indexer を先に成立させる。初期 Hybrid Adapter の hidden_states、Indexer state、物理/論理層番号、cache/文書/request 隔離の未対応箇所を検証してから学習へ進む。
2. 既存の独立 QSA と GAD を対照にする。16K の K=512/1024/2048、必要時4096、C>=K で Token/Block Oracle と Learned を比較。8K/16K の固定 K と固定 K/N の両条件を比較して原因を診断する。長文における 0.6B 固有の問題とは断定しない。
3. データセット拡張と損失変更を分離した探索を行う（下記）。同じ初期 checkpoint、予算、文脈長、データ順、optimizer 条件で比較。探索は seed42、採用候補は42/43/44で再検証。
4. 改善した独立 QSA を使い、階層候補共有/GAD と Top-K 再利用を再選定。モデルごとの full-attention 層だけを対象とし、従来の固定14層を流用しない。
5. 既存 Gate、長文品質、実測効率を別々に判定し、次段階への採用を判断する。

## 4. データパイプライン（実装要件）

既存 Wikipedia 日本語/英語・CodeParrot コーパスは対照として固定し、別 version の train corpus を追加する。FineWeb-Edu は上記 revision を候補に、PG-19 は実際の dataset revision と取得 shard の SHA256 を固定する。利用条件を確認する。取得不能なら blocked と記録し、代替データを無断で混ぜない。

探索用の混合比候補（**有効性未検証、実際の token 比率**）：FineWeb-Edu 25%、日本語 Wikipedia 15%、英語 Wikipedia 10%、CodeParrot 10%、PG-19 20%、合成検索課題20%。まず既存対照と比較し、追加蒸留の比率 sweep（合成0/20/50/80% 等）を小予算で実施。PG-19背景を含む合成系列は合成側に計上し二重計上しない。系列比率も併記する。一般文での退行を防ぐため、先行研究の100%合成をそのまま標準採用しない。

合成課題: 1文字違いの識別子、最新/削除版、pointer chain、join、複数根拠、null、数値、コードを生成。背景文書・問題 seed・深さ・記録密度を変える。質問と答えを生成時に確定し、必要根拠の削除・置換で答えが変わることを確認。正解ラベルは値のみや先頭 token ではなく、キー/値/版/削除フラグ等の**必要レコード全範囲**。偽物も同様に全範囲。真正な旧版等、回答に必要な情報を誤って負例にしない。正解のない課題では answer loss を適切に除外する。

JSONL schema の提案（token index は各ホスト tokenizer で実際に導出する）:
```json
{"sample_id":"unique","split":"train","source_doc_ids":["..."],"generator_seed":42,"task_type":"revision","text":"...","question":"...","answer":"...","evidence_spans":[[0,10]],"decoy_spans":[[20,30]],"question_span":[40,50]}
```
span は完成済み入力文字列上の半開区間。テンプレートを適用してから token offset mapping を求め、block ID に変換する。例示の座標は実データではない。Unicode、特殊 token、切り詰め、ブロック境界、重複/交差、padding、packed document、tokenizer 差を検証する。正解・負例が同じ block に入る場合は競合する margin を除外し、率を報告。未来ブロックをラベル経由でも参照しない。

train/dev/test は文書/書籍・生成 seed・レコード識別子単位で分ける。既存 test と新規 sealed test を設定選択に使わない。データセット revision、取得 manifest、元文書 hash、生成器 git SHA、tokenizer revision、系列 ID、tokenized input hash、cursor/order、実 token 数を保存。巨大データ本体は承認済み保存先に置き、Git には manifest と集計のみ。checkpoint は weights-only warm start と optimizer/RNG/cursor を含む厳密再開を区別。

## 5. 損失の実装

有効・因果的な完全 block 集合 V_t、Indexer logit s_t,b、教師 p_t,b とする。q_t = softmax(s_t over V_t)。現行の KL を維持し、追加損失は config で opt-in。

- L_KL = mean_t KL(p_t || q_t)。teacher は detach。現行 sum pooling を対照に max pooling を別 arm で比較。
- L_answer = mean_{question t}(1 - sum_{b in A_t} q_t,b)。A_t は可視な正解 block の集合（重複除去）。正解なしの行は除外。
- L_margin = mean_{question t} relu(m - (max_{b in A_t}s_t,b - max_{b in D_t}s_t,b))。D_t は可視な偽 block。A/D が空・競合する行は除外。先行方式を再現する max-margin だけでは全根拠の捕捉を保証しないため、最悪正解順位・全根拠 recall を測る。必要なら min/quantile-positive margin を別 arm とする。
- L_total = L_KL + lambda * L_answer + mu * L_margin。初期候補 lambda=0.3、mu=0.1/0.3、m=2.0。Softplus と ReLU の logit scale が異なるため margin の適値は独立に調整。
- restricted KL: 実際の選択済み block S_t と V_t の共通集合で teacher と score softmax の両方を再正規化。空集合・teacher mass 0 の行は除外。Top-K は離散であり選択自体に勾配は流れない。answer/margin は全可視候補から計算し、選外根拠にも勾配を与える。
- 全候補なし・全 -inf 行で NaN/Inf を発生させない。ゼロ損失は有限な tensor から作る。float32 softmax/KL、分母・有効行数の検証、勾配有限性、backbone hash 不変を必須とする。

比較 arm（同一初期値・同一追加 token 予算）：
A: 既存データ＋KL、B: 拡張一般文＋KL、C: B＋合成データ（KLのみ）、D: C＋answer、E: D＋margin、F: E＋restricted KL。C〜F のデータ順と合成比を固定。full KL vs restricted KL、教師状態（dense vs frozen sparse forward 内 local dense teacher）、pooling 変更は一度に混ぜず独立比較。追加量1〜2Mの screen → 必要時5M以上（承認済み予算のみ）。数値は探索案であり Gate の変更ではない。

## 6. 長文学習メモリとテスト

全履歴 key block は1回生成し、query chunk/selected row のみ score を作る。query chunk を切った際に key を同じ chunk へ誤って制限しない。teacher は全質問位置＋文書内ランダム行（4096 は先行値、HHSA では小さい条件から探索）で計算し、full vs sampled KL は別 arm。score/teacher/loss chunk、CPU spill、allocator 対策は profiler に基づき選択。OOM backoff を記録し、評価問題を削らない。

必須回帰テスト: chunked/un-chunked score・出力・loss/gradient parity、sampled row と full row parity、未来 suffix 変更の prefix 不変、doc/request/padding 分離、部分 block、空候補/重複/同点、正解/偽ラベル offset、全根拠 recall の正当性、短文 K>=N の dense parity、prefill/decode/cache 一致、凍結重み fingerprint、checkpoint roundtrip、既存 Gate 回帰。少なくとも2 optimizer steps のメモリ smoke を実行し、断片化を確認する。

## 7. 評価・採用判断

2K/4K/8K/16K/32K、対応範囲と予算が許せば64K/128K/192K/256K（入力＋生成長の上限遵守）。固定 K と固定比率 K/N を区別し、実運用の K/N に合わせた評価も追加。モデル間 PPL 絶対値の直接比較禁止。

- 一般文 NLL/PPL（日本語・英語・コード・長編を個別）、Passkey、GSM-Infinite、Recall Grid、多段/複数根拠、分布外課題。Dense matched 同一問題で both_correct/dense_only/sparse_only/both_wrong、Dense 正答保持率、EM を報告。
- 検索診断: answer block recall@K、全必須 block 捕捉率、最悪正解順位、decoy capture、layer-wise/union recall、Mass Recall、候補 Recall、K/C と sink/tail 実参照数、net scored targets。
- 推論時の教師/正解位置利用は禁止（Oracle 診断を除く）。合成ラベルは学習・評価のみ。
- 文書単位 paired bootstrap CI、seed 間分散、問題別対応差。繰り返し seed は独立問題数に数えない。探索/検証/封印 test を区別。
- 既存 Gate 閾値は変更しない。16K 以降の正式判定は条件と閾値を事前登録し、欠測を合格にしない。一般文・短文の退行、合成課題への過適合、計算負荷増加を併記する。改善が不確定なら inconclusive。
- 実測速度は最適化済み Dense と比較し、理論検索削減を実速度として報告しない。

## 8. 最初にエージェントが行う作業

既存 Phase 7 の最小移植作業と矛盾しない範囲で、現在の Core/loss/train/data 契約を監査し、追加する config・schema・テスト・run manifest を設計する。既存 trainer のデータ順・teacher pooling・scale・loss・cache の違いを一覧化する。最小の合成データ生成器と CPU loss テストを用意し、短文 smoke とデータ重複検査を通す。その後、承認済み予算内で Oracle 診断・小規模 matched ablation に進む。既存の Phase 5 結果・STATUS の合否をこの仕様だけで変更しない。

27B 公開 Indexer の移植を行う場合は、元 Backbone revision・tensor shape・zero-centered RMSNorm (+1)・ReLU・RoPE・block/tail budget の完全一致を先に検証し、独立 QSA parity を確認してから階層化する。Qwen3.5/LFM3 に27Bの重みを流用しない。追加学習や実験の成功は未確認。
