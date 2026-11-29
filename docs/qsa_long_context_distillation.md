# QSA先行実装の調査とHHSA長文検索特化蒸留の実装仕様

- 調査日: 2026-11-30
- 状態: 設計・参考資料（未実装、未検証）。Phase 5の合格結果を変更しない。
- 適用先: Phase 7のQwen3.5/LFM3移植、および既存Qwen3-0.6Bの長文Retrieval診断。
- 方針: Backbone完全凍結、Main KV非圧縮。Phase 6は別実験として延期。既存Gate・予算・ユーザー承認規則を維持する。

## 1. 参考元（固定revision）

先行実装は公式QwenモデルへのコミュニティによるIndexer後付けであり、HHSAによる再現や公式Qwenの学習そのものではない。公開研究リポジトリの調査時点のcommitは `9eb7192828ebc6234a892d718fc775b3df648596`。

- [QSA論文](https://arxiv.org/abs/2608.30320) — Stage 1/2、教師ブロック分布、KLの設計。論文と公開コードの差を確認する。
- [qsa-indexer-forge 固定commit](https://github.com/kuraneko1/qsa-indexer-forge/tree/9eb7192828ebc6234a892d718fc775b3df648596)
- [基本蒸留・データ・再現性](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/docs/training.md)
- [v2研究履歴・評価・失敗例](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/docs/research-v2.md)
- [64K追加学習・データ・メモリ対策](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/docs/training-64k-mixup.md)
- [v2再現手順](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/docs/training-v2.md)
- [基本設定](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/configs/text-local.yaml)、[16K設定](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/configs/recall-16k-300b.yaml)、[64K設定](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/configs/mixup-64k.yaml)
- 実装: [train_indexer.py](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/qsa/train_indexer.py)、[hf_qsa.py](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/qsa/hf_qsa.py)、[indexer.py](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/qsa/indexer.py)、[losses.py](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/qsa/losses.py)、[teacher.py](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/qsa/teacher.py)、[data.py](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/qsa/data.py)
- [合成課題生成器・採点器](https://github.com/kuraneko1/qsa-indexer-forge/tree/9eb7192828ebc6234a892d718fc775b3df648596/scripts/recall_grid)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)、[PG-19](https://huggingface.co/datasets/deepmind/pg19)
- [QSA BF16配布元](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16)、v2 revision `a3df8f4dae7b5e889eb2f34d52929204c255a079`、Indexer checkpoint `indexers/qsa_indexers.pt`、SHA256 `6a6bb0decc88f3a8d411e423069f6634f2a5a69d832853ddf9b6504535d136bc`。
- [来歴・ライセンス等](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/docs/provenance.md)、[NOTICE](https://github.com/kuraneko1/qsa-indexer-forge/blob/9eb7192828ebc6234a892d718fc775b3df648596/NOTICE.md)。

外部コードを移植する場合はライセンスと著作権表示を確認し、出典・固定commit・変更箇所を残す。外部実験数値は報告値として扱い、独立再実験済みとは主張しない。

## 2. 先行実装の学習条件（報告値）

Qwen/Qwen3.8-27B revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`。Full Attention 16層（物理層3,7,...,63）のみ。Indexer FP32、Backbone BF16凍結。Q heads=4、KV heads=1、d=128、RoPE dim=64、r=4、K=2048。過去完全ブロック512個に現在ブロックを追加する予算慣行であり、HHSAの厳密K（必須参照分込み）とは区別する。Q/K zero-centered RMSNorm、Kはpool前後にnorm、mean pooling、ブロック先頭のpartial RoPE。スコアはhead別内積のReLUを和し1/sqrt(128)でscale。教師はDense softmaxのhead和→block max→因果的に有効なブロック内L1正規化。HHSAのSoftplus/sum教師は別条件として維持する。

| 段階 | 系列長 | steps / 公称tokens | データ | 学習設定 |
|---|---:|---:|---|---|
| v1 text | 16384 | 累計600 / 9,830,400 | FineWeb-Edu | 公開再学習config lr 1e-3、KL |
| v1 MM2 | 16384 | 300 / 4,915,200 | FineWeb-Edu＋合成画像 | lr 3e-4、画像抽選率0.5 |
| v2 300b | 16384 | 300 / 4,915,200 | 合成検索240系列＋FineWeb60系列 | lr 5e-5、全ブロックKL、λ=.3、μ=.1、margin=2 |
| v2 mix64k | 65536 | 300 / 19,660,800 | PG-19 trainを背景とする合成300問 | lr 5e-5、選択内KL、λ=.3、μ=.3、margin=2 |

すべてbatch=1の公開レシピ。公称tokensはsteps×設定長であり、合成系列には短いものもあるため実トークン数とは区別する。AdamW betas=(.9,.95)、grad clip=1。元のtext学習はwarm start 100→600 stepで、公開600 step設定は同規模の新規学習。MM2はOCR、表、図形カウントの合成画像であり、HHSAのテキスト移植には必須ではない。

FineWeb-Edu `sample-10BT`、revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`、streaming、EOS連結固定長切り出し、train skip_docs=0 / eval skip_docs=50000。これは元実装の方法であり、HHSAの文書分離契約を緩和する根拠にはしない。元runは完全なtoken列・cursor・optimizer/RNG状態を保存しておらず、bitwise再現不能。

300bはPython標準ライブラリを背景に600問を生成（200文書×3問、seed=1001、密度0.6）。先頭の約240問を学習に使用。実際の比率は設定の70:30ではなく80:20（条件式の不具合を後に修正）。当初の正解ラベルは記録先頭token。mix64kはPG-19 trainの書籍、seed=2026111700〜2026111724、25回×4文書×3問=300問。記録全体をラベル化。背景parquetの報告SHA256は `589252c8a3e870278db2b5d3f0da73e4845085e852cb024056c37b76d088ba41`。使用するPG-19の実revision・ファイル・書籍IDはHHSA側で別途確定する。

mix64kの種類重み: revision=4、pointer=3、code=2、guid=2、その他=1。実際の300問はpointer86、revision71、code41、guid31、ingredients20、binding19、join16、quantities16。これは探索用誤りに合わせた配分であって普遍的最適値ではない。

## 3. HHSA実装仕様（新規提案）

既存 `src/hhsa/training/distillation.py`、`hierarchical_distillation.py`、`train_corpus.py`、Core契約とHybrid Adapterを監査し、既存の経路を壊さずopt-inで追加する。ファイル名は仮案: `training/recall_distillation.py`、`data/recall_grid/`、`configs/recall_distill.yaml`。既存相当機能を優先する。

### 3.1 合成データ契約

各サンプルに一意のsample_id、source_document_id、source_revision、split、generator_version、seed、task_type、doc、question、expected_answer、answer_spans、decoy_spans、q_start、tokenizer_revisionを保存する。spanは半開区間の文字offsetを原本とし、最終tokenize後にoffset mapping等で全token位置へ変換する。境界・EOS・chat template・切り詰め・padding・packed documentでずれないことをテストする。先頭tokenだけをラベルにした旧条件は独立アブレーション。完全記録をラベル化し、複数の正解根拠集合・null/削除レコード・偽情報を区別する。正解が切り詰められたサンプルは理由付きで拒否し、件数を記録する。

8種類: binding（対応）、code、guid（識別子）、ingredients（集合の組合せ）、join（複数記録結合）、pointer（参照連鎖）、quantities、revision（最新版・削除・null）。1文字違いのキー、類似値、古い版をhard negativeにする。正解の根拠を除去/置換すると答えが変わることを生成器/solverで検証する。根拠がKを超える課題は全根拠同時捕捉を強制せず、段階的・層横断の検索も診断する。

背景データ: 現行Wiki EN/JA・CodeParrotを保持し、FineWeb-EduとPG-19を独立追加候補にする。日本語課題も生成候補とする。ライセンス、データrevision、重複排除、文書単位のtrain/dev/test分離、token列ハッシュ、実際の混合比・サンプル順・使用token数を保存する。外部の評価セットを学習に流用しない。先行実装の比率80%合成/20%一般文書は比較候補であり、HHSAの既定値にはしない。

### 3.2 損失（実装可能な定義）

各query tの因果的有効ブロック集合V、教師p、Indexer score sを用いる。P=softmax(s over V)。教師はdetach。Aは有効な正解ブロック、Dは有効な偽ブロック。正解と偽が同一ブロックの場合はmargin用Dから重複を除くか、別途曖昧ラベルとして記録する。

- 基本: L_KL = KL(p || P)。
- Answer Mass: L_answer = mean_question(1 - sum_{b in A} P_b)。
- Decoy Margin: L_margin = mean_question(max(0, m - (max_{a in A}s_a - max_{d in D}s_d)))。
- 合計: L = L_KL + λ L_answer + μ L_margin。
- 先行実装は正解/偽レコード全体をラベルにしてもmarginはmax対maxであり、全正解ブロックの順位を保証しない。all-evidence recall、worst gold rank、min/mean positive scoreを追加診断し、必要なら別損失として比較する。

選択内KL（restrict_kl）は現在のIndexerが選んだ有効Top-KブロックSで教師・学生をそれぞれ再正規化する。Sは非微分の選択。教師mass=0または有効集合なしの行はKL対象外とし、全mask行のsoftmaxでNaNを発生させない。answer/marginはS内でなく全有効候補上で計算する。正解集合なしはanswer項を除外、偽集合なしはmargin項を除外。null課題は有効な削除/不存在の根拠と真のラベルなしを区別する。損失のquery/layer/chunk集約の分母を明記し、chunkサイズで目的関数が意図せず変わらないようにする。先行コードはspan平均をspan数で割るため、非等長spanでは全row平均と一致しない点にも注意。

### 3.3 教師取得とメモリ

Dense trajectory蒸留とSparse trajectory上の各層の局所Dense教師を区別する。後者は疎化後hiddenから教師QKを計算し、後続層の入力を運用時に近づける。先行64Kは後者。Backbone全体をno_gradとし、学習対象Indexer以外にgradientが生じないことを確認する。グループAware教師の有無も独立条件とする。

全系列のkey blockを作り、queryだけをchunk化する。chunk外の過去keyを失ってはならない。教師計算もquery chunk化。64Kの先行設定はquery chunk=1024、teacher chunk=256、loss_chunk=2048、kl_rows=4096（全文書からseed+stepで抽出した位置と質問全token）。KL row samplingは全行KLとは異なる実験条件。必要ならcaptureのCPU spill・embedding offloadをbackend依存のopt-inで行う。CUDA allocator設定をXPUへ無条件に適用しない。checkpointは重みだけでなくoptimizer・RNG・scheduler・data cursorも可能なら保存し、永続ストレージへの同期とSHAを検証する。

### 3.4 移植の前提条件

Hybrid Adapterの短文Dense/Oracleスモーク合格はLearned Indexer動作の証明ではない。対象Full Attentionの実層IDと論理層ID、hidden_states、Indexer state、CandidateCache、request/document isolation、padding/position、Prefill/Decodeを接続・テストしてから学習する。Qwen3.5/LFM3の非Full Attentionは変更しない。既存27B checkpointは同一Backbone・射影・norm・activation・位置・予算の互換性を確認した比較に限り使用し、異なるモデルへ流用しない。

## 4. 実験順序（予算承認前は設計・小規模テストまで）

1. 現行Phase 5 checkpointを保全し、既存の一般蒸留・NLL・Passkey・GSM-Infiniteを対照として固定。新モデルはDense一致→Oracle→独立QSAを成立させる。
2. 低コスト原因診断: N=16K, K=256/512/1024/2048、r=1/4、Dense・Token/Block Oracle・QSA・HHSAを同一課題で比較。予算比K/Nを揃えた短文proxyも作る（128K/K2048相当は16K/K256）。比率だけで長文外挿を保証しない。
3. 同じ親checkpoint、seed、追加実トークン数、学習長、K/C、学習率で比較: A=学習なし、B=一般文書KL継続、C=合成混合KLのみ、D=C+Answer Mass、E=D+Margin。16Kを初期候補とし、LR 5e-5・λ=.3・μ=.1・m=2は先行値を起点にdevで探索。生成済み混合スケジュールを全armで固定。
4. 有力構成について先頭token vs 全記録ラベル、全ブロックKL vs restrict_kl、Dense vs Sparse trajectory、32K/64Kの長さ、λ/μ、混合比を一変数ずつ比較。既存のGADや再利用との組合せは個別効果確認後。高額な64K/27B学習を自動開始しない。
5. seed42でscreenし、候補確定後に42/43/44で検証。既存Gateの品質閾値を変更しない。16K以上は事前に判定条件を記録する。Devで選び、独立testで最終確認。次Phase移行と有料GPU・大容量データ取得はAGENTS.mdの承認ルールに従う。

評価は各ホスト内のDenseとの差、NLL/PPL、Passkey、GSM-Infinite、Recall Grid等の構造化検索、正解根拠block recall、all-evidence recall、hard-negative誤選択率、worst rank、層別/位置別分布、候補pool recall、既存Gate、実際のK/C、スコア数を記録。3 seedsは同一問題の反復で独立問題数ではない。paired counts、文書単位bootstrap CI、全セルと識別可能セルを分ける。未計測はnull。通常文書の品質低下も必ず測る。長文での実速度は実Sparse kernelの同条件測定と分離する。

## 5. 先行研究の成果と限界

128K rg-V 240問、Q8_0・FP16 KV・MTP draft2、thinking offでv1=169、16K 300b=191、64K v2=215、Dense=227（thinking lowは185/211/218/232）。v2とDenseの差は残る。背景書籍をPG-19 trainから除外したvalidation/testに分離し、探索E41冊、検証V49冊、封印F1/F2各30冊。Fは公開時点未使用。v2の一般文PPL・画像性能・他の長さは当該報告で未評価。複数変更を同時に加えており、改善が損失・データ・長さのどれ単独によるかは未確定。

A100 80GBで64K 300 stepsは5.26時間、ピーク78,732 MiBと報告。HHSAの小型モデル/GPUへの時間外挿は不可。単に長く蒸留するだけでなく、検索目的とhard negativeを導入した仮説を検証すること。Qwen3-0.6Bの16K劣化をモデル規模だけの問題と決めつけない。

## 6. 必須テスト・成果物

- 教師・スコアの因果性、padding/packed isolation、span/token/block対応、端数ブロック、正解/偽重複、null、全mask/zero mass、finite loss/gradient、chunk parity、restrict KLの手計算一致、凍結Backboneのhash、再現可能なrow sampling、比率と実件数の一致。
- 合成生成器、データmanifest、設定、学習ログ、checkpoint SHA、paired評価JSON、軽量summary、失敗記録、STATUS.md更新。先行実装との差分を文書化する。
- 本文書の追加は実装・学習開始の承認ではない。エージェントは現行Phaseとユーザー指示を確認してから実施する。
