# AGENTS.md — HHSA 研究開発指針

- 文書バージョン: 1.1
- 更新日: 2026-11-24
- 対象: AIコーディングエージェントおよび人間の研究開発者
- 研究名: Hybrid Hierarchical Sparse Attention (HHSA; 仮称)
- 初期ホスト: `Qwen/Qwen3-0.6B-Base`
- 現在の計画上の開始地点: Phase 0（実装・実測の完了は未確認）

## 1. ミッション

QSA型のMicro-block IndexerとCSA2型の階層検索・層間候補再利用を組み合わせ、標準的なDecoder-only Transformerに移植可能な疎Attentionモジュールを開発する。

特定モデルの改良を最終目的としない。Qwen3を最初の検証ホストとし、Llama、Mistralなど別系統への移植を最終的に検証する。

HHSAは本研究の設計仮説であり、実証済みの方式ではない。QSAやCSA2の完全再現、性能向上、既存モデルに対する優位性を前提にしない。

### 研究仮説

- H1: 同一の参照トークン予算で、ブロック単位のIndexerはトークン単位のIndexerより検索負荷を減らしつつ品質を維持できる。
- H2: 広い候補集合の層間共有と層固有の再ランキングは、最終Top-Kの直接共有より品質を維持しやすい。
- H3: モデル固有の処理をAdapterに隔離すれば、GDNを持たない異なるTransformerにも移植できる。
- H4: 必要に応じてグローバル検索を再実行する方式は、固定間隔の共有より品質と計算量のトレードオフを改善できる可能性がある。

## 2. AIエージェントの行動規約（必須）

1. 作業開始時に既存コード、`STATUS.md`、実験ログ、Git差分、環境を確認する。存在しないファイルや未実施の実験を存在・完了済みとみなさない。
2. 原則として指示されたPhaseだけを実装する。Phase指定がなければ、最初の未完了Phaseの最小タスクから進める。
3. 変更前に目的、仮説、変更箇所、比較対照、検証方法、合否基準を記録する。一度に複数の独立した機構を変更しない。
4. 既存のユーザー変更、学習済み重み、実験結果を無断で上書き・削除しない。依存ライブラリの実装本体を直接編集せず、Adapterで拡張する。
5. 実装したらユニットテストと最小実行試験を行う。実行できない場合は理由を記録し、テスト成功や性能改善を主張しない。
6. Phaseの合格条件を満たさない場合、原因を調査して同じPhaseで修正するか、直前の合格構成に戻す。未合格のまま次へ進まない。
7. 高コストな学習、外部有料GPUの利用、大容量のダウンロード、破壊的操作は、ユーザーの明示的な承認範囲内でのみ行う。承認前でもコード・小規模テスト・実行計画は作成できる。
8. 研究結果に合わせて事後的に合否基準を書き換えない。変更が必要なら理由と改訂前後の値を残し、未使用の評価データで検証する。
9. 実測値・理論値・仮説・未確認事項を区別する。文献の仕様は一次資料で確認し、バージョン・参照先を記録する。
10. 作業終了時に `STATUS.md` を更新し、変更点、実行コマンド、テスト結果、成果物、未解決事項、次の最小タスクを報告する。成功時も失敗時も記録する。

## 3. 設計上の不変条件

### 3.1 モデル非依存性

- CoreはGated DeltaNet（GDN）、Linear Attention、Gated Attention、MoE、Causal Encoder-Decoder（CED）を要求しない。
- GQAを初期対象とし、将来的にMHA/MQAをAdapterで扱えるようにする。
- 層数、hidden size、Head数、Head dimension、RoPE設定を固定値としてCoreに埋め込まない。
- 既存のQ/K/V/O射影、QK-Norm、RoPE、残差、FFN、Tokenizerは、明示的な実験対象でない限り保持する。
- モデル依存のキャッシュAPI、Head対応、位置処理、出力ゲートなどはAdapterに隔離する。
- アルゴリズムの移植性と学習済みIndexer重みの移植性を区別する。後者は保証しない。

### 3.2 Attentionの正しさ

- すべての選択は因果的でなければならない。未来トークンを含むブロックをIndexerの入力・教師・候補に使用しない。
- padding、packed sequence、バッチ内の別文書を混入させない。
- 未完了ブロックは観測済みトークンのみ参照する。末尾とローカル参照を含めた予算を明示する。
- 候補位置は論理的な絶対位置で管理し、物理キャッシュ位置と混同しない。
- 選択重複、空集合、短文、端数ブロックを処理する。
- Prefillと逐次Decodeで同じ意味のAttentionを実装する。
- 全有効位置を選択するDense極限では、元モデルのAttention出力と一致すること。

### 3.3 実装と性能評価の分離

PyTorchのDense maskによる参照実装はアルゴリズムの正しさを確認するためのもの。計算を実際に省略しないDense maskを高速化とみなさない。実Sparse gather/kernelは参照実装との一致を確認してから最適化する。

## 4. 推奨リポジトリ構成

既存リポジトリに同等の構成がある場合はそれを尊重し、無意味な再編を行わない。

```text
hhsa-research/
├── AGENTS.md
├── STATUS.md                  # 進捗・直近の検証・次の作業
├── README.md
├── core/
│   ├── oracle.py
│   ├── compressor.py
│   ├── indexer.py
│   ├── selector.py
│   ├── hierarchical_indexer.py
│   └── sparse_attention.py
├── adapters/
│   ├── base.py
│   └── qwen3.py               # llama.py 等は移植時に追加
├── cache/
│   ├── candidate_cache.py
│   ├── shared_kv_cache.py
│   └── compressed_kv_cache.py
├── training/
│   ├── distillation.py
│   └── sparse_cpt.py
├── eval/
│   ├── nll.py
│   ├── retrieval.py
│   ├── layer_stats.py
│   └── benchmark.py
├── kernels/
│   └── torch_reference.py
├── configs/
├── tests/
├── runs/
└── requirements.lock.txt
```

上記は完成時の構成案であり、初期段階ですべてのファイルを空実装として作成する必要はない。

Coreの概念的な契約:

```text
Q: [B, Hq, Tq, D]
K: [B, Hkv, Tk, D]
V: [B, Hkv, Tk, Dv]
query_positions, key_positions, valid_mask
indexer_state, candidate_state (optional)
  -> attention_output, selected_positions, diagnostics
```

Indexerには独立した射影のための入力（Adapterから渡すhidden stateまたは投影済み特徴）を定義する。Coreの契約とCacheの寿命・所有権をテストで固定する。Attention出力のレイアウト、scale、Head対応も明示する。

## 5. 実験ロードマップ

| Phase | 実験 | 成果物 |
|---|---|---|
| 0 | 無改造Dense・Adapter一致・観測器 | 基準品質、性能、層別統計 |
| 1 | Oracle token/block sparse | 品質–予算曲線、層間Recall |
| 2 | DSA型token Indexer | 学習可能な対照モデル |
| 3 | QSA型block Indexer | 同一予算の比較、適応学習結果 |
| 4 | CSA2型階層検索・候補共有 | 再ランキング、共有間隔の評価 |
| 5 | 最終Top-Kの直接再利用・適応共有 | 再利用可能層と品質差 |
| 6 | KV共有・圧縮・量子化 | 独立したアブレーション |
| 7 | Sparse kernel最適化・別モデル移植 | 実測速度、メモリ、移植性 |

Phase 6は任意の発展段階。Phase 4/5の成立だけでも、研究の中核仮説を評価できる。Phase 6が不合格でも、その結果を保存し、合格した構成でPhase 7へ進む選択肢をユーザーに提示する。

## 6. Phase 0 — 基準モデルと観測器

### 固定する条件

| 項目 | 初期値 |
|---|---|
| モデル | `Qwen/Qwen3-0.6B-Base` |
| 構造 | 28層、Q Heads=16、KV Heads=8、hidden=1024、head dim=128（configで再確認） |
| 実験長 | 2,048 → 4,096 → 8,192 → 16,384 → 32,768 |
| 精度 | BF16対応GPUを推奨、FP32小規模参照 |
| バッチ | 1から開始 |
| seed | 42、43、44 |

環境は実機を確認して決める。GPUがない場合はCPU上の小規模FP32テストまでを優先する。長文GPU実験は利用可能なVRAMと承認済み予算に合わせる。

```bash
python -m venv .venv
source .venv/bin/activate
# PyTorchは使用するCPU/GPU/CUDAに合った公式配布物を導入する。
python -m pip install 'transformers>=4.51.0' accelerate datasets pytest
python -m pip freeze > requirements.lock.txt
# NVIDIA GPU環境の場合のみ
nvidia-smi
```

上記は初期構築例。既存環境を無断で変更せず、互換性を確認した実バージョンを固定する。モデル、Tokenizer、データはrevision/commitを固定する。

### 実行順序

1. 公式モデルとTokenizerを読み込み、有限なlogitsを確認する。
2. 無改造モデルとDense Adapter経由の出力を比較する。
3. 観測用eager実装またはhookで、因果マスク後のAttention確率を収集する。全層の巨大な行列は同時保存しない。Query chunkや位置サンプリングを利用する場合は記録する。
4. 無改造モデルのNLL、長文検索、層別Attention分布を保存する。
5. 速度測定用にはSDPA等の最適化済みDenseを別途使用する。

**Gate 0:** Dense一致、因果性、Prefill/Decode一致試験が合格し、基準メトリクスと実験環境が保存されていること。

## 7. Phase 1 — Oracle Sparse Attention（学習なし）

各層の現在の入力からDense Attention確率を算出し、Head平均を教師分布 `a[l,i,j]` とする。疎化した出力を次層へ伝播させる。未改造モデルの固定ログから選ぶ方式は、別の診断実験として扱う。

### 選択方法

- Token Oracle: 教師確率のTop-Kを全Head共通で選択する。
- Block Oracle: 完了済みブロック内の教師確率の和で順位付けし、上位ブロックを元トークン位置に展開する。max poolingも別条件で比較する。
- 末尾の観測済み未完了ブロックを必須参照とする。厳密な同予算比較ではその分をKから控除する。
- 同一予算下のランダム選択、直近K、Denseを対照にする。K未満の有効位置しかない場合は全選択する。ブロック粒度の丸めによる実効参照数も報告する。
- 元のQ/K/Vで選択位置のみSoftmaxを再正規化する。これは検索器の誤差を除いた診断用のOracleであり、真の品質上限や高速化の証明ではない。

### 初期マトリクス（全組合せは実施しない）

| ID | 変更する変数 | 固定条件 |
|---|---|---|
| O1 | K=256,512,1024; r=1,4 | N=2048、単層→全層 |
| O2 | r=1,2,4,8,16 | N=4096、K=512 |
| O3 | 置換層=1,7,14,28 | O2の採用設定 |
| O4 | N=8192,16384,32768 | 合格構成のみ |

層の配置（連続、均等、前半、後半）も必要に応じて独立比較する。

### 層間共有の診断

同じ入力・Query位置に対し、前層の候補集合 `C_l` と後続層の理想集合 `S_m` を比較する。

- Jaccard = `|S_l ∩ S_m| / |S_l ∪ S_m|`
- Candidate Recall = `|C_l ∩ S_m| / |S_m|`
- Attention Mass Recall = `sum(a[m,i,j] for j in C_l)`

層間距離=1,2,4,7、候補予算=2K,4K,8K,16K（Kの倍数、コンテキスト長で上限）を比較する。平均、下位5%、層別・位置別の分布を保存する。元モデルの固定観測と疎化後の動的観測を区別する。

**Gate 1:** 品質基準を満たす疎化設定を少なくとも一つ選定し、層間共有の診断結果を保存する。不合格ならK増加、疎化層の削減等を試す。

## 8. Phase 2–3 — 学習可能なIndexer

Phase 2ではr=1、Phase 3ではr=4を主条件として、共通Indexerの比較を行う。厳密なDeepSeek DSAの再現ではなく、DSA型token indexerを対照とする。

- Indexer用Q/K射影は独立。初期値はQ Heads=4、K Heads=1、d=64または128。
- QSA型ではIndexer KeyをRoPE前に平均プーリングし、正規化と位置処理を行う（公式方式の再現詳細は一次資料で確認）。
- スコアは複数Headの内積にReLUを適用し、合計する軽量方式から開始する。
- 既存Main AttentionのKVは圧縮しない。ブロック検索後、元のトークン粒度のKVを利用する。

```python
# 概念コード。実際にはmask・Head軸・位置・予算を明示する。
q = indexer_q(hidden_i)
k = compress(indexer_k(hidden), block_size=r)
scores = relu(dot_per_head(q, k)).sum_over_heads()
scores = mask_incomplete_or_invalid_blocks(scores)
selected = expand_top_blocks(scores, budget=K - observed_tail_count)
selected = union(selected, observed_tail_positions)
out = sparse_core(Q_i, K_cache, V_cache, selected)
```

### 学習の順序

A. Dense Distillation: Backbone凍結。Head平均の教師Attentionをブロックへ集約し、再正規化する。QSA型のmax pooling教師も比較する。IndexerのみKL divergenceで学習する。

B. Sparse Evaluation: Indexerによる選択を有効化し、Backbone凍結状態で品質を測定する。

C. Sparse Adaptation: 必要に応じてIndexerとBackboneを学習する。`L = LM_NLL + lambda * KL(teacher || indexer)` を初期候補とする。同一データ・トークン数・学習予算のDense CPT対照を置く。

Top-Kは離散選択のため、通常のLM損失だけでは選択器へ勾配が届かない。KL補助損失の勾配をテストする。候補が空のQueryはKL対象外。教師を選択集合に制限する場合は再正規化し、全候補教師とは別実験とする。

暫定探索値: AdamW、Indexer LR=1e-3/3e-4、Backbone LR=1e-5/3e-5、lambda=0.1/1、grad clip=1。承認済み予算で1M → 5M → 20M tokens、学習長2K → 4K → 8K。これらは小規模実験の提案値で、公式規模の再現ではない。

**Gate 2:** r=1のIndexerがランダム・局所対照を上回り、品質基準を満たす。学習ログ・勾配確認・参照実装の一致があること。

**Gate 3:** r=1と同一予算・学習条件でr=4の品質を比較し、検索対象数の削減を確認する。実速度の改善はPhase 7まで未確定とする。

## 9. Phase 4 — CSA2型階層検索

各層のCore KVは独立のまま、候補位置のみ共有する。

1. Attention層をg層ずつのグループに分ける。先頭層は全体を検索して候補プールCを作る。
2. 後続層は自身のIndexer Q/Kで候補ブロックを再ランキングし、Kを選択する。
3. Cを同一リクエスト・文書・Query位置に限定して共有する。PrefillではQuery chunk単位で管理し、Decodeではリクエスト終了時に破棄する。
4. 固定周期で全体検索を更新する。適応更新は固定方式が成立してから別実験とする。

初期設定: g=2、C=4K。比較値: g=2,4,7、C=2K,4K,8K,16K（トークン換算）。

**計算量の概算:** L=対象Indexer層数、N=文脈長、r=ブロックサイズ、C=候補トークン換算数、G=ceil(L/g)。単一Queryのスコア対象数は独立QSAで約 `L*N/r`、共有方式で約 `G*N/r + (L-G)*C/r`。後続層がトークン単位で再ランキングするなら後項は `(L-G)*C`。Core Attention、射影、Top-K、候補保存、通信は別計上する。実測高速化率ではない。

**Gate 4:** 独立QSAとDenseの双方に対して品質基準を満たし、候補Recallと検索スコア計算数の改善を保存する。不合格ならCを拡大またはgを短縮する。

## 10. Phase 5 — 最終Top-K再利用

比較する方式: Full Search（全体検索）、Reindex（候補内再検索）、Reuse（前層の最終Top-K再利用）。CSA2の発想を検索側だけに適用するものであり、CSA2完全再現ではない。

Phase 1/4の層間統計から、まず隣接する一組の層で比較する。固定共有と適応共有を分ける。適応方式では候補スコア差やQuery特徴の変化などを更新判断に使う案を検証するが、推論時にOracleの教師分布を使わない。判定コスト、再検索率、候補Recallも報告する。

**Gate 5:** 合格した層だけで直接再利用を有効にする。不合格ならPhase 4の構成を維持する。

## 11. Phase 6 — KV最適化（独立した発展実験）

| ID | 変更 | 留意点 |
|---|---|---|
| 6a | 層間KV共有 | 層固有の表現が変わる。適応学習と共有先の位置整合性を検証 |
| 6b | Main KVのブロック圧縮 | Indexer Keyの圧縮と区別し、細粒度検索の劣化を検証 |
| 6c | KV量子化 | BF16→INT8→4bit。scaleなどの追加容量も計測 |

Phase 4/5の合格構成を共通対照とし、単独実験が終わるまで組み合わせない。細粒度KVを全量併存すると実メモリ削減が失われ得る。QSAによる参照位置の削減だけではKV Cache容量は削減されない。

**Gate 6:** 実測KV bytes/tokenまたはピークメモリの削減と品質基準を同時に満たす。失敗した方式は採用しない。

## 12. Phase 7 — カーネル最適化と移植

- PyTorch参照実装を数値的な基準とし、gather/block-sparse実装、Triton等を段階的に試す。
- 最適化済みDense（SDPA等）を速度対照とする。Indexer、Top-K、候補Cache、KV転送のコストを含める。
- LlamaまたはMistralなど別系統の利用可能な小規模Baseモデルを選ぶ。
- 新しいAdapterでDense一致→Oracle→Indexer学習→候補共有の順に検証する。
- Coreにモデル名による条件分岐を追加して移植を成立させない。必要な一般化は契約・テストとともに実施する。
- 異なるTokenizerのモデル間でPPLを直接比較しない。各ホスト内の相対品質差を比較する。

**Gate 7:** 最適化済み実装が参照実装に一致し、長文の実測効率を評価できていること。少なくとも2系統のホストで因果性・キャッシュ一致・品質を確認して初めて移植性を主張する。

### 長文 Indexer 蒸留（Phase 7 の追加研究）

長文検索品質の改善に向けたデータセット拡張、正解根拠・偽レコードのラベル付き合成課題、Answer Mass Loss、Decoy Margin Loss、restricted KL、query row sampling の実装・検証仕様は [docs/long_context_indexer_training.md](docs/long_context_indexer_training.md) を参照すること。長文 Indexer の学習計画を立てる前に必ず読む。先行 27B QSA の固定 revision・実測条件と HHSA 用の未検証提案を区別し、既存 Phase 5 の成果・Gate・Phase 6 延期方針を変更しない。追加学習は既存の承認・予算管理に従う。

## 13. 共通評価基準

### データ管理

利用許諾済みの日本語・英語・コードを用意する。train/dev/testを文書単位で分離し、重複と評価問題の混入を防止する。devで設定を選択し、testは最終候補に使用する。初期目安はdev/test各100文書。サンプルID・前処理・長さ別の実際の件数を保存する。

### 指標と暫定合否基準

以下は研究用の事前登録候補であり、公式値ではない。最初の実験前に評価対象・集計方法とともに固定する。

| 指標 | 暫定基準 |
|---|---|
| token平均NLL | 対照との差 <= 0.03 nats/token |
| PPL | exp(NLL)、NLLとともに報告 |
| Needle / RULER | 解ける課題におけるDense比の絶対低下 <= 2 percentage points |
| Attention Mass Recall | 平均 >= 0.95を目標 |
| Candidate Recall | 平均 >= 0.95を目標、下位5%も報告 |
| 最適化後の速度 | 長文で1.2倍以上を探索目標とする |
| KV最適化 | bytes/token・ピークメモリの実測削減 |

Phase 4以降は直前の合格構成とDense基準の双方で比較する。品質判定と診断指標の目標を混同しない。文書単位のpaired bootstrap 95% CIを併記し、閾値付近やサンプル不足の場合は未確定とする。学習は原則3 seeds。Denseがほぼ解けない長文課題は識別不能として分離する。

### 性能測定条件

GPU、dtype、batch、入力、生成長を統一する。N=2K/4K/8K/16K/32K、生成128 tokenを初期条件とする（入力と出力の合計がモデルの上限内）。warmup=5、測定=20回を初期値とし、GPU同期を行い、中央値/p95を報告する。

Prefill、TTFT、1-token Decode、End-to-Endを分離する。peak allocated/reserved VRAM、KV本体・量子化scale・候補Cache等の内訳を記録する。

## 14. 必須テスト

- [ ] 全候補選択時のDense一致（FP32小規模: atol=1e-5, rtol=1e-4を初期値）
- [ ] 未来suffix変更時のprefix不変（Indexerのスコア・選択位置も対象）
- [ ] padding・packed文書・バッチ間の隔離
- [ ] ブロック境界、端数、空候補、重複、短文、K>=Nの処理
- [ ] GQA Head対応と出力shape
- [ ] Prefillと逐次Decode（KV Cacheあり）の一致
- [ ] 候補CacheのQuery位置、文書ID、リクエストIDの隔離と破棄
- [ ] KLの有限値、Indexerへの勾配、凍結Backboneの不変性
- [ ] seedと設定固定時の再現性（非決定的演算は記録）
- [ ] 最適化kernelと参照実装の数値一致

BF16実モデルの許容誤差はDense実装同士の差を測定して別途固定する。未導入の機構のテストは対象Phaseまで延期してよいが、その機構を有効化する前に必ず実行する。

## 15. 実験ログと作業報告

各runに固有IDを割り当て、設定・ログ・結果を保存する。例:

```yaml
run_id: null
phase: 0
parent_run: null
status: planned  # planned | running | passed | failed | blocked | inconclusive
git_sha: null
model_sha: null
tokenizer_sha: null
dataset_sha: null
seed: 42
environment:
  gpu: null
  torch: null
  transformers: null
  cuda: null
config:
  dtype: bf16
  sequence_length: 2048
  block_size: null
  token_budget: null
  candidate_budget: null
  group_size: null
  sparse_layers: []
  kv_mode: independent
  train_tokens: 0
metrics:
  nll: null
  ppl: null
  retrieval_em: null
  mass_recall: null
  candidate_recall: null
  prefill_ms: null
  decode_ms_per_token: null
  peak_vram_bytes: null
  kv_bytes_per_token: null
failure_reason: null
artifact_paths: []
```

未計測値はnullとし、ゼロや推定値で埋めない。測定したコマンド、ログ、構成、比較対象を保存する。失敗runも削除しない。

`STATUS.md` は以下の項目を維持する。

```markdown
# HHSA Research Status

## Current phase
## Completed tasks (with evidence)
## Last commands and test results
## Accepted baseline / comparison run IDs
## Open issues and blockers
## Next smallest task
```

## 16. 初回セッションの作業指示

ユーザーから別の指示がない限り、初回はPhase 0のみを対象とする。

- [ ] 既存リポジトリ、Python、PyTorch、GPU/VRAMを確認する。
- [ ] `STATUS.md` がなければ作成する（未実施を明記）。
- [ ] モデルconfigとTokenizerのrevisionを確認し、ロード手順を確立する。
- [ ] 最小のDense Adapterと観測用インターフェースを実装する。
- [ ] 小規模なDense一致、因果性、キャッシュ一致試験を実行する。
- [ ] 実行可能な範囲で基準NLL・層別統計を取得する。
- [ ] Gate 0を判定し、次の作業（Phase 1のO1）を記録する。

Phase 0でいきなりIndexerの学習、KV共有、量子化、Triton最適化、全層疎化を開始しない。環境上の制約でGate 0を完了できない場合は、実行可能な最小テストと未完了条件を報告する。

## 17. 一次資料・参考実装

前版手順書の参照先を引き継ぐ。研究実装に利用する際は、公式仕様・リビジョン・該当節を再確認すること。

- Qwen3-0.6B-Base: <https://huggingface.co/Qwen/Qwen3-0.6B-Base>
- Qwen3 model config: <https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json>
- Transformers Qwen3実装: <https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3>
- Qwen3.8-Next Technical Report (QSA): <https://arxiv.org/html/2608.30320v1>
- DeepSeek-V4.1-Flash（CSA2、モデルカード・技術報告書）: <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash>
- NVIDIA RULER: <https://github.com/NVIDIA/RULER>

### QSA長文検索特化蒸留の参考実装・追加研究仕様

- [QSA先行実装の調査とHHSA長文検索特化蒸留の実装仕様](docs/qsa_long_context_distillation.md) — 固定revision付き一次資料・公開コード・データ生成器・学習設定、Answer Mass / Decoy Margin / 選択内KL、長文蒸留、移植時の前提条件、独立アブレーション、必須テストを記載。Phase 7のIndexer学習・長文評価を計画または実装する際に参照すること。
- これは追加研究の設計仕様であり、既存Gateの変更、Phase 6の開始、外部有料GPUの利用や新規学習の自動承認を意味しない。先行報告とHHSA独自提案を区別する。

## 18. 研究完了の定義

HHSAの有効性は、比較条件を固定したアブレーション、品質評価、実測効率および複数アーキテクチャでの移植試験によって判断する。すべての技術を採用することは完了条件ではない。仮説が否定された場合も、再現可能な否定結果として記録する。

**最優先事項は、正しさ、再現性、因果的な比較、モデル非依存性である。速度や複雑な機構の追加は、それらを損なわない範囲で行う。**
