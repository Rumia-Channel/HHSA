# AGENTS.md — HHSA 研究開発指針

- 文書バージョン: 2.2
- 更新日: 2026-12-10
- 対象: AIコーディングエージェントおよび人間の研究開発者
- 研究名: Hybrid Hierarchical Sparse Attention (HHSA; 仮称)
- 基盤検証ホスト（Phase 0〜7 完了）: `Qwen/Qwen3-0.6B-Base`, `Qwen/Qwen3.5-0.8B-Base`, `LiquidAI/LFM3-1.7B-Base`（および `Qwen/Qwen3.5-9B-Base`）
- 最終目標ホスト（Phase 8〜10）: `google/gemma-4-12B-it-qat-q4_0-unquantized`（主目標A）、`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`（主目標B；MoE 先行実証は `LiquidAI/LFM2.5-8B-A1B-Base`）
- 現在の到達地点: **Phase 0〜7 完了（Gate 0〜7 達成・封印 `test.jsonl` 評価完了）**、現在 **Phase 8A（基盤整備・プロファイリング）** から Phase 8〜11 マスター計画を推進中（詳細: [docs/hhsa_phase8_11_roadmap.md](docs/hhsa_phase8_11_roadmap.md)）

## 1. ミッションと最終研究目標

QSA型のMicro-block Indexer（`r=4`）とCSA2型の階層検索・選択的層間候補再利用を基盤とし、**既存の高性能マルチモーダル・MoE QATモデルを非破壊的（Backbone凍結）に最適化して、256K超長文推論を実用化するモデル非依存の統合推論技術を完成させる**。

Phase 0〜7において、Pure Transformer（`Qwen3`）およびGDN/Short-Convハイブリッドモデル（`Qwen3.5`, `LFM3`）でのアルゴリズム移植性・KIVI融合カーネルによる実測高速化およびVRAM削減は実証済みである。Phase 8〜11ではこの基盤を拡張し、以下の2モデルを最終成果物として完成させる（詳細仕様・技術的吟味・優先順位は [docs/hhsa_phase8_11_roadmap.md](docs/hhsa_phase8_11_roadmap.md) を正本とする）。

### 最終成果物（主目標A・主目標B）および発展目標

- **主目標A：`Gemma 4 12B QAT HHSA`**（ベース: `google/gemma-4-12B-it-qat-q4_0-unquantized` @ `b6ed8627...`, Global 8層 `H_kv=1, D=512`）
  - **256K（262,144）コンテキスト対応**、Unified（Encoder-free）アーキテクチャ上の**テキスト・画像・動画・音声認識/音声理解・日本語を含む多言語・マルチモーダル混合文脈**の非劣性維持。
  - QAT適応を保持した**実低ビット（`Q4_0` 等）Backbone実行**＋低ビット（INT8 PTQ / 必要時Indexer-only QAT）Indexer＋圧縮Main KV Cache（標準二重保持KIVI対照および新規 `Shared-Projection KV Cache` 研究）＋最適化Sparse Prefill/Decode＋非同期並列実行による256K推論の実測高速化・省VRAM化。
- **主目標B：`Gemma 4 26B A4B QAT HHSA`**（ベース: `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` @ `f1e06dc5...`, Global 5層 `H_kv=2, D=512`, 128 Experts Top-8）
  - **256K（262,144）コンテキスト対応**、**テキスト・画像・動画理解**および**MoE推論能力・Expert Routing特性**の非劣性維持（Global Attention 5層構造に対する層別Adaptive `K/C` 必須）。
  - **実低ビットQAT Backbone/Expert実行**＋低ビットIndexer＋圧縮Main KV Cache＋MoE演算とLookahead Indexer/KV Prefetchの統合並列最適化。
- **発展目標：Context Extrapolation（Phase 11）**
  - 主目標A・Bの256K完成後に限り、Gemma 4 12B以上で公式上限を超える **384K / 512K** 推論を検証し、単なるOOM回避ではなく追加文脈による実タスク性能向上（Level 3）を目指す。
- **明示的なスコープ外（Non-Goals）**:
  - PHOTONとの差別化・共同アーキテクチャ研究は行わない。
  - 公式でネイティブ音声非対応の `Gemma 4 26B A4B` に対し、新規Audio Encoder/Projectorを後付けするモダリティ追加研究はHHSA本線に含めない（音声対応はネイティブ対応の主目標Aで達成する）。
  - HHSAは実証済みの優位性を天下りに前提とせず、QSA/CSA2/MSA2等の完全再現を目的としない。すべての改善候補は対照実験で棄却され得る仮説として扱う。

### 研究仮説

- H1: 同一の参照トークン予算で、ブロック単位のIndexerはトークン単位のIndexerより検索負荷を減らしつつ品質を維持できる。（Phase 2–3で支持確認済）
- H2: 広い候補集合の層間共有と層固有の再ランキングは、最終Top-Kの直接共有より品質を維持しやすい。（Phase 4–5・7で3系統ホスト支持確認済）
- H3: モデル固有の処理をAdapterに隔離すれば、GDN・Short-Conv・SWA・MoE・Unified Multimodal等の異なるTransformerにも非破壊で移植できる。（Phase 7でテキスト3系統達成、Phase 8E–10でMoE・マルチモーダルQATへ拡張検証）
- H4: 層別・文脈長別の適応予算（Adaptive `K/C`）およびコンテキスト方向多段階探索（Super-block → Micro-block）は、256K超長文や少数Global層構造における固定予算・一様共有の限界を打破できる。
- H5: 凍結QATモデルの低ビット実行・圧縮Main KV Cache（二重保持KIVIおよび共有射影再構成KV）・512次元対応Sparse Prefill/Decodeカーネル・層間Lookahead非同期実行を統合すれば、256Kマルチモーダル/MoE推論において品質非劣性とTTFT・Decode・VRAMのPareto改善を同時達成できる。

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

- CoreはGated DeltaNet（GDN）、Linear Attention、Short Convolution、Sliding Window Attention（SWA）、Gated Attention、MoE、Unified Multimodal Projector、Causal Encoder-Decoder（CED）を要求しない。
- GQA/MQA/MHA、異なる層数、hidden size、Head数（Gemma 4 Global層の `H_kv=1` / `H_kv=2` を含む）、**Head dimension（`64 / 128 / 256 / 512` および K/V Head dim不一致）**、層内K/V射影共有（`attention_k_eq_v`）・層間KV共有（`num_kv_shared_layers`）・Proportional RoPE等の設定を固定値としてCoreに埋め込まない。
- **Backbone重みは原則として完全凍結する。** 既存のQ/K/V/O射影、QK-Norm、RoPE、残差、FFN、**MoE Router・Expert重み**、SWA、Per-Layer Embedding、Tokenizer、**Multimodal Processor・入力射影**は、明示的な独立対照実験でない限り保持する。
- モデル依存のキャッシュAPI、Head対応、位置処理、モダリティ境界・Native Mask変換、出力ゲートなどはAdapterに隔離する。Coreにモデル名による条件分岐を追加して移植を成立させない。
- アルゴリズムの移植性と学習済みIndexer重みの移植性を区別する。後者は保証しない。

### 3.2 Attentionの正しさとモダリティマスク保全

- テキスト・音声等の自己回帰領域ではすべての選択が厳密に因果的でなければならない。未来トークンを含むブロックをIndexerの入力・教師・候補に使用しない。
- **Native Attention Maskの意味を厳密に維持する。** 特にGemma 4等の**画像トークン内双方向（Bidirectional）Attention**やGlobal/SWA層別マスクを、通常のテキスト因果マスクやMicro-block集約によって誤って制限・破壊してはならない。
- **モダリティ境界（`<text | image | video | audio>`）および文書境界（padding / packed sequence / バッチ内別文書）を跨ぐMicro-blockを作成・混入させない。** `-it` モデルの特殊トークン・区切りトークンを破壊しない。
- 未完了ブロックは観測済みトークンのみ参照する。末尾とローカル参照・必須Sinkを含めた予算を明示する。
- 候補位置は論理的な絶対位置で管理し、物理キャッシュ位置（Paged/Static slot等）と混同しない。
- 選択重複、空集合、Fully Masked Row、短文、端数ブロックを処理する。
- Prefillと逐次Decode（およびCUDA/HIP Graph Replay・非同期Lookahead実行）で同じ意味のAttentionを実装する。
- 全有効位置を選択するDense極限では、元モデルのNative Attention出力と一致すること。

### 3.3 実装と性能評価の分離・QAT実低ビット規律

- PyTorchのDense maskによる参照実装はアルゴリズムの正しさを確認するためのもの。計算を実際に省略しないDense maskや、Tensor Coreを利用しない形式だけのINT8変換を高速化とみなさない。実Sparse kernelは参照実装との数値一致を確認してから最適化する。
- **QAT済み重みの未量子化Float（BF16等）実行と、実際の低ビット形式（`Q4_0` 等）での推論実行を厳密に区別する。** 既存QATモデルの量子化適応を破壊せず、最終成果物では実低ビット推論形式での品質・速度・VRAM同時検証を必須とする。
- **品質・速度・メモリ効率は必ず同一構成・同一チェックポイントで検証する。** 256K長文蒸留において、全行列Dense Teacherの実体化およびストレージを圧迫する巨大Teacher Cacheのディスク保存は禁止し、Online LSE Streaming集約を用いる。ただしOnline LSE Streamingはメモリ削減であり完全Dense Teacherの `O(N^2)` 計算量自体は削減しないため、Query Row Sampling・Candidate-restricted Teacher・実測学習コストの対照評価を併用する。

## 4. リポジトリ構成

既存の `src/hhsa/` パッケージ構成を尊重し、無意味な再編を行わない。

```text
HHSA/
├── AGENTS.md                  # 研究開発指針・不変条件・Gate基準（本書）
├── STATUS.md                  # 進捗・直近の検証・次の最小タスクの台帳
├── README.md
├── docs/
│   ├── hhsa_phase8_11_roadmap.md     # Phase 8–11 マスター研究計画書（256K・Gemma 4 QAT）
│   ├── hhsa_optimization_roadmap.md  # Phase 6–7 現状監査・Wave 0–3 達成および失敗ブラックリスト
│   └── ...                           # 長文蒸留・層共有分析等の個別設計仕様
├── src/hhsa/
│   ├── core/                  # モデル非依存Core（oracle, compressor, indexer, selector, hierarchical, phase5_reuse, sparse_attention）
│   ├── adapters/              # モデル別Adapter（base, qwen3, hybrid; LFM2.5 MoE / Gemma 4 はここへ追加）
│   ├── cache/                 # CandidateCache, HFKiviCache, Static/Paged/Warm KV管理
│   ├── kernels/               # torch_reference, Triton/CUDA/HIP Sparse Decode/Prefill/Indexer/Selection
│   ├── training/              # 凍結Backbone蒸留（distillation, hierarchical, recall, streaming/multimodal）
│   ├── eval/                  # NLL, retrieval, recall_grid, multimodal eval, profile_stages, e2e_benchmark
│   └── utils/
├── configs/
├── data/
├── tests/
└── runs/
```

Coreの概念的な契約:

```text
Q: [B, Hq, Tq, D]
K: [B, Hkv, Tk, D]
V: [B, Hkv, Tk, Dv]   # 標準二重保持KVに加え、共有射影キャッシュからの選択的K/V再構成経路もAdapter/Cache契約で許容
query_positions, key_positions, valid_or_native_mask, segment_or_modality_ids
indexer_state, candidate_state (optional)
  -> attention_output, selected_positions, diagnostics
```

Indexerには独立した射影のための入力（Adapterから渡すhidden stateまたは投影済み特徴）を定義する。Coreの契約とCacheの寿命・所有権・Graph Replay時のバッファ非破壊性をテストで固定する。Attention出力のレイアウト、scale、Head対応も明示する。

## 5. 実験ロードマップ

### 5.1 基盤確立フェーズ（Phase 0〜7：完了・Gateおよび失敗記録保全）

| Phase | 実験 | 状態・主要成果物 |
|---|---|---|
| 0 | 無改造Dense・Adapter一致・観測器 | **完了（Gate 0）**: `Qwen3-0.6B` 基準品質・層別統計 |
| 1 | Oracle token/block sparse | **完了（Gate 1）**: `r=4, K=512` 選定、層間Recall診断 |
| 2 | DSA型token Indexer (`r=1`) | **完了（Gate 2）**: 3-seed 学習可能な対照モデル |
| 3 | QSA型block Indexer (`r=4`) | **完了（Gate 3）**: H1支持（同予算で検索対象 `4x`・Indexer KV `2x` 削減） |
| 4 | CSA2型階層検索・候補共有・GAD | **完了（Gate 4）**: `g=2` / GAD `g=4, C=2048, sink=1` 3-seed合格 |
| 5 | 最終Top-Kの選択的再利用・適応共有 | **完了（Gate 5）**: `p5_selective_reuse_g4` / `p5_adaptive_reuse_g4` 合格（一律再利用は不合格記録） |
| 6 | KV共有・圧縮・KIVI量子化 | **完了（Gate 6）**: Fused Triton KIVI `K8V4`/`K4V4` で32K Peak VRAM `-42.6%` かつ `[T2]` 合格（6a/6b/単純6cは不合格記録） |
| 7 | Sparse kernel最適化・複数系統移植 | **完了（Gate 7）**: 32K Decode `1.66x` / KIVI `1.39x`、`Qwen3`/`Qwen3.5`(GDN)/`LFM3`(Conv+SWA) 封印 `test.jsonl` `[T1]–[T4]` 評価完走 |

### 5.2 超長文・並列・MoE・マルチモーダルQAT統合フェーズ（Phase 8A〜11：現行マスター計画）

各Phaseの詳細仕様・アブレーション優先順位・依存グラフは **[docs/hhsa_phase8_11_roadmap.md](docs/hhsa_phase8_11_roadmap.md)** を参照すること。

| Phase | 研究トラック / 対象 | 主な検証内容とGate目標 |
|---|---|---|
| **8A** | 既存基盤完成・精密Profiler | `Qwen3.5-9B` E2E修正、未コミットGraph/GAD+Recall監査、Partial RoPE・`LFM3` Gate-aware/Layer 18先行診断、15項目Profiler、新評価分割作成 |
| **8B** | 長文検索品質（`4K → 256K`） | Online LSE Streaming（メモリ削減）＋Query Sampling/Restricted Teacher（計算量削減）、GAD+Recall統合、Super-block 2段検索、層別Adaptive `K/C`、独立候補（Grouped Per-head KL / Shared LSE / Max-Max / 圧縮・選択粒度分離） |
| **8C** | カーネル最適化（主要独立トラック） | INT8 Indexer（Tensor Core；PTQ未達時はIndexer-only QAT）、Score+Top-K融合、**`D=512` Sparse Decode（二重保持KIVI対照 vs 新規 `Shared-Projection KV` 融合再構成）**、**2D Block-Sparse Prefill**、GPU別最適化 |
| **8D** | 並列実行最適化（主要独立トラック） | 2〜3 Stream非同期実行、FFN/MoE中の次Global層Lookahead Prefetch、Double Buffer、モデル全体CUDA/HIP Graph、必要時のCP/TP |
| **8E** | MoE互換性の先行実証 | `LiquidAI/LFM2.5-8B-A1B-Base`（4K→128K）：凍結Router/Expert維持、Router変動診断、Graph＋MoE×Lookahead重複実行 |
| **9** | **256K対応統合基盤** | 合格技術のみの統合アブレーション、HBM優先（A800 80GB基準；32GB GPUは保証せず実測Gate判定）KV階層、256K品質×TTFT/Decode/E2E×VRAMの同時実証 |
| **10A** | Gemma 4 E2B QAT先行 & **12B Unified** | **E2BでのQAT 3形態（通常BF16 / `qat-q4_0-unquantized` / 実 `Q4_0` 等）×Dense/HHSA比較・Indexer移植性（必要時の実量子化再蒸留）・INT8 Indexer PTQ/QAT＋KIVI統合・Text/Image/Audio非劣性・128K速度/VRAM先行検証** ＋ **12B/26B最小構成・部分層テスト（`attention_k_eq_v=true` 等）** → `Gemma 4 12B QAT` Unified Adapter・**画像内双方向Mask保全** |
| **10B** | マルチモーダルIndexer蒸留 | Modality-aware Indexer（境界不跨ぎ `r=4`）、Text/Image/Video/Audio 7段階Curriculum（評価データ汚染禁止・300GB適合Streaming） → **主目標A完成** |
| **10C** | **Gemma 4 26B A4B QAT統合** | Global 5層別Oracle/Adaptive `K/C`、QAT 4条件対照（BF16/実低ビット × Dense/HHSA）、MoE×256K品質・速度・VRAM実証 → **主目標B完成** |
| **11** | Context Extrapolation（発展研究） | 256K完成後に **384K / 512K** 外挿検証（RoPE整合・9条件比較・Level 1安定推論 → Level 2検索 → **Level 3実タスク性能向上**） |

## 6. Phase 0 — 基準モデルと観測器（完了・仕様保全）

### 固定する条件

| 項目 | 初期値 |
|---|---|
| モデル | `Qwen/Qwen3-0.6B-Base` |
| 構造 | 28層、Q Heads=16、KV Heads=8、hidden=1024、head dim=128（configで再確認） |
| 実験長 | 2,048 → 4,096 → 8,192 → 16,384 → 32,768 |
| 精度 | BF16対応GPUを推奨、FP32小規模参照 |
| バッチ | 1から開始 |
| seed | 42、43、44 |

環境は実機を確認して決める。GPUがない場合はCPU上の小規模FP32テストまでを優先する。長文GPU実験は利用可能なVRAMと承認済み予算に合わせる。既存環境を無断で変更せず、互換性を確認した実バージョンを固定する。モデル、Tokenizer、Processor、データはrevision/commitを固定する。

### 実行順序（新ホスト導入時も準用）

1. 公式モデルとTokenizer（マルチモーダル時はProcessor）を固定revisionで読み込み、有限なlogitsを確認する。
2. 無改造モデルとDense Adapter経由の出力（PrefillおよびCache付きDecode）を比較する。
3. 観測用実装またはStreaming処理でマスク後のAttention分布を収集する。全層の巨大な行列は同時保存しない。
4. 無改造モデルの基準品質、長文検索、層別統計を保存する。
5. 速度測定用にはFlashAttention/SDPA等の最適化済みNative Denseを別途使用する。

**Gate 0:** Dense一致、因果性（マルチモーダル時はNative Mask一致）、Prefill/Decode一致試験が合格し、基準メトリクスと実験環境が保存されていること。

## 7. Phase 1 — Oracle Sparse Attention（学習なし・新ホスト診断共通）

各層の現在の入力からDense Attention確率を算出し、Head平均を教師分布 `a[l,i,j]` とする。疎化した出力を次層へ伝播させる。未改造モデルの固定ログから選ぶ方式は、別の診断実験として扱う。

- Token Oracle / Block Oracle（完了済みブロックのsumまたはmax pooling）を比較し、末尾の観測済み未完了ブロックおよび設定された必須Sinkを必須参照とする。厳密な同予算比較ではその分をKから控除する。
- 同一予算下のランダム選択、直近K、Denseを対照にする。K未満の有効位置しかない場合は全選択する。
- 層間共有の診断では前層候補集合 `C_l` と後続層理想集合 `S_m` について Jaccard、Candidate Recall、Attention Mass Recall（平均および下位5%）を保存する。**Global Attention層が少数（5〜8層）のハイブリッド/MoEモデル（`LFM2.5`, `Gemma 4 12B`, `Gemma 4 26B A4B`）では必ず層別Oracle診断から適切な予算 `K`（256Kでは `512/1024/2048/4096` 等）と共有可否を決定する。**

**Gate 1:** 品質基準を満たす疎化設定を少なくとも一つ選定し、層別・層間診断結果を保存する。

## 8. Phase 2–3 — 学習可能なIndexer（完了・基本設計保全）

Phase 2では `r=1`（歴史的対照）、Phase 3以降の全HHSA構成では **`r=4` 固定**を主条件とする。

- Indexer用Q/K射影は独立（標準初期値: Q Heads=4、K Heads=1、d=128、partial RoPE=0.5）。
- QSA型ではIndexer KeyをRoPE前に平均プーリング（または検証済みプーリング）し、正規化と位置処理を行う。スコアは複数Headの内積にReLUを適用し合計する軽量方式を基準とする。
- 既存Main AttentionのKVはトークン粒度（または二重保持KIVI / 検証済みの共有射影圧縮表現）を保持し、ブロック検索後に元のトークン位置へ展開して利用する（Indexer圧縮粒度とAttention選択粒度の分離はPhase 8Bの独立研究候補として扱う）。
- 学習は原則として **Backbone凍結の蒸留（KL＋必要に応じAnswer Mass / Decoy Margin等の検索補助損失）**で行い、勾配がIndexerのみに流れ凍結Backboneのハッシュが不変であることをテストする。万一Backboneの追加学習を行う場合は非破壊HHSAとは独立した対照条件として分離記録する。

**Gate 2 / Gate 3:** `r=1`（Gate 2）および `r=4`（Gate 3）が対照を上回り品質基準を満たすこと（達成・保全済）。

## 9. Phase 4 — CSA2型階層検索（完了・新ホスト適用規律）

Leader層が全体を検索して候補プール `C` を作成し、Follower層が自身のIndexer Q/Kで `C` 内を再ランキングして `K` を選ぶ。`C` は同一リクエスト・文書・Query位置（または因果的Query chunk）に厳格隔離し、グループ終端・リクエスト終了時に破棄する。

**Gate 4:** 独立QSAとDenseの双方に対して品質基準を満たし、候補Recallと検索スコア計算数の改善を保存すること（`g=2` および GAD `g=4, C=2048, sink=1` で達成・保全済）。

## 10. Phase 5 — 最終Top-K再利用（完了・少数Global層モデルへの適用規律）

比較方式: Full Search（全体検索）、Reindex（候補内再検索）、Reuse（前層の最終Top-K再利用）。事前診断とdev評価で合格した層ペアでのみ直接再利用を有効化する。全層一律の無条件再利用（`blanket_reuse`）は大幅劣化が確認されているため禁止する。Global Attention層が少数（5〜8層）のモデルでは、Amdahl上の実測壁時計短縮と品質非劣性がともに確認されない限り無理な層間直接再利用を強制しない。

**Gate 5:** 合格した層だけで直接再利用を有効にし、不合格ならPhase 4の構成を維持すること（`p5_selective_reuse_g4` / `p5_adaptive_reuse_g4` で達成・保全済）。

## 11. Phase 6 — KV最適化（完了および Gemma 4 K/V 射影共有への拡張規律）

- `Qwen3-0.6B` において、KIVI型非対称量子化（Key per-channel, Value per-token, `g=64, w=128, sink=4`）＋実キャッシュ置換＋E3+A1 Fused Triton Decodeにより、32K Peak VRAM `-42.6%` 削減と `1.39x` Decode高速化・封印 `[T2]` 品質合格を同時達成済み（Gate 6合格）。ゼロショット層間KV共有（6a）・Main KVブロック平均圧縮（6b）・単純per-token/head_dim量子化（旧6c）は不合格記録として保全し再実装しない。
- **Gemma 4（`attention_k_eq_v = true`）の正確な意味と拡張研究規律**: `modeling_gemma4.py` / `modeling_gemma4_unified.py`（`transformers==5.24.0` @ `eeee1109...`）において `attention_k_eq_v = true` は Global層の `v_proj` を省略して `k_proj` 出力を共有すること（K/V Projection Sharing）を意味し、後続の `k_norm`＋Proportional RoPE と `v_norm`（`with_scale=False`, RoPEなし）を経た最終 `key_states` と `value_states` は同一テンソルではない（標準Cacheは256K BF16で12B [`H_kv=1`]: `4.00 GiB`、26B [`H_kv=2`]: `5.00 GiB` の二重保持）。したがって、**通常の二重保持KIVIを比較対照として維持**しつつ、**共有射影表現を単一保持して選択トークンのみにK/V固有Norm・RoPE・逆量子化を融合適用する `Shared-Projection KV Cache` を新規研究候補**として実測評価する（単一保持・量子化容量は未検証の理論値として扱う）。

**Gate 6:** 実測 `kv_bytes_per_token` **および** 実測Peak VRAMの削減と品質基準を同一構成で同時に満たすこと。

## 12. Phase 7（完了）および Phase 8〜11（256K・並列実行・MoE・Gemma 4 QAT統合規律）

- **Phase 7（Gate 7完了・記録保全）**: `Qwen3-0.6B`（Pure GQA）、`Qwen3.5-0.8B`（GDN混在）、`LFM3-1.7B`（Short-Conv+SWA混在）の3系統で封印 `data/eval_corpus_v1/test.jsonl` 単回最終評価（`[T1]–[T4]`）まで完了しクローズ済み（長文蒸留の基礎仕様は [docs/long_context_indexer_training.md](docs/long_context_indexer_training.md) を保持）。`eval_corpus_v1/test.jsonl` は消費済みのため、**Phase 8以降のモデル選択・最終評価にはPhase 8Aで作成する新しい評価分割を使用する**。
- **Phase 8A〜11の実施規律**（詳細は [docs/hhsa_phase8_11_roadmap.md](docs/hhsa_phase8_11_roadmap.md) §5〜§8）：
  1. **プロファイル駆動と先行診断（Phase 8A）**: 15項目の段階別計測に基づきAmdahlの法則で最適化対象を決める。Partial RoPE監査および `LFM3` のGate-aware Oracle・Layer 18保護診断を低コスト先行診断候補として維持する。
  2. **段階的長文拡張とメモリ/計算量分離（Phase 8B）**: `4K → 8K → 16K → 32K → 64K → 128K → 256K` を段階的に進め、下位段階未達のまま上位の大規模学習へ進まない。Online LSE Streaming（メモリ削減）に加え、二次計算量を抑えるQuery Sampling・Candidate-restricted Teacherと実測学習コストを評価する（凍結KL蒸留時は不要な `lm_head` 計算を省く）。Grouped Per-head KL・Shared LSE・Max-Max Scoring・圧縮/選択粒度分離は独立研究候補として保全する。
  3. **カーネルと並列実行の両輪（Phase 8C / 8D）**: INT8 Indexer（Tensor Core確認必須；PTQ品質未達時はIndexer-only QAT）、Score+Top-K融合、`D=512` Sparse Decode（二重保持KIVI対照＋Shared-Projection KV融合再構成）、**FlashAttention型2D Block-Sparse Prefill**、および **2〜3 Stream非同期Lookahead＋モデル全体CUDA/HIP Graph** を独立検証してから統合する。
  4. **MoE先行実証とGemma 4段階統合（Phase 8E → 9 → 10A/B/C → 11）**: `LFM2.5-8B-A1B-Base` でMoE Router安定性とLookahead重複実行を先行確認する。Phase 10Aではまず `Gemma 4 E2B`（128K上限, `attention_k_eq_v=false`, Native層間KV共有20層）にて、**通常BF16・QAT未量子化（`qat-q4_0-unquantized`）・実量子化（`Q4_0` 等）の3形態×Dense/HHSA比較、QAT未量子化上で蒸留したIndexerの実量子化移植品質差測定（劣化時は実量子化Backbone上でIndexer再蒸留）、INT8 Indexer PTQ/QAT＋KIVI統合、およびテキスト・画像・音声の個別非劣性と128K実測速度・VRAM効率**を先行検証して12B/26B QAT統合の技術的前提を確立する。一方、E2Bで検証不能な機構（12B Unified固有構造、26B MoE、K/V射影共有 `attention_k_eq_v=true`、256K位置表現）は12B/26Bの最小構成・部分層テストおよび各実機統合段階（Phase 10A後半〜10C）で別途検証し、モダリティ混合蒸留（評価ベンチマーク汚染厳禁・300GB容量適合Streaming）を経て実低ビット推論で256Kを完成させた後、Phase 11（384K/512K外挿）へ進む。

## 13. 共通評価基準とマルチモーダル非劣性Gate

### データ管理と汚染防止

利用許諾・ライセンス・話者同意/個人情報条件を監査済みのテキスト（日・英・多言語・コード・数学）、画像、動画、音声データを用意する。`train / dev / test` を文書・書籍・メディア資産・話者単位で厳格分離し、**評価ベンチマーク（`MMMU`, `RULER`, `MRCR`, `LongBench` 等）の学習データ混入を厳禁**する。`dev` で構成を選択し、`sealed_test` は最終候補の単回確認にのみ使用する。

### 指標と合否判定原則

| 領域 / 指標 | 基準・判定原則 |
|---|---|
| テキスト token平均NLL / PPL | 対照との差 `<= 0.03 nats/token`（文書単位 paired bootstrap 95% CI 併記、PPLも同時報告） |
| 長文検索（Passkey / RULER / MRCR / Recall-Grid） | 識別可能課題におけるDense比の絶対低下 `<= 2.0 percentage points` |
| 画像・動画（VQA / OCR / Doc / Chart / Video QA） | 同一QAT実低ビットDense対照に対するタスク別非劣性（正式実験前に閾値を事前登録） |
| 音声（主に12B：WER / CER / 音声翻訳 / 音声QA / 複数Clip統合） | 同一QAT実低ビットDense対照に対する言語・タスク別非劣性（事前登録制） |
| Cross-modal（異種モダリティ根拠統合・Recall） | 離れた位置の画像・音声・テキスト根拠統合およびモダリティ別予算非独占の確認 |
| 診断指標（Mass Recall / Candidate Recall / Router一致率） | Recall平均 `>= 0.95` 目標（下位5%併記）。Router一致率はMoE劣化原因診断として記録 |
| 実測速度・メモリ（TTFT / Prefill / Decode / E2E / VRAM） | 長文Decode `1.2x` 以上を探索起点とし、**TTFT・Decode・E2E（P50/P95/P99）・Peak VRAMのPareto改善**で総合判定 |

- **モダリティ平均による相殺禁止**: テキスト性能の改善で音声や画像の悪化を相殺するような全モダリティ平均判定を禁止する。**各モダリティ・各コンテキスト長（256Kは生成予算控除後の実効長を明記）・主要タスクごとに個別合否**を判定する。
- **最終主要対照**: 最終成果物評価では **同一QATモデルの実低ビット形式Dense実行** を主要対照とする（QAT 4条件: BF16/実低ビット × Dense/HHSA を区別記録）。Native Dense自体の能力が低いタスクでは差分基準のみで実用性能達成とみなさず、必要に応じて最低絶対性能基準を併設する。

## 14. 必須テスト

- [ ] 全候補選択時のDense極限一致（FP32小規模: `atol=1e-5, rtol=1e-4` 初期値；BF16/QAT低ビットはNative実装差を基準化）
- [ ] 未来suffix変更時のprefix不変（Indexerスコア・選択位置・Streaming Teacher損失も対象）
- [ ] **Native Multimodal Mask（画像内双方向Attention・Global/SWAマスク）およびモダリティ境界不跨ぎ `r=4` ブロックの完全保全**
- [ ] padding・packed文書・バッチ間・リクエスト間の厳格隔離と終了時キャッシュ破棄
- [ ] ブロック境界、端数、空候補、Fully Masked Row、重複、短文、`K>=N` の処理
- [ ] GQA/MQA（Global `H_kv=1, 2`）、`head_dim=512`、K/V Head dim不一致、**`attention_k_eq_v=true`（K/V射影共有＋個別 `k_norm`+RoPE / `v_norm`）および Native層間KV共有（`num_kv_shared_layers`）** の出力shape・数値整合
- [ ] Prefillと逐次Decode（Dynamic/Static/Paged/圧縮KV Cache）の一致
- [ ] **CUDA/HIP Graph Replay・Double Buffering・Lookahead非同期実行時の出力一致とバッファ非破壊性**
- [ ] KL/Answer/MarginおよびOnline LSE Streaming Teacherの有限値、Chunk分割不変性、Indexerへの勾配、**凍結Backbone/MoE Router/Projectorの重みSHA不変性**
- [ ] 厳密学習再開（`trainer_state.pt`: optimizer/scheduler/RNG/cursor）の連続実行一致とSHA-256検証
- [ ] 最適化Kernel（INT8 Indexer、融合Selection、`D=512` Decode、2D Sparse Prefill、二重保持KIVIおよびShared-Projection KV融合再構成）と参照実装の数値一致、およびQAT未量子化蒸留Indexerの実低ビット推論移植時の品質差検証

未導入の機構のテストは対象Phaseまで延期してよいが、その機構を有効化して評価・学習する前に必ず実装・実行する。

## 15. 実験ログと作業報告

各runに固有IDを割り当て、設定・環境・固定SHA（`git_sha`, `model_sha`, `tokenizer_sha`, `dataset_sha`, `checkpoint_sha256`）・実測メトリクス（NLL/PPL、モダリティ別スコア、Recall、TTFT/Prefill/Decode/E2E P50/P95/P99、Peak VRAM/RAM、KV・Indexer容量内訳）を保存する。未計測値は `null` とし、ゼロや推定値で埋めない。失敗runも削除しない。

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

## 16. セッション開始時の作業指示（Phase 8A以降）

ユーザーから別の指示がない限り、現在の未完了最小タスク（**Phase 8A：既存基盤の監査・清算と15項目プロファイリング**）から順に進める。

- [ ] `STATUS.md`、`runs/phase8_mi300x/`、ローカルコード・テスト・GPU/ストレージ空き容量（主力300GB制約）を確認する。
- [ ] 未コミットのPhase 8資産（`Qwen3.5-9B` E2E config互換修正、StaticCache/Graph試作、GAD+Recall蒸留試作、回収チェックポイントSHA）を監査・テスト検証する。
- [ ] 15項目分離プロファイラとPhase 8–11用の新規評価データ分割を整備し、Gate 8Aを判定してからPhase 8B/8C/8D/8Eの個別タスクへ進む。

一度のセッションで未検証のまま複数Phaseを飛び越えたり、無承認で大モデル・大規模マルチモーダルコーパスのダウンロードや長時間有料GPU学習を開始してはならない。

## 17. 一次資料・参考実装

研究実装に利用する際は、必ず公式仕様・`config.json`・固定リビジョンを再確認すること。

- HHSA リポジトリ: <https://github.com/Rumia-Channel/HHSA>
- Gemma 4 Technical Report: <https://arxiv.org/abs/2607.02770>
- Gemma 4 12B QAT: <https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized>
- Gemma 4 26B A4B QAT: <https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized>
- LiquidAI LFM2.5-8B-A1B-Base: <https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base>
- LFM3 Technical Report: <https://arxiv.org/abs/2612.00514>
- MiniMax MSA / MSA2: <https://github.com/MiniMax-AI/MSA>
- MiniMax MFlashKV: <https://github.com/MiniMax-AI/MFlashKV>
- Qwen3-0.6B-Base: <https://huggingface.co/Qwen/Qwen3-0.6B-Base>
- Qwen3.8-Next Technical Report (QSA): <https://arxiv.org/html/2608.30320v1>
- DeepSeek-V4.1-Flash（CSA2）: <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash>
- NVIDIA RULER: <https://github.com/NVIDIA/RULER>
- リポジトリ内設計・監査仕様:
  - [Phase 8–11 マスター研究計画書](docs/hhsa_phase8_11_roadmap.md)
  - [Phase 6–7 現状監査・最適化ロードマップ](docs/hhsa_optimization_roadmap.md)
  - [長文 Indexer 蒸留仕様](docs/long_context_indexer_training.md) / [QSA先行実装調査](docs/qsa_long_context_distillation.md) / [層共有スケジュール分析](docs/hybrid_sharing_schedule_analysis.md)

## 18. 研究完了の定義

本研究の最終完了は、`Gemma 4 12B QAT HHSA`（主目標A）および `Gemma 4 26B A4B QAT HHSA`（主目標B）の両モデルが、**実際の低ビット推論ランタイム上で256Kコンテキスト・対象全モダリティの個別非劣性Gateと、実測速度・VRAM効率のPareto改善を同時に実証し、再現可能な成果物一式（重みSHA・Manifest・比較表・不合格記録・Model Card）が整備された状態**をもって判定する（その後、発展目標Phase 11のLevel 1〜3を判定する）。すべての候補技術を採用することは完了条件ではなく、棄却された仮説も再現可能な否定結果として記録する。

**最優先事項は、非破壊的な正しさ（因果性・Native Multimodal Mask・QAT/MoE保全）、再現性、統制された比較、モデル非依存性である。速度や複雑な機構の追加は、それらを損なわない範囲で行う。**
