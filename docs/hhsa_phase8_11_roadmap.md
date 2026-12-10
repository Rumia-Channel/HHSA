# HHSA Phase 8–11 マスター研究計画書
## 超長文（256K）・カーネル/並列実行・MoE・マルチモーダル QAT 統合研究

- 文書バージョン: 2.0
- 作成・改訂日: 2026-12-10
- 対象リポジトリ: `HHSA`（`https://github.com/Rumia-Channel/HHSA`）
- 基準コミット: `da1ff14`（Phase 0〜7 完結＋Phase 8 MI300X 部分成果物アーカイブ `2fb9fd9` 反映時点）
- 位置づけ: Phase 0〜7 完了後の**次期最上位マスター研究計画書**。先行する [`AGENTS.md`](../AGENTS.md) および [`docs/hhsa_optimization_roadmap.md`](hhsa_optimization_roadmap.md)（候補 A〜N・Wave 0〜3 監査記録）を継承・統合し、研究目標・不変条件・優先順位に差分がある場合は本計画および改訂版 [`AGENTS.md`](../AGENTS.md)（v2.0）を正本とする。**過去の Phase 0〜7 の合格 Gate 基準および不合格実験記録は一切事後変更しない。**

---

## 1. 研究の最終目的と成果物定義

HHSA の研究目標を、Phase 0〜7 で実証した「単体の移植可能な疎 Attention 機構のプロトタイプ」から、**既存の高性能マルチモーダル・MoE QAT モデルを非破壊的（Backbone 凍結）に最適化し、256K 超長文推論を単一〜少数 GPU で実用化する統合推論技術の完成**へと拡張する。

### 1.1 最終成果物（2 大フラッグシップ目標）

| 区分 | 目標モデル（ベース Host） | アーキテクチャ特性 | 必須達成要件 |
|---|---|---|---|
| **主目標 A** | **Gemma 4 12B QAT HHSA**<br>(`google/gemma-4-12B-it-qat-q4_0-unquantized`) | Unified / Encoder-free 密モデル（全 48 層、SWA:Global 混在、`global_head_dim=512`、`attention_k_eq_v=true`、テキスト・画像・動画・生音声統合） | ・**256K（262,144）コンテキスト**での品質・速度・VRAM 同時成立<br>・テキスト・画像・動画・**音声認識/理解**・日本語含む多言語・混合文脈の非劣性維持<br>・QAT 適応を活かした**実低ビット（`Q4_0` 等）Backbone 実行**＋INT8 Indexer＋`K=V` 整合圧縮 KV<br>・最適化 Sparse Prefill/Decode＋非同期並列実行 |
| **主目標 B** | **Gemma 4 26B A4B QAT HHSA**<br>(`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`) | Hybrid MoE（総 26B / 活性 ~4B、Global Attention 5 層＋SWA、`global_head_dim=512`、`attention_k_eq_v=true`、テキスト・画像・動画対応、ネイティブ音声非対応） | ・**256K（262,144）コンテキスト**での品質・速度・VRAM 同時成立<br>・テキスト・画像・動画性能および **MoE Expert Routing 特性・推論能力**の維持<br>・**実低ビット QAT Backbone/Expert 実行**＋層別 Adaptive `K/C`＋INT8 Indexer＋`K=V` 整合圧縮 KV<br>・MoE 演算と次 Global 層 Indexer/KV Prefetch の統合並列最適化 |

> [!IMPORTANT]
> **完了の定義**: チェックポイント（`indexer.pt`）の保存だけでは完成とみなさない。**実際の低ビット推論ランタイム上で、256K コンテキスト・マルチモーダル入力における品質非劣性・実測速度改善・実測 VRAM 効率を同一構成で同時確認した状態**を完成とする。

### 1.2 発展目標：Context Extrapolation（Phase 11）

主目標 A・B の 256K 対応が完成した後に限り、公式コンテキスト上限（256K）を超える **384K（393,216）/ 512K（524,288）** 推論を検証する。単なる OOM 回避（Level 1）や Needle 抽出（Level 2）にとどまらず、**256K に切り詰めたモデルより実タスク性能が向上すること（Level 3）**を最終到達目標とする。

### 1.3 明示的なスコープ外（Non-Goals）

研究開発リソースの分散と不変条件違反を防ぐため、以下は本研究のスコープから**明確に除外**する：

1. **PHOTON との差別化・共同アーキテクチャ研究**: 当面のスコープから完全除外する。
2. **Gemma 4 26B A4B への新規音声モダリティ後付け（Audio Encoder/Projector 追加学習）**: 公式 26B A4B はネイティブ音声非対応であり、新規モダリティの付与は「凍結 Backbone の非破壊最適化」という HHSA の本旨から外れる上、音声対応は主目標 A（12B Unified）で完全にカバーできるため、HHSA 本体トラックには含めない。
3. **凍結 Backbone / MoE Router / Expert Load Balancing 自体の重み改変**: 仮に Backbone Context Extension 等を対照実験として行う場合も、非破壊 HHSA 本線とは完全に分離した独立対照（Phase 11 条件 I）としてのみ扱う。

---

## 2. 改訂指示書の技術的吟味（採用・条件付き縮小・除外の判断根拠）

原案指示書の全項目を、**Amdahl の法則**、**Gemma 4 実機アーキテクチャ仕様**、**主力環境制約（NVIDIA A800 80GB ＋ 300GB ストレージ）**、および **Phase 0〜8A までの実測知見**に照らして精査し、以下の通り再設計した。

### 2.1 吟味で見出した最重要アーキテクチャ制約（原案への必須技術補完）

1. **Gemma 4 の `attention_k_eq_v = true`（`K == V` 共有表現）と標準 KIVI の構造的衝突**:
   - Gemma 4（12B / 26B A4B）の Global Attention 層（`global_head_dim = 512`）は、独立した `V` 射影を持たず正規化後 `K` を `V` として再利用（`K == V`）することで、ネイティブ状態で既に Global KV 容量を半減させている。
   - 一方、Phase 6 で合格した標準 KIVI（`Key: per-channel`, `Value: per-token` の 2 バッファ保持）をそのまま適用すると、本来 1 本で済む `K=V` テンソルを **2 本の異なる量子化軸で二重保持**してしまい、ネイティブ比の実メモリ削減率が半減（`K8V8` では単一 FP8/INT8 バッファに対し容量削減ゼロ）する。逆に単純な単一 `per-token` 量子化は Phase 6c（`p6c_int8`/`p6c_int4`）でチャネル外れ値により不合格となっている。
   - **改善策**: Phase 8C/9/10 では、**`K == V` 単一物理バッファを維持したまま `Q·K^T` の外れ値耐性と `P·V` 集約精度を両立する単一バッファ量子化（例: per-channel scale 吸収または小ブロック INT8/INT4＋recent/sink BF16 保持）**を設計・検証し、「ネイティブ単一 `K=V` バッファに対する実バイト削減」を Gate 条件とする。
2. **少数 Global Attention 層モデルにおける Amdahl 則と層間共有の再評価**:
   - `Qwen3-0.6B`（全 28 層が Full Attention）と異なり、`LFM2.5-8B-A1B`（24 層中 6 層）、`Gemma 4 12B`（48 層中 ~8 層）、`Gemma 4 26B A4B`（**全層中わずか 5 層**）は Global Attention 層が少数であり、間に 4〜5 層の SWA（窓幅 1024）や Short-Conv・MoE 層を挟む。
   - したがって、(a) 4K〜16K 短中距離では FFN/MoE/SWA が支配的であり、**64K〜256K 領域で初めて 5〜8 個の 512 次元 Global 層が計算・帯域の主ボトルネックとなる**。(b) 5 層の Global 層間で無理に Top-K 直接再利用（Phase 5）を行うと、計算削減幅が極小な一方で長距離検索精度を損なう（Phase 7 `LFM3` `[T4]` で実証済み）。
   - **改善策**: Global 層が 8 層以下のホストでは **独立 Indexer（`g=1`）または検証済み 1 段 Selective Reranking（`C1`）＋層別 Adaptive `K/C`＋コンテキスト方向 Super-block 2 段検索**を主軸とし、直接 Top-K 再利用は実測プロファイルで有意な壁時計短縮と品質無劣化が同時に確認された層にのみ限定する。
3. **256K 単一リクエストの実 VRAM 試算と SSD Offloading（MFlashKV 系）の位置づけ適正化**:
   - Gemma 4 の Global 層は 5〜8 層かつ `K == V` 単一バッファであるため、仮に `H_kv = 4..8, D = 512` としても 256K（`262,144` tok）の Global KV 容量は **BF16 で約 `5〜16 GiB`、低ビット圧縮時は約 `1.5〜8 GiB`** に収まる（SWA 層は窓幅 `1024` 固定のため全層合計 `< 0.5 GiB`、Indexer KV `r=4, d=128` は `< 150 MiB`）。`Q4_0` 重み（12B: `~7.5 GiB`, 26B: `~15 GiB`）と合算しても **A800 80GB（さらには 32GB 級 GPU）の HBM 内に単一リクエスト 256K が完全に常駐可能**である（※正確な層・Head 構成は固定 `config.json` ロード時に確定）。
   - **改善策**: Linux カーネルドライバや NVMe RDMA を要する **SSD Cold KV（MFlashKV 型）を 256K 単一推論の必須クリティカルパスから外し**、HBM Static/Paged KV を第一優先、Host RAM Warm KV＋Lookahead Prefetch を多セッション/384K–512K 拡張用、SSD Offload を任意発展課題へと階層化する。

### 2.2 原案項目の採否・優先度仕分け一覧

| 原案セクション / 項目 | 判定 | 吟味結果と改善後の扱い |
|---|---|---|
| **主目標 A（12B QAT 256K）・主目標 B（26B A4B QAT 256K）** | **採用（最優先）** | 実低ビット（`Q4_0` 等）実行・マルチモーダル非劣性・256K Pareto 改善を最終完了定義に固定。 |
| **26B A4B への音声追加研究トラック** | **除外（Non-Goal）** | 新規モダリティ追加は非破壊 HHSA の範囲外。音声はネイティブ対応の 12B Unified に集中。 |
| **Phase 8B 候補 17 項目のフラットな全総当たり** | **階層化・整理** | 17×3 seed 総当たりは計算予算を浪費するため、**Tier 1（必須中核 4 軸: GAD+Recall 統合、32K+ Sparse-trajectory/Streaming Teacher、層別 Adaptive `K/C`、Super-block 2 段探索）**と **Tier 2（未達時のみ投入する条件付き候補）**に分離。全 Head 独立 Top-K は KV 帯域悪化リスクゆえ GQA グループ単位以下に制限。 |
| **256K 蒸留での「Teacher Cache 保存・再利用」＆重複 6 項目** | **一部禁止・統合** | **300GB ストレージ環境での巨大 Teacher Cache ディスク保存は禁止**。重複項目を「**Online LSE Streaming Block-Teacher 逐次集約**」に一本化し、さらに **Backbone 凍結 KL 蒸留時の `lm_head` 計算スキップ**を追加して VRAM・計算量を大幅削減。 |
| **単一 GPU 内 6 本の細分化 CUDA/HIP Stream（§6.1）** | **スリム化（2〜3 Stream）** | 直列依存する `Indexer → Selection → Attention` を別 Stream に割ると Event 同期遅延増と Graph 破綻を招く。**`Main Compute Stream` ＋ `Lookahead/Prefetch Stream`（＋必要時 `H2D Transfer Stream`）**の実効 2〜3 Stream 構成へ整理。 |
| **中間検証機（`LFM2.5-8B-A1B` / `Gemma 4 E2B`）での過剰最適化** | **スコープ限定** | どちらも最終成果物へ至る**リスク低減用の中間踏み台（Stepping-stone）**と定義。`LFM2.5` での独自 MoE Grouped GEMM 開発や Expert Load Balancing 変更（不変条件違反）は行わず、Native MoE 保全・Router 変動診断・Lookahead 重複実行の実証に集中する。 |
| **FSDP/ZeRO 学習分散・独自フル Serving エンジン実装（§6.6, §6.8）** | **縮小・外部委譲** | Backbone 凍結ゆえ Optimizer State は `< 200 MB` で単一 80GB/192GB に収まる（複数 GPU は Data Parallel または 128K/256K Teacher の Context Parallel 時のみ使用）。Continuous Batching / Speculative Decoding 等は HHSA 内製を避け、`vLLM` / `SGLang` / `llama.cpp` 統合段階へ委譲。 |
| **マルチモーダル学習候補内の `MMMU` および TB 級生音声一括保持** | **汚染防止・Streaming 化** | **`MMMU` は評価ベンチマークであるため学習混入を厳禁**。300GB 容量制約に合わせ、大規模音声/動画コーパスは **Streaming / 軽量厳選 Shard（合計作業キャッシュ 30〜50GB 以内）**で運用する。 |

---

## 3. 研究の不変条件（Invariants）

[`AGENTS.md` §3](../AGENTS.md) の既存不変条件（モデル非依存 Core、厳密因果性、Dense 極限一致、参照実装と実測速度の分離）に加え、Phase 8〜11 全体を通じて以下を絶対条件とする：

1. **非破壊的 Backbone 凍結**: Backbone 重み、Q/K/V/O 射影、QK-Norm、FFN、**MoE Router・Expert 重み**、Short-Conv、**SWA（Sliding Window Attention）**、Per-Layer Embedding、および **既存 QAT モデルの量子化適応（Scale/Zero-point 構造）**を破壊しない。主な変更・学習対象は Global Attention 層に接続する Indexer、Cache、Selection、Kernel、Runtime Scheduler に限定する。
2. **Native Attention Mask とモダリティ境界の厳格保全**:
   - テキスト・音声の因果性だけでなく、**Gemma 4 固有の画像トークン内双方向（Bidirectional）Attention マスク**や Global/SWA 層別マスクの意味を 1 ビットも損なわない。
   - `r=4` Micro-block 圧縮は**モダリティ境界（`<text | image | video | audio>`）および文書境界（packed sequence）を絶対に跨がない**（端数はパディングまたは独立末尾ブロックとして隔離する）。
   - `-it`（Instruction-Tuned）モデルの Chat Template・Thinking 制御トークン・モダリティ区切り特殊トークンを維持する。
3. **QAT Float 実行と実低ビット推論の厳密な区別**: `*-qat-q4_0-unquantized` を BF16 で実行した結果と、実際に `Q4_0` 等の低ビット重み形式で推論した結果を混同しない。また Indexer 蒸留時の入力特徴分布と低ビット推論時の分布乖離を検証する。
4. **既存 Gate・失敗記録の保全と同一構成評価**: Phase 0〜7 の合格 Gate・封印 `test.jsonl` 記録・不合格ブラックリスト（[`docs/hhsa_optimization_roadmap.md` §4.2](hhsa_optimization_roadmap.md)）を保全する。**品質・速度・メモリ効率は必ず同一チェックポイント・同一ランタイム構成で同時検証**し、未実測値を達成済みと扱わない。

---

## 4. 既存候補 A〜N と新規研究項目の統合マッピング

先行ロードマップ（[`docs/hhsa_optimization_roadmap.md` §3](hhsa_optimization_roadmap.md)）の候補 A〜N に新規要素（O〜R）を統合し、Phase 8〜11 への配置を一元化する。

| ID | 技術候補 | 現時点の到達状態（`da1ff14` 時点） | 配置 Phase |
|---|---|---|---|
| **A** | 真の Sparse Attention カーネル（Decode / Sparse Prefill / `D=512`） | `D<=256` Triton Decode + KIVI E3+A1 完了。**`D=512`・2D Block-Sparse Prefill・Static Graph 本線統合は未完** | **Phase 8A, 8C** |
| **B** | Indexer キャッシュ・同期ゼロ化・StaticCache | `fast_runtime`（同期削減・BF16 Indexer）完了。リモート試作 `static_decode_graph.py` は未コミット | **Phase 8A, 8D** |
| **C** | 選択的層間候補共有（`follower_to_leader`） | `Qwen3.5-0.8B`/`LFM3` 完了、`Qwen3.5-9B` 20 文書 dev 確認済み。少数 Global 層（5〜8 層）最適化へ展開 | **Phase 8A, 8E, 10** |
| **D** | 長文 Indexer 蒸留・厳密再開・Streaming Teacher | D1 厳密再開・G2 8K 完了。リモート試作 `gad_recall_distillation.py` 未コミット。**4K→256K 段階蒸留・Online LSE Teacher が主課題** | **Phase 8A, 8B** |
| **E** | Main KV 量子化・`K=V` 単一バッファ圧縮・KV 階層 | KIVI `K8V4`/`K4V4` 32K 完了（`-42.6%` VRAM）。**Gemma 4 `K=V` 単一バッファ対応と Paged/Warm KV 階層が新規必須** | **Phase 8C, 9, 10** |
| **F / G** | 層別・Query 別 Adaptive Top-`K` / Adaptive `C` | 未実装。**256K（固定 `K=512` 限界打破）および Global 5 層モデル（26B A4B）で必須昇格** | **Phase 8B, 9** |
| **H** | コンテキスト方向 Super-block → Micro-block 多段階検索 | 未実装。**64K〜256K における Leader 全ブロック走査コスト削減の中核技術に昇格** | **Phase 8B, 8C, 9** |
| **I** | 時間方向 Candidate Reuse / Query-block 共有 | 未実装。64K〜256K Decode / Sparse Prefill と統合検証 | **Phase 8B, 8C** |
| **J** | 低ビット・軽量 Indexer（INT8 Key/Query・射影融合） | BF16 Indexer 完了。**256K で INT8 Indexer（Tensor Core 実利用）を必須昇格**、INT4/Pool-before-Proj は追加検証 | **Phase 8C, 9** |
| **K** | Dense / Sparse Hybrid Runtime | `prefill_mode="dense_sdpa"` 完了。短文 Dense / 長文 Sparse Prefill の自動切替へ拡張 | **Phase 8C, 9** |
| **L** | GQA Group 単位検索（KV 帯域非悪化範囲） | 未実装。Tier 2 条件付き候補（全 Head 個別 Gather は帯域悪化のため原則不採用） | **Phase 8B (Tier 2)** |
| **M** | QAT 実低ビット実行・Gemma 4 統合・外部ランタイム配布 | `E2B` 重み取得ログのみ。**主目標 A（12B QAT）・主目標 B（26B A4B QAT）・HF/GGUF/vLLM 対応へ本格展開** | **Phase 10A, 10C, 最終成果物** |
| **N** | 並列実行（Stream Overlap / Lookahead / Multi-GPU / Serving） | 未実装。**単一 GPU Lookahead 非同期実行＋必要最小限の Multi-GPU CP/TP を Phase 8D 独立トラック化** | **Phase 8D, 9** |
| **O** *(新規)* | **MoE 非破壊互換性・Router 変動診断・MoE×Lookahead** | 未実装。`LFM2.5-8B-A1B-Base` で先行実証後に `Gemma 4 26B A4B` へ統合 | **Phase 8E, 10C** |
| **P** *(新規)* | **Unified / マルチモーダル Adapter & Modality-aware Indexer** | 未実装。モダリティ境界保護・画像双方向マスク・テキスト/画像/動画/音声混合蒸留 | **Phase 10A, 10B** |
| **Q** *(新規)* | **384K / 512K Context Extrapolation & 位置表現整合** | 未実装。256K 完成後の発展研究（Level 1〜3 判定） | **Phase 11** |

---

## 5. フェーズ別研究開発ロードマップ（Phase 8A 〜 Phase 11）

### 全体依存関係（クリティカルパス）

```mermaid
flowchart TD
    P8A["Phase 8A: 基盤整備 & 15項目 Profiler\n(未コミット資産監査・9B Config修正・新Eval分割)"]

    subgraph CoreTracks["3大基盤研究トラック（並行推進・独立検証）"]
        P8B["Phase 8B: 長文検索品質 (4K→256K)\nOnline-LSE Teacher / Adaptive K,C / Super-block"]
        P8C["Phase 8C: カーネル最適化\nINT8 Indexer / Fused Top-K / D=512 & K=V / 2D Sparse Prefill"]
        P8D["Phase 8D: 並列実行最適化\n2-3 Stream / Lookahead Prefetch / Double Buffer / Graph / CP"]
    end

    P8E["Phase 8E: MoE先行実証\nLiquidAI/LFM2.5-8B-A1B-Base (4K→128K)"]
    P9["Phase 9: 256K統合基盤\n品質×速度×VRAM 同時評価・HBM/RAM KV階層"]
    P10A["Phase 10A: Gemma 4 Adapter\nE2B先行検証 → 12B Unified (Vision双方向Mask/Audio/QAT)"]
    P10B["Phase 10B: マルチモーダル蒸留\nModality-aware Indexer (Text/Image/Video/Audio 混合256K)"]
    TargetA(["主目標A完成: Gemma 4 12B QAT HHSA (256K)"])
    P10C["Phase 10C: MoE×Gemma 4 QAT統合\nGlobal 5層 Adaptive K,C / 実Q4_0推論 / MoE×Lookahead"]
    TargetB(["主目標B完成: Gemma 4 26B A4B QAT HHSA (256K)"])
    P11["Phase 11: 発展目標 Context Extrapolation\n384K / 512K (Level 1 → Level 2 → Level 3)"]

    P8A --> P8B
    P8A --> P8C
    P8A --> P8D
    P8A --> P8E

    P8B --> P9
    P8C --> P9
    P8D --> P9
    P8E --> P9

    P9 --> P10A
    P10A --> P10B
    P10B --> TargetA

    P8E --> P10C
    P9 --> P10C
    P10A --> P10C
    P10B --> P10C
    P10C --> TargetB

    TargetA --> P11
    TargetB --> P11
```

---

### Phase 8A：既存研究基盤の完成と精密プロファイリング

1. **未完了・未統合資産の清算（[`runs/phase8_mi300x/`](../runs/phase8_mi300x) 監査）**:
   - `e2e_benchmark.py` の `Qwen3_5Config`（ネストされた `text_config.vocab_size` 等）互換性バグを修正し、`Qwen3.5-9B-Base` のモデル全体 E2E 速度・VRAM 計測を完走させる。
   - `p8ab_rocm_pytest.json` に記録された未コミット実装（`static_decode_graph.py`、`gad_recall_distillation.py`、対応テスト）および回収済みチェックポイント（`r2_qwen35_9b_5m_s42/{indexer,trainer_state}.pt` ほか SHA-256 照合）のローカル実在を監査し、契約テスト合格後にクリーンに統合または再生成方針を確定する。
   - Host に応じた Native 高速化ライブラリ（FlashAttention、`flash-linear-attention`、`causal-conv1d` 等；`a4_qwen35_9b.log` で PyTorch fallback 警告を確認済み）を導入し、CUDA（A800 / RTX 5090）および ROCm（MI300X）の環境再現ロックを整備する。
   - 封印消費済みの `eval_corpus_v1/test.jsonl` とは完全に独立した **Phase 8–11 用の新規 `train / dev / sealed_test` 分割**（長文 256K 対応・重複排除 SHA 付き）を策定する。
2. **15 項目分離プロファイリング基盤の確立**:
   - `profile_stages.py` を拡張し、Main Attention / Indexer Projection / Key Compression / Indexer Scoring / Top-K・Top-C Selection / Candidate Cache / KV Cache Update / Quant・Dequant / FFN / MoE Router / Expert Dispatch・Combine / Expert GEMM / CPU-GPU Sync / H2D・D2H Transfer / Kernel Launch Overhead を個別計測可能にする。以降の全最適化優先度は Amdahl の法則と実測プロファイルから決定する。

**Gate 8A**: 全既存テスト＋新規統合テスト合格、`Qwen3.5-9B` E2E 完走、チェックポイント台帳確定、新規評価分割の SHA 固定、および基準プロファイル JSON の保存。

---

### Phase 8B：長文検索品質の改善（4K → 256K 段階拡張）

1. **コンテキスト長の段階的カリキュラム（下位未達のまま上位へ進まない）**:

   | 段階 | コンテキスト長 | 主な検証目的 | 移行条件 |
   |---|---:|---|---|
   | **L0 / L1** | 4K / 8K | 基礎蒸留・基準品質確認 | `ΔNLL <= 0.03`, Passkey/Recall 非劣性 |
   | **L2** | 16K | 現行 Sparse Prefill `g>=4` 品質劣化の解消 | GAD＋Recall 統合蒸留で 16K 基準達成 |
   | **L3** | 32K | 長文品質と Streaming Teacher の統合確認 | Online LSE Teacher と厳密一致＋品質合格 |
   | **L4** | 64K | コンテキスト方向多段階（Super-block）検索の検証 | Full Scan 比スコア対象削減＋Recall 維持 |
   | **L5 / L6** | 128K / **256K** | 超長文検索・Adaptive `K/C` 予算スケーリング（最終実用長） | Host Native 上限内で Oracle 診断→実学習合格 |

2. **256K 長文蒸留のメモリ最適化（全行列 Teacher 保持および巨大ディスクキャッシュ禁止）**:
   - 256K×256K Dense Teacher 行列（単層 16 Head FP32 で約 4 TiB）の実体化と、300GB ストレージを圧迫する Teacher Cache のディスク書き出しを禁止する。
   - **必須実装**: (a) **Online LSE Streaming Block-Teacher 集約**（Query Chunk × KV Tile 走査で LogSumExp と `r=4` ブロック確率質量を逐次集約し、メモリを `O(B · Hq · Q_chunk · N/r)` に抑える）、(b) **Evidence 重視＋一様ランダムの Query Row Sampling**（完全 Streaming Teacher・Sampled Teacher・Candidate-restricted Teacher の品質差を L2/L3 で定量比較）、(c) **層単位の逐次勾配更新・中間 Tensor 即時解放**、(d) **Backbone 凍結 KL 蒸留時の `lm_head` 計算完全スキップ**（`LM_NLL` 併用実験時のみ Chunked LM Head を使用）、(e) Packed Sequence 文書隔離対応。
3. **256K 向け多段階 Indexer と検索品質アブレーション（1 変数ずつ検証）**:
   - **Tier 1（必須中核）**: ① GAD/Selective 共有＋Answer Mass＋Decoy Margin 統合蒸留、② Sparse Trajectory 局所 Teacher 比較（32K+）、③ **コンテキスト方向 2 段探索（Super-block 粗検索 → Micro-block `r=4` 細検索）**＋定期 Full Search / 低信頼 Fallback、④ **層別・長さ別 Adaptive `K/C`**（256K で `K=512` 固定を前提とせず、`K ∈ {512, 1024, 2048, 4096}` を Oracle 診断から決定）。
   - **Tier 2（Tier 1 で残差課題がある場合のみ実施）**: Output-aware / Gate-aware Teacher、Candidate-restricted KL、Hard Negative Mining、Learned/Max Pooling、Temporal Candidate Reuse、GQA Group 別検索。

**Gate 8B**: Online LSE Streaming Teacher のチャンク不変性・省メモリ実証、および対象ホストの Native 上限（128K/256K）までの段階的品質基準（一般文 NLL＋長文複数根拠検索）達成。

---

### Phase 8C：カーネル最適化（独立主要研究トラック）

補助作業ではなく主要研究トラックとして推進し、**GPU Profiler（Nsight Compute / `rocprof`）による Tensor Core / Matrix Core 実稼働確認**と**モデル全体 TTFT・Decode・E2E 改善**を必須とする。

1. **Indexer Kernel**: BF16/FP16 融合（Q/K 射影＋RMSNorm＋Partial RoPE、Score＋ReLU＋Head 集約）に加え、**INT8 Key Cache・INT8 Query（`INT8×INT8 → INT32` Tensor Core 累積）＋効率的 Scale 配置**を主力化する（データ型変更のみの非 Tensor Core 実装は高速化とみなさない）。INT4 Indexer・Pool-before-Projection は品質非劣性確認付きの追加候補とする。
2. **Selection Kernel**: Scoring と Selection を個別計測した上で、Tile-local Top-K / Radix・Bitonic Merge による **Score＋Top-K 融合**、Top-C からの Top-K 直接抽出、GPU 上の重複排除と論理 ID → 物理 Page/Slot 直接変換、CUDA/HIP Graph 対応の固定形状 Bucket Buffer を実装する。
3. **Sparse Attention Decode Kernel（Gemma 4 必須仕様対応）**:
   - **Head Dim `64 / 128 / 256 / 512` 完全対応**（特に Gemma 4 Global Attention の **`D = 512`** におけるレジスタ圧・Split-K・Shared Memory/LDS 最適化を必須とする）。
   - **K/V Head Dim 不一致**および **Gemma 4 `attention_k_eq_v = true`（`K == V` 単一バッファ）直接参照・単一バッファ融合逆量子化**に対応し、Ragged Selection・Padding/Packed Sequence・Fully Masked Row・**Native Multimodal Mask** を正確に処理する。
4. **2D Block-Sparse Prefill Kernel（256K Dense Prefill ボトルネックの解消）**:
   - 過去に不合格だった 1-row/CTA gather Prefill は再試行しない。**FlashAttention 型 2D Tiling（Query-block 単位の疎ブロックマスク＋KV Tile 再利用＋Tensor Core MMA）**を構築し、Prefill 中の Indexer Cache 構築および Main KV 量子化書き込みを融合する。短文など Dense SDPA が優位な領域では **Hybrid Runtime** による動的切替を維持する。
5. **ハードウェア別 Auto-tuning**: **NVIDIA Ampere（A800 80GB）**、**AMD CDNA3（MI300X 192GB）**、**NVIDIA Blackwell（RTX 5090 等）** ごとに Tile Shape・Warp/Wavefront・Split-K・Occupancy を個別プロファイルし、単一 GPU の最適値を他 GPU へ盲目適用しない。

**Gate 8C**: FP32/BF16 参照実装との数値一致、256K における Dense Prefill ボトルネック解消（長文 TTFT 実測短縮）、および `D=512`・INT8 Indexer・融合 KV 逆量子化を含むモデル全体 E2E 速度向上。

---

### Phase 8D：並列実行最適化（計算量削減と直交する独立主要トラック）

1. **単一 GPU 内非同期 Stream と Lookahead 層間 Pipeline**:
   - 過剰な多 Stream 分割を避け、**`Main Compute Stream` ＋ `Lookahead/Prefetch Stream`（＋必要時 `H2D Warm-KV Stream`）**を CUDA/HIP Event で最小同期接続する。
   - **層間 Lookahead**: 層 `L` の重厚な FFN / MoE Expert GEMM 実行中に、後続 Global Attention 層（1〜2 Global 層先）の Indexer 先行予測または KV Prefetch をオーバーラップさせる。未確定 Hidden State に対しては、**品質を一切変えない Prefetch-only 方式（Leader 候補や先行特徴で HBM/SRAM へ先読みし、実層到達時に厳密選択）**を基本とし、Trained Lookahead は品質非劣性が証明された場合のみ採用する。
2. **Double/Triple Buffering と CUDA/HIP Graph モデル全体適用**:
   - In-flight Buffer と計算中 Buffer を分離し、Request Reset・Graph Replay 時の非汚染を保証する。
   - `StaticCache`・GPU 常駐 Position・固定形状 Bucket Selection・Graph-safe Quantization/Routing を統合し、単一 Kernel ではなく**モデル全体 Decode ステップの Graph Coverage**を最大化する。
   - **GPU リソース競合の定量評価**: SM/CU 使用率・HBM 帯域飽和・Stream Overlap 率・**Critical Path 短縮幅**を計測し、HBM 帯域競合で逆効果となる並列化は不採用とする。
3. **複数 GPU 並列化（必要条件時のみ適用）**:
   - 単一 GPU で収まる処理に複数 GPU を強制しない。128K〜256K の高速 Teacher 生成や超大型構成に限り、**Frozen Backbone を活かした省メモリ Data Parallel / Context Parallelism**（推論時は各 GPU ローカル Top-K ＋ Global Score & Online Softmax Merge による全 KV 転送回避、MoE 時は必要に応じ TP/EP）を単一 GPU 対照との数値一致確認付きで導入する。

**Gate 8D**: 逐次実行と完全同一出力（または規定許容差内）を維持した上で、実測プロファイル上の Critical Path およびモデル全体 TPOT / TTFT を有意に短縮すること。

---

### Phase 8E：`LiquidAI/LFM2.5-8B-A1B-Base` による MoE 互換性の先行実証

Gemma 4 26B A4B へ進む前に、軽量 Hybrid MoE ホスト（`LiquidAI/LFM2.5-8B-A1B-Base`：総 ~8.3B / 活性 ~1.5B、全 24 層＝Full Attention 6 層＋Short-Conv 18 層、32 Experts / Top-4、Q/KV Heads `32/8`、Native 上限 `128,000`、Revision 固定必須）を用いて MoE 固有リスクを切り分ける。

1. **非破壊 MoE Adapter と段階検証**: Native Short-Conv Cache および Native Router/Expert 重みを完全凍結したまま Full Attention 6 層のみを HHSA 化する。評価長は `4K → 8K → 16K → 32K → 64K → 128K`（Native 上限内）で段階実施する。
2. **MoE 固有の品質・Routing 変動診断**: 疎 Attention による微細な Hidden State 変化が下流 Router に与える影響を定量化する（Router Logit 差、Expert Top-4 一致率・Jaccard 類似度、Routing Margin、Expert Load 偏り・稀少 Expert 選択変化、および NLL / Passkey / Multi-hop / コード・数学推論）。※ Routing 完全一致自体は必須 Gate としないが、品質劣化時の原因特定指標とする。
3. **スコープ規律（踏み台モデルとしての境界）**: 本モデル専用の独自 MoE GEMM 新規開発や Load Balancing 改変は行わず、Native/既存最適化 MoE 実行を維持した上で **Graph 対応**と **MoE Expert 演算中の次 Global 層 Indexer/KV Lookahead 重複実行**を実証する。

**Gate 8E**: `LFM2.5-8B-A1B-Base` にて 128K までの品質基準（`ΔNLL <= 0.03`, 長文検索非劣性）、Router 崩壊なし、および Graph＋Lookahead による実測 E2E 高速化を確認。

---

### Phase 9：256K 対応統合基盤の確立

Phase 8A〜8E で**個別合格した技術のみ**を選抜し、1 機構ずつの統合アブレーションによって 256K 標準ランタイムを確定する（不合格または効果極小の候補は記録して除外する）。

1. **256K 統合スタック**: 超長文多段階 Indexer（INT8）＋層別 Adaptive `K/C`＋`D=512` & `K=V` 対応 Sparse Decode＋2D Block-Sparse Prefill（Hybrid 切替付き）＋Static/Paged KV＋CUDA/HIP Graph＋非同期 Lookahead＋MoE/Multimodal Adapter 契約。
2. **現実的な KV メモリ階層**: ① **HBM Hot KV（第一優先：A800 80GB 内で 256K 単一推論を完結）** → ② **Host RAM Warm KV＋圧縮転送・非同期 Prefetch（複数リクエストまたは超大容量時）** → ③ SSD Cold KV（256K 必須要件とせず、必要時のみの拡張オプション）。Request 単位の Cache Isolation と重複取得排除を徹底する。
3. **256K における品質・速度・メモリの同時評価**: 単なる生成完走や OOM 回避を合格としない。入力＋生成予算＝256K 以内の条件で、複数根拠検索・分散情報統合・長文コード/文書/対話・多言語課題の品質と、**TTFT・Prefill tok/s・Decode tok/s・E2E Latency（P50/P95/P99）・Peak VRAM/RAM・KV 容量・1 Token 転送量・Cache Hit/Fallback 率**を同時計測する。

**Gate 9**: 256K コンテキストにおいて品質非劣性と Pareto 効率改善（TTFT・Decode・E2E・Peak VRAM）を同一統合ランタイム上で実証。

---

### Phase 10A：Gemma 4 E2B 先行検証および 12B Unified Architecture 対応

1. **E2B による Gemma 4 固有機構の先行検証**: 回収ログ（`dl_gemma4.py`）で確認済みの `google/gemma-4-E2B` / `gemma-4-E2B-it-qat-q4_0-unquantized`（128K 上限）を軽量検証機とし、**`attention_k_eq_v=true`（`K=V`）**、**512 次元 Global Attention**、Global/SWA 混在マスク、Proportional RoPE、Per-Layer Embedding、Multimodal Processor の契約一致を高速に検証する（※ E2B は分離 Encoder 構成かつ 128K 上限であるため、E2B の結果をそのまま 12B/26B へ外挿しない）。
2. **主目標 A 基盤：`google/gemma-4-12B-it-qat-q4_0-unquantized`（Unified Architecture）**:
   - Encoder-free Unified 構造におけるテキスト・画像パッチ・16kHz 音声波形フレームの入力射影、モダリティ境界トークン、位置情報、および共有 Backbone への接続契約を実装・検証する。
   - **最重要検証**: 画像トークン領域の **Native 双方向（Bidirectional）Attention マスク**を因果マスクや `r=4` ブロック集約で誤って破壊しないこと、および QAT 済み Backbone の実低ビット実行経路との整合性を単体・結合テストで固定する。

**Gate 10A**: Gemma 4 12B Unified において、テキスト・画像・動画・音声それぞれの単一/混合入力で Dense 極限一致・マスク完全一致・Prefill/Decode キャッシュ一致を達成。

---

### Phase 10B：マルチモーダル Indexer 蒸留（Modality-aware HHSA）

テキストのみ学習した Indexer でマルチモーダル完成とみなすことを禁止し、凍結 Backbone 上で全対象モダリティを含む段階蒸留を行う。

1. **300GB ストレージ制約とライセンス・汚染防止に適合したデータ設計**:
   - **厳格な監査と汚染防止**: 利用前に全データセットの現行ライセンス・学習利用許諾・話者同意/個人情報を監査し、**評価専用ベンチマーク（`MMMU`, `RULER`, `MRCR`, `LongBench` 等）の学習混入を厳禁**する。300GB ディスク制約を守るため Streaming / 厳選 Shard 方式（ローカル作業キャッシュ 30〜50GB 以内）を採用する。
   - **対象領域（学習分割のみ使用）**:
     - **テキスト**: 英・日・多言語の一般/学術文書、数学、コード、長文複数根拠 QA、長対話履歴。
     - **画像・動画**: Captioning、VQA、OCR、文書・表・図解理解（COCO, VQAv2, TextVQA, DocVQA, ChartQA 等の train split のみ）、複数画像比較、Native Processor 準拠フレーム列の Temporal Reasoning、長文テキスト＋画像/動画混合。
     - **音声（主に 12B 対象）**: 英・日・多言語 ASR、音声翻訳、音声 QA・内容理解（Common Voice, FLEURS, LibriSpeech, ReazonSpeech, JSUT 等の許諾確認済み train サブセット）。**Native Audio Clip 上限を超える長時間音声は無条件連続入力せず、許容 Clip 単位に分割して長文 Context 内に複数 Clip 配置する方式**で複数 Clip 間情報統合・固有名詞/数値検索を学習・評価する。
2. **7 段階マルチモーダル混合 Curriculum**:
   `① テキスト基礎 → ② 画像＋テキスト → ③ 音声＋テキスト → ④ 動画＋テキスト → ⑤ 複数モダリティ混合 → ⑥ 長文 Cross-modal Recall（Answer Mass / Margin） → ⑦ 256K 統合適応`。配分はサンプル数ではなく、**モダリティ別 Token 数・Teacher 計算量・Evidence 数・Query 位置・Context 長**で正規化する。
3. **Modality-aware Indexer 設計**:
   - **モダリティ境界不跨ぎ `r=4` Micro-block**＋特殊/区切りトークン保護を必須基本契約とする。
   - 大量の画像・音声トークン存在時にテキスト側が検索予算 `K` を独占しないこと、逆に全画像・音声トークンを無条件保護して疎化が崩壊しないことを検証し、必要に応じて Modality-aware Teacher / Pooling / モダリティ別最低保証付き Adaptive `K/C` を独立アブレーションで導入する。

**Gate 10B（主目標 A 完成判定へ直結）**: `Gemma 4 12B QAT HHSA`（実低ビット推論・256K）が §6 の全モダリティ個別非劣性 Gate と速度・VRAM Pareto 改善を同時達成。

---

### Phase 10C：`Gemma 4 26B A4B QAT` 統合（主目標 B の完成）

対象：`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`（Phase 8E の MoE 知見と Phase 10A/10B の Gemma 4 マルチモーダル知見を統合）。

1. **Global 5 層構造への特化適応**: 26B A4B は Global Attention が 5 層のみであるため、安易な層間直接再利用を排し、**全 5 層の層別 Oracle 診断と層別 Adaptive `K/C`** を必須とする（`LFM2.5` での成功を自動外挿しない）。
2. **非破壊 MoE × QAT 実低ビット統合**: Native MoE Router・凍結 QAT Expert の**実際の低ビット量子化推論**、`K=V` 512 次元 Sparse Attention Kernel、INT8 Indexer、単一バッファ圧縮 KV、Graph、および Expert 演算と Lookahead の並列実行を統合する。
3. **QAT 4 条件厳密対照**:
   - ① `BF16（QAT-unquantized）Dense` vs ② `BF16（QAT-unquantized）HHSA`
   - ③ **`実低ビット（Q4_0 等）Dense`（最終主要対照）** vs ④ **`実低ビット（Q4_0 等）HHSA`（最終成果物）**
   - 必要に応じて INT8/INT4 Indexer および KV 圧縮ビット幅の独立比較を併記する。

**Gate 10C（主目標 B 完成）**: `Gemma 4 26B A4B QAT HHSA`（実低ビット推論・256K）が同一低ビット Dense 対照に対し、テキスト・画像・動画・Cross-modal・MoE 推論能力の個別非劣性と、256K E2E 速度・VRAM の Pareto 改善を同時達成。

---

### Phase 11：384K・512K Context Extrapolation（256K 完成後の発展研究）

1. **問題の厳密な切り分け**: 「長さ設定上限の解除」「メモリ上限の克服」「Attention 計算量削減」「**未学習位置における RoPE/位置表現の外挿**」「追加文脈による実タスク性能向上」を混同しない（疎選択だけで RoPE 外挿崩壊は自動解決しない）。
2. **評価長と統制比較条件（A〜I）**:
   - 評価長：`256K (262,144)` / `384K (393,216)` / `512K (524,288)`（実入力長は生成予算を控除）。
   - 比較条件：`A: Native Dense 256K`、`B: HHSA 256K`、`C/D: 上限のみ解除した Dense / HHSA (384K/512K)`、`E/F: 同一 RoPE Scaling（Proportional RoPE / PI / NTK-aware 等）適用 Dense / HHSA`、`G: 256K 学習 Indexer そのまま外挿`、`H: 384K/512K 追加適応 Indexer`、`I: （必要時のみ独立対照）Backbone Context Extension`。Dense 512K が最大 GPU 構成でも OOM の場合は成立範囲を明記する。Main RoPE を変更した条件は純粋な HHSA 外挿効果と区別する。
3. **3 水準の成功判定（最終目標：Level 3）**:
   - **Level 1**: 384K / 512K で数値破綻・OOM なく安定推論できる。
   - **Level 2**: 256K より後方に配置された重要根拠や 256K 前後に跨る複数根拠を正確に検索・統合できる。
   - **Level 3（最終目標）**: 大規模リポジトリ理解・超長文 QA・長期対話・長文マルチモーダル検索において、**256K に切り詰めたモデル（A/B）より実タスク性能が統計的に向上し、かつ同長 Dense 外挿（E）に対し品質・速度・VRAM で優位**を示す。

---

## 6. 最終品質・性能 Gate（事前登録フレームワーク）

既存のテキスト基準（**`ΔNLL <= 0.03 nats/token`**、解ける検索課題での **`ΔEM >= -2.0 pp`**、文書単位 paired bootstrap 95% CI 併記）を維持した上で、マルチモーダル・超長文用の評価体系を以下の通り定める（※ 各タスクの具体的数値閾値は Phase 10 本実験開始前に Native QAT Dense ベースライン測定と同時に事前登録して固定し、事後変更を禁じる）。

| カテゴリ | 主要評価指標・ベンチマーク群 | 合否判定の絶対原則 |
|---|---|---|
| **1. テキスト・推論** | NLL / PPL、Passkey、RULER、MRCR、LongBench 系、Recall-Grid、長文コード・数学（GSM-Infinite 等）・多言語（日本語含む）理解 | ・**同一 QAT モデルの実低ビット Dense 実行**を主要対照とする。<br>・**モダリティ間平均による相殺禁止**: テキスト改善で音声や画像の悪化を相殺する総合平均判定を禁じ、**各モダリティ × 各コンテキスト長 × 主要タスクごとに個別非劣性**を判定する。<br>・Native Dense 自体の正答率が識別不能水準に低い課題は分離し、差分基準だけで「実用性能達成」と主張しない（必要に応じ最低絶対性能基準を併設）。 |
| **2. 画像・動画** | VQA Accuracy、OCR Accuracy、Document QA、Chart QA、複数画像比較、動画 Temporal QA、画像根拠 Block Recall | 同上（画像内双方向マスク維持・高解像度/複数フレーム長文混合を含む）。 |
| **3. 音声（主に 12B）** | WER / CER（英・日・多言語）、音声翻訳品質（BLEU/COMET 等）、音声 QA・内容理解、**複数音声 Clip 間情報統合・固有名詞/数値検索** | 同上（長時間音声の複数 Clip 配置条件を含む）。 |
| **4. Cross-modal** | 画像×テキスト、音声×テキスト、画像×音声の情報統合、長文内の離れた位置にある異種モダリティ根拠の統合（Cross-modal Evidence Recall） | モダリティ間での検索予算独占が発生していないことを Recall 内訳で同時確認。 |
| **5. 速度・メモリ効率** | TTFT、Prefill tok/s、Decode tok/s（長文暫定目標 `>= 1.2x` 以上）、E2E Latency（P50/P95/P99）、Peak VRAM / Host RAM、Indexer/Main KV bytes/tok | 単一指標の局所最適化ではなく、**品質非劣性下での Prefill・Decode・E2E・Peak VRAM を含む Pareto 改善**として評価する。 |

---

## 7. 研究環境・計算資源・ストレージ運用方針

| 環境区分 | ハードウェア構成 | 主な役割と運用制約 |
|---|---|---|
| **主力環境** | **NVIDIA A800 80GB** ＋ **300GB ストレージ**（CUDA / PyTorch / Triton / FA / FLA） | 日常の Adapter 実装、4K〜64K 蒸留、12B QAT 推論・学習、26B A4B QAT 推論および AutoBatch Probe による学習可否検証。**300GB 制限を厳守**し、巨大生コーパスや Teacher Cache をローカル蓄積しない（Streaming / Sharded Corpus / 外部ストレージ活用）。 |
| **補助環境 1** | **RTX 5090（32GB / Blackwell）等** | 小〜中規模モデルの Blackwell 世代 Triton カーネル開発・レジスタ/Warp 最適化・Q4 256K 省 VRAM 推論実証。 |
| **補助環境 2** | **AMD MI300X（192GB / CDNA3）または複数 GPU** | 128K〜256K 超長文 Streaming Teacher 蒸留、26B A4B 大バッチ/長文学習、384K/512K Dense 対照実験、CDNA3 Matrix Core 最適化。有料外部 GPU 利用時は必ず事前承認を得る。 |

---

## 8. 最終成果物パッケージ仕様（モデル別必須整備項目）

主目標 A（`Gemma 4 12B QAT HHSA`）および主目標 B（`Gemma 4 26B A4B QAT HHSA`）の双方について、以下の全項目を揃えてリリース可能状態とする：

1. **モデル・設定・重み資産**: 固定 Host Model Revision、学習済み HHSA Indexer 重み（SHA-256 付き）、Indexer Config、層別 Adaptive `K/C` 設定、Layer Sharing Schedule、Quantization Metadata（Backbone Q4 / Indexer INT8 / `K=V` 圧縮 KV）、256K 推論設定、Multimodal Processor 互換設定。
2. **コード・ランタイム資産**: Native Multimodal/MoE Adapter、`D=512` & INT8 対応最適化 Triton/CUDA/HIP Kernel、CUDA/HIP Graph & Lookahead Parallel Runtime。
   - **提供形態**: ① **Hugging Face / PyTorch 標準統合（必須）**、② **GGUF / `llama.cpp` 対応拡張**および ③ **`vLLM` / `SGLang` 対応プラグイン**（標準 GGUF や既存エンジンが HHSA を直接解釈できると仮定せず、分離 Indexer 格納フォーマットと必要な Runtime 拡張を明示実装できたものから順次提供）。
3. **監査証跡・ドキュメント**: 学習 Manifest、評価 Manifest、同一構成での品質比較表・速度比較表・VRAM/Storage 内訳表、**全不合格実験の記録**、完全再現手順、ライセンス・帰属表示、Model Card。

---

## 9. 主要一次資料・参照リビジョン

実装・実験計画時は必ず以下の一次資料・公式 `config.json`・コミット SHA を直接確認し、未確認の仕様を仮定しない：

- **HHSA リポジトリ**: <https://github.com/Rumia-Channel/HHSA>
- **Gemma 4 Technical Report**: <https://arxiv.org/abs/2607.02770>
- **Gemma 4 12B QAT**: <https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized>
- **Gemma 4 26B A4B QAT**: <https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized>
- **LiquidAI LFM2.5-8B-A1B-Base**: <https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base>
- **LFM3 Technical Report**: <https://arxiv.org/abs/2612.00514>
- **MiniMax MSA / MSA2**: <https://github.com/MiniMax-AI/MSA>
- **MiniMax MFlashKV**: <https://github.com/MiniMax-AI/MFlashKV>
- **先行 HHSA 設計・監査資料**: [`AGENTS.md`](../AGENTS.md), [`docs/hhsa_optimization_roadmap.md`](hhsa_optimization_roadmap.md), [`docs/long_context_indexer_training.md`](long_context_indexer_training.md), [`docs/qsa_long_context_distillation.md`](qsa_long_context_distillation.md), [`docs/hybrid_sharing_schedule_analysis.md`](hybrid_sharing_schedule_analysis.md)
