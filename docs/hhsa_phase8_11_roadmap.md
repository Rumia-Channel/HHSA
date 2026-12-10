# HHSA Phase 8–11 マスター研究計画書
## 超長文（256K）・カーネル/並列実行・MoE・マルチモーダル QAT 統合研究

- 文書バージョン: 2.2（Phase 10A `Gemma 4 E2B` における QAT 適応・実低ビット推論・INT8 Indexer/KIVI・128K マルチモーダル先行統合検証の明示化）
- 作成・改訂日: 2026-12-10
- 対象リポジトリ: `HHSA`（`https://github.com/Rumia-Channel/HHSA`）
- 基準コミット: `fd628cd`（Phase 0〜7 完結 `da1ff14` ＋ Phase 8 MI300X 部分成果物アーカイブ `2fb9fd9` 反映）
- 一次実装照合リビジョン:
  - `huggingface/transformers` @ `v5.24.0`（commit `eeee11099135592f1d03c2871fbd3d8132e5a4d7`；`src/transformers/models/gemma4/modeling_gemma4.py` L1141–L1229、`src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` L323–L411）
  - `google/gemma-4-12B-it-qat-q4_0-unquantized` @ `b6ed86275a6a5735884e208bfed95b445a684ca2`
  - `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` @ `f1e06dc520982d9b9edd76859fdb7ab209449949`
  - `google/gemma-4-E2B-it` @ `4adf15748de9e1a0097b6274cee9c15836c41c37` / `google/gemma-4-E2B` @ `433813a669639fd7eaa83155828e9000ed357d53` / `google/gemma-4-E2B-it-qat-q4_0-unquantized` @ `6befbaca7398925921802abd1f277b495b78b738`
  - `LiquidAI/LFM2.5-8B-A1B-Base` @ `6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8`
- 位置づけ: Phase 0〜7 完了後の**次期最上位マスター研究計画書**。先行する [`AGENTS.md`](../AGENTS.md) および [`docs/hhsa_optimization_roadmap.md`](hhsa_optimization_roadmap.md)（候補 A〜N・Wave 0〜3 監査記録）を継承・統合し、研究目標・不変条件・優先順位に差分がある場合は本計画および改訂版 [`AGENTS.md`](../AGENTS.md)（v2.2）を正本とする。**過去の Phase 0〜7 の合格 Gate 基準および不合格実験記録は一切事後変更しない。**

---

## 1. 研究の最終目的と成果物定義

HHSA の研究目標を、Phase 0〜7 で実証した「単体の移植可能な疎 Attention 機構のプロトタイプ」から、**既存の高性能マルチモーダル・MoE QAT モデルを非破壊的（Backbone 凍結）に最適化し、256K 超長文推論を単一〜少数 GPU で実用化する統合推論技術の完成**へと拡張する。

### 1.1 最終成果物（2 大フラッグシップ目標）

| 区分 | 目標モデル（固定確認済 Host） | 公式 Config・一次実装仕様 | 必須達成要件 |
|---|---|---|---|
| **主目標 A** | **Gemma 4 12B QAT HHSA**<br>(`google/gemma-4-12B-it-qat-q4_0-unquantized`) | `gemma4_unified`（Encoder-free 密モデル、全 48 層＝Global 8 層 `{5,11,17,23,29,35,41,47}`＋SWA 40 層 `w=1024`、Q Heads `16`、**Global KV Heads `1`** / SWA KV Heads `8`、`global_head_dim=512` / SWA `256`、`attention_k_eq_v=true`、`num_kv_shared_layers=0`、上限 `262,144`、Text/Image/Video/Audio 対応） | ・**256K（262,144）コンテキスト**での品質・速度・VRAM 同時成立<br>・テキスト・画像・動画・**音声認識/理解**・日本語含む多言語・混合文脈の非劣性維持<br>・QAT 適応を活かした**実低ビット（`Q4_0` 等）Backbone 実行**＋低ビット Indexer（INT8 PTQ / 必要時 Indexer-only QAT）＋圧縮 Main KV Cache（二重保持 KIVI 対照および Shared-Projection KV 研究）<br>・最適化 Sparse Prefill/Decode＋非同期並列実行 |
| **主目標 B** | **Gemma 4 26B A4B QAT HHSA**<br>(`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`) | `gemma4` Hybrid MoE（総 26B / 活性 ~4B、`128` Experts / Top-`8`、全 30 層＝Global 5 層 `{5,11,17,23,29}`＋SWA 25 層 `w=1024`、Q Heads `16`、**Global KV Heads `2`** / SWA KV Heads `8`、`global_head_dim=512` / SWA `256`、`attention_k_eq_v=true`、`num_kv_shared_layers=0`、上限 `262,144`、Text/Image/Video 対応・ネイティブ音声非対応） | ・**256K（262,144）コンテキスト**での品質・速度・VRAM 同時成立<br>・テキスト・画像・動画性能および **MoE Expert Routing 特性・推論能力**の維持<br>・**実低ビット QAT Backbone/Expert 実行**＋Global 5 層の層別 Adaptive `K/C`＋低ビット Indexer＋圧縮 Main KV Cache<br>・MoE 演算と次 Global 層 Indexer/KV Prefetch の統合並列最適化 |

> [!IMPORTANT]
> **完了の定義**: チェックポイント（`indexer.pt`）の保存だけでは完成とみなさない。**実際の低ビット推論ランタイム上で、256K コンテキスト・マルチモーダル入力における品質非劣性・実測速度改善・実測 VRAM 効率を同一構成で同時確認した状態**を完成とする。

### 1.2 発展目標：Context Extrapolation（Phase 11）

主目標 A・B の 256K 対応が完成した後に限り、公式コンテキスト上限（256K）を超える **384K（393,216）/ 512K（524,288）** 推論を検証する。単なる OOM 回避（Level 1）や Needle 抽出（Level 2）にとどまらず、**256K に切り詰めたモデルより実タスク性能が向上すること（Level 3）**を最終到達目標とする。

### 1.3 明示的なスコープ外（Non-Goals）

1. **PHOTON との差別化・共同アーキテクチャ研究**: 当面のスコープから完全除外する。
2. **Gemma 4 26B A4B への新規音声モダリティ後付け（Audio Encoder/Projector 追加学習）**: 公式 26B A4B はネイティブ音声非対応であり、新規モダリティの付与は「凍結 Backbone の非破壊最適化」という HHSA の本旨から外れる上、音声対応は主目標 A（12B Unified）で完全にカバーできるため、HHSA 本体トラックには含めない。
3. **凍結 Backbone / MoE Router / Expert Load Balancing 自体の重み改変**: 仮に Backbone Context Extension 等を対照実験として行う場合も、非破壊 HHSA 本線とは完全に分離した独立対照（Phase 11 条件 I）としてのみ扱う。

---

## 2. 一次資料照合に基づく技術的吟味と設計規律

### 2.1 Gemma 4 の `attention_k_eq_v`・層間 KV Sharing・理論 KV 容量の正確な整理

`huggingface/transformers`（`v5.24.0` @ `eeee1109...`）の `modeling_gemma4.py`（L1154–L1229）および `modeling_gemma4_unified.py`（L336–L411）と各公式 `config.json` を直接照合した結果、以下の事実を厳密に区別して設計する：

1. **`attention_k_eq_v = true` は「K/V 射影の共有」であり、最終 `K == V` テンソル同一性ではない**:
   - Global 層（`not self.is_sliding`）で `attention_k_eq_v = true` の場合、`self.v_proj = None` となり線形射影出力 `p = self.k_proj(hidden_states)` が K 経路と V 経路で共有される（**K/V Projection Sharing**）。
   - しかし射影後、**Key 経路**には学習可能スケール付き `k_norm(p)` と Proportional Partial RoPE（`partial_rotary_factor=0.25, rope_theta=1e6`）が適用される（`key_states = apply_rotary_pos_emb(k_norm(p), cos, sin)`）のに対し、**Value 経路**にはスケールなし正規化 `v_norm(p)`（`with_scale=False`）のみが適用され RoPE は適用されない（`value_states = v_norm(p)`）。
   - そのため最終テンソルは **`key_states != value_states`** であり、標準の HF `cache.update(key_states, value_states, layer_idx)` は **K と V の 2 テンソルを二重保持**する。
   - したがって、：(a) **通常の二重保持 KIVI（`K` per-channel / `V` per-token 量子化）は Gemma 4 Global 層にもそのまま整合的に適用可能であり、主たる KV 圧縮比較対照として維持する**。(b) **単一物理バッファ化は既存の保証仕様ではなく、共有射影表現 `p`（または `v_norm(p)`）のみをキャッシュし、選択された `K_sel` トークンに対してのみ K/V 固有 Norm・Proportional RoPE・逆量子化をオンザフライ再構成する新規研究候補（`Shared-Projection KV Cache` ＋ 融合再構成 Kernel）**として定義・対照検証する。
2. **Native 層間 KV Sharing（`num_kv_shared_layers`）と層内 K/V Projection Sharing（`attention_k_eq_v`）の厳密な区別**:
   - **`Gemma 4 E2B`**（`433813a6...` / `6befbaca...`）は **`attention_k_eq_v = false`** かつ **`num_kv_shared_layers = 20`**（全 35 層中、後半 20 層が `shared_kv_states` を介して直前の非共有層の K/V を層間再利用する **Native Cross-Layer KV Sharing**；加えて PLE `hidden_size_per_layer_input = 256` 有効、上限 `131,072` = 128K）である。
   - 対照的に、**`Gemma 4 12B`**（`b6ed8627...`）および **`Gemma 4 26B A4B`**（`f1e06dc5...`）はいずれも **`attention_k_eq_v = true`** かつ **`num_kv_shared_layers = 0`**（層間 KV Sharing なし、PLE `hidden_size_per_layer_input = 0`、上限 `262,144` = 256K）である。
   - ゆえに **`E2B` では `attention_k_eq_v=true`（K/V 射影共有）、`gemma4_unified` の Encoder-free 射影、26B の MoE（128 Experts Top-8）、および 256K 位置表現は検証不能**である。これら E2B 非搭載機構の単体・契約検証には、**12B / 26B の最小構成（縮小 `Gemma4UnifiedConfig` / `Gemma4Config`）または実重みの部分層テスト**を使用する。
3. **公式 Config に基づく 256K（`N = 262,144`）理論 KV 容量と HBM 優先・32GB 実測 Gate**:

   | モデル（固定 Revision） | Global / SWA 層構成 | 標準 BF16 二重保持 Global KV（`256K`） | SWA KV（BF16 二重保持, `w=1024`） | 単一保持 / 量子化 KV 容量の扱い |
   |---|---|---|---|---|
   | **Gemma 4 12B QAT**<br>(`b6ed8627...`) | Global **8 層**（`H_kv=1, D=512`）<br>SWA **40 層**（`H_kv=8, D=256`） | **`4.00 GiB`** (`4,294,967,296 B`, `16,384 B/tok`) | `320.00 MiB` (`335,544,320 B`) | Shared-Projection 単一 BF16（理論 `2.00 GiB`＋メタデータ）、二重保持 KIVI（`K8V4`/`K4V4`）、量子化 Shared-Projection はいずれも**未検証の理論値**として扱い、実測 Peak VRAM と品質 Gate で判定する。 |
   | **Gemma 4 26B A4B QAT**<br>(`f1e06dc5...`) | Global **5 層**（`H_kv=2, D=512`）<br>SWA **25 層**（`H_kv=8, D=256`） | **`5.00 GiB`** (`5,368,709,120 B`, `20,480 B/tok`) | `200.00 MiB` (`209,715,200 B`) | Shared-Projection 単一 BF16（理論 `2.50 GiB`＋メタデータ）、二重保持 KIVI、量子化 Shared-Projection はいずれも**未検証の理論値**として扱い、実測 Peak VRAM と品質 Gate で判定する。 |

   - 標準 BF16 二重保持でも 256K Global KV は **12B で `4.00 GiB`、26B A4B で `5.00 GiB`** に収まるため、主力環境 **NVIDIA A800 80GB の HBM 内で 256K 単一リクエスト推論が余裕をもって成立**する（よって SSD Cold KV は 256K 単一推論の必須要件とせず HBM 優先とする）。
   - 一方、**32GB 級 GPU（RTX 5090 等）での 256K 動作は、モデル重み（特に 26B 全 128 Expert 重み保持）・中間 Activation・Workspace・メモリアロケータ断片化を含めると事前には保証されない**。32GB GPU での 256K 実行可否は仮定せず、実測 Peak Reserved/Allocated VRAM に基づく **32GB 適合実測 Gate（補助評価）**を設けて検証する。

### 2.2 研究計画全体の優先度・スコープ設計一覧

| 領域 / 項目 | 設計方針と運用規律 |
|---|---|
| **主目標 A（12B QAT 256K）・主目標 B（26B A4B QAT 256K）** | 実低ビット（`Q4_0` 等）実行・対象全モダリティ個別非劣性・256K Pareto 改善を最終完了定義に固定。 |
| **PHOTON 差別化 / 26B A4B への音声後付け** | いずれも**明示的スコープ外（Non-Goal）**として除外を維持。 |
| **少数 Global 層（12B 8 層 / 26B 5 層）の探索戦略** | 4〜5 層の SWA/MoE を跨ぐ無理な最終 Top-K 直接再利用を強制せず、層別 Oracle 診断・層別 Adaptive `K/C`・コンテキスト方向 Super-block 2 段検索を中核に据える。 |
| **先行低コスト診断（`LFM3` 等）の保全** | **`LFM3` Gate-aware Oracle**、**`LFM3` Layer 18 保護診断**（[`docs/hybrid_sharing_schedule_analysis.md` §2 F3](hybrid_sharing_schedule_analysis.md) で特定された異質参照層の保護検証）、および **Partial RoPE 監査**を低コスト先行診断として実施候補に残す。 |
| **Phase 8B 独立研究候補の保全（必須採用は非強制）** | 中核候補に加え、**Grouped Per-head KL**、**Shared LSE**、**Max-Max Scoring**、および **Indexer 圧縮粒度（`r_idx`）と Attention 選択粒度（`r_sel`）の分離**を独立研究候補として保全する（全候補の採用は必須とせず、対照実験で有効なもののみ採用）。 |
| **256K Streaming Teacher のメモリ vs 計算量の区別** | Online LSE Streaming は約 4 TiB の Attention 行列実体化を防ぐ**メモリ削減技術**であり、**完全 Dense Teacher の `O(N^2)` 二次計算量自体は削減しない**（300GB ディスクでの巨大 Teacher Cache 保存も禁止）。したがって **Query Row Sampling**、**Candidate-restricted Teacher**、および**実測学習コスト（GPU 時間・tok/s）と品質のトレードオフ評価**を必須維持する（凍結 KL 蒸留時の不要な `lm_head` 計算スキップも併用）。 |
| **INT8 Indexer の PTQ と Indexer-only QAT** | Tensor Core 実稼働の INT8 Indexer を開発し、**PTQ だけで品質・Recall 基準を維持できない場合は凍結 Backbone 上で Indexer-only QAT（量子化認識蒸留）を実施**する。 |
| **並列実行・分散・Serving の現実的境界** | 単一 GPU 内はデータ依存に沿った実効 **2〜3 Stream＋FFN/MoE 裏の次 Global 層 Lookahead Prefetch＋Double Buffer＋モデル全体 CUDA/HIP Graph** を主軸とする。複数 GPU は長文 Teacher 生成や大型推論時の DP/CP/TP/EP に限定し、大規模 Serving スケジューラは `vLLM`/`SGLang`/`llama.cpp` 統合段階へ委譲する。 |
| **マルチモーダル学習データの汚染防止と 300GB 適合** | **`MMMU`, `RULER`, `MRCR`, `LongBench` 等の評価ベンチマークの学習混入を厳禁**し、300GB ストレージ制約内で Streaming / 厳選 Shard を運用する。 |

---

## 3. 研究の不変条件（Invariants）

[`AGENTS.md` §3](../AGENTS.md) の既存不変条件に加え、Phase 8〜11 全体を通じて以下を絶対条件とする：

1. **非破壊的 Backbone 凍結**: Backbone 重み、Q/K/V/O 射影、QK-Norm / V-Norm、FFN、**MoE Router・Expert 重み**、Short-Conv、**SWA**、Per-Layer Embedding、Native 層間 KV Sharing（E2B 等）、および **既存 QAT モデルの量子化適応**を破壊しない。主な変更・学習対象は Global Attention 層に接続する Indexer、Cache、Selection、Kernel、Runtime Scheduler に限定する。
2. **Native Attention Mask とモダリティ境界の厳格保全**:
   - テキスト・音声の因果性だけでなく、**Gemma 4 固有の画像トークン内双方向（Bidirectional）Attention マスク**や Global/SWA 層別マスクの意味を厳密に維持する。
   - Micro-block 圧縮は**モダリティ境界（`<text | image | video | audio>`）および文書境界（packed sequence）を絶対に跨がない**。`-it` モデルの Chat Template・Thinking 制御トークン・区切り特殊トークンを保護する。
3. **QAT Float 実行と実低ビット推論の厳密な区別**: `*-qat-q4_0-unquantized` を BF16 で実行した結果と、実際に `Q4_0` 等の低ビット重み形式で推論した結果を混同しない。
4. **既存 Gate・失敗記録の保全と同一構成評価**: Phase 0〜7 の合格 Gate・封印 `test.jsonl` 記録・不合格ブラックリストを保全する。**品質・速度・メモリ効率は必ず同一チェックポイント・同一ランタイム構成で同時検証**し、理論値や未実測値を達成済みと扱わない。

---

## 4. 既存候補 A〜N と新規研究項目の統合マッピング

| ID | 技術候補 | 現時点の到達状態（`d00d9a2` 時点） | 配置 Phase |
|---|---|---|---|
| **A** | 真の Sparse Attention カーネル（Decode / Sparse Prefill / `D=512`） | `D<=256` Triton Decode + KIVI E3+A1 完了。**`D=512`・2D Block-Sparse Prefill・Static Graph 本線統合は未完** | **Phase 8A, 8C** |
| **B** | Indexer キャッシュ・同期ゼロ化・StaticCache | `fast_runtime` 完了。リモート試作 `static_decode_graph.py` は未コミット | **Phase 8A, 8D** |
| **C** | 選択的層間候補共有・異質層保護 | `Qwen3.5-0.8B`/`LFM3` 完了、`Qwen3.5-9B` 20 文書 dev 確認済み。**`LFM3` Layer 18 保護診断**および少数 Global 層（5〜8 層）最適化へ展開 | **Phase 8A, 8B, 8E, 10** |
| **D** | 長文 Indexer 蒸留・Streaming/Sampled Teacher・損失/粒度拡張 | D1 厳密再開・G2 8K 完了。**4K→256K 段階蒸留、Online LSE＋Query Sampling/Restricted Teacher、Grouped Per-head KL / Shared LSE / Max-Max / 圧縮・選択粒度分離**を独立候補として検証 | **Phase 8A, 8B** |
| **E** | Main KV 量子化（二重保持 KIVI 対照 vs **Shared-Projection KV Cache**）& KV 階層 | 二重保持 KIVI `K8V4`/`K4V4` 32K 完了（`-42.6%` VRAM）。**二重保持 KIVI を対照に、新規研究 `Shared-Projection KV Cache`（共有 `k_proj` 出力保持＋選択時 Norm/RoPE 融合再構成）と HBM/RAM KV 階層を検証** | **Phase 8C, 9, 10** |
| **F / G** | 層別・Query 別 Adaptive Top-`K` / Adaptive `C` | 未実装。**256K および Global 5 層モデル（26B A4B）で必須昇格** | **Phase 8B, 9** |
| **H** | コンテキスト方向 Super-block → Micro-block 多段階検索 | 未実装。**64K〜256K における Leader 全ブロック走査コスト削減の中核技術** | **Phase 8B, 8C, 9** |
| **I** | 時間方向 Candidate Reuse / Query-block 共有 | 未実装。64K〜256K Decode / Sparse Prefill と統合検証 | **Phase 8B, 8C** |
| **J** | 低ビット・軽量 Indexer（**INT8 PTQ / Indexer-only QAT**） | BF16 Indexer 完了。**Tensor Core 対応 INT8 Indexer（PTQ 未達時は Indexer-only QAT）を主力化**、INT4/Pool-before-Proj は追加検証 | **Phase 8C, 9** |
| **K** | Dense / Sparse Hybrid Runtime | `prefill_mode="dense_sdpa"` 完了。短文 Dense / 長文 2D Sparse Prefill の自動切替へ拡張 | **Phase 8C, 9** |
| **L** | Head / GQA Group 単位最適化・Grouped Per-head KL | 未実装。独立研究候補として保全（KV 読み込み帯域とのトレードオフを実測判定） | **Phase 8B** |
| **M** | QAT 実低ビット実行・Gemma 4 統合・外部ランタイム配布 | `E2B` 重み取得ログのみ。**E2B での QAT 3 形態（通常 BF16 / QAT 未量子化 / 実 `Q4_0`）× Dense/HHSA 先行検証 → 主目標 A（12B QAT）・主目標 B（26B A4B QAT）・HF/GGUF/vLLM 対応へ本格展開** | **Phase 10A, 10C, 最終成果物** |
| **N** | 並列実行（Stream Overlap / Lookahead / Multi-GPU / Serving） | 未実装。**単一 GPU 2〜3 Stream＋Lookahead 非同期実行＋モデル全体 Graph＋必要時の Multi-GPU CP/TP** を Phase 8D 独立トラック化 | **Phase 8D, 9** |
| **O** *(新規)* | **MoE 非破壊互換性・Router 変動診断・MoE×Lookahead** | 未実装。`LFM2.5-8B-A1B-Base` で先行実証後に `Gemma 4 26B A4B` へ統合 | **Phase 8E, 10C** |
| **P** *(新規)* | **Unified / マルチモーダル Adapter & Modality-aware Indexer** | 未実装。モダリティ境界保護・画像双方向マスク・テキスト/画像/動画/音声混合蒸留 | **Phase 10A, 10B** |
| **Q** *(新規)* | **384K / 512K Context Extrapolation & 位置表現整合** | 未実装。256K 完成後の発展研究（Level 1〜3 判定） | **Phase 11** |

---

## 5. フェーズ別研究開発ロードマップ（Phase 8A 〜 Phase 11）

### 全体依存関係（クリティカルパス）

```mermaid
flowchart TD
    P8A["Phase 8A: 基盤整備 & 15項目 Profiler\n(未コミット資産監査・9B修正・Partial RoPE/LFM3先行診断・新Eval分割)"]

    subgraph CoreTracks["3大基盤研究トラック（並行推進・独立検証）"]
        P8B["Phase 8B: 長文検索品質 (4K→256K)\nOnline-LSE+Sampling/Restricted Teacher / Adaptive K,C / Super-block"]
        P8C["Phase 8C: カーネル最適化\nINT8 Indexer(PTQ/QAT) / Fused Top-K / D=512 & Shared-Proj KV / 2D Sparse Prefill"]
        P8D["Phase 8D: 並列実行最適化\n2-3 Stream / Lookahead Prefetch / Double Buffer / Graph / CP"]
    end

    P8E["Phase 8E: MoE先行実証\nLiquidAI/LFM2.5-8B-A1B-Base (4K→128K)"]
    P9["Phase 9: 256K統合基盤\n品質×速度×VRAM 同時評価・HBM優先KV階層"]
    P10A["Phase 10A: Gemma 4 E2B QAT/実低ビット先行検証(128K/MM/INT8+KIVI)\n& 12B/26B部分層検証 → 12B Unified"]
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

### Phase 8A：既存研究基盤の完成・低コスト先行診断・精密プロファイリング

1. **未完了・未統合資産の清算（[`runs/phase8_mi300x/`](../runs/phase8_mi300x) 監査）**:
   - `e2e_benchmark.py` の `Qwen3_5Config`（ネスト構造 `text_config.vocab_size` 等）互換性バグを修正し、`Qwen3.5-9B-Base` のモデル全体 E2E 速度・VRAM 計測を完走させる。
   - `p8ab_rocm_pytest.json` に記録された未コミット実装（`static_decode_graph.py`、`gad_recall_distillation.py`、対応テスト）および回収済みチェックポイント（`r2_qwen35_9b_5m_s42/{indexer,trainer_state}.pt` ほか SHA-256 照合）を監査し、テスト合格後にクリーンに統合する。
   - **低コスト先行監査・診断**: 既存ホスト資産上で **Partial RoPE 監査**（ブロック代表位置・Proportional RoPE `partial_rotary_factor=0.25` 等との整合性確認）、および `LFM3-1.7B` の **Gate-aware Oracle**・**Layer 18 保護診断**（異質層を独立保護した際の 8K 検索/NLL 改善確認）を実施候補として消化可能にする。
   - Native 高速化ライブラリ（FlashAttention、`flash-linear-attention`、`causal-conv1d` 等）の再現環境整備と、封印消費済み `eval_corpus_v1/test.jsonl` とは独立した **Phase 8–11 用新規 `train / dev / sealed_test` 分割**を作成する。
2. **15 項目分離プロファイリング基盤の確立**:
   - Main Attention / Indexer Projection / Key Compression / Indexer Scoring / Top-K・Top-C Selection / Candidate Cache / KV Cache Update / Quant・Dequant / FFN / MoE Router / Expert Dispatch・Combine / Expert GEMM / CPU-GPU Sync / H2D・D2H Transfer / Kernel Launch Overhead を個別計測可能にし、Amdahl の法則に基づき最適化対象を決定する。

**Gate 8A**: 全既存＋新規統合テスト合格、`Qwen3.5-9B` E2E 完走、チェックポイント台帳確定、新規評価分割の SHA 固定、および基準プロファイル JSON の保存。

---

### Phase 8B：長文検索品質の改善（4K → 256K 段階拡張）

1. **コンテキスト長の段階的カリキュラム（下位未達のまま上位へ進まない）**:

   | 段階 | コンテキスト長 | 主な検証目的 | 移行条件 |
   |---|---:|---|---|
   | **L0 / L1** | 4K / 8K | 基礎蒸留・基準品質確認 | `ΔNLL <= 0.03`, Passkey/Recall 非劣性 |
   | **L2** | 16K | 現行 Sparse Prefill `g>=4` 品質劣化の解消 | GAD＋Recall 統合蒸留等で 16K 基準達成 |
   | **L3** | 32K | 長文品質と Streaming / Sampled Teacher の統合確認 | Teacher 方式間の品質・学習時間比較完了＋合格 |
   | **L4** | 64K | コンテキスト方向多段階（Super-block）検索の検証 | Full Scan 比スコア対象削減＋Recall 維持 |
   | **L5 / L6** | 128K / **256K** | 超長文検索・Adaptive `K/C` 予算スケーリング（最終実用長） | Host Native 上限内で Oracle 診断→実学習合格 |

2. **256K 長文蒸留のメモリ最適化と計算量削減の明確な分離**:
   - **メモリ削減（必須）**: 256K×256K Dense Teacher 行列（単層 16 Head FP32 で約 4 TiB）の実体化と、300GB ディスクを圧迫する巨大 Teacher Cache 保存を禁止する。Query Chunk × KV Tile 走査による **Online LSE Streaming Block-Teacher 集約**、層単位の中間 Tensor 即時解放、凍結 KL 蒸留時の不要な `lm_head` 計算スキップ（`LM_NLL` 併用時のみ Chunked LM Head）、Packed Sequence 対応を実装する。
   - **計算量削減と実測学習コスト評価（必須）**: Online LSE Streaming だけでは**完全 Dense Teacher の `O(N^2)` 二次計算量は解消されない**。そのため、① **完全 Streaming Dense Teacher**、② **Query Row Sampling Teacher（Evidence 位置優先＋一様ランダム抽出）**、③ **Candidate-restricted / Sparse-trajectory Teacher** の間で、**検索品質と実測学習コスト（1 step 時間・GPU 時間・スループット）の双方を定量比較**して 128K/256K 本学習方式を決定する。
3. **長文検索・多段階探索・独立研究候補のアブレーション（1 変数ずつ検証、全採用は非必須）**:
   - **中核検証軸**: ① GAD/Selective 共有＋Answer Mass＋Decoy Margin 統合蒸留、② **コンテキスト方向 2 段探索（Super-block 粗検索 → Micro-block 細検索）**＋Query Drift Refresh / 定期 Full Search / 低信頼 Fallback、③ **層別・長さ別 Adaptive `K/C`**（256K で `K=512` 固定を前提とせず、`K ∈ {512, 1024, 2048, 4096}` を Oracle 診断から決定）。
   - **独立研究候補として保全する項目**: **Gate-aware / Output-aware Teacher**、**Grouped Per-head KL**、**Shared LSE**、**Learned Softmax Pooling**、**Max-Max Scoring**、**Indexer 圧縮粒度（`r_idx`）と Attention 選択粒度（`r_sel`）の分離**、Candidate-restricted KL、Hard Negative Mining、Temporal Candidate Reuse、Head/GQA Group 別検索。これらは独立アブレーション候補として保全し、有効性が確認されたもののみ統合基盤（Phase 9）へ昇格させる。

**Gate 8B**: Streaming / Sampled / Restricted Teacher の数値整合・省メモリ・学習時間評価の完了、および対象ホストの Native 上限（128K/256K）までの段階的品質基準達成。

---

### Phase 8C：カーネル最適化（独立主要研究トラック）

GPU Profiler（Nsight Compute / `rocprof`）による Tensor Core / Matrix Core 実稼働確認と、モデル全体 TTFT・Decode・E2E 改善を合格条件に含める。

1. **Indexer Kernel & Indexer-only QAT**:
   - BF16/FP16 融合（Q/K 射影＋Norm＋RoPE、Score＋ReLU/Max＋Head 集約）に加え、**INT8 Key Cache・INT8 Query（`INT8×INT8 → INT32` Tensor Core 累積）＋効率的 Scale 配置**を開発する（データ型を INT8 に変えただけの非 Tensor Core 実装は高速化とみなさない）。
   - **PTQ → Indexer-only QAT 経路**: INT8 Indexer の Post-Training Quantization（PTQ）で品質・Top-K Recall 基準を維持できない場合は、**Backbone を凍結したまま Indexer のみを量子化認識蒸留する Indexer-only QAT** を実施する。INT4 Indexer・Pool-before-Projection も独立追加候補とする。
2. **Selection Kernel**: Scoring と Selection を分離計測した上で、Tile-local Top-K / Hierarchical Merge / Radix Select 等による **Score＋Top-K 融合**、Top-C→Top-K 直接抽出、GPU 重複排除、論理 ID→物理 Slot 直接変換、Graph 対応固定形状 Bucket Buffer を実装する。
3. **Sparse Attention Decode Kernel & Shared-Projection KV 再構成 Kernel**:
   - **Head Dim `64 / 128 / 256 / 512` 完全対応**（Gemma 4 Global 層の **`D = 512`** および Global `H_kv = 1`［12B MQA］/ `H_kv = 2`［26B GQA］に対応）、K/V Head Dim 不一致対応、Ragged Selection・Padding/Packed Sequence・Fully Masked Row・**Native Multimodal Mask** 対応。
   - **KV キャッシュ 2 系統の実装と比較**:
     - **対照基準**: 既存の **Fused Dual-Buffer KIVI Dequantization + Online Softmax Kernel**（正規化・RoPE 適用後の `K` と `V` を二重保持して量子化）を `D=512` へ拡張する。
     - **新規研究候補**: Gemma 4 の `attention_k_eq_v=true`（K/V 射影共有）を活用する **`Shared-Projection KV Cache` ＋ 融合再構成 Kernel**（共有 `k_proj` 表現を単一バッファ保持し、選択された `K_sel` トークンのみに逆量子化・`k_norm`/`v_norm`・Proportional Partial RoPE をカーネル内融合適用して `K, V` を再構成）を実装し、二重保持 KIVI に対する実 VRAM 削減・帯域/演算トレードオフ・品質を対照検証する。
4. **2D Block-Sparse Prefill Kernel**:
   - FlashAttention 型 2D Tiling（Query-block 疎選択・KV Tile 再利用・Tensor Core 活用・GPU 直接 Block Mask）に、Prefill 中の Indexer Cache 構築および Main KV 量子化書き込みを融合し、256K での Dense Prefill ボトルネックを解消する（短文等 Dense 優位領域は Hybrid Runtime 切替を維持）。
5. **ハードウェア別最適化**: **NVIDIA Ampere（A800）**、**AMD CDNA3（MI300X）**、**NVIDIA Blackwell（RTX 5090 等）** ごとに Tile Shape・Warp/Wavefront・Split-K・Shared Memory/LDS・Register 圧を個別調整する。

**Gate 8C**: 参照実装との数値一致、256K における Dense Prefill ボトルネック解消（長文 TTFT 実測短縮）、および `D=512`・INT8 Indexer・圧縮 KV を含むモデル全体 E2E 速度向上。

---

### Phase 8D：並列実行最適化（計算量削減と直交する独立主要トラック）

1. **単一 GPU 内非同期 Stream と Lookahead 層間 Pipeline**:
   - **`Main Compute Stream` ＋ `Lookahead/Prefetch Stream`（＋必要時 `H2D Warm-KV Stream`）**を CUDA/HIP Event で最小同期接続し、データ依存のある処理は無条件同時実行しない。
   - 層 `L` の FFN / MoE Expert GEMM 実行中に、後続 Global 層（1〜2 Global 層先）の Indexer 処理・KV Prefetch を先行実行する（未確定 Hidden State には品質不変の **Prefetch-only 方式**または検証済み **Trained Lookahead** を使用）。
2. **Double/Triple Buffering・CUDA/HIP Graph・リソース競合評価**:
   - In-flight Buffer と計算中 Buffer を分離し、Graph Replay・Request Reset 時の整合性を保証する。
   - `StaticCache`・GPU 常駐 Position・固定形状 Bucket により**モデル全体の Graph Coverage** を測定する。
   - SM/CU 使用率・HBM 帯域・Stream Overlap 率・**Critical Path 短縮幅**を計測し、帯域飽和で実効速度が上がらない並列化は除外する。
3. **複数 GPU 並列化（必要条件時のみ適用）**:
   - 単一 GPU で十分な処理に複数 GPU を強制しない。長文 Teacher 生成や超大型推論時に限り、Frozen Backbone を活かした DP / Context Parallelism（推論時はローカル Top-K ＋ Global Score & Online Softmax Merge により全 KV 転送を回避、MoE 時は必要に応じ TP/EP）を単一 GPU 対照との整合確認付きで導入する。

**Gate 8D**: 逐次実行との出力整合を維持した上で、実測プロファイル上の Critical Path およびモデル全体 TPOT / TTFT を短縮すること。

---

### Phase 8E：`LiquidAI/LFM2.5-8B-A1B-Base` による MoE 互換性の先行実証

対象：`LiquidAI/LFM2.5-8B-A1B-Base`（固定 Revision `6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8`：総 ~8.3B / 活性 ~1.5B、全 24 層＝Full Attention 6 層 `{2,6,10,14,18,21}`＋Short-Conv 18 層、32 Experts / Top-4、Q/KV Heads `32/8`、Native 上限 `128,000`）。

1. **非破壊 MoE Adapter と段階検証（`4K → 8K → 16K → 32K → 64K → 128K`）**: Native Short-Conv Cache と凍結 Router/Expert を完全維持したまま Full Attention 6 層へ HHSA を適用する。
2. **MoE 固有の品質・Routing 変動診断**: Dense/Sparse 間の Router Logit 差、Expert Top-4 一致率、選択集合 Jaccard 類似度、Routing Margin、Expert Load 分布・偏り・稀少 Expert 変化、および NLL / Passkey / Multi-hop / コード・数学推論を評価する。
3. **MoE 並列実行実証**: Native/既存最適化 MoE 実行を保った上で、CUDA/HIP Graph 対応および **MoE Expert 演算中の次 Global 層 Indexer/KV Lookahead 重複実行**を実証する（全 32 Expert 重み保持容量に留意）。

**Gate 8E**: `LFM2.5-8B-A1B-Base` にて 128K までの品質基準達成、Router 異常崩壊なし、および Graph＋Lookahead による実測 E2E 高速化を確認。

---

### Phase 9：256K 対応統合基盤の確立

Phase 8A〜8E で**個別合格した技術のみ**を選抜し、統合アブレーションによって 256K 標準ランタイムを確定する（不合格・効果極小の候補は記録の上で除外）。

1. **256K 統合スタック**: 超長文多段階 Indexer（INT8 PTQ/QAT）＋層別 Adaptive `K/C`＋`D=512` Sparse Decode（二重保持 KIVI または合格時の Shared-Projection KV）＋2D Block-Sparse Prefill（Hybrid 切替付き）＋Static/Paged KV＋CUDA/HIP Graph＋非同期 Lookahead＋MoE/Multimodal Adapter 契約。
2. **HBM 優先の KV メモリ階層**: ① **HBM Hot KV（第一優先：A800 80GB 内で 256K 単一推論を完結）** → ② **Host RAM Warm KV＋圧縮転送・非同期 Prefetch** → ③ SSD Cold KV（256K 必須とはせず必要時のみ拡張）。Request 単位の Cache Isolation と重複取得排除を徹底する。
3. **256K 品質×速度×メモリの同時評価**: 入力＋生成予算＝256K 以内で、複数根拠検索・分散情報統合・長文コード/文書/対話・多言語課題の品質と、TTFT・Prefill tok/s・Decode tok/s・E2E P50/P95/P99・Peak VRAM/RAM・KV/Indexer 容量・1 Token 転送量・Cache Hit/Fallback 率を同時測定する。

**Gate 9**: 256K コンテキストにおいて品質非劣性と Pareto 効率改善（TTFT・Decode・E2E・Peak VRAM）を同一統合ランタイム上で実証。

---

### Phase 10A：Gemma 4 E2B 先行検証（QAT・実低ビット統合含む）・部分層テスト・12B Unified 対応

1. **E2B による Gemma 4 固有機構および QAT 適応・実低ビット推論統合の先行検証**:
   - **Gemma 4 共通機構の検証**: `E2B`（128K 上限 `131,072`、Global 7 層 `D=512, H_kv=1`、`attention_k_eq_v=false`、`num_kv_shared_layers=20`、PLE 有効）を用いて、**512 次元 Global Attention（MQA `H_kv=1`）**、**Global/SWA 混在マスク**、**Proportional Partial RoPE（`0.25, theta=1e6`）**、**Native 層間 KV Sharing（`shared_kv_states`）および PLE との非干渉**、分離 Audio/Vision Multimodal Processor 連携を先行検証する。
   - **QAT 適応および実低ビット推論の 6 条件（3 モデル形態 × Dense / HHSA）比較**:
     1. **通常 BF16 モデル**（`google/gemma-4-E2B-it` `@ 4adf1574...` 等）：`Dense` vs `HHSA`
     2. **QAT 済み未量子化モデル**（`google/gemma-4-E2B-it-qat-q4_0-unquantized` `@ 6befbaca...`）：`Dense` vs `HHSA`
     3. **実量子化モデル**（`Q4_0` 等の実低ビット推論形式）：`Dense` vs `HHSA`
   - **QAT 未量子化 → 実量子化への Indexer 移植性と再蒸留検証**: `qat-q4_0-unquantized` 上で蒸留した Indexer をそのまま実量子化モデル（`Q4_0` 等）へ移植した際の品質差・Top-K 選択変動を定量測定する。実量子化に伴う Hidden State 分布差によって品質や Recall が基準を下回る場合は、**凍結した実量子化 Backbone 上での Indexer 再蒸留（または追加適応蒸留）**を実施し、12B / 26B 本学習で採るべき蒸留プロトコルを確定する。
   - **INT8 Indexer & KIVI 統合・128K マルチモーダル効率の先行実証**: E2B 実低ビット環境上で **INT8 Indexer（PTQ / 必要時 Indexer-only QAT）**および **KIVI（二重保持量子化 KV）**との統合動作を先行検証し、**テキスト・画像・音声の個別非劣性**、Native 上限 **128K コンテキスト推論**、および**実測速度（TTFT / Decode / E2E）・VRAM 効率**を確認して、12B / 26B QAT 統合の技術的前提を確立する。
2. **E2B では検証不能な機構の分離検証（既存計画どおり実施）**:
   - `E2B`（`attention_k_eq_v=false`、分離 Encoder、非 MoE、128K 上限）では、**① 12B Unified 固有の Encoder-free 構造、② 26B A4B の MoE（128 Experts Top-8, Global `H_kv=2`）、③ K/V 射影共有（`attention_k_eq_v=true` & `Shared-Projection KV Cache`）、④ 256K 位置表現**を検証できないため、これらは **12B（`Gemma4UnifiedConfig`）および 26B（`Gemma4Config`）の最小構成・実重み部分層テスト**および後続の実機段階（下記 3・Phase 10B・Phase 10C）で別途検証する。
3. **主目標 A 基盤：`google/gemma-4-12B-it-qat-q4_0-unquantized`（`b6ed8627...`, Unified Architecture）**:
   - Encoder-free Unified 構造におけるテキスト・画像パッチ・音声波形の入力射影、モダリティ境界トークン、位置情報、Global 8 層（`H_kv=1, D=512, attention_k_eq_v=true`）/ SWA 40 層（`H_kv=8, D=256, w=1024`）のキャッシュ契約、および凍結 QAT Backbone（E2B で確立した実低ビット統合手順を適用）を接続検証する。
   - **最重要検証**: 画像トークン内の **Native 双方向（Bidirectional）Attention マスク**をテキスト因果マスクや Micro-block 化で誤って制限・破壊しないことをテストで固定する。

**Gate 10A**: (1) `Gemma 4 E2B` において 3 モデル形態（通常 BF16 / QAT 未量子化 / 実 `Q4_0` 等）× Dense/HHSA 比較、Indexer 移植性（必要時の実量子化 Backbone 再蒸留含む）、INT8 Indexer PTQ/QAT＋KIVI 統合、テキスト・画像・音声の個別非劣性、および 128K 実測速度・VRAM 効率を確認し、(2) 12B/26B 部分層テストおよび `Gemma 4 12B Unified` で単一/混合モダリティの Dense 極限一致・Native Mask 完全一致・Prefill/Decode キャッシュ一致を達成すること。

---

### Phase 10B：マルチモーダル Indexer 蒸留（Modality-aware HHSA）

テキストのみ学習した Indexer で最終マルチモーダル完成とせず、凍結 Backbone 上で全対象モダリティを含む蒸留を実施する。

1. **ライセンス・汚染防止・300GB 制約に適合した学習データ設計**:
   - 全データセットのライセンス・話者同意・個人情報・学習許諾を事前監査し、**評価専用ベンチマーク（`MMMU`, `RULER`, `MRCR`, `LongBench` 等）の学習混入を厳禁**する。300GB ストレージ制約に合わせ Streaming / Sharded Corpus を用いる。
   - **対象モダリティ（train split 限定）**: テキスト（英・日・多言語・学術・数学・コード・長文複数根拠 QA・長対話）、画像（Captioning, VQA, OCR, Document/Chart/Diagram QA, 複数画像比較, 日本語画像文書；COCO, VQAv2, TextVQA, DocVQA, ChartQA 等）、動画（Native Processor 準拠フレーム列の Temporal Reasoning, Video QA, 長文＋動画混合）、音声（主に 12B：英・日・多言語 ASR, 音声翻訳, 音声 QA・理解；Common Voice, FLEURS, LibriSpeech, GigaSpeech/ReazonSpeech 許諾適合サブセット, JSUT 等。**Native Clip 上限を超える長時間音声は許容 Clip に分割し長文 Context 内に複数 Clip 配置**して情報統合・固有名詞/数値検索を検証）。
2. **7 段階マルチモーダル混合 Curriculum**:
   `① テキスト基礎 → ② 画像＋テキスト → ③ 音声＋テキスト → ④ 動画＋テキスト → ⑤ 複数モダリティ混合 → ⑥ 長文マルチモーダル Recall → ⑦ 256K 統合適応`（モダリティ別 Token 数・Teacher 計算量・難易度・Evidence 数・Query 位置・Context 長で配分）。
3. **Modality-aware Indexer**:
   - **モダリティ境界を跨がない Micro-block**・特殊/区切りトークン保護を必須とし、画像・音声大量混入時のテキストによる予算独占防止（および全画像/音声トークン無条件保持による疎化喪失の防止）のため、Modality-aware Teacher / Pooling / モダリティ別予算付き Adaptive `K/C` を独立アブレーションで検証する。

**Gate 10B（主目標 A 完成判定へ直結）**: `Gemma 4 12B QAT HHSA`（実低ビット推論・256K）が §6 の全モダリティ個別非劣性 Gate と速度・VRAM Pareto 改善を同時達成。

---

### Phase 10C：`Gemma 4 26B A4B QAT` 統合（主目標 B の完成）

対象：`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`（`f1e06dc5...`：Global 5 層 `{5,11,17,23,29}` `H_kv=2, D=512, attention_k_eq_v=true` ＋ SWA 25 層、`128` Experts / Top-`8`）。

1. **Global 5 層構造への特化適応**: Global Attention が 5 層のみであるため、**層別 Oracle 診断と層別 Adaptive `K/C` を必須**とする（`LFM2.5` MoE での成功を自動成立の根拠としない）。
2. **非破壊 MoE × QAT 実低ビット統合**: Native MoE Router・凍結 QAT Expert の**実際の低ビット量子化実行**、512 次元 Sparse Attention Kernel、INT8（または INT4）Indexer、圧縮 Main KV（二重保持 KIVI 対照 vs Shared-Projection KV）、Graph、Expert 並列・Lookahead 重複実行を統合し、256K 品質・E2E 性能を同時検証する。
3. **QAT 4 条件厳密対照**:
   - ① `BF16 Native Dense`、② `BF16 Native HHSA`、③ **`QAT 実低ビット形式（Q4_0 等）Dense`（最終主要対照）**、④ **`QAT 実低ビット形式（Q4_0 等）HHSA`（最終成果物）** を比較し、必要に応じて Indexer ビット幅（INT8/INT4）と KV 圧縮方式の比較を併記する。

**Gate 10C（主目標 B 完成）**: `Gemma 4 26B A4B QAT HHSA`（実低ビット推論・256K）が同一低ビット Dense 対照に対し、テキスト・画像・動画・Cross-modal・MoE 推論能力の個別非劣性と、256K E2E 速度・VRAM の Pareto 改善を同時達成。

---

### Phase 11：384K・512K Context Extrapolation（256K 完成後の発展研究）

1. **問題の厳密な切り分け**: 長さ上限解除・メモリ克服・Attention 計算量削減・**位置表現（Proportional RoPE 等）の外挿**・追加文脈による実タスク性能改善を区別する。
2. **評価長と比較条件（A〜I）**: `256K (262,144)` / `384K (393,216)` / `512K (524,288)`（生成予算控除）にて、`A/B: Dense/HHSA 256K`、`C/D: 上限のみ解除 Dense/HHSA`、`E/F: 同一 RoPE Scaling 適用 Dense/HHSA`、`G: 256K 学習 Indexer 外挿`、`H: 384K/512K 追加適応 Indexer`、`I: （必要時独立対照）Backbone Context Extension` を比較する。
3. **成功水準**: **Level 1**（安定推論） → **Level 2**（256K 後方および前後跨ぎ根拠の正確取得） → **Level 3（最終目標：256K 切り詰めモデルより実タスク性能が向上し、かつ同長 Dense 外挿より品質・速度・VRAM で優位）**。

---

## 6. 最終品質・性能 Gate（事前登録フレームワーク）

既存の **`ΔNLL <= 0.03 nats/token`**、解ける検索課題での **`ΔEM >= -2.0 pp`**（paired bootstrap 95% CI 併記）を維持しつつ、マルチモーダル・超長文用の評価基準を正式実験前に数値固定する。

- **個別合否判定（平均相殺の禁止）**: テキスト（NLL/PPL, Passkey, RULER, MRCR, LongBench 系, コード, 数学, 多言語）、画像・動画（VQA, OCR, Doc/Chart QA, 複数画像/動画理解, 画像根拠検索）、音声（主に 12B：WER, CER, 音声翻訳, 音声 QA, 日本語 ASR, 複数 Clip 統合）、Cross-modal（画像×テキスト・音声×テキスト・画像×音声・遠隔根拠 Recall）について、**全モダリティ平均による悪化相殺を禁止し、各モダリティ×各コンテキスト長×主要タスクごとに同一 QAT 実低ビット Dense 対照への非劣性**（＋必要に応じ最低絶対性能基準）を判定する。
- **速度・VRAM Pareto 判定**: 長文 Decode `1.2x` 以上等を暫定探索目標としつつ、最終的には **Prefill/TTFT・Decode・E2E（P50/P95/P99）・Peak VRAM を含む Pareto 改善**として評価する。32GB GPU での 256K 推論可否は保証せず、補助環境での実測 VRAM Gate で別途判定する。

---

## 7. 研究環境・計算資源・ストレージ運用方針

| 環境区分 | ハードウェア構成 | 主な役割と運用規律 |
|---|---|---|
| **主力環境** | **NVIDIA A800 80GB** ＋ **300GB ストレージ**（CUDA / PyTorch / Triton / FA / FLA） | 日常実装、4K〜256K HBM 常駐推論、12B QAT 学習・評価、26B A4B QAT 推論および AutoBatch Probe による学習可否検証。**300GB 制限を厳守**し、Streaming / Sharded Corpus を活用する。 |
| **補助環境 1** | **RTX 5090（32GB / Blackwell）等** | 小〜中規模 Kernel 研究・Blackwell 最適化。**256K 実モデル動作は事前保証せず、実測 VRAM Gate による検証対象**とする。 |
| **補助環境 2** | **AMD MI300X（192GB / CDNA3）または複数 GPU** | 128K〜256K 大規模 Teacher 蒸留、26B A4B 長文学習、384K/512K Dense 対照実験、Context/Expert Parallelism（外部有料 GPU は事前承認制）。 |

---

## 8. 最終成果物パッケージ仕様

主目標 A（`Gemma 4 12B QAT HHSA`）および主目標 B（`Gemma 4 26B A4B QAT HHSA`）ごとに、固定 Host Revision、学習済み HHSA Indexer（SHA-256）、Indexer Config、Adaptive `K/C` 設定、Layer Sharing Schedule、Quantization Metadata、Native Adapter、最適化 Kernel、Graph/Parallel Runtime、256K 推論設定、Multimodal Processor 互換性、学習/評価 Manifest、品質・速度・VRAM/Storage 比較表、**不合格実験記録**、再現手順、ライセンス情報、Model Card を整備し、**Hugging Face / PyTorch（必須）** および可能な範囲で **GGUF / `llama.cpp`・`vLLM` / `SGLang` 拡張 Runtime**（分離 Indexer 格納形式を含む）を提供する。

---

## 9. 主要一次資料・固定参照

- **HHSA**: <https://github.com/Rumia-Channel/HHSA>
- **Gemma 4 Technical Report**: <https://arxiv.org/abs/2607.02770>
- **Transformers Gemma 4 一次実装（`v5.24.0` @ `eeee11099135592f1d03c2871fbd3d8132e5a4d7`）**: `src/transformers/models/gemma4/modeling_gemma4.py`、`src/transformers/models/gemma4_unified/modeling_gemma4_unified.py`
- **Gemma 4 12B QAT（`@ b6ed86275a6a5735884e208bfed95b445a684ca2`）**: <https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized>
- **Gemma 4 26B A4B QAT（`@ f1e06dc520982d9b9edd76859fdb7ab209449949`）**: <https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized>
- **Gemma 4 E2B IT（`@ 4adf15748de9e1a0097b6274cee9c15836c41c37`） / E2B QAT（`@ 6befbaca7398925921802abd1f277b495b78b738`）**: <https://huggingface.co/google/gemma-4-E2B-it> / <https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized>
- **LiquidAI LFM2.5-8B-A1B-Base（`@ 6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8`）**: <https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base>
- **LFM3 Technical Report**: <https://arxiv.org/abs/2612.00514>
- **MiniMax MSA / MSA2**: <https://github.com/MiniMax-AI/MSA> / **MFlashKV**: <https://github.com/MiniMax-AI/MFlashKV>
