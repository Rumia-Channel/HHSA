# HHSA — Hybrid Hierarchical Sparse Attention

> [!NOTE]
> **仮公開 / Research Preview（Phase 0–7 完了時点）**
>
> 本リポジトリは **Hybrid Hierarchical Sparse Attention (HHSA)** の Phase 0〜7（設計検証・学習・カーネル最適化・3機種移植・封印 `test.jsonl` 一発評価）までの研究開発成果を公開する**仮公開（研究プレビュー）版**です。SOTA や本番運用レディを主張するものではなく、否定的な実験結果（失敗したアブレーションやカーネル制約）も含め、追試に必要な設定・実験ログ・評価手順を記録しています。学習済み重みは未配布のため、公開リポジトリ単体での全実験の完全再現は現時点ではできません。
>
> - **CLI 状態**: `pyproject.toml` に定義されているコンソールスクリプト `hhsa`（[`src/hhsa/__init__.py`](src/hhsa/__init__.py)）は現在プレースホルダのスタブ（`"Hello from hhsa!"` を出力するのみ）です。実験・評価は `PYTHONPATH=src python -m hhsa.eval.*` または `hhsa.training.*` から直接実行します。
> - **未追跡バイナリ / データ**: 学習済み重み（`*.pt`）および生の評価・学習コーパス（`*.jsonl`）は git 管理外であり、リポジトリには含まれません（[`data/recall_grid/`](data/recall_grid) の `.jsonl.gz` 合成タスク群および `runs/` 配下の計測 JSON・ログ・マニフェストは追跡されています）。
> - **ライセンス**: HHSA 独自コードは [BSD 2-Clause License](LICENSE) で公開しています。第三者由来のコード・データ・ベースモデルにはそれぞれのライセンスが適用されます（「[ライセンスと帰属表示](#ライセンスと帰属表示)」参照）。

標準的な Decoder-only Transformer（Pure / GDN / Short-Conv / SWA / MoE / Unified Multimodal）のバックボーン重みと量子化適応を非破壊で保持したまま、**QSA 型 Micro-block Indexer (`r=4`)** と **CSA2 型階層検索・適応予算制御** をモデル非依存のアダプタ越しに統合する疎 Attention・超長文推論研究フレームワークです。

Phase 0〜7 での基礎検証・3 系統移植完了を受け、Phase 8〜11（詳細: [`docs/hhsa_phase8_11_roadmap.md`](docs/hhsa_phase8_11_roadmap.md)）では最終成果物として以下の **256K 超長文・実低ビット QAT フラッグシップ 2 モデル**（および完成後の **384K/512K Context Extrapolation**）の完成を目指します：
- **主目標 A：`Gemma 4 12B QAT HHSA`**（`google/gemma-4-12B-it-qat-q4_0-unquantized` @ `b6ed8627...` 基盤 / 256K / Global 8 層 `H_kv=1, D=512` / テキスト・画像・動画・音声・多言語維持 / 実低ビット推論＋INT8 Indexer［PTQ/QAT］＋圧縮 KV＋最適化 Sparse Prefill/Decode＋並列実行）
- **主目標 B：`Gemma 4 26B A4B QAT HHSA`**（`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` @ `f1e06dc5...` 基盤 / 256K / Global 5 層 `H_kv=2, D=512`・128 Experts Top-8 / テキスト・画像・動画＋MoE Routing 維持 / 層別 Adaptive `K/C`＋実低ビット推論＋MoE×Lookahead 並列実行）

---

## 目次

- [概要とコア設計](#概要とコア設計)
- [主要な検証済み結果](#主要な検証済み結果)
- [負の実験結果](#負の実験結果)
- [リポジトリ構成](#リポジトリ構成)
- [環境構築とクイックスタート](#環境構築とクイックスタート)
- [固定モデルとテスト実績](#固定モデルとテスト実績)
- [ドキュメント一覧](#ドキュメント一覧)
- [現在の制約と今後の課題](#現在の制約と今後の課題)
- [ライセンスと帰属表示](#ライセンスと帰属表示)

---

## 概要とコア設計

HHSA は「既存モデルの Q/K/V/O 射影・QK-Norm・RoPE・FFN・Gated DeltaNet (GDN)・Short-Conv・Sliding Window Attention (SWA) を一切改変せず、Full Attention 層のみを選択的かつ因果的に疎化する」という設計原則の下で構築されています（[`AGENTS.md`](AGENTS.md)）。

1. **QSA 型 Micro-block Indexer (`r=4`)**
   - バックボーンとは独立した軽量な Indexer 用 Q/K 射影（Phase 3–7 主力 QSA: `Q Heads=4, K Heads=1, head_dim=128, partial_rotary_factor=0.5`；Phase 2 `r=1` 対照は `d=64`）を用い、Key を `r=4` トークン単位の平均プーリング等で圧縮してブロック単位でスコアリングします。
   - 既存 Main Attention の KV 自体はトークン粒度（または KIVI 量子化表現）のまま保持し、選択された上位ブロックを元のトークン位置に展開して参照します。未完了の末尾ブロックおよび先頭 Sink ブロックは因果性を保ったまま必須参照とします。
2. **CSA2 型階層検索と選択的層間再利用**
   - **Leader 層**（グループ間隔 `g=4` など）のみが全ブロックを検索し、広めの候補プール `C`（例: トークン換算 `C=2048`）を [`CandidateCache`](src/hhsa/cache/candidate_cache.py) に保存します。
   - **Follower 層**は設定および事前診断に基づき、(a) **Reindex**: `C` 内だけを独自の Indexer Q/K で軽量再ランキングして `K=512` へ絞る経路、(b) **Selective Top-K Reuse**: 品質劣化の少ない選定済み層のみ前層の最終 Top-K を直接再利用する経路（Phase 5 では 28 層中 14 層で適用）、または (c) **Adaptive Reuse**: 候補変化量等に応じた動的切替を行います。
3. **Model-Agnostic Adapter によるバックボーン温存**
   - コアアルゴリズム（[`src/hhsa/core/`](src/hhsa/core)）にはモデル固有の層数・Head 数・GDN・線形アテンションへの条件分岐を持たせず、モデル固有のフックやキャッシュ連携を [`src/hhsa/adapters/`](src/hhsa/adapters)（`qwen3.py`, `hybrid.py`）へ隔離しています。これにより Pure Transformer（`Qwen3`）とハイブリッドモデル（`Qwen3.5`, `LFM3`）への移植を実現しています。
4. **Hybrid Prefill (`dense_sdpa`) + Sparse Decode (`triton`)**
   - 1-row/CTA 型 Triton Prefill が Flash SDPA より低速（後述）であることを踏まえ、Prefill には最適化済み Dense SDPA（`--prefill-mode dense_sdpa`）を用い、計算がメモリ帯域・長文コンテキスト長に支配される Decode 段階のみ Triton Sparse Attention カーネル（[`src/hhsa/kernels/triton_sparse.py`](src/hhsa/kernels/triton_sparse.py)）を実行するハイブリッド経路を採用しています。
5. **Phase 6 KIVI 非対称 KV 量子化 + Fused Triton (E3+A1) Decode**
   - オプションとして Main KV キャッシュに KIVI 型非対称量子化（グループサイズ `g=64`、直近ウィンドウ `w=128` および Sink `4` トークンを BF16 保持、Key/Value を `K8V8` / `K8V4` / `K4V4` で圧縮）を適用し、[`src/hhsa/kernels/triton_kivi_sparse.py`](src/hhsa/kernels/triton_kivi_sparse.py) の Fused Triton E3+A1 カーネルがオンザフライ逆量子化と Top-K 疎 Attention 集約を単一カーネルで実行します。

```mermaid
flowchart LR
    H["Hidden States (from Backbone)"] --> A["Model-Agnostic Adapter"]
    A --> P{"Execution Stage"}

    P -->|"Prefill: Hybrid Path"| SDPA["Dense SDPA Prefill"]
    P -->|"Decode: Sparse Path"| L{"Layer Role"}

    L -->|"Leader Layer (every g layers)"| GI["Global Block Indexer (r=4)"]
    GI --> CP["Candidate Pool C in CandidateCache"]

    L -->|"Follower: Reindex"| RI["Rerank inside Pool C"]
    L -->|"Follower: Selective Reuse"| SR["Reuse Previous Top-K Indices"]

    CP --> RI
    GI --> TK
    RI --> TK["Top-K Indices + Sink + Observed Tail"]
    SR --> TK

    TK --> KV["KV Store (BF16 or KIVI K8V4 / K4V4)"]
    KV --> DEC["Triton Sparse / Fused E3+A1 Decode Kernel"]

    SDPA --> BB["Backbone Preserved: Q/K/V/O, RoPE, FFN, GDN, Conv, SWA"]
    DEC --> BB
```

---

## 主要な検証済み結果

以下の数値はすべて **MI300X ROCm 10.2 環境（`r=4, K=512`）** を中心とする実測値です。本リポジトリでは、**参照実装上の理論的検索対象削減率**と、**実カーネルによる実測レイテンシ（wall-clock）および実測 Peak Allocated VRAM** を厳密に区別して報告しています。

### 1. 実測 End-to-End 速度・Peak VRAM（`N=32768`, `gen=128`, `Qwen/Qwen3-0.6B-Base`, MI300X ROCm 10.2）

- 条件: `batch=1`, `effective_input_len=32640`, `gen_tokens=128`, `BF16`, `r=4, K=512, C=2048, g=4, sink=1`, 再利用層 14 層（`{1,5,7,9,10,13,14,15,17,19,21,22,23,27}`）, `legacy_calls=0`。
- 注意: E2E ベンチマークはシステム負荷とメモリ計測のため決定的ランダム整数トークン列を用いており、各高速化率・VRAM 削減率は**同一計測 JSON 内の無改造 `dense_sdpa` 対照実行値**に対する実測比です（KIVI Run は `warmup=3, repeats=10`、BF16 Step 1e Run は `warmup=5, repeats=20`）。

| 構成 | モード / KV | Prefill 中央値 | Decode 中央値（対 Dense） | E2E 中央値（対 Dense） | Peak Alloc VRAM（対 Dense） | Main KV 密度 | 計測ログ JSON |
|---|---|---|---|---|---|---|---|
| **Dense SDPA（基準）** | BF16 / 全参照 | `579.80 ms` | `57.77 ms/tok` (`1.00x`) | `7,914.7 ms` (`1.00x`) | `5.436 GiB` (`5,837,304,832 B`) | `114,688 B/tok` (`1.00x`) | [Step 1e JSON](runs/phase7_mi300x/e2e_bench_qwen3_06b_p5_fast1e_hybrid_bf16_s42.json) |
| **HHSA Step 1e (BF16)** | Hybrid `dense_sdpa` + `triton` | `585.46 ms` (`0.99x`) | **`34.72 ms/tok` (`1.66x`)** (`28.8 tok/s`) | **`5,022.9 ms` (`1.58x`)** | `5.506 GiB` (`5,911,949,824 B`) | `114,688 B/tok` (`1.00x` ※1) | [Step 1e JSON](runs/phase7_mi300x/e2e_bench_qwen3_06b_p5_fast1e_hybrid_bf16_s42.json) |
| **HHSA + Fused Triton KIVI K8V4** | E3+A1 (`g=64, w=128, sink=4`) | `647.39 ms` (`0.90x`) | **`41.94 ms/tok` (`1.38x`)** | **`6,071.2 ms` (`1.31x`)** | **`3.547 GiB` (`-34.6%`)** (`-1.875 GiB` ※2) | **`46,988.9 B/tok` (`2.44x`)** | [K8V4 Triton JSON](runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_triton_kivi_k8v4_s42.json) |
| **HHSA + Fused Triton KIVI K4V4** | E3+A1 (`g=64, w=128, sink=4`) | `648.00 ms` (`0.90x`) | **`41.69 ms/tok` (`1.39x`)** | **`6,057.9 ms` (`1.31x`)** | **`3.114 GiB` (`-42.6%`)** (`-2.308 GiB` ※3) | **`32,736.5 B/tok` (`3.50x`)** | [K4V4 Triton JSON](runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_triton_kivi_k4v4_s42.json) |

- ※1 Step 1e (BF16) での付随キャッシュ実測: Indexer KV `29,367,296 B` (`29.37 MB`)、CandidateCache ピーク `11,248 B`。
- ※2 K8V4 JSON 内の対照 `dense_sdpa`: Prefill `580.39 ms`, Decode `57.83 ms/tok`, E2E `7,926.6 ms`, Peak Alloc VRAM `5.422 GiB` (`5,821,772,800 B`)。
- ※3 K4V4 JSON 内の対照 `dense_sdpa`: Prefill `580.84 ms`, Decode `57.88 ms/tok`, E2E `7,930.3 ms`, Peak Alloc VRAM `5.422 GiB` (`5,821,772,800 B`)。
- **コンテキスト長スケーリング（2K → 32K）**: Dense SDPA が `15.55 → 15.44 → 20.04 → 32.47 → 57.77 ms/tok` と長文で急激に遅延増加する一方、**Step 1e BF16** は `34.33 → 34.45 → 34.41 → 34.83 → 34.72 ms/tok`（16 倍長で `+0.39 ms/tok`）、**Fused Triton KIVI K4V4** は `41.64 → 41.42 → 41.36 → 41.52 → 41.69 ms/tok`（`+0.05 ms/tok`）と、2K–32K の実測範囲ではほぼ一定の Decode 遅延を示しました。ただし Leader の全ブロック探索などはコンテキスト長に依存するため、計算量が `O(1)` であることを意味しません。
- **Fused E3+A1 カーネルの効果**: Eager 実装での KIVI K4V4（[Eager K4V4 JSON](runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_kivi_k4v4_s42.json)）は 32K で Peak VRAM `3.122 GiB`（`-42.6%`）を達成するものの Decode は `59.47 ms/tok`（`0.97x`）に留まっていました。E3+A1 Triton カーネル単体マイクロベンチ（`N=32768, Ksel=512`, [`w33.log`](runs/phase7_mi300x/logs/w33.log)）では Eager 比で `5.02x`（`K8V8`: `580.3 → 115.6 µs`）、`4.96x`（`K8V4`: `663.2 → 133.7 µs`）、`6.29x`（`K4V4`: `774.7 → 123.1 µs`）の高速化を達成し、モデル全体のベンチマークでも Decode `1.39x`、E2E `1.31x`、Peak Allocated VRAM `-42.6%` を同時達成しています。

短いコンテキストでは Indexer・選択処理などの追加コストにより Dense SDPA が優位です。上記の速度・VRAM ベンチマークはランダムトークンを用いた性能試験であり、次節の品質評価とは別実験です。32K での速度・メモリ改善と同条件での品質パリティは未確認です。

### 2. 最終封印 `test.jsonl` 一発評価（`[T1]–[T4]`）

チューニングに未使用の封印テストデータセット [`data/eval_corpus_v1`](data/eval_corpus_v1/manifest.yaml) の `test.jsonl`（SHA-256: `f042cae3...`）に対して実行した最終確認結果です（暫定合格基準: `ΔNLL <= 0.03 nats/token`（paired 95% CI 併用）、Passkey 検索 `ΔEM >= -2 pp`）。

| 評価 ID | ホストモデル（構造） | 評価対象文書数 / 長さ | 主な構成・アーム | `8K` `ΔNLL` vs Dense（95% CI 等） | Passkey (`15問/長`) | 判定 / アーティファクト |
|---|---|---|---|---|---|---|
| **[T1]** | `Qwen/Qwen3-0.6B-Base` (Pure GQA) | `2K:40 / 4K:40 / 8K:37` | `p5_legacy_fp32`<br>`p5_fast_fp32` / `bf16`<br>`p5_fast_hybrid_{fp32,bf16}` | `+0.01880 [0.01579, 0.02196]`<br>`+0.01878` (legacy 差 最大 `0.000136`)<br>`+0.00000` (Dense Prefill 一致) | 全 5 アーム<br>2K/4K/8K 全て **`15/15`** | **PASS** (`quality_parity=True`)<br>[T1 JSON](runs/phase7_final_test/qwen3_06b_wave1_p5_sealed_test_s42.json) |
| **[T2]** | `Qwen/Qwen3-0.6B-Base` (+ Phase 6 KIVI) | `2K:40 / 4K:32 / 8K:16` | `K8V8` (`1.88x`, `60,875.5 B/tok`)<br>`K8V4` (`2.38x`, `48,188.0 B/tok`)<br>`K4V4` (`3.35x`, `34,188.0 B/tok`) | `+0.01260` (`ΔP5=-0.00015`)<br>`+0.01257` (`ΔP5=-0.00018`)<br>`+0.01330` (`ΔP5=+0.00055`) | 全 3 アーム<br>2K/4K/8K 全て **`15/15`** | **PASS** (`gate6_passed=True`)<br>[T2 JSON](runs/phase7_final_test/qwen3_06b_phase6_kivi_sealed_test_s42/phase6_results.json) |
| **[T3]** | `Qwen/Qwen3.5-0.8B-Base` (GDN Hybrid, Full Attn `{3,7,11,15,19,23}`) | `2K:100 / 4K:74 / 8K:36` | `indexer`<br>`hierarchical`<br>`fixed-reuse`<br>`adaptive-reuse` | `+0.00928 .. +0.01095`<br>（95% CI 上限 `<= +0.01220`） | 全 12 セル<br>2K/4K/8K 全て **`15/15`** | **PASS** (H2/H3 成立 ※4)<br>[T3 JSON](runs/phase7_final_test/qwen35_08b_gate7_sealed_test_s42/quality.json) |
| **[T4]** | `LiquidAI/LFM3-1.7B-Base` (Conv+SWA Hybrid, Sparse `{2,6,10,14,18,22}`) | `2K:100 / 4K:73 / 8K:36` | `indexer`<br>`hierarchical` / `adaptive-reuse`<br>`fixed-reuse`（対照） | 4K: `+0.01395` / `+0.01415` (`fixed`: `+0.02732`)<br>8K: `+0.02693` / `+0.02775` (`fixed`: **`+0.04464`**) | 2K: 全 `15/15`<br>4K: `15/15` (`fixed`: `13/15`)<br>8K: `14/15` (`fixed`: `13/15`) | **部分合格** (H2 支持・第 3 ホスト移植確認 ※5)<br>[T4 JSON](runs/phase7_final_test/lfm3_17b_gate7_sealed_test_s42/quality.json) |

- `[T1]` の Hybrid 構成で `ΔNLL=0` となるのは Dense Prefill で NLL を測定しているためで、Sparse Decode の出力全体が Dense と一致することを意味しません。`[T2]` は Phase 6 KIVI 品質評価であり、32K Fused Triton KIVI の統合品質試験ではありません。`[T3]` / `[T4]` の JSON は `quality_gate: not_evaluated` であり、表の合否は上記の数値基準を適用した判定です。
- ※4 `[T3]` での `adaptive-reuse`（`threshold=0.08`）は候補の変化が閾値未満であったため実質 `hierarchical` と同一の挙動となりました。
- ※5 `[T4]` は 2K の全 4 モードと 4K の `indexer` / `hierarchical` / `adaptive-reuse` が品質基準内です。4K `fixed-reuse` は Passkey `13/15` (`-13.33 pp`) で不合格、8K は全 4 モードが Passkey 基準未達（`14/15` または `13/15`）で、`fixed-reuse` は NLL も閾値超過（`+0.04464`）です。`hierarchical` の 4K `15/15`・8K `+0.02775` は、未知 `test.jsonl` でも研究仮説 H2 を支持しますが、全条件の品質合格を意味しません。

### 3. 長文特化蒸留（G2 / Wave 2.3）と Phase 0–5 マイルストーン

- **G2 長文 Recall 特化蒸留 & Hybrid 16K 検証**（`Qwen3-0.6B-Base`, `dev_E_en_4k8k_s42.jsonl.gz` 64 問の Recall 診断・8K 学習（B–F 各 128 ステップ、B: 1,048,576 トークン、C–F: 各 771,290 トークン）、[G2 JSON](runs/phase7_mi300x/g2_ablation_qwen3_06b_s42.json), [W2.3 JSON](runs/phase7_mi300x/wave1_qc_qwen3_06b_g2_arm_D_s42.json)）:
  - 通常の KL 蒸留に **Answer Mass Loss** を加えた `arm_D_mix_answer` (`λ=0.3`) により、親チェックポイント比で 16K Passkey が `10/15 → 12/15 (+13.3 pp)`、`evidence_recall` が `0.2222 → 0.2625 (+18.1%)`、`all_evidence_recall` が `0.0078 → 0.0119 (+53.5%)` へ向上。さらに **Decoy Margin Loss** を併用した `arm_E_mix_answer_margin` (`μ=0.1, m=2.0`) は最良の 8K `ΔNLL=+0.01412` と 16K Passkey `12/15` を記録しました。
  - Wave 2.3 では、`arm_D_mix_answer` の重みと Dense Prefill を組み合わせた `p5_fast_hybrid_bf16` (K-1) が **16K Passkey `14/15 (93.3%)`** を達成しました（一方 Sparse Prefill 単独の `g=4` は 16K `7/15` に留まりました）。
- **Phase 0–5（`Qwen3-0.6B-Base`, `seeds={42,43,44}`）**:
  - **Phase 0**: 無改造モデルと Dense Adapter の完全一致を確認（`max |ΔNLL| = 0.0`）。
  - **Phase 1 (Oracle)**: `r=4, K=512` にて `4K ΔNLL = +0.00733/+0.0074`, Passkey `15/15`。
  - **Phase 2 (`r=1`) vs Phase 3 (`r=4` QSA)**: Phase 2（`9.29M params`, Indexer KV `3,584 BF16 B/tok`, `4K ΔNLL = +0.0055±0.0002`, `8K Ret = 0.5778`）に対し、Phase 3 QSA（`18.47M params`, Indexer KV `1,792 BF16 B/tok` [`2.00x` 削減], 理論検索対象数 `4.00x` 削減）は `4K ΔNLL = +0.0089±0.0002`, `4K Ret = 1.0`, `8K Ret = 0.7778` を達成し、**研究仮説 H1（同予算でのブロック検索の有効性）**を支持。
  - **Phase 4 / 4b (GAD)**: `gad_g4_c2048_sink1`（`g=4, C=2048, sink=1`）で `4K +0.0081`, `8K_full +0.0166`, `Ret = 0.9333`。
  - **Phase 5 (Selective / Adaptive Top-K Reuse)**: `p5_selective_reuse_g4`（14 再利用層）および `p5_adaptive_reuse_g4` で `4K +0.0087 / +0.0085 (Ret=1.0)`、`8K_full +0.0174 / +0.0172 (Ret=0.9556 / 0.9111)`、理論検索対象削減率 vs QSA **`2.292x` / `2.788x`**、`cand_cache_end_bytes = 0`（リークなし）。推論・算術評価の **GSM-Infinite (12 問ペア)** でも `16K EM = 0.2963 ± 0.0849`（Dense 対照 `0.3056`）と品質低下を抑えました。

---

## 負の実験結果

HHSA 研究では合格基準（`AGENTS.md §13`）を満たさなかった手法を事後修正せず「不採用・不合格」として明示記録しています。

| 実験項目 | 主な構成 | 観測結果（不合格理由） |
|---|---|---|
| **全層無条件 Top-K 再利用** (`p5_blanket_reuse_g4`) | 保護対象層を問わず `g=4` で直接再利用 | `4K ΔNLL=+0.0445`, `8K_full +0.0545`, `16K +0.0998`, `16K Ret=0.3778` で大幅劣化 |
| **Per-token 対称 INT8 KV** (`p6c_int8`) | Phase 6a/6c 事前検証、チャネル/ブロック考慮なしの per-token 量子化 | `4K/8K ΔNLL=+0.0347/+0.0350 (>0.03)`, Passkey `14/15` で基準未達 |
| **`head_dim` グループ INT4 KV** (`p6c_int4_g64/g32/g32_w64`) | `head_dim` 軸グループ量子化 | `ΔNLL = +2.51 .. +4.69`, Passkey `0/15` で言語モデル崩壊 |
| **ゼロショット層間 KV 共有** (`p6a_shared_g2`, `p6a_vonly_g2`) | K+V 直接共有 / V-only 共有（事前学習・適応なし） | `ΔNLL = +1.7207 .. +12.8213`, Passkey `0.0` で破綻（[`p6_6b_6a`](runs/phase6_kv_opt/p6_6b_6a_s42/phase6_results.json)） |
| **Main KV ブロック圧縮** (`p6b_compress_r2_w512` / `r4_w512` / `r4_w256`) | Indexer ではなく Main Attention 用 KV をブロック平均圧縮 | 局所ウィンドウ内のみ機能（長距離検索 `EM = 0.00–0.20`）、`4K/8K NLL +0.0374..+0.0817` |
| **1-row/CTA Triton Prefill** | 疎マスク付き Prefill を 1-row/CTA カーネルで実行 | Flash SDPA 比で **`3.50–7.42x` 低速** (RTX 5090) / **`2.0–6.0x` 低速** (MI300X) のため廃止し Hybrid Prefill へ移行 |
| **3D reduction GQA / CDNA3 VGPR spill** | GQA 3D reduction Triton 化・CDNA3 `grouped=True` (`D=256, n_rep=4`) | GQA 3D reduction は `1.3186 → 4.8151 ms` へ悪化、CDNA3 `grouped=True` は VGPR spill で `0.0742 → 0.1288 ms` へ悪化 |

---

## リポジトリ構成

```text
HHSA/
├── AGENTS.md                        # 研究開発指針・不変条件・Gate 基準
├── STATUS.md                        # Phase 0–7 進捗・実行ログ・未解決課題の台帳
├── pyproject.toml                   # パッケージメタデータ (hhsa==0.1.0, requires-python >= 3.14)
├── requirements.lock.txt            # 初期環境ロックファイル
├── configs/                         # Phase 0–7 / Hybrid 3機種 / GSM-Infinite / Recall-Distill YAML 設定
├── data/
│   ├── eval_corpus_v1/manifest.yaml  # 評価コーパス (dev/test) 復元マニフェスト & SHA-256
│   ├── train_corpus_v1/manifest.yaml # 学習コーパス復元マニフェスト & SHA-256
│   └── recall_grid/*.jsonl.gz        # 根拠・偽レコード付き合成長文検索課題 (6ファイル)
├── docs/                            # 設計・分析・Phase 8–11 マスター研究計画書 (全6件)
├── runs/                            # Phase 0–7 および Phase 8 初期回収の実測 JSON / マニフェスト / ログ
├── src/hhsa/
│   ├── __init__.py                  # hhsa CLI エントリスタブ (Hello from hhsa!)
│   ├── adapters/                    # base.py, qwen3.py, hybrid.py (バックボーン非破壊アダプタ)
│   ├── cache/                       # candidate_cache.py, hf_kivi_cache.py, quantized/shared/compressed KV
│   ├── core/                        # contracts.py, compressor.py, indexer.py, selector.py, hierarchical_indexer.py, phase5_reuse.py, sparse_attention.py, oracle.py, observer.py
│   ├── kernels/                     # torch_reference.py, triton_sparse.py, triton_indexer_score.py, triton_kivi_sparse.py
│   ├── recall_grid/                 # 長文根拠付き合成データ生成・評価 (Apache-2.0 由来含む)
│   ├── training/                    # host_loading.py, distillation.py, hierarchical_distillation.py, recall_distillation.py, train_corpus.py
│   ├── eval/                        # rows_restore.py, e2e_benchmark.py, phase6_eval.py, hybrid_quality.py, wave1_quality_check.py, gsm_infinite.py 等
│   └── utils/                       # device.py, batch_tuner.py, run_log.py
└── tests/                           # 32 テストファイル・計 401 test_* 関数
```

---

## 環境構築とクイックスタート

### 1. 前提環境とセットアップ

- [`pyproject.toml`](pyproject.toml) は Python `>= 3.14`（`.python-version` は `3.14`）を指定しており、デフォルトの `[tool.uv]` インデックスは Windows / Intel XPU 環境向けに構成されています（`torch==2.15.0+xpu` 等のローカル開発環境を前提としています）。
- **Linux CUDA / AMD ROCm 環境**（MI300X ROCm 10.2 等）では、環境適合版の PyTorch / Triton と `transformers>=4.51.0`、`datasets`、`accelerate`、`pyyaml`、`pytest` を導入した仮想環境上で、リポジトリ直下から `PYTHONPATH=src` を付与してモジュール実行してください（参照: [`requirements.lock.txt`](requirements.lock.txt)）。

### 2. コーパス復元（必須・評価先行）

生の `.jsonl` コーパスファイルはリポジトリに含まれないため、[`hhsa.eval.rows_restore`](src/hhsa/eval/rows_restore.py) を用いて HuggingFace から復元します。重複除外の保証上、**必ず `eval` を先に復元してから `train` を復元**してください。

```bash
PYTHONPATH=src python -m hhsa.eval.rows_restore eval --config configs/phase0.yaml \
  --expect-sha 64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812
PYTHONPATH=src python -m hhsa.eval.rows_restore train --config configs/phase2.yaml \
  --expect-sha e1d0b416d3dfedbdb2a0c404a0e4bb0bb2265d0c5443c657b10b95faaa0b6bff
```

### 3. ユニットテスト（実モデルダウンロード不要の高速テスト）

```bash
PYTHONPATH=src pytest -m "not real_model"
```

### 4. End-to-End 速度・VRAM ベンチマーク（`e2e_benchmark`）

[`hhsa.eval.e2e_benchmark`](src/hhsa/eval/e2e_benchmark.py) を用いて `dense_sdpa` と HHSA（Step 1e Hybrid BF16 / Fused Triton KIVI）のレイテンシと Peak Allocated VRAM を比較します。なお、`--checkpoint` を省略した場合はベンチマーク用の決定的ランダム初期化 `IndexerBank` を用いてシステム遅延・メモリ計測のみを行います（実学習モデルの計算品質・挙動と揃える場合は `--checkpoint <path/to/indexer.pt>` を指定してください）。

```bash
# Step 1e: Hybrid Prefill (dense_sdpa) + Triton Sparse Decode (BF16)
PYTHONPATH=src python -m hhsa.eval.e2e_benchmark \
  --mode phase5 --follower-mode reindex --reuse-layers 1,5,7,9,10,13,14,15,17,19,21,22,23,27 \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --skip-dense-mask \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 5 --repeats 20 \
  --out runs/phase7_mi300x/e2e_bench_bf16.json

# Fused Triton KIVI K4V4 追加（Decode 1.39x 高速化 + Peak VRAM -42.6%）
PYTHONPATH=src python -m hhsa.eval.e2e_benchmark \
  --mode phase5 --follower-mode reindex --reuse-layers 1,5,7,9,10,13,14,15,17,19,21,22,23,27 \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --kv-cache-mode kivi_k4v4 --kivi-group-size 64 --kivi-recent-window 128 --kivi-sink-tokens 4 \
  --skip-dense-mask \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 3 --repeats 10 \
  --out runs/phase6_kv_opt/e2e_bench_kivi_k4v4.json
```

### 5. Phase 6 KIVI 品質評価（`phase6_eval`）

`--base-mode phase5`（既定）で実行する場合は学習済み Indexer の `--checkpoint` が必須です。

```bash
PYTHONPATH=src python -m hhsa.eval.phase6_eval \
  --run-dir runs/phase6_kv_opt/p6_kivi_dev \
  --config configs/phase6.yaml \
  --checkpoint <path/to/indexer.pt> \
  --arm p6c_kivi_k8v8_g64_w128 --arm p6c_kivi_k8v4_g64_w128 --arm p6c_kivi_k4v4_g64_w128 \
  --split dev
```

### 6. ハイブリッドモデル移植評価（`hybrid_quality`）

[`hhsa.eval.hybrid_quality`](src/hhsa/eval/hybrid_quality.py) は位置引数 `<host>`（`qwen35`, `qwen35-9b`, `lfm3`）とローカル HF キャッシュ等の `--model-root <dir>`（`<model-root>/<repo>/<revision>` 構成）を受け取ります。`token-oracle` / `block-oracle` モードではチェックポイント不要、学習済みモード（`indexer`, `hierarchical`, `fixed-reuse`, `adaptive-reuse`）では `--checkpoint` が必須です。

```bash
# Block Oracle 診断（checkpoint 不要）
PYTHONPATH=src python -m hhsa.eval.hybrid_quality qwen35 \
  --model-root <path/to/hf_cache> \
  --run-dir runs/phase7_portability/qwen35_oracle \
  --split dev --length 2048 --length 4096 --length 8192 --mode block-oracle

# 学習済み Indexer の移植品質評価（checkpoint 必須）
PYTHONPATH=src python -m hhsa.eval.hybrid_quality qwen35 \
  --model-root <path/to/hf_cache> \
  --run-dir runs/phase7_portability/qwen35_dev \
  --split dev --length 2048 --length 4096 --length 8192 \
  --mode indexer --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --follower-to-leader "11:7,19:15,23:15" \
  --checkpoint <path/to/indexer.pt>
```

---

## 固定モデルとテスト実績

再現性確保のため、すべての実験は以下の固定リビジョン・データセット SHA で実施しています。

### 固定ベースモデル（HuggingFace Revision SHA）

| ホストモデル | アーキテクチャ種別 | 固定 Commit SHA | 主な用途 |
|---|---|---|---|
| `Qwen/Qwen3-0.6B-Base` | Pure GQA (28 層) | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | Phase 0–7 主基準・Step 1e・KIVI・G2 蒸留 |
| `Qwen/Qwen3.5-0.8B-Base` | GDN + Full Attention Hybrid | `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` | Gate 7 第 2 ホスト移植・`[T3]` 封印評価 |
| `LiquidAI/LFM3-1.7B-Base` | Short-Conv + SWA + Full Attention | `7bca5038823c0d0f14efe06439109354a10e014c` | Gate 7 第 3 ホスト移植・`[T4]` 封印評価 |
| `Qwen/Qwen3.5-9B-Base` | GDN + Full Attention Hybrid (32 層 / 全域 8 層) | `68c46c4b3498877f3ef123c856ecfde50c39f404` | Stage 0 移植・4K Block Oracle (`+0.00181, 15/15`)・Phase 8 初期 5M `r=4` 蒸留＆20 文書 `dev` 評価（8K `g=2`/`selective` `ΔNLL <= +0.0101`, Passkey `15/15`, [`runs/phase8_mi300x/`](runs/phase8_mi300x)；`.pt` は git 外・E2E config 修正待ち） |

### コーパス SHA-256

- **評価コーパス（[`data/eval_corpus_v1/manifest.yaml`](data/eval_corpus_v1/manifest.yaml)）**: `dataset_sha = 64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812`
  - 封印 `test.jsonl`: `f042cae31fd07fbe8f63774b8941fde2e5055ae160b7b3e64bac7fd62140bb3b`
- **学習コーパス（[`data/train_corpus_v1/manifest.yaml`](data/train_corpus_v1/manifest.yaml)）**: `train_dataset_sha = e1d0b416d3dfedbdb2a0c404a0e4bb0bb2265d0c5443c657b10b95faaa0b6bff`

### 記録済みユニット・結合テスト実績（`tests/` 32 ファイル / 401 テスト関数）

| 実行環境 | 対象スイート | 結果（記録値） | 参照 |
|---|---|---|---|
| **MI300X ROCm 10.2** | Step 1e 実行時テスト群 | `239 passed, 0 failed, 0 skipped` | [`step1e_w2.log`](runs/phase7_mi300x/logs/step1e_w2.log) |
| **MI300X ROCm 10.2** | Fused Triton KIVI スイート | `108 passed, 16 skipped (CPU interpreter専用), 0 failed` | [`STATUS.md`](STATUS.md) |
| **MI300X ROCm 10.2** | KIVI E2E / Hybrid / Recall 回帰スイート | `31 passed, 0 failed` | [`wave2_3.log`](runs/phase7_mi300x/logs/wave2_3.log) |
| **Windows Local (`torch 2.15.0+xpu`)** | Step 1e 実行時テスト群 | `274 passed, 103 skipped (CUDA), 0 failed` | [`STATUS.md`](STATUS.md) |
| **Windows Local (`torch 2.15.0+xpu`)** | Fused Triton KIVI スイート | `90 passed, 34 skipped, 0 failed` / `TRITON_INTERPRET=1`: `16 passed, 1 skipped, 0 failed` | [`STATUS.md`](STATUS.md) |

---

## ドキュメント一覧

| 文書 | 内容 |
|---|---|
| [`AGENTS.md`](AGENTS.md) | 研究規範（v2.2）、最終目標 A/B、Gate 0–11 合格原則、マルチモーダル/MoE/QAT 非破壊不変条件 |
| [`STATUS.md`](STATUS.md) | 全 Phase 完了状況、最新実測コマンドと結果、`[T1]–[T4]` および Phase 8 回収資産の監査証跡 |
| [`docs/hhsa_phase8_11_roadmap.md`](docs/hhsa_phase8_11_roadmap.md) | **Phase 8–11 マスター研究計画書**（256K 長文段階蒸留・カーネル・並列実行・LFM2.5 MoE・Gemma 4 12B/26B A4B QAT・384K/512K 外挿） |
| [`docs/hhsa_optimization_roadmap.md`](docs/hhsa_optimization_roadmap.md) | Phase 6–7 現状監査・Wave 0–3 高速化（Hybrid Prefill、Triton Decode、Fused E3+A1 KIVI）記録と失敗ブラックリスト |
| [`docs/hybrid_sharing_schedule_analysis.md`](docs/hybrid_sharing_schedule_analysis.md) | ハイブリッド機種（`Qwen3.5`, `LFM3`）における候補共有スケジュール分析 |
| [`docs/long_context_indexer_training.md`](docs/long_context_indexer_training.md) | 長文 Indexer 蒸留（Answer Mass Loss / Decoy Margin Loss / Recall Grid）の実装仕様 |
| [`docs/qsa_long_context_distillation.md`](docs/qsa_long_context_distillation.md) | 27B QSA 先行研究知見の参照整理と長文蒸留比較ノート |
| [`docs/indexer_training_adaptation_plan.md`](docs/indexer_training_adaptation_plan.md) | Indexer 事前学習・適応学習パラメータ計画 |

---

## 現在の制約と今後の課題

### 現在の制約（Known Limitations）

- **16K 時点での Sparse Prefill の検索限界**: Hybrid Prefill（`dense_sdpa`）＋ G2 `arm_D_mix_answer` により 16K Passkey は `14/15 (93.3%)` を達成していますが、Prefill 側も `g=4` Sparse のみにすると 16K Passkey は `7/15` に低下します。
- **`KIVI` 適用時の Prefill オーバーヘッド**: `N=32768` において `K8V4` / `K4V4` は Peak VRAM を `-34.6%` / `-42.6%` 削減する一方、量子化とキャッシュ書き込みにより Prefill 時間が `579.8–580.8 ms → 647.4–648.0 ms`（`+約67 ms`）へ増加します。極短トークン生成のみを行うワークロードでは End-to-End 短縮幅が小さくなります。
- **第 3 ホスト 8K Passkey・適応再利用の検証幅**: `LFM3-1.7B` の `test.jsonl` 8K Passkey（`n=15`）は `14/15`（`-6.67 pp`, 1 問差）であり小サンプル上の不確実性を残します。また `Qwen3.5-0.8B` における `adaptive-reuse` (`threshold=0.08`) はテスト上で実質 `hierarchical` と同じ動作に収束しています。
- **`Qwen3.5-9B` の E2E ベンチ互換性と Phase 8 未統合試作**: `Qwen/Qwen3.5-9B-Base` は [`runs/phase8_mi300x/`](runs/phase8_mi300x) にて 5M `r=4` QSA 蒸留（`r2_qwen35_9b_5m_s42`）および 20 文書 `dev` 品質評価（2K/4K/8K 全モード Passkey `15/15`、8K `ΔNLL <= +0.0101`）のログ・JSON を保全済みですが、`e2e_benchmark.py` が `Qwen3_5Config.vocab_size` 属性参照エラーで未完走であり、学習重み（`.pt`）およびリモート試作（`static_decode_graph.py`, `gad_recall_distillation.py`）の本線統合は Phase 8A の対象です。
- **パッケージ CLI 未統合**: `pyproject.toml` の `hhsa` コマンドはスタブのままです。

### 次期ロードマップ（Phase 8–11、詳細: [`docs/hhsa_phase8_11_roadmap.md`](docs/hhsa_phase8_11_roadmap.md)）

- **Phase 8A（基盤完成・先行診断・15 項目 Profiler）**: `Qwen3.5-9B` E2E config 修正、未コミット StaticCache/Graph・GAD+Recall 試作の監査統合、Partial RoPE 監査・`LFM3` Gate-aware Oracle / Layer 18 保護診断、Native 最適化環境整備、Phase 8–11 新評価分割作成。
- **Phase 8B（4K → 256K 長文検索品質）**: 全行列/ディスクキャッシュを排した **Online LSE Streaming Block-Teacher（メモリ削減）**＋**Query Row Sampling / Candidate-restricted Teacher（二次計算量削減・実測学習コスト比較）**、GAD+Answer Mass/Margin 統合蒸留、コンテキスト方向 **Super-block → Micro-block 2 段検索**、層別 Adaptive `K/C`、および独立候補（Grouped Per-head KL / Shared LSE / Max-Max / 圧縮・選択粒度分離）。
- **Phase 8C（カーネル主要トラック）**: Tensor Core 実稼働の **INT8 Indexer（PTQ 未達時は Indexer-only QAT）**、Score+Top-K 融合、Gemma 4 Global 層 **`head_dim=512` 対応 Sparse Decode（二重保持 KIVI 対照 vs `attention_k_eq_v=true` 共有射影を再構成する新規 `Shared-Projection KV Cache` 融合 Kernel）**、および **FlashAttention 型 2D Block-Sparse Prefill**（A800 / MI300X / RTX 5090 別最適化）。
- **Phase 8D（並列実行主要トラック）**: 2〜3 Stream 非同期実行、FFN/MoE 演算中の次 Global 層 **Lookahead Prefetch**、Double Buffering、モデル全体 CUDA/HIP Graph、必要時の Context/Tensor Parallelism。
- **Phase 8E（MoE 先行実証）**: `LiquidAI/LFM2.5-8B-A1B-Base`（4K→128K）による凍結 Router/Expert 互換性・Router 変動診断・MoE×Lookahead 重複実行の実証。
- **Phase 9–10（256K 統合基盤 & Gemma 4 QAT 2 大目標完成）**: A800 80GB HBM 優先 KV 階層（標準 BF16 二重保持 Global KV は 256K で 12B `4.00 GiB` / 26B `5.00 GiB`；32GB GPU 動作は保証せず実測 Gate 判定）と 256K 同時評価基盤（Phase 9）を経て、Phase 10A でまず **`Gemma 4 E2B`（通常 BF16 / `qat-q4_0-unquantized` / 実 `Q4_0` 等の 3 形態×Dense/HHSA 比較、Indexer 移植差と必要時の実量子化再蒸留、INT8 Indexer PTQ/QAT＋KIVI 統合、テキスト・画像・音声非劣性、128K 速度・VRAM 先行実証）**および E2B 非搭載機構（12B Unified・26B MoE・`attention_k_eq_v=true`・256K 位置表現）の **12B/26B 最小構成・部分層テスト**を実施 → **`Gemma 4 12B QAT HHSA`（Unified マルチモーダル・画像内双方向マスク保全・7 段階混合蒸留・実低ビット 256K 推論：Phase 10A/10B）** → **`Gemma 4 26B A4B QAT HHSA`（Global 5 層 Adaptive `K/C`・QAT 4 条件対照・実低ビット MoE 256K 推論：Phase 10C）** を完成。
- **Phase 11（発展研究：384K / 512K Context Extrapolation）**: 256K 完成後、位置表現整合と統制比較（条件 A〜I）により 256K 切り詰めを上回る実タスク性能向上（Level 3）を検証。

---

## ライセンスと帰属表示

- **HHSA 独自コードのライセンス**: [BSD 2-Clause License](LICENSE)（Copyright (c) 2026, Rumia Channel）。商用利用・改変・ソースまたはバイナリの再配布が可能です。再配布時は著作権表示・ライセンス条件・免責条項を保持してください。第三者由来の部分は元のライセンスおよび帰属表示に従い、トップレベルの BSD 2-Clause はそれらを置き換えるものではありません。
- **Apache-2.0 帰属表示（`src/hhsa/recall_grid/`）**: [`src/hhsa/recall_grid/`](src/hhsa/recall_grid) 配下の `core.py`、`generator.py`、`scoring.py`、`solver.py` 等のモジュールは、`kuraneko1/qsa-indexer-forge`（`scripts/recall_grid/recall_grid.py` @ `9eb7192828ebc6234a892d718fc775b3df648596`）に基づく派生実装を含み、Apache License 2.0 が適用されます（各ファイルの先頭ヘッダを参照；`tokenize.py` 等 HHSA 固有の拡張ファイルを含みます）。
- **復元対象コーパスのライセンス**: [`rows_restore`](src/hhsa/eval/rows_restore.py) が復元するコーパスは元データセットのライセンスに従います（[`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia): `cc-by-sa-3.0`、[`codeparrot/codeparrot-clean-valid`](https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid): `mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `isc`, `unlicense`、[`data/eval_corpus_v1/manifest.yaml`](data/eval_corpus_v1/manifest.yaml) 参照）。
- **ベースモデルのライセンス**: 検証に用いる各事前学習モデル（`Qwen/Qwen3-0.6B-Base`, `Qwen/Qwen3.5-0.8B-Base`, `LiquidAI/LFM3-1.7B-Base`, `Qwen/Qwen3.5-9B-Base`）の利用条件は各モデル配布元のライセンスに従います。
