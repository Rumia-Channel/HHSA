# HHSA — Hybrid Hierarchical Sparse Attention

> [!NOTE]
> **仮公開 / Research Preview（Phase 0–7 完了・封印評価済 ／ Phase 8–10A Universal HHSA & Gemma 4 12B / Qwen3.5-9B 実機検証進行中）**
>
> 本リポジトリは **Hybrid Hierarchical Sparse Attention (HHSA)** の研究開発コード・実験設定・監査証跡を公開する**研究プレビュー版**です。Phase 0〜7（Pure / GDN / Short-Conv+SWA 3系統移植・KIVI 融合カーネル・封印 `test.jsonl` 一発評価）の完了資産を無変更で保全したうえで、モデル非依存の **Universal HHSA ランタイム**（`Gemma 4 12B Unified` 48層 Whole-Model Static CUDA Graph、`D=512 Shared-Projection KV`、`QK-RMSNorm + Block-LOO` 長文カリキュラム蒸留、`H3-R1 / H4` Coarse-to-Fine 階層選択、`Qwen3.5-9B` 64K/128K 実証、および Request Y Phase F 統合検証基盤）までを収録しています。
>
> SOTA や本番運用レディを主張するものではなく、棄却された仮説・負の実験結果・事後監査による訂正（Errata）を含め、`IMPLEMENTED` / `CPU_VERIFIED` / `GPU_VERIFIED` / `SCREENING_PASS` / `FORMAL_PASS` / `FAIL` / `INCONCLUSIVE` / `NOT_RUN` を厳格に区別して記録しています。
>
> - **CLI と実行エントリ**: 共通モデル非依存パイプラインは [`python -m hhsa.cli.universal_run`](src/hhsa/cli/universal_run.py) から実行できます（`pyproject.toml` のコンソールスクリプト `hhsa`［[`src/hhsa/__init__.py`](src/hhsa/__init__.py)］は互換用スタブのままです）。個別評価・学習・キャンペーンは `PYTHONPATH=src python -m hhsa.{eval,training,research}.*` から実行します。
> - **データ・重み管理と汚染防止**: 大容量の学習済み重み（`*.pt`）および生の第三者コーパス本文（`*.jsonl`）は git に含めず、SHA-256 付き復元マニフェスト（[`data/`](data)）および研究アーカイブ（[`RumiaChannel/HHSA-Research`](https://huggingface.co/RumiaChannel/HHSA-Research)）で管理しています。Phase 7 で単回使用した `eval_corpus_v1/test.jsonl` 以外の封印ホールドアウトは未接触です。
> - **ライセンス**: HHSA 独自コードは [BSD 2-Clause License](LICENSE) で公開しています。第三者由来のコード・データ・ベースモデルにはそれぞれのライセンスが適用されます（「[ライセンスと帰属表示](#ライセンスと帰属表示)」参照）。
> - 研究中の成果物は[こちら(Hugging Face)](https://huggingface.co/RumiaChannel/HHSA-Research)。

標準的な Decoder-only / Multimodal Transformer（Pure GQA / Gated DeltaNet / Short-Conv / Sliding Window Attention / MoE / Unified Multimodal）の**バックボーン重みと量子化適応を完全凍結（非破壊）で保持**したまま、**QSA 型 Micro-block Indexer (`r=4`)** と **Coarse-to-Fine 階層検索・層間候補再利用・圧縮 Static KV Cache** をモデル非依存アダプタ越しに統合する疎 Attention・超長文推論研究フレームワークです。

Phase 0〜7 の基盤実証を受け、Phase 8〜11（マスター計画: [`docs/hhsa_phase8_11_roadmap.md`](docs/hhsa_phase8_11_roadmap.md)）では最終成果物として以下の **256K 超長文・実低ビット QAT フラッグシップ 2 モデル**（および完成後の **384K / 512K Context Extrapolation**）の完成を目指しています：

- **主目標 A：`Gemma 4 12B QAT HHSA`**（`google/gemma-4-12B-it-qat-q4_0-unquantized` @ `b6ed8627...` 基盤 / 256K / Global 8 層 `H_kv=1, D=512, attention_k_eq_v=True` + SWA 40 層 / テキスト・画像・動画・音声・多言語維持 / 実低ビット推論＋INT8 Indexer＋`Shared-Projection KV`＋Whole-Model CUDA Graph）
- **主目標 B：`Gemma 4 26B A4B QAT HHSA`**（`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` @ `f1e06dc5...` 基盤 / 256K / Global 5 層 `H_kv=2, D=512`・128 Experts Top-8 / テキスト・画像・動画＋MoE Routing 維持 / Global 5 層適応 `K/C`＋実低ビット推論＋MoE×Lookahead 並列実行；先行 MoE ホスト: `LiquidAI/LFM2.5-8B-A1B-Base` @ `6cfb83b0...`）

---

## 目次

- [概要とコア設計](#概要とコア設計)
- [主要な検証済み結果](#主要な検証済み結果)
- [負の実験結果と監査訂正記録](#負の実験結果と監査訂正記録)
- [リポジトリ構成](#リポジトリ構成)
- [環境構築とクイックスタート](#環境構築とクイックスタート)
- [固定モデルとテスト実績](#固定モデルとテスト実績)
- [ドキュメント一覧](#ドキュメント一覧)
- [現在の制約と今後の課題](#現在の制約と今後の課題)
- [ライセンスと帰属表示](#ライセンスと帰属表示)

---

## 概要とコア設計

HHSA は「既存モデルの Q/K/V/O 射影・QK-Norm・RoPE・FFN・MoE Router/Expert・GDN・Short-Conv・SWA・Multimodal Projector を一切改変せず、Global（Full）Attention 層のみを選択的かつ厳密に因果的（マルチモーダル時は Native Mask 準拠）に疎化する」という不変条件の下で設計されています（[`AGENTS.md`](AGENTS.md)）。

1. **QSA 型 `O(S/4)` Incremental Block Indexer (`r=4`) と `QK-RMSNorm` + `Block-LOO` 蒸留**
   - バックボーンとは独立した軽量 Indexer Q/K 射影（標準 `d_idx=128, r=4`）と INT8 増分ブロックキャッシュ（[`incremental_block_indexer_cache.py`](src/hhsa/cache/incremental_block_indexer_cache.py)）により、検索メタデータを `r=1` 比 `1/4` に圧縮します。
   - 多文書・多言語長文で隠れ状態ノルム差から生じる KL 発散爆発を防ぐモデル非依存 **`QK-RMSNorm` (`N2a`)** と、二次行列 `O(S^2)` や全語彙 `lm_head` を一切実体化しない 256K 対応 3-pass ストリーミング **`T2 Block-LOO`（Leave-One-Out）教師＋段階カリキュラム蒸留**（[`indexer_curriculum.py`](src/hhsa/core/indexer_curriculum.py), [`long_context_curriculum.py`](src/hhsa/core/long_context_curriculum.py)）を採用しています。
2. **Coarse-to-Fine 階層選択（`H3-R1` / `H4`）と CSA2 型層間候補再利用**
   - **コンテキスト方向の 2 段選択 (`H3-R1` / `H4`)**: `r=4` ブロック単位の粗検索（必要に応じ `+4 B/block` のブロック内分散を加える `H4 mean_plus_var`）で候補集合 `C`（例: `C/K=2`）を抽出した後、**圧縮 KV キャッシュから候補 `C` のみを直接復元してトークン粒度 `Q·K` 再ランキング（`R1`）** を行うことで、`r=4` の省メモリ性を保ったままブロック内無関係トークン混入（Error Component #3）を除去します（[`hierarchical_selection.py`](src/hhsa/core/hierarchical_selection.py)）。
   - **層方向の階層共有（Phase 4–5 CSA2 / Selective Reuse）**: 多数の Full Attention 層を持つモデルでは Leader 層（間隔 `g=4` 等）が候補プール `C` を [`CandidateCache`](src/hhsa/cache/candidate_cache.py) に共有し、Follower 層が `C` 内再ランキングまたは事前診断合格層での Top-K 直接再利用を行います。少数 Global 層（5〜8 層）のハイブリッド/MoE モデルでは層別感度に基づく独立/適応予算配分（[`universal_calibrator.py`](src/hhsa/core/universal_calibrator.py)）をサポートします。
3. **Universal Architecture Discovery & Model-Agnostic Adapter**
   - [`architecture_discovery.py`](src/hhsa/core/architecture_discovery.py) が `config` と実 `nn.Module` 階層から層種別・異種 `head_dim`（`64..512`）・`attention_k_eq_v`・層間 KV 共有（`num_kv_shared_layers`）・Proportional RoPE・`scaling=1.0`・MoE・マルチモーダルマスク規則を自動検出し、未検証機能を推測で有効化しない Capability Matrix を構築します。
   - モデル固有フックは [`src/hhsa/adapters/`](src/hhsa/adapters)（`Qwen3Adapter`, `Qwen35Adapter`, `Lfm3Adapter`, `Lfm25MoEAdapter`, `Gemma4Adapter`）に完全隔離され、`Gemma4Model`（Global 因果のみ）と `Gemma4UnifiedModel`（Global 因果∪画像双方向スパン）の双方で Native Multimodal Mask とモダリティ境界不跨ぎ `r=4` ブロックを保全します（[`modality_boundary.py`](src/hhsa/core/modality_boundary.py)）。
4. **Universal Composable Static Cache（二重保持 KIVI & Gemma 4 `D=512 Shared-Projection KV`）**
   - [`UniversalStaticCache`](src/hhsa/cache/universal_static_cache.py) および [`HFKiviCache`](src/hhsa/cache/hf_kivi_cache.py) により、(a) 標準 BF16 KV、(b) KIVI 型非対称量子化二重保持 KV（`K8V8` / `K8V4` / `K4V4`）、(c) Gemma 4 の `attention_k_eq_v=True` を活かして単一の共有射影表現のみを INT8 / packed INT4 保持し選択トークンにのみ `k_norm`+ProPE / `v_norm` を融合適用する **`Shared-Projection KV`**、(d) 0 バイト alias 層間共有 KV（E2B 20 層）、(e) ゼロコピー環状バッファ SWA KV、および (f) GDN/Conv 再帰状態を単一の静的アドレス空間で管理します。
   - `snapshot_bounded_prefill_state()` / `restore_bounded_prefill_state()` により、`data_ptr()` を一切変えずに `O(W)` 環状領域・端数ブロックのみをビット完全復元（`max_logit_diff = 0.0`）します。
5. **Zero-Sync Fused Triton カーネル & Whole-Model Static CUDA Graph**
   - Decode ホットパスから `.item()` / `.cpu()` / `nonzero` 等の GPU→CPU 同期を全廃し、INT8 ブロックスコアリング、単一起動融合 Triton `K2+K3+K4`（圧縮 `Shared-Proj` / KIVI からの直接 gather + 逆量子化 + RMSNorm + Proportional RoPE + `R1` スコア計算）、および位置バイアスのない 64-bit 辞書順 Top-K を統合しています。
   - 48 層 `Gemma 4 12B Unified` や 32 層 `Qwen3.5-9B` を丸ごと **Whole-Model Static CUDA Graph** としてキャプチャ・再生し、Eager 実行時の Python/微小カーネル起動オーバーヘッドを除去します（[`unified_production_runner.py`](src/hhsa/core/unified_production_runner.py)）。Prefill は `logits_to_keep=1` とチャンク/タイル境界付きステージング（`Design C/E` および `Native Prefill G0–G4`）でピーク VRAM を抑制します。

```mermaid
flowchart LR
    H["Frozen Backbone Hidden States"] --> AD["Universal Discovery & Adapter"]
    AD --> STAGE{"Execution Stage"}

    STAGE -->|"Prefill (Bounded Chunk / SDPA)"| PRE["Chunked Native / Streaming Prefill (logits_to_keep=1)"]
    PRE --> CACHE["UniversalStaticCache (Shared-Proj INT8/INT4 | KIVI K8V4/K4V4 | SWA Ring | GDN/Conv)"]

    STAGE -->|"Decode (Whole-Model Static CUDA Graph)"| IDX["INT8 Coarse Block Indexer (r=4, QK-RMSNorm)"]
    IDX --> POOL["Candidate Pool C (+ Layer Sharing / Reuse)"]
    CACHE --> FUSED["Fused Triton Gather + Dequant + Norm/RoPE + R1 Rerank"]
    POOL --> FUSED
    FUSED --> TOPK["Bit-Packed int64 Lexicographic Top-K + Sink + Recent"]
    TOPK --> SPARSE["Sparse Attention / Split-K Fused Decode"]
    SPARSE --> OUT["Preserved Backbone (FFN, MoE, SWA, GDN, Conv)"]
```

---

## 主要な検証済み結果

本リポジトリでは**理論削減率**と**実機カーネルの壁時計時間・物理メモリ実測値**を厳密に区別し、かつ探索的スクリーニング（`SCREENING_PASS`）と正式確認（`FORMAL_PASS`）を分離して報告します。

### 1. 主目標 A 基盤：`Gemma 4 12B Unified` 実重み検証（NVIDIA H100 80GB, Request S〜Y）

- **対象バックボーン**: `google/gemma-4-12B-it-qat-q4_0-unquantized` @ `b6ed86275a6a5735884e208bfed95b445a684ca2`（48 層: SWA 40 層 `D=256, W=1024` + Global 8 層 `[5,11,17,23,29,35,41,47]` `H_q=16, H_kv=1, D=512, attention_k_eq_v=True`、全パラメータバイト SHA-256 凍結一致 `True`）。先行機 `Gemma 4 E2B QAT`（@ `6befbaca...`, Global `D=512` + Native 層間 KV 共有 20 層 0 追加バイト）でも Gate 0 / 14 チェック合格済（[Report 16](docs/research_phase_20261221/16_universal_integration_and_gemma4_real_validation.md)）。
- **512 ステップ全トークン連続 CUDA Graph 完全一致（`P1`, [Report 26 §2.2](docs/research_phase_20261221/26_request_x_phase_e_quality_recovery_diagnostics_and_generalization.md)）**: 非整列 Prefill 長 `start_pos=2051` から `512` 連続 Decode ステップ（`r=4` 境界・KIVI フラッシュ境界・SWA リング周回をすべて横断）を毎ステップ検証し、Eager 比 **`cum_max_abs_err = 0.0`, `KL = 0.0`, `top1 = 1.0`, `graph_private_pool_delta = 0 B`**、Triton カーネル起動率 `100%`（PyTorch フォールバック `0`）を確認。

#### 1.1 48 層 Whole-Model Static CUDA Graph 正式 Decode 速度 & 物理 KV 削減（`gen128 / repeat5 / warmup3`, `exact_reset=True`）

不当に遅い Eager Dense だけでなく、**同一 48 層 CUDA Graph ハーネス内で検証した最速 Graphed Dense BF16（`B_packed_q_masked_graph`）** を主対照とした Apples-to-Apples 実測値です（[Report 25 §4](docs/research_phase_20261221/25_request_w_phase_d_correctness_cuda_graphs_streaming_prefill_and_portability.md), [Report 26 §3–§5](docs/research_phase_20261221/26_request_x_phase_e_quality_recovery_diagnostics_and_generalization.md)）。

| 文脈長 `S` | 実行構成（48 層 Gemma 4 12B, H100 80GB） | 実行モード | 正式 TPOT 中央値 | 対 最速 Graphed Dense | 対 HF Eager Dense SDPA | 物理 Active KV+Idx+WS | 判定（速度 / 物理KV） |
|---:|---|---|---:|---:|---:|---:|---|
| **32,768** | `A_native_sdpa_eager`（HF 標準 SDPA） | Eager | `81.097 ms` | `0.543×` | `1.000×` | `832.3 MiB` (`1.00×`) | 基準（Eager） |
| **32,768** | **`B_packed_q_masked_graph`（最速検証済 Dense BF16）** | **CUDA Graph** | **`44.004 ms`** | **`1.000×`** | `1.843×` | `832.0 MiB` (`1.00×`) | **主対照（`GPU_VERIFIED`）** |
| **32,768** | **HHSA `H3 CK2` (`K=512`, `shared_proj_int8`)** | **CUDA Graph** | **`20.182 ms`** | **`2.180×`** | `4.018×` | **`473.2 MiB` (`1.76×`)** | **`FORMAL_PASS`（速度・KV）** |
| **32,768** | **HHSA `H3 CK2` (`K=2,048`, `shared_proj_int8`)** | **CUDA Graph** | **`21.581 ms`** | **`2.039×`** | `3.758×` | **`473.2 MiB` (`1.76×`)** | **`FORMAL_PASS`（速度・KV）** |
| **32,768** | **HHSA `H3 CK2` (`K=4,096`, `shared_proj_int8`)** | **CUDA Graph** | **`23.495 ms`** | **`1.873×`** | `3.452×` | **`473.2 MiB` (`1.76×`)** | **`FORMAL_PASS`（速度・KV）** |
| **32,768** | **HHSA `H3 CK2` (`K=8,192`, `shared_proj_int8`)** | **CUDA Graph** | **`27.764 ms`** | **`1.585×`** | `2.921×` | **`473.2 MiB` (`1.76×`)** | **`FORMAL_PASS`（速度・KV）** |
| **65,536** | `A_native_sdpa_eager`（HF 標準 SDPA） | Eager | `86.476 ms` | `0.818×` | `1.000×` | `1,344.3 MiB` (`1.00×`) | 基準（Eager） |
| **65,536** | **`B_packed_q_masked_graph`（最速検証済 Dense BF16）** | **CUDA Graph** | **`70.701 ms`** | **`1.000×`** | `1.223×` | `1,344.0 MiB` (`1.00×`) | **主対照（`GPU_VERIFIED`）** |
| **65,536** | **HHSA `H3 CK2` (`K=512`, `shared_proj_int8`)** | **CUDA Graph** | **`20.437 ms`** | **`3.460×`** | `4.231×` | **`625.4 MiB` (`2.15×`)** | **`FORMAL_PASS`（速度・KV）** |
| **65,536** | **HHSA `H3 CK2` (`K=2,048`, `shared_proj_int8`)** | **CUDA Graph** | **`21.846 ms`** | **`3.236×`** | `3.958×` | **`625.4 MiB` (`2.15×`)** | **`FORMAL_PASS`（速度・KV）** |
| **65,536** | **HHSA `H3 CK2` (`K=4,096`, `shared_proj_int8`)** | **CUDA Graph** | **`23.734 ms`** | **`2.979×`** | `3.644×` | **`625.4 MiB` (`2.15×`)** | **`FORMAL_PASS`（速度・KV）** |
| **65,536** | **HHSA `H3 CK2` (`K=8,192`, `shared_proj_int8`)** | **CUDA Graph** | **`28.066 ms`** | **`2.519×`** | `3.081×` | **`625.4 MiB` (`2.15×`)** | **`FORMAL_PASS`（速度・KV）** |

- **独立サブプロセス Peak VRAM 実測（Request W `P4`, `64K`, アロケータ履歴完全分離）**: Native Dense（`25,509.9 MiB` alloc / `26,444.0 MiB` reserved）に対し、`H3_tiled`（Design C）は **`24,629.1 MiB` alloc（`-880.8 MiB`）/ `25,116.0 MiB` reserved（`-1,328.0 MiB`）**、`H3_streaming`（Design E, `expandable_segments:True`）は **`25,774.0 MiB` reserved（`-670.0 MiB`, `0.0 MiB` split）** を達成しました（コンテナ PID 名前空間制約により PID 単位 NVML は `NOT_MEASURED` → `INCONCLUSIVE` 扱い）。また 256K 単層 CUDA Graph 検証では Global 8 層の Shared-Proj KV が Dual BF16 `4,096 MiB` → `1,152 MiB`（INT8, `3.555×`）/ `640.5 MiB`（INT4, `6.395×`）へ縮小し OOM なしで 262,144 トークンを実行済みです。

#### 1.2 長文カリキュラム蒸留（`4K→32K`）による本番経路品質回復と来歴監査（Request X Phase E5 & Request Y Errata）

本番相当の **Dense Prefill → `tq=1` 逐次 Sparse Decode** 経路における、`dev_long_v3` 日英均衡 4 長文（`EN 2 + JA 2`, 各 `512` 評価トークン）での品質評価結果です（[Report 26 §5](docs/research_phase_20261221/26_request_x_phase_e_quality_recovery_diagnostics_and_generalization.md)）：

- **`Full-Ret INT8` (`K=S`, 量子化単独対照)**: `32K` Mean `ΔNLL = -0.00294`（95% CI `[-0.0158, +0.0092]`）、`64K` Mean `ΔNLL = -0.00530`（95% CI `[-0.0295, +0.0202]`）で `Shared-Projection INT8` 圧縮の非劣性を確認（`SCREENING_PASS`）。
- **Phase E5 `4K → 8K → 16K → 32K` カリキュラム Indexer**（`30` 文書 `365,494` tok, 学習 `347.2 s` / `$0.46`, `cal_val` KL `0.7589 → 0.5901`, `phase_e_gemma4_long_curriculum_indexer.pt`）:
  - **`32K` 結果**: `K=512` では予算不足により `+0.0921`（`FAIL`）となる一方、**`K=2,048`（Mean `-0.0845`, CI `[-0.2167, +0.0190]`）、`K=4,096`（Mean `-0.0899`, CI `[-0.1799, -0.0188]`）、`K=8,192`（Mean `-0.0642`, CI `[-0.1231, -0.0227]`）の 3 条件すべてで厳格基準 `Mean <= +0.03` かつ `95% CI 上限 <= +0.03` を達成（`SCREENING_PASS`）**。
  - **`64K` 外挿結果（学習上限 `32K` の 2 倍長）**: Mean `ΔNLL` は `-0.111 .. -0.130` と負値を維持したものの、古典日本語（`aozora`: `+0.1075` @ `K=8192`）の分散により 4 文書 CI 上限が `+0.0483`（基準超過 `+0.0183`）となったため厳格判定は **`FAIL`**（`Stage 5 = 64K` カリキュラム追加対象）。
- **重要：Request Y 来歴監査によるスコープ注記（[`request_x_reproducibility_errata.json`](runs/phase25_request_y_20261223/request_x_reproducibility_errata.json)）**: Request X では表 1.1 の正式 CUDA Graph 速度計測（`P2`）が Stage-0 チェックポイントで先に実行され、上記 Stage-4 カリキュラム重みの品質スイープ（`P5`）は Eager `tq=1` 経路で計測されました。**同一 Stage-4/5 チェックポイント・同一キャプチャ済 CUDA Graph 上での速度・品質・24 文書（EN+JA+Code）・12 文書監査済検索の同時確認**は Request Y Phase F（[`run_phase_f_h100_campaign.py`](src/hhsa/research/run_phase_f_h100_campaign.py)、CPU Gate `72/72` GREEN）に実装済みです。

---

### 2. GDN ハイブリッド 9B 実証：`Qwen/Qwen3.5-9B-Base` 64K / 128K（NVIDIA H100 80GB, Phase 8B/8C & R7–R32）

- **対象バックボーン**: `Qwen/Qwen3.5-9B-Base` @ `68c46c4b3498877f3ef123c856ecfde50c39f404`（32 層: GDN 24 層 + Full Attention 8 層 `{3,7,11,15,19,23,27,31}`, `D=256, H_kv=4`、凍結重み）。
- **64K Strict Dev Gate 合格（`Gate 8B-L4`, [Protocol 2026-12-20](docs/phase8b_l5_128k_continuation_protocol_20261220.md)）**: Ranking 蒸留 `arm8a` + 層別適応予算 `meanK=10,240`（`15.6%`）+ Bounded Split-K=16 により、`ΔNLL = -0.001155`（95% CI `[-0.0307, +0.0281] <= +0.03`）、Needle `15/15` を達成。
- **128K 4 目標同時 Dev 実証（`R18–R20` / `R30` Arm E, [Report 10](docs/research_phase_20261221/10_r18_r23_armE_completion_memory_audit_and_next_kernels.md), [Report 12](docs/research_phase_20261221/12_r24_r32_second_wave_optimization_report.md)）**:
  - 構成: KIVI `K8V4` + Tensor Core `INT8` Indexer + 凍結勾配重み付き自動層別予算校正 + Whole-Model CUDA Graph（`n=8` 長編書籍 `dev`）。
  - **品質**: `ΔNLL = +0.003362`（paired 95% CI `[-0.014069, +0.025758] <= +0.03`、別セッション R17 と `0.00e+00` 完全再現）、128K Needle 検索 **`15/15`**。
  - **速度**: Whole-Model CUDA Graph TPOT `11.69–11.71 ms` vs Dense BF16 `12.13 ms`（R30 `r25_gqa4 R=64` 最適化後 **`1.069×`**；BF16 Arm C では **`1.133×`**；一方 `Dense + K8V4` は `+35.1%` 低速化することを R17 で実証）。
  - **メモリ**: 実 KV 容量 **`-58.5%`**（`4,150 → 1,722 MiB`）、7 独立 OS プロセス計測（`expandable_segments:True`）にて **Peak Process NVML `-2,980 MiB`** を確認（※ `n=8` 書籍での探索的 `dev` 達成であり、`n=25–30` 未見書籍での R31 事前登録確認試験および Universal 共通レシピ重みでの広域 `K` 評価［Phase F3］が次段階課題）。

---

### 3. Phase 0–7 基盤検証・3 系統移植・封印 `test.jsonl` 一発評価（AMD MI300X ROCm 10.2）

Phase 0〜7 で確立し無変更で保全されている基礎ベンチマークと封印 `data/eval_corpus_v1/test.jsonl`（SHA-256: `f042cae3...`）の単回最終評価結果です。

#### 3.1 実測 End-to-End 速度・Peak VRAM（`N=32768`, `gen=128`, `Qwen/Qwen3-0.6B-Base`, MI300X ROCm 10.2）

- 条件: `batch=1`, `effective_input_len=32640`, `gen_tokens=128`, `BF16`, `r=4, K=512, C=2048, g=4, sink=1`, 再利用層 14 層（`{1,5,7,9,10,13,14,15,17,19,21,22,23,27}`）。決定的ランダム整数トークン列を用いた同一 JSON 内 `dense_sdpa` 対照比（性能試験であり品質評価とは別実験）。

| 構成 | モード / KV | Prefill 中央値 | Decode 中央値（対 Dense） | E2E 中央値（対 Dense） | Peak Alloc VRAM（対 Dense） | Main KV 密度 | 計測ログ JSON |
|---|---|---|---|---|---|---|---|
| **Dense SDPA（基準）** | BF16 / 全参照 | `579.80 ms` | `57.77 ms/tok` (`1.00x`) | `7,914.7 ms` (`1.00x`) | `5.436 GiB` | `114,688 B/tok` (`1.00x`) | [Step 1e JSON](runs/phase7_mi300x/e2e_bench_qwen3_06b_p5_fast1e_hybrid_bf16_s42.json) |
| **HHSA Step 1e (BF16)** | Hybrid `dense_sdpa` + `triton` | `585.46 ms` (`0.99x`) | **`34.72 ms/tok` (`1.66x`)** | **`5,022.9 ms` (`1.58x`)** | `5.506 GiB` | `114,688 B/tok` (`1.00x`) | [Step 1e JSON](runs/phase7_mi300x/e2e_bench_qwen3_06b_p5_fast1e_hybrid_bf16_s42.json) |
| **HHSA + Fused Triton KIVI K8V4** | E3+A1 (`g=64, w=128, sink=4`) | `647.39 ms` (`0.90x`) | **`41.94 ms/tok` (`1.38x`)** | **`6,071.2 ms` (`1.31x`)** | **`3.547 GiB` (`-34.6%`)** | **`46,988.9 B/tok` (`2.44x`)** | [K8V4 Triton JSON](runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_triton_kivi_k8v4_s42.json) |
| **HHSA + Fused Triton KIVI K4V4** | E3+A1 (`g=64, w=128, sink=4`) | `648.00 ms` (`0.90x`) | **`41.69 ms/tok` (`1.39x`)** | **`6,057.9 ms` (`1.31x`)** | **`3.114 GiB` (`-42.6%`)** | **`32,736.5 B/tok` (`3.50x`)** | [K4V4 Triton JSON](runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_triton_kivi_k4v4_s42.json) |

#### 3.2 封印 `test.jsonl` 一発評価（`[T1]–[T4]`、基準: `ΔNLL <= 0.03`, Passkey `ΔEM >= -2 pp`）

| 評価 ID | ホストモデル（構造） | 文書数 / 長さ | 主な構成・アーム | `8K` `ΔNLL` vs Dense | Passkey (`15問/長`) | 判定 / アーティファクト |
|---|---|---|---|---|---|---|
| **[T1]** | `Qwen/Qwen3-0.6B-Base` (Pure GQA) | `2K:40 / 4K:40 / 8K:37` | `p5_legacy_fp32`, `p5_fast_{fp32,bf16}`, `p5_fast_hybrid_{fp32,bf16}` | `+0.01880 [0.01579, 0.02196]`（Hybrid Prefill NLL 差 `0.0`） | 全 5 アーム 2K/4K/8K **`15/15`** | **PASS** (`quality_parity=True`)<br>[T1 JSON](runs/phase7_final_test/qwen3_06b_wave1_p5_sealed_test_s42.json) |
| **[T2]** | `Qwen/Qwen3-0.6B-Base` (+ Phase 6 KIVI) | `2K:40 / 4K:32 / 8K:16` | `K8V8` (`1.88x`), `K8V4` (`2.38x`), `K4V4` (`3.35x`) | `+0.01260` / `+0.01257` / `+0.01330` | 全 3 アーム 2K/4K/8K **`15/15`** | **PASS** (`gate6_passed=True`)<br>[T2 JSON](runs/phase7_final_test/qwen3_06b_phase6_kivi_sealed_test_s42/phase6_results.json) |
| **[T3]** | `Qwen/Qwen3.5-0.8B-Base` (GDN Hybrid) | `2K:100 / 4K:74 / 8K:36` | `indexer`, `hierarchical`, `fixed-reuse`, `adaptive-reuse` | `+0.00928 .. +0.01095`（CI 上限 `<= +0.01220`） | 全 12 セル 2K/4K/8K **`15/15`** | **PASS**（H2/H3 成立）<br>[T3 JSON](runs/phase7_final_test/qwen35_08b_gate7_sealed_test_s42/quality.json) |
| **[T4]** | `LiquidAI/LFM3-1.7B-Base` (Conv+SWA Hybrid) | `2K:100 / 4K:73 / 8K:36` | `indexer`, `hierarchical`, `adaptive-reuse`, `fixed-reuse`（対照） | 4K: `+0.01395` / `+0.01415` (`fixed`: `+0.02732`)<br>8K: `+0.02693` / `+0.02775` (`fixed`: **`+0.04464`**) | 2K: 全 `15/15`、4K: `15/15` (`fixed`: `13/15`)、8K: `14/15` (`fixed`: `13/15`) | **部分合格**（2K/4K 階層合格・8K Passkey 1 問未達）<br>[T4 JSON](runs/phase7_final_test/lfm3_17b_gate7_sealed_test_s42/quality.json) |

- **Phase 0–5 & G2 長文 Recall 蒸留の主要知見**: Phase 2 (`r=1`) 対 Phase 3 (`r=4` QSA) で Indexer KV `2.0x`・検索対象 `4.0x` 削減と `8K Ret 0.5778 → 0.7778`（H1 支持）、Phase 4 GAD `g=4, C=2048` + Phase 5 選択的 14 層再利用で検索対象さらに `2.29x–2.79x` 削減・GSM-Infinite `16K EM 0.2963`（Dense `0.3056`）、G2 Answer Mass Loss (`arm_D`) + Hybrid Prefill で `16K Passkey 14/15 (93.3%)` を確認済みです（[G2 JSON](runs/phase7_mi300x/g2_ablation_qwen3_06b_s42.json), [W2.3 JSON](runs/phase7_mi300x/wave1_qc_qwen3_06b_g2_arm_D_s42.json)）。

---

## 負の実験結果と監査訂正記録

合否基準（`AGENTS.md §13`）を満たさなかった仮説や、独立監査で判明した計測上の瑕疵は事後改竄せずそのまま保全し、後続フェーズで明示的な Errata として訂正しています。

| 区分 / 実験項目 | 主な構成・仮説 | 観測結果（棄却・不合格・訂正内容） |
|---|---|---|
| **全層無条件 Top-K 再利用** (`p5_blanket_reuse_g4`) | 保護対象層を問わず `g=4` で一律再利用 | `4K/8K/16K ΔNLL = +0.0445 / +0.0545 / +0.0998`, `16K Ret = 0.3778` で大幅劣化（禁止規則化） |
| **単純量子化・ゼロショット層間共有・Main KV 平均圧縮** | Phase 6a/6b/旧6c（per-token INT8、`head_dim` INT4、未学習層間 KV 共有、Main KV ブロック平均） | `head_dim` INT4 は `ΔNLL +2.51..+4.69`、未学習 KV 共有は `+1.72..+12.82` で崩壊、Main KV 平均圧縮は長距離検索 `EM 0.00–0.20` |
| **1-row/CTA Triton Prefill & `Design F` 4K Tiled Prefill** | 1-row/CTA 疎 Prefill（Phase 7）/ 4K タイル 16-head `repeat_kv` Prefill（Request X `E9`） | Flash/Native SDPA 比で `2.0–7.4x` 低速（Phase 7）、`Design F` も 64K で `45.38 s`（Native Dense `10.33 s` 比 `4.39×`）のため不採用 |
| **未正規化 Indexer の多文書拡張**（Request T `Phase B0`） | `QK-RMSNorm` なしで Gemma 4 12B 上の学習文書を `1 → 16/64` 文書へ拡大 | 隠れ状態ノルム変動により `val_kl` が `14.98 → 157.48` へ爆発（`N2a QK-RMSNorm` 導入で `195×–272×` 収束改善） |
| **長文本番経路での固定小予算 `K=512`**（Request W/X `E2`） | `32K/64K` Dense Prefill → Sparse Decode で `K=512`（`0.78%–1.56%`）固定 | 厳密な Token Oracle（`Arm F`）ですら `32K` で Attention 質量の `25.7%–54.5%` しか保持できず、2K 学習 Indexer では `ΔNLL +0.359 / +0.477` で不合格（`K >= 2048` + 長文カリキュラムで回復） |
| **一律の時間方向再利用 `>= 50%` & 未校正エントロピー適応 `K`** | `R7 Stage 6` H100 実測テレメトリ / Request X `Phase E8` 層横断エントロピー適応 `K` | 実測時間再利用率は全体 `30–32%`（`L15` で `1.6%`）に留まり一律 `>=50%` 仮説を棄却；未校正エントロピー適応 `K` は層難度と逆相関（`r = -0.976`） |
| **Split-K `BLOCK_N=1` Triton `D=512` Dense**（Request X `E1`） | 128-CTA `BLOCK_N=1` スカラーループ Dense カーネル | 単層 L2 キャッシュ温存時と異なり、48 層グラフ全体の冷 HBM 読み出しで `62.03 ms @ 32K` / `104.85 ms @ 64K` と `B_packed_q_masked_graph`（`44.00 / 70.70 ms`）に劣後 |
| **独立監査による過去 Run の訂正（Errata 保全）** | Phase 14 `G2` `NaN` Indexer / Request V `sc.rollback` SWA 汚染 / Request X `P2/P5` 分離 | Phase 14 `G2` 256K `+5.85 ΔNLL` を品質 `INVALID` として fail-closed ガード実装；Request V の環状バッファ巻き戻しバグを Request W `snapshot/restore`（`0.0` drift）で修正；Request X の速度/品質チェックポイント分離を [`request_x_reproducibility_errata.json`](runs/phase25_request_y_20261223/request_x_reproducibility_errata.json) に記録 |

---

## リポジトリ構成

```text
HHSA/
├── AGENTS.md                        # 研究開発指針（v2.2）・不変条件・Gate 基準
├── STATUS.md                        # Phase 0〜最新セッションの進捗・監査証跡・課題台帳
├── pyproject.toml                   # パッケージ設定 (hhsa==0.1.0, Python >= 3.14)
├── requirements.lock.txt            # 初期環境ロックファイル
├── configs/                         # Phase 0–7 / Hybrid / GSM-Infinite / Recall-Distill YAML 設定
├── data/                            # 生テキスト非同梱・SHA-256 復元マニフェスト & 合成課題
│   ├── eval_corpus_v1/              # Phase 0–7 評価マニフェスト（封印 test.jsonl SHA 固定）
│   ├── train_corpus_v1..v4/         # v1〜v4 学習マニフェスト（v4: EN/JA/Code 1,000文書・62.3M Gemma tok）
│   ├── dev_long_v2..v4/             # 長文層化検証分割マニフェスト（EN/JA/Code 長文）
│   ├── calibration_corpus_v4/       # 予算・適応 K 校正専用マニフェスト
│   ├── code_long_v1/ & multilingual_generation_v1/ & pg19_long_v1/
│   └── recall_grid/ & recall_grid_v2/
├── docs/                            # ロードマップ・プロトコル・独立監査・研究レポート群
│   ├── hhsa_phase8_11_roadmap.md    # Phase 8–11 マスター研究計画書（256K・Gemma 4 QAT）
│   └── research_phase_20261221/     # R1–R32 & Request S〜X 連番科学レポート（00〜26）+ 図表
├── runs/                            # Phase 0–25 実測 JSON・JUnit XML・監査マニフェスト・Errata
├── src/hhsa/
│   ├── adapters/                    # base.py, qwen3.py, hybrid.py (Qwen3.5 / LFM3 / LFM2.5 MoE / Gemma 4)
│   ├── cache/                       # universal_static_cache.py, hf_kivi_cache.py, candidate_cache.py 等
│   ├── cli/                         # universal_run.py (モデル非依存共通 CLI)
│   ├── core/                        # universal_pipeline.py, unified_production_runner.py, architecture_discovery.py,
│   │                                # hierarchical_selection.py, modality_boundary.py, checkpoint_provenance.py 等
│   ├── data/                        # build_corpus_v4.py, document_family_dedup.py, multilingual_alignment.py 等
│   ├── eval/                        # verdict_engine.py, streamed_graph_parity.py, quality_decomposition.py,
│   │                                # fair_kernel_benchmark.py, e2e_benchmark.py, hybrid_quality.py 等
│   ├── kernels/                     # torch_reference.py, triton_sparse.py, triton_kivi_sparse.py,
│   │                                # universal_attention_dispatch.py, strong_dense_baselines.py, native_prefill_designs.py 等
│   ├── recall_grid/                 # 根拠・偽レコード付き合成長文検索生成・採点（Apache-2.0 由来含む）
│   ├── research/                    # R1–R13 研究モジュール & Phase B/C/D/E/F H100 キャンペーンランナー
│   ├── training/                    # host_loading.py, distillation.py, hierarchical/recall_distillation.py 等
│   └── utils/                       # device.py, batch_tuner.py, run_log.py
└── tests/                           # 93 テストファイル・計 823 test_* 関数（1,280+ pytest 収集項目）
```

---

## 環境構築とクイックスタート

### 1. 前提環境

- [`pyproject.toml`](pyproject.toml) は `requires-python = ">=3.14"` および `torch`, `transformers>=4.51.0`（Gemma 4 Unified / MoE 検証は `transformers 5.24.0` 系）, `accelerate`, `datasets`, `pyyaml`, `numpy`, `scipy`, `pytest` を指定しています（既定の `[tool.uv]` インデックスはローカル開発用 Windows / Intel XPU 向け設定です）。
- **Linux NVIDIA CUDA（H100 CUDA 13.2 / Triton 3.9 等）および AMD ROCm（MI300X ROCm 10.2 等）** では、環境適合版の PyTorch / Triton を導入した仮想環境上で `PYTHONPATH=src` を付与して実行してください。

### 2. CPU ユニットテスト・プリフライト検証（実モデル重み不要）

```bash
# Request Y Phase F + Universal Runtime コア CPU ゲート（実モデル不要）
PYTHONPATH=src pytest -v tests/test_request_y_phase_f.py tests/test_request_y_corpus_v4.py \
  tests/test_universal_discovery_and_calibration.py tests/test_universal_pipeline_integration.py \
  tests/test_native_multimodal_and_portability.py

# Phase 0–7 以来の非実モデル高速テスト一式
PYTHONPATH=src pytest -m "not real_model"
```

### 3. モデル非依存 Universal HHSA CLI（`hhsa.cli.universal_run`）

任意の対応モデル（`Qwen3`, `Qwen3.5`, `LFM3`, `LFM2.5 MoE`, `Gemma 4 E2B / 12B Unified / 26B A4B`）に対し、構造自動検出 → 機能検証 → 感度校正 → Static Cache 構築 → Sparse/KIVI/Shared-Proj 実行 → 監査 JSON 出力までを一括実行します。

```bash
PYTHONPATH=src python -m hhsa.cli.universal_run \
  --model google/gemma-4-12B-it-qat-q4_0-unquantized \
  --revision b6ed86275a6a5735884e208bfed95b445a684ca2 \
  --kv-mode shared_proj_int8 \
  --seq-len 32768 --prefill-chunk-size 4096 --decode-steps 128 \
  --k-grid 512,2048,4096 \
  --indexer-checkpoint <path/to/verified_indexer.pt> \
  --output-json runs/universal_gemma4_12b_report.json
```

### 4. Phase 0–7 コーパス復元と基盤ベンチマーク再現

生の `.jsonl` コーパスはリポジトリに含まれないため、Phase 0–7 再現時は [`hhsa.eval.rows_restore`](src/hhsa/eval/rows_restore.py) で**必ず `eval` を先に復元してから `train` を復元**してください。

```bash
# 1) Phase 0–7 評価・学習コーパス復元（重複除外保証のため eval 先行必須）
PYTHONPATH=src python -m hhsa.eval.rows_restore eval --config configs/phase0.yaml \
  --expect-sha 64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812
PYTHONPATH=src python -m hhsa.eval.rows_restore train --config configs/phase2.yaml \
  --expect-sha e1d0b416d3dfedbdb2a0c404a0e4bb0bb2265d0c5443c657b10b95faaa0b6bff

# 2) Qwen3-0.6B Step 1e Hybrid BF16 / Fused Triton KIVI K4V4 E2E ベンチマーク
PYTHONPATH=src python -m hhsa.eval.e2e_benchmark \
  --mode phase5 --follower-mode reindex --reuse-layers 1,5,7,9,10,13,14,15,17,19,21,22,23,27 \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --kv-cache-mode kivi_k4v4 --kivi-group-size 64 --kivi-recent-window 128 --kivi-sink-tokens 4 \
  --skip-dense-mask \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 3 --repeats 10 \
  --out runs/phase6_kv_opt/e2e_bench_kivi_k4v4.json

# 3) ハイブリッドホスト移植評価（token-oracle / block-oracle は checkpoint 不要）
PYTHONPATH=src python -m hhsa.eval.hybrid_quality qwen35 \
  --model-root <path/to/hf_cache> \
  --run-dir runs/phase7_portability/qwen35_oracle \
  --split dev --length 2048 --length 4096 --length 8192 --mode block-oracle
```

---

## 固定モデルとテスト実績

### 1. 固定ベースモデル一覧（[`HOSTS`](src/hhsa/eval/phase7_portability.py) 登録 Revision SHA）

| ホストモデル | アーキテクチャ種別 | 固定 Commit SHA | 現在の検証到達度 |
|---|---|---|---|
| `Qwen/Qwen3-0.6B-Base` | Pure GQA (28 層, `D=128`) | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | **`GPU_VERIFIED` / Gate 0–7 封印 `[T1][T2]` 完了** |
| `Qwen/Qwen3.5-0.8B-Base` | GDN + Full Attention Hybrid (Full 6 層) | `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` | **`GPU_VERIFIED` / Gate 7 封印 `[T3]` 完了** |
| `LiquidAI/LFM3-1.7B-Base` | Short-Conv + SWA + Full Attention (Full 6 層) | `7bca5038823c0d0f14efe06439109354a10e014c` | **`GPU_VERIFIED` / Gate 7 封印 `[T4]` 完了（部分合格）** |
| `Qwen/Qwen3.5-9B-Base` | GDN 24 層 + Full 8 層 (`D=256, H_kv=4`) | `68c46c4b3498877f3ef123c856ecfde50c39f404` | **`GPU_VERIFIED`（H100 64K/128K Arm E & Universal 8K/32K）** |
| `google/gemma-4-E2B` / `E2B-it-qat-q4_0-unquantized` | SWA + Global 7 層 (`D=512`, KV 共有 20 層, 128K) | `433813a669639fd7eaa83155828e9000ed357d53` /<br>`6befbaca7398925921802abd1f277b495b78b738` | **`GPU_VERIFIED`（H100 実重み Gate 0 / 14 チェック & Class-D 監査）** |
| **`google/gemma-4-12B-it-qat-q4_0-unquantized`** | **主目標 A**: Unified Multimodal, SWA 40 層 + Global 8 層 (`H_kv=1, D=512, k_eq_v=True`, 256K) | `b6ed86275a6a5735884e208bfed95b445a684ca2` | **`GPU_VERIFIED`（H100 48 層 CUDA Graph `2.04×–3.46×`、32K `<=+0.03` `SCREENING_PASS`、256K 非 OOM 実行）** |
| `LiquidAI/LFM2.5-8B-A1B-Base` | MoE 先行機: Short-Conv 18 層 + Full 6 層 (32 Experts Top-4, 128K) | `6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8` | **`CPU_VERIFIED`（Tiny 実クラス契約・Router 不変性；実重み GPU 未実行）** |
| **`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`** | **主目標 B**: Multimodal MoE, SWA 25 層 + Global 5 層 (`H_kv=2, D=512, k_eq_v=True`, 128 Experts Top-8, 256K) | `f1e06dc520982d9b9edd76859fdb7ab209449949` | **`CPU_VERIFIED`（Tiny 実クラス契約・5 Global 層配分・MoE 凍結検証；実重み GPU 未実行）** |

### 2. 主要コーパス・マニフェスト（SHA-256 固定・生テキスト非同梱）

- **Phase 0–7 基盤コーパス**: [`eval_corpus_v1`](data/eval_corpus_v1/manifest.yaml)（`64811f17...`；封印 `test.jsonl`: `f042cae3...` 消費済）、[`train_corpus_v1`](data/train_corpus_v1/manifest.yaml)（`e1d0b416...`）。
- **Phase 8–10A 長文拡張コーパス**:
  - [`train_corpus_v2`](data/train_corpus_v2/manifest.yaml)（1,215 文書 / `16.48M` Qwen tok, `80af45e0...`）
  - [`train_corpus_v3`](data/train_corpus_v3/manifest.json) + [`train_corpus_v3_1`](data/train_corpus_v3_1/manifest.json)（計 1,386 重複除外文書 / `78.56M` Gemma 4 tok・`>=256K` 日英 57 作品を含む）および [`dev_long_v3`](data/dev_long_v3/manifest.json)
  - **Corpus V4（Request Y 新規構築・厳格文書族重複除外）**: [`train_corpus_v4`](data/train_corpus_v4/manifest.json)（EN/JA/Code 1,000 文書、`62,288,410` Gemma 4 tok / `58,985,077` Qwen3.5-9B tok、うち両トークナイザ `>=64K` 388 文書）、[`calibration_corpus_v4`](data/calibration_corpus_v4/manifest.json)、[`dev_long_v4`](data/dev_long_v4/manifest.json)（67 長文 + 56 スクリーニング文書、封印 `test` 未開封）、[`code_long_v1`](data/code_long_v1/manifest.json)、[`multilingual_generation_v1`](data/multilingual_generation_v1/manifest.json)。

### 3. テストスイート実績（`tests/` 93 ファイル / 823 `test_*` 関数）

| 実行環境 / フェーズ | 対象スイート | 記録結果 | 参照証跡 |
|---|---|---|---|
| **CPU Full Audit（Request S / S.1）** | リポジトリ全体 pytest 監査 | `1,116 passed, 0 code failures, 175 GPU skipped` | [`STATUS.md`](STATUS.md), [`runs/phase15_request_s_20261222/`](runs/phase15_request_s_20261222) |
| **CPU Gate（Request W → X → Y Phase F）** | Universal Graph / Prefill G0–G4 / VerdictEngine / Corpus V4 | Request W: `75 passed` / Request X: `79 passed` / Request Y: **`72 passed, 0 failed`** | [`pytest_request_y_cpu_gate_junit.xml`](runs/phase25_request_y_20261223/pytest_request_y_cpu_gate_junit.xml) |
| **NVIDIA H100 80GB（CUDA 13.2）** | Gemma 4 12B Triton INT8/INT4 + 512-step Whole-Model Graph | `512/512` ステップ `max_abs_err = 0.0`, Triton `100%`, fallback `0` | [Report 26](docs/research_phase_20261221/26_request_x_phase_e_quality_recovery_diagnostics_and_generalization.md) |
| **AMD MI300X（ROCm 10.2）** | Step 1e 実行時群 / Fused Triton KIVI 群 | `239 passed, 0 failed` / `108 passed, 16 skipped, 0 failed` | [`step1e_w2.log`](runs/phase7_mi300x/logs/step1e_w2.log), [`STATUS.md`](STATUS.md) |

---

## ドキュメント一覧

| 文書 | 内容 |
|---|---|
| [`AGENTS.md`](AGENTS.md) | 研究開発指針（v2.2）、主目標 A/B の完了定義、モデル非依存・マルチモーダル/MoE/QAT 非破壊不変条件 |
| [`STATUS.md`](STATUS.md) | Phase 0〜最新セッションの進捗、実行コマンド、独立監査指摘と是正履歴 |
| [`docs/hhsa_phase8_11_roadmap.md`](docs/hhsa_phase8_11_roadmap.md) | **Phase 8–11 マスター研究計画書**（256K 蒸留・カーネル・並列実行・MoE・Gemma 4 12B/26B QAT・384K/512K 外挿） |
| [`docs/hhsa_optimization_roadmap.md`](docs/hhsa_optimization_roadmap.md) | Phase 6–7 Wave 0–3 高速化（Hybrid Prefill、Triton Decode、Fused E3+A1 KIVI）と失敗ブラックリスト |
| [`docs/research_phase_20261221/00_executive_summary_and_hypothesis_registry.md`](docs/research_phase_20261221/00_executive_summary_and_hypothesis_registry.md) | R1–R6 スケーリング則・予算最適化・量子化×疎化相互作用・時間方向再利用の仮説台帳 |
| [`docs/research_phase_20261221/10_r18_r23_armE_completion_memory_audit_and_next_kernels.md`](docs/research_phase_20261221/10_r18_r23_armE_completion_memory_audit_and_next_kernels.md) / [`12_r24_r32_*.md`](docs/research_phase_20261221/12_r24_r32_second_wave_optimization_report.md) | `Qwen3.5-9B` 128K Arm E 4 目標同時達成・独立 OS PID メモリ監査・`ncu` シリコンプロファイル |
| [`docs/research_phase_20261221/16_universal_integration_and_gemma4_real_validation.md`](docs/research_phase_20261221/16_universal_integration_and_gemma4_real_validation.md) / [`17_request_s_*.md`](docs/research_phase_20261221/17_request_s_integrity_architecture_and_algorithms.md) / [`18_request_s1_*.md`](docs/research_phase_20261221/18_request_s1_audit_remediation_and_integration.md) | Universal HHSA 統合、Gemma 4 E2B/12B H100 初回実重み検証、`UniversalStaticCache`・Native Multimodal 差分検証 |
| [`docs/research_phase_20261221/20_request_t_*.md`](docs/research_phase_20261221/20_request_t_phase_b0_indexer_diagnosis_and_qknorm.md) / [`22_request_u_*.md`](docs/research_phase_20261221/22_request_u_phase_b2_hierarchical_hhsa_granularity_and_scaling.md) / [`23_request_u1_*.md`](docs/research_phase_20261221/23_request_u1_phase_b3_decode_correctness_retrieval_and_scaling.md) | `QK-RMSNorm` (`N2a`)、`T2 Block-LOO` 教師、Coarse-to-Fine `H3-R1` / `H4` 階層選択、1-token `R1` 厳密因果検証 |
| [`docs/research_phase_20261221/24_request_v_*.md`](docs/research_phase_20261221/24_request_v_phase_c_runtime_optimization_and_portability.md) / [`25_request_w_*.md`](docs/research_phase_20261221/25_request_w_phase_d_correctness_cuda_graphs_streaming_prefill_and_portability.md) / [`26_request_x_*.md`](docs/research_phase_20261221/26_request_x_phase_e_quality_recovery_diagnostics_and_generalization.md) | Zero-Sync 融合 Triton カーネル、48 層 Whole-Model Static CUDA Graph（`2.04×–3.46×`）、12-arm 品質分解、`4K→32K` カリキュラム品質回復 |
| [`runs/phase25_request_y_20261223/request_x_reproducibility_errata.json`](runs/phase25_request_y_20261223/request_x_reproducibility_errata.json) / [`docs/research_evaluation_20261222_phase14_update.md`](docs/research_evaluation_20261222_phase14_update.md) | 独立監査レポートおよび Request X 再現性・チェックポイント来歴 Errata |

---

## 現在の制約と今後の課題

### 現在の制約（Known Limitations）

1. **同一キャプチャ済グラフ上での Stage-4/5 品質・速度同時確証とサンプルサイズ（Request Y Phase F 実行待ち）**:
   - Request X の `32K` `<= +0.03` 達成は 4 文書（`EN 2 + JA 2`）での `SCREENING_PASS` であり、かつ速度（Stage-0 CUDA Graph）と品質（Stage-4 Eager `tq=1`）が別実行でした。また `64K` は学習上限 `32K` の外挿領域にあたり 4 文書 CI 上限が `+0.0483` で厳格基準未達です。Request Y で整備した単一グラフ統合ランナー・24 文書（EN+JA+Code）・監査済 12 文書日英検索・64K Stage-5 カリキュラムによる H100 実機クローズが直近の課題です。
2. **`Shared-Projection` 圧縮キャッシュへの Prefill 遅延オーバーヘッド**:
   - `64K` Prefill 時の VRAM スパイクは解消済み（Design C で Native Dense 比 `-1,328 MiB` reserved、`logits_to_keep=1` で 32 GiB `lm_head` OOM も解消）ですが、チャンク逆量子化・書き込みを伴う `Design E` Prefill は Native Dense 比 `2.18×`（32K）〜`3.07×`（64K）の時間を要しています。`Native Prefill G0–G4`（`native_g3_chunked_bounded_staging`）の H100 実測比較を Phase F2 で実施予定です。
3. **256K 非反復長文品質および実マルチモーダル（画像・動画・音声）GPU 非劣性未検証**:
   - `Gemma 4 12B` での 256K 非 OOM 実行・単層 CUDA Graph および CPU 上の 2 画像 Vision Encoder 差分一致（`< 1e-5`）までは確認済みですが、256K 非反復自然文での正式 NLL/検索非劣性、実画像・動画・音声データセット上のモダリティ別非劣性 Gate（Phase 10B）は未実施です。
4. **実低ビット（`Q4_0` 等）融合 Backbone 推論と MoE ホスト実重み GPU 未実行**:
   - 現在の H100 主力実証は QAT 未量子化 BF16 チェックポイント（`qat-q4_0-unquantized`）上の実行です。`transformers 5.24` 上流の `GGUF_ARCHS` 未対応および Class-D Mobile 形式の BF16 逆量子化ボトルネック（メモリ `-68.6%` だが速度 `2.16×` 低下）により、融合低ビット Backbone カーネルでの速度・品質同時実証は未完了です。また `LFM2.5-8B-A1B` および主目標 B `Gemma 4 26B A4B` は Tiny 実クラスでの CPU 契約検証まで完了しており、実重み GPU 検証は次フェーズ以降の対象です。
5. **コンテナ環境での PID 単位 NVML 制約**:
   - コンテナ PID 名前空間の仕様により `ProcessMemoryMonitor` のプロセス単位 NVML が取得不能（`INCONCLUSIVE`）となる環境では、独立した新規 OS サブプロセスごとの `peak_allocated` / `peak_reserved` および `data_ptr` 重複除外済みの物理テンソル会計を併用しています。

### 今後のロードマップ（Phase F → Phase 9〜11）

- **Request Y Phase F（H100 クローズ実行）**: 同一 Stage-4 CUDA Graph での 32K/64K 速度×品質同時計測、`Native Prefill G0–G4` 比較、`Qwen3.5-9B` 8K/32K 共通レシピスイープ、24 文書 EN+JA+Code & 12 文書検索、64K Stage-5 学習、新規プロセス物理メモリ監査。
- **Phase 8E / 9 / 10C（128K→256K 確認評価 & MoE 統合）**: `n >= 25–30` 未見長文での確認的評価、`LFM2.5-8B-A1B-Base` での MoE Router 安定性・Lookahead 並列実行の先行実証、および **主目標 B `Gemma 4 26B A4B QAT HHSA`** 256K 統合。
- **Phase 10A 後半〜10B（実低ビット QAT 実行 & マルチモーダル蒸留）**: 実低ビット（`Q4_0` / W4A16 融合経路）× HHSA 4 条件対照、および Text / Image / Video / Audio 境界保全カリキュラム蒸留による **主目標 A `Gemma 4 12B QAT HHSA`** 256K 完成。
- **Phase 11（発展研究：384K / 512K Context Extrapolation）**: 主目標 A・B の 256K 完成後に限り、256K 切り詰めに対する実タスク性能向上（Level 3）を検証。

---

## ライセンスと帰属表示

- **HHSA 独自コードのライセンス**: [BSD 2-Clause License](LICENSE)（Copyright (c) 2026, Rumia Channel）。商用利用・改変・ソースまたはバイナリの再配布が可能です。再配布時は著作権表示・ライセンス条件・免責条項を保持してください。第三者由来の部分は元のライセンスおよび帰属表示に従い、トップレベルの BSD 2-Clause はそれらを置き換えるものではありません。
- **Apache-2.0 帰属表示（`src/hhsa/recall_grid/`）**: [`src/hhsa/recall_grid/`](src/hhsa/recall_grid) 配下の `core.py`、`generator.py`、`scoring.py`、`solver.py` 等のモジュールは、`kuraneko1/qsa-indexer-forge`（`scripts/recall_grid/recall_grid.py` @ `9eb7192828ebc6234a892d718fc775b3df648596`）に基づく派生実装を含み、Apache License 2.0 が適用されます（各ファイルの先頭ヘッダを参照；`tokenize.py` 等 HHSA 固有の拡張ファイルを含みます）。
- **コーパス・マニフェストのライセンス**: 本リポジトリは第三者コーパスの生本文を再配布せず、公開データセット（PG-19、青空文庫、Wikimedia Wikipedia `cc-by-sa-3.0`、FinePDFs、国会会議録、CodeParrot / 許容 OSS ライセンスコード等）からの再現用 SHA-256 マニフェストのみを [`data/`](data) に収録しています。復元した各データの利用は元データセットのライセンスに従います。
- **ベースモデルのライセンス**: 検証に用いる各事前学習モデル（`Qwen/Qwen3-*`, `Qwen/Qwen3.5-*`, `LiquidAI/LFM3-*`, `LiquidAI/LFM2.5-*`, `google/gemma-4-*`）の利用条件は、各モデル配布元のライセンス（Apache-2.0、Gemma Terms of Use、LiquidAI License 等）に従います。
