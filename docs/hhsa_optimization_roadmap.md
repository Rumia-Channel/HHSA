# HHSA 改善・研究開発ロードマップおよび現状監査報告書

- 文書バージョン: 1.3（Phase 0〜7 完結記録を保全し、Phase 8〜11 の最上位目標・計画を [`docs/hhsa_phase8_11_roadmap.md`](hhsa_phase8_11_roadmap.md) へ継承）
- 作成日: 2026-12-06 / 最終更新: 2026-12-10（Phase 0–7 監査台帳として凍結保全）
- 対象リポジトリ: `HHSA`（リモート `https://github.com/Rumia-Channel/HHSA.git`）
- 基準コミット: `af6e4ba44632cacc270dc2db3e6f3f1187a2eabd`（監査時点）→ `da1ff14`（Phase 7 Closed ＋ Phase 8 MI300X 成果物回収反映）
- 監査方式: T3-MRK 4 並列読み取り専用監査（`runId: 0a510638a2a04524ab32838ce501e865`, DeepSeek Flash × 4、全 4 ワーカー `status: complete`, `changedFiles: []`）＋ローカル SHA-256・JSON・コード直接照合
- 位置づけ: 「HHSA 改善・研究開発指示書」（候補 A〜N）に基づく Phase 6〜7 現状監査・Wave 0〜3 実施記録および失敗ブラックリスト（コード・テストからの参照番号 §1〜§11 を無変更で維持）。**Phase 8A〜11（256K・カーネル/並列実行・MoE・Gemma 4 12B / 26B A4B QAT 統合研究）の最新目標と優先順位は [`docs/hhsa_phase8_11_roadmap.md`](hhsa_phase8_11_roadmap.md)（v2.2）および [`AGENTS.md`](../AGENTS.md)（v2.2）を正本とする。**

---

## 1. 現状監査と既存成果の保全状態（指示 §3.1 / §3.2）

### 1.1 コーパス・モデル・チェックポイント・Gate 成果物の実在照合

過去の記録だけを根拠にせず、実際のローカルファイル・SHA-256・manifest を照合した結果は以下の通り。

| 資産 | 実在状態 | 照合済みハッシュ / 仕様 | 根拠・注意点 |
|---|---|---|---|
| 凍結評価コーパス `data/eval_corpus_v1/` | **実在・完全一致** | 正準 `dataset_sha = 64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812` (`dev=100`, `test=100`)。`dev.jsonl` (`4,122,363 B`, `f11dd763...b35e2`), `test.jsonl` (`3,794,328 B`, `f042cae3...0bb3b`) | `0` 件の text SHA 不一致、`0` 件の split 重複。`test.jsonl` は Phase 0 以降**推論完全未使用**（`test_split_untouched=true`） |
| 学習コーパス `data/train_corpus_v1/` | **実在・完全一致** | 正準 `train_dataset_sha = e1d0b416d3dfedbdb2a0c404a0e4bb0bb2265d0c5443c657b10b95faaa0b6bff` (`977` 文書 / `7,520,037` tokens)。`train.jsonl` (`30,818,727 B`, `a3372e11...81245`) | 評価コーパスとの重複 `0` 件を確認済み |
| Recall-grid データ `data/recall_grid/` | **実在（6 ファイル）** | `dev_{E,V}_{en,ja}_4k8k_s42.jsonl.gz`（git 追跡、各 480 問）＋`train_{en,ja}_8k_s42.jsonl.gz`（未コミット、各 480 問） | `F1`/`F2` および `16K`/`32K`/`64K` データは未生成。ファイル内メタデータの seed 値が `STATUS.md` 記述と不一致（§2 参照） |
| 固定モデル revision（4 ホスト） | **全コード・設定一致** | `Qwen/Qwen3-0.6B-Base` `@ da87bfb608c14b7cf20ba1ce41287e8de496c0cd`<br>`Qwen/Qwen3.5-0.8B-Base` `@ dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`<br>`LiquidAI/LFM3-1.7B-Base` `@ 7bca5038823c0d0f14efe06439109354a10e014c`<br>`Qwen/Qwen3.5-9B-Base` `@ 68c46c4b3498877f3ef123c856ecfde50c39f404` | `configs/phase*.yaml`、`src/hhsa/eval/phase7_portability.py:35-44`、MI300X `/workspace/model/` で一致確認済み |
| Phase 0〜5 合格 Gate 集計 | **実在・保全済み** | `runs/phase0_baseline_qwen3_0.6b/manifest.yaml`, `runs/phase1_oracle/manifest.yaml`, `runs/phase2_indexer/summary_3seeds_5m_v2.json`, `runs/phase3_qsa/summary_3seeds_5m.json`, `runs/phase4_hierarchical/summary_3seeds{,_deep}.json`, `runs/phase5_reuse/summary_3seeds.json` | 既存 Gate 条件および失敗 run（Phase 3 失敗アブレーション、Phase 5 `blanket_reuse`/`adaptive_refresh`、Phase 6c 4 アーム）は未改変・保持済み |
| Phase 5 採用構成 | **実在・保全済み** | `p5_selective_reuse_g4`（14 層再利用: `{1,5,7,9,10,13,14,15,17,19,21,22,23,27}`）および `p5_adaptive_reuse_g4`（`query_drift_reuse`, `threshold=0.08`）。親重み `runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s{42,43,44}/indexer.pt` 実在 | 個別 seed の `manifest.yaml` で `model_sha`/`tokenizer_sha`/`dataset_sha`/`parent_run` が `null` 欠落（`summary_3seeds.json` には記録あり） |
| 学習済み Indexer `.pt`（ローカル） | **40 件実在 / 12 参照欠損** | 実在: `40` ファイル（`2,223,284,062 B` ≈ `2.07 GiB`、すべて未コミット）— Phase 2: 14 件、Phase 3: 20 件、Phase 4 (`8K` `p4b_c1_g4_s1_8k_s{42,43,44}` & `p4b_c1_w3g7_s1_8k_s{42,43,44}`): 6 件。<br>主要 SHA-256 先頭: `p3_r4_qsa_5m_s42` (`ea0e247372985adb`), `p4b_c1_g4_s1_8k_s42` (`e9e68587d07aec16`), `s43` (`45496fa47060a3b3`), `s44` (`c4d9ee5a39c0ef4d`) | **欠損 12 パス**: Phase 4b 4K 中間親 6 件、8K 比較 2 件（`p4b_c0_ind_8k`, `p4b_c1_g7_s1_8k`）、**16K GAD 4 件**（`p4b_d{0,1}_*_16k_s42`）。新ホスト（`Qwen3.5`/`LFM3`/`9B`）の本格学習済み Indexer は **0 件** |
| Phase 7 MI300X 成果物 | **実在・ローカル回収済み** | `runs/phase7_mi300x/`（Stage 0 Portability 3 ホスト全合格、Stage 1a G4 ペア 3 ホスト、Stage 1b LFM3 JA 4K `K=512`/`K=1024` & 9B 4K、Stage 1c Triton 単体ベンチ 4 形状、Stage 1d Recall-grid Oracle 4 本、実行ログ `stage0_1.log`/`batch2.log`） | Phase 6c は 4 アーム全不合格、`p6b_compress_r2_w512` 開始時にバグで中断（`phase6_results.json` 未出力）。E2E モデル全体ベンチマーク成果物は **0 件** |
| テストスイート (`tests/`) | **20 ファイル / 166 テスト関数** | ローカル非 `real_model`: `157 passed, 13 skipped` + E2E 52 passed + G2 6 passed。MI300X ROCm 10.2: `test_e2e_sparse_integration.py + test_triton_sparse.py` **44 passed, 0 skipped**、`test_phase6_kv_opt.py + test_recall_distillation.py` **12 passed** | `StaticCache`、Phase 6 × `Phase5ReuseBackend` 統合、Phase 6 padding/packed/batch、性能/ピーク VRAM 回帰テストが欠落（§9 参照） |

---

## 2. 既存 `AGENTS.md`・設計文書との矛盾点・ドリフトと調整案（指示 §10）

既存の `AGENTS.md` や過去文書を無断で書き換えずに抽出した**実矛盾（8 件）**と、精査の結果**矛盾しないことを確認した事項（3 件）**を示す。

### 2.1 要調整の実矛盾・欠陥（8 件）

| # | 区分 | 箇所（根拠） | 矛盾・欠陥の内容 | 推奨調整案（承認後適用） |
|---|---|---|---|---|
| C-1 | **重大バグ（ベースライン不整合）** | `configs/phase6.yaml:2,20-32` vs `runs/phase5_reuse/summary_3seeds.json:430-445` | `phase6.yaml` は `p5_selective_reuse_g4` を共通基準と記載しているが、再利用層が `{13,14,15,17,18,19,21,22,23,25,26,27}`（12 層）となっており、Phase 5 採用構成 `{1,5,7,9,10,13,14,15,17,19,21,22,23,27}`（14 層）から **5 層欠落・3 層混入**している。 | Phase 6 再実行前に `configs/phase6.yaml` の `layer_mode_overrides` を採用済み 14 層へ修正し、`summary_3seeds.json` との一致チェックを単体テスト化する。既実施の `batch2.log` 6c 結果は「旧 config 条件での失敗記録」として保持する。 |
| C-2 | **契約不整合（Phase 6 実メモリ）** | `AGENTS.md:271`, 指示 §4E5 vs `src/hhsa/adapters/qwen3.py:155-158`, `src/hhsa/eval/phase6_eval.py:182-185` | `qwen3.py` が HF `DynamicCache.update()` で全 28 層の BF16 KV を保持したまま Phase 6 ラッパーを呼ぶため、生成時に実 KV メモリが削減されない。また `phase6_eval.py` は解析式 `kv_summary['compression_ratio']` のみで Gate 6 を判定し、実測 Peak VRAM 削減を確認していない。 | Phase 6 の本格検証では (1) NLL 時の理論/バッファ圧縮シミュレーションと、(2) `DynamicCache` を置換する**実キャッシュ削減経路**を明確に分離し、Gate 6 合格には実測 `peak_vram_bytes` / 実キャッシュ常駐バイト削減の両方を必須化する。 |
| C-3 | **指示 vs 既存 Gate（`r=4` 固定）** | 指示 §2・§9（`r=4` 固定） vs `AGENTS.md:206`, `configs/phase2.yaml:46`（Phase 2 `r=1`） | 指示書は Micro-block size を `r=4` 固定（無断変更禁止）とする一方、保全対象の Phase 2 Gate 2 は `r=1`（DSA 型トークン対照）で合格している。 | Phase 2 `r=1` は H1 検証用の**歴史的対照ベースライン**としてそのまま保全し、今後の新規 HHSA 機構・学習・移植はすべて `r=4` 固定とする（Phase 2 の再実行は行わない）。 |
| C-4 | **スコープ拡張（候補 M / N）** | 指示 §4M（QAT / Gemma 4 26B A4B / GGUF / vLLM / SGLang）・§4N vs `AGENTS.md:263-284,405-414` | `AGENTS.md` の最終フェーズは Phase 7（カーネル最適化＋2 系統移植）までであり、QAT・Gemma 4・外部推論エンジン・サービング機構は範囲外。 | 既存 Phase 0〜7 の Gate を変更せず、本ロードマップ上で **Phase 8（適応・軽量・多段階・時間再利用・ハイブリッドランタイム: F/G/H/I/J/K/L）** と **Phase 9（量子化モデル・Gemma 4・GGUF/vLLM/SGLang・サービング: M/N）** を後続拡張フェーズとして位置づける。 |
| C-5 | **仕様未達（再開・SHA 記録）** | 指示 §4D1・§8.3, `docs/long_context_indexer_training.md:67,74` vs `src/hhsa/training/{distillation,hierarchical_distillation,recall_distillation}.py` | チェックポイント保存が重みのみで、optimizer / scheduler / RNG / data cursor が未保存（再開時に `opt_step=0`・先頭ウィンドウから再消費）。またロード時 SHA-256 検証がなく、過去の `train_manifest.yaml` や Phase 5 個別 `manifest.yaml` に SHA 欠落がある。 | R2/R3/R4 の本格学習前に、D1 として厳密再開（`trainer_state.pt`: optimizer / scheduler / RNG / cursor）とチェックポイント SHA-256 の manifest 記録・ロード時検証を実装する。 |
| C-6 | **設計案 vs 実装（連鎖共有）** | `docs/hybrid_sharing_schedule_analysis.md:83` vs `src/hhsa/core/hierarchical_indexer.py:56-70`（および同文書 `:129`） | 分析書 §3 提案 A に `19←15, 23←19` の 2 段連鎖が記載されているが、実装（および同文書 §6 `:129`）は leader が同時に follower になる連鎖を禁止している（`configs/phase4_qwen35_selective.yaml:25-27` は非連鎖 `15→{19,23}` を採用）。 | 非連鎖 1 段 `leader→follower`（`15→{19,23}`, `10→{14,22}`）を現行の標準契約とし、多段連鎖は別アブレーション候補として明示分離する。 |
| C-7 | **延期方針の記述と実測のズレ** | `AGENTS.md:8,288,419`, `docs/qsa_long_context_distillation.md:6`, `docs/indexer_training_adaptation_plan.md:119` vs `STATUS.md:38,168-172` | 旧文書では Phase 6 延期・開始非目標と記載されているが、2026-12-06 のユーザー承認（「KV の圧縮とかまで全部やっちゃおう」）に基づき Phase 6c を実行・記録済み。 | `AGENTS.md` の原則（独立アブレーション・失敗記録保持・Gate 緩和禁止）を遵守しつつ、本ロードマップで Phase 6 を正規の実行対象（Phase 7 基盤プロファイリング後、欠陥修正を経て再検証）として整理する。 |
| C-8 | **ドキュメントドリフト・欠損記載** | `docs/indexer_training_adaptation_plan.md:4,10,80,88`, `docs/hybrid_sharing_schedule_analysis.md:4,70-72,106,118`, `docs/long_context_indexer_training.md:3`, `STATUS.md:42-53,150,371`, `README.md` (0 B) | (1) 旧 docs が「重み全喪失」「`distillation.py` ハードコード」「G2/G4/`follower_to_leader` 未実装」のまま更新されていない。(2) `STATUS.md` に旧パス `APP/LLM` が 26 箇所残存、`recall_grid` seed 値（`20261201` vs 実ファイル内メタデータ `20261202` / `1099531888977` / `2199043516753`）に食い違い、Phase 4b 16K チェックポイント欠損の記述不足あり。(3) `runs/phase7_mi300x/` の派生 dev スライス JSON で `frozen_dataset_sha256: null`（`file_sha256` のみ記録）。 | 本ロードマップを最新正本として位置づけ、`STATUS.md` の不整合記述を本作業で訂正する（過去の実験記録や数値は改変しない）。 |

### 2.2 非矛盾であることを確認した事項（3 件）

1. **`r=4` 固定 vs Phase 6 KV 圧縮率**: 指示 §2 は Phase 6 の KV 共有・圧縮を明示例外とし、§4E2 で Micro-block `r=4` と KV 圧縮率は独立パラメータと定義しているため、`configs/phase6.yaml:81-83` の `compress_block_size=2` は規約違反ではない。
2. **Pool-before-Projection (J2) vs 現行 `pre_pool_k_norm=true`**: 指示 §4J2 自体が現行の pre-pool RMSNorm（`src/hhsa/core/indexer.py:239-247,473-477`）の非線形性を明記し、現行重みとの等価性を仮定せず別条件・再学習で比較する方針としているため矛盾なし。
3. **Adaptive Top-K / C (F / G) vs 固定予算 Gate 4/5**: 指示 §4F/4G は既存の固定予算 `K=512, C=2048` 基準を置換せず独立アブレーションとして評価する方針であり、既存 Gate と両立する。

---

## 3. 改善候補 A〜N の 7 区分分類マトリクス（指示 §10.2 / §10.3）

区分定義: **`実装済み・検証済み`** / **`実装済み・検証待ち`** / **`部分実装`** / **`計画済み・未実装`** / **`新規候補`** / **`過去に不合格`** / **`現時点で実行不能`**

| 候補 | サブ項目 | 7 区分分類 | 現状・コード根拠・実測サマリ | 主な未達ギャップ |
|---|---|---|---|---|
| **A. 真の Sparse Attention 実行** | **A1. Sparse Kernel** | **`部分実装`**<br>（数値照合: `実装済み・検証済み` / RTX 5090 Prefill・非 Graph Decode: `過去に不合格` / MI300X Decode 単体: 実測高速化確認） | `src/hhsa/kernels/triton_sparse.py:23-105`（Online Softmax + Native GQA + Split-K + HIP/CUDA Graph）。44 テスト合格（MI300X ROCm 10.2）。MI300X 16K Decode 単体 `12.2–16.3x`（通常同期）、HIP Graph `124.3–150.0x`。Prefill は全 GPU・全形状で Flash SDPA 優位（2–7x 遅い）。 | Block-sparse Tensor Core (FlashAttention 型 2D タイリング) Prefill カーネルなし。Persistent kernel・物理ソート最適化なし。通常 eval/config から `core_kernel="triton"` 未使用。 |
| | **A2. 実行パイプライン** | **`部分実装`** | `sparse_attention.py:240-360`, `hierarchical_indexer.py`, `phase5_reuse.py:890-906` で `core_kernel="triton"` の opt-in 接続と `repeat_kv` スキップを実装済み。 | カーネル融合なし。Triton 経路でも `[B,Tq,Tk]` Dense Boolean Mask 構築→`extract_unique_slot_indices` で `int32 [B,Tq_c,Tk]` ランク生成＋全 `Tk` 上 `topk`／`nonzero` を実行（§4 参照）。 |
| | **A3. 性能評価・内訳** | **`部分実装`**（E2E 実測は `実装済み・検証待ち`） | `src/hhsa/eval/kernel_benchmark.py`（Attention 単体のみ）および `src/hhsa/eval/e2e_benchmark.py`（モデル全体 Prefill/TTFT/Decode/VRAM 計測）は実装・単体テスト済み。 | **モデル全体 E2E 実測結果が 0 件**。指示 §5.1 の処理段階別プロファイル（Indexer 射影・スコア・Top-K・Cache・Gather・Attention・FFN/GDN 分解）が未実装。 |
| **B. Indexer キャッシュ・ランタイム最適化** | **B1. Cache / Sync / Mask / LUT / Graph** | **`部分実装`**（`StaticCache`: **`現時点で実行不能`**） | `IndexerKVCache` (`core/indexer.py:155-360`), `CandidateCache` (`cache/candidate_cache.py`), LUT 写像 (`sparse_attention.py:153-193`), ragged ベクトル化は実装・テスト済み。 | リーダー層チャンクあたり **10–14 回の GPU-CPU 同期 (`.item()`/`torch.equal`)**、毎ステップ `torch.cat` 再確保、Prefill 毎層 768 MB（16K）の Dense Boolean Mask 生成、Indexer の FP32 保持による毎層キャスト、StaticCache の `NotImplemented`/位置追跡破綻、モデル経路の CUDA/HIP Graph 未対応（§4 参照）。 |
| **C. 選択的な層間候補共有** | **C1. Layer Sharing Graph** | **`実装済み・検証待ち`**（多段連鎖は未対応） | `HierarchicalConfig.follower_to_leader` (`hierarchical_indexer.py:37,56-70,102-133`), `configs/phase4_{qwen35,lfm3}_selective.yaml`, `hybrid_quality.py --follower-to-leader` 実装・CPU テスト済み。 | 非連鎖 1 段のみ対応。学習済み Indexer での動的実行・品質検証が **0 件**。`phase5_eval.py` は `follower_to_leader` 未対応（Qwen3 固定）。 |
| | **C2. 共有適性評価** | **`部分実装`**（静的診断: `実装済み・検証済み` / 動的評価: `実装済み・検証待ち`） | `hybrid_group_diagnostics.py --pair` で Qwen3.5-0.8B / 9B / LFM3 の 4K 静的ペア診断完了（`runs/phase7_mi300x/g4_pairs_*.json`）。 | 学習済み Indexer による動的 NLL/Recall/実処理時間の比較が未実施。4K のみ計測で 8K/16K 未計測。 |
| | **C3. 再利用方式の区別** | **`実装済み・検証済み`**（Qwen3-0.6B） / 新ホストは **`実装済み・検証待ち`** | `phase5_reuse.py` に Full / Reindex / Fixed Reuse / Query-Drift Reuse / Query-Drift Refresh / Cand-Margin Refresh を実装。Qwen3 3-seed で `p5_selective_reuse_g4`・`p5_adaptive_reuse_g4` が Gate 5 合格（`blanket_reuse`・`adaptive_refresh` は **`過去に不合格`**）。 | Qwen3.5 / LFM3 / 9B での学習済み動的検証は未実施。 |
| **D. Indexer の長文検索能力改善** | **D1. 学習基盤・再開・SHA** | **`部分実装`** | ホスト一般化 (`training/host_loading.py`) は `distillation.py`/`hierarchical_distillation.py`/`recall_distillation.py` 全 3 本へ実装済み。ローカルに Qwen3 `.pt` 40 件現存。 | **厳密再開不可**（optimizer/scheduler/RNG/data cursor 未保存、再開時ウィンドウ先頭再消費）、ロード時 SHA-256 検証なし、新ホスト学習 run 0 件、Phase 4b 4K/16K 12 パス欠損。 |
| | **D2. 学習長の段階拡張** | **`部分実装`**（32K/64K は **`計画済み・未実装`**） | Qwen3 で手動 `2K→4K` (Phase 2/3) および `4K→8K→16K` (Phase 4b) を実行済み。 | 単一ステージドランナーなし（`stages_tokens` は未使用設定）。16K 学習済み `.pt` 欠損。32K/64K は未実行（要別途予算承認）。 |
| | **D3. 損失関数改善** | **`部分実装`**（Recall 損失は `実装済み・検証待ち`） | 実装済み: Dense KL, Group-Aware KL, Sum/Max Teacher, Answer Mass, Decoy Margin, Restricted KL, 決定的 KL 行サンプリング（`recall_distillation.py`, CPU テスト合格）。 | GPU での Arm A–F 学習・比較は **0 件**。未実装: Sparse Adaptation (`LM_NLL + λ*KL`, `AGENTS.md §8C`)、Sparse-trajectory 局所教師、Hard Negative Mining、Top-K Ranking Loss、Attention Output Distillation。 |
| | **D4. 学習・評価データ** | **`部分実装`** | 凍結 eval (`dev/test` 100×2)・train (`977` 文書)、Passkey、GSM-Infinite、Recall-grid 8 課題 (`train/E/V × EN/JA`, 4K/8K) が存在。 | Recall-grid `F1/F2` および `16K+` 未生成。FineWeb-Edu / PG-19 拡張コーパス未取得。`gsm_infinite.py` は `Qwen3Adapter` 固定。0.8B/1.7B Base の Recall-grid EM は `0.00–0.04` で識別不能。 |
| **E. Phase 6: Main KV 共有・圧縮** | **E1. Cross-Layer KV Sharing (6a)** | **`実装済み・検証待ち`**（実メモリ削減は **`部分実装`**） | `src/hhsa/cache/shared_kv_cache.py` 実装・mock テスト済み（`p6a_shared_g2`, `p6a_shared_w12_g2`）。 | batch2 中断により未実測。K と V の独立共有評価なし、適応学習なし、`qwen3.py` 側 `DynamicCache` 全層保持により実メモリ未削減。 |
| | **E2. KV 圧縮・量子化 (6b / 6c)** | 6c: **`過去に不合格`**<br>6b: **`部分実装`（バグ中断）** | 6c (`quantized_kv_cache.py`): per-token INT8 (`Δdense=+0.035, EM=14/15`)・head_dim グループ INT4 (`Δdense=+2.51..+4.69, EM=0/15`) 全 4 アーム Gate 6 不合格。<br>6b (`compressed_kv_cache.py`): `Phase5ReuseBackend` 併用時に L346 `ValueError` で中断（cached 生成の L339 にも 2 次バグあり）。 | KIVI 型 per-channel Key 量子化・K/V 異種精度・Low-rank / CSA2 型圧縮なし。6b は `Phase5ReuseBackend` 連携修正が必要（＋非連続位置での暗黙圧縮無効化バグ）。 |
| | **E3. On-demand Decompression** | **`新規候補`**（未実装） | 現行 6b/6c とも Attention 前に **全 `Tk` トークンを復元・逆量子化**（`quantized_kv_cache.py:269-276`, `compressed_kv_cache.py:147-151,319-329`）。 | 選択済みスロットのみ復元する経路・Fused Dequant+Sparse Attention なし。 |
| | **E4. 階層型 KV 管理** | **`新規候補`**（未実装） | Hot/Cold、Paged KV、CPU Offloading、非同期 Prefetch、Multi-resolution、Prefix Cache いずれも未実装。 | 実装・設計とも未着手。 |
| | **E5. メモリ内訳評価** | **`部分実装`** | `e2e_benchmark.py`（KV/Indexer/Candidate 概算＋allocated/reserved peak）および `phase6_eval.py`（最終文書 `kv_summary`）が存在。 | 量子化メタデータ・一時復元バッファ・HF `DynamicCache` 実使用量・モデル重みの完全分離計測と、ベースライン比の実測 Peak VRAM 判定が不足。 |
| **F. Adaptive Top-K** | **F1/F2. 動的 K 予算制御** | **`新規候補`**（未実装） | 全バックエンドで `token_budget` は固定値（`K=512`）。Entropy / Margin 校正や可変 K 制御なし。 | 指標校正・必須 Sink/Local 保証付き動的 K・Dense Fallback・可変長 GPU 効率評価すべて未実装。 |
| **G. Adaptive Candidate Pool** | **動的 C 予算制御** | **`新規候補`**（未実装） | `candidate_budget` は固定値（`C=2048`）。Phase 5 適応モードは Reuse/Refresh 切替のみで C は変えない。 | 層別・Query 別動的 C、リーダー信頼度連動、追加拡張、F との独立評価すべて未実装。 |
| **H. コンテキスト方向多段階 Indexer** | **H1–H4. Super-block / ANN** | **`新規候補`**（未実装） | 現行の `hierarchical_indexer.py` は**層方向**の共有であり、コンテキスト方向（`r=4 → Super-block`）の多段階検索や ANN/PQ は未実装。 | Super-block 圧縮表現、2 段探索、検索漏れ救済・Fallback 設計すべて未実装。 |
| **I. 時間方向の候補再利用** | **I1. Decode Temporal / I2. Prefill Query-block** | **`新規候補`**（未実装） | `CandidateCache` は `(request_id, group_id, chunk_start, chunk_end)` と完全一致 `query_positions` で隔離されており、ステップ間・隣接 Query 間の再利用は常にミス。 | Decode ステップ跨ぎ候補継承＋新規ブロック追加、因果的 Query-block 共有すべて未実装。 |
| **J. Lightweight Indexer** | **J1. 軽量射影 / J2. Pool-before-Proj / J3. 量子化 Indexer** | **`部分実装`**（J1 の小幅設定のみ；J2/J3 は **`新規候補`**） | `Q=4, K=1, d=64/128`（`9.29M`/`18.47M` params）は検証済み。ただし eval 全経路で FP32 保持（`e2e_benchmark.py:421,689`）。Low-rank・重み共有・Pool-before-Projection・INT8/INT4 Indexer は未実装。 | BF16 Indexer 推論検証、Pool-before-Projection 再学習アブレーション、Indexer 量子化すべて未実装。 |
| **K. Dense / Sparse Hybrid Runtime** | **自動 Dense Fallback 切替** | **`新規候補`**（未実装） | 現状は実行前にバックエンドを静的に 1 つ選択するのみ。文脈長・Prefill/Decode・GPU 実測に基づく動的切替なし。 | Prefill=Flash SDPA / Decode=Triton Sparse のハイブリッド実行、遅延 Indexer キャッシュ構築、実測ベースの切替テーブル未実装。 |
| **L. Head / GQA Group 単位最適化** | **Head 別予算・選択** | **`部分実装`**（GQA 共有カーネル・4-head スコア集約のみ；Head 別予算/選択は **`新規候補`**） | Indexer は 4 Q heads のスコアを集約し、全 Main Head で単一の `[B,Tq,Tk]` 選択マスクを共有。Triton は GQA グループ単位カーネルを持つ。 | Head 別 Top-K / GQA グループ別選択と実 KV 読み込み重複コストの評価は未実装。 |
| **M. QAT・量子化モデルへの移植** | **M1. QAT/PTQ 比較 / M2. 推論エンジン** | M1: **`新規候補`**（Gemma 4 / QAT は **`現時点で実行不能`**）<br>M2: **`部分実装`**（PyTorch/HF + CUDA/ROCm/XPU は実装済み；GGUF/vLLM/SGLang は **`現時点で実行不能`**） | `Qwen3`, `Qwen3.5-0.8B/9B`, `LFM3-1.7B` の HF/PyTorch Adapter は A770 (XPU)・RTX 5090 (CUDA)・MI300X (ROCm 10.2) で検証済み（MI300X は 3 ホストとも BF16 Portability 合格）。 | QAT/PTQ 4 条件比較（BF16/Quant × Dense/HHSA）、Gemma 4 26B A4B Adapter、GGUF 分離配布、vLLM/SGLang 統合はいずれも未実装（外部環境・重みも未配置）。 |
| **N. 実運用向け追加最適化** | **Serving / Multi-GPU** | **`新規候補`**（未実装） | リクエスト隔離（`request_id`）と自動バッチサイズプローブ（`batch_tuner.py`）のみ存在。 | Continuous Batching、Prefix Cache 共有、Speculative Decoding、Chunked Prefill、非同期 Prefetch、Paged/Pool VRAM 管理、Multi-GPU はすべて未実装。 |

---

## 4. 静的コード監査で特定した具体的ボトルネック＆失敗ブラックリスト

### 4.1 現行ランタイムの主要ボトルネック（候補 A / B / E 向け、静的コード根拠）

> ※ 以下は静的コード監査による特定であり、実行時間の比率（Amdahl 分解）は次タスクの実測プロファイリング（§10）で確定する。

| 優先 | 場所 (`file:line`) | ボトルネック内容 | 影響 |
|---|---|---|---|
| **P0** | `adapters/qwen3.py:39-40`, `core/phase5_reuse.py:871-876`, `core/sparse_attention.py:131,717-722` | `attention_mask=None` でも `torch.ones((B, Tq, Tk), bool)` を生成し、さらに `logical_causal`・`effective_mask`・`comp_valid_full` の Dense Boolean Mask をチャンク分割**前**に毎層実体化。 | 16K Prefill で毎層 **768 MB**（32K で 3 GB、64K で 12 GB）の一時 VRAM とメモリ帯域を浪費。 |
| **P0** | `core/selector.py:50,208,236,418,448`, `core/sparse_attention.py:135-136,155,217`, `core/phase5_reuse.py:212-247,292,459,505,1000,1166,1171,1278,1429`, `cache/candidate_cache.py:177-189` | ホットパス内でリーダー層チャンクあたり **約 10〜14 回の GPU-CPU 同期**（`.item()`, `torch.equal()`, `.tolist()`）。 | Decode 1 ステップの Python/同期オーバーヘッドが Attention カーネル本体（6–80 µs）を圧倒し、**CUDA/HIP Graph キャプチャを完全に阻害**。 |
| **P0** | `core/sparse_attention.py:205-237` | Triton 経路の `extract_unique_slot_indices` が `int32 [B, Tq_c, Tk]` ランク配列生成＋全 `Tk` 上の `torch.topk`（または Decode で `torch.nonzero`＋同期）を実行。`kernel_benchmark.py:142-153` はこれを計測外としていた。 | `core_kernel="triton"` の実効速度を圧迫する最大の隠れコスト。選択結果のブロック ID から直接コンパクトなスロット配列を作る設計へ置換が必要。 |
| **P0** | `core/indexer.py:166,229-230,250-254`, `adapters/qwen3.py:114` | `IndexerKVCache` および `Qwen3Adapter._cache_positions` が Decode ステップごとに `torch.cat` で全履歴テンソルを再確保・コピー。 | `O(T^2)` のメモリ確保・コピーと VRAM 断片化。Preallocated Buffer / StaticCache 化で排除可能。 |
| **P1** | `core/phase5_reuse.py:959-1006,1082-1104`, `core/hierarchical_indexer.py:319-362,1176-1198` | (1) リーダー層が Top-K (`K`) と Top-C (`C`) の 2 回 Top-K を実行（Top-C の上位 K で兼用可能）。(2) フルプール時にフォロワーが全体検索を再実行。(3) 候補位置→スロット変換で `O(M * n_blk)` 再スキャンと CPU 重複排除ループを実行。 | 検索計算と候補変換の無駄な 2 重コスト。 |
| **P1** | `eval/e2e_benchmark.py:421,435-436,689`, `core/indexer.py:455-459` | 推論・評価全経路で `IndexerBank` を FP32 保持しており、毎層 BF16→FP32 キャストと 2 倍の Indexer KV（`3,584 B/tok` vs BF16 `1,792 B/tok`）が発生。 | 推論時の Indexer 帯域・キャッシュ容量が設計値（BF16）の 2 倍。BF16 推論の数値影響アブレーション（J3 前段）で削減可能。 |
| **P1** | `adapters/qwen3.py:155-158`, `cache/quantized_kv_cache.py:269-276`, `cache/compressed_kv_cache.py:147-151,319-346` | Phase 6 ラッパーが HF `DynamicCache` の全層 BF16 KV と二重並存し、かつ Attention 前に全 `Tk` を復元・逆量子化。さらに `compressed_kv_cache.py:339,346` は `Phase5ReuseBackend` と契約不整合（非キャッシュ・キャッシュ両経路で失敗）。 | Phase 6 の実 VRAM 削減と高速化を阻む構造的欠陥。 |

### 4.2 過去に不合格だった方式のブラックリスト（再実装禁止）

| 領域 | 不合格方式 | 実測結果（根拠） | 教訓・回避方針 |
|---|---|---|---|
| **A1 Kernel (CUDA RTX 5090)** | 3 次元 reduction GQA grouped Triton | Prefill 2K `1.3186 → 4.8151 ms`（3.65x 劣化、Flash SDPA 比 27x 遅い、`rtx5090_kernel_gqa_s42.json`） | 3D reduction は採用しない。 |
| **A1 Kernel (CUDA & ROCm)** | 1-row/CTA Triton gather による Prefill | RTX 5090: Flash 比 `3.50–7.42x` 遅い。MI300X: 全 4 形状・全長さで Flash 比 `2.0–6.0x` 遅い（`kernel_bench_*.json`）。 | **Prefill は Flash SDPA を標準（K ハイブリッド）**とし、Sparse Prefill を狙う場合は Tensor Core 対応の 2D Block-Sparse カーネル以外は試さない。 |
| **A1 Kernel (CUDA RTX 5090)** | 非 Graph 同期呼び出しの split-K Decode | 2K `0.2365 ms` vs 非分割 `0.0867 ms` vs Flash `0.0472 ms`（`rtx5090_kernel_split_k_s42.json`）。 | CUDA 上で split-K は CUDA Graph 内または大コンテキスト限定で使用。 |
| **A1 Kernel (ROCm MI300X)** | `D=256` / `n_rep=4` での `grouped=True` | CDNA3 で VGPR 溢れにより減速（Qwen3.5-0.8B 16K Decode `0.1288 ms` vs ungrouped `0.0742 ms`、`kernel_bench_qwen35_08b.json`）。 | `grouped=True` は `(not use_split_k) and n_rep <= 2 and d <= 128` に限定（現行 `sparse_attention.py` で実装済み）。 |
| **C3 Reuse (Phase 5)** | 全フォロワー一律 Top-K 直接再利用 (`p5_blanket_reuse_g4`) | 4K `Δdense=+0.0445`, 8K `+0.0545`, 16K `+0.0998`（`runs/phase5_reuse/summary_3seeds.json`）。LFM3/Qwen3.5 でも静的直接再利用 Mass `0.34–0.87`。 | 一律の直接再利用は禁止。層選択的再利用または適応ゲートのみ使用。 |
| **E2 Quantization (Phase 6c)** | Per-token symmetric INT8 / `head_dim` 方向グループ INT4（K/V 同一軸） | `p6c_int8`: `4K/8K Δdense=+0.0347/+0.0350, EM=14/15`、`INT4`: 全 3 アーム崩壊 `Δdense=+2.51..+4.69, EM=0/15`（`batch2.log`）。 | Key はチャネル外れ値を持つため `head_dim` 方向量子化を再試行しない。**Key は per-channel（時間軸グループ）、Value は per-token**（KIVI 型）を独立実験とする。 |

---

## 5. 改善候補間の依存関係（指示 §10.4）

```mermaid
flowchart TD
    S0["Step 0: A3/§5 基準E2E計測・段階別プロファイル\n+ 16K予算診断 + C-1 phase6.yaml 基準層修正"]

    subgraph TrackPerf["推論速度・ランタイム最適化トラック（数値等価・学習不要）"]
        B1["B1: GPU同期削減 / Dense Mask排除\nPreallocated IndexerCache / LUT再利用"]
        K1["K: Dense Prefill + Sparse Decode\nハイブリッドランタイム切替"]
        A2["A2: Compact Block Indices直結\n+ Top-K/Top-C統合 + BF16 Indexer検証"]
        A1G["A1: StaticCache + CUDA/HIP Graph\nDecode固定形状経路"]
        A1P["A1: Block-Sparse Tensor Core\nPrefillカーネル検討（長文向け）"]
    end

    subgraph TrackQuality["長文検索品質・移植性トラック（Indexer学習）"]
        D1["D1: 厳密再開(Opt/RNG/Cursor)\n+ Checkpoint SHA検証 + 欠損整理"]
        R2["D/C: 新ホスト独立QSA学習 (R2)\nQwen3.5-0.8B / LFM3 / 9B"]
        C12["C1/C2: 選択的層共有グラフ動的評価 (R4)\n+ Phase5展開"]
        D3["D2/D3/D4: 長文検索特化蒸留 (R3)\nAnswer Mass / Margin / Restricted KL / 16K+"]
    end

    subgraph TrackKV["Phase 6: Main KV キャッシュ削減トラック"]
        E_fix["E1/E2: 6bバグ修正 + 実KV置換\n6a(K/V分離含む) / 6b / KIVI型6c独立検証"]
        E3["E3: On-demand Decompression\n+ Fused Dequant-Sparse Attention"]
        E4["E4: 階層KV (Paged / Offload / Prefix)"]
    end

    subgraph TrackAdv["Phase 8–9: 高度適応・軽量化・外部移植トラック"]
        FG["F/G: Adaptive Top-K & Adaptive C\n(独立評価→統合)"]
        HI["H: 多段階Super-block Indexer\nI: 時間・Query-block候補再利用"]
        JL["J: Pool-before-Proj / Indexer量子化\nL: Head/GQA単位最適化"]
        MN["M: QAT/PTQ・Gemma4・GGUF/vLLM/SGLang\nN: Serving最適化"]
    end

    S0 --> B1
    S0 --> D1
    S0 --> E_fix

    B1 --> K1
    B1 --> A2
    K1 --> A1G
    A2 --> A1G
    A2 --> A1P

    D1 --> R2
    D1 --> D3
    R2 --> C12
    D3 --> C12

    E_fix --> E3
    A2 --> E3
    E3 --> E4

    C12 --> FG
    D3 --> FG
    A1G --> HI
    D3 --> HI
    B1 --> JL
    D1 --> JL
    A1G --> MN
    E3 --> MN
    C12 --> MN
```

**クリティカルパス上の重要な依存制約**:
1. **§5 プロファイリング（Step 0）が最優先**: モデル全体における Attention / Indexer / Top-K / Cache / FFN の実測比率（Amdahl 上限）を測る前に A1/B1/J/K の最適化対象を決めない。
2. **B1（同期・再確保・Dense Mask 排除）は A1 Graph・A2・K・E3・I の共通前提**: 10–14 回/層の `.item()` 同期と `torch.cat` を残したままでは、Triton Decode の `6.7 µs` 性能がモデル全体速度に一切反映されず、CUDA/HIP Graph キャプチャも不可能。
3. **K（Prefill=Flash SDPA / Decode=Triton Sparse）は既存資産だけで最大の即時速度改善が見込める**: MI300X では既に Triton Decode 単体が `12.2–16.3x`（HIP Graph `124–150x`）高速であり、B1＋K によりモデル全体 Decode 高速化（Gate 7 目標 `>= 1.2x`）へ最短到達できる。
4. **D1（厳密再開・SHA 検証）は R2/R3/R4 の全学習の前提**: 現行の「再開時に先頭ウィンドウを再消費する」欠陥を直してから新ホスト学習（R2）および G2 長文検索特化蒸留（R3）へ進む。
5. **E1/E2 の実キャッシュ置換は E3（On-demand 復元）と E4（Paged/Offload）の前提**: HF `DynamicCache` と二重保持された現状では実 VRAM 削減を主張できない。
6. **F / G / H / I / J / L / M / N は Phase 7 完成（または独立した検証基盤の確定）後に 1 機構ずつ opt-in 追加**: 複数機構の同時導入を禁止（指示 §2・§9）。

---

## 6. 既存 Phase との対応関係（指示 §10.5）

| Phase | 対象範囲 | 対応する改善候補 | Gate / 採用ルール |
|---|---|---|---|
| **Phase 0〜5** | 既存基準・Oracle・`r=1`/`r=4`・階層検索・Top-K 再利用（`Qwen3-0.6B`） | **保全対象**（`p5_selective_reuse_g4`, `p5_adaptive_reuse_g4`） | **不変・変更禁止**。全改善の共通比較基準。 |
| **Phase 7（現行主力・Gate 7 完成）** | 実 Sparse カーネル統合・ランタイム最適化・新ホスト移植（`Qwen3.5-0.8B`/`LFM3-1.7B`/`Qwen3.5-9B`）・長文 Indexer 蒸留 | **A (A1/A2/A3), B (B1), C (C1/C2/C3), D (D1/D2 2K–16K/D3/D4), K (初期 Prefill/Decode 切替)** | 既存 **Gate 7**（参照一致＋長文実測効率＋2 系統以上での因果性・キャッシュ一致・品質）＋既存品質基準（`ΔNLL<=0.03`, `ΔEM>=-2pp`）。 |
| **Phase 6（独立 KV 最適化・並行可）** | Main KV 共有・ブロック圧縮・量子化・実キャッシュ置換・On-demand 復元 | **E (E1/E2/E3/E5)**（※ E4 の Offload/Paged は Phase 8/9 へ分離） | 既存 **Gate 6**（実測 `kv_bytes_per_token` **および** 実測 Peak VRAM 削減＋Dense/Phase 5 比品質基準同時達成）。不合格方式は不採用・記録保持。 |
| **Phase 8（新規拡張フェーズ提案）** | 適応予算・超長文多段階検索・時間再利用・軽量 Indexer・Head 単位最適化・高度ハイブリッド制御 | **F, G, H, I, J (J1/J2/J3), K (ハードウェア適応完全版), L, D2 (32K/64K), E4** | 新規事前登録 Gate（Phase 7 合格構成を対照、1 機構ずつ独立アブレーション、3 seeds 検証）。 |
| **Phase 9（新規拡張フェーズ提案）** | QAT/PTQ モデル移植・Gemma 4 26B A4B・GGUF/llama.cpp・vLLM/SGLang・サービング最適化 | **M (M1/M2), N** | 4 条件対照（BF16/Quant × Dense/HHSA）、外部エンジン契約テスト、スループット/P95 レイテンシ計測。 |

---

## 7. 期待効果・実装難易度・必要資源・研究リスク評価（指示 §10.6 / §10.7）

> 凡例: 効果は **理論/仮説** と **実測済み** を明記。難易度・リスクは 低 / 中 / 高 / 極高。

| 候補 | 期待効果（品質 / 速度 / VRAM / 移植性） | 実装難易度 | 必要 GPU | 必要学習量 | 主な研究・実装リスク |
|---|---|---|---|---|---|
| **A3 + §5 プロファイル** | 効果の根拠化（速度・VRAM 改善自体は 0、Amdahl 上限を確定） | **低** | 現行 MI300X（数分） | 0 | 低（純粋計測。計測フック自体のオーバーヘッド分離に注意）。 |
| **B1 ランタイム最適化** | 品質: **変化なし（数値等価）** / 速度: **高（特に Decode 同期・確保コスト大幅削減、仮説）** / VRAM: **高（16K Prefill で毎層 768 MB マスク削減、理論）** / 移植性: 中（StaticCache 対応） | **中** | CPU/XPU 検証 + MI300X | 0 | 既存の padding / packed / ragged 契約を壊すリスク。全 166 テスト＋数値一致テストで防止。 |
| **K ハイブリッドランタイム** | 品質: **変化なし（Dense 極限一致）** / 速度: **高（Prefill=Flash SDPA, Decode=Triton Sparse で即時改善見込み、仮説）** / VRAM: 中立 / 移植性: **高** | **低〜中** | MI300X + RTX 5090 / A770 | 0 | Dense Prefill → Sparse Decode 切替時の IndexerKVCache 遅延構築コストが TTFT を悪化させるリスク。 |
| **A1/A2 真の Sparse 実行＋Graph** | 品質: **変化なし（数値一致）** / 速度: **極高（MI300X Decode 単体実測 `12–150x` をモデル全体へ転写、仮説）** / VRAM: **中（一時配列削減）** / 移植性: 中（CUDA/ROCm） | **高**（Decode Graph: 中、Block-Sparse TC Prefill: 極高） | MI300X (ROCm) / CUDA GPU | 0 | 選択スロットパッキングと Indexer がボトルネックとなり Amdahl 則でモデル全体加速が頭打ちになるリスク。 |
| **C 選択的層共有 (C1–C3)** | 品質: **維持（静的診断で `10→22` 0.975, `7→11` 0.986 実測済み）** / 速度: **中（検索スコア対象数削減、理論）** / VRAM: 小 / 移植性: **高（異種層構造対応）** | **低**（大半実装済み） | MI300X（学習後評価） | 0（R2 共有、GAD 時 2–5M） | 静的 Oracle と動的学習済み Indexer の乖離リスク。 |
| **D 長文 Indexer 蒸留 (D1–D4)** | 品質: **高（16K Passkey EM `0.51 → 目標 Dense 級` 改善仮説）** / 速度: 中立 / VRAM: 中立 / 移植性: **高（新ホスト学習確立）** | **中**（D1 厳密再開の実装要） | MI300X（192 GB で 16K/9B 余裕） | R2: 5M/ホスト<br>R3: 1–5M/arm<br>32K+: 要別途承認 | 合成課題への過適合による一般文 NLL 悪化リスク。0.8B/1.7B Base が Recall-grid EM 識別不能なため客観 evidence-block recall との併用が必須。 |
| **E Phase 6 Main KV 最適化** | 品質: **劣化リスク高（6c 既失敗）** / 速度: **中〜高（E3 融合で帯域削減、仮説）** / VRAM: **極高（KV `112 KB/tok` を 2–4x 削減、理論）** / 移植性: 中 | **中〜高**（実キャッシュ置換・KIVI・E3 融合は高） | MI300X | 6c/6b: 0<br>6a 適応: 2–5M（要検討） | **最大リスク領域**: 6c per-token/head_dim 量子化は実測全敗。6a ゼロショット共有・6b 圧縮も細粒度検索（Passkey）劣化の懸念大。 |
| **F Adaptive Top-K** | 品質: 維持〜微改善（低信頼時 K 拡大） / 速度: **中（平均 K 削減、但し可変長分岐リスク）** / VRAM: 小 / 移植性: 高 | **中** | MI300X | 0（校正データのみ） | GPU でバッチ内・Query 間の可変 K が warp divergence / パディング無駄を生むリスク。 |
| **G Adaptive C** | 品質: 維持 / 速度: **小〜中（検索コストのみ削減）** / VRAM: 小（CandidateCache） / 移植性: 高 | **中** | MI300X | 0 | F との相互作用、閾値の過適合リスク。 |
| **H 多段階 Super-block Indexer** | 品質: 劣化リスク（上位取りこぼし回復不能） / 速度: **高（64K–256K 超長文で Indexer 探索を `O(N/r)` → `O(N/rS + C')` 削減、理論）** / VRAM: 中 / 移植性: 高 | **高** | MI300X（32K–128K） | 5–20M（要承認） | 16K 以下ではオーバーヘッドが利益を上回りやすく、効果は 64K+ 限定。上位段の recall 漏れが致命的。 |
| **I 時間・Query-block 再利用** | 品質: 劣化リスク（新トークン・急変 Query 見落とし） / 速度: **中〜高（Decode 毎ステップの Indexer 全探索を間引き、仮説）** / VRAM: 小 / 移植性: 高 | **中** | MI300X | 0 | 新規生成ブロックの取り込み漏れ、Prefill Query-block での因果性違反リスク。 |
| **J Lightweight / Quantized Indexer** | 品質: 微劣化リスク / 速度: **中（Indexer 射影 1/4 理論・BF16/INT8 化）** / VRAM: **中（Indexer KV 2–4x 削減、理論）** / 移植性: 高 | **中** | MI300X | J3 推論 BF16: 0<br>J2/J1: 5M 再学習 | J2 は pre-pool RMSNorm 非線形性ゆえ再学習必須。Indexer 量子化での Top-K 境界入れ替わりリスク。 |
| **L Head / GQA Group 単位最適化** | 品質: **中（Head 特化で同予算 NLL 改善仮説）** / 速度: **悪化リスク（KV 読み込み重複増）** / VRAM: 中立 / 移植性: 中 | **高** | MI300X | 5M（要再設計） | 同一合計 KV 読み込み量で比較すると、全 Head 共通選択より帯域効率が低下しやすい。 |
| **M QAT・量子化・外部エンジン移植** | 品質: 量子化環境での劣化検証 / 速度: **極高（実運用エンジン）** / VRAM: **極高（重み量子化併用）** / 移植性: **極高** | **極高**（C++/CUDA/vLLM/GGUF 改修） | MI300X / CUDA 48–80GB（Gemma 4 26B） | 0〜5M（ホスト別） | 外部エンジン内部契約の追従コスト・大容量モデルダウンロード（要承認）。 |
| **N 実運用サービング最適化** | 品質: 変化なし / 速度: **高（バッチスループット）** / VRAM: **高（Paged/断片化抑制）** / 移植性: 中 | **極高** | マルチ GPU / サービング環境 | 0 | 研究用 PyTorch ハーネスと本格サービング実装の乖離。M2 選定後に取り組むべき。 |

---

## 8. 既存合格構成を壊さない段階的実施ロードマップ（指示 §10.8）

すべての新機構は **Opt-in**（既定値は既存の合格構成 `p5_selective_reuse_g4` / `dense_mask` を不変保持）とし、**一度に 1 つの独立した機構だけを変更**して事前登録基準で採否判定する。

### Wave 0: 基準計測・欠陥是正（最優先・既存承認範囲内で即着手可能）

1. **Step 0a（次の最小タスク — 無改造プロファイリング＆16K 原因診断）**
   - **目的**: 指示 §5 に従い、新規最適化の**前**に現行実装のモデル全体 E2E 速度・VRAM・処理段階内訳と、16K 劣化の予算依存性を実測確定する。
   - **仮説**: (H-0a-1) 現行 `core_kernel="triton"` は Attention 単体では MI300X Decode `12–16x` 高速だが、モデル全体では B1 の同期・マスク・`torch.cat`・スロットパッキングがボトルネックとなり加速が抑制される。(H-0a-2) `Qwen3-0.6B` 16K 劣化は `K=512` 予算不足と学習長外挿（8K→16K）に分解できる。
   - **対照**: 無改造 Dense SDPA vs HHSA `dense_mask` vs HHSA `triton`（同一 `Qwen3-0.6B-Base`, `N=2K/4K/8K/16K`, `gen=128`, `warmup=5, repeats=20`）。
   - **実施**: MI300X 上で既存 `e2e_benchmark.py`（`phase5` / `p4b_c1_g4_s1_8k_s42/indexer.pt`）および `diag_16k_budget.py`（`K=256/512/1024/2048`）を実行・回収する。続けて軽量な段階別タイマー（§5.1 の 10 項目分解）を opt-in 追加して Amdahl 上限を確定する。
   - **合否基準**: 全長で完走・数値一致確認・`runs/phase7_mi300x/` への保存と `STATUS.md` 更新（最適化前ベースラインのため速度目標は課さない）。

2. **Step 0b（Phase 6 ベースライン不整合 C-1 と 6b バグ修正＋回帰テスト）**
   - **目的**: 監査で発覚した `configs/phase6.yaml:20-32` の層リスト誤り（12 層→採用済み 14 層）と、`compressed_kv_cache.py:339,346` の `Phase5ReuseBackend` 併用時バグ（非キャッシュ・キャッシュ両経路）を修正し、`phase6_eval.py` にアーム別逐次保存を追加する。
   - **検証**: `tests/test_phase6_kv_opt.py` に (a) `configs/phase6.yaml` と `runs/phase5_reuse/summary_3seeds.json` の 14 層完全一致テスト、(b) `CompressedKV` / `QuantizedKV` / `SharedKV` × `Phase5ReuseBackend` の Prefill＋Decode 統合テストを追加し、全合格後に MI300X で `6b` / `6a` のゼロショット基準計測を完走させる。

### Wave 1: ランタイム最適化・真の Sparse 実行（候補 B1 → K → A2 → A1、数値等価・学習 0）

3. **Step 1a（B1-1: Dense Boolean Mask 排除＆GPU-CPU 同期ゼロ化）**
   - **変更**: `qwen3.py` / `hybrid.py` の `attention_mask=None` 時の `[B,Tq,Tk]` 全 1 生成を廃止しチャンク内オンデマンド生成へ変更。ホットパス（`selector.py`, `sparse_attention.py`, `hierarchical_indexer.py`, `phase5_reuse.py`, `candidate_cache.py`）の `.item()` / `torch.equal()` を除去（契約検証は `strict_validation=True` デバッグモードへ opt-in 分離）。
   - **合否基準**: 既存参照実装との bit-exact / 規定トレランス一致（全 166 テスト合格）＋MI300X E2E Decode/Prefill レイテンシおよび Peak VRAM の実測改善。

4. **Step 1b（B1-2: Preallocated `IndexerKVCache`＋Compact Slot Indices 直結＋Top-K/C 統合）**
   - **変更**: `IndexerKVCache` の毎ステップ `torch.cat` を事前確保バッファへ置換。`extract_unique_slot_indices` の全 `Tk` ランク/topk を廃止し、選択済みブロック ID（`<= K/r` 個）から直接 `[B, Tq, K]` スロット配列を展開。リーダー層の 2 回 Top-K を 1 回の Top-C＋上位 K 抽出へ統合。
   - **合否基準**: 参照実装と数値一致＋モデル全体 Decode 時間の実測短縮。

5. **Step 1c（K-1: Prefill=Flash SDPA / Decode=Triton Sparse ハイブリッド経路＋BF16 Indexer 推論検証）**
   - **変更**: Opt-in で Prefill は最適化 Dense SDPA（＋Indexer キャッシュ一括構築）、Decode は Triton Sparse（＋split-K）を使うハイブリッド実行経路を追加。独立アブレーションとして Indexer の推論時 BF16 保持（`J3` 最小版: 帯域・Indexer KV 半減）の品質差（`ΔNLL <= 0.001`, Passkey 無劣化）を検証。
   - **合否基準**: Dense 極限一致・因果性・Prefill/Decode 一致合格、長文（8K/16K/32K）のモデル全体 Decode で Dense SDPA 比 **`>= 1.2x`** 達成を確認。

6. **Step 1d（A1: StaticCache 対応＋Decode HIP/CUDA Graph 固定形状経路）**
   - **変更**: Adapter の位置追跡・`IndexerKVCache`・`CandidateCache` を固定長バッファ化し、Decode ステップを CUDA/HIP Graph キャプチャ可能にする（A1 の単体 `124–150x` ポテンシャルをモデル全体へ展開）。
   - **合否基準**: DynamicCache 経路との数値一致＋モデル全体 TPOT（Decode tokens/sec）の実測大幅改善。

### Wave 2: 学習基盤復旧・新ホスト移植完成・長文検索特化（候補 D1 → R2 → C1/C2 → D3）

7. **Step 2a（D1: 厳密再開・チェックポイント SHA 検証）**
   - **変更**: `distillation.py`, `hierarchical_distillation.py`, `recall_distillation.py` に `trainer_state.pt`（optimizer, scheduler, RNG, data cursor, exact step/tokens）の保存・復元と、ロード時 SHA-256 検証・manifest 記録を追加。単体テストで「途中で中断→再開」と「連続実行」の数値一致を検証。

8. **Step 2b（R2 & C1/C2: 新ホスト独立 QSA 学習＋選択的層共有の動的検証 — Gate 7 移植性完成）**
   - **対象**: `Qwen3.5-0.8B-Base`, `LFM3-1.7B-Base`（承認予算内で `Qwen3.5-9B-Base` へ拡張）。
   - **手順**: `configs/phase3_{qwen35,lfm3}.yaml` で独立 `r=4` QSA Indexer を蒸留（1M screen → 5M 3 seeds）→ 凍結 dev 2K/4K/8K 品質測定 → 合格後に `configs/phase4_{qwen35,lfm3}_selective.yaml`（`follower_to_leader`）の動的比較（独立 QSA vs 一律 `g=2` vs 選択的共有グラフ）と Phase 5 再利用検証を実施。
   - **合否基準**: 2 系統以上のホストで因果性・キャッシュ一致・既存品質基準（`ΔNLL <= 0.03`, `ΔEM >= -2pp`）を達成し、**Gate 7 移植性要件を満たす**。

9. **Step 2c（D3/D4: G2 長文検索特化蒸留 Arm A–F アブレーション）**
   - **前提**: Step 0a の `diag_16k_budget.py` 診断結果に基づき、予算要因と検索器要因を切り分けた上で実施。
   - **手順**: `recall_distillation.py` + `eval_g2_ablation.py` で同一親 checkpoint・同一追加トークン数・同一データ順にて Arm A（無追加）〜 Arm F（+Answer Mass +Decoy Margin +Restricted KL）を 1 変数ずつ比較（seed 42 screen → 採用候補 3 seeds）。`configs/recall_distill.yaml` へ JA データも明示登録し、一般文 NLL 退行がないことを同時検証。

### Wave 3: Phase 6 本格実現（候補 E1/E2 実置換 → KIVI 型 6c → E3 On-demand 復元）

10. **Step 3a（E2-KIVI & 実キャッシュ置換）**
    - **変更**: `qwen3.py` / `hybrid.py` に HF `DynamicCache` を置換する opt-in 圧縮キャッシュインターフェースを導入し（二重保持解消）、**KIVI 型 per-channel Key + per-token Value 量子化（INT8 / INT4 + recent window + sink 高精度保持）**および **K/V 独立共有（E1: K-only vs V-only vs KV）**を独立アブレーション。
    - **合否基準**: Gate 6（実測 `kv_bytes_per_token` **および** 実測 Peak VRAM 削減＋Dense/Phase 5 比品質基準同時達成）。

11. **Step 3b（E3: On-demand Decompression & Fused Dequant-Sparse Attention）**
    - **変更**: Indexer が選択した `K` 個の物理スロットのみ量子化/圧縮 KV から復元する経路（可能なら Triton Sparse Attention カーネル内でレジスタ上逆量子化を融合）を実装。
    - **合否基準**: 参照復元実装との数値一致＋実測 VRAM 削減＋Decode 帯域起因のさらなる高速化。

### Wave 4（Phase 8–9 — Gate 7 達成後・ユーザー個別承認後に着手）

12. **Phase 8（高度適応・超長文・軽量化）**: 各 1 機構ずつ独立検証
    - **F（Adaptive Top-K）** → **G（Adaptive C）** → F+G 統合（校正済み Entropy/Margin + 必須 Sink/Local 保証）
    - **I（Decode Temporal Reuse / 因果的 Prefill Query-block Sharing）**
    - **J（J1 Low-rank / J2 Pool-before-Projection 再学習 / J3 INT8 Indexer）**
    - **H（コンテキスト方向 Super-block 多段階 Indexer）** ※ 32K–64K+ 長文評価承認後
    - **L（Head / GQA Group 別選択）** ※ 同一実 KV 読み込み量比較
    - **E4（Paged / Hot-Cold / CPU Offload）** ※ 転送時間込み評価
13. **Phase 9（量子化モデル・外部推論エンジン移植）**:
    - **M1**: QAT/PTQ 4 条件比較（BF16/Quant × Dense/HHSA）および Gemma 4 26B A4B 調査・Adapter 実装（要公式 config 確認・大容量取得承認）
    - **M2 / N**: GGUF（元モデル＋分離 Indexer 重み形式）・vLLM・SGLang 統合および Continuous Batching / Prefix Cache 等のサービング最適化
14. **最終確認（Sealed Test）**: Dev で全構成確定後、承認を得て `data/eval_corpus_v1/test.jsonl` による**単回最終評価**を実施。

---

## 9. テスト拡張計画（指示 §8.2 / `AGENTS.md` §14 監査結果）

現行 20 ファイル（166 テスト）に対するギャップと追加計画：

| テスト項目（指示 §8.2） | 現状 | 不足・追加計画 |
|---|---|---|
| Unit / Numerical Equivalence / Dense Limit / Causality / Edge Cases | **充実**（Core, BlockIndexer, Hierarchical, Phase 5, Triton, Recall-grid, G2） | KIVI 型 6c、Compact Slot 直結、BF16 Indexer、F/G/H/I 導入時に各数値一致・因果テストを追加。 |
| Prefill / Decode / Cache Lifetime / Request Isolation | Phase 0–5・Hybrid は充実。**Phase 6 が脆弱** | `test_phase6_kv_opt.py` の圧縮 Prefill/Decode テストが圧縮非活性ステップを検証していた欠陥を修正し、圧縮活性ステップ＋`Phase5ReuseBackend` 連携＋並列リクエスト隔離テストを追加。 |
| Padding / Packed Sequence | Core/Hierarchical はテスト済み。**Hybrid Adapter と Phase 6 は未テスト** | `compressed_kv_cache.py:100-114` の非連続位置サイレント無効化を明示フラグ化し、padding/packed テストを追加。 |
| StaticCache / Graph Capture | **0 件（未対応）** | Wave 1 Step 1d で StaticCache 契約・Graph vs Eager ビット/トレランス一致テストを追加。 |
| 厳密再開（Resume Equivalence） | **0 件** | Wave 2 Step 2a で「中断→再開 == 連続学習」の数値一致・SHA-256 検証テストを追加。 |
| Performance / Peak Memory Regression | **0 件** | Wave 0 Step 0a の MI300X 基準値確定後、非退行ベンチマークチェック（GPU 環境専用マーク）を整備。 |
| Config / Baseline Integrity | **0 件**（C-1 を見逃した原因） | `configs/phase6.yaml` の Phase 5 基準層が `runs/phase5_reuse/summary_3seeds.json` と完全一致することを検証するテストを追加。 |

---

## 10. 承認済み範囲で直ちに実行する次の最小タスク

指示 §10（「監査・計画作成後は、承認済みの範囲で次の最小タスクを実行する」）および §5（「新規最適化を実装する前に、現在の処理時間を分解する」）に従い、現在稼働中の MI300X（ROCm 10.2）上で **Wave 0 Step 0a** を直ちに実行する。

- **タスク名**: Wave 0 Step 0a — 現行 HHSA 基準 End-to-End 速度・VRAM 計測（`e2e_benchmark.py`）および `Qwen3-0.6B` 16K 予算診断（`diag_16k_budget.py`）
- **対象コード変更**: なし（既存検証済みスクリプトのみ実行。既存合格構成への影響ゼロ）
- **比較対照**:
  1. `e2e_benchmark.py`: `Qwen/Qwen3-0.6B-Base`（`da87bfb6...`）, `N=2048/4096/8192/16384`, `gen=128`, `warmup=5, repeats=20` — `dense_sdpa` vs `hhsa_dense_mask` vs `hhsa_triton`（`mode=phase5`, `p4b_c1_g4_s1_8k_s42/indexer.pt`）
  2. `diag_16k_budget.py`: `Qwen/Qwen3-0.6B-Base`, `N=16384`（11 文書）, `K=256, 512, 1024, 2048` — Dense vs Oracle vs Phase 3 QSA vs Phase 4b GAD
- **成果物**: `runs/phase7_mi300x/e2e_bench_qwen3_06b_p5_s42.json`, `runs/phase7_mi300x/qwen3_16k_budget_diag_s42.json`（ローカル回収後 `STATUS.md` に記録）
- **次点タスク（Step 0b）**: 結果に基づき `configs/phase6.yaml` の基準層不整合（C-1）と `compressed_kv_cache.py` バグを修正し、段階別プロファイラ（§5.1）を追加する。

---

## 11. 2026-12-06 実施完了サマリ（Wave 0〜3・Gate 6 / Gate 7 全達成記録）

§1〜§10 の監査計画に基づき、既存 `AGENTS.md`・`r=4` 固定・Phase 0〜5 合格構成・凍結 `test.jsonl` 未使用・失敗記録保全を厳守しつつ Wave 0〜3 を完了し、MI300X (ROCm 10.2) 実機で **Gate 6 および Gate 7 の全中核基準を達成**した。

| Wave / 項目 | コミット | 結果・実測エビデンス | 判定 |
|---|---|---|---|
| **Wave 0**（基準 E2E・§5.1 プロファイル・`6b/6a` 欠陥修正・16K 診断） | `6025b3e..2fb5c71` | `configs/phase6.yaml` 14 層修正、`compressed_kv_cache.py` 修正、2 件のサイレントフォールバック修正、`6b/6a` 全 5 アーム不合格記録保存、16K `block_oracle_r4` `14/15` 確認。 | **完了** |
| **Wave 1 Step 1a–1e**（B1/A2/K-1/J3-BF16/融合 Triton Indexer） | `b37b643`, `8547994`, `61fe34d` | `Qwen3-0.6B` 無計測 2K–32K E2E（`repeats=20, gen=128`）で **`N=32768`: Decode `57.77 → 34.72 ms/t` (`1.66x`), E2E `7,914.7 → 5,022.9 ms` (`1.58x`)**。2K→32K 増分 `0.39 ms/t`。GPU テスト `239 passed, 0 skipped`。 | **Gate 7 速度合格** |
| **Wave 2 Step 2a/2b**（D1 厳密再開・2 系統＋第 3 ホスト移植） | `5f98466`, `8e91f5a`, `beac448`, `8547994` | `Qwen3.5-0.8B`（GDN 混在, `11:7,19:15,23:15`）全 4 モード 2K–8K 合格（`ΔNLL <= +0.01252`, **`15/15`, `ΔEM=0.00 pp`**）。第 3 ホスト `LFM3-1.7B` で 2K 全合格・8K で `H2`（`hierarchical +0.01957 / 14/15` > `fixed-reuse +0.03279 / 12/15`）を実証。 | **Gate 7 移植性合格 (`H3`)** |
| **Wave 2 Step 2c**（G2 長文検索特化蒸留 Arms A–F ＋ 6 アーム品質パリティ） | `48f4bf1`, `cea0900` | `arm_D_mix_answer`（+Answer Mass）が一般 NLL 無劣化で 16K Passkey `10/15 → 12/15 (+13.3 pp)`・Evidence Recall `0.2222 → 0.2625 (+18.1%)` 改善。`arm_E` が偽レコード捕捉率を `0.1773 → 0.1637` へ抑制。`W2.3` 6 アーム統制検証で `p5_fast_fp32` 数値一致・K-1 ハイブリッド 16K `14/15 (93.3%)` を確認。 | **完了・知見確定** |
| **Wave 3 Step 3a/3b**（E2-KIVI・実 KV 置換・E3+A1 Fused Triton KIVI） | `1bcba3a`, `3b16d5a`, `0f2e530`, `b0f69ac`, `6ca70e9`, `4feb866`, `f84c665`, `f0d05d4` | `W3.1`: `K8V8/K8V4/K4V4` 全 3 構成が 2K–8K 品質合格（`15/15`, `ΔP5 <= +0.00065`；`E1` V-only は不合格記録保持）。`W3.3`: 単体 `6.29x` 融合カーネル（GPU テスト `108 passed, 0 failed`）により 32K で **`K4V4`: `1.39x` Decode (`41.69 ms/t`) + `1.31x` E2E + `-42.6%` 実 Peak VRAM (`5.422 → 3.114 GiB`, `3.50x` KV)**、**`K8V4`: `1.38x` Decode + `1.31x` E2E + `-34.6%` 実 Peak VRAM (`3.547 GiB`, `2.44x` KV)** を同時達成。 | **Gate 6 合格＋同時高速化実証** |
| **最終単回 `test.jsonl` 評価 (`[T1]–[T4]`)** | `runs/phase7_final_test/` | 凍結 `test.jsonl`（SHA `f042cae3...0bb3b`）で全 3 系統ホストを一括最終検証: **`[T1]` `Qwen3-0.6B` 全 5 疎アーム `quality_parity=True`, 全長 `15/15`**（`p5_fast_bf16` 8K `+0.01878`, `hybrid_bf16` `0.00000`）、**`[T2]` Phase 6 KIVI `K8V8/K8V4/K4V4` 全 3 構成 `gate6_passed=True`, 全長 `15/15`**（8K `Δdense=+0.01257..+0.01330, ΔP5=-0.00018..+0.00055`）、**`[T3]` `Qwen3.5-0.8B` (GDN) 全適格文書 全 4 モード 2K/4K/8K 完全合格（8K `+0.00928..+0.01095`, `15/15`）**、**`[T4]` `LFM3-1.7B` 全適格文書 2K/4K 階層 `15/15` 合格＋`H2` 実証**。新規学習済み重み 10 本（`700.18 MiB`）と全ログ回収済み。 | **Phase 0〜7 完結** |

### 次期マスター計画への継承（Phase 8A–11：[`docs/hhsa_phase8_11_roadmap.md`](hhsa_phase8_11_roadmap.md)）
- MI300X 上で先行実施された Phase 8 初期ログ・`Qwen3.5-9B` 5M 蒸留/dev 評価 JSON・リモートスナップショットは `2fb9fd9`（[`runs/phase8_mi300x/`](../runs/phase8_mi300x)）として保全済み（未コミットの `static_decode_graph.py` / `gad_recall_distillation.py` / `.pt` バイナリおよび `Qwen3_5Config.vocab_size` 互換修正は **Phase 8A** で監査・統合する）。
- 2026-12-10 改訂により、研究の最終成果物を **主目標 A：`Gemma 4 12B QAT HHSA`（256K・Unified マルチモーダル［Text/Image/Video/Audio］・実低ビット推論）** および **主目標 B：`Gemma 4 26B A4B QAT HHSA`（256K・Text/Image/Video＋MoE・実低ビット推論）** の 2 モデル完成（＋完成後の **Phase 11：384K/512K Context Extrapolation**）へ拡張し、候補 A〜N を **Phase 8A〜8E / Phase 9 / Phase 10A〜10C / Phase 11** へ再構成した。詳細は **[`docs/hhsa_phase8_11_roadmap.md`](hhsa_phase8_11_roadmap.md)** を参照。
