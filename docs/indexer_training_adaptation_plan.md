# HHSA Indexer 学習適応計画（QSA 先行レシピの適用設計）

- 作成日: 2026-11-30
- 状態: 計画（未実装）。GPU 環境の再確保とユーザー承認が実行の前提
- 前提文書: [docs/qsa_long_context_distillation.md](qsa_long_context_distillation.md)（QSA 先行実装の固定 revision 付き調査）、[docs/hybrid_sharing_schedule_analysis.md](hybrid_sharing_schedule_analysis.md)
- スコープ: HHSA の Indexer 学習に QSA 先行レシピをどう適応するか。先行実装の完全再現ではない

## 0. 喪失と復旧の前提（2026-11-30 確定事実）

- **Phase 2/3 の学習済み Indexer 重みは全喪失**。原因: `.gitignore` が `*.pt` をグローバル除外しており（`git check-ignore` で `.gitignore:14` ヒットを確認）、重みは git 管理外。`git ls-files` / `git log --all` でも `.pt` は一度も履歴に存在しないことを検証済み（git からの回復は不可能）
- 重みの実体は XPU マシンの K: ドライブ（現在未接続）にあったはず。**K: ドライブまたは XPU マシン本体が利用可能になれば、再学習なしで回収できる可能性が高い**。GPU 環境の選択肢に XPU マシン本体が残るなら、再学習より先にドライブ接続を確認する価値がある
- K: から回収できない場合は再学習が必須。train コーパスは SHA 完全一致で復元済み（`e1d0b416…`）なので学習データは揃っている
- 教訓（後述 §6）: checkpoint の永続化方針を学習再開前に修正する

## 1. 先行レシピの要点（報告値、出典は前提文書）

先行実装（qsa-indexer-forge、Qwen3.8-27B へのコミュニティ後付け）の関連部分:

- Indexer: Q heads=4, KV heads=1, d=128, RoPE dim=64, r=4, K=2048（過去 512 ブロック+現在ブロックの予算慣行）
- スコア: head 別内積 → ReLU → 合計、1/√128 scale、Q/K zero-centered RMSNorm、K pool 前後 norm、mean pooling、ブロック先頭 partial RoPE
- 教師: Dense softmax head 和 → block max → 因果的有効ブロック内 L1 正規化
- データ段階: v1 text（FineWeb-Edu、16K、~9.8M 公称 tokens）→ v2 300b（合成検索 240 + FineWeb 60、lr 5e-5、全ブロック KL+Answer Mass+Decoy Margin、λ=.3 μ=.1 margin=2）→ v2 mix64k（PG-19 背景 64K、選択内 KL、λ=.3 μ=.3）
- 効果（報告値）: 128K rg-V で v1=169 → 300b=191 → 64k v2=215 vs Dense=227。一般文 PPL・他長さは未評価

## 2. HHSA との設計差分（アーキテクチャは変更しない）

| 項目 | 先行 | HHSA 現状 | 扱い |
|---|---|---|---|
| score 集約 | ReLU 合計 | ReLU 合計（`score_from_qk` で確認） | 一致 |
| スコア scale | 1/√128 固定 | `self.scaling`（設定由来） | 同等、確認のみ |
| 重み付き集約 | なし | 任意（`use_head_weights`、Softplus 正） | HHSA 側の追加として維持 |
| 教師プール | block max | sum / max 選択可（Phase 3 は sum 採用） | **max 教師を独立アブレーション**で比較 |
| 予算慣行 | 過去 512 ブロック+現在ブロック | 厳密 K（必須参照分込み） | HHSA の厳密 K を維持（因果正しさの不変条件） |
| RoPE | ブロック先頭 partial | `block_rope_position` 設定あり | 現状維持 |
| norm | pool 前後 | `pre_pool_k_norm` 設定あり（Phase 3 は true） | 現状維持 |

アーキテクチャ差は意図的な設計であり、先行への一致を目的に変更しない。違いはアブレーションの軸として扱う。

## 3. データ戦略

### 3.1 既存資産

- train コーパス v1（復元済み）: 977 文書 / 7.52M tokens（en/ja/code 均衡）。文書単位で eval と完全分離済み（除外ハッシュ 200 件で検証）
- eval コーパス v1（復元済み）: dev/test 各 100、**test は未使用のまま**

### 3.2 段階的データ構成

1. **Stage A（一般蒸留）**: 既存 train コーパスのみ。これは失われた Phase 2/3 と同じ条件であり、まず baseline を復元する意味でも最初に行う
2. **Stage B（検索特化混合）**: train コーパス文書を背景とする合成検索課題を生成し混合。**eval/dev/test 文書は絶対に背景に使わない**（train コーパスは既に分離済みなので混入手順を間違えなければ追加の分離管理は不要）
3. 合成生成器は前提文書 §3.1 の契約（8 種類、hard negative、span 契約、sample メタデータ完全記録）に従い新規実装。先行の 80:20 比率は比較候補であり既定値にしない

### 3.3 長さの階段

- 学習長: 2K → 4K → 8K（既存 Phase 2/3 と同じ階段で再現性を確保）→ 16K（検索特化の本番、予算承認後）
- 先行の 64K は 27B/A100 の報告であり、HHSA のホスト規模への外挿はしない。16K を初期上限とする

## 4. 学習順序（復旧 + 検証の一本化）

| 段階 | 内容 | 目的 | 前提 |
|---|---|---|---|
| R1 | Qwen3-0.6B で Phase 2/3 構成を再学習（seed 42 のみ、1M tokens） | 失われた baseline の復元 + ハーネス動作確認。評価は既存の記録値（p2_r1/p3_r4 の train curve）と比較可能 | GPU 環境 |
| R2 | Qwen3.5-0.8B/LFM3 の独立 Indexer 学習（ハーネス一般化後） | 新ホストの品質評価用 checkpoint 取得（現状最大の欠損） | **G1 実装** |
| R3 | 検索特化 ablation（アーム A–E、前提文書 §4.3） | retrieval 劣化の原因切り分け | G2 実装 |
| R4 | 階層共有学習（hierarchical_distillation）+ selective schedule | Phase 4/5 の新ホスト展開 | R2 合格後 |

各段階は 3 seeds（42/43/44）、学習量は 1M → 5M → 必要時 20M tokens の既存階段を踏む。

## 5. 損失設計（アブレーション軸）

既存: KL のみ（全ブロック、sum/max 教師選択可）。追加候補（前提文書 §3.2 の定義をそのまま採用）:

- `L = L_KL + λ L_answer + μ L_margin`、先行起点値 λ=.3, μ=.1, margin=2, lr 5e-5（16K 段階。それより短い段階では従来通り lr 1e-3/3e-4 から）
- 比較アーム: A=学習なし、B=一般 KL 継続、C=合成混合 KL のみ、D=C+Answer Mass、E=D+Margin
- restrict_kl（選択内 KL）は独立変数。先頭 token vs 全記録ラベルも独立変数。**複数を同時に変えない**

## 6. 実装ギャップ（学習前に必須の修正）

### G1. 蒸留ハーネスのホスト一般化【必須・最優先】

`run_distillation` / `run_hierarchical_distillation` は `Qwen3Adapter` と HF 標準ロードにハードコードされている（distillation.py L503 付近）。Qwen3.5/LFM3/9B では学習不可。必要な変更:

- Adapter を `HOSTS` レジストリ（phase7_portability.py）から解決する引数化。`AutoModelForImageTextToText` vs `AutoModelForCausalLM`/`remote_code` の分岐も HOSTS 由来に
- hidden_states の供給経路、full-attention 層 ID、cache キーワード（`cache` vs `past_key_values`）は Adapter 契約で既に抽象化済みのはずなので、その契約に乗る
- 非 full-attention 層（GDN/conv）は変更しない

### G2. 合成検索データ生成器 + Answer/Margin 損失【生成器は実装済み、損失は未実装】

**2026-11-30 進展**: 生成器側は recall-grid 移植で実装済み（`src/hhsa/recall_grid/`、コミット `2519d6b`–`1a11c64`）。8 種課題・正解/偽レコードの文字 span ラベル・solver 検証・Train/E/V/F1/F2 決定的分割を備え、42 CPU テスト合格。評価ハーネス `src/hhsa/eval/hybrid_recall.py` が backend ladder（Dense/Oracle/学習済み/階層/reuse）でペア EM・miss 分類・evidence-block recall を測定する。Answer Mass / Decoy Margin 損失と `training/recall_distillation.py` は未実装のまま。既存経路は壊さず opt-in。学習側は生成済みデータセットの item ごと evidence/decoy 文字 span をそのまま使える（`hhsa.recall_grid.tokenize` でホスト tokenizer の r=4 ブロックに変換。学習ラベルと評価ラベルは同一形式）。**


### G3. checkpoint 永続化方針の修正【2026-11-30 一部実施済み】

喪失の直接原因。実施済み/残件:

1. **実施済み**: `.gitignore` に `!runs/**/indexer.pt` / `!runs/**/indexer_best.pt` の例外を追加（`git check-ignore` で動作確認済み）。indexer checkpoint は Phase 3 で 18,472,048 params × FP32 ≈ 74MB と bounded であり、9B ホストでも同程度の桁。今後の学習 run は重みごと commit 可能になり、instance/drive 喪失で重みだけが消える事故は再発しない。モデル本体の重み（.safetensors）と他の `.pt`（合成 smoke 等）は除外のまま
2. **残件1**: train manifest の `artifact_paths` に checkpoint が記録されない既存ハーネスの欠陥を修正し、SHA256 を併記する（run 完了時検証）。これは小さなコード修正
3. **残件2**: git は保険であり本来のバックアップではない。永続ストレージへの同期を学習手順に組み込み、同期完了を run record に記録する。optimizer/RNG/data cursor の保存は先行でも未達であり、HHSA では保存する方向（前提文書 §3.3）

### G4. diagnostics 任意ペア測定【2026-11-30 実装済み、GPU 検証待ち】

`26d09c2` で実装: `hybrid_group_diagnostics.py` に反復可能な `--pair 10:14` フラグ。ペアはホスト全域層に対して検証され、同一捕捉テンソル上で測定されるため GPU コスト増なし。`config.extra_pairs` に記録。[docs/hybrid_sharing_schedule_analysis.md](hybrid_sharing_schedule_analysis.md) §4 の測定リスト消化に使用。


## 7. GPU 再開時の実行順序（確定版）

0. **K: ドライブ/XPU マシン本体の接続確認** — 成功すれば R1 の再学習は不要になり、R2 以降に直接進める
1. 環境照合（コード SHA マニフェスト `runs/phase7_portability/code_manifest/local_src_sha256.txt`）
2. モデル重み取得（Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B, 9B は承認済み）
3. G1 実装 + 単体テスト + Qwen3-0.6B での smoke
4. R1（復元学習、seed 42、1M）で train curve が既存記録と整合するか検証
5. R2 新ホスト学習 → 独立 Indexer の品質評価（hybrid_quality、凍結 dev）
6. 評価が立ってから階層共有の動的比較（設計分析書の提案 A/B、測定リスト消化）
7. R3 検索特化（予算承認後）

## 8. 明示的な非目標

- QSA の完全再現、27B 規模の学習、64K 学習の自動開始
- HHSA アーキテクチャの先行への一致（r=4 固定、厳密 K、sum 教師は維持）
- test split の使用、Phase 6（KV 最適化）の開始
- 先行レシピの数値目標の転用（ホスト規模が違うため）
