# L23 Follower Re-ranking & L27 局所 Oracle 介入 診断設計書（Phase 8C）

## 1. 背景と目的

128K 4 冊評価（Section 4.17）により、**L7 限定 Zero-Shot 相対距離クランプ（`clamp8k`）＋L11 Follower Re-ranking** を導入した結果、L7・L11 の AMR / Recall は中位層水準（`L7 0.5505` / `L11 0.5547` at K2048）まで回復し、K2048 の 4 冊平均 ΔNLL は過去最良の **`+0.0735`**（`-27.9%`）を更新した。

一方で、高誤差書籍である **`002`（K2048 `+0.2153` / K4096 `+0.1841`）** および **`004`（`+0.1143` / `+0.0654`）** では ΔNLL が残存しており、全 8 層の対 Oracle AMR ギャップは深層の **`L27`（Leader, gap `0.2322` / `0.2796`）** と **`L23`（L15 の Follower, gap `0.2176` / `0.2229`, 特に `002` で AMR `0.2658`）** へ完全に移行している。

本設計では、追加蒸留へ進む前に `arm3_stage0` を用いて以下を定量分離する：
1. **L23（Follower of L15）**: `L15` 共有のまま vs **L15 Candidate Pool (`C_15`) 内の学習済み L23 Indexer 再選択** vs **同プール内 Oracle 再選択** を比較し、L23 の共有誤差・再選択誤差・L15 プール被覆上限を切り分ける。
2. **L27（Leader, Follower=`L31`）**: **Candidate Pool Oracle（`C_27_oracle`＋L27 学習済み Indexer 最終選択）** と **Final Selection Oracle（`C_27_learned` 内 Oracle Top-K）** と **Full Oracle（全ブロック Oracle Top-K）** を分離し、L27 のボトルネックが候補プール不足か最終選択誤差かを特定する。
3. **非加法的相互作用（L23 × L27）**: L23 単独、L27 単独、両者併用の改善量を比較し、$\Delta_{\text{int}} = \Delta(\text{L23}+\text{L27}) - [\Delta(\text{L23}) + \Delta(\text{L27})]$ を評価する。
4. **指標の厳密分離**: K4096 `001` で観測された「偶然の負バイアスによる見かけの ΔNLL 変動」を排除するため、**符号付き Paired ΔNLL**・**トークン別 NLL 差分（`002` Tok#9 等の外れ値含む）**・**Dense 出力分布への忠実度（`mean |NLL - Dense|`, `PosErr`, 厳密 Logit `KL(p_dense || p_sparse)`, Top-1 一致率）** を区別して記録する。

## 2. 既存 Re-ranking カーネルの汎用再利用（重複実装なし）

既存の `StaticFusedSparseBackend`・`StaticCandidateBuffer`・`StaticIndexerKVCache`・`fused_follower_rerank_select_expand`（`triton_fused_selection.py`）は任意の `rerank_followers: Sequence[int]` に対して完全に汎用化されているため、**L23 専用のカーネルやバッファの重複実装は一切行わない**。

- **L23 学習済み Re-ranking**: `StaticFusedSparseBackend(..., rerank_followers=(11, 23))` をそのまま指定するだけで、L23 の Indexer Key Cache が自動確保され、Decode 時は `L15` の `pool_slots_buf(15)` に対して既存の `fused_follower_rerank_select_expand` がそのまま実行される。
- **L27 Candidate Pool Oracle＋学習済み Indexer 再選択**: L27 の真のブロック注意質量 `block_mass` から Oracle Top-C プール `C_27_oracle` を構成し、そのプールに対する最終 Top-K 選択にも同一の **`fused_follower_rerank_select_expand`** を再利用する。
- **L23 追加オーバーヘッド見積もり（$L=131,072$, BF16）**:
  - 追加 Indexer Key Cache: **`+8,388,864 bytes`（`+8.0002 MiB`）**（`48.0022 → 56.0024 MiB` at K2048 w/ L7 clamp8k; `40.0020 → 48.0022 MiB` at K4096 w/o clamp）
  - 追加 CandidateBuffer: `+24 KiB`（K2048）/ `+48 KiB`（K4096）
  - 想定 Decode レイテンシ増分: L11 micro-cost 実測値と同一構造のため **`~+0.17 ms/tok`**（K2048 `18.70 → ~18.87 ms/tok`, `+0.9%`；K4096 `21.50 → ~21.67 ms/tok`, `+0.8%`）。

## 3. 実験マトリクス

- **対象チェックポイント**: `arm3_stage0_L8192`（暫定最良・保全済み）
- **対象書籍（優先 2 冊）**: `pg19_validation_002_03927e9d14`（`002`）、`pg19_validation_004_bc2797f46e`（`004`）、`L=131,072`、`nll_eval_tokens=32`、`amr_stride=8`。
- **予算別の基準構成（`base`）**:
  - **K2048 / C8192**: `L7 Clamp8K + L11 Re-ranking`（`leader_rel_dist_clamp={7: 8192}`, `rerank_followers=(11,)`）
  - **K4096 / C16384**: `Clamp なし + L11 Re-ranking`（`leader_rel_dist_clamp=None`, `rerank_followers=(11,)`）
- **各予算で比較する 8 アーム（＋Dense 基準 1 回/冊で厳密 Logit KL 算出）**:

| アーム名 | L23 動作 | L27 動作（L31 は L27 に追従） | 検証する仮説 |
| --- | --- | --- | --- |
| `base` | L15 共有 | 学習済み L27 Leader | 基準（厳密 Logit KL・L1 基準値取得） |
| `l23_rerank` | **L23 学習済み Indexer 再選択（`C_15` 内）** | 基準と同じ | L23 共有誤差の実用削減効果 |
| `l23_oracle_in_pool` | **L23 Oracle 再選択（`C_15` 内）** | 基準と同じ | `C_15` プール内上限 vs L23 再選択誤差 |
| `l27_pool_oracle` | 基準と同じ | **Oracle Top-C (`C_27_oracle`)＋L27 学習済み Indexer Top-K** | L27 Candidate Pool 欠損単独の寄与 |
| `l27_final_oracle` | 基準と同じ | **学習済み `C_27` 内 Oracle Top-K** | L27 Final Selection 誤差単独の寄与 |
| `l27_full_oracle` | 基準と同じ | **全ブロック Oracle Top-K** | L27 全体上限（Pool＋Final 合計） |
| `l23_rerank_l27_final_oracle` | L23 学習済み再選択（`C_15` 内） | 学習済み `C_27` 内 Oracle Top-K | 実用 L23＋L27 Final 改善の相互作用 |
| `l23_oracle_l27_full_oracle` | L23 Oracle 再選択（`C_15` 内） | 全ブロック Oracle Top-K | 両者併用の非加法的相互作用上限 |

## 4. 評価指標（混同防止のため 3 系統を分離出力）

1. **符号付き Paired ΔNLL**: 2 冊平均および書籍別（`002`, `004`）の `mean(NLL_arm - NLL_dense)` と対 `base` 差分。
2. **トークン別 NLL 差分**: 32 トークンごとの `NLL_arm - NLL_base` および `NLL_arm - NLL_dense`（中央値、改善/不変/悪化トークン数、上位改善・悪化トークン、`002` Tok#9 の個別推移）。
3. **Dense 出力への忠実度（Fidelity）**:
   - `mean |NLL_arm - NLL_dense|`（L1 誤差）
   - `PosErr = mean(max(0, NLL_arm - NLL_dense))`
   - **厳密 Logit `KL(p_dense || p_arm)`**（32 評価ステップの full-vocab softmax 分布間 KL）
   - **Top-1 予測一致率 vs Dense**
   - 層別 AMR / Candidate Recall / Final Selection Recall（全 8 層、特に `L23`, `L27`, `L31`）。

## 5. GPU 実行時間・Modal 費用見積もり（起動保留）

- **環境**: Modal `a100_80gb`（`\$0.000994 / sec` = `\$3.58 / hr`）、単一コンテナ内で `002`・`004` の 2 冊を共有 prefill（各冊 1 回）で評価。
- **内訳見積もり**:
  - モデルロード＋`arm3_stage0` ロード＋トークナイズ: `~6s`
  - Book 1 (`002`) 初回 prefill＋JIT: `~75s`（単一 IndexerBank のみ prefill）
  - Book 1 (`002`) `dense_bf16` (1)＋介入 16 アーム（K2048 8＋K4096 8、各 ~2.4s）: `~41s`
  - Book 2 (`004`) prefill (`~17s`)＋`dense_bf16`＋介入 16 アーム (`~41s`): `~58s`
  - **合計想定実行時間**: **`~180s`**（Function 想定費用 **`~\$0.179 USD`**、付随費 10% 込み想定 **`~\$0.197 USD`**）。
- **Modal ガード設定（`s3_diag_l23_l27_128k`）**:
  - `timeout_s: 270`（subprocess `210s`、`--max-wall-s 200`）
  - 上限時最大費用: Function **`\$0.268 USD`**（付随費込み **`~\$0.295 USD`**）
  - 累積予算への影響: 現在推定 `~\$17.97 USD` ＋ 想定 `~\$0.20 USD` = **`~\$18.17 USD <= \$18.50 USD`（累積上限内）**。
