# Phase 8B 残存 Gate 棚卸し・Phase 8C 並行開発実施計画（改訂版）

- 作成日: 2026-12-13
- 対象リポジトリ: `Rumia-Channel/HHSA`
- 予算制約: 累積上限 **`18.50 USD`** 維持（現行推定累積 **約 `18.40 USD`**、GPU 起動保留中）

## 1. ロードマップ認識の正式訂正（厳格基準）

1. **4K〜32K の蒸留実装完了と正式品質 Gate 通過の区別**:
   - 4K〜32K の学習パイプライン（厳密再開・SHA 検証・カリキュラム実行基盤）は実装済みだが、**16K および 32K の正式品質 Gate（`ΔNLL <= 0.03`, Passkey/Recall 非劣性）は未達・未検証の残存項目**として明確に区別・保持する。
2. **128K K4096 `ΔNLL +0.0268` の位置づけ**:
   - `arm3_stage0` + `No Clamp + L11+L23 Re-ranking` で得た 4 冊平均 `ΔNLL +0.0268` は **PG-19 `dev` 4 冊上の点推定値**であり、正式な品質非劣性達成（Paired Bootstrap 95% CI・多課題非劣性・Sealed Test 検証）とは扱わない。
3. **256K 本蒸留の前提 Gate**:
   - **Online LSE Streaming Dense / Query Row Sampling / Candidate-restricted Teacher の 3 方式比較（検索品質 × 実測学習コスト）**は、256K 本蒸留の開始前に必ず完了させる。
4. **Phase 8B / 8C の並行推進**:
   - Phase 8B の正式 Gate 完了を待たず、独立した **Phase 8C（INT8 Indexer・`D=512` Sparse Attention & Shared-Projection KV・2D Block-Sparse Prefill）**の設計・実装・CPU 単体テストを並行推進する。

## 2. 128K 局所最適化の凍結構成（`arm3_stage0`, `dev` 点推定）

| バジェット | 凍結暫定最良構成 | 4 冊 `dev` ΔNLL 点推定 | Dense L1 / Exact KL | CUDA Graph Decode |
| :--- | :--- | :--- | :--- | :--- |
| **K2048 / C8192** | `L7 Clamp8K + L11 Re-ranking` | `+0.0734` | `0.2415` / `0.0958` | `18.701 ms/tok` |
| **K4096 / C16384** | `No Clamp + L11+L23 Re-ranking` | `+0.0268` | `0.1961` / `0.0591` | `21.754 ms/tok` |

※ L27 Zero-Shot ハードクランプ（8K/16K）は `002` の全条件で E2E ΔNLL・L1 誤差が悪化したため正式棄却。

## 3. Phase 8B 残存必須 Gate 一覧

- **Gate 8B-L2/L3（未達・未検証）**: 16K・32K の正式品質 Gate（`ΔNLL <= 0.03`＋検索課題非劣性＋CI 確認）。
- **Gate 8B-Teacher（256K 本蒸留前に必須）**: Streaming Dense / Query Row Sampling / Candidate-restricted Teacher の 3 方式の品質×1 step 学習時間比較。
- **Gate 8B-Adaptive（Step 1 CPU 実装済み・GPU 評価待ち）**: モデル非依存の層別・長さ別 Adaptive `K/C`（`src/hhsa/core/layer_adaptive_budget.py`＋`StaticCandidateBuffer`/`StaticFusedSparseBackend` 統合）。
- **Gate 8B-MultiStage（Step 2 CPU 実装済み・GPU 評価待ち）**: 64K 以上向け Super-block → Micro-block 2 段検索＋Full-Scan Fallback（`src/hhsa/core/superblock_search.py`）。

## 4. CPU 先行実装・単体テスト完了状況（GPU 費用 $0）

| Step | トラック | 実装ファイル | 単体テスト |
| :--- | :--- | :--- | :--- |
| **Step 1** | Phase 8B Adaptive `K/C`（モデル非依存・CUDA Graph 固定形状） | `src/hhsa/core/layer_adaptive_budget.py`, `src/hhsa/cache/static_candidate_cache.py`, `src/hhsa/cache/hybrid_static_graph.py` | `tests/test_adaptive_kc_and_superblock.py` |
| **Step 2** | Phase 8B Super-block 2 段検索＋Full-Scan Fallback | `src/hhsa/core/superblock_search.py` | `tests/test_adaptive_kc_and_superblock.py` |
| **Step 3** | Phase 8C INT8 Indexer（PTQ / STE QAT / INT32 累積） | `src/hhsa/core/int8_indexer.py` | `tests/test_phase8c_int8_d512_prefill2d.py` |
| **Step 4** | Phase 8C `D=512` Sparse Decode & Gemma 4 `Shared-Projection KV` | `src/hhsa/kernels/d512_sparse_and_shared_kv.py` | `tests/test_phase8c_int8_d512_prefill2d.py` |
| **Step 5** | Phase 8C 2D Block-Sparse Prefill（双方向画像マスク＋Hybrid 切替） | `src/hhsa/kernels/block_sparse_prefill_2d.py` | `tests/test_phase8c_int8_d512_prefill2d.py` |


## 5. 2026-12-15 更新（Modal残高 $11.29 セッション）

- **Gate 8B-L2 (16K)**: **合格**（K2048/C8192 ΔNLL +0.014862, bootstrap 95% CI [-0.000382, 0.028040]; K4096/C16384 +0.004481, CI [-0.002601, 0.011634]; 9 dev books、Needle 15/15 両arm、retrieval drop 0 pp）。
- **Gate 8B-L3 (32K)**: **事前登録 strict CI 基準では不合格**（K2048 +0.015813, CI [-0.005311, 0.036020]; K4096 +0.014696, CI [-0.001005, 0.030831]。平均は 0.03 以下だが CI 上限が 0.03 超過）。AGENTS §13 の平均閾値は満たす。詳細: [phase8b_8c_completion_plan_20261215.md](phase8b_8c_completion_plan_20261215.md) §6.3。
- **16K/32K staged ablation**: 全arm + 動的Arm7 完走（4 books, eager timing）。Arm7 = Adaptive K/C + INT8 Exact + K8V4。Super-block / 2D Sparse Prefill は不採用。2D Sparse Prefill は 32K ΔNLL +0.1976 と大幅劣化。詳細: 同 §6.2。
- **Teacher 3方式比較**: 実装・CPU/CUDAテスト完了、Q/K capture smoke 成功。mode実行部の shape バグ修正済み・64K/128K 本実行は次セッション。詳細: 同 §6.4。
- **Phase 8C 契約**: `attention_k_eq_v=true` の `shared_proj_p` 二重 Norm/RoPE バグを修正、KIVI/複数Prefill/D512 Adapter decode を fail-safe 化。契約テスト8件合格。詳細: 同 §6.5。
- 既存の「Gate 8B-L2/L3（未達・未検証）」の記述は本更新で置き換える（L2合格、L3は上記の通り）。

- **2026-12-16 Gate 8B-L3 follow-up**: 事前登録 [phase8b_l3_followup_protocol_20261216.md](phase8b_l3_followup_protocol_20261216.md) に基づく K8192/C32768 の追加検証（run `p8b_formal_gate_l3_k8192_20261215T221126Z`）は ΔNLL **+0.003168**、bootstrap 95% CI **[-0.009540, 0.015952]**、Needle 15/15 で **strict 合格**。ただし TPOT 26.91ms/tok vs Dense 16.80ms/tok と高予算・低速。主要アーム K2048/K4096 の strict 不合格記録は変更しない。詳細: completion plan §6.10。
