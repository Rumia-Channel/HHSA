# 2026-12-22 Model-Agnostic Realignment Outcome 独立検証・追補評価

## 0. 対象と結論
- **対象**: `origin/master` = `5f69b8f444d241afb71279afb9533b6e0a71996d`（2026-12-22 取得）。提示された Outcome の主張と、コミットされたコード・テスト・成果物を突合した。
- **方法**: クリーンな検出ワークツリーで新規テストを独立実行し、旧回帰テストも再実行。コード参照箇所・CapabilityMatrix の実出力・256K 成果物 JSON を直接確認した。H100/有料 API は使用していない。
- **結論**: **戦略的な方向転換と CPU プロトタイプ群は有用だが、Outcome の『realignment complete / 30/30 pytest green / native mask preservation verified』は現物より強い。** 特に native multimodal mask は未統合かつ層別意味論が現行 Gemma 4 と一致しないため、次期 GPU 前に修正が必要。最終目標の実証証拠は今回も増えていない（GPU 実行ゼロは文書自身が正しく明記）。

## 1. 確認できた肯定的な事実
1. リモートコミットは実在し、22 ファイル +5,095/-44 行。歴史的コミット `b8834d1`・`cf1b7fc` は祖先として保持され、既存実験結果の削除・改変はない。
2. 新規 3 テストファイルを独立実行し **8 passed, 1 warning in 15.02s**。旧ローカル回帰 `test_stage_b_optimized.py` + `test_p0_runtime_optimization.py` も **24 passed in 9.42s** で回帰なし。
3. Tiny real `transformers 5.24.0` の Gemma E2B / 12B Unified テキスト入力 Dense 前進、Oracle K=S、Prefill/Decode、`attention_k_eq_v` の `K != V` 等は CPU で通っている。R25 までの GPU 結果や既存重みに変更はない。
4. `Lfm25MoEAdapter` は上流テストに登場しないが、監査側で installed `Lfm2MoeForCausalLM` の tiny model を生成してインストール・Dense 前進を独立確認し、native logits と `max_abs_diff = 0.0` だった。少なくとも tiny Dense 経路は動く。ただし real LFM2.5 重み・HHSA 経路・router hook は未検証。
5. MoE チェックサムは以前のサンプル方式から全パラメータバイトを SHA-256 に読む方式へ改善され、interior 1-element 変異検出テストもある。Lookahead 数値は `analytical_only_not_gpu_measured=True` と明示され、理論式として整合している。

## 2. 重大な不一致・未完了点
### 2.1 『30/30 regression and contract tests passing』は不正確
- STATUS/コミットメッセージの `30/30 pytest green`、docs 14/15 の `30/30 passed` に対し、新規 3 ファイルの実 pytest 収集・実行結果は **8 test items, 8 passed**。30 は内部アサーション数等かもしれないが、pytest のテスト件数ではない。
- 保存済み `1064 passed` ログは旧コミット `4b46bf5` のもので今回のコミットを含まない。現 HEAD で `tests/test_p0_runtime_audit_and_int8_kivi.py` を再実行すると **3 failed, 7 passed in 7.10s** の既知失敗がそのまま残る。`scipy` 不在で収集不能な 5 モジュールも未解消。全件回帰が green である証拠はない。

### 2.2 Native Gemma 4 multimodal mask の保全はまだ成立していない（最重要）
- 新規 [modality_boundary.py](../src/hhsa/core/modality_boundary.py) は **自身のテストからしか参照されていない**。Adapter の `allow_multimodal_inputs=True`、attention dispatcher、既存 runtime のいずれもこのモジュールを呼ばない。`allow_multimodal_inputs` を実際に有効化するテストはゼロ。Dense parity 試験は text `input_ids` のみで、pixel/audio/video を使った native 前進や processor 出力との照合はない。
- Transformers 5.24.0 の native `create_masks_for_vision_model`（`modeling_gemma4*.py`）は明示的に、**Global full-attention 層は causal only（双方向vision overlayなし）**、**local sliding-window 層のみ AND(sliding_window, OR(causal, blockwise vision))** と定義する。一方 `MultimodalSpanIndex.evaluate_mask_tile(bidirectional_vision=True)` は層種別・sliding window を引数に取らず、全レイヤー一様に `causal OR same_vision_span` を返す。
- native `get_block_sequence_ids_for_mask(mm_token_type_ids)` は contiguous な vision token（type 1/2）を一つの block run にまとめる。補助関数は手動 `vision_span_ids` で隣接画像を別 span にするため、『native の意味を厳密に維持』したことは未証明で、入力条件によっては native と異なる。
- 新規 test は自作 mask の期待ビットを自作規則に対して確認しているだけで、native mask との差分テストではない。よって `multimodal_mask_preservation CPU-Verified` は根拠不足。AGENTS §3.2 の最重要不変条件について、次の GPU 予算前に native 突合テストが必要。

### 2.3 Universal dispatch / calibrator / discovery は本線未接続のスタンドアロン試作
- `git grep` 上、`execute_universal_decode`, `select_universal_attention_route`, `calibrate_universal_policy`, `discover_architecture`, `compare_moe_routing`, `compute_moe_frozen_checksum` は **自身の定義・新規テスト・解析スクリプト以外から呼ばれていない**。モデルの通常 forward はこれらを使わない。
- dispatcher テストは route 名の文字列選択のみ。`execute_universal_decode` を実行するテストは無く、D=512 Triton 実装の CPU/GPU 数値・速度は未検証。`general_triton_kivi_ref` 等のラベルが実在カーネルで任意形状に動く証拠ではない。
- `calibrate_universal_policy` はテスト内の手作り `LayerCalibrationEvidence` 辞書だけが入力で、実モデルの校正曲線・実データに基づく選定結果はまだ存在しない。置換不変性テストはアルゴリズムの性質であり、選択された予算の品質・転移性を証明しない。
- `compute_moe_frozen_checksum` は `named_parameters()` のみで **buffers を含まない**。また名前部分一致 `gate` は通常の `gate_proj` も拾う。Target A テストの `_model_sha` は各パラメータ先頭 256 バイトのみの簡易ハッシュであり、『Frozen Backbone 全重み SHA-256 不変』と読める表現は過大。

### 2.4 CapabilityMatrix と dependency audit の自己評価が過大
- `architecture_discovery.py` は `int8_tc_indexer` と `block_sparse_attention` を既知ファミリの構造条件だけで `supported` にする。独立プローブでは tiny CPU Qwen3 で `multimodal_mask_preservation='supported'`、`int8_tc_indexer='supported'`、tiny Gemma4 E2B でも `int8_tc_indexer='supported'` が返った。これは実測保証ではなく静的契約ラベル。少なくとも `experimental/unverified` と区別すべき。
- 同じ Core モジュールは `known_families`, `qwen3`, `gemma4_unified`, `cuda_graph_decode` の model_type 条件分岐を含み、AGENTS の『Core にモデル名条件分岐を追加しない』に形式上反する。名前知識を discovery に移しただけとも読める。
- `model_dependency_audit.py` はパスと正規表現によるヒューリスティック分類であり、新規 Core の名前分岐は検出しない。『94 files model-agnostic』や『F blockers remediated』を定量的な保証として扱うべきではない（レポート自身も F を2件と計上したまま）。

### 2.5 提示された 256K 数値とコミット済み成果物の不一致
提示 Outcome の Target A `~33.7 GiB` / real Q4_0 `~15.6 GiB`、Target B `~63.5 GiB` / real Q4_0 `~24.9 GiB` は、コミット済み [cross_model_and_256k_feasibility.json](../runs/phase13_model_agnostic_realignment_20261221/cross_model_and_256k_feasibility.json) や doc15 の表に対応する値が見つからない。成果物の実際のシナリオ値（すべて `theoretical_only: True`）は下表の通り。

| Target | 仮定 | 成果物の Steady | 成果物の Peak (chunked) |
|---|---|---:|---:|
| A: Gemma4 12B | BF16 QAT-unquantized + SharedProj INT4 | 24.76 GiB | 37.26 GiB |
| A: Gemma4 12B | Real Q4_0 Backbone + SharedProj INT4 | 9.28 GiB | 21.78 GiB |
| B: Gemma4 26B A4B | BF16 QAT-unquantized + SharedProj INT4 | 50.99 GiB | 64.99 GiB |
| B: Gemma4 26B A4B | Real Q4_0 Backbone + SharedProj INT4 | 17.09 GiB | 31.09 GiB |

- 重み量は A BF16 `22.28 GiB`, real Q4_0 `6.8 GiB`; B BF16 `48.50 GiB`, real Q4_0 `14.6 GiB` と仮定。KV バイト計算は内部整合的だが、重み実測・allocator・chunk activation・Triton meta は未計測。実 Q4_0 推論はゼロ回。提示要約と正本のどちらかを速やかに訂正し、以後は一つの正本値に統一すべき。

## 3. 更新スコアカード
| 観点 | 評価 | 理由 |
|---|---|---|
| ミッション再整合・戦略 | A- | Qwen 単一モデル最適化から Gemma A/B へ軸を戻したのは正しい。GPU 未使用と限界も明記。 |
| プロトタイプ網羅性 | B- | 6 新規モジュールは設計として有益。Tiny Dense parity は実証。ただし本線未接続。 |
| Native multimodal 正しさ | D+ | 層別・sliding・native mask との一致未確認で、現実装は Global 層意味論と不整合。 |
| テスト・再現性 | C | 新規 8 件と旧 24 件は pass。件数表記は誤り、既知 3 failed と scipy 5 collection errors は残存。 |
| 256K/低ビット feasibility | C+ | 分析モデルとしては有用だがすべて理論値。Outcome の数値は正本と不一致。 |
| 最終成果物への実証到達度 | D（不変） | ゼロ GPU・実重みなし・実 Q4_0/256K/マルチモーダル/MoE 結果なし。 |

## 4. 推奨是正（次期 GPU 予算前に）
1. **主張と数値の訂正**: STATUS・docs14/15・コミット説明の `30/30` を実 pytest 8 件に直し、別途 pass した既存テストを混同しない。256K 要約を成果物 JSON の実値へ統一。
2. **Native mask を最初の P0 修正へ**: `MultimodalSpanIndex` に layer_type / sliding_window / global-causal 区別を入れるか、Global は causal-only、Sliding のみ blockwise+window を適用。`mm_token_type_ids` と実 processor の画像・動画・音声入力を native Transformers と差分テスト。`allow_multimodal_inputs=True` の Gemma4 前進を実入力で検証し、未検証なら機能フラグを実験的と明記。
3. **実行経路の接続とテスト**: dispatcher を Adapter/Gemma4 backend から実際に呼び、少なくとも tiny CPU で D64/128/256/512 の数値一致を確認。D512 Triton は GPU 承認後に parity→benchmark。UniversalCalibrator は実データ校正プロデューサと接続するまで『研究プロトタイプ』と表記。
4. **CapabilityMatrix の意味を厳格化**: `supported` は実行済み検証のみ、未実行は `implemented_unverified/experimental` へ。名前分岐は Adapter/registry へ隔離。checksum は buffers も含め全テンソルを対象にし、Target A hash も全バイトへ。
5. **実証の最小次手**: 合意済み予算承認後に E2B real-weight Gate0 + LFM2.5 real router smoke を先に実施。Qwen の未解決テスト/環境保守は別コミット。本監査は Gate・既存結果を変更しない。
