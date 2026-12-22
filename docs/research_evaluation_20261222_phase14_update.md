# 2026-12-22 Phase 14 更新後の再評価（対象 `origin/master` = `9ec8ca4`）

## 0. 結論
- 前回監査 `5f69b8f` から上流は **`179cbb6` → `5868efb` → `9ec8ca4`** の3コミット進んだ。ローカルの監査記録3コミットは `9ec8ca4` 上へ rebase し、両方の研究記録を保持した。
- **前回の主要批判『実重み・GPU実証がゼロ』は更新により解消された。** 公式 Gemma 4 E2B／12B QAT-unquantized の実重みを H100 にロードし、Dense prefill 一致、完全な重み検査、8 Global層の Shared-Projection KV 再構成、CUDA Graph 実行、256K 実行、軽量 Gemma 4 Indexer 学習まで実データがある。これは大きな実質的進歩であり、評価を引き上げる。
- **総合評価: B（約 7.0/10、前回 B- 6.5 から上方修正）。** ただし内訳は『実機検証の第一歩』としては高評価でも、**最終成果物・確認的品質 Gate は依然未達**。特に新規に判明した **native prefill/decode の生ログ差分 2.39〜4.81 logits** と、**256K 実行の品質破綻／非反復256K未完了**、**Class-D が全重みを忠実にロードしていない**点は次段階へ進む前に解消が必要。
- 本再評価はローカル CPU テストとコミット済み GPU raw JSON/ログの内部整合監査。H100 再実行・独立した GPU 計測ではなく、クラウド請求額や HF アップロードも検証範囲外。

## 1. 確認できた新規の肯定的成果
1. **実重みの同一性・非破壊性（prefill）**: raw G1/G2 で E2B `@6befbaca`・12B `@b6ed8627` の missing/mismatched keys は空。インストール済み／アンインストール後の Dense prefill max abs は両モデル `0.0`。full-backbone checksum は前後で一致（E2B `3350de9e...`、12B `9c399daa...`）。
2. **D=512 Shared-Projection の実データ検証**: 12B の実 Global 8層すべてで raw `p→V max diff 0.0`、`p→K <=0.0039`、native `K−V` 最大20.09、INT8 attention cosine `0.999990–0.999997`、packed INT4 `0.9968–0.99997`。CPU の合成入力だけでなく実モデルの射影・ノルム・RoPE を通した検証に進んだ。
3. **A8 CUDA Graph カーネル**: 8K〜256K の全5条件・INT8/INT4 の10実行で `graph_vs_eager_max_abs_diff = 0.0`。256K `K=4096` の単層 append+decode は INT8 `535.2 µs`／INT4 `596.08 µs` 対 PyTorch Dense BF16 SDPA `23,706.07 µs`。raw JSON と報告値は整合。ただし解釈上の制約は §2.2。
4. **Gemma 4 Indexer プロトタイプ**: `d_idx=128`, 7.86M params を train 16文書・220 step・15.77s で学習し KL `2.51999→0.05871`、重み有限。Strict measured-only calibration は `nearest_key_fallback_disabled=True`, `all_selected_k_measured=True`。合成 evidence 依存だった前回より前進。
5. **統合の前進**: `run_universal_hhsa_pipeline`／CLI が実 GPU campaign から呼ばれ、discovery→adapter→実 sensitivity 計測→calibrator→route→実行監査が接続された。新規統合テストは独立実行で **4 pytest items すべて pass**、以前の契約テスト8件、旧ローカル回帰24件も pass。
6. **報告書16の自己批判は良好**: prototype Indexer の平均 ΔNLL `+0.064/0.055` が不合格、256K G2 の品質破綻、非反復256Kのタイムアウト、Eager E2Eが Dense より遅い、Class-C Q4_0 が未実行であることを本文・脚注で明記している。

## 2. 重大な懸念（更新で判明・未解消）
### 2.1 Native prefill と incremental decode の差分が生ログに残り、報告書では触れられていない
- G1/G2/G3 の `parity.native_prefill_decode_max_abs` は E2B S512 **2.390625**、E2B S2048 **4.8125**、12B S512 **4.28125**、Class-D S512 **3.81838**。一方、報告された `0.0` は **prefill 同士**の installed/uninstalled parity のみ。
- STATUS の『0.00e+00 installed & uninstalled Dense parity』は事実だが、AGENTS Gate 0 の **Prefill/Decode 一致**を意味しない。native 側の DynamicCache 経路か、`_incremental_decode` の測り方か、GPU BF16 数値差かを切り分ける必要がある。原因未解明のまま Eager TPOT・decode NLL・長時間品質表を確定証拠として扱えない。**次の P0 最優先。**

### 2.2 『256K -11.4 GiB』と『44.29×』は実測だが、研究的主張には強い限定が必要
- 256K の Peak NVML `51.22→40.28 GiB (INT8) / 39.81 GiB (INT4)` は raw G2 memory と一致し、実プロセスの観測として妥当。ただし同じ実行の sparse NLL は **5.93989 vs dense 0.09467（ΔNLL +5.84522）**、INT4 は +5.86174。報告書脚注の通り G2 は未収束・NaN Indexer と反復コピーで、**品質実行としては無効**。『256K で省メモリ推論できた』証拠にはなるが、**品質非劣性と省メモリの同時達成ではない**。
- G2b の非反復256Kはハード期限で出力前に終了し、raw 成果物にも結果がない。したがって **non-repeating 256K の NLL・Retrieval・品質は未検証**。
- `44.29×` は **単一層の append+decode Graph 対 PyTorch Dense BF16 SDPA 単層**の比。8Kでは4.20×、32K10.69×、64K12.17×、128K23.62×と文脈長に比例して伸びる参照方式で、モデル全体の TPOT ではない。raw G2 の Eager 16-token TPOT は 256K で Dense 80.73ms に対し HHSA INT8 91.41ms／INT4 90.17ms、64K G2b で Dense 37.86ms に対し HHSA 48.48ms。**現時点の E2E は Dense より遅い**（報告書も明記）。

### 2.3 品質はまだ正式基準を満たしていない
- G2b raw の16文書（8 EN+8 JA, S=2048）: Oracle+INT8 は平均 `+0.02838` で平均基準だけ通過するが **Boot95 CI 上限 `+0.10847` で不合格**。収束 Indexer+INT8 は平均 **`+0.06401`**、CI `[-0.05507,+0.18664]`、INT4 は平均 **`+0.05532`**、CI 上限 `+0.17894` で、平均・CI とも不合格。
- 64K の `Retrieval=True ('749281')`, `ΔNLL −0.1096`, NVML `−2.38 GiB` は raw G2b に存在するが、**単一プロンプト・16トークン decode のケース**。探索的な好例であり、n=25〜30文書・250 trials の確認的非劣性 Gate ではない。負の ΔNLL を『Dense より改善』と一般化する根拠にもならない。
- INT4 が INT8 よりわずかに良い `+0.0553 vs +0.0640` は標本16文書ではノイズと区別できず、『量子化がボトルネックでない』と断定するには不十分。主因は学習データ16文書・軽量 Indexer の汎化不足と解釈するのが妥当。

### 2.4 Real low-bit の扱いに重大な留保
- Class-D `google/gemma-4-E2B-it-qat-mobile-transformers` は上流 5.24 で `embed_tokens_per_layer.embedding_scale` の形状不一致（ckpt `[262144,35]` vs model `[262144,1]`）。`lowbit.log` は `ignore_mismatched_sizes=True` で **『Reinit due to size mismatch』** と明記し、当該テンソルは読み込まれず再初期化されている。
- したがって `0.00e+00` Dense parity と frozen SHA True は **改変されたロード済みモデル内**の HHSA 有無の比較・前後保全であり、公式チェックポイントの忠実な実行や公式品質の証明ではない。実メモリ 2.304 GiB は搭載モジュールの実測として意味がある。Runtime は uint8→BF16 逆量子化して F.linear、報告どおり約2.16×遅く、実 Q4_0/W4A16融合実行ではない。
- さらに raw G3 の `universal_run_512.weight_format_class` は **`A_standard_bf16_or_fp`, `is_real_low_bit_runtime=False`** と誤分類している（`detected_format=real_quantized:QuantizationMethod.GEMMA` なのに `classify_weight_format` が `quantized:` 接頭辞だけを Class-D と判定するため）。台帳と実際の量子化状態が矛盾。
- 公式 Q4_0 GGUF は Transformers 5.24 の Gemma4 未対応で GPU 実行ゼロ。最終目的の **実 Q4_0 Backbone 品質・速度・VRAM は未検証**のまま。

### 2.5 前回監査からの未解消・部分解消
| 前回指摘 | 現状 | 根拠 |
|---|---|---|
| pipeline/calibrator が本線未接続 | **部分解消** | 実 campaign が universal pipeline を呼ぶ。ただし `execute_universal_decode` は未呼出。Real-weight 512の汎用経路は block-oracle scorer で、主性能表 A8 は別途の単層 Triton ベンチ。 |
| `34/34` テスト表記 | **未解消（数だけ更新）** | 新ファイルは pytest 実測 **4 items / 4 passed**。旧契約8件、旧ローカル24件は別途 pass。既存 runtime audit の **3 failed** と scipy 収集不能5件は残存。 |
| Native multimodal mask 未保全 | **未解消** | `modality_boundary.py` は変更なく、自身のテスト以外未使用。Global causal-only／Sliding window の native 規則との差分テスト・実画像/音声/動画 GPU テストなし。行列は依然 `CPU-Verified` と表示。 |
| CapabilityMatrix 過剰認定 | **未解消** | `architecture_discovery.py` 変更なし。 |
| 256K 理論表不一致 | **正本v2でほぼ解消** | `canonical_256k_memory_feasibility_v2.json` が旧手見積りとの差を明記し、chunk1024/4096 両方を理論値として提供。報告16の表は正本と一致。ただし理論値であり実測ではない。 |
| MoE checksum/低速分類 | **部分解消** | 0-D scalar・tuple router probs/native Top-K は改善。checksum は依然 named_parameters のみ、Class-D 誤分類は新規確認。 |

### 2.6 E2B の性能主張には注意
- raw G1 の sparse 実行は 512 で native NVML `12,985.75 MiB` に対し sparse `15,725.75 MiB`、2048 BF16 で native `19,285.75 MiB` に対し sparse `33,353.75 MiB`。TPOT も 2048 で native67.4ms 対 sparse68.2ms。E2B の結果は **実重みでの配線・精度・監査の確認**であり、省メモリ・高速化の証拠ではない。報告書は33,353MiBを記載するが native との比較や性能 PASS と誤読されない注記が必要。

## 3. 更新スコアカード
| 観点 | 前回(5f69b8f) | 今回(9ec8ca4) | 理由 |
|---|---:|---:|---|
| ミッション再整合・戦略 | A- | A | 方針だけでなく実ターゲット実装へ進んだ。 |
| 実ターゲット実機検証の実質 | D | **B** | 公式E2B/12B prefill一致、全8層SharedProj、CUDA Graph、実Indexer学習は本物の前進。未解明prefill/decode差・単層ベンチマークの限界あり。 |
| 品質の確認性 | D | **D+** | プロトタイプは16文書で平均・CI不合格。64K単一例のみ。256K品質未検証。 |
| 性能・メモリ E2E | D | **C-** | 単層カーネルは強い実測。Peak NVML削減は実測だが256K品質無効、Eager E2EはDenseより遅い。64K限定ケースの削減は有望。 |
| 実低ビット実行 | D | **D** | 実量子化モジュールのメモリ実測はあるが忠実ロードでなく融合GEMMでもない。Q4_0は未実行。 |
| Native multimodal 正しさ | D+ | D+ | 変更なし。実マルチモーダル未検証。 |
| テスト・報告の正確性 | C | **C** | Report16は失敗を率直に明記。一方30/34表記、256K/44x見出し、prefill/decode差の不記載、Class-D分類に課題。 |
| 最終成果物への到達度 | D | **D+/C-** | 主目標Aで初の実重み事前学習/部品検証。正式Gate・最終低ビット・256K品質・主目標Bは未達。 |

**総合: B（約7.0/10）。** 前回『scaffoldingのみ』から、**実機で動く証拠が得られた探索的研究**へ明確に前進。ただし『256K非劣性達成』『44.29× E2E』『実Q4_0検証済み』『全テスト34/34』と読める要約は誤り。

## 4. 次の優先順位
1. **P0: native prefill/decode 差分の原因解明**。G1/G2/G3 rawの2.39〜4.81を再現し、native cache実装・attention実装・dtype・評価コードを切り分け、Gate0 Prefill/Decode一致を再確立。これを直すまで Eager TPOT/NLLの解釈を凍結。
2. **P0: 256K品質の正直な扱い**。G2 256Kはメモリ・OOM・NaN生存の工学データとしてのみ記録し、品質表では `INVALID/FAIL`。非反復256Kを完走させ、正式評価は別途。44.29×は必ず『単層・PyTorch SDPA比』と併記。
3. **P0: 本物の Indexer 学習**。16文書プロトタイプを全 train_corpus_v2 の段階的 curriculum に拡大し、厳しい平均/CI Gateを n>=25–30文書・250 retrieval trials・非反復長文で判定。現時点は検証済み最終 Indexer ではない。
4. **P0: low-bit の忠実性と分類修正**。`embedding_scale` 不一致を正しくロードする方法が決まるまで Class-D を公式性能比較に使わない。`classify_weight_format` が QuantizationMethod.GEMMA を Class-D と記録するよう修正。公式 Q4_0は fused W4A16/GEMV 実装なしに実低ビット性能を主張しない。
5. **P1: 単層速度を E2E へ**。StaticSharedProjCacheと whole-model CUDA Graph で hook/DynamicCache shadow/recompute k_proj を除去。複数プロセス・反復・P50/P95/P99、Peak/Steady NVML、E2E TTFT/TPOTで Dense と対照。
6. **P1: 残る未検証ターゲット**。LFM2.5 MoE 実重み router 診断、Gemma 4 26B A4B はまだ CPU Tiny のみ。実マルチモーダル入力と native mask 差分、音声/画像/動画の個別非劣性も未着手。テスト件数・bare fixture・scipy依存を整理。

以上。既存 Gate・過去の失敗記録・科学的判定は変更しない。最新の更新は研究として明確に前進しているが、現在の証拠が支持するのは『対象Aの部品・実装・メモリの実機検証と有望な探索結果』までであり、最終成果物の完成宣言ではない。
