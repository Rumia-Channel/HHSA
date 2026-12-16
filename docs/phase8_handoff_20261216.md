# Phase 8B/8C 続行セッション 引き継ぎメモ（2026-12-16）

- 対象 HEAD: 本セッション最終 commit（`docs(gate)`/`results` 群、下記参照）
- 前回の起点: `2ca2050`（2026-12-15 セッション終了時点）
- Modal 残高基準: ユーザー報告 **$11.29**（2026-12-15 19:22 JST）、本セッション開始時点のスナップショットは台帳72件。
- 本セッション推定支出（Function推定、台帳72件以降）: **$6.487402**（33 run: 成功/失敗含む）
- 推定残高: **約 $4.80**（実ダッシュボード残高は未確認。次回有料実行前に突合必須）
- 台帳全体: 105 件、Function推定累計 **$24.147201**

## 1. 本セッションの主要成果

### 1.1 Gate 8B
- **Gate 8B-L2 (16K): 合格**（K2048/C8192 ΔNLL +0.014862, bootstrap CI [-0.000382, 0.028040]; K4096/C16384 +0.004481, CI [-0.002601, 0.011634]; Needle 15/15 両arm）。
- **Gate 8B-L3 (32K): 主要アーム不合格、追加高予算構成で合格**。
  - K2048 +0.015813 (CI [-0.005311, 0.036020])、K4096 +0.014696 (CI [-0.001005, 0.030831]) は平均 <=0.03 だが strict CI 上限 >0.03 で不合格。
  - 事前登録 follow-up `p8b_formal_gate_l3_k8192_20261215T221126Z`: **K8192/C32768 ΔNLL +0.003168 (CI [-0.009540, 0.015952])、Needle 15/15 → strict 合格**。ただし TPOT 26.91 vs Dense 16.80ms/tok の高予算構成。
- **Gate 8B-Teacher: 完了**（`p8c_teacher_modes_bench_20261215T220408Z`、64K/128K 実モデル Q/K capture）。
  - streaming/query_sampled は exact と max_abs_diff 2e-8〜4e-8、KL ~0。
  - candidate-restricted (C=2048 blocks=8192 tokens) は outside-pool mass 0.1858 (64K) / 0.2106 (128K)、grad cosine 0.9833/0.9847、KL 3.15/3.49 → 単独 Teacher 不採用、補正/拡大候補。
  - 128K wall: streaming 47.24ms (128 rows)、query_sampled 32.48ms (32 rows, 1.46x)、exact-on-32rows 16.94ms、peak VRAM 6.5〜8.6 GiB。
  - 採用: **2-pass Streaming を主方式、Query Row Sampling を計算量削減の併用候補**。
- **Gate 8B-L4 (64K): 不合格**（事前登録 `docs/phase8b_l4_64k_protocol_20261216.md`）。
  - stage0: K4096 +0.092591、K8192 +0.044324 (9 books, Needle 15/15) → 不合格。
  - stage3（arm3 を 32K step160 から Stage3 64K 24 steps 追加蒸留、`s3_gad_9b_arm3_64k_stage_20261215T232257Z`, $0.447390, stage3 ckpt SHA `22c27acd...`）: K4096 +0.096500、K8192 +0.043084 → ほぼ改善せず不合格。
  - stage3 + L11/L23 rerank（`p8b_formal_gate_64k_stage3_rerank_20261215T235022Z`）: K4096 +0.096757、K8192 +0.047207 → rerank は 64K で無効、不合格。
  - → 64K 以降へ進むには、64K 学習量・loss 設計（Ranking/Output Distill 等）・curriculum/データ見直しが必要。

### 1.2 Phase 8C カーネル・契約
- **2D Sparse Prefill の D-chunk + 64x64 tile + tf32x3 最適化**:
  - `TritonPrefill2DConfig.dot_precision`（ieee/tf32x3/tf32）と `d_chunk_size`（D 出力分割カーネル）を追加、`a100_performance()` に検証設定を集約。
  - D=256 (Hq=16/Hkv=4): parity 1e-6、32K **1.515x**、64K **3.271x**、128K **7.396x**、256K **15.098x**（Dense SDPA比）。
  - D=512 (Hq=8/Hkv=1, Gemma4 12B Global 形状): parity 1e-6、32K **3.917x**、64K **9.065x**、128K **19.713x**。
  - ただし合成入力・カーネル単体の結果。実 9B の 2D Prefill arm6（64x64、keep32=2048 tokens/q-tile）は 16K ΔNLL +0.0381 / 32K +0.0764 と 0.03 未達、TTFT も Dense より遅く不採用。
  - 16K での D=64 は tf32x3 1.62x/2.72x。D=256 の naive 32x32/ieee は 0.35x/0.62x で、D-chunk 必須と判明。
- **Phase 8C 契約修正の再検証**: `p8c_whole_model_gpu_verify_20261215T220708Z` all_passed=true、`p8c_triton_gpu_smoke_20261215T220849Z` で Step4 parity 2e-6（IEEE）、Step2 INT8 exact 2.19x。
- 2D Sparse Prefill 速度の検証スクリプト: `p8c_triton_gpu_verify.py --prefill-precision/--prefill-head-dim/--prefill-q-heads/--prefill-kv-heads/--prefill-d-chunk/--prefill-q-block/--prefill-kv-block/--prefill-lengths` を追加。

### 1.3 訓練・再現性基盤
- GAD strict-resume の後方互換修正（既存学習の継続を許可、既存 stage/データ順は厳密一致を維持）:
  - legacy trainer_state に `restrict_kl_mode` がない場合の正規化、`max_tokens` の単調拡張、tail stage（`stage_tokens`/`stage_fingerprints` の完全 prefix）追加を許可。
  - 追加テスト: `tests/test_gad_recall_distillation.py::test_legacy_loss_config_resume_normalization`。
- `checkpoint_ledger.json` を 55→74 `.pt`、51→61 entries に更新（arm3/6a/6e/7a/7b の 9B stage/final、64K stage3 を登録）。
- `data/pg19_long_v1/manifest.yaml` 追加（dev/test SHA-256、sealed test 方針）。
- コスト台帳・run 成果物を随時 commit。

### 1.4 テスト
- `p8b_8c_unit_tests_20261215T111048Z`（A10）: **55 passed in 9.46s**。
- `p8b_8c_unit_tests_gad_20261216T000506Z`（A10、GAD strict-resume + p8b formal/ablation + prefill2d）: **52 passed in 14.91s**。
- ローカル: `tests/test_modal_infra.py` + `tests/test_p8b_formal_gate.py` 13 passed、`tests/test_recall_grid.py` 27 passed（前回）。

## 2. 本セッションの commit 一覧（`2ca2050..HEAD`）
```text
b0f71fb results(gate): 64K L11/L23 rerank follow-up also fails strict Gate 8B-L4
6aeae6e test(training): cover legacy GAD loss_config strict-resume normalization
3eb59d8 feat(gate): add follower re-ranking option and pre-register 64K rerank follow-up
bef3e12 results(gate): 64K Stage-3 training (24 steps) does not recover 64K quality; Gate 8B-L4 still fails
381f7b1 docs(ledger): register arm3 64K stage3/final checkpoints (74 pt files, 61 entries)
cb77696 results(training): complete arm3 Stage-3 64K distillation from step 160
3f9a632 fix(training): allow prefix stage fingerprints when appending tail curriculum stages
a098338 fix(training): allow appending tail curriculum stages on strict GAD resume
559e9ce fix(training): allow monotonic max_tokens extension on strict GAD resume
39c9049 fix(training): allow legacy GAD trainer_state resume without restrict_kl_mode
0f6f35e docs/gate: pre-register 64K stage distillation continuation from arm3 step 160
e0e301f results(gate): Gate 8B-L4 (64K) fails strict quality with zero-shot arm3_stage0
1ef5973 docs(ledger): register 9B stage/final checkpoints (70 pt files, 59 entries)
b0b2ac1 docs(data): add PG-19 long dev/sealed-test manifest with SHA-256 and sealed policy
adcea23 docs/gate: pre-register Gate 8B-L4 (64K) protocol and preset
0284ab9 results(phase8b): optimized 2D prefill arm6 at 16K/32K improves quality but still fails 0.03 and is slower than dense
e7811f6 feat(phase8b): optional optimized 2D prefill config for arm6 evaluation
a40fd79 results(phase8c): D=512 2D prefill 3.9x/9.1x/19.7x vs dense at 32K/64K/128K
7408477 perf(phase8c): D-chunk + 64x64 + tf32x3 2D prefill reaches 15x at 256K (D=256)
067384d fix(phase8c): import Sequence for Step4 lengths annotation
677017b feat(phase8c): allow Step4 prefill lengths override for 32K/64K crossover test
2045abf feat(phase8c): parametrize Step4 q/kv tile sizes for D=256 prefill sweep
822bec9 feat(phase8c): D-chunked 2D block-sparse prefill kernel for large head_dim
842a33a results(phase8c): 2D sparse prefill at D=256 is slower than dense; tf32x3 pathological at D=256
fd5387e feat(phase8c): allow Step4 prefill benchmark at real 9B head shape (D=256, 16/4 heads)
8b1b8a3 results(phase8c): tf32x3 2D prefill preserves FP32 parity (1e-6) at 1.6x/2.7x speedup
d06e924 feat(phase8c): configurable tl.dot precision (ieee/tf32x3/tf32) for 2D block-sparse prefill
b9c6a14 results(gate): Gate 8B-L3 K8192/C32768 pre-registered follow-up passes strict criteria
5b5c79b docs/gate: pre-register Gate 8B-L3 K8192 follow-up protocol and preset
ed556f8 results(phase8c): reverify whole-model and Triton stack after contract/IEEE fixes
9990863 results(teacher): complete Gate 8B-Teacher 64K/128K + synthetic 256K benchmark
8a38cf4 chore(modal): set teacher benchmark preset to 2 timed repeats
b3fda57 fix(teacher-bench): warm up each mode and time two repeats for stable wall-clock
02c2300 fix(teacher-bench): warm up CUDA matmul before measured teacher-mode timings
98b800a results(teacher): record successful 8K teacher-mode smoke and numerical parity
```

## 3. 次の最小タスク（予算残 ~$4.80 を踏まえた優先順）
1. **64K Gate の設計見直し（最優先・要承認）**: 64K stage の学習量（24 steps→より多い steps）、loss 設計（Ranking/Output Distill、adaptive K/C）、64K 用 curriculum/データ拡充のいずれかを事前登録して検証。64K を通さずに 128K/256K の本蒸留へは進まない。
2. **Phase 8C 実モデル E2E**: `TritonPrefill2DConfig.a100_performance()` を実 9B/Gemma4 の Prefill 経路へ配線し、品質（tile 選択の改善）と 256K TTFT をモデル全体で実測。現状カーネル単体 15x/19.7x は合成入力のみ。
3. **Phase 10A 準備**: Gemma 4 E2B QAT 重みの配置・`attention_k_eq_v=true` の実重み GPU 検証・D512 Adapter decode の本実装（KiviSharedProjectionKVCache の append API）。
4. **Phase 8A 残項目**: LFM3 Layer18/Gate-aware Oracle、Partial RoPE 監査、Blackwell 検証。
5. **未追跡データの整理**: `data/pg19_long_v1/{dev,test}.jsonl`、`train_corpus_v2/train.jsonl`、`recall_grid*/train_*`、`results/`、旧 run ログ。容量・ライセンス・gitignore 方針を確認して扱いを決定。

## 4. 注意事項
- すべての数値は `runs/phase8_modal/<experiment>/<run_id>/` の manifest / summary / JSONL に基づく。
- 64K の failed 試行（strict-resume 互換不足 4 件）も削除せず保全済み。
- `STATUS.md` と本メモ、`docs/phase8b_8c_completion_plan_20261215.md`（§6.1–6.18）が正本。
- 予算残は推定値であり、次回の有料実行前に Modal ダッシュボード残高との突合が必要。

## 5. 2026-12-16 夜 追記（残高 $4.57 報告後）
- ユーザー報告残高 $4.57 に合わせ budget guard snapshot を更新（ledger 105 件、reserve $1.50）。
- **Gate 8B-L4 (64K) は高予算 K16384/C65536 で strict 合格**: `p8b_formal_gate_64k_stage3_highbudget_20261216T103938Z`（$0.783402）。K16384 ΔNLL **-0.009679** (CI [-0.028610, 0.011257])、K32768 ΔNLL -0.003624 (CI [-0.013528, 0.007214])、Needle 15/15。TPOT 38.42/60.77 vs Dense 19.35ms/tok。
- 台帳 106 件累計 $24.930603、推定残高 **約 $3.79**。次は K/C 分離（K8192/C65536、K12288/C65536）で最小合格予算を確認。

### 2026-12-16 20:15 追記
- **64K K/C 分離**: `p8b_formal_gate_64k_stage3_kc_isolate_20261216T105904Z`（$0.754921）— K8192/C65536 +0.043084（C32768 時と完全一致 → C 拡大無効）、K12288/C65536 +0.032140（不合格）、K16384/C65536 -0.009679（合格）。閾値は (12288,16384]。TPOT K8192 27.23ms/K12288 32.90ms vs Dense 19.38ms。
- 台帳 107 件累計 **$25.685524**、推定残高 **約 $3.03**（$4.57 − $1.538323）。

### 2026-12-16 20:35 追記
- **K14336/C65536**: `p8b_formal_gate_64k_stage3_k14336_20261216T111500Z`（$0.581881）— ΔNLL **+0.031807** (CI [-0.020176, 0.108354])、FAIL。`pg19_validation_001` が +0.3078 で主因。**合格閾値は (14336,16384]、最小確認合格点は K16384/C65536**。
- 台帳 108 件累計 **$26.267405**、推定残高 **約 $2.45**（$4.57 − $2.120204）。予備 $1.50 確保のため有料 run 停止。

### 2026-12-17 02:00 追記（128K 探索スクリーニング）
- billing summary から残高推定 $2.42、予備費を一時 $0.50 に変更（ユーザー aggressive continuation 指示）。
- 128K eligible books は 001–004 の 4 冊。**stage3 + K16384/C131072 + L11/L23 rerank = ΔNLL +0.034056 (CI [0.016447,0.063535])**、**stage0 + K4096/C16384 + L11/L23 rerank = +0.044344 (CI [-0.045485,0.136659])**、Needle 10/10 とも平均 0.03 未達。book 002 が +0.078/+0.172 で支配的。
- 速度: stage0 低 K は TPOT 22.43ms vs Dense 24.35ms（0.92x 高速）、stage3 高予算は 39.31ms。prefill は両者 ~16.6s、peak ~37.6GiB。
- 支出 $1.383623（$0.656061+$0.727562）、台帳 110 件累計 $27.651028、推定残高 **約 $1.04**。予備 $0.50 維持のため有料 run 停止。

### 2026-12-17 02:15 追記（追加開発）
- `p8b_formal_gate` に `--leader-rel-dist-clamp 7:8192`（`LAYER:DIST`、複数可）を追加し、`StaticFusedSparseBackend.leader_rel_dist_clamp` へ配線。fingerprint/run config に含め、純 Python パーサテスト追加（`tests/test_p8b_formal_gate.py`: 5 passed）。次回 128K screen で L7 clamp8k を評価可能。
- 有料 run は追加せず、残高推定 **約 $1.04** のまま。
