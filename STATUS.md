# HHSA Research Status

## Current phase
Phase 0 — 基準モデルと観測器（**Gate 0 合格**: コア契約・Qwen3 Adapter・観測器・全21テスト・基準NLL/検索/層別統計・`N=2048..8192` SDPAベンチマーク完了。`N=16384/32768` 単発ベンチマークはディスプレイGPU保護のため `blocked`。Phase 1 へは未着手）

## Completed tasks (with evidence)
1. **uv + PyTorch XPU 環境構築とバージョン固定**
   - `uv sync --dev` で Python `3.14.7`, `torch==2.15.0+xpu`, `triton-xpu==3.9.0`, `transformers==5.24.0`, `datasets==5.2.0`, `accelerate==1.16.0`, `huggingface-hub==2.4.0`, `pytest==9.2.0` を導入し、[uv.lock](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/uv.lock) および [requirements.lock.txt](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/requirements.lock.txt) に固定。
   - ハードウェア確認: Intel Core i5-14400F, Intel Arc A770 Graphics (`16,706,793,472` bytes VRAM, Windows-11, driver `32.0.101.9175`)。
2. **モデル取得・チェックサム検証・仕様確認**
   - `hf` CLI (`2.4.0`) で `Qwen/Qwen3-0.6B-Base` (`revision=da87bfb608c14b7cf20ba1ce41287e8de496c0cd`) を取得し、`hf cache verify` で 10 ファイルのチェックサムを検証。
   - 実測 config: `28` 層、`16` Q Heads、`8` KV Heads、`hidden_size=1024`、`head_dim=128`、`max_position_embeddings=32768`、`vocab_size=151936`、`sliding_window=null`。
3. **モデル非依存 Core / 参照カーネル / Streaming 観測器 / Qwen3 Adapter 実装**
   - [configs/phase0.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/configs/phase0.yaml): 事前登録設定・ピン留め SHA・合否基準・GPU 安全制約。
   - [src/hhsa/core/contracts.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/contracts.py): `ModelSpec`, `AttentionInputs`, `AttentionOutput`, 形状・GQA 契約検証。
   - [src/hhsa/core/observer.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/core/observer.py): 巨大行列を保持しないストリーミング観測器 `AttentionObserver`（XPU カーネル不具合回避のためチャンク入口で CPU オフロード）。
   - [src/hhsa/kernels/torch_reference.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/kernels/torch_reference.py): 数学的正しさ専用の PyTorch Dense-mask 参照実装（`dense_attention_reference`, `sparse_attention_reference`）。
   - [src/hhsa/adapters/base.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/adapters/base.py), [src/hhsa/adapters/qwen3.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/adapters/qwen3.py): ライブラリ本体無改変の `Qwen3Adapter`（論理絶対位置追跡・4D/2D マスク変換・`DynamicCache` 逐次 Decode 対応）。
4. **凍結多言語評価コーパス構築（`data/eval_corpus_v1/`）**
   - [src/hhsa/eval/dataset_builder.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/dataset_builder.py) で `wikimedia/wikipedia` (`20231101.en`, `20231101.ja`, `revision=b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, `cc-by-sa-3.0`) および `codeparrot/codeparrot-clean-valid` (`revision=4db92d2ec0c1b4c41eeb439cfae16854511d9dcd`, permissive ライセンスのみ) から構築。
   - [data/eval_corpus_v1/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/data/eval_corpus_v1/manifest.yaml): `dataset_sha=64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812`。`dev` 100 文書（EN 34 / JA 33 / Code 33; `ge_2048=100`, `ge_4096=64`, `ge_8192=34`, `ge_16384=11`, `ge_32768=1`）、`test` 100 文書（未使用のまま保持）。
5. **Phase 0 ベースライン計測とマニフェスト保存**
   - [src/hhsa/eval/nll.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/nll.py), [src/hhsa/eval/retrieval.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/retrieval.py), [src/hhsa/eval/layer_stats.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/layer_stats.py), [src/hhsa/eval/benchmark.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/benchmark.py), [src/hhsa/eval/run_phase0.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/src/hhsa/eval/run_phase0.py)。
   - 成果物: [runs/phase0_baseline_qwen3_0.6b/manifest.yaml](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/runs/phase0_baseline_qwen3_0.6b/manifest.yaml) ほか `manifest_n*.yaml`, `nll_results.json`, `retrieval_results.json`, `layer_stats.json`, `benchmark_results.json`。

## Last commands and test results
- `hf download Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd` → exit 0
- `hf cache verify Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd` → exit 0 (`checked=10`)
- `uv run python -m hhsa.eval.dataset_builder --config configs/phase0.yaml --output-dir data/eval_corpus_v1` → exit 0 (`dev=100`, `test=100`)
- `uv run python -X faulthandler -m hhsa.eval.run_phase0 --config configs/phase0.yaml --corpus-dir data/eval_corpus_v1 --out-dir runs/phase0_baseline_qwen3_0.6b --skip-existing` → exit 0
- **最終コード編集後の全テスト実行**: `uv run pytest -v` → **21 passed in 20.35s** (0 skipped, 0 failed)
  - [tests/test_core_reference.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/tests/test_core_reference.py): 9 passed（Dense 極限一致・query chunk 不変性・因果性・論理/物理位置分離・短文/重複/空集合/`K>=N`・GQA/MHA/MQA・padding/batch/packed 隔離・observer 境界）
  - [tests/test_eval_harness.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/tests/test_eval_harness.py): 4 passed（chunked `lm_head` NLL 一致・paired bootstrap CI・passkey 構築/採点・凍結コーパス 100/100 非重複・ライセンス検証）
  - [tests/test_qwen3_adapter_small.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/tests/test_qwen3_adapter_small.py): 6 passed（FP32 `atol=1e-5, rtol=1e-4` 一致・因果性・左右 padding/batch 隔離・packed 隔離・Prefill/Decode 一致・seed 再現性）
  - [tests/test_qwen3_real_model.py](file:///C:/Users/rumia/Desktop/APP/AI/HHSA/tests/test_qwen3_real_model.py): 2 passed（`Qwen/Qwen3-0.6B-Base` 実測値）
    - FP32 CPU (`32` tok): 無改造 `eager` vs `Qwen3Adapter` `max_abs = 0.000e+00`, `mean_abs = 0.000e+00`。Prefill+Decode (`24+8`): `eager` `max_abs = 2.050e-05`、`adapter` `max_abs = 2.050e-05`、`adapter vs eager` 一致。
    - BF16 XPU (`64` tok): 無改造 `eager` vs `sdpa`（Dense 同士の実測基準差）`max_abs = 0.699219`, `mean_abs = 0.068722`, `top1 = 0.9844`, `nll_eager = 2.65435` vs `nll_sdpa = 2.64708` (`ΔNLL = 0.00727`)。`Qwen3Adapter` vs 無改造 `eager`: `max_abs = 0.000000`, `mean_abs = 0.000000`。因果性 prefix 差分 `0.000000`。Prefill+Decode (`48+16`): `eager = 0.375000`, `adapter = 0.375000`。

## Accepted baseline / comparison run IDs
- **`phase0_baseline_qwen3_0.6b`** (`N=2048`, BF16 XPU, `sdpa` 無改造ベースライン + Adapter/Observer 検証, status=`passed`)
  - NLL (`dev` 100 文書, 204,700 tok): token 平均 NLL = **`2.0145`**, PPL = **`7.4970`**, 文書平均 95% CI = `[1.8574, 2.1666]`（EN `2.3927`, JA `2.6318`, Code `1.0076`）
  - 5 文書 `N=2048` での無改造 `eager` vs `Qwen3Adapter` NLL 差: **`max |ΔNLL| = 0.000000e+00`**
  - Passkey Retrieval (`15` 試行 = 5 depths × 3 seeds): EM = **`1.0000`**（識別可能）
  - Layer Stats (`N=2048`, 12 層別均衡抽出文書, 28 層計 `688,128` queries): global `sink_mass_mean = 0.4865`, `local_mass[256] = 0.4962`, `topk_mass_eligible[64/128/256/512] = 0.8923 / 0.9282 / 0.9580 / 0.9804`, `k90_mean = 88.4`, `k95_mean = 190.2`, `inter_head_cosine_mean = 0.8378`（`L00..L02` は低 sink・局所集中、`L03..L27` は高 sink）
  - SDPA 速度・メモリ (`warmup=2, iters=5`, `gen=128`, 8 step 毎に 10ms DWM 譲歩・計測外): `prefill_med = 142.89 ms`, `ttft_med = 148.69 ms`, `decode_med = 98.82 ms/tok`, `e2e_med = 12,697.9 ms`, `peak_alloc = 1,482,603,520` bytes (~1.38 GiB), `kv_bytes_per_token = 114,688` (実測 = 理論値 `2 * 28 * 8 * 128 * 2`)
- **`phase0_baseline_qwen3_0.6b_n4096`** (`N=4096`, status=`passed`)
  - NLL (`dev` 64 文書): **`2.1613`**, PPL = **`8.6826`**, 95% CI = `[1.9819, 2.3238]` | Retrieval EM = **`1.0000`** | `prefill_med = 266.99 ms`, `decode_med = 104.55 ms/tok`, `peak_alloc = 1,773,091,840` bytes
- **`phase0_baseline_qwen3_0.6b_n8192`** (`N=8192`, status=`passed`)
  - NLL (`dev` 34 文書): **`2.2480`**, PPL = **`9.4684`**, 95% CI = `[2.0354, 2.4510]` | Retrieval EM = **`1.0000`** | `prefill_med = 614.37 ms`, `decode_med = 100.25 ms/tok`, `peak_alloc = 2,354,068,480` bytes
- **`phase0_baseline_qwen3_0.6b_n16384`** (`N=16384`, status=`blocked`)
  - Retrieval EM = **`1.0000`** (`15/15`, 識別可能) | NLL = `null`（未計測） | SDPA ベンチマーク = `skipped_tdr_guard`（予測 prefill `1,996.1 ms > 1,500 ms` ガードにより安全スキップ、`null`）
- **`phase0_baseline_qwen3_0.6b_n32768`** (`N=32768`, status=`blocked`)
  - 全メトリクス `null`（SDPA ベンチマーク = `skipped_tdr_guard`、予測 prefill `6,442.3 ms > 1,500 ms`）

## Open issues and blockers
1. **ディスプレイ共有 GPU（Windows WDDM / Intel Arc A770）の運用制約**
   - 画面描画 GPU と計算 GPU が同一のため、単発サブミッションが Windows TDR（約 2 秒）に近づく操作や連続高負荷で描画停止リスクがある。`gpu_safety`（`inter_doc_cooldown_ms=100`, `inter_iter_cooldown_ms=200`, decode 8 step 毎の `10ms` 譲歩、`max_vram_fraction=0.75`, `tdr_escalation_guard_ms=1500ms`）を継続適用し、長文単発ベンチマーク `N=16384/32768` は `blocked` とした。また `300s` ガードにより `benchmark.py` は `warmup=2, iters=5` で計測。
2. **PyTorch `2.15.0+xpu` Windows 上で観測された 3 つのランタイム/カーネル不具合**
   - `torch.sort(..., descending=True)`（`[256, 2048]` FP32 XPU）で `AssertHandler::printMessage` / `UR_RESULT_ERROR_DEVICE_LOST`（画面一瞬暗転の原因）。`torch.topk(..., k=512)` は正常動作。
   - ゼロストライド `.expand()` テンソルへのブール添字（XPU）で `AssertHandler::printMessage`。→ `AttentionObserver` を CPU オフロード化して回避済み。
   - 大容量プール解放後の `torch.xpu.empty_cache()` 呼び出しが後続 XPU 確保時に Windows ネイティブ `access violation` を誘発。→ `utils/device.py` で XPU の `empty_cache` を no-op 化して回避済み。
3. **比較基準と未計測項目**
   - BF16 XPU 上で無改造 `eager`（= `Qwen3Adapter`）と無改造 `sdpa` の間に約 `ΔNLL ≈ 0.007` の精度差があるため、Phase 1 以降の Dense-mask 参照実験では **`eager`/Adapter ベースラインと `sdpa` ベースラインの双方**と比較する必要がある。
   - `N=16384/32768` の NLL（`dev` で `ge_16384=11` 文書、`ge_32768=1` 文書）は Phase 0 では未計測（`null`）。
   - `test` 分割（100 文書）は最終評価用に未使用のまま保持中。リポジトリには初期コミット `29baf5c` 以降の未コミット差分あり（`git_dirty: true`）。

## Next smallest task
Phase 1（Oracle Sparse Attention — 学習なし）の **O1** に着手する前段として、Phase 1 用に `core/oracle.py`（Token Oracle・Sum/Max Block Oracle・末尾未完了ブロック必須参照・Random/Recent 対照）と最小の単層→全層検証（`N=2048`, `K=256, 512, 1024`, `r=1, 4`）を、GPU クールダウン付き小規模スクリプトとして設計・単体テストすること（まず Token/Block Oracle の単体テストと 1 層小規模検証から開始）。
