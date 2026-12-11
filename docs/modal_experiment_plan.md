# HHSA Phase 8A–8D Modal CUDA 実験環境・運用計画

- 作成日: 2026-12-11
- 基準コミット: `7c65e31`（サルベージ統合＋Phase 8A 準備状態）
- 正本方針: [`AGENTS.md`](../AGENTS.md)（v2.2）および [`docs/hhsa_phase8_11_roadmap.md`](hhsa_phase8_11_roadmap.md)（v2.2）の不変条件・Gate・評価規律を最優先する。
- 予算原則: Modal 月間無料クレジット **30.00 USD** 以内・**実費 0.00 USD**。全実行は逐次選定とし、初回課金実行前に必ずユーザー承認を取得する。

## 1. 環境構成と Windows XPU ロックファイルとの分離
- 既存の `pyproject.toml`（`requires-python = ">=3.14"`, `pytorch-xpu`）および `uv.lock` は一切変更しない。
- Modal 側は `scripts/modal/images.py` にて **Python 3.12 + CUDA 12.8 (`cu128`)** の独立 Linux Image を定義する。
  - `cpu_prep`: HF モデルキャッシュ取得・コーパス復元専用（GPU 起動前に完了させる）
  - `cuda_ampere`: `A10` / `A100-80GB` 向け（`TORCH_CUDA_ARCH_LIST="8.0;8.6"`）
  - `cuda_blackwell`: `RTX-PRO-6000` 向け（`TORCH_CUDA_ARCH_LIST="12.0;12.0+PTX"`）
- コンテナへのマウントは `src/`・`configs/`・`tests/` に限定し、`runs/` や `.pt` バイナリ全体は転送しない。必要なチェックポイントのみ `scripts/modal/stage_checkpoints.py` で SHA-256 照合のうえ `/vol/checkpoints/` へ配置する。

## 2. 初回セットアップ手順（ローカル PC 側・非課金）
1. Modal CLI 導入と認証:
   ```bash
   pip install modal pyyaml
   modal setup
   ```
2. Hugging Face Secret 登録（ソースやログにトークンを記載しない）:
   ```bash
   modal secret create huggingface-secret HF_TOKEN=hf_xxxxxxxx
   ```
3. **予算上限の設定（必須・ブラウザ上で実施）**:
   - `https://modal.com/settings` → **Usage & Billing** を開く
   - **Workspace Budget** を `$30` 以下に設定
   - **Workspace Spend Limit** を **`$0`** に設定（無料クレジット消費後に実費課金が発生する前に自動停止）

## 3. 回収資産のステータス区分と S-1 正式構成
- 2026-12-11 に `C:\Users\rumia\Downloads\HHSA` から 76 ファイル（`3,213,722,727 B` / `2.99 GiB`）を SHA-256 完全一致で回収済み（コピー元は無改変保全）。
- 全 55 本の `.pt` ファイルは [`runs/phase8_modal/checkpoint_ledger.json`](../runs/phase8_modal/checkpoint_ledger.json) に台帳化（`.pt` 実体は `.gitignore` により Git 未追跡を維持）。
- **重要区分**: ファイル回収・構文確認済みであっても、CUDA 実行・ロード互換性・Resume 互換性・Gate 達成は未検証（`unverified_pending_cuda_probe`）として明確に分離する。
- **S-1 (`Qwen3.5-9B`) 正式ベンチマーク採用構成**:
  - チェックポイント: `runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt`（SHA-256 `a9946ba24b26412bfb36eb5cbc313c001e838a52d76ec5272bffae989bd02c98`）
  - 共有構成: 選択的共有 `selective_g4`（`follower_to_leader={11:7, 19:15, 23:15, 31:27}`, `reuse_layers=11,19,23,31`）— 既存 MI300X 評価 `r2_qwen35_9b_eval_sel_s42`（8K `ΔNLL=+0.00812..+0.01008`, Passkey `15/15`）と統制条件を一致させる。
  - 比較 4 条件: Native Dense SDPA / 学習済み HHSA Hybrid Prefill＋Sparse Decode (BF16) / HHSA＋KIVI K8V4 / HHSA＋KIVI K4V4（`2K / 4K / 8K / 16K / 32K`）。

## 4. 予算再配分（サルベージ後・上限 $30.00 / 実費 $0.00）
`Qwen3.5-9B` の 5M 再蒸留および Phase 8 試作コードの再構築が不要となったため、以下の逐次優先順へ再配分する（料金は 2026-12-11 確認の Modal 公式単価＋CPU/RAM 込み）。

| 順 | 実験 ID | 内容 | GPU | timeout | 最大想定費用 | 想定実測費用 |
|---|---|---|---|---:|---:|---:|
| 0 | `prep_models_and_corpus` | 4 ホスト取得＋コーパス復元 | CPU (4c/16G) | 1800s | $0.16 | ~$0.12 |
| 1 | `s3_cuda_regression` | 回収実装 CUDA 回帰テスト＋ロード/Resume 検証 | `A10` (4c/32G) | 1500s | $0.60 | ~$0.40 |
| 2a | `s1_qwen35_9b_e2e_smoke` | `Qwen3.5-9B` E2E スモーク (2K/4K) | `A100-80GB` (8c/64G) | 900s | $0.90 | ~$0.45 |
| 2b | `s1_qwen35_9b_e2e_formal` | `Qwen3.5-9B` E2E 正式計測 (2K–32K, 4 条件) | `A100-80GB` (8c/64G) | 2700s | $2.68 | ~$1.90 |
| 3a | `s2_profile_stages_a10` | 15 項目分離プロファイル (0.6B/0.8B/1.7B) | `A10` (4c/32G) | 1800s | $0.72 | ~$0.55 |
| 3b | `s2_profile_stages_9b` | 15 項目分離プロファイル (`Qwen3.5-9B`) | `A100-80GB` (8c/64G) | 1500s | $1.49 | ~$1.10 |
| 4 | `a5_static_cuda_graph_val` | StaticCache＋CUDA Graph 実モデル検証 | `A10` (4c/32G) | 1200s | $0.48 | ~$0.35 |
| 5 | `a1_lfm3_layer18_diag` | `LFM3` Layer 18 保護・Gate-aware Oracle 診断 | `A10` (4c/32G) | 1800s | $0.72 | ~$0.55 |
| 6 | `blackwell_verify` | Blackwell (`RTX-PRO-6000`) 検証 (`D=512`/KIVI/Graph) | `RTX-PRO-6000` (8c/64G) | 1800s | $2.14 | ~$1.60 |
| — | 予備枠 | GAD+Recall 短時間検証 / `D=512` / INT8 TC / Gemma 4 E2B 先行診断 | 逐次選定 | — | — | ~$12–$18 残枠 |
| **合計** | **第 1 波（0〜6）** | — | — | — | **最大 $9.89** | **想定 ~$7.02** |

※ 第 1 波（項目 0〜6）をすべて timeout 上限まで使い切っても **$9.89**（無料枠 $30.00 の約 33%）に収まり、残枠 **~$20.11** を結果に応じた第 2 波（GAD＋Recall 統合蒸留の短時間検証、`D=512` Sparse Decode、INT8 Tensor Core Indexer、Gemma 4 E2B 通常/QAT 先行診断）へ配分できます。

## 5. 実行・成果物回収コマンド（承認後に実行）
```bash
# 0. チェックポイントの選択転送（SHA-256 事前検証）
python scripts/modal/stage_checkpoints.py --experiment s3_cuda_regression --dry-run
python scripts/modal/stage_checkpoints.py --experiment s3_cuda_regression

# 1. CPU 事前準備（モデル・コーパス）
modal run scripts/modal/app.py --experiment prep_models_and_corpus

# 2. CUDA 回帰テスト (A10)
modal run scripts/modal/app.py --experiment s3_cuda_regression

# 3. Qwen3.5-9B E2E スモーク (A100-80GB)
modal run scripts/modal/app.py --experiment s1_qwen35_9b_e2e_smoke

# 4. 成果物と Cost Ledger のローカル回収
python scripts/modal/fetch_artifacts.py --experiment s3_cuda_regression --run-id <RUN_ID>
```

## 6. 既知の制約と運用規律
- `@app.function()` は全関数で `retries=0, max_containers=1, min_containers=0, scaledown_window=30` を固定し、並列起動・自動リトライ・ウォーム保持を禁止する。
- Volume 書き込みは `try/finally` で必ず `volume.commit()` を実行し、完了後は速やかに `fetch_artifacts.py` でローカル `runs/phase8_modal/` へ回収する。
- ローカル PC (`RUMIA-VIVOBOOK`) には `torch`/`triton`/`pytest`/`modal` が未導入のため、数値・ロード・Resume 検証はすべて Modal 上の `s3_cuda_regression` が初回実機検証となる。
