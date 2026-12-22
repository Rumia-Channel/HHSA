# 2026-12-22 上流統合・研究資産保全監査（`repo_integration_20261222`）

## 位置づけ
- 本記録は **リポジトリ保守・研究来歴の監査記録**であり、新しい科学的仮説、学習、評価、Gate 判定ではない。
- 事後記録である。以下の目的・仮説・受入条件は取り込み前に実行した作業手順を明文化したもので、事前登録された研究仮説ではない。
- 計算費用は **$0.00**。GPU・VM・有料 API・学習・モデル推論・外部データ取得は一切実施していない。ローカル CPU の Git 操作と pytest のみ。

## 目的
2026-12-11 時点のローカル `master`（`2d19315`、未コミットの台帳追記と未追跡ログを保持）に、2026-12-21 時点の `origin/master`（`cf1b7fc`）を、既存研究資産・ローカル変更・過去の実験結果を失わずに取り込む。

## 仮説（保守上の作業仮説）と受入条件
| ID | 作業仮説 | 受入条件（取り込み前に固定した手順） | 結果 |
|---|---|---|---|
| C1 | ローカル HEAD は上流の祖先で、巻き戻しや再適用は不要 | `git merge-base --is-ancestor 2d19315 origin/master` が成功し 3 ローカルコミットが上流に到達可能 | **PASS**（ahead/behind 0/0、fast-forward のみ） |
| C2 | ローカルで追記された台帳行は上流の最新版に包含される | ローカル版・作業ツリー版の全行が上流版に存在 | **PASS**（2 台帳ともローカル 20 行 → 上流 110 行、欠落 0） |
| C3 | 台帳以外の未追跡研究ログを変更しない | 取り込み前後でパス・SHA-256・件数が一致 | **PASS**（25 件中 1 件は上流で追跡化された台帳、残り 24 件は欠落 0・ハッシュ変化 0） |
| C4 | コード・モデル・評価データ・実験結果・Gate を変更しない | tracked 差分が台帳 1 ファイルのみで、ソース・設定・テストの変更なし | **PASS** |
| C5 | 既存ローカル機能が上流最新版でも動く | ローカルで変更した Stage B / P0 最適化のテストが成功 | **PASS**（24 passed） |
| C6 | 上流最新版の全 CPU テストがこの環境で再現できる | 全件 pytest が完走 | **未確認（FAIL ではなく未完了）**。下記の既存環境依存と上流テスト不整合により完走できず |

## 取り込み前後
| 項目 | 取り込み前 | 取り込み後 |
|---|---|---|
| `HEAD` | `2d19315a111c4e7ab0c8c0af4fc0a6395ea710a6` | `cf1b7fc5129416241a14796fb06413886181a7a8`（`origin/master` と同一） |
| `origin/master` との差 | behind 153, ahead 0 | ahead 0, behind 0 |
| ローカルコミット | `db73ecd`, `bd2a0b2`, `2d19315` | 3 件とも上流履歴に包含 |
| tracked 未コミット | `runs/phase8_modal/cost_ledger.jsonl` に 1 行追記 | 上流版に同一行が包含、差分 0 |
| 未追跡 | 25 ファイル（台帳 volume 1 件を含む） | 24 ファイル（台帳 volume は上流で tracked 化） |

### 台帳の照合（実測）
- `runs/phase8_modal/cost_ledger.jsonl`: 取り込み前ローカル 20 行（追記は `s1_stage_b_opt_smoke_20261211T075851Z`、status `ok`）→ 上流 110 行。ローカル全 20 行は上流に存在し、欠落 0。ローカル版 SHA-256 `36afc101e848eb7968f5086fc24ceac656e0a783b02079d144a898986252a8a2`。
- `runs/phase8_modal/cost_ledger_volume.jsonl`: 取り込み前は未追跡のローカル 20 行 → 上流で tracked の 110 行。ローカル全 20 行は上流に存在し、欠落 0。ローカル版 SHA-256 `31417dfa048712e7da609b4af542c8011909d5221daae1f56396ff1b215cadd1`。
- 取り込み前の完全な未追跡一覧とハッシュ、ローカル台帳差分、2 台帳のスナップショットを `pre_state/` に保存した。

## 変更箇所
- Git: `git merge --ff-only origin/master` により `master` を `2d19315` から `cf1b7fc` へ fast-forward。新しい merge/rebase コミットなし。ソースコード・テスト・設定・データ・既存実験結果の内容変更なし。
- 研究管理: 本ディレクトリ `runs/repo_integration_20261222/` を追加し、`STATUS.md` に本監査記録と未解決事項を追記。
- 事前保全: `.git/hhsa-pre-ff-backup-20261222-110457/` に取り込み前の台帳コピー・patch・dirty manifest を保存（研究記録として本ディレクトリへ複製済み）。

## 検証コマンドと結果（2026-12-22, Asia/Tokyo）
環境: Windows, Python `3.14.9`, `torch 2.15.0+xpu`（`cuda.is_available() == False`）, pytest `9.2.0`, `.venv` に `scipy` 未導入。

1. Git 到達性・整合性
```powershell
git fetch origin --prune
git rev-list --left-right --count HEAD...origin/master   # 取り込み前 0 153 / 後 0 0
git merge-base --is-ancestor 2d19315a111c4e7ab0c8c0af4fc0a6395ea710a6 HEAD  # exit 0
git merge --ff-only origin/master                        # exit 0, Updating 2d19315..cf1b7fc
git fsck --connectivity-only --no-progress               # exit 0
```
結果: **PASS**。取り込み後の `git status --porcelain=v1` は既存未追跡ログ 24 件のみで tracked 差分 0。

2. ローカルで変更した機能の回帰テスト
```powershell
.venv\Scripts\python.exe -m pytest tests/test_stage_b_optimized.py tests/test_p0_runtime_optimization.py -q --disable-warnings -o console_output_style=classic
```
結果: **24 passed, 1 warning in 13.42s**（exit 0）。ログ: `pytest_local_stage_b_p0.log`。

3. 上流の runtime audit テスト
```powershell
.venv\Scripts\python.exe -m pytest tests/test_p0_runtime_audit_and_int8_kivi.py -q --disable-warnings -o console_output_style=classic --tb=short
```
結果: **3 failed, 7 passed in 6.48s**（exit 1）。ログ: `pytest_upstream_runtime_audit.log`。
- 失敗はすべて上流 HEAD の `StaticFusedSparseBackend.runtime_audit()` が読む `self.kivi_kernel_variant` に対し、テストヘルパー `_bare_backend()` が `object.__new__` で生成したモックへ当該属性を設定していないことによる `AttributeError`。
- 失敗テスト: `test_runtime_audit_reports_applied_kc_int8_kivi_splitk_memory_and_no_silent_fallback`, `test_runtime_audit_detects_bf16_dual_retention_and_does_not_invent_kivi_measurements`, `test_runtime_dispatch_checks_apply_independently_of_skip_speed_and_reject_bf16_leader_calls`。
- 追跡ファイルは上流 `cf1b7fc` と同一で、本統合作業はコードを変更していない。上流 HEAD 側の既存テスト不整合として未解決のまま記録し、本保守作業では修正・Gate 変更・結果の書き換えを行わない。

4. 全件 pytest（試行）
```powershell
.venv\Scripts\python.exe -m pytest -q --disable-warnings -o console_output_style=classic
```
結果: **collection error 5 件で中断（exit 2）**。原因は全て現在の `.venv` に `scipy` がなく、以下の 5 モジュールが `ModuleNotFoundError: No module named 'scipy'` で収集に失敗したため。ログ: `pytest_full_collection.log`。
- `tests/test_external_review_and_r9_r13.py`
- `tests/test_p0_pre_gpu_gates.py`
- `tests/test_r14_r17_pre_gpu_checks.py`
- `tests/test_r1_r6_research_suite.py`
- `tests/test_r24_r29_pre_gpu_checks.py`
なお `scipy` を除外した残り全件の再実行はローカル検証時間内に完走せず、プロセスを停止した。**残り全件の合否は未確認**であり、pass/fail を主張しない。

## 成果物
- `manifest.json`: 上記の機械可読な来歴（コミット、ハッシュ、検証結果、未解決事項）。
- `pre_state/dirty_manifest.json`: 取り込み前の dirty 26 エントリのパス・サイズ・SHA-256。
- `pre_state/local_tracked.patch`: 取り込み前のローカル tracked 差分。
- `pre_state/cost_ledger.local.jsonl`, `pre_state/cost_ledger_volume.local-untracked.jsonl`: 取り込み前台帳スナップショット。
- `pytest_local_stage_b_p0.log`, `pytest_upstream_runtime_audit.log`, `pytest_full_collection.log`: 上記実行ログ。

## 未解決事項
1. 上流 `cf1b7fc` の `tests/test_p0_runtime_audit_and_int8_kivi.py` に、bare backend fixture と新属性 `kivi_kernel_variant` の不整合による 3 件の既存失敗。
2. 現行 `.venv` に `scipy` がなく 5 テストモジュールが収集不能。`pyproject.toml` の依存宣言にも `scipy` がない。全件 CPU テストは本セッションで再検証未完了。
3. 上記 2 点は科学的 Gate や既存実験の成否とは独立。修正する場合も別コミット・別記録とし、過去の結果や Gate を書き換えない。

## 次の最小タスク
研究本線（GPU 学習・評価）とは分離し、まず上流 bare backend テストの属性不整合を最小再現付きで独立レビューする。次に `scipy` の研究用依存をどう扱うか（開発環境追加か、テストの optional skip か、依存宣言更新か）を決め、非 GPU・別コミットで修正して全 CPU テストを再実行する。本記録では未修正・未検証のまま明示的に保留する。
