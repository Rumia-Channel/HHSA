set -euo pipefail
export HF_HOME=/workspace/.hf_home
export HF_HUB_OFFLINE=1
export PYTHONPATH=/workspace/HHSA/src
PY=/workspace/venv/bin/python
cd /workspace/HHSA
mkdir -p runs/phase7_mi300x /workspace/logs

echo "=== [0.1] Install python3.12-dev and verify Triton on ROCm 10.2 ==="
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12-dev >/dev/null
$PY -m pytest -q tests/test_triton_sparse.py

echo "=== [0.2] Phase 7 Portability (BF16) on MI300X ROCm 10.2 ==="
for h in qwen35 lfm3 qwen35-9b; do
  echo "--- portability: $h ---"
  $PY -m hhsa.eval.phase7_portability "$h" \
    --model-root /workspace/model \
    --dev-corpus data/eval_corpus_v1 \
    --device cuda \
    --run-dir "runs/phase7_mi300x/${h}_portability_s42" || echo "WARN: portability $h exited $?"
done

echo "=== [1a] G4 Arbitrary Layer-Pair Diagnostics ==="
$PY -m hhsa.eval.hybrid_group_diagnostics \
  --host qwen35 --model-root /workspace/model --corpus data/eval_corpus_v1 \
  --pair 7:11 --pair 7:15 \
  --out runs/phase7_mi300x/g4_pairs_qwen35.json
$PY -m hhsa.eval.hybrid_group_diagnostics \
  --host qwen35-9b --model-root /workspace/model --corpus data/eval_corpus_v1 \
  --pair 7:11 --pair 7:15 --pair 23:27 \
  --out runs/phase7_mi300x/g4_pairs_qwen35_9b.json
$PY -m hhsa.eval.hybrid_group_diagnostics \
  --host lfm3 --model-root /workspace/model --corpus data/eval_corpus_v1 \
  --pair 10:22 --pair 6:10 --pair 6:14 \
  --out runs/phase7_mi300x/g4_pairs_lfm3.json

echo "=== [1b] LFM3 Frozen Dev JA 33-doc 4K (K=512 & K=1024) + Qwen3.5-9B Frozen Dev 4K ==="
$PY - <<'PY'
import hashlib, json
from pathlib import Path
src = Path("data/eval_corpus_v1/dev.jsonl")
out_dir = Path("runs/phase7_mi300x/derived")
out_dir.mkdir(parents=True, exist_ok=True)
ja_out = out_dir / "ja_dev.jsonl"
bal_out = out_dir / "balanced_dev_30.jsonl"
ja_lines, by_dom = [], {"en": [], "ja": [], "code": []}
for line in src.read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row["domain"] == "ja":
        ja_lines.append(line)
    if len(by_dom.get(row["domain"], [])) < 10:
        by_dom[row["domain"]].append(line)
ja_out.write_text("\n".join(ja_lines) + "\n", encoding="utf-8")
bal_lines = [l for d in ("en", "ja", "code") for l in by_dom[d]]
bal_out.write_text("\n".join(bal_lines) + "\n", encoding="utf-8")
for p, n in [(ja_out, len(ja_lines)), (bal_out, len(bal_lines))]:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print(f"Created {p} ({n} docs, sha256={h})")
PY

$PY -m hhsa.eval.hybrid_quality lfm3 \
  --model-root /workspace/model \
  --corpus runs/phase7_mi300x/derived/ja_dev.jsonl \
  --length 4096 --mode block-oracle --budget 512 --block-size 4 \
  --run-dir runs/phase7_mi300x/lfm3_frozen_dev_ja_4k_k512_s42

$PY -m hhsa.eval.hybrid_quality lfm3 \
  --model-root /workspace/model \
  --corpus runs/phase7_mi300x/derived/ja_dev.jsonl \
  --length 4096 --mode block-oracle --budget 1024 --block-size 4 \
  --run-dir runs/phase7_mi300x/lfm3_frozen_dev_ja_4k_k1024_s42

$PY -m hhsa.eval.hybrid_quality qwen35-9b \
  --model-root /workspace/model \
  --corpus runs/phase7_mi300x/derived/balanced_dev_30.jsonl \
  --length 4096 --mode token-oracle --mode block-oracle --budget 512 --block-size 4 \
  --run-dir runs/phase7_mi300x/qwen35_9b_frozen_dev_4k_s42

echo "=== [1c] MI300X ROCm 10.2 Triton Kernel Benchmarks (4 geometries, 2K/8K/16K + Graph Decode) ==="
$PY -m hhsa.eval.kernel_benchmark --geometry 16 8 128 --length 2048 --length 8192 --length 16384 --graph-decode --allow-sdpa-fallback --out runs/phase7_mi300x/kernel_bench_qwen3_06b.json
$PY -m hhsa.eval.kernel_benchmark --geometry 8 2 256 --length 2048 --length 8192 --length 16384 --graph-decode --allow-sdpa-fallback --out runs/phase7_mi300x/kernel_bench_qwen35_08b.json
$PY -m hhsa.eval.kernel_benchmark --geometry 16 4 128 --length 2048 --length 8192 --length 16384 --graph-decode --allow-sdpa-fallback --out runs/phase7_mi300x/kernel_bench_lfm3_17b.json
$PY -m hhsa.eval.kernel_benchmark --geometry 16 4 256 --length 2048 --length 8192 --length 16384 --graph-decode --allow-sdpa-fallback --out runs/phase7_mi300x/kernel_bench_qwen35_9b.json

echo "=== [1d] Recall-Grid Oracle Baselines (dev_E EN+JA 4K/8K, 48 items/len screen) ==="
for h in qwen35 lfm3; do
  $PY -m hhsa.eval.hybrid_recall "$h" \
    --model-root /workspace/model \
    --data data/recall_grid/dev_E_en_4k8k_s42.jsonl.gz \
    --mode block-oracle --budget 512 --block-size 4 --max-items-per-length 48 \
    --run-dir "runs/phase7_mi300x/${h}_recall_E_en_oracle_s42"
  $PY -m hhsa.eval.hybrid_recall "$h" \
    --model-root /workspace/model \
    --data data/recall_grid/dev_E_ja_4k8k_s42.jsonl.gz \
    --mode block-oracle --budget 512 --block-size 4 --max-items-per-length 48 \
    --run-dir "runs/phase7_mi300x/${h}_recall_E_ja_oracle_s42"
done
echo "=== STAGE 0+1 COMPLETE ==="