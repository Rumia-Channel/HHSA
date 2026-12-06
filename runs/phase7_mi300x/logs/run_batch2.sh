set -euo pipefail
export HF_HOME=/workspace/.hf_home
export HF_HUB_OFFLINE=1
export PYTHONPATH=/workspace/HHSA/src
PY=/workspace/venv/bin/python
cd /workspace/HHSA
mkdir -p runs/phase6_kv_opt runs/phase7_mi300x /workspace/logs

echo "=== [2.1] Phase 6 Independent KV Optimizations (6a/6b/6c, seed 42, 2K/4K/8K) ==="
$PY -m hhsa.eval.phase6_eval \
  --config configs/phase6.yaml \
  --model-root /workspace/model \
  --checkpoint runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt \
  --seed 42 \
  --run-dir runs/phase6_kv_opt/p6_all_arms_s42

echo "=== [2.2] Phase 6 3-Seed Confirmation (s43, s44) + 16K on Passing Arms ==="
PASSING=$($PY -c "import json; d=json.load(open('runs/phase6_kv_opt/p6_all_arms_s42/phase6_results.json')); print(' '.join(d.get('passing_arms') or []))")
echo "Passing Phase 6 arms (s42): $PASSING"
if [ -n "$PASSING" ]; then
  ARM_FLAGS=""
  for a in $PASSING; do ARM_FLAGS="$ARM_FLAGS --arm $a"; done
  for s in 43 44; do
    $PY -m hhsa.eval.phase6_eval \
      --config configs/phase6.yaml \
      --model-root /workspace/model \
      --checkpoint "runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s${s}/indexer.pt" \
      --seed "$s" \
      $ARM_FLAGS \
      --run-dir "runs/phase6_kv_opt/p6_passing_s${s}"
  done
  $PY -m hhsa.eval.phase6_eval \
    --config configs/phase6.yaml \
    --model-root /workspace/model \
    --checkpoint runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt \
    --seed 42 --length 16384 \
    $ARM_FLAGS \
    --run-dir runs/phase6_kv_opt/p6_passing_16k_s42
fi

echo "=== [2.3] Qwen3-0.6B 16K Budget-vs-Indexer Diagnostic (K=256/512/1024/2048) ==="
$PY -m hhsa.eval.diag_16k_budget \
  --model-root /workspace/model \
  --p3-checkpoint runs/phase3_qsa/p3_r4_qsa_5m_s42/indexer.pt \
  --p4b-checkpoint runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt \
  --seq-len 16384 --max-docs 11 --budgets 256,512,1024,2048 \
  --out runs/phase7_mi300x/qwen3_16k_budget_diag_s42.json

echo "=== BATCH 2 COMPLETE ==="