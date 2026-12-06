set -euo pipefail
export HF_HOME=/workspace/.hf_home
export HF_HUB_OFFLINE=1
export PYTHONPATH=/workspace/HHSA/src
PY=/workspace/venv/bin/python
cd /workspace/HHSA
mkdir -p runs/phase7_mi300x /workspace/logs

echo "=== [Step 0a.1] $(date -u +%FT%TZ) Qwen3-0.6B 16K Budget-vs-Indexer Diagnostic (K=256/512/1024/2048) ==="
$PY -m hhsa.eval.diag_16k_budget \
  --model-root /workspace/model \
  --p3-checkpoint runs/phase3_qsa/p3_r4_qsa_5m_s42/indexer.pt \
  --p4b-checkpoint runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt \
  --seq-len 16384 --max-docs 11 --budgets 256,512,1024,2048 \
  --out runs/phase7_mi300x/qwen3_16k_budget_diag_s42.json

echo "=== [Step 0a.2] $(date -u +%FT%TZ) Qwen3-0.6B Baseline E2E Benchmark (Dense SDPA vs HHSA dense_mask vs HHSA triton, p5_selective_reuse_g4) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --model-root /workspace/model \
  --mode phase5 \
  --follower-mode reindex \
  --reuse-layers 1,5,7,9,10,13,14,15,17,19,21,22,23,27 \
  --group-size 4 --candidate-budget 2048 --token-budget 512 --block-size 4 --mandatory-sink-blocks 1 \
  --checkpoint runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 --length 16384 \
  --gen-tokens 128 --warmup 5 --repeats 20 --seed 42 \
  --out runs/phase7_mi300x/e2e_bench_qwen3_06b_p5_s42.json

echo "=== [Step 0a COMPLETE] $(date -u +%FT%TZ) ==="