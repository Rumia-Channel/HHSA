#!/usr/bin/env bash
set -u -o pipefail

export PYTHONPATH=/workspace/HHSA/src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/workspace/.hf_home
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

PY=/workspace/venv/bin/python
MODEL_ROOT=/workspace/model

cd /workspace/HHSA
mkdir -p runs/phase7_final_test

echo "=== [T3] Qwen3.5-0.8B (2nd Host, Hybrid GDN) FULL Sealed Test (2K/4K/8K, ALL eligible docs) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.hybrid_quality qwen35 \
  --model-root "$MODEL_ROOT" \
  --split test \
  --run-dir runs/phase7_final_test/qwen35_08b_gate7_sealed_test_s42 \
  --checkpoint runs/phase7_mi300x/r2_qwen35_08b_5m_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 \
  --mode indexer --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --follower-to-leader "11:7,19:15,23:15" \
  --device cuda --dtype bfloat16 || echo "[T3 FAILED rc=$?]"

echo "=== [T4] LFM3-1.7B (3rd Host) FULL Sealed Test (2K/4K/8K, ALL eligible docs) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.hybrid_quality lfm3 \
  --model-root "$MODEL_ROOT" \
  --split test \
  --run-dir runs/phase7_final_test/lfm3_17b_gate7_sealed_test_s42 \
  --checkpoint runs/phase7_mi300x/r2_lfm3_17b_5m_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 \
  --mode indexer --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --follower-to-leader "6:2,14:10,22:10" \
  --device cuda --dtype bfloat16 || echo "[T4 FAILED rc=$?]"

echo "=== [T3 + T4 FULL SEALED TEST DONE] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
