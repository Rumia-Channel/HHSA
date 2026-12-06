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
QWEN3_DIR=/workspace/model/Qwen/Qwen3-0.6B-Base/da87bfb608c14b7cf20ba1ce41287e8de496c0cd
P4B_CKPT=/workspace/HHSA/runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt

cd /workspace/HHSA
mkdir -p runs/phase7_final_test

echo "=== [SEALED TEST.JSONL FINAL EVALUATION START] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
sha256sum data/eval_corpus_v1/test.jsonl

echo "=== [T1] Qwen3-0.6B Wave 1 + Phase 5 6-Arm Final Sealed Test (2K/4K/8K, max-docs 40) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.wave1_quality_check \
  --model-root "$QWEN3_DIR" \
  --checkpoint "$P4B_CKPT" \
  --split test \
  --lengths 2048,4096,8192 \
  --max-docs 40 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_final_test/qwen3_06b_wave1_p5_sealed_test_s42.json || echo "[T1 FAILED rc=$?]"

echo "=== [T2] Qwen3-0.6B Phase 6 Gate 6 KIVI Final Sealed Test (K8V8/K8V4/K4V4, 2K/4K/8K) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.phase6_eval \
  --config configs/phase6.yaml \
  --checkpoint "$P4B_CKPT" \
  --model-root "$MODEL_ROOT" \
  --split test \
  --arm p6c_kivi_k8v8_g64_w128 \
  --arm p6c_kivi_k8v4_g64_w128 \
  --arm p6c_kivi_k4v4_g64_w128 \
  --seed 42 \
  --run-dir runs/phase7_final_test/qwen3_06b_phase6_kivi_sealed_test_s42 || echo "[T2 FAILED rc=$?]"

echo "=== [T3] Qwen3.5-0.8B (2nd Host, Hybrid GDN) Gate 7 Portability Final Sealed Test (2K/4K/8K) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.hybrid_quality qwen35 \
  --model-root "$MODEL_ROOT" \
  --split test \
  --run-dir runs/phase7_final_test/qwen35_08b_gate7_sealed_test_s42 \
  --checkpoint runs/phase7_mi300x/r2_qwen35_08b_5m_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 \
  --max-docs 24 \
  --mode indexer --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --follower-to-leader "11:7,19:15,23:15" \
  --device cuda --dtype bfloat16 || echo "[T3 FAILED rc=$?]"

echo "=== [T4] LFM3-1.7B (3rd Host) Gate 7 Portability Final Sealed Test (2K/4K/8K) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.hybrid_quality lfm3 \
  --model-root "$MODEL_ROOT" \
  --split test \
  --run-dir runs/phase7_final_test/lfm3_17b_gate7_sealed_test_s42 \
  --checkpoint runs/phase7_mi300x/r2_lfm3_17b_5m_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 \
  --max-docs 20 \
  --mode indexer --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --follower-to-leader "6:2,14:10,22:10" \
  --device cuda --dtype bfloat16 || echo "[T4 FAILED rc=$?]"

echo "=== [SEALED TEST.JSONL FINAL EVALUATION DONE] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
