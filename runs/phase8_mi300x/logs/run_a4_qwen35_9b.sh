#!/usr/bin/env bash
set -u -o pipefail

export HOME=/root
export PATH=/root/.local/bin:/opt/rocm/core-10.2/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HF_HOME=/workspace/.hf_home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace/HHSA/src

cd /workspace/HHSA
PY=/workspace/venv/bin/python
mkdir -p runs/phase8_mi300x /workspace/logs

echo "=== [A4.0] Stage 0 Portability Smoke on Qwen3.5-9B-Base $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
$PY -m hhsa.eval.phase7_portability qwen35-9b \
  --device cuda --smoke-only \
  --model-root /workspace/model \
  --run-dir runs/phase8_mi300x/qwen35_9b_portability_s42 || echo "[A4.0 FAILED rc=$?]"

echo "=== [A4.1] Qwen3.5-9B-Base 5M r=4 QSA Indexer Distillation (seed 42, D1 strict-resume) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
$PY -m hhsa.training.distillation \
  --config configs/phase3_qwen35_9b.yaml \
  --host qwen35-9b \
  --model-root /workspace/model \
  --run-id r2_qwen35_9b_5m_s42 \
  --max-tokens 5000000 \
  --seed 42 \
  --out-dir runs/phase8_mi300x/r2_qwen35_9b_5m_s42 \
  --no-val-during-train \
  --device cuda || echo "[A4.1 FAILED rc=$?]"

echo "=== [A4.2] Qwen3.5-9B-Base Dev Quality Eval: Independent vs Uniform g=2 (2K/4K/8K) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
$PY -m hhsa.eval.hybrid_quality qwen35-9b \
  --model-root /workspace/model \
  --split dev \
  --run-dir runs/phase8_mi300x/r2_qwen35_9b_eval_g2_s42 \
  --checkpoint runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 \
  --max-docs 20 \
  --group-size 2 \
  --mode indexer --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --device cuda --dtype bfloat16 || echo "[A4.2 FAILED rc=$?]"

echo "=== [A4.3] Qwen3.5-9B-Base Dev Quality Eval: Selective Layer Sharing 11:7,19:15,23:15,31:27 (2K/4K/8K) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
$PY -m hhsa.eval.hybrid_quality qwen35-9b \
  --model-root /workspace/model \
  --split dev \
  --run-dir runs/phase8_mi300x/r2_qwen35_9b_eval_sel_s42 \
  --checkpoint runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 \
  --max-docs 20 \
  --follower-to-leader 11:7,19:15,23:15,31:27 \
  --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --device cuda --dtype bfloat16 || echo "[A4.3 FAILED rc=$?]"

echo "=== [A4.4] Qwen3.5-9B-Base Official 2K-32K E2E Speed & VRAM Benchmark $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --host qwen35-9b \
  --model-root /workspace/model \
  --mode phase5 --group-size 2 --follower-mode reindex \
  --checkpoint runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --skip-dense-mask \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 3 --repeats 10 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase8_mi300x/e2e_bench_qwen35_9b_hybrid_bf16_s42.json || echo "[A4.4 FAILED rc=$?]"

echo "=== [A4_9B_PIPELINE_DONE] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
