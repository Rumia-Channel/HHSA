#!/usr/bin/env bash
set -u -o pipefail

export PYTHONPATH=/workspace/HHSA/src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

PY=/workspace/venv/bin/python
MODEL_ROOT=/workspace/model
P3_CKPT=/workspace/HHSA/runs/phase3_qsa/p3_r4_qsa_5m_s42/indexer.pt
P4B_CKPT=/workspace/HHSA/runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt
REUSE_LAYERS="1,5,7,9,10,13,14,15,17,19,21,22,23,27"

cd /workspace/HHSA

echo "=== [WAVE 0 START] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
ls -la "$P3_CKPT" "$P4B_CKPT"

echo "=== [W0.0] Pytest sanity on MI300X ==="
$PY -m pytest tests/test_phase6_kv_opt.py tests/test_profile_stages.py -q || { echo "PYTEST FAILED"; exit 1; }

echo "=== [W0.1] Directive 5.1 Stage-Breakdown Profiler (Qwen3-0.6B Phase5 14-layer) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.profile_stages \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 \
  --follower-mode reindex \
  --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --length 2048 --length 4096 --length 8192 --length 16384 \
  --decode-steps 8 --warmup 2 --repeats 5 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_mi300x/stage_profile_qwen3_06b_p5_s42.json || echo "[W0.1 FAILED rc=$?]"

echo "=== [W0.2] E2E Uninstrumented Benchmark (Qwen3-0.6B Phase5 14-layer, AGENTS §13) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 \
  --follower-mode reindex \
  --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --length 2048 --length 4096 --length 8192 --length 16384 \
  --gen-tokens 128 --warmup 5 --repeats 20 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_mi300x/e2e_bench_qwen3_06b_p5_s42.json || echo "[W0.2 FAILED rc=$?]"

echo "=== [W0.3] Phase 6 (6b compressed & 6a shared on exact 14-layer p5_selective_reuse_g4) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.phase6_eval \
  --config configs/phase6.yaml \
  --checkpoint "$P4B_CKPT" \
  --model-root "$MODEL_ROOT" \
  --run-dir runs/phase6_kv_opt/p6_6b_6a_s42 \
  --arm p6b_compress_r2_w512 \
  --arm p6b_compress_r4_w512 \
  --arm p6b_compress_r4_w256 \
  --arm p6a_shared_g2 \
  --arm p6a_shared_w12_g2 \
  --seed 42 || echo "[W0.3 FAILED rc=$?]"

echo "=== [W0.4] 16K Budget Diag (K=256,512,1024,2048 complete JSON on exact 14-layer p5) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.diag_16k_budget \
  --model-root "$MODEL_ROOT" \
  --p3-checkpoint "$P3_CKPT" \
  --p4b-checkpoint "$P4B_CKPT" \
  --budgets 256,512,1024,2048 \
  --out runs/phase7_mi300x/qwen3_16k_budget_diag_s42.json || echo "[W0.4 FAILED rc=$?]"

echo "=== [WAVE 0 DONE] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
