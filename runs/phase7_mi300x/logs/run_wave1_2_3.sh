#!/usr/bin/env bash
set -u -o pipefail

export PYTHONPATH=/workspace/HHSA/src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

PY=/workspace/venv/bin/python
MODEL_ROOT=/workspace/model
P4B_CKPT=/workspace/HHSA/runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt
REUSE_LAYERS="1,5,7,9,10,13,14,15,17,19,21,22,23,27"

cd /workspace/HHSA

echo "=== [WAVE 1-2-3 START] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

echo "=== [W1.0] ROCm 10.2 Pytest (Wave 1a/1c + D1 resume + Phase 6 KIVI + Triton E2E) ==="
$PY -m pytest \
  tests/test_wave1_fast_runtime.py \
  tests/test_wave1_hybrid_runtime.py \
  tests/test_training_resume.py \
  tests/test_phase6_kivi.py \
  tests/test_phase6_kv_opt.py \
  tests/test_e2e_sparse_integration.py \
  tests/test_profile_stages.py \
  -q || { echo "PYTEST FAILED"; exit 1; }

echo "=== [W1.1a] A/B Step 1: True Triton Legacy (post qwen3.py eval-mode fix, fast_runtime=False) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.profile_stages \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 --follower-mode reindex --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --length 2048 --length 4096 --length 8192 --length 16384 \
  --decode-steps 8 --warmup 2 --repeats 5 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_mi300x/stage_profile_qwen3_06b_p5_triton_fixed_s42.json || echo "[W1.1a FAILED rc=$?]"

echo "=== [W1.1b] A/B Step 2: + Wave 1a (--fast-runtime --no-strict-validation) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.profile_stages \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 --follower-mode reindex --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --fast-runtime --no-strict-validation \
  --length 2048 --length 4096 --length 8192 --length 16384 \
  --decode-steps 8 --warmup 2 --repeats 5 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_mi300x/stage_profile_qwen3_06b_p5_fast_s42.json || echo "[W1.1b FAILED rc=$?]"

echo "=== [W1.1c] A/B Step 3: + Wave 1c K-1 (--prefill-mode dense_sdpa) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.profile_stages \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 --follower-mode reindex --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa \
  --length 2048 --length 4096 --length 8192 --length 16384 \
  --decode-steps 8 --warmup 2 --repeats 5 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_mi300x/stage_profile_qwen3_06b_p5_fast_hybrid_s42.json || echo "[W1.1c FAILED rc=$?]"

echo "=== [W1.1d] A/B Step 4: + Wave 1c J3-BF16 (--indexer-dtype bfloat16) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.profile_stages \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 --follower-mode reindex --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --length 2048 --length 4096 --length 8192 --length 16384 \
  --decode-steps 8 --warmup 2 --repeats 5 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_mi300x/stage_profile_qwen3_06b_p5_fast_hybrid_bf16_s42.json || echo "[W1.1d FAILED rc=$?]"

echo "=== [W1.2a] Official Uninstrumented E2E 2K-32K (Wave 1a+1c Hybrid FP32 Indexer, AGENTS §13) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 --follower-mode reindex --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype float32 \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 5 --repeats 20 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_mi300x/e2e_bench_qwen3_06b_p5_fast_hybrid_s42.json || echo "[W1.2a FAILED rc=$?]"

echo "=== [W1.2b] Official Uninstrumented E2E 2K-32K (Wave 1a+1c Hybrid BF16 Indexer, AGENTS §13) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 --follower-mode reindex --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 5 --repeats 20 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_mi300x/e2e_bench_qwen3_06b_p5_fast_hybrid_bf16_s42.json || echo "[W1.2b FAILED rc=$?]"

echo "=== [W3.1] Phase 6 E2-KIVI (K8V8/K8V4/K4V4) + E1 V-only Sharing $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.phase6_eval \
  --config configs/phase6.yaml \
  --checkpoint "$P4B_CKPT" \
  --model-root "$MODEL_ROOT" \
  --run-dir runs/phase6_kv_opt/p6_kivi_vonly_s42 \
  --arm p6c_kivi_k8v8_g64_w128 \
  --arm p6c_kivi_k8v4_g64_w128 \
  --arm p6c_kivi_k4v4_g64_w128 \
  --arm p6a_vonly_g2 \
  --arm p6a_vonly_w12_g2 \
  --seed 42 || echo "[W3.1 FAILED rc=$?]"

echo "=== [W2.1a] R2 Qwen3.5-0.8B Independent r=4 QSA Training (5M tokens, D1 strict-resume) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.training.distillation \
  --config configs/phase3_qwen35.yaml \
  --host qwen35 \
  --model-root "$MODEL_ROOT" \
  --run-id r2_qwen35_08b_5m_s42 \
  --max-tokens 5000000 \
  --seed 42 \
  --out-dir runs/phase7_mi300x/r2_qwen35_08b_5m_s42 \
  --no-val-during-train \
  --device cuda || echo "[W2.1a FAILED rc=$?]"

echo "=== [W2.1b] C1/C2 Qwen3.5-0.8B Eval: Independent QSA vs Selective Layer Sharing (11:7,19:15,23:15) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.hybrid_quality qwen35 \
  --model-root "$MODEL_ROOT" \
  --run-dir runs/phase7_mi300x/r2_qwen35_08b_eval_s42 \
  --checkpoint runs/phase7_mi300x/r2_qwen35_08b_5m_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 \
  --max-docs 20 \
  --mode indexer --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --follower-to-leader "11:7,19:15,23:15" \
  --device cuda --dtype bfloat16 || echo "[W2.1b FAILED rc=$?]"

echo "=== [W2.1c] R2 LFM3-1.7B Independent r=4 QSA Training (5M tokens, D1 strict-resume) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.training.distillation \
  --config configs/phase3_lfm3.yaml \
  --host lfm3 \
  --model-root "$MODEL_ROOT" \
  --run-id r2_lfm3_17b_5m_s42 \
  --max-tokens 5000000 \
  --seed 42 \
  --out-dir runs/phase7_mi300x/r2_lfm3_17b_5m_s42 \
  --no-val-during-train \
  --device cuda || echo "[W2.1c FAILED rc=$?]"

echo "=== [W2.1d] C1/C2 LFM3-1.7B Eval: Independent QSA vs Selective Layer Sharing (6:2,14:10,22:10) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.hybrid_quality lfm3 \
  --model-root "$MODEL_ROOT" \
  --run-dir runs/phase7_mi300x/r2_lfm3_17b_eval_s42 \
  --checkpoint runs/phase7_mi300x/r2_lfm3_17b_5m_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 \
  --max-docs 20 \
  --mode indexer --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --follower-to-leader "6:2,14:10,22:10" \
  --device cuda --dtype bfloat16 || echo "[W2.1d FAILED rc=$?]"

echo "=== [W2.2] G2 Long-Context Recall-Specialized Distillation Arm B-F (Qwen3-0.6B, 1M/arm) $(date -u +%H:%M:%SZ) ==="
for ARM in arm_B_general_kl arm_C_mix_kl arm_D_mix_answer arm_E_mix_answer_margin arm_F_mix_answer_margin_rkl; do
  echo "--- Training G2 $ARM $(date -u +%H:%M:%SZ) ---"
  $PY -m hhsa.training.recall_distillation \
    --config configs/recall_distill.yaml \
    --arm "$ARM" \
    --resume "$P4B_CKPT" \
    --model-root "$MODEL_ROOT" \
    --run-dir "runs/phase7_mi300x/g2_${ARM}_s42" \
    --seed 42 || echo "[G2 $ARM FAILED rc=$?]"
done

echo "--- Evaluating G2 Arms A-F (N=4K,8K,16K + Passkey + Recall-grid) $(date -u +%H:%M:%SZ) ---"
$PY -m hhsa.eval.eval_g2_ablation \
  --model-root "$MODEL_ROOT" \
  --arm "arm_A_parent=${P4B_CKPT}" \
  --arm "arm_B_general_kl=runs/phase7_mi300x/g2_arm_B_general_kl_s42/indexer.pt" \
  --arm "arm_C_mix_kl=runs/phase7_mi300x/g2_arm_C_mix_kl_s42/indexer.pt" \
  --arm "arm_D_mix_answer=runs/phase7_mi300x/g2_arm_D_mix_answer_s42/indexer.pt" \
  --arm "arm_E_mix_answer_margin=runs/phase7_mi300x/g2_arm_E_mix_answer_margin_s42/indexer.pt" \
  --arm "arm_F_mix_answer_margin_rkl=runs/phase7_mi300x/g2_arm_F_mix_answer_margin_rkl_s42/indexer.pt" \
  --lengths 4096,8192,16384 \
  --max-docs 16 \
  --budget 512 \
  --recall-data data/recall_grid/dev_E_en_4k8k_s42.jsonl.gz \
  --recall-max-items 64 \
  --out runs/phase7_mi300x/g2_ablation_qwen3_06b_s42.json || echo "[W2.2 EVAL FAILED rc=$?]"

echo "=== [WAVE 1-2-3 DONE] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
