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

echo "=== [WAVE 2.1b/d + WAVE 3.2 REAL KIVI VRAM + WAVE 2.2 G2 START] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

echo "=== [W2.0] ROCm 10.2 Pytest (KIVI E3 E2E + Hybrid Quality + Recall Distillation + G2 Eval) ==="
$PY -m pytest \
  tests/test_hf_kivi_e2e.py \
  tests/test_hybrid_quality.py \
  tests/test_recall_distillation.py \
  tests/test_g2_eval.py \
  -q || { echo "PYTEST FAILED"; exit 1; }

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

echo "=== [W3.2a] Gate 6 REAL Peak VRAM & E2E: HFKiviDynamicCache kivi_k4v4 (3.35x, 2K-32K) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 --follower-mode reindex --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --kv-cache-mode kivi_k4v4 --kivi-group-size 64 --kivi-recent-window 128 --kivi-sink-tokens 4 \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 3 --repeats 10 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_kivi_k4v4_s42.json || echo "[W3.2a FAILED rc=$?]"

echo "=== [W3.2b] Gate 6 REAL Peak VRAM & E2E: HFKiviDynamicCache kivi_k8v4 (2.38x, 2K-32K) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 --follower-mode reindex --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --kv-cache-mode kivi_k8v4 --kivi-group-size 64 --kivi-recent-window 128 --kivi-sink-tokens 4 \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 3 --repeats 10 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_kivi_k8v4_s42.json || echo "[W3.2b FAILED rc=$?]"

echo "=== [W3.2c] Gate 6 REAL Peak VRAM & E2E: HFKiviDynamicCache kivi_k8v8 (1.88x, 2K-32K) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root "$MODEL_ROOT" \
  --mode phase5 --follower-mode reindex --reuse-layers "$REUSE_LAYERS" \
  --checkpoint "$P4B_CKPT" \
  --fast-runtime --no-strict-validation --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --kv-cache-mode kivi_k8v8 --kivi-group-size 64 --kivi-recent-window 128 --kivi-sink-tokens 4 \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 3 --repeats 10 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_kivi_k8v8_s42.json || echo "[W3.2c FAILED rc=$?]"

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

echo "=== [WAVE 2.1b/d + WAVE 3.2 + WAVE 2.2 DONE] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
