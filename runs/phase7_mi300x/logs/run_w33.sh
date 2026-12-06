#!/usr/bin/env bash
set -euo pipefail
cd /workspace/HHSA
export PYTHONPATH=/workspace/HHSA/src
export HF_HUB_OFFLINE=1
export HF_HOME=/workspace/.hf_home
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
PY=/workspace/venv/bin/python

echo "=== [W3.3m] Fused Triton KIVI Decode Microbench (Qwen3-0.6B Hq=16 Hkv=8 D=128 Ksel=512 N=32768) $(date -u +%H:%M:%SZ) ==="
$PY - <<'PYEOF'
import time, torch
from hhsa.cache import hf_kivi_cache as hkc
from hhsa.kernels.triton_kivi_sparse import triton_kivi_sparse_attention

device = torch.device("cuda")
torch.manual_seed(42)
N, Hq, Hkv, D, Ksel = 32768, 16, 8, 128, 512
scale = D ** -0.5
q = torch.randn(1, Hq, 1, D, device=device, dtype=torch.bfloat16)
k = torch.randn(1, Hkv, N, D, device=device, dtype=torch.bfloat16)
v = torch.randn(1, Hkv, N, D, device=device, dtype=torch.bfloat16)
slots = torch.linspace(0, N - 1, Ksel, device=device).long().unique()[:Ksel].view(1, 1, -1).to(torch.int32)

with torch.no_grad():
    for name in ("kivi_k8v8", "kivi_k8v4", "kivi_k4v4"):
        cache = hkc.make_kivi_cache_for_mode(name).kivi
        cache.append(0, k, v)
        # Measure eager E3 path (temporarily disable fused dispatch)
        orig_avail = hkc.triton_kivi_sparse_available
        hkc.triton_kivi_sparse_available = lambda: False
        ref = hkc.sparse_attention_from_kivi_slots(q, cache, 0, slots, scale, unique_slots=True, strict_validation=False)
        for _ in range(10):
            _ = hkc.sparse_attention_from_kivi_slots(q, cache, 0, slots, scale, unique_slots=True, strict_validation=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            _ = hkc.sparse_attention_from_kivi_slots(q, cache, 0, slots, scale, unique_slots=True, strict_validation=False)
        torch.cuda.synchronize()
        eager_us = (time.perf_counter() - t0) * 1e6 / 50.0
        hkc.triton_kivi_sparse_available = orig_avail

        # Measure fused Triton E3+A1 path
        fused = hkc.sparse_attention_from_kivi_slots(q, cache, 0, slots, scale, unique_slots=True, strict_validation=False)
        max_diff = (fused.float() - ref.float()).abs().max().item()
        for _ in range(10):
            _ = hkc.sparse_attention_from_kivi_slots(q, cache, 0, slots, scale, unique_slots=True, strict_validation=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            _ = hkc.sparse_attention_from_kivi_slots(q, cache, 0, slots, scale, unique_slots=True, strict_validation=False)
        torch.cuda.synchronize()
        fused_us = (time.perf_counter() - t0) * 1e6 / 50.0
        print(f"[{name}] max_diff={max_diff:.3e} | eager_E3={eager_us:.1f} us | fused_Triton={fused_us:.1f} us | speedup={eager_us/fused_us:.2f}x", flush=True)
PYEOF

echo "=== [W3.3a] Official E2E: Fused Triton KIVI k4v4 (2K-32K, gen=128, warmup=3, repeats=10) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root /workspace/model \
  --mode phase5 \
  --follower-mode reindex \
  --reuse-layers 1,5,7,9,10,13,14,15,17,19,21,22,23,27 \
  --checkpoint /workspace/HHSA/runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt \
  --fast-runtime --no-strict-validation \
  --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --kv-cache-mode kivi_k4v4 --skip-dense-mask \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 3 --repeats 10 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_triton_kivi_k4v4_s42.json

echo "=== [W3.3b] Official E2E: Fused Triton KIVI k8v4 (2K-32K, gen=128, warmup=3, repeats=10) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.e2e_benchmark \
  --model Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --model-root /workspace/model \
  --mode phase5 \
  --follower-mode reindex \
  --reuse-layers 1,5,7,9,10,13,14,15,17,19,21,22,23,27 \
  --checkpoint /workspace/HHSA/runs/phase4_hierarchical/p4b_c1_g4_s1_8k_s42/indexer.pt \
  --fast-runtime --no-strict-validation \
  --prefill-mode dense_sdpa --indexer-dtype bfloat16 \
  --kv-cache-mode kivi_k8v4 --skip-dense-mask \
  --length 2048 --length 4096 --length 8192 --length 16384 --length 32768 \
  --gen-tokens 128 --warmup 3 --repeats 10 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase6_kv_opt/e2e_bench_qwen3_06b_p5_triton_kivi_k8v4_s42.json

echo "=== [W2.3] Wave 1 6-Arm Quality Check with G2 arm_D_mix_answer (4K/8K/16K + Passkey) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.wave1_quality_check \
  --model-root /workspace/model \
  --checkpoint runs/phase7_mi300x/g2_arm_D_mix_answer_s42/indexer.pt \
  --lengths 4096,8192,16384 \
  --max-docs 16 \
  --device cuda --dtype bfloat16 --seed 42 \
  --out runs/phase7_mi300x/wave1_qc_qwen3_06b_g2_arm_D_s42.json

echo "=== [W3.3 + W2.3 DONE] $(date -u +%H:%M:%SZ) ==="
