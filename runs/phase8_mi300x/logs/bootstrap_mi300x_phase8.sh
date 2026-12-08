#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace /workspace/model /workspace/.hf_home /workspace/logs
export HOME=/root
export HF_HOME=/workspace/.hf_home
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

echo "=== [A0] Install uv & ROCm 10.2 PyTorch venv $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:/opt/rocm/core-10.2/bin:$PATH"

if [ ! -x /workspace/venv/bin/python ]; then
  uv venv /workspace/venv --python 3.12
fi

uv pip install --python /workspace/venv/bin/python \
  --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "torch[device-gfx942]" \
  "transformers==5.24.0" "datasets==5.2.0" "accelerate==1.16.0" "huggingface-hub==2.4.0" \
  "pyyaml" "numpy" "pytest" "safetensors" "sentencepiece" "protobuf" "einops" "hf-transfer"

PY=/workspace/venv/bin/python
$PY - <<'PYEOF'
import torch, triton, transformers
print("VERIFIED torch:", torch.__version__, "hip:", getattr(torch.version, "hip", None), "triton:", triton.__version__, "cuda:", torch.cuda.is_available())
assert torch.cuda.is_available(), "ROCm GPU not available!"
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
y = x @ x.T
torch.cuda.synchronize()
assert torch.isfinite(y).all().item()
print("GPU:", torch.cuda.get_device_name(0), "BF16 matmul OK")
PYEOF

echo "=== [A1] Clone HHSA & Restore Frozen Eval/Train Corpora $(date -u +%H:%M:%SZ) ==="
if [ ! -d /workspace/HHSA/.git ]; then
  git clone https://github.com/Rumia-Channel/HHSA.git /workspace/HHSA
else
  git -C /workspace/HHSA pull --ff-only
fi
cd /workspace/HHSA
export PYTHONPATH=/workspace/HHSA/src

$PY -m hhsa.eval.rows_restore eval --config configs/phase0.yaml \
  --expect-sha 64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812
$PY -m hhsa.eval.rows_restore train --config configs/phase2.yaml \
  --expect-sha e1d0b416d3dfedbdb2a0c404a0e4bb0bb2265d0c5443c657b10b95faaa0b6bff

echo "=== [A2] Download Pinned Models (0.6B, 0.8B, 1.7B, 9B) $(date -u +%H:%M:%SZ) ==="
$PY - <<'PYEOF'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

root = Path("/workspace/model")
models = [
    ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", False),
    ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", False),
    ("LiquidAI/LFM3-1.7B-Base", "7bca5038823c0d0f14efe06439109354a10e014c", True),
    ("Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404", False),
]
for repo, rev, remote_code in models:
    dest = root / repo / rev
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo} @ {rev} -> {dest}", flush=True)
    snapshot_download(
        repo_id=repo,
        revision=rev,
        local_dir=str(dest),
        ignore_patterns=["*.gguf", "*.onnx", "original/*"],
    )
    _ = AutoConfig.from_pretrained(str(dest), trust_remote_code=remote_code, local_files_only=True)
    _ = AutoTokenizer.from_pretrained(str(dest), trust_remote_code=remote_code, local_files_only=True)
    if remote_code:
        # Warm transformers dynamic module cache for offline mode
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cfg = AutoConfig.from_pretrained(str(dest), trust_remote_code=True, local_files_only=True)
        for k, v in (getattr(cfg, "auto_map", None) or {}).items():
            if isinstance(v, str):
                _ = get_class_from_dynamic_module(v, str(dest), local_files_only=True)
    print(f"OK {repo}", flush=True)
PYEOF

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=== [A3] ROCm 10.2 Baseline GPU Pytest Verification $(date -u +%H:%M:%SZ) ==="
$PY -m pytest tests/test_wave1_step1e_kernels.py tests/test_triton_kivi_sparse.py -q

mkdir -p runs/phase8_mi300x

echo "=== [A4.0] Stage 0 Portability Smoke on Qwen3.5-9B-Base $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.phase7_portability qwen35-9b \
  --device cuda --smoke-only \
  --model-root /workspace/model \
  --run-dir runs/phase8_mi300x/qwen35_9b_portability_s42 || echo "[A4.0 FAILED rc=$?]"

echo "=== [A4.1] Qwen3.5-9B-Base 5M r=4 QSA Indexer Distillation (seed 42, D1 strict-resume) $(date -u +%H:%M:%SZ) ==="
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

echo "=== [A4.2] Qwen3.5-9B-Base Dev Quality Eval: Independent vs Uniform g=2 (2K/4K/8K) $(date -u +%H:%M:%SZ) ==="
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

echo "=== [A4.3] Qwen3.5-9B-Base Dev Quality Eval: Selective Layer Sharing 11:7,19:15,23:15,31:27 (2K/4K/8K) $(date -u +%H:%M:%SZ) ==="
$PY -m hhsa.eval.hybrid_quality qwen35-9b \
  --model-root /workspace/model \
  --split dev \
  --run-dir runs/phase8_mi300x/r2_qwen35_9b_eval_sel_s42 \
  --checkpoint runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt \
  --length 2048 --length 4096 --length 8192 \
  --max-docs 20 \
  --follower-to-leader "11:7,19:15,23:15,31:27" \
  --mode hierarchical --mode fixed-reuse --mode adaptive-reuse \
  --device cuda --dtype bfloat16 || echo "[A4.3 FAILED rc=$?]"

echo "=== [A4.4] Qwen3.5-9B-Base Official 2K-32K E2E Speed & VRAM Benchmark $(date -u +%H:%M:%SZ) ==="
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

echo "=== [BOOTSTRAP + 9B PIPELINE DONE] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
