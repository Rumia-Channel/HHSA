"""Modal Linux CUDA Image definitions for HHSA Phase 8A-8D.

Completely decoupled from the repository's Windows XPU pyproject.toml / uv.lock.
Mounts only lightweight source/config/test trees (never runs/, data/, or *.pt).
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Pinned Linux CUDA 12.8 stack matching verified RTX 5090 (Blackwell) & MI300X runs.
PYTHON_VERSION = "3.12"
CUDA_BASE_IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu22.04"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"

CORE_PACKAGES = [
    "transformers==5.24.0",
    "datasets==5.2.0",
    "accelerate==1.16.0",
    "huggingface-hub==2.4.0",
    "safetensors>=0.4.5",
    "tokenizers>=0.21.0",
    "sentencepiece>=0.2.0",
    "numpy>=1.26.0",
    "scipy>=1.13.0",
    "pyyaml>=6.0.2",
    "pytest>=8.3.0",
]

TORCH_CUDA_PACKAGES = [
    "torch==2.9.1",
    "triton==3.5.1",
]

# Optional CUDA kernel packages probed during image build; failures are logged cleanly
# rather than aborting core PyTorch/Triton availability.
OPTIONAL_CUDA_PACKAGES = [
    "causal-conv1d",
    "flash-linear-attention",
]


def _add_repo_code(image):
    """Add only code/config/tests to /app (never runs/, data/, .git/, or *.pt)."""
    return (
        image.add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")
        .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/app/configs")
        .add_local_dir(str(REPO_ROOT / "tests"), remote_path="/app/tests")
    )


def build_cpu_prep_image():
    """Lightweight CPU-only image for HF model downloads and corpus restoration."""
    import modal

    img = (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        .apt_install("git", "ca-certificates")
        .pip_install(
            "huggingface-hub==2.4.0",
            "datasets==5.2.0",
            "pyyaml>=6.0.2",
            "numpy>=1.26.0",
            "transformers==5.24.0",
            "tokenizers>=0.21.0",
        )
        .env(
            {
                "PYTHONPATH": "/app/src",
                "HF_HOME": "/vol/hf_cache",
                "HF_HUB_ENABLE_HF_TRANSFER": "0",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
    )
    return _add_repo_code(img)


def build_cuda_image(*, arch: str = "ampere"):
    """Linux CUDA 12.8 image for Ampere (A10/A100) or Blackwell (RTX PRO 6000)."""
    import modal

    arch_norm = arch.strip().lower()
    if arch_norm not in ("ampere", "blackwell"):
        raise ValueError(f"Unsupported CUDA image arch: {arch!r}")

    cuda_arch_list = "8.0;8.6" if arch_norm == "ampere" else "12.0;12.0+PTX"
    img = (
        modal.Image.from_registry(CUDA_BASE_IMAGE, add_python=PYTHON_VERSION)
        .apt_install("git", "build-essential", "ninja-build", "ca-certificates")
        .pip_install(*TORCH_CUDA_PACKAGES, extra_index_url=TORCH_INDEX_URL)
        .pip_install(*CORE_PACKAGES)
        .run_commands(
            "python -c \"import torch, triton, transformers; "
            "print('IMAGE_PROBE', torch.__version__, triton.__version__, transformers.__version__)\"",
            *(
                f"pip install --no-build-isolation {pkg} || echo 'OPTIONAL_INSTALL_SKIPPED: {pkg}'"
                for pkg in OPTIONAL_CUDA_PACKAGES
            ),
        )
        .env(
            {
                "PYTHONPATH": "/app/src",
                "HF_HOME": "/vol/hf_cache",
                "TORCH_CUDA_ARCH_LIST": cuda_arch_list,
                "HHSA_MODAL_IMAGE_ARCH": arch_norm,
                "TOKENIZERS_PARALLELISM": "false",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
    )
    return _add_repo_code(img)
