"""CUDA environment, native library op execution, Volume readability, and Indexer-only checkpoint load probes.

Runs on Modal A10/A100/Blackwell during S-3 CUDA regression; skips cleanly on CPU-only machines.
Explicitly distinguishes Indexer-only checkpoint load from full 9B Backbone integration.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
CUDA_AVAILABLE = torch.cuda.is_available()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")
def test_cuda_device_bf16_and_vram_probe() -> None:
    torch.cuda.reset_peak_memory_stats()
    props = torch.cuda.get_device_properties(0)
    cc = f"{props.major}.{props.minor}"
    a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
    c = a @ b
    ref = a.float() @ b.float()
    torch.cuda.synchronize()
    assert torch.isfinite(c).all()
    max_diff = (c.float() - ref).abs().max().item()
    assert max_diff < 1.0, f"Unexpected BF16 matmul error: {max_diff}"
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024**2)
    peak_res_mib = torch.cuda.max_memory_reserved() / (1024**2)
    print(
        f"[CUDA_PROBE] gpu={props.name} cc={cc} cuda={torch.version.cuda} "
        f"bf16_max_diff={max_diff:.4f} peak_alloc_mib={peak_alloc_mib:.2f} "
        f"peak_reserved_mib={peak_res_mib:.2f}"
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")
def test_triton_jit_kernel_execution() -> None:
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)

    n = 4096
    x = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    grid = (triton.cdiv(n, 256),)
    _add_kernel[grid](x, y, out, n, BLOCK=256)
    torch.cuda.synchronize()
    assert torch.allclose(out, x + y, atol=1e-2, rtol=1e-2)
    print(f"[TRITON_PROBE] version={triton.__version__} status=ok")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")
def test_causal_conv1d_cuda_op() -> None:
    import torch.nn.functional as F
    import causal_conv1d
    from causal_conv1d import causal_conv1d_fn

    B, D, L, W = 2, 64, 128, 4
    x = torch.randn((B, D, L), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((D, W), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((D,), device="cuda", dtype=torch.bfloat16)
    y = causal_conv1d_fn(x, weight, bias, activation="silu")
    torch.cuda.synchronize()
    assert y.shape == x.shape
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()

    ref = F.conv1d(x.float(), weight.float().unsqueeze(1), bias.float(), padding=W - 1, groups=D)[..., :L]
    ref = F.silu(ref)
    max_diff = (y.float() - ref).abs().max().item()
    assert max_diff < 0.25, f"causal_conv1d_fn numerical mismatch: {max_diff}"
    print(
        f"[CAUSAL_CONV1D_PROBE] version={getattr(causal_conv1d, '__version__', 'unknown')} "
        f"max_diff={max_diff:.5f} status=ok"
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")
def test_flash_linear_attention_cuda_op() -> None:
    import fla
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    B, T, H, K, V = 1, 64, 4, 32, 32
    q = torch.randn((B, T, H, K), device="cuda", dtype=torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn((B, T, H, K), device="cuda", dtype=torch.bfloat16), dim=-1
    )
    v = torch.randn((B, T, H, V), device="cuda", dtype=torch.bfloat16)
    g = -torch.rand((B, T, H), device="cuda", dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn((B, T, H), device="cuda", dtype=torch.bfloat16))

    out, _ = chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=False)
    torch.cuda.synchronize()
    assert out.shape == (B, T, H, V)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    print(
        f"[FLA_PROBE] version={getattr(fla, '__version__', 'unknown')} "
        f"op=chunk_gated_delta_rule out_shape={tuple(out.shape)} status=ok"
    )


@pytest.mark.skipif(not Path("/vol/models").is_dir(), reason="Modal Volume /vol/models not mounted")
def test_modal_volume_models_and_corpora_readable() -> None:
    expected_models = [
        ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
        ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"),
        ("LiquidAI/LFM3-1.7B-Base", "7bca5038823c0d0f14efe06439109354a10e014c"),
        ("Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404"),
    ]
    for repo, rev in expected_models:
        cfg_path = Path("/vol/models") / repo / rev / "config.json"
        assert cfg_path.is_file(), f"Missing model config on Volume: {cfg_path}"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert isinstance(cfg, dict) and len(cfg) > 0

    corpora_dir = Path("/vol/data")
    assert corpora_dir.is_dir(), "Missing /vol/data on Volume"
    jsonl_files = sorted(p.name for p in corpora_dir.rglob("*.jsonl"))
    assert len(jsonl_files) >= 2, f"Expected restored eval/train jsonl files under /vol/data, found {jsonl_files}"
    print(f"[VOLUME_PROBE] models=4/4 corpora_jsonl={jsonl_files}")


@pytest.mark.skipif(
    not (CUDA_AVAILABLE and Path("/vol/checkpoints").is_dir()),
    reason="CUDA GPU and Modal Volume /vol/checkpoints required",
)
def test_staged_indexer_checkpoints_load_only() -> None:
    """Indexer-only load verification (explicitly NOT 9B Backbone integration or training)."""
    torch.cuda.reset_peak_memory_stats()
    ckpts = [
        "runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt",
        "runs/phase7_mi300x/r2_qwen35_08b_5m_s42/indexer.pt",
        "runs/phase7_mi300x/r2_lfm3_17b_5m_s42/indexer.pt",
    ]
    for rel in ckpts:
        p = Path("/vol/checkpoints") / rel
        assert p.is_file(), f"Missing staged checkpoint: {p}"
        obj = torch.load(p, map_location="cpu", weights_only=False)
        assert isinstance(obj, dict), f"Unexpected checkpoint type for {rel}: {type(obj)}"
        state = obj.get("state_dict", obj.get("model_state_dict", obj))
        tensor_items = [(k, v) for k, v in state.items() if isinstance(v, torch.Tensor)]
        assert len(tensor_items) > 0, f"No tensors found in {rel}"
        # Keep all tensors of the Indexer resident simultaneously on CUDA to measure true Peak Allocated VRAM
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        alloc_before = torch.cuda.memory_allocated()
        resident_gpu = []
        cuda_bytes = 0
        for _, t in tensor_items:
            assert torch.isfinite(t.float()).all(), f"Non-finite weight in {rel}"
            t_gpu = t.to(device="cuda", dtype=torch.bfloat16 if t.is_floating_point() else t.dtype)
            cuda_bytes += t_gpu.numel() * t_gpu.element_size()
            resident_gpu.append(t_gpu)
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated()
        peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024**2)
        peak_res_mib = torch.cuda.max_memory_reserved() / (1024**2)
        print(
            f"[CKPT_INDEXER_LOAD_ONLY] path={rel} top_keys={sorted(obj.keys())[:8]} "
            f"tensors={len(tensor_items)} gpu_bf16_mib={cuda_bytes / (1024**2):.2f} "
            f"alloc_before_mib={alloc_before / (1024**2):.2f} "
            f"alloc_after_mib={alloc_after / (1024**2):.2f} "
            f"alloc_delta_mib={(alloc_after - alloc_before) / (1024**2):.2f} "
            f"peak_alloc_mib={peak_alloc_mib:.2f} peak_reserved_mib={peak_res_mib:.2f}"
        )
        del resident_gpu
        torch.cuda.empty_cache()
