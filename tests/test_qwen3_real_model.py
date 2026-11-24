"""Real-model verification tests for Qwen/Qwen3-0.6B-Base (pinned revision)."""

from __future__ import annotations

import gc

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.utils.device import empty_cache, get_device

MODEL_ID = "Qwen/Qwen3-0.6B-Base"
MODEL_REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


def _seq_nll(logits: torch.Tensor, input_ids: torch.LongTensor) -> float:
    return float(
        F.cross_entropy(
            logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
            input_ids[:, 1:].reshape(-1),
        ).item()
    )


@pytest.mark.real_model
@torch.no_grad()
def test_real_model_config_and_fp32_cpu_equivalence() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()

    cfg = model.config
    assert cfg.num_hidden_layers == 28
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 8
    assert cfg.hidden_size == 1024
    assert cfg.head_dim == 128
    assert cfg.max_position_embeddings == 32768
    assert cfg.vocab_size == 151936

    prompt = (
        "Hybrid hierarchical sparse attention combines block-level indexing with "
        "cross-layer candidate sharing across standard decoder-only Transformers."
    )
    input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    if input_ids.shape[1] < 32:
        input_ids = input_ids.repeat(1, (32 + input_ids.shape[1] - 1) // input_ids.shape[1])
    input_ids = input_ids[:, :32]

    ref_logits = model(input_ids=input_ids, use_cache=False).logits
    assert torch.isfinite(ref_logits).all()

    # Unmodified eager Prefill (24) + sequential Decode (8) baseline
    eager_cache = DynamicCache(config=model.config)
    eager_chunks = [model(input_ids=input_ids[:, :24], cache=eager_cache, use_cache=True).logits]
    for step in range(24, 32):
        eager_chunks.append(
            model(input_ids=input_ids[:, step : step + 1], cache=eager_cache, use_cache=True).logits
        )
    eager_seq_logits = torch.cat(eager_chunks, dim=1)
    eager_pd_max = float((eager_seq_logits - ref_logits).abs().max().item())

    adapter = Qwen3Adapter()
    adapter.install(model)
    adapt_logits = model(input_ids=input_ids, use_cache=False).logits
    diff = (adapt_logits - ref_logits).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    print(f"\n[Real FP32 CPU] eager vs Qwen3Adapter max_abs={max_abs:.3e}, mean_abs={mean_abs:.3e}")
    torch.testing.assert_close(adapt_logits, ref_logits, atol=1e-5, rtol=1e-4)

    # Adapter Prefill (24) + sequential Decode (8) equivalence in FP32 CPU
    cache = DynamicCache(config=model.config)
    pre_logits = model(input_ids=input_ids[:, :24], cache=cache, use_cache=True).logits
    chunks = [pre_logits]
    for step in range(24, 32):
        step_logits = model(
            input_ids=input_ids[:, step : step + 1], cache=cache, use_cache=True
        ).logits
        chunks.append(step_logits)
    seq_logits = torch.cat(chunks, dim=1)
    pd_diff = (seq_logits - ref_logits).abs()
    adapt_pd_max = float(pd_diff.max().item())
    adapt_pd_mean = float(pd_diff.mean().item())
    print(
        f"[Real FP32 CPU] Prefill vs Decode max_abs: eager={eager_pd_max:.3e}, "
        f"adapter={adapt_pd_max:.3e}, mean_abs={adapt_pd_mean:.3e}"
    )
    torch.testing.assert_close(seq_logits, eager_seq_logits, atol=1e-5, rtol=1e-4)
    assert adapt_pd_max <= max(5e-5, eager_pd_max * 1.1)
    assert adapt_pd_mean <= 1e-5

    adapter.uninstall(model)
    del model
    gc.collect()


@pytest.mark.real_model
@torch.no_grad()
def test_real_model_bf16_xpu_equivalence_and_causality() -> None:
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("Intel XPU not available")

    device = get_device("xpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    text = (
        "In standard autoregressive language modeling, causal attention ensures that each "
        "query token attends solely to itself and preceding key-value states without leaking "
        "future suffix information into prefix representations. "
    ) * 4
    input_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :64].to(device)
    assert input_ids.shape == (1, 64)

    sdpa_logits = model(input_ids=input_ids, use_cache=False).logits
    assert torch.isfinite(sdpa_logits).all()

    model.set_attn_implementation("eager")
    eager_logits = model(input_ids=input_ids, use_cache=False).logits
    assert torch.isfinite(eager_logits).all()

    eager_vs_sdpa = (eager_logits.float() - sdpa_logits.float()).abs()
    eager_vs_sdpa_max = float(eager_vs_sdpa.max().item())
    eager_vs_sdpa_mean = float(eager_vs_sdpa.mean().item())
    top1_agreement = float((eager_logits.argmax(dim=-1) == sdpa_logits.argmax(dim=-1)).float().mean().item())
    nll_eager = _seq_nll(eager_logits, input_ids)
    nll_sdpa = _seq_nll(sdpa_logits, input_ids)
    print(
        f"\n[Real BF16 XPU] unmodified eager vs sdpa: "
        f"max_abs={eager_vs_sdpa_max:.6f}, mean_abs={eager_vs_sdpa_mean:.6f}, "
        f"top1={top1_agreement:.4f}, nll_eager={nll_eager:.5f}, nll_sdpa={nll_sdpa:.5f}"
    )
    assert eager_vs_sdpa_max < 1.0
    assert eager_vs_sdpa_mean < 0.15
    assert top1_agreement >= 0.95
    assert abs(nll_eager - nll_sdpa) < 0.02

    adapter = Qwen3Adapter(query_chunk_size=32)
    adapter.install(model)
    adapter_logits = model(input_ids=input_ids, use_cache=False).logits
    assert torch.isfinite(adapter_logits).all()

    adapt_vs_eager = (adapter_logits.float() - eager_logits.float()).abs()
    adapt_vs_eager_max = float(adapt_vs_eager.max().item())
    adapt_vs_eager_mean = float(adapt_vs_eager.mean().item())
    print(
        f"[Real BF16 XPU] Qwen3Adapter vs unmodified eager: "
        f"max_abs={adapt_vs_eager_max:.6f}, mean_abs={adapt_vs_eager_mean:.6f}"
    )
    assert adapt_vs_eager_max <= 1e-3

    # Causality on XPU BF16: perturb suffix [32:] -> prefix [0:32] invariant
    ids_perturbed = input_ids.clone()
    ids_perturbed[:, 32:] = (ids_perturbed[:, 32:] + 1234) % model.config.vocab_size
    adapter_logits_pert = model(input_ids=ids_perturbed, use_cache=False).logits
    prefix_diff = float(
        (adapter_logits[:, :32].float() - adapter_logits_pert[:, :32].float()).abs().max().item()
    )
    print(f"[Real BF16 XPU] Causality prefix max_abs={prefix_diff:.6f}")
    assert prefix_diff <= 1e-3

    # Prefill (48) + sequential Decode (16) in BF16 XPU: compare adapter diff vs unmodified eager diff
    cache_adapt = DynamicCache(config=model.config)
    pre_a = model(input_ids=input_ids[:, :48], cache=cache_adapt, use_cache=True).logits
    dec_a = [pre_a]
    for s in range(48, 64):
        dec_a.append(model(input_ids=input_ids[:, s : s + 1], cache=cache_adapt, use_cache=True).logits)
    seq_a = torch.cat(dec_a, dim=1)
    adapt_pd_max = float((seq_a.float() - adapter_logits.float()).abs().max().item())

    adapter.uninstall(model)
    cache_eager = DynamicCache(config=model.config)
    pre_e = model(input_ids=input_ids[:, :48], cache=cache_eager, use_cache=True).logits
    dec_e = [pre_e]
    for s in range(48, 64):
        dec_e.append(model(input_ids=input_ids[:, s : s + 1], cache=cache_eager, use_cache=True).logits)
    seq_e = torch.cat(dec_e, dim=1)
    eager_pd_max = float((seq_e.float() - eager_logits.float()).abs().max().item())
    print(
        f"[Real BF16 XPU] Prefill vs Decode max_abs: eager={eager_pd_max:.6f}, "
        f"adapter={adapt_pd_max:.6f}"
    )
    assert adapt_pd_max <= max(0.1, eager_pd_max * 1.5 + 1e-2)
    torch.testing.assert_close(seq_a, seq_e, atol=1e-3, rtol=1e-3)

    del model
    empty_cache(device)
    gc.collect()
