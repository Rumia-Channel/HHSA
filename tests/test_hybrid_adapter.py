from __future__ import annotations

import pytest
import torch
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig, OracleDiagnostics


@pytest.fixture
def model() -> Qwen3_5ForCausalLM:
    torch.manual_seed(42)
    config = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        attn_implementation="eager",
    )
    return Qwen3_5ForCausalLM(config).eval()


@torch.inference_mode()
def test_dense_and_oracle_on_hybrid_decoder(model: Qwen3_5ForCausalLM) -> None:
    tokens = torch.arange(1, 13).view(1, -1)
    native = model(tokens, use_cache=False).logits
    adapter = Qwen35Adapter()
    adapter.install(model)
    torch.testing.assert_close(model(tokens, use_cache=False).logits, native)

    diagnostics = OracleDiagnostics(token_budget=4)
    adapter.set_attention_backend(
        OracleAttentionBackend(OracleConfig("block_oracle_sum", 4, 2), diagnostics=diagnostics)
    )
    sparse = model(tokens, use_cache=False).logits
    torch.testing.assert_close(sparse[:, :4], native[:, :4])
    assert not torch.allclose(sparse[:, 4:], native[:, 4:])
    summary = diagnostics.summary()
    assert set(summary["layers"]) == {"1"}
    assert summary["global"]["effective_tokens_max"] == 4

    adapter.uninstall(model)
    torch.testing.assert_close(model(tokens, use_cache=False).logits, native)


def test_rejects_packed_input_before_running_model(model: Qwen3_5ForCausalLM) -> None:
    adapter = Qwen35Adapter()
    adapter.install(model)
    try:
        with pytest.raises(ValueError, match="unpadded, unpacked"):
            model(torch.tensor([[1, 2, 3, 4]]), position_ids=torch.tensor([[0, 1, 0, 1]]))
    finally:
        adapter.uninstall(model)
