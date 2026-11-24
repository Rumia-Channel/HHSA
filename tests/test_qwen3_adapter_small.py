"""Synthetic small-model tests for Qwen3Adapter equivalence, causality, cache, and isolation."""

from __future__ import annotations

import copy

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.observer import AttentionObserver
from hhsa.utils.device import set_seed


def _build_tiny_qwen3(seed: int = 42, attn_impl: str = "eager") -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = attn_impl
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    return model


@torch.no_grad()
def test_unmodified_eager_vs_adapter_equivalence_and_chunking() -> None:
    model = _build_tiny_qwen3(seed=42, attn_impl="eager")
    input_ids = torch.randint(0, 256, (2, 19), dtype=torch.long)

    ref_out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)

    adapter = Qwen3Adapter()
    adapter.install(model)
    spec = adapter.get_model_spec(model)
    assert spec.num_layers == 2
    assert spec.num_q_heads == 4
    assert spec.num_kv_heads == 2
    assert spec.head_dim == 16
    assert spec.hidden_size == 64

    adapt_out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    torch.testing.assert_close(adapt_out.logits, ref_out.logits, atol=1e-5, rtol=1e-4)
    for h_a, h_r in zip(adapt_out.hidden_states, ref_out.hidden_states):
        torch.testing.assert_close(h_a, h_r, atol=1e-5, rtol=1e-4)

    # Chunked queries + observer must also match unmodified eager
    obs = AttentionObserver(sink_tokens=2, local_windows=(4, 8), topk_values=(4, 8))
    adapter.set_observer(obs)
    adapter.set_query_chunk_size(5)
    chunk_out = model(input_ids=input_ids, use_cache=False)
    torch.testing.assert_close(chunk_out.logits, ref_out.logits, atol=1e-5, rtol=1e-4)

    summary = obs.summary()
    assert set(summary["layers"].keys()) == {"0", "1"}
    for layer_stats in summary["layers"].values():
        assert layer_stats["query_count"] == 2 * 19
        assert 0.0 <= layer_stats["sink_mass_mean"] <= 1.0 + 1e-5
        assert layer_stats["k90_mean"] <= layer_stats["k95_mean"]

    # Clean uninstall restores original Qwen3Attention instances and preserves weights
    orig_weight = model.model.layers[0].self_attn.base_attn.q_proj.weight.clone()
    adapter.uninstall(model)
    for layer in model.model.layers:
        assert type(layer.self_attn) is Qwen3Attention
    torch.testing.assert_close(model.model.layers[0].self_attn.q_proj.weight, orig_weight)


@torch.no_grad()
def test_causality_prefix_logits_and_observer_probs_invariant() -> None:
    model = _build_tiny_qwen3(seed=42, attn_impl="eager")
    obs = AttentionObserver(record_last_probs=True)
    adapter = Qwen3Adapter(observer=obs)
    adapter.install(model)

    prefix_len = 8
    ids_a = torch.randint(0, 256, (1, 16), dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[:, prefix_len:] = (ids_b[:, prefix_len:] + 77) % 256

    out_a = model(input_ids=ids_a, use_cache=False)
    probs_a = {
        layer: copy.deepcopy(chunks[0]["probs"][:, :, :prefix_len, :prefix_len])
        for layer, chunks in obs.last_probs.items()
    }

    obs.reset()
    out_b = model(input_ids=ids_b, use_cache=False)
    probs_b = {
        layer: chunks[0]["probs"][:, :, :prefix_len, :prefix_len]
        for layer, chunks in obs.last_probs.items()
    }

    torch.testing.assert_close(out_a.logits[:, :prefix_len], out_b.logits[:, :prefix_len], atol=1e-6, rtol=1e-5)
    for layer in probs_a:
        torch.testing.assert_close(probs_a[layer], probs_b[layer], atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_padding_right_and_left_plus_batch_isolation() -> None:
    model = _build_tiny_qwen3(seed=43, attn_impl="eager")

    # Right padding
    ids_r_a = torch.tensor(
        [[10, 20, 30, 40, 1, 1], [5, 6, 7, 1, 1, 1]], dtype=torch.long
    )
    mask_r = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.long)
    ids_r_b = ids_r_a.clone()
    ids_r_b[0, 4:] = 99  # perturb padded tokens in item 0
    ids_r_b[1, :] = 123  # completely change batch item 1

    ref_r = model(input_ids=ids_r_a, attention_mask=mask_r, use_cache=False).logits
    adapter = Qwen3Adapter()
    adapter.install(model)
    adapt_r_a = model(input_ids=ids_r_a, attention_mask=mask_r, use_cache=False).logits
    adapt_r_b = model(input_ids=ids_r_b, attention_mask=mask_r, use_cache=False).logits

    torch.testing.assert_close(adapt_r_a[0, :4], ref_r[0, :4], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(adapt_r_a[1, :3], ref_r[1, :3], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(adapt_r_a[0, :4], adapt_r_b[0, :4], atol=1e-6, rtol=1e-5)

    # Left padding with explicit position_ids
    adapter.uninstall(model)
    ids_l_a = torch.tensor([[1, 1, 11, 22, 33, 44], [1, 2, 3, 4, 5, 6]], dtype=torch.long)
    mask_l = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    pos_l = mask_l.cumsum(-1) - 1
    pos_l = pos_l.clamp_min(0)
    ids_l_b = ids_l_a.clone()
    ids_l_b[0, :2] = 200
    ids_l_b[1, :] = 201

    ref_l = model(
        input_ids=ids_l_a, attention_mask=mask_l, position_ids=pos_l, use_cache=False
    ).logits
    adapter.install(model)
    adapt_l_a = model(
        input_ids=ids_l_a, attention_mask=mask_l, position_ids=pos_l, use_cache=False
    ).logits
    adapt_l_b = model(
        input_ids=ids_l_b, attention_mask=mask_l, position_ids=pos_l, use_cache=False
    ).logits

    assert torch.isfinite(adapt_l_a).all()
    torch.testing.assert_close(adapt_l_a[0, 2:], ref_l[0, 2:], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(adapt_l_a[1], ref_l[1], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(adapt_l_a[0, 2:], adapt_l_b[0, 2:], atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_packed_sequence_isolation() -> None:
    model = _build_tiny_qwen3(seed=44, attn_impl="eager")
    # Packed sequence: Doc 0 length 6, Doc 1 length 5
    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4]], dtype=torch.long)
    ids_a = torch.randint(0, 256, (1, 11), dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[:, 6:] = (ids_b[:, 6:] + 53) % 256  # change Doc 1 completely

    ref_a = model(input_ids=ids_a, position_ids=pos, use_cache=False).logits

    adapter = Qwen3Adapter()
    adapter.install(model)
    adapt_a = model(input_ids=ids_a, position_ids=pos, use_cache=False).logits
    adapt_b = model(input_ids=ids_b, position_ids=pos, use_cache=False).logits

    torch.testing.assert_close(adapt_a, ref_a, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(adapt_a[:, :6], adapt_b[:, :6], atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_prefill_vs_sequential_decode_equivalence() -> None:
    model = _build_tiny_qwen3(seed=42, attn_impl="eager")
    adapter = Qwen3Adapter()
    adapter.install(model)

    # Single unpadded sequence
    input_ids = torch.randint(0, 256, (1, 16), dtype=torch.long)
    full_logits = model(input_ids=input_ids, use_cache=False).logits

    cache = DynamicCache(config=model.config)
    prefill_out = model(input_ids=input_ids[:, :8], cache=cache, use_cache=True)
    decode_logits = [prefill_out.logits]
    for step in range(8, 16):
        step_out = model(input_ids=input_ids[:, step : step + 1], cache=cache, use_cache=True)
        decode_logits.append(step_out.logits)
    seq_logits = torch.cat(decode_logits, dim=1)
    torch.testing.assert_close(seq_logits, full_logits, atol=1e-5, rtol=1e-4)

    # Left-padded batch of 2 sequences during Prefill + Decode
    adapter.reset_state()
    batch_ids = torch.tensor(
        [[1, 1, 10, 20, 30, 40, 50, 60], [11, 21, 31, 41, 51, 61, 71, 81]],
        dtype=torch.long,
    )
    mask_full = torch.tensor(
        [[0, 0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long
    )
    pos_full = (mask_full.cumsum(-1) - 1).clamp_min(0)
    full_batch_logits = model(
        input_ids=batch_ids, attention_mask=mask_full, position_ids=pos_full, use_cache=False
    ).logits

    batch_cache = DynamicCache(config=model.config)
    p_len = 5
    pre = model(
        input_ids=batch_ids[:, :p_len],
        attention_mask=mask_full[:, :p_len],
        position_ids=pos_full[:, :p_len],
        cache=batch_cache,
        use_cache=True,
    )
    step_logits = [pre.logits]
    for s in range(p_len, 8):
        out_s = model(
            input_ids=batch_ids[:, s : s + 1],
            attention_mask=mask_full[:, : s + 1],
            position_ids=pos_full[:, s : s + 1],
            cache=batch_cache,
            use_cache=True,
        )
        step_logits.append(out_s.logits)
    seq_batch_logits = torch.cat(step_logits, dim=1)
    torch.testing.assert_close(seq_batch_logits[0, 2:], full_batch_logits[0, 2:], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(seq_batch_logits[1], full_batch_logits[1], atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_reproducibility_across_fixed_seeds() -> None:
    outputs = []
    for _ in range(2):
        model = _build_tiny_qwen3(seed=42, attn_impl="eager")
        adapter = Qwen3Adapter()
        adapter.install(model)
        set_seed(42)
        ids = torch.randint(0, 256, (1, 12), dtype=torch.long)
        outputs.append(model(input_ids=ids, use_cache=False).logits)
    torch.testing.assert_close(outputs[0], outputs[1], atol=0.0, rtol=0.0)
