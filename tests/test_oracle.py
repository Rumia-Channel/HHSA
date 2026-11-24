"""Unit and synthetic integration tests for Phase 1 Oracle Sparse Attention."""

from __future__ import annotations

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.contracts import AttentionInputs
from hhsa.core.oracle import (
    OracleAttentionBackend,
    OracleConfig,
    OracleDiagnostics,
    build_oracle_selection_mask,
)
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.utils.device import set_seed


def _make_inputs(
    *,
    b: int = 2,
    hq: int = 4,
    hkv: int = 2,
    tq: int = 20,
    tk: int = 20,
    d: int = 16,
    seed: int = 42,
) -> AttentionInputs:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((b, hq, tq, d), generator=g)
    k = torch.randn((b, hkv, tk, d), generator=g)
    v = torch.randn((b, hkv, tk, d), generator=g)
    q_pos = torch.arange(tq, dtype=torch.long).unsqueeze(0).expand(b, tq).clone()
    k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0).expand(b, tk).clone()
    vm = torch.ones((b, tq, tk), dtype=torch.bool)
    return AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=q_pos,
        key_positions=k_pos,
        valid_mask=vm,
        scaling=d**-0.5,
        layer_idx=0,
    )


def _make_tiny_qwen3(seed: int = 42) -> Qwen3ForCausalLM:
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
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    return model


@pytest.mark.parametrize(
    "mode,r",
    [
        ("token_oracle", 1),
        ("block_oracle_sum", 1),
        ("block_oracle_sum", 4),
        ("block_oracle_max", 4),
        ("recent", 1),
        ("random", 1),
        ("random", 4),
    ],
)
def test_dense_limit_k_ge_n_equivalence(mode: str, r: int) -> None:
    inp = _make_inputs(b=2, hq=4, hkv=2, tq=14, tk=14, d=16)
    dense_out = dense_attention_reference(inp)
    cfg = OracleConfig(mode=mode, token_budget=16, block_size=r, seed=42)  # type: ignore[arg-type]
    backend = OracleAttentionBackend(cfg)
    sparse_out = backend(inp, query_chunk_size=5)
    torch.testing.assert_close(sparse_out.output, dense_out.output, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "mode,r",
    [
        ("token_oracle", 1),
        ("block_oracle_sum", 4),
        ("block_oracle_max", 4),
        ("recent", 1),
        ("random", 1),
        ("random", 4),
    ],
)
def test_strict_causality_and_no_future_block_leakage(mode: str, r: int) -> None:
    inp_a = _make_inputs(b=1, hq=4, hkv=2, tq=16, tk=16, d=8, seed=11)
    inp_b = _make_inputs(b=1, hq=4, hkv=2, tq=16, tk=16, d=8, seed=11)
    # Perturb future K/V at positions >= 6 (inside block 1 [4..7] and blocks 2..3!)
    # Query at q_pos=5 sits in incomplete block 1 [4..7]: tokens 6, 7 are in the SAME block
    # but in the future, so neither block scoring nor selection may depend on them!
    inp_b.key[:, :, 6:, :] += 50.0
    inp_b.value[:, :, 6:, :] -= 50.0

    cfg = OracleConfig(mode=mode, token_budget=4, block_size=r, seed=42)  # type: ignore[arg-type]
    out_a = OracleAttentionBackend(cfg)(inp_a)
    out_b = OracleAttentionBackend(cfg)(inp_b)
    torch.testing.assert_close(out_a.output[:, :, :6, :], out_b.output[:, :, :6, :], atol=1e-6, rtol=1e-5)


def test_budget_and_tail_deduction_across_block_sizes_and_edge_cases() -> None:
    tk = 40
    q_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    eff_mask = k_pos[:, None, :] <= q_pos[:, :, None]
    g = torch.Generator().manual_seed(7)
    raw = torch.rand((1, tk, tk), generator=g).masked_fill(~eff_mask, 0.0)
    probs = raw / raw.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    for r in (1, 2, 4, 8, 16):
        for k in (3, 4, 10, 17, 25):
            for mode in ("block_oracle_sum", "block_oracle_max", "random"):
                cfg = OracleConfig(mode=mode, token_budget=k, block_size=r, seed=42)  # type: ignore[arg-type]
                sel = build_oracle_selection_mask(probs, q_pos, k_pos, eff_mask, cfg, layer_idx=0)
                counts = sel[0].sum(dim=-1)
                num_valid = eff_mask[0].sum(dim=-1)
                # Must strictly satisfy causality & never exceed budget or valid count
                assert (sel & (~eff_mask)).sum().item() == 0
                assert (counts <= k).all(), f"Exceeded budget {k} for mode={mode}, r={r}: {counts}"
                assert (counts <= num_valid).all()
                # When num_valid <= k, must select all valid keys
                assert (counts[num_valid <= k] == num_valid[num_valid <= k]).all()
                # When num_valid > k and k >= r > 1, mandatory tail + floor((k-tail)/r)*r >= k - r + 1
                if k >= r and r > 1:
                    assert (counts[num_valid > k] >= k - r + 1).all()
                    q_blk = torch.div(q_pos, r, rounding_mode="floor")
                    k_blk = torch.div(k_pos, r, rounding_mode="floor")
                    tail = eff_mask & (k_blk[:, None, :] == q_blk[:, :, None])
                    assert ((sel & tail) == tail).all()


def test_block_oracle_sum_vs_max_distinguishes_spike_vs_spread() -> None:
    # q_pos = 12 (block 3, tail=1 token -> budget K=5 leaves 1 completed block of 4)
    # Block 0 [0..3]: spike [0.35, 0.01, 0.01, 0.01] -> sum=0.38, max=0.35
    # Block 1 [4..7]: spread [0.15, 0.15, 0.15, 0.15] -> sum=0.60, max=0.15
    # Block 2 [8..11]: [0.005]*4 -> sum=0.02, max=0.005
    tk = 13
    q_pos = torch.tensor([[12]], dtype=torch.long)
    k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    eff_mask = torch.ones((1, 1, tk), dtype=torch.bool)
    probs = torch.tensor(
        [[[0.35, 0.01, 0.01, 0.01, 0.15, 0.15, 0.15, 0.15, 0.005, 0.005, 0.005, 0.005, 0.0]]],
        dtype=torch.float32,
    )
    sel_sum = build_oracle_selection_mask(
        probs, q_pos, k_pos, eff_mask, OracleConfig("block_oracle_sum", token_budget=5, block_size=4), 0
    )
    sel_max = build_oracle_selection_mask(
        probs, q_pos, k_pos, eff_mask, OracleConfig("block_oracle_max", token_budget=5, block_size=4), 0
    )
    # Sum must choose block 1 [4..7] + tail [12]; Max must choose block 0 [0..3] + tail [12]
    assert sel_sum[0, 0, 4:8].all() and not sel_sum[0, 0, 0:4].any() and sel_sum[0, 0, 12]
    assert sel_max[0, 0, 0:4].all() and not sel_max[0, 0, 4:8].any() and sel_max[0, 0, 12]


@pytest.mark.parametrize(
    "mode,r",
    [
        ("token_oracle", 1),
        ("block_oracle_sum", 4),
        ("block_oracle_max", 4),
        ("recent", 1),
        ("random", 4),
    ],
)
def test_logical_vs_physical_permutation_invariance(mode: str, r: int) -> None:
    inp = _make_inputs(b=1, hq=4, hkv=2, tq=12, tk=12, d=8, seed=19)
    cfg = OracleConfig(mode=mode, token_budget=6, block_size=r, seed=42)  # type: ignore[arg-type]
    out_ord = OracleAttentionBackend(cfg)(inp).output

    perm = torch.tensor([7, 2, 11, 0, 5, 9, 1, 10, 4, 8, 3, 6], dtype=torch.long)
    inp_perm = AttentionInputs(
        query=inp.query,
        key=inp.key[:, :, perm, :],
        value=inp.value[:, :, perm, :],
        query_positions=inp.query_positions,
        key_positions=inp.key_positions[:, perm],
        valid_mask=inp.valid_mask[:, :, perm],
        scaling=inp.scaling,
        layer_idx=0,
    )
    out_perm = OracleAttentionBackend(cfg)(inp_perm).output
    torch.testing.assert_close(out_perm, out_ord, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "mode,r",
    [
        ("token_oracle", 1),
        ("block_oracle_sum", 4),
        ("recent", 1),
        ("random", 4),
    ],
)
@torch.no_grad()
def test_qwen3_adapter_oracle_prefill_decode_and_layer_selection(mode: str, r: int) -> None:
    model = _make_tiny_qwen3(seed=42)
    cfg = OracleConfig(
        mode=mode,  # type: ignore[arg-type]
        token_budget=8,
        block_size=r,
        sparse_layers=frozenset({0}),
        seed=42,
    )
    diag = OracleDiagnostics(token_budget=8)
    backend = OracleAttentionBackend(cfg, diagnostics=diag)
    adapter = Qwen3Adapter(query_chunk_size=5, attention_backend=backend)
    adapter.install(model)

    ids = torch.randint(0, 256, (1, 16), dtype=torch.long)
    full_logits = model(input_ids=ids, use_cache=False).logits
    d_sum = diag.summary()
    assert set(d_sum["layers"].keys()) == {"0"}  # layer 1 stayed dense
    assert 0.0 <= d_sum["layers"]["0"]["mass_recall_all_mean"] <= 1.0 + 1e-5
    assert d_sum["layers"]["0"]["effective_tokens_max"] <= 8

    # Prefill (8) + sequential Decode (8) equivalence with DynamicCache
    cache = DynamicCache(config=model.config)
    parts = [model(input_ids=ids[:, :8], cache=cache, use_cache=True).logits]
    for s in range(8, 16):
        parts.append(model(input_ids=ids[:, s : s + 1], cache=cache, use_cache=True).logits)
    seq_logits = torch.cat(parts, dim=1)
    torch.testing.assert_close(seq_logits, full_logits, atol=1e-5, rtol=1e-4)

    # Packed sequence isolation under Oracle sparse backend
    adapter.reset_state()
    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]], dtype=torch.long)
    p_a = torch.randint(0, 256, (1, 12), dtype=torch.long)
    p_b = p_a.clone()
    p_b[:, 6:] = (p_b[:, 6:] + 41) % 256
    out_pa = model(input_ids=p_a, position_ids=pos, use_cache=False).logits
    out_pb = model(input_ids=p_b, position_ids=pos, use_cache=False).logits
    torch.testing.assert_close(out_pa[:, :6], out_pb[:, :6], atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_oracle_xpu_smoke_if_available() -> None:
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("Intel XPU not available")
    dev = torch.device("xpu:0")
    inp = _make_inputs(b=1, hq=4, hkv=2, tq=24, tk=24, d=16, seed=99)
    inp_xpu = AttentionInputs(
        query=inp.query.to(dev, dtype=torch.bfloat16),
        key=inp.key.to(dev, dtype=torch.bfloat16),
        value=inp.value.to(dev, dtype=torch.bfloat16),
        query_positions=inp.query_positions.to(dev),
        key_positions=inp.key_positions.to(dev),
        valid_mask=inp.valid_mask.to(dev),
        scaling=inp.scaling,
        layer_idx=0,
    )
    for mode, r in (("token_oracle", 1), ("block_oracle_sum", 4), ("block_oracle_max", 4), ("recent", 1), ("random", 4)):
        diag = OracleDiagnostics(token_budget=8)
        out = OracleAttentionBackend(
            OracleConfig(mode=mode, token_budget=8, block_size=r), diagnostics=diag  # type: ignore[arg-type]
        )(inp_xpu, query_chunk_size=8)
        torch.xpu.synchronize()
        assert torch.isfinite(out.output).all()
        assert diag.summary()["global"]["effective_tokens_max"] <= 8


def test_cross_layer_pair_metrics_exactness() -> None:
    from hhsa.eval.cross_layer_diag import compute_cross_layer_pair_metrics, summarize_metric_samples

    # 2 eligible queries over 4 keys, K=2
    s_src = torch.tensor([[True, True, False, False], [True, False, True, False]], dtype=torch.bool)
    s_tgt = torch.tensor([[True, False, True, False], [True, False, True, False]], dtype=torch.bool)
    c_src = torch.tensor([[True, True, True, False], [True, True, True, False]], dtype=torch.bool)
    a_tgt = torch.tensor([[0.5, 0.1, 0.3, 0.1], [0.6, 0.05, 0.3, 0.05]], dtype=torch.float32)
    elig = torch.tensor([True, True], dtype=torch.bool)

    res = compute_cross_layer_pair_metrics(
        s_src=s_src, s_tgt=s_tgt, c_src=c_src, a_tgt=a_tgt, eligible_mask=elig
    )
    # Q0: inter(S)=1, union(S)=3 -> Jaccard=1/3; inter(C,S_tgt)=2/2=1.0; mass=0.5+0.1+0.3=0.9
    # Q1: inter(S)=2, union(S)=2 -> Jaccard=1.0; cand_recall=1.0; mass=0.95
    assert abs(float(res["jaccard"][0].item()) - 1.0 / 3.0) < 1e-6
    assert abs(float(res["jaccard"][1].item()) - 1.0) < 1e-6
    assert torch.allclose(res["candidate_recall"], torch.tensor([1.0, 1.0]))
    assert torch.allclose(res["mass_recall"], torch.tensor([0.9, 0.95]))

    summary = summarize_metric_samples(res["mass_recall"].tolist())
    assert summary["count"] == 2
    assert summary["p05"] <= summary["mean"]

