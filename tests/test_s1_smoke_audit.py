"""CPU-only regression tests for s1_smoke_audit zero-CUPTI dispatch tracking and SHA-256."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hhsa.eval import s1_smoke_audit


def _make_fake_hub_wrapper(impl, *, is_new_implementation: bool):
    implementation = impl

    def wrapped(*args, **kwargs):
        _ = is_new_implementation
        return implementation(*args, **kwargs)

    return wrapped


def test_s1_smoke_audit_has_no_cupti_profiler() -> None:
    """Prevent reintroducing torch.profiler / CUPTI which deadlocks on Modal gVisor."""
    from hhsa.eval import a5_static_graph_bench, s1_stage_b_formal, s2_stage_c_profile

    for mod in (s1_smoke_audit, s2_stage_c_profile, a5_static_graph_bench, s1_stage_b_formal):
        src = Path(inspect.getsourcefile(mod)).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("profiler", "ProfilerActivity"):
                raise AssertionError(f"Forbidden CUPTI profiler reference in {mod.__name__}: .{node.attr}")
            if isinstance(node, ast.Name) and node.id == "ProfilerActivity":
                raise AssertionError(f"Forbidden CUPTI ProfilerActivity reference in {mod.__name__}")


def test_stage_b_independent_qsa_symmetry() -> None:
    """Stage B Independent QSA arm must share identical runtime optimizations with HHSA."""
    from hhsa.eval.s1_stage_b_formal import DEFAULT_F2L, build_stage_b_arm_configs

    arms = build_stage_b_arm_configs(follower_to_leader=DEFAULT_F2L)
    assert len(arms) == 6
    by_label = {a["label"]: a for a in arms}
    for kv in ("bf16", "kivi_k8v4", "kivi_k4v4"):
        qsa = by_label[f"independent_qsa_{kv}"]
        hhsa = by_label[f"hhsa_phase5_{kv}"]
        assert qsa["mode"] == "phase5" and qsa["group_size"] == 1
        assert hhsa["mode"] == "phase5" and hhsa["group_size"] == 4
        assert qsa["follower_to_leader"] is None
        assert hhsa["follower_to_leader"] == DEFAULT_F2L
        for k in ("kv_cache_mode", "fast_runtime", "prefill_mode", "indexer_dtype"):
            assert qsa[k] == hhsa[k]


def test_runtime_dispatch_tracker_records_and_restores() -> None:
    def fake_fla_chunk(x):
        return x * 2

    def fake_fallback_rec(x):
        return x + 1

    def fake_conv_fn(x):
        return x

    fake_mod = SimpleNamespace(
        torch_chunk_gated_delta_rule=_make_fake_hub_wrapper(
            fake_fla_chunk, is_new_implementation=True
        ),
        torch_recurrent_gated_delta_rule=_make_fake_hub_wrapper(
            fake_fallback_rec, is_new_implementation=False
        ),
        causal_conv1d_fn=_make_fake_hub_wrapper(
            fake_conv_fn, is_new_implementation=True
        ),
        causal_conv1d_update=_make_fake_hub_wrapper(
            fake_conv_fn, is_new_implementation=False
        ),
    )
    orig_chunk = fake_mod.torch_chunk_gated_delta_rule
    orig_rec = fake_mod.torch_recurrent_gated_delta_rule

    def _run():
        t = torch.ones(2, 4, dtype=torch.bfloat16)
        fake_mod.torch_chunk_gated_delta_rule(t)
        fake_mod.torch_chunk_gated_delta_rule(t)
        fake_mod.torch_recurrent_gated_delta_rule(t)
        fake_mod.causal_conv1d_fn(t)

    summary = s1_smoke_audit._trace_runtime_dispatch(_run, gdn_module=fake_mod)
    assert summary["tracker_method"] == "python_callsite_dispatch_hook_zero_cupti"
    assert summary["fla_chunk_cuda_kernel_fired"] is True
    assert summary["fla_recurrent_cuda_kernel_fired"] is False
    assert summary["causal_conv1d_cuda_kernel_fired"] is True
    assert summary["records"]["torch_chunk_gated_delta_rule"]["calls"] == 2
    assert summary["records"]["torch_chunk_gated_delta_rule"]["first_call_shape"] == [2, 4]
    assert summary["records"]["torch_recurrent_gated_delta_rule"]["calls"] == 1
    # Exact attribute restoration
    assert fake_mod.torch_chunk_gated_delta_rule is orig_chunk
    assert fake_mod.torch_recurrent_gated_delta_rule is orig_rec


def test_runtime_dispatch_tracker_restores_on_exception() -> None:
    def boom(x):
        raise RuntimeError("boom")

    fake_mod = SimpleNamespace(
        torch_chunk_gated_delta_rule=_make_fake_hub_wrapper(
            boom, is_new_implementation=True
        ),
    )
    orig = fake_mod.torch_chunk_gated_delta_rule
    with pytest.raises(RuntimeError, match="boom"):
        s1_smoke_audit._trace_runtime_dispatch(
            lambda: fake_mod.torch_chunk_gated_delta_rule(torch.zeros(1)),
            gdn_module=fake_mod,
        )
    assert fake_mod.torch_chunk_gated_delta_rule is orig


def test_backbone_full_sha256_memoryview_detects_mutation() -> None:
    m = torch.nn.Sequential(
        torch.nn.Linear(8, 8, bias=False),
        torch.nn.Linear(8, 4, bias=True),
    ).to(dtype=torch.bfloat16)
    h1 = s1_smoke_audit._backbone_full_sha256(m)
    h2 = s1_smoke_audit._backbone_full_sha256(m)
    assert h1["sha256"] == h2["sha256"]
    assert h1["hashed_tensors"] == 3
    with torch.no_grad():
        m[0].weight[0, 0] += 1.0
    h3 = s1_smoke_audit._backbone_full_sha256(m)
    assert h3["sha256"] != h1["sha256"]
