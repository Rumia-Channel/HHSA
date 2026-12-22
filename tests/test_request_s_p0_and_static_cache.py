"""Request S Verification Suite A — P0 Integrity (2.2, 2.3, 2.4), Universal Static Cache (4), Atomic Runner (9)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import (
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedTextConfig,
)

from hhsa.cache.universal_static_cache import LayerCacheSpec, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.experiment_runner import (
    AtomicExperimentLedger,
    CostAwareWallTimeScheduler,
    ExperimentUnitSpec,
)
from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.core.indexer_guards import (
    InvalidIndexerCheckpointError,
    NonFiniteTrainingError,
    dump_strict_json,
    load_verified_indexer_checkpoint,
    save_verified_indexer_checkpoint,
    validate_finite_loss_and_grads,
    verify_indexer_module_finite,
)
from hhsa.core.memory_monitor import ProcessMemoryMonitor
from hhsa.eval.fair_kernel_benchmark import run_fair_6arm_benchmark


def test_p0_2_2_fail_closed_indexer_guards_and_strict_json(tmp_path: Path) -> None:
    idx = UniversalBlockIndexer([5, 11], hidden_size=32, d_idx=16, backbone_fingerprint="fp_model_a")

    # 1. Fail-closed on NaN loss
    with pytest.raises(NonFiniteTrainingError):
        validate_finite_loss_and_grads(torch.tensor(float("nan")), idx, step=0)

    # 2. Fail-closed on NaN gradient
    idx.wq["5"].weight.grad = torch.full_like(idx.wq["5"].weight, float("nan"))
    with pytest.raises(NonFiniteTrainingError):
        validate_finite_loss_and_grads(torch.tensor(0.5), idx, step=1)
    idx.wq["5"].weight.grad = None

    # 3. Fail-closed on saving with NaN metric
    ckpt_p = tmp_path / "idx.pt"
    with pytest.raises(NonFiniteTrainingError):
        save_verified_indexer_checkpoint(
            ckpt_p,
            idx,
            backbone_fingerprint="fp_model_a",
            full_attention_layers=(5, 11),
            hidden_size=32,
            d_idx=16,
            block_size=4,
            train_metrics={"kl_loss_start": float("nan"), "kl_loss_end": float("nan")},
        )
    assert not ckpt_p.exists()

    # 4. Valid save -> valid load -> reject cross-model fingerprint -> reject corrupted weight!
    meta = save_verified_indexer_checkpoint(
        ckpt_p,
        idx,
        backbone_fingerprint="fp_model_a",
        full_attention_layers=(5, 11),
        hidden_size=32,
        d_idx=16,
        block_size=4,
        train_metrics={"kl_loss_start": 2.0, "kl_loss_end": 0.1},
    )
    assert meta["status"] == "valid"

    loaded = load_verified_indexer_checkpoint(
        ckpt_p, expected_backbone_fingerprint="fp_model_a", expected_full_layers=(5, 11), expected_hidden_size=32
    )
    assert loaded["finite_verified"] is True

    with pytest.raises(InvalidIndexerCheckpointError, match="Cross-model Indexer rejected"):
        load_verified_indexer_checkpoint(ckpt_p, expected_backbone_fingerprint="fp_other_model")

    # Corrupt a single element to NaN in-memory -> evaluation guard MUST reject!
    with torch.no_grad():
        idx.wk["11"].weight[0, 0] = float("nan")
    with pytest.raises(InvalidIndexerCheckpointError, match="non-finite weights"):
        verify_indexer_module_finite(idx)

    # 5. Strict JSON sanitization replaces NaN/Inf with null + explicit reasons (allow_nan=False!)
    jpath = tmp_path / "strict.json"
    reasons = dump_strict_json(jpath, {"ok": 1.5, "bad_nan": float("nan"), "nested": {"bad_inf": float("inf")}})
    assert len(reasons) == 2
    parsed = json.loads(jpath.read_text(encoding="utf-8"))
    assert parsed["bad_nan"] is None
    assert parsed["nested"]["bad_inf"] is None
    assert len(parsed["non_finite_sanitization_reasons"]) == 2


def test_p0_2_3_process_memory_monitor_separates_pid_device_peak_steady_and_phases() -> None:
    # Deterministic sequence simulating prefill spike followed by lower steady decode memory!
    samples = iter(
        [
            {"device_instant_nvml_mib": 26000.0, "process_pid_nvml_mib": 24000.0},
            {"device_instant_nvml_mib": 42000.0, "process_pid_nvml_mib": 39500.0},  # prefill peak!
            {"device_instant_nvml_mib": 31000.0, "process_pid_nvml_mib": 28500.0},  # decode steady!
            {"device_instant_nvml_mib": 30500.0, "process_pid_nvml_mib": 28000.0},
        ]
    )
    last = {"device_instant_nvml_mib": 30500.0, "process_pid_nvml_mib": 28000.0}

    def _q() -> dict[str, float | None]:
        nonlocal last
        try:
            last = next(samples)
        except StopIteration:
            pass
        return last

    mon = ProcessMemoryMonitor(sample_interval_ms=5.0, query_fn=_q)
    mon.start(initial_phase="prefill")
    mon._record_sample(_q())
    mon._record_sample(_q())
    mon.mark_phase("decode")
    mon._record_sample(_q())
    rep = mon.stop()

    assert rep.peak_process_nvml_mib == 39500.0
    assert rep.steady_process_nvml_mib == 28000.0
    assert rep.peak_device_nvml_mib == 42000.0
    assert rep.steady_device_nvml_mib == 30500.0
    # Device NVML != Process NVML strictly separated!
    assert rep.peak_device_nvml_mib > rep.peak_process_nvml_mib
    assert "prefill" in rep.phases and "decode" in rep.phases
    assert rep.phases["prefill"].peak_process_nvml_mib == 39500.0
    assert len(rep.measurement_limitations) >= 2


def test_p0_2_4_fair_6arm_4stage_benchmark_contract_cpu() -> None:
    res = run_fair_6arm_benchmark(seq_len=256, k_tokens=64, head_dim=512, num_q_heads=16, num_kv_heads=1, warmup=1, iters=3, device="cpu")
    assert res["gpu_speed_verified"] is False  # honest on CPU!
    arms = res["arms"]
    assert set(arms.keys()) == {
        "A_native_dense_expanded",
        "B_optimized_dense_gqa_no_expand",
        "C_dense_shared_projection_bf16",
        "D_sparse_bf16",
        "E_sparse_shared_proj_int8",
        "F_sparse_shared_proj_int4",
    }
    assert arms["A_native_dense_expanded"]["uses_explicit_kv_expansion"] is True
    assert arms["B_optimized_dense_gqa_no_expand"]["uses_explicit_kv_expansion"] is False
    assert arms["C_dense_shared_projection_bf16"]["output_rel_l2_vs_arm_b"] < 1e-4
    # Sparse arms MUST use real Indexer selection in indexer_inclusive_us & compress KV cleanly!
    for k in ("D_sparse_bf16", "E_sparse_shared_proj_int8", "F_sparse_shared_proj_int4"):
        assert arms[k]["uses_real_indexer_selection"] is True
        assert arms[k]["indexer_inclusive_us"] is not None
        assert arms[k]["attention_layer_us"] is not None
    assert arms["F_sparse_shared_proj_int4"]["kv_cache_bytes"] < arms["E_sparse_shared_proj_int8"]["kv_cache_bytes"]
    assert arms["E_sparse_shared_proj_int8"]["kv_cache_bytes"] < arms["B_optimized_dense_gqa_no_expand"]["kv_cache_bytes"]


def test_p1_4_universal_static_cache_all_6_topologies_addresses_rollback_and_profile_factory() -> None:
    torch.manual_seed(0)
    # Compose ALL 6 topologies into ONE heterogeneous UniversalStaticCache!
    specs = [
        LayerCacheSpec(layer_idx=0, kind="sliding_window_kv", head_dim=32, num_kv_heads=2, num_q_heads=4, sliding_window=16, max_seq_len=256),
        LayerCacheSpec(layer_idx=1, kind="standard_dual_kv", head_dim=32, num_kv_heads=2, num_q_heads=4, max_seq_len=256),
        LayerCacheSpec(layer_idx=2, kind="quantized_dual_kv", head_dim=32, num_kv_heads=2, num_q_heads=4, precision="kivi_k8v4", max_seq_len=256),
        LayerCacheSpec(layer_idx=3, kind="shared_projection_kv", head_dim=512, num_kv_heads=1, num_q_heads=8, precision="shared_proj_int4", max_seq_len=256),
        LayerCacheSpec(layer_idx=4, kind="cross_layer_shared_kv", alias_of_layer_idx=3),
        LayerCacheSpec(layer_idx=5, kind="hybrid_recurrent_state", recurrent_state_shape=(4, 16)),
    ]
    cache = UniversalStaticCache(specs, batch_size=1, device="cpu", dtype=torch.float32)
    ptrs_init = cache.buffer_addresses()

    # Prefill chunk + incremental append transition check (bit-exact vs single prefill!)
    k0 = torch.randn(1, 2, 128, 32)
    v0 = torch.randn(1, 2, 128, 32)
    p3 = torch.randn(1, 1, 128, 512)
    rec5 = torch.randn(1, 4, 16)

    cache.prefill_chunk(0, k=k0[:, :, :120, :], v=v0[:, :, :120, :])
    cache.prefill_chunk(1, k=k0[:, :, :120, :], v=v0[:, :, :120, :])
    cache.prefill_chunk(2, k=k0[:, :, :120, :], v=v0[:, :, :120, :])
    cache.prefill_chunk(3, shared_proj_p=p3[:, :, :120, :])
    cache.prefill_chunk(5, recurrent_state=rec5)
    snap_120 = cache.snapshot()

    for pos in range(120, 128):
        cache.append_token(0, k_tok=k0[:, :, pos : pos + 1, :], v_tok=v0[:, :, pos : pos + 1, :])
        cache.append_token(1, k_tok=k0[:, :, pos : pos + 1, :], v_tok=v0[:, :, pos : pos + 1, :])
        cache.append_token(2, k_tok=k0[:, :, pos : pos + 1, :], v_tok=v0[:, :, pos : pos + 1, :])
        cache.append_token(3, p_tok=p3[:, :, pos : pos + 1, :])

    # Alias layer 4 MUST report owner length 128 and 0 allocated bytes!
    assert cache.get_seq_length(4) == 128
    audit = cache.audit_memory_ownership()
    assert audit["has_shadow_bf16_copy"] is False
    assert audit["persistent_dual_retention_eliminated"] is True
    assert audit["layers"]["4"]["is_alias"] is True
    assert audit["layers"]["4"]["allocated_bytes"] == 0
    assert audit["cuda_graph_verified_on_gpu"] is False

    # Compare incremental prefill+decode vs fresh single-shot prefill -> BIT-EXACT (0.00e+00)!
    cache_ref = UniversalStaticCache(specs, batch_size=1, device="cpu", dtype=torch.float32)
    cache_ref.prefill_chunk(2, k=k0, v=v0)
    cache_ref.prefill_chunk(3, shared_proj_p=p3)
    all_slots = torch.arange(128)
    k_inc, v_inc = cache.gather_kv(2, all_slots)
    k_ref, v_ref = cache_ref.gather_kv(2, all_slots)
    assert float((k_inc - k_ref).abs().max().item()) == 0.0
    assert float((v_inc - v_ref).abs().max().item()) == 0.0
    p_inc = cache.gather_shared_p(4, all_slots)  # read through alias layer 4!
    p_ref = cache_ref.gather_shared_p(3, all_slots)
    assert float((p_inc - p_ref).abs().max().item()) == 0.0

    # Rollback, restore, reset MUST preserve EVERY buffer data_ptr() (CUDA Graph static address guarantee)!
    cache.rollback(120)
    assert cache.get_seq_length(3) == 120
    cache.restore(snap_120)
    assert cache.get_seq_length(3) == 120
    cache.reset()
    assert cache.get_seq_length(3) == 0
    assert cache.buffer_addresses() == ptrs_init

    # Reject self-alias!
    with pytest.raises(ValueError, match="Invalid cross_layer_shared_kv alias"):
        UniversalStaticCache([LayerCacheSpec(layer_idx=0, kind="cross_layer_shared_kv", alias_of_layer_idx=0)])

    # Auto-construct directly from discovered ArchitectureProfile (E2B with native KV-shared layers!)
    e2b_cfg = Gemma4TextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=1, num_global_key_value_heads=1,
        head_dim=32, global_head_dim=64, sliding_window=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        num_kv_shared_layers=2, attention_k_eq_v=False,
    )
    e2b_cfg._attn_implementation = "eager"
    prof_e2b = discover_architecture(Gemma4ForCausalLM(e2b_cfg).eval())
    auto_cache = UniversalStaticCache.from_architecture_profile(prof_e2b, kv_precision_by_layer={1: "kivi_k8v4", 3: "kivi_k8v4"}, max_seq_len=128)
    auto_audit = auto_cache.audit_memory_ownership()
    assert auto_audit["alias_layer_count"] == 2
    assert auto_audit["layers"]["3"]["is_alias"] is True
    assert auto_audit["layers"]["3"]["allocated_bytes"] == 0


def test_p2_9_atomic_experiment_ledger_resume_failure_modes_and_budget_guard(tmp_path: Path) -> None:
    ledger = AtomicExperimentLedger(tmp_path / "exp1", experiment_id="test_exp")
    units = [
        ExperimentUnitSpec("u_ok", context_len=512, arm_id="dense", estimated_seconds=1.0),
        ExperimentUnitSpec("u_nan", context_len=512, arm_id="bad_idx", estimated_seconds=1.0),
        ExperimentUnitSpec("u_oom", context_len=65536, arm_id="dense", estimated_seconds=1.0),
        ExperimentUnitSpec("u_big", context_len=262144, arm_id="dense", estimated_seconds=500.0),
    ]
    calls: list[str] = []

    def _exec(u: ExperimentUnitSpec) -> dict[str, float]:
        calls.append(u.unit_id)
        if u.unit_id == "u_nan":
            return {"nll": float("nan")}
        if u.unit_id == "u_oom":
            raise RuntimeError("CUDA out of memory")
        return {"nll": 2.5}

    sched = CostAwareWallTimeScheduler(max_wall_seconds=100.0, safety_reserve_seconds=20.0, usd_per_hour=4.86, max_usd=5.0)
    man = ledger.run_units(units, _exec, scheduler=sched, resume=True)
    assert man["units"]["u_ok"]["status"] == "ok"
    assert man["units"]["u_nan"]["status"] == "nan_failed"
    assert man["units"]["u_oom"]["status"] == "oom_failed"
    assert man["units"]["u_big"]["status"] == "skipped_budget_guard"
    assert man["overall_status"] == "partial_complete"

    # Resume MUST skip already-verified `u_ok` and NOT re-execute it!
    calls.clear()
    ledger.run_units([units[0]], _exec, resume=True)
    assert calls == []
