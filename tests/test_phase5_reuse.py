"""Unit and parity tests for Phase 5 Final Top-K direct reuse and adaptive sharing."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.cache.candidate_cache import CandidateCache
from hhsa.core.contracts import AttentionInputs
from hhsa.core.hierarchical_indexer import HierarchicalConfig, HierarchicalSparseAttentionBackend
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache
from hhsa.core.phase5_reuse import (
    Phase5Config,
    Phase5EvalDiagnostics,
    Phase5ReuseBackend,
    build_phase5_schedule,
)
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.utils.device import set_seed


def _tiny_qwen3(seed: int = 42, *, num_layers: int = 4) -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _tiny_bank(model: Qwen3ForCausalLM, *, block_size: int = 4, seed: int = 11) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=float(spec.rope_theta),
        block_size=block_size,
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(spec, cfg)
    bank.eval()
    return bank


def test_schedule_rejects_leader_reuse_override() -> None:
    cfg = Phase5Config(
        group_size=4,
        candidate_budget=64,
        token_budget=16,
        layer_mode_overrides={0: "reuse"},
    )
    with pytest.raises(ValueError, match="leader"):
        build_phase5_schedule(range(8), cfg)


@pytest.mark.parametrize(
    "adaptive_mode,default_follower",
    [
        ("fixed", "reuse"),
        ("query_drift_reuse", "reindex"),
        ("query_drift_refresh", "reindex"),
        ("cand_score_margin_refresh", "reindex"),
    ],
)
def test_phase5_dense_limit_equivalence_and_cache_cleanup(
    adaptive_mode: str, default_follower: str
) -> None:
    model = _tiny_qwen3(num_layers=4)
    bank = _tiny_bank(model, block_size=4)
    p5cfg = Phase5Config(
        group_size=4,
        candidate_budget=64,
        token_budget=64,
        default_follower_mode=default_follower,
        adaptive_mode=adaptive_mode,
        adaptive_threshold=0.15,
    )
    diag = Phase5EvalDiagnostics(
        token_budget=64,
        candidate_budget=64,
        group_size=4,
        block_size=4,
        adaptive_mode=adaptive_mode,
        adaptive_threshold=0.15,
    )
    backend = Phase5ReuseBackend(bank, p5cfg, diagnostics=diag)
    adapter = Qwen3Adapter(query_chunk_size=7, attention_backend=backend)
    ids = torch.randint(0, 256, (2, 24))
    attn_mask = torch.ones_like(ids)

    with torch.no_grad():
        dense_logits = model(input_ids=ids, attention_mask=attn_mask).logits
        adapter.install(model)
        try:
            with adapter.request_context("dense_limit"):
                p5_logits = model(input_ids=ids, attention_mask=attn_mask).logits
        finally:
            cc = adapter.get_candidate_cache()
            end_bytes = cc.memory_bytes() if cc is not None else 0
            adapter.uninstall(model)

    torch.testing.assert_close(p5_logits, dense_logits, atol=1e-5, rtol=1e-4)
    assert end_bytes == 0
    assert diag.summary()["candidate_cache_end_bytes"] == 0


@pytest.mark.parametrize(
    "adaptive_mode,default_follower,threshold",
    [
        ("fixed", "reuse", 0.08),
        ("query_drift_reuse", "reindex", 0.12),
        ("query_drift_refresh", "reindex", 0.12),
        ("cand_score_margin_refresh", "reindex", 0.35),
    ],
)
def test_phase5_strict_causality_and_teacher_free_invariance(
    adaptive_mode: str, default_follower: str, threshold: float
) -> None:
    model = _tiny_qwen3(num_layers=4)
    bank = _tiny_bank(model, block_size=4)
    p5cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode=default_follower,
        adaptive_mode=adaptive_mode,
        adaptive_threshold=threshold,
    )
    diag = Phase5EvalDiagnostics(
        token_budget=8,
        candidate_budget=16,
        group_size=4,
        block_size=4,
        adaptive_mode=adaptive_mode,
        adaptive_threshold=threshold,
    )
    b_nod = Phase5ReuseBackend(
        bank, p5cfg, diagnostics=None, return_selected_positions=True, record_last_scores=True
    )
    b_diag = Phase5ReuseBackend(
        bank, p5cfg, diagnostics=diag, return_selected_positions=True, record_last_scores=True
    )

    ids_a = torch.randint(0, 256, (1, 28))
    ids_b = ids_a.clone()
    prefix_len = 19
    ids_b[:, prefix_len:] = (ids_b[:, prefix_len:] + 73) % 256
    attn_mask = torch.ones_like(ids_a)

    ad_nod = Qwen3Adapter(query_chunk_size=7, attention_backend=b_nod)
    ad_diag = Qwen3Adapter(query_chunk_size=7, attention_backend=b_diag)

    with torch.no_grad():
        ad_nod.install(model)
        try:
            with ad_nod.request_context("req_a"):
                out_a = model(input_ids=ids_a, attention_mask=attn_mask).logits
                pos_a = {k: v.clone() for k, v in b_nod.last_selected_positions.items()}
                code_a = {k: v.clone() for k, v in b_nod.last_exec_codes.items()}
            with ad_nod.request_context("req_b"):
                out_b = model(input_ids=ids_b, attention_mask=attn_mask).logits
                pos_b = {k: v.clone() for k, v in b_nod.last_selected_positions.items()}
                code_b = {k: v.clone() for k, v in b_nod.last_exec_codes.items()}
        finally:
            ad_nod.uninstall(model)

        ad_diag.install(model)
        try:
            with ad_diag.request_context("req_diag"):
                out_diag = model(input_ids=ids_a, attention_mask=attn_mask).logits
        finally:
            end_b = ad_diag.get_candidate_cache().memory_bytes()
            ad_diag.uninstall(model)

    torch.testing.assert_close(out_a[:, :prefix_len, :], out_b[:, :prefix_len, :], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_a, out_diag, atol=1e-6, rtol=1e-6)
    assert end_b == 0
    for lid in range(4):
        assert torch.equal(pos_a[lid][:, :prefix_len, :], pos_b[lid][:, :prefix_len, :])
        assert torch.equal(code_a[lid][:, :prefix_len], code_b[lid][:, :prefix_len])


@pytest.mark.parametrize(
    "adaptive_mode,default_follower,threshold",
    [
        ("fixed", "reuse", 0.08),
        ("query_drift_reuse", "reindex", 0.12),
        ("query_drift_refresh", "reindex", 0.12),
        ("cand_score_margin_refresh", "reindex", 0.35),
    ],
)
def test_phase5_prefill_decode_ragged_left_pad_parity(
    adaptive_mode: str, default_follower: str, threshold: float
) -> None:
    model = _tiny_qwen3(num_layers=4)
    bank = _tiny_bank(model, block_size=4)
    p5cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode=default_follower,
        adaptive_mode=adaptive_mode,
        adaptive_threshold=threshold,
    )
    backend = Phase5ReuseBackend(bank, p5cfg, diagnostics=None)
    adapter = Qwen3Adapter(query_chunk_size=5, attention_backend=backend)

    # Row 0: 2 left pads + 24 tokens; Row 1: 0 left pads + 26 tokens -> ragged causal positions
    ids = torch.randint(0, 256, (2, 26))
    attn_mask = torch.ones((2, 26), dtype=torch.long)
    attn_mask[0, :2] = 0
    pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)

    adapter.install(model)
    try:
        with torch.no_grad():
            with adapter.request_context("prefill"):
                full_logits = model(
                    input_ids=ids, attention_mask=attn_mask, position_ids=pos_ids
                ).logits

            # Prefix prefill (22 tokens) + 4 step-by-step cached decode steps
            p_len = 22
            with adapter.request_context("decode_prefill"):
                step = model(
                    input_ids=ids[:, :p_len],
                    attention_mask=attn_mask[:, :p_len],
                    position_ids=pos_ids[:, :p_len],
                    use_cache=True,
                )
            past = step.past_key_values
            dec_logits = [step.logits]
            for t in range(p_len, 26):
                with adapter.request_context(f"dec_{t}"):
                    out_t = model(
                        input_ids=ids[:, t : t + 1],
                        attention_mask=attn_mask[:, : t + 1],
                        position_ids=pos_ids[:, t : t + 1],
                        past_key_values=past,
                        use_cache=True,
                    )
                past = out_t.past_key_values
                dec_logits.append(out_t.logits)
            cat_dec = torch.cat(dec_logits, dim=1)
        end_bytes = adapter.get_candidate_cache().memory_bytes()
    finally:
        adapter.uninstall(model)

    assert end_bytes == 0
    torch.testing.assert_close(cat_dec, full_logits, atol=2e-4, rtol=2e-4)


def test_phase5_packed_doc_and_batch_isolation_and_phase4_reindex_parity() -> None:
    model = _tiny_qwen3(num_layers=4)
    bank = _tiny_bank(model, block_size=4)
    hcfg = HierarchicalConfig(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
    )
    p4_back = HierarchicalSparseAttentionBackend(bank, hcfg, return_selected_positions=True)

    p5_reidx_cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
        adaptive_mode="fixed",
    )
    p5_reidx_back = Phase5ReuseBackend(bank, p5_reidx_cfg, return_selected_positions=True)

    # First verify Phase5 default reindex matches Phase 4 Hierarchical backend bit-for-bit
    torch.manual_seed(0)
    b, tk, hq, hkv, d = 2, 24, 4, 2, 16
    q = torch.randn(b, hq, tk, d)
    k = torch.randn(b, hkv, tk, d)
    v = torch.randn(b, hkv, tk, d)
    h = torch.randn(b, tk, 64)
    qpos = torch.arange(tk).unsqueeze(0).expand(b, tk).clone()
    doc_ids = torch.cat([torch.zeros(12, dtype=torch.long), torch.ones(12, dtype=torch.long)]).unsqueeze(0).expand(b, tk)
    valid = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (qpos[:, None, :] <= qpos[:, :, None])

    idx_state_4 = IndexerKVCache()
    idx_state_5 = IndexerKVCache()
    cc_4 = CandidateCache()
    cc_5 = CandidateCache()

    for lid in range(4):
        inp4 = AttentionInputs(
            query=q, key=k, value=v, query_positions=qpos, key_positions=qpos,
            valid_mask=valid, scaling=1.0 / (d ** 0.5), layer_idx=lid, hidden_states=h,
            indexer_state=idx_state_4, candidate_state=cc_4, request_id="packed", doc_ids=doc_ids,
        )
        inp5 = AttentionInputs(
            query=q, key=k, value=v, query_positions=qpos, key_positions=qpos,
            valid_mask=valid, scaling=1.0 / (d ** 0.5), layer_idx=lid, hidden_states=h,
            indexer_state=idx_state_5, candidate_state=cc_5, request_id="packed", doc_ids=doc_ids,
        )
        o4 = p4_back(inp4, 6)
        o5 = p5_reidx_back(inp5, 6)
        torch.testing.assert_close(o5.output, o4.output, atol=1e-6, rtol=1e-6)
        assert torch.equal(o5.selected_positions, o4.selected_positions)
    assert cc_4.memory_bytes() == 0 and cc_5.memory_bytes() == 0

    # Verify packed document isolation under direct reuse: doc 1 positions never leak into doc 0 and vice versa
    p5_reuse_cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reuse",
        adaptive_mode="fixed",
    )
    diag = Phase5EvalDiagnostics(token_budget=8, candidate_budget=16, group_size=4, block_size=4)
    p5_reuse_back = Phase5ReuseBackend(
        bank, p5_reuse_cfg, diagnostics=diag, return_selected_positions=True
    )
    idx_state_r = IndexerKVCache()
    cc_r = CandidateCache()
    for lid in range(4):
        inp_r = AttentionInputs(
            query=q, key=k, value=v, query_positions=qpos, key_positions=qpos,
            valid_mask=valid, scaling=1.0 / (d ** 0.5), layer_idx=lid, hidden_states=h,
            indexer_state=idx_state_r, candidate_state=cc_r, request_id="packed_reuse", doc_ids=doc_ids,
        )
        out_r = p5_reuse_back(inp_r, 6)
        assert out_r.selected_positions is not None
        # Doc 1 tokens (idx 12..23) must only ever attend to positions >= 12 (or -1 pad)
        doc1_pos = out_r.selected_positions[:, 12:, :]
        assert bool(((doc1_pos >= 12) | (doc1_pos == -1)).all().item())
        # Doc 0 tokens (idx 0..11) must only attend to positions < 12 (or -1 pad)
        doc0_pos = out_r.selected_positions[:, :12, :]
        assert bool(((doc0_pos < 12) | (doc0_pos == -1)).all().item())

    assert cc_r.memory_bytes() == 0
    s = diag.summary()
    assert s["candidate_cache_end_bytes"] == 0
    fstats = s["follower_layers"]
    assert pytest.approx(fstats["reuse_rate_eligible"]) == 1.0
    assert pytest.approx(fstats["raw_scored_candidates_eligible_mean"]) == 0.0
    assert pytest.approx(fstats["net_scored_targets_eligible_mean"]) == 0.0


def test_phase5_decision_cost_accounting_adaptive() -> None:
    model = _tiny_qwen3(num_layers=4)
    bank = _tiny_bank(model, block_size=4)
    p5cfg = Phase5Config(
        group_size=4,
        candidate_budget=12,
        token_budget=8,
        mandatory_sink_blocks=1,
        adaptive_mode="query_drift_reuse",
        adaptive_threshold=0.5,
    )
    diag = Phase5EvalDiagnostics(
        token_budget=8,
        candidate_budget=12,
        group_size=4,
        block_size=4,
        adaptive_mode="query_drift_reuse",
        adaptive_threshold=0.5,
    )
    backend = Phase5ReuseBackend(bank, p5cfg, diagnostics=diag)
    adapter = Qwen3Adapter(query_chunk_size=8, attention_backend=backend)
    ids = torch.randint(0, 256, (1, 24))
    adapter.install(model)
    try:
        with torch.no_grad():
            with adapter.request_context("cost"):
                _ = model(input_ids=ids, attention_mask=torch.ones_like(ids))
    finally:
        adapter.uninstall(model)

    summ = diag.summary()
    f = summ["follower_layers"]
    # 3 * hidden_size(64) = 192 scalar ops; idx_block_dim = 4 * 16 = 64 -> 3.0 block equiv ops
    assert pytest.approx(f["decision_scalar_ops_eligible_mean"], rel=1e-5) == 192.0
    assert pytest.approx(f["decision_block_equiv_eligible_mean"], rel=1e-5) == 3.0
    assert f["net_scored_targets_eligible_mean"] >= f["raw_scored_candidates_eligible_mean"] + 2.99
    assert summ["candidate_cache_end_bytes"] == 0


def test_phase5_eval_nll_retrieval_and_gate5_p4_reduction_check() -> None:
    from hhsa.eval.phase5_eval import (
        _evaluate_phase5_retrieval,
        evaluate_gate5_checks,
        evaluate_phase5_nll,
    )

    class _CharTok:
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [((ord(ch) % 200) + 1) for ch in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(((i - 1) % 90) + 32) for i in ids)

    model = _tiny_qwen3(num_layers=4)
    bank = _tiny_bank(model, block_size=4)
    p5cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reuse",
    )
    tok = _CharTok()
    docs = [
        {"doc_id": f"d{i}", "text": ("hello world passkey test " * 20), "domain": "en", "token_count": 100}
        for i in range(4)
    ]
    nll_res = evaluate_phase5_nll(
        label="unit_p5",
        model=model,
        tokenizer=tok,
        indexer_bank=bank,
        docs=docs,
        seq_len=32,
        p5cfg=p5cfg,
        device=torch.device("cpu"),
        lm_head_chunk_size=16,
        query_chunk_size=8,
        cooldown_s=0.0,
        bootstrap_resamples=20,
        bootstrap_seed=42,
        batch_size=2,
    )
    assert nll_res["candidate_cache_end_bytes"] == 0
    assert nll_res["token_weighted_nll"] == pytest.approx(nll_res["mean_nll"])

    ret_res = _evaluate_phase5_retrieval(
        model=model,
        tokenizer=tok,
        indexer_bank=bank,
        dev_docs=docs,
        seq_len=240,
        p5cfg=p5cfg,
        ret_cfg={"depths": [0.5], "seeds": [42], "max_new_tokens": 4},
        query_chunk_size=32,
        device=torch.device("cpu"),
        batch_size=2,
    )
    assert "retrieval_em" in ret_res
    assert ret_res["candidate_cache_end_bytes"] == 0

    g5_cfg = {
        "max_delta_nll_vs_dense": 0.03,
        "max_delta_nll_vs_phase4": 0.01,
        "max_retrieval_em_drop_pp": 2.0,
        "min_net_reduction_vs_phase4": 1.05,
        "min_net_reduction_vs_qsa": 1.10,
    }
    def _mk_len(red_p4_g4: float, red_qsa: float = 1.60) -> dict[str, dict]:
        return {
            "2048": {
                "phase5": {
                    "delta_total_vs_dense_adapter": {"mean": 0.005},
                    "delta_vs_phase4_parent": {"mean": 0.001},
                    "delta_vs_phase4_g4_baseline": {"mean": 0.001},
                    "red_vs_p4_g4_net": red_p4_g4,
                    "diagnostics_global": {"score_target_reduction_vs_qsa": red_qsa},
                }
            },
            "4096": {
                "phase5": {
                    "delta_total_vs_dense_adapter": {"mean": 0.010},
                    "delta_vs_phase4_parent": {"mean": 0.002},
                    "delta_vs_phase4_g4_baseline": {"mean": 0.002},
                    "red_vs_p4_g4_net": red_p4_g4,
                    "diagnostics_global": {"score_target_reduction_vs_qsa": red_qsa},
                }
            },
        }
    rets = {"2048": {"retrieval_em": 1.0}, "4096": {"retrieval_em": 1.0}}

    # Must FAIL Gate 5 when red_vs_p4_g4_net < 1.05 even if red_vs_qsa >= 1.10
    ok_fail, chk_fail = evaluate_gate5_checks(_mk_len(1.01, 1.60), rets, g5_cfg)
    assert ok_fail is False
    assert chk_fail["red_vs_p4_4096"] is False
    assert chk_fail["red_vs_qsa_4096"] is True

    # Must PASS Gate 5 when red_vs_p4_g4_net >= 1.05
    ok_pass, chk_pass = evaluate_gate5_checks(_mk_len(1.12, 1.95), rets, g5_cfg)
    assert ok_pass is True
    assert all(chk_pass.values())


def test_phase5_full_override_last_in_group_releases_cache() -> None:
    model = _tiny_qwen3(num_layers=4)
    bank = _tiny_bank(model, block_size=4)
    p5cfg = Phase5Config(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
        layer_mode_overrides={3: "full"},
    )
    diag = Phase5EvalDiagnostics(token_budget=8, candidate_budget=16, group_size=4, block_size=4)
    backend = Phase5ReuseBackend(bank, p5cfg, diagnostics=diag)
    adapter = Qwen3Adapter(query_chunk_size=8, attention_backend=backend)
    ids = torch.randint(0, 256, (1, 20))
    adapter.install(model)
    try:
        with torch.no_grad():
            with adapter.request_context("override_full_last"):
                _ = model(input_ids=ids, attention_mask=torch.ones_like(ids))
        end_b = adapter.get_candidate_cache().memory_bytes()
    finally:
        adapter.uninstall(model)
    assert end_b == 0
    assert diag.summary()["candidate_cache_end_bytes"] == 0


def test_phase5_aggregate_reads_yaml_and_legacy_nested_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import yaml
    from hhsa.eval.phase5_eval import run_aggregate_phase5
    from hhsa.utils.run_log import save_run_manifest

    cfg_path = tmp_path / "phase5.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "description": "test",
                "model": {"repo_id": "m", "revision": "r"},
                "eval_corpus": {"dataset_sha": "dsha"},
                "seeds": [42, 43],
                "gate5_criteria": {
                    "max_delta_nll_vs_dense": 0.03,
                    "max_delta_nll_vs_phase4": 0.01,
                    "max_retrieval_em_drop_pp": 2.0,
                    "min_net_reduction_vs_phase4": 1.05,
                    "min_net_reduction_vs_qsa": 1.10,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for idx, seed in enumerate((42, 43)):
        rdir = tmp_path / "runs" / "phase5_reuse" / f"p5_test_s{seed}"
        rdir.mkdir(parents=True, exist_ok=True)
        eval_payload = {
            "spec_meta": {"mode": "selective"},
            "by_length": {
                "4096": {
                    "seq_len": 4096,
                    "scope": "balanced12",
                    "num_docs": 12,
                    "phase5": {
                        "mean_nll": 2.20,
                        "delta_total_vs_dense_adapter": {"mean": 0.01},
                        "delta_vs_phase3_qsa": {"mean": -0.002},
                        "delta_vs_phase4_parent": {"mean": 0.001},
                        "delta_vs_phase4_g4_baseline": {"mean": 0.001},
                        "red_vs_p4_net": 1.5,
                        "red_vs_p4_g4_net": 1.5,
                        "candidate_cache_peak_bytes": 1024,
                        "candidate_cache_end_bytes": 0,
                        "diagnostics_global": {
                            "mass_recall_eligible_mean": 0.96,
                            "candidate_recall_eligible_mean": 0.96,
                            "raw_scored_candidates_eligible_mean": 100.0,
                            "decision_block_equiv_eligible_mean": 0.0,
                            "net_scored_targets_eligible_mean": 100.0,
                            "score_target_reduction_vs_qsa": 2.0,
                        },
                        "diagnostics_follower_layers": {"reuse_rate_eligible": 0.5},
                    },
                }
            },
        }
        (rdir / "eval_full.json").write_text(json.dumps(eval_payload), encoding="utf-8")
        (rdir / "retrieval.json").write_text(
            json.dumps({"by_length": {"4096": {"retrieval_em": 1.0}}}), encoding="utf-8"
        )
        if idx == 0:
            # Legacy bug path: save_run_manifest(rdir / "manifest.json", ...)
            save_run_manifest(rdir / "manifest.json", {"status": "passed"})
        else:
            save_run_manifest(rdir, {"status": "passed"}, "manifest.yaml")

    summary = run_aggregate_phase5(
        config_path=cfg_path,
        specs=["p5_test"],
        out_path=tmp_path / "runs" / "phase5_reuse" / "summary_3seeds.json",
    )
    assert summary["passing_specs"] == ["p5_test"]
    assert summary["configs_3seeds"]["p5_test"]["all_seeds_passed"] is True



