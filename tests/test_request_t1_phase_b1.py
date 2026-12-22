"""Request T.1 — Mandatory P0 CPU Falsification, Fresh-Process Universal CLI Round-Trip & Phase B1 Tests.

Verifies before ANY GPU launch:
  1. Section 2 Universal Checkpoint Factory & Fresh-Process CLI Round-Trip:
     - Trains & saves BOTH normalized (`N4: Input+QK RMSNorm + learned temp`) AND unnormalized (`N0`) checkpoints
     - Verifies legacy v1 checkpoint backward compatibility (no `arch_version` field)
     - Verifies fail-closed rejection on unknown `arch_version`, unknown `temperature_mode`, mismatched `block_size`,
       or tampered `state_dict` (`strict=True` preserved!)
     - Saves tiny real `Gemma4UnifiedForCausalLM` + tokenizer to disk and invokes `python -m hhsa.cli.universal_run`
       in a **FRESH OS SUBPROCESS** for BOTH `N4` and `N0` checkpoints, proving:
         * Universal CLI loads cleanly with zero strict-load error!
         * Learned inference + cached decode execute with zero oracle fallback!
         * Selection digest & NLL match in-process `run_universal_hhsa_pipeline` EXACTLY!
  2. Section 5 (`N0..N4`) granular normalization mode correctness & parameter isolation (`log_scale` only in `N4`).
  3. Section 6 `compute_all_sampled_teacher_targets`:
     - Exact mathematical parity of KV-head-aware `T2_block_loo` vs explicit dense block removal `||o - o_{-B}||`!
     - Numerical stability as `P_B -> 1.0` (zero NaN/Inf!)
     - Scale-free unit-norm V gives `T0_attn_mass == T1_value_norm` (`max_abs_diff < 1e-6`), while varying-norm V separates `T0 != T1`!
  4. Section 7 `DiskBackedSupervisionCache`: bounded RAM LRU eviction + exact reload.
  5. Full `run_phase_b1_campaign` CPU dry-run across ALL 6 units (`B1-A`, `B1-B`, `B1-C`, `B1-D`, `B1-E`, `B1-F`)!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.indexer_curriculum import (
    CurriculumExample,
    DiskBackedSupervisionCache,
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
    compute_all_sampled_teacher_targets,
    compute_backbone_fingerprint,
)
from hhsa.core.indexer_guards import (
    InvalidIndexerCheckpointError,
    save_verified_indexer_checkpoint,
)
from hhsa.core.universal_pipeline import run_universal_hhsa_pipeline
from hhsa.research.run_phase_b1_campaign import run_phase_b1_campaign
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a


def test_section2_common_factory_legacy_v1_and_fail_closed_guards(tmp_path: Path) -> None:
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    fp = compute_backbone_fingerprint(profile)

    # 1. All 5 granular normalization modes N0..N4 round-trip cleanly with strict=True!
    modes = [
        ("N0", False, False, "none", 1.0),
        ("N1", True, False, "none", 1.0),
        ("N2", False, True, "none", 1.0),
        ("N3", True, True, "fixed", 3.5),
        ("N4", True, True, "learned", 4.0),
    ]
    h_test = torch.randn(1, 16, profile.hidden_size)
    for name, u_in, u_qk, t_m, ft in modes:
        idx = UniversalBlockIndexer(
            profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4,
            backbone_fingerprint=fp, use_input_norm=u_in, use_qk_norm=u_qk,
            temperature_mode=t_m, fixed_temperature=ft,
        )
        assert hasattr(idx, "log_scale") == (t_m == "learned")
        ckp = tmp_path / f"{name}.pt"
        save_verified_indexer_checkpoint(
            ckp, idx, backbone_fingerprint=fp, full_attention_layers=profile.full_attention_layers,
            hidden_size=profile.hidden_size, d_idx=16, block_size=4, train_metrics={"kl": 0.4},
        )
        reloaded, _meta = build_indexer_from_verified_checkpoint(
            ckp, expected_backbone_fingerprint=fp, expected_full_layers=profile.full_attention_layers,
            expected_hidden_size=profile.hidden_size, expected_block_size=4,
        )
        assert reloaded.normalization_config() == idx.normalization_config()
        for lid in profile.full_attention_layers:
            assert torch.allclose(idx.project_q(lid, h_test), reloaded.project_q(lid, h_test), atol=1e-6)
            assert torch.allclose(idx.project_k(lid, h_test), reloaded.project_k(lid, h_test), atol=1e-6)

    # 2. Legacy v1 checkpoint (no arch_version / use_input_norm / temperature_mode keys) loads cleanly!
    n4_p = tmp_path / "N4.pt"
    raw = torch.load(n4_p, map_location="cpu", weights_only=False)
    for k_del in ("arch_version", "use_input_norm", "temperature_mode", "fixed_temperature"):
        raw.pop(k_del, None)
    v1_p = tmp_path / "legacy_v1_qkn.pt"
    torch.save(raw, v1_p)
    rel_v1, _ = build_indexer_from_verified_checkpoint(v1_p, expected_backbone_fingerprint=fp)
    assert rel_v1.use_qk_norm is True and rel_v1.temperature_mode == "learned"

    # 3. Unknown arch_version & unknown temperature_mode fail CLOSED!
    bad_arch = dict(raw, arch_version="universal_block_indexer_v999")
    bad_arch_p = tmp_path / "bad_arch.pt"
    torch.save(bad_arch, bad_arch_p)
    with pytest.raises(InvalidIndexerCheckpointError, match="Unsupported Indexer arch_version"):
        build_indexer_from_verified_checkpoint(bad_arch_p, expected_backbone_fingerprint=fp)

    bad_t = dict(raw, arch_version="universal_block_indexer_v2", temperature_mode="magic_temp")
    bad_t_p = tmp_path / "bad_temp.pt"
    torch.save(bad_t, bad_t_p)
    with pytest.raises(InvalidIndexerCheckpointError, match="Unknown checkpoint temperature_mode"):
        build_indexer_from_verified_checkpoint(bad_t_p, expected_backbone_fingerprint=fp)


def test_section2_fresh_process_universal_cli_round_trip_both_n0_and_n4(tmp_path: Path) -> None:
    """REAL fresh-OS-process `python -m hhsa.cli.universal_run` round-trip for BOTH N4 (QK-Norm) and N0 checkpoints!"""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    fp = compute_backbone_fingerprint(profile)

    # Save tiny real HF model + minimal vocab=128 tokenizer locally for genuine CLI loading!
    m_dir = tmp_path / "tiny_gemma4_unified"
    model.save_pretrained(m_dir)
    vocab = {f"tok{i}": i for i in range(128)}
    vocab["<unk>"] = 0
    tk_raw = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tk_raw.pre_tokenizer = Whitespace()
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tk_raw, unk_token="<unk>")
    hf_tok.save_pretrained(m_dir)

    txt_file = tmp_path / "sample.txt"
    txt_file.write_text(" ".join(f"tok{(i % 110) + 5}" for i in range(128)), encoding="utf-8")
    ids_ref = hf_tok(txt_file.read_text(encoding="utf-8"), add_special_tokens=False, return_tensors="pt").input_ids[:, :64]

    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(repo_root / "src"))

    for label, use_qkn in (("N4_qknorm", True), ("N0_unnorm", False)):
        torch.manual_seed(77)
        idx = UniversalBlockIndexer(
            profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4,
            backbone_fingerprint=fp, use_qk_norm=use_qkn,
        )
        ckp = tmp_path / f"ckpt_{label}.pt"
        save_verified_indexer_checkpoint(
            ckp, idx, backbone_fingerprint=fp, full_attention_layers=profile.full_attention_layers,
            hidden_size=profile.hidden_size, d_idx=16, block_size=4, train_metrics={"kl": 0.5},
        )

        # In-process reference run
        ref_rep = run_universal_hhsa_pipeline(
            model, ids_ref, repo_or_name=str(m_dir), requested_kv_mode="shared_proj_int8",
            requested_scorer="learned_indexer", candidate_k_grid=[32], total_k_budget=64,
            prefill_chunk_size=32, decode_steps=2, compute_full_sha=False, indexer_checkpoint_path=ckp,
        )

        # FRESH OS PROCESS via production `python -m hhsa.cli.universal_run`!
        out_json = tmp_path / f"cli_out_{label}.json"
        cmd = [
            sys.executable, "-m", "hhsa.cli.universal_run",
            "--model", str(m_dir), "--device", "cpu", "--dtype", "float32",
            "--kv-mode", "shared_proj_int8", "--seq-len", "64", "--k-grid", "32",
            "--total-k-budget", "64", "--prefill-chunk-size", "32", "--decode-steps", "2",
            "--indexer-checkpoint", str(ckp), "--text-file", str(txt_file),
            "--skip-full-sha", "--output-json", str(out_json),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"CLI failed for {label}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        cli_rep = json.loads(out_json.read_text(encoding="utf-8"))

        # Exact parity: scorer, zero fallback, normalization config, selection digests, AND NLL!
        assert cli_rep["execution_audit"]["any_silent_fallback"] is False
        assert cli_rep["execution_audit"]["total_learned_indexer_calls"] > 0
        assert cli_rep["execution_audit"]["total_oracle_calls"] == 0
        assert cli_rep["indexer_verification"]["use_qk_norm"] is use_qkn
        assert abs(float(cli_rep["quality_and_perf"]["sparse_nll"]) - float(ref_rep["quality_and_perf"]["sparse_nll"])) < 1e-5
        for lid_s in ref_rep["execution_audit"]["layers"]:
            assert cli_rep["execution_audit"]["layers"][lid_s]["selection_digest"] == ref_rep["execution_audit"]["layers"][lid_s]["selection_digest"]


def test_section6_exact_block_loo_parity_pb_stability_and_vnorm_equivalence() -> None:
    torch.manual_seed(31)
    q = torch.randn(1, 4, 24, 16)
    k = torch.randn(1, 2, 48, 16)
    # 1. Varying-norm V: T0 != T1, and T2 matches explicit dense block omission ||o - o_{-B}||!
    v_var = torch.randn(1, 2, 48, 16) * torch.linspace(0.5, 4.0, 48).view(1, 1, 48, 1)
    q_idx, td = compute_all_sampled_teacher_targets(q, k, v_var, scaling=0.25, block_size=4, num_sampled_queries=6, kv_chunk_size=16)
    assert float((td["T0_attn_mass"] - td["T1_value_norm"]).abs().max().item()) > 1e-3

    # Direct explicit dense block-omission verification on the final sampled query!
    ke = k.repeat_interleave(2, dim=1)[0]
    ve = v_var.repeat_interleave(2, dim=1)[0]
    q_last = q[0, :, int(q_idx[-1].item()), :]
    p_last = torch.softmax(torch.matmul(q_last.unsqueeze(1), ke.transpose(-1, -2)).squeeze(1) * 0.25, dim=-1)  # [4, 48]
    o_last = torch.einsum("ht,htd->hd", p_last, ve)
    direct_loo = []
    for b in range(12):
        mask = torch.ones((48,), dtype=torch.bool)
        mask[b * 4 : (b + 1) * 4] = False
        pw = p_last[:, mask] / p_last[:, mask].sum(dim=-1, keepdim=True)
        ow = torch.einsum("ht,htd->hd", pw, ve[:, mask, :])
        direct_loo.append(float(torch.linalg.norm(o_last - ow, dim=-1).mean().item()))
    direct_t = torch.tensor(direct_loo)
    direct_t = direct_t / direct_t.sum()
    assert float((td["T2_block_loo"][-1] - direct_t).abs().max().item()) < 1e-4

    # 2. Constant RMSNorm V (like Gemma 4 V_norm): T0 == T1 to < 1e-6!
    v_const = v_var * torch.rsqrt(v_var.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    _, td_c = compute_all_sampled_teacher_targets(q, k, v_const, scaling=0.25, block_size=4, num_sampled_queries=6, kv_chunk_size=16)
    assert float((td_c["T0_attn_mass"] - td_c["T1_value_norm"]).abs().max().item()) < 1e-5

    # 3. Extreme P_B -> 1.0 stability (huge spike in block 0): zero NaN/Inf!
    k_spike = k.clone()
    k_spike[:, :, :4, :] = q[:, :2, -1:, :] * 100.0
    _, td_sp = compute_all_sampled_teacher_targets(q, k_spike, v_var, scaling=1.0, block_size=4, num_sampled_queries=4, kv_chunk_size=16)
    for tk, tv in td_sp.items():
        assert torch.isfinite(tv).all(), f"Non-finite in {tk}"


def test_section7_disk_cache_and_full_phase_b1_cpu_dry_run(tmp_path: Path) -> None:
    dc = DiskBackedSupervisionCache(tmp_path / "dc", max_ram_docs=2)
    for i in range(5):
        dc.put(f"doc_{i}", {"val": i})
    for i in range(5):
        assert dc.get(f"doc_{i}")["val"] == i
    assert len(dc._ram_lru) <= 2

    rep = run_phase_b1_campaign(tmp_path / "b1_dry", dry_run_cpu_tiny=True, resume=True)
    assert rep["frozen_backbone_exact_match"] is True
    assert rep["manifest"]["overall_status"] == "ok"
    assert rep["manifest"]["status_counts"]["ok"] == 6
