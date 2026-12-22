"""Priority 1 — Repository-Wide Model-Specific Dependency Audit (Categories A–F).

Scans every Python file under `src/hhsa/` for hardcoded model-specific assumptions
(Qwen layer IDs, 8 global layers, D=256, H_kv=4, fixed F2L maps, L3/L11/L31, fixed
context lengths, GPU-specific assumptions) and classifies each module into:
  A. Model-Agnostic Core
  B. Adapter-Isolated Model-Specific Logic
  C. Hardware-Specific Backend
  D. Model-Specific Research Artifacts (preserved untouched for historical reproducibility)
  E. Parameters That Must Be Auto-Calibrated
  F. Portability Blockers Requiring Remediation / Isolation
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src" / "hhsa"
OUT_DIR = REPO_ROOT / "runs" / "phase13_model_agnostic_realignment_20261221"

PATTERNS: dict[str, re.Pattern[str]] = {
    "qwen_layer_list_3_7_11": re.compile(r"\[3,\s*7,\s*11|QWEN_LAYERS|QWEN_F2L"),
    "qwen_f2l_map_11_7": re.compile(r"11:\s*7.*19:\s*15|DEFAULT_F2L"),
    "hardcoded_L3_temporal": re.compile(r"target_layer.*=\s*3|ALLOWED_TEMPORAL_REUSE_LAYERS.*\{3\}|lid\s*==\s*3"),
    "hardcoded_L11_or_L31": re.compile(r"\bL11\b|\bL31\b|in\s*\(7,\s*11\)|in\s*\(3,\s*7,\s*11,\s*31\)"),
    "hardcoded_d256": re.compile(r"d\s*==\s*256|D\s*=\s*256|head_dim\s*==\s*256|head_dim:\s*int\s*=\s*256"),
    "hardcoded_hkv4_or_nrep4": re.compile(r"hkv\s*=\s*4|num_key_value_heads\s*=\s*4|n_rep\s*==\s*4|H_kv=4"),
    "hardcoded_qwen_host_default": re.compile(r'DEFAULT_MODEL_KEY\s*=\s*"qwen|HOSTS\["qwen35-9b"\]'),
    "hardcoded_checkpoint_path": re.compile(r"r2_qwen35_9b|arm8a_64k128k"),
    "hardcoded_64k_128k_budget": re.compile(r"STAGE3_128K_K|R16_GRAD_128K_K|196608|81920"),
    "text_only_multimodal_guard": re.compile(r"_guard_text_forward|pixel_values|mm_token_type_ids"),
    "cuda_or_h100_specific": re.compile(r"65536|SM90|132\s*SM|H100|triton\.jit"),
}


def classify_module(rel_path: str, matched_tags: list[str]) -> str:
    """Assign primary category A–F based on path role and detected hardcoded dependencies."""
    if rel_path.startswith("research/"):
        return "D_model_specific_research_artifacts"
    if rel_path.startswith("adapters/"):
        return "B_adapter_isolated"
    if rel_path.startswith("kernels/"):
        if "hardcoded_L3_temporal" in matched_tags:
            return "F_portability_blocker"
        if "hardcoded_d256" in matched_tags and "r25" in rel_path:
            return "C_hardware_specific_backend"
        if "triton_" in rel_path or "d512_" in rel_path:
            return "C_hardware_specific_backend"
        return "A_model_agnostic_core"
    if rel_path.startswith("core/"):
        if any(t in matched_tags for t in ("qwen_layer_list_3_7_11", "qwen_f2l_map_11_7", "hardcoded_L3_temporal", "hardcoded_d256")):
            return "F_portability_blocker"
        return "A_model_agnostic_core"
    if rel_path.startswith("cache/"):
        if any(t in matched_tags for t in ("hardcoded_L3_temporal", "qwen_f2l_map_11_7")):
            return "F_portability_blocker"
        return "A_model_agnostic_core"
    if rel_path.startswith("eval/"):
        if rel_path.startswith(("eval/s1_", "eval/s2_", "eval/s3_", "eval/a5_", "eval/r14_", "eval/r16_", "eval/r20_", "eval/r25_", "eval/r26_", "eval/r27_", "eval/r29_")):
            return "D_model_specific_research_artifacts"
        if any(t in matched_tags for t in ("qwen_f2l_map_11_7", "hardcoded_qwen_host_default")):
            return "E_auto_calibrated_or_cli_default"
        return "A_model_agnostic_core"
    if rel_path.startswith(("training/", "utils/", "recall_grid/")):
        if "hardcoded_qwen_host_default" in matched_tags:
            return "E_auto_calibrated_or_cli_default"
        return "A_model_agnostic_core"
    return "A_model_agnostic_core"


def run_dependency_audit() -> dict[str, Any]:
    files = sorted(SRC_ROOT.rglob("*.py"))
    by_category: dict[str, list[dict[str, Any]]] = {
        "A_model_agnostic_core": [],
        "B_adapter_isolated": [],
        "C_hardware_specific_backend": [],
        "D_model_specific_research_artifacts": [],
        "E_auto_calibrated_or_cli_default": [],
        "F_portability_blocker": [],
    }
    blockers: list[dict[str, Any]] = []

    for p in files:
        rel = p.relative_to(SRC_ROOT).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        hits: dict[str, list[int]] = {}
        for tag, rx in PATTERNS.items():
            lines = [i + 1 for i, ln in enumerate(text.splitlines()) if rx.search(ln)]
            if lines:
                hits[tag] = lines[:8]
        cat = classify_module(rel, list(hits.keys()))
        rec = {"file": f"src/hhsa/{rel}", "category": cat, "matches": hits}
        by_category[cat].append(rec)
        if cat == "F_portability_blocker":
            blockers.append(rec)

    summary = {
        "schema": "hhsa_model_dependency_audit_v1",
        "total_python_files_scanned": len(files),
        "counts_by_category": {k: len(v) for k, v in by_category.items()},
        "portability_blockers_F": blockers,
        "explicit_architectural_blockers_inventory": [
            {
                "id": "BLK-1",
                "location": "src/hhsa/kernels/triton_l3_temporal_reuse.py + src/hhsa/cache/hybrid_static_graph.py",
                "issue": "Hardcoded ALLOWED_TEMPORAL_REUSE_LAYERS={3} and lid==3 prevents temporal reuse on Gemma 4 12B ([5,11,17,23,29,35,41,47]), Gemma 4 26B ([5,11,17,23,29]), and LFM2.5 MoE ([2,6,10,14,18,21]).",
                "remediation": "Replace with data-driven UniversalTemporalReusePolicy accepting arbitrary calibrated eligible_layers.",
            },
            {
                "id": "BLK-2",
                "location": "src/hhsa/kernels/triton_kivi_static_graph_r25.py + triton_kivi_static_graph_opt.py",
                "issue": "r25 hardcodes D=256 and n_rep==4; opt_v2 lacks D=512 / MQA H_kv=1 / Shared-Projection routing.",
                "remediation": "Introduce UniversalAttentionDispatcher routing D={64,128,256,512}, MQA/GQA/MHA, dual-KIVI, and Gemma 4 D=512 Shared-Projection KV cleanly.",
            },
            {
                "id": "BLK-3",
                "location": "src/hhsa/adapters/hybrid.py:_guard_text_forward",
                "issue": "Unconditionally rejects pixel_values, input_features, mm_token_type_ids, and attention_mask, blocking multimodal Gemma 4 12B/26B and native vision bidirectional masks.",
                "remediation": "Add opt-in multimodal mask-preserving mode + modality-boundary micro-block partitioner while keeping strict text-only guard as safe default.",
            },
            {
                "id": "BLK-4",
                "location": "src/hhsa/eval/phase7_portability.py:HOSTS + adapters/hybrid.py",
                "issue": "Missing Gemma 4 12B QAT (b6ed8627), Gemma 4 26B A4B QAT (f1e06dc5), and LFM2.5-8B-A1B MoE (6cfb83b0) host entries and MoE Router preservation diagnostics.",
                "remediation": "Register all Target A/B & precursor hosts, add UniversalArchitectureDiscovery + CapabilityMatrix, and add Lfm25MoEAdapter + MoE diagnostics.",
            },
            {
                "id": "BLK-5",
                "location": "src/hhsa/eval/r16_grad_weighted_calibrate.py + r27_hybrid_calibrate.py + p8b_formal_gate.py",
                "issue": "Hardcoded QWEN_LAYERS=[3,7,11,15,19,23,27,31], QWEN_F2L={11:7,19:15,23:15,31:27}, and fixed Qwen defaults.",
                "remediation": "Implement model-agnostic UniversalCalibrator discovering layers, topology (independent vs shared), K, C, protected layers, KV precision, and temporal stability automatically; verify with metamorphic tests.",
            },
        ],
        "categories": by_category,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "model_dependency_audit.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_dependency_audit()
    print("SCANNED FILES:", res["total_python_files_scanned"])
    print("CATEGORY COUNTS:", json.dumps(res["counts_by_category"], indent=2))
    print("DETECTED BLOCKERS (F):", [b["file"] for b in res["portability_blockers_F"]])
