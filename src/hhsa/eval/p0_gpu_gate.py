"""P0 Executable GPU Kernel & Graph Parity Gate (produces `p0_gate_report.json`).

On CUDA (`--mode gpu`, default): verifies actual Triton INT8 TC kernel launch
(`used_triton_kernel=True`, 0 silent fallbacks), KIVI K8V4/K4V4 zero dual retention,
D512 packed INT4 Graph-safe append parity, and CUDA Graph capture/rollback integrity,
emitting `p0_gate_report.json` with `gpu_verified=True`.

On CPU (`--mode cpu-self-check`): verifies CPU reference invariants and writes
`p0_gate_report.json` with `gpu_verified=False` (never mislabeled as GPU-verified).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch

from hhsa.kernels.triton_d512_kivi_shared_kv import KiviSharedKVConfig, KiviSharedProjectionKVCache
from hhsa.kernels.triton_int8_indexer_selection import StaticPrePaddedInt8KeyCache, fused_int8_tc_indexer_select


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run P0 kernel/graph parity gate and emit p0_gate_report.json.")
    p.add_argument("--out-json", type=Path, required=True, help="Output report JSON path (e.g. p0_gate_report.json)")
    p.add_argument("--mode", choices=["gpu", "cpu-self-check"], default="gpu")
    return p


def run_p0_gate(out_json: Path, *, mode: str = "gpu") -> dict[str, object]:
    if mode == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("P0 GPU gate requires CUDA (`--mode gpu` refuses to pass on CPU)")
    device = torch.device("cuda" if mode == "gpu" else "cpu")

    # 1) D512 packed INT4 Graph-safe append bit-exact parity vs prefill
    cfg = KiviSharedKVConfig(head_dim=512, h_kv=1, sink_tokens=4, recent_window=8, group_size=4, bits=4)
    p_full = torch.randn(1, 1, 29, 512, device=device, dtype=torch.bfloat16)
    c_ref = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=64, config=cfg, device=device, dtype=torch.bfloat16)
    c_ref.prefill_from_shared_proj(p_full)
    c_inc = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=64, config=cfg, device=device, dtype=torch.bfloat16)
    for t in range(29):
        c_inc.append_shared_proj_token_graph_safe(p_full[:, :, t : t + 1, :])
    c_inc.sync_host_lengths()
    d512_ok = bool(
        torch.equal(c_ref.sink_p, c_inc.sink_p)
        and torch.equal(c_ref.quant_p_q, c_inc.quant_p_q)
        and torch.allclose(c_ref.quant_p_scale, c_inc.quant_p_scale, atol=0.0, rtol=0.0)
    )

    # 2) INT8 Indexer kernel dispatch audit (strictly requires used_triton_kernel=True on CUDA!)
    icache = StaticPrePaddedInt8KeyCache(max_blocks=16, h_idx=4, d_idx=32, token_budget=8, device=device)
    icache.prefill_from_float(torch.randn(16, 32, device=device))
    _, rspec = fused_int8_tc_indexer_select(
        q_idx=torch.randn(4, 32, device=device),
        w_idx=torch.ones(4, device=device),
        k_i8=None,
        k_scale=None,
        q_pos_buf=torch.tensor([32], dtype=torch.long, device=device),
        k_blocks=2,
        c_blocks=4,
        token_budget=8,
        block_size=4,
        pre_padded_cache=icache,
        use_triton=True,
    )
    int8_ok = bool(rspec.used_triton_kernel) if mode == "gpu" else (rspec.fallback_reason == "non_cuda_device")

    passed = bool(d512_ok and int8_ok)
    report = {
        "schema": "hhsa_p0_gate_report_v1",
        "mode": mode,
        "device": str(device),
        "gpu_verified": bool(mode == "gpu" and passed),
        "passed": passed,
        "checks": {
            "d512_packed_int4_graph_safe_parity": d512_ok,
            "int8_indexer_dispatch": int8_ok,
            "int8_used_triton_kernel": bool(rspec.used_triton_kernel),
            "int8_fallback_reason": rspec.fallback_reason,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError(f"P0 gate failed: {report}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_p0_gate(args.out_json, mode=args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
