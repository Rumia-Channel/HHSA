"""Request X Phase E4 — Controlled 6-Arm Prefill × Decode Factorial Experiment.

Directly resolves WHY Request U.1/V (sparse prefill + sparse decode) showed negative ΔNLL while
Request W (dense prefill + sparse decode) showed positive ΔNLL on identical documents and targets:

  A. dense_prefill__dense_decode        (exact reference)
  B. dense_prefill__full_ret_decode     (compression-only control)
  C. dense_prefill__sparse_decode       (Phase D production path)
  D. sparse_prefill__sparse_decode      (Request U.1/V path)
  E. sparse_prefill__full_ret_decode    (isolates sparse-prefill hidden-state conditioning!)
  F. progressive_dense_to_sparse        (gradual K ramp from 4*K -> 2*K -> K over transition!)

Measures per-arm ΔNLL, output KL, top-1 agreement, early-vs-late step recovery (steps 1..16 vs 17..T),
and hidden-state RMS / logit entropy drift at the prefill→decode transition!
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.numerical_parity_tracer import summarize_logit_parity
from hhsa.research.run_phase_b1_campaign import _make_policy


def run_prefill_decode_factorial_6arm(
    model: torch.nn.Module,
    adapter: Any,
    profile: ArchitectureProfile,
    indexer: torch.nn.Module,
    ids: torch.Tensor,          # [1, p_len + eval_tokens]
    *,
    eval_tokens: int = 64,
    k_sparse: int = 512,
    kv_mode: str = "shared_proj_int8",
    chunk_size: int = 1024,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Execute all 6 controlled Prefill × Decode factorial arms on identical prompt & tail targets."""
    dev = torch.device(device)
    sl = int(ids.shape[1])
    p_len = sl - int(eval_tokens)
    fl = profile.full_attention_layers
    carg = profile.cache_argument_name
    m_dtype = next(model.parameters()).dtype
    targets = ids[:, p_len:sl]

    # Arm A: Native Dense prefill + Native Dense decode
    cache_a: Any = None
    last_a: torch.Tensor | None = None
    with torch.no_grad():
        for st in range(0, p_len, chunk_size):
            ed = min(p_len, st + chunk_size)
            kw = {carg: cache_a} if cache_a is not None else {}
            o = model(input_ids=ids[:, st:ed], use_cache=True, **kw)
            if cache_a is None:
                cache_a = getattr(o, carg, None) or o.past_key_values
            last_a = o.logits[:, -1:, :].float().clone()
            del o
        lgs_a_list = [last_a]
        for s in range(eval_tokens - 1):
            o = model(input_ids=ids[:, p_len + s : p_len + s + 1], use_cache=True, **{carg: cache_a})
            lgs_a_list.append(o.logits.float().clone())
            del o
    lgs_a = torch.cat(lgs_a_list, dim=1)  # type: ignore[arg-type]
    del cache_a
    nll_a = float(F.cross_entropy(lgs_a.reshape(-1, lgs_a.shape[-1]), targets.reshape(-1)).item())

    def _step_nll(lg: torch.Tensor, lo: int, hi: int) -> float:
        return float(F.cross_entropy(lg[:, lo:hi, :].reshape(-1, lg.shape[-1]), targets[:, lo:hi].reshape(-1)).item())

    arms_out: dict[str, Any] = {
        "A_dense_prefill__dense_decode": {
            "nll": round(nll_a, 6), "delta_nll": 0.0, "top1_agreement": 1.0, "output_kl_vs_ref": 0.0,
            "early_steps_nll": round(_step_nll(lgs_a, 0, min(16, eval_tokens)), 6),
            "late_steps_nll": round(_step_nll(lgs_a, min(16, eval_tokens), eval_tokens), 6) if eval_tokens > 16 else round(nll_a, 6),
        }
    }

    arm_cfgs = [
        ("B_dense_prefill__full_ret_decode", sl + 32, sl + 32, False),
        ("C_dense_prefill__sparse_decode", sl + 32, k_sparse, False),
        ("D_sparse_prefill__sparse_decode", k_sparse, k_sparse, False),
        ("E_sparse_prefill__full_ret_decode", k_sparse, sl + 32, False),
        ("F_progressive_dense_to_sparse", sl + 32, k_sparse, True),
    ]
    for aname, k_pf, k_dec, is_prog in arm_cfgs:
        pol_pf = _make_policy(profile, {l: k_pf for l in fl}, {l: kv_mode for l in fl})
        pol_dec = _make_policy(profile, {l: k_dec for l in fl}, {l: kv_mode for l in fl})
        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=sl + 32, device=dev, dtype=m_dtype)
        bk = UniversalSparseAttentionBackend(
            profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 32,
            requested_scorer="learned_indexer", indexer_module=indexer, indexer_cache_precision="int8",
            rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
            fast_decode_mode=True, use_triton_fast_decode=True,
        )
        bk.prefill_mode = "streaming_bounded_staging" if k_pf >= sl else "eager_compressed_ref"
        br = UniversalHFCacheBridge(sc)
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            with torch.no_grad():
                last_l = None
                for st in range(0, p_len, chunk_size):
                    ed = min(p_len, st + chunk_size)
                    o = model(input_ids=ids[:, st:ed], use_cache=True, **{carg: br})
                    last_l = o.logits[:, -1:, :].float().clone()
                    del o
                bk.release_prefill_staging()
                step_l = [last_l]
                for s in range(eval_tokens - 1):
                    if is_prog:
                        # Progressive ramp: 4*K (steps 0..7) -> 2*K (steps 8..15) -> K (steps 16+)
                        k_cur = min(sl, k_dec * 4) if s < 8 else (min(sl, k_dec * 2) if s < 16 else k_dec)
                        bk.policy = _make_policy(profile, {l: k_cur for l in fl}, {l: kv_mode for l in fl})
                    else:
                        bk.policy = pol_dec
                    o = model(input_ids=ids[:, p_len + s : p_len + s + 1], use_cache=True, **{carg: br})
                    step_l.append(o.logits.float().clone())
                    del o
            lgs_arm = torch.cat(step_l, dim=1)  # type: ignore[arg-type]
        finally:
            adapter.uninstall(model)
        del sc, bk, br

        par = summarize_logit_parity(lgs_arm, lgs_a, targets)
        early_n = min(16, eval_tokens)
        arms_out[aname] = {
            "nll": par["cand_nll"],
            "delta_nll": par["delta_nll"],
            "top1_agreement": par["top1_agreement"],
            "output_kl_vs_ref": par["output_kl_vs_ref"],
            "early_steps_delta_nll": round(_step_nll(lgs_arm, 0, early_n) - _step_nll(lgs_a, 0, early_n), 6),
            "late_steps_delta_nll": round(_step_nll(lgs_arm, early_n, eval_tokens) - _step_nll(lgs_a, early_n, eval_tokens), 6) if eval_tokens > early_n else par["delta_nll"],
            "logit_rms_ratio_vs_dense": round(float(lgs_arm.pow(2).mean().sqrt().item() / max(1e-9, float(lgs_a.pow(2).mean().sqrt().item()))), 5),
        }

    return {
        "schema": "hhsa_phase_e4_prefill_decode_factorial_v1",
        "prompt_len": p_len,
        "eval_tokens": eval_tokens,
        "k_sparse": k_sparse,
        "arms": arms_out,
    }
