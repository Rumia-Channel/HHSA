"""Priority 6 — Model-Agnostic MoE Router Preservation, Drift Diagnostics & Lookahead Overlap Model.

Supports BOTH Target B (`Gemma 4 26B A4B`: 5 Global layers, 128 Experts Top-8) and
MoE precursor (`LiquidAI/LFM2.5-8B-A1B-Base`: 6 Full-Attn layers, 32 Experts Top-4):
  - Captures exact pre-softmax router logits & top-k expert selections non-destructively via hooks.
  - Verifies bit-exact Router / Expert / Gate weight freeze checksums before & after HHSA.
  - Quantifies Sparse Attention error propagation into MoE routing:
      * router_logits_kl (symmetric KL divergence)
      * top_k_expert_agreement (exact ordered & set overlap)
      * expert_set_jaccard
      * routing_margin_delta (top-k vs (k+1)-th logit gap)
      * expert_load_balance_cv & rare_expert_drift
  - Provides Lookahead Indexer + KV Prefetch + Double Buffering overlap schedule analyzer.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.hooks import RemovableHandle


def compute_moe_frozen_checksum(model: nn.Module) -> str:
    """True bit-exact SHA-256 over ALL raw bytes of every Router, Expert, and Gate tensor (zero sampling!)."""
    h = hashlib.sha256()
    count = 0
    for name, p in sorted(model.named_parameters()):
        low = name.lower()
        if any(tok in low for tok in ("router", "expert", "moe", "gate")):
            raw_bytes = p.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy().tobytes()
            h.update(name.encode("utf-8"))
            h.update(str(tuple(p.shape)).encode("utf-8"))
            h.update(str(p.dtype).encode("utf-8"))
            h.update(raw_bytes)
            count += 1
    h.update(f"count={count}".encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class MoERoutingDriftMetrics:
    layer_name: str
    num_tokens: int
    num_experts: int
    top_k: int
    router_logits_kl: float
    router_logits_l2: float
    top1_agreement: float
    topk_set_jaccard: float
    topk_set_exact_match_rate: float
    topk_ordered_exact_match_rate: float
    dense_routing_margin_mean: float
    sparse_routing_margin_mean: float
    dense_load_balance_cv: float
    sparse_load_balance_cv: float
    rare_expert_activation_drift: float


class MoERouterProbe:
    """Non-destructive forward hook capturing router logits/probs and native top-k indices across arbitrary MoE hosts."""

    def __init__(self, model: nn.Module, *, top_k: int = 4) -> None:
        self.model = model
        self.top_k = int(top_k)
        self._handles: list[RemovableHandle] = []
        self.captured_logits: dict[str, list[torch.Tensor]] = {}
        self.captured_are_probs: dict[str, bool] = {}
        self.captured_native_topk: dict[str, list[torch.Tensor]] = {}

    def install(self) -> int:
        """Attach hooks to discovered router modules (Gemma 4 `router.proj`, Mixtral/LFM2.5 `gate`/`router`)."""
        self.uninstall()
        all_names = [name for name, _ in self.model.named_modules()]
        has_router_proj = {n[:-5] for n in all_names if n.lower().endswith(".router.proj")}
        for name, mod in self.model.named_modules():
            low = name.lower()
            is_router = (
                low.endswith(".router.proj")
                or low == "router.proj"
                or ((low.endswith(".router") or low == "router") and name not in has_router_proj)
                or low.endswith(".moe.gate")
                or low.endswith(".block_sparse_moe.gate")
            )
            if is_router:
                self.captured_logits[name] = []
                self.captured_are_probs[name] = False
                self.captured_native_topk[name] = []

                def _hook(_m: nn.Module, _inp: Any, out: Any, *, key: str = name) -> None:
                    # Gemma4TextRouter.proj emits pre-softmax logits; tuple routers may emit (probs, weights, top_k_indices)
                    if isinstance(out, torch.Tensor):
                        t = out.detach().float().cpu()
                        if t.ndim >= 2:
                            self.captured_logits[key].append(t.reshape(-1, t.shape[-1]))
                    elif isinstance(out, (tuple, list)) and len(out) >= 1 and isinstance(out[0], torch.Tensor):
                        t = out[0].detach().float().cpu()
                        if t.ndim >= 2:
                            flat = t.reshape(-1, t.shape[-1])
                            self.captured_logits[key].append(flat)
                            # Detect normalized probability simplex automatically when tuple router outputs probs
                            row_sums = flat.sum(dim=-1)
                            if bool((flat >= -1e-5).all().item() and ((row_sums - 1.0).abs() < 1e-2).all().item()):
                                self.captured_are_probs[key] = True
                        if len(out) >= 3 and isinstance(out[2], torch.Tensor) and out[2].dtype in (torch.int32, torch.int64):
                            self.captured_native_topk[key].append(out[2].detach().cpu().reshape(-1, out[2].shape[-1]))

                self._handles.append(mod.register_forward_hook(_hook))
        return len(self._handles)

    def clear(self) -> None:
        for k in self.captured_logits:
            self.captured_logits[k].clear()
        for k in self.captured_native_topk:
            self.captured_native_topk[k].clear()

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {
            k: torch.cat(v, dim=0) for k, v in self.captured_logits.items() if v
        }

    def snapshot_native_topk(self) -> dict[str, torch.Tensor]:
        return {
            k: torch.cat(v, dim=0) for k, v in self.captured_native_topk.items() if v
        }

    def uninstall(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def compare_moe_routing(
    dense_logits: torch.Tensor,  # [N_tok, E] (logits or probs)
    sparse_logits: torch.Tensor,  # [N_tok, E]
    *,
    layer_name: str,
    top_k: int,
    inputs_are_probs: bool = False,
    dense_native_topk: torch.Tensor | None = None,
    sparse_native_topk: torch.Tensor | None = None,
) -> MoERoutingDriftMetrics:
    """Compute comprehensive routing preservation metrics between Dense and HHSA Sparse runs."""
    d = dense_logits.float().reshape(-1, dense_logits.shape[-1])
    s = sparse_logits.float().reshape(-1, sparse_logits.shape[-1])
    n_tok, n_exp = d.shape
    k = min(int(top_k), n_exp)

    if inputs_are_probs:
        p_d = d.clamp(min=1e-9)
        p_s = s.clamp(min=1e-9)
        p_d = p_d / p_d.sum(dim=-1, keepdim=True)
        p_s = p_s / p_s.sum(dim=-1, keepdim=True)
    else:
        p_d = F.softmax(d, dim=-1).clamp(min=1e-9)
        p_s = F.softmax(s, dim=-1).clamp(min=1e-9)

    kl_ds = (p_d * (p_d.log() - p_s.log())).sum(dim=-1).mean().item()
    kl_sd = (p_s * (p_s.log() - p_d.log())).sum(dim=-1).mean().item()
    sym_kl = 0.5 * (kl_ds + kl_sd)
    l2_diff = float(torch.linalg.norm(d - s) / max(1e-9, float(torch.linalg.norm(d))))

    d_top = dense_native_topk.long().reshape(n_tok, -1)[:, :k] if dense_native_topk is not None else torch.topk(d, k=k, dim=-1).indices
    s_top = sparse_native_topk.long().reshape(n_tok, -1)[:, :k] if sparse_native_topk is not None else torch.topk(s, k=k, dim=-1).indices
    top1_agree = float((d_top[:, 0] == s_top[:, 0]).float().mean().item())

    jaccards: list[float] = []
    set_exact_matches = 0
    ordered_exact_matches = 0
    for i in range(n_tok):
        d_list = d_top[i].tolist()
        s_list = s_top[i].tolist()
        sd_set = set(d_list)
        ss_set = set(s_list)
        jaccards.append(len(sd_set & ss_set) / max(1, len(sd_set | ss_set)))
        if sd_set == ss_set:
            set_exact_matches += 1
        if d_list == s_list:
            ordered_exact_matches += 1

    # Routing margin: gap between k-th and (k+1)-th expert score
    if k < n_exp:
        d_sorted = torch.sort(d, dim=-1, descending=True).values
        s_sorted = torch.sort(s, dim=-1, descending=True).values
        d_margin = float((d_sorted[:, k - 1] - d_sorted[:, k]).mean().item())
        s_margin = float((s_sorted[:, k - 1] - s_sorted[:, k]).mean().item())
    else:
        d_margin, s_margin = 0.0, 0.0

    # Expert load balance (coefficient of variation) & rare expert drift (bottom 25% experts)
    d_counts = torch.bincount(d_top.reshape(-1), minlength=n_exp).float()
    s_counts = torch.bincount(s_top.reshape(-1), minlength=n_exp).float()
    d_cv = float(d_counts.std() / max(1e-9, float(d_counts.mean())))
    s_cv = float(s_counts.std() / max(1e-9, float(s_counts.mean())))

    n_rare = max(1, n_exp // 4)
    rare_idx = torch.argsort(d_counts)[:n_rare]
    d_rare_share = float(d_counts[rare_idx].sum() / max(1.0, float(d_counts.sum())))
    s_rare_share = float(s_counts[rare_idx].sum() / max(1.0, float(s_counts.sum())))

    return MoERoutingDriftMetrics(
        layer_name=layer_name,
        num_tokens=n_tok,
        num_experts=n_exp,
        top_k=k,
        router_logits_kl=round(sym_kl, 6),
        router_logits_l2=round(l2_diff, 6),
        top1_agreement=round(top1_agree, 5),
        topk_set_jaccard=round(sum(jaccards) / max(1, len(jaccards)), 5),
        topk_set_exact_match_rate=round(set_exact_matches / max(1, n_tok), 5),
        topk_ordered_exact_match_rate=round(ordered_exact_matches / max(1, n_tok), 5),
        dense_routing_margin_mean=round(d_margin, 5),
        sparse_routing_margin_mean=round(s_margin, 5),
        dense_load_balance_cv=round(d_cv, 5),
        sparse_load_balance_cv=round(s_cv, 5),
        rare_expert_activation_drift=round(abs(s_rare_share - d_rare_share), 5),
    )


def analyze_moe_lookahead_overlap(
    *,
    full_attention_layers: tuple[int, ...] | list[int] | None = None,
    num_global_layers: int | None = None,
    intervening_moe_layers_per_global: int | None = None,
    moe_ffn_us_per_layer: float,
    indexer_select_us: float,
    kv_prefetch_us: float,
    hbm_contention_factor: float = 1.15,
) -> dict[str, Any]:
    """Analytical schedule model for Lookahead Indexer + KV Prefetch overlapped with MoE Expert GEMM.

    Accepts exact `full_attention_layers` (e.g. LFM2.5 `[2,6,10,14,18,21]` -> gaps `[3,3,3,3,2]`)
    so non-uniform final gaps are modeled accurately! Explicitly labeled ANALYTICAL / THEORETICAL.
    """
    if full_attention_layers is not None and len(full_attention_layers) >= 2:
        sorted_fl = sorted(int(x) for x in full_attention_layers)
        gaps = [max(0, sorted_fl[i + 1] - sorted_fl[i] - 1) for i in range(len(sorted_fl) - 1)]
        n_glob = len(sorted_fl)
    else:
        assert num_global_layers is not None and intervening_moe_layers_per_global is not None
        n_glob = int(num_global_layers)
        gaps = [int(intervening_moe_layers_per_global)] * max(0, n_glob - 1)

    lookahead_work_us = (indexer_select_us + kv_prefetch_us) * hbm_contention_factor
    per_transition_hidden = [min(g * moe_ffn_us_per_layer, lookahead_work_us) for g in gaps]
    total_saved_us = sum(per_transition_hidden)
    total_lookahead_us = lookahead_work_us * len(gaps)
    return {
        "analytical_only_not_gpu_measured": True,
        "num_global_layers": n_glob,
        "intervening_gaps_per_transition": gaps,
        "lookahead_indexer_plus_prefetch_us": round(lookahead_work_us, 1),
        "double_buffer_required_slots": 2,
        "hidden_us_per_transition": [round(x, 1) for x in per_transition_hidden],
        "total_projected_hidden_us_per_token": round(total_saved_us, 1),
        "hiding_efficiency_pct": round(100.0 * total_saved_us / max(1e-6, total_lookahead_us), 1),
    }
