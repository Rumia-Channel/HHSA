"""Phase 8C L23 Follower Re-ranking & L27 Local Oracle Intervention Diagnosis (128K).

Reuses the existing generic `StaticFusedSparseBackend` (`rerank_followers=(11, 23)`) and
`fused_follower_rerank_select_expand` kernel with ZERO L23-specific duplicate kernels.

Compares on PG-19 dev 002 & 004 at 128K (`arm3_stage0`):
  - K2048/C8192 baseline: L7 Clamp8K + L11 Re-ranking
  - K4096/C16384 baseline: No Clamp + L11 Re-ranking
Across 8 arms per budget:
  1. base
  2. l23_rerank                  (L23 learned Indexer re-ranking inside C_15)
  3. l23_oracle_in_pool          (L23 Oracle re-selection strictly inside C_15)
  4. l27_pool_oracle             (L27 Oracle Top-C pool + L27 learned Indexer Top-K via reused rerank kernel)
  5. l27_final_oracle            (L27 Oracle Top-K strictly inside L27 learned C_27)
  6. l27_full_oracle             (L27 Oracle Top-K over all causal blocks)
  7. l23_rerank_l27_final_oracle (Joint practical L23 rerank + L27 Oracle-in-Pool)
  8. l23_oracle_l27_full_oracle  (Joint ceiling: L23 Oracle-in-C_15 + L27 Full Oracle)

Strictly separates:
  - Signed Paired delta-NLL vs Dense
  - Per-token NLL diff (arm - base and arm - dense)
  - Dense output distribution fidelity: mean |NLL - Dense|, PosErr, exact Logit KL(p_dense || p_arm), Top-1 agreement
  - Per-layer AMR / Candidate Recall / Final Selection Recall (all 8 layers, highlighting L23, L27, L31)
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, StaticCache

from hhsa.adapters.base import AttentionInputs, AttentionOutput
from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.cache.hybrid_static_graph import (
    StaticFusedSparseBackend,
    _sparse_decode_core_reference,
    snapshot_gdn_states,
)
from hhsa.cache.static_candidate_cache import StaticIndexerKVCache
from hhsa.core.indexer import IndexerBank
from hhsa.eval.e2e_benchmark import HOSTS
from hhsa.eval.s1_stage_b_optimized import (
    DEFAULT_F2L,
    StaticDenseTritonGraphBackend,
    _log,
)
from hhsa.eval.s2_long_quality_ablation import (
    LayerDiagnosticsTracker,
    compute_kv_prefix_checksum,
    restore_shared_prefill_state,
    snapshot_indexer_cache_tail,
    streaming_block_attention_mass,
)
from hhsa.eval.s2_long_quality_eval import (
    A100_80GB_USD_PER_SEC,
    QualitySample,
    load_split_documents,
)
from hhsa.eval.s3_l11_rerank_eval import _DualBankPrefillBackend
from hhsa.kernels.triton_fused_selection import (
    direct_expand_block_slots_to_tokens,
    fused_follower_rerank_select_expand,
)
from hhsa.utils.device import synchronize


@dataclass(frozen=True)
class DiagArmSpec:
    name: str
    k_tokens: int
    c_tokens: int
    l7_clamp_dist: int | None
    l23_mode: str  # "shared" | "rerank" | "oracle_in_pool"
    l27_mode: str  # "learned" | "pool_oracle" | "final_oracle" | "full_oracle"
    block_size: int = 4


def build_diag_arms(block_size: int = 4) -> list[DiagArmSpec]:
    """Build the 16 intervention arms (8 at K2048 w/ L7 clamp8k, 8 at K4096 w/o clamp)."""
    specs: list[DiagArmSpec] = []
    configs: list[tuple[int, int, int | None, str]] = [
        (2048, 8192, 8192, "k2048_c8192_l7c8k"),
        (4096, 16384, None, "k4096_c16384_noc"),
    ]
    modes: list[tuple[str, str, str]] = [
        ("base", "shared", "learned"),
        ("l23_rerank", "rerank", "learned"),
        ("l23_oracle_in_pool", "oracle_in_pool", "learned"),
        ("l27_pool_oracle", "shared", "pool_oracle"),
        ("l27_final_oracle", "shared", "final_oracle"),
        ("l27_full_oracle", "shared", "full_oracle"),
        ("l23_rerank_l27_final_oracle", "rerank", "final_oracle"),
        ("l23_oracle_l27_full_oracle", "oracle_in_pool", "full_oracle"),
    ]
    for k_tok, c_tok, l7_clamp, btag in configs:
        for mname, l23_m, l27_m in modes:
            specs.append(
                DiagArmSpec(
                    name=f"{btag}_{mname}",
                    k_tokens=k_tok,
                    c_tokens=c_tok,
                    l7_clamp_dist=l7_clamp,
                    l23_mode=l23_m,
                    l27_mode=l27_m,
                    block_size=block_size,
                )
            )
    return specs


def _oracle_topk_blocks(
    block_mass: torch.Tensor,
    *,
    k_sel: int,
    q_blk: int,
    allowed_pool: torch.Tensor | None = None,
    enforce_sink: bool = True,
) -> torch.Tensor:
    """Select top-k_sel block indices from block_mass, optionally restricted to allowed_pool."""
    device = block_mass.device
    if k_sel <= 0 or q_blk <= 0:
        return torch.empty((0,), dtype=torch.int32, device=device)
    scores = block_mass.clone()
    if allowed_pool is not None:
        valid_pool = torch.unique(allowed_pool[(allowed_pool >= 0) & (allowed_pool < q_blk)].to(torch.long))
        masked = torch.full_like(scores, float("-inf"))
        if valid_pool.numel() > 0:
            masked.index_copy_(0, valid_pool, scores.index_select(0, valid_pool))
        scores = masked
    if enforce_sink and q_blk > 0:
        if allowed_pool is None or float(scores[0].item()) > float("-inf"):
            scores[0] = 2.0
    k_eff = min(int(k_sel), int((scores > float("-inf")).sum().item()))
    if k_eff <= 0:
        return torch.empty((0,), dtype=torch.int32, device=device)
    return torch.topk(scores, k=k_eff, largest=True, sorted=True).indices.to(torch.int32)


def _blocks_to_token_slots(
    sel_blks: torch.Tensor,
    q_pos_t: torch.Tensor,
    *,
    token_budget: int,
    block_size: int,
) -> torch.Tensor:
    k_blks = max(1, int(token_budget) // int(block_size))
    if sel_blks.numel() < k_blks:
        pad = torch.full((k_blks - sel_blks.numel(),), -1, dtype=torch.int32, device=sel_blks.device)
        fixed = torch.cat([sel_blks.to(torch.int32), pad], dim=0)
    else:
        fixed = sel_blks[:k_blks].to(torch.int32)
    return direct_expand_block_slots_to_tokens(
        fixed, q_pos_t, token_budget=int(token_budget), block_size=int(block_size)
    ).view(1, 1, int(token_budget))


class L23L27InterventionBackend:
    """Wraps StaticFusedSparseBackend with clean L23/L27 local Oracle & Re-ranking interventions.

    - L23 learned rerank uses `inner` directly with `rerank_followers=(11, 23)` (zero duplicate code).
    - L27 `pool_oracle` builds Oracle Top-C (`C_27_oracle`) and reuses `fused_follower_rerank_select_expand`
      with L27's own learned Indexer (`q_idx`, `blk_keys`, `w_idx`) for Final Top-K selection.
    """

    def __init__(
        self,
        inner: StaticFusedSparseBackend,
        *,
        shared_indexer_cache: StaticIndexerKVCache,
        l23_mode: str = "shared",
        l27_mode: str = "learned",
        measure_amr: bool = True,
        amr_stride: int = 8,
        chunk_blocks: int = 1024,
    ) -> None:
        self.inner = inner
        self.inner.indexer_cache = shared_indexer_cache
        self.l23_mode = str(l23_mode)
        self.l27_mode = str(l27_mode)
        self.measure_amr = bool(measure_amr)
        self.amr_stride = max(1, int(amr_stride))
        self.chunk_blocks = int(chunk_blocks)
        self.tracker = LayerDiagnosticsTracker(inner.full_attention_layers, inner.leader_layers)
        self._layer_step_counts: dict[int, int] = {lid: 0 for lid in inner.full_attention_layers}
        self._l27_rerank_packed: torch.Tensor | None = None

    def reset_arm_state(self) -> None:
        self.inner.candidate_buf.reset()
        self.inner.gpu_q_pos.zero_()
        self.tracker.reset()
        for lid in self.inner.full_attention_layers:
            self._layer_step_counts[lid] = 0

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: Any = None,
    ) -> AttentionOutput:
        return self.forward(inputs)

    @torch.no_grad()
    def forward(self, inputs: AttentionInputs) -> AttentionOutput:
        if int(inputs.query.shape[2]) != 1:
            return self.inner.forward(inputs)

        lid = int(inputs.layer_idx)
        q_pos_t = inputs.query_positions.reshape(1).to(torch.long)
        q_pos = int(q_pos_t.item())
        r = self.inner.block_size
        q_blk = q_pos // r
        tail_start = q_blk * r
        tail_len = q_pos - tail_start + 1
        eff_k_blks = max(0, (self.inner.token_budget - tail_len) // r)
        k_sel = min(eff_k_blks, q_blk)
        c_blks = max(k_sel, self.inner.candidate_budget // r)

        step_n = self._layer_step_counts.get(lid, 0)
        self._layer_step_counts[lid] = step_n + 1
        need_amr = self.measure_amr and ((step_n % self.amr_stride) == 0)

        block_mass: torch.Tensor | None = None
        tail_mass: float = 1.0
        override_tok_slots: torch.Tensor | None = None

        # --- L23 Oracle-in-Pool (strictly inside L15's Candidate Pool C_15) ---
        if lid == 23 and self.l23_mode == "oracle_in_pool":
            block_mass, tail_mass = streaming_block_attention_mass(
                inputs.query,
                inputs.key,
                q_pos,
                scaling=float(inputs.scaling),
                block_size=r,
                chunk_blocks=self.chunk_blocks,
            )
            pool_15 = self.inner.candidate_buf.pool_slots_buf(15).view(-1)
            sel_blks = _oracle_topk_blocks(
                block_mass,
                k_sel=k_sel,
                q_blk=q_blk,
                allowed_pool=pool_15,
                enforce_sink=self.inner.enforce_sink_in_sel,
            )
            override_tok_slots = _blocks_to_token_slots(
                sel_blks, q_pos_t, token_budget=self.inner.token_budget, block_size=r
            )
            attn_out = _sparse_decode_core_reference(
                inputs.query, inputs.key, inputs.value, override_tok_slots, scaling=float(inputs.scaling)
            )
            out = AttentionOutput(output=attn_out, selected_positions=None, diagnostics={"attn_weights": None})

        # --- L27 Local Oracle Interventions (pool_oracle | final_oracle | full_oracle) ---
        elif lid == 27 and self.l27_mode in ("pool_oracle", "final_oracle", "full_oracle"):
            layer_idx_mod = self.inner.indexer_bank.get_layer(27)
            h_tok = inputs.hidden_states[:, :1, :]
            # Always update L27 Indexer cache in-place to keep cache consistent across steps
            raw_k = layer_idx_mod.project_k_raw(h_tok)
            blk_keys = self.inner.indexer_cache.decode_update_inplace(
                27,
                raw_k,
                q_pos_t,
                k_norm=layer_idx_mod.k_norm,
                rope_theta=float(layer_idx_mod.config.rope_theta),
                rotary_dim=int(layer_idx_mod.config.rotary_dim),
                pre_pool_k_norm=bool(layer_idx_mod.config.pre_pool_k_norm),
                rms_norm_eps=float(layer_idx_mod.config.rms_norm_eps),
            )
            block_mass, tail_mass = streaming_block_attention_mass(
                inputs.query,
                inputs.key,
                q_pos,
                scaling=float(inputs.scaling),
                block_size=r,
                chunk_blocks=self.chunk_blocks,
            )

            if self.l27_mode == "pool_oracle":
                # 1. Oracle Top-C Candidate Pool C_27_oracle
                c_sel = min(c_blks, q_blk)
                oracle_pool = _oracle_topk_blocks(
                    block_mass,
                    k_sel=c_sel,
                    q_blk=q_blk,
                    allowed_pool=None,
                    enforce_sink=self.inner.enforce_sink_in_sel,
                )
                pool_buf = self.inner.candidate_buf.pool_slots_buf(27)
                pool_buf.fill_(-1)
                if oracle_pool.numel() > 0:
                    pool_buf[0, 0, : oracle_pool.numel()].copy_(oracle_pool)
                # 2. Reuse existing fused_follower_rerank_select_expand with L27 learned Indexer!
                q_idx = layer_idx_mod.project_q(h_tok, q_pos_t.view(1, 1))
                w_idx = layer_idx_mod.project_w(h_tok)
                if self._l27_rerank_packed is None or int(self._l27_rerank_packed.numel()) != c_blks:
                    self._l27_rerank_packed = torch.empty((c_blks,), dtype=torch.int64, device=q_pos_t.device)
                fused_follower_rerank_select_expand(
                    q_idx,
                    blk_keys,
                    w_idx,
                    pool_buf,
                    q_pos_t,
                    block_size=r,
                    token_budget=self.inner.token_budget,
                    mandatory_sink_blocks=self.inner.mandatory_sink_blocks,
                    enforce_sink_in_sel=self.inner.enforce_sink_in_sel,
                    packed_buf=self._l27_rerank_packed,
                    token_buf=self.inner.candidate_buf.token_slots_buf(27).view(-1),
                )
                override_tok_slots = self.inner.candidate_buf.token_slots_buf(27)

            elif self.l27_mode == "final_oracle":
                # 1. Run normal learned L27 Indexer to populate learned pool_slots_buf(27)
                q_idx = layer_idx_mod.project_q(h_tok, q_pos_t.view(1, 1))
                w_idx = layer_idx_mod.project_w(h_tok)
                from hhsa.kernels.triton_fused_selection import fused_leader_score_select_expand

                sel = fused_leader_score_select_expand(
                    q_idx,
                    blk_keys,
                    w_idx,
                    q_pos_t,
                    block_size=r,
                    token_budget=self.inner.token_budget,
                    candidate_budget=self.inner.candidate_budget,
                    mandatory_sink_blocks=self.inner.mandatory_sink_blocks,
                    enforce_sink_in_sel=self.inner.enforce_sink_in_sel,
                    score_buf=self.inner.candidate_buf.score_scratch_buf(27),
                    packed_buf=self.inner.candidate_buf.packed_scratch_buf(27),
                    token_buf=self.inner.candidate_buf.token_slots_buf(27).view(-1),
                )
                self.inner.candidate_buf.pool_slots_buf(27).copy_(sel.pool_block_slots)
                # 2. Oracle Top-K strictly inside learned C_27
                learned_pool = self.inner.candidate_buf.pool_slots_buf(27).view(-1)
                sel_blks = _oracle_topk_blocks(
                    block_mass,
                    k_sel=k_sel,
                    q_blk=q_blk,
                    allowed_pool=learned_pool,
                    enforce_sink=self.inner.enforce_sink_in_sel,
                )
                tok_slots = _blocks_to_token_slots(
                    sel_blks, q_pos_t, token_budget=self.inner.token_budget, block_size=r
                )
                self.inner.candidate_buf.token_slots_buf(27).copy_(tok_slots)
                override_tok_slots = self.inner.candidate_buf.token_slots_buf(27)

            else:  # full_oracle
                c_sel = min(c_blks, q_blk)
                oracle_pool = _oracle_topk_blocks(
                    block_mass,
                    k_sel=c_sel,
                    q_blk=q_blk,
                    allowed_pool=None,
                    enforce_sink=self.inner.enforce_sink_in_sel,
                )
                pool_buf = self.inner.candidate_buf.pool_slots_buf(27)
                pool_buf.fill_(-1)
                if oracle_pool.numel() > 0:
                    pool_buf[0, 0, : oracle_pool.numel()].copy_(oracle_pool)
                sel_blks = oracle_pool[:k_sel]
                tok_slots = _blocks_to_token_slots(
                    sel_blks, q_pos_t, token_budget=self.inner.token_budget, block_size=r
                )
                self.inner.candidate_buf.token_slots_buf(27).copy_(tok_slots)
                override_tok_slots = self.inner.candidate_buf.token_slots_buf(27)

            attn_out = _sparse_decode_core_reference(
                inputs.query, inputs.key, inputs.value, override_tok_slots, scaling=float(inputs.scaling)
            )
            out = AttentionOutput(output=attn_out, selected_positions=None, diagnostics={"attn_weights": None})

        else:
            # Standard path (including L7 clamp8k, L11 rerank, AND L23 learned rerank!)
            out = self.inner.forward(inputs)

        if not need_amr:
            return out

        leader_id = self.inner.follower_to_leader.get(lid, lid)
        if override_tok_slots is not None:
            tok_slots_flat = override_tok_slots.view(-1)
        elif lid in self.inner.rerank_followers:
            tok_slots_flat = self.inner.candidate_buf.token_slots_buf(lid).view(-1)
        else:
            tok_slots_flat = self.inner.candidate_buf.token_slots_buf(leader_id).view(-1)

        if block_mass is None:
            block_mass, tail_mass = streaming_block_attention_mass(
                inputs.query,
                inputs.key,
                q_pos,
                scaling=float(inputs.scaling),
                block_size=r,
                chunk_blocks=self.chunk_blocks,
            )

        oracle_amr: float | None = None
        candidate_amr: float | None = None
        candidate_recall: float | None = None
        final_selection_recall: float | None = None
        if q_blk > 0:
            valid_past = tok_slots_flat[(tok_slots_flat >= 0) & (tok_slots_flat < tail_start)]
            if valid_past.numel() > 0:
                past_blks = torch.unique(torch.div(valid_past.to(torch.long), r, rounding_mode="floor"))
                past_blks = past_blks[past_blks < q_blk]
                amr = tail_mass + float(block_mass.index_select(0, past_blks).sum().item())
                sink0 = bool((past_blks == 0).any().item())
                n_blks = int(past_blks.numel())
            else:
                past_blks = torch.empty((0,), dtype=torch.long, device=block_mass.device)
                amr = tail_mass
                sink0 = False
                n_blks = 0
            if k_sel > 0:
                scores_for_topk = block_mass.clone()
                if self.inner.enforce_sink_in_sel and self.inner.mandatory_sink_blocks > 0:
                    sink_n = min(self.inner.mandatory_sink_blocks, k_sel, q_blk)
                    scores_for_topk[:sink_n] = 2.0
                oracle_blks = torch.topk(scores_for_topk, k=k_sel, largest=True, sorted=False).indices
                oracle_amr = min(1.0, tail_mass + float(block_mass.index_select(0, oracle_blks).sum().item()))
                pool_slots = self.inner.candidate_buf.pool_slots_buf(leader_id).view(-1)
                valid_pool = torch.unique(pool_slots[(pool_slots >= 0) & (pool_slots < q_blk)].to(torch.long))
                if valid_pool.numel() > 0:
                    candidate_amr = min(1.0, tail_mass + float(block_mass.index_select(0, valid_pool).sum().item()))
                    candidate_recall = float(torch.isin(oracle_blks, valid_pool).float().mean().item())
                else:
                    candidate_amr = min(1.0, tail_mass)
                    candidate_recall = 0.0
                final_selection_recall = (
                    float(torch.isin(oracle_blks, past_blks).float().mean().item())
                    if past_blks.numel() > 0
                    else 0.0
                )
        else:
            amr = 1.0
            sink0 = True
            n_blks = 0

        self.tracker.record(
            lid,
            min(1.0, amr),
            sink0,
            n_blks,
            oracle_amr=oracle_amr,
            candidate_amr=candidate_amr,
            candidate_recall=candidate_recall,
            final_selection_recall=final_selection_recall,
        )
        return out


def compute_dense_fidelity_metrics(
    cand_logits_cpu: list[torch.Tensor],
    dense_logits_cpu: list[torch.Tensor],
    cand_nlls: Sequence[float],
    dense_nlls: Sequence[float],
) -> dict[str, Any]:
    """Compute signed dNLL, L1 |NLL-Dense|, PosErr, exact Logit KL(p_dense || p_cand), and Top-1 match."""
    diffs = [float(c) - float(d) for c, d in zip(cand_nlls, dense_nlls)]
    kls: list[float] = []
    top1_hits: list[float] = []
    for cl, dl in zip(cand_logits_cpu, dense_logits_cpu):
        log_p_d = F.log_softmax(dl, dim=-1)
        log_p_c = F.log_softmax(cl, dim=-1)
        p_d = log_p_d.exp()
        kl = float((p_d * (log_p_d - log_p_c)).sum(dim=-1).item())
        kls.append(max(0.0, kl))
        top1_hits.append(1.0 if int(cl.argmax(dim=-1).item()) == int(dl.argmax(dim=-1).item()) else 0.0)
    return {
        "signed_delta_nll": round(statistics.fmean(diffs), 6),
        "median_token_delta_nll": round(statistics.median(diffs), 6),
        "l1_nll_error_vs_dense": round(statistics.fmean(abs(x) for x in diffs), 6),
        "pos_nll_error_vs_dense": round(statistics.fmean(max(0.0, x) for x in diffs), 6),
        "mean_logit_kl_vs_dense": round(statistics.fmean(kls), 6),
        "median_logit_kl_vs_dense": round(statistics.median(kls), 6),
        "top1_agreement_vs_dense": round(statistics.fmean(top1_hits), 6),
        "per_token_delta_nll_vs_dense": [round(x, 6) for x in diffs],
        "per_token_logit_kl": [round(x, 6) for x in kls],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8C L23 Re-ranking & L27 Local Oracle 128K Diagnosis.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--nll-eval-tokens", type=int, default=32)
    parser.add_argument("--amr-stride", type=int, default=8)
    parser.add_argument(
        "--doc-ids",
        type=str,
        nargs="+",
        default=[
            "pg19_validation_002_03927e9d14",
            "pg19_validation_004_bc2797f46e",
        ],
    )
    parser.add_argument("--max-wall-s", type=float, default=200.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_jsonl = out_dir / "l23_l27_diag_records.jsonl"
    if records_jsonl.exists():
        records_jsonl.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    host = HOSTS["qwen35-9b"]
    model_dir = Path(args.model_root) / host.repo / host.revision
    _log(t0, f"Loading Qwen3.5-9B-Base and checkpoint {args.checkpoint}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    text_cfg = model.config.get_text_config(decoder=True)
    num_q_heads = int(text_cfg.num_attention_heads)
    head_dim = int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // num_q_heads))
    full_attn_layers = [
        i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"
    ]
    cache_argument = host.cache_argument

    bank, _ = IndexerBank.load_checkpoint(args.checkpoint, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()
    block_size = int(bank.config.block_size)

    adapter = Qwen35Adapter()
    adapter.install(model)

    docs, _ = load_split_documents(args.corpus_dir, "dev")
    docs_by_id = {str(d.get("doc_id")): d for d in docs}
    arms = build_diag_arms(block_size=block_size)
    max_cache_len = args.seq_len + args.nll_eval_tokens + 24

    all_records: list[dict[str, Any]] = []

    for s_idx, doc_id in enumerate(args.doc_ids):
        if s_idx > 0 and time.perf_counter() - t0 > args.max_wall_s - 35.0:
            _log(t0, f"Hit wall guard before {doc_id}; stopping cleanly.")
            break
        doc = docs_by_id[doc_id]
        need = args.seq_len + args.nll_eval_tokens
        toks = tokenizer.encode(doc["text"][:750_000], add_special_tokens=False)
        if len(toks) < need:
            toks = tokenizer.encode(doc["text"], add_special_tokens=False)
        sample = QualitySample(
            sample_id=f"pg19_dev_{doc_id}_L{args.seq_len}",
            task="paired_nll",
            seq_len=args.seq_len,
            split="dev",
            seed=30_000 + args.seq_len + s_idx,
            prompt_ids=toks[: args.seq_len],
            eval_continuation_ids=toks[args.seq_len : need],
            metadata={"doc_id": doc_id, "title": str(doc.get("title", ""))},
        )
        seq_len = len(sample.prompt_ids)
        cont_ids = sample.eval_continuation_ids
        prompt_t = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)

        idx_cache = StaticIndexerKVCache(
            active_layers=full_attn_layers,
            max_cache_len=max_cache_len,
            block_size=block_size,
            num_k_heads=int(bank.config.num_k_heads),
            head_dim=int(bank.config.head_dim),
            dtype=torch.bfloat16,
            device=device,
            unrot_layers=(7,),
        )
        cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        t_pre0 = time.perf_counter()
        adapter.set_attention_backend(_DualBankPrefillBackend({"arm": bank}, {"arm": idx_cache}))
        with torch.no_grad():
            out_pre = model(
                input_ids=prompt_t,
                cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
                use_cache=True,
                logits_to_keep=1,
                **{cache_argument: cache},
            )
            synchronize(device)
            prefill_s = round(time.perf_counter() - t_pre0, 3)
            logits_pre_fp32 = out_pre.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32).clone()
            del out_pre, prompt_t

        start_blk = seq_len // block_size
        gdn_post = snapshot_gdn_states(cache)
        idx_tail_post = snapshot_indexer_cache_tail(idx_cache, start_blk)
        kv_checksum = compute_kv_prefix_checksum(cache, full_attn_layers, seq_len)

        # 1. Run dense_bf16 once per book to capture exact 32-step Dense logits for KL & L1 fidelity
        restore_shared_prefill_state(
            cache=cache,
            seq_len=seq_len,
            gdn_post=gdn_post,
            idx_tail_post=[],
            expected_kv_checksum=kv_checksum,
            full_attn_layers=full_attn_layers,
        )
        adapter.set_attention_backend(
            StaticDenseTritonGraphBackend(num_q_heads=num_q_heads, head_dim=head_dim, device=device)
        )
        dense_logits_cpu: list[torch.Tensor] = [logits_pre_fp32]
        dense_nlls: list[float] = [
            float(F.cross_entropy(logits_pre_fp32, torch.tensor([cont_ids[0]], dtype=torch.long)).item())
        ]
        with torch.no_grad():
            for step_idx in range(len(cont_ids) - 1):
                inp = torch.tensor([[cont_ids[step_idx]]], dtype=torch.long, device=device)
                cp = torch.tensor([seq_len + step_idx], dtype=torch.long, device=device)
                step_out = model(
                    input_ids=inp,
                    cache_position=cp,
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache},
                )
                lg = step_out.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
                dense_logits_cpu.append(lg)
                dense_nlls.append(
                    float(F.cross_entropy(lg, torch.tensor([cont_ids[step_idx + 1]], dtype=torch.long)).item())
                )
        _log(t0, f"L={seq_len} {doc_id[:20]} dense_bf16: nll={statistics.fmean(dense_nlls):.4f} (prefill={prefill_s}s)")

        # 2. Evaluate all 16 intervention arms
        for spec in arms:
            if time.perf_counter() - t0 > args.max_wall_s - 5.0:
                _log(t0, f"Hit wall guard before {spec.name} on {doc_id}; stopping cleanly.")
                break
            restore_shared_prefill_state(
                cache=cache,
                seq_len=seq_len,
                gdn_post=gdn_post,
                idx_tail_post=idx_tail_post,
                expected_kv_checksum=kv_checksum,
                full_attn_layers=full_attn_layers,
            )
            rerank_followers = (11, 23) if spec.l23_mode == "rerank" else (11,)
            clamp_map = {7: spec.l7_clamp_dist} if spec.l7_clamp_dist is not None else None
            inner = StaticFusedSparseBackend(
                indexer_bank=bank,
                full_attention_layers=full_attn_layers,
                follower_to_leader=dict(DEFAULT_F2L),
                rerank_followers=rerank_followers,
                leader_rel_dist_clamp=clamp_map,
                max_cache_len=max_cache_len,
                token_budget=spec.k_tokens,
                candidate_budget=spec.c_tokens,
                mandatory_sink_blocks=1,
                enforce_sink_in_sel=True,
                dtype=torch.bfloat16,
                device=device,
                enable_partial_graph=False,
                kivi_num_splits=1,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
            )
            arm_backend = L23L27InterventionBackend(
                inner,
                shared_indexer_cache=idx_cache,
                l23_mode=spec.l23_mode,
                l27_mode=spec.l27_mode,
                measure_amr=True,
                amr_stride=args.amr_stride,
            )
            arm_backend.reset_arm_state()
            adapter.set_attention_backend(arm_backend)

            t_a0 = time.perf_counter()
            cand_logits_cpu: list[torch.Tensor] = [logits_pre_fp32]
            cand_nlls: list[float] = [dense_nlls[0]]
            with torch.no_grad():
                for step_idx in range(len(cont_ids) - 1):
                    inp = torch.tensor([[cont_ids[step_idx]]], dtype=torch.long, device=device)
                    cp = torch.tensor([seq_len + step_idx], dtype=torch.long, device=device)
                    step_out = model(
                        input_ids=inp,
                        cache_position=cp,
                        use_cache=True,
                        logits_to_keep=1,
                        **{cache_argument: cache},
                    )
                    lg = step_out.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
                    cand_logits_cpu.append(lg)
                    cand_nlls.append(
                        float(F.cross_entropy(lg, torch.tensor([cont_ids[step_idx + 1]], dtype=torch.long)).item())
                    )
            synchronize(device)
            arm_s = round(time.perf_counter() - t_a0, 3)

            fidelity = compute_dense_fidelity_metrics(cand_logits_cpu, dense_logits_cpu, cand_nlls, dense_nlls)
            amr_summary = arm_backend.tracker.summary()
            rec = {
                "record_type": "l23_l27_diag",
                "seq_len": seq_len,
                "doc_id": doc_id,
                "arm": spec.name,
                "k_tokens": spec.k_tokens,
                "c_tokens": spec.c_tokens,
                "l7_clamp_dist": spec.l7_clamp_dist,
                "l23_mode": spec.l23_mode,
                "l27_mode": spec.l27_mode,
                "mean_nll": round(statistics.fmean(cand_nlls), 6),
                "dense_mean_nll": round(statistics.fmean(dense_nlls), 6),
                "per_token_nll": [round(x, 6) for x in cand_nlls],
                "fidelity_vs_dense": fidelity,
                "amr_summary": amr_summary,
                "arm_decode_s": arm_s,
            }
            all_records.append(rec)
            with records_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            pl = amr_summary.get("per_layer", {})
            _log(
                t0,
                f"L={seq_len} {doc_id[:20]} {spec.name:44s}: dNLL={fidelity['signed_delta_nll']:+.4f} "
                f"L1={fidelity['l1_nll_error_vs_dense']:.4f} KL={fidelity['mean_logit_kl_vs_dense']:.4f} "
                f"L23={pl.get('L23', {}).get('amr_mean')} L27={pl.get('L27', {}).get('amr_mean')} ({arm_s:.2f}s)",
            )
            del arm_backend, inner, cand_logits_cpu

        del cache, idx_cache, gdn_post, idx_tail_post, dense_logits_cpu
        gc.collect()
        torch.cuda.empty_cache()

    wall_s = round(time.perf_counter() - t0, 2)
    summary = {
        "schema_version": "s3_l23_l27_diag_v1",
        "seq_len": args.seq_len,
        "nll_eval_tokens": args.nll_eval_tokens,
        "amr_stride": args.amr_stride,
        "num_records": len(all_records),
        "wall_s": wall_s,
        "cost_usd_est": round(wall_s * A100_80GB_USD_PER_SEC, 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(t0, f"DONE in {wall_s:.2f}s (est ${summary['cost_usd_est']:.4f} Function)")


if __name__ == "__main__":
    main()
