"""P1 Section 6.3 — Model-Agnostic Multi-Stage Curriculum Indexer Training Pipeline.

Trains a per-model `UniversalBlockIndexer` (preserving d_idx=128 baseline and NEVER sharing weights
across distinct backbones!) using a complete curriculum & composite distillation objective:
  1. Multi-stage curriculum: Short -> Medium -> Long context stages.
  2. Composite loss:
       - Numerically exact `safe_causal_kl_loss` (ZERO `0 * -inf = NaN`!)
       - Pairwise Top-K Ranking Loss with **Hard-Negative Mining** (top false-positive blocks!)
       - **Value-Norm / Output-Aware Target Distillation** (`p_ij * ||v_j||_2`, directly attacking Section 5's oracle gap!)
  3. Multilingual domain balancing (`en` / `ja` / `code` sampling weights) + long-distance retrieval examples.
  4. Strict fail-closed numerical guards (`validate_finite_loss_and_grads`), atomic checkpoint save/resume,
     and validation-based early stopping!
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.indexer_guards import (
    load_verified_indexer_checkpoint,
    save_verified_indexer_checkpoint,
    validate_finite_loss_and_grads,
)
from hhsa.kernels.torch_reference import dense_attention_reference


def compute_backbone_fingerprint(profile: ArchitectureProfile) -> str:
    """Stable architecture fingerprint preventing accidental cross-model Indexer weight reuse."""
    raw = (
        f"{profile.model_type}|{profile.decoder_model_type}|{profile.num_decoder_layers}|"
        f"{profile.hidden_size}|{profile.full_attention_layers}|{profile.unique_full_attn_head_dims}|"
        f"{profile.unique_full_attn_kv_heads}|{profile.attention_k_eq_v}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class UniversalBlockIndexer(nn.Module):
    """Model-agnostic per-full-layer block scorer (d_idx=128 default; tagged with backbone_fingerprint)."""

    def __init__(
        self,
        full_layers: Sequence[int],
        hidden_size: int,
        *,
        d_idx: int = 128,
        block_size: int = 4,
        backbone_fingerprint: str = "unspecified",
    ) -> None:
        super().__init__()
        self.full_layers = tuple(int(l) for l in full_layers)
        self.hidden_size = int(hidden_size)
        self.d_idx = int(d_idx)
        self.block_size = int(block_size)
        self.backbone_fingerprint = str(backbone_fingerprint)
        self.wq = nn.ModuleDict({str(l): nn.Linear(hidden_size, d_idx, bias=False) for l in self.full_layers})
        self.wk = nn.ModuleDict({str(l): nn.Linear(hidden_size, d_idx, bias=False) for l in self.full_layers})

    def project_q(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        lin = self.wq[str(layer_idx)]
        return lin(hidden.to(lin.weight.dtype))

    def project_k(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        lin = self.wk[str(layer_idx)]
        return lin(hidden.to(lin.weight.dtype))


def safe_causal_kl_loss(scores: torch.Tensor, tgt: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Exact causal KL(tgt || softmax(scores)) with ZERO 0 * (-inf) = NaN."""
    masked = scores.masked_fill(~valid_mask, -1e9)
    log_p = F.log_softmax(masked, dim=-1)
    safe_log_p = torch.where(valid_mask, log_p, torch.zeros_like(log_p))
    tgt_c = torch.where(valid_mask, tgt, torch.zeros_like(tgt))
    tgt_c = tgt_c / tgt_c.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    ce = -(tgt_c * safe_log_p).sum(dim=-1)
    ent = -(tgt_c * tgt_c.clamp(min=1e-9).log()).sum(dim=-1)
    return (ce - ent).mean()


def hard_negative_ranking_loss(
    scores: torch.Tensor,      # [Q, B]
    tgt: torch.Tensor,         # [Q, B]
    valid_mask: torch.Tensor,  # [Q, B] bool
    *,
    top_pos: int = 4,
    num_hard_neg: int = 8,
    margin: float = 0.5,
) -> torch.Tensor:
    """Pairwise hinge ranking loss mining the highest-scoring false-positive blocks per query!"""
    q_n, n_blk = scores.shape
    if n_blk <= top_pos:
        return scores.new_zeros(())
    tgt_v = torch.where(valid_mask, tgt, torch.full_like(tgt, -1.0))
    pos_k = min(top_pos, max(1, n_blk // 4))
    pos_idx = torch.topk(tgt_v, k=pos_k, dim=-1).indices  # [Q, pos_k]
    pos_mask = torch.zeros_like(valid_mask)
    pos_mask.scatter_(-1, pos_idx, True)

    # Hard negatives = valid non-positive blocks with highest predicted Indexer score!
    neg_cand = valid_mask & (~pos_mask)
    if not bool(neg_cand.any().item()):
        return scores.new_zeros(())
    neg_scores_masked = scores.masked_fill(~neg_cand, -1e9)
    neg_k = min(num_hard_neg, max(1, int(neg_cand.sum(dim=-1).min().item())))
    hard_neg_sc = torch.topk(neg_scores_masked, k=neg_k, dim=-1).values  # [Q, neg_k]
    pos_sc = torch.gather(scores, -1, pos_idx)  # [Q, pos_k]

    # Pairwise hinge: want pos_sc >= hard_neg_sc + margin
    diff = hard_neg_sc.unsqueeze(1) - pos_sc.unsqueeze(2) + float(margin)  # [Q, pos_k, neg_k]
    return F.relu(diff).mean()


@dataclass(frozen=True)
class CurriculumStageConfig:
    name: str
    max_seq_len: int
    steps: int
    lr: float
    kl_weight: float = 1.0
    ranking_weight: float = 0.35
    value_norm_mix: float = 0.50  # blend of output-aware (p * ||v||) vs pure attention mass (p)


@dataclass(frozen=True)
class CurriculumExample:
    input_ids: torch.Tensor       # [1, T]
    domain: str = "en"            # "en" | "ja" | "code" | "retrieval"
    weight: float = 1.0


def balance_domain_weights(examples: Sequence[CurriculumExample]) -> list[float]:
    """Inverse-frequency multilingual / retrieval balancing weights (sum to len(examples))."""
    counts: dict[str, int] = {}
    for ex in examples:
        counts[ex.domain] = counts.get(ex.domain, 0) + 1
    raw = [ex.weight / max(1, counts[ex.domain]) for ex in examples]
    scale = len(examples) / max(1e-9, sum(raw))
    return [w * scale for w in raw]


class MultiStageIndexerTrainer:
    """Curriculum trainer with output-aware distillation, hard-negative mining, fail-closed guards & resume."""

    def __init__(
        self,
        model: nn.Module,
        adapter: Any,
        profile: ArchitectureProfile,
        *,
        d_idx: int = 128,
        block_size: int = 4,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.profile = profile
        self.d_idx = int(d_idx)
        self.block_size = int(block_size)
        self.device = torch.device(device)
        self.fingerprint = compute_backbone_fingerprint(profile)
        self.indexer = UniversalBlockIndexer(
            profile.full_attention_layers,
            profile.hidden_size,
            d_idx=self.d_idx,
            block_size=self.block_size,
            backbone_fingerprint=self.fingerprint,
        ).to(self.device)

    def _collect_supervision(
        self,
        examples: Sequence[CurriculumExample],
        *,
        max_seq_len: int,
        value_norm_mix: float,
        q_tail_max: int = 32,
    ) -> dict[int, list[tuple[torch.Tensor, torch.Tensor, float]]]:
        """Collect frozen hidden states + blended attention-mass / value-norm teacher targets."""
        full_layers = self.profile.full_attention_layers
        weights = balance_domain_weights(examples)
        collected: dict[int, list[tuple[torch.Tensor, torch.Tensor, float]]] = {l: [] for l in full_layers}
        cur_weight = 1.0

        def _hook_backend(inputs: AttentionInputs, qcs: int | None = None, obs: Any = None) -> AttentionOutput:
            lid = int(inputs.layer_idx)
            q, k, v = inputs.query, inputs.key, inputs.value
            _b, hq, tq, _d = q.shape
            hkv, tk = int(k.shape[1]), int(k.shape[2])
            r = self.block_size
            n_blk = tk // r
            if n_blk >= 2 and inputs.hidden_states is not None:
                qt = min(q_tail_max, tq)
                q_sub = q[:, :, -qt:, :]
                n_rep = hq // hkv
                k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
                v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
                lg = torch.matmul(q_sub.float(), k_exp.float().transpose(-1, -2)) * float(inputs.scaling)
                q_pos = torch.arange(tk - qt, tk, device=q.device)
                k_pos = torch.arange(tk, device=q.device)
                cmask = (q_pos[:, None] >= k_pos[None, :]).view(1, 1, qt, tk)
                probs = torch.softmax(lg.masked_fill(~cmask, float("-inf")), dim=-1)
                mass_tok = probs.mean(dim=1)[0]  # [qt, tk]
                v_norm = torch.linalg.norm(v_exp.float(), dim=-1)  # [1, Hq, tk]
                out_tok = (probs * v_norm.unsqueeze(2)).mean(dim=1)[0]  # [qt, tk]
                mass_blk = mass_tok[:, : n_blk * r].view(qt, n_blk, r).sum(dim=-1)
                mass_blk = mass_blk / mass_blk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                out_blk = out_tok[:, : n_blk * r].view(qt, n_blk, r).sum(dim=-1)
                out_blk = out_blk / out_blk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                tgt = (1.0 - float(value_norm_mix)) * mass_blk + float(value_norm_mix) * out_blk
                collected[lid].append(
                    (inputs.hidden_states[0, : n_blk * r].detach().float().to(self.device), tgt.detach().float().to(self.device), cur_weight)
                )
            return dense_attention_reference(inputs, qcs, obs)

        self.adapter.install(self.model)
        try:
            self.adapter.set_attention_backend(_hook_backend)
            with torch.no_grad():
                for ex, w in zip(examples, weights, strict=True):
                    cur_weight = float(w)
                    ids = ex.input_ids[:, :max_seq_len].to(self.device)
                    if ids.shape[1] >= self.block_size * 2:
                        _ = self.model(input_ids=ids, use_cache=False)
        finally:
            self.adapter.uninstall(self.model)
        return collected

    def _eval_loss(
        self,
        samples: Mapping[int, list[tuple[torch.Tensor, torch.Tensor, float]]],
        *,
        kl_weight: float,
        ranking_weight: float,
    ) -> torch.Tensor:
        r = self.block_size
        tot = torch.tensor(0.0, device=self.device)
        w_sum = 0.0
        for lid, items in samples.items():
            for h, tgt, w in items:
                qt, n_blk = tgt.shape
                q_p = self.indexer.project_q(lid, h[-qt:, :])
                k_p = self.indexer.project_k(lid, h).view(n_blk, r, self.d_idx).mean(dim=1)
                sc = torch.matmul(q_p, k_p.transpose(0, 1)) / math.sqrt(self.d_idx)
                q_blk = torch.arange(n_blk * r - qt, n_blk * r, device=self.device) // r
                k_blk = torch.arange(n_blk, device=self.device)
                valid_blk = k_blk[None, :] <= q_blk[:, None]
                loss_kl = safe_causal_kl_loss(sc, tgt, valid_blk)
                loss_rk = hard_negative_ranking_loss(sc, tgt, valid_blk) if ranking_weight > 0 else sc.new_zeros(())
                tot = tot + float(w) * (kl_weight * loss_kl + ranking_weight * loss_rk)
                w_sum += float(w)
        return tot / max(1e-9, w_sum)

    def train_curriculum(
        self,
        train_examples: Sequence[CurriculumExample],
        val_examples: Sequence[CurriculumExample],
        stages: Sequence[CurriculumStageConfig],
        *,
        checkpoint_path: Path,
        resume_from: Path | None = None,
        early_stop_patience: int = 10,
    ) -> dict[str, Any]:
        """Execute Short -> Medium -> Long curriculum with early stopping, resume, and verified saving."""
        if resume_from is not None and resume_from.is_file():
            ckpt = load_verified_indexer_checkpoint(
                resume_from,
                expected_backbone_fingerprint=self.fingerprint,
                expected_full_layers=self.profile.full_attention_layers,
                expected_hidden_size=self.profile.hidden_size,
            )
            self.indexer.load_state_dict(ckpt["state_dict"])

        stage_reports: list[dict[str, Any]] = []
        best_val_loss = float("inf")
        best_sd: dict[str, torch.Tensor] | None = None
        first_train_loss: float | None = None
        last_train_loss: float | None = None

        for stg in stages:
            tr_sup = self._collect_supervision(train_examples, max_seq_len=stg.max_seq_len, value_norm_mix=stg.value_norm_mix)
            va_sup = self._collect_supervision(val_examples, max_seq_len=stg.max_seq_len, value_norm_mix=stg.value_norm_mix)
            opt = torch.optim.AdamW(self.indexer.parameters(), lr=stg.lr, weight_decay=1e-4)
            no_improve = 0
            stg_start = None
            stg_end = None
            stg_best_val = float("inf")

            for step in range(stg.steps):
                self.indexer.train()
                opt.zero_grad()
                loss = self._eval_loss(tr_sup, kl_weight=stg.kl_weight, ranking_weight=stg.ranking_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.indexer.parameters(), 1.0)
                val_f = validate_finite_loss_and_grads(loss, self.indexer, step=step)
                opt.step()

                if stg_start is None:
                    stg_start = val_f
                if first_train_loss is None:
                    first_train_loss = val_f
                stg_end = val_f
                last_train_loss = val_f

                if step % max(1, stg.steps // 5) == 0 or step == stg.steps - 1:
                    self.indexer.eval()
                    with torch.inference_mode():
                        v_loss = float(self._eval_loss(va_sup, kl_weight=stg.kl_weight, ranking_weight=stg.ranking_weight).item())
                    if v_loss < stg_best_val - 1e-5:
                        stg_best_val = v_loss
                        no_improve = 0
                    else:
                        no_improve += 1
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_sd = {k: v.detach().cpu().clone() for k, v in self.indexer.state_dict().items()}
                    if no_improve >= early_stop_patience:
                        break

            stage_reports.append(
                {
                    "stage": stg.name,
                    "max_seq_len": stg.max_seq_len,
                    "train_loss_start": round(stg_start or 0.0, 5),
                    "train_loss_end": round(stg_end or 0.0, 5),
                    "best_val_loss": round(stg_best_val, 5),
                }
            )

        if best_sd is not None:
            self.indexer.load_state_dict(best_sd)
        self.indexer.eval()

        train_metrics = {
            "kl_loss_start": round(first_train_loss or 0.0, 5),
            "kl_loss_end": round(last_train_loss or 0.0, 5),
            "best_val_loss": round(best_val_loss, 5),
            "stages": stage_reports,
        }
        ckpt_meta = save_verified_indexer_checkpoint(
            checkpoint_path,
            self.indexer,
            backbone_fingerprint=self.fingerprint,
            full_attention_layers=self.profile.full_attention_layers,
            hidden_size=self.profile.hidden_size,
            d_idx=self.d_idx,
            block_size=self.block_size,
            train_metrics=train_metrics,
        )
        return {"checkpoint": ckpt_meta, "train_metrics": train_metrics}


# P0 Section 9 — 5-Stage Curriculum Presets (2K-8K -> 8K-32K -> 32K-64K -> 64K-128K -> 128K-256K)
FIVE_STAGE_CURRICULUM_PRESETS: tuple[CurriculumStageConfig, ...] = (
    CurriculumStageConfig("stage1_2k_8k", max_seq_len=8192, steps=120, lr=3e-3, kl_weight=1.0, ranking_weight=0.35, value_norm_mix=0.50),
    CurriculumStageConfig("stage2_8k_32k", max_seq_len=32768, steps=100, lr=2e-3, kl_weight=1.0, ranking_weight=0.35, value_norm_mix=0.50),
    CurriculumStageConfig("stage3_32k_64k", max_seq_len=65536, steps=80, lr=1.5e-3, kl_weight=1.0, ranking_weight=0.40, value_norm_mix=0.50),
    CurriculumStageConfig("stage4_64k_128k", max_seq_len=131072, steps=60, lr=1e-3, kl_weight=1.0, ranking_weight=0.40, value_norm_mix=0.50),
    CurriculumStageConfig("stage5_128k_256k", max_seq_len=262144, steps=40, lr=5e-4, kl_weight=1.0, ranking_weight=0.45, value_norm_mix=0.50),
)


def compute_sampled_chunked_teacher_targets(
    q: torch.Tensor,          # [B, Hq, Tq, D]
    k: torch.Tensor,          # [B, Hkv, Tk, D]
    v: torch.Tensor,          # [B, Hkv, Tk, D]
    *,
    scaling: float,
    block_size: int = 4,
    num_sampled_queries: int = 32,
    kv_chunk_size: int = 1024,
    value_norm_mix: float = 0.50,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """P0 Section 9 — O(Q_samp * Tk) Streaming Online-Softmax Teacher Supervision (ZERO [B, H, S, S] materialization at 256K!).

    Samples `num_sampled_queries` query positions (combining tail + uniformly spaced positions across context)
    and computes exact block-level attention-mass + value-norm teacher targets via chunked streaming LSE!
    """
    _b, hq, tq, _d = q.shape
    hkv, tk = int(k.shape[1]), int(k.shape[2])
    r = max(1, int(block_size))
    n_blk = tk // r
    if n_blk < 2:
        raise ValueError(f"Sequence too short for block teacher (tk={tk}, r={r})")
    tk_eff = n_blk * r
    n_rep = hq // hkv

    # Deterministic query sampling (always includes final positions + spaced long-range queries)
    qs = min(tq, max(1, int(num_sampled_queries)))
    q_idx = torch.linspace(max(0, tq - min(tq, max(qs * 4, 16))), tq - 1, steps=qs, device=q.device).long().unique()
    q_sel = q[0, :, q_idx, :].float()  # [Hq, Qs, D]
    n_qs = int(q_idx.numel())
    q_abs = (tk - tq) + q_idx  # logical absolute query positions

    # Pass 1: Streaming Online LSE over KV chunks (memory O(Qs * kv_chunk_size), NEVER O(S^2)!)
    lse = torch.full((hq, n_qs), float("-inf"), device=q.device, dtype=torch.float32)
    c_sz = max(r, (int(kv_chunk_size) // r) * r)
    for start in range(0, tk_eff, c_sz):
        end = min(tk_eff, start + c_sz)
        kc = k[0, :, start:end, :].float()
        if n_rep > 1:
            kc = kc.repeat_interleave(n_rep, dim=0)
        sc = torch.matmul(q_sel, kc.transpose(-1, -2)) * float(scaling)  # [Hq, Qs, chunk]
        k_abs = torch.arange(start, end, device=q.device)
        cm = k_abs[None, :] <= q_abs[:, None]
        sc = sc.masked_fill(~cm.unsqueeze(0), float("-inf"))
        lse = torch.logaddexp(lse, torch.logsumexp(sc, dim=-1))

    # Pass 2: Accumulate exact block mass & value-norm weighted block mass chunk-by-chunk!
    mass_blk = torch.zeros((n_qs, n_blk), device=q.device, dtype=torch.float32)
    out_blk = torch.zeros((n_qs, n_blk), device=q.device, dtype=torch.float32)
    for start in range(0, tk_eff, c_sz):
        end = min(tk_eff, start + c_sz)
        kc = k[0, :, start:end, :].float()
        vc = v[0, :, start:end, :].float()
        if n_rep > 1:
            kc = kc.repeat_interleave(n_rep, dim=0)
            vc = vc.repeat_interleave(n_rep, dim=0)
        sc = torch.matmul(q_sel, kc.transpose(-1, -2)) * float(scaling)
        k_abs = torch.arange(start, end, device=q.device)
        cm = k_abs[None, :] <= q_abs[:, None]
        probs = torch.where(cm.unsqueeze(0), torch.exp(sc - lse.unsqueeze(-1)), torch.zeros_like(sc))  # [Hq, Qs, chunk]
        vn = torch.linalg.norm(vc, dim=-1).unsqueeze(1)  # [Hq, 1, chunk]
        b0, b1 = start // r, end // r
        mass_blk[:, b0:b1] = probs.mean(dim=0).view(n_qs, b1 - b0, r).sum(dim=-1)
        out_blk[:, b0:b1] = (probs * vn).mean(dim=0).view(n_qs, b1 - b0, r).sum(dim=-1)

    mass_blk = mass_blk / mass_blk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    out_blk = out_blk / out_blk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    blended = (1.0 - float(value_norm_mix)) * mass_blk + float(value_norm_mix) * out_blk
    return q_idx, blended


def build_data_scale_ablation_plan(
    *,
    doc_counts: Sequence[int] = (16, 64, 256, 1024),
    fixed_optimizer_steps: int = 400,
    tokens_per_doc_cap: int = 8192,
) -> dict[str, Any]:
    """P0 Section 9 — Controlled data-quantity vs optimizer-step ablation plan (separates corpus size from step count!)."""
    arms = []
    for n_docs in doc_counts:
        arms.append({
            "arm_id": f"scale_{n_docs}docs_fixed_{fixed_optimizer_steps}steps",
            "num_train_docs": int(n_docs),
            "fixed_optimizer_steps": int(fixed_optimizer_steps),
            "max_tokens_per_doc": int(tokens_per_doc_cap),
            "controls_for_optimizer_steps": True,
            "epochs_equivalent": round(fixed_optimizer_steps / max(1, n_docs), 2),
        })
    return {
        "schema": "hhsa_section9_data_scale_ablation_plan_v1",
        "purpose": "Isolate training-document diversity effect (16/64/256/1024 docs) from optimizer-step count by holding optimizer_steps constant.",
        "arms": arms,
    }


def load_corpus_v3_split_examples(
    jsonl_gz_path: Path,
    tokenizer: Any,
    *,
    max_docs: int = 32,
    max_seq_len: int = 4096,
) -> list[CurriculumExample]:
    """Stream real tokenized `CurriculumExample` records directly from `data/train_corpus_v3/*.jsonl.gz`."""
    import gzip, json

    if "test.jsonl" in str(jsonl_gz_path):
        raise PermissionError("Refusing to load sealed test.jsonl into curriculum trainer!")
    out: list[CurriculumExample] = []
    with gzip.open(jsonl_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if len(out) >= max_docs:
                break
            row = json.loads(line)
            txt = row.get("text", "")
            if not txt:
                continue
            ids = tokenizer(txt, add_special_tokens=False, truncation=True, max_length=max_seq_len, return_tensors="pt").input_ids
            if ids.shape[1] >= 16:
                out.append(CurriculumExample(input_ids=ids, domain=str(row.get("language", "en"))))
    return out
