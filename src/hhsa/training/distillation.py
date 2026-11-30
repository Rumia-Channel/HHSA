"""Stage A Dense KL distillation trainer for Phase 2 (r=1) & Phase 3 (r>1) Indexers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from hhsa.adapters.base import BaseModelAdapter
from hhsa.training.host_loading import load_host_backbone
from hhsa.core.compressor import aggregate_teacher_to_blocks, compress_keys_to_blocks
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.indexer import IndexerBank, IndexerConfig, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend, SparseEvalDiagnostics
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_batch_nll, prepare_nll_batch
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv
from hhsa.utils.batch_tuner import probe_optimal_batch_size
from hhsa.utils.device import (
    empty_cache,
    get_device,
    get_environment_info,
    is_wddm_display_gpu,
    max_memory_allocated,
    max_memory_reserved,
    parse_batch_size_arg,
    reset_peak_memory_stats,
    set_seed,
    synchronize,
)
from hhsa.utils.run_log import checkpoint_artifacts, make_run_record, save_json, save_run_manifest


class DenseDistillationBackend:
    """Computes dense teacher output under no_grad while backpropping Indexer KL chunk-by-chunk."""

    def __init__(
        self,
        indexer_bank: IndexerBank,
        *,
        grad_accum_steps: int = 1,
        backward_enabled: bool = True,
        teacher_pool: str | None = None,
    ) -> None:
        self.indexer_bank = indexer_bank
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.backward_enabled = backward_enabled
        self.teacher_pool = str(teacher_pool or indexer_bank.config.teacher_pool)
        self.last_layer_kl: dict[int, float] = {}
        self.last_layer_active_counts: dict[int, int] = {}

    def reset_step_stats(self) -> None:
        self.last_layer_kl.clear()
        self.last_layer_active_counts.clear()

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        if not self.indexer_bank.has_layer(inputs.layer_idx):
            return dense_attention_reference(
                inputs, query_chunk_size=query_chunk_size, observer=observer
            )
        if inputs.hidden_states is None:
            raise ValueError("DenseDistillationBackend requires inputs.hidden_states.")
        if inputs.hidden_states.shape[1] != inputs.key.shape[2]:
            raise ValueError(
                f"Stage A distillation requires Tq==Tk (hidden {inputs.hidden_states.shape[1]} != Tk {inputs.key.shape[2]})"
            )

        layer_idx = int(inputs.layer_idx)
        layer_indexer = self.indexer_bank.get_layer(layer_idx)
        r = int(self.indexer_bank.config.block_size)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, _tk, _dk = inputs.key.shape
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv

        logical_causal = (
            (inputs.query_positions[:, :, None] >= 0)
            & (inputs.key_positions[:, None, :] >= 0)
            & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        )
        effective_mask = inputs.valid_mask & logical_causal

        with torch.no_grad():
            k_rep = repeat_kv(inputs.key, n_rep)
            v_rep = repeat_kv(inputs.value, n_rep)
            k_rep_t = k_rep.transpose(2, 3)

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (start, min(start + query_chunk_size, tq))
                for start in range(0, tq, query_chunk_size)
            ]

        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)
        attn_chunks: list[torch.Tensor] | None = [] if inputs.return_attn_probs else None

        with torch.enable_grad():
            hidden = inputs.hidden_states.detach()
            if r == 1:
                k_full = layer_indexer.project_k(hidden, inputs.key_positions)
                total_active = int((effective_mask.sum(dim=-1) >= 2).sum().item())
                loss_scale = 1.0 / (max(1, total_active) * self.grad_accum_steps)
                if self.backward_enabled and k_full.requires_grad:
                    k_leaf = k_full.detach().requires_grad_(True)
                else:
                    k_leaf = k_full
                comp = None
            else:
                raw_k = layer_indexer.project_k_raw(hidden)
                comp = compress_keys_to_blocks(
                    raw_k,
                    inputs.query_positions,
                    inputs.key_positions,
                    effective_mask,
                    r,
                    k_norm=layer_indexer.k_norm,
                    rope_theta=layer_indexer.config.rope_theta,
                    rotary_dim=layer_indexer.config.rotary_dim,
                    pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
                    rms_norm_eps=layer_indexer.config.rms_norm_eps,
                )
                total_active = int((comp.block_eligible_mask.sum(dim=-1) >= 2).sum().item())
                loss_scale = 1.0 / (max(1, total_active) * self.grad_accum_steps)
                k_full = comp.block_keys
                if comp.num_blocks > 0 and self.backward_enabled and k_full.requires_grad:
                    k_leaf = k_full.detach().requires_grad_(True)
                else:
                    k_leaf = k_full
                k_blk_all = torch.div(inputs.key_positions, r, rounding_mode="floor")

            layer_kl_sum = 0.0
            layer_active_cnt = 0

            for start, end in chunk_bounds:
                with torch.no_grad():
                    q_chunk = inputs.query[:, :, start:end, :]
                    q_pos_chunk = inputs.query_positions[:, start:end]
                    mask_chunk = effective_mask[:, start:end, :]

                    scores = torch.matmul(q_chunk, k_rep_t) * inputs.scaling
                    dense_scores_fp32 = scores.to(torch.float32).masked_fill(
                        ~mask_chunk[:, None, :, :], float("-inf")
                    )
                    has_valid = mask_chunk[:, None, :, :].any(dim=-1, keepdim=True)
                    dense_probs_fp32 = torch.softmax(dense_scores_fp32, dim=-1)
                    dense_probs_fp32 = torch.where(
                        has_valid, dense_probs_fp32, torch.zeros_like(dense_probs_fp32)
                    )
                    teacher_a = dense_probs_fp32.mean(dim=1)  # [B, Tq_c, Tk]

                    if observer is not None:
                        observer.on_attention_chunk(
                            layer_idx, q_pos_chunk, inputs.key_positions, dense_probs_fp32, mask_chunk
                        )
                    probs = dense_probs_fp32.to(inputs.query.dtype)
                    out_full[:, :, start:end, :] = torch.matmul(probs, v_rep)
                    if attn_chunks is not None:
                        attn_chunks.append(probs)

                if r == 1:
                    idx_scores = layer_indexer.score_chunk(hidden[:, start:end, :], q_pos_chunk, k_leaf)
                    kl_sum, active_cnt = compute_indexer_kl_loss(idx_scores, teacher_a, mask_chunk)
                else:
                    assert comp is not None
                    if comp.num_blocks == 0:
                        continue
                    q_blk_c = torch.div(q_pos_chunk, r, rounding_mode="floor")
                    comp_valid_c = mask_chunk & (k_blk_all[:, None, :] < q_blk_c[:, :, None])
                    blk_elig_c = comp.block_eligible_mask[:, start:end, :]
                    teacher_blk = aggregate_teacher_to_blocks(
                        teacher_a,
                        comp_valid_c,
                        comp.token_to_block,
                        comp.num_blocks,
                        blk_elig_c,
                        block_size=r,
                        is_contiguous=comp.is_contiguous_blocks,
                        mode=self.teacher_pool,
                    )
                    idx_scores = layer_indexer.score_chunk(hidden[:, start:end, :], q_pos_chunk, k_leaf)
                    kl_sum, active_cnt = compute_indexer_kl_loss(idx_scores, teacher_blk, blk_elig_c)

                layer_kl_sum += float(kl_sum.detach().item())
                layer_active_cnt += active_cnt
                if self.backward_enabled and active_cnt > 0:
                    (kl_sum * loss_scale).backward()

            if self.backward_enabled and k_full.requires_grad and k_leaf.grad is not None and (r == 1 or (comp is not None and comp.num_blocks > 0)):
                k_full.backward(k_leaf.grad)

        self.last_layer_kl[layer_idx] = (
            layer_kl_sum / layer_active_cnt if layer_active_cnt > 0 else 0.0
        )
        self.last_layer_active_counts[layer_idx] = layer_active_cnt

        return AttentionOutput(
            output=out_full,
            selected_positions=None,
            diagnostics={"attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks is not None else None},
        )


def compute_backbone_fingerprint(model: torch.nn.Module) -> str:
    """Compute a deterministic SHA-256 checksum over all Backbone parameter bytes."""
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda x: x[0]):
        h.update(name.encode("utf-8"))
        # Read contiguous CPU bytes cleanly without altering weights
        t_cpu = param.detach().to("cpu").contiguous().view(torch.uint8)
        h.update(t_cpu.numpy().tobytes())
    return h.hexdigest()


def _select_screen_docs(docs: list[dict[str, Any]], per_domain: int, seq_len: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for dom in ("en", "ja", "code"):
        cands = [d for d in docs if d["domain"] == dom and int(d["token_count"]) >= seq_len]
        out.extend(cands[:per_domain])
    return out


def build_train_token_windows(
    train_jsonl: Path,
    tokenizer: Any,
    *,
    seq_len: int,
    seed: int,
) -> list[list[int]]:
    """Slice train docs into non-overlapping `seq_len` token windows, domain-balanced and shuffled."""
    by_dom: dict[str, list[list[int]]] = {"en": [], "ja": [], "code": []}
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ids = tokenizer.encode(rec["text"], add_special_tokens=False)
            n_win = len(ids) // seq_len
            dom = str(rec["domain"])
            for wi in range(n_win):
                by_dom.setdefault(dom, []).append(ids[wi * seq_len : (wi + 1) * seq_len])

    rng = random.Random(seed)
    buckets = [by_dom[d] for d in ("en", "ja", "code") if by_dom[d]]
    for b in buckets:
        rng.shuffle(b)

    interleaved: list[list[int]] = []
    idx = 0
    while True:
        added = False
        for b in buckets:
            if idx < len(b):
                interleaved.append(b[idx])
                added = True
        if not added:
            break
        idx += 1
    return interleaved


def _cosine_warmup_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


@torch.no_grad()
def _evaluate_validation_screen(
    *,
    model: torch.nn.Module,
    adapter: BaseModelAdapter,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    val_docs: list[dict[str, Any]],
    seq_len: int,
    token_budget: int,
    block_size: int = 1,
    teacher_pool: str = "sum",
    lm_head_chunk_size: int,
    query_chunk_size: int,
    cooldown_s: float,
    device: torch.device,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    prev_backend = adapter.attention_backend
    was_training = indexer_bank.training
    indexer_bank.eval()
    diag = SparseEvalDiagnostics(
        token_budget=token_budget,
        block_size=block_size,
        teacher_pool=teacher_pool,
        collect_quantiles=True,
    )
    eval_backend = IndexedSparseAttentionBackend(
        indexer_bank=indexer_bank, token_budget=token_budget, diagnostics=diag
    )
    adapter.set_attention_backend(eval_backend)
    adapter.set_query_chunk_size(query_chunk_size)

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    if val_docs:
        sample_ids = tokenizer.encode(val_docs[0]["text"], add_special_tokens=False)[:seq_len]

        def _probe_val(cand_b: int, qc_probe: int) -> None:
            adapter.set_query_chunk_size(qc_probe)
            ids_t, mask_t = prepare_nll_batch([sample_ids] * cand_b, device, pad_token_id=pad_id)
            _ = compute_batch_nll(
                model, ids_t, attention_mask=mask_t, lm_head_chunk_size=lm_head_chunk_size
            )

        probe = probe_optimal_batch_size(
            device=device,
            mode=f"idx_val_r{block_size}",
            seq_len=seq_len,
            probe_fn=_probe_val,
            requested_batch_size=batch_size,
            configured_query_chunk_size=query_chunk_size,
            configured_cooldown_s=cooldown_s,
            max_items=len(val_docs),
            profile_key=f"ival_r{block_size}_{type(model).__name__}",
            cleanup_fn=lambda: (adapter.reset_state(), diag.reset()),
        )
        eff_b = max(1, probe.batch_size)
        eff_cooldown = probe.cooldown_s
        adapter.set_query_chunk_size(probe.query_chunk_size)
        diag.reset()
    else:
        eff_b = 1
        eff_cooldown = cooldown_s

    total_loss_sum = 0.0
    total_tokens = 0
    try:
        for b_start in range(0, len(val_docs), eff_b):
            b_docs = val_docs[b_start : b_start + eff_b]
            toks_list = [
                tokenizer.encode(d["text"], add_special_tokens=False)[:seq_len] for d in b_docs
            ]
            input_ids, attn_mask = prepare_nll_batch(toks_list, device, pad_token_id=pad_id)
            batch_res = compute_batch_nll(
                model,
                input_ids,
                attention_mask=attn_mask,
                lm_head_chunk_size=lm_head_chunk_size,
            )
            synchronize(device)
            for nll, n_tok in batch_res:
                total_loss_sum += nll * n_tok
                total_tokens += n_tok
            if eff_cooldown > 0.0:
                time.sleep(eff_cooldown)
    finally:
        adapter.set_attention_backend(prev_backend)
        adapter.set_query_chunk_size(query_chunk_size)
        if was_training:
            indexer_bank.train()

    g = diag.summary().get("global") or {}
    val_nll = total_loss_sum / max(1, total_tokens)
    return {
        "val_nll": val_nll,
        "val_ppl": math.exp(val_nll),
        "val_kl": g.get("kl_mean"),
        "val_mass_recall_eligible": g.get("mass_recall_eligible_mean"),
        "val_mass_recall_p05": g.get("mass_recall_eligible_p05"),
        "val_candidate_recall_eligible": g.get("candidate_recall_eligible_mean"),
        "val_candidate_recall_p05": g.get("candidate_recall_eligible_p05"),
        "val_token_oracle_recall_eligible": g.get("token_oracle_recall_eligible_mean"),
        "val_scored_candidates_eligible": g.get("scored_candidates_eligible_mean"),
        "val_score_target_reduction_ratio": g.get("score_target_reduction_ratio"),
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_distillation(
    *,
    config_path: Path,
    run_id: str,
    max_tokens: int,
    seed: int,
    seq_len: int | None = None,
    lr: float | None = None,
    grad_accum_steps: int | None = None,
    eval_every_tokens: int | None = None,
    max_step_seconds: float | None = None,
    block_size: int | None = None,
    head_dim: int | None = None,
    teacher_pool: str | None = None,
    out_dir: Path | None = None,
    resume_checkpoint: Path | None = None,
    no_val_during_train: bool = False,
    batch_size: int | str = "auto",
    lr_scale: bool = True,
    cooldown_ms: float | None = None,
    prefer_device: str | None = None,
    host: str | None = None,
    model_root: Path | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    phase = int(cfg.get("phase", 2))
    set_seed(seed)
    device = get_device(prefer_device)
    env_info = get_environment_info(device)
    default_root = "runs/phase3_qsa" if phase == 3 else "runs/phase2_indexer"
    run_dir = out_dir if out_dir is not None else Path(default_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    curve_path = run_dir / "train_curve.jsonl"
    if curve_path.exists():
        curve_path.unlink()

    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    t_cfg = cfg["training"]
    i_cfg = cfg["indexer"]
    safety = cfg.get("gpu_safety", {})
    eff_seq_len = int(seq_len) if seq_len is not None else int(t_cfg["seq_len"])
    grad_accum = int(grad_accum_steps) if grad_accum_steps is not None else int(t_cfg["grad_accum_steps"])
    eff_lr = float(lr) if lr is not None else float(t_cfg["lr"])
    eff_block_size = int(block_size) if block_size is not None else int(i_cfg.get("block_size", 1))
    eff_head_dim = int(head_dim) if head_dim is not None else int(i_cfg["head_dim"])
    eff_teacher_pool = str(teacher_pool) if teacher_pool is not None else str(i_cfg.get("teacher_pool", "sum"))
    block_rope_position = str(i_cfg.get("block_rope_position", "start"))
    eff_partial_rotary = float(i_cfg.get("partial_rotary_factor", 1.0))
    eff_pre_pool_k_norm = bool(i_cfg.get("pre_pool_k_norm", False))

    seq_len = eff_seq_len
    lr = eff_lr
    min_lr_ratio = float(t_cfg["min_lr_ratio"])
    warmup_ratio = float(t_cfg["warmup_ratio"])
    weight_decay = float(t_cfg["weight_decay"])
    betas = tuple(float(b) for b in t_cfg["betas"])
    grad_clip = float(t_cfg["grad_clip_norm"])
    eval_every_tokens = (
        int(eval_every_tokens) if eval_every_tokens is not None else int(t_cfg["eval_every_tokens"])
    )
    log_every_steps = int(t_cfg["log_every_steps"])

    step_cooldown_s = (
        float(cooldown_ms) / 1000.0
        if cooldown_ms is not None
        else float(safety.get("inter_step_cooldown_ms", 50)) / 1000.0
    )
    doc_cooldown_s = (
        float(cooldown_ms) / 1000.0
        if cooldown_ms is not None
        else float(safety.get("inter_doc_cooldown_ms", 100)) / 1000.0
    )
    max_vram_frac = (
        float(safety.get("max_vram_fraction", 0.75))
        if is_wddm_display_gpu(device)
        else 0.90
    )
    max_step_s = (
        float(max_step_seconds)
        if max_step_seconds is not None
        else (
            float(safety.get("max_safe_step_seconds", 15.0))
            if is_wddm_display_gpu(device)
            else 120.0
        )
    )
    qc = int(safety.get("chunk_sizes", {}).get(str(seq_len), 256))
    vram_total = env_info.get("vram_total_bytes")

    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    host_bb = load_host_backbone(
        host_key=host,
        model_repo=model_repo,
        model_rev=model_rev,
        model_root=model_root,
        device=device,
        dtype=dtype,
        query_chunk_size=qc,
    )
    tokenizer = host_bb.tokenizer
    model = host_bb.model
    model_sha = host_bb.model_sha
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    backbone_sha_before = compute_backbone_fingerprint(model)

    adapter = host_bb.adapter
    spec = adapter.get_model_spec(model)

    prev_tokens_seen = 0
    if resume_checkpoint is not None:
        indexer_bank, _meta = IndexerBank.load_checkpoint(resume_checkpoint, map_location=device)
        indexer_bank = indexer_bank.to(device=device, dtype=torch.float32)
        if indexer_bank.config.block_size != eff_block_size:
            raise ValueError(
                f"Checkpoint block_size={indexer_bank.config.block_size} != requested {eff_block_size}"
            )
        if head_dim is not None and indexer_bank.config.head_dim != eff_head_dim:
            raise ValueError(
                f"Checkpoint head_dim={indexer_bank.config.head_dim} != requested {eff_head_dim}"
            )
        if teacher_pool is not None and indexer_bank.config.teacher_pool != eff_teacher_pool:
            raise ValueError(
                f"Checkpoint teacher_pool={indexer_bank.config.teacher_pool} != requested {eff_teacher_pool}"
            )
        eff_head_dim = indexer_bank.config.head_dim
        eff_teacher_pool = indexer_bank.config.teacher_pool
        eff_partial_rotary = indexer_bank.config.partial_rotary_factor
        eff_pre_pool_k_norm = indexer_bank.config.pre_pool_k_norm
        prev_tokens_seen = int(_meta.get("tokens_seen", 0))
    else:
        idx_cfg = IndexerConfig(
            num_q_heads=int(i_cfg["num_q_heads"]),
            num_k_heads=int(i_cfg["num_k_heads"]),
            head_dim=eff_head_dim,
            use_head_weights=bool(i_cfg["use_head_weights"]),
            positive_head_weights=bool(i_cfg.get("positive_head_weights", True)),
            use_qk_norm=bool(i_cfg["use_qk_norm"]),
            rms_norm_eps=float(i_cfg.get("rms_norm_eps", 1e-6)),
            block_size=eff_block_size,
            teacher_pool=eff_teacher_pool,
            block_rope_position=block_rope_position,
            partial_rotary_factor=eff_partial_rotary,
            pre_pool_k_norm=eff_pre_pool_k_norm,
        )
        indexer_bank = IndexerBank.from_model_spec(
            spec, idx_cfg, sparse_layers=adapter.full_attention_layers(model)
        ).to(device=device, dtype=torch.float32)

    indexer_bank.train()
    distill_backend = DenseDistillationBackend(
        indexer_bank,
        grad_accum_steps=grad_accum,
        backward_enabled=True,
        teacher_pool=eff_teacher_pool,
    )
    adapter.set_attention_backend(distill_backend)
    adapter.install(model)

    train_jsonl = Path(cfg["train_corpus"]["output_dir"]) / "train.jsonl"
    windows = build_train_token_windows(train_jsonl, tokenizer, seq_len=seq_len, seed=seed)
    need_seqs = max(1, math.ceil(max_tokens / seq_len))
    if len(windows) < need_seqs:
        mult = math.ceil(need_seqs / len(windows))
        expanded: list[list[int]] = []
        for ep in range(mult):
            ep_wins = list(windows)
            random.Random(seed + 1000 + ep).shuffle(ep_wins)
            expanded.extend(ep_wins)
        train_seqs = expanded[:need_seqs]
    else:
        train_seqs = windows[:need_seqs]

    val_docs: list[dict[str, Any]] = []
    if not no_val_during_train:
        eval_cfg = cfg["eval_corpus"]
        dev_docs = load_corpus_split(Path(eval_cfg["dir"]), eval_cfg["split"])
        val_docs = _select_screen_docs(dev_docs, int(eval_cfg["screen_docs_per_domain"]), seq_len)

    optimizer = torch.optim.AdamW(
        indexer_bank.parameters(), lr=lr, betas=betas, weight_decay=weight_decay
    )
    optimizer.zero_grad(set_to_none=True)

    backbone_mod = model.model if hasattr(model, "model") else model
    token_budget = int(i_cfg["token_budget"])
    lm_chunk = int(cfg["eval"]["lm_head_chunk_size"])

    max_train_batch = max(1, min(8, len(train_seqs) // max(1, 120 * grad_accum)))
    sample_train_seq = train_seqs[0]

    def _probe_train(cand_b: int, qc_probe: int) -> None:
        adapter.set_query_chunk_size(qc_probe)
        distill_backend.reset_step_stats()
        p_ids = torch.tensor([sample_train_seq], dtype=torch.long, device=device).expand(
            cand_b, -1
        ).contiguous()
        with torch.no_grad():
            _ = backbone_mod(input_ids=p_ids, use_cache=False)
        optimizer.zero_grad(set_to_none=True)
        distill_backend.reset_step_stats()

    probe = probe_optimal_batch_size(
        device=device,
        mode=f"dense_train_r{eff_block_size}",
        seq_len=seq_len,
        probe_fn=_probe_train,
        requested_batch_size=batch_size,
        configured_query_chunk_size=qc,
        requested_cooldown_ms=cooldown_ms,
        configured_cooldown_s=step_cooldown_s,
        max_items=max_train_batch,
        max_batch_cap=max_train_batch,
        target_vram_fraction=min(0.80, max(0.55, max_vram_frac - 0.08)),
        max_step_seconds=max_step_s,
        profile_key=f"dtrain_r{eff_block_size}_{type(model).__name__}",
        cleanup_fn=lambda: (optimizer.zero_grad(set_to_none=True), distill_backend.reset_step_stats()),
    )
    eff_b = max(1, probe.batch_size)
    qc = probe.query_chunk_size
    step_cooldown_s = probe.cooldown_s
    if cooldown_ms is None and not is_wddm_display_gpu(device):
        doc_cooldown_s = 0.0
    adapter.set_query_chunk_size(qc)

    eff_lr = lr * min(2.0, math.sqrt(float(eff_b))) if (lr_scale and eff_b > 1) else lr
    train_batches = [
        train_seqs[i : i + eff_b] for i in range(0, len(train_seqs), eff_b)
    ]
    total_opt_steps = math.ceil(len(train_batches) / grad_accum)
    warmup_steps = max(1, int(round(total_opt_steps * warmup_ratio)))

    reset_peak_memory_stats(device)
    stage_tokens_seen = 0
    tokens_seen = prev_tokens_seen
    opt_step = 0
    next_val_tokens = eval_every_tokens
    accum_kl_vals: list[float] = []
    step_times: list[float] = []
    best_cand_rec = -1.0
    status = "ok"
    abort_reason: str | None = None
    last_val_metrics: dict[str, Any] | None = None

    train_manifest_path = Path(cfg["train_corpus"]["output_dir"]) / "manifest.yaml"
    train_dataset_sha: str | None = None
    if train_manifest_path.exists():
        with train_manifest_path.open("r", encoding="utf-8") as f:
            train_dataset_sha = yaml.safe_load(f).get("train_dataset_sha")

    try:
        t_run_start = time.perf_counter()
        for batch_idx, batch_seqs in enumerate(train_batches):
            t_seq0 = time.perf_counter()
            input_ids = torch.tensor(batch_seqs, dtype=torch.long, device=device)
            distill_backend.reset_step_stats()

            with torch.no_grad():
                _ = backbone_mod(input_ids=input_ids, use_cache=False)

            synchronize(device)
            dt_seq = time.perf_counter() - t_seq0
            step_times.append(dt_seq)
            stage_tokens_seen += sum(len(s) for s in batch_seqs)
            tokens_seen = prev_tokens_seen + stage_tokens_seen

            layer_kls = list(distill_backend.last_layer_kl.values())
            mean_seq_kl = float(sum(layer_kls) / max(1, len(layer_kls)))
            accum_kl_vals.append(mean_seq_kl)

            # Display-GPU / VRAM guard check after each batch
            cur_alloc = max_memory_allocated(device)
            cur_resv = max_memory_reserved(device)
            if vram_total is not None and cur_alloc is not None and (cur_alloc / vram_total) > max_vram_frac:
                status = "blocked"
                abort_reason = (
                    f"VRAM guard triggered at batch {batch_idx}: {cur_alloc}/{vram_total} "
                    f"({cur_alloc / vram_total:.3f} > {max_vram_frac:.2f})"
                )
                break
            if dt_seq > max_step_s:
                status = "blocked"
                abort_reason = f"Step time guard triggered at batch {batch_idx}: {dt_seq:.2f}s > {max_step_s:.2f}s"
                break

            is_step_boundary = ((batch_idx + 1) % grad_accum == 0) or (batch_idx + 1 == len(train_batches))
            if is_step_boundary:
                grad_norms: list[float] = []
                for l_idx in indexer_bank.layer_indices:
                    gn = torch.nn.utils.clip_grad_norm_(
                        indexer_bank.get_layer(l_idx).parameters(), grad_clip
                    )
                    grad_norms.append(float(gn.detach().item()))

                lr_mult = _cosine_warmup_lr_multiplier(opt_step, total_opt_steps, warmup_steps, min_lr_ratio)
                cur_lr = eff_lr * lr_mult
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % log_every_steps == 0 or opt_step == 1 or batch_idx + 1 == len(train_batches):
                    log_row = {
                        "type": "train",
                        "step": opt_step,
                        "seqs_seen": min(len(train_seqs), (batch_idx + 1) * eff_b),
                        "batch_size": eff_b,
                        "stage_tokens_seen": stage_tokens_seen,
                        "tokens_seen": tokens_seen,
                        "train_kl_mean": float(sum(accum_kl_vals) / max(1, len(accum_kl_vals))),
                        "train_kl_min_layer": min(layer_kls) if layer_kls else None,
                        "train_kl_max_layer": max(layer_kls) if layer_kls else None,
                        "grad_norm_mean": float(sum(grad_norms) / max(1, len(grad_norms))),
                        "lr": cur_lr,
                        "seq_seconds": dt_seq,
                        "elapsed_seconds": time.perf_counter() - t_run_start,
                        "peak_vram_allocated_bytes": cur_alloc,
                        "peak_vram_reserved_bytes": cur_resv,
                    }
                    _append_jsonl(curve_path, log_row)
                    print(
                        f"[{run_id} B={eff_b}] step={opt_step}/{total_opt_steps} tok={tokens_seen:,} "
                        f"(stage={stage_tokens_seen:,}) kl={log_row['train_kl_mean']:.4f} "
                        f"gn={log_row['grad_norm_mean']:.3f} lr={cur_lr:.2e} ({dt_seq:.2f}s/batch)",
                        flush=True,
                    )
                accum_kl_vals.clear()

            if step_cooldown_s > 0.0:
                time.sleep(step_cooldown_s)

            if val_docs and (stage_tokens_seen >= next_val_tokens or batch_idx + 1 == len(train_batches)):
                val_res = _evaluate_validation_screen(
                    model=model,
                    adapter=adapter,
                    tokenizer=tokenizer,
                    indexer_bank=indexer_bank,
                    val_docs=val_docs,
                    seq_len=seq_len,
                    token_budget=token_budget,
                    block_size=eff_block_size,
                    teacher_pool=eff_teacher_pool,
                    lm_head_chunk_size=lm_chunk,
                    query_chunk_size=qc,
                    cooldown_s=doc_cooldown_s,
                    device=device,
                    batch_size=batch_size,
                )
                last_val_metrics = val_res
                _append_jsonl(
                    curve_path,
                    {
                        "type": "val",
                        "step": opt_step,
                        "stage_tokens_seen": stage_tokens_seen,
                        "tokens_seen": tokens_seen,
                        **val_res,
                    },
                )
                tok_rec_str = (
                    f" tok_rec={val_res['val_token_oracle_recall_eligible']:.4f}"
                    if eff_block_size > 1 and val_res.get("val_token_oracle_recall_eligible") is not None
                    else ""
                )
                print(
                    f"[{run_id} VAL @ {tokens_seen:,}] nll={val_res['val_nll']:.4f} "
                    f"kl={val_res['val_kl']:.4f} cand_rec={val_res['val_candidate_recall_eligible']:.4f}"
                    f"{tok_rec_str} mass_rec={val_res['val_mass_recall_eligible']:.4f}",
                    flush=True,
                )
                val_ckpt_meta = {
                    "run_id": run_id,
                    "seed": seed,
                    "block_size": eff_block_size,
                    "head_dim": eff_head_dim,
                    "partial_rotary_factor": eff_partial_rotary,
                    "rotary_dim": indexer_bank.config.rotary_dim,
                    "pre_pool_k_norm": eff_pre_pool_k_norm,
                    "teacher_pool": eff_teacher_pool,
                    "tokens_seen": tokens_seen,
                    "stage_tokens_seen": stage_tokens_seen,
                    "opt_steps": opt_step,
                    "status": "ok",
                    "backbone_sha": backbone_sha_before,
                    **val_res,
                }
                indexer_bank.save_checkpoint(run_dir / "indexer.pt", metadata=val_ckpt_meta)
                cand_rec = float(val_res.get("val_candidate_recall_eligible") or -1.0)
                if cand_rec > best_cand_rec:
                    best_cand_rec = cand_rec
                    indexer_bank.save_checkpoint(
                        run_dir / "indexer_best.pt",
                        metadata=val_ckpt_meta,
                    )
                while next_val_tokens <= stage_tokens_seen:
                    next_val_tokens += eval_every_tokens
    finally:
        adapter.uninstall(model)

    backbone_sha_after = compute_backbone_fingerprint(model)
    backbone_preserved = backbone_sha_before == backbone_sha_after
    if not backbone_preserved:
        status = "failed"
        abort_reason = "Backbone parameters changed during frozen distillation!"

    peak_alloc = max_memory_allocated(device)
    peak_resv = max_memory_reserved(device)
    ckpt_meta = {
        "run_id": run_id,
        "seed": seed,
        "block_size": eff_block_size,
        "head_dim": eff_head_dim,
        "partial_rotary_factor": eff_partial_rotary,
        "rotary_dim": indexer_bank.config.rotary_dim,
        "pre_pool_k_norm": eff_pre_pool_k_norm,
        "teacher_pool": eff_teacher_pool,
        "tokens_seen": tokens_seen,
        "stage_tokens_seen": stage_tokens_seen,
        "prev_tokens_seen": prev_tokens_seen,
        "opt_steps": opt_step,
        "status": status,
        "backbone_sha": backbone_sha_after,
    }
    indexer_bank.save_checkpoint(run_dir / "indexer.pt", metadata=ckpt_meta)
    ckpt_artifacts = checkpoint_artifacts(run_dir)

    summary = {
        "run_id": run_id,
        "checkpoint_artifacts": ckpt_artifacts,
        "phase": phase,
        "status": status,
        "failure_reason": abort_reason,
        "seed": seed,
        "seq_len": seq_len,
        "block_size": eff_block_size,
        "head_dim": eff_head_dim,
        "partial_rotary_factor": eff_partial_rotary,
        "rotary_dim": indexer_bank.config.rotary_dim,
        "pre_pool_k_norm": eff_pre_pool_k_norm,
        "teacher_pool": eff_teacher_pool,
        "target_tokens": max_tokens,
        "prev_tokens_seen": prev_tokens_seen,
        "stage_tokens_seen": stage_tokens_seen,
        "tokens_seen": tokens_seen,
        "seqs_seen": len(step_times),
        "opt_steps": opt_step,
        "indexer_params": indexer_bank.parameter_count(),
        "indexer_kv_bytes_per_token_bf16": indexer_bank.kv_bytes_per_token(torch.bfloat16),
        "backbone_sha_before": backbone_sha_before,
        "backbone_sha_after": backbone_sha_after,
        "backbone_preserved": backbone_preserved,
        "avg_seq_seconds": float(sum(step_times) / max(1, len(step_times))),
        "total_train_seconds": float(sum(step_times)),
        "peak_vram_allocated_bytes": peak_alloc,
        "peak_vram_reserved_bytes": peak_resv,
        "last_val_metrics": last_val_metrics,
        "resumed_from": str(resume_checkpoint.as_posix()) if resume_checkpoint else None,
    }
    save_json(run_dir / "train_summary.json", summary)

    parent_run = (
        "p2_r1_5m_v2_s42"
        if phase == 3
        else "phase1_oracle_all_block_oracle_sum_r4_K512_n4096"
    )
    manifest = make_run_record(
        run_id=run_id,
        phase=phase,
        parent_run=parent_run,
        status="passed" if status == "ok" and backbone_preserved else status,
        seed=seed,
        environment=env_info,
        model_sha=model_sha,
        tokenizer_sha=model_sha,
        dataset_sha=train_dataset_sha,
        config={
            "dtype": "bf16_backbone_fp32_indexer" if device.type in ("xpu", "cuda") else "fp32",
            "sequence_length": seq_len,
            "block_size": eff_block_size,
            "token_budget": token_budget,
            "candidate_budget": None,
            "group_size": None,
            "sparse_layers": indexer_bank.layer_indices,
            "kv_mode": "independent",
            "train_tokens": tokens_seen,
        },
        metrics={
            "nll": last_val_metrics.get("val_nll") if last_val_metrics else None,
            "ppl": last_val_metrics.get("val_ppl") if last_val_metrics else None,
            "retrieval_em": None,
            "mass_recall": last_val_metrics.get("val_mass_recall_eligible") if last_val_metrics else None,
            "candidate_recall": last_val_metrics.get("val_candidate_recall_eligible") if last_val_metrics else None,
            "prefill_ms": None,
            "decode_ms_per_token": None,
            "peak_vram_bytes": peak_alloc,
            "kv_bytes_per_token": None,
        },
        failure_reason=abort_reason,
        artifact_paths=[
            str(curve_path.as_posix()),
            str((run_dir / "train_summary.json").as_posix()),
            *[entry["path"] for entry in ckpt_artifacts],
        ],
        checkpoint_files=ckpt_artifacts,
        command=(
            f"uv run python -m hhsa.training.distillation --config {config_path.as_posix()} "
            f"--block-size {eff_block_size} --head-dim {eff_head_dim} --teacher-pool {eff_teacher_pool} "
            f"--max-tokens {max_tokens} --seq-len {seq_len} --seed {seed} --run-id {run_id}"
        ),
    )
    save_run_manifest(run_dir, manifest, "train_manifest.yaml")

    del model
    empty_cache(device)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2/3 Indexer via Dense KL distillation.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase2.yaml"))
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--eval-every-tokens", type=int, default=None)
    parser.add_argument("--max-step-seconds", type=float, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument("--teacher-pool", choices=["sum", "max"], default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--no-val-during-train", action="store_true")
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--no-lr-scale", action="store_true")
    parser.add_argument("--cooldown-ms", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--host", type=str, default=None, choices=[None, "qwen35", "qwen35-9b", "lfm3"],
                        help="Registered pinned host; requires --model-root. Omit for legacy Qwen3 hub loading")
    parser.add_argument("--model-root", type=Path, default=None,
                        help="Root of local org/model/revision folders (required with --host)")
    args = parser.parse_args()

    res = run_distillation(
        config_path=args.config,
        run_id=args.run_id,
        max_tokens=args.max_tokens,
        seed=args.seed,
        seq_len=args.seq_len,
        lr=args.lr,
        grad_accum_steps=args.grad_accum_steps,
        eval_every_tokens=args.eval_every_tokens,
        max_step_seconds=args.max_step_seconds,
        block_size=args.block_size,
        head_dim=args.head_dim,
        teacher_pool=args.teacher_pool,
        out_dir=args.out_dir,
        resume_checkpoint=args.resume_checkpoint,
        no_val_during_train=args.no_val_during_train,
        batch_size=parse_batch_size_arg(args.batch_size),
        lr_scale=not args.no_lr_scale,
        cooldown_ms=args.cooldown_ms,
        prefer_device=args.device,
        host=args.host,
        model_root=args.model_root,
    )
    if res["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
