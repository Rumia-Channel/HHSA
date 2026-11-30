"""Exercise HHSA Phases 1–5 on pinned hybrid Base models, not a quality gate."""

from __future__ import annotations

import argparse
import math
import shlex
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.core.hierarchical_indexer import HierarchicalConfig, HierarchicalSparseAttentionBackend
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend
from hhsa.eval.phase7_portability import HOSTS, SEED, _logit_diff
from hhsa.kernels.triton_sparse import triton_sparse_attention
from hhsa.training.distillation import DenseDistillationBackend, compute_backbone_fingerprint
from hhsa.training.hierarchical_distillation import HierarchicalDistillationBackend
from hhsa.utils.device import get_environment_info, set_seed
from hhsa.utils.run_log import make_run_record, save_run_manifest

N, K, C, R, G, SPLIT, STEPS = 48, 16, 24, 4, 2, 45, 2
ATOL, RTOL = 3e-4, 1e-4
TRAIN = (
    "A field notebook records the dates, temperatures, and names of the plants collected on each walk. " * 6,
    "The carpenter cut the frame twice, checked its diagonal with a tape, and sanded the corners. " * 6,
)
EVAL = (
    "The librarian found a silver key between two maps and left it beside the lamp. " * 6,
    "Rain fell on the harbor as the last freight train carried boxes inland before midnight. " * 6,
)


def _train(model, adapter, bank, trainer, tokens) -> dict:
    optimizer = torch.optim.AdamW(bank.parameters(), lr=3e-4)
    adapter.set_attention_backend(trainer)
    history = []
    probe = next(bank.parameters())
    initial = probe.detach().clone()
    with torch.no_grad():
        for ids in tokens:
            trainer.reset_step_stats()
            optimizer.zero_grad(set_to_none=True)
            model(input_ids=ids, use_cache=False)
            assert set(trainer.last_layer_active_counts) == set(bank.layer_indices)
            assert all(n > 0 for n in trainer.last_layer_active_counts.values())
            losses = trainer.last_layer_kl
            assert all(math.isfinite(loss) for loss in losses.values())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bank.parameters())
            optimizer.step()
            history.append(sum(losses.values()) / len(losses))
    assert not torch.equal(probe.detach(), initial)
    assert all(p.grad is None for p in model.parameters())
    return {"mean_layer_kl_by_step": history, "config": asdict(bank.config), "parameters": bank.parameter_count()}


@torch.inference_mode()
def _check_path(model, adapter, host, layers, backend, tokens, *, sharing=False, compare_kernel=False) -> dict:
    rows = defaultdict(list)
    cache_peak, cache_hits = 0, 0
    modes = Counter()
    kernel_diff = None

    def record(layer, query_positions, positions):
        assert positions.shape == (*query_positions.shape, K)
        sorted_pos = positions.sort(dim=-1).values
        assert bool(((sorted_pos < 0) | (sorted_pos <= query_positions[:, :, None])).all())
        assert not bool(((sorted_pos[:, :, 1:] == sorted_pos[:, :, :-1]) & (sorted_pos[:, :, 1:] >= 0)).any())
        rows[layer].append(sorted_pos)

    if isinstance(backend, OracleAttentionBackend):
        def observe(layer, qpos, kpos, _teacher, _mask, selection):
            positions = torch.where(selection, kpos[:, None, :], -1).topk(K, dim=-1).values
            record(layer, qpos, positions)
        backend.teacher_hook = observe

    def traced(inputs, chunk, observer):
        nonlocal cache_peak, cache_hits, kernel_diff
        result = backend(inputs, chunk, observer)
        if result.selected_positions is not None:
            record(inputs.layer_idx, inputs.query_positions, result.selected_positions)
            if (compare_kernel and kernel_diff is None and inputs.layer_idx == layers[-1]
                    and inputs.query.shape[2] == N):
                sparse = triton_sparse_attention(
                    inputs.query, inputs.key, inputs.value, result.selected_positions, inputs.scaling, grouped=True,
                )
                torch.testing.assert_close(sparse, result.output, atol=1e-5, rtol=1e-4)
                kernel_diff = _logit_diff(sparse, result.output)
        if sharing and inputs.layer_idx == layers[-1]:
            stats = inputs.candidate_state.stats()
            assert stats["current_bytes"] == 0, stats
            cache_peak = max(cache_peak, stats["peak_bytes"])
            cache_hits += stats["hit_count"]
        if isinstance(backend, Phase5ReuseBackend):
            modes.update(backend.last_exec_codes[inputs.layer_idx].flatten().tolist())
        return result

    def step(ids, cache=None, use_cache=False):
        rows.clear()
        kwargs = {} if cache is None else {host.cache_argument: cache}
        result = model(input_ids=ids, use_cache=use_cache, **kwargs)
        assert set(rows) == set(layers)
        selections = {layer: torch.cat(parts, dim=1) for layer, parts in rows.items()}
        return result.logits, selections, getattr(result, host.cache_argument, None)

    adapter.set_attention_backend(traced)
    references = [step(ids)[:2] for ids in tokens]
    assert all((positions[:, -1] >= 0).sum().item() < N for positions in references[0][1].values())
    altered = torch.cat((tokens[0][:, :SPLIT], tokens[1][:, SPLIT:]), dim=1)
    assert not torch.equal(altered, tokens[0])
    suffix_logits, suffix_sel, _ = step(altered)
    torch.testing.assert_close(suffix_logits[:, :SPLIT], references[0][0][:, :SPLIT], atol=ATOL, rtol=RTOL)
    for layer in layers:
        assert torch.equal(suffix_sel[layer][:, :SPLIT], references[0][1][layer][:, :SPLIT]), layer

    # Keep the two native caches alive together; alternate which one advances each token.
    logits, selections, caches = [], [], []
    for ids in tokens:
        lg, sl, ca = step(ids[:, :SPLIT], use_cache=True)
        logits.append([lg]); selections.append([sl]); caches.append(ca)
    assert caches[0] is not None and caches[1] is not None and caches[0] is not caches[1]
    for t in range(SPLIT, N):
        for i, ids in enumerate(tokens):
            lg, sl, caches[i] = step(ids[:, t:t + 1], caches[i], use_cache=True)
            logits[i].append(lg); selections[i].append(sl)
    diffs = []
    for i, (lg, sl) in enumerate(references):
        actual = torch.cat(logits[i], dim=1)
        for layer in layers:
            joined = torch.cat([chunk[layer] for chunk in selections[i]], dim=1)
            assert torch.equal(joined, sl[layer]), (i, layer, (joined != sl[layer]).sum().item())
        torch.testing.assert_close(actual, lg, atol=ATOL, rtol=RTOL)
        diffs.append(_logit_diff(actual, lg))
    if sharing:
        assert cache_peak > 0 and cache_hits > 0
    return {"prefill_vs_interleaved_decode": diffs, "selection_mismatches": 0,
            "candidate_peak_bytes": cache_peak, "candidate_hits": cache_hits,
            "execution_codes": dict(modes), "real_qkv_kernel_diff": kernel_diff}


def _run(host, model_dir: Path, run_dir: Path, metrics: dict) -> None:
    factory = AutoModelForCausalLM if host.remote_code else AutoModelForImageTextToText
    model = factory.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=host.remote_code,
        attn_implementation="eager", dtype=torch.float32,
    ).eval().cuda().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    def encode(texts):
        ids = [tokenizer(t, add_special_tokens=False, truncation=True, max_length=N, return_tensors="pt")
               .input_ids.cuda() for t in texts]
        assert all(x.shape == (1, N) for x in ids)
        return ids

    train, tokens = encode(TRAIN), encode(EVAL)
    adapter = host.adapter()
    spec = adapter.get_model_spec(model)
    layers = adapter.full_attention_layers(model)
    metrics.update(model_spec=asdict(spec), full_attention_layers=list(layers))
    fingerprint = compute_backbone_fingerprint(model)
    with torch.no_grad():
        native = model(input_ids=tokens[0], use_cache=False).logits
    adapter.install(model)
    train_stats, paths = {}, {}
    metrics.update(training=train_stats, paths=paths)
    try:
        with torch.no_grad():
            dense = model(input_ids=tokens[0], use_cache=False).logits
        torch.testing.assert_close(dense, native, atol=ATOL, rtol=RTOL)
        metrics["dense_adapter_diff"] = _logit_diff(dense, native)
        for mode in ("token_oracle", "block_oracle_sum"):
            adapter.set_attention_backend(OracleAttentionBackend(OracleConfig(mode, N, R)))
            with torch.no_grad():
                dense_limit = model(input_ids=tokens[0], use_cache=False).logits
            torch.testing.assert_close(dense_limit, native, atol=ATOL, rtol=RTOL)
            paths[mode] = _check_path(model, adapter, host, layers,
                                     OracleAttentionBackend(OracleConfig(mode, K, R)), tokens)

        for r, d in ((1, 64), (R, 128)):
            bank = IndexerBank.from_model_spec(spec, IndexerConfig(
                head_dim=d, block_size=r, partial_rotary_factor=1.0 if r == 1 else 0.5,
                pre_pool_k_norm=r > 1,
            ), layers).cuda()
            name = f"independent_r{r}"
            train_stats[name] = _train(model, adapter, bank, DenseDistillationBackend(bank), train)
            bank.save_checkpoint(run_dir / f"{name}.pt", {"kind": "synthetic_smoke", "model_sha": host.revision})
            paths[name] = _check_path(model, adapter, host, layers,
                                      IndexedSparseAttentionBackend(bank, K, return_selected_positions=True), tokens)

        config = HierarchicalConfig(group_size=G, token_budget=K, candidate_budget=C, mandatory_sink_blocks=1)
        paths["hierarchical"] = _check_path(model, adapter, host, layers,
            HierarchicalSparseAttentionBackend(bank, config, return_selected_positions=True), tokens, sharing=True)
        train_stats["gad"] = _train(model, adapter, bank, HierarchicalDistillationBackend(bank, config), train)
        bank.save_checkpoint(run_dir / "gad.pt", {"kind": "synthetic_smoke", "model_sha": host.revision})
        paths["group_distilled"] = _check_path(model, adapter, host, layers,
            HierarchicalSparseAttentionBackend(bank, config, return_selected_positions=True), tokens, sharing=True)
        for name, kwargs in (("fixed_reuse", {"default_follower_mode": "reuse"}),
                             ("adaptive_reuse", {"adaptive_mode": "query_drift_reuse"})):
            phase5 = Phase5ReuseBackend(bank, Phase5Config(group_size=G, token_budget=K, candidate_budget=C, **kwargs),
                                        return_selected_positions=True, record_last_scores=True)
            paths[name] = _check_path(model, adapter, host, layers, phase5, tokens,
                                      sharing=True, compare_kernel=name == "fixed_reuse")
        assert paths["fixed_reuse"]["execution_codes"][2] > 0
        assert paths["fixed_reuse"]["real_qkv_kernel_diff"] is not None
        assert compute_backbone_fingerprint(model) == fingerprint
        metrics["frozen_backbone_sha256"] = fingerprint

        # BF16 is diagnostic: log the real sparse path drift, do not redefine FP32 or Oracle gates.
        model.to(dtype=torch.bfloat16)
        bf16 = Phase5ReuseBackend(bank, Phase5Config(group_size=G, token_budget=K, candidate_budget=C,
                                                     default_follower_mode="reuse"))
        adapter.set_attention_backend(bf16)
        with torch.inference_mode():
            prefill = model(input_ids=tokens[0], use_cache=False).logits
            current = model(input_ids=tokens[0][:, :SPLIT], use_cache=True)
            chunks = [current.logits]
            for t in range(SPLIT, N):
                cache = getattr(current, host.cache_argument)
                current = model(input_ids=tokens[0][:, t:t + 1], use_cache=True, **{host.cache_argument: cache})
                chunks.append(current.logits)
            metrics["bf16_fixed_reuse_prefill_decode"] = _logit_diff(torch.cat(chunks, dim=1), prefill)
    finally:
        adapter.uninstall(model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=HOSTS)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("BF16 CUDA is required")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    set_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    host = HOSTS[args.host]
    metrics = {}
    status, failure = "failed", None
    try:
        _run(host, args.model_root / host.repo / host.revision, args.run_dir, metrics)
        status = "passed"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_run_manifest(args.run_dir, make_run_record(
            run_id=args.run_dir.name, phase=7, status=status, seed=SEED,
            environment=get_environment_info("cuda:0"), model_sha=host.revision, tokenizer_sha=host.revision,
            config={"dtype": "float32", "sequence_length": N, "token_budget": K, "candidate_budget": C,
                    "block_size": R, "group_size": G, "train_tokens": N * STEPS * 3,
                    "split_position": SPLIT, "optimizer_steps_per_stage": STEPS, "optimizer_lr": 3e-4},
            metrics=metrics, failure_reason=failure,
            artifact_paths=[str(args.run_dir / "manifest.yaml"), *sorted(str(p) for p in args.run_dir.glob("*.pt"))],
            command=shlex.join([sys.executable, "-m", "hhsa.eval.hybrid_architecture", *sys.argv[1:]]),
            notes="Synthetic smoke; no quality, model-to-model comparison, or Gate 7 claim.",
        ))
    print(f"{args.host}: {status}, paths={','.join(metrics['paths'])}")


if __name__ == "__main__":
    main()
