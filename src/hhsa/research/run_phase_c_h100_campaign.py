"""Request V (Phase C) — Costed H100 Acceleration, Profiling, Memory & Cross-Model Portability Campaign.

Costed Experiment Matrix (1x H100 80GB, 32 GiB RAM @ $4.64/hr, Active Target $4.00 / Hard Cap $5.00):
  - Setup + model download:                           ~3.0 min  ($0.23)
  - P0: GPU K0/K1/K3-Triton parity + causality + mem: ~2.0 min  ($0.15)
  - P1+P2: Gemma 4 12B 32K & 64K profiling + formal
           gen128/repeat5/warmup3 decode TPOT
           (Native Dense vs Flat vs H3 K0 vs H3 K1 vs
            H3 Fused Triton K3/K5 vs CUDA Graph K6!): ~16.0 min ($1.24)
  - P3: Independent OS-subprocess memory verification
        (Native Dense vs H3 Accelerated @ 32K & 64K): ~6.0 min  ($0.46)
  - P4: Qwen3.5-9B real-weight GPU Universal Runtime
        portability (Native Dense vs Universal H3):   ~8.0 min  ($0.62)
  - P5: Phase C4 Distractor Suppression (A..G) +
        64K EN 2 + JA 2 dev_long_v3 quality check:    ~6.0 min  ($0.46)
  - Artifact tar + SHA verify + VM deletion:          ~1.0 min  ($0.08)
  ---------------------------------------------------------------------
  - Planned Active Total:                            ~42.0 min  ($3.24 <= $4.00 target!)
  - Safety Reserve & Hard Expiry Cap:                +8.0 min   ($3.87 max < $5.00 HARD CAP!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.experiment_runner import AtomicExperimentLedger, CostAwareWallTimeScheduler, ExperimentUnitSpec
from hhsa.core.indexer_curriculum import (
    DiskBackedSupervisionCache,
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
    compute_backbone_fingerprint,
    load_corpus_v3_split_examples,
)
from hhsa.core.indexer_guards import dump_strict_json, save_verified_indexer_checkpoint
from hhsa.core.memory_monitor import ProcessMemoryMonitor
from hhsa.core.physical_memory_accounting import measure_physical_cache_memory
from hhsa.core.runtime_profiler import OperationLatencyProfiler, compute_attainable_speedup_budget
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend, select_universal_adapter
from hhsa.eval.distractor_suppression_study import run_distractor_suppression_experiment
from hhsa.eval.multilingual_screening import (
    assert_stratified_language_balance,
    evaluate_tail_window_nll,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.research.run_phase_b1_campaign import _make_policy, _train_indexer_from_disk_cache
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a

PHASE_C_COST_MATRIX: dict[str, Any] = {
    "gpu_type": "H100-80GB",
    "usd_per_hour": 4.64,
    "active_target_usd": 4.00,
    "reserve_usd": 1.00,
    "hard_cap_usd": 5.00,
    "hard_expiry_minutes": 50,
    "planned_active_minutes": 42.0,
    "planned_active_usd": 3.24,
}


def _bench_true_decode_arm(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    *,
    profile: Any,
    adapter: Any,
    indexer: UniversalBlockIndexer | None,
    mode_name: str,
    use_hhsa: bool,
    k_budget: int,
    kv_mode: str,
    rerank_mode: str,
    fast_decode_mode: bool,
    use_triton: bool,
    decode_steps: int,
    warmup_trials: int,
    repeat_trials: int,
    capture_profiler: bool = False,
) -> dict[str, Any]:
    """Formal decode benchmark separating cold/warm prefill, true decode TPOT, and authoritative physical KV bytes!"""
    dev = prompt_ids.device
    p_len = int(prompt_ids.shape[1])
    carg = profile.cache_argument_name
    fl = profile.full_attention_layers
    m_dtype = next(model.parameters()).dtype

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    tpot_trials: list[float] = []
    prefill_trials: list[float] = []
    e2e_trials: list[float] = []
    cold_prefill_ms: float = 0.0
    warm_prefill_ms: float = 0.0
    phys_mem_dict: dict[str, Any] = {}
    prof_summary: dict[str, Any] | None = None

    if not use_hhsa:
        # Prefill cold + warm (2 trials) to measure exact cold vs warm prefill, then reuse exact p_len cache across
        # formal warmup_trials + repeat_trials gen128 decode runs via cache.crop(p_len) (zero redundant 64K prefills!).
        cache: Any = None
        last_lg: torch.Tensor | None = None
        for pf_i in range(2):
            cache = None
            _sync()
            t_pf0 = time.perf_counter()
            with torch.no_grad():
                for st in range(0, p_len, 512):
                    ed = min(p_len, st + 512)
                    kw = {carg: cache} if cache is not None else {}
                    out = model(input_ids=prompt_ids[:, st:ed], use_cache=True, **kw)
                    if cache is None:
                        cache = getattr(out, carg, None) or getattr(out, "past_key_values", None)
                    last_lg = out.logits[:, -1, :]
                    del out
            _sync()
            pf_ms = (time.perf_counter() - t_pf0) * 1000.0
            if pf_i == 0:
                cold_prefill_ms = pf_ms
            else:
                warm_prefill_ms = pf_ms
        base_nxt = torch.argmax(last_lg, dim=-1, keepdim=True)  # type: ignore[arg-type]
        # Snapshot sliding-layer windows (small O(W)) and crop full layers cleanly back to p_len between trials!
        _sl_snap: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
        if cache is not None and hasattr(cache, "layers"):
            for _li, _lay in enumerate(cache.layers):
                if getattr(_lay, "sliding_window", None) is not None and getattr(_lay, "keys", None) is not None:
                    _sl_snap[_li] = (_lay.keys.clone(), _lay.values.clone(), int(getattr(_lay, "cumulative_length", p_len)))
        for tr_i in range(warmup_trials + repeat_trials):
            is_measured = tr_i >= warmup_trials
            if tr_i > 0 and cache is not None:
                if hasattr(cache, "layers"):
                    for _li, _lay in enumerate(cache.layers):
                        if _li in _sl_snap:
                            _sk, _sv, _scum = _sl_snap[_li]
                            _lay.keys = _sk.clone()
                            _lay.values = _sv.clone()
                            if hasattr(_lay, "cumulative_length"):
                                _lay.cumulative_length = _scum
                        elif getattr(_lay, "keys", None) is not None:
                            _lay.keys = _lay.keys[:, :, :p_len, :].contiguous()
                            _lay.values = _lay.values[:, :, :p_len, :].contiguous()
                elif hasattr(cache, "crop"):
                    cache.crop(p_len)
            nxt = base_nxt.clone()
            step_ms: list[float] = []
            with torch.no_grad():
                for _ in range(decode_steps):
                    _sync()
                    t0 = time.perf_counter()
                    out = model(input_ids=nxt, use_cache=True, **{carg: cache})
                    _sync()
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
                    nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    del out
            if tr_i == warmup_trials:
                phys_mem_dict = measure_physical_cache_memory(cache, label=mode_name, seq_len=p_len + decode_steps).to_dict()
            if is_measured:
                mean_tpot = sum(step_ms) / max(1, len(step_ms))
                tpot_trials.append(round(mean_tpot, 3))
                prefill_trials.append(round(warm_prefill_ms, 2))
                e2e_trials.append(round(warm_prefill_ms + sum(step_ms), 2))
        del cache
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    else:
        pol = _make_policy(profile, {l: k_budget for l in fl}, {l: kv_mode for l in fl})
        pol_pf = _make_policy(profile, {l: p_len + 32 for l in fl}, {l: kv_mode for l in fl})
        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=p_len + decode_steps + 32, device=dev, dtype=m_dtype)
        bk = UniversalSparseAttentionBackend(
            profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=p_len + decode_steps + 32,
            requested_scorer="learned_indexer", indexer_module=indexer, indexer_cache_precision="int8",
            rerank_mode=rerank_mode, candidate_multiplier=2.0,  # type: ignore[arg-type]
            fast_decode_mode=fast_decode_mode, use_triton_fast_decode=use_triton, profiler=None,
        )
        br = UniversalHFCacheBridge(sc)
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            last_lg = None
            for pf_i in range(2):
                if pf_i > 0:
                    sc.rollback(0)
                    for ic_o in bk._inc_indexer_caches.values():
                        ic_o.rollback_to_block_boundary(0)
                bk.policy = pol_pf
                _sync()
                t_pf0 = time.perf_counter()
                with torch.no_grad():
                    for st in range(0, p_len, 512):
                        ed = min(p_len, st + 512)
                        out = model(input_ids=prompt_ids[:, st:ed], use_cache=True, **{carg: br})
                        last_lg = out.logits[:, -1, :]
                        del out
                _sync()
                pf_ms = (time.perf_counter() - t_pf0) * 1000.0
                if pf_i == 0:
                    cold_prefill_ms = pf_ms
                else:
                    warm_prefill_ms = pf_ms
            base_nxt = torch.argmax(last_lg, dim=-1, keepdim=True)  # type: ignore[arg-type]
            bk.policy = pol
            for tr_i in range(warmup_trials + repeat_trials):
                is_measured = tr_i >= warmup_trials
                if tr_i > 0:
                    sc.rollback(p_len)
                    for ic_o in bk._inc_indexer_caches.values():
                        ic_o.rollback_to_block_boundary(p_len // ic_o.block_size)
                prof = OperationLatencyProfiler(enabled=(capture_profiler and tr_i == warmup_trials), device=dev)
                bk.profiler = prof if (capture_profiler and tr_i == warmup_trials) else None
                nxt = base_nxt.clone()
                step_ms = []
                with torch.no_grad():
                    for _ in range(decode_steps):
                        _sync()
                        t0 = time.perf_counter()
                        out = model(input_ids=nxt, use_cache=True, **{carg: br})
                        _sync()
                        step_ms.append((time.perf_counter() - t0) * 1000.0)
                        nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                        del out
                if tr_i == warmup_trials:
                    ic_obj = next(iter(bk._inc_indexer_caches.values()), None)
                    ws_b = sum(w.bytes_allocated() for w in bk._static_workspaces.values()) if bk._static_workspaces else 0
                    phys_mem_dict = measure_physical_cache_memory(sc, label=mode_name, indexer_cache=ic_obj, rerank_workspace_bytes=ws_b, seq_len=p_len + decode_steps).to_dict()
                    if capture_profiler:
                        prof_summary = prof.summarize(num_decode_steps=decode_steps)
                if is_measured:
                    mean_tpot = sum(step_ms) / max(1, len(step_ms))
                    tpot_trials.append(round(mean_tpot, 3))
                    prefill_trials.append(round(warm_prefill_ms, 2))
                    e2e_trials.append(round(warm_prefill_ms + sum(step_ms), 2))
        finally:
            adapter.uninstall(model)
        del sc, bk, br
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    mean_tpot_all = sum(tpot_trials) / max(1, len(tpot_trials))
    print(f"  [BENCH] S={p_len} arm={mode_name}: TPOT={mean_tpot_all:.3f} ms ({1000.0/max(1e-6,mean_tpot_all):.2f} tok/s), cold_pf={cold_prefill_ms:.0f} ms, warm_pf={warm_prefill_ms:.0f} ms, kv_phys={phys_mem_dict.get('active_physical_bytes')}", flush=True)
    return {
        "mode": mode_name,
        "prompt_len": p_len,
        "decode_steps": decode_steps,
        "warmup_trials": warmup_trials,
        "repeat_trials": repeat_trials,
        "formal_protocol_met": bool(decode_steps >= 128 and repeat_trials >= 5 and warmup_trials >= 3),
        "cold_prefill_ms": round(cold_prefill_ms, 2),
        "warm_prefill_ms": round(warm_prefill_ms, 2),
        "prefill_ms_mean": round(sum(prefill_trials) / max(1, len(prefill_trials)), 2),
        "decode_tpot_ms_mean": round(mean_tpot_all, 3),
        "decode_tokens_per_sec": round(1000.0 / max(1e-6, mean_tpot_all), 2),
        "e2e_ms_mean": round(sum(e2e_trials) / max(1, len(e2e_trials)), 2),
        "tpot_trials_ms": tpot_trials,
        "physical_memory": phys_mem_dict,
        "operation_profile": prof_summary,
    }


def _run_isolated_memory_worker(
    *,
    model_repo: str,
    model_rev: str,
    seq_len: int,
    arm: str,
    ckpt_path: Path | None,
    out_json: Path,
) -> dict[str, Any]:
    """Run ONE memory-measurement arm in a FRESH isolated OS subprocess (zero shared CUDA allocator history!)."""
    worker_code = f"""
import json, torch
from pathlib import Path
from transformers import AutoModelForImageTextToText, AutoTokenizer
from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.indexer_curriculum import build_indexer_from_verified_checkpoint, compute_backbone_fingerprint
from hhsa.core.memory_monitor import ProcessMemoryMonitor
from hhsa.core.physical_memory_accounting import measure_physical_cache_memory
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.research.run_phase_b1_campaign import _make_policy

dev = torch.device("cuda:0")
model = AutoModelForImageTextToText.from_pretrained({model_repo!r}, revision={model_rev!r}, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={{"": dev}}).eval()
prof = discover_architecture(model)
ids = torch.randint(10, 5000, (1, {seq_len}), device=dev)
torch.cuda.reset_peak_memory_stats(dev)
mon = ProcessMemoryMonitor(device_index=0)
mon.start()
arm = {arm!r}
if arm == "native_dense":
    cache = None
    with torch.inference_mode():
        for st in range(0, {seq_len}, 512):
            kw = {{prof.cache_argument_name: cache}} if cache is not None else {{}}
            out = model(input_ids=ids[:, st:min({seq_len}, st+512)], use_cache=True, **kw)
            if cache is None: cache = getattr(out, prof.cache_argument_name, None) or out.past_key_values
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            del out
        for _ in range(16):
            out = model(input_ids=nxt, use_cache=True, **{{prof.cache_argument_name: cache}})
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            del out
    pmem = measure_physical_cache_memory(cache, label="native_dense", seq_len={seq_len}+16).to_dict()
else:
    idx, _ = build_indexer_from_verified_checkpoint(Path({str(ckpt_path)!r}), expected_backbone_fingerprint=compute_backbone_fingerprint(prof), device=dev)
    fl = prof.full_attention_layers
    pol_pf = _make_policy(prof, {{l: {seq_len}+32 for l in fl}}, {{l: "shared_proj_int8" for l in fl}})
    k_dec_arm = ({seq_len}+32) if arm == "full_retention_compressed" else 512
    rm_arm = "none" if arm == "full_retention_compressed" else "R1_compressed_kv_qk"
    pol_dec = _make_policy(prof, {{l: k_dec_arm for l in fl}}, {{l: "shared_proj_int8" for l in fl}})
    sc = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len={seq_len}+48, device=dev, dtype=torch.bfloat16)
    bk = UniversalSparseAttentionBackend(prof, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len={seq_len}+48, requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8", rerank_mode=rm_arm, candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)
    br = UniversalHFCacheBridge(sc)
    ad = Gemma4Adapter()
    ad.install(model)
    try:
        ad.set_attention_backend(bk)
        with torch.inference_mode():
            for st in range(0, {seq_len}, 512):
                out = model(input_ids=ids[:, st:min({seq_len}, st+512)], use_cache=True, **{{prof.cache_argument_name: br}})
                nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                del out
            bk.policy = pol_dec
            for _ in range(16):
                out = model(input_ids=nxt, use_cache=True, **{{prof.cache_argument_name: br}})
                nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                del out
        ic_o = next(iter(bk._inc_indexer_caches.values()), None)
        ws_b = sum(w.bytes_allocated() for w in bk._static_workspaces.values())
        pmem = measure_physical_cache_memory(sc, label=arm, indexer_cache=ic_o, rerank_workspace_bytes=ws_b, seq_len={seq_len}+16).to_dict()
    finally:
        ad.uninstall(model)
mrep = mon.stop()
res = {{
    "arm": arm, "seq_len": {seq_len}, "isolated_os_pid": mrep.pid,
    "physical_cache_memory": pmem,
    "peak_allocated_mib": mrep.peak_allocated_mib, "peak_reserved_mib": mrep.peak_reserved_mib,
    "peak_process_nvml_mib": (mrep.peak_process_nvml_mib if mrep.peak_process_nvml_mib is not None else "NOT_MEASURED"),
    "steady_process_nvml_mib": (mrep.steady_process_nvml_mib if mrep.steady_process_nvml_mib is not None else "NOT_MEASURED"),
    "peak_device_nvml_mib": mrep.peak_device_nvml_mib, "nvml_pid_status": mrep.nvml_pid_status,
    "total_vram_formal_verdict_eligible": mrep.total_vram_formal_verdict_eligible,
}}
Path({str(out_json)!r}).write_text(json.dumps(res, indent=2))
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    proc = subprocess.run([sys.executable, "-c", worker_code], env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"arm": arm, "status": "ERROR", "stderr": proc.stderr[-800:]}
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_phase_c_campaign(
    out_dir: Path,
    *,
    dry_run_cpu_tiny: bool = True,
    resume: bool = True,
    train_fit_gz: Path | None = None,
    cal_val_gz: Path | None = None,
    dev_long_v3_gz: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if dry_run_cpu_tiny else "cuda:0")
    torch.manual_seed(seed)

    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=PHASE_C_COST_MATRIX["hard_expiry_minutes"] * 60.0,
        safety_reserve_seconds=3.0 * 60.0 if not dry_run_cpu_tiny else 5.0,
        usd_per_hour=(0.0 if dry_run_cpu_tiny else PHASE_C_COST_MATRIX["usd_per_hour"]),
        max_usd=(0.0 if dry_run_cpu_tiny else PHASE_C_COST_MATRIX["hard_cap_usd"]),
        safety_reserve_usd=(0.0 if dry_run_cpu_tiny else 0.25),
    )

    repo_root = Path(__file__).resolve().parents[3]
    gemma_repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
    gemma_rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
    tokenizer = None
    if dry_run_cpu_tiny:
        model = _build_cpu_tiny_target_a().to(device)
        model_tag = "tiny_gemma4_unified_cpu"
        d_idx = 16
        bench_lens: tuple[int, ...] = (64,)
        k_bench = 16
        dec_steps, warm_t, rep_t = 4, 1, 2
        prompt_map = {64: torch.randint(1, 120, (1, 64), device=device)}
        long_docs = [{"doc_id": f"dry_{lg}", "language": lg, "domain": f"{lg}_dry", "input_ids": torch.randint(1, 120, (1, 64), device=device)} for lg in ("en", "ja")]
    else:
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        model_tag = f"{gemma_repo}@{gemma_rev[:12]}"
        model = AutoModelForImageTextToText.from_pretrained(
            gemma_repo, revision=gemma_rev, attn_implementation="sdpa", dtype=torch.bfloat16,
            low_cpu_mem_usage=True, device_map={"": device},
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(gemma_repo, revision=gemma_rev)
        d_idx = 128
        bench_lens = (32768, 65536)
        k_bench = 512
        dec_steps, warm_t, rep_t = 128, 3, 5  # FORMAL gen128 / repeat5 / warmup3!

        dl3_p = dev_long_v3_gz or (repo_root / "data/dev_long_v3/dev_long_v3.jsonl.gz")
        l_rows = select_stratified_multilingual_records(dl3_p, per_language_count=2, min_gemma4_tokens=65536, seed=seed)
        long_docs = [{"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids.to(device)} for r in l_rows]
        assert_stratified_language_balance(long_docs, expected_per_language={"en": 2, "ja": 2}, context_label="phase_c_long")
        prompt_map = {sl: long_docs[0]["input_ids"][:, :sl] for sl in bench_lens}

    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    fp = compute_backbone_fingerprint(profile)
    model_box: list[Any] = [model]
    del model

    # Train or load verified N2a + T2 r=4 Indexer checkpoint
    ckpt_p = out_dir / "phase_c_indexer_N2a_T2_r4.pt"
    if not (resume and ckpt_p.is_file()):
        if dry_run_cpu_tiny:
            idx_tr = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4, backbone_fingerprint=fp, use_input_norm=False, use_qk_norm=True, temperature_mode="none").to(device)
            save_verified_indexer_checkpoint(ckpt_p, idx_tr, backbone_fingerprint=fp, full_attention_layers=profile.full_attention_layers, hidden_size=profile.hidden_size, d_idx=d_idx, block_size=4, train_metrics={"val_kl": 0.5})
        else:
            tr_p = train_fit_gz or (repo_root / "data/train_corpus_v3/train_fit.jsonl.gz")
            va_p = cal_val_gz or (repo_root / "data/train_corpus_v3/cal_val.jsonl.gz")
            tr_exs = load_corpus_v3_split_examples(tr_p, tokenizer, max_docs=64, max_seq_len=2048, min_tokens=512, seed=seed)
            va_exs = load_corpus_v3_split_examples(va_p, tokenizer, max_docs=6, max_seq_len=2048, min_tokens=512, seed=seed + 1)
            dc_tr = DiskBackedSupervisionCache(out_dir / "dc_tr", max_ram_docs=24)
            dc_va = DiskBackedSupervisionCache(out_dir / "dc_va", max_ram_docs=8)
            dc_tr.extract_and_store(model_box[0], adapter, profile, tr_exs, max_seq_len=2048, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)
            dc_va.extract_and_store(model_box[0], adapter, profile, va_exs, max_seq_len=2048, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)
            idx_tr = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4, backbone_fingerprint=fp, use_input_norm=False, use_qk_norm=True, temperature_mode="none").to(device)
            tr_m = _train_indexer_from_disk_cache(indexer=idx_tr, train_cache=dc_tr, val_cache=dc_va, doc_ids=dc_tr.doc_ids(), teacher_key="T2_block_loo", steps=200, lr=1e-3, grad_accum=4, ranking_weight=0.10, seed=seed, device=device)
            save_verified_indexer_checkpoint(ckpt_p, idx_tr, backbone_fingerprint=fp, full_attention_layers=profile.full_attention_layers, hidden_size=profile.hidden_size, d_idx=d_idx, block_size=4, train_metrics={"val_kl": tr_m["val_stats"]["kl"]})
    idx_mod, ck_meta = build_indexer_from_verified_checkpoint(ckpt_p, expected_backbone_fingerprint=fp, expected_full_layers=profile.full_attention_layers, expected_hidden_size=profile.hidden_size, expected_block_size=4, device=device)

    run_ctx_fp = f"device={device.type}|dry={dry_run_cpu_tiny}|model={model_tag}|seed={seed}"
    ledger = AtomicExperimentLedger(out_dir / "ledger", experiment_id="request_v_phase_c", run_context_fingerprint=run_ctx_fp)

    units = [
        ExperimentUnitSpec("p0_gpu_kernel_parity_k0_k1_k3triton", 2048, "p0_parity", estimated_seconds=(3.0 if dry_run_cpu_tiny else 90.0)),
        ExperimentUnitSpec("p1_p2_gemma12b_32k_64k_formal_decode_and_profile", max(bench_lens), "p1_p2_tpot", estimated_seconds=(5.0 if dry_run_cpu_tiny else 720.0)),
        ExperimentUnitSpec("p5_c4_distractor_suppression_and_64k_quality", max(bench_lens), "p5_c4_qual", estimated_seconds=(4.0 if dry_run_cpu_tiny else 360.0)),
        ExperimentUnitSpec("p3_isolated_subprocess_memory_32k_64k", max(bench_lens), "p3_iso_mem", estimated_seconds=(2.0 if dry_run_cpu_tiny else 300.0)),
        ExperimentUnitSpec("p4_qwen35_9b_universal_portability", 8192, "p4_qwen35", estimated_seconds=(2.0 if dry_run_cpu_tiny else 480.0)),
    ]

    def _exec(u: ExperimentUnitSpec) -> dict[str, Any]:
        fl = profile.full_attention_layers
        cur_model = model_box[0]
        m_dtype = next(cur_model.parameters()).dtype if cur_model is not None else torch.bfloat16

        if u.unit_id == "p0_gpu_kernel_parity_k0_k1_k3triton":
            # Verify K0 (eager) vs K1 (zero-sync PyTorch) vs K3 (ONE-LAUNCH fused Triton K2+K3+K4) exact logit parity on INT8 & packed INT4 + K6 CUDA Graph!
            from hhsa.kernels.accelerated_hierarchical_decode import StaticCUDAGraphDecodeWrapper

            p_ids = long_docs[0]["input_ids"][:, : (48 if dry_run_cpu_tiny else 256)]
            pref_len = int(p_ids.shape[1]) - 8
            parity_out: dict[str, Any] = {}
            for kv_m in ("shared_proj_int8", "shared_proj_int4"):
                pol = _make_policy(profile, {l: (16 if dry_run_cpu_tiny else 64) for l in fl}, {l: kv_m for l in fl})
                lgs_by_k: dict[str, torch.Tensor] = {}
                for k_lbl, f_flag, t_flag in (("K0_eager", False, False), ("K1_zerosync_pt", True, False), ("K3_zerosync_triton", True, True)):
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=int(p_ids.shape[1]) + 32, device=device, dtype=m_dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=int(p_ids.shape[1]) + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=f_flag, use_triton_fast_decode=t_flag)
                    br = UniversalHFCacheBridge(sc)
                    adapter.install(cur_model)
                    try:
                        adapter.set_attention_backend(bk)
                        with torch.inference_mode():
                            _ = cur_model(input_ids=p_ids[:, :pref_len], use_cache=True, **{profile.cache_argument_name: br})
                            outs = [cur_model(input_ids=p_ids[:, pref_len + s : pref_len + s + 1], use_cache=True, **{profile.cache_argument_name: br}).logits.float().clone() for s in range(8)]
                            lgs_by_k[k_lbl] = torch.cat(outs, dim=1)
                    finally:
                        adapter.uninstall(cur_model)
                    del sc, bk, br
                parity_out[kv_m] = {
                    "K1_vs_K0_max_abs_diff": round(float((lgs_by_k["K1_zerosync_pt"] - lgs_by_k["K0_eager"]).abs().max().item()), 6),
                    "K3_triton_vs_K0_max_abs_diff": round(float((lgs_by_k["K3_zerosync_triton"] - lgs_by_k["K0_eager"]).abs().max().item()), 6),
                    "K3_triton_vs_K1_max_abs_diff": round(float((lgs_by_k["K3_zerosync_triton"] - lgs_by_k["K1_zerosync_pt"]).abs().max().item()), 6),
                    "triton_active_on_cuda": bool(device.type == "cuda"),
                }
            # K6 Static CUDA Graph Capture & Replay Probe (zero silent fallback, honest diagnostic if HF host op blocks capture!)
            k6_probe: dict[str, Any] = {}
            pol_g = _make_policy(profile, {l: (16 if dry_run_cpu_tiny else 64) for l in fl}, {l: "shared_proj_int8" for l in fl})
            sc_g = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_g.kv_precision_by_layer, max_seq_len=int(p_ids.shape[1]) + 64, device=device, dtype=m_dtype)
            bk_g = UniversalSparseAttentionBackend(profile, pol_g, runtime_static_cache=sc_g, block_size=4, max_seq_len=int(p_ids.shape[1]) + 64, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)
            br_g = UniversalHFCacheBridge(sc_g)
            adapter.install(cur_model)
            try:
                adapter.set_attention_backend(bk_g)
                with torch.inference_mode():
                    _ = cur_model(input_ids=p_ids[:, :pref_len], use_cache=True, **{profile.cache_argument_name: br_g})
                l0_full = fl[0]
                lp0 = next(lp for lp in profile.layers if lp.layer_idx == l0_full)
                q_samp = torch.randn((1, int(lp0.num_q_heads), 1, int(lp0.head_dim)), device=device, dtype=m_dtype)
                q_idx_samp = torch.randn((1, 1, d_idx), device=device, dtype=torch.float32)
                ic0 = next(iter(bk_g._inc_indexer_caches.values()))
                ws0 = next(iter(bk_g._static_workspaces.values())) if bk_g._static_workspaces else None
                if ws0 is None:
                    from hhsa.kernels.accelerated_hierarchical_decode import StaticHierarchicalWorkspace
                    ws0 = StaticHierarchicalWorkspace.allocate(max_candidates=256, max_k=(16 if dry_run_cpu_tiny else 64), num_kv_heads=int(lp0.num_kv_heads), head_dim=int(lp0.head_dim), block_size=4, device=device, dtype=m_dtype)
                cos0, sin0 = bk_g._get_rope_tables(device, int(lp0.head_dim), float(lp0.partial_rotary_factor or 0.25), float(lp0.rope_theta or 1_000_000.0))
                knw0 = torch.ones((int(lp0.head_dim),), device=device, dtype=m_dtype)
                from hhsa.kernels.accelerated_hierarchical_decode import zero_sync_hierarchical_single_token_decode
                def _k6_step(q_in: torch.Tensor, qi_in: torch.Tensor) -> torch.Tensor:
                    o_t, _ = zero_sync_hierarchical_single_token_decode(
                        q=q_in, l_idx=l0_full, tk=pref_len, k_budget=(16 if dry_run_cpu_tiny else 64),
                        candidate_multiplier=2.0, rerank_mode="R1_compressed_kv_qk", scaling=float(int(lp0.head_dim) ** -0.5),
                        active_static=sc_g, inc_cache=ic0, q_idx=qi_in, workspace=ws0,
                        k_norm_weight=knw0, cos_h=cos0, sin_h=sin0, use_triton=True,
                    )
                    return o_t
                ref_k6 = _k6_step(q_samp, q_idx_samp).float().clone()
                wrap = StaticCUDAGraphDecodeWrapper(_k6_step, (q_samp, q_idx_samp))
                captured = wrap.capture(warmup_iters=2, raise_on_failure=False)
                if captured or device.type == "cpu":
                    rep_k6 = wrap.replay(q_samp, q_idx_samp).float().clone()
                    k6_diff = round(float((rep_k6 - ref_k6).abs().max().item()), 6)
                else:
                    k6_diff = None
                k6_probe = {
                    "layer_kernel_cuda_graph_captured": captured,
                    "capture_error": wrap.capture_error,
                    "replay_vs_eager_max_abs_diff": k6_diff,
                }
            finally:
                adapter.uninstall(cur_model)
            del sc_g, bk_g, br_g
            return {"kernel_parity": parity_out, "k6_cuda_graph_probe": k6_probe}

        if u.unit_id == "p1_p2_gemma12b_32k_64k_formal_decode_and_profile":
            # Formal gen128/repeat5/warmup3 decode comparison at 32K & 64K across:
            # Native Optimized Dense (sdpa), Full-Retention Compressed (K=S), Flat r=4, H3 K0, H3 K1, H3 Fused K2+K3+K4 Triton!
            by_len: dict[str, Any] = {}
            for sl in bench_lens:
                pids = prompt_map[sl]
                arms_cfg = [
                    ("A_native_optimized_dense_sdpa", False, "bf16", "none", False, False, False, k_bench),
                    ("A2_full_retention_compressed_int8", True, "shared_proj_int8", "none", True, True, False, sl + dec_steps + 32),
                    ("B_flat_r4_zerosync_triton", True, "shared_proj_int8", "none", True, True, False, k_bench),
                    ("C_H3_CK2_eager_K0", True, "shared_proj_int8", "R1_compressed_kv_qk", False, False, False, k_bench),
                    ("D_H3_CK2_zerosync_K1_pt", True, "shared_proj_int8", "R1_compressed_kv_qk", True, False, False, k_bench),
                    ("E_H3_CK2_fused_K3_triton", True, "shared_proj_int8", "R1_compressed_kv_qk", True, True, True, k_bench),
                ]
                res_sl: dict[str, Any] = {}
                for aname, use_h, kvm, rm, ff, tf, do_prof, kb_arm in arms_cfg:
                    is_slow_ctrl = (aname in ("C_H3_CK2_eager_K0", "A2_full_retention_compressed_int8") and sl >= 32768)
                    reps = (1 if is_slow_ctrl else rep_t)
                    warms = (1 if is_slow_ctrl else warm_t)
                    steps_u = (32 if is_slow_ctrl else dec_steps)
                    res_sl[aname] = _bench_true_decode_arm(
                        cur_model, pids, profile=profile, adapter=adapter, indexer=idx_mod,
                        mode_name=aname, use_hhsa=use_h, k_budget=kb_arm, kv_mode=kvm, rerank_mode=rm,
                        fast_decode_mode=ff, use_triton=tf, decode_steps=steps_u,
                        warmup_trials=warms, repeat_trials=reps, capture_profiler=do_prof,
                    )
                d_tpot = res_sl["A_native_optimized_dense_sdpa"]["decode_tpot_ms_mean"]
                h3_k3 = res_sl["E_H3_CK2_fused_K3_triton"]["decode_tpot_ms_mean"]
                d_pf = res_sl["A_native_optimized_dense_sdpa"]["prefill_ms_mean"]
                h_pf = res_sl["E_H3_CK2_fused_K3_triton"]["prefill_ms_mean"]
                tpot_save = d_tpot - h3_k3
                breakeven_gen = (round((h_pf - d_pf) / tpot_save, 1) if tpot_save > 0.0 and h_pf > d_pf else (0.0 if tpot_save > 0.0 else None))
                d_kv = res_sl["A_native_optimized_dense_sdpa"]["physical_memory"]["active_physical_bytes"]
                h_kv = res_sl["E_H3_CK2_fused_K3_triton"]["physical_memory"]["active_physical_bytes"]
                by_len[str(sl)] = {
                    "arms": res_sl,
                    "speedup_H3_K3_triton_vs_dense": round(d_tpot / max(1e-6, h3_k3), 3),
                    "speedup_flat_r4_vs_dense": round(d_tpot / max(1e-6, res_sl["B_flat_r4_zerosync_triton"]["decode_tpot_ms_mean"]), 3),
                    "speedup_H3_K3_triton_vs_H3_K0_eager": round(res_sl["C_H3_CK2_eager_K0"]["decode_tpot_ms_mean"] / max(1e-6, h3_k3), 3),
                    "breakeven_generation_tokens": breakeven_gen,
                    "physical_kv_compression_vs_native_dense": (round(d_kv / max(1, h_kv), 3) if isinstance(d_kv, int) and isinstance(h_kv, int) else "NOT_MEASURED"),
                }
            return {"gemma4_12b_formal_decode": by_len}

        if u.unit_id == "p5_c4_distractor_suppression_and_64k_quality":
            c4 = run_distractor_suppression_experiment(cur_model, adapter, profile, tokenizer, idx_mod, k_ratio=0.25, device=device, dry_run_tiny=dry_run_cpu_tiny)
            # Phase C3: 64K multi-doc (EN 2 + JA 2) quality comparison (Dense vs Full-Ret Compressed vs Flat r=4 vs H3 K=512)
            # + Fine K-grid bracketing [128, 192, 256, 320, 384, 448, 512, 640, 768, 1024] + Leave-One-Doc-Out sensitivity + SHA-256 token hashes!
            q64_len = 64 if dry_run_cpu_tiny else 65536
            q64_k = 16 if dry_run_cpu_tiny else 512
            eval_toks = 16 if dry_run_cpu_tiny else 128
            arm_records: dict[str, list[dict[str, Any]]] = {"full_ret_int8": [], "flat_r4_K512": [], "H3_CK2_K512": []}
            doc_hashes: list[dict[str, Any]] = []
            dense_by_doc: dict[str, tuple[float, int]] = {}
            for drec in long_docs:
                ids64 = drec["input_ids"][:, -q64_len:]
                thash = hashlib.sha256(ids64.detach().cpu().numpy().tobytes()).hexdigest()[:16]
                doc_hashes.append({"doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"], "seq_len": int(ids64.shape[1]), "eval_tail_tokens": eval_toks, "token_ids_sha256_16": thash})
                dn, ntok_d = evaluate_tail_window_nll(cur_model, ids64, eval_tail_tokens=eval_toks, chunk_size=min(512, q64_len))
                dense_by_doc[drec["doc_id"]] = (dn, ntok_d)
                for aname, k_use, r_use in (("full_ret_int8", q64_len + 32, "none"), ("flat_r4_K512", q64_k, "none"), ("H3_CK2_K512", q64_k, "R1_compressed_kv_qk")):
                    pol_a = _make_policy(profile, {l: k_use for l in fl})
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_a.kv_precision_by_layer, max_seq_len=q64_len + 32, device=device, dtype=m_dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol_a, runtime_static_cache=sc, block_size=4, max_seq_len=q64_len + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode=r_use, candidate_multiplier=2.0)  # type: ignore[arg-type]
                    adapter.install(cur_model)
                    try:
                        adapter.set_attention_backend(bk)
                        sn, ntok = evaluate_tail_window_nll(cur_model, ids64, eval_tail_tokens=eval_toks, chunk_size=min(512, q64_len), runtime_static_cache=sc)
                    finally:
                        adapter.uninstall(cur_model)
                    arm_records[aname].append({"doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"], "seq_len": q64_len, "effective_eval_tokens": ntok, "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6)})
                    del sc, bk

            # Leave-One-Document-Out (LOO) sensitivity check on H3_CK2_K512!
            h3_recs = arm_records["H3_CK2_K512"]
            loo_h3 = []
            for drop_i in range(len(h3_recs)):
                sub = [r for j, r in enumerate(h3_recs) if j != drop_i]
                if sub:
                    mean_d = sum(float(r["delta_nll"]) for r in sub) / len(sub)
                    loo_h3.append({"dropped_doc_id": h3_recs[drop_i]["doc_id"], "remaining_mean_delta_nll": round(mean_d, 6)})

            # Fine K-grid bracketing on 32K (1 EN + 1 JA doc for speed on H100!) over [256, 320, 384, 448, 512, 640]
            bracket_len = 64 if dry_run_cpu_tiny else 32768
            fine_grid = (12, 16, 24) if dry_run_cpu_tiny else (256, 320, 384, 448, 512, 640)
            bracket_docs = long_docs[:2]  # balanced EN 1 + JA 1
            fine_bracket: dict[str, Any] = {}
            dn32 = {d["doc_id"]: evaluate_tail_window_nll(cur_model, d["input_ids"][:, -bracket_len:], eval_tail_tokens=eval_toks, chunk_size=min(512, bracket_len))[0] for d in bracket_docs}
            for k_cand in fine_grid:
                k_recs = []
                pol_k = _make_policy(profile, {l: k_cand for l in fl})
                for drec in bracket_docs:
                    ids32 = drec["input_ids"][:, -bracket_len:]
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_k.kv_precision_by_layer, max_seq_len=bracket_len + 32, device=device, dtype=m_dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol_k, runtime_static_cache=sc, block_size=4, max_seq_len=bracket_len + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0)
                    adapter.install(cur_model)
                    try:
                        adapter.set_attention_backend(bk)
                        sn, ntok = evaluate_tail_window_nll(cur_model, ids32, eval_tail_tokens=eval_toks, chunk_size=min(512, bracket_len), runtime_static_cache=sc)
                    finally:
                        adapter.uninstall(cur_model)
                    k_recs.append({"doc_id": drec["doc_id"], "language": drec["language"], "delta_nll": round(sn - dn32[drec["doc_id"]], 6)})
                    del sc, bk
                mean_dk = sum(r["delta_nll"] for r in k_recs) / len(k_recs)
                fine_bracket[str(k_cand)] = {"k": k_cand, "mean_delta_nll": round(mean_dk, 6), "per_doc": k_recs}

            return {
                "c4_distractor_suppression": c4,
                "doc_provenance_hashes": doc_hashes,
                "quality_64k_arms": {k: summarize_multilingual_eval_records(v, seq_len=q64_len, k_budget=(q64_len if "full" in k else q64_k), seed=seed) for k, v in arm_records.items()},
                "quality_64k_H3_leave_one_doc_out": loo_h3,
                "phase_c3_fine_k_grid_32k": {"seq_len": bracket_len, "grid": list(fine_grid), "results": fine_bracket},
            }

        if u.unit_id == "p3_isolated_subprocess_memory_32k_64k":
            if dry_run_cpu_tiny:
                return {"status": "SKIPPED_CPU_DRY_RUN"}
            # Release parent process model completely (zero CPU RAM bloat, zero shared GPU allocator history!)
            import gc
            model_box[0] = None
            gc.collect()
            torch.cuda.empty_cache()
            iso_out = {}
            for sl in (32768, 65536):
                iso_out[str(sl)] = {
                    "native_dense": _run_isolated_memory_worker(model_repo=gemma_repo, model_rev=gemma_rev, seq_len=sl, arm="native_dense", ckpt_path=None, out_json=out_dir / f"iso_dense_{sl}.json"),
                    "full_retention_compressed": _run_isolated_memory_worker(model_repo=gemma_repo, model_rev=gemma_rev, seq_len=sl, arm="full_retention_compressed", ckpt_path=ckpt_p, out_json=out_dir / f"iso_fullret_{sl}.json"),
                    "H3_CK2_accelerated": _run_isolated_memory_worker(model_repo=gemma_repo, model_rev=gemma_rev, seq_len=sl, arm="H3_CK2_accelerated", ckpt_path=ckpt_p, out_json=out_dir / f"iso_h3_{sl}.json"),
                }
            return {"note": "Parent model freed prior to fresh isolated OS subprocess memory measurements.", "isolated_memory": iso_out}

        if u.unit_id == "p4_qwen35_9b_universal_portability":
            if dry_run_cpu_tiny:
                return {"status": "SKIPPED_CPU_DRY_RUN"}
            import gc
            from transformers import AutoModelForCausalLM

            q_repo = "Qwen/Qwen3.5-9B-Base"
            q_rev = "68c46c4b3498877f3ef123c856ecfde50c39f404"
            model_box[0] = None
            gc.collect()
            torch.cuda.empty_cache()
            q_mod = AutoModelForCausalLM.from_pretrained(q_repo, revision=q_rev, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": device}).eval()
            q_prof = discover_architecture(q_mod)
            q_ad = select_universal_adapter(q_prof)
            q_idx = UniversalBlockIndexer(q_prof.full_attention_layers, q_prof.hidden_size, d_idx=128, block_size=4, backbone_fingerprint=compute_backbone_fingerprint(q_prof), use_input_norm=False, use_qk_norm=True, temperature_mode="none").to(device)
            q_out = {}
            for q_sl in (8192, 32768):
                q_ids = torch.randint(100, 10000, (1, q_sl), device=device)
                d_res = _bench_true_decode_arm(q_mod, q_ids, profile=q_prof, adapter=q_ad, indexer=None, mode_name="qwen35_native_dense_sdpa", use_hhsa=False, k_budget=512, kv_mode="bf16", rerank_mode="none", fast_decode_mode=False, use_triton=False, decode_steps=64, warmup_trials=2, repeat_trials=3)
                k0_res = _bench_true_decode_arm(q_mod, q_ids, profile=q_prof, adapter=q_ad, indexer=q_idx, mode_name="qwen35_universal_H3_eager_K0", use_hhsa=True, k_budget=512, kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", fast_decode_mode=False, use_triton=False, decode_steps=32, warmup_trials=1, repeat_trials=1)
                h_res = _bench_true_decode_arm(q_mod, q_ids, profile=q_prof, adapter=q_ad, indexer=q_idx, mode_name="qwen35_universal_H3_accel_K1", use_hhsa=True, k_budget=512, kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", fast_decode_mode=True, use_triton=True, decode_steps=64, warmup_trials=2, repeat_trials=3)
                q_out[str(q_sl)] = {
                    "native_dense_sdpa": d_res,
                    "universal_H3_eager_K0": k0_res,
                    "universal_H3_accelerated_K1": h_res,
                    "speedup_universal_H3_accel_vs_dense": round(d_res["decode_tpot_ms_mean"] / max(1e-6, h_res["decode_tpot_ms_mean"]), 3),
                    "speedup_universal_H3_accel_vs_eager_K0": round(k0_res["decode_tpot_ms_mean"] / max(1e-6, h_res["decode_tpot_ms_mean"]), 3),
                }
            del q_mod
            torch.cuda.empty_cache()
            return {
                "host": f"{q_repo}@{q_rev[:12]}",
                "historical_control_commit": "cf1b7fc (preserved Qwen3.5-9B model-specific HHSA baseline)",
                "results": q_out,
            }

        raise ValueError(f"Unknown Phase C unit: {u.unit_id}")

    manifest = ledger.run_units(units, _exec, scheduler=scheduler, resume=resume)
    summary = {
        "schema": "hhsa_request_v_phase_c_summary_v1",
        "gpu_verified": bool((not dry_run_cpu_tiny) and device.type == "cuda"),
        "model": model_tag,
        "indexer_ckpt_sha256": ck_meta["state_dict_sha256"],
        "cost_matrix": PHASE_C_COST_MATRIX,
        "elapsed_seconds": round(scheduler.elapsed_seconds(), 2),
        "manifest": manifest,
    }
    dump_strict_json(out_dir / "phase_c_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Request V Phase C H100 Acceleration & Portability Campaign")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run-cpu-tiny", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--train-fit-gz", type=Path, default=None)
    parser.add_argument("--cal-val-gz", type=Path, default=None)
    parser.add_argument("--dev-long-v3-gz", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rep = run_phase_c_campaign(
        args.out_dir, dry_run_cpu_tiny=args.dry_run_cpu_tiny, resume=(not args.no_resume),
        train_fit_gz=args.train_fit_gz, cal_val_gz=args.cal_val_gz, dev_long_v3_gz=args.dev_long_v3_gz, seed=args.seed,
    )
    print(json.dumps(rep["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
