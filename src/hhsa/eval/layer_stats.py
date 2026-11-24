"""Layer-wise streaming attention observer runner for Phase 0."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.observer import AttentionObserver
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.utils.device import empty_cache, get_device, set_seed, synchronize
from hhsa.utils.run_log import save_json


def _select_stratified_docs(
    dev_docs: list[dict[str, Any]], docs_per_domain: int
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for domain in ("en", "ja", "code"):
        dom_docs = [d for d in dev_docs if d["domain"] == domain][:docs_per_domain]
        if len(dom_docs) < docs_per_domain:
            raise RuntimeError(
                f"Expected at least {docs_per_domain} dev docs for domain '{domain}', got {len(dom_docs)}"
            )
        selected.extend(dom_docs)
    return selected


@torch.no_grad()
def run_phase0_layer_stats(
    config_path: Path, corpus_dir: Path, out_dir: Path, prefer_device: str | None = None
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seeds"][0]))
    device = get_device(prefer_device)
    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    obs_cfg = cfg["eval"]["observer"]

    seq_len = int(obs_cfg["seq_len"])
    docs_per_domain = int(obs_cfg["docs_per_domain"])
    query_chunk_size = int(obs_cfg["query_chunk_size"])

    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_repo,
        revision=model_rev,
        dtype=dtype,
        attn_implementation="eager",
    ).to(device)
    model.eval()

    observer = AttentionObserver(
        sink_tokens=int(obs_cfg["sink_tokens"]),
        local_windows=tuple(int(w) for w in obs_cfg["local_windows"]),
        topk_values=tuple(int(k) for k in obs_cfg["topk_values"]),
        min_query_pos=int(obs_cfg["min_query_pos"]),
        query_stride=int(obs_cfg["query_stride"]),
        record_last_probs=False,
    )
    adapter = Qwen3Adapter(observer=observer, query_chunk_size=query_chunk_size)
    adapter.install(model)

    dev_docs = load_corpus_split(corpus_dir, "dev")
    selected_docs = _select_stratified_docs(dev_docs, docs_per_domain)
    cooldown_s = float(cfg.get("gpu_safety", {}).get("inter_doc_cooldown_ms", 100)) / 1000.0

    for idx, doc in enumerate(selected_docs):
        ids = tokenizer.encode(doc["text"], add_special_tokens=False)[:seq_len]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        _ = model(input_ids=input_ids, use_cache=False)
        synchronize(device)
        print(
            f"[LayerStats N={seq_len}] {idx + 1}/{len(selected_docs)} ({doc['doc_id']})",
            flush=True,
        )
        if cooldown_s > 0.0:
            time.sleep(cooldown_s)

    synchronize(device)
    adapter.uninstall(model)

    summary = observer.summary()
    result = {
        "model_repo": model_repo,
        "model_revision": model_rev,
        "dtype": str(dtype),
        "device": str(device),
        "seq_len": seq_len,
        "query_chunk_size": query_chunk_size,
        "num_docs": len(selected_docs),
        "doc_ids": [d["doc_id"] for d in selected_docs],
        "domains": {d: sum(1 for x in selected_docs if x["domain"] == d) for d in ("en", "ja", "code")},
        "observer_summary": summary,
    }
    save_json(out_dir / "layer_stats.json", result)
    del model
    import gc

    gc.collect()
    empty_cache(device)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Phase 0 per-layer attention statistics.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase0.yaml"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/eval_corpus_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase0_baseline_qwen3_0.6b"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run_phase0_layer_stats(args.config, args.corpus_dir, args.out_dir, args.device)


if __name__ == "__main__":
    main()
