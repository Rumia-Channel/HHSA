"""Host-aware backbone loading for distillation trainers.

The trainers historically hardcoded Qwen3-0.6B hub loading and Qwen3Adapter.
New hosts (Qwen3.5, LFM3, Gemma 4 E2B, 9B) use locally pinned weights under
<model-root>/<org>/<model>/<revision>, the pinned loader class, and their own
adapters - all resolved through the same HOSTS registry used by the Phase 7
portability/eval harness, so host facts are defined exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.adapters.base import BaseModelAdapter
from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.eval.phase7_portability import HOSTS


@dataclass
class HostBackbone:
    model: torch.nn.Module
    tokenizer: Any
    adapter: BaseModelAdapter
    model_sha: str | None


def load_host_backbone(
    *,
    host_key: str | None,
    model_repo: str,
    model_rev: str | None,
    model_root: Path | None,
    device: torch.device,
    dtype: torch.dtype,
    query_chunk_size: int | None,
    attn_implementation: str = "eager",
) -> HostBackbone:
    """Load tokenizer/model/adapter for a training host.

    host_key=None keeps the legacy behavior: Qwen3-style hub loading with
    Qwen3Adapter. A registered host key instead resolves the pinned revision,
    loader class, remote-code policy, and adapter from HOSTS and reads local
    weights only - training never downloads weights implicitly.

    ``attn_implementation`` defaults to ``"eager"`` for backwards compatibility
    with existing training and hybrid-adapter call sites. For Qwen3 inference
    benchmarks with ``Qwen3Adapter`` and Wave 1 ``fast_runtime=True``, pass
    ``attn_implementation="sdpa"`` so Hugging Face skips materializing a 4D
    causal mask tensor and passes ``attention_mask=None`` into the adapter.
    Registered in-tree hosts (Qwen3.5, Gemma 4) forward the requested
    implementation; remote-code backbones (LFM3) always load eager attention.
    """
    if host_key is None:
        local_dir = (
            (model_root / model_repo / model_rev)
            if (model_root is not None and model_rev is not None)
            else None
        )
        if local_dir is not None and local_dir.is_dir():
            tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                local_dir,
                local_files_only=True,
                dtype=dtype,
                attn_implementation=attn_implementation,
            ).to(device)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
            model = AutoModelForCausalLM.from_pretrained(
                model_repo,
                revision=model_rev,
                dtype=dtype,
                attn_implementation=attn_implementation,
            ).to(device)
        adapter: BaseModelAdapter = Qwen3Adapter(query_chunk_size=query_chunk_size)
        return HostBackbone(model=model, tokenizer=tokenizer, adapter=adapter, model_sha=model_rev)

    if host_key not in HOSTS:
        raise ValueError(f"Unknown training host {host_key!r}; registered hosts: {sorted(HOSTS)}")
    host = HOSTS[host_key]
    if model_root is None:
        raise ValueError(f"host {host_key!r} requires --model-root with pinned local weights")
    if host.repo != model_repo or host.revision != model_rev:
        raise ValueError(
            f"config model {model_repo}@{model_rev} does not match pinned host "
            f"{host_key!r} ({host.repo}@{host.revision}); refusing to train on unpinned weights"
        )
    model_dir = model_root / host.repo / host.revision
    if not model_dir.is_dir():
        raise ValueError(f"Pinned weights missing at {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    factory = AutoModelForCausalLM if host.remote_code else AutoModelForImageTextToText
    model = factory.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=host.remote_code,
        dtype=dtype,
        # Remote-code backbones (LFM3) only ship an eager attention implementation;
        # in-tree hosts (Gemma 4, Qwen3.5) may opt into SDPA for the Wave 1 runtime.
        attn_implementation=("eager" if host.remote_code else attn_implementation),
    ).to(device)
    adapter = host.adapter()
    adapter.set_query_chunk_size(query_chunk_size)
    return HostBackbone(model=model, tokenizer=tokenizer, adapter=adapter, model_sha=host.revision)
