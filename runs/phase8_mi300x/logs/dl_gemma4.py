
import os
os.environ["HF_HOME"] = "/workspace/.hf_home"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

root = Path("/workspace/model")
models = [
    ("google/gemma-4-E2B", "433813a669639fd7eaa83155828e9000ed357d53"),
    ("google/gemma-4-E2B-it-qat-q4_0-unquantized", "6befbaca7398925921802abd1f277b495b78b738"),
    ("google/gemma-4-E2B-it-qat-mobile-transformers", "dd693ff40353f057ca5f07e945ad867f4afbf2ec"),
]
for repo, rev in models:
    dest = root / repo / rev
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo} @ {rev} -> {dest}", flush=True)
    snapshot_download(
        repo_id=repo,
        revision=rev,
        local_dir=str(dest),
        ignore_patterns=["*.gguf", "*.onnx", "original/*"],
    )
    _ = AutoConfig.from_pretrained(str(dest), local_files_only=True)
    _ = AutoTokenizer.from_pretrained(str(dest), local_files_only=True)
    print(f"OK {repo}", flush=True)
print("ALL_GEMMA4_DOWNLOADS_DONE", flush=True)
