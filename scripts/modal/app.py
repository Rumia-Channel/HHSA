"""Modal App for HHSA Phase 8A-8D CUDA experiments.

Enforces:
- modal.App + @app.function() (no Modal Sandbox)
- Explicit cpu=(request, limit) [physical cores] and memory=(request_mib, limit_mib) [MiB]
- retries=0, max_containers=1, min_containers=0, scaledown_window=2
- Inter-experiment local mutual exclusion lock (.active_lock) with post-lock TOCTOU budget check
- Active enforcement of monthly hard_stop_usd and the dashboard remaining-balance snapshot
  (remaining_balance_usd minus spend since snapshot, reserving minimum_reserve_usd)
- Explicit volume.reload() before reads and try/finally volume.commit() after writes
- Local <-> Volume cost ledger synchronization on success, failure, and interruption
- Full reproducibility metadata (Git SHA, dirty flag, git diff SHA-256, transferred source SHA-256,
  config SHA-256, Modal Image ID, Modal SDK version)
- Separated cost accounting (Function compute estimate vs Build/Init/Idle/Volume/Egress/Transfer/Excess)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import yaml

_THIS_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _THIS_PARENTS[2] if len(_THIS_PARENTS) > 2 else Path("/app")
_CONTAINER_APP_ROOT = Path("/app")
_EFFECTIVE_ROOT = (
    REPO_ROOT
    if (REPO_ROOT / "configs" / "modal" / "gpu_profiles.yaml").is_file()
    else _CONTAINER_APP_ROOT
)
GPU_PROFILES_PATH = _EFFECTIVE_ROOT / "configs" / "modal" / "gpu_profiles.yaml"
EXPERIMENTS_PATH = _EFFECTIVE_ROOT / "configs" / "modal" / "experiments.yaml"
LOCAL_COST_LEDGER = REPO_ROOT / "runs" / "phase8_modal" / "cost_ledger.jsonl"
LOCAL_LOCK_PATH = REPO_ROOT / "runs" / "phase8_modal" / ".active_lock"

# Pinned frozen corpus restoration specs (must always pass --config and --expect-sha; eval before train).
CORPUS_RESTORE_SPECS: dict[str, dict[str, str]] = {
    "eval": {
        "config": "configs/phase0.yaml",
        "expect_sha": "64811f17405e899a29ba23be493e858798369cff7b08d3358fb7188155f50812",
    },
    "train": {
        "config": "configs/phase2.yaml",
        "expect_sha": "e1d0b416d3dfedbdb2a0c404a0e4bb0bb2265d0c5443c657b10b95faaa0b6bff",
    },
}


def build_rows_restore_command(split: str, python_exe: str = sys.executable) -> list[str]:
    """Build exact hhsa.eval.rows_restore CLI command with mandatory --config and --expect-sha."""
    if split not in CORPUS_RESTORE_SPECS:
        raise ValueError(f"Unsupported corpus split {split!r}; expected one of {sorted(CORPUS_RESTORE_SPECS)}")
    spec = CORPUS_RESTORE_SPECS[split]
    return [
        python_exe,
        "-m",
        "hhsa.eval.rows_restore",
        split,
        "--config",
        spec["config"],
        "--expect-sha",
        spec["expect_sha"],
    ]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def estimate_cost_usd(
    *,
    profile_cfg: dict[str, Any],
    rates: dict[str, float],
    wall_s: float,
    use_limits: bool = False,
) -> float:
    gpu_rate = float(profile_cfg.get("gpu_usd_per_sec", 0.0))
    cpu_key = "cpu_limit" if use_limits and "cpu_limit" in profile_cfg else "cpu_cores"
    mem_key = "memory_limit_gib" if use_limits and "memory_limit_gib" in profile_cfg else "memory_gib"
    cpu_rate = float(rates["cpu_usd_per_core_sec"]) * float(profile_cfg[cpu_key])
    mem_rate = float(rates["memory_usd_per_gib_sec"]) * float(profile_cfg[mem_key])
    return round((gpu_rate + cpu_rate + mem_rate) * max(0.0, float(wall_s)), 6)


def read_cumulative_cost_usd(ledger_path: Path) -> float:
    if not ledger_path.exists():
        return 0.0
    total = 0.0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            val = row.get("dashboard_actual_workspace_spend_usd")
            if val is None:
                val = row.get(
                    "function_max_cost_at_limit_usd",
                    row.get("function_estimated_cost_usd", row.get("estimated_cost_usd", 0.0)),
                )
            total += float(val or 0.0)
        except (ValueError, TypeError):
            continue
    return round(total, 6)


def read_ledger_entries(ledger_path: Path) -> list[dict[str, Any]]:
    """Read all parseable JSONL rows from a cost ledger in append order."""
    if not ledger_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            entries.append(row)
    return entries


def read_spend_since_snapshot_usd(ledger_path: Path, snapshot_entries: int) -> float:
    """Sum estimated function cost for ledger rows appended after the balance snapshot."""
    entries = read_ledger_entries(ledger_path)
    start = max(0, int(snapshot_entries))
    total = 0.0
    for row in entries[start:]:
        val = row.get("function_estimated_cost_usd")
        if val is None:
            val = row.get("function_max_cost_at_limit_usd", row.get("estimated_cost_usd", 0.0))
        try:
            total += float(val or 0.0)
        except (ValueError, TypeError):
            continue
    return round(total, 6)


def append_cost_ledger_entry(ledger_path: Path, entry: dict[str, Any]) -> None:
    """Append a single JSONL record to a local or Volume cost ledger safely."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_transferred_source_sha256(repo_root: Path = REPO_ROOT) -> str:
    """Deterministic SHA-256 over the exact src/, configs/, tests/ files mounted into Modal."""
    h = hashlib.sha256()
    for rel_dir in ("src", "configs", "tests"):
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                continue
            rel = p.relative_to(repo_root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(_sha256_file(p).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def compute_config_sha256(
    gpu_profiles_path: Path = GPU_PROFILES_PATH,
    experiments_path: Path = EXPERIMENTS_PATH,
) -> str:
    h = hashlib.sha256()
    for p in (gpu_profiles_path, experiments_path):
        h.update(p.name.encode("utf-8"))
        h.update(b":")
        h.update(_sha256_file(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def collect_git_reproducibility(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    git_sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()
    status_out = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain"], text=True
    ).strip()
    git_dirty = bool(status_out)
    diff_sha: str | None = None
    if git_dirty:
        diff_bytes = subprocess.check_output(["git", "-C", str(repo_root), "diff", "HEAD"])
        diff_sha = hashlib.sha256(diff_bytes).hexdigest()
    return {
        "git_commit_sha": git_sha,
        "git_dirty": git_dirty,
        "git_diff_sha256": diff_sha,
        "transferred_source_sha256": compute_transferred_source_sha256(repo_root),
        "experiment_config_sha256": compute_config_sha256(),
    }


@contextmanager
def experiment_mutex(lock_path: Path = LOCAL_LOCK_PATH, *, experiment_id: str) -> Iterator[Path]:
    """Prevent concurrent local launches of Modal experiments."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags)
    except FileExistsError as exc:
        existing = lock_path.read_text(encoding="utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Another Modal experiment lock is active at {lock_path}: {existing}"
        ) from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "experiment_id": experiment_id,
                    "pid": os.getpid(),
                    "acquired_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
                f,
            )
        yield lock_path
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def validate_launch_plan(
    *,
    experiment: str,
    profile: str = "",
    timeout_s: int = 0,
    run_id: str = "",
    gpu_profiles_path: Path = GPU_PROFILES_PATH,
    experiments_path: Path = EXPERIMENTS_PATH,
    cost_ledger_path: Path = LOCAL_COST_LEDGER,
    budget_cap_override: float | None = None,
) -> dict[str, Any]:
    """Validate experiment spec, resource limits, and active budget cap without launching Modal."""
    gpu_cfg = load_yaml(gpu_profiles_path)
    exp_cfg = load_yaml(experiments_path)
    if experiment not in exp_cfg.get("experiments", {}):
        raise ValueError(
            f"Unknown experiment {experiment!r}. Available: {sorted(exp_cfg.get('experiments', {}))}"
        )
    spec = exp_cfg["experiments"][experiment]
    prof_name = profile or spec["profile"]
    if prof_name not in gpu_cfg.get("profiles", {}):
        raise ValueError(f"Unknown profile {prof_name!r}")
    prof_cfg = gpu_cfg["profiles"][prof_name]
    rates = gpu_cfg["compute_rates"]
    eff_timeout = (
        int(timeout_s)
        if int(timeout_s) > 0
        else int(spec.get("timeout_s", prof_cfg["default_timeout_s"]))
    )
    eff_run_id = run_id or f"{experiment}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    cum_usd = read_cumulative_cost_usd(cost_ledger_path)
    max_req_usd = estimate_cost_usd(profile_cfg=prof_cfg, rates=rates, wall_s=eff_timeout, use_limits=False)
    max_lim_usd = estimate_cost_usd(profile_cfg=prof_cfg, rates=rates, wall_s=eff_timeout, use_limits=True)

    budget_cfg = gpu_cfg["budget"]
    hard_stop = float(budget_cfg["hard_stop_usd"])
    monthly_cap = float(budget_cfg.get("monthly_credit_cap_usd", hard_stop))
    provisional_cap = budget_cfg.get("first_wave_provisional_cap_usd")
    if budget_cap_override is not None:
        effective_cap = float(budget_cap_override)
    elif provisional_cap is not None:
        effective_cap = min(monthly_cap, hard_stop, float(provisional_cap))
    else:
        effective_cap = min(monthly_cap, hard_stop)

    if cum_usd + max_lim_usd > effective_cap:
        raise RuntimeError(
            f"BUDGET_REJECTED: cumulative (${cum_usd:.2f}) + max_at_limit (${max_lim_usd:.2f}) "
            f"exceeds active_cap (${effective_cap:.2f}; hard_stop=${hard_stop:.2f})."
        )

    remaining_balance = budget_cfg.get("remaining_balance_usd")
    minimum_reserve = float(budget_cfg.get("minimum_reserve_usd", 0.0))
    snapshot_entries = int(budget_cfg.get("remaining_balance_snapshot_ledger_entries", 0))
    spent_since_snapshot = (
        read_spend_since_snapshot_usd(cost_ledger_path, snapshot_entries)
        if remaining_balance is not None
        else 0.0
    )
    remaining_before_run = None
    remaining_after_max_run = None
    if remaining_balance is not None:
        remaining_before_run = round(float(remaining_balance) - spent_since_snapshot, 6)
        remaining_after_max_run = round(remaining_before_run - max_lim_usd, 6)
        if remaining_after_max_run < minimum_reserve:
            raise RuntimeError(
                f"BUDGET_REJECTED: remaining balance after max cost (${remaining_after_max_run:.2f}) "
                f"would fall below minimum reserve (${minimum_reserve:.2f}); "
                f"snapshot=${float(remaining_balance):.2f}, "
                f"spent_since_snapshot=${spent_since_snapshot:.2f}, "
                f"candidate_max=${max_lim_usd:.2f}."
            )

    return {
        "experiment": experiment,
        "profile": prof_name,
        "profile_cfg": prof_cfg,
        "spec": spec,
        "rates": rates,
        "eff_timeout_s": eff_timeout,
        "eff_run_id": eff_run_id,
        "cumulative_usd": cum_usd,
        "max_function_cost_at_request_usd": max_req_usd,
        "max_function_cost_at_limit_usd": max_lim_usd,
        "hard_stop_usd": hard_stop,
        "active_cap_usd": effective_cap,
        "remaining_balance_snapshot_usd": (
            float(remaining_balance) if remaining_balance is not None else None
        ),
        "spent_since_snapshot_usd": spent_since_snapshot,
        "remaining_before_run_usd": remaining_before_run,
        "remaining_after_max_run_usd": remaining_after_max_run,
        "minimum_reserve_usd": minimum_reserve,
        "cpu_tuple": (
            float(prof_cfg["cpu_cores"]),
            float(prof_cfg.get("cpu_limit", prof_cfg["cpu_cores"])),
        ),
        "memory_mib_tuple": (
            int(prof_cfg["memory_gib"] * 1024),
            int(prof_cfg.get("memory_limit_gib", prof_cfg["memory_gib"]) * 1024),
        ),
        "scaledown_window_s": int(prof_cfg.get("scaledown_window", 2)),
    }


def _collect_runtime_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "gpu_name": None,
        "compute_capability": None,
        "cuda_version": None,
        "modal_image_id": os.environ.get("MODAL_IMAGE_ID"),
        "modal_sdk_version": None,
        "libraries": {},
    }
    try:
        import modal as _modal

        meta["modal_sdk_version"] = getattr(_modal, "__version__", None)
    except Exception:
        pass
    for mod_name in (
        "torch",
        "triton",
        "transformers",
        "flash_attn",
        "fla",
        "causal_conv1d",
        "datasets",
        "accelerate",
        "huggingface_hub",
    ):
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", "installed")
            meta["libraries"][mod_name] = str(ver) if ver is not None else "installed"
        except Exception:
            meta["libraries"][mod_name] = None
    try:
        import torch

        meta["cuda_version"] = str(torch.version.cuda) if torch.version.cuda is not None else None
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            meta["gpu_name"] = str(props.name)
            meta["compute_capability"] = f"{props.major}.{props.minor}"
    except Exception:
        pass
    return meta


def _execute_in_container(
    *,
    volume: Any,
    profile_name: str,
    profile_cfg: dict[str, Any],
    rates: dict[str, float],
    experiment_id: str,
    run_id: str,
    command: list[str],
    repro: dict[str, Any],
    timeout_s: int,
    checkpoint_relpaths: list[str],
) -> dict[str, Any]:
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.perf_counter()
    volume.reload()

    out_dir = Path("/vol/runs/phase8_modal") / experiment_id / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "stdout_stderr.log"

    verified_ckpts = []
    for rel in checkpoint_relpaths:
        vp = Path("/vol/checkpoints") / rel
        if not vp.is_file():
            raise FileNotFoundError(
                f"Required checkpoint missing on Modal Volume: {vp}. "
                f"Run scripts/modal/stage_checkpoints.py first."
            )
        verified_ckpts.append({"path": rel, "sha256": _sha256_file(vp), "bytes": vp.stat().st_size})

    rendered_cmd = [arg.replace("{out_dir}", str(out_dir)) for arg in command]
    runtime_meta = _collect_runtime_metadata()
    exit_code = -1
    status = "error"
    error_msg = None

    try:
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(
                rendered_cmd,
                cwd="/app",
                stdout=log_f,
                stderr=subprocess.STDOUT,
                timeout=max(60, int(timeout_s) - 60),
                check=False,
            )
        exit_code = int(proc.returncode)
        status = "ok" if exit_code == 0 else "failed"
    except BaseException as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
    finally:
        wall_s = time.perf_counter() - t0
        est_req_usd = estimate_cost_usd(profile_cfg=profile_cfg, rates=rates, wall_s=wall_s, use_limits=False)
        est_lim_usd = estimate_cost_usd(profile_cfg=profile_cfg, rates=rates, wall_s=wall_s, use_limits=True)
        finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest = {
            "schema_version": "1.1",
            "run_id": run_id,
            "experiment_id": experiment_id,
            "status": status,
            "exit_code": exit_code,
            "error": error_msg,
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "reproducibility": {
                **repro,
                "modal_image_id": runtime_meta["modal_image_id"],
                "modal_sdk_version": runtime_meta["modal_sdk_version"],
            },
            "modal": {
                "profile": profile_name,
                "gpu_type": profile_cfg.get("modal_gpu"),
                "gpu_name": runtime_meta["gpu_name"],
                "compute_capability": runtime_meta["compute_capability"],
                "cpu_request_cores": float(profile_cfg["cpu_cores"]),
                "cpu_limit_cores": float(profile_cfg.get("cpu_limit", profile_cfg["cpu_cores"])),
                "memory_request_mib": int(profile_cfg["memory_gib"] * 1024),
                "memory_limit_mib": int(profile_cfg.get("memory_limit_gib", profile_cfg["memory_gib"]) * 1024),
                "scaledown_window_s": int(profile_cfg.get("scaledown_window", 2)),
                "timeout_s": int(timeout_s),
                "volume_committed": True,
            },
            "environment": runtime_meta,
            "checkpoints": verified_ckpts,
            "command": rendered_cmd,
            "timing": {"container_wall_s": round(wall_s, 3)},
            "cost_accounting": {
                "function_estimated_cost_usd": est_req_usd,
                "function_max_cost_at_limit_usd": est_lim_usd,
                "image_build_usd": None,
                "container_init_usd": None,
                "teardown_idle_usd": None,
                "volume_storage_usd": None,
                "network_egress_usd": None,
                "checkpoint_transfer_usd": None,
                "cpu_ram_excess_usd": None,
                "other_workspace_usd": None,
                "dashboard_actual_workspace_spend_usd": None,
            },
            "artifacts": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        append_cost_ledger_entry(
            Path("/vol/runs/phase8_modal/cost_ledger.jsonl"),
            {
                "timestamp_utc": finished_utc,
                "run_id": run_id,
                "experiment_id": experiment_id,
                "profile": profile_name,
                "gpu_type": profile_cfg.get("modal_gpu"),
                "status": status,
                "wall_s": round(wall_s, 3),
                "function_estimated_cost_usd": est_req_usd,
                "function_max_cost_at_limit_usd": est_lim_usd,
                "dashboard_actual_workspace_spend_usd": None,
                "source": "volume_container",
            },
        )
        volume.commit()

    return manifest


def _record_local_run_outcome(
    *,
    ledger_path: Path,
    plan: dict[str, Any],
    wall_s: float,
    result: dict[str, Any] | None,
    status_override: str | None = None,
) -> dict[str, Any]:
    """Synchronize run outcome to local cost_ledger.jsonl on success, failure, or interruption."""
    finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if result is not None and isinstance(result, dict):
        ca = result.get("cost_accounting") or {}
        timing = result.get("timing") or {}
        entry = {
            "timestamp_utc": result.get("finished_utc") or finished_utc,
            "run_id": plan["eff_run_id"],
            "experiment_id": plan["experiment"],
            "profile": plan["profile"],
            "gpu_type": plan["profile_cfg"].get("modal_gpu"),
            "status": status_override or result.get("status", "ok"),
            "wall_s": float(timing.get("container_wall_s", round(wall_s, 3))),
            "function_estimated_cost_usd": float(
                ca.get(
                    "function_estimated_cost_usd",
                    estimate_cost_usd(
                        profile_cfg=plan["profile_cfg"], rates=plan["rates"], wall_s=wall_s, use_limits=False
                    ),
                )
            ),
            "function_max_cost_at_limit_usd": float(
                ca.get(
                    "function_max_cost_at_limit_usd",
                    estimate_cost_usd(
                        profile_cfg=plan["profile_cfg"], rates=plan["rates"], wall_s=wall_s, use_limits=True
                    ),
                )
            ),
            "dashboard_actual_workspace_spend_usd": None,
            "source": "local_synced_from_remote",
        }
    else:
        entry = {
            "timestamp_utc": finished_utc,
            "run_id": plan["eff_run_id"],
            "experiment_id": plan["experiment"],
            "profile": plan["profile"],
            "gpu_type": plan["profile_cfg"].get("modal_gpu"),
            "status": status_override or "error",
            "wall_s": round(wall_s, 3),
            "function_estimated_cost_usd": estimate_cost_usd(
                profile_cfg=plan["profile_cfg"], rates=plan["rates"], wall_s=wall_s, use_limits=False
            ),
            "function_max_cost_at_limit_usd": estimate_cost_usd(
                profile_cfg=plan["profile_cfg"], rates=plan["rates"], wall_s=wall_s, use_limits=True
            ),
            "dashboard_actual_workspace_spend_usd": None,
            "source": "local_fallback_on_error_or_interrupt",
        }
    append_cost_ledger_entry(ledger_path, entry)
    return entry


try:
    import modal

    _CFG = load_yaml(GPU_PROFILES_PATH)
    _VOL_CFG = _CFG["volume"]
    _PROFILES = _CFG["profiles"]
    _RATES = _CFG["compute_rates"]
    _HF_SECRET_NAME = _CFG["secrets"]["huggingface_secret_name"]

    app = modal.App("hhsa-phase8-cuda")
    volume = modal.Volume.from_name(_VOL_CFG["name"], create_if_missing=True)
    hf_secret = modal.Secret.from_name(_HF_SECRET_NAME)

    if modal.is_local():
        from scripts.modal.images import build_cpu_prep_image, build_cuda_image

        cpu_image = build_cpu_prep_image()
        ampere_image = build_cuda_image(arch="ampere")
        blackwell_image = build_cuda_image(arch="blackwell")
    else:
        cpu_image = modal.Image.debian_slim()
        ampere_image = modal.Image.debian_slim()
        blackwell_image = modal.Image.debian_slim()

    _cpu_p = _PROFILES["cpu_prep"]
    _a10_p = _PROFILES["a10"]
    _a100_p = _PROFILES["a100_80gb"]
    _rtx_p = _PROFILES["rtx_pro_6000"]

    @app.function(
        image=cpu_image,
        cpu=(float(_cpu_p["cpu_cores"]), float(_cpu_p.get("cpu_limit", _cpu_p["cpu_cores"]))),
        memory=(int(_cpu_p["memory_gib"] * 1024), int(_cpu_p.get("memory_limit_gib", _cpu_p["memory_gib"]) * 1024)),
        timeout=int(_cpu_p["default_timeout_s"]),
        retries=0,
        max_containers=1,
        min_containers=0,
        scaledown_window=int(_cpu_p.get("scaledown_window", 2)),
        volumes={_VOL_CFG["mount_path"]: volume},
        secrets=[hf_secret],
    )
    def prep_models_and_corpus(
        hosts: list[str],
        restore_corpora: list[str],
        pinned_hosts: dict[str, dict[str, str]],
        run_id: str,
        repro: dict[str, Any],
    ) -> dict[str, Any]:
        """CPU-only: download pinned HF weights and restore frozen eval/train corpora."""
        from huggingface_hub import snapshot_download

        t0 = time.perf_counter()
        started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        volume.reload()
        out_dir = Path(_VOL_CFG["runs_dir"]) / "prep_models_and_corpus" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        corpora_vol = Path(_VOL_CFG["corpora_dir"])
        corpora_vol.mkdir(parents=True, exist_ok=True)
        app_data = Path("/app/data")
        if not app_data.exists():
            app_data.symlink_to(corpora_vol)

        downloaded = []
        restored = []
        status = "ok"
        error_msg = None
        try:
            for host_key in hosts:
                info = pinned_hosts[host_key]
                repo, rev = info["repo"], info["revision"]
                local_dir = Path(_VOL_CFG["models_dir"]) / repo / rev
                local_dir.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    repo_id=repo,
                    revision=rev,
                    local_dir=str(local_dir),
                )
                total_bytes = sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file())
                downloaded.append(
                    {"host": host_key, "repo": repo, "revision": rev, "bytes": total_bytes}
                )
                volume.commit()
            for split in restore_corpora:
                cmd = build_rows_restore_command(split, python_exe=sys.executable)
                proc = subprocess.run(
                    cmd,
                    cwd="/app",
                    capture_output=True,
                    text=True,
                    check=False,
                )
                (out_dir / f"rows_restore_{split}.log").write_text(
                    proc.stdout + "\n" + proc.stderr, encoding="utf-8"
                )
                volume.commit()
                if proc.returncode != 0:
                    tail = (proc.stderr or proc.stdout or "")[-1200:]
                    raise RuntimeError(
                        f"rows_restore {split} exited with {proc.returncode}: {tail}"
                    )
                restored.append(
                    {
                        "split": split,
                        "expect_sha": CORPUS_RESTORE_SPECS[split]["expect_sha"],
                        "status": "ok",
                    }
                )
                volume.commit()
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            wall_s = time.perf_counter() - t0
            finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            est_req = estimate_cost_usd(profile_cfg=_cpu_p, rates=_RATES, wall_s=wall_s, use_limits=False)
            est_lim = estimate_cost_usd(profile_cfg=_cpu_p, rates=_RATES, wall_s=wall_s, use_limits=True)
            manifest = {
                "schema_version": "1.1",
                "run_id": run_id,
                "experiment_id": "prep_models_and_corpus",
                "status": status,
                "error": error_msg,
                "started_utc": started_utc,
                "finished_utc": finished_utc,
                "downloaded": downloaded,
                "corpora": restored,
                "reproducibility": {
                    **repro,
                    "modal_image_id": os.environ.get("MODAL_IMAGE_ID"),
                    "modal_sdk_version": getattr(modal, "__version__", None),
                },
                "timing": {"container_wall_s": round(wall_s, 3)},
                "cost_accounting": {
                    "function_estimated_cost_usd": est_req,
                    "function_max_cost_at_limit_usd": est_lim,
                    "image_build_usd": None,
                    "container_init_usd": None,
                    "teardown_idle_usd": None,
                    "volume_storage_usd": None,
                    "network_egress_usd": None,
                    "checkpoint_transfer_usd": None,
                    "cpu_ram_excess_usd": None,
                    "other_workspace_usd": None,
                    "dashboard_actual_workspace_spend_usd": None,
                },
            }
            (out_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            append_cost_ledger_entry(
                Path(_VOL_CFG["runs_dir"]) / "cost_ledger.jsonl",
                {
                    "timestamp_utc": finished_utc,
                    "run_id": run_id,
                    "experiment_id": "prep_models_and_corpus",
                    "profile": "cpu_prep",
                    "gpu_type": None,
                    "status": status,
                    "wall_s": round(wall_s, 3),
                    "function_estimated_cost_usd": est_req,
                    "function_max_cost_at_limit_usd": est_lim,
                    "dashboard_actual_workspace_spend_usd": None,
                    "source": "volume_container",
                },
            )
            volume.commit()
        return manifest

    @app.function(
        image=ampere_image,
        gpu=_a10_p["modal_gpu"],
        cpu=(float(_a10_p["cpu_cores"]), float(_a10_p.get("cpu_limit", _a10_p["cpu_cores"]))),
        memory=(int(_a10_p["memory_gib"] * 1024), int(_a10_p.get("memory_limit_gib", _a10_p["memory_gib"]) * 1024)),
        timeout=int(_a10_p["default_timeout_s"]),
        retries=0,
        max_containers=1,
        min_containers=0,
        scaledown_window=int(_a10_p.get("scaledown_window", 2)),
        volumes={_VOL_CFG["mount_path"]: volume},
        secrets=[hf_secret],
    )
    def run_a10(
        experiment_id: str,
        run_id: str,
        command: list[str],
        repro: dict[str, Any],
        timeout_s: int,
        checkpoint_relpaths: list[str],
    ) -> dict[str, Any]:
        return _execute_in_container(
            volume=volume,
            profile_name="a10",
            profile_cfg=_a10_p,
            rates=_RATES,
            experiment_id=experiment_id,
            run_id=run_id,
            command=command,
            repro=repro,
            timeout_s=timeout_s,
            checkpoint_relpaths=checkpoint_relpaths,
        )

    @app.function(
        image=ampere_image,
        gpu=_a100_p["modal_gpu"],
        cpu=(float(_a100_p["cpu_cores"]), float(_a100_p.get("cpu_limit", _a100_p["cpu_cores"]))),
        memory=(int(_a100_p["memory_gib"] * 1024), int(_a100_p.get("memory_limit_gib", _a100_p["memory_gib"]) * 1024)),
        timeout=int(_a100_p["default_timeout_s"]),
        retries=0,
        max_containers=1,
        min_containers=0,
        scaledown_window=int(_a100_p.get("scaledown_window", 2)),
        volumes={_VOL_CFG["mount_path"]: volume},
        secrets=[hf_secret],
    )
    def run_a100_80gb(
        experiment_id: str,
        run_id: str,
        command: list[str],
        repro: dict[str, Any],
        timeout_s: int,
        checkpoint_relpaths: list[str],
    ) -> dict[str, Any]:
        return _execute_in_container(
            volume=volume,
            profile_name="a100_80gb",
            profile_cfg=_a100_p,
            rates=_RATES,
            experiment_id=experiment_id,
            run_id=run_id,
            command=command,
            repro=repro,
            timeout_s=timeout_s,
            checkpoint_relpaths=checkpoint_relpaths,
        )

    @app.function(
        image=blackwell_image,
        gpu=_rtx_p["modal_gpu"],
        cpu=(float(_rtx_p["cpu_cores"]), float(_rtx_p.get("cpu_limit", _rtx_p["cpu_cores"]))),
        memory=(int(_rtx_p["memory_gib"] * 1024), int(_rtx_p.get("memory_limit_gib", _rtx_p["memory_gib"]) * 1024)),
        timeout=int(_rtx_p["default_timeout_s"]),
        retries=0,
        max_containers=1,
        min_containers=0,
        scaledown_window=int(_rtx_p.get("scaledown_window", 2)),
        volumes={_VOL_CFG["mount_path"]: volume},
        secrets=[hf_secret],
    )
    def run_rtx_pro_6000(
        experiment_id: str,
        run_id: str,
        command: list[str],
        repro: dict[str, Any],
        timeout_s: int,
        checkpoint_relpaths: list[str],
    ) -> dict[str, Any]:
        return _execute_in_container(
            volume=volume,
            profile_name="rtx_pro_6000",
            profile_cfg=_rtx_p,
            rates=_RATES,
            experiment_id=experiment_id,
            run_id=run_id,
            command=command,
            repro=repro,
            timeout_s=timeout_s,
            checkpoint_relpaths=checkpoint_relpaths,
        )

    _RUNNERS = {
        "a10": run_a10,
        "a100_80gb": run_a100_80gb,
        "rtx_pro_6000": run_rtx_pro_6000,
    }

    @app.local_entrypoint()
    def main(
        experiment: str,
        profile: str = "",
        timeout_s: int = 0,
        run_id: str = "",
        dry_run: bool = False,
    ) -> None:
        # Fast pre-flight check before lock acquisition
        preview_plan = validate_launch_plan(
            experiment=experiment,
            profile=profile,
            timeout_s=timeout_s,
            run_id=run_id,
        )
        print(
            f"[Modal Guard] experiment={preview_plan['experiment']} profile={preview_plan['profile']} "
            f"cpu={preview_plan['cpu_tuple']} mem_mib={preview_plan['memory_mib_tuple']} "
            f"scaledown={preview_plan['scaledown_window_s']}s timeout={preview_plan['eff_timeout_s']}s "
            f"max_cost_at_limit=${preview_plan['max_function_cost_at_limit_usd']:.2f} "
            f"cumulative=${preview_plan['cumulative_usd']:.2f} active_cap=${preview_plan['active_cap_usd']:.2f} "
            f"remaining_after_max=${preview_plan['remaining_after_max_run_usd']}"
        )
        if dry_run:
            print("[Modal Guard] --dry-run enabled; no remote container launched.")
            return

        repro = collect_git_reproducibility(REPO_ROOT)
        with experiment_mutex(LOCAL_LOCK_PATH, experiment_id=experiment):
            # Re-validate budget AFTER acquiring mutex to prevent TOCTOU races.
            plan = validate_launch_plan(
                experiment=experiment,
                profile=profile,
                timeout_s=timeout_s,
                run_id=preview_plan["eff_run_id"],
            )
            spec = plan["spec"]
            t_local = time.perf_counter()
            res: dict[str, Any] | None = None
            status_override: str | None = None
            try:
                if experiment == "prep_models_and_corpus":
                    exp_all = load_yaml(EXPERIMENTS_PATH)
                    res = prep_models_and_corpus.remote(
                        hosts=list(spec["hosts"]),
                        restore_corpora=list(spec["restore_corpora"]),
                        pinned_hosts=dict(exp_all["pinned_hosts"]),
                        run_id=plan["eff_run_id"],
                        repro=repro,
                    )
                else:
                    if "command" not in spec:
                        raise SystemExit(
                            f"Experiment {experiment!r} is a multi-arm preset; invoke its specific arm command or runner."
                        )
                    runner = _RUNNERS[plan["profile"]]
                    res = runner.with_options(timeout=plan["eff_timeout_s"]).remote(
                        experiment_id=experiment,
                        run_id=plan["eff_run_id"],
                        command=list(spec["command"]),
                        repro=repro,
                        timeout_s=plan["eff_timeout_s"],
                        checkpoint_relpaths=list(spec.get("required_checkpoints", [])),
                    )
            except KeyboardInterrupt:
                status_override = "interrupted"
                raise
            except Exception:
                status_override = "error"
                raise
            finally:
                _record_local_run_outcome(
                    ledger_path=LOCAL_COST_LEDGER,
                    plan=plan,
                    wall_s=time.perf_counter() - t_local,
                    result=res,
                    status_override=status_override,
                )
        print(json.dumps(res, indent=2, ensure_ascii=False))

except ImportError:
    app = None


def _local_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local non-billable pre-flight validator for HHSA Modal runs.")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--profile", default="")
    parser.add_argument("--timeout-s", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    plan = validate_launch_plan(
        experiment=args.experiment,
        profile=args.profile,
        timeout_s=args.timeout_s,
    )
    print(
        json.dumps(
            {
                "experiment": plan["experiment"],
                "profile": plan["profile"],
                "cpu_tuple": list(plan["cpu_tuple"]),
                "memory_mib_tuple": list(plan["memory_mib_tuple"]),
                "scaledown_window_s": plan["scaledown_window_s"],
                "eff_timeout_s": plan["eff_timeout_s"],
                "max_function_cost_at_limit_usd": plan["max_function_cost_at_limit_usd"],
                "active_cap_usd": plan["active_cap_usd"],
                "remaining_balance_snapshot_usd": plan["remaining_balance_snapshot_usd"],
                "spent_since_snapshot_usd": plan["spent_since_snapshot_usd"],
                "remaining_before_run_usd": plan["remaining_before_run_usd"],
                "remaining_after_max_run_usd": plan["remaining_after_max_run_usd"],
                "minimum_reserve_usd": plan["minimum_reserve_usd"],
                "dry_run": bool(args.dry_run),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_local_cli())
