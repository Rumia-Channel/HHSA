# `runs/phase8_modal/` — Modal CUDA Experiment Artifacts & Ledgers

This directory stores recovered outputs, manifests, checkpoint ledgers, and cost tracking for HHSA Phase 8A–8D experiments executed on Modal (Ampere A10 / A100-80GB and Blackwell RTX PRO 6000).

## Structure
- `checkpoint_ledger.json`: SHA-256 inventory and compatibility status for all `.pt` checkpoints on disk (`.pt` binaries remain gitignored).
- `cost_ledger.jsonl`: Append-only per-invocation cost log (GPU/CPU/RAM runtime, estimated USD, cumulative USD vs $30.00 monthly credit cap).
- `manifest_template.json`: Canonical run manifest schema recorded for every Modal job.
- `<experiment_id>/<run_id>/`: Recovered JSONs, logs, profiles, and `manifest.json` per experiment.
