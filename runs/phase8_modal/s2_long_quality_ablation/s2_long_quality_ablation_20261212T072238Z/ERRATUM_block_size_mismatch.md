# Erratum: Block-Size Granularity Mismatch in `s2_long_quality_ablation_20261212T072238Z`

- **Run ID**: `s2_long_quality_ablation_20261212T072238Z` (commit `64fb717`, archived in `50d5262`)
- **Status of Original Artifacts**: Preserved untouched (no original JSON/JSONL files overwritten).

## What Happened
1. **HHSA Indexer Checkpoint Granularity (`bank.config.block_size = 4`)**:
   - The 4K-distilled Indexer (`r2_qwen35_9b_5m_s42/indexer.pt`) uses **`block_size = 4` tokens/block**.
   - Therefore, during this run, `StaticFusedSparseBackend` actually executed:
     - `K=512 tokens` = `128 blocks` of 4 tokens (`127` past blocks + `1..4` active tail tokens)
     - `C=2048 tokens` = `512 blocks` of 4 tokens
     - `K=1024 tokens` = `256 blocks` of 4 tokens
     - `K=2048 tokens` = `512 blocks` of 4 tokens
     - `mandatory_sink_blocks = 1` = Block 0 (`[0..3]`, 4 tokens)
2. **Oracle & Budget Metadata Mismatch (`AblationArmSpec.block_size = 64`)**:
   - `AblationArmSpec` defaulted `block_size = 64` instead of dynamically reading `bank.config.block_size = 4`.
   - As a result:
     - `oracle_8l_k512`, `oracle_8l_k1024`, and `oracle_8l_k2048` executed as **Block-64 Oracles** (16x coarser granularity than HHSA's Block-4), NOT granularity-matched Block-4 Oracles.
     - `budget_spec` in `s2_ablation_L32768.json` printed `block_size_tokens: 64` and `k_blocks = k_tokens // 64`, while `s2_ablation_summary.json["oracle_alignment"]["granularity"]` printed `block_4_tokens_layer_shared_matching_hhsa`.

## Impact on Interpretation
- **Valid findings from `s2_long_quality_ablation_20261212T072238Z` (HHSA-to-HHSA & HHSA-to-Dense comparisons)**:
  - All HHSA arms (`hhsa_g4_*`, `hhsa_indep8l_*`) and `dense_bf16` ran with valid Block-4 HHSA execution; their Paired ΔNLL vs Dense (`K512: +0.0782`, `K1024: +0.0693`, `K2048: +0.0414`, `Indep8L K512: +0.1105`) and exact Block-4 AMR / Sink-0 drop (`3.4%` at `K512`) are valid measurements of Block-4 HHSA.
- **Invalid comparison (Corrected in follow-up run)**:
  - Direct comparison between Block-4 HHSA and `oracle_8l_k512/k1024/k2048` in this run was **not granularity-matched** (Block-4 HHSA vs Block-64 Oracle). That explains why `oracle_8l_k512` (`+0.1271`) appeared worse than `hhsa_indep8l_k512` (`+0.1105`).
  - Follow-up ablation unifies `block_size = int(bank.config.block_size) = 4` across HHSA, Oracle, Tail, Sink, and all budget metadata, and labels any Block-64 Oracle explicitly as a separate control if ever used.
