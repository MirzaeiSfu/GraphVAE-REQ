# Matched GraphVAE / GraphVAE+RG ablation configs

Every dataset here has a config **pair** whose two members differ only in the
motif (rule) objective. This makes the comparison a genuine ablation: any
difference in results comes from the rule loss, not from the architecture or
the optimiser.

```
configs/matched_ablation/<DATASET>/graphvae_rg/seed_{0,1,2}.yaml   # rule loss on
configs/matched_ablation/<DATASET>/graphvae/seed_{0,1,2}.yaml      # rule loss off
```

Datasets: `GRID`, `TRIANGULAR_GRID`, `LOBSTER`, `PTC`, `PROTEINS`, `IMDB_HETERO`.

## What differs inside a pair

Exactly five keys, three of which are the objective:

| Key | `graphvae_rg` | `graphvae` |
|---|---|---|
| `motif_loss` | `true` | `false` |
| `alpha_motif_loss` | `0.1` | `0.0` |
| `alpha_syntactic_literal_motif_loss` | `0.1` | `0.0` |
| `graph_save_path` | the run's own directory | the run's own directory |
| `run_label` | the run's own label | the run's own label |

`graph_save_path` and `run_label` identify a run rather than define it.

Everything else is byte-identical, including `graphEmDim`, `train_batch_size`,
`lr`, `epoch_number`, the split keys, and the remaining loss weights. The
inert `motif_*` and `rule_*` keys are also kept identical: `main.py` only
touches the rule store when `motif_loss` is true (`main.py:3241`), so they
have no effect in the baseline.

## Regenerating and checking

The pairs are generated, not hand-edited:

```bash
python scripts/make_matched_ablation_configs.py          # regenerate
python scripts/make_matched_ablation_configs.py --check  # verify only
```

The script fails if any pair differs in a key outside the five above.

## Why these configs exist

The original paper campaigns were matched for GRID, TRIANGULAR_GRID and
LOBSTER, but **not** for PTC and PROTEINS. There the two arms came from
different campaigns, months apart, built from different config families that
carried different defaults:

| Dataset | Baseline source | Rules source | Mismatch |
|---|---|---|---|
| PTC | `configs/cluster_tests/ptc_table2_01_graphvae_pruned.yaml` (Jul 2026) | `configs/multihop_smoothed/ptc_full_matrix.yaml` (Sep 2026) | `graphEmDim` 1024 vs 128, batch 240 vs 256 |
| PROTEINS | `configs/cluster_tests/proteins_table2_00_graphvae.yaml` | `configs/multihop_smoothed_3seed/proteins_full_matrix.yaml` | `graphEmDim` 1024 vs 128, batch 200 vs 120 |

`results/defog_comparison_20260922/datasets/PTC/RESULTS.md` already recorded
this for PTC: *"motif=False uses latent dimension 1024 and batch size 256 …
Thus differences cannot be attributed solely to motif loss."*

## Which baselines are trained

| Dataset | Matched baseline | Where |
|---|---|---|
| GRID | already trained | paper baseline, `EXPERIMENT_ARCHIVE_20260921` (verified matched) |
| TRIANGULAR_GRID | already trained | paper baseline (verified matched) |
| LOBSTER | already trained | paper baseline (verified matched) |
| IMDB_HETERO | already trained | our own run, `IMDB_HETERO_20261213/runs/graphvae` |
| **PTC** | **retrained 2026-12-23** | Solar `/home/mirzaei/MATCHED_BASELINE_20261223/runs/PTC/seed_N` |
| **PROTEINS** | **retrained 2026-12-23** | Solar `/home/mirzaei/MATCHED_BASELINE_20261223/runs/PROTEINS/seed_N` |

## One baseline serves all three rule variants

The three GraphVAE+RG variants differ from each other only in motif-only flags:

| Variant | Extra flags |
|---|---|
| paper | — |
| padded-node fix | `motif_mask_padded_nodes: true` |
| padded fix + sigma fix | `motif_mask_padded_nodes: true`, `motif_sigma_detach: true` |

Both flags are inert when `motif_loss` is false, so a single matched baseline
per dataset is the correct control for all three. The `graphvae_rg` arm here is
the padded-node-fix config, which is the corrected rule model.
