# GraphVAE-REQ: five-model comparison (padded-node fix and sigma fix)

Results as of 2026-12-24. Each dataset has two tables:

- **structural MMD** (lower is better);
- **Random-GIN F1-PR** in two versions, without and with node features (higher is better).

The best value in each column is in bold.

## Models

| Row | What it is | Where the numbers come from |
|---|---|---|
| GraphVAE, no rules | Plain GraphVAE (`motif_loss: false`), matched to the rules arm on every other setting | PTC and PROTEINS: retrained 2026-12-23. GRID, TRIANGULAR_GRID, LOBSTER: paper checkpoints. IMDB: our run. 3 seeds each |
| DeFoG (paper) | DeFoG discrete-flow baseline | Archived paper evaluation, 3 seeds |
| GraphVAE + rules (paper) | GraphVAE with the FactorBase rule (motif) loss, full matrix | Paper checkpoints, 3 seeds |
| GraphVAE + rules, padded-node fix | Same model, retrained with padded nodes masked out of the motif counts (`motif_mask_padded_nodes: true`) | New runs, 3 seeds |
| GraphVAE + rules, padded fix + sigma fix | Padded-node fix, plus σ of the calibrated Gaussian motif loss detached from the gradient (`motif_sigma_detach: true`) | New runs on Solar, 3 seeds |

## The two Random-GIN F1-PR versions

1. **No features.** Every node gets the same constant input, so the score depends on topology only (`topology_control` mode).
2. **With features.** Node inputs are the decoded node labels for generated graphs and the real labels for test graphs (`decoded_node` mode).

PTC, PROTEINS and IMDB_HETERO have node labels. GRID, TRIANGULAR_GRID and LOBSTER have none, so "with features" is n/a for them.

## How the numbers were produced

- **Structural MMD:**
  - Our two new models: the training run's final evaluation of the best-validation checkpoint.
  - The paper GraphVAE and GraphVAE + rules rows: the archived paper reports.
- **No-features and with-features GIN** for the four GraphVAE rows:
  - Every best-validation checkpoint was re-scored with one script, `scripts/evaluate_attributed_graph_realism_checkpoints.py`.
  - Fixed settings: generation seed 12345, 10 Random-GIN initialisations, nearest-k 5, adjacency threshold 0.5.
  - Within each dataset, all models were scored on the same test split, checked by its fingerprint.
- **Values** are the mean ± standard deviation over 3 training seeds. Archived paper values are means only.
- **DeFoG:** all values are copied from the archived reports. They were not re-run with the script above.

## The comparison is a true ablation

For every dataset the no-rules row and the rules rows use configs that differ **only** in the motif objective (`motif_loss`, `alpha_motif_loss`, `alpha_syntactic_literal_motif_loss`), plus the run's own output path and label. `graphEmDim`, `train_batch_size`, `lr`, `epoch_number`, the split and all other loss weights are identical.

The configs are in `configs/matched_ablation/`, generated and checked by `scripts/make_matched_ablation_configs.py`.

PTC and PROTEINS did not satisfy this originally: their paper baseline came from a different campaign and used `graphEmDim: 1024` against the rules arm's `128`, with a different batch size. Those two baselines were retrained on 2026-12-23 at the matched settings (Solar `/home/mirzaei/MATCHED_BASELINE_20261223`), and the numbers here are the retrained ones. The three rule variants differ from each other only in motif-only flags, so one baseline is the correct control for all of them.

## GRID

Test graphs: 20.

### Structural MMD (lower is better)

| Model | Degree | Clustering | Orbit | Spectral | Diameter |
|---|---:|---:|---:|---:|---:|
| GraphVAE, no rules | 0.1359 | 0.1207 | 0.7617 | 0.0215 | 0.2071 |
| DeFoG (paper) | 0.0063 | 0.0096 | 0.0181 | 0.0170 | 0.5838 |
| GraphVAE + rules (paper) | **0.0033** | **0.0030** | 0.0078 | **0.0103** | 0.1278 |
| GraphVAE + rules, padded-node fix | 0.0047 ± 0.0020 | 0.0079 ± 0.0042 | **0.0041 ± 0.0019** | 0.0130 ± 0.0047 | 0.1709 ± 0.1147 |
| GraphVAE + rules, padded fix + sigma fix | 0.0057 ± 0.0077 | 0.0082 ± 0.0076 | 0.0043 ± 0.0004 | 0.0118 ± 0.0014 | **0.0981 ± 0.0661** |

### Random-GIN F1-PR (higher is better)

| Model | No features | With features |
|---|---:|---:|
| GraphVAE, no rules | 0.498 ± 0.149 | n/a (no features) |
| DeFoG (paper) | not archived | n/a (no features) |
| GraphVAE + rules (paper) | **0.928 ± 0.020** | n/a (no features) |
| GraphVAE + rules, padded-node fix | 0.700 ± 0.088 | n/a (no features) |
| GraphVAE + rules, padded fix + sigma fix | 0.928 ± 0.009 | n/a (no features) |

## TRIANGULAR_GRID

Test graphs: 20.

### Structural MMD (lower is better)

| Model | Degree | Clustering | Orbit | Spectral | Diameter |
|---|---:|---:|---:|---:|---:|
| GraphVAE, no rules | 0.0089 | 0.1376 | 0.0777 | 0.0187 | 0.0814 |
| DeFoG (paper) | 0.0137 | 0.9965 | 0.0839 | 0.0309 | 0.2143 |
| GraphVAE + rules (paper) | 0.0017 | 0.0815 | 0.0139 | **0.0165** | **0.0314** |
| GraphVAE + rules, padded-node fix | **0.0003 ± 0.0003** | **0.0714 ± 0.0215** | **0.0088 ± 0.0030** | 0.0183 ± 0.0018 | 0.0988 ± 0.0198 |
| GraphVAE + rules, padded fix + sigma fix | 0.0015 ± 0.0012 | 0.1293 ± 0.0364 | 0.0160 ± 0.0222 | 0.0208 ± 0.0013 | 0.1726 ± 0.0667 |

### Random-GIN F1-PR (higher is better)

| Model | No features | With features |
|---|---:|---:|
| GraphVAE, no rules | 0.911 ± 0.021 | n/a (no features) |
| DeFoG (paper) | not archived | n/a (no features) |
| GraphVAE + rules (paper) | 0.957 ± 0.014 | n/a (no features) |
| GraphVAE + rules, padded-node fix | **0.965 ± 0.006** | n/a (no features) |
| GraphVAE + rules, padded fix + sigma fix | 0.947 ± 0.008 | n/a (no features) |

## LOBSTER

Test graphs: 20.

### Structural MMD (lower is better)

| Model | Degree | Clustering | Orbit | Spectral | Diameter |
|---|---:|---:|---:|---:|---:|
| GraphVAE, no rules | 0.0588 | 0.4181 | 0.1846 | 0.0272 | 0.0969 |
| DeFoG (paper) | **0.0006** | **0.0030** | 0.0172 | **0.0078** | 0.2056 |
| GraphVAE + rules (paper) | 0.0112 | 0.0450 | 0.0251 | 0.0191 | 0.0479 |
| GraphVAE + rules, padded-node fix | 0.0069 ± 0.0051 | 0.0160 ± 0.0054 | **0.0151 ± 0.0090** | 0.0140 ± 0.0025 | **0.0448 ± 0.0339** |
| GraphVAE + rules, padded fix + sigma fix | 0.0077 ± 0.0058 | 0.0151 ± 0.0087 | 0.0384 ± 0.0277 | 0.0221 ± 0.0104 | 0.0761 ± 0.0504 |

### Random-GIN F1-PR (higher is better)

| Model | No features | With features |
|---|---:|---:|
| GraphVAE, no rules | 0.808 ± 0.094 | n/a (no features) |
| DeFoG (paper) | not archived | n/a (no features) |
| GraphVAE + rules (paper) | **0.992 ± 0.008** | n/a (no features) |
| GraphVAE + rules, padded-node fix | 0.991 ± 0.016 | n/a (no features) |
| GraphVAE + rules, padded fix + sigma fix | 0.987 ± 0.023 | n/a (no features) |

## PTC

Test graphs: 70.

### Structural MMD (lower is better)

| Model | Degree | Clustering | Orbit | Spectral | Diameter |
|---|---:|---:|---:|---:|---:|
| GraphVAE, no rules | 0.0385 ± 0.0071 | 0.2964 ± 0.0713 | 0.0312 ± 0.0138 | 0.0142 ± 0.0019 | 0.0757 ± 0.0344 |
| DeFoG (paper) | 0.0145 | 0.0928 | 0.0149 | 0.0151 | 0.0879 |
| GraphVAE + rules (paper) | **0.0098** | **0.0265** | 0.0008 | 0.0114 | 0.0485 |
| GraphVAE + rules, padded-node fix | 0.0127 ± 0.0035 | 0.0276 ± 0.0110 | **0.0006 ± 0.0006** | 0.0108 ± 0.0007 | **0.0467 ± 0.0070** |
| GraphVAE + rules, padded fix + sigma fix | 0.0135 ± 0.0037 | 0.0648 ± 0.0154 | 0.0007 ± 0.0002 | **0.0100 ± 0.0010** | 0.0482 ± 0.0194 |

### Random-GIN F1-PR (higher is better)

| Model | No features | With features |
|---|---:|---:|
| GraphVAE, no rules | 0.861 ± 0.015 | 0.761 ± 0.039 |
| DeFoG (paper) | 0.925 | **0.893** |
| GraphVAE + rules (paper) | 0.967 ± 0.015 | 0.819 ± 0.040 |
| GraphVAE + rules, padded-node fix | **0.970 ± 0.021** | 0.840 ± 0.014 |
| GraphVAE + rules, padded fix + sigma fix | 0.958 ± 0.013 | 0.840 ± 0.002 |

## PROTEINS

Test graphs: 209–210.

### Structural MMD (lower is better)

| Model | Degree | Clustering | Orbit | Spectral | Diameter |
|---|---:|---:|---:|---:|---:|
| GraphVAE, no rules | 0.0405 ± 0.0058 | 0.0259 ± 0.0025 | 0.0318 ± 0.0015 | 0.0148 ± 0.0015 | 0.0386 ± 0.0097 |
| DeFoG (paper) | **0.0146** | **0.0184** | 0.0401 | **0.0078** | 0.0248 |
| GraphVAE + rules (paper) | 0.0238 | 0.0231 | **0.0037** | 0.0130 | **0.0238** |
| GraphVAE + rules, padded-node fix | 0.0245 ± 0.0041 | 0.0205 ± 0.0009 | 0.0359 ± 0.0032 | 0.0140 ± 0.0012 | 0.0447 ± 0.0134 |
| GraphVAE + rules, padded fix + sigma fix | 0.0216 ± 0.0031 | 0.0191 ± 0.0014 | 0.0181 ± 0.0066 | 0.0138 ± 0.0009 | 0.0473 ± 0.0198 |

### Random-GIN F1-PR (higher is better)

| Model | No features | With features |
|---|---:|---:|
| GraphVAE, no rules | 0.867 ± 0.023 | 0.925 ± 0.013 |
| DeFoG (paper) | **0.967** | **0.960** |
| GraphVAE + rules (paper) | 0.909 ± 0.013 | 0.934 ± 0.017 |
| GraphVAE + rules, padded-node fix | 0.884 ± 0.026 | 0.911 ± 0.013 |
| GraphVAE + rules, padded fix + sigma fix | 0.902 ± 0.018 | 0.920 ± 0.020 |

## IMDB_HETERO

Test graphs: 116.

### Structural MMD (lower is better)

| Model | Degree | Clustering | Orbit | Spectral | Diameter |
|---|---:|---:|---:|---:|---:|
| GraphVAE (no rules) | 0.0524 ± 0.0064 | 0.0270 ± 0.0143 | 0.0719 ± 0.0176 | 0.0365 ± 0.0019 | 0.0302 ± 0.0164 |
| GraphVAE + rules, padded-node fix | 0.0178 ± 0.0014 | 0.0040 ± 0.0025 | 0.0111 ± 0.0034 | 0.0411 ± 0.0058 | **0.0124 ± 0.0025** |
| GraphVAE + rules, padded fix + sigma fix | **0.0156 ± 0.0012** | **0.0039 ± 0.0028** | **0.0084 ± 0.0034** | **0.0318 ± 0.0030** | 0.0148 ± 0.0040 |

### Random-GIN F1-PR (higher is better)

| Model | No features | With features |
|---|---:|---:|
| GraphVAE (no rules) | 0.814 ± 0.003 | 0.422 ± 0.018 |
| GraphVAE + rules, padded-node fix | 0.890 ± 0.019 | 0.468 ± 0.047 |
| GraphVAE + rules, padded fix + sigma fix | **0.905 ± 0.021** | **0.482 ± 0.046** |

## Summary

- **Rules vs no rules.** The rule loss clearly helps on four of the five datasets, and is roughly neutral on the fifth.
  - **GRID, TRIANGULAR_GRID, LOBSTER, PTC: a large, consistent win.** Structural MMDs drop by a factor of 3 to 100 (GRID orbit 0.76 → 0.004, LOBSTER clustering 0.42 → 0.016, PTC clustering 0.30 → 0.028), and no-features GIN rises on every one (PTC 0.861 → 0.970, LOBSTER 0.808 → 0.991).
  - **PROTEINS: no clear win.** Against the matched baseline the padded-fix rules model is better on degree (0.041 → 0.025) and clustering, about equal on spectral, but **worse** on orbit (0.032 → 0.036), diameter (0.039 → 0.045) and with-features GIN (0.925 → 0.911). Only the paper rules arm clearly beats the baseline on PROTEINS, mainly through orbit (0.0037) and diameter (0.0238).
  - This is a change from earlier versions of this file. The previous PROTEINS and PTC baselines were not hyperparameter-matched, which overstated the benefit of the rules; with matched baselines, PROTEINS no longer supports the claim.
- **Padded-node fix vs paper rules model.**
  - Similar or better on PTC, LOBSTER and TRIANGULAR_GRID.
  - Worse on PROTEINS orbit and diameter, where it also falls behind the matched no-rules baseline.
  - Worse on GRID no-features GIN, which is driven by one weak seed.
- **Sigma fix vs padded-node fix.** The effect is mixed.
  - Better on IMDB_HETERO (every column except diameter), on PROTEINS orbit (0.036 → 0.018), and on GRID no-features GIN (0.700 → 0.928).
  - Worse on clustering for TRIANGULAR_GRID (0.071 → 0.129) and PTC (0.028 → 0.065), and on LOBSTER orbit (0.015 → 0.038).
  - Our runs sit at the σ floor (log σ = −6), where detaching σ changes the gradients. It does change training, but it is not a uniform improvement.
- **DeFoG.**
  - Strongest on PROTEINS (both GIN versions; degree, clustering and spectral MMD) and on LOBSTER's degree, clustering and spectral metrics.
  - Best with features on PTC (0.893 vs 0.840 for the best GraphVAE).
  - Clearly worst on TRIANGULAR_GRID clustering and on diameter for GRID, TRIANGULAR_GRID and LOBSTER.

## Caveats

- **Small synthetic test sets.** GRID, TRIANGULAR_GRID and LOBSTER have only 20 test graphs, and seed-to-seed spread is large (GIN standard deviation up to ±0.15). Treat differences under about 0.05 there as noise.
- **DeFoG comparability.** DeFoG numbers come from the archived evaluation, not from the shared script, so compare them with caution.
  - DeFoG's no-features score on PTC and PROTEINS comes from the same `topology_control` mode.
- **Plain GraphVAE on the synthetic datasets** has no node-feature decoder. Its no-features score was computed with a wrapper that attaches a zero-output stand-in decoder and evaluates only the no-features mode. Latent sampling and adjacency decoding are unchanged.
- **Paper plain GraphVAE on PTC and PROTEINS.** Its configs predate the `dataset_loader_seed` key, so the evaluation used `dataset_loader_seed: 123`. The test split fingerprint matches every other model.
- **Older evaluator numbers.** Earlier archived no-features values (for example "constant input" 0.977 for the PTC rules model) came from an older evaluator and are replaced by the values in this file.
- **PROTEINS, padded fix + sigma fix, seed 0.** The run finished all 20,000 epochs, but Slurm preempted it during the final evaluation. Its structural MMDs are taken from the final-evaluation line of its training log.
- **IMDB_HETERO** is a new dataset, so there are no paper or DeFoG results for it. Its "GraphVAE (no rules)" row is our own 3-seed run with the same settings.
- **QM9** is not included. The padded-node-fix QM9 runs were preempted by Slurm after 36 hours, during the final evaluation.

## Where the results live

| Results | Location |
|---|---|
| Paper checkpoints, re-evaluated | Solar `/home/mirzaei/COMPARE_20261214/paper/<DATASET>/{graphvae,graphvae_rg}/seed_N` (originals: cs-cl-19 `/local-scratch2/mirzaei/EXPERIMENT_ARCHIVE_20260921`; PTC rules seeds 1–2: Solar `/project/cs-schulte-lab/ali/ptc_aids_motif_true_long_20260904`) |
| Padded-node fix | Solar `/home/mirzaei/MASKFIX_ALL_20261213/runs` (PTC, PROTEINS); cs-cl-19 `/local-scratch2/mirzaei/MASKFIX_ALL_20261213/runs/GRID`; cs-cl-13 `/local-scratch/localhome/mirzaei/MASKFIX_ALL_20261213/runs/TRIANGULAR_GRID`; cs-cl-16 `/local-scratch/mirzaei/MASKFIX_ALL_20261213/runs/LOBSTER`; IMDB on cs-cl-26 `/local-scratch/localhome/mirzaei/IMDB_HETERO_20261213/runs/graphvae_rg` |
| Padded fix + sigma fix | Solar `/home/mirzaei/SIGMADETACH_20261214/runs/<DATASET>/seed_N` |
| IMDB plain GraphVAE | cs-cl-19 `/local-scratch2/mirzaei/IMDB_HETERO_20261213/runs/graphvae` |
| DeFoG and paper structural numbers | `results/defog_comparison_20260922/datasets/<DATASET>/RESULTS.md` |
| Per-run eval outputs | `attributed_random_gin_eval/` in each run directory; evaluation jobs and collector in Solar `/home/mirzaei/COMPARE_20261214/jobs` |
