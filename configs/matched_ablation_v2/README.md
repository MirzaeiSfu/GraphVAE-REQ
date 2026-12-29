# Matched GraphVAE / GraphVAE+RG configs, v2 (theory-consistent rule loss)

Same design as `configs/matched_ablation/`: for every dataset and seed a
config **pair** that differs only in the rule (motif) objective. v2 changes
what both arms share, so that the runs satisfy the assumptions of the paper's
two propositions about the rule loss, and so that they use the same statistics
and conventions as the DeFoG+RG v2 runs.

```
configs/matched_ablation_v2/<DATASET>/graphvae_rg/seed_{0,1,2}.yaml   # rule loss on
configs/matched_ablation_v2/<DATASET>/graphvae/seed_{0,1,2}.yaml      # rule loss off
configs/matched_ablation_v2/<DATASET>/probe/seed_0.yaml               # lambda scale probe
configs/matched_ablation_v2/manifests/<DATASET>.json                  # the replayed rule selections
configs/matched_ablation_v2/lambda.json                               # lambda per dataset (from the probes)
```

Datasets: `GRID`, `TRIANGULAR_GRID`, `LOBSTER`, `PTC`, `PROTEINS`, `IMDB_HETERO`.

## What changes relative to `matched_ablation`

Every v2 config is generated from the `graphvae_rg` config of
`matched_ablation` (the padded-node-fix model). Both arms get:

| Key | v1 | v2 | Why |
|---|---|---|---|
| `correct_reparameterization` | `false` | `true` | z must be drawn from the q(z \| G) whose KL is in the loss (z = mean + eps * std). This changes the base model. |
| `motif_self_loops` | (true) | `false` | The motif counts see no self-links: the adjacency diagonal is 0 in the target view and in the predicted view, so the counts never read the decoder's diagonal. The reconstruction targets of the base loss keep A+I. |
| `motif_exclude_diagonal` | (false) | `true` | The u = v entries of every N x N statistic are left out of the rule loss: there a link (mirrored links) or the end node's label would be read twice. N x 1 statistics keep their mask. |
| `motif_sigma_mode` | (calibrated) | `fixed` | One sigma per statistic, the training spread of its target (centred per entry over the final mask, floor e^-6), computed once and frozen (`motif_fixed_sigma.json` in the run folder). Each graph's rule term no longer depends on its batch partners. |
| `motif_sigma_detach` | (false) | `false` | A fixed sigma has no gradient anyway; `true` is rejected with a fixed sigma. |
| `motif_selection_manifest` | (none) | `manifests/<DATASET>.json` | Replay the rule rows of the existing GraphVAE+RG runs (the rows DeFoG+RG v2 used) instead of pruning: with self-links off, pruning would see other counts and select other rows. The run checks that it trains on exactly these rows, in order, and writes its own manifest. |
| `motif_cache_dir`, `dataset_cache_dir` | various machines | Solar paths of `configs/sigmadetach_runs` | All 36 runs are meant for Solar. |
| `checkpoint_interval_epochs` | GRID, TRIANGULAR_GRID, LOBSTER `0` (others `1000`) | `1000` in both training arms (probes unchanged) | A preempted, requeued job resumes from its latest `training_state_epoch_*.pt` instead of starting again (added 2026-12-29, after the first campaign; see "Running (Solar)"). Saving reads the RNG state and the data order but does not change them, so training is unchanged. About 1.1 GB per GRID checkpoint (277 MB model + training state), 20 per run. |
| `graph_save_path`, `run_label` | v1 run folders | `/home/mirzaei/MATCHED_V2_20261228/runs/<DATASET>/<arm>/seed_<k>` | New folders; `resume_from_latest_checkpoint: true` then resumes a preempted job from its own checkpoint, never from a v1 run. |

The rule arm sets both motif alphas to the dataset's lambda from
`lambda.json`; the baseline sets `motif_loss: false` and both alphas to 0.
Everything else (padded-node masking, temperature 1, full-matrix calibrated
Gaussian groups, `rule_prune: true`, the best-validation-MMD checkpoint rule
`table3_priority`, epochs, batch sizes, learning rate, split) is unchanged.

**Both arms must be retrained.** `correct_reparameterization: true` changes the
base GraphVAE, so the v1 baselines are not a control for v2. The `motif_*` keys
are inert in the baseline arm (`main.py` only builds the rule path when
`motif_loss` is true).

The rule selections are not regenerated: some historical rows have the same
target on every training graph once self-links are removed (PTC 101 of 182,
IMDB_HETERO 7 of 20, the others 0); they use the floor e^-6 and are listed in
`motif_fixed_sigma.json`. Regenerating the selection under the new convention
would have to be done for both backbones together.

## Lambda

With a fixed sigma the old weight (0.1; PROTEINS 0.03) no longer means the same
strength, and the DeFoG+RG values were measured against DeFoG's loss. Lambda is
set per dataset by a scale probe, the same rule as on the DeFoG side: the probe
config trains the base loss only (`motif_probe_only: true`) and, at optimizer
steps 100, 105, ..., 195, prints the gradient norms of the base loss and of the
rule loss at unit weight; then

    lambda = 0.1 x median( ||grad base loss|| / ||grad rule loss at unit weight|| )   (2 significant digits)

The probe writes `motif_probe.json` in its folder and stops after the last
probe. At the probe the rule gradient is then about 10 % of the base gradient;
this sets a scale, not a persistent share.

Probes of 2026-12-28 (Solar; `lambda.json`):

| Dataset | median ratio | lambda | DeFoG+RG v2 lambda (same rule, DeFoG's loss) |
|---|---|---|---|
| GRID | 0.0217 | 0.0022 | 0.0056 |
| TRIANGULAR_GRID | 0.143 | 0.014 | 0.031 |
| LOBSTER | 0.00147 | 0.00015 | 0.067 |
| PTC | 0.000474 | 0.000047 | 0.49 |
| PROTEINS | 0.0418 | 0.0042 | 0.47 |
| IMDB_HETERO | 0.000493 | 0.000049 | 0.007 |

These are two to four orders of magnitude below the old 0.1: with a fixed
sigma, statistics near the e^-6 floor (PTC 132 of 182, IMDB_HETERO 7 of 20)
make the unit-weight rule gradient large next to GraphVAE's base gradient.

## Generating and checking

```bash
python scripts/make_matched_ablation_v2_configs.py          # regenerate (rule arms only once lambda.json exists)
python scripts/make_matched_ablation_v2_configs.py --check  # verify the pairs and the manifest hashes
```

## Running (Solar)

```bash
# probes (one per dataset, seed 0), then write lambda.json and regenerate
python main.py --config configs/matched_ablation_v2/<DATASET>/probe/seed_0.yaml
# the 36 runs
python main.py --config configs/matched_ablation_v2/<DATASET>/graphvae/seed_<k>.yaml
python main.py --config configs/matched_ablation_v2/<DATASET>/graphvae_rg/seed_<k>.yaml
```

Use the same partition and GPU type for both arms of a pair (the v1 Solar jobs
and the first v2 campaign used `cs-gpu-research`, `gpu:l40s:1`, 64 GB, with
`--requeue`).

Preemption: `cs-gpu-research` is preemptible (`PreemptMode=REQUEUE`, no grace
time); a requeued job reruns `main.py` with the same config, which resumes from
the run folder's latest training-state checkpoint (every 1000 epochs, see the
table). `schulte-lab-long` (cs-venus-09/13, A40, up to 7 days) is not
preemptible: put a new long pair there with **both** arms on `gpu:a40:1`. A
rerun of one run of an existing pair keeps the pair's GPU type (L40S) and
relies on the checkpoints.

## Status

The six probes ran (table above). The 36 runs of the first campaign ran on
Solar from 2026-12-28 at `d36dd6e` (`checkpoint_interval_epochs: 0` for GRID,
TRIANGULAR_GRID and LOBSTER, so their preempted jobs started again).
