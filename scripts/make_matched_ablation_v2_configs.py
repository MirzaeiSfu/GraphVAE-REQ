"""Generate configs/matched_ablation_v2: the matched pairs with the theory-consistent rule loss.

Every v2 config is derived from the GraphVAE+RG arm of configs/matched_ablation
(the padded-node-fix config of each dataset and seed). BOTH arms get the same
new settings, so a pair still differs only in the motif objective:

    correct_reparameterization: true       z = mean + eps * std (both arms; changes the base model)
    motif_self_loops: false                no self-links in the motif counts (target and predicted views)
    motif_exclude_diagonal: true           no u = v entries of N x N statistics in the motif loss
    motif_sigma_mode: fixed                sigma per statistic = training spread of its target
    motif_sigma_detach: false              (a fixed sigma has no gradient)
    motif_selection_manifest: ...          replay the rows the earlier GraphVAE+RG run (and DeFoG+RG) used

Both training arms also save a training-state checkpoint every 1000 epochs where
the source config saves none (GRID, TRIANGULAR_GRID, LOBSTER had 0), so that a
preempted, requeued job resumes instead of starting again. Saving does not touch
the training RNG or the data order, so it does not change what is trained.

The cache paths are the Solar paths of configs/sigmadetach_runs, the one
machine where the motif caches of all six datasets exist (the v1 pairs point at
four different machines); on another machine pass --motif_cache_dir and
--dataset_cache_dir on the command line. The motif keys are inert in the
baseline arm. In the rule arm both motif alphas are the dataset's lambda from
lambda.json (one finite positive value per dataset, from the scale probe of
README.md). Each dataset also gets a probe config (seed 0) that measures it.

usage: python scripts/make_matched_ablation_v2_configs.py [--check] [--out_root DIR] [--lambda_file FILE]

Without the lambda file the rule arms are not written, and --check verifies the
baselines, the probes and the manifests only (the rule arms are reported as pending).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from make_matched_ablation_configs import ALLOWED_DIFF, MOTIF_OFF, split_line

REPO = Path(__file__).resolve().parent.parent
V1_ROOT = REPO / "configs" / "matched_ablation"
DEFAULT_OUT_ROOT = REPO / "configs" / "matched_ablation_v2"
MANIFEST_ROOT = DEFAULT_OUT_ROOT / "manifests"
RUN_ROOT = "/home/mirzaei/MATCHED_V2_20261228"
DATASETS = ("GRID", "TRIANGULAR_GRID", "LOBSTER", "PTC", "PROTEINS", "IMDB_HETERO")
SEEDS = (0, 1, 2)
CACHE_SOURCE = "configs/sigmadetach_runs/{dataset}/seed_{seed}.yaml"
CACHE_KEYS = ("motif_cache_dir", "dataset_cache_dir")

# sha256 of the replayed selections (the same files as the DeFoG+RG v2 inputs).
MANIFEST_SHA256 = {
    "GRID": "53803c49762c126971736133fe202fa28f9d10315d42cb11c38c5628f2b3901f",
    "TRIANGULAR_GRID": "0ac3ce3d1f54ebd0957c7f2913495a4ffc89135f2feb55bdcc4d526b88e4307a",
    "LOBSTER": "bb4efc9c8fc5c1bd1adac7f53309486c3b481f3d604869e81c5ee278a6040ff1",
    "PTC": "81061b18e497ab3debbf5b13982a2ab38aa7eb5cfd6db05d1f5b38bfd70db4f6",
    "PROTEINS": "5ad063afb8ac644c0276385a429af333ff10c015108b300e540133ea68b23ab3",
    "IMDB_HETERO": "85688d6aa919efd911cb6f6a9b632e69a44b31c6ebbf340535360a4ccc052957",
}

# Training arms: periodic training-state checkpoints where the source config has none.
CHECKPOINT_INTERVAL_EPOCHS = "1000"

PROBE_SETTINGS = {
    "alpha_motif_loss": "1.0",
    "alpha_syntactic_literal_motif_loss": "1.0",
    "motif_probe_every": "5",
    "motif_probe_start": "100",
    "motif_probe_count": "20",
    "motif_probe_only": "true",
}


def v2_settings(dataset: str) -> dict[str, str]:
    return {
        "correct_reparameterization": "true",
        "motif_self_loops": "false",
        "motif_exclude_diagonal": "true",
        "motif_sigma_mode": "fixed",
        "motif_sigma_detach": "false",
        "motif_selection_manifest": f"configs/matched_ablation_v2/manifests/{dataset}.json",
    }


def read_values(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        key, value = split_line(line)
        if key is not None:
            values[key] = value.split("#")[0].strip()
    return values


def rewrite(text: str, overrides: dict[str, str]) -> list[str]:
    """Replace the given top-level keys (appending the missing ones); drop comment lines."""
    out, seen = [], set()
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        key, _ = split_line(line)
        if key in overrides:
            out.append(f"{key}: {overrides[key]}")
            seen.add(key)
        else:
            out.append(line)
    missing = [key for key in overrides if key not in seen]
    if missing:
        out.append("# v2 settings absent from the source config")
        out.extend(f"{key}: {overrides[key]}" for key in missing)
    return out


def make_config(dataset: str, seed: int, arm: str, lam: float | None) -> str:
    source = V1_ROOT / dataset / "graphvae_rg" / f"seed_{seed}.yaml"
    caches = read_values(REPO / CACHE_SOURCE.format(dataset=dataset, seed=seed))
    overrides = dict(v2_settings(dataset))
    overrides.update({key: caches[key] for key in CACHE_KEYS})
    if arm != "probe" and checkpoint_interval(read_values(source)) == 0:
        overrides["checkpoint_interval_epochs"] = CHECKPOINT_INTERVAL_EPOCHS
    if arm == "graphvae_rg":
        overrides["alpha_motif_loss"] = repr(float(lam))
        overrides["alpha_syntactic_literal_motif_loss"] = repr(float(lam))
        label, title = "graphvae-rg-v2", "GraphVAE + rules (theory-consistent rule loss)"
    elif arm == "graphvae":
        overrides.update(MOTIF_OFF)
        label, title = "graphvae-v2", "GraphVAE, no rule loss (matched baseline)"
    elif arm == "probe":
        overrides.update(PROBE_SETTINGS)
        label, title = "graphvae-rg-v2-probe", "GraphVAE + rules, lambda scale probe (measures, does not train)"
    else:
        raise ValueError(arm)
    run_dir = f"{RUN_ROOT}/probe/{dataset}" if arm == "probe" else f"{RUN_ROOT}/runs/{dataset}/{arm}/seed_{seed}"
    overrides["graph_save_path"] = run_dir
    overrides["run_label"] = f"{dataset.lower()}-{label}-seed-{seed}"
    path = f"configs/matched_ablation_v2/{dataset}/{arm}/seed_{seed}.yaml"
    header = [
        f"# {title} | {dataset} | seed {seed}",
        "# Generated by scripts/make_matched_ablation_v2_configs.py from",
        f"#   configs/matched_ablation/{dataset}/graphvae_rg/seed_{seed}.yaml (cache paths: {CACHE_SOURCE.format(dataset=dataset, seed=seed)}).",
        "# Both arms share the v2 settings; the pair differs only in motif_loss, the two motif alphas,",
        "# graph_save_path and run_label. See configs/matched_ablation_v2/README.md.",
        f"# Run:  python main.py --config {path}",
    ]
    return "\n".join(header + rewrite(source.read_text(), overrides)) + "\n"


def load_lambdas(path: Path) -> dict[str, float] | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text())
    lambdas, bad = {}, []
    for dataset in DATASETS:
        value = raw.get(dataset)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            bad.append(f"{dataset}={value!r}")
        else:
            lambdas[dataset] = float(value)
    if bad:
        raise SystemExit(f"{path}: every dataset needs a finite lambda > 0; got {', '.join(bad)}")
    return lambdas


def checkpoint_interval(values: dict[str, str]) -> int:
    """checkpoint_interval_epochs as main.py reads it (int(), 0 when absent); the YAML may quote it."""
    return int(values.get("checkpoint_interval_epochs", "0").strip("'\""))


def check_v2_keys(values: dict[str, str], dataset: str, where: str) -> None:
    for key, value in v2_settings(dataset).items():
        if values.get(key) != value:
            raise SystemExit(f"{where}: {key} is {values.get(key)!r}, expected {value!r}")


def check_resumable(values: dict[str, str], where: str) -> None:
    if checkpoint_interval(values) <= 0:
        raise SystemExit(f"{where}: checkpoint_interval_epochs must be > 0 so that a preempted run resumes")


def check_pair(out_root: Path, dataset: str, seed: int) -> list[str]:
    rg = read_values(out_root / dataset / "graphvae_rg" / f"seed_{seed}.yaml")
    base = read_values(out_root / dataset / "graphvae" / f"seed_{seed}.yaml")
    if set(rg) != set(base):
        raise SystemExit(f"{dataset} seed {seed}: key sets differ: {sorted(set(rg) ^ set(base))}")
    check_v2_keys(rg, dataset, f"{dataset} graphvae_rg seed {seed}")
    check_v2_keys(base, dataset, f"{dataset} graphvae seed {seed}")
    check_resumable(rg, f"{dataset} graphvae_rg seed {seed}")
    if rg.get("motif_loss") != "true":
        raise SystemExit(f"{dataset} graphvae_rg seed {seed}: motif_loss is {rg.get('motif_loss')!r}, expected 'true'")
    return sorted(k for k in rg if rg[k] != base[k])


def check_baseline_and_probe(out_root: Path, dataset: str) -> None:
    for seed in SEEDS:
        base = read_values(out_root / dataset / "graphvae" / f"seed_{seed}.yaml")
        check_v2_keys(base, dataset, f"{dataset} graphvae seed {seed}")
        check_resumable(base, f"{dataset} graphvae seed {seed}")
        for key, value in MOTIF_OFF.items():
            if base.get(key) != value:
                raise SystemExit(f"{dataset} graphvae seed {seed}: {key} is {base.get(key)!r}, expected {value!r}")
    probe = read_values(out_root / dataset / "probe" / "seed_0.yaml")
    check_v2_keys(probe, dataset, f"{dataset} probe")
    for key, value in PROBE_SETTINGS.items():
        if probe.get(key) != value:
            raise SystemExit(f"{dataset} probe: {key} is {probe.get(key)!r}, expected {value!r}")


def check_manifests() -> None:
    for dataset, digest in MANIFEST_SHA256.items():
        path = MANIFEST_ROOT / f"{dataset}.json"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"{path}: sha256 {actual} != {digest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only verify the existing output")
    ap.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--lambda_file", type=Path, default=None, help="default: <out_root>/lambda.json")
    args = ap.parse_args()
    out_root = args.out_root.resolve()
    lambda_file = args.lambda_file or out_root / "lambda.json"

    check_manifests()
    lambdas = load_lambdas(lambda_file)

    if not args.check:
        for dataset in DATASETS:
            arms = ["graphvae"] + (["graphvae_rg"] if lambdas else [])
            for seed in SEEDS:
                for arm in arms:
                    out = out_root / dataset / arm / f"seed_{seed}.yaml"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    text = make_config(dataset, seed, arm, lambdas[dataset] if lambdas else None)
                    out.write_bytes(text.encode())  # LF line endings on every platform
            probe = out_root / dataset / "probe" / "seed_0.yaml"
            probe.parent.mkdir(parents=True, exist_ok=True)
            probe.write_bytes(make_config(dataset, 0, "probe", None).encode())

    for dataset in DATASETS:
        check_baseline_and_probe(out_root, dataset)
    if lambdas is None:
        existing = sorted(str(p.relative_to(out_root)) for p in out_root.glob("*/graphvae_rg/*.yaml"))
        if existing:
            raise SystemExit(
                f"{lambda_file} does not exist, but {len(existing)} rule-arm configs do (e.g. {existing[0]}); "
                "pass the lambda file they were generated with (--lambda_file) so they can be checked."
            )
        print(f"Baselines, probes and manifests verified. Rule arms pending: {lambda_file} does not exist "
              "(run the probes, write it, then run this script again).")
        return

    failures = []
    for dataset in DATASETS:
        for seed in SEEDS:
            diff = check_pair(out_root, dataset, seed)
            rg = read_values(out_root / dataset / "graphvae_rg" / f"seed_{seed}.yaml")
            expected = repr(lambdas[dataset])
            if rg.get("alpha_motif_loss") != expected or rg.get("alpha_syntactic_literal_motif_loss") != expected:
                failures.append((dataset, seed, "lambda differs from the lambda file"))
            status = "OK" if set(diff) <= ALLOWED_DIFF else "UNEXPECTED"
            if status == "UNEXPECTED":
                failures.append((dataset, seed, diff))
            print(f"{status:10s} {dataset:16s} seed {seed}: differs in {diff} (lambda {lambdas[dataset]})")
    if failures:
        print(f"\nFAILED: {failures}", file=sys.stderr)
        raise SystemExit(1)
    print(f"\nAll {len(DATASETS) * len(SEEDS)} pairs differ only in {sorted(ALLOWED_DIFF)}; manifests verified.")


if __name__ == "__main__":
    main()
