"""Write one sbatch per GraphVAE run for the K-set evaluation (5 generated sets per checkpoint; no training).

Each job re-runs the source run's own command (from its reproducibility.json) in the post-hoc mode of
main.py with --score_evaluate final_epoch,best_validation_mmd --eval_repeats 5, into the same folder
$M/ownloss/<source rel>/ as the own-loss comparison (the cached own-loss scores and the already finished
first set are reused). The source folders are only read. Code as run on 2027-01-02: run_code_ownloss =
GraphVAE-REQ 3248f61 content + jobs/ownloss_score_v4.patch, identical to the commit that added this script.
Usage (on Solar): python -I make_ksets_jobs.py -> jobs/ksets/*.sbatch, jobs/ksets/list.txt
"""
import json
import shlex
from pathlib import Path

M = Path("/home/mirzaei/MATCHED_V2_20261228")
OUT = M / "jobs" / "ksets"
PATCH = "jobs/ownloss_score_v4.patch"
K = 5

SOURCES = []  # (tag, source run dir)
for D in ("GRID", "TRIANGULAR_GRID", "LOBSTER", "PTC", "PROTEINS", "IMDB_HETERO"):
    for arm in ("graphvae", "graphvae_rg"):
        for k in range(3):
            SOURCES.append((f"{D}_{arm}_s{k}", M / "runs" / D / arm / f"seed_{k}"))
for k in range(3):
    SOURCES.append((f"GRID_G_s{k}", M / "runs_diag" / "GRID" / "graphvae_rg_oldsigma_v2count_correct_reparam" / f"seed_{k}"))

TEMPLATE = """#!/usr/bin/env bash
#SBATCH --job-name=ks_{tag}
#SBATCH --account=cs-schulte
#SBATCH --partition=cs-gpu-research
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=cs-venus-09,cs-venus-20
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=0-08:00:00
#SBATCH --requeue
#SBATCH --output={M}/logs/%x_%j.out
# K-set evaluation ({K} generated sets) of the MMD-best and final-epoch models, no training. Source (read only): {src}
set -uo pipefail
W={M}
PY=/home/mirzaei/miniconda3/envs/micro_env/bin/python
export PYTHONPATH=/project/cs-schulte-lab/ali/RETRAIN/data/vendor/python PYTHONUNBUFFERED=1
cd $W/run_code_ownloss
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date -Is) commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l) patch=$(sha256sum $W/{patch} | cut -c1-12) diff=$(git diff HEAD --binary | sha256sum | cut -c1-12) restart=${{SLURM_RESTART_COUNT:-0}}"
"$PY" {cmd}
echo "exit=$? end=$(date -Is)"
"""

OUT.mkdir(parents=True, exist_ok=True)
lines = []
for tag, src in SOURCES:
    argv = shlex.split(json.loads((src / "reproducibility.json").read_text())["command"])
    if argv[0] != "main.py":
        raise SystemExit(f"{src}: unexpected command")
    kept, skip = [], False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok in ("--graph_save_path", "--run_label", "--keep_best_validation_base_loss", "--log_grad_norm"):
            skip = True
            continue
        kept.append(tok)
    new = kept + [
        "--keep_best_validation_base_loss", "true",
        "--graph_save_path", str(M / "ownloss" / src.relative_to(M)),
        "--run_label", f"ksets-{tag.lower().replace('_', '-')}",
        "--score_checkpoints_from", str(src),
        "--score_evaluate", "final_epoch,best_validation_mmd",
        "--eval_repeats", str(K),
    ]
    cmd = " ".join(shlex.quote(t) for t in new)
    (OUT / f"{tag}.sbatch").write_text(TEMPLATE.format(tag=tag, M=M, K=K, src=src, patch=PATCH, cmd=cmd))
    lines.append(f"{tag}\t{src}\t{cmd}")
(OUT / "list.txt").write_text("\n".join(lines) + "\n")
print(f"{len(lines)} job scripts in {OUT}")
print(lines[0])
print(lines[-1])
