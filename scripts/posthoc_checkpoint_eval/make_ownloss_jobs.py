"""Write one sbatch per run for the post-hoc own-loss checkpoint comparison (no training).

Each job re-runs the source run's own command (from its reproducibility.json) with a NEW
graph_save_path under $M/ownloss/ and --score_checkpoints_from <source run>; main.py then scores
the periodic weights on the validation graphs and evaluates the chosen models (code:
run_code_ownloss = GraphVAE-REQ 3248f61 content + jobs/ownloss_score.patch; the runs of
2027-01-02 used its v3, and its final v4 is the commit that added this script). The source folders
are only read. Usage: python -I make_ownloss_jobs.py  -> jobs/ownloss/*.sbatch, jobs/ownloss/list.txt
"""
import json
import shlex
from pathlib import Path

M = Path("/home/mirzaei/MATCHED_V2_20261228")
OUT = M / "jobs" / "ownloss"
EVAL_A = "own_loss,final_epoch,best_validation_mmd"
EVAL_B = "final_epoch,best_validation_mmd"

SOURCES = []  # (tag, source run dir, score_evaluate)
for D in ("PTC", "PROTEINS", "IMDB_HETERO"):
    for arm in ("graphvae", "graphvae_rg"):
        for k in range(3):
            SOURCES.append((f"{D}_{arm}_s{k}", M / "runs" / D / arm / f"seed_{k}", EVAL_A))
for arm in ("graphvae_rg_oldsigma_v2count_correct_reparam", "graphvae_legacy_reparam", "graphvae_rg_legacy_reparam"):
    for k in range(3):
        SOURCES.append((f"GRIDdiag_{arm}_s{k}", M / "runs_diag" / "GRID" / arm / f"seed_{k}", EVAL_A))
for D in ("GRID", "TRIANGULAR_GRID", "LOBSTER"):
    for arm in ("graphvae", "graphvae_rg"):
        for k in range(3):
            SOURCES.append((f"{D}_{arm}_s{k}", M / "runs" / D / arm / f"seed_{k}", EVAL_B))
# Check of the base part only (lagged sigma: no rule term, no evaluation).
SOURCES.append(("CHECK_GRIDdiag_graphvae_rg_lagged_centered_sigma_s0",
                M / "runs_diag" / "GRID" / "graphvae_rg_lagged_centered_sigma" / "seed_0", ""))

TEMPLATE = """#!/usr/bin/env bash
#SBATCH --job-name=own_{tag}
#SBATCH --account=cs-schulte
#SBATCH --partition=cs-gpu-research
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=cs-venus-09,cs-venus-20
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=0-08:00:00
#SBATCH --requeue
#SBATCH --output={M}/logs/%x_%j.out
# Post-hoc own-loss checkpoint comparison, no training. Source (read only): {src}
set -uo pipefail
W={M}
PY=/home/mirzaei/miniconda3/envs/micro_env/bin/python
export PYTHONPATH=/project/cs-schulte-lab/ali/RETRAIN/data/vendor/python PYTHONUNBUFFERED=1
cd $W/run_code_ownloss
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date -Is) commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l) patch=$(sha256sum $W/jobs/ownloss_score.patch | cut -c1-12) diff=$(git diff HEAD --binary | sha256sum | cut -c1-12) restart=${{SLURM_RESTART_COUNT:-0}}"
"$PY" {cmd}
echo "exit=$? end=$(date -Is)"
"""

OUT.mkdir(parents=True, exist_ok=True)
lines = []
for tag, src, evaluate in SOURCES:
    repro = json.loads((src / "reproducibility.json").read_text())
    argv = shlex.split(repro["command"])
    if argv[0] != "main.py":
        raise SystemExit(f"{src}: unexpected command {repro['command']!r}")
    kept, skip = [], False
    for i, tok in enumerate(argv):
        if skip:
            skip = False
            continue
        if tok in ("--graph_save_path", "--run_label", "--keep_best_validation_base_loss", "--log_grad_norm"):
            skip = True
            continue
        kept.append(tok)
    rel = src.relative_to(M)
    new = kept + [
        "--keep_best_validation_base_loss", "true",
        "--graph_save_path", str(M / "ownloss" / rel),
        "--run_label", f"ownloss-{tag.lower().replace('_', '-')}",
        "--score_checkpoints_from", str(src),
        "--score_evaluate", evaluate if evaluate else "''",
    ]
    cmd = " ".join(shlex.quote(t) if t != "''" else t for t in new)
    (OUT / f"{tag}.sbatch").write_text(TEMPLATE.format(tag=tag, M=M, src=src, cmd=cmd))
    lines.append(f"{tag}\t{src}\t{cmd}")
(OUT / "list.txt").write_text("\n".join(lines) + "\n")
print(f"{len(lines)} job scripts in {OUT}")
for line in lines[:3] + lines[-2:]:
    print(line)
