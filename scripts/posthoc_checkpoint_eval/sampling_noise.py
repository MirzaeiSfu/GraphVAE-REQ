"""Per-set sampling noise of GraphVAE F1-PR from two independent generated sets of the same saved model.

Set A = the run's stored final evaluation of best_validation_mmd_model; set B = the post-hoc
re-evaluation of the same file (eval_best_validation_mmd, generation seed 20270102). Same model,
same reference, same GIN seeds 0-9, so var(B - A) = 2 * sigma_set^2. Compared with the SD of F1
across the three training seeds (set A). Read-only. python -I sampling_noise.py
"""
import json
import math
from pathlib import Path

M = Path("/home/mirzaei/MATCHED_V2_20261228")
ARMS = [("PTC", "runs", "graphvae"), ("PTC", "runs", "graphvae_rg"),
        ("PROTEINS", "runs", "graphvae"), ("PROTEINS", "runs", "graphvae_rg"),
        ("IMDB_HETERO", "runs", "graphvae"), ("IMDB_HETERO", "runs", "graphvae_rg"),
        ("GRID", "runs", "graphvae"), ("GRID", "runs", "graphvae_rg"),
        ("TRIANGULAR_GRID", "runs", "graphvae"), ("TRIANGULAR_GRID", "runs", "graphvae_rg"),
        ("LOBSTER", "runs", "graphvae"), ("LOBSTER", "runs", "graphvae_rg"),
        ("GRID", "runs_diag/GRID", "graphvae_rg_oldsigma_v2count_correct_reparam")]


def f1(folder):
    p = folder / "final_table3_metrics.json"
    if not p.exists():
        return None
    t = json.load(open(p))["third_party_eval_metrics"]
    return t["metrics"]["f1_pr"]["mean"], t.get("num_generated_graphs"), t.get("num_reference_graphs")


def sd(v):
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")


per_dataset = {}
print("dataset arm: seedwise (stored, recheck) | sd across seeds (stored) | counts")
for D, root, arm in ARMS:
    base = M / root if root != "runs" else M / "runs" / D
    rows, diffs, stored = [], [], []
    for k in range(3):
        src = (M / root / arm / f"seed_{k}") if root != "runs" else (M / "runs" / D / arm / f"seed_{k}")
        rel = src.relative_to(M)
        a, b = f1(src), f1(M / "ownloss" / rel / "eval_best_validation_mmd")
        if a:
            stored.append(a[0])
        if a and b:
            diffs.append(b[0] - a[0])
            rows.append((round(a[0], 3), round(b[0], 3), a[1], a[2], b[1], b[2]))
    per_dataset.setdefault(D, []).extend(diffs)
    print(f"{D} {arm}: {[(r[0], r[1]) for r in rows]} | seed sd {sd(stored):.3f} | counts {[r[2:] for r in rows]}")

print("\nper-set sampling SD of F1 (pooled over the arms of a dataset): sigma = RMS(diff)/sqrt(2)")
for D, d in per_dataset.items():
    if d:
        rms = math.sqrt(sum(x * x for x in d) / len(d))
        print(f"{D}: n_pairs={len(d)} sigma_one_set={rms / math.sqrt(2):.3f} -> with 5 sets {rms / math.sqrt(2) / math.sqrt(5):.3f}")
