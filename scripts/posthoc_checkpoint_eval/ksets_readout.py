"""Read-out of the K-set evaluation (read-only): GraphVAE vs GraphVAE+RG, 5 generated sets per checkpoint.

For every run and checkpoint (best_validation_mmd, final_epoch) it reads the 5 post-hoc sets
$M/ownloss/<run>/eval_<name>/ and eval_<name>/rep_{1..4}/ (random-GIN F1-PR with structural
features = third_party_eval_metrics; Table-2 MMDs = final_table2_metrics), checks the set counts
and the generation seeds, and averages each metric over the 5 sets. Per dataset and arm: mean +- SD
over the 3 training seeds of the per-run means, the mean within-run SD over the sets, and Welch t
(RG vs plain) on the per-run means. A run with fewer than 5 valid sets is reported, not averaged.
Writes a CSV next to this script. Run on Solar: python -I ksets_readout.py
"""
import csv
import json
import math
from pathlib import Path

M = Path("/home/mirzaei/MATCHED_V2_20261228")
K = 5
BASE_SEED = 20270102
CKPTS = ("best_validation_mmd", "final_epoch")
MMD_KEYS = ("degree", "clustering", "orbit", "spectral")
PAIRS = [(D, f"runs/{D}/graphvae", f"runs/{D}/graphvae_rg")
         for D in ("GRID", "TRIANGULAR_GRID", "LOBSTER", "PTC", "PROTEINS", "IMDB_HETERO")]
PAIRS.append(("GRID (G, calibrated sigma)", "runs/GRID/graphvae",
              "runs_diag/GRID/graphvae_rg_oldsigma_v2count_correct_reparam"))


def mean(v):
    return sum(v) / len(v)


def sd(v):
    return math.sqrt(sum((x - mean(v)) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    va, vb = sd(a) ** 2 / len(a), sd(b) ** 2 / len(b)
    if va + vb == 0:
        return float("nan"), float("nan")
    t = (mean(b) - mean(a)) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / ((va ** 2 / (len(a) - 1) if va else 0) + (vb ** 2 / (len(b) - 1) if vb else 0)) \
        if (va or vb) else float("nan")
    return t, df


def one_set(folder, expected_seed):
    t3p, t2p, mk = folder / "final_table3_metrics.json", folder / "final_table2_metrics.json", \
        folder / "posthoc_eval_done.json"
    if not (t3p.exists() and mk.exists()):
        return None, "missing"
    marker = json.load(open(mk))
    if marker.get("generation_seed", BASE_SEED) != expected_seed:
        return None, f"seed {marker.get('generation_seed')} != {expected_seed}"
    tp = json.load(open(t3p))["third_party_eval_metrics"]
    if tp.get("num_generated_graphs") != tp.get("num_reference_graphs"):
        return None, f"counts {tp.get('num_generated_graphs')}/{tp.get('num_reference_graphs')}"
    t2 = json.load(open(t2p)).get("metrics", {}) if t2p.exists() else {}
    out = {"f1": tp["metrics"]["f1_pr"]["mean"], "n": tp.get("num_generated_graphs")}
    out.update({k: t2.get(k) for k in MMD_KEYS})
    return out, "ok"


def run_sets(rel, ckpt):
    base = M / "ownloss" / rel / f"eval_{ckpt}"
    sets, problems = [], []
    for r in range(K):
        s, status = one_set(base if r == 0 else base / f"rep_{r}", BASE_SEED + 1000 * r)
        if s is None:
            problems.append(f"set {r}: {status}")
        else:
            sets.append(s)
    return sets, problems


rows_csv = []
print(f"# K-set evaluation, {K} generated sets per checkpoint; F1 = random-GIN F1-PR (structural features)")
for ckpt in CKPTS:
    print(f"\n## checkpoint: {ckpt}")
    print("dataset | plain F1 mean ± sd (seeds) | RG F1 mean ± sd (seeds) | diff | Welch t (df) | "
          "within-run set SD plain / RG | degree MMD plain / RG")
    for D, rel_a, rel_b in PAIRS:
        res = {}
        for arm, rel in (("plain", rel_a), ("rg", rel_b)):
            run_means, within, degs, issues = [], [], [], []
            for k in range(3):
                sets, problems = run_sets(f"{rel}/seed_{k}", ckpt)
                if len(sets) == K:
                    f1s = [s["f1"] for s in sets]
                    run_means.append(mean(f1s))
                    within.append(sd(f1s))
                    degs.append(mean([s["degree"] for s in sets if s["degree"] is not None]))
                    rows_csv.append({"dataset": D, "arm": arm, "run": f"{rel}/seed_{k}", "checkpoint": ckpt,
                                     "f1_mean": mean(f1s), "f1_sd_sets": sd(f1s),
                                     "f1_sets": " ".join(f"{x:.4f}" for x in f1s),
                                     **{f"{m}_mean": mean([s[m] for s in sets if s[m] is not None])
                                        for m in MMD_KEYS}})
                else:
                    issues.append(f"seed {k}: {len(sets)}/{K} sets ({'; '.join(problems)})")
            res[arm] = (run_means, within, degs, issues)
        a, b = res["plain"], res["rg"]
        t, df = welch(a[0], b[0])
        fmt = lambda v: f"{mean(v):.3f} ± {sd(v):.3f} ({', '.join(f'{x:.3f}' for x in v)})" if v else "-"
        print(f"{D} | {fmt(a[0])} | {fmt(b[0])} | "
              f"{(mean(b[0]) - mean(a[0])):+.3f} | {t:.2f} ({df:.1f}) | "
              f"{(mean(a[1]) if a[1] else float('nan')):.3f} / {(mean(b[1]) if b[1] else float('nan')):.3f} | "
              f"{(mean(a[2]) if a[2] else float('nan')):.4f} / {(mean(b[2]) if b[2] else float('nan')):.4f}"
              if a[0] and b[0] else f"{D} | {fmt(a[0])} | {fmt(b[0])} | incomplete")
        for arm in ("plain", "rg"):
            for issue in res[arm][3]:
                print(f"   {arm} {issue}")

out = Path(__file__).resolve().parent / "ksets_results_20270102.csv"
if rows_csv:
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    print(f"\nper-run CSV: {out} ({len(rows_csv)} rows)")
