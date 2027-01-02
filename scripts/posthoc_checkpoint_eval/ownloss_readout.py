"""Read-out of the post-hoc own-loss checkpoint comparison (read-only).

For every job folder $M/ownloss/<source rel>/seed_k: the own-loss selection (own_loss_scores.json),
the post-hoc evaluations eval_{own_loss,final_epoch,best_validation_mmd}/ (random-GIN F1-PR with
structural features, Table 2 MMDs, sample statistics), the stored MMD-checkpoint F1 of the source
run, and three checks: effective arguments vs the source run, fixed sigma file vs the source run,
and (CHECK job) the scored base loss vs the logged online [val-base-loss] values.
Run on Solar: python -I ownloss_readout.py
"""
import hashlib
import json
import re
from pathlib import Path

import networkx as nx
import numpy as np

M = Path("/home/mirzaei/MATCHED_V2_20261228")
O = M / "ownloss"
# grad_clip_norm and eval_repeats did not exist when the source runs were made (defaults: no clipping, 1 set).
EXPECTED_ARG_DIFF = {"graph_save_path", "run_label", "keep_best_validation_base_loss", "score_checkpoints_from",
                     "score_draws", "score_seed", "score_evaluate", "checkpoint_interval_epochs", "log_grad_norm",
                     "grad_clip_norm", "eval_repeats"}
GROUPS = []
for D in ("PTC", "PROTEINS", "IMDB_HETERO"):
    for arm in ("graphvae", "graphvae_rg"):
        GROUPS.append((f"{D} {arm}", f"runs/{D}/{arm}"))
for arm, label in (("graphvae_legacy_reparam", "GRID legacy-reparam graphvae (B)"),
                   ("graphvae_rg_legacy_reparam", "GRID legacy-reparam graphvae_rg"),
                   ("graphvae_rg_oldsigma_v2count_correct_reparam", "GRID G (calibrated sigma)")):
    GROUPS.append((label, f"runs_diag/GRID/{arm}"))
for D in ("GRID", "TRIANGULAR_GRID", "LOBSTER"):
    for arm in ("graphvae", "graphvae_rg"):
        GROUPS.append((f"{D} {arm} (v2, no periodic files)", f"runs/{D}/{arm}"))


def sample_stats(npy):
    if not npy.exists():
        return {}
    gs = [nx.from_numpy_array(np.asarray(a, dtype=float)) for a in np.load(npy, allow_pickle=True)]
    n = np.array([g.number_of_nodes() for g in gs], float)
    e = np.array([g.number_of_edges() for g in gs], float)
    tri = np.array([sum(nx.triangles(g).values()) // 3 for g in gs], float)
    grid = sum(1 for g, t in zip(gs, tri) if t == 0 and max(dict(g.degree()).values()) <= 4)
    return {"meandeg": float((2 * e / n).mean()), "tri": float(tri.mean()), "gridlike": grid, "n": len(gs)}


def metrics(folder):
    t3p = folder / "final_table3_metrics.json"
    if not t3p.exists():
        return None
    t3 = json.load(open(t3p))
    t2 = json.load(open(folder / "final_table2_metrics.json")).get("metrics", {}) \
        if (folder / "final_table2_metrics.json").exists() else {}
    f1 = t3["third_party_eval_metrics"]["metrics"]["f1_pr"]["mean"]
    out = {"f1": f1, "deg": t2.get("degree"), "clus": t2.get("clustering"), "orbit": t2.get("orbit")}
    out.update(sample_stats(folder / "Single_comp_generatedGraphs_adj_final_eval.npy"))
    return out


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else None


def fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


print("# per run")
summary = {}
checks = []
for label, rel in GROUPS:
    for k in range(3):
        job = O / rel / f"seed_{k}"
        src = M / rel / f"seed_{k}"
        if not job.exists():
            print(f"{label} s{k}: not started")
            continue
        row = {"sel_epoch": None}
        sc = job / "own_loss_scores.json"
        if sc.exists():
            s = json.load(open(sc))
            sel = s["selection"].get("own_loss")
            if sel:
                row["sel_epoch"] = sel["epoch"]
                row["margin"] = sel["margin_to_runner_up"]
                row["sd"] = sel["score_sd"]
            bsel = s["selection"].get("base_loss")
            row["base_epoch"] = bsel["epoch"] if bsel else None
        for name in ("own_loss", "final_epoch", "best_validation_mmd"):
            row[name] = metrics(job / f"eval_{name}")
        row["stored_mmd"] = metrics(src)
        summary.setdefault(label, []).append(row)
        # checks: effective args vs source, fixed sigma file
        rj, rs = job / "reproducibility.json", src / "reproducibility.json"
        if rj.exists() and rs.exists():
            a, b = json.load(open(rs))["args"], json.load(open(rj))["args"]
            diff = sorted(key for key in set(a) | set(b) if a.get(key, "<absent>") != b.get(key, "<absent>"))
            unexpected = [key for key in diff if key not in EXPECTED_ARG_DIFF]
            checks.append(f"{label} s{k}: args differ in {diff}; UNEXPECTED {unexpected or 'none'}")
        fs_new, fs_src = job / "motif_fixed_sigma.json", src / "motif_fixed_sigma.json"
        if fs_src.exists() or fs_new.exists():
            checks.append(f"{label} s{k}: motif_fixed_sigma.json source {sha(fs_src)} new {sha(fs_new)} "
                          f"{'EQUAL' if sha(fs_src) == sha(fs_new) else 'DIFFERENT'}")
        own, fin, mmd, st = row["own_loss"], row["final_epoch"], row["best_validation_mmd"], row["stored_mmd"]
        print(f"{label} s{k}: own-loss epoch {row['sel_epoch']} (base-part epoch {row.get('base_epoch')}, margin "
              f"{fmt(row.get('margin'), 4)}, draw sd {fmt(row.get('sd'), 4)}) | F1 own {fmt(own and own['f1'])} "
              f"final {fmt(fin and fin['f1'])} mmd-recheck {fmt(mmd and mmd['f1'])} mmd-stored {fmt(st and st['f1'])} "
              f"| meandeg own {fmt(own and own.get('meandeg'), 2)} final {fmt(fin and fin.get('meandeg'), 2)}")

print("\n# summary (mean over finished seeds)")
print("group\tn\tsel_epochs\tF1_own\tF1_final\tF1_mmd_recheck\tF1_mmd_stored\tdeg_own\tdeg_final\tdeg_mmd")
for label, rows in summary.items():
    def m(key, field="f1"):
        vals = [r[key][field] for r in rows if r.get(key) and r[key].get(field) is not None]
        return (f"{np.mean(vals):.3f}" + (f" ({', '.join(f'{v:.3f}' for v in vals)})" if field == "f1" else "")) \
            if vals else "-"
    print(f"{label}\t{len(rows)}\t{[r['sel_epoch'] for r in rows]}\t{m('own_loss')}\t{m('final_epoch')}\t"
          f"{m('best_validation_mmd')}\t{m('stored_mmd')}\t{m('own_loss', 'deg')}\t{m('final_epoch', 'deg')}\t"
          f"{m('best_validation_mmd', 'deg')}")

print("\n# checks")
for line in checks:
    print(line)

# CHECK job: scored base part vs the online selector's logged values at the same epochs
chk = O / "runs_diag/GRID/graphvae_rg_lagged_centered_sigma/seed_0/own_loss_scores.json"
src_log = M / "runs_diag/GRID/graphvae_rg_lagged_centered_sigma/seed_0/train.log"
if chk.exists():
    s = json.load(open(chk))
    logged = {}
    for line in open(src_log, errors="replace"):
        mt = re.search(r"\[val-base-loss\] epoch=(\d+) .*? base=([0-9.eE+-]+)", line)
        if mt:
            logged[int(mt.group(1))] = float(mt.group(2))
    print("\n# CHECK lagged L-c seed 0: scored base (mean of draws, sd) vs logged online single-draw value")
    pairs = []
    for r in s["records"]:
        lv = logged.get(r["epoch"])
        pairs.append((r["mean"]["base"], lv))
        print(f"epoch {r['epoch']}: scored {r['mean']['base']:.4f} (sd {r['sd']['base']:.4f}) logged {fmt(lv, 4)}")
    good = [(a, b) for a, b in pairs if b is not None]
    if len(good) > 2:
        print("corr", float(np.corrcoef([a for a, _ in good], [b for _, b in good])[0, 1]),
              "scored argmin epoch", min(s["records"], key=lambda r: r["mean"]["base"])["epoch"],
              "online best epoch", json.load(open(src_log.parent / "best_validation_base_loss.json"))["epoch_1_based"])
