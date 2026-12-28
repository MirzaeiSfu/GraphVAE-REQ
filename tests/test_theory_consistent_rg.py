"""Tests for the theory-consistent rule-loss options.

--motif_self_loops, --motif_exclude_diagonal, --motif_sigma_mode fixed,
--motif_selection_manifest, the pos_weight guard, and the matched v2 configs.

The ``slow`` tests need real rule caches. They read a JSON file named by the
environment variable GVR_THEORY_CASES:

    [{"name": "PTC", "manifest": ".../motif_selection_manifest.json",
      "motif_cache_dir": ".../motif_cache", "dataset_cache": ".../PTC_split-...pkl",
      "directed": true}, ...]

and are skipped without it. ``dataset_cache`` (the dataset pickle written by
main.py) is needed only by the Proposition 2 enumeration.
"""

import hashlib
import itertools
import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from data import DataWrapper, ReconstructedDataWrapper
from loss_weight_utils import require_pos_weight_at_least_one
from motif_counting import motif_loss_utils as U
from motif_counting.motif_objective import (
    MotifGroupObjective,
    build_motif_group_objectives,
    calibrate_group_fixed_sigmas,
    compute_grouped_motif_loss,
    restrict_to_nonzero_weight_motif_groups,
)
from motif_counting.motif_representations import exclude_square_diagonal
from motif_counting.motif_selection_manifest import (
    apply_motif_selection_manifest,
    build_motif_selection_manifest,
    load_motif_selection_manifest,
    manifest_group_signature,
    manifest_selection_signature,
)

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "configs" / "matched_ablation_v2"


def _square_and_column_mask(num_square, num_column, n):
    square = torch.ones(num_square, n, n, dtype=torch.bool)
    column = torch.zeros(num_column, n, n, dtype=torch.bool)
    column[:, :, 0] = True
    return torch.cat([square, column])


# ---------------------------------------------------------------------------
# 1. exclude_square_diagonal
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_exclude_square_diagonal_drops_only_square_diagonals():
    n = 4
    row = torch.zeros(1, n, n, dtype=torch.bool)
    row[:, 0, :] = True
    scalar = torch.zeros(1, n, n, dtype=torch.bool)
    scalar[:, 0, 0] = True
    mask = torch.cat([_square_and_column_mask(2, 1, n), row, scalar])
    before = mask.clone()
    out = exclude_square_diagonal(mask)
    assert torch.equal(mask, before)  # the input is not modified
    off_diagonal = ~torch.eye(n, dtype=torch.bool)
    assert torch.equal(out[0], off_diagonal) and torch.equal(out[1], off_diagonal)
    assert torch.equal(out[2:], mask[2:])  # N x 1, 1 x N and 1 x 1 keep their mask
    with pytest.raises(ValueError):
        exclude_square_diagonal(torch.ones(1, 1, 1, dtype=torch.bool))


# ---------------------------------------------------------------------------
# 2. DataWrapper(self_loops=...)
# ---------------------------------------------------------------------------
def _merged(n_max=5):
    rng = np.random.default_rng(0)
    adjs = []
    for n in (3, 5):
        a = np.triu((rng.random((n, n)) < 0.5).astype(np.float32), 1)
        a = a + a.T + np.eye(n, dtype=np.float32)  # A + I, as stored for the base loss
        adjs.append(sp.csr_matrix(a))
    edge = [np.stack([adj.toarray(), 1.0 - adj.toarray()]) for adj in adjs]
    return {
        "processed_adjs": adjs,
        "processed_Xs": [np.ones((adj.shape[0], 1), dtype=np.float32) for adj in adjs],
        "processed_node_onehot": [None, None],
        "processed_edge_onehot": edge,
        "max_num_nodes": n_max,
        "num_nodes": [3, 5],
    }


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available(), reason="DataWrapper pins memory (needs CUDA)")
def test_data_wrapper_self_loops():
    merged = _merged()
    kwargs = dict(device="cpu")
    legacy = DataWrapper(merged, ["edges"], **kwargs)
    default = DataWrapper(merged, ["edges"], self_loops=True, **kwargs)
    zero = DataWrapper(merged, ["edges"], self_loops=False, **kwargs)
    eye = torch.eye(5)
    # default: bytewise the old behaviour (the stored A + I, zero-padded to N_max)
    stacked = torch.zeros(2, 5, 5)
    for g, adj in enumerate(merged["processed_adjs"]):
        n = adj.shape[0]
        stacked[g, :n, :n] = torch.tensor(adj.toarray())
    assert torch.equal(legacy.all_adj["edges"], stacked)
    assert torch.equal(legacy.all_adj["edges"], default.all_adj["edges"])
    assert torch.equal(legacy.all_adj["edges"][1].diagonal(), torch.ones(5))
    # self_loops=False: zero diagonal, the off-diagonal entries unchanged, edge attributes too
    assert torch.all(zero.all_adj["edges"].diagonal(dim1=1, dim2=2) == 0)
    assert torch.equal(zero.all_adj["edges"] * (1 - eye), legacy.all_adj["edges"] * (1 - eye))
    for edge_zero, edge_legacy in zip(zero.all_edge, legacy.all_edge):
        assert torch.all(edge_zero.diagonal(dim1=2, dim2=3) == 0)
        assert torch.equal(edge_zero * (1 - eye), edge_legacy * (1 - eye))
    # the padded-node block still applies on top
    padded = DataWrapper(merged, ["edges"], node_counts=merged["num_nodes"], self_loops=False, **kwargs)
    adj = padded.all_adj["edges"]
    assert torch.all(adj[0, 3:, :] == 0) and torch.all(adj[0, :, 3:] == 0)
    assert torch.all(adj.diagonal(dim1=1, dim2=2) == 0)
    assert torch.equal(adj[1], zero.all_adj["edges"][1])


# ---------------------------------------------------------------------------
# 3. ReconstructedDataWrapper(self_loops=...)
# ---------------------------------------------------------------------------
def _recon(logits, self_loops="omit", edge_logits=None, node_counts=None):
    B, N, _ = logits.shape
    kwargs = dict(
        reconstructed_adj=logits,
        node_feat_logits=torch.zeros(B, N, 2),
        edge_feat_logits=edge_logits,
        relation_keys=["edges"],
        node_onehot_info=None,
        feature_onehot_mapping={},
        device="cpu",
        adj_is_logits=True,
        node_counts=node_counts,
    )
    if self_loops != "omit":
        kwargs["self_loops"] = self_loops
    return ReconstructedDataWrapper(**kwargs)


@pytest.mark.unit
def test_reconstructed_wrapper_self_loops():
    torch.manual_seed(0)
    logits = (torch.randn(2, 4, 4) * 3).requires_grad_()
    edge_logits = torch.randn(2, 3, 4, 4)
    eye = torch.eye(4)
    legacy = _recon(logits, edge_logits=edge_logits)
    default = _recon(logits, None, edge_logits=edge_logits)
    assert torch.equal(legacy.all_adj["edges"], torch.sigmoid(logits))  # the old view, including the diagonal
    assert torch.equal(legacy.all_adj["edges"], default.all_adj["edges"])
    assert torch.equal(legacy.all_edge[0], default.all_edge[0])

    zero = _recon(logits, False, edge_logits=edge_logits)
    adj = zero.all_adj["edges"]
    assert torch.all(adj.diagonal(dim1=1, dim2=2) == 0)
    assert torch.equal(adj * (1 - eye), torch.sigmoid(logits) * (1 - eye))
    assert torch.all(zero.all_edge[0].diagonal(dim1=2, dim2=3) == 0)
    assert torch.equal(zero.all_edge[0] * (1 - eye), legacy.all_edge[0] * (1 - eye))
    adj.sum().backward()
    assert torch.all(logits.grad.diagonal(dim1=1, dim2=2) == 0)  # the motif path never reads the diagonal
    s = torch.sigmoid(logits.detach())
    assert torch.allclose(logits.grad * (1 - eye), s * (1 - s) * (1 - eye))

    ones = _recon(logits.detach(), True)
    assert torch.all(ones.all_adj["edges"].diagonal(dim1=1, dim2=2) == 1)

    # with padded nodes: zero diagonal and zero padding
    padded = _recon(logits.detach(), False, node_counts=[2, 4])
    adj = padded.all_adj["edges"]
    assert torch.all(adj[0, 2:, :] == 0) and torch.all(adj.diagonal(dim1=1, dim2=2) == 0)


# ---------------------------------------------------------------------------
# 4. calibrate_group_fixed_sigmas
# ---------------------------------------------------------------------------
def _group(num_motifs, output_mode="full_matrix", loss_mode="calibrated_gaussian"):
    return MotifGroupObjective(
        name="non_literal",
        motif_mask=torch.ones(num_motifs, dtype=torch.bool),
        output_mode=output_mode,
        loss_mode=loss_mode,
        weight=0.1,
    )


@pytest.mark.unit
def test_fixed_sigma_is_the_training_spread():
    torch.manual_seed(0)
    G, n = 6, 4
    table = torch.rand(G, 4, n, n) * 5
    table[:, 2] = 3.0  # the same target on every graph: zero spread
    table[:, 3] = 1.0 + 1e-5 * torch.randn(G, n, n)  # tiny spread, below e^-6
    mask = exclude_square_diagonal(_square_and_column_mask(3, 1, n))
    groups, records = calibrate_group_fixed_sigmas(table, mask, [_group(4)])

    floor = math.exp(-6.0)
    data = table.double().numpy()
    for m, record in enumerate(records):
        values = data[:, m][:, mask[m].numpy()]  # (G, |I_m|)
        spread = math.sqrt(((values - values.mean(axis=0, keepdims=True)) ** 2).mean())
        assert record["index"] == m
        assert record["compared_entries"] == int(mask[m].sum())
        assert record["spread"] == pytest.approx(spread, rel=1e-12, abs=1e-15)
        assert record["sigma"] == pytest.approx(max(spread, floor), rel=1e-12)
        assert record["floored"] == (spread < floor)
    assert records[2]["zero_spread"] and records[2]["floored"]
    assert records[3]["floored"] and not records[3]["zero_spread"]
    assert not records[0]["floored"]
    expected_log = torch.tensor([math.log(r["sigma"]) for r in records], dtype=torch.float32)
    assert torch.equal(groups[0].fixed_log_sigma, expected_log)

    with pytest.raises(ValueError):
        calibrate_group_fixed_sigmas(table, mask, [_group(4, output_mode="total_count")])


# ---------------------------------------------------------------------------
# 5. compute_calibrated_gaussian_motif_statistic_loss(fixed_log_sigma=...)
# ---------------------------------------------------------------------------
def _legacy_statistic_loss(observed, predicted, mask, detach_sigma):
    """Oracle: commit 26110f4's calibrated Gaussian statistic loss (mean reduction), written out here.

    sigma_r = softclip_{-6}(log RMSE_r) = -6 + softplus(log RMSE_r + 6), RMSE over the batch and the
    valid entries; loss = mean_r [ SSE_r / (2 sigma_r^2 B |I_r|) + log sigma_r + log(2 pi) / 2 ].
    """
    B, M = observed.shape[:2]
    valid = mask.to(torch.bool)
    residual = torch.where(valid.unsqueeze(0), observed - predicted, torch.zeros((), dtype=observed.dtype))
    count = valid.reshape(M, -1).sum(dim=1).to(observed.dtype) * B
    sse = residual.pow(2).sum(dim=(0, 2, 3))
    rmse = (sse / count).clamp_min(1e-24).sqrt()
    log_sigma = -6.0 + torch.nn.functional.softplus(torch.log(rmse) + 6.0)
    if detach_sigma:
        log_sigma = log_sigma.detach()
    return (0.5 * sse / (torch.exp(2.0 * log_sigma) * count) + log_sigma + 0.5 * math.log(2 * math.pi)).mean()


def _batch(B=8, M=3, n=4, scale=0.5):
    torch.manual_seed(1)
    observed = torch.rand(B, M, n, n) * 3
    predicted = observed + scale * torch.randn(B, M, n, n)
    mask = exclude_square_diagonal(_square_and_column_mask(M - 1, 1, n))
    return observed, predicted, mask


@pytest.mark.unit
def test_fixed_sigma_loss_value_gradient_and_batch_independence():
    observed, predicted, mask = _batch()
    B, M = observed.shape[:2]

    # (a) with the batch's own calibrated sigma as the fixed sigma, the value is the legacy value
    residual = torch.where(mask.unsqueeze(0), observed - predicted, torch.zeros(()))
    count = mask.reshape(M, -1).sum(1).double() * B
    rmse = (residual.double().pow(2).sum(dim=(0, 2, 3)) / count).sqrt()
    batch_log_sigma = U._softclip_min(torch.log(rmse), -6.0).float()
    legacy = U.compute_calibrated_gaussian_motif_statistic_loss(observed, predicted, valid_mask=mask)
    fixed = U.compute_calibrated_gaussian_motif_statistic_loss(
        observed, predicted, valid_mask=mask, fixed_log_sigma=batch_log_sigma
    )
    assert torch.allclose(legacy, fixed, rtol=1e-5)

    # (b) gradient with a fixed sigma: -(T - T~) mask / (B |I_r| sigma_r^2 M)
    log_sigma = torch.tensor([-1.0, 0.5, -6.0])
    pred = predicted.clone().requires_grad_()
    loss = U.compute_calibrated_gaussian_motif_statistic_loss(
        observed, pred, valid_mask=mask, fixed_log_sigma=log_sigma
    )
    loss.backward()
    sigma2 = torch.exp(2 * log_sigma).view(1, M, 1, 1)
    entries = mask.reshape(M, -1).sum(1).view(1, M, 1, 1).float()
    expected = -(observed - predicted) * mask.unsqueeze(0) / (B * entries * sigma2 * M)
    assert torch.allclose(pred.grad, expected, rtol=1e-4, atol=1e-8)

    # (c) each graph's contribution is independent of its batch partners
    per_graph = torch.stack([
        U.compute_calibrated_gaussian_motif_statistic_loss(
            observed[b:b + 1], predicted[b:b + 1], valid_mask=mask, fixed_log_sigma=log_sigma
        )
        for b in range(B)
    ])
    batch_loss = U.compute_calibrated_gaussian_motif_statistic_loss(
        observed, predicted, valid_mask=mask, fixed_log_sigma=log_sigma
    )
    assert torch.allclose(batch_loss, per_graph.mean(), rtol=1e-5)

    # (d) defaults: value and gradient equal the 26110f4 formula, written out independently below
    for detach in (False, True):
        for kwargs in ({}, {"fixed_log_sigma": None}):
            p_new, p_ref = predicted.clone().requires_grad_(), predicted.clone().requires_grad_()
            new = U.compute_calibrated_gaussian_motif_statistic_loss(
                observed, p_new, valid_mask=mask, detach_sigma=detach, **kwargs
            )
            ref = _legacy_statistic_loss(observed, p_ref, mask, detach)
            new.backward()
            ref.backward()
            assert torch.allclose(new, ref, rtol=1e-6, atol=1e-7)
            assert torch.allclose(p_new.grad, p_ref.grad, rtol=1e-5, atol=1e-9)

    with pytest.raises(ValueError):
        U.compute_calibrated_gaussian_motif_statistic_loss(
            observed, predicted, valid_mask=mask, fixed_log_sigma=torch.zeros(M + 1)
        )


# ---------------------------------------------------------------------------
# 6. compute_grouped_motif_loss with a diagonal-excluded mask
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_grouped_loss_reduces_over_compared_entries_only():
    observed, _, _ = _batch()
    M, n = observed.shape[1], observed.shape[-1]
    full_mask = _square_and_column_mask(M - 1, 1, n)
    excluded = exclude_square_diagonal(full_mask)
    predicted = observed.clone()
    diagonal = torch.eye(n).view(1, 1, n, n)
    # differs from the target on the u = v entries of the N x N statistics only
    # (entry (0, 0) of the N x 1 statistic is a compared entry, not a result diagonal)
    predicted[:, : M - 1] = predicted[:, : M - 1] + 7.0 * diagonal
    log_sigma = torch.tensor([-1.0, 0.5, 0.0])
    group = MotifGroupObjective(
        name="non_literal",
        motif_mask=torch.ones(M, dtype=torch.bool),
        output_mode="full_matrix",
        loss_mode="calibrated_gaussian",
        weight=0.1,
        fixed_log_sigma=log_sigma,
    )
    result = compute_grouped_motif_loss(observed, predicted, excluded, [group])
    perfect = (log_sigma + 0.5 * math.log(2 * math.pi)).mean()
    assert torch.allclose(result.loss, perfect)
    assert torch.allclose(result.weighted_loss, 0.1 * perfect)
    with_diagonal = compute_grouped_motif_loss(observed, predicted, full_mask, [group])
    assert with_diagonal.loss > result.loss + 1.0

    # (10) defaults are inert: a group without a fixed sigma gives the 26110f4 value and gradient
    legacy_group = MotifGroupObjective(
        name="non_literal",
        motif_mask=torch.ones(M, dtype=torch.bool),
        output_mode="full_matrix",
        loss_mode="calibrated_gaussian",
        weight=0.1,
    )
    noisy = (observed + 0.3 * torch.randn_like(observed)).requires_grad_()
    noisy_ref = noisy.detach().clone().requires_grad_()
    grouped = compute_grouped_motif_loss(observed, noisy, full_mask, [legacy_group])
    reference = _legacy_statistic_loss(observed, noisy_ref, full_mask, detach_sigma=False)
    grouped.weighted_loss.backward()
    (0.1 * reference).backward()
    assert torch.allclose(grouped.loss, reference, rtol=1e-6, atol=1e-7)
    assert torch.allclose(noisy.grad, noisy_ref.grad, rtol=1e-5, atol=1e-9)


# ---------------------------------------------------------------------------
# 9. pos_weight guard
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_pos_weight_guard():
    def pos_weight(targets):  # main.py's pos_wight formula
        return torch.true_divide(sum(x.shape[-1] ** 2 for x in targets) - targets.sum(), targets.sum())

    sparse = torch.eye(6).repeat(3, 1, 1)  # A + I of an empty graph: 6 ones in 36
    assert require_pos_weight_at_least_one(pos_weight(sparse)) == pytest.approx(5.0)
    half = torch.zeros(2, 4, 4)
    half.view(2, -1)[:, :8] = 1.0  # exactly half ones: pos_weight 1
    assert require_pos_weight_at_least_one(pos_weight(half)) == pytest.approx(1.0)
    dense = torch.ones(2, 4, 4)
    dense[:, 0, 1] = 0.0  # more than half ones
    with pytest.raises(ValueError):
        require_pos_weight_at_least_one(pos_weight(dense), step=3)
    with pytest.raises(ValueError):
        require_pos_weight_at_least_one(float("nan"))


# ---------------------------------------------------------------------------
# Matched v2 configs
# ---------------------------------------------------------------------------
GENERATOR = REPO / "scripts" / "make_matched_ablation_v2_configs.py"


def _generator(*args, cwd=REPO):
    return subprocess.run([sys.executable, str(GENERATOR), *map(str, args)], cwd=cwd, capture_output=True, text=True)


@pytest.mark.unit
@pytest.mark.skipif(not V2_ROOT.is_dir(), reason="configs/matched_ablation_v2 not generated")
def test_v2_configs_in_the_repository_pass_the_check():
    # passes both while lambda.json is pending (baselines, probes, manifests) and once the rule arms exist
    result = _generator("--check")
    assert result.returncode == 0, result.stdout + result.stderr
    for line in (V2_ROOT / "manifests" / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((V2_ROOT / "manifests" / name).read_bytes()).hexdigest() == digest


@pytest.mark.unit
def test_v2_generator_pairs_and_lambda_validation(tmp_path):
    lambdas = {"GRID": 0.01, "TRIANGULAR_GRID": 0.02, "LOBSTER": 0.03, "PTC": 0.04, "PROTEINS": 0.05,
               "IMDB_HETERO": 0.06}
    lambda_file = tmp_path / "lambda.json"
    out = tmp_path / "v2"
    # pending state: baselines and probes only, and the check passes
    pending = _generator("--out_root", out, "--lambda_file", tmp_path / "absent.json")
    assert pending.returncode == 0, pending.stdout + pending.stderr
    assert not (out / "PTC" / "graphvae_rg").exists()
    # complete state: every pair differs only in the allowed keys, with the lambda of the file
    lambda_file.write_text(json.dumps(lambdas))
    complete = _generator("--out_root", out, "--lambda_file", lambda_file)
    assert complete.returncode == 0, complete.stdout + complete.stderr
    text = (out / "PTC" / "graphvae_rg" / "seed_1.yaml").read_bytes()
    assert b"\r\n" not in text and b"alpha_motif_loss: 0.04\n" in text
    # rule arms present but the lambda file missing: the check refuses instead of skipping them
    assert _generator("--check", "--out_root", out, "--lambda_file", tmp_path / "absent.json").returncode != 0
    # a rule arm whose rule loss is switched off fails the check
    rg_config = out / "GRID" / "graphvae_rg" / "seed_0.yaml"
    original = rg_config.read_bytes()
    rg_config.write_bytes(original.replace(b"motif_loss: true", b"motif_loss: false"))
    assert _generator("--check", "--out_root", out, "--lambda_file", lambda_file).returncode != 0
    rg_config.write_bytes(original)
    assert _generator("--check", "--out_root", out, "--lambda_file", lambda_file).returncode == 0
    # a pair that differs in another key fails the check
    config = out / "GRID" / "graphvae" / "seed_2.yaml"
    config.write_bytes(config.read_bytes().replace(b"lr: 0.0003", b"lr: 0.001"))
    tampered = _generator("--check", "--out_root", out, "--lambda_file", lambda_file)
    assert tampered.returncode != 0
    # nonfinite or nonpositive lambdas are rejected
    for bad in (float("nan"), float("inf"), 0.0, -1.0):
        lambda_file.write_text(json.dumps({**lambdas, "GRID": bad}))
        assert _generator("--out_root", tmp_path / "bad", "--lambda_file", lambda_file).returncode != 0


# ---------------------------------------------------------------------------
# Slow tests on real rule caches (GVR_THEORY_CASES)
# ---------------------------------------------------------------------------
def _cases():
    path = os.environ.get("GVR_THEORY_CASES")
    if not path:
        return []
    return json.loads(Path(path).read_text())


CASES = _cases()
needs_cases = pytest.mark.skipif(not CASES, reason="set GVR_THEORY_CASES to run on real rule caches")


def _counter_and_selection(case, device):
    from motif_counting.motif_counter import RelationalMotifCounter

    manifest = load_motif_selection_manifest(Path(case["manifest"]))
    args = SimpleNamespace(
        motif_cache_dir=str(case["motif_cache_dir"]),
        device=device,
        graph_type="homogeneous",
        rule_prune=bool(manifest["rule_prune"]),
        motif_cp_table_source=manifest["motif_cp_table_source"],
        use_syntactic_literal_rules=False,
        syntactic_literal_rule_mode="original",
        motif_prune_max_values_per_rule=None,
        motif_prune_score_threshold=0.0,
        motif_value_selection=None,
        rule_prune_score="original",
    )
    counter = RelationalMotifCounter(database_name=manifest["database_name"], args=args)
    replayed = apply_motif_selection_manifest(
        counter,
        manifest,
        database_name=manifest["database_name"],
        motif_cp_table_source=manifest["motif_cp_table_source"],
        rule_prune=bool(manifest["rule_prune"]),
    )
    # the groups of the matched configs (main.py): both motif alphas 0.1
    groups = build_motif_group_objectives(
        syntactic_literal_mask=counter.get_syntactic_literal_motif_mask(),
        non_literal_output_mode="full_matrix",
        non_literal_loss_mode="calibrated_gaussian",
        non_literal_weight=0.1,
        syntactic_literal_output_mode="full_matrix",
        syntactic_literal_loss_mode="calibrated_gaussian",
        syntactic_literal_weight=0.1,
    )
    groups, active_mask = restrict_to_nonzero_weight_motif_groups(groups)
    selection = counter.select_rule_values_from_motif_mask(active_mask)
    return manifest, counter, replayed, groups, selection


# 7. manifest replay
@pytest.mark.slow
@needs_cases
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_manifest_replay_restores_rows_in_order(case):
    manifest, counter, replayed, groups, selection = _counter_and_selection(case, "cpu")
    assert [(k, list(v)) for k, v in selection.items()] == [(k, list(v)) for k, v in replayed.items()]
    rebuilt = build_motif_selection_manifest(
        counter,
        selection,
        database_name=manifest["database_name"],
        motif_cp_table_source=manifest["motif_cp_table_source"],
        rule_prune=bool(manifest["rule_prune"]),
        full_combinations=int(manifest["full_combinations"]),
        pruned_combinations=int(manifest["pruned_combinations"]),
        active_groups=[
            {"name": g.name, "motif_count": g.num_motifs, "output_mode": g.output_mode,
             "loss_mode": g.loss_mode, "weight": g.weight, "edge_count_weight": g.edge_count_weight}
            for g in groups
        ],
    )
    assert manifest_selection_signature(rebuilt) == manifest_selection_signature(manifest)
    assert manifest_group_signature(rebuilt) == manifest_group_signature(manifest)
    assert rebuilt["active_combinations"] == manifest["active_combinations"]


# 8. Proposition 2 by exhaustive enumeration
def _chain_row(counter, selection):
    """The 2-hop chain row to check: (statistic index, its node labels or None).

    Prefers a labelled chain (one node attribute on each of nodes0, nodes1, nodes2,
    both links T) whose end labels differ, first those whose first two labels differ
    too; falls back to the relation-only chain with both links T (GRID,
    TRIANGULAR_GRID, LOBSTER have no labelled chains).
    """
    import re

    index, labelled, relation_only = 0, [], None
    for rule_index, rows in selection.items():
        columns = [str(c) for c in counter.value_columns[rule_index]]
        first = [c for c in columns if re.fullmatch(r"\w+\(nodes0,nodes1\)", c)]
        second = [c for c in columns if re.fullmatch(r"\w+\(nodes1,nodes2\)", c)]
        attrs = [[c for c in columns if re.fullmatch(rf"\w+\(nodes{k}\)", c)] for k in range(3)]
        for value_index in rows:
            row = counter.values[rule_index][value_index]

            def get(name):
                return row[columns.index(name)]

            if first and second and str(get(first[0])) == "T" and str(get(second[0])) == "T":
                if all(len(a) == 1 for a in attrs):
                    labels = tuple(int(get(a[0])) for a in attrs)
                    if labels[0] != labels[2]:
                        labelled.append((labels[0] == labels[1], index, labels))
                elif not any(attrs) and relation_only is None:
                    relation_only = (index, None)
            index += 1
    if labelled:
        _, index, labels = sorted(labelled)[0]
        return index, labels
    return relation_only


def _enumeration_inputs(n, directed, support_columns, num_columns, edge_channels, rng):
    """Random independent link/label probabilities, and every hard configuration with its probability."""
    pairs = [(u, v) for u in range(n) for v in range(n) if u != v] if directed else \
        [(u, v) for u in range(n) for v in range(u + 1, n)]
    link_p = rng.uniform(0.15, 0.85, size=len(pairs))
    label_p = [rng.dirichlet(np.ones(len(support_columns))) for _ in range(n)] if support_columns else None

    def adjacency(values):
        a = torch.zeros(n, n, dtype=torch.float64)
        for (u, v), value in zip(pairs, values):
            a[u, v] = value
            if not directed:
                a[v, u] = value  # mirrored law: one variable per unordered pair
        return a

    def node_logits(probabilities):  # log-probabilities: the wrapper's softmax returns them exactly
        if not support_columns:
            return torch.zeros(n, num_columns, dtype=torch.float64)
        x = torch.full((n, num_columns), -math.inf, dtype=torch.float64)
        for node in range(n):
            for c, value in zip(support_columns, probabilities[node]):
                x[node, c] = math.log(value) if value > 0 else -math.inf
        return x

    soft = (adjacency(link_p), node_logits(label_p))
    hard, weight = [], []
    label_configs = list(itertools.product(range(len(support_columns)), repeat=n)) if support_columns else [None]
    for links in itertools.product((0.0, 1.0), repeat=len(pairs)):
        p_links = float(np.prod([p if x else 1 - p for p, x in zip(link_p, links)]))
        for labels in label_configs:
            if labels is None:
                hard.append((adjacency(links), node_logits(None)))
                weight.append(p_links)
                continue
            onehot = [[1.0 if i == choice else 0.0 for i in range(len(support_columns))] for choice in labels]
            p_labels = float(np.prod([label_p[node][choice] for node, choice in enumerate(labels)]))
            hard.append((adjacency(links), node_logits(onehot)))
            weight.append(p_links * p_labels)
    # edge attributes: deterministic (one-hot on channel 0 of each edge feature), not enumerated
    edge = None
    if edge_channels:
        edge = torch.full((1, edge_channels, n, n), -30.0, dtype=torch.float64)
        edge[:, 0] = 30.0
    return soft, hard, torch.tensor(weight, dtype=torch.float64), edge


LAWS = ["directed", "mirrored"]


@pytest.mark.slow
@needs_cases
@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_proposition_2_soft_counts_equal_expected_hard_counts(case, law):
    """Soft counts (zero diagonal) equal the expected hard counts on the compared entries.

    3-node graphs with independent link probabilities: one variable per ordered pair
    ("directed") or per unordered pair ("mirrored"). Node labels: independent per node,
    supported on the labels of one labelled 2-hop chain row whose end labels differ
    (when the selection has one); edge attributes deterministic. Every statistic is
    compared; the chosen row must have positive expectations, and under the legacy
    convention (diagonal 1, result diagonal kept) it must be inexact where a variable
    is read twice. A case without "dataset_cache" has no node or edge labels.
    """
    from data import _build_fom

    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest, counter, _, _, selection = _counter_and_selection(case, device)
    if case.get("dataset_cache"):
        with open(case["dataset_cache"], "rb") as handle:
            cache = pickle.load(handle)
        node_onehot_info = cache["node_onehot_info"] or {}
        edge_onehot_info = cache["edge_onehot_info"] or None
    else:
        node_onehot_info, edge_onehot_info = {}, None
    fom = _build_fom(node_onehot_info) if node_onehot_info else {}
    chain = _chain_row(counter, selection)
    assert chain is not None, f"{case['name']}: no 2-hop chain row with both links T in the selection"
    chain_index, labels = chain
    num_columns = max([int(c) for c in node_onehot_info] or [0]) + 1
    if labels is not None:
        assert len(fom) == 1, f"{case['name']}: expected one categorical node attribute, got {len(fom)}"
        value_to_column = next(iter(fom.values()))
        support_columns = sorted({int(value_to_column[label]) for label in labels})
    else:
        support_columns = []
    edge_channels = len(edge_onehot_info) if edge_onehot_info else 0
    n = 3
    rng = np.random.default_rng(7)
    soft, hard, weight, edge = _enumeration_inputs(
        n, law == "directed", support_columns, num_columns, edge_channels, rng
    )

    def count(adjs, node_logits, self_loops):
        B = adjs.shape[0]
        wrapper = ReconstructedDataWrapper(
            reconstructed_adj=adjs.float().to(device),
            node_feat_logits=node_logits.float().to(device),
            edge_feat_logits=None if edge is None else edge.float().expand(B, -1, -1, -1).to(device),
            relation_keys=counter.relation_keys,
            node_onehot_info=node_onehot_info or None,
            feature_onehot_mapping=fom,
            edge_onehot_info=edge_onehot_info,
            edge_feature_info_mapping=counter.feature_info_mapping,
            use_soft_adj=True,
            device=device,
            adj_is_logits=False,
            self_loops=self_loops,
        )
        values, mask = counter.count_batch(
            wrapper, batch_size=512, selected_rules_values=selection, output_mode="full_matrix",
        )
        return values.double().cpu(), mask.cpu()

    def expectation(self_loops):
        total = None
        for start in range(0, len(hard), 512):
            part = hard[start:start + 512]
            values, _ = count(torch.stack([a for a, _ in part]), torch.stack([x for _, x in part]), self_loops)
            term = (weight[start:start + 512].view(-1, 1, 1, 1) * values).sum(0)
            total = term if total is None else total + term
        return total

    soft_counts, mask = count(soft[0].unsqueeze(0), soft[1].unsqueeze(0), False)
    expected = expectation(False)
    compared = exclude_square_diagonal(mask)
    difference = (soft_counts[0] - expected).abs()[compared]
    row_compared = compared[chain_index]
    assert float(expected[chain_index][row_compared].max()) > 0, \
        f"{case['name']}: the chosen chain row has zero expectation (vacuous)"
    assert float(difference.max()) < 1e-5, \
        f"{case['name']}/{law}: max |soft - E hard| = {float(difference.max()):.3g}"

    # negative control: the legacy convention (diagonal 1, result diagonal kept) on the chosen row
    soft_legacy, mask_legacy = count(soft[0].unsqueeze(0), soft[1].unsqueeze(0), True)
    expected_legacy = expectation(True)
    legacy_row = (soft_legacy[0][chain_index] - expected_legacy[chain_index]).abs()[mask_legacy[chain_index]]
    print(
        f"{case['name']}/{law}: statistics={soft_counts.shape[1]} compared={int(compared.sum())} "
        f"chain_row={chain_index} labels={labels} max|soft-E hard|={float(difference.max()):.3g} "
        f"legacy row max|soft-E hard|={float(legacy_row.max()):.3g} configurations={len(hard)}"
    )
    if labels is not None or law == "mirrored":
        # at u = v a labelled chain reads its end node's label twice, and a mirrored link twice
        assert float(legacy_row.max()) > 1e-4
