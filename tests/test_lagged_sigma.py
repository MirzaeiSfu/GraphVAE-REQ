"""Tests of the lagged residual sigma (--motif_sigma_mode lagged / lagged_centered)."""

import math

import torch

from motif_counting import motif_loss_utils as U
from motif_counting.lagged_sigma import (
    LaggedResidualScale,
    lagged_state_from_payload,
    lagged_state_to_payload,
    log_sigma_from_variance,
    with_log_sigma,
)
from motif_counting.motif_objective import (
    MotifGroupObjective,
    calibrate_group_fixed_sigmas,
    compute_grouped_motif_loss,
)
from motif_counting.motif_representations import exclude_square_diagonal


def _setup(num_graphs=7, num_motifs=3, n=6, seed=0):
    torch.manual_seed(seed)
    observed = torch.randint(0, 4, (num_graphs, num_motifs, n, n)).float()
    predicted = observed + 0.7 * torch.randn(num_graphs, num_motifs, n, n)
    mask = exclude_square_diagonal(torch.ones(num_motifs, n, n, dtype=torch.bool))
    return observed, predicted, mask


def _group(name, motif_mask, weight=0.1):
    return MotifGroupObjective(
        name=name,
        motif_mask=torch.as_tensor(motif_mask, dtype=torch.bool),
        output_mode="full_matrix",
        loss_mode="calibrated_gaussian",
        weight=weight,
    )


def _residuals(observed, predicted, mask, motif_mask):
    r = (observed - predicted)[:, motif_mask].double()
    return r, mask[motif_mask]


def test_uncentred_one_batch_reproduces_the_minibatch_sigma():
    observed, predicted, mask = _setup()
    group = _group("non_literal", [True, True, True])
    scale = LaggedResidualScale(centered=False)
    scale.update(observed, predicted, mask, [group])
    log_sigma = scale.log_sigma()["non_literal"]
    # The calibrated loss on the same batch equals the loss with this sigma held fixed.
    calibrated = U.compute_calibrated_gaussian_motif_statistic_loss(
        observed, predicted, valid_mask=mask, detach_sigma=True, reduction="none"
    )
    fixed = U.compute_calibrated_gaussian_motif_statistic_loss(
        observed, predicted, valid_mask=mask, fixed_log_sigma=log_sigma, reduction="none"
    )
    assert torch.allclose(calibrated, fixed, rtol=1e-5, atol=1e-6)
    # sigma = RMS + e^-6 exactly (soft floor).
    r, m = _residuals(observed, predicted, mask, torch.tensor([True, True, True]))
    rms = torch.stack([r[:, k][:, m[k]].pow(2).mean().sqrt() for k in range(3)])
    assert torch.allclose(log_sigma.double().exp(), rms + math.exp(-6.0), rtol=1e-6)


def test_uncentred_pools_batches_as_one():
    observed, predicted, mask = _setup(num_graphs=9)
    group = _group("g", [True, True, True])
    pooled = LaggedResidualScale(centered=False)
    pooled.update(observed, predicted, mask, [group])
    split = LaggedResidualScale(centered=False)
    for lo, hi in [(0, 2), (2, 7), (7, 9)]:
        split.update(observed[lo:hi], predicted[lo:hi], mask, [group])
    assert split.graphs == 9
    assert torch.allclose(pooled.variance()["g"], split.variance()["g"], rtol=1e-12)
    assert torch.allclose(pooled.log_sigma()["g"], split.log_sigma()["g"])


def test_centred_equals_training_spread_formula_of_the_residual_table():
    observed, predicted, mask = _setup(num_graphs=11)
    group = _group("g", [True, True, True])
    scale = LaggedResidualScale(centered=True)
    for lo, hi in [(0, 4), (4, 5), (5, 11)]:
        scale.update(observed[lo:hi], predicted[lo:hi], mask, [group])
    spread = scale.variance()["g"].sqrt()
    # calibrate_group_fixed_sigmas applied to the residuals as a "target" table.
    residual_table = observed - predicted
    _, records = calibrate_group_fixed_sigmas(residual_table, mask, [group])
    expected = torch.tensor([record["spread"] for record in records], dtype=torch.float64)
    assert torch.allclose(spread, expected, rtol=1e-9)


def test_centred_removes_a_constant_bias_and_uncentred_keeps_it():
    observed, _, mask = _setup(num_graphs=5)
    predicted = observed - 0.5  # the same error on every graph and entry
    group = _group("g", [True, True, True])
    centred = LaggedResidualScale(centered=True)
    uncentred = LaggedResidualScale(centered=False)
    centred.update(observed, predicted, mask, [group])
    uncentred.update(observed, predicted, mask, [group])
    assert torch.allclose(centred.variance()["g"], torch.zeros(3, dtype=torch.float64), atol=1e-12)
    # Zero centred spread -> the floor.
    assert torch.allclose(centred.log_sigma()["g"], torch.full((3,), -6.0), atol=1e-6)
    assert torch.allclose(uncentred.log_sigma()["g"].double().exp(), torch.full((3,), 0.5 + math.exp(-6.0), dtype=torch.float64))


def test_two_groups_keep_their_order_and_masks():
    observed, predicted, mask = _setup(num_motifs=4)
    groups = [_group("non_literal", [True, False, True, False]), _group("syntactic_literal", [False, True, False, True])]
    scale = LaggedResidualScale(centered=False)
    scale.update(observed, predicted, mask, groups)
    variances = scale.variance()
    for group in groups:
        r, m = _residuals(observed, predicted, mask, group.motif_mask)
        expected = torch.stack([r[:, k][:, m[k]].pow(2).mean() for k in range(r.shape[1])])
        assert torch.allclose(variances[group.name], expected, rtol=1e-12)


def test_loss_with_the_lagged_sigma_matches_the_formula():
    observed, predicted, mask = _setup()
    groups = [_group("non_literal", [True, True, True], weight=0.1)]
    scale = LaggedResidualScale(centered=False)
    scale.update(observed[:3], predicted[:3], mask, groups)  # "previous epoch"
    log_sigma = scale.log_sigma()
    groups = with_log_sigma(groups, log_sigma)
    result = compute_grouped_motif_loss(observed[3:], predicted[3:], mask, groups)
    r, m = _residuals(observed[3:], predicted[3:], mask, torch.tensor([True, True, True]))
    expected = []
    for k in range(3):
        ls = float(log_sigma["non_literal"][k])
        mse = float(r[:, k][:, m[k]].pow(2).mean())
        expected.append(0.5 * mse / math.exp(2 * ls) + ls + 0.5 * math.log(2 * math.pi))
    assert math.isclose(float(result.loss), sum(expected) / 3, rel_tol=1e-5)
    assert math.isclose(float(result.weighted_loss), 0.1 * sum(expected) / 3, rel_tol=1e-5)
    # Back to the minibatch sigma.
    assert all(group.fixed_log_sigma is None for group in with_log_sigma(groups, None))


def test_reset_and_state_round_trip():
    observed, predicted, mask = _setup()
    group = _group("g", [True, True, True])
    scale = LaggedResidualScale(centered=False)
    scale.update(observed, predicted, mask, [group])
    payload = lagged_state_to_payload(scale.mode, 7, scale.log_sigma())
    restored = lagged_state_from_payload(payload, "lagged")
    assert torch.equal(restored["g"], scale.log_sigma()["g"])
    try:
        lagged_state_from_payload(payload, "lagged_centered")
    except ValueError:
        pass
    else:
        raise AssertionError("a lagged sigma of another mode must be rejected")
    scale.reset()
    try:
        scale.variance()
    except RuntimeError:
        pass
    else:
        raise AssertionError("an empty epoch must not produce a sigma")


def test_predictions_keep_their_gradient_graph_untouched():
    observed, predicted, mask = _setup()
    predicted = predicted.clone().requires_grad_()
    scale = LaggedResidualScale(centered=True)
    scale.update(observed, predicted, mask, [_group("g", [True, True, True])])
    assert predicted.grad is None
    assert log_sigma_from_variance(torch.tensor([0.0], dtype=torch.float64)).item() > -6.0 - 1e-9
