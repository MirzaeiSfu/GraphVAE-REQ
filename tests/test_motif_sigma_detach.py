import math

import torch

from motif_counting import motif_loss_utils as U


def _inputs(scale):
    torch.manual_seed(0)
    observed = torch.randn(32, 4) * 3
    predicted = observed + torch.randn(32, 4) * scale
    return observed, predicted


def _grad(observed, predicted, **kwargs):
    predicted = predicted.clone().requires_grad_()
    loss = U.compute_calibrated_gaussian_motif_statistic_loss(observed, predicted, **kwargs)
    loss.backward()
    return loss.detach(), predicted.grad


def test_default_is_not_detached():
    assert U.get_motif_sigma_detach() is False


def test_detach_keeps_loss_value_and_matches_fixed_sigma_gradient():
    observed, predicted = _inputs(0.003)  # near the softclip floor
    loss_live, grad_live = _grad(observed, predicted, detach_sigma=False)
    loss_det, grad_det = _grad(observed, predicted, detach_sigma=True)
    assert torch.allclose(loss_live, loss_det)
    assert not torch.allclose(grad_live, grad_det)

    # Detached gradient == gradient of 0.5*SSE/(sigma^2 n) with sigma constant.
    residual = observed - predicted
    n = observed.shape[0]
    rmse = residual.pow(2).mean(0).sqrt()
    log_sigma = U._softclip_min(torch.log(rmse), -6.0)
    expected = -(residual / (torch.exp(2 * log_sigma) * n)) / observed.shape[1]
    assert torch.allclose(grad_det, expected, rtol=1e-4, atol=1e-6)


def test_far_from_floor_detach_changes_little():
    observed, predicted = _inputs(5.0)
    _, grad_live = _grad(observed, predicted, detach_sigma=False)
    _, grad_det = _grad(observed, predicted, detach_sigma=True)
    assert (grad_live - grad_det).norm() / grad_det.norm() < 1e-2


def test_module_switch_is_used_when_argument_omitted():
    observed, predicted = _inputs(0.003)
    try:
        U.set_motif_sigma_detach(True)
        _, grad_switch = _grad(observed, predicted)
    finally:
        U.set_motif_sigma_detach(False)
    _, grad_det = _grad(observed, predicted, detach_sigma=True)
    assert torch.allclose(grad_switch, grad_det)
