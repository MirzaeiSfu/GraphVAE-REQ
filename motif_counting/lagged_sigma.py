"""Lagged residual scale for the calibrated Gaussian motif loss.

``--motif_sigma_mode lagged`` / ``lagged_centered`` (diagnostic arms, 2027-01-01).

The calibrated Gaussian loss of one motif statistic ``u`` is

    l_u = 0.5 * SSE_u / (n_u * sigma_u^2) + log sigma_u + 0.5 log(2 pi)

(``compute_calibrated_gaussian_motif_statistic_loss``).  The original code
takes sigma_u from the residuals of the current minibatch; ``fixed`` takes it
from the spread of the training targets.  The lagged modes take it from the
residuals ``r = T(G) - T(P)`` of the *previous epoch* and hold it fixed for the
whole next epoch:

    lagged            sigma_u = RMS of r over every graph of the epoch and every
                      compared entry (uncentred: SSE / count)
    lagged_centered   sigma_u = sqrt of the per-entry variance of r across the
                      epoch's graphs (each entry centred on its own mean,
                      population denominator), averaged over the compared
                      entries: the training-spread formula of
                      ``calibrate_group_fixed_sigmas`` applied to residuals

Both use the soft floor of the minibatch sigma, ``log sigma =
softclip(log RMS, -6)``, i.e. ``sigma = RMS + e^-6`` exactly, so a one-batch
epoch reproduces the calibrated sigma of that batch.  The first epoch has no
previous epoch and uses the minibatch-calibrated sigma (detached), as the
calibrated arm does.  Everything is accumulated detached in float64.
"""

import math
from dataclasses import replace
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

LAGGED_SIGMA_MODES = ("lagged", "lagged_centered")


def log_sigma_from_variance(variance: torch.Tensor, min_log_sigma: float = -6.0) -> torch.Tensor:
    """``softclip(log sqrt(max(variance, 1e-24)), min_log_sigma)``, as the minibatch sigma."""
    rms = variance.clamp_min(1e-24).sqrt()
    return float(min_log_sigma) + F.softplus(torch.log(rms) - float(min_log_sigma))


class LaggedResidualScale:
    """Accumulates one epoch of motif residuals and returns the next epoch's log-sigma.

    ``update`` is called once per training step with the observed and predicted
    full motif matrices of the batch (the same tensors the loss sees) and the
    final full-matrix mask; ``log_sigma`` returns, per group, one log-sigma per
    statistic in group order; ``reset`` starts the next epoch.
    """

    def __init__(self, centered: bool, min_log_sigma: float = -6.0):
        self.centered = bool(centered)
        self.min_log_sigma = float(min_log_sigma)
        self.reset()

    @property
    def mode(self) -> str:
        return "lagged_centered" if self.centered else "lagged"

    def reset(self) -> None:
        self._stats: Dict[str, dict] = {}
        self.graphs = 0

    def update(
        self,
        observed_full_matrices: torch.Tensor,
        predicted_full_matrices: torch.Tensor,
        full_matrix_mask: torch.Tensor,
        groups: List,
    ) -> Dict[str, torch.Tensor]:
        """Add one batch.  Returns, per group, the batch MSE of each statistic (float64, CPU)."""
        if observed_full_matrices.shape != predicted_full_matrices.shape:
            raise ValueError(
                f"Shape mismatch: observed {tuple(observed_full_matrices.shape)} vs "
                f"predicted {tuple(predicted_full_matrices.shape)}"
            )
        batch_size = int(predicted_full_matrices.shape[0])
        if batch_size == 0:
            raise ValueError("Cannot accumulate motif residuals from an empty batch.")
        batch_mse = {}
        with torch.no_grad():
            device = predicted_full_matrices.device
            full_mask = full_matrix_mask.to(device=device, dtype=torch.bool)
            for group in groups:
                if group.output_mode != "full_matrix" or group.loss_mode != "calibrated_gaussian":
                    raise ValueError(
                        "A lagged motif sigma supports full_matrix/calibrated_gaussian groups only; "
                        f"group {group.name!r} is {group.output_mode}/{group.loss_mode}."
                    )
                motif_mask = group.motif_mask.to(device=device, dtype=torch.bool)
                mask = full_mask[motif_mask]
                residual = (
                    observed_full_matrices.detach()[:, motif_mask].to(torch.float64)
                    - predicted_full_matrices.detach()[:, motif_mask].to(torch.float64)
                )
                residual = torch.where(
                    mask.unsqueeze(0),
                    residual,
                    torch.zeros((), dtype=residual.dtype, device=device),
                )
                num_motifs = int(mask.shape[0])
                entries = mask.reshape(num_motifs, -1).sum(dim=1).to(torch.float64)
                if (entries == 0).any():
                    raise ValueError(f"Group {group.name!r} has a statistic with no compared entry.")
                reduction_dims = (0,) + tuple(range(2, residual.ndim))
                sse = residual.pow(2).sum(dim=reduction_dims)
                batch_mse[group.name] = (sse / (entries * batch_size)).cpu()

                stats = self._stats.get(group.name)
                if stats is None:
                    stats = {
                        "mask": mask.clone(),
                        "n": 0,
                        "sse": torch.zeros_like(sse),
                        "count": torch.zeros_like(sse),
                    }
                    if self.centered:
                        stats["mean"] = torch.zeros_like(residual[0])
                        stats["m2"] = torch.zeros_like(residual[0])
                    self._stats[group.name] = stats
                elif not torch.equal(stats["mask"], mask):
                    raise RuntimeError(f"The compared entries of group {group.name!r} changed within an epoch.")

                stats["sse"] += sse
                stats["count"] += entries * batch_size
                if self.centered:
                    # Chan et al.'s pairwise update of the per-entry mean and sum of squared deviations.
                    batch_mean = residual.mean(dim=0)
                    batch_m2 = (residual - batch_mean).pow(2).sum(dim=0)
                    n_a, n_b = stats["n"], batch_size
                    total = n_a + n_b
                    delta = batch_mean - stats["mean"]
                    stats["mean"] = stats["mean"] + delta * (n_b / total)
                    stats["m2"] = stats["m2"] + batch_m2 + delta.pow(2) * (n_a * n_b / total)
                stats["n"] += batch_size
        self.graphs += batch_size
        return batch_mse

    def variance(self) -> Dict[str, torch.Tensor]:
        """Per group, the (uncentred or centred) residual variance of each statistic, float64, unfloored."""
        if not self._stats:
            raise RuntimeError("No motif residuals were accumulated in this epoch.")
        variances = {}
        for name, stats in self._stats.items():
            if self.centered:
                mask = stats["mask"]
                num_motifs = int(mask.shape[0])
                per_entry = (stats["m2"] / stats["n"]).clamp_min(0.0)
                per_entry = torch.where(mask, per_entry, torch.zeros((), dtype=per_entry.dtype, device=per_entry.device))
                variances[name] = (
                    per_entry.reshape(num_motifs, -1).sum(dim=1)
                    / mask.reshape(num_motifs, -1).sum(dim=1).to(per_entry.dtype)
                ).cpu()
            else:
                variances[name] = (stats["sse"] / stats["count"]).cpu()
        return variances

    def log_sigma(self) -> Dict[str, torch.Tensor]:
        """Per group, the next epoch's log-sigma of each statistic (float32, CPU)."""
        out = {}
        for name, variance in self.variance().items():
            log_sigma = log_sigma_from_variance(variance, self.min_log_sigma)
            if not torch.isfinite(log_sigma).all():
                raise ValueError(f"Nonfinite lagged log-sigma in group {name!r}.")
            out[name] = log_sigma.to(torch.float32)
        return out


def with_log_sigma(groups: List, log_sigma_by_group: Optional[Dict[str, torch.Tensor]]) -> List:
    """Return the groups with ``fixed_log_sigma`` set (None: back to the minibatch sigma)."""
    if log_sigma_by_group is None:
        return [replace(group, fixed_log_sigma=None) for group in groups]
    updated = []
    for group in groups:
        if group.name not in log_sigma_by_group:
            raise KeyError(f"No lagged log-sigma for motif group {group.name!r}.")
        log_sigma = torch.as_tensor(log_sigma_by_group[group.name], dtype=torch.float32)
        if tuple(log_sigma.shape) != (group.num_motifs,):
            raise ValueError(
                f"Lagged log-sigma of group {group.name!r} has shape {tuple(log_sigma.shape)}, "
                f"expected ({group.num_motifs},)."
            )
        updated.append(replace(group, fixed_log_sigma=log_sigma))
    return updated


def lagged_state_to_payload(mode: str, source_epoch_1_based: int, log_sigma_by_group) -> dict:
    """Serialisable training-state entry for the next epoch's lagged sigma."""
    return {
        "mode": str(mode),
        "source_epoch_1_based": int(source_epoch_1_based),
        "log_sigma": {
            name: [float(value) for value in torch.as_tensor(values).tolist()]
            for name, values in log_sigma_by_group.items()
        },
    }


def lagged_state_from_payload(payload: dict, mode: str) -> Dict[str, torch.Tensor]:
    if payload.get("mode") != mode:
        raise ValueError(
            f"The checkpoint's lagged sigma was computed in mode {payload.get('mode')!r}, "
            f"this run uses {mode!r}."
        )
    return {
        name: torch.tensor(values, dtype=torch.float32)
        for name, values in payload["log_sigma"].items()
    }


def sigma_summary(log_sigma_by_group) -> str:
    parts = []
    for name, values in log_sigma_by_group.items():
        sigmas = [math.exp(float(v)) for v in torch.as_tensor(values).tolist()]
        parts.append(f"{name}=[" + ",".join(f"{s:.5g}" for s in sigmas) + "]")
    return " ".join(parts)
