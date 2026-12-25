"""Losses for the data-driven (Model A) and physics-informed (Model B) CNNs.

    L_total = lam_sup * mean|x_hat - x|^2 + lam_phys * mean|H x_hat - y|^2

H is `blur_valid`, the operator that generated the data. Because x_hat has no
pixels outside the P x P patch, H x_hat is only defined on the inner
(P-2r) x (P-2r) region, and it is compared with the same region of y. No
boundary assumption enters the loss: with x_hat = x and the true PSF the
residual is exactly the noise.
"""
from __future__ import annotations

from typing import Optional

import torch

from .degradation import blur_valid, crop_border


def physics_residual(x_hat: torch.Tensor, y: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """H x_hat - y on the region where it is defined."""
    return blur_valid(x_hat.float(), k) - crop_border(y.float(), k.shape[-1] // 2)


def physics_loss(x_hat: torch.Tensor, y: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return physics_residual(x_hat, y, k).square().mean()


def total_loss(x_hat, x, y, k, lam_sup: float = 1.0, lam_phys: float = 0.0,
               labelled: Optional[torch.Tensor] = None):
    """Return (total, supervised, physics).

    `labelled` is an optional boolean mask: ground truth is used only for those
    samples (semi-supervised training); the physics term uses every sample.
    """
    err = (x_hat.float() - x).square().mean(dim=(1, 2, 3))
    sup = err.mean() if labelled is None else err[labelled].mean()
    phys = physics_loss(x_hat, y, k) if lam_phys > 0 else x_hat.new_zeros((), dtype=torch.float32)
    return lam_sup * sup + lam_phys * phys, sup, phys
