"""Per-image quality metrics on batches of (B, 1, H, W) images in [0, 1]."""
from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F


def mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).square().mean(dim=(1, 2, 3))


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(mse(a, b).clamp(min=1e-12))


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """SSIM of Wang et al. (2004): 11x11 Gaussian window, sigma 1.5, valid region.

    Matches skimage.metrics.structural_similarity(gaussian_weights=True,
    sigma=1.5, use_sample_covariance=False, data_range=1).
    """
    a, b = a.double(), b.double()
    t = torch.arange(11, dtype=torch.float64, device=a.device) - 5
    g = torch.exp(-(t**2) / (2 * 1.5**2))
    g = g / g.sum()
    f = lambda u: F.conv2d(F.conv2d(u, g.view(1, 1, 1, -1)), g.view(1, 1, -1, 1))
    ma, mb = f(a), f(b)
    va, vb, cab = f(a * a) - ma**2, f(b * b) - mb**2, f(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return s.mean(dim=(1, 2, 3)).float()


class LPIPS:
    """Learned perceptual distance (AlexNet). Returns NaN if it cannot be loaded.

    LPIPS was calibrated on RGB; grey images are replicated to three channels.
    """

    def __init__(self, device):
        self.net = None
        try:
            import lpips
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        except Exception as exc:  # missing package or weights
            print(f"[metrics] LPIPS unavailable ({exc}); reporting NaN")

    @torch.no_grad()
    def __call__(self, a, b):
        if self.net is None:
            return torch.full((a.shape[0],), float("nan"))
        rgb = lambda u: (u * 2 - 1).expand(-1, 3, -1, -1)
        return self.net(rgb(a), rgb(b)).reshape(-1)
