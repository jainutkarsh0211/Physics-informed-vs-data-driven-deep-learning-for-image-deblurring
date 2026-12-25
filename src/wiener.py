"""Classical deconvolution and FFT-domain data-consistency.

* `wiener`            X = conj(H) Y / (|H|^2 + K)
* `data_consistency`  argmin_x |Hx-y|^2 + rho |x-z|^2  (Wiener is the case z = 0)
* `tv_deconv`         argmin_x 1/2|Hx-y|^2 + lam TV(x), solved with ADMM

The FFT diagonalises *circular* convolution, whereas the data come from valid
convolution. `extend` therefore pads the observation and makes it approximately
periodic before the transform; the padding is removed afterwards.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

BOUNDARIES = ("circular", "reflect", "edgetaper")


def psf_to_otf(k: torch.Tensor, shape) -> torch.Tensor:
    """Zero-pad a PSF to `shape`, move its centre to pixel (0, 0) and transform.

    Centring at the origin is what prevents a shifted reconstruction.
    k: (B, 1, s, s) -> (B, 1, H, W//2+1) complex.
    """
    s = k.shape[-1]
    full = k.new_zeros(k.shape[0], 1, *shape)
    full[..., :s, :s] = k
    full = torch.roll(full, shifts=(-(s // 2), -(s // 2)), dims=(-2, -1))
    return torch.fft.rfft2(full)


def _ramp(n: int, pad: int, device) -> torch.Tensor:
    """1 in the interior, raised-cosine decay to 0 across the padded margin."""
    t = torch.arange(n + 2 * pad, device=device, dtype=torch.float32)
    d = torch.minimum(t + 0.5, (n + 2 * pad) - t - 0.5) / pad
    return 0.5 - 0.5 * torch.cos(torch.pi * d.clamp(0, 1))


def extend(y: torch.Tensor, k: torch.Tensor, boundary: str):
    """Extend y for circular deconvolution. Returns (extended, pad)."""
    if boundary == "circular":
        return y, 0
    pad = k.shape[-1] - 1
    ext = F.pad(y, (pad,) * 4, mode="reflect")
    if boundary == "reflect":
        return ext, pad
    if boundary == "edgetaper":
        w = _ramp(y.shape[-2], pad, y.device)[:, None] * _ramp(y.shape[-1], pad, y.device)[None, :]
        otf = psf_to_otf(k, ext.shape[-2:])
        for _ in range(3):  # blend the margin into its circularly blurred version
            blurred = torch.fft.irfft2(torch.fft.rfft2(ext) * otf, s=ext.shape[-2:])
            ext = w * ext + (1 - w) * blurred
        ext = ext.clone()
        ext[..., pad:-pad, pad:-pad] = y
        return ext, pad
    raise ValueError(boundary)


def _uncrop(x, pad):
    return x if pad == 0 else x[..., pad:-pad, pad:-pad]


def wiener(y: torch.Tensor, k: torch.Tensor, K: float, boundary: str = "edgetaper") -> torch.Tensor:
    """Wiener deconvolution with a constant noise-to-signal ratio K."""
    ext, pad = extend(y, k, boundary)
    H = psf_to_otf(k, ext.shape[-2:])
    # The mean is removed first: it is known exactly (the PSF sums to one) and
    # would otherwise be shrunk by 1/(1+K).
    mu = ext.mean(dim=(-2, -1), keepdim=True)
    Y = torch.fft.rfft2(ext - mu)
    x = torch.fft.irfft2(torch.conj(H) * Y / (H.abs() ** 2 + K), s=ext.shape[-2:]) + mu
    return _uncrop(x, pad)


def data_consistency(z: torch.Tensor, y: torch.Tensor, k: torch.Tensor, rho: float,
                     boundary: str = "edgetaper") -> torch.Tensor:
    """argmin_x |Hx - y|^2 + rho |x - z|^2 in closed form.

    Equivalent to Tikhonov regularisation centred on the estimate z: frequencies
    that the blur preserves are taken from y, the others from z.
    """
    ey, pad = extend(y, k, boundary)
    ez = z if pad == 0 else F.pad(z, (pad,) * 4, mode="reflect")
    H = psf_to_otf(k, ey.shape[-2:])
    num = torch.conj(H) * torch.fft.rfft2(ey) + rho * torch.fft.rfft2(ez)
    return _uncrop(torch.fft.irfft2(num / (H.abs() ** 2 + rho), s=ey.shape[-2:]), pad)


def tv_deconv(y: torch.Tensor, k: torch.Tensor, lam: float, iters: int = 60,
              boundary: str = "edgetaper") -> torch.Tensor:
    """Isotropic total-variation deconvolution by ADMM (all sub-problems closed form)."""
    ext, pad = extend(y, k, boundary)
    shape = ext.shape[-2:]
    H = psf_to_otf(k, shape)
    dx = lambda u: torch.roll(u, -1, -1) - u
    dy = lambda u: torch.roll(u, -1, -2) - u
    dxt = lambda u: torch.roll(u, 1, -1) - u
    dyt = lambda u: torch.roll(u, 1, -2) - u
    imp = ext.new_zeros(1, 1, *shape)
    imp[..., 0, 0] = 1
    D2 = torch.fft.rfft2(dx(imp)).abs() ** 2 + torch.fft.rfft2(dy(imp)).abs() ** 2
    beta = 20.0 * lam  # shrinkage threshold lam/beta = 0.05 grey levels
    HtY, den = torch.conj(H) * torch.fft.rfft2(ext), H.abs() ** 2 + beta * D2
    x = ext
    ux = uy = torch.zeros_like(ext)
    for _ in range(iters):
        gx, gy = dx(x) + ux, dy(x) + uy
        mag = torch.sqrt(gx**2 + gy**2).clamp(min=1e-12)
        shrink = (mag - lam / beta).clamp(min=0) / mag
        zx, zy = gx * shrink, gy * shrink
        rhs = HtY + beta * torch.fft.rfft2(dxt(zx - ux) + dyt(zy - uy))
        x = torch.fft.irfft2(rhs / den.clamp(min=1e-12), s=shape)
        ux, uy = ux + dx(x) - zx, uy + dy(x) - zy
    return _uncrop(x, pad)
