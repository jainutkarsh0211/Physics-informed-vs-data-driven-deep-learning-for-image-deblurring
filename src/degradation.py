"""Forward imaging model y = Hx + n.

Boundary convention used everywhere in the project
--------------------------------------------------
Real sensors record light from outside the frame, so no artificial padding is
used: a sharp crop of size (P + 2r) is blurred with *valid* convolution to give
an observation y of size P, aligned with the central P x P part of the sharp
crop (r is the kernel radius). The same `blur_valid` is reused in the physics
loss, so training data and physics loss share one operator by construction.
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .psf import build_psf


def blur_valid(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """True 2-D convolution (kernel flipped), valid region only, one PSF per sample.

    x: (B, 1, H, W); k: (B, 1, s, s) or (1, 1, s, s). Returns (B, 1, H-s+1, W-s+1).
    Differentiable with respect to x.
    """
    b = x.shape[0]
    if k.shape[0] == 1 and b > 1:
        k = k.expand(b, -1, -1, -1)
    k = torch.flip(k, dims=(-2, -1)).to(x.dtype)
    out = F.conv2d(x.reshape(1, b, *x.shape[-2:]), k, groups=b)
    return out.reshape(b, 1, *out.shape[-2:])


def crop_border(x: torch.Tensor, r: int) -> torch.Tensor:
    return x if r == 0 else x[..., r:-r, r:-r]


def add_noise(clean: torch.Tensor, noise: Dict, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Add noise. Intensities are in [0, 1]; the result is *not* clipped so that
    the Gaussian noise model stays exact.

    noise = {"type": "gaussian", "sigma": s}   (s scalar or (B,1,1,1) tensor)
          | {"type": "poisson", "peak": p}     (p = photons at intensity 1)
    """
    if noise["type"] == "gaussian":
        s = noise["sigma"]
        if not torch.is_tensor(s) and s == 0:
            return clean.clone()
        return clean + s * torch.randn(clean.shape, device=clean.device, generator=generator)
    if noise["type"] == "poisson":
        return torch.poisson(clean.clamp(min=0) * noise["peak"], generator=generator) / noise["peak"]
    raise ValueError(noise["type"])


def noise_name(noise: Dict) -> str:
    if noise["type"] == "gaussian":
        return f"g{noise['sigma']:g}"
    return f"p{noise['peak']:g}"


def psf_tensor(specs, device="cpu") -> torch.Tensor:
    """Stack specs into a (M, 1, s, s) float32 tensor."""
    return torch.tensor(np.stack([build_psf(s) for s in specs])[:, None], dtype=torch.float32, device=device)


def condition_seed(name: str, base: int = 12345) -> int:
    """Stable seed derived from a condition name (independent of evaluation order)."""
    return (int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) + base) % (2**31)


def degrade(sharp: torch.Tensor, psf_spec: Dict, noise: Dict, seed: int):
    """Deterministically degrade a batch of padded sharp crops.

    Noise is drawn on the CPU so it is identical on any machine.
    Returns (x, y): aligned ground truth and observation.
    """
    k = psf_tensor([psf_spec], sharp.device)
    clean = blur_valid(sharp, k)
    g = torch.Generator().manual_seed(seed)
    y = add_noise(clean.cpu(), noise, g).to(sharp.device)
    return crop_border(sharp, k.shape[-1] // 2), y


def degradation_metadata(psf_spec: Dict, noise: Dict, seed: int, image_ids) -> Dict:
    """Everything needed to rebuild one degraded evaluation set."""
    k = build_psf(psf_spec)
    return {"psf": psf_spec, "noise": noise, "noise_seed": seed, "kernel_size": int(k.shape[0]),
            "kernel_sha256": hashlib.sha256(np.round(k, 10).tobytes()).hexdigest(),
            "boundary": "valid convolution of a padded sharp crop", "image_ids": list(image_ids)}


def save_metadata(path, meta) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
