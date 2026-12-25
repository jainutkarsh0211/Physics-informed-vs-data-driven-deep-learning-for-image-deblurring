"""Point spread functions (PSFs).

A PSF is described by a small JSON-serialisable *spec*, e.g.::

    {"type": "gaussian", "sigma": 2.0}
    {"type": "motion", "length": 15, "angle": 45}
    {"type": "defocus", "radius": 4}

Specs (not arrays) are what gets stored in metadata, so every degradation can be
rebuilt exactly. All kernels are odd-sized, centred, non-negative and sum to one.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np
from scipy.special import erf

KERNEL_SIZE = 31  # radius 15; large enough for every PSF used in the study


def _normalise(k: np.ndarray) -> np.ndarray:
    k = np.clip(k, 0.0, None)
    total = k.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("PSF has non-positive mass")
    return k / total


def gaussian_psf(sigma: float, size: int = KERNEL_SIZE) -> np.ndarray:
    """Isotropic Gaussian integrated over each pixel (accurate for small sigma)."""
    if sigma <= 0:
        return delta_psf(size)
    r = size // 2
    edges = np.arange(-r, r + 2) - 0.5
    cdf = 0.5 * (1.0 + erf(edges / (math.sqrt(2.0) * sigma)))
    g = np.diff(cdf)
    return _normalise(np.outer(g, g))


def motion_psf(length: float, angle: float, size: int = KERNEL_SIZE) -> np.ndarray:
    """Uniform linear motion of `length` pixels at `angle` degrees (counter-clockwise).

    The path is sampled densely and splatted bilinearly, which anti-aliases
    arbitrary angles and keeps the centroid at the kernel centre.
    """
    r = size // 2
    half = max(length - 1.0, 0.0) / 2.0
    if half + 1 > r + 1:
        raise ValueError(f"motion length {length} does not fit in a {size}x{size} kernel")
    n = max(int(200 * max(length, 1)), 1) + 1
    t = np.linspace(-half, half, n)
    xs = r + t * math.cos(math.radians(angle))
    ys = r - t * math.sin(math.radians(angle))
    k = np.zeros((size + 1, size + 1))  # one spare row/col for the bilinear splat
    x0, y0 = np.floor(xs + 1e-9).astype(int), np.floor(ys + 1e-9).astype(int)
    fx, fy = np.clip(xs - x0, 0, 1), np.clip(ys - y0, 0, 1)
    np.add.at(k, (y0, x0), (1 - fx) * (1 - fy))
    np.add.at(k, (y0, x0 + 1), fx * (1 - fy))
    np.add.at(k, (y0 + 1, x0), (1 - fx) * fy)
    np.add.at(k, (y0 + 1, x0 + 1), fx * fy)
    return _normalise(k[:size, :size])


def defocus_psf(radius: float, size: int = KERNEL_SIZE, oversample: int = 15) -> np.ndarray:
    """Uniform disk of `radius` pixels, anti-aliased by supersampling."""
    r = size // 2
    if radius > r + 0.5:
        raise ValueError(f"defocus radius {radius} does not fit in a {size}x{size} kernel")
    n = size * oversample
    c = (np.arange(n) + 0.5) / oversample - size / 2.0
    # the tolerance breaks floating-point ties identically on all sides of the disk
    disk = (c[:, None] ** 2 + c[None, :] ** 2 <= radius**2 + 1e-9).astype(np.float64)
    return _normalise(disk.reshape(size, oversample, size, oversample).sum(axis=(1, 3)))


def delta_psf(size: int = KERNEL_SIZE) -> np.ndarray:
    """Identity operator."""
    k = np.zeros((size, size))
    k[size // 2, size // 2] = 1.0
    return k


def build_psf(spec: Dict, size: int = KERNEL_SIZE) -> np.ndarray:
    """Build a normalised kernel from a spec."""
    kind = spec["type"]
    if kind == "gaussian":
        return gaussian_psf(spec["sigma"], size)
    if kind == "motion":
        return motion_psf(spec["length"], spec["angle"], size)
    if kind == "defocus":
        return defocus_psf(spec["radius"], size)
    if kind == "delta":
        return delta_psf(size)
    raise ValueError(f"unknown PSF type: {kind}")


def psf_name(spec: Dict) -> str:
    """Compact human-readable identifier."""
    kind = spec["type"]
    if kind == "gaussian":
        return f"gaussian_s{spec['sigma']:g}"
    if kind == "motion":
        return f"motion_L{spec['length']:g}_a{spec['angle']:g}"
    if kind == "defocus":
        return f"defocus_r{spec['radius']:g}"
    return kind


def psf_std(k: np.ndarray) -> float:
    """RMS radius per axis; used to match PSFs of different families by width."""
    r = k.shape[0] // 2
    c = np.arange(-r, r + 1)
    return float(np.sqrt(((c[:, None] ** 2 + c[None, :] ** 2) * k).sum() / 2.0))


def perturb_spec(spec: Dict, mismatch: Dict | None) -> Dict:
    """Return the *assumed* spec for a forward-model mismatch experiment.

    Supported mismatches::

        {"kind": "scale", "factor": 1.5}   wrong blur extent
        {"kind": "angle", "degrees": 30}   wrong motion direction (others unchanged)
        {"kind": "gaussian_family"}        wrong family, same RMS width
        {"kind": "delta"}                  blur ignored entirely (H = identity)
    """
    if not mismatch:
        return dict(spec)
    kind, out = mismatch["kind"], dict(spec)
    if kind == "scale":
        f, r = mismatch["factor"], KERNEL_SIZE // 2
        if spec["type"] == "gaussian":
            out["sigma"] = spec["sigma"] * f
        elif spec["type"] == "motion":
            out["length"] = float(np.clip(spec["length"] * f, 1, 2 * r + 1))
        elif spec["type"] == "defocus":
            out["radius"] = min(spec["radius"] * f, float(r))
        return out
    if kind == "angle":
        if spec["type"] == "motion":
            out["angle"] = spec["angle"] + mismatch["degrees"]
        return out
    if kind == "gaussian_family":
        return {"type": "gaussian", "sigma": max(psf_std(build_psf(spec)), 0.1)}
    if kind == "delta":
        return {"type": "delta"}
    raise ValueError(f"unknown mismatch: {kind}")


def expand_family(family: Dict) -> List[Dict]:
    """Expand a config entry with list-valued parameters to a flat list of specs."""
    kind = family["type"]
    if kind == "gaussian":
        return [{"type": kind, "sigma": float(s)} for s in family["sigma"]]
    if kind == "motion":
        return [{"type": kind, "length": float(l), "angle": float(a)}
                for l in family["length"] for a in family["angle"]]
    if kind == "defocus":
        return [{"type": kind, "radius": float(r)} for r in family["radius"]]
    raise ValueError(kind)


def expand_families(families: Iterable[Dict]) -> List[Dict]:
    return [s for fam in families for s in expand_family(fam)]
