"""Unit tests for PSFs, the forward operator, the losses, Wiener and metrics.

    python -m pytest tests -q
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from scipy.signal import convolve2d
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import metrics, wiener as W
from src.dataset import PatchSampler, subset_indices
from src.degradation import add_noise, blur_valid, crop_border, degrade, psf_tensor
from src.models import UNet
from src.physics_loss import physics_loss, physics_residual, total_loss
from src.psf import KERNEL_SIZE, build_psf, expand_families, perturb_spec, psf_std
from src.utils import load_config

CFG = load_config()
ALL_SPECS = expand_families(sum(CFG["regimes"].values(), []) + sum(CFG["eval"]["psf_groups"].values(), []))
R = KERNEL_SIZE // 2


def smooth_image(n=1, size=128, seed=0):
    """Random band-limited image in [0, 1]."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfft2(rng.standard_normal((n, 1, size, size)))
    fy, fx = np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None]
    img = np.fft.irfft2(f / (0.02 + np.hypot(fy, fx)) ** 1.5, s=(size, size))
    img = (img - img.min()) / (img.max() - img.min())
    return torch.tensor(img, dtype=torch.float32)


# --- PSFs ---------------------------------------------------------------------

@pytest.mark.parametrize("spec", ALL_SPECS, ids=str)
def test_psf_normalised_nonnegative_centred(spec):
    k = build_psf(spec)
    c = np.arange(-R, R + 1)
    assert k.shape == (KERNEL_SIZE, KERNEL_SIZE)
    assert k.min() >= 0
    assert abs(k.sum() - 1) < 1e-10
    assert abs((k.sum(0) * c).sum()) < 1e-3 and abs((k.sum(1) * c).sum()) < 1e-3


def test_psf_shapes():
    k = build_psf({"type": "motion", "length": 9, "angle": 0})
    assert np.allclose(k.sum(1)[R], 1) and np.allclose(k[R, R - 3:R + 4], 1 / 8, atol=0.02)
    assert np.allclose(build_psf({"type": "motion", "length": 9, "angle": 90}), k.T, atol=1e-6)
    assert psf_std(build_psf({"type": "gaussian", "sigma": 2.0})) == pytest.approx(2.0, abs=0.03)
    assert psf_std(build_psf({"type": "defocus", "radius": 6})) == pytest.approx(3.0, abs=0.05)  # R/2
    # 45 degrees (counter-clockwise) puts mass in the upper-right quadrant
    d = build_psf({"type": "motion", "length": 15, "angle": 45})
    assert d[R - 3, R + 3] > 0.03 and d[R + 3, R + 3] == 0


def test_mismatch_specs():
    s = {"type": "motion", "length": 10.0, "angle": 0.0}
    assert perturb_spec(s, None) == s
    assert perturb_spec(s, {"kind": "scale", "factor": 1.5})["length"] == 15
    assert perturb_spec(s, {"kind": "angle", "degrees": 30})["angle"] == 30
    g = perturb_spec({"type": "defocus", "radius": 6.0}, {"kind": "gaussian_family"})
    assert g["sigma"] == pytest.approx(3.0, abs=0.05)
    for sp in ALL_SPECS:
        for m in ({"kind": "scale", "factor": 2.0}, {"kind": "scale", "factor": 0.5}):
            assert abs(build_psf(perturb_spec(sp, m)).sum() - 1) < 1e-10


# --- Forward operator ---------------------------------------------------------

def test_convolution_matches_scipy_with_asymmetric_kernels():
    """Asymmetric kernels distinguish convolution from cross-correlation."""
    rng = np.random.default_rng(0)
    x, k = rng.random((3, 1, 40, 44)), rng.random((3, 1, 7, 7))
    out = blur_valid(torch.tensor(x), torch.tensor(k)).numpy()
    for i in range(3):
        assert np.allclose(out[i, 0], convolve2d(x[i, 0], k[i, 0], mode="valid"), atol=1e-12)


def test_convolution_matches_opencv():
    """filter2D computes correlation, so the kernel is flipped for it."""
    x, k = np.random.default_rng(2).random((60, 70)), build_psf({"type": "motion", "length": 12, "angle": 22.5})
    ref = cv2.filter2D(x, cv2.CV_64F, cv2.flip(k, -1))[R:-R, R:-R]
    out = blur_valid(torch.tensor(x)[None, None], torch.tensor(k)[None, None])[0, 0].numpy()
    assert np.allclose(out, ref, atol=1e-10)


def test_convolution_preserves_constants_and_identity():
    k = psf_tensor(ALL_SPECS)
    assert torch.allclose(blur_valid(torch.full((len(k), 1, 40, 40), 0.7), k), torch.tensor(0.7), atol=1e-5)
    x = smooth_image()
    assert torch.allclose(blur_valid(x, psf_tensor([{"type": "delta"}])), crop_border(x, R), atol=1e-7)


def test_noise_statistics():
    c, g = torch.full((1, 1, 500, 500), 0.4), torch.Generator().manual_seed(0)
    n = add_noise(c, {"type": "gaussian", "sigma": 0.05}, g) - c
    assert abs(n.mean()) < 5e-4 and n.std() == pytest.approx(0.05, rel=0.02)
    p = add_noise(c, {"type": "poisson", "peak": 100}, g)
    assert p.mean() == pytest.approx(0.4, abs=1e-3) and p.var() == pytest.approx(0.4 / 100, rel=0.03)


def test_degrade_reproducible():
    x, spec, nz = smooth_image(), {"type": "motion", "length": 9.0, "angle": 45.0}, {"type": "gaussian", "sigma": 0.02}
    a, b, c = degrade(x, spec, nz, 5), degrade(x, spec, nz, 5), degrade(x, spec, nz, 6)
    assert torch.equal(a[1], b[1]) and not torch.equal(a[1], c[1])
    assert a[0].shape == a[1].shape


# --- Physics loss -------------------------------------------------------------

def _sampler(**kw):
    img = (smooth_image(4, 256) * 255).byte()[:, 0]
    return PatchSampler(img, CFG["regimes"]["mixed"], 64, kw.pop("noise", [0.02, 0.02]), 0, torch.device("cpu"), **kw)


def test_physics_loss_is_zero_at_truth_without_noise():
    d = _sampler(noise=[0.0, 0.0]).sample(8)
    assert physics_loss(d["x"], d["y"], d["k"]).item() < 1e-12


def test_physics_loss_at_truth_equals_noise_power():
    """Certifies that the loss operator is the data-generating operator."""
    d = _sampler().sample(64)
    assert physics_loss(d["x"], d["y"], d["k"]).item() == pytest.approx(0.02**2, rel=0.03)
    noise = crop_border(d["y"] - d["clean"], R)
    assert torch.allclose(physics_residual(d["x"], d["y"], d["k"]), -noise, atol=1e-5)


def test_physics_loss_manual_value_and_gradient():
    rng = np.random.default_rng(1)
    x = torch.tensor(rng.random((1, 1, 12, 12)), requires_grad=True)
    y, k = torch.tensor(rng.random((1, 1, 12, 12))), torch.tensor(rng.random((1, 1, 5, 5)))
    manual = np.mean((convolve2d(x.detach().numpy()[0, 0], k.numpy()[0, 0], "valid") - y.numpy()[0, 0, 2:-2, 2:-2]) ** 2)
    f = lambda u: (blur_valid(u, k) - crop_border(y, 2)).square().mean()
    assert f(x).item() == pytest.approx(manual, rel=1e-10)
    assert physics_loss(x, y, k).item() == pytest.approx(manual, rel=1e-5)
    assert torch.autograd.gradcheck(f, (x,))


def test_total_loss_composition_and_mask():
    d = _sampler().sample(4)
    pred = d["y"]
    tot, sup, ph = total_loss(pred, d["x"], d["y"], d["k"], 2.0, 0.5)
    assert tot.item() == pytest.approx(2 * sup.item() + 0.5 * ph.item(), rel=1e-5)
    assert total_loss(pred, d["x"], d["y"], d["k"], 1.0, 0.0)[0].item() == pytest.approx(sup.item())
    m = torch.tensor([True, False, False, False])
    assert total_loss(pred, d["x"], d["y"], d["k"], 1.0, 0.0, m)[1].item() == pytest.approx(
        (pred[:1] - d["x"][:1]).square().mean().item(), rel=1e-5)


def test_mismatch_changes_only_the_assumed_psf():
    a, b = _sampler().sample(8), _sampler(mismatch={"kind": "scale", "factor": 1.5}).sample(8)
    assert torch.equal(a["y"], b["y"]) and torch.equal(a["k"], b["k"]) and torch.equal(a["k"], a["k_assumed"])
    assert not torch.allclose(b["k"], b["k_assumed"])
    assert physics_loss(b["x"], b["y"], b["k_assumed"]) > physics_loss(b["x"], b["y"], b["k"])


# --- Sampling, model ----------------------------------------------------------

def test_sampler_reproducible_and_subsets_nested():
    a, b = _sampler().sample(4), _sampler().sample(4)
    assert all(torch.equal(a[q], b[q]) for q in a)
    s = [set(subset_indices(250, f, 0)) for f in (0.1, 0.25, 0.5, 1.0)]
    assert [len(u) for u in s] == [25, 62, 125, 250] and s[0] < s[1] < s[2] < s[3]
    st = _sampler(static_pairs=2)
    assert len(st.static[0]) == 8 and st.sample(3)["x"].shape == (3, 1, 64, 64)


def test_registry_runs_are_unique_and_valid():
    from experiments.registry import stages
    from src.train import RUN_DEFAULTS
    seen = {}
    for runs in stages(0.03).values():
        for name, opts in runs.items():
            assert name not in seen and set(opts) <= set(RUN_DEFAULTS)
            seen[name] = str({**RUN_DEFAULTS, **opts})
    assert len(set(seen.values())) == len(seen)  # no configuration is trained twice


def test_unet_starts_as_identity_for_any_size():
    y = torch.rand(2, 1, 61, 70)
    assert torch.equal(UNet((8, 16, 16))(y), y)


# --- Wiener and data consistency ----------------------------------------------

def _circular(x, spec):
    k = psf_tensor([spec])
    return torch.fft.irfft2(torch.fft.rfft2(x) * W.psf_to_otf(k, x.shape[-2:]), s=x.shape[-2:]), k


def test_otf_is_circular_convolution_without_shift():
    x, spec = smooth_image(), {"type": "motion", "length": 9.0, "angle": 45.0}
    y, k = _circular(x, spec)
    assert torch.allclose(crop_border(y, R), blur_valid(x, k), atol=1e-5)
    assert W.psf_to_otf(k, (64, 64))[0, 0, 0, 0].real.item() == pytest.approx(1, abs=1e-6)


def test_wiener_formula_and_inversion():
    x, spec = smooth_image(), {"type": "gaussian", "sigma": 1.0}
    y, k = _circular(x, spec)
    H, K = np.fft.fft2(np.roll(np.pad(k[0, 0].numpy(), (0, 97)), (-R, -R), (0, 1))), 1e-2
    m = y.mean().item()
    ref = np.fft.ifft2(np.conj(H) * np.fft.fft2(y[0, 0].numpy() - m) / (abs(H) ** 2 + K)).real + m
    assert np.allclose(W.wiener(y, k, K, "circular")[0, 0].numpy(), ref, atol=1e-5)
    assert metrics.psnr(W.wiener(y, k, 1e-6, "circular"), x).item() > metrics.psnr(y, x).item() + 15


def test_wiener_improves_realistic_data():
    x, y = degrade(smooth_image(size=286), {"type": "gaussian", "sigma": 2.0}, {"type": "gaussian", "sigma": 0.001}, 0)
    k = psf_tensor([{"type": "gaussian", "sigma": 2.0}])
    assert metrics.psnr(W.wiener(y, k, 1e-3, "edgetaper"), x) > metrics.psnr(y, x) + 1


def test_data_consistency_limits_and_optimality():
    x, spec = smooth_image(), {"type": "gaussian", "sigma": 2.0}
    y, k = _circular(x, spec)
    z = smooth_image(seed=3)
    assert torch.allclose(W.data_consistency(z, y, k, 1e6, "circular"), z, atol=1e-3)
    s = W.data_consistency(z, y, k, 0.05, "circular").double()
    H = lambda u: torch.fft.irfft2(torch.fft.rfft2(u) * W.psf_to_otf(k.double(), (128, 128)), s=(128, 128))
    J = lambda u: ((H(u) - y) ** 2).sum() + 0.05 * ((u - z) ** 2).sum()
    d = torch.randn_like(s) * 1e-2
    assert J(s) <= J(s + d) and J(s) <= J(s - d)


def test_tv_reduces_noise():
    x = torch.zeros(1, 1, 286, 286) + 0.2
    x[..., 100:200, 80:190] = 0.8
    spec = {"type": "defocus", "radius": 3.0}
    gt, y = degrade(x, spec, {"type": "gaussian", "sigma": 0.02}, 0)
    assert metrics.psnr(W.tv_deconv(y, psf_tensor([spec]), 1e-3), gt) > metrics.psnr(y, gt) + 5


# --- Metrics ------------------------------------------------------------------

def test_metrics_match_skimage():
    a = smooth_image(2)
    b = (a + 0.05 * torch.randn(a.shape, generator=torch.Generator().manual_seed(0))).clamp(0, 1)
    for i in range(2):
        p, q = a[i, 0].numpy().astype(float), b[i, 0].numpy().astype(float)
        assert metrics.psnr(a, b)[i].item() == pytest.approx(peak_signal_noise_ratio(p, q, data_range=1), abs=1e-3)
        ref = structural_similarity(p, q, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1)
        assert metrics.ssim(a, b)[i].item() == pytest.approx(ref, abs=1e-4)
