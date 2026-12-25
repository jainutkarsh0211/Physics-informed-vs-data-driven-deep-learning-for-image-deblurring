"""Is the TV baseline converged, and is its tuning grid wide enough?

    python experiments/check_tv_convergence.py

Uses 8 validation images on the CPU. For a few conditions it reports validation
PSNR over a wide range of weights, for several ADMM iteration counts.
Writes results/tables/tv_convergence.csv.
"""
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import center_crops, load_split
from src.degradation import condition_seed, crop_border, degrade, psf_tensor
from src.metrics import psnr
from src.utils import ROOT, load_config
from src.wiener import tv_deconv

CONDITIONS = {
    "gaussian_s2 noise 0": ({"type": "gaussian", "sigma": 2.0}, 0.0),
    "gaussian_s2 noise 0.01": ({"type": "gaussian", "sigma": 2.0}, 0.01),
    "motion_L15_a45 noise 0.01": ({"type": "motion", "length": 15.0, "angle": 45.0}, 0.01),
    "motion_L15_a45 noise 0.08": ({"type": "motion", "length": 15.0, "angle": 45.0}, 0.08),
}
GRID = (1e-6, 1e-5, 3e-5, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


def main():
    torch.set_num_threads(4)
    cfg = load_config()
    sharp = center_crops(load_split(cfg, "val")[0][:8], cfg["eval"]["crop"])
    rows = []
    for name, (psf, s) in CONDITIONS.items():
        x, y = degrade(sharp, psf, {"type": "gaussian", "sigma": s}, condition_seed(name))
        k = psf_tensor([psf], sharp.device)
        for it in (60, 200, 600):
            r = {"condition": name, "iterations": it}
            for lam in GRID:
                out = tv_deconv(y, k, lam, iters=it).clamp(0, 1)
                r[f"{lam:g}"] = psnr(crop_border(out, 15), crop_border(x, 15)).mean().item()
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / "tv_convergence.csv", index=False, float_format="%.3f")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
