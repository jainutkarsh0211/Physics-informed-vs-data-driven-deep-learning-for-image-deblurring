"""Phase 3: choose the boundary treatment and check K for Wiener deconvolution.

Uses validation images only. Writes results/tables/wiener_validation.csv.

    python experiments/validate_wiener.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import wiener as W
from src.degradation import crop_border
from src.evaluate import Evaluator
from src.metrics import psnr
from src.psf import psf_name
from src.utils import ROOT, load_config

if __name__ == "__main__":
    cfg = load_config()
    ev, rows = Evaluator(cfg, lpips=False), []
    for psf in cfg["eval"]["noise_psfs"]:
        for sigma in (0.0, 0.01, 0.03):
            cond = {"psf": psf, "noise": {"type": "gaussian", "sigma": sigma}}
            x, y, k = ev.data(f"wv_{psf_name(psf)}_{sigma}", cond, "val")
            for b in W.BOUNDARIES:
                for K in cfg["classical"]["K_grid"]:
                    out = W.wiener(y, k, K, b).clamp(0, 1)
                    rows.append(dict(psf=psf_name(psf), noise=sigma, boundary=b, K=K, psnr_full=psnr(out, x).mean().item(),
                                     psnr_inner=psnr(crop_border(out, 15), crop_border(x, 15)).mean().item(),
                                     psnr_input=psnr(crop_border(y, 15), crop_border(x, 15)).mean().item()))
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "tables" / "wiener_validation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.4f")
    best = df.loc[df.groupby(["psf", "noise", "boundary"], sort=False)["psnr_inner"].idxmax()]
    print(best.to_string(index=False, float_format="%.4g"))
