"""Side-by-side reconstructions and error maps on test images.

    python experiments/visualize.py [--image 3 20 41]

Image indices default to the test images at the 20th, 50th and 80th percentile
of Model A's PSNR, a rule fixed in code so that examples are not hand-picked.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.analysis import load, save_fig
from experiments.registry import run_name
from src.degradation import crop_border
from src.evaluate import Evaluator, all_conditions
from src.metrics import psnr, ssim
from src.train import load_model
from src.utils import ROOT, load_config, load_json

SCENES = {"gaussian": "gaussian_s2__g0.01", "motion": "motion_L15_a45__g0.01", "defocus": "defocus_r4__g0.01",
          "noisy": "gaussian_s2__g0.05", "unseen_motion": "motion_L18_a22.5__g0.01"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=int, nargs="*")
    a = ap.parse_args()
    cfg = load_config()
    lam = load_json(ROOT / "results" / "lambda_selection.json")["selected"]
    ev, conds = Evaluator(cfg, lpips=False), all_conditions(cfg)
    A, B = run_name(seed=0), run_name(lam=lam, seed=0)
    nets = {A: load_model(A, ev.device), B: load_model(B, ev.device)}
    methods = [("Blurred", "blurred"), ("Wiener*", "wiener"), ("TV*", "tv"), ("Model A", A), ("Model B", B), ("A + DC*", A + "+dc")]
    if a.image:
        picks = a.image
    else:
        d = load(A)
        order = d[d["condition"].isin(SCENES.values())].groupby("image", sort=False)["psnr"].mean().to_numpy().argsort()
        picks = [int(order[int(q * (len(order) - 1))]) for q in (0.2, 0.5, 0.8)]
    out_dir = ROOT / "results" / "reconstructed_images"
    out_dir.mkdir(parents=True, exist_ok=True)
    for scene, cname in SCENES.items():
        x, y, _ = ev.data(cname, conds[cname])
        recs = {t: ev.reconstruct(m, cname, conds[cname], y, nets.get(m.removesuffix("+dc"))) for t, m in methods}
        fig, axes = plt.subplots(2 * len(picks), len(methods) + 1, figsize=(14.4, 4.3 * len(picks)),
                                 layout="constrained")
        for i, j in enumerate(picks):
            gt = crop_border(x[j:j + 1], ev.border)
            show = lambda ax, im, **k: (ax.imshow(im[0, 0].cpu().numpy(), **k), ax.axis("off"))
            show(axes[2 * i, 0], gt, cmap="gray", vmin=0, vmax=1)
            axes[2 * i, 0].set_title(f"Original ({ev.ids['test'][j]})", fontsize=9, loc="center", fontweight="normal")
            axes[2 * i + 1, 0].axis("off")
            axes[2 * i + 1, 0].text(0.5, 0.5, "Absolute error\n(0 to 0.2)", ha="center", va="center", fontsize=10)
            plt.imsave(out_dir / f"{scene}_{ev.ids['test'][j]}_original.png", gt[0, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            for c, (t, _) in enumerate(methods, start=1):
                r = crop_border(recs[t][j:j + 1].clamp(0, 1), ev.border)
                show(axes[2 * i, c], r, cmap="gray", vmin=0, vmax=1)
                axes[2 * i, c].set_title(f"{t}\n{psnr(r, gt).item():.2f} dB / {ssim(r, gt).item():.3f}", fontsize=9, loc="center",
                                         fontweight="normal")
                show(axes[2 * i + 1, c], (r - gt).abs(), cmap="Blues_r", vmin=0, vmax=0.2)
                tag = t.replace("*", "").replace(" ", "").replace("+", "_")
                plt.imsave(out_dir / f"{scene}_{ev.ids['test'][j]}_{tag}.png", r[0, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        fig.suptitle(f"{cname.replace('__g', ', noise σ=')}    (* uses the true PSF)", fontsize=11)
        save_fig(fig, f"visual_{scene}")
    print("images", picks, [ev.ids["test"][p] for p in picks])


if __name__ == "__main__":
    main()
