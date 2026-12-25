"""Where in the spectrum does each model make its errors?

For an unbiased view of how the physics loss acts, the reconstruction error
e = x_hat - x is split by the blur's own transfer function |H(f)|^2:

    preserved     |H|^2 >= 0.1      the blur keeps the information
    attenuated    1e-3 <= |H|^2 < 0.1
    destroyed     |H|^2 < 1e-3      effectively the null space of H

The physics loss weights errors by |H|^2, so it can act on the first band only.
It also reports the correlation between H e and the noise n: a model that fits
the noise in y has a positive correlation.

    python experiments/spectral_analysis.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.registry import SEEDS, run_name
from src import wiener as W
from src.degradation import blur_valid, crop_border
from src.evaluate import Evaluator, all_conditions
from src.train import load_model
from src.utils import ROOT, load_config, load_json

BANDS = (("preserved", 0.1, 2.0), ("attenuated", 1e-3, 0.1), ("destroyed", -1.0, 1e-3))


@torch.no_grad()
def analyse(ev, name, cond, method, model=None):
    x, y, k = ev.data(name, cond)
    out = ev.reconstruct(method, name, cond, y, model)
    e = crop_border(out - x, 15).double()
    n = e.shape[-1]
    w = torch.hann_window(n, periodic=False, device=e.device, dtype=torch.float64)
    w2 = w[:, None] * w[None]
    P = torch.fft.fft2(e * w2).abs().square().mean(dim=(0, 1)) / (w2.square().sum() * n * n)
    full = torch.zeros(1, 1, n, n, device=e.device, dtype=torch.float64)
    s = k.shape[-1]
    full[..., :s, :s] = k.double()
    H2 = torch.fft.fft2(full)[0, 0].abs().square()
    r = {b: P[(H2 >= lo) & (H2 < hi)].sum().item() for b, lo, hi in BANDS}
    noise = crop_border(y - blur_valid(ev.sharp["test"], k), 15).flatten(1)
    He = blur_valid(out - x, k).flatten(1)
    r["corr_He_noise"] = torch.nn.functional.cosine_similarity(He - He.mean(1, keepdim=True), noise - noise.mean(1, keepdim=True)).mean().item()
    r["residual"] = (He - noise).square().mean().item()
    r["fraction_of_spectrum_destroyed"] = (H2 < 1e-3).double().mean().item()
    return r


def main():
    cfg = load_config()
    lam = load_json(ROOT / "results" / "lambda_selection.json")["selected"]
    ev, conds = Evaluator(cfg, lpips=False), all_conditions(cfg)
    names = [f"{p}__g0.01" for p in ("gaussian_s2", "motion_L15_a45", "defocus_r4")]
    variants = {"Blurred input": ["blurred"], "Wiener": ["wiener"],
                "A": [run_name(seed=s) for s in SEEDS]}
    for l in sorted({lam, 1.0, 10.0}):
        variants[f"B, lambda={l:g}"] = [run_name(lam=l, seed=s) for s in SEEDS]
    variants["B, lambda=10, target Hx"] = [run_name(lam=10.0, seed=s, suffix="_clean") for s in SEEDS[:2]]
    variants["Physics only"] = ["mixed_f100_physonly_s0"]
    variants["A + DC"] = [run_name(seed=s) + "+dc" for s in SEEDS]
    rows = []
    for v, runs in variants.items():
        for m in runs:
            base = m.removesuffix("+dc")
            net = None if m in ("blurred", "wiener") else (ROOT / "checkpoints" / base / "model.pt")
            if net is not None and not net.exists():
                print("[skip]", m)
                continue
            model = load_model(base, ev.device) if net is not None else None
            for n in names:
                rows.append({"variant": v, "run": m, "condition": n, **analyse(ev, n, conds[n], m, model)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / "spectral_error.csv", index=False, float_format="%.6g")
    t = df.drop(columns="run").groupby(["condition", "variant"], sort=False).mean()
    t[["preserved", "attenuated", "destroyed", "residual"]] *= 1e4
    print("error energy per band and residual, x1e-4\n", t.round(3).to_string())
    plot(df)


def plot(df):
    import matplotlib.pyplot as plt
    from experiments.analysis import MUTED, save_fig
    order = [v for v in ("A", *sorted({v for v in df["variant"] if v.startswith("B, lambda=") and "Hx" not in v},
                                      key=lambda s: float(s.split("=")[1])), "Physics only", "Wiener", "A + DC") if v in set(df["variant"])]
    titles = {"gaussian_s2__g0.01": "Gaussian σ=2", "motion_L15_a45__g0.01": "Motion L=15, 45°", "defocus_r4__g0.01": "Defocus R=4"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    cols = {"preserved": "#1757ac", "attenuated": "#519ced", "destroyed": "#b6d5f8"}
    for ax, (c, t) in zip(axes, titles.items()):
        d = 1e4 * df[df["condition"] == c].groupby("variant")[list(cols)].mean().reindex(order)
        left = np.zeros(len(d))
        for b, col in cols.items():
            ax.barh(range(len(d)), d[b], 0.6, left=left, color=col, label=f"{b} by the blur", edgecolor="white", lw=1.2)
            left += d[b].to_numpy()
        for i, v in enumerate(left):
            ax.annotate(f"{v:.0f}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, color=MUTED)
        ax.set_yticks(range(len(d)), [o.replace("lambda", "λ") for o in order])
        ax.invert_yaxis()
        ax.set(title=t, xlabel="Error energy (×$10^{-4}$)")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    save_fig(fig, "spectral_error")


if __name__ == "__main__":
    main()
