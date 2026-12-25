"""Aggregate cached per-image results into tables and plots (no GPU, no training).

    python experiments/analysis.py

Reads results/per_image/*.csv.gz and checkpoints/*/history.json; writes
results/tables/*.csv and results/plots/*.png. Anything whose runs are missing is
skipped with a message, never filled in.
"""
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.registry import LAMBDAS, MISMATCHES, SEEDS, STRONG, run_name, stages
from src.degradation import noise_name
from src.evaluate import all_conditions
from src.psf import KERNEL_SIZE, build_psf, expand_families, psf_name
from src.utils import ROOT, load_config, load_json

TAB, PLOT = ROOT / "results" / "tables", ROOT / "results" / "plots"
CFG = load_config()
COND = all_conditions(CFG)
GROUPS = ("seen", "interpolated", "extrapolated")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# fixed colour, marker and dash per method, so identity never relies on colour alone
STYLE = {"Blurred input": ("#8a8a8a", "x", ":"), "Model A (data-driven)": ("#257de0", "o", "-"),
         "Model B (physics loss)": ("#f47230", "s", "--"), "Model B, λ=1": ("#ee7fac", "*", "--"),
         "Wiener (known PSF)": ("#00b894", "^", "-"),
         "TV (known PSF)": ("#f2a600", "v", "-."), "Model A + DC (known PSF)": ("#6a4ce2", "D", "-"),
         "Model B + DC (known PSF)": ("#ec4647", "P", "--")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 170, "savefig.bbox": "tight"})


@lru_cache(None)
def load(method):
    p = ROOT / "results" / "per_image" / f"{method}.csv.gz"
    return pd.read_csv(p) if p.exists() else None


def conds(tag, family=None):
    return [n for n, c in COND.items() if tag in c["tags"] and (family is None or c["psf"]["type"] == family)]


def seed_means(names, conditions, metric="psnr"):
    """One mean per seed over images and conditions; None if a run is missing."""
    out = []
    for n in names:
        d = load(n)
        if d is None or metric not in d:
            return None
        d = d[d["condition"].isin(conditions)]
        if d[metric].isna().any():
            return None
        if d["condition"].nunique() < len(conditions):
            return None
        out.append(d[metric].mean())
    return np.array(out)


def paired(a_names, b_names, conditions, metric="psnr", n_boot=2000):
    """B - A with matching seeds.

    ci: bootstrap over seeds and test images. With 3 seeds it is too narrow.
    t:  95% t-interval over the per-seed means (test images fixed). This is the
        conservative one, and the one claims in the report rest on.
    """
    m = []
    for a, b in zip(a_names, b_names):
        da, db = load(a), load(b)
        if da is None or db is None:
            return None
        da, db = (d[d["condition"].isin(conditions)] for d in (da, db))
        # refuse partial data: every condition must be present in both runs
        if min(da["condition"].nunique(), db["condition"].nunique()) < len(conditions):
            return None
        if metric not in da or metric not in db or da[metric].isna().any() or db[metric].isna().any():
            return None
        pa, pb = (d.groupby("image")[metric].mean() for d in (da, db))
        m.append((pb - pa).to_numpy())
    m, rng = np.stack(m), np.random.default_rng(0)
    s, i = m.shape
    boot = [m[rng.integers(s, size=s)][:, rng.integers(i, size=i)].mean() for _ in range(n_boot)]
    v = m.mean(1)
    h = stats.t.ppf(0.975, s - 1) * v.std(ddof=1) / np.sqrt(s) if s > 1 else np.nan
    return {"diff": m.mean(), "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
            "t_low": v.mean() - h, "t_high": v.mean() + h, "seeds": s, "seed_diffs": " ".join(f"{v:+.4f}" for v in m.mean(1))}


def ci(p, d=3):
    return {"boot_ci": f"[{p['ci_low']:+.{d}f}, {p['ci_high']:+.{d}f}]",
            "t_ci": f"[{p['t_low']:+.{d}f}, {p['t_high']:+.{d}f}]" if p["seeds"] > 1 else "one seed"}


def ms(v, d=2):
    return "" if v is None else f"{v.mean():.{d}f}" + (f" ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else "")


def save_table(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(TAB / f"{name}.csv", index=False, float_format="%.4f")
    print(f"\n## {name}\n{df.to_string(index=False, float_format=lambda v: f'{v:.3f}')}")
    return df


def save_fig(fig, name):
    fig.savefig(PLOT / f"{name}.png", facecolor="white")
    plt.close(fig)


def headline(lam):
    f = lambda l, s="": [run_name(lam=l, seed=k) + s for k in SEEDS]
    return {"Blurred input": ["blurred"], "Wiener (known PSF)": ["wiener"], "TV (known PSF)": ["tv"],
            "Model A (data-driven)": f(0.0), "Model B (physics loss)": f(lam), "Model B, λ=1": f(STRONG),
            "Model A + DC (known PSF)": f(0.0, "+dc"), "Model B + DC (known PSF)": f(lam, "+dc")}


def line(ax, x, series, label, **kw):
    """Mean over seeds with a +-1 SD band."""
    c, mk, ls = STYLE[label]
    m = np.array([v.mean() for v in series])
    sd = np.array([v.std(ddof=1) if len(v) > 1 else 0 for v in series])
    ax.plot(x, m, color=c, marker=mk, ls=ls, lw=1.8, ms=5.5, label=label, **kw)
    if sd.any():
        ax.fill_between(x, m - sd, m + sd, color=c, alpha=0.15, lw=0)


# --- Tables and figures -------------------------------------------------------

def main_table(lam):
    rows, H = [], headline(lam)
    for label, names in H.items():
        r = {"method": label}
        for g in GROUPS:
            for met, d in (("psnr", 2), ("ssim", 3), ("lpips", 3), ("mse", 5)):
                r[f"{g}_{met}"] = ms(seed_means(names, conds(g), met), d)
        rows.append(r)
    save_table(rows, "main_comparison")
    rows = []
    for l, lab in ((lam, "Model B (physics loss)"), (STRONG, "Model B, λ=1")):
        for tag in (*GROUPS, "blur_strength", "noise", "poisson"):
            for met in ("psnr", "ssim", "lpips", "residual"):
                p = paired(H["Model A (data-driven)"], H[lab], conds(tag), met)
                if p:
                    rows.append({"lambda": l, "conditions": tag, "metric": met, **p})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "paired_B_minus_A.csv", index=False, float_format="%.6f")
    print("\n## paired_B_minus_A\n", df.to_string(index=False))


def validation_noise_power():
    """Residual |Hx - y|^2 of the ground truth on the fixed validation set."""
    import torch
    from src.physics_loss import physics_loss
    from src.train import build_validation
    x, y, k = build_validation(CFG, "mixed", torch.device("cpu"))
    return float(np.mean([physics_loss(x[i:i + 1], y[i:i + 1], k[i:i + 1]).item() for i in range(len(x))]))


def sweep(lam):
    rows = []
    for l in (0.0, *LAMBDAS):
        names = [run_name(lam=l, seed=s) for s in SEEDS]
        if any(load(n) is None for n in names):
            print(f"[skip] sweep lambda={l}")
            continue
        h = [load_json(ROOT / "checkpoints" / n / "history.json")[-1] for n in names]
        r = {"lambda": l, "val_psnr": np.mean([k["val_psnr"] for k in h]), "val_sd": np.std([k["val_psnr"] for k in h], ddof=1),
             "val_residual_x1e4": 1e4 * np.mean([k["val_physics"] for k in h])}
        for g in GROUPS:
            r[f"test_{g}"] = ms(seed_means(names, conds(g)))
        rows.append(r)
    if load("mixed_f100_physonly_s0") is not None:
        h = load_json(ROOT / "checkpoints" / "mixed_f100_physonly_s0" / "history.json")[-1]
        rows.append({"lambda": "physics only", "val_psnr": h["val_psnr"], "val_residual_x1e4": 1e4 * h["val_physics"],
                     **{f"test_{g}": ms(seed_means(["mixed_f100_physonly_s0"], conds(g))) for g in GROUPS}})
    df = save_table(rows, "lambda_sweep")
    d = df[df["lambda"] != "physics only"]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.1))
    x = np.arange(len(d))
    ax[0].errorbar(x, d["val_psnr"].astype(float), d["val_sd"].astype(float), color=STYLE["Model B (physics loss)"][0],
                   marker="s", lw=1.8, capsize=3)
    ax[0].axhline(float(d["val_psnr"].iloc[0]), color=STYLE["Model A (data-driven)"][0], lw=1.2, ls=":")
    ax[0].annotate("Model A", (x[-1], float(d["val_psnr"].iloc[0])), xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED)
    ax[0].set(ylabel="Validation PSNR (dB)", title="Reconstruction quality")
    ax[1].plot(x, d["val_residual_x1e4"].astype(float), color=STYLE["Model B (physics loss)"][0], marker="s", lw=1.8)
    npow = 1e4 * validation_noise_power()
    ax[1].axhline(npow, color=MUTED, lw=1, ls="--")
    print(f"validation noise power {npow:.3f}e-4")
    ax[1].annotate("true noise power", (x[-1], npow), xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED)
    ax[1].set(ylabel=r"$\|H\hat{x}-y\|^2$ per pixel (×$10^{-4}$)", title="Data misfit")
    for a in ax:
        a.set_xticks(x, [f"{l:g}" for l in d["lambda"].astype(float)])
        a.set_xlabel(r"Physics weight $\lambda_2$ ($\lambda_1=1$)")
    fig.tight_layout()
    save_fig(fig, "lambda_sweep")


def curves(lam):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    for label, l in (("Model A (data-driven)", 0.0), ("Model B (physics loss)", lam)):
        hs = [load_json(ROOT / "checkpoints" / run_name(lam=l, seed=s) / "history.json") for s in SEEDS]
        x = [r["step"] for r in hs[0]]
        for a, key, f in ((ax[0], "sup", 1e3), (ax[1], "val_mse", 1e3), (ax[2], "val_psnr", 1)):
            line(a, x, [np.array([h[i][key] * f for h in hs]) for i in range(len(x))], label)
    for a, t, yl in zip(ax, ("Training: supervised loss", "Validation loss", "Validation PSNR"),
                        ("MSE (×$10^{-3}$)", "MSE (×$10^{-3}$)", "PSNR (dB)")):
        a.set(title=t, ylabel=yl, xlabel="Training step")
    ax[0].legend()
    fig.tight_layout()
    save_fig(fig, "training_curves")


def blur_strength(lam):
    sig = CFG["eval"]["gaussian_sigmas"]
    base = noise_name({"type": "gaussian", "sigma": CFG["eval"]["base_noise"]})
    names = [f"gaussian_s{s:g}__{base}" for s in sig]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5))
    rows = {(m, s): {"metric": m, "sigma": s} for m in ("psnr", "ssim") for s in sig}
    for label, runs in headline(lam).items():
        for a, met in zip(ax, ("psnr", "ssim")):
            v = [seed_means(runs, [n], met) for n in names]
            if any(q is None for q in v):
                continue
            for s, q in zip(sig, v):
                rows[(met, s)][label] = ms(q, 2 if met == "psnr" else 3)
            if label not in ("Model B + DC (known PSF)", "Model B, λ=1"):
                line(a, sig, v, label)
    for a, t in zip(ax, ("PSNR (dB)", "SSIM")):
        a.set(xlabel=r"Gaussian blur $\sigma$ (pixels)", ylabel=t, title=f"{t.split()[0]} vs blur strength")
        for s in (1, 2, 3):
            a.axvline(s, color=GRID, lw=5, zorder=0)
    ax[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.07, -0.03, "Grey bars mark blur strengths present in training. Bands: ±1 SD over 3 seeds.", color=MUTED, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "ssim_psnr_vs_blur_strength")
    save_table(list(rows.values()), "expA_blur_strength")


def noise(lam):
    e = CFG["eval"]
    fams = [psf_name(p) for p in e["noise_psfs"]]
    levels = [("gaussian", "sigma", s) for s in e["noise_sigmas"]] + [("poisson", "peak", p) for p in e["poisson_peaks"]]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5))
    rows = [{"noise": noise_name({"type": t, k: v})} for t, k, v in levels]
    for label, runs in headline(lam).items():
        for a, met in zip(ax, ("psnr", "ssim")):
            v = [seed_means(runs, [f"{f}__{noise_name({'type': t, k: q})}" for f in fams], met) for t, k, q in levels]
            if any(q is None for q in v):
                continue
            for r, q in zip(rows, v):
                r[f"{label} {met}"] = ms(q, 2 if met == "psnr" else 3)
            if label not in ("Model B + DC (known PSF)", "Model B, λ=1"):
                line(a, e["noise_sigmas"], v[: len(e["noise_sigmas"])], label)
    for a, t in zip(ax, ("PSNR (dB)", "SSIM")):
        a.axvspan(*CFG["train"]["noise_sigma"], color=GRID, alpha=0.6, lw=0, zorder=0)
        a.set(xlabel=r"Noise standard deviation $\sigma_n$", ylabel=t, title=f"{t.split()[0]} vs noise level")
    ax[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.07, -0.03, "Shaded: noise range seen in training. Mean of Gaussian σ=2, motion L=15 45°, defocus R=4.", color=MUTED, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "psnr_vs_noise")
    save_table(rows, "expB_noise")


def generalization(lam):
    rows, H = [], headline(lam)
    for g in GROUPS:
        for fam in ("gaussian", "motion", "defocus"):
            c = conds(g, fam)
            r = {"group": g, "family": fam, **{k: ms(seed_means(v, c)) for k, v in H.items()}}
            p = paired(H["Model A (data-driven)"], H["Model B (physics loss)"], c)
            rows.append(r | ({"B-A": p["diff"], **ci(p)} if p else {}))
    save_table(rows, "expC_unseen_psf")
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    show = [k for k in H if k not in ("Model B + DC (known PSF)", "Model B, λ=1")]
    w, inp = 0.155, {g: seed_means(["blurred"], conds(g))[0] for g in GROUPS}
    for j, k in enumerate(show[1:]):
        v = [seed_means(H[k], conds(g)) for g in GROUPS]
        if any(q is None for q in v):
            continue
        gain = [q - inp[g] for q, g in zip(v, GROUPS)]
        x = np.arange(3) + (j - 2) * (w + 0.015)
        ax.bar(x, [q.mean() for q in gain], w, color=STYLE[k][0], label=k, hatch="//" if "Model B" in k else None, edgecolor="white", lw=0)
        for xi, q in zip(x, gain):
            ax.annotate(f"{q.mean():.2f}", (xi, max(q.mean(), 0)), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(3), ["Seen PSFs", "Unseen, interpolated", "Unseen, extrapolated"])
    ax.set(ylabel="PSNR gain over blurred input (dB)", title="Generalisation to unseen PSFs")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="x", visible=False)
    save_fig(fig, "generalization_unseen_psf")


def blur_types(lam):
    rows = []
    fams = ("gaussian", "motion", "defocus")
    for reg in ("gaussian", "motion", "mixed"):
        A, B, S = ([run_name(reg, lam=l, seed=s) for s in SEEDS] for l in (0.0, lam, STRONG))
        for fam in fams:
            c = conds("seen", fam)
            a, b, p = seed_means(A, c), seed_means(B, c), paired(A, B, c)
            if a is None or b is None:
                print(f"[skip] blur types {reg}->{fam}")
                continue
            inp = seed_means(["blurred"], c)[0]
            rows.append({"trained_on": reg, "tested_on": fam, "blurred": inp, "A": ms(a), "B": ms(b), "A_gain": a.mean() - inp,
                         "B_gain": b.mean() - inp, "B-A": p["diff"], **ci(p)})
            q = paired(A, S, c) if seed_means(S, c) is not None else None
            if q:
                rows[-1] |= {"B(λ=1)-A": q["diff"], **{f"{k}(λ=1)": v for k, v in ci(q).items()}}
    if not rows:
        return
    df = save_table(rows, "expD_blur_types")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.0))
    lim = max(df["A_gain"].abs().max(), df["B_gain"].abs().max())
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#ec4647", "#eeeeee", "#257de0"])
    for a, k, t in zip(ax, ("A_gain", "B_gain"), ("Model A (data-driven)", "Model B (physics loss)")):
        m = df.pivot(index="trained_on", columns="tested_on", values=k).reindex(index=["gaussian", "motion", "mixed"], columns=fams)
        a.imshow(m, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iloc[i, j]
                a.text(j, i, f"{v:+.2f}", ha="center", va="center", color="white" if abs(v) > 0.65 * lim else INK)
        a.set_xticks(range(3), fams)
        a.set_yticks(range(m.shape[0]), m.index)
        a.set(xlabel="Tested on", ylabel="Trained on", title=t)
        a.grid(False)
    fig.suptitle("PSNR change relative to the blurred input (dB)", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    save_fig(fig, "blur_type_transfer")


def data_efficiency(lam):
    fr, rows = (0.1, 0.25, 0.5, 1.0), []
    for f in fr:
        A, B, S = ([run_name(fraction=f, lam=l, seed=s) for s in SEEDS] for l in (0.0, lam, STRONG))
        for g in GROUPS:
            for met in ("psnr", "ssim"):
                a, b, p = seed_means(A, conds(g), met), seed_means(B, conds(g), met), paired(A, B, conds(g), met)
                if p:
                    rows.append({"fraction": f, "images": round(250 * f), "group": g, "metric": met, "A": ms(a, 3), "B": ms(b, 3),
                                 "B-A": p["diff"], **ci(p), "seed_diffs": p["seed_diffs"]})
                q = paired(A, S, conds(g), met) if p and seed_means(S, conds(g), met) is not None else None
                if q:
                    rows[-1] |= {"B(λ=1)": ms(seed_means(S, conds(g), met), 3), "B(λ=1)-A": q["diff"],
                                 **{f"{k}(λ=1)": v for k, v in ci(q).items()}}
    df = save_table(rows, "expE_data_efficiency")
    if df["fraction"].nunique() < 4:
        return
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for a, met, t in zip(ax, ("psnr", "ssim"), ("PSNR (dB)", "SSIM")):
        for label, l in (("Model A (data-driven)", 0.0), ("Model B (physics loss)", lam), ("Model B, λ=1", STRONG)):
            if load(run_name(fraction=0.1, lam=l)) is None:
                continue
            line(a, [100 * f for f in fr], [seed_means([run_name(fraction=f, lam=l, seed=s) for s in SEEDS], conds("seen"), met)
                                            for f in fr], label)
        a.set_xscale("log")
        a.set_xticks([10, 25, 50, 100], ["10%\n(25)", "25%\n(62)", "50%\n(125)", "100%\n(250)"])
        a.minorticks_off()
        a.set(xlabel="Share of training images (count)", ylabel=t, title=f"{t.split()[0]} vs training-set size")
    ax[0].legend(loc="lower right")
    fig.tight_layout()
    save_fig(fig, "performance_vs_dataset_size")


def mismatch(lam):
    rows, two = [], SEEDS[:2]
    names = {"correct": None, **MISMATCHES}
    for l in (STRONG, lam):
        ref = [run_name(lam=l, seed=s) for s in two]
        for m in names:
            r = ref if m == "correct" else [run_name(lam=l, seed=s, suffix=f"_{m}") for s in two]
            v = seed_means(r, conds("seen"))
            if v is None:
                continue
            A = [run_name(seed=s) for s in two]
            p, q = paired(A, r, conds("seen")), paired(A, r, conds("extrapolated"))
            rows.append({"lambda": l, "assumed_psf": m, "seen_psnr": ms(v), "vs_A": p["diff"],
                         **ci(p), "seed_diffs": p["seed_diffs"], "extrap_vs_A": q["diff"]})
        if l == lam == STRONG:
            break
    df = save_table(rows, "expF_mismatch_training").drop_duplicates(["lambda", "assumed_psf"])
    inf = []
    for label, base in (("Wiener (known PSF)", "wiener"), ("Model A + DC (known PSF)", run_name() + "+dc"),
                        ("Model B + DC (known PSF)", run_name(lam=lam) + "+dc")):
        for m in names:
            v = seed_means([base if m == "correct" else f"{base}@{m}"], conds("seen"))
            if v is not None:
                inf.append({"method": label, "assumed_psf": m, "seen_psnr": v[0]})
    inf = save_table(inf, "expF_mismatch_inference")
    order = ["scale0.5", "scale0.75", "correct", "scale1.5", "scale2", "gaussfam", "delta"]
    pretty = ["0.5×\nwidth", "0.75×", "correct", "1.5×", "2×\nwidth", "wrong\nfamily", "no blur\n(H = I)"]
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.4))
    d = df[df["lambda"] == STRONG].set_index("assumed_psf").reindex(order)
    ax[0].bar(range(len(order)), d["vs_A"], 0.55, color=STYLE["Model B (physics loss)"][0])
    for i, v in enumerate(d["vs_A"]):
        if np.isfinite(v):
            ax[0].annotate(f"{v:+.2f}", (i, v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points", ha="center", fontsize=8)
    ax[0].axhline(0, color=MUTED, lw=0.8)
    ax[0].margins(y=0.18)
    ax[0].set(ylabel="PSNR change vs Model A (dB)", title=rf"Wrong PSF in the training loss ($\lambda_2$={STRONG:g})")
    blur = seed_means(["blurred"], conds("seen"))[0]
    if len(inf):
        for label in inf["method"].unique():
            if "Model B" in label:
                continue
            v = inf[inf["method"] == label].set_index("assumed_psf").reindex(order)["seen_psnr"]
            ax[1].plot(range(len(order)), v, color=STYLE[label][0], marker=STYLE[label][1], ls="none", ms=8, label=label)
    ax[1].axhline(blur, color=MUTED, ls=":", lw=1.2, label="Blurred input")
    a_ref = seed_means([run_name()], conds("seen"))[0]
    ax[1].axhline(a_ref, color=STYLE["Model A (data-driven)"][0], lw=1.2, label="Model A (no PSF used)")
    ax[1].set(ylabel="PSNR (dB)", title="Wrong PSF at inference")
    ax[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    for a in ax:
        a.set_xticks(range(len(order)), pretty)
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    save_fig(fig, "forward_model_mismatch")


def ablations(lam):
    f = lambda n, **k: [run_name(seed=s, **k) for s in SEEDS[:n]]
    A10 = f(3, fraction=0.1)
    sets = [("Physics target Hx instead of y, λ=1", f(2, lam=1.0, suffix="_clean"), f(2), "A, 100% labels"),
            ("Physics target y, λ=1", f(2, lam=1.0), f(2), "A, 100% labels"),
            ("Physics target Hx instead of y, λ=10", f(2, lam=10.0, suffix="_clean"), f(2), "A, 100% labels"),
            ("Physics target y, λ=10", f(2, lam=10.0), f(2), "A, 100% labels"),
            ("Semi-supervised 10% labels + 90% physics only, λ=0.1", f(3, fraction=0.1, lam=0.1, suffix="_semi"), A10, "A, 10% labels"),
            ("Semi-supervised 10% labels + 90% physics only, λ=1", f(3, fraction=0.1, lam=1.0, suffix="_semi"), A10, "A, 10% labels"),
            ("Reference: 100% labels, λ=0", f(3), A10, "A, 10% labels"),
            (f"Stored pairs (200 fixed), λ={lam:g}", f(3, fraction=0.1, lam=lam, suffix="_static"), f(3, fraction=0.1, suffix="_static"), "A, stored pairs"),
            ("Stored vs on-the-fly pairs, λ=0", f(3, fraction=0.1, suffix="_static"), A10, "A, 10% labels"),
            ("Stored pairs (200 fixed), λ=1", f(3, fraction=0.1, lam=1.0, suffix="_static"), f(3, fraction=0.1, suffix="_static"), "A, stored pairs"),
            ("Semi-supervised, λ=0 (8 labelled patches per batch)", f(3, fraction=0.1, suffix="_semi"), A10, "A, 10% labels"),
            ("Semi-supervised, λ=0.1, same labelled batch", f(3, fraction=0.1, lam=0.1, suffix="_semi"), f(3, fraction=0.1, suffix="_semi"), "semi, λ=0"),
            ("Semi-supervised, λ=1, same labelled batch", f(3, fraction=0.1, lam=1.0, suffix="_semi"), f(3, fraction=0.1, suffix="_semi"), "semi, λ=0"),
            ("Stored pairs + measurements, λ=0.1", f(3, fraction=0.1, lam=0.1, suffix="_semistatic"), f(3, fraction=0.1, suffix="_semistatic"), "stored pairs, λ=0"),
            ("Stored pairs + measurements, λ=1", f(3, fraction=0.1, lam=1.0, suffix="_semistatic"), f(3, fraction=0.1, suffix="_semistatic"), "stored pairs, λ=0"),
            (f"4x longer training, λ={lam:g}", f(3, lam=lam, suffix="_long"), f(3, suffix="_long"), "A, 4x longer"),
            ("4x longer training, λ=1", f(3, lam=1.0, suffix="_long"), f(3, suffix="_long"), "A, 4x longer"),
            ("4x longer training, 10% images, λ=1", f(3, fraction=0.1, lam=1.0, suffix="_long"), f(3, fraction=0.1, suffix="_long"), "A, 10% images, 4x longer"),
            ("4x longer training, 10% vs 100% images, λ=0", f(3, fraction=0.1, suffix="_long"), f(3, suffix="_long"), "A, 4x longer"),
            ("4x longer training, λ=0", f(3, suffix="_long"), f(3), "A, 100% labels")]
    rows = []
    for name, r, ref, rl in sets:
        p = paired(ref, r, conds("seen"))
        if p is None or seed_means(r, conds("seen")) is None:
            print(f"[skip] {name}")
            continue
        q, z = paired(ref, r, conds("extrapolated")), paired(ref, r, conds("seen"), "ssim")
        rows.append({"variant": name, "seeds": len(r), "seen_psnr": ms(seed_means(r, conds("seen"))), "reference": rl, "diff": p["diff"],
                     **ci(p), "seed_diffs": p["seed_diffs"], "extrap_diff": q["diff"], "ssim_diff": z["diff"]})
    if rows:
        save_table(rows, "ablations")


def regimes(lam):
    """B - A in every training regime, one dot per seed: the central question on one page."""
    f = lambda n=3, **k: [run_name(seed=s, **k) for s in SEEDS[:n]]
    regs = [("Main setup, 5000 steps", None),
            ("250 images", dict()), ("125 images", dict(fraction=0.5)), ("62 images", dict(fraction=0.25)),
            ("25 images", dict(fraction=0.1)), ("Gaussian blur only", dict(regime="gaussian")),
            ("Motion blur only", dict(regime="motion")),
            ("4× longer training", None),
            ("250 images, 20000 steps", dict(suffix="_long")), ("25 images, 20000 steps", dict(fraction=0.1, suffix="_long")),
            ("200 stored pairs, 5000 steps", None),
            ("pairs only", dict(fraction=0.1, suffix="_static")),
            ("+ unlabelled measurements", dict(fraction=0.1, suffix="_semistatic"))]
    rows, fams = [], {"gaussian": "gaussian", "motion": "motion"}
    for name, k in regs:
        for l in (lam, 0.1, STRONG):
            for met in ("psnr", "ssim"):
                for g in GROUPS:
                    # regime-specific models are judged on the blur family they were trained for
                    c = conds(g, fams.get((k or {}).get("regime"))) if k is not None else []
                    p = paired(f(**k), f(lam=l, **k), c, met) if k is not None else None
                    if p:
                        rows.append({"regime": name, "lambda": l, "metric": met, "conditions": g, "A": seed_means(f(**k), c, met).mean(),
                                     "B": seed_means(f(lam=l, **k), c, met).mean(), "B-A": p["diff"], **ci(p, 4), "seed_diffs": p["seed_diffs"]})
    df = save_table(rows, "regimes_B_minus_A")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.2), sharey=True)
    for ax, met, unit in zip(axes, ("psnr", "ssim"), ("PSNR difference, B − A (dB)", "SSIM difference, B − A")):
        ax.axvline(0, color=MUTED, lw=1)
        for i, (name, k) in enumerate(regs):
            for l, lab, off in ((lam, "Model B (physics loss)", -0.17), (STRONG, "Model B, λ=1", 0.17)):
                d = df[(df["regime"] == name) & (df["lambda"] == l) & (df["metric"] == met) & (df["conditions"] == "seen")]
                if k is None or d.empty:
                    continue
                v = [float(q) for q in d["seed_diffs"].iloc[0].split()]
                c, mk, _ = STYLE[lab]
                ax.plot(v, [i + off] * len(v), ls="none", marker="o", ms=4, color=c, alpha=0.45, mec="none")
                ax.plot(np.mean(v), i + off, ls="none", marker=mk, ms=10 if mk == "*" else 7, color=c, mec="white", mew=0.8,
                        label=f"λ={l:g}" if i == 1 else None)
        ax.set(xlabel=unit)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(regs)), [n for n, _ in regs])
    for t, (_, k) in zip(axes[0].get_yticklabels(), regs):
        if k is None:
            t.set_fontweight("bold")
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), title="Physics weight")
    fig.suptitle("Effect of the physics loss in every training regime (seen PSFs)", x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.02, -0.02, "Large marker: mean. Small dots: single seeds. Right of zero favours the physics loss. "
             "Some rows were added after the first results; see the run list in final_report.md.", color=MUTED, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "regimes_B_minus_A")


def resources(lam):
    rows = []
    for st, runs in stages(lam).items():
        r = [load_json(p) for p in (ROOT / "checkpoints" / n / "resources.json" for n in runs) if p.exists()]
        if r:
            rows.append({"stage": st, "runs": len(r), "planned": len(runs), "total_min": sum(q["train_seconds"] for q in r) / 60,
                         "mean_s_per_run": np.mean([q["train_seconds"] for q in r]), "steps_per_s": np.mean([q["steps_per_second"] for q in r]),
                         "peak_gpu_mb": max(q["peak_gpu_mb"] or 0 for q in r), "parameters": r[0]["parameters"]})
    save_table(rows, "resources")


def psf_gallery():
    specs = expand_families(CFG["regimes"]["mixed"])
    fig, axes = plt.subplots(2, 9, figsize=(11, 2.9))
    c = KERNEL_SIZE // 2
    for a, s in zip(axes.flat, specs):
        k = build_psf(s)
        a.imshow(k[c - 11:c + 12, c - 11:c + 12], cmap="Blues", vmin=0)
        a.set_title(psf_name(s).replace("_", " "), fontsize=7, fontweight="normal", loc="center")
        a.axis("off")
    fig.suptitle("PSFs in the mixed training pool (central 23×23 pixels)", x=0.02, ha="left", fontsize=10)
    save_fig(fig, "psf_gallery")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    PLOT.mkdir(parents=True, exist_ok=True)
    f = ROOT / "results" / "lambda_selection.json"
    if not f.exists():
        raise SystemExit("run the `main` and `sweep` stages first")
    lam = load_json(f)["selected"]
    print("selected lambda_2 =", lam)
    psf_gallery()
    for fn in (sweep, curves, main_table, blur_strength, noise, generalization, blur_types, data_efficiency, mismatch, ablations, regimes, resources):
        try:
            fn(lam)
        except Exception as exc:
            print(f"[incomplete] {fn.__name__}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
