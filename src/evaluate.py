"""Evaluate any method on the fixed grid of degradation conditions.

    python -m src.evaluate --methods blurred wiener demo_A demo_B demo_A+dc

A method is `blurred`, `wiener`, `tv`, the name of a checkpoint, or
`<checkpoint>+dc` (network output followed by a data-consistency step that uses
the PSF). Per-image results go to results/per_image/<method>.csv.gz.

Information available to each method (this matters when comparing them):
  networks         y only (blind)
  wiener, tv, +dc  y, the PSF, and a regularisation weight tuned per condition
                   on *validation* images (so the noise level is effectively known)
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from . import wiener as W
from .dataset import center_crops, load_split
from .degradation import (blur_valid, condition_seed, crop_border, degradation_metadata, degrade, noise_name,
                          psf_tensor)
from .metrics import LPIPS, mse, psnr, ssim
from .psf import expand_families, perturb_spec, psf_name
from .train import load_model
from .utils import ROOT, get_device, load_config, load_json, save_json

TUNING_FILE = ROOT / "results" / "tuned_parameters.json"


def all_conditions(cfg: dict) -> dict:
    """Union of the conditions needed by Experiments A-F, keyed by name.

    `tags` records which experiments use a condition.
    """
    e, out = cfg["eval"], {}

    def add(psf, noise, tag):
        name = f"{psf_name(psf)}__{noise_name(noise)}"
        out.setdefault(name, {"psf": psf, "noise": noise, "tags": []})
        if tag not in out[name]["tags"]:
            out[name]["tags"].append(tag)

    base = {"type": "gaussian", "sigma": e["base_noise"]}
    for s in e["gaussian_sigmas"]:
        add({"type": "gaussian", "sigma": float(s)}, base, "blur_strength")
    for group, fams in e["psf_groups"].items():
        for p in expand_families(fams):
            add(p, base, group)
    for p in e["noise_psfs"]:
        for s in e["noise_sigmas"]:
            add(p, {"type": "gaussian", "sigma": float(s)}, "noise")
        for q in e["poisson_peaks"]:
            add(p, {"type": "poisson", "peak": float(q)}, "poisson")
    return out


def select_conditions(cfg, tags=None) -> dict:
    c = all_conditions(cfg)
    return c if not tags else {k: v for k, v in c.items() if set(tags) & set(v["tags"])}


class Evaluator:
    """Holds the evaluation images and degraded observations' generator."""

    def __init__(self, cfg=None, device=None, lpips: bool = True):
        self.cfg = cfg or load_config()
        self.device = device or get_device()
        self.border = self.cfg["eval"]["border"]
        self.bs = self.cfg["eval"]["batch_size"]
        self.lpips = LPIPS(self.device) if lpips else None
        self.sharp, self.ids = {}, {}
        for split in ("val", "test"):
            images, self.ids[split] = load_split(self.cfg, split)
            self.sharp[split] = center_crops(images, self.cfg["eval"]["crop"]).to(self.device)
        self.tuned = load_json(TUNING_FILE) if TUNING_FILE.exists() else {}

    def data(self, name: str, cond: dict, split: str = "test"):
        """(x, y, k) for one condition; the noise seed depends only on split + name."""
        x, y = degrade(self.sharp[split], cond["psf"], cond["noise"], condition_seed(f"{split}/{name}"))
        return x, y, psf_tensor([cond["psf"]], self.device)

    @torch.no_grad()
    def network(self, model, y):
        return torch.cat([model(b) for b in y.split(self.bs)])

    def batched(self, fn, *tensors):
        return torch.cat([fn(*p) for p in zip(*(t.split(self.bs) for t in tensors))])

    def score(self, x_hat, x, lpips: bool = True):
        a, b = crop_border(x_hat.clamp(0, 1), self.border), crop_border(x, self.border)
        out = {"mse": mse(a, b), "psnr": psnr(a, b), "ssim": ssim(a, b)}
        if self.lpips and lpips:
            out["lpips"] = self.batched(self.lpips, a, b)
        return {k: v.cpu().tolist() for k, v in out.items()}

    # --- regularisation weights, tuned on validation images only ---------------
    def tune(self, method: str, name: str, cond: dict, model=None, mismatch=None) -> float:
        key = f"{method}|{name}" + (f"|{sorted(mismatch.items())}" if mismatch else "")
        if key not in self.tuned:
            x, y, _ = self.data(name, cond, "val")
            k = psf_tensor([perturb_spec(cond["psf"], mismatch)], self.device)
            c = self.cfg["classical"]
            if method == "wiener":
                grid, fn = c["K_grid"], lambda p: self.batched(lambda b: W.wiener(b, k, p), y)
            elif method == "tv":
                grid, fn = c["tv_grid"], lambda p: self.batched(lambda b: W.tv_deconv(b, k, p), y)
            else:
                z = self.network(model, y)
                grid, fn = c["rho_grid"], lambda p: self.batched(lambda u, b: W.data_consistency(u, b, k, p), z, y)
            sc = {p: psnr(crop_border(fn(p).clamp(0, 1), self.border), crop_border(x, self.border)).mean().item()
                  for p in grid}
            self.tuned[key] = max(sc, key=sc.get)
        return self.tuned[key]

    def reconstruct(self, method: str, name: str, cond: dict, y, model=None, mismatch=None):
        """Apply a method. `mismatch` perturbs the PSF given to non-blind methods;
        their weight stays tuned for the *correct* PSF (the error is unknown to the user)."""
        if method == "blurred":
            return y
        k = psf_tensor([perturb_spec(cond["psf"], mismatch)], self.device)
        if method == "wiener":
            K = self.tune(method, name, cond)
            return self.batched(lambda b: W.wiener(b, k, K), y)
        if method == "tv":
            lam = self.tune(method, name, cond)
            return self.batched(lambda b: W.tv_deconv(b, k, lam), y)
        z = self.network(model, y)
        if method.endswith("+dc"):
            rho = self.tune(method, name, cond, model)
            return self.batched(lambda u, b: W.data_consistency(u, b, k, rho), z, y)
        return z

    def evaluate(self, method: str, conditions: dict, mismatch=None, label=None, force=False,
                 lpips: bool = True) -> pd.DataFrame:
        """Evaluate and cache. Only conditions missing from the cache are computed;
        a condition cached without LPIPS counts as missing when `lpips` is requested."""
        label = label or method
        path = ROOT / "results" / "per_image" / f"{label}.csv.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        old = pd.read_csv(path) if path.exists() and not force else pd.DataFrame()
        if len(old) and lpips and self.lpips:
            old = old[old["lpips"].notna()] if "lpips" in old else old.iloc[:0]
        todo = {k: v for k, v in conditions.items() if old.empty or k not in set(old["condition"])}
        if not todo:
            return old
        t0, parts = time.time(), [old] if len(old) else []
        model = None if method in ("blurred", "wiener", "tv") else load_model(method.removesuffix("+dc"), self.device)
        for name, cond in todo.items():
            x, y, k = self.data(name, cond)
            with torch.no_grad():
                out = self.reconstruct(method, name, cond, y, model, mismatch)
                res = self.batched(lambda u, v: (blur_valid(u, k) - crop_border(v, k.shape[-1] // 2)).square()
                                   .mean(dim=(1, 2, 3)), out, y)
                parts.append(pd.DataFrame({"method": label, "condition": name, "image": self.ids["test"],
                                           **self.score(out, x, lpips), "residual": res.cpu().tolist()}))
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(path, index=False, float_format="%.6g")
        save_json(TUNING_FILE, self.tuned)
        print(f"[eval] {label}: {len(todo)} conditions, mean PSNR {parts[-1]['psnr'].mean():.2f} (last), "
              f"{time.time() - t0:.0f}s", flush=True)
        return df

    def write_metadata(self, conditions: dict) -> None:
        meta = {split: {n: {**degradation_metadata(c["psf"], c["noise"], condition_seed(f"{split}/{n}"), []),
                            "tags": c["tags"]} for n, c in conditions.items()} for split in ("val", "test")}
        for split in meta:
            for m in meta[split].values():
                m.pop("image_ids")
            meta[split]["_image_ids"] = self.ids[split]
        save_json(ROOT / "results" / "degradation_metadata.json", meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--tags", nargs="*", help="restrict to experiments, e.g. blur_strength noise seen")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ev, conds = Evaluator(cfg, lpips=not a.no_lpips), select_conditions(cfg, a.tags)
    rows = [ev.evaluate(m, conds, force=a.force) for m in a.methods]
    df = pd.concat(rows)
    print(df[df["condition"].isin(conds)].groupby(["condition", "method"], sort=False)[["psnr", "ssim"]].mean()
          .unstack().round(3).to_string())
