"""Train one model.

    python -m src.train --name demo_A --lam-phys 0            # Model A
    python -m src.train --name demo_B --lam-phys 0.1          # Model B

Outputs in checkpoints/<name>/: model.pt, config.json, history.json, resources.json
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from .dataset import PatchSampler, center_crops, load_split, subset_indices
from .degradation import add_noise, blur_valid, crop_border, psf_tensor
from .metrics import psnr
from .models import UNet, count_parameters
from .physics_loss import physics_loss, total_loss
from .psf import KERNEL_SIZE, expand_families
from .utils import ROOT, environment, get_device, load_config, save_json, seed_everything

RUN_DEFAULTS = dict(
    seed=0,
    regime="mixed",        # PSF pool, see configs/config.yaml
    fraction=1.0,          # fraction of training images with ground truth
    lam_sup=1.0,
    lam_phys=0.0,          # 0 gives Model A
    phys_target="noisy",   # "clean" compares with Hx instead of y (oracle ablation)
    mismatch=None,         # PSF error inside the physics loss
    semi=False,            # use the remaining images through the physics loss only
    static_pairs=0,        # >0: finite set of stored pairs per image; with semi=True
                           # only the labelled pairs are stored, extra measurements are not
    steps=None,            # None: value from the config file
)


def build_validation(cfg, regime: str, device):
    """Fixed validation set: each image gets one PSF of the training pool."""
    images, _ = load_split(cfg, "val")
    sharp = center_crops(images, cfg["eval"]["crop"]).to(device)
    specs = expand_families(cfg["regimes"][regime])
    fams = sorted({s["type"] for s in specs})
    groups = [[s for s in specs if s["type"] == f] for f in fams]
    chosen = [groups[i % len(fams)][(i // len(fams)) % len(groups[i % len(fams)])] for i in range(len(sharp))]
    k = psf_tensor(chosen, device)
    rng = np.random.default_rng(777)
    s = torch.tensor(rng.uniform(*cfg["train"]["noise_sigma"], len(sharp)), dtype=torch.float32).view(-1, 1, 1, 1)
    y = add_noise(blur_valid(sharp, k).cpu(), {"type": "gaussian", "sigma": s}, torch.Generator().manual_seed(777))
    return crop_border(sharp, KERNEL_SIZE // 2), y.to(device), k


@torch.no_grad()
def validate(model, val, border: int, batch: int = 10) -> dict:
    model.eval()
    p, m, ph = [], [], []
    for x, y, k in zip(*(t.split(batch) for t in val)):
        out = model(y)
        ph.append(physics_loss(out, y, k).item() * len(x))
        a, b = crop_border(out.clamp(0, 1), border), crop_border(x, border)
        p.append(psnr(a, b))
        m.append((out - x).square().mean(dim=(1, 2, 3)))
    model.train()
    return {"val_psnr": torch.cat(p).mean().item(), "val_mse": torch.cat(m).mean().item(),
            "val_physics": sum(ph) / len(val[0])}


def train_run(name: str, run: dict, cfg: dict | None = None, device=None, force: bool = False, log=print) -> dict:
    """Train a model described by `run` (see RUN_DEFAULTS); skip it if finished."""
    unknown = set(run) - set(RUN_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown run options: {unknown}")
    cfg = cfg or load_config()
    run = {**RUN_DEFAULTS, **run}
    t = cfg["train"]
    steps = run["steps"] or t["steps"]
    out = ROOT / "checkpoints" / name
    if (out / "resources.json").exists() and not force:
        log(f"[skip] {name}")
        return {}
    out.mkdir(parents=True, exist_ok=True)
    device = device or get_device()
    seed_everything(run["seed"])

    images, ids = load_split(cfg, "train")
    lab = subset_indices(len(images), run["fraction"], run["seed"])
    split_sampler = run["semi"] and run["static_pairs"] > 0
    used = images if run["semi"] and not split_sampler else images[torch.from_numpy(lab)]
    sampler = PatchSampler(used, cfg["regimes"][run["regime"]], t["patch_size"], t["noise_sigma"],
                           seed=run["seed"] + 10_000, device=device, mismatch=run["mismatch"],
                           static_pairs=run["static_pairs"])
    mask = None
    if run["semi"]:  # half the batch labelled, half physics-only
        lab_pool = torch.as_tensor(lab, device=device)
        unl_pool = torch.as_tensor(np.setdiff1d(np.arange(len(images)), lab), device=device)
        half = t["batch_size"] // 2
        mask = torch.arange(t["batch_size"], device=device) < half
        if split_sampler:  # `sampler` holds the stored labelled pairs, `extra` the measurements
            lab_pool, extra = None, PatchSampler(images, cfg["regimes"][run["regime"]], t["patch_size"], t["noise_sigma"],
                                                 seed=run["seed"] + 20_000, device=device, mismatch=run["mismatch"])
        else:
            extra = sampler

    model = UNet(**cfg["model"]).to(device, memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], fused=device.type == "cuda")

    def lr_at(s):
        if s < t["warmup"]:
            return t["lr"] * (s + 1) / t["warmup"]
        q = (s - t["warmup"]) / max(1, steps - t["warmup"])
        return t["lr_min"] + 0.5 * (t["lr"] - t["lr_min"]) * (1 + math.cos(math.pi * q))

    amp = t["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    save_json(out / "config.json", {"name": name, "run": run, "train": {**t, "steps": steps}, "model": cfg["model"],
                                    "psf_pool": sampler.specs, "labelled_ids": [ids[i] for i in sorted(lab)]})
    val = build_validation(cfg, run["regime"], device)
    hist, acc = [], torch.zeros(3, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0, tval = time.time(), 0.0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if run["semi"]:
            a, b = sampler.sample(half, lab_pool), extra.sample(t["batch_size"] - half, unl_pool)
            d = {q: torch.cat([a[q], b[q]]) for q in a}
        else:
            d = sampler.sample(t["batch_size"])
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            pred = model(d["y"].to(memory_format=torch.channels_last))
        target = d["clean"] if run["phys_target"] == "clean" else d["y"]
        loss, sup, phys = total_loss(pred, d["x"], target, d["k_assumed"], run["lam_sup"], run["lam_phys"], mask)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(opt)
        scaler.update()
        acc += torch.stack([loss.detach(), sup.detach(), phys.detach()])
        if (step + 1) % t["val_every"] == 0 or step + 1 == steps:
            tv = time.time()
            n = t["val_every"] if (step + 1) % t["val_every"] == 0 else steps % t["val_every"]
            row = dict(zip(("loss", "sup", "phys"), (acc / n).tolist()))
            acc.zero_()
            if not math.isfinite(row["loss"]):
                raise RuntimeError(f"{name}: loss diverged at step {step + 1}")
            hist.append({"step": step + 1, "lr": lr_at(step), **row, **validate(model, val, cfg["eval"]["border"])})
            tval += time.time() - tv
    total = time.time() - t0
    torch.save({"state": model.state_dict(), "model": cfg["model"], "run": run}, out / "model.pt")
    save_json(out / "history.json", hist)
    res = {"train_seconds": round(total, 1), "validation_seconds": round(tval, 1),
           "steps_per_second": round(steps / max(total - tval, 1e-9), 1), "parameters": count_parameters(model),
           "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None,
           "environment": environment()}
    save_json(out / "resources.json", res)
    log(f"[done] {name}: val PSNR {hist[-1]['val_psnr']:.3f} dB, {total:.0f}s, {res['steps_per_second']} it/s, "
        f"{res['peak_gpu_mb']} MB")
    return hist[-1]


def load_model(name: str, device=None) -> UNet:
    device = device or get_device()
    ck = torch.load(ROOT / "checkpoints" / name / "model.pt", map_location=device, weights_only=True)
    model = UNet(**ck["model"]).to(device)
    model.load_state_dict(ck["state"])
    return model.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regime", default="mixed")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--lam-sup", type=float, default=1.0)
    ap.add_argument("--lam-phys", type=float, default=0.0)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--semi", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    train_run(a.name, dict(seed=a.seed, regime=a.regime, fraction=a.fraction, lam_sup=a.lam_sup, lam_phys=a.lam_phys,
                           steps=a.steps, semi=a.semi), load_config(a.config), force=a.force)
