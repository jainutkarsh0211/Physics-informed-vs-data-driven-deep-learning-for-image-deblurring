"""BSDS500 acquisition, leakage-checked splits, and GPU patch sampling.

    python -m src.dataset            # download if missing, then build splits

Splits: the 200 official BSDS500 *test* images are only ever used for testing.
The 300 official train+val images are divided into training and validation sets.
Images are converted to 8-bit luminance and portrait images are transposed so
that all of them are 321 x 481 and fit in one tensor.
"""
from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from .degradation import add_noise, blur_valid, crop_border, psf_tensor
from .psf import KERNEL_SIZE, expand_families, perturb_spec
from .utils import ROOT, load_config, save_json


def download(cfg: dict) -> Path:
    """Fetch and unpack BSDS500 unless it is already present."""
    raw = ROOT / cfg["data"]["raw_dir"]
    images = raw / "BSR" / "BSDS500" / "data" / "images"
    if images.exists():
        return images
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "BSR_bsds500.tgz"
    if not archive.exists():
        print(f"downloading {cfg['data']['url']}")
        try:
            urllib.request.urlretrieve(cfg["data"]["url"], archive)
        except OSError as exc:
            raise SystemExit(f"Could not download BSDS500 ({exc}).\n"
                             f"Place BSR_bsds500.tgz in {raw} and rerun.") from exc
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and "/data/images/" in m.name and m.name.endswith(".jpg")]
        tar.extractall(raw, members=members, filter="data")
    return images


def _dhash(img: np.ndarray) -> np.ndarray:
    """256-bit difference hash for near-duplicate detection."""
    small = np.asarray(Image.fromarray(img).resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return (small[:, 1:] > small[:, :-1]).ravel()


def _load(folder: Path):
    names, imgs = [], []
    for p in sorted(folder.glob("*.jpg"), key=lambda q: q.stem):
        a = np.asarray(Image.open(p).convert("L"))
        names.append(p.stem)
        imgs.append(a if a.shape == (321, 481) else a.T)
    return names, np.stack(imgs)


def prepare(cfg: dict) -> Path:
    """Create the processed file containing the three disjoint splits."""
    out = ROOT / cfg["data"]["processed"]
    if out.exists():
        return out
    root = download(cfg)
    (n1, i1), (n2, i2), (n3, i3) = (_load(root / s) for s in ("train", "val", "test"))
    pool_n, pool_i = n1 + n2, np.concatenate([i1, i2])

    # Leakage check: no identical or near-identical image in pool and test.
    hp, ht = np.stack([_dhash(i) for i in pool_i]), np.stack([_dhash(i) for i in i3])
    dist = (hp[:, None] != ht[None]).sum(-1)
    dup_test = dist <= 20
    drop = set(np.where(dup_test.any(1))[0].tolist())
    order = [i for i in np.random.default_rng(cfg["data"]["split_seed"]).permutation(len(pool_n)) if i not in drop]
    val, train = order[: cfg["data"]["n_val"]], order[cfg["data"]["n_val"]:]
    dist_tv = (hp[train][:, None] != hp[val][None]).sum(-1)
    leak = set(np.where((dist_tv <= 20).any(1))[0].tolist())
    train = [t for j, t in enumerate(train) if j not in leak]
    test = list(range(0, len(n3), len(n3) // cfg["data"]["n_test"]))[: cfg["data"]["n_test"]]

    names = {"train": [pool_n[i] for i in train], "val": [pool_n[i] for i in val], "test": [n3[i] for i in test]}
    assert not (set(names["train"]) & set(names["val"]) | set(names["train"]) & set(names["test"])
                | set(names["val"]) & set(names["test"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, train=pool_i[train], val=pool_i[val], test=i3[test],
                        **{f"{k}_names": np.array(v) for k, v in names.items()})
    save_json(out.parent / "splits.json", {
        **names, "counts": {k: len(v) for k, v in names.items()},
        "min_hash_distance_pool_vs_test": int(dist.min()), "min_hash_distance_train_vs_val": int(dist_tv.min()),
        "dropped_near_duplicates": {"pool_vs_test": [pool_n[i] for i in sorted(drop)], "train_vs_val": len(leak)}})
    return out


def load_split(cfg: dict, split: str):
    """Return (uint8 tensor [N, 321, 481], image ids)."""
    with np.load(prepare(cfg)) as f:
        return torch.from_numpy(f[split]), [str(s) for s in f[f"{split}_names"]]


def subset_indices(n: int, fraction: float, seed: int) -> np.ndarray:
    """Nested random subsets: the 10% subset is contained in the 25% one, etc."""
    return np.random.default_rng(1000 + seed).permutation(n)[: max(1, round(fraction * n))]


class PatchSampler:
    """Draws training batches on the device: crop -> augment -> blur -> add noise.

    All randomness comes from one generator seeded by the run seed, so Model A
    and Model B with the same seed see *exactly* the same sequence of batches.
    `k_assumed` is the PSF handed to the physics loss; it differs from the true
    PSF only in the forward-model-mismatch experiment.
    """

    def __init__(self, images: torch.Tensor, regime: List[Dict], patch: int, noise_range, seed: int,
                 device, mismatch: Optional[Dict] = None, static_pairs: int = 0):
        self.images, self.device = images.to(device), device
        self.specs = expand_families(regime)
        self.bank = psf_tensor(self.specs, device)
        self.bank_assumed = psf_tensor([perturb_spec(s, mismatch) for s in self.specs], device)
        self.families = sorted({s["type"] for s in self.specs})
        self.by_family = [torch.tensor([i for i, s in enumerate(self.specs) if s["type"] == f], device=device)
                          for f in self.families]
        self.patch, self.noise_range = patch, noise_range
        self.size = patch + KERNEL_SIZE - 1
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.static = None
        if static_pairs:  # a finite set of stored (x, y) pairs: noise and blur are frozen
            idx = torch.arange(len(images), device=device).repeat_interleave(static_pairs)
            parts = [self._make(i) for i in idx.split(64)]
            self.static = [torch.cat(t) for t in zip(*parts)]

    def _randint(self, high: int, n: int) -> torch.Tensor:
        return torch.randint(high, (n,), generator=self.gen, device=self.device)

    def _crop(self, idx: torch.Tensor) -> torch.Tensor:
        n, (_, H, W) = len(idx), self.images.shape
        r = self._randint(H - self.size + 1, n)[:, None] + torch.arange(self.size, device=self.device)
        c = self._randint(W - self.size + 1, n)[:, None] + torch.arange(self.size, device=self.device)
        p = self.images[idx[:, None, None], r[:, :, None], c[:, None, :]].float() / 255.0
        f = self._randint(2, 3 * n).view(3, n, 1, 1).bool()  # dihedral augmentation of the *sharp* patch
        p = torch.where(f[0], p.flip(-1), p)
        p = torch.where(f[1], p.flip(-2), p)
        return torch.where(f[2], p.transpose(-1, -2), p)[:, None]

    def _psf_index(self, n: int) -> torch.Tensor:
        """Uniform over families, then uniform within the family."""
        fam = self._randint(len(self.families), n)
        u = torch.rand(n, generator=self.gen, device=self.device)
        out = torch.empty(n, dtype=torch.long, device=self.device)
        for j, members in enumerate(self.by_family):
            pick = members[(u * len(members)).long().clamp(max=len(members) - 1)]
            out = torch.where(fam == j, pick, out)
        return out

    def _make(self, idx: torch.Tensor):
        sharp, pi = self._crop(idx), self._psf_index(len(idx))
        lo, hi = self.noise_range
        s = lo + (hi - lo) * torch.rand(len(idx), 1, 1, 1, generator=self.gen, device=self.device)
        clean = blur_valid(sharp, self.bank[pi])
        y = add_noise(clean, {"type": "gaussian", "sigma": s}, self.gen)
        return crop_border(sharp, KERNEL_SIZE // 2), y, clean, pi

    def sample(self, batch: int, pool: Optional[torch.Tensor] = None):
        """Return dict(x, y, clean, k, k_assumed). `pool` restricts the image indices."""
        if self.static is not None:
            j = self._randint(len(self.static[0]), batch)
            x, y, clean, pi = (t[j] for t in self.static)
        else:
            idx = self._randint(len(self.images) if pool is None else len(pool), batch)
            x, y, clean, pi = self._make(idx if pool is None else pool[idx])
        return {"x": x, "y": y, "clean": clean, "k": self.bank[pi], "k_assumed": self.bank_assumed[pi]}


def center_crops(images: torch.Tensor, crop: int) -> torch.Tensor:
    """Central (crop + 2r)^2 sharp regions as a float (N, 1, S, S) tensor."""
    s = crop + KERNEL_SIZE - 1
    t, l = (images.shape[1] - s) // 2, (images.shape[2] - s) // 2
    return images[:, None, t:t + s, l:l + s].float() / 255.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    cfg = load_config(ap.parse_args().config)
    path = prepare(cfg)
    for s in ("train", "val", "test"):
        t, ids = load_split(cfg, s)
        print(f"{s:5s} {tuple(t.shape)}  first ids: {ids[:3]}")
    print("written", path)
