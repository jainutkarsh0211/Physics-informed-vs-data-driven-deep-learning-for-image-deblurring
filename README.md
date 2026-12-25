# Physics-informed vs data-driven deep learning for image deblurring

Does adding the imaging model `y = Hx + n` to the training loss of a CNN improve reconstruction quality,
generalisation to unseen blur, or data efficiency? This project answers the question with controlled
experiments on BSDS500 and three approaches:

| Method | Input at inference | Training |
|---|---|---|
| Wiener deconvolution | y, PSF, noise-dependent constant K | none (K tuned on validation images) |
| Model A: data-driven U-Net | y | `mean\|x̂ − x\|²` |
| Model B: physics-informed U-Net | y | `λ₁ mean\|x̂ − x\|² + λ₂ mean\|Hx̂ − y\|²` |

Extras for context: total-variation deconvolution, and `+DC`, a closed-form step that uses the PSF *at
inference* to make a network's output consistent with y.

**Short answer.** With paired training data the physics loss made no measurable difference (+0.004 dB, 95% interval
−0.10 to +0.11). It gained 0.96 dB when only 200 stored pairs were available and it could also learn from blurred images
without ground truth. Using an accurate PSF at inference helped more (+1.2 dB), and TV deconvolution with a known PSF was
the best method overall. All data are synthetically blurred.

**Results and analysis: [final_report.md](final_report.md). Decisions, problems and status: [PROGRESS.md](PROGRESS.md).**

## Installation

Developed on Windows 11 with Python 3.14, an RTX 3050 Laptop GPU (4 GB) and 16 GB RAM. Training uses about
0.3 GB of GPU memory. A CPU also works, but far more slowly.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

Choose another PyTorch index (`cu126`, `cpu`, ...) to match your driver. `lpips` downloads AlexNet weights
(233 MB) on first use; without it, LPIPS is reported as NaN and everything else still runs.

All commands below assume the project folder is the working directory and `python` is the environment's Python.

## Dataset

```powershell
python -m src.dataset
```

This downloads BSDS500 (70 MB) from UC Berkeley, unpacks the images and writes
`data/processed/bsds500_gray.npz` with 250 training, 50 validation and 100 test images, plus
`splits.json` with the image ids. If the download fails, place `BSR_bsds500.tgz` in `data/raw/bsds500/` and
rerun. Test images come only from the official test split.

Blurred images are not stored. Training pairs are generated on the GPU from a seeded generator, and
evaluation sets are rebuilt from `results/degradation_metadata.json` (PSF parameters, kernel hash, noise model, seed).

## Reproducing the study

```powershell
python experiments/validate_wiener.py      # boundary handling and K
python experiments/run_experiments.py      # all training and evaluation (about 6 h on the RTX 3050)
python experiments/spectral_analysis.py    # error by frequency band
python experiments/analysis.py             # tables and plots
python experiments/visualize.py            # reconstructions and error maps
```

`run_experiments.py` skips finished work, so it can be interrupted and restarted. `--list` shows the status and
`--stages main sweep` runs selected stages:

| Stage | Experiment |
|---|---|
| `main`, `sweep` | Model A, and the physics-weight sweep that selects Model B. Used by A (blur strength), B (noise), C (unseen PSFs) |
| `blur_types` | D: train on one blur family, test on the others |
| `data_efficiency` | E: 10, 25, 50 and 100% of the training images |
| `mismatch` | F: wrong PSF inside the physics loss |
| `strong_weight` | D and E repeated with the heavier weight λ₂ = 1 (added after the sweep) |
| `ablation_*` | semi-supervised training, noise-free physics target, stored pairs, 4x longer training |
| `followup_scarce` | few stored pairs with and without extra blurred images that have no ground truth (added later) |
| `followup_long` | 4x longer training with 3 seeds, 10% and 100% of the images (added later) |
| `final` | full condition grid with LPIPS, `+DC`, TV, wrong PSF at inference |

Single models:

```powershell
python -m src.train --name my_A --lam-phys 0
python -m src.train --name my_B --lam-phys 0.1
python -m src.evaluate --methods blurred wiener my_A my_B --tags blur_strength
```

## Layout

```
configs/config.yaml        every hyperparameter, PSF pool and test condition
src/psf.py                 PSFs as serialisable specs; PSF errors for Experiment F
src/degradation.py         forward operator, noise models, metadata
src/dataset.py             download, splits, leakage check, GPU patch sampler
src/wiener.py              Wiener, data consistency, TV-ADMM, boundary handling
src/models.py              U-Net shared by Models A and B
src/physics_loss.py        supervised + physics loss
src/train.py, evaluate.py, metrics.py
experiments/registry.py    definition of every training run
experiments/run_experiments.py, analysis.py, spectral_analysis.py, visualize.py, validate_wiener.py
experiments/check_tv_convergence.py   confirms that 60 ADMM iterations are enough
experiments/retune_edges.py           one-off correction of baseline tuning; not needed for a fresh run
checkpoints/<run>/         model.pt, config.json, history.json, resources.json
results/per_image/         metrics of every method, condition and test image
results/tables/, plots/, reconstructed_images/
tests/                     unit tests
notebooks/demo.ipynb       load the trained models and deblur one image (needs `pip install notebook`)
```

Run names encode the factors: `mixed_f100_lam0.1_s0` is the mixed PSF pool, 100% of the training images,
λ₂ = 0.1, seed 0. `lam0` is Model A.

## Reproducibility

Seeds fix the initialisation, patches, PSFs and noise, and cuDNN runs in deterministic mode. Repeating a run on
the same machine and software gives bitwise identical weights. Different hardware or library versions will change
results by about the seed-to-seed spread given in the report.

## Data licence

BSDS500 is provided by the Berkeley Computer Vision Group for research and education; see
Arbeláez et al., *Contour Detection and Hierarchical Image Segmentation*, IEEE TPAMI 2011.
