# Progress log

Live training status: `python experiments/run_experiments.py --list`; raw log: `results/run_log.txt`.
To resume after an interruption, run `python experiments/run_experiments.py`. Finished runs are skipped.

## Technical decisions

| Decision | Reason |
|---|---|
| BSDS500, luminance; 250 train / 50 val / 100 test | Named in the brief, 70 MB, fits on the GPU. Test images come only from the official test split. A perceptual-hash check found no near-duplicates across splits. |
| Blur by *valid* convolution of a larger sharp crop | No artificial boundary. The physics loss reuses the same operator, so its residual at the truth is exactly the noise (unit-tested). |
| Blind networks (input y only) | The brief defines Model A as f(y) and Model B as the same network with a different loss. The PSF is used in training only. |
| U-Net on 2x pixel-unshuffled input, 1.35 M parameters | At similar wall-clock it reached 25.4 dB on validation against 25.0 dB for a full-resolution U-Net (`results/architecture_screening.json`). |
| Data and degradation generated on the GPU | Removes the data loader; about 54 steps/s on the RTX 3050. |
| Same seed for A and B gives identical initialisation, patches, PSFs and noise | Differences are paired, which lowers the variance of the comparison. |
| Three seeds for the main comparisons | Two runs differing only in the optimiser kernel ended 0.03 dB apart, so smaller single-run differences mean nothing. |
| lambda_2 chosen on validation PSNR averaged over three seeds | Test data are not used for any choice. |
| Claims rest on 95% t-intervals over seeds | A bootstrap over 3 seeds gives intervals that are too narrow. Both are in the tables. |
| `strong_weight` stage added after the sweep | The selected weight (0.03) makes B almost identical to A, so D and E were repeated with 1. |
| `followup_*` stages added after the planned runs | Experiment E was not limited by data, and the networks were undertrained. The new runs cover regimes in which a benefit could appear. Reported as exploratory. |

## Problems met and how they were resolved

| Problem | Resolution |
|---|---|
| No Python on PATH | Virtual environment created from the installed Anaconda Python 3.14. |
| Defocus PSF centroid off by 1e-3 pixel (failed unit test) | Floating-point tie on the disk edge; tolerance added in `defocus_psf`. |
| Training limited to about 25 steps/s | Fused Adam and pixel-unshuffle; now about 54 steps/s. |
| Wiener lost up to 5.4 dB over the whole image with circular FFTs | Edge tapering chosen on validation data (`results/tables/wiener_validation.csv`). |
| Full evaluation took about 45 s per model | LPIPS and the 53-condition grid for headline models; 25 conditions for the others. |
| TV, +DC and Wiener weights sat at the edge of their tuning grids in 41 cases, which handicapped the baselines | Grids widened, those 41 cases recomputed (`retune_edges.py`; old values in `results/retuned_conditions.json`). TV gained up to 6 dB at high noise. |
| Semi-supervised ablation compared 8 with 16 labelled patches per step | Control with the same labelled batch and no physics loss added. |
| Experiment E showed no effect of the number of images for any model | Pairs are simulated on the fly, so 25 images suffice. Stored-pair runs added. |

## Completion report (2026-12-25)

| Item | Status |
|---|---|
| Training | 131 of 131 runs finished, none failed, 5.2 h of training time |
| Experiments A to F | Complete |
| Ablations and follow-ups | Complete |
| Evaluation | 53 conditions for the main models, 25 for the others, 100 test images each |
| Tables, plots, reconstructions, error maps | Complete |
| `final_report.md`, `README.md`, demo notebook | Complete |

**Main results.** With paired data the physics loss gave no measurable benefit (B - A = +0.004 dB on training blurs) and at
weight 1 or more it was mildly harmful. It gained 0.96 dB with 200 stored pairs plus blurred images without ground truth.
Data consistency at inference gained 1.22 dB with the correct PSF and lost with every wrong PSF tested. TV with a known PSF was best overall.

**Not done.** Real photographs, spatially varying blur, colour, PSF-conditioned or unrolled networks, larger models. Wrong-PSF training and
the noise-free target have 2 seeds; the wrong-PSF test of +DC and the physics-only model have 1. The extra-measurement gain comes from
exploratory runs and needs independent confirmation.
