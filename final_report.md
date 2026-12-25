# Physics-Informed Deep Learning for Image Deblurring: a controlled comparison with data-driven training

All numbers come from experiments run in this project on synthetically blurred BSDS500 images. Nothing here is a
real-world deblurring result. Source tables are in `results/tables/`, per-image metrics in `results/per_image/`.

## Abstract

We ask whether building the image formation model $y = Hx + n$ into deep learning improves deblurring quality,
generalisation to unseen blur, and data efficiency. We compare a U-Net trained with mean squared error (Model A) with
the same U-Net trained with an added physics loss $\|H\hat{x} - y\|^2$ (Model B), using identical initialisation,
patches, blurs and noise, over 131 training runs. Wiener and total-variation (TV) deconvolution serve as classical references.

- **With paired training data the physics loss gave no measurable benefit.** With the weight chosen on validation data
  ($\lambda_2 = 0.03$), B − A was +0.004 dB on training blurs (95% interval −0.10 to +0.11), −0.018 dB on interpolated
  blurs and −0.001 dB on extrapolated blurs. It did not help with 10% of the training images or across blur families either.
- **A heavier physics weight was mildly harmful.** $\lambda_2 = 1$ lowered average SSIM by 0.005 to 0.007, with the same sign in every seed, and lost
  0.26 dB on average over the noise test. $\lambda_2 = 10$ lowered validation PSNR by 0.33 dB.
- **The physics loss helped when it brought in new data.** With only 200 stored training pairs plus blurred
  photographs that have no ground truth but a known blur, it gained 0.96 dB (interval +0.22 to +1.69). This was found in
  follow-up runs added after the first results.
- **Physics used at inference helped far more than physics used in the loss.** Correcting Model A's output with the known
  blur gained 1.22 dB on training blurs and 1.68 dB on extrapolated ones. It needs the blur to be known accurately: a
  25% error in blur width removed the whole gain.
- **TV deconvolution with a known blur had the best average PSNR in all three blur groups**, ahead of every network tested.

The theory predicts the main result. In paired training the physics loss only re-weights errors the supervised loss already
sees, towards frequencies the blur preserves, and it cannot see what the blur destroys.

## 1. Introduction

Blur removes information, so many sharp images explain the same blurred one. Classical methods (Hansen et al., 2006) handle this with an explicit
model of the blur and a hand-written prior. Deep networks learn the prior from examples, usually without being told the
physics. Physics-informed learning (Raissi et al., 2019; Karniadakis et al., 2021) adds the known equations to the training
objective. For deblurring, that means penalising reconstructions that do not reproduce the observation when blurred again.

**Research question.** Does incorporating the image formation model into deep learning improve reconstruction quality,
generalisation to unseen blur, and data efficiency compared with purely data-driven learning?

**What is reproduced, adapted and observed here**

| Category | Items |
|---|---|
| Existing methods, reimplemented | Wiener filter, TV deconvolution by ADMM, U-Net, measurement-consistency loss, quadratic data-consistency step |
| Project choices | Boundary-free physics loss using the same valid convolution as the data; paired A/B design; per-band error analysis |
| Observations from these experiments | Sections 7 and 8. They apply to this setup; we do not claim they are new to the field |

## 2. Mathematical formulation

**Forward model.** $y = Hx + n$, where $H$ is convolution with a point spread function (PSF) $h \ge 0$, $\sum h = 1$. Noise is
Gaussian, $n \sim \mathcal{N}(0, \sigma^2)$, or Poisson, $y \sim \mathrm{Poisson}(p \cdot Hx)/p$ with peak count $p$. Intensities lie in $[0, 1]$.

**PSFs.** Gaussian: $h \propto \exp(-(u^2+v^2)/2\sigma^2)$. Linear motion: uniform on a segment of length $L$ at angle $\theta$.
Defocus: uniform on a disk of radius $R$.

**Ill-posedness.** In the Fourier domain $Y = \hat{H}X + N$. Direct inversion gives $X + N/\hat{H}$, which amplifies noise
without bound where $\hat{H} \to 0$. For the three PSFs analysed in Section 7.9, $|\hat{H}|^2 < 10^{-3}$ on 87% (Gaussian σ=2),
45% (motion L=15) and 59% (defocus R=4) of the frequencies.

**Methods.**

| Method | Definition |
|---|---|
| Wiener | $\hat{X} = \hat{H}^* Y / (\lvert\hat{H}\rvert^2 + K)$ |
| TV | $\arg\min_x \tfrac12\|Hx-y\|^2 + \lambda\,\mathrm{TV}(x)$ |
| Model A | $\hat{x} = f_\theta(y)$, trained with $\mathrm{mean}\,\lvert\hat{x}-x\rvert^2$ |
| Model B | same $f_\theta$, trained with $\lambda_1\,\mathrm{mean}\,\lvert\hat{x}-x\rvert^2 + \lambda_2\,\mathrm{mean}\,\lvert H\hat{x}-y\rvert^2$, $\lambda_1 = 1$ |
| +DC (data consistency) | $\arg\min_x \|Hx-y\|^2 + \rho\|x - f_\theta(y)\|^2$, closed form, applied after training |

### 2.1 What the physics loss can and cannot do

Write $\hat{x} = x + e$. Then $H\hat{x} - y = He - n$ and

$$\|H\hat{x}-y\|^2 = \|He\|^2 - 2\langle He, n\rangle + \|n\|^2 .$$

Three consequences follow for paired training, where $x$ is available:

1. **It is a re-weighted supervised loss.** $\|He\|^2$ weights the error spectrum by $|\hat{H}|^2$. It repeats what the
   supervised loss already measures, emphasising frequencies the blur preserves.
2. **It is blind to the null space of $H$.** Errors at destroyed frequencies cost nothing.
3. **It moves the optimum away from the best-PSNR solution.** For a fixed, known $H$ the pointwise minimiser of the expected Model B loss is
   $$\hat{x}_B = (\lambda_1 I + \lambda_2 H^\top H)^{-1}\left(\lambda_1\,\mathbb{E}[x \mid y] + \lambda_2 H^\top y\right).$$
   The posterior mean $\mathbb{E}[x \mid y]$ minimises expected MSE. Model B's target is that mean after a data-consistency step
   with $\rho = \lambda_1/\lambda_2$. With unlimited data and capacity the physics loss therefore cannot improve expected MSE. Any benefit must
   come from finite data or finite training. If the target is the noise-free $Hx$ instead of $y$, the optimum returns to $\mathbb{E}[x \mid y]$.
   Our networks are blind, so $H$ also varies given $y$ and the terms in $H$ become posterior averages; the conclusion is the same.

Where $x$ is *not* available, the physics loss is the only training signal and does carry new information.

## 3. Related theoretical background

**Tikhonov regularisation** (Tikhonov and Arsenin, 1977) solves $\min \|Hx-y\|^2 + \alpha\|x\|^2$ and has the Wiener form with $K = \alpha$. The Wiener filter (Wiener, 1949) is optimal among
linear filters when $K$ is the noise-to-signal power ratio at each frequency; we use a constant $K$. The +DC step is Tikhonov
regularisation centred on the network output instead of on zero, so the network supplies the prior and the data term supplies the physics.

**Total variation** (Rudin et al., 1992) penalises $\int|\nabla x|$ and keeps edges sharp, at the price of piecewise-flat texture. We solve it with ADMM (Boyd et al., 2011).

**Is the physics loss a regulariser?** Not in the classical sense. In Tikhonov and TV methods the data term *is*
$\|Hx-y\|^2$, and the regulariser supplies what the data cannot. Model B's physics loss is that same data term. In Model B, the
prior is learned through the supervised loss. The physics loss constrains the training of $f_\theta$, but does not add a prior on the null space.

**Learned methods that use the PSF.** Plug-and-play methods (Venkatakrishnan et al., 2013; Zhang et al., 2017), unrolled networks
(Aggarwal et al., 2019) and deep Wiener deconvolution (Dong et al., 2020) use $H$ inside the reconstruction. Null-space networks
(Schwab et al., 2019) learn only the part $H$ cannot determine. Equivariant imaging (Chen et al., 2021) shows that measurement
consistency alone cannot recover the null space without further assumptions. Ongie et al. (2020) and Arridge et al. (2019) review the area.

## 4. Methodology

**Data.** BSDS500 (Arbeláez et al., 2011), converted to luminance. The 300 official train and validation images were split into 250 training and 50
validation images. The test set is every second image of the official test split (100 images). A perceptual-hash check found no near-duplicates between splits.

**Degradation.** The observation is a *valid* convolution of a larger sharp crop, so there is no artificial boundary. PSF parameters, kernel
hashes, noise models and seeds are stored in `results/degradation_metadata.json`.

**Physics loss without a boundary assumption.** $H\hat{x}$ is computed with the operator that made the data and is compared with $y$ only where it is
defined. With $\hat{x} = x$ and the true PSF, the residual is exactly the noise. This is unit-tested.

**Classical methods.** FFT methods assume periodic images. Observations are extended (Reeves, 2005, discusses the problem) with edge tapering, which was best or tied in validation. Plain
circular deconvolution lost up to 5.4 dB over the whole image (noise-free defocus blur), because of the borders.

**Fairness.** A and B with the same seed share initialisation, patches, PSFs and noise. $\lambda_2$, $K$, $\rho$ and the TV weight were chosen on validation images only.

**Information available at inference.** This matters whenever networks and classical methods are compared.

| Method | Knows the PSF | Weight tuned per blur and noise condition |
|---|---|---|
| Models A and B | no | no |
| Wiener, TV, +DC | yes | yes, on validation images |

So A versus B isolates the physics loss. Networks versus Wiener or TV compares a blind method with one given the true blur.

**Statistics.** Differences are paired by seed and image. The intervals quoted in this report are 95% t-intervals over the per-seed means. With 3 seeds they are wide,
and with 2 seeds very wide. The tables also list bootstrap intervals over seeds and images, which are too narrow with so few seeds; we do not rest claims on them.

## 5. Model architectures and run list

Models A and B are the same residual U-Net (Ronneberger et al., 2015): 48, 96 and 192 channels, 1,350,388 parameters, no normalisation layers. The input is
rearranged by 2× pixel-unshuffle (Shi et al., 2016; Zhang et al., 2018a). In a short screening at similar training time it reached 25.4 dB on validation, against 25.0 dB for a full-resolution U-Net.

| Group | Runs | Status |
|---|---|---|
| Model A and $\lambda_2$ sweep (incl. physics-only) | 22 | planned |
| D: blur families, E: data size, F: wrong PSF | 48 | planned |
| Ablations: unlabelled images, noise-free target, stored pairs, 4× training | 18 | planned |
| D and E repeated with $\lambda_2 = 1$ | 15 | **added** after the sweep selected a weight so small that B ≈ A |
| Stored pairs and unlabelled-measurement controls | 15 | **added** after seeing the results above |
| 4× longer training, 3 seeds, 10% and 100% of images | 13 | **added** after seeing the results above |

The added runs target regimes where a benefit seemed most likely, so they are exploratory.

## 6. Experimental setup

| Item | Value |
|---|---|
| Training blurs ("mixed") | Gaussian σ ∈ {1, 2, 3}; motion L ∈ {9, 15, 21} × 4 angles; defocus R ∈ {2, 4, 6}; family drawn uniformly |
| Training noise | Gaussian, σ uniform in [0, 0.03] |
| Optimisation | Adam (Kingma and Ba, 2015), 5000 steps, batch 16, 128×128 patches, learning rate 5e-4 with cosine decay |
| Seeds | 3 (wrong-PSF and noise-free-target runs: 2; inference mismatch for +DC: 1; physics-only: 1) |
| Test blur groups | seen (12 PSFs), interpolated (8), extrapolated (5), all at noise σ = 0.01 |
| Metrics | MSE, PSNR, SSIM (Wang et al., 2004), LPIPS with AlexNet (Zhang et al., 2018b) on the central 226×226 pixels |
| Hardware | RTX 3050 Laptop GPU (4 GB), 16 GB RAM |
| Cost | 5.2 h of training for 131 runs; about 95–105 s per standard run; 365 MB peak GPU memory |

## 7. Results

### 7.1 Overall comparison

| Method | PSNR seen | PSNR interp. | PSNR extrap. | SSIM seen | LPIPS seen (lower is better) |
|---|---|---|---|---|---|
| Blurred input | 23.02 | 22.65 | 20.85 | 0.587 | 0.470 |
| Wiener (known PSF) | 25.33 | 24.95 | 23.17 | 0.690 | 0.380 |
| **TV (known PSF)** | **26.45** | **26.09** | **23.63** | **0.753** | **0.225** |
| Model A | 24.56 ± 0.05 | 23.45 ± 0.02 | 21.52 ± 0.03 | 0.676 | 0.355 |
| Model B, λ₂ = 0.03 (selected) | 24.57 ± 0.05 | 23.43 ± 0.05 | 21.52 ± 0.02 | 0.675 | 0.353 |
| Model B, λ₂ = 1 | 24.55 ± 0.01 | 23.42 ± 0.03 | 21.49 ± 0.01 | 0.671 | 0.343 |
| Model A + DC (known PSF) | 25.78 ± 0.03 | 25.11 ± 0.03 | 23.20 ± 0.01 | 0.718 | 0.314 |
| Model B + DC (known PSF) | 25.77 ± 0.04 | 25.09 ± 0.04 | 23.20 ± 0.01 | 0.717 | 0.314 |

± is the standard deviation over 3 seeds. Full table with MSE: `main_comparison.csv`.

![Training curves](results/plots/training_curves.png)

### 7.2 Choosing the physics weight

| λ₂ | 0 (A) | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 | physics only |
|---|---|---|---|---|---|---|---|---|
| Validation PSNR (dB) | 25.704 | **25.745** | 25.698 | 25.723 | 25.673 | 25.580 | 25.372 | 24.824 |
| Misfit $\|H\hat{x}-y\|^2$ per pixel (×10⁻⁴) | 3.179 | 3.146 | 3.114 | 3.072 | 2.933 | 2.817 | 2.774 | 2.836 |

The loss does what it says: the misfit falls steadily as λ₂ grows, towards the true noise power of 2.33×10⁻⁴. Reconstruction quality does not follow. The differences up to
λ₂ = 0.3 are comparable to the seed-to-seed spread, so the selection of 0.03 is close to arbitrary.

![Physics weight sweep](results/plots/lambda_sweep.png)

### 7.3 Experiment A: blur strength

| Gaussian σ | 0.5 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Blurred input | 31.80 | 26.64 | 23.41 | 22.02 | 21.17 |
| Wiener | 32.82 | 28.77 | 25.33 | 23.86 | 22.93 |
| TV | **35.42** | **29.66** | **25.77** | 24.19 | **23.16** |
| Model A | 27.60 | 28.33 | 25.34 | 24.23 | 22.42 |
| Model B | 27.68 | 28.33 | 25.39 | 24.22 | 22.41 |
| Model A + DC | 33.80 | 29.27 | 25.74 | **24.34** | 23.10 |

A and B are indistinguishable. **Both networks fail for blur milder than they were trained on**: at σ = 0.5 their output is 4 dB *worse* than the blurred input, because they sharpen an image that is already nearly sharp.

![Blur strength](results/plots/ssim_psnr_vs_blur_strength.png)

### 7.4 Experiment B: noise

PSNR (dB), mean over three blurs. Training noise covers σ up to 0.03.

| Method | σ=0 | 0.01 | 0.03 | 0.05 | 0.08 | Poisson peak 100 |
|---|---|---|---|---|---|---|
| Wiener | 28.96 | 24.78 | 23.32 | 22.65 | 21.71 | 22.20 |
| TV | 28.47 | **25.84** | **24.45** | **23.73** | **22.99** | **23.34** |
| Model A | 24.87 | 24.61 | 23.65 | 22.45 ± 0.24 | 19.74 ± 0.46 | 21.14 |
| Model B | 24.90 | 24.62 | 23.60 | 22.39 ± 0.25 | 19.99 ± 0.26 | 21.21 |
| Model B, λ₂ = 1 | 24.88 | 24.58 | 23.37 | 21.85 ± 0.11 | 18.97 ± 0.24 | 20.41 |
| Model A + DC | **29.13** | 25.46 | 23.83 | 22.55 | 19.85 | 21.25 |

Averaged over all noise levels, B − A is +0.03 dB (−0.13 to +0.18) at λ₂ = 0.03 and **−0.26 dB (−0.49 to −0.03)** at λ₂ = 1; for Poisson noise at λ₂ = 1 it is −0.36 dB (−0.59 to −0.12).
The physics loss did not improve noise robustness, and the heavier weight reduced it. All networks degrade quickly outside the training noise range.

![Noise](results/plots/psnr_vs_noise.png)

### 7.5 Experiment C: unseen PSFs

PSNR (dB) by blur family:

| Group | Family | Blurred | Wiener | TV | A | B | A + DC |
|---|---|---|---|---|---|---|---|
| interpolated | Gaussian | 23.60 | 25.52 | 25.98 | 25.20 | 25.17 | 25.90 |
| | motion | 22.05 | 24.61 | 26.17 | 22.31 | 22.30 | 24.65 |
| | defocus | 22.87 | 25.05 | 26.05 | 23.97 | 23.95 | 25.24 |
| extrapolated | Gaussian | 21.36 | 23.14 | 23.39 | 22.90 | 22.89 | 23.39 |
| | motion | 20.46 | 23.29 | 23.88 | 20.48 | 20.47 | 23.18 |
| | defocus | 20.62 | 22.97 | 23.62 | 20.86 | 20.89 | 22.86 |

The networks lose about half of their gain on unseen blurs (1.54 dB seen, 0.80 dB interpolated, 0.67 dB extrapolated). For longer motion blurs they do essentially nothing.
Physics in the loss did not change this. Physics at inference did: A + DC gained 2.76, 2.46 and 2.35 dB. Wiener and TV do not depend on training blurs at all.

![Unseen PSFs](results/plots/generalization_unseen_psf.png)

![Unseen motion blur, reconstructions and error maps](results/plots/visual_unseen_motion.png)

### 7.6 Experiment D: training on one blur family, testing on another

PSNR change relative to the blurred input (dB), Model A / Model B:

| Trained on | Gaussian | motion | defocus |
|---|---|---|---|
| Gaussian | +2.55 / +2.55 | −0.52 / −0.48 | +0.59 / +0.60 |
| motion | −0.86 / −0.84 | +2.23 / +2.20 | −0.25 / −0.21 |
| mixed | +1.94 / +1.95 | +0.94 / +0.94 | +2.35 / +2.35 |

Applying a network to the wrong blur family usually made the image worse, with or without the physics loss. No B − A difference at λ₂ = 0.03 is separable from zero.
At λ₂ = 1, training on motion blur lost 0.15 dB on motion blur (−0.27 to −0.02).

![Blur type transfer](results/plots/blur_type_transfer.png)

### 7.7 Experiment E: data efficiency

| Training images | A | B, λ₂ = 0.03 | B − A | B, λ₂ = 1 | B(λ₂ = 1) − A |
|---|---|---|---|---|---|
| 25 (10%) | 24.62 ± 0.06 | 24.59 ± 0.09 | −0.03 (−0.10, +0.05) | 24.62 ± 0.08 | 0.00 (−0.11, +0.11) |
| 62 (25%) | 24.59 ± 0.04 | 24.54 ± 0.05 | −0.05 (−0.08, −0.03) | 24.58 ± 0.07 | −0.01 (−0.08, +0.06) |
| 125 (50%) | 24.51 ± 0.16 | 24.52 ± 0.09 | +0.01 (−0.24, +0.26) | 24.58 ± 0.06 | +0.07 (−0.25, +0.40) |
| 250 (100%) | 24.56 ± 0.05 | 24.57 ± 0.05 | 0.00 (−0.10, +0.11) | 24.55 ± 0.01 | −0.01 (−0.10, +0.07) |

**This experiment could not answer the data-efficiency question as designed.** Model A does as well with 25 images as with 250, because every step simulates new
crops, blurs and noise. The number of sharp images was not the bottleneck. Longer training did not change that: at 20,000 steps, 25 images reached 25.65 dB and 250 reached 25.59 dB.
The follow-up runs in Section 8.1 therefore limit the number of *pairs* instead.

![Data size](results/plots/performance_vs_dataset_size.png)

### 7.8 Experiment F: wrong PSF

**In the training loss** (λ₂ = 1, 2 seeds, change in PSNR relative to Model A on seen blurs):

| Assumed PSF | correct | 0.5× width | 0.75× | 1.5× | 2× | wrong family | no blur (H = I) |
|---|---|---|---|---|---|---|---|
| B − A (dB) | −0.02 | −0.42 | −0.17 | −0.06 | −0.20 | −0.01 | −0.83 |

Only the 0.5× (−0.61 to −0.24) and "no blur" (−0.86 to −0.81) intervals exclude zero. At λ₂ = 0.03 every error costs at most 0.05 dB, because the supervised loss dominates.
Underestimating the blur hurts more than overestimating it. A likely reason is that a too-narrow $H$ asks for an output nearly as blurred as $y$.

**At inference** (PSNR in dB, seen blurs; Model A alone, which needs no PSF, reaches 24.6):

| Assumed PSF | correct | 0.5× | 0.75× | 1.5× | 2× | wrong family | no blur |
|---|---|---|---|---|---|---|---|
| Wiener | 25.33 | 22.27 | 23.25 | 21.17 | 18.79 | 23.04 | 22.94 |
| Model A + DC (seed 0) | 25.81 | 23.01 | 24.20 | 22.58 | 20.85 | 23.80 | 23.13 |

With any PSF error tested, both methods fall below the blind network. The regularisation weight stayed tuned for the correct PSF; a user who suspected an error could raise it and lose less.

![Mismatch](results/plots/forward_model_mismatch.png)

### 7.9 Where the error lies

Error energy (×10⁻⁴, 3-seed mean, noise σ = 0.01) split by how much of each frequency the blur keeps: preserved $|\hat{H}|^2 \ge 0.1$, attenuated down to $10^{-3}$, destroyed below that.

| Model | Gaussian: pres. / atten. / destr. | Motion | Defocus |
|---|---|---|---|
| A | 1.05 / 9.5 / 33.4 | 5.00 / 50.0 / 16.3 | 1.05 / 23.9 / 17.4 |
| B, λ₂ = 1 | 1.01 / 10.0 / 33.7 | 4.09 / 51.4 / 16.5 | 0.85 / 23.3 / 17.6 |
| B, λ₂ = 10 | 0.91 / 13.3 / 35.0 | 3.28 / 55.7 / 16.8 | 0.62 / 32.8 / 18.4 |
| A + DC | 0.18 / 6.7 / 33.2 | 0.44 / 30.4 / 16.0 | 0.15 / 20.6 / 17.2 |

This confirms the analysis of Section 2.1. The physics loss reduces error in the preserved band, which holds only 2–7% of Model A's error. At λ₂ = 10 the attenuated band gets worse by more than that.
+DC, which uses $H$ directly, reduces both the preserved and the attenuated error. No method recovers much of the destroyed band.

![Spectral error](results/plots/spectral_error.png)

## 8. Ablation studies

All on seen blurs. "Reference" is the matching run without the physics loss.

### 8.1 Follow-up: few stored pairs, with and without extra blurred photographs

Here the training set is 200 fixed pairs (25 images × 8 crops), as if pairs had to be measured rather than simulated. The "extra measurements" are blurred patches of the other 225 images, *with known PSF and without ground truth*.

| Training data | λ₂ | PSNR | Change from reference |
|---|---|---|---|
| Stored pairs, 16 per step | 0 | 21.59 ± 0.18 | reference |
| | 0.03 | 21.66 ± 0.18 | +0.07 (−0.20, +0.33) |
| | 1 | 21.77 ± 0.12 | +0.18 (−0.41, +0.76) |
| Stored pairs, 8 per step | 0 | 22.17 ± 0.17 | reference |
| + extra measurements, 8 per step | 0.1 | 22.40 ± 0.05 | +0.23 (−0.14, +0.60) |
| + extra measurements, 8 per step | 1 | **23.12 ± 0.14** | **+0.96 (+0.22, +1.69)** |

- The gain also holds for interpolated blurs, +0.84 dB (+0.07 to +1.60), and extrapolated blurs, +0.19 dB (+0.04 to +0.34), and for each blur family separately.
- On the pairs alone the physics loss adds little that can be separated from noise. The benefit comes from the extra measurements, which only the physics loss can use.
- **It is no substitute for simulation.** Generating pairs on the fly from the same 25 sharp images reached 24.62 dB, 1.5 dB more. If $H$ is known and sharp images exist, simulating pairs is the better use of that knowledge.

### 8.2 Extra unlabelled measurements when pairs are simulated

| Variant (10% of images labelled) | PSNR | Change |
|---|---|---|
| Model A, 16 labelled patches per step | 24.62 | reference 1 |
| 8 labelled patches, λ₂ = 0 | 24.25 | −0.37 vs reference 1 |
| 8 labelled + 8 unlabelled, λ₂ = 0.1 | 24.32 | +0.07 (−0.14, +0.28) vs λ₂ = 0 |
| 8 labelled + 8 unlabelled, λ₂ = 1 | 24.41 | +0.16 (−0.02, +0.33) vs λ₂ = 0 |

All three seeds improve at λ₂ = 1, but the interval just includes zero. For a fixed batch size, replacing labelled patches by unlabelled ones was a net loss.

### 8.3 Other ablations

| Question | Result |
|---|---|
| Is the harm at λ₂ = 10 caused by fitting noise? | Mostly not. With the noise-free target $Hx$ the loss is −0.22 dB, against −0.27 dB with $y$ (2 seeds). The re-weighting of frequencies matters more. |
| Does longer training reveal a benefit? | No. After 20,000 steps B − A is +0.03 dB (−0.01, +0.07) at λ₂ = 0.03 and +0.02 dB (−0.02, +0.06) at λ₂ = 1. |
| Were the networks undertrained? | Yes. 4× longer training gives +1.03 dB on seen blurs (25.59 dB), still below TV. It *loses* 0.12 dB on interpolated blurs: the networks specialise to the training blurs. |
| Can the network learn from physics alone? | Only partly: 23.74 dB on seen blurs, against 24.56 dB for Model A and 23.02 dB for the blurred input (1 seed). |

![Effect of the physics loss in every regime](results/plots/regimes_B_minus_A.png)

**Multiple comparisons.** Over all training regimes and blur groups we made 24 PSNR and 24 SSIM comparisons at λ₂ = 0.03. One of each excludes zero, both at 62 images and both *against* the physics loss. About one in twenty is expected by chance.
At λ₂ = 1, 3 of 30 PSNR intervals favour the physics loss (all three are the extra-measurement runs) and 5 favour Model A. For SSIM it is 1 and 13.

## 9. Discussion

### 9.1 Answer to the research question

| Claim tested | Physics in the loss, paired data | Physics at inference (known PSF) |
|---|---|---|
| Better reconstruction | No. In the main comparison any effect is below about 0.1 dB | Yes, +1.22 dB over Model A |
| Better generalisation to unseen blur | No | Yes, +1.66 dB interpolated, +1.68 dB extrapolated |
| Better data efficiency | Not with simulated pairs. Yes with few stored pairs plus extra blurred photographs | Not tested |
| Better noise robustness | No; worse at λ₂ = 1 | Only within the training noise range |
| Robust to a wrong PSF | Yes at λ₂ = 0.03, where the loss has little influence. No at λ₂ = 1 | No; falls below the blind network |

### 9.2 Demonstrated here

- The physics loss lowers data misfit without improving PSNR or SSIM in paired training, at every weight tested.
- Its effect on the error is confined to frequencies that were already well reconstructed.
- With simulated pairs, sharp-image count between 25 and 250 does not limit this network.
- The physics loss helps when it opens access to measurements that have no ground truth.
- An accurate PSF at inference is worth more than anything we did to the training loss, and an inaccurate one is worse than none.

### 9.3 Interpretation, not directly tested

- *Why λ₂ = 1 gives lower SSIM and less noise robustness.* The physics loss rewards agreement with the noisy $y$, which may favour less denoising. The weak dependence on the noise-free target in Section 8.3 suggests this is only part of the explanation.
- *Why λ₂ = 1 gives slightly better LPIPS on seen blurs* (0.343 against 0.355; lower in all three seeds, interval includes zero). The output may keep more fine-grained, noise-like texture, which LPIPS penalises less than smoothness. On the noise test the sign reverses (+0.020, +0.015 to +0.024).
- *Why TV wins.* It knows the PSF and is tuned for each condition. The blind network must also infer the blur, with 1.35 M parameters and under two minutes of training.
- A network that takes the PSF as input would probably close much of the gap to TV. We did not train one.

### 9.4 When physics-informed training can be worse

1. The weight is large, so easy frequencies crowd out hard ones.
2. The assumed PSF is wrong, above all too narrow.
3. Test noise exceeds training noise.
4. Unlabelled data displace labelled data in a fixed training budget.

### 9.5 Practical guidance for this setting

- PSF known accurately: use TV, or a network followed by data consistency.
- PSF unknown: use a blind network trained on a wide range of simulated blurs, including very mild ones.
- Few real pairs, many real blurred images with calibrated PSFs, and no way to simulate: a physics loss on the unpaired images is worthwhile.

## 10. Limitations

- **Synthetic data only.** Blur is spatially uniform, images are grey-scale, and there is no camera response, saturation, compression or object motion.
- **Small, briefly trained networks.** The main results use 5000 steps, about 1 dB short of what 20,000 steps give. The A/B conclusion held at 20,000 steps, but larger models were not tested.
- **Few seeds.** Three for most comparisons, two for wrong-PSF training and noise-free targets. Effects below about 0.1 dB cannot be excluded.
- **Exploratory runs.** The one clear benefit of the physics loss comes from runs added after seeing earlier results. The λ₂ values there (0.1 and 1) were set in advance, not tuned on validation data. It should be confirmed independently.
- **Unequal information.** Wiener, TV and +DC know the PSF and are tuned per condition. Real use would need estimates of both.
- **Tuning correction.** In a first evaluation, the TV and +DC weight grids were too narrow in 41 cases. They were widened and only those cases were recomputed. TV improved by up to 6 dB at high noise. Old values are kept in `results/retuned_conditions.json`. In 7 noisy cases the +DC weight still sits at the top of its grid, which means "leave the network output unchanged".
- **One form of physics-informed learning.** Unrolled, PSF-conditioned and null-space networks were not trained.

## 11. Conclusion

For image deblurring with paired training data, adding $\|H\hat{x}-y\|^2$ to the loss did not improve quality, generalisation, data efficiency or noise robustness. The reason is structural: the term repeats information the
supervised loss already has, and is silent about what the blur destroyed. The same physical knowledge was useful in two other places: at inference, when the PSF was accurate, and as a training signal for measurements without ground truth.
In these experiments, *where* the physics entered mattered more than *whether* it was included.

## 12. Future research directions

1. Train PSF-conditioned and unrolled networks under the same protocol, and compare them with TV at equal information.
2. Confirm the extra-measurement result with more seeds, other pair counts and weights tuned on validation data.
3. Replace the plain physics loss by a noise-aware one (SURE, Metzler et al., 2018; Noise2Inverse, Hendriksen et al., 2020), or add equivariance (Chen et al., 2021) to reach the null space.
4. Estimate the PSF jointly with the image, and measure how accurate it must be for +DC to beat the blind network.
5. Test on real blurred photographs, for example the GoPro data of Nah et al. (2017), where blur is not uniform.

## References

Bibliographic details were checked against OpenAlex, except where marked †.

- Aggarwal, H. K., Mani, M. P., Jacob, M. (2019). MoDL: Model-based deep learning architecture for inverse problems. *IEEE TMI*. doi:10.1109/TMI.2018.2865356
- Arbeláez, P., Maire, M., Fowlkes, C., Malik, J. (2011). Contour detection and hierarchical image segmentation. *IEEE TPAMI*. doi:10.1109/TPAMI.2010.161
- Arridge, S., Maass, P., Öktem, O., Schönlieb, C.-B. (2019). Solving inverse problems using data-driven models. *Acta Numerica*. doi:10.1017/S0962492919000059
- Boyd, S., Parikh, N., Chu, E., Peleato, B., Eckstein, J. (2011). Distributed optimization and statistical learning via the alternating direction method of multipliers. *Foundations and Trends in Machine Learning*. doi:10.1561/2200000016
- Chen, D., Tachella, J., Davies, M. E. (2021). Equivariant imaging: Learning beyond the range space. *ICCV*. doi:10.1109/ICCV48922.2021.00434
- Dong, J., Roth, S., Schiele, B. (2020). Deep Wiener deconvolution: Wiener meets deep learning for image deblurring. *NeurIPS*.
- Hansen, P. C., Nagy, J. G., O'Leary, D. P. (2006). *Deblurring Images: Matrices, Spectra, and Filtering*. SIAM. doi:10.1137/1.9780898718874
- Hendriksen, A. A., Pelt, D. M., Batenburg, K. J. (2020). Noise2Inverse: Self-supervised deep convolutional denoising for tomography. *IEEE TCI*. doi:10.1109/TCI.2020.3019647
- Karniadakis, G. E., Kevrekidis, I. G., Lu, L., Perdikaris, P., Wang, S., Yang, L. (2021). Physics-informed machine learning. *Nature Reviews Physics*. doi:10.1038/s42254-021-00314-5
- Kingma, D. P., Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*. arXiv:1412.6980
- Metzler, C. A., Mousavi, A., Heckel, R., Baraniuk, R. G. (2018). Unsupervised learning with Stein's unbiased risk estimator. arXiv:1805.10531
- Nah, S., Kim, T. H., Lee, K. M. (2017). Deep multi-scale convolutional neural network for dynamic scene deblurring. *CVPR*. doi:10.1109/CVPR.2017.35
- Ongie, G., Jalal, A., Metzler, C. A., Baraniuk, R. G., Dimakis, A. G., Willett, R. (2020). Deep learning techniques for inverse problems in imaging. *IEEE JSAIT*. doi:10.1109/JSAIT.2020.2991563
- Raissi, M., Perdikaris, P., Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*. doi:10.1016/j.jcp.2018.10.045
- Reeves, S. J. (2005). Fast image restoration without boundary artifacts. *IEEE TIP*. doi:10.1109/TIP.2005.854474
- Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*. doi:10.1007/978-3-319-24574-4_28
- Rudin, L. I., Osher, S., Fatemi, E. (1992). Nonlinear total variation based noise removal algorithms. *Physica D*. doi:10.1016/0167-2789(92)90242-F
- Schwab, J., Antholzer, S., Haltmeier, M. (2019). Deep null space learning for inverse problems. *Inverse Problems*. doi:10.1088/1361-6420/aaf14a
- Shi, W., et al. (2016). Real-time single image and video super-resolution using an efficient sub-pixel convolutional neural network. *CVPR*. doi:10.1109/CVPR.2016.207
- Tikhonov, A. N., Arsenin, V. Y. (1977). *Solutions of Ill-Posed Problems*. Winston. †
- Venkatakrishnan, S. V., Bouman, C. A., Wohlberg, B. (2013). Plug-and-play priors for model based reconstruction. *GlobalSIP*. doi:10.1109/GlobalSIP.2013.6737048
- Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE TIP*. doi:10.1109/TIP.2003.819861
- Wiener, N. (1949). *Extrapolation, Interpolation, and Smoothing of Stationary Time Series*. MIT Press. doi:10.7551/mitpress/2946.001.0001
- Zhang, K., Zuo, W., Gu, S., Zhang, L. (2017). Learning deep CNN denoiser prior for image restoration. *CVPR*. doi:10.1109/CVPR.2017.300
- Zhang, K., Zuo, W., Zhang, L. (2018a). FFDNet: Toward a fast and flexible solution for CNN-based image denoising. *IEEE TIP*. doi:10.1109/TIP.2018.2839891
- Zhang, R., Isola, P., Efros, A. A., Shechtman, E., Wang, O. (2018b). The unreasonable effectiveness of deep features as a perceptual metric. *CVPR*. doi:10.1109/CVPR.2018.00068
