"""Definition of every training run in the study.

Runs are grouped in stages that can be executed separately and resumed. Names
encode the factors, e.g. `mixed_f100_lam0.1_s0` = mixed PSF pool, 100% of the
images, lambda_2 = 0.1, seed 0. `lam0` is Model A.
"""
from __future__ import annotations

SEEDS = (0, 1, 2)
LAMBDAS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
STRONG = 1.0  # deliberately heavy physics weight, used to expose sensitivities


def run_name(regime="mixed", fraction=1.0, lam=0.0, seed=0, suffix="") -> str:
    return f"{regime}_f{round(fraction * 100)}_lam{lam:g}{suffix}_s{seed}"


MISMATCHES = {
    "scale0.5": {"kind": "scale", "factor": 0.5},
    "scale0.75": {"kind": "scale", "factor": 0.75},
    "scale1.5": {"kind": "scale", "factor": 1.5},
    "scale2": {"kind": "scale", "factor": 2.0},
    "gaussfam": {"kind": "gaussian_family"},
    "delta": {"kind": "delta"},
}


def stages(lam_star: float) -> dict:
    """Ordered mapping stage -> {run name: options}. `lam_star` is the physics
    weight chosen on validation data after the `sweep` stage."""
    ab = (0.0, lam_star)
    st = {
        # Model A and the physics-weight sweep that selects Model B
        "main": {run_name(seed=s): dict(seed=s) for s in SEEDS},
        "sweep": {run_name(lam=l, seed=s): dict(seed=s, lam_phys=l) for s in SEEDS for l in LAMBDAS}
        | {"mixed_f100_physonly_s0": dict(seed=0, lam_sup=0.0, lam_phys=1.0)},
        # Experiment D
        "blur_types": {run_name(r, lam=l, seed=s): dict(regime=r, lam_phys=l, seed=s)
                       for s in SEEDS for r in ("gaussian", "motion") for l in ab},
        # Experiment E
        "data_efficiency": {run_name(fraction=f, lam=l, seed=s): dict(fraction=f, lam_phys=l, seed=s)
                            for s in SEEDS for f in (0.1, 0.25, 0.5) for l in ab},
        # Experiment F
        "mismatch": {run_name(lam=l, seed=s, suffix=f"_{m}"): dict(lam_phys=l, seed=s, mismatch=spec)
                     for s in SEEDS[:2] for m, spec in MISMATCHES.items()
                     for l in ((STRONG, lam_star) if m in ("scale0.5", "scale2", "delta") else (STRONG,))},
        # Experiments D and E repeated with the heavier weight. Added after the sweep
        # selected a very small lambda_2, for which B is almost identical to A.
        "strong_weight": {run_name(r, lam=STRONG, seed=s): dict(regime=r, lam_phys=STRONG, seed=s)
                          for s in SEEDS for r in ("gaussian", "motion")}
        | {run_name(fraction=f, lam=STRONG, seed=s): dict(fraction=f, lam_phys=STRONG, seed=s)
           for s in SEEDS for f in (0.1, 0.25, 0.5)},
        # Ablations
        "ablation_semi": {run_name(fraction=0.1, lam=l, seed=s, suffix="_semi"):
                          dict(fraction=0.1, lam_phys=l, seed=s, semi=True) for s in SEEDS for l in (0.1, 1.0)},
        "ablation_clean": {run_name(lam=l, seed=s, suffix="_clean"): dict(lam_phys=l, seed=s, phys_target="clean")
                           for s in SEEDS[:2] for l in (1.0, 10.0)},
        "ablation_static": {run_name(fraction=0.1, lam=l, seed=s, suffix="_static"):
                            dict(fraction=0.1, lam_phys=l, seed=s, static_pairs=8) for s in SEEDS for l in ab},
        "ablation_long": {run_name(lam=l, seed=0, suffix="_long"): dict(seed=0, lam_phys=l, steps=20000) for l in ab},
        # Added after seeing the results above. At 5000 steps the networks are still
        # improving and 25 images do as well as 250, so the planned Experiment E cannot
        # show a data-efficiency effect. These runs cover the regimes in which it could.
        "followup_scarce": {run_name(fraction=0.1, lam=STRONG, seed=s, suffix="_static"):
                            dict(fraction=0.1, lam_phys=STRONG, seed=s, static_pairs=8) for s in SEEDS}
        | {run_name(fraction=0.1, seed=s, suffix="_semi"): dict(fraction=0.1, seed=s, semi=True) for s in SEEDS}
        | {run_name(fraction=0.1, lam=l, seed=s, suffix="_semistatic"):
           dict(fraction=0.1, lam_phys=l, seed=s, semi=True, static_pairs=8) for s in SEEDS for l in (0.0, 0.1, STRONG)},
        "followup_long": {run_name(fraction=f, lam=l, seed=s, suffix="_long"):
                          dict(fraction=f, lam_phys=l, seed=s, steps=20000)
                          for s in SEEDS for f, l in ((1.0, 0.0), (1.0, STRONG), (0.1, 0.0), (0.1, STRONG), (1.0, lam_star))
                          if (f, l) not in ((1.0, 0.0), (1.0, lam_star)) or s != 0},
    }
    return st
