"""Train and evaluate the whole study. Finished work is skipped, so the script can
be stopped and restarted at any time.

    python experiments/run_experiments.py                       # everything
    python experiments/run_experiments.py --stages main sweep   # selected stages
    python experiments/run_experiments.py --list                # status only
"""
import argparse
import datetime as dt
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.registry import LAMBDAS, MISMATCHES, SEEDS, STRONG, run_name, stages
from src.evaluate import Evaluator, all_conditions, select_conditions
from src.train import train_run
from src.utils import ROOT, load_config, load_json, save_json

LAM_FILE = ROOT / "results" / "lambda_selection.json"


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(ROOT / "results" / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def finished(name):
    return (ROOT / "checkpoints" / name / "resources.json").exists()


def select_lambda():
    """Physics weight with the best mean validation PSNR over seeds (test data unused)."""
    if LAM_FILE.exists():
        return load_json(LAM_FILE)["selected"]
    names = {l: [run_name(lam=l, seed=s) for s in SEEDS] for l in (0.0, *LAMBDAS)}
    if not all(finished(n) for v in names.values() for n in v):
        return None
    val = {l: [load_json(ROOT / "checkpoints" / n / "history.json")[-1]["val_psnr"] for n in v] for l, v in names.items()}
    best = max(LAMBDAS, key=lambda l: np.mean(val[l]))
    save_json(LAM_FILE, {"selected": best, "criterion": "mean final validation PSNR over seeds, among lambda > 0",
                         "val_psnr": {str(l): v for l, v in val.items()}})
    log(f"selected lambda_2 = {best}")
    return best


def final_evaluation(ev, cfg, lam):
    """Full condition grid with LPIPS for the headline methods, data-consistency
    variants, and PSF errors at inference time for the PSF-aware methods."""
    full, seen = all_conditions(cfg), select_conditions(cfg, ["seen"])
    ev.write_metadata(full)
    for m in ("blurred", "wiener"):
        ev.evaluate(m, full)
    heads = [run_name(lam=l, seed=s) for s in SEEDS for l in (0.0, lam)]
    for m in heads + [run_name(lam=STRONG, seed=s) for s in SEEDS]:
        ev.evaluate(m, full)
    for m in heads:
        ev.evaluate(m + "+dc", full)
    for tag, mm in MISMATCHES.items():
        ev.evaluate("wiener", seen, mismatch=mm, label=f"wiener@{tag}", lpips=False)
        for m in heads[:2]:
            ev.evaluate(m + "+dc", seen, mismatch=mm, label=f"{m}+dc@{tag}", lpips=False)
    ev.evaluate("tv", full)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="*")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    (ROOT / "results").mkdir(exist_ok=True)
    order = [*stages(0.1), "final"]
    wanted = a.stages or order
    if a.list:
        for s, runs in stages(select_lambda() or 0.1).items():
            print(f"{s:18s} {sum(map(finished, runs)):3d}/{len(runs)} trained")
        return
    ev = Evaluator(cfg)
    conds = select_conditions(cfg, ["seen", "interpolated", "extrapolated"])
    for stage in (s for s in order if s in wanted):
        lam = select_lambda()
        if lam is None and stage not in ("main", "sweep"):
            log(f"[wait] stage {stage} needs the finished lambda sweep; skipped")
            continue
        if stage == "final":
            t0 = time.time()
            final_evaluation(ev, cfg, lam)
            log(f"=== final evaluation finished in {(time.time() - t0) / 60:.1f} min")
            continue
        runs = stages(lam or 0.1)[stage]
        log(f"=== stage {stage}: {len(runs)} runs")
        t0 = time.time()
        for name, opts in runs.items():
            try:
                train_run(name, opts, cfg, log=log)
                ev.evaluate(name, conds, lpips=False)
            except Exception:  # record the failure and keep the queue going
                log(f"[FAILED] {name}\n{traceback.format_exc()}")
        log(f"=== stage {stage} finished in {(time.time() - t0) / 60:.1f} min")
    select_lambda()


if __name__ == "__main__":
    main()
