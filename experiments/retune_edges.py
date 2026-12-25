"""Drop cached results whose tuned weight sat at the edge of the first, too narrow grids.

    python experiments/retune_edges.py

The first evaluation used narrower grids for TV and for the data-consistency weight.
Where the optimum was at an edge the baseline was handicapped. This removes exactly
those entries; the next `run_experiments.py --stages final` recomputes them with the
grids now in configs/config.yaml. Safe to rerun: it does nothing when no entry is stale.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_json, save_json

OLD_EDGES = {"wiener": (1e-7, 3e-1), "tv": (3e-5, 3e-3), "dc": (1e-4, 10.0)}


def main():
    f, marker = ROOT / "results" / "tuned_parameters.json", ROOT / "results" / "retuned_conditions.json"
    if marker.exists():
        print("already done; see", marker)
        return
    tuned, stale = load_json(f), []
    for key, v in tuned.items():
        method = key.split("|")[0]
        if v in OLD_EDGES["dc" if method.endswith("+dc") else method]:
            stale.append({"key": key, "old_value": v})
    for s in stale:
        method, cond = s["key"].split("|")[:2]
        p = ROOT / "results" / "per_image" / f"{method}.csv.gz"
        d = pd.read_csv(p)
        s["old_psnr"] = d.loc[d["condition"] == cond, "psnr"].mean()
        d[d["condition"] != cond].to_csv(p, index=False, float_format="%.6g")
        del tuned[s["key"]]
    save_json(f, tuned)
    save_json(marker, stale)
    print(f"{len(stale)} entries removed")


if __name__ == "__main__":
    main()
