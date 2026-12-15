"""Spread of the sweep results across noise seeds and HetSI training seeds (error estimates).

Groups the rows of a sweep summary.csv that differ only in noise_seed or train_seed and reports,
per setting and region, the mean, standard deviation, min and max of the median G' error and RMSE.

    python analysis/seed_variation.py                                   # results/sweep/*/summary.csv
    python analysis/seed_variation.py results/sweep/ahi/summary.csv     # one file

Writes <summary folder>/seed_variation.csv next to each summary file.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED_COLUMNS = ("run_id", "noise_seed", "train_seed", "runtime_s")
VALUES = ("Gp_median_kPa", "Gp_median_error_pct", "Gp_rmse_kPa", "Gp_cnr", "Gpp_median_error_pct")


def summarise(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "noise_seed" not in rows[0]:
        print(f"{path}: no seed columns (made with an older run_sweep.py), skipped")
        return
    keys = [k for k in rows[0] if k not in SEED_COLUMNS and k not in VALUES
            and not k.startswith(("Gp_", "Gpp_", "coverage", "voxels"))]
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)

    out_rows = []
    for key, members in groups.items():
        if len(members) < 2:
            continue                                   # one realisation: no spread to report
        out = dict(zip(keys, key))
        out["n_seeds"] = len(members)
        for name in VALUES:
            v = np.array([float(m[name]) for m in members if m.get(name) not in ("", "nan", None)])
            if v.size:
                out[f"{name}_mean"] = v.mean()
                out[f"{name}_sd"] = v.std(ddof=1) if v.size > 1 else np.nan
                out[f"{name}_min"], out[f"{name}_max"] = v.min(), v.max()
        out_rows.append(out)

    if not out_rows:
        print(f"{path}: every setting has a single seed; run with --noise-seeds or --train-seeds first")
        return
    target = path.with_name("seed_variation.csv")
    fields = list(dict.fromkeys(k for r in out_rows for k in r))
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {target.relative_to(ROOT) if target.is_relative_to(ROOT) else target} ({len(out_rows)} settings)")


def main():
    paths = [Path(a) for a in sys.argv[1:]] or sorted((ROOT / "results" / "sweep").glob("*/summary.csv"))
    for path in paths:
        summarise(path.resolve())


if __name__ == "__main__":
    main()
