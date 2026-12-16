"""Difference between HetSI's original Laplacian and the shared direct Laplacian.

Before the derivatives were shared, HetSI computed the Laplacian by applying its first-derivative
function (hsi.diff.fd, i.e. np.gradient) twice, while AHI used a direct second-derivative stencil.
This script measures how different the two Laplacians are on the same clean phantom field, which
is the reason both methods now use functions/diff_highorder.py (order 2, shifted edges).

Reported per frequency: the relative difference ||L_old - L_new|| / ||L_new|| over the evaluated
voxels (shared masks), per region, and the 90th percentile of the voxel-wise relative difference.

From the repository root:
    python analysis/laplacian_difference.py
    python analysis/laplacian_difference.py --hetsi-path ../hetsi

Writes results/laplacian_difference/laplacian_difference.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
sys.path.insert(0, str(ROOT / "functions"))

from preprocessing_shared import FREQUENCIES_HZ, preprocess  # noqa: E402
import diff_highorder as dh  # noqa: E402

REGIONS = ("BG", "T1", "T2", "T3", "T4")


def import_hetsi(path_hint):
    candidates = [Path(path_hint).resolve() if path_hint else None, ROOT / "hetsi", ROOT.parent / "hetsi"]
    for d in candidates:
        if d is not None and (d / "hetsi" / "diff.py").exists():
            sys.path.insert(0, str(d))
            import hetsi as hsi
            return hsi
    raise SystemExit("HetSI code not found: clone https://github.com/hampusmo/hetsi next to or inside the repo, "
                     "or pass --hetsi-path")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hetsi-path", default=None, help="folder that contains the hetsi package")
    args = parser.parse_args()
    hsi = import_hetsi(args.hetsi_path)

    raw = loadmat(ROOT / "data/raw/four_target_phantom.mat")["u_ft"]
    options = dict(offset_strategy="none", polynomial_degree=1, phase_offset_rad=None, noise_mode="none",
                   noise_level=None, noise_seed=0, filter="none", gaussian_sigma_vox=0, spacing_mm_xyz=[1, 1, 1])
    field, _ = preprocess(raw, options)
    field = field.astype(np.complex128)                     # (frequency, x, y, z, component)

    spacing = np.array([1, 1e-3, 1e-3, 1e-3, 1])            # metres on the spatial axes
    axes = (1, 2, 3)

    # Old HetSI Laplacian: first derivative applied twice (as in HetSI's train_boxfem.py)
    first = hsi.diff.fd(field, spacing, axes)
    second = hsi.diff.fd(first, np.append(spacing, 1), axes)
    lapl_old = hsi.diff.diff_to_lapl(second)
    # Shared Laplacian: direct second derivatives, order 2, shifted edges (used by both methods now)
    lapl_new = dh.lapl_direct(field, spacing, axes, order=2, edge="shifted")

    with np.load(ROOT / "results/files/box_comparison_6dec/box_Gprime_maps.npz") as m:
        labels, valid = m["labels"], m["valid"]

    rows = []
    for k, freq in enumerate(FREQUENCIES_HZ):
        diff = np.linalg.norm(lapl_old[k] - lapl_new[k], axis=-1)   # over the three components
        ref = np.linalg.norm(lapl_new[k], axis=-1)
        row = {"frequency_hz": freq}
        row["all_pct"] = 100 * np.sqrt((diff[valid] ** 2).sum() / (ref[valid] ** 2).sum())
        for label, name in enumerate(REGIONS):
            mask = valid & (labels == label)
            row[f"{name}_pct"] = 100 * np.sqrt((diff[mask] ** 2).sum() / (ref[mask] ** 2).sum())
        voxel = diff[valid] / np.maximum(ref[valid], 1e-30)
        row["voxel_p90_pct"] = 100 * np.percentile(voxel, 90)
        rows.append(row)

    print("Relative difference between the old HetSI Laplacian and the shared Laplacian (%)")
    print(f"{'Hz':>4} {'all':>6} " + " ".join(f"{r:>6}" for r in REGIONS) + f" {'p90':>6}")
    for row in rows:
        print(f"{row['frequency_hz']:>4} {row['all_pct']:6.1f} "
              + " ".join(f"{row[f'{r}_pct']:6.1f}" for r in REGIONS) + f" {row['voxel_p90_pct']:6.1f}")

    out = ROOT / "results/laplacian_difference"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "laplacian_difference.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(f"wrote {(out / 'laplacian_difference.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
