import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ahi_mre import ahi


DEFAULT_INPUT = Path(__file__).resolve().parents[2] / "data/processed/shared_none.npz"


def load_fields(path):
    with np.load(path) as data:
        if "y_data" in data:
            fields = data["y_data"]
            spacing_mm = json.loads(data["metadata_json"].item())["spacing_mm_xyz"]
        else:
            fields = data["u_by_frequency"]
            spacing_mm = data["spacing_mm_xyz"]
    return fields, np.asarray(spacing_mm, dtype=float) / 1000


def region_masks(archive_path, field_shape):
    """Return the shared 3-D measurement masks in field (x, y, z) order."""
    with np.load(archive_path) as archive:
        labels = archive["labels"]
        valid = archive["valid"]
    if labels.shape != field_shape or valid.shape != field_shape:
        raise ValueError(f"Shared labels and valid mask must match field shape {field_shape}")
    return {name: valid & (labels == label)
            for label, name in enumerate(("BG", "T1", "T2", "T3", "T4"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_npz", type=Path, nargs="?", default=DEFAULT_INPUT,
                        help="Processed displacement field (default: data/processed/shared_none.npz)")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    fields, spacing_m = load_fields(args.input_npz)

    output = project / "results/files"
    archive_path = output / "box_comparison_6dec/box_Gprime_maps.npz"
    reference_hz = 1.0
    regions = region_masks(archive_path, fields.shape[1:4])
    maps = {}
    rows = []
    for k, field in enumerate(fields):
        for sigma in (0.0, 1.5):
            for use_curl in (False, True):
                result = ahi(field, spacing_m, reference_hz, rho=1000, sigma=sigma,
                             use_curl=use_curl, mask_frac=0.001, node_window=9)
                map_key = f"k{k}_sigma{sigma:g}_curl{int(use_curl)}"
                maps[map_key] = result["G"]
                recovered = np.isfinite(result["G"])
                storage = result["storage"]
                bg = storage[regions["BG"]]
                bg_median, bg_std = np.nanmedian(bg), np.nanstd(bg)
                for name, mask in regions.items():
                    total = np.count_nonzero(mask)
                    count = np.count_nonzero(recovered & mask)
                    median = np.nanmedian(storage[mask]) if count else np.nan
                    cnr = abs(median - bg_median) / bg_std if bg_std > 0 else np.nan
                    ratio = median / bg_median if bg_median != 0 else np.nan
                    rows.append((map_key, k, sigma, use_curl, reference_hz, name, count,
                                 total, round(100 * count / total, 4), cnr, ratio))

    np.savez_compressed(output / "ahi_comparison_reference_1hz.npz", **maps)
    with (output / "ahi_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("map_key", "k", "sigma_voxels", "use_curl", "reference_hz",
                         "region", "valid_voxels", "region_voxels", "valid_percent",
                         "cnr", "median_ratio"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
