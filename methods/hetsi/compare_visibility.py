import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def target_visibility(field, labels, valid):
    background = field[valid & (labels == 0)]
    bg_median = np.nanmedian(background)
    bg_std = np.nanstd(background)
    medians = np.array([np.nanmedian(field[valid & (labels == label)]) for label in range(1, 5)])
    ratios = medians / bg_median if bg_median != 0 else np.full(4, np.nan)
    cnrs = abs(medians - bg_median) / bg_std if bg_std > 0 else np.full(4, np.nan)
    return ratios, cnrs


def main():
    results = Path(__file__).resolve().parents[2] / "results"
    files = results / "files"
    with (files / "ahi_visibility_z5.csv").open(newline="") as file:
        ahi = {(row["target"], int(row["k"])): (float(row["median_ratio"]), float(row["cnr"]))
               for row in csv.DictReader(file)
               if float(row["sigma_voxels"]) == 0 and row["use_curl"] == "False"}

    fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True)
    with np.load(files / "box_comparison_6dec/box_Gprime_maps.npz") as maps:
        labels = maps["labels"][:, :, 5]
        valid = maps["valid"][:, :, 5]
        inversion = target_visibility(maps["hetsi_inversion_KV_Gp_kPa"][:, :, 5], labels, valid)
        discovery = target_visibility(maps["hetsi_discovery_shear_Gp_kPa"][:, :, 5], labels, valid)
        for column, radius in enumerate((10, 5, 3, 2)):
            target = f"T{column + 1}"
            ratio_ax, cnr_ax = axes[:, column]
            ratio_ax.set_title(f"{target}  ·  r = {radius} mm", fontweight="bold")
            ratio_ax.axhline(10 / 3, color="0.35", linestyle="--", label="Expected G′ ratio (10/3)")
            ratio_ax.axhline(1, color="0.5", linestyle=":", label="Target = background")
            ratios, cnrs = zip(*(ahi[target, k] for k in range(6)))
            for ax, values in ((ratio_ax, ratios), (cnr_ax, cnrs)):
                ax.scatter(range(6), values, color="#286a94", s=32, label="AHI field", zorder=3)

            for x, metrics, name, marker, color in (
                (7, inversion, "I · HetSI inversion", "D", "#bb541f"),
                (8, discovery, "D · HetSI discovery", "s", "#197660"),
            ):
                for ax, values in zip((ratio_ax, cnr_ax), metrics):
                    ax.scatter(x, values[column], marker=marker, color=color, s=42, label=name, zorder=3)

            ratio_ax.set_ylim(0, 4.2)
            cnr_ax.set_ylim(bottom=0)
            cnr_ax.set_xticks([0, 1, 2, 3, 4, 5, 7, 8], ["0", "1", "2", "3", "4", "5", "I", "D"])
            for ax in (ratio_ax, cnr_ax):
                ax.axvline(6, color="0.84", linewidth=1)
                ax.grid(axis="y", alpha=0.15)
                ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Target / background median")
    axes[1, 0].set_ylabel("CNR (scale per target)")
    fig.suptitle("Target visibility in the central slice (z = 5)", fontsize=17)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncols=5, frameon=False, fontsize=9)
    fig.text(0.5, 0.085, "0–5: AHI without smoothing or curl     |     I, D: one fit using all six fields"
             "     |     Discovery ratio: relative shear coefficient", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 0.98))
    fig.savefig(results / "figures/target_visibility_z5.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
