from pathlib import Path

import numpy as np


def paired_metrics(values, truth):
    if not values.size:
        return ("—",) * 4
    mse = np.mean(np.square(values.astype(float) - truth))
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    bias = 100 * (median - truth) / truth
    return f"{mse:.3f}", f"{np.sqrt(mse):.3f}", f"{bias:+.1f}", f"{q25:.3f}–{q75:.3f}"


def main():
    files = Path(__file__).resolve().parents[2] / "results/files"
    shared = files / "box_comparison_6dec"
    with np.load(shared / "box_Gprime_maps.npz") as archive:
        labels, valid = archive["labels"], archive["valid"]
        frequencies = archive["freqs_Hz"]
        hetsi = archive["hetsi_inversion_KV_Gp_kPa"]

    tables = {}
    with np.load(files / "ahi_comparison_reference_1hz.npz") as reference:
        for k, hz in enumerate(frequencies):
            for sigma in (0, 1.5):
                for curl in (False, True):
                    key = f"k{k}_sigma{sigma:g}_curl{int(curl)}"
                    ahi = reference[key].real.astype(float) * hz**2 / 1000

                    for label, region in enumerate(("Background", "T1", "T2", "T3", "T4")):
                        mask = valid & (labels == label)
                        total = mask.sum()
                        truth = 3 if label == 0 else 10
                        ahi_valid = mask & np.isfinite(ahi)
                        hetsi_valid = mask & np.isfinite(hetsi)
                        common = ahi_valid & hetsi_valid
                        ahi_stats = paired_metrics(ahi[common], truth)
                        hetsi_stats = paired_metrics(hetsi[common], truth)
                        cells = [str(k), str(sigma), "on" if curl else "off", str(common.sum()),
                                 f"{100 * ahi_valid.sum() / total:.2f}", f"{100 * hetsi_valid.sum() / total:.2f}"]
                        cells.extend(f"{a} / {h}" for a, h in zip(ahi_stats[:3], hetsi_stats[:3]))
                        cells.extend((ahi_stats[3], hetsi_stats[3]))
                        title = f"{region} ({truth} kPa, {total} voxels)"
                        tables.setdefault(title, []).append("| " + " | ".join(cells) + " |")

    report = [
        "# Regional accuracy of the storage modulus G′",
        "",
        "Each row compares one AHI reconstruction with the same six-field HetSI inversion. "
        "Assumed frequencies in index order (Hz): " + ", ".join(f"{hz:g}" for hz in frequencies) + ". "
        "These frequencies are unconfirmed.",
        "",
        "Coverage is the percentage of eligible voxels in the region with a finite estimate from each method. "
        "All error and quartile columns use only the voxels recovered by both methods in that row. "
        "Paired entries give AHI / HetSI.",
        "",
        "MSE averages the squared voxel errors against the regional reference. RMSE is its square root. "
        "Median error is 100 × (median G′ − reference) / reference. "
        "Negative values indicate underestimation. Q1–Q3 gives the middle 50% of G′ estimates.",
    ]
    for title, rows in tables.items():
        report.extend(["", f"## {title}", "",
                       "| Index | σ (voxels) | Curl | Common voxels | AHI coverage (%) | HetSI coverage (%) | "
                       "MSE (kPa²) | RMSE (kPa) | Median error (%) | AHI Q1–Q3 (kPa) | HetSI Q1–Q3 (kPa) |",
                       "|" + " --- |" * 11, *rows])
    (files / "stiffness_accuracy.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
