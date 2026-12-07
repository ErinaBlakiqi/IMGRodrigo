import csv
from pathlib import Path

import numpy as np


def paired_metrics(values, truth, summary_row):
    if not values.size:
        return ("—",) * 4
    mse = np.mean(np.square(values.astype(float) - truth))
    if summary_row is None:
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        bias = 100 * (median - truth) / truth
    else:
        q25, q75, bias = (float(summary_row[key]) for key in
                          ("q25_kPa", "q75_kPa", "median_error_pct"))
    return f"{mse:.3f}", f"{np.sqrt(mse):.3f}", f"{bias:+.1f}", f"{q25:.3f}–{q75:.3f}"


def main():
    files = Path(__file__).resolve().parents[2] / "results/files"
    shared = files / "box_comparison_6dec"
    with (shared / "summary.csv").open(newline="", encoding="utf-8") as file:
        summary = {(r["method"], r["region"]): r for r in csv.DictReader(file)}
    with np.load(shared / "box_Gprime_maps.npz") as archive:
        labels, valid = archive["labels"], archive["valid"]
        frequencies = archive["freqs_Hz"]
        hetsi = archive["hetsi_inversion_KV_Gp_kPa"]
        plain = archive["ahi_plain_Gp_kPa"]
        smooth_curl = archive["ahi_soundharya_Gp_kPa"]

    tables = {}
    with np.load(files / "ahi_comparison_reference_1hz.npz") as reference:
        for k, hz in enumerate(frequencies):
            for sigma in (0, 1.5):
                for curl in (False, True):
                    method = None
                    if sigma == 0 and not curl:
                        ahi = plain[k]
                        method = f"ahi_plain_{hz:g}Hz"
                    elif sigma == 1.5 and curl:
                        ahi = smooth_curl[k]
                        method = f"ahi_soundharya_{hz:g}Hz"
                    else:
                        key = f"k{k}_sigma{sigma:g}_curl{int(curl)}"
                        ahi = reference[key].real.astype(float) * hz**2 / 1000

                    for label, region in enumerate(("background", "T1_r10", "T2_r5", "T3_r3", "T4_r2")):
                        mask = valid & (labels == label)
                        total = mask.sum()
                        truth = 3 if label == 0 else 10
                        ahi_valid = mask & np.isfinite(ahi)
                        hetsi_valid = mask & np.isfinite(hetsi)
                        common = ahi_valid & hetsi_valid
                        metrics = []
                        for name, field, recovered in ((method, ahi, ahi_valid),
                                                       ("hetsi_inversion_KV", hetsi, hetsi_valid)):
                            row = summary[name, region] if name and np.array_equal(common, recovered) else None
                            metrics.append(paired_metrics(field[common], truth, row))
                        ahi_stats, hetsi_stats = metrics
                        cells = [str(k), str(sigma), "on" if curl else "off", str(common.sum()),
                                 f"{100 * ahi_valid.sum() / total:.2f}", f"{100 * hetsi_valid.sum() / total:.2f}"]
                        cells.extend(f"{a} / {h}" for a, h in zip(ahi_stats[:3], hetsi_stats[:3]))
                        cells.extend((ahi_stats[3], hetsi_stats[3]))
                        region_name = region.split("_")[0].capitalize()
                        title = f"{region_name} ({truth} kPa, {total} voxels)"
                        tables.setdefault(title, []).append("| " + " | ".join(cells) + " |")

    report = [
        "# Regional accuracy of the storage modulus G′",
        "",
        "Each row compares one AHI reconstruction with the same six-field HetSI inversion. "
        "Indices 0–5 assume 50, 60, 70, 80, 90 and 100 Hz, respectively. These frequencies are unconfirmed.",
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
