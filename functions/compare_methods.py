import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]
BOX = ROOT / "results/files/box_comparison_6dec/box_Gprime_maps.npz"
REGIONS = ("BG", "T1", "T2", "T3", "T4")


def from_gpu_script(meta):
    # The all-frequency runs made on the GPU store their settings in a flatter format
    # (fd_order, fd_edge, frequencies_hz, ... and no "method"/"config"). Convert it.
    meta = dict(meta)
    meta["method"] = {"method": "hetsi_kv6", "frequency_hz": "all", "order": meta["fd_order"],
                      "edge": meta["fd_edge"], "train_seed": meta.get("train_seed", 0)}
    meta.setdefault("config", {"save_maps": True})
    return meta


def read_runs(folder, method):
    for path in sorted((folder / method / "runs").glob("*/metadata.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if "method" not in meta and "fd_order" in meta:
            meta = from_gpu_script(meta)
        maps = path.with_name("maps.npz")
        if meta["method"]["method"] != method or not meta["config"].get("save_maps", True) or not maps.exists():
            print(f"Skipping {path.parent.name}: no matching saved maps")
            continue
        yield meta, maps


def conditions(meta, with_frequency=True):
    cfg = meta["config"]
    prep = meta["preprocessing"].copy()
    if prep["noise_mode"] == "none":
        prep.pop("noise_seed")
    if prep["offset_strategy"] != "polynomial":
        prep.pop("polynomial_degree")
    method = meta["method"]
    frequency = (meta["frequency_index"], method["frequency_hz"]) if with_frequency else ()
    return (meta["input_sha1"], *frequency,
            method.get("order"), method.get("edge"),            # both methods must use the same derivatives
            prep, cfg["rho_kg_m3"], cfg["viscosity_pa_s"], (ROOT / cfg["masks_npz"]).resolve())


def joint_conditions(meta):
    # For all-frequency HetSI: same preprocessing and derivatives as the AHI run (frequency is not matched).
    prep = meta["preprocessing"].copy()
    if prep["noise_mode"] == "none":
        prep.pop("noise_seed")
    if prep["offset_strategy"] != "polynomial":
        prep.pop("polynomial_degree")
    return (meta["method"].get("order"), meta["method"].get("edge"), prep)


def sweep_pairs(folder, hetsi_method="hetsi"):
    # hetsi_method "hetsi": one HetSI run per frequency, matched to the AHI run of the same frequency.
    # hetsi_method "hetsi_kv6": one HetSI run on all frequencies (Kelvin-Voigt); its map at the AHI
    # frequency is used, so every AHI run is matched on everything except the frequency.
    joint = hetsi_method == "hetsi_kv6"
    hetsi_runs = list(read_runs(folder, hetsi_method))
    for ahi, ahi_path in read_runs(folder, "ahi"):
        key = joint_conditions(ahi) if joint else conditions(ahi)
        matches = [(meta, path) for meta, path in hetsi_runs
                   if (joint_conditions(meta) if joint else conditions(meta)) == key]
        if len(matches) > 1:                                 # several HetSI training seeds: compare with seed 0
            matches = [(meta, path) for meta, path in matches if meta["method"].get("train_seed", 0) == 0]
        if len(matches) != 1:
            print(f"Skipping {ahi['run_id']}: {len(matches)} matching HetSI runs")
            continue
        hetsi, hetsi_path = matches[0]
        cfg = ahi["config"]
        hz = ahi["method"]["frequency_hz"]
        info = {"ahi_run": ahi["run_id"], "hetsi_run": hetsi["run_id"], "hetsi_method": hetsi_method,
                "frequency_hz": hz,
                "stencil": ahi["method"]["stencil"], "curl": ahi["method"]["curl"],
                **ahi["preprocessing"]}
        with np.load(ROOT / cfg["masks_npz"]) as masks, np.load(ahi_path) as a, np.load(hetsi_path) as h:
            labels = masks["labels"]
            loss = np.full(labels.shape, 2 * np.pi * hz * cfg["viscosity_pa_s"] / 1000)
            h_gp, h_gpp = h["Gp_kPa"], h["Gpp_kPa"]
            if joint:                                        # maps are (frequency, x, y, z)
                freqs = h["frequencies_hz"] if "frequencies_hz" in h.files else hetsi["frequencies_hz"]
                k = [float(f) for f in freqs].index(float(hz))
                h_gp = h_gp[k] if h_gp.ndim == 4 else h_gp    # G' (mu) may be stored once for all frequencies
                h_gpp = h_gpp[k] if h_gpp.ndim == 4 else h_gpp
            yield info, labels, masks["valid"], (
                (masks["gt_Gp_kPa"], a["Gp_kPa"], h_gp),
                (loss, a["Gpp_kPa"], h_gpp),
            )


def box_pairs():
    with np.load(BOX) as data:
        labels, valid = data["labels"], data["valid"]
        gp, gpp = data["gt_Gp_kPa"], data["gt_Gpp_kPa"]
        ahi_gp, ahi_gpp = data["ahi_plain_Gp_kPa"], data["ahi_plain_Gpp_kPa"]
        hetsi_gp, hetsi_gpp = data["hetsi_inversion_KV_Gp_kPa"], data["hetsi_inversion_KV_Gpp_kPa"]
        for k, hz in enumerate(data["freqs_Hz"]):
            info = {"ahi_run": f"ahi_plain_f{hz:g}", "hetsi_run": "hetsi_inversion_KV_multifrequency",
                    "frequency_hz": hz}
            yield info, labels, valid, ((gp, ahi_gp[k], hetsi_gp), (gpp[k], ahi_gpp[k], hetsi_gpp[k]))


def metrics(labels, eligible, common, truth, estimate):
    background = estimate[common & (labels == 0)]
    bg_median = np.median(background) if background.size else np.nan
    bg_std = np.std(background) if background.size else np.nan
    for label, region in enumerate(REGIONS):
        mask = eligible & (labels == label)
        paired = mask & common
        total = mask.sum()
        found = np.isfinite(estimate[mask]).sum()
        values, reference = estimate[paired], truth[paired]
        error = values - reference
        nonzero = reference != 0
        percent = 100 * error[nonzero] / reference[nonzero]
        mse = np.mean(error ** 2) if values.size else np.nan
        q1, median, q3 = np.percentile(values, [25, 50, 75]) if values.size else (np.nan,) * 3
        yield {
            "region": region,
            "eligible_voxels": total,
            "valid_voxels": found,
            "common_voxels": values.size,
            "coverage_pct": 100 * found / total if total else np.nan,
            "common_coverage_pct": 100 * values.size / total if total else np.nan,
            "true_median_kPa": np.median(reference) if values.size else np.nan,
            "median_kPa": median,
            "mse_kPa2": mse,
            "rmse_kPa": np.sqrt(mse),
            "median_error_pct": np.median(percent) if percent.size else np.nan,
            "iqr_kPa": q3 - q1,
            "cnr": abs(median - bg_median) / bg_std if bg_std > 0 else np.nan,
            "contrast_ratio": median / bg_median if bg_median != 0 else np.nan,
        }


def plot_row(fig, axes, maps, common, z, symbol, low, high, limit):
    truth, ahi, hetsi = [np.where(common[:, :, z], m[:, :, z], np.nan).T for m in maps]
    for ax in axes:
        ax.set_facecolor("#dedede")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_ylabel(symbol, fontsize=15)
    for ax, values in zip(axes[:3], (truth, ahi, hetsi)):
        image = ax.imshow(values, origin="lower", interpolation="nearest", cmap="viridis", vmin=low, vmax=high)
    for ax, values in zip(axes[3:], (ahi, hetsi)):
        error = ax.imshow(values - truth, origin="lower", interpolation="nearest", cmap="RdBu_r",
                          vmin=-limit, vmax=limit)
    fig.colorbar(image, ax=axes[:3], label="kPa", extend="both", shrink=0.85)
    fig.colorbar(error, ax=axes[3:], label="Error (kPa)", extend="both", shrink=0.85)


def compare(info, labels, valid, maps, z, output):
    if labels.ndim != 3 or valid.shape != labels.shape or not 0 <= z < labels.shape[2]:
        raise ValueError(f"Invalid grid or slice: labels {labels.shape}, valid {valid.shape}, z={z}")
    fig = Figure(figsize=(14, 6.6), layout="constrained")
    axes = fig.subplots(2, 5)
    if "filter" in info:
        noise = info["noise_mode"]
        if noise != "none":
            noise += f" {info['noise_level']:g}"
        setup = (f"Offset {info['offset_strategy']}   ·   Noise {noise}   ·   σ {info['gaussian_sigma_vox']:g} vox"
                 f"   ·   Stencil {info['stencil']}   ·   Curl {'on' if info['curl'] else 'off'}")
        if info.get("hetsi_method") == "hetsi_kv6":
            setup += "   ·   HetSI all frequencies (Kelvin–Voigt)"
    else:
        setup = "Plain AHI and multifrequency HetSI (Kelvin–Voigt)"
    fig.suptitle(f"{info['frequency_hz']:g} Hz    |    z = {z}    |    {setup}", fontsize=13)
    for ax, title in zip(axes[0], ("Ground truth", "AHI", "HetSI", "AHI − truth", "HetSI − truth")):
        ax.set_title(title)
    rows = []
    scales = (("Gp", "G′", -2, 12, 8), ("Gpp", "G″", -1, 2, 1.5))
    for row, volumes, (name, symbol, low, high, limit) in zip(axes, maps, scales):
        if any(m.shape != labels.shape for m in volumes):
            raise ValueError(f"{name} maps must match the label grid {labels.shape}")
        truth, ahi, hetsi = (m.astype(float, copy=False) for m in volumes)
        eligible = valid.astype(bool) & np.isfinite(truth)
        common = eligible & np.isfinite(ahi) & np.isfinite(hetsi)
        for method, estimate in (("AHI", ahi), ("HetSI", hetsi)):
            for stats in metrics(labels, eligible, common, truth, estimate):
                rows.append({**info, "modulus": name, "method": method, **stats})
        plot_row(fig, row, (truth, ahi, hetsi), common, z, symbol, low, high, limit)
    fig.supxlabel("Grey marks voxels excluded from the comparison", fontsize=10)
    fig.savefig(output / f"{info['ahi_run']}_z{z}.png", dpi=150)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare AHI and HetSI on common valid voxels.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--sweep", type=Path, default=ROOT / "results/sweep", help="Sweep output directory")
    inputs.add_argument("--box", action="store_true", help="Use archived plain AHI and multifrequency HetSI KV maps")
    parser.add_argument("--hetsi", choices=["single", "kv6"], default="single",
                        help="HetSI runs to compare with AHI: single (one per frequency, default) "
                             "or kv6 (all frequencies with Kelvin-Voigt)")
    parser.add_argument("--z", type=int, default=5, help="Slice for figures only")
    args = parser.parse_args()
    hetsi_method = "hetsi_kv6" if args.hetsi == "kv6" else "hetsi"
    pairs = box_pairs() if args.box else sweep_pairs(args.sweep, hetsi_method)
    if args.box:
        output = ROOT / "results/comparison/box"
    elif args.hetsi == "kv6":
        output = ROOT / "results/comparison/kv6"
    else:
        output = args.sweep / "comparison"
    rows = []
    for info, labels, valid, maps in pairs:
        output.mkdir(parents=True, exist_ok=True)
        rows.extend(compare(info, labels, valid, maps, args.z, output))
    if not rows:
        raise SystemExit("No matching sweep maps. Save both methods with run_sweep.py or use --box for the archive.")
    path = output / "comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()