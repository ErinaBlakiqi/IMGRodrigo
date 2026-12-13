"""Central configuration and automated sweep for the four-target phantom comparison.

Every option for every run is set in CONFIG below. The script never reads options from
anywhere else, so one run can always be reproduced from the metadata file it writes.

    python run_sweep.py                     # run every combination in CONFIG
    python run_sweep.py --dry-run           # list the combinations without running them
    python run_sweep.py --rerun results/sweep/runs/<run_id>/metadata.json   # reproduce one run

Pipeline per combination:
    raw u_ft -> shared preprocessing (offset, noise, filter; once per preprocessing setting)
             -> method (AHI or HetSI) per frequency, curl and stencil setting
             -> G' and G'' maps, regional metrics against the ground truth, runtime
"""

import argparse
import csv
import hashlib
import inspect
import json
import subprocess
import sys
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "preprocessing"))
sys.path.insert(0, str(ROOT / "methods" / "ahi"))

from preprocessing_shared import FREQUENCIES_HZ, preprocess  # noqa: E402
from ahi_mre import ahi  # noqa: E402


# ============================================================================ CONFIG
# Change options here only. Lists are swept: every combination of every list is run.
CONFIG = {
    # --- data
    "input_mat": "data/raw/four_target_phantom.mat",
    "masks_npz": "results/files/box_comparison_6dec/box_Gprime_maps.npz",  # labels, valid, ground truth
    "output_dir": "results/sweep",

    # --- what to sweep
    "methods": ["ahi"],                  # "ahi", "hetsi" (HetSI needs the adapter, see run_hetsi below)
    "frequencies_hz": [50, 60, 70, 80, 90, 100],   # confirmed 50-100 Hz in 10 Hz steps (group chat, 13 Dec)

    # Preprocessing (shared by all methods). Each entry is one setting.
    "offset_strategies": ["none"],      # "none", "mean", "polynomial"  (team still to choose one)
    "polynomial_degree": 1,
    "noise_levels": [                    # 3 noise levels (10 Dec meeting). PLACEHOLDER values: Davide to set.
        {"mode": "none", "level": None},
        {"mode": "snr", "level": 30},    # SNR in dB
        {"mode": "snr", "level": 20},
    ],
    "noise_seed": 0,                     # fixed so every method gets exactly the same noisy field
    "filters": [                         # 3 filter settings (10 Dec meeting). PLACEHOLDER values: Davide to set.
        {"filter": "none", "sigma_vox": 0},
        {"filter": "gaussian", "sigma_vox": 1.0},
        {"filter": "gaussian", "sigma_vox": 2.0},
    ],

    # Method settings
    "stencils": [3],                     # finite-difference stencil width; >3 needs Tomas's AHI update
    "curl": [False, True],

    # Physics and AHI masking
    "rho_kg_m3": 1000.0,
    "spacing_mm_xyz": [1.0, 1.0, 1.0],
    "viscosity_pa_s": 1.0,               # Voigt viscosity of the phantom, gives the true G'' = 2 pi f eta
    "ahi_mask_frac": 1e-3,
    "ahi_node_window": 9,

    # Output
    "save_maps": True,                   # G' and G'' maps per run (.npz)
    "save_plots": True,                  # one slice figure per run (.png)
    "plot_slice_z": 5,
}
# ==================================================================================


REGIONS = ("BG", "T1", "T2", "T3", "T4")


# ---------------------------------------------------------------------------- combinations
def preprocessing_settings(cfg):
    for offset, noise, filt in product(cfg["offset_strategies"], cfg["noise_levels"], cfg["filters"]):
        yield {
            "offset_strategy": offset,
            "polynomial_degree": cfg["polynomial_degree"],
            "phase_offset_rad": None,
            "noise_mode": noise["mode"],
            "noise_level": noise["level"],
            "noise_seed": cfg["noise_seed"],
            "filter": filt["filter"],
            "gaussian_sigma_vox": filt["sigma_vox"],
            "spacing_mm_xyz": list(cfg["spacing_mm_xyz"]),
        }


def method_settings(cfg):
    for method, freq, stencil, use_curl in product(cfg["methods"], cfg["frequencies_hz"],
                                                   cfg["stencils"], cfg["curl"]):
        yield {"method": method, "frequency_hz": freq, "stencil": stencil, "curl": use_curl}


def run_id(prep, meth):
    noise = "none" if prep["noise_mode"] == "none" else f"{prep['noise_mode']}{prep['noise_level']:g}"
    filt = "none" if prep["filter"] == "none" else f"{prep['filter']}{prep['gaussian_sigma_vox']:g}"
    return (f"{meth['method']}_f{meth['frequency_hz']:g}_off-{prep['offset_strategy']}_noise-{noise}"
            f"_filt-{filt}_st{meth['stencil']}_curl{int(meth['curl'])}")


# ---------------------------------------------------------------------------- methods
def run_ahi(field, freq_index, freq_hz, meth, cfg):
    """AHI on one frequency. Filtering is done in shared preprocessing, so sigma = 0 here."""
    kwargs = dict(rho=cfg["rho_kg_m3"], sigma=0.0, use_curl=meth["curl"],
                  mask_frac=cfg["ahi_mask_frac"], node_window=cfg["ahi_node_window"])
    if "stencil" in inspect.signature(ahi).parameters:
        kwargs["stencil"] = meth["stencil"]
    elif meth["stencil"] != 3:
        raise NotImplementedError("ahi() has no 'stencil' option yet; only the 3-point stencil is available")
    spacing_m = np.asarray(cfg["spacing_mm_xyz"], float) / 1000
    result = ahi(field[freq_index], spacing_m, freq_hz, **kwargs)
    return result["storage"] / 1000, result["loss"] / 1000          # kPa


def run_hetsi(field, freq_index, freq_hz, meth, cfg):
    """Hook for HetSI on the shared preprocessed field.

    To do (Davide + Shakeel): feed `field` (frequency, x, y, z, component) into the HetSI
    inversion instead of loadBioqicFEM, without Kelvin-Voigt, and return G' and G'' in kPa
    for this frequency, on the same (x, y, z) grid as the masks.
    """
    raise NotImplementedError("HetSI is not connected to the shared preprocessing yet")


METHODS = {"ahi": run_ahi, "hetsi": run_hetsi}


# ---------------------------------------------------------------------------- metrics
def region_metrics(gp, gpp, truth_gp, truth_gpp, labels, valid):
    """Per-region coverage, accuracy and contrast for G' and G'' (all kPa)."""
    rows = {}
    bg_mask = valid & (labels == 0)
    bg_median = np.nanmedian(gp[bg_mask])
    bg_std = np.nanstd(gp[bg_mask])
    for label, name in enumerate(REGIONS):
        mask = valid & (labels == label)
        found = mask & np.isfinite(gp)
        n_total, n_found = int(mask.sum()), int(found.sum())
        row = {"region": name, "voxels": n_total, "coverage_pct": 100 * n_found / n_total}
        if n_found:
            for key, est, ref in (("Gp", gp, truth_gp), ("Gpp", gpp, truth_gpp)):
                err = est[found] - ref[found]
                truth = float(np.median(ref[found]))
                median = float(np.median(est[found]))
                row[f"{key}_true_kPa"] = truth
                row[f"{key}_median_kPa"] = median
                row[f"{key}_median_error_pct"] = 100 * (median - truth) / truth
                row[f"{key}_mse_kPa2"] = float(np.mean(err ** 2))
                row[f"{key}_rmse_kPa"] = float(np.sqrt(np.mean(err ** 2)))
            row["Gp_ratio_to_bg"] = row["Gp_median_kPa"] / bg_median if label else 1.0
            row["Gp_cnr"] = abs(row["Gp_median_kPa"] - bg_median) / bg_std if label and bg_std > 0 else np.nan
        rows[name] = row
    return rows


# ---------------------------------------------------------------------------- outputs
def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_plot(path, gp, gpp, z, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for a, img, name, vmax in ((ax[0], gp, "G′ (kPa)", 12), (ax[1], gpp, "G″ (kPa)", 1.5)):
        im = a.imshow(img[:, :, z].T, origin="lower", cmap="viridis", vmin=0, vmax=vmax)
        a.set_title(name)
        a.set_xlabel("x (voxel)")
        a.set_ylabel("y (voxel)")
        fig.colorbar(im, ax=a, shrink=0.8)
    fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=110)
    plt.close(fig)


SUMMARY_FIELDS = ["run_id", "method", "frequency_hz", "offset_strategy", "noise_mode", "noise_level",
                  "filter", "sigma_vox", "stencil", "curl", "runtime_s", "region", "voxels", "coverage_pct",
                  "Gp_true_kPa", "Gp_median_kPa", "Gp_median_error_pct", "Gp_mse_kPa2", "Gp_rmse_kPa",
                  "Gp_ratio_to_bg", "Gp_cnr", "Gpp_true_kPa", "Gpp_median_kPa", "Gpp_median_error_pct",
                  "Gpp_mse_kPa2", "Gpp_rmse_kPa"]


# ---------------------------------------------------------------------------- main loop
def run(cfg, only=None, dry_run=False):
    combos = [(p, m) for p in preprocessing_settings(cfg) for m in method_settings(cfg)]
    if only is not None:
        combos = [(p, m) for p, m in combos if run_id(p, m) == only]
    print(f"{len(combos)} runs")
    if dry_run:
        for p, m in combos:
            print("  ", run_id(p, m))
        return

    raw = loadmat(ROOT / cfg["input_mat"])["u_ft"]
    with np.load(ROOT / cfg["masks_npz"]) as m:
        labels, valid = m["labels"], m["valid"]
        truth_gp, truth_gpp_all = m["gt_Gp_kPa"], m["gt_Gpp_kPa"]
    out_dir = ROOT / cfg["output_dir"]
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    summary_rows = []

    cache = {}
    for prep, meth in combos:
        key = json.dumps(prep, sort_keys=True)
        if key not in cache:                       # preprocess once per setting, shared by all methods
            cache.clear()
            field, prep_meta = preprocess(raw, prep)
            if field.shape[1:4] != labels.shape:
                raise ValueError(f"Field grid {field.shape[1:4]} does not match masks {labels.shape}")
            cache[key] = (field, prep_meta)
        field, prep_meta = cache[key]

        rid = run_id(prep, meth)
        freq_hz = meth["frequency_hz"]
        if freq_hz not in FREQUENCIES_HZ:
            raise ValueError(f"{freq_hz} Hz is not in the data ({FREQUENCIES_HZ})")
        k = FREQUENCIES_HZ.index(freq_hz)
        truth_gpp = 2 * np.pi * freq_hz * cfg["viscosity_pa_s"] / 1000 * np.ones_like(truth_gp)

        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                gp, gpp = METHODS[meth["method"]](field, k, freq_hz, meth, cfg)
        except NotImplementedError as err:
            print(f"  skip {rid}: {err}")
            continue
        runtime = time.perf_counter() - t0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            metrics = region_metrics(gp, gpp, truth_gp, truth_gpp, labels, valid)

        run_dir = out_dir / "runs" / rid
        run_dir.mkdir(exist_ok=True)
        metadata = {
            "run_id": rid,
            "git_commit": commit,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": cfg,                       # full CONFIG, so --rerun needs nothing else
            "preprocessing": prep,
            "method": meth,
            "frequency_index": k,
            "runtime_s": runtime,
            "preprocessing_diagnostics": prep_meta,
            "input_sha1": hashlib.sha1((ROOT / cfg["input_mat"]).read_bytes()).hexdigest(),
            "metrics": metrics,
        }
        (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))
        if cfg["save_maps"]:
            np.savez_compressed(run_dir / "maps.npz", Gp_kPa=gp.astype(np.float32), Gpp_kPa=gpp.astype(np.float32))
        if cfg["save_plots"]:
            save_plot(run_dir / "slice.png", gp, gpp, cfg["plot_slice_z"], rid)

        for row in metrics.values():
            summary_rows.append({"run_id": rid, "method": meth["method"], "frequency_hz": freq_hz,
                                 "offset_strategy": prep["offset_strategy"], "noise_mode": prep["noise_mode"],
                                 "noise_level": prep["noise_level"], "filter": prep["filter"],
                                 "sigma_vox": prep["gaussian_sigma_vox"], "stencil": meth["stencil"],
                                 "curl": meth["curl"], "runtime_s": round(runtime, 3), **row})
        bg, t1 = metrics["BG"], metrics["T1"]
        print(f"  {rid}: {runtime:5.2f} s | BG G' {bg.get('Gp_median_kPa', np.nan):5.2f} kPa"
              f" | T1 G' {t1.get('Gp_median_kPa', np.nan):5.2f} kPa")

    if summary_rows:
        summary = out_dir / ("summary.csv" if only is None else f"rerun_{only}.csv")
        with summary.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"wrote {summary.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="list the runs without running them")
    parser.add_argument("--rerun", type=Path, help="metadata.json of a previous run to reproduce")
    args = parser.parse_args()

    if args.rerun:
        meta = json.loads(args.rerun.read_text())
        cfg = dict(meta["config"])
        cfg["output_dir"] = str(Path(cfg["output_dir"]) / "rerun")
        run(cfg, only=meta["run_id"], dry_run=args.dry_run)
    else:
        run(CONFIG, dry_run=args.dry_run)


if __name__ == "__main__":
    main()