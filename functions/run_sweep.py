"""Central configuration and automated sweep for the four-target phantom comparison.

Every option for every run is set in CONFIG below. The script never reads options from
anywhere else, so one run can always be reproduced from the metadata file it writes.

From the repository root:
    python functions/run_sweep.py                     # run every combination in CONFIG
    python functions/run_sweep.py --dry-run           # list the combinations without running them
    python functions/run_sweep.py --rerun results/sweep/ahi/runs/<run_id>/metadata.json

Command-line options override CONFIG for one run, without editing this file:
    python functions/run_sweep.py --methods hetsi --freqs 50 --noise none --filters none
    python functions/run_sweep.py --methods ahi --noise none snr30 --filters gauss1 --curl off
    python functions/run_sweep.py --methods ahi --noise snr30 --noise-seeds 0 1 2 3 4 5 6 7 8 9
    python functions/run_sweep.py --methods ahi hetsi --orders 2 4      # same stencil for both methods
    python functions/run_sweep.py --methods hetsi --hetsi-modes kv_all  # HetSI on all 6 frequencies with Kelvin-Voigt
    python functions/run_sweep.py --help              # all options

Pipeline per combination:
    raw u_ft -> shared preprocessing (offset, noise, filter; once per preprocessing setting)
             -> method (AHI or HetSI) per frequency, with the SAME finite differences for both
                (HetSI mode "kv_all": one fit on all frequencies with Kelvin-Voigt, metrics per frequency)
             -> G' and G'' maps, regional metrics against the ground truth, runtime
"""

import argparse
import copy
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
sys.path.insert(0, str(ROOT / "methods" / "ahi"))
sys.path.insert(0, str(ROOT / "functions"))

from preprocessing_shared import FREQUENCIES_HZ, preprocess  # noqa: E402
from ahi_mre import ahi  # noqa: E402
import diff_highorder as dh  # noqa: E402


# ============================================================================ CONFIG
# Change options here only. Lists are swept: every combination of every list is run.
CONFIG = {
    # --- data
    "input_mat": "data/raw/four_target_phantom.mat",
    "masks_npz": "results/files/box_comparison_6dec/box_Gprime_maps.npz",  # labels, valid, ground truth
    "output_dir": "results/sweep",

    # --- what to sweep
    # Preprocessing (shared by all methods). Each entry is one setting.
    "offset_strategies": ["none"],      # "none", "mean", "polynomial"  (team still to choose one)
    "polynomial_degree": 1,
    "noise_levels": [                    # 3 noise levels chosen by Davide (literature SNR 20-30 dB)
        {"mode": "none", "level": None},
        {"mode": "snr", "level": 30},    # SNR in dB
        {"mode": "snr", "level": 20},
    ],
    "noise_seeds": [0],                  # noise realisations; several seeds give mean +/- SD (error estimates).
                                         # Fixed, so every method gets exactly the same noisy field per seed.
    "filters": [                         # 3 filter settings chosen by Davide: none, sigma 1, sigma 2
        {"filter": "none", "sigma_vox": 0},
        {"filter": "gaussian", "sigma_vox": 1.0},
        {"filter": "gaussian", "sigma_vox": 2.0},
    ],

    # Derivatives, SHARED by AHI and HetSI so both methods use the same finite differences
    # (diff_highorder: order 2 = 3-point, 4 = 5-point, 6 = 7-point; edge "shifted" or "shrink").
    # Second derivatives are taken directly (lapl_direct) in both methods.
    "derivatives": {"orders": [2], "edges": ["shifted"]},

    # Methods. Each has its own sweep lists; set "enabled" to False to skip a method.
    # Frequencies: 50-100 Hz in 10 Hz steps (confirmed in the group chat, 13 Dec).
    "ahi": {
        "enabled": True,
        "frequencies_hz": [50, 60, 70, 80, 90, 100],
        "curl": [False],      # curl off: phantom has almost no compression 
    },
    "hetsi": {
        "enabled": False,                # about 20-30 min per run on a laptop: keep this list short
        "frequencies_hz": [50, 80],
        "hetsi_path": "hetsi",        # cloned https://github.com/hampusmo/hetsi repo; "hetsi" inside the repo also works
        "epochs": 500,
        "batch_size": 2048,
        "learning_rate": 1e-3,
        "lr_decay": 0.99,
        "l1": 0.1,
        "rff_scale": 200,
        "hidden_layers": [512, 512, 512, 512],
        "eps_dyn": 1e-3,
        "seeds": [0],                    # training seeds; several give HetSI's run-to-run spread
        "modes": ["single"],             # "single": one frequency per run, no Kelvin-Voigt (like AHI; uses frequencies_hz)
                                         # "kv_all": one run on ALL frequencies with Kelvin-Voigt, G*/rho = a + i w b
                                         #           (Hampus); results in <output_dir>/hetsi_kv6/, metrics per frequency
        "device": "auto",                # "auto" = cuda if available, else cpu
    },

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
        seeds = [0] if noise["mode"] == "none" else cfg["noise_seeds"]
        for seed in seeds:
            yield {
                "offset_strategy": offset,
                "polynomial_degree": cfg["polynomial_degree"],
                "phase_offset_rad": None,
                "noise_mode": noise["mode"],
                "noise_level": noise["level"],
                "noise_seed": seed,
                "filter": filt["filter"],
                "gaussian_sigma_vox": filt["sigma_vox"],
                "spacing_mm_xyz": list(cfg["spacing_mm_xyz"]),
            }


def method_settings(cfg):
    d = cfg["derivatives"]
    for order, edge in product(d["orders"], d["edges"]):
        if cfg["ahi"]["enabled"]:
            a = cfg["ahi"]
            for freq, use_curl in product(a["frequencies_hz"], a["curl"]):
                yield {"method": "ahi", "frequency_hz": freq, "order": order, "edge": edge,
                       "stencil": 2 * (order // 2) + 1, "curl": use_curl}
        if cfg["hetsi"]["enabled"]:
            h = cfg["hetsi"]
            modes = h.get("modes", ["single"])
            if "single" in modes:
                for freq, seed in product(h["frequencies_hz"], h["seeds"]):
                    yield {"method": "hetsi", "frequency_hz": freq, "order": order, "edge": edge,
                           "train_seed": seed}
            if "kv_all" in modes:
                for seed in h["seeds"]:
                    yield {"method": "hetsi_kv6", "frequency_hz": "all", "order": order, "edge": edge,
                           "train_seed": seed}


def run_id(prep, meth):
    noise = "none" if prep["noise_mode"] == "none" else \
        f"{prep['noise_mode']}{prep['noise_level']:g}-s{prep['noise_seed']}"
    filt = "none" if prep["filter"] == "none" else f"{prep['filter']}{prep['gaussian_sigma_vox']:g}"
    freq = meth["frequency_hz"] if meth["frequency_hz"] == "all" else f"{meth['frequency_hz']:g}"
    rid = (f"{meth['method']}_f{freq}_off-{prep['offset_strategy']}_noise-{noise}"
           f"_filt-{filt}_fd{meth['order']}-{meth['edge']}")
    if meth["method"] == "ahi":
        rid += f"_curl{int(meth['curl'])}"
    else:
        rid += f"_ts{meth['train_seed']}"
    return rid


# ---------------------------------------------------------------------------- methods
def run_ahi(field, freq_index, freq_hz, meth, cfg):
    """AHI on one frequency. Filtering is done in shared preprocessing, so sigma = 0 here."""
    kwargs = dict(rho=cfg["rho_kg_m3"], sigma=0.0, use_curl=meth["curl"],
                  mask_frac=cfg["ahi_mask_frac"], node_window=cfg["ahi_node_window"],
                  order=meth["order"], edge=meth["edge"])
    spacing_m = np.asarray(cfg["spacing_mm_xyz"], float) / 1000
    result = ahi(field[freq_index], spacing_m, freq_hz, **kwargs)
    return result["storage"] / 1000, result["loss"] / 1000          # kPa


def run_hetsi(field, freq_index, freq_hz, meth, cfg):
    """HetSI inversion on one frequency of the shared preprocessed field.

    Same set-up as methods/hetsi/train_boxfem_pcc_inversion.py (inversion mode: shear term
    "hlapl" and compression term "hgdiv"), with two differences:
      - the input is the shared preprocessed field instead of hsi.data.loadBioqicFEM, which
        applies the same axis order and component order as preprocessing_shared.py;
      - one frequency per run, so no Kelvin-Voigt frequency model is needed.
    The shear coefficient c is G*/rho, so G' = rho Re(c) and G'' = rho Im(c).
    """
    h = cfg["hetsi"]
    candidates = [(ROOT / h["hetsi_path"]).resolve(), ROOT / "hetsi", ROOT.parent / "hetsi"]
    hetsi_dir = next((d for d in candidates if (d / "hetsi" / "model.py").exists()), None)
    if hetsi_dir is None:
        raise NotImplementedError("HetSI code not found next to or inside the repo (set hetsi.hetsi_path in CONFIG)")
    if str(hetsi_dir) not in sys.path:
        sys.path.insert(0, str(hetsi_dir))
    try:
        import torch
        import hetsi as hsi
    except ImportError as err:
        raise NotImplementedError(f"HetSI needs PyTorch and the HetSI package ({err})")

    torch.manual_seed(meth["train_seed"])
    np.random.seed(meth["train_seed"])
    device = torch.device("cuda" if h["device"] == "auto" and torch.cuda.is_available()
                          else ("cpu" if h["device"] == "auto" else h["device"]))

    y = field[freq_index:freq_index + 1].astype(np.complex128)          # (1, x, y, z, component)
    spacing = np.array([1, *(np.asarray(cfg["spacing_mm_xyz"], float) / 1000), 1])
    d_dims = (1, 2, 3)

    # Same finite differences as AHI (diff_highorder, shared order/edge); Laplacian taken directly.
    fd = dict(order=meth["order"], edge=meth["edge"])
    ydx = dh.fd(y, spacing, d_dims, **fd)
    div = hsi.diff.diff_to_div(ydx)
    strain = hsi.diff.diff_to_st(ydx)
    lapl = dh.lapl_direct(y, spacing, d_dims, **fd)
    gdiv = dh.fd(div, spacing, d_dims, **fd)
    div = np.ones_like(y, dtype=div.dtype) * div[..., None]

    target = -(2 * np.pi * freq_hz) ** 2 * y
    tstd = np.abs(target).std()

    def as_tensor(a):
        t = torch.tensor(a, dtype=torch.complex64, device=device)
        return hsi.utils.reshape_data(t, reshape_dims=d_dims)

    dynamic = [hsi.model.HLaplBasis(as_tensor(strain) / tstd, as_tensor(lapl) / tstd, eps=h["eps_dyn"], device=device),
               hsi.model.HGDivBasis(as_tensor(gdiv) / tstd, as_tensor(div) / tstd, eps=h["eps_dyn"], device=device)]
    library = [np.zeros_like(y)]                  # HetSI needs one static term; inversion mode uses an all-zero one
    spec = ["zeros", "hlapl", "hgdiv"]

    pred = hsi.networks.RFFMLP([3, *h["hidden_layers"], len(library) + len(dynamic)],
                               activation=torch.nn.GELU(), dtype=torch.complex64,
                               scale=h["rff_scale"]).to(device)
    opt = torch.optim.Adam(pred.parameters(), lr=h["learning_rate"])
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=h["lr_decay"])

    x = hsi.utils.gen_coord_grid(y, spacing)
    x = np.delete(x, [0, 4], axis=-1)            # frequency and component are fixed dimensions
    model = hsi.model.HetSI(y_data=target, x_data=x, b_data=library, fixed_dims=(0, 4),
                            dtype=torch.complex64, self_grad=True, dynamic=dynamic)
    model.setup(pred, opt, hsi.loss.CMSE(), hsi.loss.mL1Reg(h["l1"]), sch, None, 100,
                batch_size=h["batch_size"])
    model.regress(epochs=h["epochs"])

    _, _, _, p, _ = model.full_pred(use_batched_limit=True, batch_size=h["batch_size"])
    c = p[..., spec.index("hlapl")].detach().cpu().numpy().reshape(p.shape[0], -1).mean(-1)
    c = c.reshape(field.shape[1:4])
    g = cfg["rho_kg_m3"] * c / 1000                                      # kPa
    return g.real, g.imag


def run_hetsi_kv_all(field, meth, cfg):
    """HetSI inversion on ALL frequencies at once with the Kelvin-Voigt model (Hampus's set-up).

    Same derivatives, network and training as run_hetsi; the only differences are that all frequencies
    are fitted together and HetSI's freq_kelvin makes G*(f)/rho = a + i*2*pi*f*b per voxel, so G' is one
    map for all frequencies and G'' grows linearly with frequency.
    Returns G' and G'' in kPa with shape (n_freq, x, y, z), in the order of FREQUENCIES_HZ.
    """
    h = cfg["hetsi"]
    candidates = [(ROOT / h["hetsi_path"]).resolve(), ROOT / "hetsi", ROOT.parent / "hetsi"]
    hetsi_dir = next((d for d in candidates if (d / "hetsi" / "model.py").exists()), None)
    if hetsi_dir is None:
        raise NotImplementedError("HetSI code not found next to or inside the repo (set hetsi.hetsi_path in CONFIG)")
    if str(hetsi_dir) not in sys.path:
        sys.path.insert(0, str(hetsi_dir))
    try:
        import torch
        import hetsi as hsi
    except ImportError as err:
        raise NotImplementedError(f"HetSI needs PyTorch and the HetSI package ({err})")

    torch.manual_seed(meth["train_seed"])
    np.random.seed(meth["train_seed"])
    device = torch.device("cuda" if h["device"] == "auto" and torch.cuda.is_available()
                          else ("cpu" if h["device"] == "auto" else h["device"]))

    freqs = list(FREQUENCIES_HZ)
    y = field.astype(np.complex128)                                       # (n_freq, x, y, z, component)
    spacing = np.array([1, *(np.asarray(cfg["spacing_mm_xyz"], float) / 1000), 1])
    d_dims = (1, 2, 3)
    fd = dict(order=meth["order"], edge=meth["edge"])                     # same finite differences as AHI
    ydx = dh.fd(y, spacing, d_dims, **fd)
    div = hsi.diff.diff_to_div(ydx)
    strain = hsi.diff.diff_to_st(ydx)
    lapl = dh.lapl_direct(y, spacing, d_dims, **fd)
    gdiv = dh.fd(div, spacing, d_dims, **fd)
    div = np.ones_like(y, dtype=div.dtype) * div[..., None]

    w = 2 * np.pi * np.asarray(freqs, float).reshape(-1, 1, 1, 1, 1)
    target = -(w ** 2) * y
    tstd = np.abs(target).std()

    def as_tensor(a):
        t = torch.tensor(a, dtype=torch.complex64, device=device)
        return hsi.utils.reshape_data(t, reshape_dims=d_dims)

    dynamic = [hsi.model.HLaplBasis(as_tensor(strain) / tstd, as_tensor(lapl) / tstd, eps=h["eps_dyn"], device=device),
               hsi.model.HGDivBasis(as_tensor(gdiv) / tstd, as_tensor(div) / tstd, eps=h["eps_dyn"], device=device)]
    library = [np.zeros_like(y)]
    spec = ["zeros", "hlapl", "hgdiv"]

    pred = hsi.networks.RFFMLP([3, *h["hidden_layers"], len(library) + len(dynamic)],
                               activation=torch.nn.GELU(), dtype=torch.complex64,
                               scale=h["rff_scale"]).to(device)
    kelvin = hsi.model.freq_kelvin(freqs).to(device)
    opt = torch.optim.Adam(pred.parameters(), lr=h["learning_rate"])
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=h["lr_decay"])

    x = hsi.utils.gen_coord_grid(y, spacing)
    x = np.delete(x, [0, 4], axis=-1)
    model = hsi.model.HetSI(y_data=target, x_data=x, b_data=library, fixed_dims=(0, 4),
                            dtype=torch.complex64, self_grad=True, dynamic=dynamic)
    model.setup(pred, opt, hsi.loss.CMSE(), hsi.loss.mL1Reg(h["l1"]), sch, kelvin, 100,
                batch_size=h["batch_size"])
    model.regress(epochs=h["epochs"])

    _, _, _, p, _ = model.full_pred(use_batched_limit=True, batch_size=h["batch_size"])
    c = p[..., spec.index("hlapl")].detach().cpu().numpy()
    c = c.reshape(c.shape[0], c.shape[1], -1).mean(-1)                   # (voxels, n_freq)
    c = np.moveaxis(c, 1, 0).reshape(len(freqs), *field.shape[1:4])
    g = cfg["rho_kg_m3"] * c / 1000                                      # kPa
    return g.real, g.imag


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
                  "noise_seed", "filter", "sigma_vox", "fd_order", "fd_edge", "stencil", "curl", "train_seed",
                  "runtime_s", "region", "voxels", "coverage_pct",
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
    commit = git_commit()
    summary_rows = {}                              # one summary per method: <output_dir>/<method>/summary.csv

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
        joint = meth["frequency_hz"] == "all"                 # HetSI kv_all: one fit, all frequencies
        freqs_out = list(FREQUENCIES_HZ) if joint else [meth["frequency_hz"]]
        for f in freqs_out:
            if f not in FREQUENCIES_HZ:
                raise ValueError(f"{f} Hz is not in the data ({FREQUENCIES_HZ})")

        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if joint:
                    gp_all, gpp_all = run_hetsi_kv_all(field, meth, cfg)
                else:
                    k = FREQUENCIES_HZ.index(meth["frequency_hz"])
                    gp, gpp = METHODS[meth["method"]](field, k, meth["frequency_hz"], meth, cfg)
                    gp_all, gpp_all = gp[None], gpp[None]
        except NotImplementedError as err:
            print(f"  skip {rid}: {err}")
            continue
        runtime = time.perf_counter() - t0

        metrics_by_freq = {}
        for i, freq_hz in enumerate(freqs_out):
            truth_gpp = 2 * np.pi * freq_hz * cfg["viscosity_pa_s"] / 1000 * np.ones_like(truth_gp)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                metrics_by_freq[freq_hz] = region_metrics(gp_all[i], gpp_all[i], truth_gp, truth_gpp, labels, valid)

        run_dir = out_dir / meth["method"] / "runs" / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "run_id": rid,
            "git_commit": commit,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": cfg,                       # full CONFIG, so --rerun needs nothing else
            "preprocessing": prep,
            "method": meth,
            "frequency_index": None if joint else FREQUENCIES_HZ.index(meth["frequency_hz"]),
            "runtime_s": runtime,
            "preprocessing_diagnostics": prep_meta,
            "input_sha1": hashlib.sha1((ROOT / cfg["input_mat"]).read_bytes()).hexdigest(),
            "metrics": metrics_by_freq if joint else metrics_by_freq[freqs_out[0]],
        }
        (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))
        if cfg["save_maps"]:
            if joint:                                     # (n_freq, x, y, z) plus the frequency list
                np.savez_compressed(run_dir / "maps.npz", Gp_kPa=gp_all.astype(np.float32),
                                    Gpp_kPa=gpp_all.astype(np.float32), frequencies_hz=np.asarray(freqs_out))
            else:
                np.savez_compressed(run_dir / "maps.npz", Gp_kPa=gp_all[0].astype(np.float32),
                                    Gpp_kPa=gpp_all[0].astype(np.float32))
        if cfg["save_plots"]:
            save_plot(run_dir / "slice.png", gp_all[0], gpp_all[0], cfg["plot_slice_z"],
                      rid + (f" ({freqs_out[0]} Hz)" if joint else ""))

        for freq_hz in freqs_out:
            for row in metrics_by_freq[freq_hz].values():
                summary_rows.setdefault(meth["method"], []).append({"run_id": rid, "method": meth["method"], "frequency_hz": freq_hz,
                                     "offset_strategy": prep["offset_strategy"], "noise_mode": prep["noise_mode"],
                                     "noise_level": prep["noise_level"], "noise_seed": prep["noise_seed"],
                                     "filter": prep["filter"], "sigma_vox": prep["gaussian_sigma_vox"],
                                     "fd_order": meth["order"], "fd_edge": meth["edge"], "stencil": meth.get("stencil"),
                                     "curl": meth.get("curl"), "train_seed": meth.get("train_seed"),
                                     "runtime_s": round(runtime, 3), **row})
        metrics = metrics_by_freq[freqs_out[0]]
        bg, t1 = metrics["BG"], metrics["T1"]
        print(f"  {rid}: {runtime:5.2f} s | {freqs_out[0]} Hz | BG G' {bg.get('Gp_median_kPa', np.nan):5.2f} kPa"
              f" | T1 G' {t1.get('Gp_median_kPa', np.nan):5.2f} kPa")

    for method, rows in summary_rows.items():
        method_dir = out_dir / method
        summary = method_dir / ("summary.csv" if only is None else f"rerun_{only}.csv")
        new_ids = {row["run_id"] for row in rows}
        kept = []
        if summary.exists() and only is None:        # keep earlier runs; a repeated run replaces its old rows
            with summary.open(newline="", encoding="utf-8") as f:
                kept = [row for row in csv.DictReader(f) if row["run_id"] not in new_ids]
        with summary.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(kept + rows)
        print(f"wrote {summary.relative_to(ROOT)} ({len(new_ids)} new or updated runs, "
              f"{len({r['run_id'] for r in kept})} earlier runs kept)")


def parse_noise(token):
    """'none', 'snr30' (dB) or 'percent5' -> noise setting."""
    if token == "none":
        return {"mode": "none", "level": None}
    for mode in ("snr", "percent"):
        if token.startswith(mode):
            return {"mode": mode, "level": float(token[len(mode):])}
    raise argparse.ArgumentTypeError(f"noise must be none, snr<dB> or percent<value>, got {token!r}")


def parse_filter(token):
    """'none' or 'gauss1.5' -> filter setting."""
    if token == "none":
        return {"filter": "none", "sigma_vox": 0}
    if token.startswith("gauss"):
        return {"filter": "gaussian", "sigma_vox": float(token[len("gauss"):])}
    raise argparse.ArgumentTypeError(f"filter must be none or gauss<sigma>, got {token!r}")


def apply_overrides(cfg, args):
    """Command-line options replace the matching CONFIG values for this run only."""
    cfg = copy.deepcopy(cfg)
    if args.methods:
        for m in ("ahi", "hetsi"):
            cfg[m]["enabled"] = m in args.methods
    if args.freqs:
        for m in ("ahi", "hetsi"):
            cfg[m]["frequencies_hz"] = args.freqs
    if args.noise:
        cfg["noise_levels"] = args.noise
    if args.filters:
        cfg["filters"] = args.filters
    if args.curl:
        cfg["ahi"]["curl"] = [c == "on" for c in args.curl]
    if args.epochs:
        cfg["hetsi"]["epochs"] = args.epochs
    if args.orders:
        cfg["derivatives"]["orders"] = args.orders
    if args.edges:
        cfg["derivatives"]["edges"] = args.edges
    if args.noise_seeds:
        cfg["noise_seeds"] = args.noise_seeds
    if args.train_seeds:
        cfg["hetsi"]["seeds"] = args.train_seeds
    if args.hetsi_modes:
        cfg["hetsi"]["modes"] = args.hetsi_modes
    if args.output:
        cfg["output_dir"] = args.output
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="Example: python functions/run_sweep.py --methods hetsi --freqs 50 --noise none --filters none")
    parser.add_argument("--dry-run", action="store_true", help="list the runs without running them")
    parser.add_argument("--rerun", type=Path, help="metadata.json of a previous run to reproduce")
    parser.add_argument("--methods", nargs="+", choices=["ahi", "hetsi"], help="methods to run (others are switched off)")
    parser.add_argument("--freqs", nargs="+", type=int, help="frequencies in Hz, e.g. 50 80")
    parser.add_argument("--noise", nargs="+", type=parse_noise, help="none, snr<dB> or percent<value>, e.g. none snr30")
    parser.add_argument("--filters", nargs="+", type=parse_filter, help="none or gauss<sigma>, e.g. none gauss1")
    parser.add_argument("--curl", nargs="+", choices=["off", "on"], help="AHI curl settings, e.g. off")
    parser.add_argument("--epochs", type=int, help="HetSI training epochs")
    parser.add_argument("--orders", nargs="+", type=int, help="finite-difference order(s) for both methods, e.g. 2 4 6")
    parser.add_argument("--edges", nargs="+", choices=["shifted", "shrink"], help="finite-difference edge handling")
    parser.add_argument("--noise-seeds", nargs="+", type=int, help="noise realisations, e.g. 0 1 2 3 4")
    parser.add_argument("--train-seeds", nargs="+", type=int, help="HetSI training seeds, e.g. 0 1 2")
    parser.add_argument("--hetsi-modes", nargs="+", choices=["single", "kv_all"],
                        help="HetSI: single (one frequency per run) and/or kv_all (all frequencies, Kelvin-Voigt)")
    parser.add_argument("--output", help="output folder (default from CONFIG)")
    args = parser.parse_args()

    if args.rerun:
        meta = json.loads(args.rerun.read_text())
        cfg = dict(meta["config"])
        cfg["output_dir"] = str(Path(cfg["output_dir"]) / "rerun")
        run(cfg, only=meta["run_id"], dry_run=args.dry_run)
    else:
        run(apply_overrides(CONFIG, args), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
