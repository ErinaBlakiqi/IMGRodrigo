"""HetSI on all six frequencies together (Kelvin-Voigt), for every noise/filter setting of the sweep.

Hampus (supervisor): Kelvin-Voigt is meant to be fitted on all frequencies at once. This script does
that, with everything else exactly as in functions/run_sweep.py after Erina's fixes:
  - same CONFIG, shared preprocessing, noise seeds and filters (preprocessing_settings)
  - same finite differences as AHI (diff_highorder, first order/edge in CONFIG["derivatives"],
    Laplacian taken directly), same network and training settings, same region metrics
  - G*(f)/rho = a + i*2*pi*f*b per voxel (HetSI's freq_kelvin), so G' is one map for all frequencies
    and G'' grows linearly with frequency. Metrics are reported per frequency, like the sweep.
One run = one noise/filter setting with all 6 frequencies (9 runs with the default CONFIG).

From the repository root (PowerShell):
    $env:PYTHONPATH = "functions"
    python analysis/hetsi_multifreq_sweep.py --dry-run      # list the runs
    python analysis/hetsi_multifreq_sweep.py                # all runs (about 20 min each on this laptop)
    python analysis/hetsi_multifreq_sweep.py --no-kv        # same, but one G* shared by all frequencies
Outputs: results/sweep/hetsi_kv6/summary.csv (same columns as the sweep's summary.csv, one row per
frequency and region) and results/sweep/hetsi_kv6/runs/<run_id>/ (maps.npz, metadata.json).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
for sub in ("functions", "preprocessing", "methods/ahi"):
    sys.path.insert(0, str(ROOT / sub))

import diff_highorder as dh                                               # noqa: E402
from run_sweep import CONFIG, SUMMARY_FIELDS, preprocessing_settings, region_metrics, git_commit  # noqa: E402
from preprocessing_shared import FREQUENCIES_HZ, preprocess                 # noqa: E402


def load_hetsi():
    h = CONFIG["hetsi"]
    for d in [(ROOT / h["hetsi_path"]).resolve(), ROOT / "hetsi", ROOT.parent / "hetsi"]:
        if (d / "hetsi" / "model.py").exists():
            sys.path.insert(0, str(d))
            import torch
            import hetsi as hsi
            return torch, hsi
    raise SystemExit("HetSI code not found (expected ../hetsi or ./hetsi)")


def run_hetsi_all(field, kv, order, edge, train_seed, torch, hsi):
    """HetSI inversion mode on all frequencies at once. Returns G', G'' in kPa, shape (nf, x, y, z)."""
    h = CONFIG["hetsi"]
    torch.manual_seed(train_seed)
    np.random.seed(train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    freqs = list(FREQUENCIES_HZ)
    y = field.astype(np.complex128)                                       # (nf, x, y, z, component)
    spacing = np.array([1, *(np.asarray(CONFIG["spacing_mm_xyz"], float) / 1000), 1])
    d_dims = (1, 2, 3)
    fd = dict(order=order, edge=edge)                                      # same as AHI and the sweep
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
        return hsi.utils.reshape_data(torch.tensor(a, dtype=torch.complex64, device=device), reshape_dims=d_dims)

    dynamic = [hsi.model.HLaplBasis(as_tensor(strain) / tstd, as_tensor(lapl) / tstd, eps=h["eps_dyn"], device=device),
               hsi.model.HGDivBasis(as_tensor(gdiv) / tstd, as_tensor(div) / tstd, eps=h["eps_dyn"], device=device)]
    library = [np.zeros_like(y)]
    spec = ["zeros", "hlapl", "hgdiv"]
    pred = hsi.networks.RFFMLP([3, *h["hidden_layers"], len(library) + len(dynamic)],
                               activation=torch.nn.GELU(), dtype=torch.complex64,
                               scale=h["rff_scale"]).to(device)
    pp = hsi.model.freq_kelvin(freqs).to(device) if kv else None
    opt = torch.optim.Adam(pred.parameters(), lr=h["learning_rate"])
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=h["lr_decay"])

    x = hsi.utils.gen_coord_grid(y, spacing)
    x = np.delete(x, [0, 4], axis=-1)
    model = hsi.model.HetSI(y_data=target, x_data=x, b_data=library, fixed_dims=(0, 4),
                            dtype=torch.complex64, self_grad=True, dynamic=dynamic)
    model.setup(pred, opt, hsi.loss.CMSE(), hsi.loss.mL1Reg(h["l1"]), sch, pp, 100, batch_size=h["batch_size"])
    model.regress(epochs=h["epochs"])

    _, _, _, p, _ = model.full_pred(use_batched_limit=True, batch_size=h["batch_size"])
    c = p[..., spec.index("hlapl")].detach().cpu().numpy()
    c = c.reshape(c.shape[0], c.shape[1], -1).mean(-1)                   # (voxels, nf or 1)
    if c.shape[1] != len(freqs):                                          # no K-V: same G* at every frequency
        c = np.broadcast_to(c[:, :1], (c.shape[0], len(freqs)))
    nx, ny, nz = field.shape[1:4]
    c = np.moveaxis(c, 1, 0).reshape(len(freqs), nx, ny, nz)
    g = CONFIG["rho_kg_m3"] * c / 1000
    return g.real, g.imag, str(device)


def run_id(prep, kv, order, edge, ts):
    noise = "none" if prep["noise_mode"] == "none" else f"{prep['noise_mode']}{prep['noise_level']:g}-s{prep['noise_seed']}"
    filt = "none" if prep["filter"] == "none" else f"{prep['filter']}{prep['gaussian_sigma_vox']:g}"
    return (f"hetsi{'kv' if kv else 'shared'}6_fall_off-{prep['offset_strategy']}_noise-{noise}"
            f"_filt-{filt}_fd{order}-{edge}_ts{ts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-kv", action="store_true", help="one G* shared by all frequencies instead of Kelvin-Voigt")
    ap.add_argument("--epochs", type=int, help="override CONFIG hetsi epochs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    kv = not args.no_kv
    if args.epochs:
        CONFIG["hetsi"]["epochs"] = args.epochs
    order, edge = CONFIG["derivatives"]["orders"][0], CONFIG["derivatives"]["edges"][0]
    ts = CONFIG["hetsi"]["seeds"][0]
    method = "hetsi_kv6" if kv else "hetsi_shared6"

    preps = list(preprocessing_settings(CONFIG))
    print(f"{len(preps)} runs, all {len(FREQUENCIES_HZ)} frequencies each, Kelvin-Voigt {'on' if kv else 'off'}, "
          f"derivatives order {order} edge {edge}, {CONFIG['hetsi']['epochs']} epochs")
    for p in preps:
        print("  ", run_id(p, kv, order, edge, ts))
    if args.dry_run:
        return

    torch, hsi = load_hetsi()
    raw = loadmat(ROOT / CONFIG["input_mat"])["u_ft"]
    with np.load(ROOT / CONFIG["masks_npz"]) as m:
        labels, valid, truth_gp = m["labels"], m["valid"], m["gt_Gp_kPa"]
    out = ROOT / CONFIG["output_dir"] / method
    summary = out / "summary.csv"
    commit = git_commit()

    for prep in preps:
        rid = run_id(prep, kv, order, edge, ts)
        field, prep_meta = preprocess(raw, prep)
        t0 = time.perf_counter()
        gp, gpp, device = run_hetsi_all(field, kv, order, edge, ts, torch, hsi)
        runtime = time.perf_counter() - t0
        rows, metrics_all = [], {}
        for k, f in enumerate(FREQUENCIES_HZ):
            truth_gpp = 2 * np.pi * f * CONFIG["viscosity_pa_s"] / 1000 * np.ones_like(truth_gp)
            met = region_metrics(gp[k], gpp[k], truth_gp, truth_gpp, labels, valid)
            metrics_all[f] = met
            for row in met.values():
                rows.append({"run_id": rid, "method": method, "frequency_hz": f,
                             "offset_strategy": prep["offset_strategy"], "noise_mode": prep["noise_mode"],
                             "noise_level": prep["noise_level"], "noise_seed": prep["noise_seed"],
                             "filter": prep["filter"], "sigma_vox": prep["gaussian_sigma_vox"],
                             "fd_order": order, "fd_edge": edge, "train_seed": ts,
                             "runtime_s": round(runtime, 1), **row})
        rdir = out / "runs" / rid
        rdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rdir / "maps.npz", Gp_kPa=gp.astype(np.float32), Gpp_kPa=gpp.astype(np.float32),
                            frequencies_hz=np.asarray(FREQUENCIES_HZ))
        (rdir / "metadata.json").write_text(json.dumps({
            "run_id": rid, "git_commit": commit, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "kelvin_voigt": kv, "frequencies_hz": list(FREQUENCIES_HZ), "fd_order": order, "fd_edge": edge,
            "train_seed": ts, "device": device, "runtime_s": runtime, "preprocessing": prep,
            "preprocessing_diagnostics": prep_meta, "hetsi": CONFIG["hetsi"], "metrics": metrics_all},
            indent=2, default=float))

        old = []                                   # rewrite after every run, so a crash keeps finished runs
        if summary.exists():
            with summary.open(newline="", encoding="utf-8") as fh:
                old = [r for r in csv.DictReader(fh) if r["run_id"] != rid]
        with summary.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(old + rows)
        m50 = metrics_all[50]
        print(f"  {rid}: {runtime / 60:.1f} min on {device} | 50 Hz G' BG {m50['BG'].get('Gp_median_kPa', np.nan):.2f}, "
              + ", ".join(f"T{i} {m50[f'T{i}'].get('Gp_median_kPa', np.nan):.2f}" for i in range(1, 5)) + " kPa")
    print(f"wrote {summary.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
