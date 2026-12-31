"""Shakeel's HetSI checks (four-target FEM phantom, clean data).

1. Kelvin-Voigt finding: targets ~7 kPa without K-V (50 Hz alone) but ~3.2 kPa with K-V (6 frequencies).
   Those two runs differ in TWO ways (K-V on/off AND 1 vs 6 frequencies), so this script separates them:
     A  6 frequencies, K-V on      (reproduces Shakeel's run in the sweep's code path)
     B  6 frequencies, K-V off     (one G* per voxel shared by all frequencies, like discovery mode)
     D  50 Hz only,    K-V on      (mathematically the same model as 50 Hz without K-V, only parametrised as a + i w b)
   The 4th corner, 50 Hz without K-V, is the sweep run (results/sweep/hetsi, ~7.1 kPa in T1).
   Reading: D ~ 3 kPa  -> the K-V parametrisation itself pulls G' down (scaling / L1 on a + i w b);
            D ~ 7 kPa and A ~ 3, B ~ 7 -> K-V is the cause only when several frequencies are fitted together;
            B ~ 3 kPa  -> fitting 6 frequencies together is the cause, not K-V.
3. G'' too high in the targets: the same runs report G'' per region against the truth (2 pi f * 1 Pa s),
   and in T1 separately for the core (>= 4 voxels from the edge) and the rim (<= 2 voxels from the edge).

Same network, settings, preprocessing (none: clean data, no filter) and metrics as run_sweep.py.

From the repository root (PowerShell):
    $env:PYTHONPATH = "functions"
    python analysis/kv_check.py                  # runs D, B, A (in that order, shortest first)
    python analysis/kv_check.py --runs D         # only one
    python analysis/kv_check.py --epochs 200     # shorter, e.g. on a CPU (use the same for all runs)
Outputs: results/kv_check/<run>/metrics.json, maps.npz and results/kv_check/summary.csv
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
for sub in ("functions", "preprocessing", "methods/ahi"):
    sys.path.insert(0, str(ROOT / sub))

from run_sweep import CONFIG, preprocessing_settings, region_metrics   # noqa: E402
from preprocessing_shared import FREQUENCIES_HZ, preprocess              # noqa: E402
import diff_highorder as dh                                              # noqa: E402

RUNS = {"D": ([50], True), "B": (list(FREQUENCIES_HZ), False), "A": (list(FREQUENCIES_HZ), True)}
OUT = ROOT / "results" / "kv_check"


def load_hetsi():
    h = CONFIG["hetsi"]
    for d in [(ROOT / h["hetsi_path"]).resolve(), ROOT / "hetsi", ROOT.parent / "hetsi"]:
        if (d / "hetsi" / "model.py").exists():
            sys.path.insert(0, str(d))
            import torch
            import hetsi as hsi
            return torch, hsi
    raise SystemExit("HetSI code not found (expected ../hetsi or ./hetsi)")


def run_hetsi(field, freqs, kv, epochs, torch, hsi, shared=True):
    """HetSI inversion mode on the given frequencies; returns G', G'' maps in kPa, shape (nf, x, y, z)."""
    h = CONFIG["hetsi"]
    seed = h.get("seed", h.get("seeds", [0])[0])     # the sweep config now lists training seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {device}")

    idx = [FREQUENCIES_HZ.index(f) for f in freqs]
    y = field[idx].astype(np.complex128)                                  # (nf, x, y, z, component)
    spacing = np.array([1, *(np.asarray(CONFIG["spacing_mm_xyz"], float) / 1000), 1])
    d_dims = (1, 2, 3)
    if shared:                                       # same finite differences as AHI and the main sweep
        fd = dict(order=2, edge="shifted")
        ydx = dh.fd(y, spacing, d_dims, **fd)
        div = hsi.diff.diff_to_div(ydx)
        strain = hsi.diff.diff_to_st(ydx)
        lapl = dh.lapl_direct(y, spacing, d_dims, **fd)
        gdiv = dh.fd(div, spacing, d_dims, **fd)
    else:                                            # HetSI's original derivatives (first derivative twice)
        ydx = hsi.diff.fd(y, spacing, axes=d_dims)
        yddx = hsi.diff.fd(ydx, spacing, axes=d_dims)
        div = hsi.diff.diff_to_div(ydx)
        strain = hsi.diff.diff_to_st(ydx)
        lapl = hsi.diff.diff_to_lapl(yddx)
        gdiv = hsi.diff.fd(div, spacing, axes=d_dims)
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
    pp = hsi.model.freq_kelvin(list(freqs)).to(device) if kv else None
    opt = torch.optim.Adam(pred.parameters(), lr=h["learning_rate"])
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=h["lr_decay"])

    x = hsi.utils.gen_coord_grid(y, spacing)
    x = np.delete(x, [0, 4], axis=-1)
    model = hsi.model.HetSI(y_data=target, x_data=x, b_data=library, fixed_dims=(0, 4),
                            dtype=torch.complex64, self_grad=True, dynamic=dynamic)
    model.setup(pred, opt, hsi.loss.CMSE(), hsi.loss.mL1Reg(h["l1"]), sch, pp, 100, batch_size=h["batch_size"])
    model.regress(epochs=epochs)

    _, _, _, p, _ = model.full_pred(use_batched_limit=True, batch_size=h["batch_size"])
    p = p.detach().cpu().numpy()                     # (voxels, nf, 1 or ncomp, terms) after K-V if on
    c = p[..., spec.index("hlapl")]
    c = c.reshape(c.shape[0], c.shape[1], -1).mean(-1)                   # (voxels, nf or 1)
    if c.shape[1] != len(freqs):                     # without K-V the coefficient is the same at every frequency
        c = np.broadcast_to(c[:, :1], (c.shape[0], len(freqs)))
    nx, ny, nz = field.shape[1:4]
    c = np.moveaxis(c, 1, 0).reshape(len(freqs), nx, ny, nz)
    g = CONFIG["rho_kg_m3"] * c / 1000
    return g.real, g.imag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["D", "B", "A"], choices=list(RUNS))
    ap.add_argument("--epochs", type=int, default=CONFIG["hetsi"]["epochs"])
    ap.add_argument("--derivatives", choices=["shared", "original"], default="shared",
                    help="shared: order-2 shifted FD as in the main sweep (default); original: HetSI's own")
    args = ap.parse_args()
    shared = args.derivatives == "shared"
    out = OUT if not shared else ROOT / "results" / "kv_check_shared"

    torch, hsi = load_hetsi()
    raw = loadmat(ROOT / CONFIG["input_mat"])["u_ft"]
    with np.load(ROOT / CONFIG["masks_npz"]) as m:
        labels, valid, truth_gp = m["labels"], m["valid"], m["gt_Gp_kPa"]
    clean = next(p for p in preprocessing_settings(CONFIG) if p["noise_mode"] == "none" and p["filter"] == "none")
    field, _ = preprocess(raw, clean)

    depth = ndimage.distance_transform_edt(labels == 1)                  # voxels from the T1 edge (2D per slice is
    core, rim = valid & (depth >= 4), valid & (labels == 1) & (depth <= 2)   # close enough: T1 is a cylinder in z)

    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.runs:
        freqs, kv = RUNS[name]
        print(f"run {name}: {len(freqs)} frequencies, Kelvin-Voigt {'on' if kv else 'off'}, {args.epochs} epochs")
        t0 = time.perf_counter()
        gp, gpp = run_hetsi(field, freqs, kv, args.epochs, torch, hsi, shared)
        minutes = (time.perf_counter() - t0) / 60
        rdir = out / name
        rdir.mkdir(exist_ok=True)
        np.savez_compressed(rdir / "maps.npz", Gp_kPa=gp.astype(np.float32), Gpp_kPa=gpp.astype(np.float32),
                            freqs=np.asarray(freqs))
        all_metrics = {}
        for k, f in enumerate(freqs):
            truth_gpp = 2 * np.pi * f * CONFIG["viscosity_pa_s"] / 1000 * np.ones_like(truth_gp)
            met = region_metrics(gp[k], gpp[k], truth_gp, truth_gpp, labels, valid)
            all_metrics[f] = met
            for region, r in met.items():
                rows.append({"run": name, "n_freqs": len(freqs), "kelvin_voigt": kv, "epochs": args.epochs,
                             "minutes": round(minutes, 1), "frequency_hz": f, "region": region,
                             "Gp_median_kPa": r.get("Gp_median_kPa"), "Gp_error_pct": r.get("Gp_median_error_pct"),
                             "Gpp_true_kPa": r.get("Gpp_true_kPa"), "Gpp_median_kPa": r.get("Gpp_median_kPa"),
                             "Gpp_error_pct": r.get("Gpp_median_error_pct")})
            rows.append({"run": name, "n_freqs": len(freqs), "kelvin_voigt": kv, "epochs": args.epochs,
                         "minutes": round(minutes, 1), "frequency_hz": f, "region": "T1_core",
                         "Gp_median_kPa": float(np.median(gp[k][core])), "Gpp_median_kPa": float(np.median(gpp[k][core])),
                         "Gpp_true_kPa": 2 * np.pi * f / 1000})
            rows.append({"run": name, "n_freqs": len(freqs), "kelvin_voigt": kv, "epochs": args.epochs,
                         "minutes": round(minutes, 1), "frequency_hz": f, "region": "T1_rim",
                         "Gp_median_kPa": float(np.median(gp[k][rim])), "Gpp_median_kPa": float(np.median(gpp[k][rim])),
                         "Gpp_true_kPa": 2 * np.pi * f / 1000})
        (rdir / "metrics.json").write_text(json.dumps({"freqs": freqs, "kelvin_voigt": kv, "epochs": args.epochs,
                                                        "minutes": minutes, "metrics": all_metrics}, indent=2, default=float))
        r50 = all_metrics[50]
        print(f"  done in {minutes:.1f} min | 50 Hz G' BG {r50['BG']['Gp_median_kPa']:.2f}  "
              + "  ".join(f"T{i} {r50[f'T{i}']['Gp_median_kPa']:.2f}" for i in range(1, 5)) + " kPa")

        # write after every run, so a later crash keeps the finished ones
        old = []
        sfile = out / "summary.csv"
        if sfile.exists():
            with open(sfile, newline="") as fh:
                old = [r for r in csv.DictReader(fh) if r["run"] not in {x["run"] for x in rows}]
        with open(sfile, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(old + rows)
    print(f"\nwrote {out / 'summary.csv'}")


if __name__ == "__main__":
    main()