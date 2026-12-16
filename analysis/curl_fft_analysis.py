"""Curl on/off analysis with spatial spectra (four-target FEM phantom, AHI).

Question: why does the curl make AHI worse in every sweep setting?

AHI estimates G* = -rho w^2 sum conj(L) u / sum |L|^2 with L = Laplacian of the field.
For a clean shear wave L = -k^2 u, so G' = rho w^2 / k^2. Anything that adds spatial
detail which is not the shear wave (noise, edges, the thin z direction) makes |L| larger
and pulls G' down. The curl is one extra derivative, so it multiplies the spectrum by k
and boosts exactly that detail. This script measures how much, for every noise and
filter setting of the sweep, with the curl off (field u) and on (field curl u).

It uses the same CONFIG, preprocessing and curl/Laplacian code as the sweep, so the
fields are exactly the ones AHI saw.

From the repository root (Windows PowerShell):
    $env:PYTHONPATH = "functions"
    python analysis/curl_fft_analysis.py

Outputs in results/curl_analysis/:
    curl_fft_metrics.csv     one row per noise x filter x frequency x curl setting
    fig1_spectra_50Hz.png    in-plane power spectra, u vs curl u, three settings
    fig2_trends.png          effective wavenumber, high-k share, z share and AHI G' vs frequency
    fig3_maps_50Hz.png       the field AHI sees, curl off vs on (slice z = 5)
    fig4_noise_filter.png    AHI G' (background, T1) per noise/filter setting, curl off vs on
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
for sub in ("functions", "preprocessing", "methods/ahi"):
    sys.path.insert(0, str(ROOT / sub))

import matplotlib                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402

from run_sweep import CONFIG, preprocessing_settings     # noqa: E402
from preprocessing_shared import FREQUENCIES_HZ, preprocess  # noqa: E402
from ahi_mre import curl                    # noqa: E402

OUT = ROOT / "results" / "curl_analysis"
G_BG = 3000.0          # true background G' (Pa)
G_TARGET = 10000.0     # true target G' (Pa)
RHO = CONFIG["rho_kg_m3"]
H = np.asarray(CONFIG["spacing_mm_xyz"], float) / 1000          # m
SLICE_Z = CONFIG.get("plot_slice_z", 5)


# ---------------------------------------------------------------- helpers
def lap_axis(f, ax):
    """Second difference along one axis, the same 3-point stencil and padding as AHI."""
    k = np.array([1.0, -2.0, 1.0]) / H[ax] ** 2
    return (ndimage.correlate1d(f.real, k, axis=ax, mode="nearest")
            + 1j * ndimage.correlate1d(f.imag, k, axis=ax, mode="nearest"))


def label(prep):
    noise = "clean" if prep["noise_mode"] == "none" else f"SNR {prep['noise_level']} dB"
    filt = "no filter" if prep["filter"] == "none" else f"Gauss s={prep['gaussian_sigma_vox']:g}"
    return f"{noise}, {filt}"


def wavenumber(g, f):
    """Shear wavenumber in cycles/mm for an elastic G (Pa) at f (Hz)."""
    return f / np.sqrt(g / RHO) / 1000


def radial_spectrum(field, bins):
    """In-plane (x, y) power spectrum, Hann window, averaged over z and components,
    radially binned and normalised to total power 1."""
    nx, ny = field.shape[:2]
    win = np.hanning(nx)[:, None] * np.hanning(ny)[None, :]
    f = field - field.mean(axis=(0, 1), keepdims=True)
    p = np.abs(np.fft.fft2(f * win[:, :, None, None], axes=(0, 1))) ** 2
    p = p.sum(axis=(2, 3))
    kx = np.fft.fftfreq(nx, d=H[0] * 1000)
    ky = np.fft.fftfreq(ny, d=H[1] * 1000)
    kr = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
    idx = np.digitize(kr.ravel(), bins) - 1
    spec = np.bincount(idx, weights=p.ravel(), minlength=len(bins))[: len(bins) - 1]
    return spec / spec.sum(), kr, p


def analyse(field, freq, valid, labels, bins):
    """Metrics for one field (u or curl u) at one frequency."""
    w = 2 * np.pi * freq
    lx, ly, lz = (lap_axis(field, ax) for ax in range(3))
    lap = lx + ly + lz
    bg = valid & (labels == 0)
    t1 = valid & (labels == 1)

    num = np.sum(np.conj(lap) * field, axis=-1)
    den = np.sum(np.abs(lap) ** 2, axis=-1)
    # pooled AHI over a region: one G* from all its voxels (no node masking)
    pooled = lambda m: float((-RHO * w ** 2 * num[m].sum() / den[m].sum()).real / 1000)
    # effective wavenumber the Laplacian sees: (|L|^2 / |u|^2)^(1/4) / 2pi, cycles/mm
    uu = np.sum(np.abs(field) ** 2, axis=-1)
    k_eff = float((den[bg].sum() / uu[bg].sum()) ** 0.25 / (2 * np.pi) / 1000)
    # share of |L|^2 that comes from the z direction (the box is only 10 voxels thick)
    z_share = float(np.sum(np.abs(lz[bg]) ** 2) / (np.sum(np.abs(lx[bg]) ** 2)
                                                    + np.sum(np.abs(ly[bg]) ** 2)
                                                    + np.sum(np.abs(lz[bg]) ** 2)))
    spec, _, _ = radial_spectrum(field, bins)
    centres = 0.5 * (bins[1:] + bins[:-1])
    k0 = wavenumber(G_BG, freq)
    high = float(spec[centres > 2 * k0].sum())                 # power above twice the wave's k
    return dict(Gp_pooled_bg_kPa=pooled(bg), Gp_pooled_T1_kPa=pooled(t1), k_eff_cyc_per_mm=k_eff,
                k_true_bg_cyc_per_mm=k0, high_k_share=high, z_share_of_laplacian=z_share), spec


def compression_share(u):
    """|div u|^2 / (|div u|^2 + |curl u|^2): how much there is for the curl to remove."""
    g = [np.gradient(u[..., i], *H) for i in range(3)]       # g[i][j] = d u_i / d x_j
    div = g[0][0] + g[1][1] + g[2][2]
    c = np.stack([g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]], axis=-1)
    a, b = np.sum(np.abs(div) ** 2), np.sum(np.abs(c) ** 2)
    return float(a / (a + b))


def ahi_summary():
    """AHI G' median per (noise, filter, freq, curl, region) from the sweep's summary.csv."""
    out = {}
    path = ROOT / CONFIG["output_dir"] / "ahi" / "summary.csv"
    if not path.exists():
        return out
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            level = str(float(r["noise_level"])) if r["noise_level"] else ""     # "30" and "30.0" are the same level
            key = (r["noise_mode"], level, r["filter"], str(float(r["sigma_vox"])),
                   int(float(r["frequency_hz"])), r["curl"] == "True", r["region"])
            out[key] = float(r["Gp_median_kPa"]) if r["Gp_median_kPa"] not in ("", "nan") else np.nan
    return out


def ahi_lookup(table, prep, freq, use_curl, region):
    key = (prep["noise_mode"], "" if prep["noise_level"] is None else str(float(prep["noise_level"])),
           prep["filter"], str(float(prep["gaussian_sigma_vox"])), freq, use_curl, region)
    return table.get(key, np.nan)


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = loadmat(ROOT / CONFIG["input_mat"])["u_ft"]
    with np.load(ROOT / CONFIG["masks_npz"]) as m:
        labels, valid = m["labels"], m["valid"]
    bins = np.arange(0, 0.5 + 1e-9, 0.0125)                  # cycles/mm, ~1/80 mm resolution
    centres = 0.5 * (bins[1:] + bins[:-1])
    table = ahi_summary()
    if not table:
        print("note: results/sweep/ahi/summary.csv not found, AHI columns will be empty")

    rows, spectra, fields_50 = [], {}, {}
    preps = list(preprocessing_settings(CONFIG))
    for prep in preps:
        field_all, _ = preprocess(raw, prep)
        for fi, freq in enumerate(FREQUENCIES_HZ):
            u = field_all[fi].astype(np.complex128)              # (x, y, z, component)
            cu = curl(u, H, 3)                                    # same call as AHI (order 2, nearest)
            comp = compression_share(u)
            for use_curl, f in ((False, u), (True, cu)):
                metrics, spec = analyse(f, freq, valid, labels, bins)
                rows.append({"noise": prep["noise_mode"], "noise_level": prep["noise_level"],
                             "filter": prep["filter"], "sigma_vox": prep["gaussian_sigma_vox"],
                             "setting": label(prep), "frequency_hz": freq, "curl": use_curl,
                             "compression_share_of_u": comp, **metrics,
                             "AHI_Gp_median_bg_kPa": ahi_lookup(table, prep, freq, use_curl, "BG"),
                             "AHI_Gp_median_T1_kPa": ahi_lookup(table, prep, freq, use_curl, "T1")})
                spectra[(label(prep), freq, use_curl)] = spec
                if freq == 50:
                    fields_50[(label(prep), use_curl)] = f

    # ---- table
    with open(OUT / "curl_fft_metrics.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    clean = label(preps[0])
    shown = [clean] + [label(p) for p in preps if p["noise_mode"] != "none"][:1] + [label(preps[-1])]

    # ---- fig 1: spectra at 50 Hz
    k0, kt = wavenumber(G_BG, 50), wavenumber(G_TARGET, 50)
    fig, axs = plt.subplots(1, len(shown), figsize=(5 * len(shown), 4), sharey=True)
    for ax, s in zip(np.atleast_1d(axs), shown):
        ax.semilogy(centres, spectra[(s, 50, False)], "-o", ms=3, label="u (curl off)")
        ax.semilogy(centres, spectra[(s, 50, True)], "-o", ms=3, label="curl u (curl on)")
        ax.axvline(k0, color="k", ls="--", lw=1, label=f"shear k, background ({k0:.3f})")
        ax.axvline(kt, color="grey", ls=":", lw=1, label=f"shear k, targets ({kt:.3f})")
        ax.axvline(2 * k0, color="r", ls="--", lw=0.8, label="2 x background k")
        ax.set_title(f"50 Hz, {s}")
        ax.set_xlabel("in-plane spatial frequency (cycles/mm)")
    np.atleast_1d(axs)[0].set_ylabel("share of power")
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_spectra_50Hz.png", dpi=150)
    plt.close(fig)

    # ---- fig 2: trends over frequency, clean data, no filter
    sel = lambda c: [r for r in rows if r["setting"] == clean and r["curl"] == c]
    off, on = sel(False), sel(True)
    f = [r["frequency_hz"] for r in off]
    fig, axs = plt.subplots(1, 4, figsize=(19, 4))
    axs[0].plot(f, [r["k_true_bg_cyc_per_mm"] for r in off], "k--", label="true shear k (background)")
    axs[0].plot(f, [r["k_eff_cyc_per_mm"] for r in off], "-o", label="u")
    axs[0].plot(f, [r["k_eff_cyc_per_mm"] for r in on], "-o", label="curl u")
    axs[0].set_title("Effective wavenumber seen by the Laplacian\n(background, clean data)")
    axs[0].set_ylabel("cycles/mm")
    axs[1].plot(f, [100 * r["high_k_share"] for r in off], "-o", label="u")
    axs[1].plot(f, [100 * r["high_k_share"] for r in on], "-o", label="curl u")
    axs[1].set_title("Power above 2x the shear wavenumber (%)")
    axs[2].plot(f, [100 * r["z_share_of_laplacian"] for r in off], "-o", label="u")
    axs[2].plot(f, [100 * r["z_share_of_laplacian"] for r in on], "-o", label="curl u")
    axs[2].set_title("Share of |Laplacian|^2 from the z direction (%)")
    axs[3].axhline(3, color="k", ls="--", label="truth (3 kPa)")
    axs[3].plot(f, [r["AHI_Gp_median_bg_kPa"] for r in off], "-o", label="AHI, curl off")
    axs[3].plot(f, [r["AHI_Gp_median_bg_kPa"] for r in on], "-o", label="AHI, curl on")
    axs[3].set_title("AHI median G' in the background (kPa)")
    for ax in axs:
        ax.set_xlabel("frequency (Hz)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_trends.png", dpi=150)
    plt.close(fig)

    # ---- fig 3: what AHI sees at 50 Hz, clean data, slice z
    u, cu = fields_50[(clean, False)], fields_50[(clean, True)]
    main_comp = int(np.argmax([np.sum(np.abs(u[..., i]) ** 2) for i in range(3)]))
    panels = [(f"Re u_{'xyz'[main_comp]} (largest component)", u[..., main_comp])]
    panels += [(f"Re (curl u)_{'xyz'[i]}", cu[..., i]) for i in range(3)]
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, (t, img) in zip(axs, panels):
        sl = img[:, :, SLICE_Z].real.T
        v = np.nanpercentile(np.abs(sl), 99)
        im = ax.imshow(sl, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
        ax.contour(labels[:, :, SLICE_Z].T > 0, levels=[0.5], colors="k", linewidths=0.6)
        ax.set_title(t)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"50 Hz, clean data, slice z = {SLICE_Z} (black: targets)")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_maps_50Hz.png", dpi=150)
    plt.close(fig)

    # ---- fig 4: AHI G' per noise/filter setting, 50 Hz
    labs = [label(p) for p in preps]
    x = np.arange(len(labs))
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.5))
    for ax, region, truth in ((axs[0], "bg", 3), (axs[1], "T1", 10)):
        key = f"AHI_Gp_median_{region}_kPa"
        vals = lambda c: [next(r[key] for r in rows if r["setting"] == s and r["frequency_hz"] == 50
                               and r["curl"] == c) for s in labs]
        ax.bar(x - 0.2, vals(False), 0.4, label="curl off")
        ax.bar(x + 0.2, vals(True), 0.4, label="curl on")
        ax.axhline(truth, color="k", ls="--", label=f"truth ({truth} kPa)")
        ax.set_xticks(x, labs, rotation=35, ha="right", fontsize=8)
        ax.set_title(f"AHI median G', {'background' if region == 'bg' else 'T1'}, 50 Hz (kPa)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_noise_filter.png", dpi=150)
    plt.close(fig)

    # ---- short printout
    print(f"wrote {len(rows)} rows and 4 figures to {OUT}")
    print("\n50 Hz, background             curl  k_eff  high-k%  z-share%  pooled G'  AHI G'")
    for r in rows:
        if r["frequency_hz"] == 50:
            print(f"  {r['setting']:28s} {'on ' if r['curl'] else 'off'}  {r['k_eff_cyc_per_mm']:.3f}"
                  f"  {100 * r['high_k_share']:6.1f}   {100 * r['z_share_of_laplacian']:6.1f}"
                  f"   {r['Gp_pooled_bg_kPa']:7.2f}   {r['AHI_Gp_median_bg_kPa']:6.2f}")
    print(f"\ntrue background shear k at 50 Hz: {wavenumber(G_BG, 50):.3f} cycles/mm")
    print(f"compression share of u (clean, 50 Hz): {100 * rows[0]['compression_share_of_u']:.2f} %")


if __name__ == "__main__":
    main()
