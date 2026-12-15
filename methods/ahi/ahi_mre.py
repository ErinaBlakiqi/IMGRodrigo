"""
Algebraic Helmholtz Inversion (AHI) for MRE data stored in .mat files.
Version with a configurable Laplacian stencil (needs diff_highorder.py in the same folder).
 
Equation (Helmholtz row of the table):  G* lap(u) + rho w^2 u = 0
  ->  G* = -rho w^2 sum_i conj(lap u_i) u_i / sum_i |lap u_i|^2   (least squares over components)
 
Usage
-----
  python ahi_mre_config.py                      # synthetic self-test (no data needed)
  python ahi_mre_config.py --file phantom.mat   # list the variables in the file
  python ahi_mre_config.py --file phantom.mat --var U --freq 60 --voxel 0.002 [--time-axis 4] [--curl] [--sigma 1]
                           [--order 4] [--edge shifted] [--no-mask-border]
 
New options
-----------
  --order N          Laplacian stencil accuracy order: 2 (default, 3 points), 4 (5 points), 6 (7 points) ...
  --edge MODE        nearest (default) = original behaviour: edge-replicate padding, only with --order 2
                     shifted           = one-sided stencil near boundaries, same number of points
                     shrink            = narrower central stencil near boundaries
  --no-mask-border   keep the border voxels (default masks them as NaN, as in the original), to study edge errors
 
Field layout expected after loading: (nx, ny[, nz], ncomp[, time]).
Units: SI (voxel size in metres, density in kg/m^3, G* in Pa).
"""
import argparse
import warnings
import sys
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy import ndimage

sys.path.append(str(Path(__file__).resolve().parents[2] / "functions"))  # repo/functions, works from any folder

import diff_highorder as dh

# ------------------------------------------------------------------ I/O
def load_mat(path):
    """Load a .mat file (v5/v7 via scipy, v7.3 via h5py) into a dict of arrays."""
    try:
        d = sio.loadmat(path, squeeze_me=True)
        return {k: v for k, v in d.items() if not k.startswith("__")}
    except NotImplementedError:  # MATLAB v7.3 files are HDF5
        import h5py
        out = {}
        with h5py.File(path, "r") as f:
            for k in f.keys():
                arr = f[k][()]
                if isinstance(arr, np.ndarray) and arr.dtype.names and {"real", "imag"} <= set(arr.dtype.names):
                    arr = arr["real"] + 1j * arr["imag"]
                out[k] = np.asarray(arr).T  # HDF5 stores axes reversed vs MATLAB
        return out


def describe(d):
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            print(f"  {k:20s} shape={v.shape}  dtype={v.dtype}")
        else:
            print(f"  {k:20s} {v!r}")


def to_complex_field(u, time_axis=None, harmonic=1):
    """Return the complex wave amplitude at the drive frequency (e^{+iwt} convention)."""
    if np.iscomplexobj(u):
        return u
    if time_axis is None:
        raise ValueError("Real data: pass --time-axis so the first temporal harmonic can be extracted.")
    n = u.shape[time_axis]
    U = np.fft.fft(u, axis=time_axis)
    return 2.0 * np.take(U, harmonic, axis=time_axis) / n


# ------------------------------------------------------------------ operators
def _cplx(fn, f):
    """Apply a real-valued ndimage filter to real and imaginary parts separately."""
    return fn(f.real) + 1j * fn(f.imag)


def laplacian(u, h, nsp, order=2, edge="nearest"):
    """
    Finite-difference Laplacian over the first `nsp` (spatial) axes.
    edge="nearest", order=2 : original 3-point stencil with edge-replicate padding.
    otherwise               : direct second derivatives from diff_highorder (order, edge as there).
    If an axis is too short for the requested order, the largest order that fits is used (with a warning).
    """
    out = np.zeros_like(u)
    for ax in range(nsp):
        n = u.shape[ax]
        if n < 3:
            continue
        if edge == "nearest":
            if order != 2:
                raise ValueError("edge='nearest' only supports order=2; use edge='shifted' or 'shrink' for higher orders.")
            k = np.array([1.0, -2.0, 1.0]) / h[ax] ** 2
            out += _cplx(lambda f: ndimage.correlate1d(f, k, axis=ax, mode="nearest"), u)
        else:
            o = min(order, 2 * ((n - 1) // 2))           # largest even order whose stencil fits on this axis
            if o < order:
                warnings.warn(f"axis {ax} (n={n}) too short for order {order}; using order {o} there.", stacklevel=2)
            out += dh.lapl_direct(u, h, (ax,), o, edge)
    return out


def curl(u, h, nsp, order=2, edge="nearest"):
    """
    Curl of a 3-component field; derivatives along missing/singleton axes are zero.
    edge="nearest", order=2 : original np.gradient (3-point central, 1st-order one-sided at the borders).
    otherwise               : first derivatives from diff_highorder (order, edge as there).
    """
    def d(f, ax):
        if ax >= nsp or f.shape[ax] < 2:
            return np.zeros_like(f)
        n = f.shape[ax]
        if edge == "nearest" or n < 3:                   # n = 2 is too short for any 3-point stencil
            if edge == "nearest" and order != 2:
                raise ValueError("edge='nearest' only supports order=2; use edge='shifted' or 'shrink' for higher orders.")
            return np.gradient(f, h[ax], axis=ax)
        o = min(order, 2 * ((n - 1) // 2))               # largest even order whose stencil fits on this axis
        if o < order:
            warnings.warn(f"axis {ax} (n={n}) too short for order {order} in curl; using order {o} there.", stacklevel=2)
        return dh.fd(f, h, (ax,), order=o, edge=edge)
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    return np.stack([d(uz, 1) - d(uy, 2), d(ux, 2) - d(uz, 0), d(uy, 0) - d(ux, 1)], axis=-1)


# ------------------------------------------------------------------ AHI
def ahi(u, voxel, freq, rho=1000.0, sigma=0.0, use_curl=False, mask_frac=1e-3, node_window=9,
        truncate=4.0, order=2, edge="nearest", mask_border=True):
    """
    u           : complex array (nx, ny[, nz], ncomp)
    voxel       : voxel size in metres (scalar or one value per spatial axis)
    freq        : drive frequency in Hz
    sigma       : Gaussian prefilter width in voxels (0 = none)
    truncate    : Gaussian kernel radius in units of sigma (scipy default 4.0); also sets the border margin
    order, edge : Laplacian stencil settings (see module docstring)
    mask_border : set the border voxels that feel padding / one-sided stencils to NaN (original behaviour)
    Returns dict with G (complex), storage, loss, absG, speed, viscosity.
    """
    nsp = u.ndim - 1
    h = np.broadcast_to(np.asarray(voxel, float), (nsp,))
    w = 2 * np.pi * freq

    if sigma > 0:
        sig = [sigma] * nsp + [0]
        u = _cplx(lambda f: ndimage.gaussian_filter(f, sig, mode="nearest", truncate=truncate), u)
    if use_curl:
        if u.shape[-1] != 3:
            raise ValueError("--curl needs 3 displacement components.")
        u = curl(u, h, nsp, order, edge)

    L = laplacian(u, h, nsp, order, edge)
    num = np.sum(np.conj(L) * u, axis=-1)
    den = np.sum(np.abs(L) ** 2, axis=-1)
    G = np.full(den.shape, complex(np.nan, np.nan))
    # skip wave nodes: |lap u|^2 tiny compared with its local maximum (robust to attenuation)
    ok = den > mask_frac * ndimage.maximum_filter(den, size=node_window, mode="nearest")
    G[ok] = -rho * w**2 * num[ok] / den[ok]

    # Drop border voxels whose value depends on padding / one-sided stencils.
    # Reach of one output voxel = Gaussian kernel radius (scipy: int(truncate*sigma + 0.5))
    #                            + Laplacian half-width (1 for the 3-point stencil, order//2 otherwise)
    #                            + the same half-width again for the curl derivative.
    if mask_border:
        half = 1 if edge == "nearest" else max(order // 2, 1)
        reach = (int(truncate * sigma + 0.5) if sigma > 0 else 0) + half + (half if use_curl else 0)
        nan = complex(np.nan, np.nan)
        capped = []
        for ax in range(nsp):
            n = G.shape[ax]
            margin = min(reach, max(1, n // 4))          # never mask more than half of an axis
            if margin < reach:
                capped.append(f"axis {ax} (n={n}): margin {margin} < reach {reach}")
            sl = [slice(None)] * nsp
            sl[ax] = slice(0, margin); G[tuple(sl)] = nan
            sl[ax] = slice(-margin, None); G[tuple(sl)] = nan
        if capped:
            warnings.warn("AHI border margin capped on thin axes, edge voxels there still feel the padding: "
                          + "; ".join(capped), stacklevel=2)

    absG, Gp = np.abs(G), G.real
    speed = np.sqrt(2 * absG**2 / (rho * (absG + Gp)))
    viscosity = G.imag / w
    return dict(G=G, storage=Gp, loss=G.imag, absG=absG, speed=speed, viscosity=viscosity)


# ------------------------------------------------------------------ synthetic test
def synthetic_plane_wave(n=128, voxel=0.002, freq=60.0, rho=1000.0, G=3000 + 600j, snr=None, seed=0):
    """2D plane wave travelling in x, polarised along the single component. Ground truth G*."""
    w = 2 * np.pi * freq
    k = w * np.sqrt(rho / G)                         # complex wavenumber, Im(k) < 0 -> decay
    x = np.arange(n) * voxel
    u = np.exp(-1j * k * x)[:, None] * np.ones((1, n))
    u = u[..., None].astype(complex)
    if snr is not None:
        rng = np.random.default_rng(seed)
        sd = np.abs(u).mean() / snr / np.sqrt(2)
        u = u + sd * (rng.standard_normal(u.shape) + 1j * rng.standard_normal(u.shape))
    return u, G


def synthetic_inclusion_1d(n=400, voxel=0.001, freq=50.0, rho=1000.0, mu_bg=3000.0, mu_inc=10000.0,
                           eta=1.0, width=20):
    """
    1D wave through a stiff inclusion (heterogeneous medium), so the effect of smoothing at a
    stiffness change can be measured. Solves d/dx(G* du/dx) + rho w^2 u = 0 by finite differences
    with u(0) = 1 and u(end) = 0 (Voigt model: G* = mu + i w eta).
    Returns (u with shape (n, 1), G_true per voxel, inclusion slice).
    Note: the solver and ahi() use the same 3-point stencil, so sigma = 0 is exact here
    ("inverse crime"); the test is meant for the change caused by sigma, not absolute accuracy.
    """
    w = 2 * np.pi * freq
    mu = np.full(n, mu_bg)
    inc = slice(n // 2 - width // 2, n // 2 + width // 2)
    mu[inc] = mu_inc
    G = mu + 1j * w * eta
    Gh = 0.5 * (G[1:] + G[:-1])                     # modulus between neighbouring voxels
    A = np.zeros((n, n), complex)
    b = np.zeros(n, complex)
    i = np.arange(1, n - 1)
    A[i, i - 1] = Gh[i - 1] / voxel**2
    A[i, i + 1] = Gh[i] / voxel**2
    A[i, i] = -(Gh[i - 1] + Gh[i]) / voxel**2 + rho * w**2
    A[0, 0] = A[-1, -1] = 1.0
    b[0] = 1.0
    u = np.linalg.solve(A, b)
    return u[:, None], G, inc


def synthetic_shear_plus_p_3d(n=48, voxel=0.002, freq=60.0, rho=1000.0, G=3000 + 600j,
                              p_speed=30.0, p_amp=0.3):
    """
    3D, 3-component field: two shear plane waves (along x polarised z, along y polarised x, same G*)
    plus a compressional wave (along x polarised x) with a long wavelength.
    The shear part obeys G* lap(u) + rho w^2 u = 0 exactly; the compressional part violates it,
    so AHI without curl is biased and AHI with curl should recover G*.
    Returns (u with shape (n, n, n, 3), G_true).
    """
    w = 2 * np.pi * freq
    ks = w * np.sqrt(rho / G)                        # shear wavenumber (complex: decays)
    kp = w / p_speed                                 # compressional wavenumber (real, long wavelength)
    x = np.arange(n) * voxel
    X, Y, _ = np.meshgrid(x, x, x, indexing="ij")
    u = np.zeros((n, n, n, 3), complex)
    u[..., 2] += np.exp(-1j * ks * X)                # shear: travels x, moves z
    u[..., 0] += 0.5 * np.exp(-1j * ks * Y)          # shear: travels y, moves x
    u[..., 0] += p_amp * np.exp(-1j * kp * X)        # compressional: travels x, moves x
    return u, G


def self_test():
    print("1) Synthetic plane wave: true G* = 3000 + 600j Pa, 60 Hz, 2 mm voxels (~14 voxels/wavelength)")
    for snr in (None, 100, 30, 10):
        for sigma in (0, 1.5):
            u, Gtrue = synthetic_plane_wave(snr=snr)
            r = ahi(u, 0.002, 60.0, sigma=sigma)
            core = r["G"][10:-10, 10:-10]
            err = np.nanmedian(np.abs(core - Gtrue)) / abs(Gtrue) * 100
            print(f"  SNR={str(snr):>4s} sigma={sigma:3.1f}  median G* = {np.nanmedian(core.real):7.0f} "
                  f"+ {np.nanmedian(core.imag):5.0f}j Pa   median rel. error = {err:6.2f} %")
    print("  (a single plane wave keeps its shape under Gaussian smoothing, so this test shows noise\n"
          "   suppression only, not the blurring cost of sigma: see test 2)")

    print("\n2) 1D stiff inclusion (20 voxels, 10 kPa in 3 kPa, 50 Hz, 1 mm): effect of smoothing")
    u, Gtrue, inc = synthetic_inclusion_1d()
    core = slice(inc.start + 5, inc.stop - 5)        # inclusion centre, away from its edges
    for sigma in (0, 1.5, 3.0):
        r = ahi(u, 0.001, 50.0, sigma=sigma)
        gi = np.nanmedian(r["storage"][core])
        gb = np.nanmedian(r["storage"][50:150])
        print(f"  sigma={sigma:3.1f}  inclusion G' = {gi:7.0f} Pa (true 10000, {100 * (gi / 10000 - 1):+5.1f} %)"
              f"   background G' = {gb:6.0f} Pa (true 3000)")

    print("\n3) 3D, 3 components, shear waves + compressional wave: effect of curl")
    u, Gtrue = synthetic_shear_plus_p_3d()
    for use_curl in (False, True):
        r = ahi(u, 0.002, 60.0, use_curl=use_curl)
        core = r["G"][8:-8, 8:-8, 8:-8]
        err = np.nanmedian(np.abs(core - Gtrue)) / abs(Gtrue) * 100
        print(f"  curl={str(use_curl):5s}  median G* = {np.nanmedian(core.real):7.0f} + "
              f"{np.nanmedian(core.imag):5.0f}j Pa   median rel. error = {err:6.2f} %")


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file"); p.add_argument("--var")
    p.add_argument("--freq", type=float, help="drive frequency in Hz")
    p.add_argument("--voxel", type=float, nargs="+", help="voxel size in metres (1 or per-axis)")
    p.add_argument("--time-axis", type=int, default=None)
    p.add_argument("--freq-index", type=int, default=None, help="frequency index (axis 0) for 5D arrays such as u_by_frequency")
    p.add_argument("--rho", type=float, default=1000.0)
    p.add_argument("--sigma", type=float, default=0.0)
    p.add_argument("--curl", action="store_true")
    p.add_argument("--slice", type=int, default=None, help="slice index (last spatial axis) to plot for 3D data")
    p.add_argument("--order", type=int, default=2, help="Laplacian stencil accuracy order (2, 4, 6 ...)")
    p.add_argument("--edge", choices=["nearest", "shifted", "shrink"], default="nearest",
                   help="boundary handling of the Laplacian stencil")
    p.add_argument("--no-mask-border", action="store_true", help="keep border voxels instead of masking them")
    a = p.parse_args()

    if a.file is None:
        self_test()
        return
    if a.file.lower().endswith(".npz"):
        with np.load(a.file, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
    else:
        d = load_mat(a.file)
    if a.var is None:
        print("Variables in file (re-run with --var NAME):"); describe(d); return
    voxel = a.voxel
    if voxel is None and "spacing_mm_xyz" in d:
        voxel = (np.asarray(d["spacing_mm_xyz"], float) / 1000.0).tolist()
    if a.freq is None or voxel is None:
        raise SystemExit("Give --freq (Hz) and --voxel (metres).")

    arr = np.asarray(d[a.var])
    if a.freq_index is not None:
        arr = arr[a.freq_index]
    u = to_complex_field(arr, a.time_axis)
    if u.ndim == 2:                                  # single 2D scalar field -> add component axis
        u = u[..., None]
    print("Complex field shape:", u.shape, "(expected nx, ny[, nz], ncomp)")
    print(f"Laplacian: order={a.order}, edge={a.edge}, mask border={not a.no_mask_border}")
    r = ahi(u, voxel if len(voxel) > 1 else voxel[0], a.freq, a.rho, a.sigma, a.curl,
            order=a.order, edge=a.edge, mask_border=not a.no_mask_border)

    import matplotlib.pyplot as plt

    m = {
        k: v if v.ndim == 2 else v[..., a.slice if a.slice is not None else v.shape[-1] // 2]
        for k, v in r.items()
    }

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))

    for axi, key, title in zip(
        ax,
        ("storage", "loss", "speed"),
        ("Storage modulus G' [Pa]", "Loss modulus G'' [Pa]", "Shear wave speed [m/s]"),
    ):
        if key == "speed":
            values = m[key][np.isfinite(m[key])]
            vmin, vmax = np.percentile(values, [2, 98])
            im = axi.imshow(m[key].T, origin="lower", vmin=vmin, vmax=vmax)
        else:
            im = axi.imshow(m[key].T, origin="lower")

        axi.set_title(title)
        fig.colorbar(im, ax=axi)

    tag = f"order{a.order}_{a.edge}" + ("_nomask" if a.no_mask_border else "")
    fig.suptitle(f"AHI, Laplacian {tag}")
    plt.tight_layout()
    plt.savefig(f"ahi_result_{tag}.png", dpi=150)    # file names carry the configuration: runs do not overwrite
    plt.show()
    np.savez(f"ahi_result_{tag}.npz", **r)


if __name__ == "__main__":
    main()