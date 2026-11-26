"""
Algebraic Helmholtz Inversion (AHI) for MRE data stored in .mat files.

Equation (Helmholtz row of the table):  G* lap(u) + rho w^2 u = 0
  ->  G* = -rho w^2 sum_i conj(lap u_i) u_i / sum_i |lap u_i|^2   (least squares over components)

Usage
-----
  python ahi_mre.py                      # synthetic plane-wave self-test (no data needed)
  python ahi_mre.py --file phantom.mat   # list the variables in the file
  python ahi_mre.py --file phantom.mat --var U --freq 60 --voxel 0.002 [--time-axis 4] [--curl] [--sigma 1]

Field layout expected after loading: (nx, ny[, nz], ncomp[, time]).
Units: SI (voxel size in metres, density in kg/m^3, G* in Pa).
"""
import argparse
import numpy as np
import scipy.io as sio
from scipy import ndimage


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


def laplacian(u, h, nsp):
    """3-point finite-difference Laplacian over the first `nsp` (spatial) axes."""
    out = np.zeros_like(u)
    for ax in range(nsp):
        if u.shape[ax] < 3:
            continue
        k = np.array([1.0, -2.0, 1.0]) / h[ax] ** 2
        out += _cplx(lambda f: ndimage.correlate1d(f, k, axis=ax, mode="nearest"), u)
    return out


def curl(u, h, nsp):
    """Curl of a 3-component field; derivatives along missing/singleton axes are zero."""
    def d(f, ax):
        if ax >= nsp or f.shape[ax] < 2:
            return np.zeros_like(f)
        return np.gradient(f, h[ax], axis=ax)
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    return np.stack([d(uz, 1) - d(uy, 2), d(ux, 2) - d(uz, 0), d(uy, 0) - d(ux, 1)], axis=-1)


# ------------------------------------------------------------------ AHI
def ahi(u, voxel, freq, rho=1000.0, sigma=0.0, use_curl=False, mask_frac=1e-3, node_window=9):
    """
    u      : complex array (nx, ny[, nz], ncomp)
    voxel  : voxel size in metres (scalar or one value per spatial axis)
    freq   : drive frequency in Hz
    sigma  : Gaussian prefilter width in voxels (0 = none)
    Returns dict with G (complex), storage, loss, absG, speed.
    """
    nsp = u.ndim - 1
    h = np.broadcast_to(np.asarray(voxel, float), (nsp,))
    w = 2 * np.pi * freq

    if sigma > 0:
        sig = [sigma] * nsp + [0]
        u = _cplx(lambda f: ndimage.gaussian_filter(f, sig, mode="nearest"), u)
    if use_curl:
        if u.shape[-1] != 3:
            raise ValueError("--curl needs 3 displacement components.")
        u = curl(u, h, nsp)

    L = laplacian(u, h, nsp)
    num = np.sum(np.conj(L) * u, axis=-1)
    den = np.sum(np.abs(L) ** 2, axis=-1)
    G = np.full(den.shape, complex(np.nan, np.nan))
    # skip wave nodes: |lap u|^2 tiny compared with its local maximum (robust to attenuation)
    ok = den > mask_frac * ndimage.maximum_filter(den, size=node_window, mode="nearest")
    G[ok] = -rho * w**2 * num[ok] / den[ok]

    nan = complex(np.nan, np.nan)
    for ax in range(nsp):                            # drop invalid border voxels (stencil + filter reach)
        margin = min(1 + int(np.ceil(2 * sigma)), max(1, G.shape[ax] // 10))   # thin axes lose only 1 voxel
        sl = [slice(None)] * nsp
        sl[ax] = slice(0, margin); G[tuple(sl)] = nan
        sl[ax] = slice(-margin, None); G[tuple(sl)] = nan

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


def self_test():
    print("Synthetic plane wave: true G* = 3000 + 600j Pa, 60 Hz, 2 mm voxels (~14 voxels/wavelength)")
    for snr in (None, 100, 30, 10):
        for sigma in (0, 1.5):
            u, Gtrue = synthetic_plane_wave(snr=snr)
            r = ahi(u, 0.002, 60.0, sigma=sigma)
            core = r["G"][10:-10, 10:-10]
            err = np.nanmedian(np.abs(core - Gtrue)) / abs(Gtrue) * 100
            print(f"  SNR={str(snr):>4s} sigma={sigma:3.1f}  median G* = {np.nanmedian(core.real):7.0f} "
                  f"+ {np.nanmedian(core.imag):5.0f}j Pa   median rel. error = {err:6.2f} %")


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
    r = ahi(u, voxel if len(voxel) > 1 else voxel[0], a.freq, a.rho, a.sigma, a.curl)

    import matplotlib.pyplot as plt
    m = {k: v if v.ndim == 2 else v[..., a.slice if a.slice is not None else v.shape[-1] // 2] for k, v in r.items()}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for axi, key, title in zip(ax, ("storage", "loss", "speed"), ("Storage modulus G' [Pa]", "Loss modulus G'' [Pa]", "Shear wave speed [m/s]")):
        im = axi.imshow(m[key].T, origin="lower"); axi.set_title(title); fig.colorbar(im, ax=axi)
    plt.tight_layout(); plt.savefig("ahi_result.png", dpi=150); plt.show()
    np.savez("ahi_result.npz", **r)


if __name__ == "__main__":
    main()