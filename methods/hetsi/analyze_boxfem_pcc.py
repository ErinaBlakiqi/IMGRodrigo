"""
analyze_boxfem_pcc.py  -  PCC: look at the HetSI discovery run on the four-target FEM phantom (26 Nov).

Reads hetsi/outputs/boxfem_pcc (from hetsi/scripts/train_boxfem_pcc.py) and prints / shows:
  1. how well the fit worked: final loss
  2. term shares: how much of the prediction each of the 8 terms carries (averaged over voxels, frequencies, directions)
  3. sparsity (MGC, Gini of the 8 term contributions per voxel; 1 = one term does everything, 0 = all equal)
  4. maps on the middle slice: |shear coefficient (hlapl)|, MGC, and the share of the shear term.
     If HetSI picked up the physics, the four targets should be visible in the shear-coefficient map.

Run from the folder that contains the hetsi clone (hetsi environment, CPU, under a minute):
    python analyze_boxfem_pcc.py                  discovery run (hetsi/outputs/boxfem_pcc)
    python analyze_boxfem_pcc.py --inversion      inversion run (hetsi/outputs/boxfem_pcc_inversion): stiffness maps
Saves: boxfem_pcc_results.png  /  boxfem_pcc_inversion.png

Inversion: HetSI's shear coefficient is its estimate of G*/rho, so G' = rho Re(c), G'' = rho Im(c) with rho = 1000
kg/m^3 assumed. Check the scale against the true values (3 kPa background, 10 kPa targets) before trusting absolute
numbers; the contrast (target / background) is more robust.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--inversion", action="store_true")
ap.add_argument("--rho", type=float, default=1000.0)
ap.add_argument("--freqs", type=float, nargs="+", default=[50, 60, 70, 80, 90, 100], help="Hz (as in the training script)")
args = ap.parse_args()
RUN = Path("hetsi", "outputs", "boxfem_pcc_inversion" if args.inversion else "boxfem_pcc")
SHAPE = (80, 100, 10)                     # (x, y, z) after HetSI's loader (frequency axis first, then x, y, z)
load = lambda p: torch.load(p, map_location="cpu", weights_only=False).detach().numpy()   # this run saves pred with gradients attached

cfg = json.load(open(RUN / "config.json"))
spec = eval(cfg["spec"]) if isinstance(cfg["spec"], str) else cfg["spec"]
pred, base = load(RUN / "pred.pth"), load(RUN / "base.pth")
N = base.shape[0]
assert N == int(np.prod(SHAPE)), f"unexpected number of voxels {N}"
print("run:", RUN, "| terms:", spec, "| pred", pred.shape, "| base", base.shape)

# 1. loss
def numbers(x):
    if isinstance(x, (int, float)):
        yield float(x)
    elif isinstance(x, dict):
        for v in x.values():
            yield from numbers(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from numbers(v)
try:
    losses = json.load(open(RUN / "losses.json"))
    first = losses[next(iter(losses))] if isinstance(losses, dict) else losses
    seq = list(numbers(first))
    print(f"\n1. loss ({len(seq)} values): first {seq[0]:.4g}, last {seq[-1]:.4g}")
except Exception as e:
    print("\n1. loss: could not read losses.json", e)

if args.inversion:
    k = [i for i, t in enumerate(spec) if "hlapl" in t][0]
    c = pred[..., k].reshape(N, pred.shape[1], -1).mean(-1)            # (N, freq)
    if c.shape[1] == 1:
        # 26 Nov: HetSI's non-batched full_pred saves the network output BEFORE the Kelvin-Voigt step, i.e. one complex
        # number a + i b per voxel. Kelvin-Voigt: c(f) = a + i * omega * b. So G' = rho a (the same at all frequencies)
        # and G'' = rho * omega * b (grows with frequency).
        w = 2 * np.pi * np.array(args.freqs)
        c = c.real + 1j * c.imag * w[None, :]
    Gs, Gl = args.rho * c.real, args.rho * c.imag
    z = SHAPE[2] // 2
    print(f"\n2. stiffness (G' storage, G'' loss), rho = {args.rho:g}; whole box: median / 99th percentile")
    for j, f in enumerate(args.freqs):
        print(f"   {f:g} Hz: G' {np.median(Gs[:, j]):8.0f} / {np.percentile(Gs[:, j], 99):8.0f} Pa    "
              f"G'' {np.median(Gl[:, j]):8.0f} / {np.percentile(Gl[:, j], 99):8.0f} Pa")
    fig, ax = plt.subplots(2, len(args.freqs), figsize=(3.2 * len(args.freqs), 6.4), constrained_layout=True)
    for j, f in enumerate(args.freqs):
        for r, (G, t) in enumerate(((Gs, "G'"), (Gl, "G''"))):
            img = G[:, j].reshape(SHAPE)[:, :, z].T / 1000
            im = ax[r, j].imshow(img, origin="lower", cmap="viridis", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
            ax[r, j].set_title(f"{t} {f:g} Hz (kPa)", fontsize=9); ax[r, j].axis("off"); fig.colorbar(im, ax=ax[r, j], shrink=0.7)
    fig.suptitle(f"HetSI inversion (Kelvin-Voigt) on the four-target FEM phantom, slice z = {z}, rho = {args.rho:g} (scale unverified)")
    fig.savefig("boxfem_pcc_inversion.png", dpi=110)
    print("\nsaved boxfem_pcc_inversion.png")
    raise SystemExit

# 2. term shares
c = np.abs(base * pred)                                              # (N, freq, dir, term)
share_v = c / np.maximum(c.sum(-1, keepdims=True), 1e-30)
share = share_v.reshape(-1, c.shape[-1]).mean(0)
print("\n2. term shares (whole box):")
for t, s in zip(spec, share):
    print(f"   {t:6} {100 * s:5.1f}%")

# 3. MGC (8 terms)
def gini(x):
    B = x.shape[-1]
    s_ = np.sort(x, axis=-1)
    g = (s_ * (2 * np.arange(1, B + 1) - B - 1)).sum(-1) / (B * np.maximum(s_.sum(-1), 1e-30))
    return g * B / (B - 1)
mgc = gini(c).reshape(N, -1).mean(1)
print(f"\n3. MGC (8 terms): {mgc.mean():.3f}")

# 4. maps, middle slice
k = spec.index("hlapl")
coef = np.abs(pred[..., k]).reshape(N, -1).mean(1).reshape(SHAPE)
mgc_m = mgc.reshape(SHAPE)
sh = share_v[..., k].reshape(N, -1).mean(1).reshape(SHAPE)
z = SHAPE[2] // 2
fig = plt.figure(figsize=(15, 4.2), constrained_layout=True)
gs = fig.add_gridspec(1, 4)
ax = fig.add_subplot(gs[0]); ax.barh(spec, 100 * share, color="#2b6cb0"); ax.invert_yaxis()
ax.set_xlabel("share of the fit (%)"); ax.set_title("Term shares")
for i, (img, t, cm) in enumerate(((coef, "|shear coefficient (hlapl)|", "viridis"), (mgc_m, "MGC (sparsity)", "magma"),
                                  (sh, "share of the shear term", "viridis")), start=1):
    a = fig.add_subplot(gs[i]); im = a.imshow(img[:, :, z].T, origin="lower", cmap=cm)
    a.set_title(f"{t}, slice z = {z}", fontsize=10); a.axis("off"); fig.colorbar(im, ax=a, shrink=0.8)
fig.suptitle(f"HetSI discovery on the four-target FEM phantom (MGC {mgc.mean():.3f})")
fig.savefig("boxfem_pcc_results.png", dpi=110)
print("\nsaved boxfem_pcc_results.png")
