# AHI code and phantom notes

Documentation for `ahi_mre.py` (Algebraic Helmholtz Inversion for MRE) and for the dataset `four_target_phantom.mat`.

---

## 1. The method in one paragraph

For time-harmonic motion with local homogeneity (∇μ = 0) and a divergence-free field (∇·u = 0), the Navier equation reduces to the Helmholtz equation

    G* ∇²u + ρ ω² u = 0

which is solved voxel by voxel, with no iteration. Using all displacement components in a least-squares sense:

    G* = − ρ ω² · Σᵢ conj(∇²uᵢ) · uᵢ  /  Σᵢ |∇²uᵢ|²

- **u**: complex displacement amplitude at the drive frequency (e^{+iωt} convention)
- **ω = 2πf**, **ρ**: density (default 1000 kg/m³)
- **G\* = G′ + iG″**: complex shear modulus (G′ storage, G″ loss)
- Optional variant: apply the same formula to the curl q = ∇×u, which removes the compressional wave.

Check: for a plane wave u = A·e^{−ikx}, ∇²u = −k²u, so G* = ρω²/k², i.e. c = √(G/ρ).

---

## 2. Files

| File | Content |
|---|---|
| `ahi_mre.py` | The script: loading, operators, AHI, synthetic test, command line |
| `four_target_phantom.mat` | The phantom (MATLAB v5 file, about 22 MB, created 2018-05-30) |

Requirements: `numpy`, `scipy`, `matplotlib`, and `h5py` (only for MATLAB v7.3 files).

---

## 3. Functions in `ahi_mre.py`

### I/O

**`load_mat(path)`**
Loads a `.mat` file into a dict `{name: array}`. Uses `scipy.io.loadmat`; if the file is MATLAB v7.3 (HDF5) it falls back to `h5py` and reverses the axes back to MATLAB order.

**`describe(d)`**
Prints each variable with its shape and dtype.

**`to_complex_field(u, time_axis=None, harmonic=1)`**
Returns the complex wave amplitude at the drive frequency.
- If `u` is already complex (as in this phantom), it is returned unchanged.
- If `u` is real with a time dimension, give `time_axis`; the function takes the FFT along it and returns `2 · FFT[harmonic] / N`.

### Operators

**`_cplx(fn, f)`** (internal)
Applies a real-valued `scipy.ndimage` filter to the real and imaginary parts separately and recombines them.

**`laplacian(u, h, nsp)`**
3-point finite-difference Laplacian, kernel [1, −2, 1]/h², summed over the first `nsp` (spatial) axes. Axes with fewer than 3 samples are skipped. Edge mode is `nearest`.
- `u`: array (spatial axes…, components)
- `h`: voxel size per spatial axis (metres)
- Known error: the stencil underestimates ∇²u by about (kh)²/12, which gives roughly +1.5 % bias at about 14 voxels per wavelength.

**`curl(u, h, nsp)`**
Curl of a 3-component field with `np.gradient`. Derivatives along missing or single-voxel axes are set to zero.

### Inversion

**`ahi(u, voxel, freq, rho=1000.0, sigma=0.0, use_curl=False, mask_frac=1e-3, node_window=9)`**
The main function.

| Argument | Meaning |
|---|---|
| `u` | Complex array `(nx, ny[, nz], ncomp)`. The last axis must be the component axis. |
| `voxel` | Voxel size in **metres**, scalar or one value per spatial axis |
| `freq` | Drive frequency in Hz |
| `rho` | Density, kg/m³ |
| `sigma` | Gaussian prefilter width in voxels (0 = none), applied to all spatial axes |
| `use_curl` | Apply the equation to curl(u) (needs 3 components) |
| `mask_frac` | A voxel is masked if Σ\|∇²u\|² is below `mask_frac` times its local maximum (wave nodes) |
| `node_window` | Size in voxels of the neighbourhood used for the local maximum |

Returns a dict:

| Key | Content | Unit |
|---|---|---|
| `G` | complex G* | Pa |
| `storage` | G′ = Re(G*) | Pa |
| `loss` | G″ = Im(G*) | Pa |
| `absG` | \|G*\| | Pa |
| `speed` | c = √(2\|G*\|² / (ρ(\|G*\|+G′))) | m/s |

Masked wave-node voxels and border voxels are NaN. Border width per axis is `min(1 + ceil(2σ), max(1, n/10))`, so thin axes lose only 1 voxel. Use `np.nanmean` or `np.nanmedian` on the maps.

### Testing and command line

**`synthetic_plane_wave(n=128, voxel=0.002, freq=60.0, rho=1000.0, G=3000+600j, snr=None, seed=0)`**
2D plane wave with known G*, optional complex Gaussian noise at the given SNR. Returns `(u, G_true)` with `u` shaped `(n, n, 1)`.

**`self_test()`**
Runs AHI on the synthetic wave for SNR ∈ {none, 100, 30, 10} and σ ∈ {0, 1.5} and prints the median G* and the relative error.

**`main()`**
Command-line interface (see below).

---

## 4. Command line

    python ahi_mre.py                                    # synthetic self-test
    python ahi_mre.py --file X.mat                       # list variables
    python ahi_mre.py --file X.mat --var NAME --freq 60 --voxel 0.002 [options]

| Option | Meaning |
|---|---|
| `--file` | Path to the `.mat` file |
| `--var` | Variable name (without it, only lists variables) |
| `--freq` | Drive frequency in Hz (required with `--var`) |
| `--voxel` | Voxel size in metres, one value or one per axis (required) |
| `--time-axis` | Time axis, only for real-valued data |
| `--rho` | Density (default 1000) |
| `--sigma` | Gaussian prefilter in voxels (default 0) |
| `--curl` | Use curl(u) |
| `--slice` | Slice index to plot for 3D data (default: middle) |

Outputs: `ahi_result.png` (G′, G″, speed) and `ahi_result.npz` (all maps).

**Limitation for this phantom:** the command line expects one field `(nx, ny[, nz], ncomp)`, but `u_ft` has an extra frequency axis. Call the functions from Python and loop over the last axis:

```python
import numpy as np
import ahi_mre as m

U = m.load_mat("four_target_phantom.mat")["u_ft"]      # (100, 80, 10, 3, 6)
k = 2                                                  # frequency index 0..5
r = m.ahi(U[..., k], voxel=h, freq=freqs[k], sigma=1.5)   # h and freqs: see section 6
print(np.nanmedian(r["storage"]))
```

---

## 5. Validation results (synthetic plane wave)

True G* = 3000 + 600j Pa, 60 Hz, 2 mm voxels (about 14 voxels per wavelength). Relative error of the median:

| SNR | σ = 0 | σ = 1.5 |
|---|---|---|
| noiseless | 1.6 % | 1.6 % |
| 100 | 44 % | 2.0 % |
| 30 | 83 % | 4.4 % |
| 10 | 95 % | 12 % |

The noiseless 1.6 % is the finite-difference stencil bias. The large errors without filtering show how strongly the second derivative amplifies noise.

---

## 6. The phantom `four_target_phantom.mat`

### What is in the file (verified)
- One variable: **`u_ft`**, shape **(100, 80, 10, 3, 6)**, complex128, no NaN or Inf.
- File: MATLAB v5, created 2018-05-30, about 22 MB.
- Because the values are complex, the data are the displacement after a temporal Fourier transform, so no `--time-axis` is needed.

### Axes

| Axis | Size | Meaning | Status |
|---|---|---|---|
| 1 | 100 | x (in-plane, horizontal in the plots) | label chosen by me; the targets lie in a row along it |
| 2 | 80 | y (in-plane, vertical in the plots) | label chosen by me |
| 3 | 10 | z (slices) | the field is almost identical across all 10 slices, so the data are effectively 2D |
| 4 | 3 | displacement components (u₁, u₂, u₃) | assumed order (x, y, z) |
| 5 | 6 | six drive frequencies | inferred, not confirmed |

### Observations from the data
- **The third component dominates:** mean |u| is about 7.7e-3 versus about 4.4e-4 and 5.2e-4 for the other two. This looks like an in-plane shear wave polarised through the plane.
- **Amplitude falls with the frequency index** (mean |u| from 5.8e-3 at index 0 to 1.1e-3 at index 5), as expected when the index is increasing frequency.
- **Stiffness scale falls with the index** in a dimensionless run (median G′ 29.9, 20.6, 15.3, 12.1, 9.5, 7.8 in units of ρω²h²). The square root of these ratios is about 1 : 1.2 : 1.4 : 1.6 : 1.8 : 2.0, which suggests evenly spaced frequencies (for example 50 to 100 Hz). This is only my inference.
- **Four circular targets** are visible in the middle slice, in one row along x (approximately at x = 15, 30, 48, 75 and y ≈ 40, read from the plots), decreasing in size from right to left. All are stiffer than the background in the storage modulus.
- **Artifacts seen in the AHI maps:** horizontal banding in the background (wave pattern), strong artifacts at the low-y edge, and a G″ map where each target has one positive and one negative half.
- **Sign convention looks right:** the median G″ is positive at every frequency, so no conjugation is needed.
- A very small fraction of values (0.27 %) are exactly zero.

### What is NOT in the file and must be found
1. The **six drive frequencies** (Hz).
2. The **voxel size** per axis (and units).
3. The **units of u** (the maximum amplitude is 0.04, possibly mm).
4. The **component order** of the third axis.
5. The **true stiffness** of the targets and the background, and the target positions and sizes, if the dataset documents them.
6. Whether the data are **simulated or measured**. The uniformity across z suggests a simulation, but this is a guess.

Until items 1 and 2 are known, results are only valid as relative contrasts. Voxel size enters the result as h², so a unit mistake (mm instead of m) changes G by a factor of 10⁶.

---

## 7. Practical tips

- Start with `sigma` around 1 to 2 for real data and compare with and without the curl.
- Since z is nearly uniform, you can average the 10 slices before inversion to reduce noise, or use one slice.
- Use `np.nanmedian` or `np.nanmean` over regions of interest; never over the whole array without excluding NaN.
- Define regions of interest for the targets and the background first, then compute bias, standard deviation and contrast-to-noise from the same masks for every setting.
- Possible experiments: error versus SNR, versus σ, versus voxels per wavelength (downsampling), and versus stencil width.
- Keep the script and the experiment settings in the group's shared repository so the other pairs can reproduce them.

---

## 8. Main references

- Oliphant et al., *Magn Reson Med* 2001 (algebraic inversion of the differential equation)
- Papazoglou et al., *Phys Med Biol* 2008 (AHI in MRE)
- Manduca et al., *Med Image Anal* 2001 (review of MRE inversion)
- Tardieu et al. (acquisition and reconstruction conditions, in silico)
- Mura et al., *Magn Reson Med* 2020 (finite-difference operator effects)
- Verma et al., arXiv 2604.02435 (benchmarks and direct inversion)

Check the exact details in the primary sources before citing them.