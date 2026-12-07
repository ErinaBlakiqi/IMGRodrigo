# Shared preprocessing for the four-target FEM phantom

This document describes `preprocessing_shared.py`. The script prepares one common complex displacement field for both AHI and HetSI. It retains all six frequencies in its output so HetSI can use them together. AHI selects one frequency later, when the inversion script is run.

## Input data

The input MATLAB file must contain the complex frequency-domain variable `u_ft` with shape `(100, 80, 10, 3, 6)`. The expected input axes are:

```text
(y, x, z, motion_direction, frequency)
```

The script transposes the field and reorders the three motion components. Its output axes are:

```text
(frequency, x, y, z, component)
```

The expected output shape is `(6, 80, 100, 10, 3)`. Frequencies are labelled as 50, 60, 70, 80, 90, and 100 Hz. The component order in the output is `(x, y, z)`.


## Run preprocessing

From the folder containing `preprocessing_shared.py` and `four_target_phantom.mat`, create an unmodified baseline with:

```bash
python preprocessing_shared.py four_target_phantom.mat shared_none.npz \
  --offset-strategy none \
  --filter none \
  --noise-mode none
```

For example, to subtract a first-degree polynomial background and apply Gaussian smoothing with sigma 1 voxel:

```bash
python preprocessing_shared.py four_target_phantom.mat shared_polynomial_sigma_1.npz \
  --offset-strategy polynomial \
  --polynomial-degree 1 \
  --filter gaussian \
  --gaussian-sigma-vox 1 \
  --noise-mode none
```

The output is a compressed `.npz` file containing:

- `y_data`: the preprocessed complex field, stored as `complex64`.
- `metadata_json`: one JSON string containing axis labels, frequencies, voxel spacing, option values, and preprocessing diagnostics.

The script does not crop, pad, or resample the spatial array, so all preprocessing conditions retain the same shape.

## Options

| Option | Default | Meaning |
|---|---:|---|
| `--offset-strategy` | `none` | `none` leaves the field unchanged; `mean` subtracts the spatial complex mean separately at each frequency and component; `polynomial` fits and subtracts a spatial polynomial separately for each frequency and component. |
| `--polynomial-degree` | `1` | Polynomial order used only with `polynomial`. Degree 1 models a constant plus linear spatial trends; degree 2 also includes quadratic terms. |
| `--phase-offset-rad` | unset | Applies the supplied global phase rotation in radians. It does not estimate an unknown phase offset and does not unwrap phase. |
| `--noise-mode` | `none` | `none` adds no noise; `snr` sets complex noise by the requested SNR in dB; `percent` sets noise RMS as a percentage of field RMS. |
| `--noise-level` | unset | Numeric SNR in dB or percentage, depending on `--noise-mode`; required when noise is enabled. |
| `--noise-seed` | `0` | Seed for reproducible random noise. Keep it fixed across methods and conditions when comparing results. |
| `--filter` | `none` | Selects `none` or `gaussian`. No median or directional/band-pass filter is implemented. |
| `--gaussian-sigma-vox` | `0` | Gaussian standard deviation in voxels. It must be positive with `--filter gaussian` and zero with `--filter none`. Smoothing is applied spatially, separately to real and imaginary parts; it does not mix frequencies or components. |
| `--spacing-mm-xyz` | `1 1 1` | Voxel spacing along x, y, and z in millimetres. It is recorded in metadata and does not change the array. |


## Use the output with each method

### HetSI

Give HetSI the shared `.npz` output containing all six frequencies in `y_data`. HetSI's adapter or training script must load `y_data` and its metadata; it should not select a single frequency during shared preprocessing.

### AHI

Pass the same `.npz` file to AHI and select the frequency in the AHI command. For example, if the frequency ordering is the one listed above, 50 Hz is index 0:

```bash
python IMGRodrigo/methods/ahi/ahi_mre.py \
  --file "/path/to/shared_none.npz" \
  --var y_data \
  --freq 50 \
  --freq-index 0 \
  --voxel 0.001 \
  --slice 5
```

Use the voxel spacing recorded for the phantom, converted to metres for AHI. For 1 mm spacing, `--voxel 0.001` is the corresponding value. The frequency and index must match: 50 Hz → 0, 60 Hz → 1, 70 Hz → 2, 80 Hz → 3, 90 Hz → 4, and 100 Hz → 5.

## Interpretation and comparison

This script performs preprocessing only. It does not calculate modulus or shear-wave-speed maps. It also does not perform phase unwrapping, displacement calibration, unit conversion, or amplitude normalization; values retain the units and calibration supplied by `u_ft`.

For a controlled comparison, change one preprocessing option at a time and feed the exact same saved output to both methods for each condition. Keep frequency selection, noise seed, voxel spacing, and all other settings fixed. A Gaussian sweep can compare no filter with sigma values such as 0.5, 1, 2, and 3 voxels. Stronger smoothing can reduce fine spatial variation but can also blur target boundaries and small inclusions.

The metadata fields `mean_offset_rms_before` and `offset_rms_removed` describe the field before and during offset removal. They do not, on their own, establish whether a given offset strategy improves an inversion result.