# Four-target FEM field preparation

`prepare_phantom.py` loads the complex array `u_ft` from `four_target_phantom.mat`, rearranges its axes and motion directions, and saves a common-format file. It does not unwrap, filter, crop, calculate derivatives, or run AHI or HetSI.

## Data and axis definitions

The MAT array has MATLAB axes `(y, x, z, motion direction, frequency)` and shape `(100, 80, 10, 3, 6)`. The direction order is `(y, x, z)`. The script converts it to `(frequency, x, y, z, component)` with component order `(x, y, z)`.

The simulation description states 1 mm isotropic voxel spacing, a Voigt viscoelastic model, background shear modulus 3 kPa, target shear modulus 10 kPa, and viscosity 1 Pa·s. These are simulation parameters, not a voxelwise reference map included in this MAT file. The displacement units are not declared.

The PDF reports a frequency axis of length 6 but lists only 50, 60, 70, and 80 Hz. Because those details conflict, the script leaves `frequencies_hz` empty, stores the four listed values separately as `frequencies_hz_listed_in_pdf`, and records the discrepancy. 

## Run

```bash
python -m pip install -r requirements.txt
python prepare_phantom.py \
  "/path/to/four_target_phantom.mat" \
  "results/four_target_preprocessed.npz"
```

The output `y_data` has shape `(6, 80, 100, 10, 3)`. It also contains axis labels, component labels, voxel spacing, the simulation material parameters, and the incomplete frequency information. Values are preserved except for axis reordering and conversion to complex64.

## Before inversion

Confirm all six frequency values and the displacement units. AHI needs correct frequency and spatial scales for its derivatives; HetSI needs the verified field and metadata in the order expected by its FEM adapter.

## Initial AHI preprocessing prototype

`prepare_ahi_phantom.py` reads `u_ft`, converts the MATLAB ordering `(y, x, z, direction[y, x, z], frequency)` to `(frequency index, x, y, z, component[x, y, z])`, and saves the complex field with the documented 1 mm spacing. The frequency axis is kept as indices because the description lists only four values for six entries; displacement units are marked as unspecified. This is preprocessing only: it does not run AHI.

```bash
python prepare_ahi_phantom.py \
  "/path/to/four_target_phantom.mat" \
  "results/four_target_ahi_prototype.npz"
```

The output is an initial prototype, not a fully validated AHI input. AHI can select one frequency entry at a time only after the complete frequency list and displacement units have been confirmed.