# stencil_comparison.ipynb

Notebook for comparing finite-difference stencil order and edge handling in the AHI method
(gradient estimation task, MRE inversion project). It runs several `(order, edge)` configurations
on the same data and compares them near the image borders and around a small target.

## Requirements

- Files in the same folder: `stencil_comparison.ipynb`, `ahi_mre_config.py`, `diff_highorder.py`
- Python packages: numpy, scipy, matplotlib, pandas, jupyter (h5py only if the .mat file is MATLAB v7.3)

## How to use

1. Open the notebook and run it once as is. With `DATA_FILE = None` it uses a synthetic demo, which checks the setup.
2. In the **Configuration** cell, set `DATA_FILE` to the phantom file and leave `VAR = None`. Run the load cell: it lists the
   variables in the file. Then set `VAR`, `FREQ_INDEX`, `FREQ` and `VOXEL` and run all cells.
3. Look at the maps, then set `TARGET_BOX` and `BG_BOX` (voxel coordinates `x0, x1, y0, y1`) to enable the small-object part.

## Configuration

| Setting | Meaning |
|---|---|
| `DATA_FILE`, `VAR` | Data file and variable name (`None` = synthetic demo) |
| `FREQ_INDEX`, `FREQ`, `VOXEL`, `RHO` | Frequency index and value (Hz), voxel size (m), density |
| `SIGMA`, `USE_CURL` | Gaussian prefilter width (voxels) and curl on/off, as in the AHI script |
| `NOISE_SNR` | `None` for clean data, or a number (e.g. 30) to add complex noise to the input |
| `CONFIGS` | List of `(order, edge)` pairs to compare. `(2, "nearest")` is the original AHI behaviour |
| `REF` | Reference configuration, run on clean data, used for error if no ground truth is given |
| `TRUE_STORAGE` | Optional true G' (scalar or array shaped like the maps). Takes priority over `REF` |
| `SLICE` | z slice shown for 3D data (`None` = middle) |
| `TARGET_BOX`, `BG_BOX` | Optional boxes for the small-object analysis |

`order` is the stencil accuracy order (2, 4, 6). `edge` is `nearest` (original padding, order 2 only), `shifted`
or `shrink` (see `README_diff_highorder.md`).

## Output

1. **Maps:** G' for each configuration, same colour scale.
2. **Edge behaviour:** median relative error of G' versus distance to the x/y border, and versus z slice for 3D data.
3. **Small object:** line profile through the target and the target/background means.
4. **Summary table:** error over all voxels, near the border (3 voxels or less), in the interior (8 voxels or more), and
   for the target: mean G' and recovered contrast (100 % = target contrast fully preserved).

Border masking is switched off in the notebook so that the edge voxels can be inspected.

## Suggested use for the task

1. Clean data: compare orders 2, 4, 6 with `shifted` and `shrink`.
2. Add noise (`NOISE_SNR`) together with `SIGMA` filtering and repeat. Higher orders amplify noise more.
3. Check the small target: contrast recovered versus stencil width.
4. Save the summary table for each case as input for the method comparison.

## Caveats

- Without `TRUE_STORAGE`, error is measured against a clean high-order run, which has its own edge errors.
- Without a filter, noisy data gives very large errors for every configuration (about 80 to 95 % at SNR 30 in the demo).
- The phantom is thin in z (10 slices), so the largest usable order is limited on that axis; the code lowers the order
  there and prints a warning.
- Tested only on the synthetic demo (homogeneous medium), not yet on the phantom.

## Running HetSI as well (`hetsi_config_run.py`)

`hetsi_config_run.py` is a copy of `train_boxfem_pcc_inversion.py` where only the derivative stage is replaced by
`diff_highorder.py`. HetSI itself is not modified. Run it in the hetsi environment, with `diff_highorder.py` in the same folder.

| Setting | Values | Meaning |
|---|---|---|
| `--order` | 2 (default), 4, 6 ... | Stencil order for the gradient, strain, Laplacian and grad(div). Reduced automatically if the thinnest axis is too short. |
| `--edge` | `original` (default), `shifted`, `shrink` | `original` = unmodified `hsi.diff.fd` (order 2 only) |
| `--laplacian` | `double` (default), `direct` | `double` differentiates twice, as the original. `direct` needs `shifted` or `shrink`. |
| `--epochs` | 500 | Training epochs |

```
python hetsi_config_run.py                                              # baseline (original settings)
python hetsi_config_run.py --order 4 --edge shifted --laplacian direct  # one configuration
```

Results go to `../results/order<N>_<edge>_<laplacian>/` (set by `OUT_ROOT`), and the stencil settings are stored with them.
The data and output paths at the top of the file are the ones from the original script. Change them if they differ on your machine.

The notebook contains the same HetSI code itself (section 5), so `hetsi_config_run.py` is only needed if you want to
run HetSI from the command line. In the notebook, set `RUN_HETSI = True` and fill in the HetSI settings in the
Configuration cell: `HETSI_PATH` (top-level hetsi folder), `HETSI_DATA_DIR`, `HETSI_OUT_ROOT`, `HETSI_FREQS`,
`HETSI_SPACING`, `HETSI_EPOCHS` and the list `HETSI_CONFIGS` of `(order, edge, laplacian)` tuples. Run it in the hetsi
environment. Start with one or two configurations and a small `HETSI_EPOCHS`, since each configuration trains a network.

Checked without HetSI installed: with `original`/order 2 the derivative stage is identical to the original script, and the
direct Laplacian converges with order on a plane-wave test. The training itself has not been run.

Not done yet: converting HetSI's prediction into G' maps so that AHI and HetSI can be compared on the same plots.
This depends on the shape of the prediction output (printed at the end of section 5).
