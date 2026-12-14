# diff_highorder.py

Finite differences with configurable stencil size and edge handling, for the gradient-estimation
part of the MRE inversion project (Person 4). It is a drop-in extension of `hsi.diff.fd`:
same inputs, same output layout, so the HetSI code does not need to be modified.

## Why it exists

`hsi.diff.fd` wraps `np.gradient`, which only offers a 3-point central difference in the interior
(second-order accurate). This module lets you use larger stencils (4th, 6th order ...) and choose
how the boundaries are treated, so their effect on accuracy, edges and small objects can be tested.

## Functions

| Function | What it does |
|---|---|
| `fd(data, spacing, axes, order=2, edge="shifted", deriv=1)` | Derivative along each axis in `axes`, stacked on a new last axis (like `hsi.diff.fd`). |
| `lapl_direct(data, spacing, axes, order=2, edge="shifted")` | Laplacian as the sum of direct second derivatives, in one step. |
| `_diff_axis`, `_weights` | Internal helpers (apply the stencil along one axis; compute the stencil weights). |

`spacing` is indexed by axis number, as in the training script (`y_spacing`, in metres).
`axes` are the spatial axes, `(1, 2, 3)` for the phantom data.

## Settings

- **`order`**: accuracy order of the interior stencil (2, 4, 6, 8). The stencil has `2*(order//2)+1` points.
  `order=2` reproduces `np.gradient`'s interior result.
- **`edge`**: what happens where a full stencil does not fit.
  - `"shifted"`: keep the same number of points and slide the window inward (one-sided stencil, same formal order).
  - `"shrink"`: use the widest central stencil that fits; at the outermost voxel use a 2-point one-sided difference.
- **`deriv`**: 1 for the gradient, 2 for a direct second derivative.

## How it works

1. A derivative is a weighted sum of neighbouring values.
2. Each neighbour is expanded with a Taylor series. Grouping terms by derivative gives one condition per
   derivative: the weights must give the right answer for 1, x, x², ... (sum of w·sᵏ is 0 for every k except
   k = deriv, where it equals deriv!/hᵈᵉʳᶦᵛ). Here s are the neighbour offsets in voxels.
3. `_weights` solves this small linear system for the weights (Vandermonde matrix).
4. `_diff_axis` picks the neighbours for each voxel (this is where `edge` matters) and applies the weights.
5. More points means more Taylor terms cancelled, so a smaller truncation error (h², h⁴, h⁶ ...).

## Usage

```python
import diff_highorder as dh

ydx = dh.fd(y_filtered, y_spacing, axes=(1, 2, 3), order=4, edge="shifted")
lapl = dh.lapl_direct(y_filtered, y_spacing, (1, 2, 3), order=4)   # replaces diff_to_lapl(yddx)
```

`diff_to_curl`, `diff_to_div` and `diff_to_st` from `hsi.diff` only combine components, so they
can still be used on the output of `fd`.

## Check on a known case

Plane wave, 10 points per wavelength, 10 slices in z. Relative Laplacian error:

| Case | Interior | Outermost voxel |
|---|---|---|
| order 2 | 3.2e-2 | 6.1e-1 |
| order 4, shifted | 1.7e-3 | 1.9e-1 |
| order 6, shifted | 1.0e-4 | 6.2e-2 |
| order 4 or 6, shrink | 1.7e-3 / 1.0e-4 | 6.1e-1 |
| double `fd`, order 2 (original method) | 1.2e-1 | not measured |

## Things to keep in mind

- The phantom is only 10 slices thick in z. A stencil of order n needs n+1 points, so order 8 cannot run
  along z, and order 6 leaves little interior. Consider a lower order on z.
- Differentiating twice (the original Laplacian) widens the contaminated border to about twice the stencil
  half-width. The direct Laplacian avoids that.
- Larger stencils amplify noise more (roughly by the sum of the squared weights). The clean FEM data hides this,
  so repeat key tests with noise added.
- Shifted edge stencils have large weights and amplify noise more at the boundary.
- The plane-wave check uses smooth data. Stiffness boundaries between targets and background are not covered by it.
- Speed: written for clarity (a Python loop over voxels along each axis), fine for the phantom size.

## Running the configurations with the AHI method (`ahi_mre_config.py`)

`ahi_mre_config.py` is a copy of `ahi_mre.py` where the Laplacian comes from `diff_highorder.py`.
Put both files (and `ahi_mre_config.py`'s inputs) in the same folder. Nothing in HetSI is modified.

### What you select

| Option | Values | Meaning |
|---|---|---|
| `--order` | 2 (default), 4, 6 ... | Stencil accuracy order (3, 5, 7 ... points), for the Laplacian and for the curl |
| `--edge` | `nearest` (default), `shifted`, `shrink` | Boundary handling. `nearest` is the original edge-replicate padding and only works with `--order 2`. |
| `--no-mask-border` | flag | Keep the border voxels (the original sets them to NaN). Use this to study edge errors. |

The existing options (`--sigma`, `--curl`, `--freq`, `--voxel`, `--freq-index` ...) work as before.
With the defaults the result is identical to the original `ahi_mre.py`.

### Examples

```
python ahi_mre_config.py                                   # self-test, original settings
python ahi_mre_config.py --file four_target_phantom.mat    # list variables in the file
python ahi_mre_config.py --file four_target_phantom.mat --var <name> --freq 60 --voxel 0.001 \
        --freq-index 1 --order 4 --edge shifted
python ahi_mre_config.py --file four_target_phantom.mat --var <name> --freq 60 --voxel 0.001 \
        --freq-index 1 --order 6 --edge shrink --no-mask-border
```

Each run saves `ahi_result_order<N>_<edge>[_nomask].png` and `.npz`, so runs with different
settings do not overwrite each other.

### Suggested sweep for the task

1. Baseline: `--order 2 --edge nearest`.
2. Same data with `--order 2/4/6` and `--edge shifted`, then `shrink`.
3. Repeat with `--no-mask-border` and compare the maps near the image edges and around the small targets.
4. Repeat with noise added (Person 2's settings) and with `--sigma` filtering.

### Notes

- If an axis is too short for the requested order (for example z with 10 slices), the largest order that fits is used
  on that axis and a warning is printed.
- The border mask grows with the stencil half-width (`order // 2`), plus the Gaussian reach and the curl term if used.
- With `--curl`, the curl derivatives use the same `--order` and `--edge` as the Laplacian. With the defaults they are
  the original `np.gradient`. The border mask then adds the stencil half-width a second time for the curl.
- The built-in 1D inclusion test uses a 3-point solver, so it favours `--order 2` ("inverse crime"). Higher orders
  look slightly worse there (about 0.1 %), which says nothing about real data. Judge them on the phantom with known targets.

## Using it with HetSI (`hetsi_config_run.py`)

`hetsi_config_run.py` runs the HetSI inversion with the same `order`/`edge` settings, without modifying HetSI.
See `README_stencil_comparison.md` for the options.
