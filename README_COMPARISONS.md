# Comparing AHI and HetSI on the four-target phantom

This repository compares shear stiffness estimates from Algebraic Helmholtz Inversion (AHI) and heterogeneous system identification (HetSI) on the same simulated phantom. The known storage modulus G′ is **3 kPa in the background** and **10 kPa in each of four cylindrical targets**. The analyses ask how accurately each method recovers G′ and how smoothing and curl affect target visibility.

## Which results answer which question?

| Question | What is compared | Where to look |
| --- | --- | --- |
| How close is each method to the known G′? | Two AHI settings, each at six frequency indices, plus one Kelvin–Voigt HetSI inversion and one HetSI discovery fit. Each HetSI fit uses all six fields together. The discovery value is the coefficient of the shear term in a model that also fits other terms. | [Volumetric stiffness summary](results/files/box_comparison_6dec/summary.csv) · [Run settings](results/files/box_comparison_6dec/settings.json) |
| How do smoothing and curl affect AHI coverage and contrast? | At each of six indices, the script tests all four combinations of Gaussian smoothing (σ = 0 or 1.5 voxels) and curl (off or on). The plain setting and σ = 1.5 with curl on also appear in the stiffness summary. | [Volumetric AHI comparison](results/files/ahi_comparison.csv) |
| How visible is each target in the central slice? | The notebook evaluates the same four AHI settings at `z = 5`, using the corresponding slice of each shared region. | [Slice measurements](results/files/ahi_visibility_z5.csv) · [Visibility plot](results/figures/ahi_visibility_z5.png) · [Region outlines](results/figures/ahi_regions_z5.png) |

## Reading the two region overlays at z = 5

The notebook draws two overlays on the same G′ map (field index 0, assumed 50 Hz, σ = 1.5 voxels, curl off). The shared overlay shows the voxel masks used for all CSV measurements, including the slice visibility CSV. The original notebook overlay shows the approximate circles used in earlier figures. The labels identify the same four physical targets in reverse order, and the two sets of outlines cover different voxels. [Shared mask overlay](results/figures/ahi_regions_z5.png) · [Original notebook circles](results/figures/ahi_notebook_circles_z5.png)

| Target | Label in the CSVs and shared overlay | Label in the original overlay | Original circle centre (x, y) | Original radius (voxels) |
| --- | --- | --- | --- | ---: |
| Largest | T1 | T4 | (40, 75) | 7 |
| Second largest | T2 | T3 | (40, 48) | 5 |
| Third largest | T3 | T2 | (40, 30) | 4 |
| Smallest | T4 | T1 | (40, 15) | 3 |

The shared overlay zooms in on the largest target and marks the maximum G′ inside its mask. The original overlay zooms in on the smallest target and marks the maximum in a 13 × 13 voxel window around its circle centre. Its coral background outline excludes a 10-voxel image border and a three-voxel margin around each circle.

## How the code makes the comparison

1. **Load the displacement fields.** The [preprocessing script](preprocessing/prepare_ahi_phantom.py) reorders the MATLAB data into six complex vector fields with axes `(x, y, z, component)`. Each field has 80 × 100 × 10 voxels at 1 mm spacing. The prepared input is included in the repository.
2. **Select the measurement voxels.** The [comparison script](methods/ahi/compare_configurations.py) reads `labels` and `valid` from the [shared map archive](results/files/box_comparison_6dec/box_Gprime_maps.npz). A region consists of voxels with its label inside the valid mask. Label 0 is background. Labels 1–4 are T1–T4, ordered from largest to smallest (radii 10, 5, 3 and 2 voxels). Volumetric statistics pool all eligible voxels across `z = 1…8`, excluding a two-voxel border in x and y.
3. **Run AHI for each setting.** The [AHI implementation](methods/ahi/ahi_mre.py) applies the selected smoothing, optionally takes the curl of the displacement field, then estimates the complex shear modulus G* from the field and its spatial Laplacian. Unrecovered voxels are stored as NaN. The comparison script saves 24 complex maps and writes one row per map and region, for 120 rows.
4. **Interpret the frequency scale.** The script computes its maps at a **1 Hz reference**. For a field with drive frequency `f` in Hz, its storage modulus in kPa is `real(G_at_1Hz) * f**2 / 1000`. Coverage, CNR and median ratio are independent of this scale factor. The shared stiffness summary uses assumed frequencies of 50, 60, 70, 80, 90 and 100 Hz. The phantom documentation lists four frequencies for six fields, so the absolute kPa comparison depends on that assumption.

## Reading the numbers

The shared stiffness summary reports the median and mean G′ in kPa, quartiles, signed percentage error of the median, and the fraction of missing voxels. In the volumetric AHI comparison, `region_voxels` counts all eligible voxels in a region. `valid_voxels` counts those with a finite AHI estimate, and `valid_percent` is the percentage recovered.

Both visibility metrics use G′. The **median ratio** divides the target median by the background median. The expected ratio is 10/3, and a value below 1 means the target appears softer than the background. **CNR** divides the absolute difference between those medians by the background standard deviation. Read it alongside the ratio and coverage. For example, plain AHI at index 0 gives T4 a CNR of 1.63 and a ratio of 0.087, with 52 of 104 voxels recovered. The apparent contrast points in the opposite direction from the phantom's known stiffness.

## Reproduce the AHI analysis

Run these commands from the repository root in your Python environment. The script reads the [prepared displacement fields](data/processed/phantom_ahi_ready.npz) and the [shared maps and masks](results/files/box_comparison_6dec/box_Gprime_maps.npz). Both inputs are included.

```bash
python -m pip install numpy scipy matplotlib jupyterlab
python methods/ahi/compare_configurations.py
jupyter lab notebooks/testing.ipynb
```

The script writes `results/files/ahi_comparison_reference_1hz.npz` and `results/files/ahi_comparison.csv`. Run the [notebook](notebooks/testing.ipynb) from top to bottom to regenerate the slice CSV and figures. It also reports volumetric moduli at the assumed frequencies and explores additional smoothing widths for the selected field. The AHI–HetSI stiffness summary is included as a precomputed result. Training and analysis instructions for the two HetSI fits are in the [HetSI README](methods/hetsi/README.md).
