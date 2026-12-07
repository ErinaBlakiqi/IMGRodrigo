# AHI and HetSI on the four-target phantom

The comparison measures how accurately each method estimates the storage modulus G′ and how clearly each target stands out from the background. The phantom has a **3 kPa background** and **four 10 kPa targets**, labelled T1 (largest) through T4 (smallest). All measurements use the shared region masks. The original notebook overlay labels the targets in reverse order.

## Stiffness accuracy across the volume

AHI reconstructs each of six fields using all four combinations of Gaussian smoothing (σ = 0 or 1.5 voxels) and curl (off or on). Each of the 24 reconstructions is paired with the same Kelvin–Voigt HetSI inversion fitted to all six fields. The kPa values assume frequencies of 50–100 Hz in 10 Hz steps, pending confirmation.

`results/files/stiffness_accuracy.md` reports MSE (kPa²), RMSE (kPa), signed median error (%) and quartiles for each region across slices 1–8. Each pair is scored on voxels where **both** methods return a finite estimate. Coverage is reported separately for each method as a percentage of all eligible voxels.

## Target visibility

The **median ratio** divides target G′ by background G′ using their regional medians. The expected ratio is 10/3. **CNR** divides the absolute difference between those medians by the background standard deviation. A ratio below 1 means the target appears softer than the background, even when CNR is high.

- `results/files/ahi_comparison.csv` reports volumetric coverage, median ratio and CNR for all 24 AHI reconstructions.
- `results/figures/target_visibility_z5.png` compares the six AHI fields without smoothing or curl against HetSI inversion and discovery on slice 5. Each HetSI fit contributes one point per target. The discovery point describes contrast in the fitted shear coefficient.

## Reproduce the results

Run from the repository root with NumPy, SciPy and Matplotlib installed. The visibility script uses the included `ahi_visibility_z5.csv`. To regenerate that input, run `notebooks/testing.ipynb` after the first command.

```bash
python methods/ahi/compare_configurations.py
python methods/ahi/stiffness_accuracy.py
python methods/hetsi/compare_visibility.py
```
