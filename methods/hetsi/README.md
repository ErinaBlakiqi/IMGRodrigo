# HetSI code

Documentation for the HetSI runs on the dataset `four_target_phantom.mat`: `train_boxfem_pcc.py` (discovery mode), `train_boxfem_pcc_inversion.py` (inversion mode) and `analyze_boxfem_pcc.py` (term shares, sparsity and stiffness maps).

---

## 1. The method in one paragraph

HetSI (heterogeneous system identification) asks which physical law explains the measured waves, voxel by voxel. It fits the time-harmonic wave equation

    −ω² u = Σₖ cₖ(x) · Θₖ(u)

where each Θₖ is a candidate term built from the displacement u (first derivatives, curl, divergence, a constant, a heterogeneous shear term and a heterogeneous compression term), and each coefficient cₖ(x) varies in space. The coefficient maps are produced by a small neural network (random Fourier features + MLP) and fitted to the data with an L1 sparsity penalty, which pushes unneeded terms towards zero.

- **Discovery mode:** all 8 terms are allowed. If one term (shear) explains the motion, the data follows a simple physical law.
- **Inversion mode:** only the physics terms are kept (shear `hlapl` and compression `hgdiv`). The shear coefficient is then HetSI's estimate of G\*/ρ, so G′ = ρ·Re(c) and G″ = ρ·Im(c). A Kelvin-Voigt frequency model (G\* = a + iωb) links the six frequencies.

| Term | What it is | Meaning |
|---|---|---|
| `dx`, `dy`, `dz` | First derivative of u along x, y and z | Picks up gradients, edges and errors |
| `curl` | Rotation of the motion | Related to shear motion |
| `div` | Volume change, ∇·u | Compression |
| `bias` | A constant 1 | Catches anything that is not a wave |
| `hlapl` | Heterogeneous shear term, ∇·(G∇u) | The shear-wave physics |
| `hgdiv` | Heterogeneous compression term, ∇(λ∇·u) | Compression waves |

Sparsity is scored per voxel with the MGC (0 to 1): high means few terms are needed, low means many.

HetSI itself is public: https://github.com/hampusmo/hetsi (MIT licence). The scripts here are based on its example `scripts/train_boxfem.py`.

---

## 2. Files

| File | Content |
|---|---|
| `train_boxfem_pcc.py` | Discovery run: all 8 terms, 500 epochs, L1 = 0.1. Output: `hetsi/outputs/boxfem_pcc/` |
| `train_boxfem_pcc_inversion.py` | Inversion run: `zeros` + `iwhlapl` + `iwhgdiv`, Kelvin-Voigt over 6 frequencies, no band-pass filter. Output: `hetsi/outputs/boxfem_pcc_inversion/` |
| `analyze_boxfem_pcc.py` | Reads either run: loss, term shares, MGC, maps; for the inversion run, G′ and G″ maps per frequency |
| `../../results/figures/hetsi_discovery.png` | Discovery result (shear coefficient, MGC, shear share) |
| `../../results/figures/hetsi_inversion.png` | Inversion result (G′ and G″ per frequency, slice z = 5) |
| `../../results/files/hetsi/*_config.json` | The settings each run used, as saved by HetSI |
| `../../documents/HetSI_four_target_phantom_slides.pdf` | Slides with these results |

The trained models (`.pth` files, about 160 MB) are not in the repository; rerun the scripts to recreate them.

Requirements: the HetSI environment (`environment.yml` in the HetSI repository: PyTorch, numpy, scipy, matplotlib). A GPU helps but is not needed; the runs took about 20 to 30 minutes each on a laptop.

---

## 3. Functions in the scripts

**`train_boxfem_pcc.py`** and **`train_boxfem_pcc_inversion.py`** are scripts, not libraries. They:
1. load the phantom with `hsi.data.loadBioqicFEM(fpath)`;
2. set the frequencies to `[50, 60, 70, 80, 90, 100]` Hz;
3. build the term library and the target −ω²u;
4. train the coefficient network (Adam, lr 1e-3, exponential decay 0.99);
5. save everything with `hsi.utils.save_results` (`pred.pth` holds the coefficient maps).

**`analyze_boxfem_pcc.py`**
- `load(p)`: loads a saved tensor as a numpy array.
- Term shares: the average share of the prediction carried by each term.
- MGC: the Gini coefficient of the term contributions per voxel.
- Inversion: converts the Kelvin-Voigt coefficients (a + ib) to G′ = ρa and G″ = ρωb per frequency.

---

## 4. Command line

1. Clone HetSI next to this repository and create its environment:

       git clone https://github.com/hampusmo/hetsi
       conda env create -f hetsi/environment.yml

2. Copy the two `train_*.py` scripts into `hetsi/scripts/`, and set `fpath` at the top of each to the folder that holds `four_target_phantom.mat` (in this repository: `data/raw`).

3. Train (run from `hetsi/scripts`):

       python train_boxfem_pcc.py              # discovery, ~20 min on a laptop
       python train_boxfem_pcc_inversion.py    # inversion, ~30 min on a laptop

4. Analyse (run from the folder that contains the `hetsi` clone):

       python analyze_boxfem_pcc.py                 # discovery  -> boxfem_pcc_results.png
       python analyze_boxfem_pcc.py --inversion     # inversion  -> boxfem_pcc_inversion.png

   Options: `--rho` (density, default 1000 kg/m³), `--freqs` (default 50 60 70 80 90 100).

Run one training at a time: two at once can run out of memory.

---

## 5. Results on the phantom

**Discovery mode:** the data is almost pure shear physics. The shear term carries **86 %** of the fit (bias 8.8 %, dy 4 %, the rest below 1 %), and the sparsity is **MGC 0.963**. All four targets are visible in the shear-coefficient map, with a target-to-background contrast of about 3 to 4×.

**Inversion mode** (ρ = 1000 kg/m³):

| | Truth | HetSI inversion |
|---|---|---|
| Background G′ | 3 kPa | ~2.5 kPa (median) |
| Targets G′ | 10 kPa | ~3.3 kPa (highest values) |
| Contrast target / background | 3.3× | ~1.3× |
| G″ | ωη with η = 1 Pa·s: 0.31 kPa at 50 Hz to 0.63 kPa at 100 Hz | roughly 0.1 to 0.8 kPa, rising with frequency |

- Inversion **locates all four targets** at every frequency and gets the background roughly right, but **strongly underestimates the targets**.
- Discovery's shear map gets the contrast closer to the truth (3 to 4×), although it gives no kPa values.
- With the Kelvin-Voigt model G′ is the same at all frequencies, so the six G′ maps are identical.
- G″ is of the right order and rises with frequency, as the Voigt model of the phantom predicts. This has not yet been compared voxel by voxel.
- The smallest target is barely visible: every method blurs it, so compare per target.

---

## 6. The phantom `four_target_phantom.mat`

From `documents/Description FEM box simulation-5.pdf`:
- A simulated viscoelastic box with four targets of decreasing size (provided by the Clinical Research Imaging Centre, University of Edinburgh; cite Barnhill et al. 2017).
- Background shear modulus **3 kPa**, targets **10 kPa**, all with viscosity **1 Pa·s** (Voigt model).
- Waves driven by a traction force on the top xz plane, with displacement mainly in z.
- 1 mm isotropic voxels, array 100 × 80 × 10 × 3 directions × 6 frequencies.

Open point: the description lists the frequencies as "[50, 60, 70, 80] Hz" but the frequency axis has 6 entries. These runs assume 50 to 100 Hz in steps of 10, as in HetSI's own loader. If the frequencies differ, the kPa values change (G ∝ ω²), so this should be confirmed.
