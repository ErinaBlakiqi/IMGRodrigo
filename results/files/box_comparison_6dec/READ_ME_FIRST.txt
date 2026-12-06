FOUR-TARGET BOX: G' MAPS FOR THE AHI vs HetSI COMPARISON   (Shak, 6 Dec 2026)
================================================================================

Everything for the four-target box comparison is in this folder. It's all on ONE grid:
80 x 100 x 10 voxels (x, y, z), 1 mm, 0-based indices. All values are in kPa.

FILES
  box_Gprime_maps.npz   all the maps (load with numpy.load)
  settings.json         every setting of every run, units, mask definition, frequency status
  summary.csv           median / IQR / % error / NaN fraction, per method and per target
  README.txt            what each array in the .npz is
  overview.png          quick look at slice z = 5

WHAT'S IN box_Gprime_maps.npz
  - AHI G' at all 6 frequency indices, in two versions:
      ahi_plain_Gp_kPa        no smoothing, no curl  (recommended AHI baseline)
      ahi_soundharya_Gp_kPa   sigma 1.5 + curl (Soundharya's setting; index 0 = her saved result)
  - hetsi_inversion_KV_Gp_kPa
      HetSI inversion: the single Kelvin-Voigt G' map fitted across all 6 frequencies
  - hetsi_discovery_shear_Gp_kPa
      HetSI discovery: the shear-term map, also one map for all 6 frequencies (extra, in case useful)
  - labels: ground-truth label map. 0 = background, 1-4 = targets, largest to smallest.
      Centres (x, y) and radii, in voxels:
        T1 (39.8, 73.6) r10
        T2 (39.8, 49.6) r5
        T3 (39.8, 31.8) r3
        T4 (39.8, 18.6) r2
      Cylinders through all 10 slices.
  - gt_Gp_kPa: truth (background 3 kPa, targets 10 kPa, from the BIOQIC description PDF)
  - valid: the voxels used for the statistics (2-voxel border and the top/bottom slice dropped)
  - NaN in the AHI maps = voxels AHI masks out at wave nodes. Count them as "not recovered".

FREQUENCIES: NOT CONFIRMED
  The BIOQIC description lists only 50/60/70/80 Hz for 6 frequency slots.
  We use 50-100 Hz in 10 Hz steps (index i = 50 + 10*i Hz). That's the same as the HetSI box
  script, and the background wavelength in the data fits it. Still worth confirming with Hampus.
  If the true frequencies differ, AHI values scale with (f_true / f_assumed)^2.
  Details in settings.json.

REPRODUCIBILITY
  We reran Soundharya's pipeline from scratch:
  - AHI matches her saved result exactly (0.0 Pa difference).
  - HetSI discovery and inversion come out very close to hers. They differ only slightly
    because her scripts set no random seed:
      discovery: shear 86.1 %, MGC 0.963
      inversion: background 2.54 kPa, top values 3.33 kPa
  So the numbers are reproducible.
