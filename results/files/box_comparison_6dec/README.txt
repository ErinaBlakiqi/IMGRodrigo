Four-target BIOQIC FEM box - G' maps for comparison (pccrodrigo, 2026-12-06)

box_Gprime_maps.npz  (np.load(...)); grid (x=80, y=100, z=10), 1 mm, kPa
  labels                       (80,100,10) int  0 = background, 1..4 = targets (1 largest, r=10 vox ... 4 smallest, r=2 vox)
  valid                        (80,100,10) bool voxels used for statistics (border + top/bottom slice dropped)
  gt_Gp_kPa / gt_Gpp_kPa       ground truth (3 / 10 kPa; G'' = 2 pi f x 1 Pa s, shape (6,80,100,10))
  freqs_Hz                     [50 60 70 80 90 100] - assumed per AHI index i (see settings.json 'frequencies')
  ahi_plain_Gp_kPa             (6,80,100,10) AHI per frequency, no smoothing, no curl   <- recommended AHI baseline
  ahi_soundharya_Gp_kPa        (6,80,100,10) AHI per frequency, sigma 1.5, curl (her saved setting; index 0 = her file)
  hetsi_inversion_KV_Gp_kPa    (80,100,10)   HetSI inversion: the single G' map fitted across all 6 frequencies (Kelvin-Voigt)
  hetsi_discovery_shear_Gp_kPa (80,100,10)   HetSI discovery: shear-term coefficient, one G* per voxel for all 6 frequencies
  *_Gpp_kPa                    matching loss moduli
  NaN = voxels AHI masks out at wave nodes (her default); count them as 'not recovered'.

Targets (centre x, y in voxels, radius): T1 (39.8, 73.6) r10, T2 (39.8, 49.6) r5, T3 (39.8, 31.8) r3, T4 (39.8, 18.6) r2
