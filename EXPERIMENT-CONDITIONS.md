# Experiment Conditions — Project 1

## Stack
Air / SiO2 (variable) / SiN (50 nm fixed) / Si substrate
Public approximate n,k dispersion, simulated data only, no confidential information.

## DOE conditions
- SiO2 nominal thickness: 100 nm
- DOE range: ±15% = 85–115 nm
- DOE levels: 31 levels, 1 nm step
- SiN thickness: 50 nm fixed
- Blind test: 40 unseen thicknesses uniformly in 85–115 nm, Gaussian noise sigma 0, 0.002, 0.005, 0.010
- Extrapolation test: 75, 80, 120, 125 nm (outside DOE)

## Optical conditions
- Wavelength range: 250–800 nm, 220 points
- Reflectance channel: normal incidence transfer-matrix (planar RCWA limit)
- Mueller matrix channel: incident angle 70 degrees (ellipsometry geometry)
- Mueller normalization: normalized by m11, so m11 = 1
- Reported channels: m12, m33, m34; primary chart channel m34

## Models
- RCWA / physics model: library matching over 80–120 nm grid, 0.1 nm step
- ML model: Ridge vs Lasso, alpha selected by leave-one-out cross-validation, PCA 12 components
- Selected: Lasso, alpha = 0.001
- Error unit: Ångström (Å), 1 nm = 10 Å

## Raw Mueller results
Raw normalized Mueller matrix spectra saved in `mueller_raw.csv`
Columns: wavelength_nm, thickness_nm, m11,m12,m13,m14,m21,m22,m23,m24,m31,m32,m33,m34,m41,m42,m43,m44
For DOE thicknesses 85, 92.5, 100, 107.5, 115 nm.
