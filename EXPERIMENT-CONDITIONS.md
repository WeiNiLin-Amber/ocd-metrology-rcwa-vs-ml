# Experiment Conditions

## Stack
Air / Layer2 SiO2 (variable, nominal 100 nm, measured layer) / Layer1 SiN (50 nm fixed) / Si substrate (Layer1 = lowest film)
Public approximate n,k dispersion, simulated data only, no confidential information.

## DOE conditions
- DOE: 3 wafers only, THK- 85 nm, BSL 100 nm, THK+ 115 nm (±15%)
- Each wafer: 30 sites, radius 0-147 mm
- Radial profile: center thick, edge thin (+2% center to -2% edge)
- TEM reference: center/middle/edge per wafer, 9 points total, believed true thickness
- Calibration: reported = a × raw + b fit to 9 TEM, for metrology reporting
- Blind test: 10 wafers around BSL level, manufacturing variation, different noise

## Optical conditions
- Wavelength range: 250-800 nm, 220 points
- Reflectance channel: normal incidence, raw spectrum in reflectance_raw.csv
- Mueller matrix channel: incident angle 70°, normalized by m11
- Reported channels: m12, m33, m34; primary chart channel m34
- Raw Mueller matrix in mueller_raw.csv, 3 DOE wafers only (85/100/115 nm)

## Models
- RCWA / physics model: library matching 75-125 nm grid, 0.1 nm step, float Layer2 only
- ML model: Mueller m12/m33/m34 features, PCA 12, Ridge vs Lasso alpha by leave-one-out CV
- Selected: Ridge, alpha = 0.01, for robustness over minimum alpha
- Error unit: Ångström (Å), 1 nm = 10 Å
