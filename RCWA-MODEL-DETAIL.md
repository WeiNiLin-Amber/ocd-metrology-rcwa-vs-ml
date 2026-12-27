# RCWA Model Detail — How to Show It

## Model structure
Air / Layer1 SiO2 (variable, nominal 100 nm) / Layer2 SiN (50 nm fixed) / Layer3 Si substrate (semi-infinite)
3D schematic with material labels and colors matching n,k plots.

## Optical constants
Public approximate dispersion, 250-800 nm:
- SiO2: n = 1.46 + 4000/λ², k = 0
- SiN: n = 2.02 + 8000/λ², k = 0
- Si: n = 3.8 + 120000/λ², k = 0.8 exp(-(λ-250)/180)
Show 4 plots: Layer1 n, Layer1 k, Layer2 n, Layer2 k. Plus Si n,k table at 400 nm.

## Calculation method
Planar stack: RCWA reduces to transfer-matrix / Fresnel recursion.
- Incident angle: normal for reflectance, 70° for Mueller
- Wavelength: 250-800 nm, 220 points, sensitivity justification m34 350-500 nm
- Library grid: thickness 75-125 nm, 0.1 nm step, spectrum matching by MSE
- Mueller: Jones diag(rp,rs) -> normalized Mueller, channels m12/m33/m34, raw CSV saved

## Fitting parameters
- Float: Layer1 SiO2 thickness only
- Fixed: Layer2 SiN 50 nm, all n,k, incident angle
- Calibration: reported = a × raw + b from 9 TEM, a=1.0131, b=-1.033 nm
- Why fix SiN: parameter correlation, sensitivity analysis

## Sensitivity / correlation (missing, to add)
- dSpectrum/dThickness vs wavelength
- Correlation between Layer1 and Layer2 thickness sensitivity vectors
- Decision: float Layer1 only, fix Layer2

## Evaluation (thumbs-up format)
Bias table, correlation R², radius plot, wafer maps, chi-square by site,
blind test 10 BSL wafers, thickness by site.

## Limitations
- Planar film, not grating OCD; no CD/sidewall yet
- n,k approximate, no roughness, no angle spread
- ML comparison pending Ridge/Lasso alpha
