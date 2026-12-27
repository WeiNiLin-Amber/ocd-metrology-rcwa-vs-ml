# RCWA Model Detail

## Model structure
Air / Layer2 SiO2 (variable, nominal 100 nm, measured layer) / Layer1 SiN (50 nm fixed) / Si substrate (Layer1 = lowest film) (semi-infinite)

## Optical constants
Public approximate dispersion, 250-800 nm:
- SiO2: n = 1.46 + 4000/λ², k = 0
- SiN: n = 2.02 + 8000/λ², k = 0
- Si: n = 3.8 + 120000/λ², k = 0.8 exp(-(λ-250)/180)
At 400 nm: SiO2 n=1.485 k=0, SiN n=2.070 k=0, Si n=4.55 k=0.348.

## Calculation method
Planar stack: RCWA reduces to transfer-matrix / Fresnel recursion.
- Incident angle: normal for reflectance, 70° for Mueller
- Wavelength: 250-800 nm, 220 points
- Library grid: Layer2 thickness 75-125 nm, 0.1 nm step, spectrum matching by MSE
- Mueller: Jones diag(rp,rs) to normalized Mueller, channels m12/m33/m34

## Fitting parameters
- Float: Layer2 SiO2 thickness only
- Fixed: Layer1 SiN 50 nm, all n,k, incident angle
- Calibration: reported = a × raw + b from 9 TEM, a=1.0131, b=-1.033 nm

## Evaluation
DOE wafer maps, radius plot, correlation slope/R², bias table in Å,
chi-square by site, blind test 10 BSL-level wafers, thickness by site.

## Limitations
- Planar film, not grating OCD; no CD/sidewall yet
- n,k approximate, no roughness, no angle spread
- ML comparison uses same stack, DOE, TEM and blind test; see README
