# OCD Metrology: RCWA vs Machine Learning — Head-to-Head Evaluation

Author: Wei-Ni (Amber) Lin, Optical Metrology Scientist
LinkedIn: https://www.linkedin.com/in/wei-ni-amber-lin-ba3374178/
GitHub: https://github.com/WeiNiLin-Amber

> All data simulated from public optical principles. No employer confidential information, no real wafer/tool/product data.

## Thinking process
As AI accelerates modelling and analysis, measurement judgment becomes the differentiator:
knowing whether spectral data can be trusted and whether a model result is physically meaningful.
This project compares one physics-based RCWA model and one ML model on the same stack,
same DOE, same TEM reference, same blind test, same evaluation format.

## Experiment conditions
- Stack: Air / Layer2 SiO2 nominal 100 nm measured / Layer1 SiN 50 nm fixed / Si substrate (Layer1 = lowest film)
- DOE: 3 wafers THK- 85 nm, BSL 100 nm, THK+ 115 nm (±15%)
- Each wafer 30 sites, radius 0-147 mm, center thick edge thin (+2% to -2%)
- TEM reference: center/middle/edge per wafer, 9 points total, believed true thickness
- Wavelength 250-800 nm, 220 points
- Reflectance normal incidence; Mueller incident 70°, channels m12/m33/m34, raw spectrum_raw.csv included (reflectance + Mueller m11-m44, 3 DOE wafers only)
- Calibration: reported = a × raw + b fit to 9 TEM, for metrology reporting
- Blind test: 10 wafers around BSL, manufacturing variation, different noise
- Error unit: Ångström

## Common figures
![3D model](figures/common/rcwa_3d_model.png)
![n,k](figures/common/nk_layer1_layer2.png)
![DOE spectra](figures/common/doe_spectra.png)
![Mueller m34](figures/common/mueller_m34.png)
![Mueller matrix m11-m44](figures/common/mueller_matrix_16.png)

## RCWA model
Planar RCWA / transfer-matrix, float Layer2 only, fix Layer1 and n,k.
Library matching 75-125 nm. ax+b: a=1.0164, b=-1.349 nm.
TEM RMSE 0.66 Å, max bias 1.58 Å. Blind RMSE 1.02 Å, bias -0.11 Å. Chi-square mean 0.99.

![RCWA DOE maps](figures/rcwa/wafer_map_3doe.png)
![RCWA radius](figures/rcwa/radius_rcwa_tem.png)
![RCWA correlation](figures/rcwa/correlation_tem_ocd.png)
![RCWA DOE chi-square](figures/rcwa/rcwa_doe_chisquare_by_site.png)
![RCWA blind maps](figures/rcwa/blind_wafer_maps.png)
![RCWA blind radius](figures/rcwa/blind_radius.png)
![RCWA chi-square](figures/rcwa/blind_chisquare_by_site.png)
![RCWA Layer2 by wafer](figures/rcwa/blind_layer2_by_wafer.png)

RCWA bias table: see bias-table.md

## ML model
Mueller m12/m33/m34 features, PCA 12, Ridge vs Lasso alpha by LOO CV.
Ridge alpha=0.01 selected for robustness over minimum 0.0001, avoiding overfitting clean simulation.
ax+b: a=1.0031, b=-0.301 nm, slope 1.0031, R²=0.99999.
TEM RMSE 0.31 Å, max bias 0.52 Å. Blind RMSE 0.15 Å, bias +0.10 Å.

![ML alpha](figures/ml/ml_alpha_selection.png)
![ML DOE maps](figures/ml/ml_doe_wafer_maps.png)
![ML radius](figures/ml/ml_radius_tem.png)
![ML correlation](figures/ml/ml_correlation_tem.png)
![ML DOE chi-square](figures/ml/ml_doe_chisquare_by_site.png)
![ML blind maps](figures/ml/ml_blind_wafer_maps.png)
![ML blind radius](figures/ml/ml_blind_radius.png)
![ML chi-square](figures/ml/ml_chisquare_by_site.png)
![ML Layer2 by wafer](figures/ml/ml_blind_layer2_by_wafer.png)

ML bias table: see ml-bias-table.md

## Head-to-head comparison
| Metric | RCWA | ML Ridge alpha=0.01 |
|---|---:|---:|
| ax+b slope a | 1.0164 | 1.0031 |
| ax+b intercept b (nm) | -1.349 | -0.301 |
| TEM RMSE (Å) | 0.66 | 0.31 |
| Max TEM bias (Å) | 1.58 | 0.52 |
| Blind RMSE (Å) | 1.02 | 0.15 |
| Blind bias (Å) | -0.11 | +0.10 |
| Chi-square | mean 0.99 | <<1 |

## Reproducibility
Run `python3 ocd_rcwa_ml_simulator.py --output-dir output` to regenerate all figures, bias tables and spectrum_raw.csv as a set. Stack, wavelength (default 250-800 nm), n,k coefficients and ML alpha (default Ridge 0.01) are configurable in CONFIG / CLI. See code docstring.

## Interpretation
ML wins in simulation because training and blind data share identical physics and n,k.
RCWA chi-square near 1 shows fit to noise limit and physical trust.
Real manufacturing judgment: ML accuracy without model-mismatch testing is not yet trust.
Next: n,k drift / angle error mismatch test.
