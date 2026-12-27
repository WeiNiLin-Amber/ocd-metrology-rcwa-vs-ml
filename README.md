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
- Stack: Air / Layer1 SiO2 nominal 100 nm / Layer2 SiN 50 nm fixed / Layer3 Si substrate
- DOE: 3 wafers THK- 85 nm, BSL 100 nm, THK+ 115 nm (±15%)
- Each wafer 30 sites, radius 0-147 mm, center thick edge thin (+2% to -2%)
- TEM reference: center/middle/edge per wafer, 9 points total, believed true thickness
- Wavelength 250-800 nm, 220 points
- Reflectance normal incidence; Mueller incident 70°, channels m12/m33/m34, raw CSV included (mueller_raw.csv, reflectance_raw.csv, 3 DOE wafers only)
- Calibration: reported = a × raw + b fit to 9 TEM, for metrology reporting
- Blind test: 10 wafers around BSL, manufacturing variation, different noise
- Error unit: Ångström

## Common figures
![3D model](figures/common/rcwa_3d_model.png)
![n,k](figures/common/nk_layer1_layer2.png)
![DOE spectra](figures/common/doe_spectra.png)
![Mueller m34](figures/common/mueller_m34.png)

## RCWA model
Planar RCWA / transfer-matrix, float Layer1 only, fix Layer2 and n,k.
Library matching 75-125 nm. ax+b: a=1.0131, b=-1.033 nm.
TEM RMSE 0.78 Å, max bias 1.57 Å. Blind RMSE 1.49 Å, bias -0.19 Å. Chi-square 0.96-1.03.

![RCWA DOE maps](figures/rcwa/wafer_map_3doe.png)
![RCWA radius](figures/rcwa/radius_rcwa_tem.png)
![RCWA correlation](figures/rcwa/correlation_tem_ocd.png)
![RCWA blind maps](figures/rcwa/blind_wafer_maps.png)
![RCWA blind radius](figures/rcwa/blind_radius.png)
![RCWA chi-square](figures/rcwa/blind_chisquare_by_site.png)
![RCWA Layer1/Layer2](figures/rcwa/blind_thickness_layer1_layer2.png)
![RCWA Layer1 by wafer](figures/rcwa/blind_layer1_by_wafer.png)

RCWA bias table: see bias-table.md

## ML model
Mueller m12/m33/m34 features, PCA 12, Ridge vs Lasso alpha by LOO CV.
Ridge alpha=0.01 selected for robustness over minimum 0.0001, avoiding overfitting clean simulation.
ax+b: a=1.0032, b=-0.310 nm, slope 1.0032, R²=0.99999.
TEM RMSE 0.31 Å, max bias 0.46 Å. Blind RMSE 0.17 Å, bias +0.12 Å.

![ML alpha](figures/ml/ml_alpha_selection.png)
![ML DOE maps](figures/ml/ml_doe_wafer_maps.png)
![ML radius](figures/ml/ml_radius_tem.png)
![ML correlation](figures/ml/ml_correlation_tem.png)
![ML DOE chi-square](figures/ml/ml_doe_chisquare_by_site.png)
![ML blind maps](figures/ml/ml_blind_wafer_maps.png)
![ML chi-square](figures/ml/ml_chisquare_by_site.png)
![ML Layer1 by wafer](figures/ml/ml_blind_layer1_by_wafer.png)

ML bias table: see ml-bias-table.md

## Head-to-head comparison
| Metric | RCWA | ML Ridge alpha=0.01 |
|---|---:|---:|
| ax+b slope a | 1.0131 | 1.0032 |
| ax+b intercept b (nm) | -1.033 | -0.310 |
| TEM RMSE (Å) | 0.78 | 0.31 |
| Max TEM bias (Å) | 1.57 | 0.46 |
| Blind RMSE (Å) | 1.49 | 0.17 |
| Blind bias (Å) | -0.19 | +0.12 |
| Chi-square | 0.96-1.03 | <<1 |

## Interpretation
ML wins in simulation because training and blind data share identical physics and n,k.
RCWA chi-square near 1 shows fit to noise limit and physical trust.
Real manufacturing judgment: ML accuracy without model-mismatch testing is not yet trust.
Next: n,k drift / angle error mismatch test.
