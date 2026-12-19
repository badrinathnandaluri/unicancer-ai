# Fusion check: radiologist BI-RADS + AI ultrasound score on the same women

Cross-cohort protocol: every likelihood ratio and the stacked model are fitted on one cohort and tested on the other. Patients with BI-RADS and a malignant or benign label; per patient, mean model score and highest BI-RADS.

- **v1** = whole-image model (frozen ResNet50 + logistic regression) trained on BUSI only.
- **ROI** = lesion-region model trained on BUSI + the fitting cohort; the fitting cohort's scores are out-of-fold. The test cohort is never used for training, calibration or stacking.

## AI v1: fit on BUS-BRA (Brazil) (n=1064), test on BrEaST (Poland) (n=252: 98 malignant, 154 benign)

| Evidence | AUC (95% CI) | Brier score, balanced prior (lower = better) |
|---|---|---|
| AI model alone | 0.645 (0.577-0.713) | 0.243 |
| Radiologist BI-RADS alone | 0.930 (0.900-0.957) | 0.146 |
| LR product (app's fusion) | 0.930 (0.898-0.960) | 0.122 |
| Stacked logistic fitted on the other cohort | 0.934 (0.902-0.964) | 0.141 |

Conditional dependence (Spearman, AI log-LR vs BI-RADS): within malignant 0.17, within benign -0.00. Zero would mean independent errors; positive values mean the two tests partly share information, so the LR product overstates certainty.

Calibration of the LR product (balanced prior):

| Bin | n | Mean predicted | Observed |
|---|---|---|---|
| 1 | 51 | 0.040 | 0.000 |
| 2 | 50 | 0.299 | 0.031 |
| 3 | 49 | 0.629 | 0.338 |
| 4 | 51 | 0.837 | 0.866 |
| 5 | 51 | 0.976 | 0.908 |

## AI v1: fit on BrEaST (Poland) (n=252), test on BUS-BRA (Brazil) (n=1064: 342 malignant, 722 benign)

| Evidence | AUC (95% CI) | Brier score, balanced prior (lower = better) |
|---|---|---|
| AI model alone | 0.595 (0.560-0.633) | 0.250 |
| Radiologist BI-RADS alone | 0.891 (0.872-0.908) | 0.160 |
| LR product (app's fusion) | 0.894 (0.872-0.913) | 0.140 |
| Stacked logistic fitted on the other cohort | 0.894 (0.872-0.913) | 0.150 |

Conditional dependence (Spearman, AI log-LR vs BI-RADS): within malignant 0.12, within benign 0.17. Zero would mean independent errors; positive values mean the two tests partly share information, so the LR product overstates certainty.

Calibration of the LR product (balanced prior):

| Bin | n | Mean predicted | Observed |
|---|---|---|---|
| 1 | 213 | 0.001 | 0.029 |
| 2 | 213 | 0.011 | 0.085 |
| 3 | 212 | 0.153 | 0.316 |
| 4 | 213 | 0.512 | 0.775 |
| 5 | 213 | 0.793 | 0.864 |

## AI roi: fit on BUS-BRA (Brazil) (n=1064), test on BrEaST (Poland) (n=252: 98 malignant, 154 benign)

| Evidence | AUC (95% CI) | Brier score, balanced prior (lower = better) |
|---|---|---|
| AI model alone | 0.755 (0.696-0.816) | 0.223 |
| Radiologist BI-RADS alone | 0.930 (0.900-0.957) | 0.146 |
| LR product (app's fusion) | 0.896 (0.855-0.930) | 0.139 |
| Stacked logistic fitted on the other cohort | 0.917 (0.881-0.947) | 0.126 |

Conditional dependence (Spearman, AI log-LR vs BI-RADS): within malignant 0.12, within benign 0.09. Zero would mean independent errors; positive values mean the two tests partly share information, so the LR product overstates certainty.

Calibration of the LR product (balanced prior):

| Bin | n | Mean predicted | Observed |
|---|---|---|---|
| 1 | 51 | 0.008 | 0.030 |
| 2 | 50 | 0.110 | 0.120 |
| 3 | 50 | 0.509 | 0.425 |
| 4 | 50 | 0.930 | 0.753 |
| 5 | 51 | 0.997 | 0.908 |

## AI roi: fit on BrEaST (Poland) (n=252), test on BUS-BRA (Brazil) (n=1064: 342 malignant, 722 benign)

| Evidence | AUC (95% CI) | Brier score, balanced prior (lower = better) |
|---|---|---|
| AI model alone | 0.752 (0.720-0.784) | 0.226 |
| Radiologist BI-RADS alone | 0.891 (0.872-0.908) | 0.160 |
| LR product (app's fusion) | 0.918 (0.899-0.935) | 0.191 |
| Stacked logistic fitted on the other cohort | 0.918 (0.899-0.935) | 0.181 |

Conditional dependence (Spearman, AI log-LR vs BI-RADS): within malignant 0.33, within benign 0.21. Zero would mean independent errors; positive values mean the two tests partly share information, so the LR product overstates certainty.

Calibration of the LR product (balanced prior):

| Bin | n | Mean predicted | Observed |
|---|---|---|---|
| 1 | 213 | 0.000 | 0.039 |
| 2 | 213 | 0.002 | 0.076 |
| 3 | 212 | 0.043 | 0.280 |
| 4 | 213 | 0.270 | 0.689 |
| 5 | 213 | 0.713 | 0.941 |

## Summary (AUC on the test cohort)

| AI | Fit -> test | AI alone | BI-RADS alone | LR product | Stacked |
|---|---|---|---|---|---|
| v1 | BUS-BRA (Brazil) -> BrEaST (Poland) | 0.645 | 0.930 | 0.930 | 0.934 |
| v1 | BrEaST (Poland) -> BUS-BRA (Brazil) | 0.595 | 0.891 | 0.894 | 0.894 |
| roi | BUS-BRA (Brazil) -> BrEaST (Poland) | 0.755 | 0.930 | 0.896 | 0.917 |
| roi | BrEaST (Poland) -> BUS-BRA (Brazil) | 0.752 | 0.891 | 0.918 | 0.918 |

## Caveats

- BI-RADS was assigned knowing the clinical context; the AI saw only the image.
- Benign vs malignant lesions only (no normal breasts). Small cohorts.

Script: scripts/fusion_check.py.

## Interpretation (written after the run)

- **The lesion-ROI model is a real but weak second reader.** On hospitals it never saw, it reaches AUC 0.75. The radiologist's BI-RADS reaches 0.89–0.93 on the same women.
- **Adding it to BI-RADS helped in one hospital and hurt in the other:**
  - BUS-BRA (Brazil, BI-RADS without 4a/4b/4c): 0.891 → 0.918 for both the LR product and the stacked model.
  - BrEaST (Poland, BI-RADS with subcategories): 0.930 → 0.896 for the product and 0.917 stacked.
  - So, with this model, a fine-grained radiologist reading leaves little for the AI to add.
- **The errors are not independent** (Spearman 0.1–0.3 within class), so multiplying likelihood ratios overstates certainty. The calibration tables show this:
  - Fitted on Poland, tested on Brazil: the product is too low in the middle bins (predicted 0.04 vs observed 0.28).
  - Fitted on Brazil, tested on Poland: the product is too confident at the top (0.997 vs 0.91).
  - BI-RADS likelihood ratios themselves move between hospitals.
- **Consequence for the app:** the fusion waterfall is an honest illustration of how evidence combines, not a calibrated probability. The app must say this next to every posterior. It already states the independence assumption; this check now gives the measured size of the problem.
- The v1 whole-image model (AUC 0.60–0.65 externally) added almost nothing to BI-RADS (0.930 → 0.930, 0.891 → 0.894).
