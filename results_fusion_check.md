# Fusion check: radiologist BI-RADS + AI ultrasound score on the same women

Cross-cohort protocol: every likelihood ratio and the stacked model are fitted on one cohort and tested on the other. Patients with BI-RADS and a malignant or benign label; per patient, mean model score and highest BI-RADS.

- **v1** = whole-image model (frozen ResNet50 + logistic regression) trained on BUSI only.
- **ROI** = lesion-region model trained on BUSI + the fitting cohort (penalty chosen between those two only); the fitting cohort's scores are out-of-fold. The test cohort is never used for training, calibration or stacking.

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
| AI model alone | 0.778 (0.717-0.834) | 0.198 |
| Radiologist BI-RADS alone | 0.930 (0.900-0.957) | 0.146 |
| LR product (app's fusion) | 0.927 (0.895-0.955) | 0.129 |
| Stacked logistic fitted on the other cohort | 0.940 (0.911-0.964) | 0.124 |

Conditional dependence (Spearman, AI log-LR vs BI-RADS): within malignant 0.11, within benign 0.09. Zero would mean independent errors; positive values mean the two tests partly share information, so the LR product overstates certainty.

Calibration of the LR product (balanced prior):

| Bin | n | Mean predicted | Observed |
|---|---|---|---|
| 1 | 51 | 0.024 | 0.000 |
| 2 | 50 | 0.198 | 0.091 |
| 3 | 50 | 0.640 | 0.402 |
| 4 | 50 | 0.932 | 0.786 |
| 5 | 51 | 0.994 | 0.922 |

## AI roi: fit on BrEaST (Poland) (n=252), test on BUS-BRA (Brazil) (n=1064: 342 malignant, 722 benign)

| Evidence | AUC (95% CI) | Brier score, balanced prior (lower = better) |
|---|---|---|
| AI model alone | 0.795 (0.766-0.823) | 0.213 |
| Radiologist BI-RADS alone | 0.891 (0.872-0.908) | 0.160 |
| LR product (app's fusion) | 0.921 (0.903-0.937) | 0.186 |
| Stacked logistic fitted on the other cohort | 0.921 (0.903-0.937) | 0.179 |

Conditional dependence (Spearman, AI log-LR vs BI-RADS): within malignant 0.39, within benign 0.28. Zero would mean independent errors; positive values mean the two tests partly share information, so the LR product overstates certainty.

Calibration of the LR product (balanced prior):

| Bin | n | Mean predicted | Observed |
|---|---|---|---|
| 1 | 213 | 0.000 | 0.029 |
| 2 | 213 | 0.002 | 0.094 |
| 3 | 212 | 0.039 | 0.204 |
| 4 | 213 | 0.271 | 0.739 |
| 5 | 213 | 0.729 | 0.931 |

## Summary (AUC on the test cohort)

| AI | Fit -> test | AI alone | BI-RADS alone | LR product | Stacked |
|---|---|---|---|---|---|
| v1 | BUS-BRA (Brazil) -> BrEaST (Poland) | 0.645 | 0.930 | 0.930 | 0.934 |
| v1 | BrEaST (Poland) -> BUS-BRA (Brazil) | 0.595 | 0.891 | 0.894 | 0.894 |
| roi | BUS-BRA (Brazil) -> BrEaST (Poland) | 0.778 | 0.930 | 0.927 | 0.940 |
| roi | BrEaST (Poland) -> BUS-BRA (Brazil) | 0.795 | 0.891 | 0.921 | 0.921 |

## Caveats

- BI-RADS was assigned knowing the clinical context; the AI saw only the image.
- Benign vs malignant lesions only (no normal breasts). Small cohorts.

Script: scripts/fusion_check.py.

## Interpretation (written after the run; ROI model with the penalty chosen on the fitting hospitals only)

- **The lesion-ROI model is a real but weaker second reader.** On a hospital it never saw it reaches AUC 0.78–0.80; the radiologist's BI-RADS reaches 0.89–0.93 on the same women.
- **Adding it to BI-RADS:**
  - BUS-BRA (Brazil, BI-RADS without 4a/4b/4c subcategories): 0.891 → 0.921, for both the LR product and the stacked model. Clear gain.
  - BrEaST (Poland, BI-RADS with subcategories): 0.930 → 0.927 for the product, 0.940 stacked. About equal: a fine-grained reading leaves little to add.
- **The errors are not independent:** Spearman 0.1 to 0.4 within class, highest in Brazil. So multiplying likelihood ratios overstates certainty. The calibration tables show the size:
  - Fitted on Poland, tested on Brazil: the product is too low in the middle bins (predicted 0.04 vs observed 0.20; 0.27 vs 0.74).
  - Fitted on Brazil, tested on Poland: the product is too high (0.64 vs 0.40).
  - The BI-RADS likelihood ratios themselves move between hospitals.
- **Consequence for the app:** the fusion waterfall shows how the evidence combines, but its final number is not a calibrated probability for a new hospital. The app says so next to every result.
- The first whole-image model (v1, AUC 0.60–0.65 externally) added nothing to BI-RADS (0.930 → 0.930; 0.891 → 0.894).
- An earlier run with a fixed penalty (alpha 100; AI alone 0.75) gave the same picture: 0.891 → 0.918 in Brazil and 0.930 → 0.896 for the product in Poland.
