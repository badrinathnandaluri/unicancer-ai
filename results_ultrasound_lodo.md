# Ultrasound across hospitals: leave-one-dataset-out, whole image vs lesion region

Task: malignant vs benign lesion, patient level (mean over a patient's images). Features: frozen ResNet50 (ImageNet). ROI = square crop around the radiologist's lesion mask with a 25% margin (as if a reader marked the lesion). Head: standardise + L2 logistic regression (alpha 100), class-balanced. Every test cohort is a hospital the model never saw.

| Held-out cohort | Trained on | Whole image AUC (95% CI) | Lesion ROI AUC (95% CI) | Radiologist BI-RADS AUC |
|---|---|---|---|---|
| BUSI (Egypt) | BrEaST + BUS-BRA | 0.748 (0.708-0.790) | 0.807 (0.771-0.840) | n/a |
| BUSI (Egypt) | BrEaST | 0.612 (0.564-0.657) | 0.763 (0.724-0.798) | n/a |
| BUSI (Egypt) | BUS-BRA | 0.701 (0.655-0.747) | 0.758 (0.718-0.796) | n/a |
| BrEaST (Poland) | BUSI + BUS-BRA | 0.625 (0.554-0.694) | 0.755 (0.696-0.816) | 0.930 |
| BrEaST (Poland) | BUSI | 0.672 (0.606-0.734) | 0.712 (0.643-0.777) | 0.930 |
| BrEaST (Poland) | BUS-BRA | 0.589 (0.514-0.660) | 0.707 (0.644-0.774) | 0.930 |
| BUS-BRA (Brazil) | BUSI + BrEaST | 0.600 (0.565-0.634) | 0.752 (0.720-0.784) | 0.891 |
| BUS-BRA (Brazil) | BUSI | 0.600 (0.565-0.636) | 0.711 (0.676-0.744) | 0.891 |
| BUS-BRA (Brazil) | BrEaST | 0.544 (0.507-0.579) | 0.700 (0.665-0.731) | 0.891 |

Mean AUC over the three held-out cohorts (trained on the other two): whole image 0.658, lesion ROI 0.771.

## Caveats

- The ROI comes from a radiologist's mask: in use, a reader (or a detector) must mark the lesion first.
- Benign vs malignant lesions only; screening for whether any lesion exists is not covered.
- Three cohorts, three countries; BUSI has no patient ids (image-level groups).

Runtime 145 s. Script: scripts/us_lodo.py.

## Interpretation (written after the run)

- **Both remedies help, and they add up.**
  - Lesion-ROI vs whole image, trained on two hospitals: +0.06 for BUSI, +0.13 for BrEaST, +0.15 for BUS-BRA.
  - Two hospitals vs one, ROI: +0.04 to +0.05 every time.
- **Why whole images transfer badly:** the whole frame carries scanner layout, calipers, text and the surrounding tissue. The BUSI CAM test (the peak on the lesion in only 1 of 4 images) had already shown the model leaning on this context.
- **Decision:** the app's ultrasound module becomes the lesion-ROI model trained on all three hospitals (`ultrasound_roi_v2.joblib`).
  - **Update:** `results_ultrasound_lodo_extra.md` showed that choosing the penalty on the training hospitals only (nested leave-one-hospital-out) raises the held-out AUC to 0.884 / 0.778 / 0.795 (mean 0.819).
  - The app bundle is that version (v2.1, final alpha 1000). Its likelihood-ratio calibration uses those held-out patient scores (650 malignant, 1,313 benign).
  - Demo cases are scored by the model that never saw their hospital.
- **Still below the radiologist:** BI-RADS reaches 0.89–0.93 on the same women. See `results_fusion_check.md` for what happens when both are combined.
