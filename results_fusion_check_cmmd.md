# Fusion check 2: age + mammogram score on the same women (CMMD, China)

CMMD breasts with a biopsied lesion and a mammogram score: 1872 (1316 malignant, 556 benign) from 1775 women. Mammogram score: mammo_v1 trained on DMID (India) only. 5-fold cross-validation grouped by woman; each likelihood ratio is fitted on 4 folds and applied to the 5th.

| Evidence | Out-of-fold AUC (95% CI) |
|---|---|
| Age alone | 0.681 (0.655-0.708) |
| Mammogram score alone | 0.607 (0.579-0.635) |
| Product of the two LRs (the app's rule) | 0.703 (0.677-0.727) |
| Stacked logistic on both (fitted jointly) | 0.703 (0.677-0.727) |

Conditional dependence (Spearman of age and score logit): within malignant 0.15, within benign 0.04. Independence given the truth means both near 0.

Calibration of the product under a balanced prior (5 quantile bins of the fused probability):

| Bin | n | Predicted | Observed (re-weighted to 50:50) |
|---|---|---|---|
| 1 | 375 | 0.265 | 0.305 |
| 2 | 374 | 0.414 | 0.395 |
| 3 | 374 | 0.519 | 0.475 |
| 4 | 374 | 0.634 | 0.647 |
| 5 | 375 | 0.801 | 0.799 |

## Caveats

- Malignant vs benign lesions only (every CMMD breast was biopsied); the app's screening use also includes healthy women.
- Age here is a continuous logistic LR fitted on CMMD, not the BCSC risk model, so this tests the independence assumption, not the BCSC pre-test probability.

Script: scripts/fusion_check_cmmd.py.

## Interpretation (written after the run)

- **Here the app's rule works.** Multiplying the age LR and the mammogram LR gives the same AUC as a model fitted jointly on both (0.703 vs 0.703), and the fused probabilities are calibrated within about 0.05 in every bin.
- Age and the mammogram score are nearly independent given the truth (Spearman 0.15 in malignant, 0.04 in benign). That is what makes the product valid.
- **Contrast with fusion check 1** (ultrasound AI + radiologist BI-RADS): there the two pieces of evidence looked at the same lesion, their errors were partly shared (ρ up to 0.39), and the product was off by up to 0.45.
- **Lesson:** the independence assumption holds for evidence from different sources (a risk factor and an image), and needs care for two readings of the same image.
