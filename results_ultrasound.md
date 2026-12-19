# Imaging expert: breast ultrasound, cancer vs no cancer

Train data: BUSI (Baheya Hospital, Cairo; GE LOGIQ E9; 780 images: 133 normal, 437 benign, 210 malignant; no patient ids). Features: frozen ResNet50 (ImageNet, timm resnet50.a1_in1k), 256 px, global-average-pooled; head: standardise + L2 logistic regression, class-balanced.

## U0. Near-duplicates in BUSI

Perceptual hash (Hamming ≤ 6) or feature cosine ≥ 0.98 joins images into clusters: **607 clusters for 780 images**; 315 images sit in multi-image clusters; 8 clusters mix labels. All CV below keeps a cluster on one side of the split.

## U1. BUSI cross-validation (5-fold x3)

| Task | Penalty alpha | AUC grouped by duplicate cluster | Balanced acc. grouped | AUC naive (ungrouped) |
|---|---|---|---|---|
| cancer vs no cancer (malignant vs benign+normal) | 1 | 0.894 ± 0.004 | 0.803 | 0.926 |
| cancer vs no cancer (malignant vs benign+normal) | 10 | 0.894 ± 0.005 | 0.798 | 0.927 |
| cancer vs no cancer (malignant vs benign+normal) | 100 | 0.893 ± 0.005 | 0.798 | 0.926 |
| cancer vs no cancer (malignant vs benign+normal) | 1000 | 0.884 ± 0.005 | 0.794 | 0.914 |
| malignant vs benign (lesions only) | 1 | 0.897 ± 0.003 | 0.805 | 0.937 |
| malignant vs benign (lesions only) | 10 | 0.900 ± 0.003 | 0.810 | 0.936 |
| malignant vs benign (lesions only) | 100 | 0.903 ± 0.003 | 0.814 | 0.935 |
| malignant vs benign (lesions only) | 1000 | 0.896 ± 0.003 | 0.815 | 0.920 |
| abnormal vs normal | 1 | 0.923 ± 0.004 | 0.770 | 0.960 |
| abnormal vs normal | 10 | 0.926 ± 0.003 | 0.786 | 0.959 |
| abnormal vs normal | 100 | 0.928 ± 0.003 | 0.805 | 0.957 |
| abnormal vs normal | 1000 | 0.922 ± 0.003 | 0.837 | 0.946 |

The penalty is chosen on grouped CV only (never on the external sets): cancer vs no cancer (malignant vs benign+normal): alpha=1, malignant vs benign (lesions only): alpha=100, abnormal vs normal: alpha=100.

## U2. External tests (trained on all BUSI, never fitted on these)

| Test set | n images (malignant / benign / normal) | AUC malignant vs rest (95% CI) | Sensitivity (p ≥ 0.5) | Specificity (p ≥ 0.5) |
|---|---|---|---|---|
| BrEaST-Lesions_USG (Poland), per patient (n=256) | 98 / 154 / 4 | 0.647 (0.577-0.714) | 0.235 | 0.861 |
| BrEaST-Lesions_USG (Poland): **radiologist BI-RADS** on the same patients (n=256) | | 0.932 (0.899-0.959) | BI-RADS ≥ 4a: 1.000 | 0.449 |
| BUS-BRA (Brazil), per patient (n=1064) | 607 / 1268 / 0 | 0.595 (0.560-0.633) | 0.436 | 0.665 |
| BUS-BRA (Brazil): **radiologist BI-RADS** on the same patients (n=1064) | | 0.891 (0.872-0.908) | BI-RADS ≥ 4a: 0.936 | 0.777 |

## U3. Does the explanation point at the lesion? (held-out BUSI images with a lesion mask)

Class activation maps (8×8 grid) from the fold model that did not see the image; peak of the map toward the image's own class. n = 600 lesion images.

- Peak inside the radiologist's lesion mask: **0.245** (random-point baseline = mean mask area 0.100).
- Share of the map's positive mass inside the mask: 0.172.

## Caveats

- BUSI has no patient ids; duplicate clustering approximates patient grouping. Some BUSI images carry calipers or text.
- 'Normal' in BUSI means an image with no lesion, not a verified healthy woman. External sets are mostly malignant vs benign lesions, so external numbers describe *diagnosis of a found lesion*, not screening.
- Frozen ImageNet features with a linear head; no fine-tuning.
- Research baseline, not clinical validation.

Runtime 387 s. Scripts: scripts/us_extract.py, scripts/us_detect.py.
