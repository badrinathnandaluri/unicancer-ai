# Blood expert: serum miRNA after an abnormal mammogram, malignant vs benign (GSE255660)

Data: GEO GSE255660 (prospective, multi-site, USA; Toray 3D-Gene). Serum taken before biopsy from women with an abnormal mammogram or imaging result; label = biopsy. 265 women in the authors' Training/Test sets; 798 miRNAs detected in ≥ 50% of them are used (log2, undetected = sample floor, per-sample median-centred).

| Set | Malignant | Benign | Median age (malignant / benign) |
|---|---|---|---|
| Training | 34 | 140 | 54 / 50 |
| Test | 24 | 67 | 58 / 52 |

## S0. Confound checks

- Age alone separates malignant from benign with AUC 0.624 (cancer patients are older; any model must beat this).
- Scan month alone (cross-validated): AUC 0.527. Scan months span 202103–202105; 3 of 3 months contain both classes.

## S1. Malignant vs benign

| Model (penalty alpha) | Authors' Test set AUC (fit on Training) | Balanced acc. | CV AUC, all 265 (5-fold x5) |
|---|---|---|---|
| L2 LR (1) | 0.504 | 0.512 | 0.500 ± 0.038 |
| L2 LR (10) | 0.510 | 0.512 | 0.506 ± 0.037 |
| L2 LR (100) | 0.542 | 0.531 | 0.533 ± 0.031 |
| Top-20 miRNAs (selected inside each fold) + LR | 0.585 | 0.629 | 0.578 ± 0.020 |
| Top-100 miRNAs (selected inside each fold) + LR | 0.486 | 0.580 | 0.532 ± 0.033 |
| LightGBM | 0.583 | 0.491 | 0.613 ± 0.020 |
| Age only | 0.600 | | |
| miRNA + age, alpha 100 | 0.549 | 0.559 | |
| Control: shuffled training labels | 0.591 | | |

Penalty chosen by CV on all 265 (alpha=100); the Test-set column is the held-out estimate.

## S2. Extra sera (never used for fitting)

The 12 BreastCancer and 12 BreastBenign extras are dilution replicates (x1/x2/x4/x8, 3 replicates each) of a cancer and a benign serum, i.e. technical replicates, not 24 people. The 30 healthy donors are independent people.

| Group | n arrays | Called malignant (p ≥ 0.5) | Median p |
|---|---|---|---|
| NonCancer Healthy | 30 | 0.033 | 0.200 |
| BreastBenign | 12 | 0.500 | 0.504 |
| BreastCancer | 12 | 0.333 | 0.438 |

## S3. miRNAs the model leans on (mean L2 coefficient over 25 CV fits; + = higher in malignant)

| miRNA | mean coefficient | sign agreement across fits |
|---|---|---|
| hsa-miR-6777-3p | -0.076 | 1.00 |
| hsa-miR-4436b-5p | -0.074 | 1.00 |
| hsa-miR-4279 | -0.072 | 1.00 |
| hsa-miR-4448 | -0.072 | 1.00 |
| hsa-miR-6891-3p | -0.070 | 1.00 |
| hsa-miR-1267 | +0.067 | 1.00 |
| hsa-miR-6766-5p | +0.063 | 1.00 |
| hsa-miR-339-3p | +0.061 | 1.00 |
| hsa-miR-491-5p | -0.060 | 1.00 |
| hsa-miR-6810-5p | +0.056 | 1.00 |
| hsa-miR-5571-5p | +0.056 | 1.00 |
| hsa-miR-1296-5p | +0.056 | 1.00 |
| hsa-miR-642b-3p | -0.056 | 1.00 |
| hsa-miR-6750-3p | +0.055 | 1.00 |
| hsa-miR-4695-3p | +0.054 | 1.00 |

## Caveats

- Small: 58 malignant women in total; the Test-set AUC has a wide confidence interval.
- Answers 'malignant or benign, given an abnormal mammogram', not 'cancer in a woman from the general population'.
- The 30 healthy / 12 / 12 extra sera come from a separate collection; their scores test transfer, not accuracy.
- Research baseline, not clinical validation.

Runtime 22 s. Script: scripts/blood_gse255660.py.
