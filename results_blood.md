# Blood expert: breast cancer vs non-cancer from serum microRNA (GSE73002)

Data: GEO GSE73002 (National Cancer Center Japan, Toray 3D-Gene arrays, log2 quantile-normalised by the submitters). 4113 sera, 2540 miRNAs; 935 detected in at least 50% of sera are used. Unit = one serum = one person. Groups: breast cancer (BC) 1280, non-cancer (NC) 2686, benign breast disease (BBD) 54, prostate disease (PD) 93. No age or sex is given in GEO.

## E0. Batch diagnostics (before any model)

- Single miRNAs that alone separate BC from NC with AUC ≥ 0.95: **58** of 935 (≥ 0.90: 275). Best single miRNA: hsa-miR-8073 AUC 0.991.
- Unsupervised PCA (all sera): AUC of PC1..PC5 for BC vs NC = 0.958, 0.701, 0.704, 0.514, 0.515 (variance explained 0.456, 0.066, 0.050, 0.041, 0.025).
- Authors' TR vs TS sets told apart *within the same diagnosis* (L2 LR, 5-fold): BC AUC 1.000, NC AUC 0.506. High values mean the two sets were measured as separate batches.

## E1. Breast cancer vs non-cancer, stratified 5-fold CV x3 (3966 sera)

| Model | AUC | Balanced accuracy (p ≥ 0.5) | Sensitivity at 95% specificity |
|---|---|---|---|
| L2 logistic regression | 1.000 ± 0.000 | 0.998 ± 0.000 | 1.000 ± 0.000 |
| L1 logistic regression (sparse) | 1.000 ± 0.000 | 0.993 ± 0.001 | 0.999 ± 0.000 |
| LightGBM | 1.000 ± 0.000 | 0.995 ± 0.001 | 0.999 ± 0.000 |
| Control: L2 LR on shuffled labels | 0.517 ± 0.000 | 0.505 ± 0.000 | 0.058 ± 0.000 |

## E2. Authors' own split (fit on TR, test on TS)

Train: BC 74, NC 1343. Test: BC 1206, NC 1343. L2 LR: AUC 0.506, balanced accuracy 0.510, sensitivity at 95% specificity 0.072.

## E3. Confound probes: is it cancer or the collection setting?

The non-cancer (NC) sera and the cancer sera may come from different settings (for example, a check-up clinic vs a cancer hospital). Benign breast disease (BBD) and prostate disease (PD) sera are non-cancer people seen in hospital, so they probe this.

| Probe | Result |
|---|---|
| Held-out NC called cancer (CV) | 0.002 |
| Held-out BC called cancer (CV) | 0.998 |
| BBD called cancer by the BC-vs-NC model (n=54) | 1.000 (median p 1.000) |
| PD called cancer by the BC-vs-NC model (n=93) | 1.000 (median p 1.000) |
| AUC held-out BC vs BBD, same BC-vs-NC model | 0.435 |
| BC vs BBD trained directly, 5-fold CV x3 | AUC 0.699 ± 0.010 |
| 'Site' classifier: hospital non-cancer (BBD+PD) vs NC, CV | AUC 1.000 ± 0.000 |

## E4. Hemolysis check

Rank of red-blood-cell miRNAs among all features by |mean L2 coefficient|: hsa-miR-451a #287, hsa-miR-486-5p #467, hsa-miR-92a-3p #295.
Hemolysis index (miR-451a minus miR-23a-3p, log2): mean BC 0.38, NC 0.01; AUC of the index alone for BC vs NC 0.605; correlation with the model's held-out score 0.129.

## E5. What the model uses

Top 25 miRNAs by mean L2-LR coefficient across the 15 CV fits (positive = higher in breast cancer sera):

| miRNA           |   mean_coef |    sd | sign_stable_15_folds   |   detected_frac |
|:----------------|------------:|------:|:-----------------------|----------------:|
| hsa-miR-5698    |      -0.448 | 0.047 | True                   |            0.97 |
| hsa-miR-6785-5p |      -0.352 | 0.018 | True                   |            1    |
| hsa-miR-5100    |       0.337 | 0.027 | True                   |            1    |
| hsa-miR-6771-5p |      -0.329 | 0.023 | True                   |            1    |
| hsa-miR-1587    |      -0.28  | 0.026 | True                   |            0.86 |
| hsa-miR-4783-3p |       0.273 | 0.016 | True                   |            1    |
| hsa-miR-3197    |       0.273 | 0.025 | True                   |            1    |
| hsa-miR-6721-5p |       0.268 | 0.013 | True                   |            0.99 |
| hsa-miR-8071    |      -0.267 | 0.015 | True                   |            0.99 |
| hsa-miR-6803-5p |       0.265 | 0.019 | True                   |            1    |
| hsa-miR-4253    |       0.263 | 0.016 | True                   |            0.87 |
| hsa-miR-6727-5p |      -0.257 | 0.023 | True                   |            1    |
| hsa-miR-6869-5p |      -0.25  | 0.012 | True                   |            1    |
| hsa-miR-4734    |       0.244 | 0.015 | True                   |            1    |
| hsa-miR-4463    |      -0.244 | 0.025 | True                   |            1    |
| hsa-miR-6787-5p |       0.24  | 0.013 | True                   |            1    |
| hsa-miR-6875-5p |       0.235 | 0.036 | True                   |            1    |
| hsa-miR-4257    |      -0.234 | 0.019 | True                   |            1    |
| hsa-miR-1233-5p |       0.232 | 0.017 | True                   |            1    |
| hsa-miR-1469    |       0.232 | 0.012 | True                   |            1    |
| hsa-miR-4758-5p |       0.231 | 0.014 | True                   |            1    |
| hsa-miR-1307-3p |       0.229 | 0.012 | True                   |            1    |
| hsa-miR-8073    |       0.228 | 0.012 | True                   |            0.99 |
| hsa-miR-149-3p  |       0.226 | 0.018 | True                   |            1    |
| hsa-miR-6794-5p |       0.226 | 0.016 | True                   |            1    |

LightGBM mean |SHAP| top 15 (600 random sera): hsa-miR-1307-3p (1.586), hsa-miR-8073 (1.522), hsa-miR-6787-5p (0.946), hsa-miR-1228-5p (0.826), hsa-miR-92a-2-5p (0.646), hsa-miR-4253 (0.583), hsa-miR-4783-3p (0.513), hsa-miR-1246 (0.391), hsa-miR-6822-5p (0.252), hsa-miR-1233-5p (0.185), hsa-miR-320b (0.184), hsa-miR-6766-5p (0.182), hsa-miR-30d-5p (0.179), hsa-miR-6816-5p (0.157), hsa-miR-1238-5p (0.146).

## Caveats

- One country, one array platform, one lab (Toray / NCC). There is no external cohort yet.
- GEO gives no age or sex. If the non-cancer group includes men or a different age mix, the model could partly learn that instead of cancer.
- The cancer and control sera may differ in collection site and storage time; E3 tests this only partly (BBD n=54, PD n=93).
- Research baseline, not clinical validation.

Runtime 385 s. Script: scripts/blood_mirna.py.

## Interpretation (written after reading the numbers above)
- **The perfect cancer vs non-cancer score (AUC 1.000) is not a cancer signal.**
  - The first unsupervised principal component, 46% of all variance, already separates the groups.
  - Every hospital non-cancer serum (benign breast disease, prostate disease) is called "cancer".
  - A classifier separates hospital non-cancer from non-cancer controls perfectly.
  - A model fitted on the authors' training batch is at chance on their test batch (AUC 0.506), because their two sets of cancer sera were measured as separate batches (TR vs TS cancers: AUC 1.000).
  - The model therefore learns **where and how the serum was collected and measured**, not whether the person has cancer.
- **The comparison that holds collection setting roughly constant is breast cancer vs benign breast disease, both hospital patients.** It gives **AUC 0.70**, and only 54 benign sera are available. That is the honest estimate of the serum-miRNA cancer signal in this dataset.
- **Consequence for the system:** GSE73002's cancer vs non-cancer model must not be used as a blood test. A blood expert needs controls collected the same way as the cases, or validation across batches.
