# Cancer vs healthy breast tissue: TCGA tumors + GTEx healthy donors (gene expression)

Data: UCSC Xena Toil hub (TCGA and GTEx processed by the same pipeline), log2(TPM+0.001), female samples only (GTEx breast is 99 male / 80 female; TCGA-BRCA is ~99% female).
Samples: TCGA tumor 1079, TCGA adjacent-normal 112, GTEx healthy 80. Genes: 15178 expressed (mean TPM > ~1, label-free), top-5000 by variance chosen inside each training fold.
Model: logistic regression; patient/donor-grouped stratified 5-fold CV x 3 repeats; mean ± sd over repeats.

| Exp | Question | Result |
|---|---|---|
| E1 | Can a model tell TCGA adjacent-normal from GTEx healthy? (both non-cancer) | AUC 1.000 ± 0.000, bal-acc 1.000 ± 0.000 |
| E2 | Naive idea: TCGA tumor vs GTEx healthy | AUC 1.000 ± 0.000, bal-acc 1.000 ± 0.000 |
| E2 control | Same with shuffled labels (should be ~0.5) | AUC 0.505 ± 0.034 |
| E3 | TCGA-only model (tumor vs adjacent-normal), internal | AUC 0.999 ± 0.000, bal-acc 0.996 ± 0.002 |
| E3 | ... applied to unseen GTEx healthy: share called cancer | 0.000 ± 0.000 (mean p 0.008 ± 0.000) |
| E3 | ... TCGA adjacent-normal (held out) called cancer | 0.003 ± 0.004 (mean p 0.012 ± 0.002) |
| E3 | ... separates held-out tumors from GTEx healthy | AUC 0.999 ± 0.000 |
| E3 | ... scores adjacent-normal higher than GTEx healthy | AUC 0.342 ± 0.011 (0.5 = same) |
| E4 | Naive model (tumor vs GTEx), internal | AUC 1.000 ± 0.000 |
| E4 | ... applied to held-out TCGA adjacent-normal: share called cancer | 0.729 ± 0.021 (mean p 0.667 ± 0.009) |
| E4 | ... separates tumors from TCGA adjacent-normal | AUC 0.997 ± 0.000 |

Top genes separating TCGA adjacent-normal from GTEx healthy (E1 model on all samples; + = higher in TCGA adjacent-normal):
HNRNPCP2 (+), EEF1A1P9 (+), EEF1A1P12 (+), RP11-175B9.3 (-), RPS2P55 (+), RP11-667K14.4 (+), FTH1P20 (+), RP11-138I1.4 (+), UBBP4 (-), SNRPGP10 (-), RP11-40C6.2 (+), HSPB1P1 (+), MEMO1P1 (+), AC144530.1 (+), HMGN1P37 (+)

Caveats: GTEx tissue is post-mortem and TCGA surgical; TCGA 'normal' is adjacent tissue from cancer patients; only 80 female GTEx donors; age not matched (not in the Toil phenotype); expression only (no GTEx breast slides flagged as available); one data source per class in E2/E4. Research baseline, not clinical validation.
Runtime 85s. Script: scripts/healthy_vs_cancer.py
