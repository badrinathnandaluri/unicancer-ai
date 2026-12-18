# External test: TCGA-trained cancer-vs-normal-tissue model on GEO GSE58135

Train: TCGA-BRCA only (Toil), tumor vs adjacent normal, female; never fitted on GSE58135 or GTEx.
Test cohort GSE58135 (one lab, NCBI-processed RNA-seq TPM): {'tumor_er': 42, 'tumor_tnbc': 42, 'adjacent_er': 30, 'adjacent_tnbc': 21, 'healthy_mammoplasty': 5}. Cell lines excluded.
Genes: 13344 protein-coding genes (1:1 NCBI-Ensembl mapping, expressed in TCGA); TPM re-normalised within these genes for every sample; top-5000 variable genes (TCGA) -> scaling -> logistic regression.

Internal TCGA check with this gene set (patient-grouped 5-fold CV x 3): AUC 0.999 ± 0.000, bal-acc 0.996 ± 0.002.
GTEx healthy (80 women, never seen) called cancer: 0.000 (mean p 0.013).

| Metric on GSE58135 | A: TCGA scaling | B: GSE58135 standardised on its own |
|---|---|---|
| AUC tumor vs adjacent-uninvolved | 0.996 | 0.996 |
| AUC tumor vs reduction-mammoplasty (healthy) | 1.000 | 1.000 |
| AUC tumor vs all non-tumor | 0.997 | 0.996 |
| share called cancer: tumor_er (n=42) | 1.000 | 1.000 |
| share called cancer: tumor_tnbc (n=42) | 0.976 | 1.000 |
| share called cancer: adjacent_er (n=30) | 0.100 | 0.700 |
| share called cancer: adjacent_tnbc (n=21) | 0.048 | 0.667 |
| share called cancer: healthy_mammoplasty (n=5) | 0.000 | 0.400 |

Reduction-mammoplasty samples (healthy), p(cancer) A / B: 0.001 / 0.550, 0.000 / 0.371, 0.001 / 0.460, 0.000 / 0.170, 0.002 / 0.681

Top model genes (+ = pushes toward tumor, - = toward normal tissue): RPS10-NUDT3 (-), COL10A1 (+), HSD17B6 (+), BGN (+), PLPP4 (+), CTHRC1 (+), COMP (+), CES1 (-), CST2 (+), HBB (-), CST1 (+), CCN4 (+), MATN3 (+), P4HA3 (+), CLEC3B (-), HBA1 (-), LILRA5 (-), FNDC1 (+), HBA2 (-), KIF26B (+)

Caveats: different lab and pipeline; only 5 healthy (reduction-mammoplasty) samples; adjacent tissue is from cancer patients; variant B depends on the cohort's tumor/normal mix; expression only. Research baseline, not clinical validation.
Runtime 33s. Script: scripts/external_gse58135.py
