# Blood expert, second attempt: serum miRNA in GSE211692 (women only)

Data: GEO GSE211692 (NCC Japan, Toray 3D-Gene, GPL21263), 7329 women's sera, 2565 miRNAs detected in ≥ 50%. 2,871 sample titles are shared with GSE73002, so this is a re-analysis with richer metadata, not an independent cohort.

## G0. Groups (women)

| Group | n | median age | scan years |
|---|---|---|---|
| BC | 675 | 54 | 2015:602, 2018:73 |
| BENIGN | 238 | 51 | 2015:194, 2016:28, 2017:16 |
| NC_CHC | 52 | 69 | 2017:52 |
| NC_M | 530 | 79 | 2016:528, 2017:2 |
| NC_NB | 1613 | 78 | 2016:634, 2017:979 |
| NC_XA | 980 | 50 | 2015:790, 2016:190 |
| OTHER_CA | 3241 | 65 | 2015:1627, 2016:1480, 2017:134 |

## G1. Does each control source look like hospital patients?

AUC of a classifier separating the source from hospital benign-disease patients (women, 5-fold CV x3). Near 0.5 = indistinguishable (collected like hospital patients); near 1 = a separate collection or batch.

| Control source | n | AUC vs hospital benign | AUC vs breast cancer |
|---|---|---|---|
| CHC | 52 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| M | 530 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| NB | 1613 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| XA | 980 | 1.000 ± 0.000 | 1.000 ± 0.000 |

## G3-G5. Comparisons within hospital patients

| Comparison (women) | n | AUC (5-fold CV x3) |
|---|---|---|
| Breast cancer vs hospital benign disease | 675 vs 238 | 0.935 ± 0.001 |
| Breast cancer vs other cancers | 675 vs 3241 | 0.998 ± 0.000 |
| Any cancer vs hospital benign disease | 3916 vs 238 | 0.870 ± 0.008 |
| Age alone: breast cancer vs hospital benign | | 0.590 |

Age alone, breast cancer vs each control source: CHC 0.165, M 0.068, NB 0.072, XA 0.616.

## G6. Scan year (array run date) as a confound

| Comparison (women) | Year | n (BC vs other) | AUC within that year | AUC of scan year alone (all years) |
|---|---|---|---|---|
| Breast cancer vs hospital benign | 2015 | 602 vs 194 | 0.913 ± 0.003 | 0.623 |
| Breast cancer vs hospital benign | 2016 | 0 vs 28 | too few | 0.623 |
| Breast cancer vs hospital benign | 2017 | 0 vs 16 | too few | 0.623 |
| Breast cancer vs hospital benign | 2018 | 73 vs 0 | too few | 0.623 |
| Breast cancer vs other cancers | 2015 | 602 vs 1627 | 0.997 ± 0.000 | 0.771 |
| Breast cancer vs other cancers | 2016 | 0 vs 1480 | too few | 0.771 |
| Breast cancer vs other cancers | 2017 | 0 vs 134 | too few | 0.771 |
| Breast cancer vs other cancers | 2018 | 73 vs 0 | too few | 0.771 |

Hospital benign-disease women by type: benign disease in the bone and soft tissue 163, benign disease in the breast 31, benign disease in the ovary 28, extraparenchymal brain tumor and benign disease in the brain 16.

Runtime 52 s. Script: scripts/blood_gse211692.py.

## G7. Within single scan months (scripts/blood_gse211692_months.py, 2015 arrays, women)
All 602 breast-cancer arrays from 2015 sit on one chip lot (SH4Y) and were run in April–May 2015. Non-cancer controls were run in February–March, and other cancers from April to December.

| Month | Breast cancer vs hospital benign | Breast cancer vs other cancers |
|---|---|---|
| 2015-04 | 410 vs 20: AUC 0.608 | 410 vs 151: AUC 0.999 |
| 2015-05 | 192 vs 78: AUC 0.892 | 192 vs 173: AUC 0.963 |

## Interpretation
- **No control source matches the hospital patients.** All four (NB, M, XA, CHC) are perfectly separable from hospital benign-disease patients and from breast cancer (AUC 1.000). Every source is effectively a separate collection or batch. The same holds in GSE73002.
- **The within-hospital estimates are unstable.** Within single months, breast cancer vs hospital benign disease gives 0.61 in one month and 0.89 in the next. The very high breast-vs-other-cancer separation may reflect storage history (NCC Biobank breast sera were kept at −20 °C for up to 6 years) as much as biology, and the metadata cannot separate the two.
- **The one dataset built to avoid these problems finds no signal beyond age.** GSE255660 (prospective, same collection for cancer and benign) gives miRNA AUC 0.50–0.61 vs age 0.60.
- **Decision:** no serum-miRNA module is used as evidence in the UNICANCER system. This is documented as a negative result.
