# Risk expert: 1-year breast cancer risk at a screening mammogram (BCSC)

Data: BCSC Risk Estimation Dataset v1: 2,392,998 screening mammograms from US women aged 35-84, 11,638 with breast cancer (invasive or DCIS) diagnosed within 1 year. Healthy women are the majority, so this is a person-level, population-based outcome. Model: logistic regression on one-hot risk factors, weighted by row counts. Fit on the official training rows, tested on the held-out rows.

- Held-out AUC: **0.639** (age group alone: 0.603). Risk factors only modestly rank women, which is typical: published risk models reach AUC 0.60-0.70.
- Calibration on held-out mammograms: expected 4.86 vs observed 4.80 cancers per 1,000.

| Risk decile | Mammograms | Expected per 1,000 | Observed per 1,000 |
|---|---|---|---|
| 1 | 59,781 | 2.01 | 1.76 |
| 2 | 59,704 | 2.66 | 2.16 |
| 3 | 59,872 | 3.11 | 3.14 |
| 4 | 59,520 | 3.56 | 3.51 |
| 5 | 60,041 | 4.06 | 3.85 |
| 6 | 59,795 | 4.64 | 4.63 |
| 7 | 59,784 | 5.33 | 5.37 |
| 8 | 59,714 | 6.15 | 6.40 |
| 9 | 59,695 | 7.27 | 7.12 |
| 10 | 59,953 | 9.79 | 10.07 |

Odds ratios relative to the lowest-risk level of each factor (adjusted for the others):

| Factor | Level | Odds ratio |
|---|---|---|
| Age group | 35-39 | 1.62 |
| Age group | 80-84 | 2.57 |
| Age group | 40-44 | 1.00 |
| Age group | 45-49 | 1.14 |
| Age group | 50-54 | 1.30 |
| Age group | 55-59 | 1.74 |
| Age group | 60-64 | 2.02 |
| Age group | 65-69 | 2.23 |
| Age group | 70-74 | 2.57 |
| Age group | 75-79 | 2.77 |
| Breast density (BI-RADS) | almost entirely fatty | 1.00 |
| Breast density (BI-RADS) | scattered fibroglandular | 1.58 |
| Breast density (BI-RADS) | heterogeneously dense | 2.34 |
| Breast density (BI-RADS) | extremely dense | 2.24 |
| Breast density (BI-RADS) | unknown | 2.18 |
| Race | White | 1.20 |
| Race | Asian/Pacific Islander | 1.00 |
| Race | Black | 1.15 |
| Race | Native American | 1.18 |
| Race | other/mixed | 1.30 |
| Race | unknown | 1.19 |
| Hispanic | no | 1.28 |
| Hispanic | yes | 1.00 |
| Hispanic | unknown | 1.21 |
| BMI | 10-24.99 | 1.00 |
| BMI | 25-29.99 | 1.12 |
| BMI | 30-34.99 | 1.18 |
| BMI | 35 or more | 1.27 |
| BMI | unknown | 1.07 |
| Age at first birth | under 30 | 1.00 |
| Age at first birth | 30 or older | 1.20 |
| Age at first birth | no births | 1.16 |
| Age at first birth | unknown | 1.08 |
| First-degree relatives with breast cancer | none | 1.09 |
| First-degree relatives with breast cancer | one | 1.43 |
| First-degree relatives with breast cancer | two or more | 1.79 |
| First-degree relatives with breast cancer | unknown | 1.00 |
| Previous breast procedure / biopsy | no | 1.00 |
| Previous breast procedure / biopsy | yes | 1.28 |
| Previous breast procedure / biopsy | unknown | 1.17 |
| Result of last mammogram | negative | 1.00 |
| Result of last mammogram | false positive | 1.80 |
| Result of last mammogram | unknown | 1.14 |
| Menopause | premenopausal | 1.00 |
| Menopause | postmenopausal (or age 55+) | 1.23 |
| Menopause | unknown | 1.18 |
| Surgical menopause | natural | 1.22 |
| Surgical menopause | surgical | 1.00 |
| Surgical menopause | unknown / not menopausal | 1.17 |
| Current hormone therapy | no | 1.00 |
| Current hormone therapy | yes | 1.19 |
| Current hormone therapy | unknown | 1.10 |

## Role in the system
This gives the **pre-test probability** for a woman before any test result: blood, imaging and tissue evidence then update it. It does not detect cancer; it says how likely cancer is in women like her.

## Caveats
- US screening population 1996-2002 era data; risk levels may differ in India or today.
- Ages 35-84 only. Factors are coded in groups; 'unknown' is a level.
- Research baseline, not clinical validation.

Codes verified against the BCSC data dictionary (https://www.bcsc-research.org/datasets/rfdataset/dataset). Citation: Barlow WE et al. Prospective breast cancer risk prediction model for women undergoing screening mammography. J Natl Cancer Inst 2006;98:1204-1214. Data collection and sharing was supported by the National Cancer Institute-funded Breast Cancer Surveillance Consortium (HHSN261201100031C); http://www.bcsc-research.org/.

Runtime 14 s. Script: scripts/risk_bcsc.py.
