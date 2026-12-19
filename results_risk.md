# Risk expert: 1-year breast cancer risk at a screening mammogram (BCSC)

Data: BCSC Risk Estimation Dataset v1: 2,392,998 screening mammograms from US women aged 35-84, 11,638 with breast cancer (invasive or DCIS) diagnosed within 1 year. Healthy women are the majority, so this is a person-level, population-based outcome. Model: logistic regression on one-hot risk factors, weighted by row counts. Fit on the official training rows, tested on the held-out rows.

- Held-out AUC: **0.645** (age group alone: 0.604). Risk factors only modestly rank women, which is typical: published risk models reach AUC 0.60-0.70.
- Calibration on held-out mammograms: expected 4.88 vs observed 4.80 cancers per 1,000.
- v1.1: the solver now runs to convergence (tolerance 1e-10). The first version stopped early at the default tolerance 0.0001 (held-out AUC 0.639) and was miscalibrated in small age groups; see the age table.

| Risk decile | Mammograms | Expected per 1,000 | Observed per 1,000 |
|---|---|---|---|
| 1 | 59,785 | 1.67 | 1.56 |
| 2 | 59,644 | 2.36 | 2.33 |
| 3 | 59,898 | 2.93 | 2.77 |
| 4 | 59,810 | 3.51 | 3.16 |
| 5 | 59,642 | 4.10 | 3.87 |
| 6 | 59,909 | 4.74 | 5.36 |
| 7 | 59,813 | 5.46 | 5.27 |
| 8 | 59,786 | 6.29 | 6.05 |
| 9 | 59,783 | 7.46 | 7.66 |
| 10 | 59,789 | 10.22 | 9.99 |

Calibration within age groups (held-out mammograms, cancers per 1,000). 'Age only' is what the app returns when only the age is given: the average prediction over training women of that age.

| Age | Mammograms | Observed | First version (stopped early) | This fit | App, age only |
|---|---|---|---|---|---|
| 35-39 | 10,795 | 2.13 | 4.64 | 2.03 | 2.03 |
| 40-44 | 71,567 | 2.21 | 2.69 | 2.27 | 2.27 |
| 45-49 | 97,484 | 3.33 | 3.23 | 3.30 | 3.30 |
| 50-54 | 106,703 | 3.65 | 3.83 | 4.08 | 4.09 |
| 55-59 | 83,218 | 5.28 | 5.23 | 5.41 | 5.40 |
| 60-64 | 65,925 | 6.16 | 5.85 | 5.92 | 5.92 |
| 65-69 | 58,197 | 6.41 | 6.27 | 6.28 | 6.30 |
| 70-74 | 50,704 | 7.00 | 7.11 | 6.98 | 6.99 |
| 75-79 | 36,062 | 7.15 | 7.55 | 7.60 | 7.62 |
| 80-84 | 17,204 | 8.43 | 6.97 | 8.09 | 8.11 |

Odds ratios relative to the lowest-risk level of each factor (adjusted for the others):

| Factor | Level | Odds ratio |
|---|---|---|
| Age group | 35-39 | 1.00 |
| Age group | 80-84 | 5.95 |
| Age group | 40-44 | 1.20 |
| Age group | 45-49 | 1.85 |
| Age group | 50-54 | 2.45 |
| Age group | 55-59 | 3.58 |
| Age group | 60-64 | 4.07 |
| Age group | 65-69 | 4.45 |
| Age group | 70-74 | 5.05 |
| Age group | 75-79 | 5.56 |
| Breast density (BI-RADS) | almost entirely fatty | 1.00 |
| Breast density (BI-RADS) | scattered fibroglandular | 2.15 |
| Breast density (BI-RADS) | heterogeneously dense | 3.09 |
| Breast density (BI-RADS) | extremely dense | 3.48 |
| Breast density (BI-RADS) | unknown | 2.98 |
| Race | White | 1.75 |
| Race | Asian/Pacific Islander | 1.43 |
| Race | Black | 1.94 |
| Race | Native American | 1.00 |
| Race | other/mixed | 1.96 |
| Race | unknown | 1.85 |
| Hispanic | no | 1.30 |
| Hispanic | yes | 1.00 |
| Hispanic | unknown | 1.23 |
| BMI | 10-24.99 | 1.02 |
| BMI | 25-29.99 | 1.15 |
| BMI | 30-34.99 | 1.25 |
| BMI | 35 or more | 1.39 |
| BMI | unknown | 1.00 |
| Age at first birth | under 30 | 1.00 |
| Age at first birth | 30 or older | 1.20 |
| Age at first birth | no births | 1.18 |
| Age at first birth | unknown | 1.06 |
| First-degree relatives with breast cancer | none | 1.06 |
| First-degree relatives with breast cancer | one | 1.44 |
| First-degree relatives with breast cancer | two or more | 1.95 |
| First-degree relatives with breast cancer | unknown | 1.00 |
| Previous breast procedure / biopsy | no | 1.00 |
| Previous breast procedure / biopsy | yes | 1.29 |
| Previous breast procedure / biopsy | unknown | 1.11 |
| Result of last mammogram | negative | 1.00 |
| Result of last mammogram | false positive | 1.68 |
| Result of last mammogram | unknown | 1.18 |
| Menopause | premenopausal | 1.14 |
| Menopause | postmenopausal (or age 55+) | 1.00 |
| Menopause | unknown | 1.24 |
| Surgical menopause | natural | 1.15 |
| Surgical menopause | surgical | 1.00 |
| Surgical menopause | unknown / not menopausal | 1.03 |
| Current hormone therapy | no | 1.00 |
| Current hormone therapy | yes | 1.18 |
| Current hormone therapy | unknown | 1.16 |

## Role in the system
This gives the **pre-test probability** for a woman before any test result: blood, imaging and tissue evidence then update it. It does not detect cancer; it says how likely cancer is in women like her.

## Caveats
- US screening population 1996-2002 era data; risk levels may differ in India or today.
- Ages 35-84 only. Factors are coded in groups. 'Unknown' is a level in the registry (records missing); in the app a question left blank is instead averaged over training women with the same other answers.
- Research baseline, not clinical validation.

Codes verified against the BCSC data dictionary (https://www.bcsc-research.org/datasets/rfdataset/dataset). Citation: Barlow WE et al. Prospective breast cancer risk prediction model for women undergoing screening mammography. J Natl Cancer Inst 2006;98:1204-1214. Data collection and sharing was supported by the National Cancer Institute-funded Breast Cancer Surveillance Consortium (HHSN261201100031C); http://www.bcsc-research.org/.

Runtime 17 s. Script: scripts/risk_bcsc.py.
