# Mammography external test: DMID-trained model on CMMD (China, digital)

CMMD breasts with a label and downloaded images: 1872 (1316 malignant, 556 benign) from 1775 women; 3744 images. Images resized to DMID's physical pixel size (0.2 mm), same tile pipeline (median 4 tiles per image). Model: mammo_v1 (trained on all DMID, malignant vs normal + benign). Every CMMD breast has a biopsied lesion, so this is malignant vs benign only. Nothing was fitted on CMMD.

| Level | n (malignant / benign) | AUC (95% CI) |
|---|---|---|
| Breast (mean of its views) | 1316 / 556 | 0.608 (0.580-0.635) |
| Image | 2632 / 1112 | 0.588 |
| Breast, lesion type 'mass' | 737 / 412 | 0.601 |
| Breast, lesion type 'calcification' | 198 / 64 | 0.619 |
| Breast, lesion type 'both' | 381 / 80 | 0.606 |
| Reference: age alone | 1316 / 556 | 0.681 |

Calls at p >= 0.5: malignant breasts 0.98 called cancer, benign 0.95.

Mean score of malignant breasts by molecular subtype: HER2-enriched 0.88 (n=135), Luminal A 0.87 (n=152), Luminal B 0.87 (n=376), triple negative 0.86 (n=86)

## Caveats

- No normal breasts in CMMD: specificity against healthy women cannot be measured here.
- Benign lesions in CMMD were biopsied, so they looked suspicious to radiologists: the hardest benign cases.
- Calcifications are mostly invisible at 0.2 mm pixels; the tile model sees masses and density.
- Age differs between malignant and benign women; the age-alone row shows how much that alone explains.

Runtime 8308 s. Script: scripts/mammo_cmmd.py.

## Interpretation (written after the run)

- **Digital images from another country:**
  - The DMID-trained model ranks malignant above benign lesions only weakly on CMMD: breast-level AUC 0.61 (0.58–0.64).
  - That is better than on UK film (MIAS 0.52) but below the woman's age alone (0.68), and far below its in-hospital 0.83.
  - Mass and calcification breasts behave alike (0.60–0.62).
- **The score is shifted, as on MIAS:** 95% of benign breasts get p ≥ 0.5. Its raw probabilities cannot be used at another site; only the ranking carries a little information.
- **The task here is harder than DMID's.** All CMMD benign lesions were biopsied because they looked suspicious, while DMID's negatives include normal images. This is the diagnostic question (is this lesion cancer?), not screening.
- **Consequence:** the whole-image mammogram stays a weak module. In the fusion its LR is calibrated on external scores (MIAS) and stays close to 1. `mammo_multisite.py` tests whether training on several sites helps, as it did for ultrasound.
