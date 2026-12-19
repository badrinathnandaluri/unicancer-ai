# Mammography external test: DMID-trained models on MIAS (UK, digitised film)

MIAS: 322 films of 161 women; image labels: normal 207, benign 63, malignant 52. Films rotated to portrait and resized to 1500 px tall (as the app does with uploads), then the same tile pipeline as DMID (median 15 tiles per image). Nothing was fitted on MIAS.

## X1. Image level (app model mammo_v1, trained on all DMID images)

| Task | n (pos / neg) | AUC (95% CI) |
|---|---|---|
| Cancer in the image (malignant vs normal + benign) | 52 / 270 | 0.524 (0.431-0.611) |
| Per woman (max over left and right) | 52 / 109 | 0.484 |
| Any finding vs normal (same score) | 115 / 207 | 0.530 |

Calls at p >= 0.5: malignant images 0.65 called cancer; normal images 0.62; benign 0.68.

Pointing: top tile overlaps the malignant finding in 0.245 of 49 malignant images (random breast tile 0.178).

## X2. Finding level (ROI model trained on all DMID findings)

MIAS findings with a centre: 117 (51 malignant, 66 benign).

| Predictor | AUC |
|---|---|
| ROI image features (LR, fitted on DMID) | 0.712 (0.608-0.812) |
| Radiologist's finding type alone (fitted on DMID) | 0.598 |

## Caveats

- MIAS is 1990s screen-film digitised at 50 um; DMID is modern full-field digital. A drop is expected and is the point of the test.
- Resizing by the long side assumes similar physical pixel sizes; MIAS has some smaller films (suffix s/m), so scale varies.
- 52 malignant images and 161 women: wide confidence intervals.

Runtime 1598 s. Script: scripts/mammo_mias.py.

## Interpretation (written after the run)

- **The whole-mammogram model does not transfer from DMID (modern digital, India) to MIAS (1990s film, UK).**
  - AUC 0.52 at the app's upload scale; 0.54 at matched physical pixel size (`results_mammo_mias_phys.md`; corrected run, see below). Scale is not the main cause.
  - Most normal films are called cancer (62–74%): the score has shifted wholesale on the new image type.
  - The tile map points only weakly at the cancer: top tile 0.25 vs 0.18 for a random tile at the upload scale, 0.39 vs 0.27 at matched scale.
  - Correction (19 Dec, 08:25): the first matched-scale run stretched the films vertically by 1.4x (height forced to 1500 px). It reported AUC 0.56 and pointing 0.18; the corrected run gives AUC 0.54 and pointing 0.39 vs 0.27.
- **The marked-finding model does better** (AUC 0.71, against 0.60 for the radiologist's finding type alone). Looking only at the lesion removes much of the site and film signal. This matches the ultrasound result (lesion crop 0.77 vs whole image 0.66 on unseen hospitals).
- **Consequence for the app:**
  - The whole-image mammogram score must not be trusted on film or on other hospitals' images until a digital external test (CMMD) says otherwise.
  - Its likelihood ratio in the fusion is calibrated on these external scores, not on the internal cross-validation.
