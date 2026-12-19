# Mammography external test: DMID-trained models on MIAS (UK, digitised film)

MIAS: 322 films of 161 women; image labels: normal 207, benign 63, malignant 52. Films rotated to portrait and downscaled 4x to DMID's physical pixel size (200 um), then the same tile pipeline as DMID (median 10 tiles per image). Nothing was fitted on MIAS.

## X1. Image level (app model mammo_v1, trained on all DMID images)

| Task | n (pos / neg) | AUC (95% CI) |
|---|---|---|
| Cancer in the image (malignant vs normal + benign) | 52 / 270 | 0.560 (0.466-0.640) |
| Per woman (max over left and right) | 52 / 109 | 0.532 |
| Any finding vs normal (same score) | 115 / 207 | 0.535 |

Calls at p >= 0.5: malignant images 0.75 called cancer; normal images 0.67; benign 0.65.

Pointing: top tile overlaps the malignant finding in 0.184 of 49 malignant images (random breast tile 0.186).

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

Runtime 1077 s. Script: scripts/mammo_mias.py.
