# Mammography (DMID, India): is there a cancer in this mammogram, and where?

DMID: 510 digital mammograms (CC and MLO views). Image label from the findings in Metadata.xlsx: normal 200, benign 146, malignant 130, undefined 34. 'Undefined' images (findings of class N only) are left out of the cancer task.

Tiles: image downscaled 4x (to about 1188 x 1500 px), 224-px tiles over the breast (>= 40% breast), frozen ResNet50 (ImageNet) features; 4454 tiles, median 9 per image. Cross-validation: 5-fold x 3 repeats, grouped in blocks of 20 consecutive image numbers (the views of one woman are consecutive).

## M0. Label files

Metadata.xlsx vs the older Info.txt: image labels agree for 96.9% of images; 16 images differ (mostly 'not defined' in Info.txt that Metadata.xlsx calls malignant). Analyses use Metadata.xlsx; a sensitivity row drops the disagreeing images.

## M1. Image level

| Task | n (pos / neg) | Mean-pool LR | Max-pool LR | Attention MIL |
|---|---|---|---|---|
| A. cancer in the image (malignant vs normal + benign) | 130 / 346 | 0.826 ± 0.009 | 0.854 ± 0.006 | 0.731 ± 0.011 |
| B. any finding vs normal | 310 / 200 | 0.753 ± 0.003 | 0.751 ± 0.005 | 0.680 ± 0.026 |

Controls for task A (mean-pool LR unless stated):

- 95% CI of the repeat-0 out-of-fold AUC: 0.834 (0.793-0.870)
- shuffled labels: 0.489
- breast density alone (F / G / D): 0.433; view alone (CC/MLO, left/right): 0.548
- only images where both label files agree (n=462): 0.839 ± 0.006

## M1b. Does the explanation point at the cancer? (held-out malignant images)

Top tile overlaps a malignant finding's circle: mean-pool contribution map 0.578, attention MIL 0.461; a random breast tile would hit 0.391 (n = 128 images).

## M2. Finding level: is this marked finding malignant? (ROI crop, +25% margin)

n = 408 findings (155 malignant, 253 benign).

| Predictor | AUC |
|---|---|
| ROI image features (LR) | 0.860 ± 0.008 (repeat 0: 0.848, 95% CI 0.806-0.883) |
| Radiologist's finding type alone (CIRC / SPIC / MISC / CALC / ARCH / ASYM) | 0.883 |
| Both (type + image score, stacked; same folds, indicative) | 0.932 |

## Caveats

- One hospital (DMID, India); internal grouped cross-validation only. No external mammography test yet.
- No patient ids: grouping by blocks of consecutive images is a best effort against same-woman leakage.
- Downscaling by 4 hides most microcalcifications; the tile model sees masses and density patterns.
- Finding-level (M2) needs a reader to mark the finding first.

Runtime 2194 s. Script: scripts/mammo_dmid.py.
