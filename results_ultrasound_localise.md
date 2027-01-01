# Ultrasound lesion finder: can the system find the lesion itself?

Until now a reader had to draw a box around the lesion. Here a small segmentation head on frozen ResNet50 features (layer3, 384 px input, 24 x 24 grid, PCA 256 fitted on the training hospitals) finds it. Every number below is on a hospital the finder never saw (trained on the other two). Settings were fixed in advance: 20 epochs, AdamW 1e-3, BCE + Dice, threshold 0.5.

## Where is the lesion? (lesion images, against the radiologist's outline)

| Held-out hospital | Lesion images | Median IoU with the radiologist's box | IoU ≥ 0.5 | IoU ≥ 0.3 | Most likely cell on the lesion (chance) | Nothing above 0.5 |
|---|---|---|---|---|---|---|
| BUSI (Egypt) | 647 | 0.56 | 58% | 72% | 86% (12%) | 2% |
| BrEaST (Poland) | 252 | 0.60 | 61% | 74% | 87% (9%) | 2% |
| BUS-BRA (Brazil) | 1875 | 0.43 | 39% | 68% | 89% (12%) | 2% |

## Is there a lesion at all? (BUSI, the only hospital with normal images; finder trained on Poland + Brazil)

Maximum lesion probability as the score: AUC 0.828 for lesion images (647) vs normal images (133). At the 0.5 threshold, 86% of normal images get a 'lesion found' and 2% of lesion images get none.

## End to end: does the found box give the same answer as the radiologist's box?

The found box is cropped exactly like a reader's box (square, 25% margin) and scored by the lesion classifier that never saw that hospital. Patient level (mean over a patient's images). Difference = found − radiologist, with a paired bootstrap 95% CI over patients.

| Held-out hospital | Patients (malignant) | AUC, radiologist's box | AUC, found box | Difference (95% CI) |
|---|---|---|---|---|
| BUSI (Egypt) | 647 (210) | 0.884 | 0.834 | -0.050 (-0.077 to -0.022) |
| BrEaST (Poland) | 252 (98) | 0.778 | 0.714 | -0.064 (-0.111 to -0.017) |
| BUS-BRA (Brazil) | 1064 (342) | 0.795 | 0.753 | -0.041 (-0.064 to -0.019) |

Runtime 6896 s. Script: scripts/us_localise.py. Per-image results: logs/us_localise_images.csv.
