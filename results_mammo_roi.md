# Mammography, finding level, across sites (marked finding: malignant or benign?)

ROI = square crop around the radiologist's finding circle (+25% margin), full resolution, 224 px; frozen ResNet50; standardised L2 logistic regression. DMID (India, digital): 408 findings (155 malignant), MIAS (UK, film): 117 findings (51 malignant).

| Trained on | Tested on | ROI image model AUC (95% CI) | Finding type alone (fitted on the training site) |
|---|---|---|---|
| DMID (India, digital) | MIAS (UK, film) | 0.712 (0.608-0.812) | 0.604 |
| MIAS (UK, film) | DMID (India, digital) | 0.556 (0.495-0.613) | 0.777 |

The final app model is trained on both sites; its honest performance is the cross-site rows above.

## Caveats

- Two sites only; MIAS is small (117 findings) and 1990s film.
- A reader must mark the finding first (centre and size).

Runtime 115 s. Script: scripts/mammo_roi_lodo.py.

## Interpretation (written after the run)

- **Training on DMID (408 findings, digital) transfers to MIAS film:** AUC 0.71. That is better than the radiologist's finding type learned on DMID (0.60).
- **Training on MIAS (117 film findings) does not transfer to DMID:** AUC 0.56, and its probabilities are extreme (often 0.00 or 1.00). On DMID the finding type alone does better (0.78).
- **The app model is trained on both sites.** Its demo cases are scored by the other site's model, so they show the honest cross-site behaviour, including confident mistakes.
