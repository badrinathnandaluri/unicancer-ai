# Tissue expert: lymph-node metastasis on whole slides (CAMELYON17)

Data: CAMELYON17 training set, 5 Dutch hospitals x 20 patients x 5 lymph-node slides (494 slides with features). Labels from the official stages.csv. Features: CHIEF (768-d) per tissue patch, from HF Dearcat/CPathPatchFeature; PCA to 128-d keeps 94.7% of variance (fitted without labels). Validation: **leave-one-hospital-out** — every score below comes from a model that never saw that hospital.

Slide counts: itc 36, macro 85, micro 57, negative 316.

## C1. Slide level: metastasis (micro or macro) vs negative

| Model | AUC per held-out hospital (0..4) | Pooled AUC | Balanced acc. (p ≥ 0.5) | ITC slides called positive |
|---|---|---|---|---|
| mean-pool LR | 0.868, 0.613, 0.810, 0.846, 0.921 | 0.786 | 0.702 | 0.250 (n=36) |
| max-pool LR | 0.938, 0.664, 0.832, 0.934, 0.983 | 0.877 | 0.767 | 0.194 (n=36) |
| ABMIL | 0.990, 0.904, 0.947, 0.995, 0.992 | 0.950 | 0.861 | 0.250 (n=36) |

ABMIL sensitivity at p ≥ 0.5: macro 0.988, micro 0.737; specificity on negative slides 0.835.

## C2. Patient level (any node with metastasis; score = most suspicious node)

100 patients, 65 with micro/macro metastasis in at least one node (ITC-only patients count as negative).

| Model | Patient AUC | Sensitivity | Specificity |
|---|---|---|---|
| mean-pool LR | 0.828 | 0.877 | 0.543 |
| max-pool LR | 0.846 | 0.892 | 0.429 |
| ABMIL | 0.938 | 0.923 | 0.457 |

## Caveats

- Lymph nodes of women who already have breast cancer: this detects spread (staging), not first diagnosis.
- Five hospitals, all in the Netherlands; scanners differ by hospital, which the leave-one-hospital-out test covers.
- PCA was fitted on patches from all hospitals without labels (unsupervised).
- Research baseline, not clinical validation.

Runtime 4594 s. Script: scripts/slides_camelyon.py.
