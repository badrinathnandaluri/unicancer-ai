# Tissue expert: lymph-node metastasis on whole slides (CAMELYON17)

Data: CAMELYON17 training set, 5 Dutch hospitals x 20 patients x 5 lymph-node slides (498 slides with features). Labels from the official stages.csv. Features: ImageNet ResNet50 (1024-d) per tissue patch, from HF Dearcat/CPathPatchFeature; PCA to 128-d keeps 96.0% of variance (fitted without labels). Validation: **leave-one-hospital-out** — every score below comes from a model that never saw that hospital.

Slide counts: itc 36, macro 86, micro 59, negative 317.

## C1. Slide level: metastasis (micro or macro) vs negative

| Model | AUC per held-out hospital (0..4) | Pooled AUC | Balanced acc. (p ≥ 0.5) | ITC slides called positive |
|---|---|---|---|---|
| mean-pool LR | 0.801, 0.597, 0.627, 0.827, 0.927 | 0.744 | 0.654 | 0.306 (n=36) |
| max-pool LR | 0.870, 0.634, 0.641, 0.865, 0.911 | 0.733 | 0.674 | 0.167 (n=36) |
| ABMIL | 0.981, 0.913, 0.961, 0.984, 0.969 | 0.954 | 0.892 | 0.056 (n=36) |

ABMIL sensitivity at p ≥ 0.5: macro 0.988, micro 0.695; specificity on negative slides 0.915.

## C2. Patient level (any node with metastasis; score = most suspicious node)

100 patients, 65 with micro/macro metastasis in at least one node (ITC-only patients count as negative).

| Model | Patient AUC | Sensitivity | Specificity |
|---|---|---|---|
| mean-pool LR | 0.730 | 0.923 | 0.143 |
| max-pool LR | 0.711 | 0.785 | 0.486 |
| ABMIL | 0.952 | 0.923 | 0.714 |

## Caveats

- Lymph nodes of women who already have breast cancer: this detects spread (staging), not first diagnosis.
- Five hospitals, all in the Netherlands; scanners differ by hospital, which the leave-one-hospital-out test covers.
- PCA was fitted on patches from all hospitals without labels (unsupervised).
- Research baseline, not clinical validation.

Runtime 8505 s. Script: scripts/slides_camelyon.py.

## Comparison with CHIEF features (results_slides_camelyon17.md), written after both runs

| Features | ABMIL pooled AUC | Per-hospital range | Balanced acc. | Specificity (negative slides) | Patient AUC | Patient specificity |
|---|---|---|---|---|---|---|
| CHIEF (pathology foundation model, 768-d) | 0.950 | 0.904–0.995 | 0.861 | 0.835 | 0.938 | 0.457 |
| ResNet50 ImageNet (1024-d, truncated) | 0.954 | 0.913–0.984 | 0.892 | 0.915 | 0.952 | 0.714 |

- With attention pooling, the generic ImageNet features match the pathology foundation model on this task.
- The simple pooled linear models are much worse with ResNet50 (0.73–0.74 vs 0.79–0.88): the attention model is doing the work.
- The app uses the ResNet50 run: its patch order matches the CAMELYON17 patch coordinates, so its attention maps can be drawn, and its scores come from the same model.
