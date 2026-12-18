# Cross-dataset diagnostics (BreakHis vs BACH, Phikon features)

- Dataset-identity classifier (BreakHis vs BACH from features, 5-fold): AUC 1.000  (1.0 = datasets trivially separable -> shortcut risk)
- BreakHis(M vs B) -> BACH(cancer vs Normal), raw features:               AUC 0.400
- same, each dataset z-scored with its OWN statistics (no labels used):   AUC 0.406
- BACH(cancer vs Normal) -> BreakHis(M vs B), raw:                        AUC 0.455
- same, per-dataset z-scoring:                                           AUC 0.461
