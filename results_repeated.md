# Repeated-CV results (4 different 5-fold splits: main + rep1-3), mean ± sd across splits

Same patients, CHIEF slide features, omics = top-5000 expression + CNV + mutation. TCGA research baseline, not clinical validation.

## subtype_label (735 patients)
| model | bal_acc | macro_f1 | auc | per-split bal_acc |
|---|---|---|---|---|
| omics_expr | 0.756 ± 0.013 | 0.742 ± 0.011 | 0.872 ± 0.002 | 0.765, 0.769, 0.747, 0.743 |
| omics_early | 0.783 ± 0.012 | 0.773 ± 0.013 | 0.888 ± 0.001 | 0.796, 0.787, 0.768, 0.782 |
| img_meanpool | 0.601 ± 0.023 | 0.571 ± 0.019 | 0.768 ± 0.006 | 0.608, 0.568, 0.606, 0.620 |
| img_abmil | 0.596 ± 0.010 | 0.563 ± 0.012 | 0.760 ± 0.010 | 0.606, 0.601, 0.595, 0.582 |
| joint_meanpool_omics | 0.767 ± 0.008 | 0.759 ± 0.005 | 0.891 ± 0.001 | 0.765, 0.760, 0.767, 0.778 |
| late_fusion_abmil+omics | 0.772 ± 0.002 | 0.757 ± 0.003 | 0.887 ± 0.001 | 0.774, 0.773, 0.772, 0.769 |
| late_fusion_abmil+expr | 0.749 ± 0.005 | 0.731 ± 0.006 | 0.872 ± 0.002 | 0.756, 0.744, 0.749, 0.747 |

## histology_label (814 patients)
| model | bal_acc | macro_f1 | auc | per-split bal_acc |
|---|---|---|---|---|
| omics_expr | 0.838 ± 0.005 | 0.839 ± 0.006 | 0.910 ± 0.005 | 0.846, 0.837, 0.836, 0.835 |
| omics_early | 0.834 ± 0.004 | 0.833 ± 0.005 | 0.910 ± 0.003 | 0.836, 0.837, 0.830, 0.831 |
| img_meanpool | 0.837 ± 0.015 | 0.800 ± 0.013 | 0.925 ± 0.004 | 0.848, 0.824, 0.825, 0.853 |
| img_abmil | 0.850 ± 0.011 | 0.809 ± 0.013 | 0.930 ± 0.003 | 0.849, 0.834, 0.857, 0.859 |
| joint_meanpool_omics | 0.845 ± 0.009 | 0.848 ± 0.005 | 0.937 ± 0.001 | 0.857, 0.837, 0.840, 0.845 |
| late_fusion_abmil+omics | 0.867 ± 0.015 | 0.862 ± 0.011 | 0.955 ± 0.002 | 0.884, 0.858, 0.874, 0.850 |
| late_fusion_abmil+expr | 0.861 ± 0.016 | 0.859 ± 0.008 | 0.954 ± 0.002 | 0.883, 0.848, 0.862, 0.851 |

