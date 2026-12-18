# Image + omics results (CHIEF slide features, CPU)

Same patients and folds as results.md. Research baselines on TCGA, not clinical validation.

## subtype_label: 735 patients with slides | classes {'HR+/HER2-': 457, 'HER2+': 165, 'TNBC': 113}
- omics_expr                 bal_acc 0.769 | macro_f1 0.754 | auc 0.875
- omics_early                bal_acc 0.787 | macro_f1 0.777 | auc 0.888
- img_meanpool               bal_acc 0.568 | macro_f1 0.543 | auc 0.765
- img_abmil                  bal_acc 0.601 | macro_f1 0.577 | auc 0.772
- joint_meanpool_omics       bal_acc 0.760 | macro_f1 0.752 | auc 0.892
- late_fusion_abmil+omics    bal_acc 0.773 | macro_f1 0.759 | auc 0.886
- late_fusion_abmil+expr     bal_acc 0.744 | macro_f1 0.731 | auc 0.874

## histology_label: 814 patients with slides | classes {'ductal': 675, 'lobular': 139}
- omics_expr                 bal_acc 0.837 | macro_f1 0.845 | auc 0.906 | pr_auc 0.727
- omics_early                bal_acc 0.837 | macro_f1 0.840 | auc 0.910 | pr_auc 0.734
- img_meanpool               bal_acc 0.824 | macro_f1 0.787 | auc 0.921 | pr_auc 0.767
- img_abmil                  bal_acc 0.834 | macro_f1 0.817 | auc 0.934 | pr_auc 0.770
- joint_meanpool_omics       bal_acc 0.837 | macro_f1 0.846 | auc 0.936 | pr_auc 0.792
- late_fusion_abmil+omics    bal_acc 0.858 | macro_f1 0.860 | auc 0.953 | pr_auc 0.841
- late_fusion_abmil+expr     bal_acc 0.848 | macro_f1 0.853 | auc 0.954 | pr_auc 0.844
