# Image + omics results (CHIEF slide features, CPU)

Same patients and folds as results.md. Research baselines on TCGA, not clinical validation.

## subtype_label: 735 patients with slides | classes {'HR+/HER2-': 457, 'HER2+': 165, 'TNBC': 113}
- omics_expr                 bal_acc 0.743 | macro_f1 0.732 | auc 0.872
- omics_early                bal_acc 0.782 | macro_f1 0.774 | auc 0.890
- img_meanpool               bal_acc 0.620 | macro_f1 0.587 | auc 0.775
- img_abmil                  bal_acc 0.582 | macro_f1 0.555 | auc 0.749
- joint_meanpool_omics       bal_acc 0.778 | macro_f1 0.764 | auc 0.891
- late_fusion_abmil+omics    bal_acc 0.769 | macro_f1 0.754 | auc 0.886
- late_fusion_abmil+expr     bal_acc 0.747 | macro_f1 0.727 | auc 0.870

## histology_label: 814 patients with slides | classes {'ductal': 675, 'lobular': 139}
- omics_expr                 bal_acc 0.835 | macro_f1 0.841 | auc 0.909 | pr_auc 0.742
- omics_early                bal_acc 0.831 | macro_f1 0.831 | auc 0.907 | pr_auc 0.742
- img_meanpool               bal_acc 0.853 | macro_f1 0.815 | auc 0.928 | pr_auc 0.776
- img_abmil                  bal_acc 0.859 | macro_f1 0.823 | auc 0.931 | pr_auc 0.773
- joint_meanpool_omics       bal_acc 0.845 | macro_f1 0.852 | auc 0.938 | pr_auc 0.804
- late_fusion_abmil+omics    bal_acc 0.850 | macro_f1 0.847 | auc 0.957 | pr_auc 0.834
- late_fusion_abmil+expr     bal_acc 0.851 | macro_f1 0.855 | auc 0.957 | pr_auc 0.840
