# Image + omics results (CHIEF slide features, CPU)

Same patients and folds as results.md. Research baselines on TCGA, not clinical validation.

## subtype_label: 735 patients with slides | classes {'HR+/HER2-': 457, 'HER2+': 165, 'TNBC': 113}
- omics_expr                 bal_acc 0.765 | macro_f1 0.747 | auc 0.872
- omics_early                bal_acc 0.796 | macro_f1 0.787 | auc 0.888
- img_meanpool               bal_acc 0.608 | macro_f1 0.576 | auc 0.761
- img_abmil                  bal_acc 0.606 | macro_f1 0.569 | auc 0.765
- joint_meanpool_omics       bal_acc 0.765 | macro_f1 0.760 | auc 0.889
- late_fusion_abmil+omics    bal_acc 0.774 | macro_f1 0.759 | auc 0.888
- late_fusion_abmil+expr     bal_acc 0.756 | macro_f1 0.740 | auc 0.873

## histology_label: 814 patients with slides | classes {'ductal': 675, 'lobular': 139}
- omics_expr                 bal_acc 0.846 | macro_f1 0.837 | auc 0.917 | pr_auc 0.743
- omics_early                bal_acc 0.836 | macro_f1 0.831 | auc 0.913 | pr_auc 0.732
- img_meanpool               bal_acc 0.848 | macro_f1 0.806 | auc 0.922 | pr_auc 0.770
- img_abmil                  bal_acc 0.849 | macro_f1 0.797 | auc 0.930 | pr_auc 0.757
- joint_meanpool_omics       bal_acc 0.857 | macro_f1 0.852 | auc 0.939 | pr_auc 0.809
- late_fusion_abmil+omics    bal_acc 0.884 | macro_f1 0.873 | auc 0.955 | pr_auc 0.824
- late_fusion_abmil+expr     bal_acc 0.883 | macro_f1 0.870 | auc 0.953 | pr_auc 0.829
