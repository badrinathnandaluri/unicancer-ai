# Image + omics results (CHIEF slide features, CPU)

Same patients and folds as results.md. Research baselines on TCGA, not clinical validation.

## subtype_label: 735 patients with slides | classes {'HR+/HER2-': 457, 'HER2+': 165, 'TNBC': 113}
- omics_expr                 bal_acc 0.747 | macro_f1 0.734 | auc 0.871
- omics_early                bal_acc 0.768 | macro_f1 0.755 | auc 0.887
- img_meanpool               bal_acc 0.606 | macro_f1 0.578 | auc 0.772
- img_abmil                  bal_acc 0.595 | macro_f1 0.551 | auc 0.755
- joint_meanpool_omics       bal_acc 0.767 | macro_f1 0.760 | auc 0.891
- late_fusion_abmil+omics    bal_acc 0.772 | macro_f1 0.754 | auc 0.886
- late_fusion_abmil+expr     bal_acc 0.749 | macro_f1 0.728 | auc 0.871

## histology_label: 814 patients with slides | classes {'ductal': 675, 'lobular': 139}
- omics_expr                 bal_acc 0.836 | macro_f1 0.831 | auc 0.907 | pr_auc 0.729
- omics_early                bal_acc 0.830 | macro_f1 0.829 | auc 0.909 | pr_auc 0.731
- img_meanpool               bal_acc 0.825 | macro_f1 0.793 | auc 0.930 | pr_auc 0.773
- img_abmil                  bal_acc 0.857 | macro_f1 0.800 | auc 0.926 | pr_auc 0.777
- joint_meanpool_omics       bal_acc 0.840 | macro_f1 0.841 | auc 0.936 | pr_auc 0.795
- late_fusion_abmil+omics    bal_acc 0.874 | macro_f1 0.868 | auc 0.956 | pr_auc 0.838
- late_fusion_abmil+expr     bal_acc 0.862 | macro_f1 0.857 | auc 0.954 | pr_auc 0.838
