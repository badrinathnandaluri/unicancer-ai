# Image + omics results (CHIEF slide features, CPU) [SMOKE TEST]

Same patients and folds as results.md. Research baselines on TCGA, not clinical validation.

## subtype_label: 120 patients with slides | classes {'HR+/HER2-': 80, 'TNBC': 21, 'HER2+': 19}
- omics_expr                 bal_acc 0.705 | macro_f1 0.684 | auc 0.904
- omics_early                bal_acc 0.733 | macro_f1 0.707 | auc 0.943
- img_meanpool               bal_acc 0.571 | macro_f1 0.521 | auc 0.758
- img_abmil                  bal_acc 0.438 | macro_f1 0.468 | auc 0.802
- joint_meanpool_omics       bal_acc 0.781 | macro_f1 0.760 | auc 0.939
- late_fusion_abmil+omics    bal_acc 0.733 | macro_f1 0.707 | auc 0.951
- late_fusion_abmil+expr     bal_acc 0.714 | macro_f1 0.705 | auc 0.931

## histology_label: 120 patients with slides | classes {'ductal': 102, 'lobular': 18}
- omics_expr                 bal_acc 0.835 | macro_f1 0.835 | auc 0.952 | pr_auc 0.794
- omics_early                bal_acc 0.895 | macro_f1 0.852 | auc 0.949 | pr_auc 0.628
- img_meanpool               bal_acc 0.873 | macro_f1 0.798 | auc 0.959 | pr_auc 0.862
- img_abmil                  bal_acc 0.713 | macro_f1 0.605 | auc 0.759 | pr_auc 0.460
- joint_meanpool_omics       bal_acc 0.956 | macro_f1 0.866 | auc 0.965 | pr_auc 0.689
- late_fusion_abmil+omics    bal_acc 0.873 | macro_f1 0.798 | auc 0.952 | pr_auc 0.783
- late_fusion_abmil+expr     bal_acc 0.824 | macro_f1 0.805 | auc 0.962 | pr_auc 0.848
