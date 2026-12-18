# Baseline results (CPU, 5-fold CV, seed 42)

Research baselines on TCGA-BRCA. Not clinical validation. Same patients for every model within a task.

## Task 1: tumor vs normal-tissue (RNA expression only)
- all tumors (1095) vs normals (113), patient-grouped: bal_acc 0.995 | macro_f1 0.977 | auc 0.999 | pr_auc 0.991
- paired subset: 113 patients, tumor vs own normal: bal_acc 0.991 | macro_f1 0.991 | auc 1.000 | pr_auc 1.000
- Note: tumor vs normal tissue separates easily in TCGA; a high score is expected and is not by itself impressive.
  Normal samples are adjacent tissue from cancer patients, not healthy people.

## Task 2: molecular subtype (HR+/HER2-, HER2+, TNBC); clinical excludes receptor status
- patients: 762 | classes: {'HR+/HER2-': 474, 'HER2+': 171, 'TNBC': 117}
- expression             bal_acc 0.762 | macro_f1 0.749 | auc 0.875
- copy_number            bal_acc 0.658 | macro_f1 0.652 | auc 0.792
- mutation               bal_acc 0.408 | macro_f1 0.409 | auc 0.610
- clinical               bal_acc 0.449 | macro_f1 0.402 | auc 0.584
- late fusion (omics)    bal_acc 0.730 | macro_f1 0.733 | auc 0.866
- early fusion (omics)   bal_acc 0.792 | macro_f1 0.785 | auc 0.890
- late fusion (all)      bal_acc 0.717 | macro_f1 0.718 | auc 0.859

## Task 3: stage early (I-II) vs late (III-IV); clinical excludes T/N/M/stage to avoid leakage
- patients: 918 | classes: {'early': 696, 'late': 222}
- expression             bal_acc 0.573 | macro_f1 0.577 | auc 0.642 | pr_auc 0.383
- copy_number            bal_acc 0.522 | macro_f1 0.517 | auc 0.525 | pr_auc 0.280
- mutation               bal_acc 0.495 | macro_f1 0.493 | auc 0.501 | pr_auc 0.242
- clinical               bal_acc 0.551 | macro_f1 0.540 | auc 0.516 | pr_auc 0.254
- late fusion (omics)    bal_acc 0.565 | macro_f1 0.569 | auc 0.595 | pr_auc 0.337
- early fusion (omics)   bal_acc 0.575 | macro_f1 0.579 | auc 0.624 | pr_auc 0.343
- late fusion (all)      bal_acc 0.565 | macro_f1 0.569 | auc 0.597 | pr_auc 0.339

## Task 4: histology ductal vs lobular; clinical excludes histology
- patients: 843 | classes: {'ductal': 695, 'lobular': 148}
- expression             bal_acc 0.845 | macro_f1 0.840 | auc 0.915 | pr_auc 0.757
- copy_number            bal_acc 0.678 | macro_f1 0.597 | auc 0.726 | pr_auc 0.295
- mutation               bal_acc 0.781 | macro_f1 0.796 | auc 0.856 | pr_auc 0.683
- clinical               bal_acc 0.655 | macro_f1 0.602 | auc 0.700 | pr_auc 0.387
- late fusion (omics)    bal_acc 0.850 | macro_f1 0.852 | auc 0.925 | pr_auc 0.785
- early fusion (omics)   bal_acc 0.845 | macro_f1 0.836 | auc 0.910 | pr_auc 0.741
- late fusion (all)      bal_acc 0.843 | macro_f1 0.847 | auc 0.927 | pr_auc 0.815

## Reference: subtype with expression only on the larger set (892 patients): bal_acc 0.752 | macro_f1 0.746 | auc 0.881

## Caveat on mutation
Only patients with at least one mutation record are used in the mutation/fusion rows; patients with no record are excluded because absence may mean 'not sequenced'.
