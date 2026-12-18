# Image-only cancer detection on open histology (Phikon features)

BreakHis: 7909 images, 81 patients, malignant 68.6% of images. 'Benign' = benign tumors, not healthy tissue.

## BreakHis malignant vs benign, patient-grouped 5-fold CV, 3 repeated splits
- img_auc    0.924 ± 0.007
- img_bal    0.856 ± 0.010
- pat_auc    0.950 ± 0.009
- pat_bal    0.893 ± 0.025
- auc_40x    0.913 ± 0.013
- auc_100x   0.922 ± 0.006
- auc_200x   0.937 ± 0.004
- auc_400x   0.922 ± 0.010

## Magnification shift: train 40x+100x -> test 200x+400x (and reverse), patients may overlap across magnifications by design of the dataset => optimistic
- train (40, 100) -> test (200, 400): auc 0.963 bal_acc 0.881
- train (200, 400) -> test (40, 100): auc 0.934 bal_acc 0.762

## External test on BACH 2018 (400 microscopy images, different lab/scanner/stain); model trained on ALL BreakHis, no BACH data used
- cancer vs Normal           auc 0.400 | mean prob by class: {'Normal': 0.95, 'Benign': 0.85, 'InSitu': 0.95, 'Invasive': 0.92}
- cancer vs Normal+Benign    auc 0.539 | mean prob by class: {'Normal': 0.95, 'Benign': 0.85, 'InSitu': 0.95, 'Invasive': 0.92}
- Invasive vs Normal         auc 0.380 | mean prob by class: {'Normal': 0.95, 'Benign': 0.85, 'InSitu': 0.95, 'Invasive': 0.92}
- InSitu vs Normal           auc 0.419 | mean prob by class: {'Normal': 0.95, 'Benign': 0.85, 'InSitu': 0.95, 'Invasive': 0.92}

## Within-BACH 5-fold CV, Normal vs cancer (image level; no patient ids => possible leakage, optimistic)
- auc 0.989 bal_acc 0.962
