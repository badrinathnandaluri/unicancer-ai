# Drive review: `Explainability` folder (teammate code, read-only review)

Folder id 1QZ71rYAjn3ZluWBSEReiTyLuOo2YSKoz. Owner of all files: the teammate's Google account. Files copied into Drive 2026-04-28, last modified 2026-04-24/25. Nothing in Drive was modified. Notebooks were downloaded locally to the tool-results dir and parsed (code cells + text outputs; image blobs ignored).

Original teammate paths seen in code: `C:/Anish/Hackathons/Krithoathon/...` (a hackathon project), Drive path `MyDrive/Hackathons/Krithoathon/`. Referenced but NOT in this folder: `fusion/models/multimodal_fusion_final.pt`, `fusion/models/oral_cancer_model.h5`, `fusion/models/genomic_preprocessor.pkl`, `fusion/models/best_model_updated-1.keras`, `Explainability/macroscopic.weights.h5`, `Dataset1/`, `Dataset2/`, `oral_cancer_prediction_dataset.csv`, `genomic_dataset_200_samples.csv`.

IMPORTANT: this is an ORAL cancer project (OSCC histology + macroscopic oral photos + oral-cancer clinical survey table + gene table). It is not breast, and none of it uses CHIEF/Phikon features. Only the explainability techniques are relevant to us.

## 1. Per-file summary

| File | Purpose | Method | Libraries |
|---|---|---|---|
| fusion_model_explainability_colab.ipynb (2.3 KB) | Stub of the fusion demo: only 4 cells (markdown, imports, markdown, `MODEL_PATH = '../fusion/models/multimodal_fusion_final.pt'`). No explainer code, no outputs. | (intended) transformer attention | torch, sklearn, seaborn |
| fusion_explainability_demo.py (24.7 KB) | Full demo, 10 "cells": defines `FusionTransformer` and `FusionExplainer`, loads `multimodal_fusion_final.pt`, builds 3 hand-written fake patients, plots modality importance bars/heatmap. | CLS-to-modality-token attention from forward hooks on `layer.self_attn`, averaged over heads and layers, normalised to sum 1 | torch, numpy, pandas, sklearn, matplotlib, seaborn |
| genomic_shap_explainability.ipynb (13.7 KB) | SHAP for the "genomic" Keras model `oral_cancer_model.h5` on `genomic_dataset_200_samples.csv`: global mean abs SHAP CSV/bar, summary bar+dot plots, local SHAP for sample 0. | `shap.KernelExplainer` (80 background rows, 40 explained rows, nsamples=200) | shap, tensorflow/keras, sklearn, pandas |
| gradcam_attention_from_scratch.ipynb (11.4 KB) | Grad-CAM overlays for the microscopic (histology) Keras model `best_model_updated-1.keras` on `Dataset1/test/{OSCC,Normal}`, 30 images/class. Re-declares custom layers (`self_attention`, `SpatialAttention`, `SoftAttention`) to load the model. | Grad-CAM; layer chosen by name heuristic ('soft','spatial','multiply') else last 4D layer | tensorflow/keras, opencv, matplotlib |
| gradcam_macroscopic_colab.ipynb (11.3 KB) | Grad-CAM for the macroscopic image model on `Dataset2`: rebuilds EfficientNetB3 (imagenet, pooling='max', BN, Dense256 with L1/L2, Dropout .45, softmax 2), loads `macroscopic.weights.h5`, splits graph into 3 sub-models (input to last conv, last conv to backbone out, head). | Grad-CAM on last Conv2D of the backbone | tensorflow/keras, opencv |
| clinical_explainability_colab copy.ipynb (248 KB, 12 cells, executed locally on Windows .venv py3.13) | Explains clinical MLP `OralCancerNet` using weights from `model_weights.pth.zip`; global + "directional" table/plot; embedded PNG outputs. | Captum `IntegratedGradients` (baseline = train mean, n_steps=24, 400 test rows) | captum, torch, sklearn, pandas |
| model_weights.pth.zip (213,708 B) | Binary, not opened. Size is consistent with the clinical MLP (32-256-128-64-1, about 50k float32 params). Only the clinical notebook consumes it. Record only. | - | - |
| results_clinical/ | See section 4. | | |

## 2. Models/datasets assumed; real vs synthetic

- Fusion transformer (`fusion_explainability_demo.py` cell 2): 4 modality tokens + CLS (+ learnable `modality_pos`, 5 positions) into `nn.TransformerEncoder`. Inputs: micro embedding 512-d, macro embedding 512-d, clinical 16 raw features, gene 60 features (15 genes x {mut, CNV, log2, expr}: TP53, EGFR, CDKN2A, PIK3CA, CCND1, NOTCH1, KRAS, BRAF, PTEN, RB1, MYC, BRCA1, BRCA2, APC, ERBB2). Config comes from the checkpoint (`checkpoint['config']`, `best_val_acc`). Weights path `../fusion/models/multimodal_fusion_final.pt` (absent). This is the invalid fused model that combined unrelated sources into one "patient".
- Demo inputs are NOT real: `preprocess_patient` fills image embeddings with `np.random.randn(512)`; genes are a constant (0.5, -0.3, 0.2 for all 60 columns); 3 invented patients (India/Taiwan/USA).
- Genomic model: Keras `oral_cancer_model.h5`, tabular, CSV of only 200 samples (columns Patient_ID, Cancer_Status, Label + features), almost certainly synthetic. Absent; no executed outputs saved (cell 1 shows an interrupted pip install).
- Microscopic CNN: Keras `best_model_updated-1.keras`, input 224x224x3 raw 0-255 floats, 2 classes `{0:'OSCC',1:'Normal'}` (hard-coded, unverified). Dataset1 = histology images. No executed outputs retained.
- Macroscopic CNN: EfficientNetB3 transfer model, Dataset2 (oral photos), class names from sorted folder names. No executed outputs retained.
- Clinical MLP: PyTorch, 32 encoded features (Age scaled, 13 binary, Diet ordinal, Country one-hot x16). Table `oral_cancer_prediction_dataset.csv`: split 59,445 / 12,738 / 12,739 (70/15/15, seed 42), so 84,922 rows. Target "Oral Cancer (Diagnosis)". Dropped: ID, Treatment Type, 5-year survival, cost, lost workdays. This is the only part that ran with loaded weights.

## 3. Tied to invalid model, or generic/reusable?

- Fusion explainer: tied to the invalid fusion model and conceptually weak (section 5). Do not reuse code or conclusions. For our own late fusion, per-modality importance is better done by modality ablation/shuffling (change in logit) than by attention.
- Grad-CAM notebooks: standard Grad-CAM recipe (GradientTape on last conv, pooled grads, ReLU, normalise, JET overlay) but wired to Keras/TF CNNs and teammates' architectures. CHIEF slide-level features have no spatial conv map, so this does not apply to us unless a tile-level CNN reappears. The three-part sub-model split in the macroscopic notebook is a useful trick for nested Keras backbones.
- Genomic SHAP: generic pattern (background set + KernelExplainer + mean |SHAP| CSV + summary + local plot). Reusable for logistic regression on omics, but for a linear model `shap.LinearExplainer` (or coef x standardised value) is exact and much faster; KernelExplainer with nsamples=200 is noisy. Background should be a training subset, not `X_all[:80]` (first 80 rows of an unshuffled CSV, includes test-split rows).
- Clinical Integrated Gradients: Captum IG with train-mean baseline is generic for any torch model (e.g. an ABMIL head on CHIEF features). The "directional" half is not reusable.
- ABMIL attention for CHIEF: nothing here covers it; write fresh (attention score per tile, map to tile coordinates, overlay on slide thumbnail, check against gradient attribution).
- Phikon features: nothing relevant.

## 4. results_clinical contents (id 1Dm7iWKjGLHip3GPu0_DJ0ZpT1iDZ-eHh)

Seven files, produced 2026-04-24:

1. `explainability_run_summary.json`: n_train 59445, n_val 12738, n_test 12739, encoded_features 32, device cpu, paths to local weights zip and CSV.
2. `global_feature_importance_integrated_gradients.csv` (32 rows, mean |IG| per encoded feature). Top: Diet 0.004665, Age 0.004038, Poor Oral Hygiene 0.003612, White/Red Patches 0.002732, HPV 0.002599, Gender 0.002577, Oral Lesions 0.002305, Alcohol 0.002283, Unexplained Bleeding 0.001881, Betel Quid 0.001862, Difficulty Swallowing 0.001789, Tobacco 0.001237, Sun Exposure 0.001206, Country_Sri Lanka 0.001170, Family History 0.001105 ... Country_Japan 0.000251. Max importance under 0.005 on a probability output.
3. `global_feature_importance_top20.png`: bar chart of the same.
4. `directional_feature_effects.csv`: Country one-hots summed into one row. Country 0.01099 (+1), Diet 0.004663 (-1), Age 0.004071, Poor Oral Hygiene 0.003619 ... Compromised Immune System 0.00064. The `direction` column is hard-coded (`expected_direction` dict, notebook cell 9): every risk factor +1, Diet -1, and also Age, Gender, Country +1. It does not come from the model.
5. `directional_feature_effects_top15.png`: plot of the above after an arbitrary transform (section 5).
6. `patient_0_local_attribution.csv` and `patient_0_local_attribution_top15.png`: local IG for test patient 0, predicted probability 0.494. Diet +0.00856, HPV -0.00769, White/Red Patches +0.00387, Gender -0.00361, Age -0.00334, Tobacco -0.00246, Alcohol -0.00175 (tobacco, alcohol and HPV lower predicted risk for this patient).

Notebook cell 7 sanity output: predictions on 16 test rows range only 0.4725 to 0.5121, so the clinical model outputs about 0.5 for everyone (near chance, uninformative). The IG magnitudes are consistent with that.

## 5. Validity problems

Fusion demo (`fusion_explainability_demo.py`)
1. Explains the invalid fused model; image inputs are random noise, genes are constants, patients are made up.
2. `preprocess_patient` fits a fresh `StandardScaler` on a single row, which returns all zeros, so clinical and gene inputs are zero vectors for every patient. Fresh `LabelEncoder`s fitted on ad hoc lists do not match training encodings.
3. The attention hook is probably broken: `nn.TransformerEncoderLayer` calls `self_attn` with `need_weights=False`, so `output[1]` is None and `_compute_modality_importance` silently returns the uniform fallback 0.25 per modality. (Inferred from PyTorch behaviour and the fallback code path; no executed output in the folder to confirm. The eval fast path may skip `self_attn.forward` entirely.)
4. Even if it worked, attention weights are not a faithful importance measure.

Clinical IG (`clinical_explainability_colab copy.ipynb`, cell 9)
5. Fabricated presentation: signed_effect uses hand-set direction signs, and the plot remaps positive values with `((0.012 - x)/2*10)**2` (arbitrary), while negatives pass unchanged. The bars are not model attributions. Discard.
6. Model is at about chance (0.47-0.51), dataset is a large synthetic-looking oral-cancer survey table, zip weights are from the invalid era.
7. Hard-coded Windows paths with unescaped backslashes, `!pip` in cells.

Genomic SHAP
8. 200-sample dataset, background overlaps test split, no results saved, model absent.

Grad-CAM
9. No executed outputs retained, class mapping assumed, no preprocessing parity check against training, no localisation validation (pointing game / deletion test), Keras 3 compatibility of `model.layers[1]` indexing and custom-layer loading untested. Dataset1 and Dataset2 are separate image sets, so any "same patient" claim is invalid.

## 6. Reuse vs discard

Reuse (as patterns; rewrite for our stack):
- Captum IG loop with train-mean baseline and grouping of one-hot columns, but report signed IG directly with no hand-set signs.
- SHAP reporting skeleton (CSV + bar + local bar), switched to `LinearExplainer` for logistic regression on omics with a proper training background.
- Grad-CAM function body and overlay helpers only if tile-level CNNs return.
- Run-summary JSON habit.

Discard:
- All weights (`model_weights.pth.zip` and any referenced `.pt/.h5/.keras`), all `results_clinical` outputs, the directional table/plot, and the whole fusion demo/explainer.

Write new for UNICANCER: ABMIL attention heatmaps on CHIEF tile coordinates; per-modality importance by ablation on a valid linked-patient dataset; faithfulness checks (deletion/insertion, attention vs gradient agreement) for every explainer.
