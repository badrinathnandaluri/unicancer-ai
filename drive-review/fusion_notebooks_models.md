# Review: Drive folder `fusion` (old teammate code, oral-cancer multimodal fusion)

Read-only review. Nothing in Drive was modified. All Drive file contents were treated as data.
Drive owner of all files: a teammate account (files created 2026-04-24/25, copied into this Drive 2026-04-28).
Local scratch copies were only in the session scratchpad.

Bottom line: the owner's claim is CONFIRMED from the data and code. The fusion table `combined_dataset.csv` is a constructed
table in which one "patient" ID carries different images, different country/age and the same synthetic gene vector. The
fusion scripts also never trained on real image embeddings. No fusion test result is saved anywhere, so there are no
numbers to invalidate or reuse. The notebook skeleton, fusion-transformer architecture and the data-audit snippets are reusable;
every weight file and the combined CSV are discard.

---

## 1. Inventory

### `fusion/` (id 1ROcVvjszPgjmlUkarGReNnjW6iicJsRe) top level
| name | type | size | modified |
|---|---|---|---|
| multimodal_fusion_training.ipynb | notebook, 22 code/markdown cells, **no saved outputs** | 21,463 B | 2026-04-24 23:58 |
| fusion_transformer_template.ipynb | notebook, 21 cells, no saved outputs | 17,418 B | 2026-04-24 18:33 |
| train_fusion_model.py | python | 16,441 B | 2026-04-25 00:17 |
| train_fusion_simple.py | python | 14,568 B | 2026-04-25 01:26 |
| combined_dataset.csv | csv, 400 rows x 80 cols | 185,227 B | 2026-04-24 23:24 |
| models/ , training_files/ | folders | | |

(The two .py files and the CSV were not in the brief but sit in the same folder and are essential, so they are covered.)

### `fusion/models/` (id 1HlYBblLjtghyAhlfD9Of9QwpDN6XMk0M), binaries only, names/sizes recorded
| file | size | what it is (inferred from notebooks) |
|---|---|---|
| best_model_updated-1.keras | 113,855,846 B | microscopic/histopathology EfficientNetB0 + attention (from training_files/test_with_multiple_attention (1).ipynb) |
| macroscopic.weights.h5 | 134,728,536 B | weights only (no architecture). Provenance doubtful, see 4.6 |
| oral_cancer_model.h5 | 294,656 B | the 200-sample GENOMIC Keras MLP (19,457 params), not a clinical model (see 4.7) |
| model_weights.pth.zip | 213,708 B | zipped PyTorch weights of the tabular clinical MLP `OralCancerNet` (training_files/oral_cancer_colab.ipynb) |
| genomic_preprocessor.pkl | 3,702 B | pickled `GenomicDataPreprocessor` (needs that class definition to unpickle) |
| best_fusion_transformer.pt | 6,021,555 B | fusion transformer state_dict, 2026-04-25 01:29 |
| multimodal_fusion_final.pt | 6,021,875 B | same + config + best_val_acc, 2026-04-25 01:30 |

Both .pt files were written minutes after `train_fusion_simple.py` (01:26) was last saved and long after the "real" script (00:17). They are
most probably from the dummy-embedding script (see 2c).

### `fusion/training_files/` (id 10LOkaIojfjuvKGkRy-D49eU4WOWsdFrH), all notebooks
| file | size | content |
|---|---|---|
| Macroscopic.ipynb | 5,695,541 B (71 cells) | EfficientNetB3 image classifier, saved outputs from a 2023 Kaggle histopathology run |
| test_with_multiple_attention (1).ipynb | 179,382 B (10 cells) | micro EfficientNetB0 + attention on Dataset1 |
| oral_cancer_colab.ipynb | 183,114 B (30 cells) | clinical tabular MLP on an 84,922-row CSV |
| oral_cancer_genomic_model.ipynb | 581,934 B (33 cells) | genomic MLP on `genomic_dataset_200_samples.csv` |

There are no feature tables, label files or per-modality CSVs in `training_files`; it holds only the four notebooks. The raw data
(images, `oral_cancer_prediction_dataset.csv`, `genomic_dataset_200_samples.csv`) are not in this Drive folder.

---

## 2. Notebooks in the brief

### 2a. multimodal_fusion_training.ipynb
- Purpose (cell 0): "4-Modality Late Fusion with Transformer Attention". Frozen microscopic CNN, macroscopic CNN, clinical model and gene model
  produce embeddings (512/512/128/256); a 2-layer, 8-head, d_model 256 transformer encoder with a CLS token and learnable modality position
  embeddings classifies cancer vs non-cancer (BCEWithLogits). AdamW 1e-4, batch 16, 50 epochs, patience 10, ReduceLROnPlateau.
- Data (cell 4): `fusion/combined_dataset.csv`; image columns `image1_path` (micro), `image2_path` (macro).
- Pairing: one CSV row = one "patient"; the modalities are paired only by being on the same row. There is no patient-ID join across
  source files. Cell 4 even uses `PATIENT_ID_COL='Patient_id'` and `TARGET_COL='class'`, but the CSV columns are `Patient_ID` and `class_label`; the
  gene range `Patient_id`..`ERBB2_expr` also treats the ID column as a gene. The notebook would raise KeyError as written; the .py scripts fixed this.
- Models (cell 8): `load_keras_model_as_feature_extractor` takes `layers[-2]` of each Keras model. `CLINICAL_MODEL_PATH` and `GENE_MODEL_PATH`
  both point to the same `oral_cancer_model.h5`. `macroscopic.weights.h5` is a weights-only file that `keras.models.load_model` cannot load.
  Errors are caught and the model becomes `None`, so the notebook continues until `.predict` fails.
- Split (cell 14): `train_test_split` 70/15/15, stratified, on ROWS (not on patient).
- Metrics: the notebook has no saved outputs. Metrics code (cell 19): accuracy, classification report, confusion matrix. No AUC.
- Result numbers: NONE exist.

### 2b. fusion_transformer_template.ipynb
- Purpose: generic template. Cell 7 `MultiModalDummyDataset` returns `torch.randn` images/tabular tensors and `np.random.randint(0,2)` labels;
  cell 9 has toy frozen "modality models". Next-steps cell 20 says explicitly "Replace dummy dataset with real modality loaders and aligned patient/sample IDs".
- Architecture is the same FusionTransformer (single-linear head). 10 epochs. No outputs, no results.
- Pure scaffold, no real data. Its value is only the clean structure (frozen encoders, `no_grad` embedding extraction, `predict_batch` helper).

### 2c. The two scripts that actually carry the training logic
- `train_fusion_model.py` (real-embedding version): same as notebook 2a plus correct column names (`Patient_ID`, `class_label`), hard-coded
  60 gene columns (15 genes x `_mut/_CNV/_log2/_expr`) and 16 clinical columns. Label is `class_label == 'CANCER'`.
  Defects that stop it giving valid results even on valid data: (i) images are loaded as CHW float tensors scaled to 0-1 and passed to
  Keras models that expect HWC and 0-255; (ii) clinical and gene models are the same genomic 60-input network, so 16 clinical features cannot even feed it;
  (iii) Keras `predict` inside `torch.no_grad()` on every batch, no embedding caching; (iv) the macro "model" is weights only.
  Realistically it never completed.
- `train_fusion_simple.py` (what was actually run): `MultimodalDataset.__getitem__` returns
  `emb_micro = torch.randn(512)` and `emb_macro = torch.randn(512)`, i.e. fresh random noise for BOTH image modalities on every call. Docstring: "Uses dummy
  embeddings when models fail to load". The clinical and gene tables are fed raw (scaled) through small MLPs inside the fusion model. So any score it produced comes only
  from the 60 gene columns plus the 16 clinical columns and the images contribute nothing.
  It prints `Best validation accuracy`, `Test Accuracy`, a classification report and confusion matrix, but no output is saved in the Drive copy.
- Quirks common to both scripts: a separate `StandardScaler` and separate `LabelEncoder`s are fitted inside each of the train/val/test datasets
  (so category-to-integer maps and scales can differ between splits and leak split statistics); best checkpoint chosen on val accuracy, test used once (fine).

---

## 3. What the data actually contain (analysed by parsing combined_dataset.csv, 400 x 80)

Columns: `Patient_ID`, 60 gene columns (`<GENE>_mut`, `_CNV`, `_log2`, `_expr` for TP53, EGFR, CDKN2A, PIK3CA, CCND1, NOTCH1, KRAS, BRAF, PTEN, RB1, MYC, BRCA1, BRCA2, APC, ERBB2),
`image1_path`, `image2_path`, 16 clinical columns (Country, Age, Gender, Tobacco, Alcohol, HPV, Betel quid, Sun exposure, Oral hygiene, Diet, Family history, Immune, Lesions, Bleeding,
Swallowing, Patches), `class_label` (CANCER / NON_CANCER). 200 CANCER + 200 NON_CANCER, no missing values.

Facts found:
- Only **200 unique** `Patient_ID` values for 400 rows (TCGA-BA-4000-01 ... TCGA-BA-4199-01-style, contiguous numbering). Count per ID: 48 IDs once, 104 twice, 48 three times.
  Unique IDs: 124 in CANCER, 76 in NON_CANCER, none shared across classes. That is exactly the 124/76 label split of `genomic_dataset_200_samples.csv`
  (genomic notebook cell 5: Label 1=124, 0=76). So the genomic table was up-sampled with replacement to 200/200.
- For all 152 repeated IDs, the 60 gene values are **identical** across the repeats while the clinical block differs in **every** case
  (e.g. TCGA-BA-4000-01 appears as Pakistan/50/Male, Egypt/65/Male and Taiwan/49/Male, each with a different histology image and a different photo).
  One "patient" therefore has 3 different ages, countries, tissue slides and oral photos.
- Images: 400 unique `image1_path` and 400 unique `image2_path`, Windows paths on one teammate's laptop
  (`C:\Anish\Hackathons\Krithoathon\Dataset1\train\{OSCC|Normal}\aug_*.jpg`, `...\Dataset2\{CANCER|NON CANCER}\NNN.jpeg`). Image1 class folder and Image2 class folder match the row
  label perfectly (OSCC and CANCER, Normal and NON CANCER) which shows pairing was done by class label, then arbitrarily by row, not by patient.
  Image1 comes from two different public-style datasets than image2 (a histology set vs an oral photo set); they cannot be the same person. Many image1 files are `aug_*` augmented copies.
- Gene columns look synthetic: log2 and CNV are integer-ish codes (CNV in -2..2), log2 looks N(0,1)-like, mutation rates are class-dependent by construction
  (e.g. BRAF_mut 27% in cancer vs 2.5% in non-cancer, APC 27.5% vs 3.5%, EGFR 24.5% vs 2.5%; standardized mean differences up to ~0.7 per feature).
  The genomic notebook gets AUC 0.96 from them on 40 samples, i.e. the label was planted into the gene table.
- Clinical columns carry almost no class signal (Tobacco Yes 168/200 cancer vs 158/200 non-cancer; Family history 24 vs 18; etc.), 17 countries spread over TCGA-style IDs,
  male 288 / female 112. They look randomly assigned (drawn from the synthetic 84,922-row Kaggle-style CSV, see 4.7), not measured on these patients.
- Rows are ordered 200 CANCER then 200 NON_CANCER (fine because the split shuffles, but it shows the file was built by stacking two class blocks).

---

## 4. Leakage / validity problems and signs of fabrication

1. **Mixed-patient rows (confirmed).** Same Patient_ID with different age, country, histology image and macroscopic photo (section 3). A "patient" is a label-matched bundle of unrelated rows. The `TCGA-BA-xxxx` IDs
   are also not real TCGA barcodes (contiguous 4000-4199; the TCGA gene table values are not TCGA data; countries are Kenya, Brazil, Japan etc. for TCGA IDs).
2. **Patient-level leakage.** Row-level 70/15/15 split with 152 IDs repeated and identical gene vectors means train and test rows share the same gene vector and label. Gene branch can memorise.
3. **Label planted in genes.** Gene features separate the labels by construction (tiny sample, AUC up to 0.99 in genomic notebook cell 13, 0.96 on test). The earlier genomic model result (accuracy 0.95, precision 0.9259, recall 1.0, F1 0.9615, AUC 0.9627 on 40 test samples, cell 15) is on synthetic data.
4. **Image modalities were random noise in the one script that ran** (`torch.randn` in train_fusion_simple.py). Real-embedding script cannot run (CHW/HWC, scale, wrong clinical model).
5. **Image-level leakage.** `image1` files are from `Dataset1/train` (the same folder the micro model was trained on, including `aug_*` augmented copies) so test rows are training images for the frozen micro encoder. Augmented copies of the same source image can also land in different fusion splits.
6. **Macroscopic model provenance is unverified/suspect.** `Macroscopic.ipynb` has a data-path hunt for a folder with `CANCER`/`NON CANCER`, but its saved outputs (cells 22-63) are
   the original 2023 Kaggle "Histopathologic Oral Cancer" run: paths `/kaggle/working/data/Normal/aug_*`, 5192 images (Normal 2494, OSCC 2698), 3634/779/779 split, train acc 0.9967, val 0.9803, **test 0.9833**
   (Normal 0.98/0.99/0.98 support 360, OSCC 0.99/0.98/0.98 support 419). So the 98% is a histopathology number from a random pooled split that mixes `aug_*` copies of the same source images across train/val/test (inflated), and
   there is no saved evidence that a model was ever trained on the oral-photograph `Dataset2`. Header says epochs 30 but the log runs 100. Cell 65 saves `my_model_weights.h5` (the folder's `macroscopic.weights.h5` is presumably this).
7. **`oral_cancer_model.h5` is the genomic model, but the fusion code treats it as both the clinical and the gene encoder.**
8. **Clinical model is at chance.** `oral_cancer_colab.ipynb` (84,922 rows, 16 features): cell 16 training log ends with VaAUC ~0.495-0.502; cell 20 test AUC 0.4951, accuracy 0.4987, F1 0.3787
   (6386 No Cancer / 6353 Cancer), i.e. no signal in the clinical table. Cell 22 shows a stale "Baseline test accuracy 0.8264, AUC 0.8248" with Tumor Size (cm) as the only informative feature, and cell 23 proves that was target leakage
   (P(Tumor size = 0 | no cancer) = 1.0; cancer tumours 1.0-5.9999). The final feature list excludes it, but the outputs are inconsistent (re-run after edits). The sample-patient demo (cell 27) outputs cancer_probability 1.0 with "features_used: 35", i.e. not the 32-d model trained.
9. **Micro model (`best_model_updated-1.keras`).** `test_with_multiple_attention (1).ipynb`: EfficientNetB0 (ImageNet, fully trainable) + self/spatial/soft attention, batch 4, 15 epochs planned. Saved log stops mid epoch 10. Best val_accuracy 0.8583 (epoch 6); test (126 images: OSCC 95, Normal 31) accuracy 0.86,
   OSCC precision/recall/F1 0.95/0.85/0.90, Normal 0.66/0.87/0.75, macro F1 0.82. Train 4,948 images (1237 steps x 4). Label coding is inverted (Normal=1, OSCC=0) relative to the fusion scripts (CANCER=1); harmless for embeddings but a trap. Small, imbalanced val/test; this is the only image result with a separate held-out folder.
10. Tabular preprocessing inside each Dataset class is fit per split (scaler/encoder leakage and inconsistency); gene `fillna(0)` on columns where 0 is a valid value.
11. No AUC, calibration, per-patient or per-modality ablation in any fusion output; no random-seed repeats; no results saved for fusion, so nothing quotable.

---

## 5. Reusable vs discard

### Reusable (code/ideas, after re-validation)
- FusionTransformer design (modality tokens + CLS token + learnable modality embeddings, 2-layer encoder, BCE head). Clean and standard; needs modality dropout/missing-modality masks for the real use case, and attention extraction for explainability.
- Template structure from `fusion_transformer_template.ipynb` (frozen encoders in `no_grad`, extract embeddings once and cache them, `predict_batch`, AUC/F1/sensitivity/specificity TODO list).
- Splitting/early-stopping/scheduler loop pattern; seed handling.
- From `oral_cancer_colab.ipynb`: the sklearn ColumnTransformer preprocessing, leak audit (permutation importance, shuffled-label sanity check, "P(feature | label)" audit) and `predict_patient()` dict API are good practice. The leak audit method is the most valuable piece.
- From the genomic notebook: the `GenomicDataPreprocessor` / `OralCancerRiskPredictor` interface idea. Only as a pattern; the underlying data are synthetic.
- Model attention blocks (SpatialAttention, SoftAttention) in the micro notebook, as an optional image-encoder idea.
- Image loading helpers (cv2 resize to 224, RGB).

### Discard
- ALL weights: `multimodal_fusion_final.pt`, `best_fusion_transformer.pt`, `best_model_updated-1.keras`, `macroscopic.weights.h5`, `oral_cancer_model.h5`, `model_weights.pth.zip`, `genomic_preprocessor.pkl`.
- `combined_dataset.csv` and `genomic_dataset_200_samples.csv` (synthetic genes, planted label, up-sampled duplicates, mismatched patient bundles).
- Every accuracy figure in these files (0.95 genomic, 0.98 macro/histopath, 0.86 micro, 0.4987 clinical) as evidence of a working multimodal system.
- The two training scripts as-is (dummy embeddings, shape/scale mismatches, wrong clinical model, per-split fitting, row-level split).
- The clinical CSV experiment as a clinical signal source (chance level).

### Recommendations for the rebuild
Build a patient-ID-keyed table from real linked sources only; split by patient (group split) before any scaling/encoding; cache embeddings from encoders trained on separate folds; report AUC with CIs; run modality-ablation and
shuffled-pairing sanity checks (a fused model must collapse to chance when modalities are shuffled across patients, which would also have exposed the problems above).
