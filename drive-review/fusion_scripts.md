# Review of Drive folder `fusion` (scripts + combined_dataset.csv)

Scope: `train_fusion_simple.py`, `train_fusion_model.py`, `combined_dataset.csv`. Read-only review (nothing modified in Drive). Notebooks and subfolders were not reviewed.
All CSV numbers below were computed by me from the file content (400 rows x 80 columns). Note: the Drive text export of the .py files has lost indentation and escapes some characters, so I could not confirm they run exactly as shown.

## 1. What each file does

### combined_dataset.csv (185,227 bytes, owner anishs19181@gmail.com, modified 2026-04-24)
- 400 rows x 80 columns: `Patient_ID`, 60 gene columns (15 genes x {_mut, _CNV, _log2, _expr}), `image1_path`, `image2_path`, 16 clinical columns, `class_label` (CANCER / NON_CANCER).
- Genes: TP53, EGFR, CDKN2A, PIK3CA, CCND1, NOTCH1, KRAS, BRAF, PTEN, RB1, MYC, BRCA1, BRCA2, APC, ERBB2.
- Clinical: Country, Age, Gender, Tobacco Use, Alcohol Consumption, HPV Infection, Betel Quid Use, Chronic Sun Exposure, Poor Oral Hygiene, Diet (Fruits & Vegetables Intake), Family History of Cancer, Compromised Immune System, Oral Lesions, Unexplained Bleeding, Difficulty Swallowing, White or Red Patches in Mouth.
- Image paths are absolute paths on one teammate's machine, e.g. `C:\Anish\Hackathons\Krithoathon\Dataset1\train\OSCC\aug_445_7432.jpg` and `C:\Anish\Hackathons\Krithoathon\Dataset2\CANCER\449.jpeg`.

### train_fusion_simple.py
- Binary oral-cancer classifier ("ORAL CANCER DETECTION"). Reads `fusion/combined_dataset.csv`.
- Inputs per sample: scaled 60 gene values, scaled 16 clinical values, and two image embeddings. The image embeddings are DUMMY: in `MultimodalDataset.__getitem__`:
  ```python
  # Generate dummy embeddings (simulating frozen model outputs)
  emb_micro = torch.randn(cfg.MICRO_EMBED_DIM)
  emb_macro = torch.randn(cfg.MACRO_EMBED_DIM)
  ```
  So the images are never read; the two image tokens are fresh Gaussian noise on every call.
- Model `FusionTransformer`: clinical MLP (16->64->128), gene MLP (60->128->256), four linear projections to D_MODEL=256, a learnable CLS token plus a 5-slot learned modality position, a 2-layer `nn.TransformerEncoder` (8 heads, FF 512, GELU, dropout 0.1, batch_first), LayerNorm on the CLS output, then head 256->128->ReLU->Dropout->1 logit.
- Loss `BCEWithLogitsLoss`; optimiser `AdamW(lr=1e-4, weight_decay=1e-4)`; `ReduceLROnPlateau(mode='max', factor=0.5, patience=5)` stepped on val accuracy; 50 epochs, batch 16, early stopping patience 10 on val accuracy.
- Split: two `train_test_split` calls on the rows, stratified on `class_label`, seed 42, 70/15/15.
- Metrics: loss, accuracy, sklearn `classification_report` and `confusion_matrix` on the test set. No AUC, sensitivity-at-specificity, or calibration.
- Outputs: `fusion/models/best_fusion_transformer.pt` (best val acc) and `fusion/models/multimodal_fusion_final.pt` (state dict, config dict, best_val_acc).

### train_fusion_model.py
- Same task, same fusion transformer and training loop, but "real" frozen extractors loaded from Keras files:
  - `MICRO_MODEL_PATH = 'fusion/models/best_model_updated-1.keras'`
  - `MACRO_MODEL_PATH = 'fusion/models/macroscopic.weights.h5'`
  - `CLINICAL_MODEL_PATH = 'fusion/models/oral_cancer_model.h5'`
  - `GENE_MODEL_PATH = 'fusion/models/oral_cancer_model.h5'` (the SAME file as the clinical model)
- `load_keras_model_as_feature_extractor(path, output_layer_idx=-2)` takes the penultimate layer output, freezes it, and on any exception prints and returns `None` (swallowed error).
- `MultimodalDataset._load_image` uses `cv2.imread`, resize to 224, BGR->RGB, `/255`, `permute(2,0,1)` (channels-first). Missing or unreadable images silently become an all-zero image (`np.zeros` or `torch.zeros`).
- `extract_embeddings` moves tensors to CPU numpy and calls `model.predict` for each of the four Keras models on each batch, every epoch (no caching).
- The fusion transformer here has no tabular MLPs: it expects the Keras clinical/gene models to output embeddings of 128 and 256 dims (`CLINICAL_EMBED_DIM`, `GENE_EMBED_DIM`) and image embeddings of 512 dims. These dims are hard-coded and unverified.
- Same loss, optimiser, scheduler, split and metrics as the simple script.

## 2. How multimodal "samples" are built (key finding)

In both scripts one CSV row is one "sample". The image, gene and clinical values of a row are read from that row by position. There is NO join across separate per-modality tables; `Patient_ID` is defined in `Config` (`PATIENT_ID_COL`) but never used in any code (not for joining, grouping or splitting). Whatever pairing exists was therefore decided when `combined_dataset.csv` was built, and that build script is not in this folder.

Evidence from the CSV itself that the pairing is synthetic / by class label:

1. **Patient_ID does not identify a patient.** 400 rows but only 200 unique IDs, and the IDs are the contiguous run TCGA-BA-4000-01 to TCGA-BA-4199-01 with no gaps (200 of 200 values present). Real TCGA IDs are not contiguous like this. The suffix `-01` means primary tumour sample, yet 76 of the IDs are labelled NON_CANCER.
2. **Genomic row copied across rows.** 152 IDs occur 2-3 times (104 twice, 48 three times, 48 once). For every repeated ID the 60 gene values are IDENTICAL, while clinical values differ in 100% of those cases and the image paths always differ (0 duplicate image paths in either image column). So one genomic profile is attached to 2-3 different "patients" with different clinical records and different images. Only 200 distinct gene vectors exist in 400 rows; all 400 clinical vectors are distinct.
3. **Each ID belongs to exactly one class.** No ID appears under both labels: 124 IDs carry all 200 CANCER rows, 76 IDs carry all 200 NON_CANCER rows (class sizes balanced 200/200 by sampling with repeats).
4. **Images are paired by class label, not by patient.** Crosstab of image folders: all 200 CANCER rows have image1 in `Dataset1\train\OSCC\` and image2 in `Dataset2\CANCER\`; all 200 NON_CANCER rows have image1 in `Dataset1\train\Normal\` and image2 in `Dataset2\NON CANCER\`. Dataset1 files are named `aug_*` (augmented copies of a public histopathology set, so several may derive from the same source image). Dataset2 is a different public dataset. The two image sources, plus the TCGA gene data, come from different people, so no real patient has all three.
5. **Row order.** First 200 rows are CANCER, last 200 NON_CANCER (sorted by label; IDs ascend within each block).
6. **Clinical columns look randomly generated.** "Country" has 17 values spread near uniformly; the binary flags are close to class-independent (e.g. Tobacco Yes 168 vs 158; Oral Lesions Yes 53 vs 63; Betel Quid Yes 59 vs 63). Age mean 55.0 vs 55.8. A random forest on one-hot clinical columns reaches only 0.55 CV accuracy (chance 0.5). Real TCGA clinical data does not contain a Country or Betel Quid column in this form.
7. **Genomic columns carry a strong class signal that real TCGA could not provide.** Expression is higher in the CANCER group (mean over unique IDs, TP53_expr 4363 vs 3248; ERBB2_expr 5231 vs 2750 over rows), TP53_mut rate 26% vs 5%, EGFR_mut 25% vs 3%. A random forest on the 60 gene columns alone gets 0.988 5-fold CV accuracy, and 0.885 even with GroupKFold by Patient_ID. Because all-tumour TCGA samples were assigned NON_CANCER labels, this signal means either the gene values were generated/shifted per class or the labelling is arbitrary; either way it is not a measurement of cancer vs non-cancer in the same people. (This is my inference from the statistics, the generation script is not here.)
8. Gene block internal consistency: `TP53_log2` vs `TP53_CNV` correlation 0.95, but `TP53_log2` vs `TP53_expr` only 0.24, so expression/log2 are not obviously from one coherent source. _mut has 2 distinct values, _CNV 5, _log2 about 150, _expr 198-200 distinct values (no missing values anywhere in the file).

Conclusion: the owner's claim is confirmed by the data. The "patients" are fabricated composites: gene rows are reused across different clinical records and different images, and images are chosen by class label.

## 3. Leakage / validity problems

- **Fabricated pairing (above)**: no real subject has image + genomics + clinical. Any accuracy is meaningless as clinical evidence.
- **Split is by row, after pairing**: `train_test_split(df, ..., stratify=df['class_label'])` ignores `Patient_ID`. I simulated the exact split (seed 42, 0.7 then 0.5 of remainder): train 280 / val 60 / test 60, and 40 of the 60 test rows (67%) share their `Patient_ID` and therefore their IDENTICAL gene vector (and label) with a train row. That is direct duplicate leakage for the strongest feature set.
- **Image duplicates**: Dataset1 files are `aug_*` augmentations, so near-duplicates of the same source image can sit on both sides of the split (cannot verify without the images).
- **Label leakage by construction**: image folder names equal the label (OSCC/CANCER vs Normal/NON CANCER), the two image datasets are separate sources per class, and gene values are class-shifted. Models can separate classes by dataset-source artefacts (stain, resolution, camera) rather than pathology.
- **Preprocessing fitted per split, not on train only**: `MultimodalDataset.__init__` creates fresh `StandardScaler` and `LabelEncoder` objects and calls `fit_transform` inside each dataset, so train, val and test each have their own scaler and categorical encoding (test statistics used on test; label encodings for Country, Diet etc. can differ between splits if a category is missing). Fitted encoders are never saved. Neither is it fitting on all data, but it is inconsistent and wrong for deployment.
- **`fillna(0)`** on genes and clinical (no NaNs exist in this CSV, so harmless here, wrong in general).
- **simple script: image modality is random noise** (`torch.randn`), so it tests nothing about images; training with noise tokens also means results differ per run.
- **model script: frozen extractors probably trained on the same images/rows** (`best_model_updated-1.keras`, `oral_cancer_model.h5` for both clinical AND gene). Embeddings of training data of those models make downstream accuracy optimistic. Also unclear how one clinical/gene model accepts both 16-dim clinical input and 60-dim gene input.
- **Channel order bug**: images are sent as (N,3,224,224) channels-first into Keras models that normally expect (N,224,224,3).
- **Silent failures**: unreadable/missing images become black images; a model that fails to load becomes `None`, then crashes later at `.predict`. The `.weights.h5` file cannot be loaded by `keras.models.load_model` (weights only, no architecture), so the macro extractor would be `None`.
- **Model selection on val accuracy with 60 validation rows** (tiny, high variance); test set of 60 rows.
- **Config saved incorrectly**: `torch.save({... 'config': cfg.__dict__ ...})`. `cfg` is a class instance with class attributes only, so its `__dict__` is empty and the hyperparameters are not stored.
- **Hard-coded Windows paths** in the CSV; `fusion/models/` must pre-exist (no `os.makedirs`).
- Hard-coded results: none (the scripts only print at run time). No saved result numbers in these files.

## 4. Reusable vs throw away

Reusable as a base (code only):
- `FusionTransformer` structure (per-modality projection to a shared d_model, CLS token, modality position embedding, small TransformerEncoder, MLP head, BCE-with-logits). It is a reasonable, small late-fusion design. The version in `train_fusion_simple.py` (tabular MLP encoders inside the model) is cleaner than the Keras-embedding version. Missing-modality masking and attention-weight export (for explainability) are not implemented and would need adding.
- Training loop, AdamW + ReduceLROnPlateau + early-stopping skeleton, `classification_report`/`confusion_matrix` evaluation, seeding, stratified splitting idea (after adding patient grouping).
- Column lists (the 15-gene panel with mut/CNV/log2/expr, the 16 clinical fields) only as a feature-name template; the clinical set looks like a generic oral-cancer risk-factor schema, check against the real data you obtain.
- Idea of caching frozen-encoder embeddings (currently not done: Keras predict is re-run every epoch).

Throw away:
- `combined_dataset.csv` entirely (fabricated pairing, repeated gene rows, sequential IDs, absolute paths).
- All saved weights / metrics derived from it, and the dummy-embedding logic in `train_fusion_simple.py`.
- The per-dataset `fit_transform` preprocessing, row-level split, dependence on the Keras .keras/.h5 models, the channels-first/last handling, the shared `oral_cancer_model.h5` for clinical and gene, the swallowed-exception model loading, `cfg.__dict__` saving.

Must be redone: build a patient-level table (one ID, matched modalities, per-modality missing flags), split by patient (and by source image/slide), fit scalers/encoders on train only and persist them, report AUC and calibration with confidence intervals, and use a PyTorch image encoder directly (no Keras/TF mix).

## 5. Hard-coded names, paths, hyperparameters

- Dataset: `fusion/combined_dataset.csv`; column names `Patient_ID`, `image1_path`, `image2_path`, `class_label`; labels `CANCER` / `NON_CANCER` (code compares `== 'CANCER'`, report names `['No Cancer','Cancer']`).
- Image sources in CSV: `C:\Anish\Hackathons\Krithoathon\Dataset1\train\{OSCC,Normal}\aug_*.jpg`, `C:\Anish\Hackathons\Krithoathon\Dataset2\{CANCER,NON CANCER}\*.jpeg`.
- Model files: `fusion/models/best_model_updated-1.keras` (micro), `fusion/models/macroscopic.weights.h5` (macro), `fusion/models/oral_cancer_model.h5` (clinical and gene), outputs `fusion/models/best_fusion_transformer.pt`, `fusion/models/multimodal_fusion_final.pt`.
- Hyperparameters: SEED 42; MICRO/MACRO_EMBED_DIM 512; CLINICAL_EMBED_DIM 128; GENE_EMBED_DIM 256; D_MODEL 256; NHEAD 8; NUM_LAYERS 2; FF_DIM 512; DROPOUT 0.1; BATCH_SIZE 16; EPOCHS 50; LR 1e-4; WEIGHT_DECAY 1e-4; IMG_SIZE 224; split 0.7/0.15/0.15; ReduceLROnPlateau factor 0.5, patience 5; early-stop patience 10; threshold 0.5; penultimate layer index -2.
- Task wording in headers: "ORAL CANCER DETECTION" (the project's stated focus is breast first; this folder is oral/OSCC).
- Result numbers: none stored in the scripts.
