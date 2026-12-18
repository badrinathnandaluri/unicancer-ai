# UNICANCER AI: TCGA-BRCA patient-linked dataset (rebuilt)

Data lives on `H:\unicancer-data\` (old HDD, ~36 MB/s, USB 2.0 class). Code and small reports live here.

## Layout
- `scripts/download_gdc.py`: per-file GDC downloader. **Too slow from this PC (~0.7 MB/s, 0.18 files/s). Do not use for bulk.** Only its manifest and clinical XML batch were used.
- `scripts/build_dataset.py`: builds the linked tables, labels, linkage table and `audit_report.md`.
- `scripts/baselines.py`: CPU baselines, writes `results.md` and fold IDs (`H:\unicancer-data\processed\cv_folds_by_task.csv`).
- `audit_report.md`, `results.md`: generated outputs.

## Data sources (open access)
- UCSC Xena GDC hub via `https://gdc.xenahubs.net/download/TCGA-BRCA.<name>.tsv.gz` (clinical, survival, star_counts, gene-level_ascat3, somaticmutation_wxs, mirna, protein). `gdc-hub.s3...` returns 403.
- GDC clinical XML (batch POST `/data`) for ER/PR/HER2 receptor status (surrogate subtype labels).
- Slide features (downloaded, 908 patients, bags in H:/unicancer-data/slides_bags): Hugging Face `Dearcat/CPathPatchFeature` (apache-2.0), `brca/chief|uni|r50|gigap/pt_files/*.pt`, CHIEF = 37.4 GB for 1,131 diagnostic slides.

## Decisions
- Unit of analysis is the patient (TCGA barcode first 12 chars); one primary-tumor sample per patient.
- Feature selection: top-5000 most variable genes (unsupervised, label-free) for expression and copy number.
- Subtype label = surrogate from IHC/FISH: HER2+ if IHC or FISH positive; HR+/HER2- if ER or PR positive and HER2 negative; TNBC if ER, PR and HER2 all negative. Others dropped. Not PAM50.
- Mutation: patients with no record are excluded (absence may mean not sequenced).
- Clinical features for each task exclude anything that defines the label (receptors for subtype; T/N/M/stage for stage; histology for histology).
- Normal-tissue samples are adjacent normal from cancer patients, not healthy people.
- Second (healthy-donor) source is deferred. Methylation (12 GB) skipped for now.
- Not done: reading the teammates' Drive code.

## Image + omics results (results_image.md, one 5-fold split, balanced accuracy)
CHIEF slide features, one DX slide per patient, same patients/folds across models. Scripts: download_slides.py, image_model.py (--rep k = fresh split).
- Subtype (735 pts): omics early-fusion 0.796 | image ABMIL 0.606 | image mean-pool 0.608 | late fusion ABMIL+omics 0.774. Image alone is much weaker; fusion did not beat omics.
- Histology ductal vs lobular (814 pts): omics 0.836-0.846 | image 0.849 | late fusion 0.884. Image matches omics; fusion helps (+~0.04).
- Single split only; repeated-CV runs (overnight, results_image_rep1-3.md, then results_repeated.md) decide whether gaps are real. TCGA research baseline, not clinical validation.

## Repeated CV (results_repeated.md, 4 different 5-fold splits, mean bal-acc)
- Subtype: omics early-fusion 0.783 | image ABMIL 0.596 | late fusion 0.772. Image adds nothing over omics for subtype; omics alone is as good or better.
- Histology: omics 0.834-0.838 | image ABMIL 0.850 | late fusion ABMIL+omics 0.867 (all 4 splits above both single modalities: 0.850-0.884). Consistent but modest (+~0.02-0.03) gain.
- The sd across splits only reflects fold assignment on the same patients, not sampling uncertainty; no external validation. TCGA research baseline.

## Image-only cancer detection on open histology (results_histo.md, results_histo_shift.md)
Why: the linked TCGA slide features contain tumor slides only (1,130 tumor, 0 normal), so image-based cancer vs normal cannot be tested on the linked cohort. Used open datasets + Phikon (owkin/phikon, ViT-B) CLS features + logistic regression. Scripts: histo_features.py, histo_detect.py, histo_shift.py, histo_pipeline.sh. Data on H:/unicancer-data/histo.
- BreakHis (7,909 images, 81 patients; malignant vs BENIGN TUMOR, not healthy), patient-grouped 5-fold x3 splits: image AUC 0.924, bal-acc 0.856; patient-level (mean prob) AUC 0.950, bal-acc 0.893.
- External test on BACH 2018 (different lab/scanner; true Normal class), model trained on BreakHis: AUC 0.40 (cancer vs Normal), 0.54 (vs Normal+Benign). Chance or worse. Reverse direction (BACH -> BreakHis) AUC 0.455. Per-dataset z-scoring does not help (0.41/0.46).
- A classifier tells BreakHis from BACH images with AUC 1.000 from features alone: the datasets are trivially separable, so within-dataset scores can reflect a dataset signature. Also the label meaning differs (BreakHis 'benign' = benign tumor; BACH 'Normal' = normal tissue, which the BreakHis model calls malignant, mean prob 0.95).
- Within-BACH CV (Normal vs cancer) AUC 0.989 but BACH has no patient ids and only 100 normal images, so it is optimistic.
- Conclusion: image-only cancer detection works inside one dataset but does NOT transfer across datasets in this setup. These numbers must not be presented as a validated cancer detector. A real claim needs one dataset with normal and cancer from the same source and patient ids (or multi-site training with leave-site-out testing, stain normalisation, tile-level features). Research baseline only, not clinical validation.

## IDC patches: same-source cancer vs non-cancer, patient-grouped (results_idc.md)
Original IDC_regular_ps50_idx5 (Janowczyk; the Hugging Face copies drop patient ids and were not used). 279 patients, 8,364 patches (up to 15 per patient per class, fixed seed, 50% positive), 50x50 px at 40x, Phikon features + logistic regression, patient-grouped 5-fold x3 splits.
- Patch-level AUC 0.933 +- 0.001, balanced accuracy 0.858 +- 0.001.
- Positive = invasive ductal carcinoma patch; negative = non-IDC tissue from the same cancer patients (not healthy donors). Patches are tiny, so context is limited. Subsample, not the full 277k patches.
- Unlike BreakHis/BACH, labels come from one source and no patient appears in both train and test, so this is the cleanest image-only detection number so far. It has no cross-dataset test, so it does not show the model transfers to other labs or scanners (BreakHis -> BACH did not).
- Research baseline only, not clinical validation.

## Review of the teammates' Drive code (drive-review/*.md, 5 read-only agent reports, 2026-12-05)
Folder 'Quadradech': fusion/, Explainability/, oral-cancer-ai-system/ (ai_layer, backend, frontend, llm_rag). All oral-cancer, none breast. Findings are from reading the code/data; scripts could not be executed (Drive text export lost indentation), so 'would fail' statements are inferred.
- Fabricated patients confirmed in combined_dataset.csv: 400 rows but 200 distinct IDs; for the 152 repeated IDs the gene vector is identical while clinical record, histology image and oral photo differ (e.g. TCGA-BA-4000-01 with 3 different clinical records). Images paired by class label only. Gene columns alone predict label at 0.988 (0.885 grouped by id) = synthetic; clinical columns ~0.55 (chance). Split is by row after pairing -> same gene vector in train and test.
- No fusion result was ever saved. train_fusion_simple.py uses torch.randn as image embeddings. Clinical MLP is at chance (AUC 0.495); a stale 0.826 came from a tumour-size leak. Genomic 0.95 is on 40 synthetic samples; the 98.3% in Macroscopic.ipynb is a 2023 Kaggle run with augmented copies across a random split.
- The platform's AI is fake: complete_model_orchestrator.py never calls the model; prediction is heuristics 'disguised as fusion model output'; 'SHAP' is a fixed weight table, 'Grad-CAM' a Gaussian blob, chat is keyword replies, login accepts any email + 8-char password; UI claims 97.3% sensitivity / 94.8% specificity / 50,000+ cases and carries unsafe text ('ORAL CANCER DETECTED', 'urgent biopsy'). Predictor refits StandardScaler on one row at inference (inputs become zeros); attention explainer likely returns a constant 0.25.
- Reusable: FusionTransformer layout (with missing-modality masking), leak-audit snippets (permutation importance, shuffled-label check), FastAPI skeleton + response contract, React wizard/results layout, Express auth pattern, llm_rag retrieval-prompt-JSON-fallback design (swap corpus, add fail-closed). Everything else (weights, CSVs, metrics, heuristics, marketing copy, .env/dev.db not read) should be discarded or rewritten.
- Plan for our models: registry of per-modality predictors (omics LR pipeline, slide ABMIL, Phikon patch) behind one interface returning prob + explanation + version; optional modalities, decision-level fusion, calibrated thresholds, real explanations (LR coefficients/SHAP, ABMIL attention, tile ranks), no accuracy claims beyond results*.md.

## Multi-site image test (leave-one-site-out) (results_loso.md, results_loso_gray.md)
Cancer vs non-cancer on three open sites (BreakHis, BACH 2018, IDC 50x50 patches), Phikon features + logistic regression, training sites cell-balanced; one whole site held out each time. Label map: BreakHis malignant=1; BACH InSitu+Invasive=1 (Normal+Benign=0); IDC IDC-positive=1. Non-cancer = benign tumor / normal / non-IDC tissue of cancer patients, NOT healthy donors.
- Colour features: held-out AUC BreakHis 0.55, BACH 0.58, IDC 0.58; mean 0.567 (per-site z-scoring: 0.581).
- Grayscale input (stain colour removed): BreakHis 0.46, BACH 0.69, IDC 0.42; mean 0.522 (z-scoring: 0.566). Only BACH improves; the others get worse.
- Conclusion: none of the held-out results is meaningfully above chance (0.5). Removing stain colour and aligning per-site feature statistics does not make the detector transfer, so stain colour is not the main cause; sites differ in scale/resolution, tissue type, label definition (benign tumor vs normal vs non-IDC) and acquisition. Within-site numbers (BreakHis 0.95 patient-level, IDC 0.93) must not be quoted as a general cancer detector.
- Caveats: BACH has only 400 images and no patient ids; IDC patches are 50x50 px (upsampled to 224); three sites only; frozen Phikon features with a linear head (no fine-tuning, no tile-level stain augmentation or Macenko normalisation tried). Research baseline, not clinical validation.
- Next ideas, not run: stain normalisation/augmentation with fine-tuning, matching magnification/scale across sites, tile-level MIL on whole-slide sets with normal and tumor from the same sites (e.g. CAMELYON), and a real healthy-donor source.

## Cancer vs healthy donors on gene expression: TCGA + GTEx (results_healthy.md, 2026-12-19)
Why: TCGA has no healthy people; its 'normal' samples are adjacent tissue from cancer patients. This tests the user's idea of adding a healthy-donor source (GTEx). Scripts: toil_download.sh, build_toil_breast.py, healthy_vs_cancer.py. Data: UCSC Xena Toil hub (TCGA and GTEx re-processed by one pipeline), log2(TPM+0.001), in H:/unicancer-data/toil and processed/toil_breast_*.
- Female only: GTEx breast in Toil is 99 male / 80 female and TCGA-BRCA is ~99% female, so mixing sexes would let a model detect sex. Groups: TCGA tumor 1,079, TCGA adjacent-normal 112, GTEx healthy 80. Patient/donor-grouped 5-fold CV x3, top-5000 variable genes chosen inside training folds, logistic regression.
- Source check: TCGA adjacent-normal vs GTEx healthy (both non-cancer) separate perfectly (AUC 1.000). The top genes are mostly pseudogenes, which points to a technical fingerprint (lab/sequencing), not cancer biology.
- Naive version (train TCGA tumor vs GTEx healthy): AUC 1.000, but the same model calls 73% of held-out TCGA adjacent-normal samples 'cancer' (mean p 0.67). It learned the source along with cancer, so its score is not trustworthy. Shuffled-label control 0.505.
- Fair version (train only on TCGA tumor vs TCGA adjacent-normal; GTEx never seen): internal AUC 0.999; 0 of 80 GTEx healthy samples called cancer (mean p 0.008); held-out tumors vs GTEx healthy AUC 0.999.
- Conclusion: first valid cancer-vs-healthy-people result in the project, gene expression only. A model that never saw the healthy source raises no false alarms on it. Limits: all tumors are TCGA, so sensitivity on another source's tumors is untested; only 80 healthy donors; GTEx is post-mortem; age not matched; no images (no GTEx breast slides flagged as available). Research baseline, not clinical validation.
- Next ideas, not run: score an independent cohort with the TCGA-trained model, e.g. GEO GSE58135 (one lab, RNA-seq: 42 TNBC + 42 ER+ tumors, 30 adjacent-uninvolved, 5 reduction-mammoplasty; different lab and pipeline, so needs careful normalisation); more GTEx female donors (GTEx v8, e.g. via recount3); age matching.

## External test on an independent cohort: GEO GSE58135 (results_external_gse58135.md, 2026-12-19)
Model trained ONLY on TCGA (tumor vs adjacent normal, Toil), never fitted on GSE58135. GSE58135 = one different lab, NCBI-processed RNA-seq TPM: 42 ER+ and 42 TNBC tumors, 51 adjacent-uninvolved, 5 reduction-mammoplasty (no known cancer); cell lines excluded. Harmonised on 13,344 protein-coding genes (1:1 NCBI-Ensembl), TPM re-normalised within them. Script: external_gse58135.py.
- Ranking (AUC): tumor vs adjacent 0.996, tumor vs healthy mammoplasty 1.000.
- Calls at p >= 0.5 with TCGA scaling (no adaptation): tumors 83/84 called cancer (ER+ 42/42, TNBC 41/42); adjacent-uninvolved 4/51 called cancer (ER+ 3/30, TNBC 1/21); healthy mammoplasty 0/5. Same model still calls 0/80 GTEx healthy cancer.
- Re-standardising GSE58135 on its own (variant B) keeps AUC but ruins calls (67-70% of adjacent called cancer) because its tumor/normal mix differs from TCGA: do not use per-cohort standardisation.
- Top genes are known tumor-stroma/desmoplasia markers (COL10A1, CTHRC1, COMP, BGN up in tumor; CES1, CLEC3B, haemoglobin down), not pseudogenes.
- Conclusion: the expression-based tumor-vs-normal-tissue detector transfers to a different lab and pipeline. Limits: only 5 healthy donors here; adjacent tissue is from cancer patients; expression only; one external cohort. Research baseline, not clinical validation.

## App: detection module (tumor vs normal breast tissue from gene expression)

Run (from the repo root): `python -P -E -m uvicorn --app-dir app server:app --port 8765`, then open http://127.0.0.1:8765

- `scripts/export_detection_model.py` trains the final model (all 1079 TCGA tumors + 112 adjacent normals, same recipe as the external test) and writes `app/models/detection_v1.joblib` (model, 19,102-gene table, training medians, evidence) and `app/data/demo_cases.npz` (140 GSE58135 tissue samples + 80 GTEx healthy women, none used in training). Before finishing, it checks that the app's own predictor code reproduces `results_external_gse58135.md` (42/42, 41/42, 3/30, 1/21, 0/5, 0/80 called tumor). Runtime is about 40 s.
- `app/detection_model.py`: shared model code (TopVar, pipeline, renormalise + log). `app/detection.py`: `DetectionPredictor` (name `omics:tumor_vs_normal`), which follows `app/predictor_interface.py`. Explanations are each sample's coefficient x standardised-expression contributions.
- Uploads: gene keys may be Ensembl IDs (with or without a version), gene symbols or NCBI GeneIDs, and values must be linear TPM. At least 90% of the model's 5,000 genes must be present; missing genes are filled with the training median, and the UI says how many. Log-looking input triggers a warning. The browser parses the file and sends JSON, so python-multipart is not needed.
- `app/server.py` (FastAPI) endpoints: `/api/info`, `/api/cases`, `/api/cases/{id}`, `POST /api/predict`, `/api/evidence/{external|healthy}` (serves the results files as written), and `/api/sample-upload` (an example TPM file). `app/static/index.html` is a single page with no build step: case browser with the true label hidden until revealed, verdict and score, gene contributions, limits, upload, evidence and model card.
- What it claims: the tissue looks like tumor tissue, or it doesn't. It does not say whether a person has cancer (see the sections above).
