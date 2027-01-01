# UNICANCER AI: multi-modal breast cancer evidence system with explanations

**New here? Read [START_HERE.md](START_HERE.md)**: how to run the app on any laptop, the review demo script, and where the presentation (`docs/UNICANCER_AI_review.pptx`) and report (`docs/REPORT.md`) are.

UNICANCER AI estimates how likely it is that a woman has breast cancer by combining several kinds of evidence, the way a clinician combines test results. Each module is a separate model, trained on public data, tested on data it never saw (other hospitals, labs or countries wherever that was possible), and each explains its own output. A fusion layer turns each module's score into a likelihood ratio and updates the probability step by step. A waterfall chart shows how much each result moved it.

It is a research prototype, not a medical device. The full write-up (design, methods, results, explanation tests, limitations) is in [`docs/REPORT.md`](docs/REPORT.md).

## The pathway and what each module achieved

Every number below is from data the model did not train on. The `results_*.md` files hold the full tables, controls and caveats.

| Stage | Question | Data | How it was tested | Result | Explanation shown |
|---|---|---|---|---|---|
| 1. Risk factors | How common is cancer in women like her? | BCSC, 2.39 M US screening mammograms | official held-out rows | AUC 0.645 (age alone 0.604); expected 4.88 vs observed 4.80 per 1,000, and within 0.1–0.4 per 1,000 in every age group | how each answer changed her odds vs leaving it blank; blank questions are averaged over similar women |
| 2. Blood (serum miRNA) | Does her blood carry a cancer signal? | GSE73002, GSE211692, GSE255660 | confound probes; prospective cohort | **not used**: the published near-perfect AUCs came from collection site, batch and date; prospective AUC 0.50–0.58 ≈ age alone | the confound evidence |
| 3a. Mammogram, whole image | Is there a cancer in this image, and where? | DMID (India), 510 digital images | grouped CV (blocks of consecutive images); external: MIAS (UK, film), CMMD (China, digital) | internal AUC 0.826; **MIAS 0.52 (fails on film)**; CMMD malignant vs benign 0.61 (age alone 0.68); scores shifted at both sites | exact per-tile contributions (tile map); top tile hits the cancer 58% vs 39% by chance (internal) |
| 3b. Mammogram, marked finding | Is this marked finding malignant? | DMID + MIAS findings | train on one site, test on the other | DMID→MIAS 0.712; MIAS→DMID 0.556 | class activation map over the finding |
| 4. Ultrasound | Is this marked lesion malignant? | BUSI (Egypt), BrEaST (Poland), BUS-BRA (Brazil) | leave-one-hospital-out (penalty chosen on the training hospitals only) | lesion-region AUC 0.884 / 0.778 / 0.795 on the unseen hospital; radiologist BI-RADS 0.930 / 0.891 (Poland / Brazil) | class activation map over the lesion; blurring its top quarter removes about a third of the evidence, random blurring none (80% of held-out crops) |
| 5. Biopsy tissue RNA | Is this tissue tumor? | TCGA (train), GSE58135 and GTEx (test) | external lab and pipeline | tumor vs adjacent AUC 0.996; tumors called 83/84, healthy GTEx 0/80, adjacent 4/51 | per-gene contributions |
| 6. Lymph-node slides | Has the cancer spread to a node? (staging) | CAMELYON17, 5 Dutch hospitals | leave-one-hospital-out | attention-MIL AUC per unseen hospital 0.91–0.98 (pooled 0.954, ImageNet-ResNet50 patch features; the pathology model CHIEF gave 0.950); patient level 0.952 | attention over tissue patches (maps on the slide grid); the most-attended patch lies inside the pathologist's tumour outline in 65% of slides vs 4.9% by chance (100% for macro-metastases) |

**Are the explanations right?** (`results_explanations.md`)
- Linear modules (risk, genes, mammogram tiles) show exact contributions, faithful by construction.
- Slide attention: removing the 1% most-attended patches pushes 48% of metastatic slides below 0.5; removing 1% at random, none. Checked against CAMELYON17's tumour outlines (never used in training): the top patch is tumour in 65% of slides vs 4.9% by chance. On hospitals the model never saw: 58% (macro-metastases 17 of 17); when the model calls a slide positive, its top patch is tumour in 86% of slides, and when it calls negative, in 16%.
- Ultrasound lesion map: blurring the most supportive quarter weakens the call, random blurring does not, and blurring the least supportive quarter strengthens it.
- The mammogram tile map points at the cancer inside DMID (58% vs 39%) and only weakly on external film (39% vs 27%), where the model itself fails.

**Fusion:**
- Posterior odds = pre-test odds × Π LR.
- Each LR comes from Platt scaling of the module's held-out scores (class-balanced), capped at log10 of the smaller validation class size.
- The held-out scores are the most external ones available: tissue RNA on GSE58135 + GTEx, ultrasound on each hospital scored by a model that never saw it, the whole mammogram on MIAS (another country, film). The mammogram's LR is therefore close to 1: it barely moves the result, because it did not transfer.
- Multiplying assumes the tests' errors are independent given the truth. This was checked where two tests were measured on the same women (`results_fusion_check.md`: ultrasound AI and radiologist BI-RADS, two hospitals):
  - the errors were partly shared (Spearman 0.1–0.4);
  - the combined probability was off by up to 0.45 in some score ranges across hospitals;
  - adding the AI improved BI-RADS in Brazil (0.891 → 0.921) and matched it in Poland (0.930 → 0.927 product, 0.940 stacked).
- A second check, age + mammogram score on 1,872 CMMD breasts (`results_fusion_check_cmmd.md`), found nearly independent errors (Spearman 0.15 / 0.04); there the product matched a jointly fitted model (AUC 0.703 vs 0.703) and was calibrated within about 0.05. Evidence from different sources (a risk factor and an image) combines well; two readings of the same image need care.
- So the app presents the final number as an illustration of how evidence combines, not as a calibrated risk.
- **The person-level answer** uses the likelihood-of-malignancy bands radiologists already use (ACR BI-RADS): cancer unlikely at 2% or less (follow-up), uncertain with a biopsy advised between 2% and 95%, cancer highly likely at 95% or more. Only a biopsy confirms cancer.

## What did not work (kept as evidence)

- **Blood miRNA:**
  - GSE73002: perfect separation was a site and batch artifact. Hospital non-cancer patients were called cancer 100% of the time, and the authors' own train→test batches gave AUC 0.506.
  - GSE211692: every control source separates from the hospital patients with AUC 1.000, and the 602 breast cancers measured in 2015 all sat on one chip lot, run weeks after the controls.
  - GSE255660, prospective: no signal beyond age (`results_blood*.md`).
- **Histology patches across labs:** BreakHis, BACH and IDC detectors fall to chance in other labs, even with grayscale or per-site normalisation (`results_loso*.md`).
- **Whole-image mammography:** the DMID model reached 0.83 inside DMID but 0.52–0.54 on UK film, calling most normal films cancer (`results_mammo_mias*.md`), and 0.61 for malignant vs benign on digital images from China (`results_mammo_cmmd.md`).
- **Whole-image ultrasound:** trained in one hospital, it gave AUC 0.60–0.65 in two others. Lesion-region crops and multi-hospital training fixed most of this (`results_ultrasound*.md`).
- **TCGA tumor vs GTEx healthy, naive:** it learned the data source (`results_healthy.md`).

## Run the app

```
python -P -E -m uvicorn --app-dir app server:app --port 8765
```

On a new laptop: `pip install -r requirements.txt` first (Python 3.13), or double-click `run_demo.bat` on Windows.

Then open http://127.0.0.1:8765. The tabs are Overview, Person work-up (fusion waterfall), Mammogram, Ultrasound, Tissue RNA, Lymph nodes, Blood (negative result) and Evidence (all results files).

The app needs only the files in `app/models` and `app/data`. The image modules download the ImageNet ResNet50 weights (timm `resnet50.a1_in1k`) on first use.

To check that every endpoint works after a change (74 checks in about 40 s, no server or data disk needed): `python -E tests/smoke_test.py`. It tests behaviour (status codes, clear errors for bad input, probabilities in range, the fusion arithmetic), not accuracy; accuracy is in the `results_*.md` files.

## Reproduce

Data lives on `H:\unicancer-data` (not in git). Each script writes its own results file; `WORKLOG.md` is the full chronological log of the run that built this version.

| Module | Scripts (in order) |
|---|---|
| Risk | `risk_bcsc.py` |
| Blood | `blood_mirna.py`, `blood_gse211692.py` (+ `blood_gse211692_months.py`), `blood_gse255660.py` |
| Mammogram | `mammo_dmid.py`, `mammo_mias.py` (`MIAS_SCALE=phys` for matched scale), `mammo_roi_lodo.py`, `mammo_roi_demo.py`, `download_cmmd.py`, `mammo_cmmd.py`, `fusion_check_cmmd.py` |
| Ultrasound | `us_extract.py` (per cohort manifest), `us_detect.py`, `us_lodo.py`, `us_lodo_extra.py` (builds the app bundle), `fusion_check.py` |
| Tissue RNA | `healthy_vs_cancer.py`, `external_gse58135.py`, `export_detection_model.py` |
| Slides | `download_camelyon_feats.py`, `slides_camelyon.py` (`SLIDE_ENC=chief` or `r50`), `slides_attention_maps.py` |
| Fusion calibration and demo cases | `calibrate_lr.py` |
| Explanation tests | `explain_faithfulness.py` (deletion tests; pointing against CAMELYON17 tumour outlines) |
| App behaviour | `tests/smoke_test.py` |

## Data sources and licences (all public)

- BCSC Risk Estimation Dataset (NCI-funded BCSC; Barlow et al. 2006).
- DMID (figshare).
- CMMD (TCIA, CC BY 4.0; Cui et al. 2021).
- MIAS (Suckling et al. 1994).
- BUSI (Al-Dhabyani et al. 2020).
- BrEaST-Lesions_USG (TCIA).
- BUS-BRA (Zenodo).
- TCGA-BRCA and GTEx via UCSC Xena Toil.
- GEO GSE58135, GSE73002, GSE211692, GSE255660.
- CAMELYON17 patch features (Hugging Face `Dearcat/CPathPatchFeature`).
- CAMELYON17 tumour outlines for 50 slides (CC0; public `camelyon-dataset` S3 bucket; Bandi et al. 2019), used only to test the attention maps.

The VinDr-Mammo copy on Hugging Face was deliberately not used (data-use agreement). A third mammography site with normal images would be the next step for the whole-image model: CDD-CESM (TCIA, downloadable only through IBM Aspera), INbreast (on request) or VinDr-Mammo (PhysioNet credentialing).

---

## The pattern across modalities

The same lesson showed up in every image modality: **models that look at the lesion transfer between hospitals; models that look at the whole image learn the hospital.**

| Modality | Whole image on an unseen site | Lesion / region on an unseen site |
|---|---|---|
| Ultrasound | 0.60–0.75 | 0.78–0.88 |
| Mammography | 0.52–0.54 (film) | 0.71 (DMID→MIAS) |
| Histology patches | ≈ 0.5 | (patch = region; failed across labs) |
| Lymph-node slides | (attention over all patches, 5 hospitals) | 0.90–0.99 per unseen hospital |

Training on several sites helped too: ultrasound ROI from two hospitals beat ROI from one by 0.04–0.05 every time.

# Project history: earlier experiments (TCGA-BRCA linked dataset and first detectors)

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
