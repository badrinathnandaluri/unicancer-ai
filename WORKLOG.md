# UNICANCER AI: autonomous work log

This is the running log of a solo run, started 2026-12-19 while the user is away for about 15–20 hours. It is updated after every step. **If a chat session is lost, read this file first, then continue from "Next" at the bottom.**

## Goal (set by the user)
A **multi-modal cancer diagnosis system with explainable AI** that decides whether a **person** has (breast) cancer. I have full freedom over the route, may use helper agents, pip installs and local git commits (no push), and must keep this log.

## Ground rules I keep
- **Honesty:** every number comes from a script and data the model never trained on. Never reuse the teammates' fabricated numbers (95.08%, 97.3%, 98.3%). Say plainly what each module can and cannot claim.
- **Machine:** 2 cores, 11.8 GB RAM, no GPU. Heavy jobs follow the lock file `D:\git practice\.heavy-job.lock`.
- **Disks:** D: keeps at least 10 GB free. Large data goes to `H:\unicancer-data`. Never touch G:.
- **USB disk:** if H: drops, wait 5–10 minutes, do work that doesn't need H:, then check again.
- **Runtime:** run Python as `python -P -E`.

## Where things stood at the start (2026-12-19)
- **Tissue RNA (tumor vs normal tissue):** TCGA-trained logistic regression. External test on GSE58135: AUC 0.996. Called tumor: 83/84 tumors, 4/51 adjacent-normal and 0/5 healthy. GTEx healthy donors: 0/80. It is in the app as the detection module (`app/`).
- **TCGA multi-omics + CHIEF slide features:** subtype and histology only. The TCGA slides are all tumor, so they can't be used for detection.
- **Histology patch detectors:** work within one dataset but do not transfer across sites (leave-one-site-out AUC about 0.5).
- **Gap for the goal:** everything so far is *tissue-level* (is this tissue tumor?). Nothing is *person-level* (does this person have cancer?) with real healthy controls, apart from GTEx tissue.

## Plan for this run
1. **Blood expert (person-level):** serum microRNA, GEO GSE73002 (about 1,280 breast cancer patients vs about 2,700 non-cancer controls). Includes batch/confound checks and, if one exists, an external cohort.
2. **Imaging expert (person-level, screening/diagnostic):** breast ultrasound or mammography with normal cases and a cross-dataset test.
3. **Tissue experts (confirmation):** the RNA module that already exists; histology where it validates.
4. **Fusion:** each expert gives a calibrated likelihood ratio, and these are combined into a posterior with a stated prior. The conditional-independence assumption is stated openly. The explanation is per-modality evidence (a waterfall), plus each expert's own explanation (gene/miRNA contributions, image saliency).
5. **App:** a multi-modal case page, an evidence page and limits.
6. **Write-up:** README, results files and a final summary for the team.

## Log
### 2026-12-19
- Saved the run rules to memory (`d--te-po/memory/unicancer-autonomous-run.md`). Stopped my app server. Sleep is already off on mains power.
- Disk free: C: 21 GB, D: 16 GB, H: 207 GB.
- Installed: torch, torchvision, PIL. Installing in the background: timm, lightgbm, shap, h5py.
- Started a separate git repo for unicancer-ai (it was untracked inside the parent `D:\git practice` repo). Local commits only.

- Packages: timm 1.0.32, lightgbm 4.7.0, shap 0.54.1, h5py 3.16.0 and tabulate installed and import correctly. Git repo `unicancer-ai/.git` created; first commit 6dcc001.
- Launched 3 helper agents (web research only): serum-miRNA cohorts and confounds; breast imaging datasets with normal cases and direct download; CAMELYON16 features, BCSC risk data and Coimbra.
- **GSE73002 downloaded:** `H:\unicancer-data\gse73002\GSE73002_series_matrix.txt.gz` (57 MB) plus `GPL18941_table.txt` (miRNA names).
  - 4,113 sera × 2,540 miRNAs, log2, quantile-normalised by the submitters (Toray). The undetected value is the chip minimum minus 0.1.
  - Groups: breast cancer 1,280; non-cancer 2,686; benign breast disease 54; prostate disease 93.
  - Title prefix TR/TS is the authors' training/test split: TR = BC 74, NC 1,343, PD 93; TS = BC 1,206, NC 1,343, BBD 54.
  - No age or sex in GEO.
- **TCGA tissue miRNA** (`H:\unicancer-data\xena\TCGA-BRCA.mirna.tsv.gz`): 1,091 primary tumors, 104 normals and 7 metastases. This allows a paired tissue fusion test (RNA + miRNA on the same samples) if needed.
- Wrote `app/fusion.py`: likelihood-ratio evidence fusion with pre-test presets (screening 0.5%, symptomatic 5%, study 50%). Each LR is capped at log10 of the smaller validation class. The output is a waterfall explanation.
- Wrote `scripts/blood_mirna.py` (experiments E1–E5, output `results_blood.md`). The first run failed on platform-table parsing; fixed and re-running.

- **BLOOD RESULT (results_blood.md): GSE73002 cancer vs non-cancer AUC 1.000 is a site/batch artifact.**
  - PC1 alone gives AUC 0.958.
  - Benign breast disease and prostate disease (hospital non-cancer) are 100% called cancer, and a site classifier reaches AUC 1.000.
  - The authors' TR→TS split gives AUC 0.506; their cancers in TR vs TS are separable at 1.000, so they are different batches.
  - The honest within-hospital signal is BC vs BBD: AUC 0.699 (BBD n = 54).
  - **Decision:** do not ship a GSE73002 cancer-vs-healthy blood test. Look at GSE211692 for controls collected the same way.
- **Helper agent report: slides and risk data** (files copied to `H:\unicancer-data\camelyon`, `bcsc`, `coimbra`).
  - CAMELYON in HF Dearcat/CPathPatchFeature: `camelyon/chief/pt_files` holds C17 `patient_XXX_node_Y` (494 files, 8.25 GB) and C16 as `slide_1..399`, an inferred mapping in the reference.csv row order (unconfirmed). r50 keeps the original names.
  - C17 `stages.csv` gives labels and centre: centres 0–4 are blocks of 20 patients. Slide labels: negative 318, itc 36, micro 59, macro 87.
  - C16 `reference.csv` has a center column (0 / 1).
  - BCSC Risk Estimation v1: 2,392,998 mammograms, 11,638 cancers in 1 year, aggregated with counts, training flag. No registration needed.
  - Coimbra: 116 people, routine blood (64 cancer / 52 healthy).
  - GSE211692: 675 BC, 5,643 no-cancer, 31 BBD, with sex and age; processed matrix 220 MB.
  - GSE27562: PBMC expression, 161 samples.
  - DELFI is controlled access.
- **Helper agent report: imaging.**
  - Ultrasound, all direct downloads:
    - BUSI (HF mirror `gymprathap/Breast-Cancer-Ultrasound-Images-Dataset`, 204 MB): 133 normal, 437 benign, 210 malignant; about 19% duplicates; no patient ids; calipers and text burned in.
    - BrEaST-Lesions_USG (TCIA, 70 MB): 256 patients, 154 benign, 98 malignant, 4 normal.
    - BUS-BRA (Zenodo, 134 MB): 1,064 patients, benign and malignant, 4 scanners.
    - BUS-UCLM needs a browser (Mendeley Cloudflare), so it is skipped.
  - Mammography: DMID (figshare, TIFF 4.64 GB, 510 images, 200 normal); MIAS (Cambridge, 1.5 GB, film); CDD-CESM needs the Aspera app. VinDr HF copies breach the DUA: do not use.
- Started the CAMELYON17 CHIEF download → `H:\unicancer-data\camelyon\c17_chief` (about 2 MB/s, roughly 1 hour). Started the GSE211692 download → `H:\unicancer-data\gse211692`.
- Wrote `scripts/risk_bcsc.py`; not run yet.

- **Helper agent report: serum miRNA** (annotated sheet copied to `H:\unicancer-data\gse73002\GSE73002_sample_sheet_annotated.tsv`; external matrices in `H:\unicancer-data\blood_external\`).
  - GSE73002 controls: M + NB = NCGG Biobank, elderly, both sexes, about half with dementia. XA = Yokohama Minoru Clinic, healthy women aged 35+.
  - Cancers: NCC Biobank at −20 °C (test) or NCC Hospital at −80 °C (train). Arrays were run in different months for cases and controls.
  - 1,376 GSE211692 arrays are byte-identical to GSE73002 arrays.
  - The authors' own follow-up paper (Matsuzaki 2023) admits the storage confound.
- **RISK RESULT (results_risk.md):** BCSC held-out AUC 0.639 (age alone 0.603). Calibration: expected 4.86 vs observed 4.80 per 1,000. Codes verified against the BCSC dictionary. Model at `app/models/risk_bcsc_v1.joblib`. **This becomes the pre-test probability.**
- **BLOOD RESULT 2 (results_blood_gse255660.md):** GSE255660 is a prospective US study, serum taken after an abnormal mammogram, 58 malignant / 207 benign, same collection for both. Results:
  - miRNA L2 LR: test AUC 0.50–0.54, CV 0.50–0.53.
  - Top-20 selected: 0.585 / 0.578. LightGBM: 0.583 / 0.613.
  - Age alone: 0.600 / 0.624. Shuffled-label control: 0.591.
  - **Conclusion: once the collection confound is designed out, serum miRNA adds nothing beyond age.** The blood module will be shown as a documented negative result, not used as evidence (LR ≈ 1).
  - The 12 + 12 "extra" sera are dilution replicates.
- **ULTRASOUND RESULT, BUSI internal (results_ultrasound.md):**
  - 607 duplicate clusters among 780 images.
  - Grouped CV AUC: cancer vs no cancer 0.894 (naive 0.926 = leak); malignant vs benign 0.903; abnormal vs normal 0.928.
  - CAM pointing game: the peak lands in the lesion mask 0.245 of the time vs a 0.100 baseline. The frozen-feature model leans on context. Consider fine-tuning.
  - External sets are still downloading: BrEaST from TCIA (slow, about 30 KB/s), then BUS-BRA.

- **BLOOD RESULT 3 (results_blood_gse211692.md, women only):**
  - Every control source (NB, M, XA, CHC) is separable from hospital benign patients and from breast cancer with AUC 1.000.
  - Breast cancer vs hospital benign: 0.935 overall, but only 0.61 and 0.89 within single months.
  - Breast cancer vs other cancers: 0.998; all 2015 breast cancer arrays are on one chip lot, SH4Y.
  - **Final blood decision: no serum-miRNA module as evidence.** The UI "Blood" tab explains the negative result.
- **APP (multi-modal) built:**
  - `app/server.py` endpoints:
    - risk: `/api/risk/schema`, `POST /api/risk`
    - tissue RNA (existing): `/api/cases`
    - ultrasound: `/api/us/cases`, `/api/us/cases/{id}`, `POST /api/us/predict` (data-URL image)
    - lymph nodes: `/api/slides` (reads `app/data/slides_demo.json`)
    - fusion: `POST /api/fusion` (pretest or risk_answers, plus ultrasound case or p, plus RNA case or p)
    - evidence: `/api/evidence/{key}`
  - `app/risk.py`: RiskModel with per-factor contributions vs the average woman.
  - `app/ultrasound.py`: UltrasoundPredictor with exact CAM overlay as a PNG data URL; the backbone loads lazily.
  - `app/fusion.py`: LR combination and waterfall.
  - `app/static/index.html` + `app.js`: tabs Overview / Person work-up / Ultrasound / Tissue RNA / Lymph nodes / Blood / Evidence.
  - `scripts/calibrate_lr.py` writes `app/models/calibration.json` and copies the external ultrasound demo images to `app/data/us_demo/`.
  - Tissue RNA calibration: a = 0.821, b = −0.871, cap 10^1.92. Reliability per quintile is fine.
  - Smoke test: all endpoints return 200; slides returns 404 until built. Fusion example: pretest 1.0% plus tumor RNA (LR 78) gives 45%.
- Mammography (DMID) is deferred: no patient ids (views of one woman could leak). Queue its download after CAMELYON17 if time allows.

- Downloads done:
  - CAMELYON17 CHIEF: 494/494, 8.2 GB → `H:\unicancer-data\camelyon\c17_chief`.
  - C17 patch coordinates: 500 h5 → `c17_coords`.
  - BrEaST: 256 patients, BI-RADS included → `ultrasound/breast/raw` and `manifests/breast.csv`; features in `feats_breast.npz`.
  - BUS-BRA: 1,875 images, 1,064 patients, BI-RADS, 4 devices → `ultrasound/busbra/raw/BUSBRA` and `manifests/busbra.csv`.
- **Coordinates do NOT match CHIEF features:** patient_000_node_0 has 4,682 coordinates vs 3,838 CHIEF patches. Only r50 (1024-d) matches 4,682.
  - So spatial attention maps need r50 features. Downloading C17 r50 (15 GB) → `c17_r50` (log `logs/dl_c17_r50.log`).
  - This also gives a CHIEF vs ImageNet-ResNet50 encoder comparison.
  - `scripts/slides_attention_maps.py` currently assumes the coordinates match the features. **Must switch it to r50** (cache and model) before use.
- Mammography downloads running in the background (`logs/dl_mammo.log`): DMID TIFF 4.6 GB → `H:\unicancer-data\mammo\dmid`; MIAS 1.5 GB → `mammo/mias`. Analysis is optional.
- New scripts:
  - `scripts/fusion_check.py`: radiologist BI-RADS + AI score on the same women, cross-cohort; tests the LR-product assumption.
  - `scripts/us_finetune.py`: fine-tuned ResNet18, CAM-exact.
- Running (03:20): BUS-BRA feature extraction and `slides_camelyon.py` (PCA-128 keeps 94.7% of variance).

### 03:40 — ultrasound external result (bad) and the remedy
- `us_detect.py` re-run with both external sets (`results_ultrasound.md`, `ultrasound_v1.joblib` now holds the external scores):
  - BUSI-trained model on **BrEaST: AUC 0.647** (0.577–0.714); radiologist BI-RADS on the same patients 0.932.
  - On **BUS-BRA: AUC 0.595** (0.560–0.633); BI-RADS 0.891.
  - So the BUSI model does NOT transfer to other hospitals. Its CV 0.90 was a one-hospital number. This matches the CAM test (pointing 0.245: the model leans on context, not the lesion).
- Remedy under test: `scripts/us_lodo.py` (running, `logs/us_lodo.log`).
  - Lesion-region crops (ROI from the radiologist's mask, 25% margin), so the model sees the lesion rather than the whole screen.
  - Multi-site training, judged by leave-one-dataset-out: train on two cohorts, test on the third.
  - If ROI + multi-site is clearly better, the app's ultrasound module becomes "second reader of a marked lesion" (`ultrasound_roi_v2.joblib`) and the calibration uses its LODO scores.
- Slides (CHIEF, LOHO): centre 0 done after 1,348 s: mean-pool 0.868, max-pool 0.938, ABMIL 0.990. Four more centres, about 1.5 h.
- Downloads: DMID TIFF done (4.6 GB). MIAS is downloading. C17 r50 161/498 (3.2 MB/s).
- Machine: 2 cores / 4 threads, 11.8 GB RAM (about 2 GB free). So at most two torch jobs at 2 threads each.

### 04:10 — app code for the lesion-ROI ultrasound mode, and mammography prep
- Ultrasound ROI mode written; it switches on automatically when `app/models/ultrasound_roi_v2.joblib` exists (`US_MODEL=v1` forces the old one):
  - `app/ultrasound.py`: `square_box`, `overlay_roi`, and `predict_image(im, lesion_box, cohort)`. The `cohort` argument scores demo cases with the model that never saw that hospital.
  - `app/server.py`: `US_BUNDLE`, `lesion_box` in the upload body, and a fusion note that the ultrasound LR is lesion-level, so a screening-level start is conservative.
  - `app.js`: `markLesion` canvas (drag a box) for uploads.
  - `calibrate_lr.py`: ROI branch (LODO scores; demo cases with `lesion_box` + cohort).
  - `us_lodo.py` now also saves `lodo_models`. **Re-run it once** after the first run finishes (the cached ROI features make it fast) so the bundle has them.
  - `fusion_check.py` now also covers the ROI model, with a clean protocol: train on BUSI + A, out-of-fold scores on A, test on B.
- DMID mammography: zip extracted to `H:\unicancer-data\mammo\dmid\raw\TIFF Images` (510 TIFFs, 4751×6000 RGBA; plus a duplicate "IMG279 - Copy" and an `Info.txt`). The zip's .py was not run.
  - Coordinates use a top-left origin (checked visually: circles fall on the masses).
  - Labels: Metadata.xlsx gives 200 normal, 146 benign, 130 malignant, 34 undefined. The older `Info.txt` disagrees on 30 findings (16 images).
  - No patient ids, but consecutive image numbers are one woman's views (e.g. IMG003–006 = the 4 views). So CV groups blocks of 20 consecutive images.
  - Script `scripts/mammo_dmid.py`:
    - tiles (4× downscale, 224 px, ResNet50) with mean-pool LR (exact tile contributions), max-pool LR and gated-attention MIL;
    - controls: shuffled labels, density, view, label-file sensitivity;
    - pointing game against the malignant circles;
    - ROI finding-level malignant vs benign, compared with the radiologist's finding type;
    - outputs `mammo_v1.joblib` and `mammo_demo.json`.
  - Downscaled PNGs are being generated now (`png4/`).
- MIAS download is slow (about 180 MB of 1.5 GB at 03:47).

### 04:45 — ultrasound decided: lesion-ROI, three hospitals
- `results_ultrasound_lodo.md`: patient-level AUC on the held-out hospital, trained on the other two:

  | Held out | Whole image | Lesion ROI |
  |---|---|---|
  | BUSI | 0.748 | **0.807** |
  | BrEaST | 0.625 | **0.755** |
  | BUS-BRA | 0.600 | **0.752** |
  | Mean | 0.658 | **0.771** |

  Training on two hospitals beats one every time (+0.04 to +0.05 for ROI). Radiologist BI-RADS: 0.930 / 0.891.
- **Decision: the app uses `ultrasound_roi_v2.joblib`** (lesion box needed).
  - Calibration comes from the LODO scores: 650 malignant / 1,313 benign patients, a = 0.40, b = 0.34, cap 10^2.81.
  - 76 demo cases (16 BUSI, 30 BrEaST, 30 BUS-BRA), each with its lesion box and scored by the model that never saw its hospital.
  - Predictor test OK. Held-out scores for BrEaST malignant demo cases are low (0.05–0.10) where the final model, which trained on them, says 0.8–0.9: this is exactly why the held-out models are used.
- `results_fusion_check.md` (BI-RADS LR from an ordinal logistic fit; a per-category table broke on 4a/4b/4c):
  - ROI AI + BI-RADS on BUS-BRA: 0.891 → 0.918. On BrEaST: 0.930 → 0.896 for the product, 0.917 stacked.
  - Within-class dependence ρ = 0.1–0.3.
  - Calibration of the LR product across hospitals is off by up to about 0.25. The fusion assumption text in `app/fusion.py` now says so.
- Server evidence pages added: `ultrasound_lodo`, `fusion_check`, `mammo`.
- Slides (CHIEF) LOHO, centres 0–3, ABMIL: 0.990, 0.904, 0.947, 0.995. Centre 4 is running.
- `mammo_dmid.py` running (`logs/mammo_dmid.log`).

### 04:30 — slides (CHIEF) done; mammography modules in progress
- `results_slides_camelyon17.md` (CHIEF features, leave-one-hospital-out, 494 slides):
  - ABMIL per-hospital AUC 0.990, 0.904, 0.947, 0.995, 0.992; **pooled 0.950**. Balanced accuracy 0.861. Sensitivity: macro 0.988, micro 0.737. Specificity 0.835.
  - Max-pool LR pooled 0.877; mean-pool 0.786.
  - Patient level (most suspicious node): ABMIL AUC 0.938, sensitivity 0.923, specificity 0.457.
  - Wrote `app/models/slides_c17_abmil.pt` and `app/data/slides_demo.json` (CHIEF scores, no maps).
- Started: `SLIDE_ENC=r50` run, then `slides_attention_maps.py` (task b9e8j4m5m; logs `slides_c17_r50.log`, `slides_maps.log`).
- MIAS downloaded (1.6 GB) and extracted to `H:\unicancer-data\mammo\mias\raw\MIASDBv1.21`.
  - 322 PGM films, 4320 px wide and stored sideways (landscape). Truth table parsed from `00README.pdf` into `mias_findings.csv` and `readme.txt`.
  - 207 normal, 63 benign, 52 malignant images.
  - Coordinates use a **bottom-left origin** (checked visually). Odd/even ids are the left/right breasts of one woman (161 women).
  - Script `scripts/mammo_mias.py`: external test of `mammo_v1` (image level, per woman, pointing) and of the DMID ROI model (finding level). Run it after `mammo_dmid`.
- App: `app/mammo.py` (MammoPredictor shares the ResNet50 with the ultrasound module; exact tile contributions).
  - Server: `/api/mammo`, `/api/mammo/truth/{id}`, `POST /api/mammo/predict`, fusion `mammo_case` / `mammo_p`, `INFO.summary` (mammo CV AUC, ultrasound LODO AUCs).
  - UI: Mammogram tab and work-up step 2. The overview now has 6 stages and the measured fusion caveat.
  - `calibrate_lr.py` has a mammo branch (out-of-fold, internal only).

### 05:20 — mammography (DMID) done
- First attempt crashed with a MemoryError: the ROI step ran while the r50 slide job preallocated about 2.5 GB. The tile cache had already been saved.
- Re-ran with leaner crops (crop the RGBA image first, then convert to L). OK.
- `results_mammo_dmid.md` (grouped CV, blocks of 20 consecutive images):
  - **A. cancer in the image** (130 malignant vs 346 normal+benign): mean-pool LR **0.826 ± 0.009** (repeat-0 CI 0.793–0.870); max-pool LR 0.854; attention MIL 0.731.
  - B. any finding vs normal: 0.753.
  - Controls: shuffled 0.489; density alone 0.433; view alone 0.548; only images where both label files agree 0.839.
  - Pointing: the top tile hits the malignant circle in 0.578 of images (MIL attention 0.461; a random breast tile 0.391).
  - ROI finding level, malignant vs benign: 0.860. The radiologist's finding type alone gives 0.883; both together 0.932.
- The app uses the mean-pool model (exact tile contributions). Max-pool is about 0.03 higher but has no exact decomposition.
- `calibrate_lr.py` re-run: mammo a = 0.785, b = 0.474, cap 10^2.11 (out-of-fold, internal only). Ultrasound ROI and tissue RNA unchanged.
- `mammo_mias.py` started (external test, `logs/mammo_mias.log`).
- r50 slides: centre 0 ABMIL 0.981 (CHIEF 0.990); max-pool 0.870 (CHIEF 0.938).

### 05:45 — second external mammography set (CMMD) downloading; physical scale
- **Physical scale:** DMID's 4751×6000 matches a 24×30 cm detector at 50 µm, so the 4× downscale gives 0.2 mm pixels.
  - MIAS is 50 µm, so ÷4 gives the same physical scale. Resizing to 1500 px tall, as the app does with uploads, gives 0.144 mm (1.4× off).
  - `mammo_mias.py` now has `MIAS_SCALE=phys` (writes `results_mammo_mias_phys.md`). The default run (1500) is in progress.
- **CMMD** (TCIA, CC BY 4.0): 1,775 women, GE Senographe DS, DICOM 2294×1914 at 0.094 mm, 8-bit. 22.9 GB. Clinical labels per breast: 1,316 malignant, 556 benign; no normals.
  - `scripts/download_cmmd.py` uses the public NBIA API (`getImage` per series) with 4 threads and is resumable. It writes to `H:\unicancer-data\mammo\cmmd\raw\<PatientID>\<SeriesUID>\`. Log: `logs/dl_cmmd.log`, about 1.7 MB/s (roughly 1.5 h).
  - `CMMD_clinicaldata_revision.xlsx` downloaded.
  - `pydicom` installed (pip, approved).
  - `scripts/mammo_cmmd.py`: scores every image at 0.2 mm with `mammo_v1` (resumable cache `scores_phys.csv`). Reports breast-level AUC (malignant vs benign), by lesion type, and an age-alone reference.
- r50 slides: centre 1 ABMIL 0.913 (CHIEF 0.904).

### 06:05 — mammography does not transfer to film; finding-level partly does
- `results_mammo_mias.md` (whole-image `mammo_v1` on MIAS, nothing fitted on MIAS):
  - Cancer in the image: AUC **0.524** (0.431–0.611); per woman 0.484.
  - 62% of normal films are called cancer.
  - Pointing 0.245 vs random 0.178.
- `results_mammo_mias_phys.md` (matched physical pixel, 0.2 mm): 0.560 (0.466–0.640). So scale is not the main reason: the film domain is.
- `results_mammo_roi.md` (finding level, ROI crops):
  - DMID→MIAS **0.712** (0.608–0.812), against 0.604 for finding type alone.
  - MIAS→DMID 0.556 (MIAS is small film).
  - Final ROI model on both sites: `app/models/mammo_roi_v1.joblib`, with the cross-site scores and per-site held-out models.
- **Pattern across modalities:** lesion-centred models transfer between hospitals far better than whole-image models (ultrasound 0.77 vs 0.66; mammography 0.71 vs 0.52–0.56).
- CMMD scoring started on the part downloaded so far (`logs/mammo_cmmd.log`, resumable). Download at 1,025/1,775.
- r50 slides: centre 2 ABMIL 0.961 (CHIEF 0.947).

### 06:35 — ultrasound improved by honest penalty choice; fusion check re-run; marked-finding mammogram in the app
- `results_ultrasound_lodo_extra.md`, on cached ROI features. Held-out hospital AUC:
  - baseline (alpha 100): 0.807 / 0.755 / 0.752, mean 0.771;
  - **B, alpha chosen by inner leave-one-hospital-out on the training hospitals only: 0.884 / 0.778 / 0.795, mean 0.819**;
  - A, per-hospital standardisation (transductive): mean 0.795;
  - A + B: 0.820.
- **App bundle rebuilt with B** (`ultrasound_roi_v2.joblib`, version v2.1; final alpha 1000 chosen by LODO over all three). Per-hospital held-out models are kept for the demo cases.
  - `calibrate_lr.py` re-run: ultrasound a = 1.61, b = 0.50.
- `fusion_check.py` re-run with the penalty chosen on the fitting hospitals:
  - AI alone 0.778 / 0.795.
  - Brazil: BI-RADS 0.891 → 0.921 (product and stacked).
  - Poland: 0.930 → 0.927 for the product, 0.940 stacked.
  - Dependence ρ up to 0.39. The product's miscalibration reaches about 0.45 in the middle bins.
  - The fusion caveat in the app and README is updated. The old alpha-100 file is kept in the scratchpad.
- **Mammography, finding level (`mammo_roi_v1`):**
  - `scripts/mammo_roi_demo.py` gives 24 demo findings (12 DMID scored by the MIAS-trained model, 12 MIAS scored by the DMID-trained model), with zoomed CAM overlays → `app/data/mammo_roi_demo.json`.
  - Server: `/api/mammo/findings`, `POST /api/mammo/finding` (lesion box, context zoom). UI: a "Marked finding" section in the Mammogram tab.
  - Calibration `mammo_finding`: slope 0.03, so LR ≈ 1. Pooled cross-site scores are dominated by the near-random MIAS→DMID direction: this evidence carries little weight on a new site. It is not used in fusion.
- `UltrasoundPredictor` takes optional `net` (shared backbone) and `caveats`.
- Commit 3145208 (before these changes).
- CMMD download complete: 1,775 patients, 5,202 DICOMs. Scoring is at 300/1,775 patients.
- r50 slides: LOHO ABMIL 0.981 / 0.913 / 0.961 / 0.984 / 0.969 (CHIEF 0.990 / 0.904 / 0.947 / 0.995 / 0.992). The final model and maps are running.

### 07:00 — r50 slides done (adopted); DINOv2 ultrasound tried (not adopted)
- `results_slides_camelyon17_r50.md`, ABMIL leave-one-hospital-out:
  - per hospital 0.981 / 0.913 / 0.961 / 0.984 / 0.969; **pooled 0.954** (CHIEF 0.950);
  - balanced accuracy 0.892 (CHIEF 0.861); specificity 0.915 (0.835);
  - **patient AUC 0.952** (0.938), patient specificity 0.714 (0.457).
  - Pooled-LR baselines are much worse with r50 (0.73–0.74).
  - **Decision: the app uses r50.** Scores and attention maps come from the same model, and the coordinates match. The comparison table is appended to the results file.
  - `slides_attention_maps.py` is running (`logs/slides_maps.log`). The server prefers `slides_demo_r50.json` once it has maps.
- `results_ultrasound_dino.md`: DINOv2 ViT-S/14 ROI features with the same nested protocol:
  - patch-mean 0.877 / 0.821 / 0.798 (mean 0.832); CLS + mean 0.840; ResNet50 0.819.
  - The gain is mostly on BrEaST and within the CI. **Not adopted**: the app keeps one shared ResNet50 backbone. Recorded as evidence.
- The README now carries the slide numbers and ultrasound v2.1 numbers. Evidence pages added: `slides_r50`, `ultrasound_lodo_extra`, `ultrasound_dino`, and the mammography pages.
- `mammo_mias.py` re-run (default scale) to save `H:\unicancer-data\mammo\mias\scores_1500.csv`. The interpretation section is kept in the scratchpad and must be re-appended after the run.
- CMMD scoring at about 450/1,775 patients.

## Next (refreshed 08:50; the dated sections below are the history)
- Running: `mammo_multisite.py` (CMMD features, cache `cmmd/feats_phys_mean.npz`, resumable) and `slides_attention_maps.py 0 1 2 3` (held-out ABMIL per hospital, saved to `camelyon/abmil_r50_loho_c{c}.pt`).
- Done 11:25: slide maps for all five hospitals and the held-out explanation re-run (see the latest entries).
- When multisite finishes: read `results_mammo_multisite.md`, write the interpretation, fill ⟨MULTISITE⟩ in `docs/REPORT.md`. App integration only if it transfers (the dry run says it will not).
- Order (strictly one heavy job at a time, after two memory failures): slide maps → explain_faithfulness → us_localise → mammo_multisite (resumes) → us_finetune. Then (one at a time): `us_localise.py` (lesion finder, about 1 h), then `us_finetune.py` (layer4 fine-tune, LODO, pre-specified settings; about 50 min).
- Lesion finder app code is already written and switches on only when `app/models/us_localiser_v1.pt` exists: `app/us_localiser.py` (the script imports Head, layer3 and find_box from it), `POST /api/us/locate`, `GET /api/us/cases/{id}/locate` (fold finder + score with the found box + IoU), a 'Find it for me' button in the box-drawing step, a 'Could the system find this lesion itself?' card on demo cases, evidence page `ultrasound_localise`, and smoke checks. Decide after the results whether to keep it on (keep it if the end-to-end AUC is close to the radiologist's box).
- Finally: screenshots of every tab, smoke test, commit, update memory, final summary for the user.
- Clean-up done: `png_phys_distorted_old` deleted.

### 07:28 — app smoke test passed; mammogram LR moved to the external (MIAS) calibration
- Server smoke test on port 8765, all endpoints:
  - GET: info, risk schema, RNA cases, ultrasound cases, mammo, mammo findings, slides (r50 json with 44 maps), evidence pages and `/` all return 200.
  - POST: risk (5.35 per 1000 for a mid-range answer set) works.
  - Ultrasound: demo cases are scored by the LODO fold model that never saw that hospital ("fold without breast"). Upload without a box gives 422 with a clear message; upload with a box gives 200.
  - Mammogram: whole-image upload works (2.2 s, 7 tiles, top-tile box returned). Finding upload works; without a box it gives 422.
  - Fusion: risk + mammo + ultrasound + RNA returns the waterfall and the "different people" note. Unknown ids give 404 for each modality. An empty body falls back to the screening prior.
  - The "±" in the RNA evidence is now clean bytes (the "Â" I saw was my own console decoding, not the server).
- MIAS 1500 re-run finished with the same numbers (AUC 0.524). Interpretation re-appended; `scores_1500.csv` saved.
- `calibrate_lr.py` re-run, so the mammogram LR now comes from the **external** MIAS scores: slope 0.067, LR about 1.1 even for a 0.88 score. The whole-image mammogram therefore barely moves the fusion, which is the honest result.
- `fit_lr_calibration` now stores each module's held-out AUC: RNA 0.999, ultrasound 0.807 pooled LODO, mammo 0.524 external, finding 0.578 pooled both directions.
- Overview card 3 now reads "works in-hospital, fails elsewhere" and gives the 0.71 / 0.56 finding transfer numbers.
- Test server stopped (my PID 16240).

### 07:43 — per-person report in the work-up; risk model bug found and fixed
- **Work-up report.** The fusion result now has a "What each test looked at" card:
  - risk answers with their effect on the odds;
  - mammogram tile map;
  - ultrasound heat map (demo or upload);
  - top RNA genes.
  A "Print or save as PDF" button and print CSS hide the form and navigation. Checked with headless Edge screenshots (Playwright, pip-installed, uses the installed Edge).
- **Risk model bug: the starting probability was wrong for the youngest and oldest women.**
  - Found from the screenshot: a 35-39-year-old got 5.49 per 1,000, more than at 40-44. The data say 2.06.
  - Cause 1: the saved fit stopped before converging (sklearn default tol 1e-4, 14 iterations). With real risk factors it predicted 35-39 4.64 vs observed 2.13, and 80-84 6.97 vs 8.43. Converged (tol 1e-10, 93 iterations): 2.03 and 8.09, every age group within 0.1–0.4 per 1,000. Held-out AUC 0.639 → 0.645. Same penalty: alpha 1e-4 and 1e-8 give identical results once converged. My first guess (too much penalty) was wrong and has been corrected in the docs.
  - Cause 2: questions left blank were scored as the registry's "unknown" level, which carries its own risk (missing records). The app now averages over training women with the same answers (backing off to the same age group with her answers substituted if fewer than 2,000 match). Each answer is explained as its odds ratio vs leaving that question blank.
  - `results_risk.md` now has an age-group calibration table: observed, first version, this fit, and what the app returns.
- UI fixes:
  - the risk form no longer overflows;
  - the favicon 404 is gone;
  - the overview has 3 stage cards per row;
  - "does not do" now mentions the mammogram's external failure;
  - the mammogram AUC is shown as 0.83 (0.826 is the mean of 3 repeats, 0.834 the saved repeat).
- `/api/risk` and `/api/fusion` return 422 for invalid answer codes. The smoke test now has 80 checks, all passing.
- Convergence check of the other saved models: they are strongly penalised (alpha 100–10,000 on standardised features). Refitting the app's ultrasound head at tol 1e-10 changed predictions by at most 0.002 (mean 0.0002), so only the rare-event, count-weighted risk fit was affected.

### 07:55 — slide attention maps re-rendered; pathologist outlines added
- `slides_attention_maps.py` (r50) finished the centre-4 held-out model in about 19 min and saved it to `H:/unicancer-data/camelyon/abmil_r50_loho_c4.pt`, so maps can now be re-rendered without retraining.
- Held-out calls are unchanged: macro 25/25 positive, micro 3/5, ITC 0/8, negatives 0/6.
- Maps are now visible: rank-based top 10% of patches, warm to dark red.
- Downloaded CAMELYON17's 50 tumour-outline XMLs (CC0, about 2 MB) from the public `camelyon-dataset` S3 bucket to `H:/unicancer-data/camelyon/annotations/`.
- `tumour_patches()` in `explain_faithfulness.py` marks a 512-px patch as tumour if any of 5x5 points across it lies inside a Tumor polygon and outside Exclusion.
- 10 centre-4 maps (5 ITC, 2 micro, 3 macro) carry a second image with a blue ring around the outlined tumour. The app shows it only after "reveal label", so the truth isn't given away.
- Example: patient_092_node_1 (macro, held out). The outlined tumour is the darkest-red block. There is a second attended area elsewhere; the E4 pointing test will quantify this.
- `explain_faithfulness.py` now has E4 (pointing vs outlines; app model on all 50, held-out model on centre 4's 10) and a held-out E2 row. Running now.

### 08:10 — explanation tests done; MIAS physical-scale bug found
- **`results_explanations.md`** (interpretation appended):
  - Ultrasound CAM deletion: blurring the top quarter moves the logit 0.25 away from the call; random −0.06; least supportive −0.36. Top beats random in 80% of 180 held-out crops. Held-out median |logit| is 0.7, so about a third of the evidence.
  - Slide attention deletion: removing the top 1% drops the logit by 4.3 and flips 48% of 145 metastatic slides; random removal 0%. Held-out centre 4: 17%, 33% and 47% flipped at 1%, 5% and 10%.
  - Pointing against CAMELYON17 outlines: top patch is tumour in 65% of 48 slides vs 4.9% by chance (macro 100%, micro 71%, ITC 14%). Held-out centre 4: tumour found in all 4 slides called positive and in none of the 6 called negative.
- README: explanation results added to the table and a short section; new scripts and the CAMELYON17 outline source added.
- Server EVIDENCE now includes `explanations` and `fusion_check_cmmd`.
- Committed d584fac.
- **Bug: MIAS physical-scale images were stretched.**
  - `mammo_mias.py` in `MIAS_SCALE=phys` mode resized films to (w×0.25, 1500) instead of (w×0.25, h×0.25 = 1080), stretching them vertically by 1.39×.
  - So `results_mammo_mias_phys.md` (AUC 0.560, pointing 0.184) was measured on distorted films, with misplaced pointing circles. The 1500-px mode and the finding-level ROI crops (cut from the full-resolution film) are unaffected.
  - Fixed. The script also saves per-image mean tile features (`tiles_{mode}_mean.npz`). The phys run will be re-done after CMMD scoring.
- Third-site search for whole-image mammography (a site with normal images): CDD-CESM is only via IBM Aspera, CBIS-DDSM's crop series carry full-size masks (61 GB) and has no normals, and no clean Hugging Face mirror exists. Recorded in the README as the next step.
- **Planned:** 3-site *benign vs malignant* whole-image model (CMMD China digital, DMID India digital, MIAS UK film), leave-one-site-out with nested penalty, like the ultrasound. Needs CMMD tile features (about 2.5 h CPU), since the scoring run did not keep them.

### 08:27 — CMMD external test, fusion check 2, MIAS phys corrected
- **CMMD** (1,872 breasts, 1,775 women, 3,744 images, China, digital; malignant vs benign, all biopsied):
  - DMID model breast-level AUC 0.608 (0.580–0.635); image 0.588; masses 0.60, calcifications 0.62. Age alone 0.681.
  - 95% of benign breasts get p ≥ 0.5: the score is shifted at a new site, as on MIAS.
  - README ⟨CMMD⟩ filled; interpretation appended.
- **Fusion check 2** (`fusion_check_cmmd.py`, age + mammogram score on the same women, 5-fold grouped CV):
  - product of LRs AUC 0.703 = stacked 0.703;
  - Spearman 0.15 / 0.04 within classes;
  - calibration within about 0.05 per bin.
  - So independence holds for different-source evidence; check 1 (two readings of one ultrasound image) showed shared errors. README fusion section updated.
- **MIAS phys re-run** on corrected (unstretched, 512×1080) films: AUC 0.542 (0.451–0.621); normals called cancer 74%; pointing 0.388 vs 0.265 random (was 0.184 vs 0.186 on stretched films).
  - Conclusions unchanged (fails on film), but the map does point weakly at film cancers.
  - Corrected in `results_mammo_mias.md`, `results_mammo_mias_phys.md` (correction note), `results_explanations.md` and the README.
  - The old stretched PNGs were moved to `mias/png_phys_distorted_old` (delete later).
- UI: the ultrasound and slide "Why" cards now say how each map was checked, with a link to the evidence page. Lymph-node reveal with the outline was checked by screenshot.
- `mammo_multisite.py` started 08:26 (CMMD features first, about 2.5 h, resumable cache `cmmd/feats_phys_mean.npz`).

### 08:42 — report draft, BI-RADS decision bands, jobs running
- **`docs/REPORT.md`:** technical report draft for the team and guide. Covers design, data table, methods per module, validation principles, results, fusion checks, explanation tests, failures, bugs found, limitations, future work and references.
  - Every number was checked against the results files. One overstatement was corrected in both the report and the README: in GSE211692, the 602 breast cancers *from 2015* sat on one chip lot (not all cancers; 73 are from 2018).
  - Placeholders ⟨MULTISITE⟩ and ⟨E4H⟩ remain until the running jobs finish.
- **Person-level answer:** the fusion now returns a decision in the ACR BI-RADS likelihood bands: ≤2% cancer unlikely, 2–95% uncertain / biopsy advised, ≥95% highly likely. It also says how much the tests moved the probability.
  - The UI headline is coloured by band, the rule is listed under assumptions, and the overview explains it. The assumption text now cites both same-woman fusion checks.
  - Smoke test: 84 checks pass, including decision = band of the posterior.
- **`mammo_multisite.py`:**
  - The first start crashed: the `np.savez(file=...)` keyword clashes with savez's own `file` parameter. Fixed (key `path`) and restarted 08:31.
  - Dry run of the analysis on the first 50 CMMD patients works end to end. Early numbers suggest whole-image benign-vs-malignant transfers at chance in every direction: DMID internal CV 0.79, but 0.46–0.56 at other sites.
- `slides_attention_maps.py 0 1 2 3` is running, training held-out models for hospitals 0–3 (about 19 min each).
- Checked: the TCGA slide bags (908) are tumour diagnostic slides only, so there is no tumour-vs-normal slide task and no RNA + slide same-person fusion check.
- **Next:**
  - when the slide maps finish, re-run `explain_faithfulness.py` (E4 held out on all 5 hospitals) and fill ⟨E4H⟩;
  - when multisite finishes, fill ⟨MULTISITE⟩;
  - then try ultrasound fine-tuning (layer4 on cached layer3 maps, pre-specified settings, LODO).

### 09:12 — out-of-memory crash (my fault), jobs resumed; ultrasound lesion finder written
- Both background jobs (slide maps hospital 1, CMMD features 300/1775) died with out-of-memory at about 09:05. Cause: I started a dry run of the new lesion finder while they were running, and a browser (Brave, not mine) had opened at 09:02. Commit headroom was 0.9 GB before my dry run.
- Both are resumable and were restarted at 09:10: `slides_attention_maps.py 1 2 3` (hospital 0 model and maps were already saved) and `mammo_multisite.py` (CMMD feature cache checkpointed at 09:02). Old logs kept as `logs/*_crash1.log`.
- Rule for the rest of the run: **no third heavy process while two are running**; check commit headroom (`FreeVirtualMemory`) before starting anything, and keep it above about 1 GB.
- New: `scripts/us_localise.py`, an ultrasound **lesion finder**, so a reader no longer has to draw the box. Frozen ResNet50 layer3 maps (384 px, 24 x 24 grid) → PCA 256 fitted on the training hospitals → small dilated-conv head → lesion probability map → box of the most probable region. Tested leave-one-hospital-out (box IoU and pointing against the radiologist's outline, lesion vs normal on BUSI), and **end to end**: the found box is cropped like a reader's box and scored by the classifier fold that never saw that hospital, compared with the radiologist's box (paired bootstrap). Settings fixed in advance (20 epochs, threshold 0.5). Dry run on 30 images per hospital (2 epochs) ran cleanly; its numbers are meaningless and its files were deleted. Full run waits for memory (needs about 1.5 GB).

### 09:28 — second memory failure: one heavy job at a time from now on
- `mammo_multisite.py` died silently (no traceback) between 09:17 and 09:27. Windows logged a low-virtual-memory event (System, id 2004) at 09:20:40. The CMMD cache holds 400/1775 patients (checkpoint 09:17); the old log is `logs/mammo_multisite_crash2.log`.
- Also found in the event log: **the user's Brave browser crashed with an out-of-memory exception (0xe0000008) at 09:04**, during the first crash. My two jobs plus the browser (about 1.6 GB) plus the VS Code windows (about 2.5 GB) exceed the commit limit.
- New rule: **one heavy job at a time**. Order: slide maps c1–c3 (running) → `explain_faithfulness.py` → `us_localise.py` → `mammo_multisite.py` (resumes from 400) → `us_finetune.py`. The lock file says which one is running.

### 11:28 — slide maps for all five hospitals; explanation tests re-run held-out everywhere
- Slide maps: 211 maps, each from the model that never saw that slide's hospital (c2 needed a restart after another chat's upscaler took 1.5 GB). Held-out calls on these slides: macro 85/86, micro 41/59, ITC 2/36, negatives 3/30 (6 per hospital), matching the main LOHO results (macro 0.988, micro 0.695, specificity 0.915).
- `explain_faithfulness.py` full run (1517 s):
  - E1 (ultrasound CAM deletion) is unchanged: 0.25 vs −0.06 random; top beats random in 80% of crops.
  - E2 held-out, all 145 metastatic slides: removing the top 1% drops the logit 3.35 (random 0.00); 36% fall below 0.5 (random 0%).
  - E4 held-out, 48 outlined slides: top patch tumour 58% (app model 65%), chance 4.9%, median attention AUC 0.779. Macro 100%, micro 59%, ITC 7%.
  - By call: of the 29 called positive, the top patch was tumour in 86% (25; the exceptions are 3 micro and 1 ITC slide called positive at 0.999); of the 19 called negative, 16%.
- **Correction:** the earlier claim, from hospital 4 alone, that the map found tumour in every positive slide and in no negative one, does not hold across five hospitals. It has been replaced with 86% vs 16% in the README, the report (section 7) and the results interpretation. The app's slide note now adds the held-out 58%.
- The script's E3 row for MIAS still had the pre-correction numbers, so the re-run brought them back. Fixed in the script and in the results file (0.245 / 0.388 vs 0.178 / 0.265).
- REPORT: ⟨E4H⟩ filled; the slides reference column now gives held-out sensitivity (macro 85/86, micro 41/59; specificity 0.915).
- Deleted `H:/unicancer-data/mammo/mias/png_phys_distorted_old` (105 MB).
- Now running: `us_localise.py` (alone, 4 threads).

### 2027-01-02 — portable demo, review presentation
- Lesion finder full run had finished on 2026-12-19 13:21 (results_ultrasound_localise.md): finder that never saw the hospital, median IoU 0.43–0.60, most likely cell on the lesion 86–89% (chance 9–12%); end to end AUC 0.834 / 0.714 / 0.753 vs 0.884 / 0.778 / 0.795 with the radiologist's box. On BUSI normals it raises a false 'lesion found' on 86% (lesion-vs-normal AUC 0.828), so it proposes, the reader confirms.
- Not run: `mammo_multisite.py` (CMMD cache at 400/1775) and `us_finetune.py`.
- Portable demo: `requirements.txt` (pinned; scikit-learn must be 1.10.0), `run_demo.bat`, `START_HERE.md` (setup on another laptop + demo script + key numbers). `app/data/demo_cases.npz` was git-ignored but needed by the app; now tracked.
- Review deck: `docs/UNICANCER_AI_review.pptx` (14 slides with speaker notes; generator `docs/deck/build.js`). Could not render it here (no LibreOffice/PowerPoint on this laptop); text-fit checked by estimate and the file validates.
- The deck states that the modules were validated on separate public datasets and that a same-patient multi-modal cohort is future work; it does not claim the data are from the same patients.
