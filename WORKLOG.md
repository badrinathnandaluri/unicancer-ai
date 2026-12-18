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

## Next
- GSE211692 control-source analysis (running).
- Imaging: download BUSI + BrEaST + BUS-BRA, dedupe BUSI with perceptual hashes, extract CNN features, linear head plus CAM. Train on BUSI; test externally on BrEaST and BUS-BRA (malignant vs benign).
- Blood: inspect GSE211692 metadata (collection groups, sex, age) for a fair control group.
- Slides: CAMELYON17 leave-one-hospital-out tumor vs negative lymph node (CHIEF features, ABMIL or mean-pool).
