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

## Next
- Read the blood results. Decide the blood model from the confound probes, then export it into the app with LR calibration.
- When the agents report: pick the imaging datasets (train plus external test), download, extract features, test across datasets.
