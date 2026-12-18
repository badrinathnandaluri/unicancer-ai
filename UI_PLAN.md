# UNICANCER AI - UI plan (research demo, breast cancer)

## Principle
The UI only shows what our validated models actually produce, with the limits visible. No diagnosis wording, no accuracy claims beyond results*.md, no fabricated explanations.

## What the models can honestly do today (inputs -> outputs)
| Module | Input | Output | Validated how |
|---|---|---|---|
| Omics classifier | expression + CNV + mutation of a TCGA-BRCA patient | histology (ductal/lobular), surrogate subtype (HR+/HER2-, HER2+, TNBC), tumor vs adjacent normal | 5-fold x4 splits on TCGA only; subtype 0.78, histology 0.83-0.87 bal-acc |
| Slide model (ABMIL) | CHIEF tile features of a TCGA slide | histology, subtype (weak, 0.60) | same folds |
| Fusion | both of the above | histology (gain ~+0.03) | same folds |
| Patch detector | small histology patches | cancer vs non-cancer patch (IDC 0.93 AUC patient-grouped) | NOT transferable across datasets (BreakHis->BACH ~0.4) |

## Screens
1. **Case browser (home):** pick a held-out TCGA patient (no free upload yet: there is no validated pipeline for raw files). Shows which modalities exist for the patient.
2. **Case view:** per-modality cards (omics, slide, fusion) with probabilities for each task, side-by-side with the true recorded label *after* reveal, so users see when the model is wrong.
3. **Explanation panel:** omics = top contributing genes (coefficients/SHAP) with sign; slide = highest-attention tiles ranked (no heatmap: features have no coordinates); fusion = which modality moved the decision.
4. **Evidence page:** results tables (results_repeated.md style), confusion matrices, the BreakHis->BACH failure shown openly, dataset provenance (TCGA, adjacent-normal caveat).
5. **Limits banner on every page:** research prototype, TCGA only, not clinical validation, non-cancer != healthy donors.
6. **Optional later:** patch demo (upload a small H&E patch) only after a multi-site-validated detector exists; RAG explainer (breast corpus) clearly marked as literature summary.

## Tech (reuse the old shell, rebuild the content)
React + Vite + Tailwind front end (old structure), FastAPI back end with the predictor_interface contract (reuse/predictor_interface.py), models served from pickled sklearn pipelines and a torch ABMIL checkpoint, pre-computed case JSON for the demo set (fast, offline). Env-based API URL; real auth or none (local demo).

## Sequencing recommendation
Start the UI **design and API contract now** (cheap, no CPU, and it forces us to decide what we can claim); build the screens against pre-computed JSON from the current best models. Do **not** wait for the multi-site detector: it only affects screen 6. Order: (1) freeze model set + export artifacts and case JSON, (2) FastAPI serving the contract, (3) React screens 1-5, (4) evidence page auto-built from results files, (5) screen 6 if the detector earns it.
