# UNICANCER AI: a multi-modal, explainable system for breast cancer evidence

**Technical report.** B.Tech major project, Department of CSE (AI & ML), VNR VJIET.
Team: Ashrith, Praneeth, Badrinath, Niveditha. Guide: Mr. Bhupesh Deka.
Status: research prototype (December 2026). Every number in this report is reproduced by a script in `scripts/`, and the full tables are in the `results_*.md` files.

---

## Abstract

We built a system that estimates how likely it is that a woman has breast cancer, by combining several kinds of evidence the way a clinician combines test results:
- her risk factors;
- mammogram;
- breast ultrasound;
- biopsy tissue RNA;
- lymph-node pathology slides.

No public dataset has all of these for the same women. So each modality is a separate model, trained and tested on public data, and a fusion layer combines them. It converts each model's score into a **likelihood ratio** and updates the woman's probability step by step (Bayes' rule on the odds scale).

Three principles guided the work:
1. **Every module is tested on data it never saw.** Where possible this means other hospitals, labs or countries, not just a held-out split of the training set.
2. **Every module explains its output.** The explanations are themselves tested, against deletion and against expert annotations.
3. **Failures are reported, not hidden.**

Main results:

| Module | Test | Result |
|---|---|---|
| Biopsy tissue RNA | external lab | AUC 0.996, tumour vs adjacent tissue |
| Lymph-node slides | each hospital held out | AUC 0.91–0.98 (pooled 0.954) |
| Breast ultrasound | each hospital held out | AUC 0.78–0.88 |
| Risk factors | held-out women | AUC 0.645, calibrated within 0.4 per 1,000 in every age group |

The whole-image mammogram model worked inside its own hospital (AUC 0.83) but failed on another country's film mammograms (0.52) and was weak on digital images from China (0.61). A serum-miRNA blood test was dropped: its published near-perfect accuracy came from differences in sample collection.

The explanations:
- Slide attention points inside pathologists' tumour outlines that the model never saw: the top patch is tumour in 65% of slides, against 4.9% by chance.
- Removing the evidence that the explanations highlight weakens the model's output far more than removing the same amount at random.

The independence assumption behind the fusion holds for evidence from different sources (age and mammogram: product AUC 0.703 = jointly fitted 0.703). It fails partly for two readings of the same image (ultrasound AI and radiologist BI-RADS).

The answer for a person is given in the likelihood-of-malignancy bands radiologists already use (ACR BI-RADS): cancer unlikely (2% or less), uncertain with a biopsy advised (2–95%), or cancer highly likely (95% or more).

---

## 1. Problem and goal

**Goal:** decide whether a person has breast cancer, using several kinds of medical evidence, with explanations a clinician can check.

Two facts shaped the design.

1. **No public dataset links all modalities for the same women.**
   - Risk factors come from screening registries.
   - Mammograms and ultrasound come from imaging archives.
   - Tissue RNA comes from tumour biobanks.
   - Slides come from pathology challenges.

   A single end-to-end model on all modalities is therefore impossible with public data. We built **one expert per modality** and combine them with a principled rule.

2. **Medical models often fail when they move to a new hospital.** Scanners, staining, populations and labelling differ. A model that scores 0.99 inside one dataset can be at chance elsewhere; Section 8 shows this happening twice in this project. Validation therefore has to be external wherever possible.

The system follows the clinical pathway:
1. Risk factors give the pre-test probability.
2. Imaging (mammogram and ultrasound) looks for a suspicious lesion.
3. A biopsy confirms tumour tissue.
4. Lymph-node slides stage the spread.

---

## 2. System overview

```
 risk factors ──► pre-test probability (BCSC model)
                         │
   mammogram ──► score ──► likelihood ratio ─┐
   ultrasound (marked lesion) ──► score ──► LR ─┤   posterior odds =
   biopsy tissue RNA ──► score ──► LR ──────────┤   pre-test odds × Π LR
                                                 ▼
                      waterfall chart: how each result moved the probability
   lymph-node slides ──► metastasis score + attention map (staging, after diagnosis)
```

- **Back end:** FastAPI (`app/server.py`). It has one predictor class per modality, and the LR calibration is in `app/models/calibration.json`.
- **Front end:** plain HTML and JavaScript (`app/static`), with these tabs:
  - Overview;
  - Person work-up (fusion waterfall plus a printable report that includes every module's explanation);
  - Mammogram;
  - Ultrasound;
  - Tissue RNA;
  - Lymph nodes;
  - Blood (the negative result);
  - Evidence (every results file).
- **Tests:** `tests/smoke_test.py` runs 84 checks of the API in about 40 seconds. It covers status codes, clear errors for bad input, probabilities in range, and the fusion arithmetic.

Demo cases always show a score from a model that never saw that case's hospital (or fold), so what the app shows is a held-out result.

---

## 3. Data

All data are public. Large data live outside the repository (`H:\unicancer-data`).

| Module | Dataset | Where from | Size used | Role |
|---|---|---|---|---|
| Risk | BCSC Risk Estimation Dataset | USA, screening registry | 2,392,998 mammograms, 11,638 cancers within 1 year | train (official training rows) / test (held-out rows) |
| Blood | GSE73002, GSE211692, GSE255660 | Japan; Japan; USA (prospective) | 4,113 / 7,329 women / 265 sera | evaluated, **not used** (Section 8) |
| Mammogram | DMID | India, digital | 510 images (130 malignant, 146 benign, 200 normal) | train, internal CV |
| Mammogram | MIAS | UK, digitised film | 322 films (52 malignant, 63 benign, 207 normal) | external test |
| Mammogram | CMMD | China, digital | 1,872 breasts with a biopsied lesion (1,316 malignant) | external test |
| Ultrasound | BUSI | Egypt | 647 lesions (210 malignant) | leave-one-hospital-out |
| Ultrasound | BrEaST-Lesions_USG | Poland | 252 patients (98 malignant), with radiologist BI-RADS | leave-one-hospital-out |
| Ultrasound | BUS-BRA | Brazil | 1,064 patients (342 malignant), with BI-RADS | leave-one-hospital-out |
| Tissue RNA | TCGA-BRCA (UCSC Toil) | USA, multi-centre | 1,079 tumours, 112 adjacent normal | train |
| Tissue RNA | GSE58135 | USA, one lab | 84 tumours, 51 adjacent, 5 healthy (reduction mammoplasty) | external test |
| Tissue RNA | GTEx breast (Toil) | USA, healthy donors | 80 women | external test |
| Slides | CAMELYON17 | Netherlands, 5 hospitals | 498 lymph-node slides, 100 patients; 50 slides with tumour outlines | leave-one-hospital-out; outlines only to test explanations |

---

## 4. Methods, module by module

### 4.1 Risk factors (pre-test probability)

**Model:** logistic regression on one-hot risk factors, weighted by each row's count:
- age group;
- breast density;
- race and ethnicity;
- BMI;
- age at first birth;
- first-degree relatives with breast cancer;
- previous biopsy;
- last mammogram result;
- menopause, and surgical menopause;
- hormone therapy.

Fit on BCSC's official training rows and tested on the held-out rows.

**Two problems found and fixed during this project:**
1. **The first fit stopped before it converged** (sklearn's default tolerance). Small age groups were pulled toward the average: women aged 35–39 were predicted 4.6 per 1,000 against 2.1 observed. Running the solver to convergence fixed every age group, and the held-out AUC rose from 0.639 to 0.645.
2. **Questions a user leaves blank were scored as the registry's "unknown" level.** That level means a missing record and carries its own risk. The app now averages the prediction over training women who gave the same answers to the questions she did answer.

**Explanation:** for each answer, how much it changed her odds compared with leaving that question blank.

### 4.2 Mammogram

**Whole image.**
- Pipeline: resize to 0.2 mm pixels, make a breast mask, cut 224-px tiles, and take frozen ImageNet ResNet50 features per tile. The image representation is the mean of its tile features.
- Classifier: logistic regression.
- Explanation: because the model is linear in the mean, each tile's contribution to the logit is exact, `c_t = (f_t − μ)·(w/σ)/n`. The app shows these contributions as a tile map.

**Marked finding.** A square crop around the radiologist's finding (with a 25% margin), frozen ResNet50 and logistic regression, with a class activation map as the explanation.

**Validation:**
- inside DMID: 5-fold cross-validation, grouped in blocks of 20 consecutive images so a woman's views stay together;
- externally: MIAS and CMMD;
- finding level: train on one site and test on the other;
- 3-site experiment (Section 6.2): leave-one-site-out across CMMD, DMID and MIAS.

### 4.3 Breast ultrasound (a marked lesion)

- **Crop:** a square around the lesion with a 25% margin. In the app the user draws the box; for validation, the radiologist's mask was used.
- **Features:** frozen ImageNet ResNet50 global-average-pooled features.
- **Classifier:** standardised, class-balanced L2 logistic regression.
- **Validation:** leave one hospital out. The penalty is chosen by an inner leave-one-hospital-out on the training hospitals only (nested), so the test hospital never influences any choice.
- **Explanation:** an exact class activation map, the per-location linear head applied to the last convolutional maps.

### 4.4 Biopsy tissue RNA

- **Model:** logistic regression on the 5,000 most variable genes (log2 TPM, standardised), trained on TCGA tumour vs adjacent-normal tissue.
- **External test:** an independent lab's RNA-seq (GSE58135), harmonised on 13,344 protein-coding genes, plus 80 healthy GTEx donors.
- **Explanation:** each gene's contribution to the logit; the app shows the top genes toward tumour and toward normal.

### 4.5 Lymph-node slides (staging)

- **Features:** each slide is a bag of tissue-patch features (ImageNet ResNet50, PCA to 128 dimensions).
- **Model:** attention-based multiple-instance learning (ABMIL; Ilse et al., 2018). It learns from the slide label alone which patches matter.
- **Validation:** leave one hospital out.
- **Explanation:** the attention map drawn on the slide grid. For slides with a pathologist's outline, the app can reveal the outline after the user reveals the label.

### 4.6 Fusion by likelihood ratios

- **From score to likelihood ratio.** Each module's score `s` becomes a likelihood ratio by class-balanced Platt scaling on its **held-out or external** scores: `log LR = a·logit(s) + b`.
- **Cap.** |log10 LR| is capped at log10 of the smaller validation class size, because a test on *n* people cannot support stronger evidence than that.
- **Update.** The posterior is pre-test odds × Π LR. The app draws it as a waterfall, one step per test.
- **Calibration sources:** for each module, the most external scores available:
  - tissue RNA: GSE58135 + GTEx;
  - ultrasound: each hospital scored by the model that never saw it;
  - mammogram: MIAS, another country's film.

  As a result the mammogram's LR is close to 1: a module that does not transfer barely moves the result.
- **The answer for the person.** The posterior is reported in the ACR BI-RADS likelihood-of-malignancy bands that radiologists use:
  - **cancer unlikely:** 2% or less (category 3, short-interval follow-up);
  - **uncertain, biopsy advised:** above 2% and below 95% (category 4);
  - **cancer highly likely:** 95% or more (category 5).

  This turns the probability into the yes / no / uncertain answer the project set out to give, using thresholds clinicians already act on. Only a biopsy confirms cancer.

---

## 5. Validation principles

- **External or grouped tests only:** another hospital, lab or country; or folds grouped by patient, donor or image block.
- **Nested selection:** penalties are chosen on the training sites only.
- **Confound probes**, which caught two failures early:
  - shuffled labels;
  - site and batch classifiers (can a model tell the collection sites apart?);
  - simple baselines a model must beat (age alone, the radiologist's BI-RADS, the finding type).
- **Bootstrap confidence intervals**, over women where women can be identified.
- **Explanations tested** (Section 7), not just displayed.

---

## 6. Results

### 6.1 Summary

| Stage | Question | Held-out or external result | Reference point |
|---|---|---|---|
| Risk factors | How common is cancer in women like her? | AUC 0.645; 4.88 expected vs 4.80 observed per 1,000; within 0.1–0.4 per 1,000 in every age group | age alone 0.604; published risk models 0.60–0.70 |
| Mammogram, whole image | Is there a cancer in this image? | in-hospital 0.826; MIAS (film) 0.52–0.54; CMMD (malignant vs benign) 0.61 | CMMD: age alone 0.68 |
| Mammogram, marked finding | Is this finding malignant? | DMID→MIAS 0.712; MIAS→DMID 0.556 | finding type alone 0.60 / 0.78 |
| Ultrasound, marked lesion | Is this lesion malignant? | Egypt 0.884, Poland 0.778, Brazil 0.795 (each hospital unseen) | radiologists' BI-RADS: Poland 0.930, Brazil 0.891 |
| Tissue RNA | Is this tissue tumour? | external lab: tumour vs adjacent 0.996; tumours called 83/84; healthy donors 0/80 | — |
| Lymph-node slides | Has cancer spread to a node? | per unseen hospital 0.91–0.98, pooled 0.954; patient level 0.952 | sensitivity on unseen hospitals: macro 85/86, micro 41/59; specificity 0.915 |

### 6.2 Mammography across sites

The whole-image model's failure is the clearest case of site shift in this project. At both external sites the scores move wholesale: 74% of normal MIAS films and 95% of benign CMMD breasts get p ≥ 0.5. The ranking keeps only a little information.

For ultrasound, the same failure was fixed by two changes:
- looking only at the lesion (whole image 0.66 → lesion 0.77 mean AUC on unseen hospitals);
- training on more than one hospital with a nested penalty (0.82).

For mammography:
- the lesion crop also transfers better (0.71 vs 0.52 from India to the UK);
- the 3-site benign-vs-malignant experiment gave: ⟨MULTISITE⟩.

### 6.3 Fusion: does multiplying likelihood ratios work?

Multiplying likelihood ratios assumes the tests' errors are independent given the truth. We checked this on the only public data with two kinds of evidence for the same women.

| Check | Data | Dependence (Spearman within class) | Product of LRs vs jointly fitted | Calibration |
|---|---|---|---|---|
| Ultrasound AI + radiologist BI-RADS | BrEaST (Poland), BUS-BRA (Brazil); fitted on one, tested on the other | up to 0.39 | Brazil 0.921 vs 0.921; Poland 0.927 vs 0.940 | off by up to 0.45 in some score ranges |
| Age + mammogram score | CMMD, 1,872 breasts, 5-fold grouped CV | 0.15 / 0.04 | 0.703 vs 0.703 | within about 0.05 |

**Conclusion.** Evidence from different sources combines well by multiplication. Two readings of the same image share errors, and their product is over-confident. The app therefore labels the final number an illustration of how the evidence combines, not a calibrated risk.

---

## 7. Are the explanations right?

An explanation should be **faithful** (what it highlights really drives the output) and **plausible** (it highlights what an expert would). Both were tested (`results_explanations.md`).

| Explanation | Test | Result |
|---|---|---|
| Risk, gene, mammogram-tile contributions | — | exact decompositions of linear models: faithful by construction |
| Ultrasound lesion map | blur the 25% of the lesion the map ranks most supportive, vs 25% at random, on held-out hospitals | logit moves 0.25 away from the call (about a third of the typical evidence) vs −0.06 random; top beats random in 80% of 180 crops; blurring the least supportive quarter *strengthens* the call |
| Slide attention | remove the 1% most-attended patches vs 1% at random | logit drops 4.3 vs 0.0; 48% of metastatic slides fall below 0.5 vs 0% |
| Slide attention vs pathologists | CAMELYON17 tumour outlines (50 slides), never used in training | top patch is tumour in 65% of slides vs 4.9% by chance; macro-metastases 100%; held-out models (each hospital unseen): 58%, macro 100% |
| Mammogram tile map | top tile on the radiologist's finding | DMID 0.58 vs 0.39 by chance; MIAS film 0.39 vs 0.27 (weak, where the model also fails) |

**A useful property for users:** on unseen hospitals, when the model called a slide positive, its top patch was tumour in 86% of slides (25 of 29, all 17 macro-metastases); when it called negative, in 16%. A positive call whose map does not sit on a convincing focus deserves a second look: one such slide was an isolated-tumour-cell slide called positive with 0.999.

---

## 8. What did not work, and why that matters

- **Serum microRNA blood test.**
  - In GSE73002, a single miRNA separated cancer from non-cancer with AUC 0.99, and the first principal component (computed without labels) with 0.96.
  - The authors' own train and test batches could be told apart with AUC 1.000 within the cancer group, and 0.506 within the non-cancer group. So the cancer sera were measured as separate batches, while the non-cancer sera were mixed.
  - In GSE211692, every control source separated from the hospital patients with AUC 1.000. The 602 breast cancers measured in 2015 all sat on one chip lot and were run in April–May, while non-cancer controls were run in February–March.
  - In the only prospective cohort (GSE255660), serum miRNA did no better than age.
  - The blood module was dropped, and the app shows why.
- **Histology patches across labs.** Tumour-patch detectors trained in one lab (BreakHis, BACH or IDC) fell to chance in the others, even with grayscale input or per-site normalisation. They were not used. The lymph-node module instead uses leave-one-hospital-out validation from the start.
- **Whole images vs lesions.** Whole-image ultrasound and mammogram models learned their hospital as much as the disease. Models restricted to a marked lesion transferred far better.
- **Bugs found by checking results against data.**
  - The risk model's age groups did not match the observed rates (Section 4.1).
  - A matched-scale mammography test had stretched the films 1.4× vertically. It was found while preparing the 3-site experiment; the corrected run changed the AUC from 0.56 to 0.54 and the pointing result from 0.18 to 0.39.

  Both are documented in the results files and in `WORKLOG.md`.

---

## 9. Limitations

- **Different people for different tests.** The demo cases of different modalities come from different women and datasets, so combining them in the work-up shows the arithmetic, not a real patient. Only two same-person checks of the fusion were possible.
- **Screening mammography is the weak link.** A whole-image model that works at a new site would need more sites with normal images. Candidates:
  - CDD-CESM, available only through IBM Aspera;
  - INbreast, available on request;
  - VinDr-Mammo, which requires PhysioNet credentialing.
- **The ultrasound and finding modules need a reader to mark the lesion.** They do not search the image.
- **Population.** The risk model is from US women in 1996–2002. The tests were validated in Egypt, Poland, Brazil, India, the UK, China, the Netherlands and the USA, but not on Indian screening practice end to end.
- **Small external sets** (52 malignant MIAS films, 10 outlined held-out slides per hospital) give wide confidence intervals.
- **Not a medical device.** No prospective or clinical evaluation.

---

## 10. Future work

1. A third and fourth mammography site with normal images (Section 9), then multi-site training of the whole-image model with the nested recipe that worked for ultrasound.
2. A lesion detector, so the ultrasound and finding modules no longer need a manual box.
3. Fine-tuning (instead of frozen features) for ultrasound and mammography, with leave-one-site-out evaluation.
4. A same-person multi-modal cohort (for example, an institutional collaboration) to fit the fusion jointly and test it prospectively.
5. Pathology foundation-model features for slides (CHIEF gave 0.950 vs 0.954 for ResNet50 here, so no gain yet).

---

## 11. How to run and reproduce

```
python -P -E -m uvicorn --app-dir app server:app --port 8765     # then open http://127.0.0.1:8765
python -E tests/smoke_test.py                                    # 84 API checks, ~40 s
```

`README.md` lists the scripts in order for each module. Each script writes its own `results_*.md` file. `WORKLOG.md` is the full chronological log of how this version was built, including dead ends and corrections.

---

## References

Methods
- He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. CVPR 2016.
- Zhou B, Khosla A, Lapedriza A, Oliva A, Torralba A. Learning deep features for discriminative localization. CVPR 2016.
- Ilse M, Tomczak J, Welling M. Attention-based deep multiple instance learning. ICML 2018.
- Platt J. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. 1999.

Data
- Barlow WE et al. Prospective breast cancer risk prediction model for women undergoing screening mammography. J Natl Cancer Inst 2006;98:1204–1214 (BCSC; NCI-funded Breast Cancer Surveillance Consortium).
- Bandi P et al. From detection of individual metastases to classification of lymph node status at the patient level: the CAMELYON17 challenge. IEEE Trans Med Imaging 2019 (CAMELYON17; data CC0).
- Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. Data in Brief 2020 (BUSI).
- BrEaST-Lesions_USG (The Cancer Imaging Archive). BUS-BRA (Zenodo).
- Cui C et al. The Chinese Mammography Database (CMMD), The Cancer Imaging Archive 2021 (CC BY 4.0).
- Suckling J et al. The Mammographic Image Analysis Society digital mammogram database. 1994 (MIAS).
- DMID: Digital Mammography Dataset for Breast Cancer Diagnosis Research (figshare).
- The Cancer Genome Atlas Network. Comprehensive molecular portraits of human breast tumours. Nature 2012 (TCGA-BRCA); GTEx Consortium (GTEx); Vivian J et al. Toil enables reproducible, open source, big biomedical data analyses. Nat Biotechnol 2017 (UCSC Xena Toil).
- GEO accessions GSE58135, GSE73002, GSE211692, GSE255660.
