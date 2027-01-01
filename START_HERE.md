# UNICANCER AI: start here

Multi-modal breast cancer diagnosis system with explainable AI (B.Tech major project, VNRVJIET CSE-AIML).
Team: Ashrith, Praneeth, Badrinath, Niveditha. Guide: Mr. Bhupesh Deka.

## What is in this repository

| What | Where |
|---|---|
| The application (web app: back end + front end) | `app/` (models in `app/models`, demo cases in `app/data`) |
| Review presentation | `docs/UNICANCER_AI_review.pptx` |
| Technical report (methods, results, limitations) | `docs/REPORT.md` |
| Full log of how it was built, including dead ends and corrections | `WORKLOG.md` |
| Every result, one file per experiment | `results_*.md` (also shown in the app's Evidence tab) |
| Training and evaluation scripts | `scripts/` (they need the raw datasets, which are not in the repo) |
| Automated app test | `tests/smoke_test.py` |

The app needs only what is in this repository; it does not need the raw datasets.

## Run the app on another laptop (Windows)

1. Install **Python 3.13** from python.org. On the first installer screen, tick "Add python.exe to PATH".
2. Get the code:
   ```
   git clone https://github.com/badrinathnandaluri/unicancer-ai.git
   cd unicancer-ai
   ```
3. Double-click `run_demo.bat`.
   - The first run creates a virtual environment and installs the packages (5–10 minutes, about 1 GB download).
   - The first ultrasound or mammogram case also downloads the ResNet50 weights (about 100 MB). **Internet is needed the first time.** Open one ultrasound case before the review so the weights are cached.
4. The browser opens http://127.0.0.1:8765. Keep the black window open while presenting.

Manual alternative (any OS):
```
python -m venv .venv
.venv\Scripts\activate        (on Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m uvicorn --app-dir app server:app --port 8765
```
Check that everything works: `python tests/smoke_test.py` (prints "ok" lines, then the number of checks passed).

If `pip install` fails on scikit-learn: it must be exactly version 1.10.0, because the saved models were made with it. Use Python 3.13.

## Demo script for the review (about 10 minutes)

1. **Overview tab:** the pathway. Risk factors → mammogram → ultrasound → biopsy tissue RNA → lymph-node slides, combined into one answer. Each card shows how it was validated.
2. **Person work-up tab:** answer the risk questions, pick a mammogram, an ultrasound and an RNA case, and press combine.
   - The answer comes in the bands radiologists use (ACR BI-RADS): cancer unlikely, uncertain (biopsy advised), or cancer highly likely.
   - The waterfall shows how much each test moved the probability.
   - "What each test looked at" shows each explanation; "Print or save as PDF" gives a one-page report.
3. **Ultrasound tab:** pick a case and show the heat map over the lesion. Then press **Run the lesion finder**: the system finds the lesion itself, and the card shows the score with its own box next to the score with the radiologist's box.
4. **Lymph nodes tab:** the attention map on a whole slide. Tick "reveal label" to add the pathologist's tumour outline, which the model never saw.
5. **Tissue RNA tab:** the genes that pushed a sample toward tumour or normal.
6. **Blood tab:** why the blood test was dropped. The public serum datasets were confounded by batch; this shows the data were checked before being trusted.
7. **Evidence tab:** every result file.

## Key numbers (all on hospitals or labs the model never saw)

| Stage | Result |
|---|---|
| Risk factors (BCSC, 2.4 M mammograms) | AUC 0.645; predicted 4.88 vs observed 4.80 cancers per 1,000 |
| Ultrasound, marked lesion | AUC 0.88 Egypt, 0.78 Poland, 0.80 Brazil |
| Ultrasound, lesion found automatically | AUC 0.83 / 0.71 / 0.75 (0.04–0.06 below the radiologist's box) |
| Tissue RNA | external lab AUC 0.996; healthy donors 0 of 80 called tumour |
| Lymph-node slides | pooled AUC 0.954; macro-metastases 85 of 86 detected |
| Mammogram | 0.83 inside its own hospital; does not transfer to other sites (reported as a limitation) |
| Explanations | tested: slide attention hits the pathologist's outline 58% vs 4.9% by chance; removing the top 1% of patches flips 36% of positive slides vs 0% at random |
