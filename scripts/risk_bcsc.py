"""Risk expert (person level, healthy women included): probability of a breast cancer diagnosis within 1 year
of a screening mammogram, from risk factors. Data: BCSC Risk Estimation Dataset v1 (2,392,998 screening
mammograms, 11,638 cancers; aggregated rows with a count). Official 'training' flag: fit on training=1, test on 0.

Codes (BCSC data dictionary, https://www.bcsc-research.org/datasets/rfdataset/dataset):
 menopaus 0 pre, 1 post or age>=55, 9 unk | agegrp 1..10 = 35-39 .. 80-84 | density 1 fatty, 2 scattered,
 3 heterogeneously dense, 4 extremely dense, 9 unk | race 1 white, 2 Asian/PI, 3 Black, 4 Native American, 5 other/mixed, 9 unk
 hispanic 0/1/9 | bmi 1 10-24.99, 2 25-29.99, 3 30-34.99, 4 35+, 9 unk | agefirst 0 <30, 1 >=30, 2 nulliparous, 9 unk
 nrelbc 0, 1, 2 = 2+, 9 unk | brstproc 0/1/9 (prior breast procedure) | lastmamm 0 negative, 1 false positive, 9 unk
 surgmeno 0 natural, 1 surgical, 9 unk/not menopausal | hrt 0/1/9 | invasive, cancer = outcome within 1 year
Output: results_risk.md and app/models/risk_bcsc_v1.joblib.

v1.1: solver tolerance 1e-4 (sklearn default) -> 1e-10. The first fit stopped before convergence, leaving small age
groups pulled toward the average (35-39 predicted 4.6 vs observed 2.1 per 1,000 with real risk factors). Converged,
the same penalty reproduces every age group's rate. The bundle also stores the training rows' risk-factor patterns, so the app can average over questions a woman leaves blank instead of treating them as the
registry's 'unknown' level (see app/risk.py).
"""
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

SRC = "H:/unicancer-data/bcsc/risk.txt"
OUT = "D:/git practice/unicancer-ai/results_risk.md"
MODEL = "D:/git practice/unicancer-ai/app/models/risk_bcsc_v1.joblib"
ALPHA, TOL, OLD_TOL = 1e-4, 1e-10, 1e-4  # v1 used tol 1e-4 and max_iter 5000
COLS = ["menopaus", "agegrp", "density", "race", "hispanic", "bmi", "agefirst", "nrelbc", "brstproc", "lastmamm",
        "surgmeno", "hrt", "invasive", "cancer", "training", "count"]
FEATS = ["agegrp", "density", "race", "hispanic", "bmi", "agefirst", "nrelbc", "brstproc", "lastmamm", "menopaus",
         "surgmeno", "hrt"]
LABELS = {
    "agegrp": {i: f"{30 + 5 * i}-{34 + 5 * i}" for i in range(1, 11)},
    "density": {1: "almost entirely fatty", 2: "scattered fibroglandular", 3: "heterogeneously dense", 4: "extremely dense", 9: "unknown"},
    "race": {1: "White", 2: "Asian/Pacific Islander", 3: "Black", 4: "Native American", 5: "other/mixed", 9: "unknown"},
    "hispanic": {0: "no", 1: "yes", 9: "unknown"},
    "bmi": {1: "10-24.99", 2: "25-29.99", 3: "30-34.99", 4: "35 or more", 9: "unknown"},
    "agefirst": {0: "under 30", 1: "30 or older", 2: "no births", 9: "unknown"},
    "nrelbc": {0: "none", 1: "one", 2: "two or more", 9: "unknown"},
    "brstproc": {0: "no", 1: "yes", 9: "unknown"},
    "lastmamm": {0: "negative", 1: "false positive", 9: "unknown"},
    "menopaus": {0: "premenopausal", 1: "postmenopausal (or age 55+)", 9: "unknown"},
    "surgmeno": {0: "natural", 1: "surgical", 9: "unknown / not menopausal"},
    "hrt": {0: "no", 1: "yes", 9: "unknown"},
}
NAMES = {"agegrp": "Age group", "density": "Breast density (BI-RADS)", "race": "Race", "hispanic": "Hispanic",
         "bmi": "BMI", "agefirst": "Age at first birth", "nrelbc": "First-degree relatives with breast cancer",
         "brstproc": "Previous breast procedure / biopsy", "lastmamm": "Result of last mammogram",
         "menopaus": "Menopause", "surgmeno": "Surgical menopause", "hrt": "Current hormone therapy"}


def weighted_auc(y, p, w):
    """AUC with frequency weights; tied scores count half."""
    pos, neg = w * y, w * (1 - y)
    u, inv = np.unique(p, return_inverse=True)
    Pc, Nc = np.bincount(inv, pos), np.bincount(inv, neg)
    below = np.cumsum(Nc) - Nc
    return float((Pc * (below + 0.5 * Nc)).sum() / (Pc.sum() * Nc.sum()))


def main():
    t0 = time.time()
    d = pd.read_csv(SRC, sep=r"\s+", header=None, names=COLS)
    P = print
    P("rows", len(d), "mammograms", d["count"].sum(), "cancers", d.loc[d.cancer == 1, "count"].sum())
    tr, te = d[d.training == 1], d[d.training == 0]
    enc = OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False).fit(d[FEATS].astype(str))
    Xtr, Xte = enc.transform(tr[FEATS].astype(str)), enc.transform(te[FEATS].astype(str))
    fit = lambda tol, it: LogisticRegression(alpha=ALPHA, max_iter=it, tol=tol).fit(Xtr, tr["cancer"].values, sample_weight=tr["count"].values)
    m, m_old = fit(TOL, 20000), fit(OLD_TOL, 5000)
    pte, pte_old = m.predict_proba(Xte)[:, 1], m_old.predict_proba(Xte)[:, 1]
    P("iterations", m.n_iter_, "(v1:", m_old.n_iter_, ") max |coef|", float(np.abs(m.coef_).max()))
    auc = weighted_auc(te["cancer"].values, pte, te["count"].values)
    # age-only baseline
    enc_a = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(d[["agegrp"]].astype(str))
    ma = LogisticRegression(alpha=ALPHA, max_iter=20000, tol=TOL).fit(enc_a.transform(tr[["agegrp"]].astype(str)), tr["cancer"],
                                                            sample_weight=tr["count"])
    auc_age = weighted_auc(te["cancer"].values, ma.predict_proba(enc_a.transform(te[["agegrp"]].astype(str)))[:, 1],
                           te["count"].values)
    # calibration on test: deciles of predicted risk, observed vs expected
    w = te["count"].values; y = te["cancer"].values
    order = np.argsort(pte); cw = np.cumsum(w[order]) / w.sum()
    dec = np.minimum((cw * 10).astype(int), 9)
    cal = []
    for k in range(10):
        idx = order[dec == k]
        cal.append((k + 1, w[idx].sum(), (pte[idx] * w[idx]).sum() / w[idx].sum() * 1000, (y[idx] * w[idx]).sum() / w[idx].sum() * 1000))
    obs_total = (y * w).sum() / w.sum(); exp_total = (pte * w).sum() / w.sum()
    # calibration within age groups (held-out rows, real risk factors), old and new penalty, plus what the app returns
    # for a woman who gives only her age: the average prediction over training women of that age group
    ptr = m.predict_proba(Xtr)[:, 1]
    by_age = []
    for a in sorted(d.agegrp.unique()):
        k = te.agegrp.values == a; kt = tr.agegrp.values == a
        wk = w[k]
        by_age.append((LABELS["agegrp"][a], int(wk.sum()), 1000 * (y[k] * wk).sum() / wk.sum(), 1000 * (pte_old[k] * wk).sum() / wk.sum(),
                       1000 * (pte[k] * wk).sum() / wk.sum(), 1000 * (ptr[kt] * tr["count"].values[kt]).sum() / tr["count"].values[kt].sum()))
    auc_old = weighted_auc(y, pte_old, w)
    P("by age", [(r[0], round(r[2], 2), round(r[3], 2), round(r[4], 2)) for r in by_age])
    P(f"test AUC {auc:.3f} (age only {auc_age:.3f}); expected {exp_total*1000:.2f} vs observed {obs_total*1000:.2f} per 1000")
    # odds ratios
    names = enc.get_feature_names_out(FEATS)
    coef = m.coef_[0]
    ors = []
    for f in FEATS:
        idx = [i for i, n in enumerate(names) if n.startswith(f + "_")]
        base = min(idx, key=lambda i: coef[i])  # display relative to the lowest-risk level
        for i in idx:
            lvl = int(names[i].split("_", 1)[1])
            ors.append((NAMES[f], LABELS[f].get(lvl, str(lvl)), float(np.exp(coef[i] - coef[base]))))
    lines = ["# Risk expert: 1-year breast cancer risk at a screening mammogram (BCSC)", "",
             f"Data: BCSC Risk Estimation Dataset v1: {int(d['count'].sum()):,} screening mammograms from US women aged 35-84, "
             f"{int(d.loc[d.cancer==1,'count'].sum()):,} with breast cancer (invasive or DCIS) diagnosed within 1 year. "
             "Healthy women are the majority, so this is a person-level, population-based outcome. "
             "Model: logistic regression on one-hot risk factors, weighted by row counts. Fit on the official training rows, "
             "tested on the held-out rows.", "",
             f"- Held-out AUC: **{auc:.3f}** (age group alone: {auc_age:.3f}). Risk factors only modestly rank women, which is typical: "
             "published risk models reach AUC 0.60-0.70.",
             f"- Calibration on held-out mammograms: expected {exp_total*1000:.2f} vs observed {obs_total*1000:.2f} cancers per 1,000.",
             f"- v1.1: the solver now runs to convergence (tolerance {TOL:g}). The first version stopped early at the default tolerance "
             f"{OLD_TOL:g} (held-out AUC {auc_old:.3f}) and was miscalibrated in small age groups; see the age table.", "",
             "| Risk decile | Mammograms | Expected per 1,000 | Observed per 1,000 |", "|---|---|---|---|"]
    lines += [f"| {k} | {int(n):,} | {e:.2f} | {o:.2f} |" for k, n, e, o in cal]
    lines += ["", "Calibration within age groups (held-out mammograms, cancers per 1,000). 'Age only' is what the app returns "
              "when only the age is given: the average prediction over training women of that age.", "",
              "| Age | Mammograms | Observed | First version (stopped early) | This fit | App, age only |", "|---|---|---|---|---|---|"]
    lines += [f"| {a} | {n:,} | {o:.2f} | {e0:.2f} | {e1:.2f} | {ea:.2f} |" for a, n, o, e0, e1, ea in by_age]
    lines += ["", "Odds ratios relative to the lowest-risk level of each factor (adjusted for the others):", "",
              "| Factor | Level | Odds ratio |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c:.2f} |" for a, b, c in ors]
    lines += ["", "## Role in the system",
              "This gives the **pre-test probability** for a woman before any test result: blood, imaging and tissue evidence then update it. "
              "It does not detect cancer; it says how likely cancer is in women like her.", "",
              "## Caveats",
              "- US screening population 1996-2002 era data; risk levels may differ in India or today.",
              "- Ages 35-84 only. Factors are coded in groups. 'Unknown' is a level in the registry (records missing); in the app a question "
              "left blank is instead averaged over training women with the same other answers.",
              "- Research baseline, not clinical validation.", "",
              "Codes verified against the BCSC data dictionary (https://www.bcsc-research.org/datasets/rfdataset/dataset). "
              "Citation: Barlow WE et al. Prospective breast cancer risk prediction model for women undergoing screening mammography. "
              "J Natl Cancer Inst 2006;98:1204-1214. Data collection and sharing was supported by the National Cancer Institute-funded "
              "Breast Cancer Surveillance Consortium (HHSN261201100031C); http://www.bcsc-research.org/.", "", f"Runtime {time.time()-t0:.0f} s. Script: scripts/risk_bcsc.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    joblib.dump({"model": m, "encoder": enc, "feats": FEATS, "labels": LABELS, "names": NAMES, "version": "risk-bcsc-v1.1",
                 "alpha": ALPHA, "by_age": by_age,
                 "table": {"codes": tr[FEATS].values.astype(np.uint8), "count": tr["count"].values.astype(np.int32)},
                 "test_auc": auc, "auc_age_only": auc_age, "calibration": cal, "base_rate_per_1000": obs_total * 1000,
                 "col_names": list(names), "col_mean": (Xtr * tr["count"].values[:, None]).sum(0) / tr["count"].sum(),
                 "levels": {f: sorted(int(v) for v in d[f].unique()) for f in FEATS}}, MODEL, compress=3)
    P("wrote", OUT, MODEL)


if __name__ == "__main__":
    sys.exit(main())
