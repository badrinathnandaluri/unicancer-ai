"""Second check of likelihood-ratio fusion on the same women: age + mammogram score (CMMD, China, digital).

The app multiplies likelihood ratios, assuming the evidence is independent given the truth. fusion_check.py tested
this for ultrasound AI + radiologist BI-RADS. Here the pair is the woman's age (the main risk factor) and the
DMID-trained mammogram model's score (mammo_v1, nothing fitted on CMMD), on CMMD breasts with a biopsied lesion
(malignant vs benign). Unit: breast (mean score of its views). 5-fold cross-validation grouped by woman:
  fit on 4 folds: Platt LR for the mammogram score, logistic LR for age (both class-balanced), and a stacked
  logistic on both; test on the 5th. Out-of-fold results: AUC of each alone, of the LR product (the app's rule)
  and of the stacked model; calibration of the product under a balanced prior; conditional dependence =
  Spearman correlation of age and score within malignant and within benign breasts.
Needs H:/unicancer-data/mammo/cmmd/scores_phys.csv from mammo_cmmd.py. Writes results_fusion_check_cmmd.md.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from us_detect import boot_ci  # noqa: E402

CM = "H:/unicancer-data/mammo/cmmd"
OUT = "D:/git practice/unicancer-ai/results_fusion_check_cmmd.md"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def balanced_bins(y, q, bins=5):
    """expected vs observed malignant share per quantile bin of q, observed re-weighted to a 50:50 prior."""
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    edges = np.quantile(q, np.linspace(0, 1, bins + 1))
    k = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, bins - 1)
    return [(float(q[k == b].mean()), float((w * y)[k == b].sum() / w[k == b].sum()), int((k == b).sum())) for b in range(bins)]


def main():
    sc = pd.read_csv(f"{CM}/scores_phys.csv")
    clin = pd.read_excel(f"{CM}/CMMD_clinicaldata_revision.xlsx")
    sc = sc.merge(clin, left_on=["pid", "side"], right_on=["ID1", "LeftRight"], how="inner")
    br = sc.groupby(["pid", "side"]).agg(y=("classification", lambda s: int(s.iloc[0] == "Malignant")), p=("p", "mean"),
                                         age=("Age", "first")).reset_index().dropna()
    y, s, age, g = br.y.values, logit(br.p.values), br.age.values.astype(float), br.pid.values
    oof = {k: np.zeros(len(y)) for k in ("score", "age", "product", "stacked")}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(s, y, g):
        f = lambda X: LogisticRegression(class_weight="balanced", max_iter=1000, tol=1e-10).fit(X[tr], y[tr])  # noqa: E731
        A, B, C = s[:, None], age[:, None], np.c_[s, age]
        ms, ma, mc = f(A), f(B), f(C)
        ls, la = ms.decision_function(A[te]), ma.decision_function(B[te])  # log LRs under the balanced prior
        oof["score"][te], oof["age"][te] = ls, la
        oof["product"][te] = ls + la  # independent evidence: log LRs add
        oof["stacked"][te] = mc.decision_function(C[te])
    rho_m = spearmanr(age[y == 1], s[y == 1])[0]; rho_b = spearmanr(age[y == 0], s[y == 0])[0]
    L = ["# Fusion check 2: age + mammogram score on the same women (CMMD, China)", "",
         f"CMMD breasts with a biopsied lesion and a mammogram score: {len(y)} ({y.sum()} malignant, {(1 - y).sum()} benign) from "
         f"{len(set(g))} women. Mammogram score: mammo_v1 trained on DMID (India) only. 5-fold cross-validation grouped by woman; "
         "each likelihood ratio is fitted on 4 folds and applied to the 5th.", "",
         "| Evidence | Out-of-fold AUC (95% CI) |", "|---|---|"]
    for k, name in [("age", "Age alone"), ("score", "Mammogram score alone"), ("product", "Product of the two LRs (the app's rule)"),
                    ("stacked", "Stacked logistic on both (fitted jointly)")]:
        lo, hi = boot_ci(y, oof[k])
        L.append(f"| {name} | {roc_auc_score(y, oof[k]):.3f} ({lo:.3f}-{hi:.3f}) |")
    L += ["", f"Conditional dependence (Spearman of age and score logit): within malignant {rho_m:.2f}, within benign {rho_b:.2f}. "
          "Independence given the truth means both near 0.", "",
          "Calibration of the product under a balanced prior (5 quantile bins of the fused probability):", "",
          "| Bin | n | Predicted | Observed (re-weighted to 50:50) |", "|---|---|---|---|"]
    q = 1 / (1 + np.exp(-oof["product"]))
    for b, (pr, ob, n) in enumerate(balanced_bins(y, q)):
        L.append(f"| {b + 1} | {n} | {pr:.3f} | {ob:.3f} |")
    L += ["", "## Caveats", "",
          "- Malignant vs benign lesions only (every CMMD breast was biopsied); the app's screening use also includes healthy women.",
          "- Age here is a continuous logistic LR fitted on CMMD, not the BCSC risk model, so this tests the independence "
          "assumption, not the BCSC pre-test probability.", "",
          "Script: scripts/fusion_check_cmmd.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
