"""Does likelihood-ratio fusion work on real paired evidence? Radiologist BI-RADS + AI ultrasound score.

The app multiplies likelihood ratios from separately validated tests, assuming the tests' errors are
independent given the truth. Two external ultrasound cohorts have, for the same women, both the radiologist's
BI-RADS category and our model's score (ultrasound_v1, trained on BUSI only):
  BrEaST-Lesions_USG (Poland) and BUS-BRA (Brazil).
Protocol (cross-cohort, nothing fitted on the cohort it is tested on):
  fit on cohort A: model-score LR (Platt, balanced) and BI-RADS LR per category (smoothed counts)
  test on cohort B: AUC of model alone, BI-RADS alone, LR product (naive Bayes fusion), and a stacked logistic
  fitted on A; calibration (Brier score and expected-vs-observed under a balanced prior); conditional
  dependence = Spearman correlation of model logit and BI-RADS within malignant and within benign patients.
Two AI models are checked:
  v1  whole-image model trained on BUSI only (app's ultrasound_v1)
  roi lesion-ROI model (us_lodo.py). For the pair A->B it is trained on BUSI + A only; A's own scores (used to fit
      the calibration, the BI-RADS LRs and the stacker) are 5-fold grouped out-of-fold scores within BUSI + A.
      Cohort B is touched only at test time.
Writes results_fusion_check.md.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, "D:/git practice/unicancer-ai/app")
sys.path.insert(0, os.path.dirname(__file__))
from fusion import fit_lr_calibration, logit  # noqa: E402
from us_detect import boot_ci, load  # noqa: E402

OUT = "D:/git practice/unicancer-ai/results_fusion_check.md"
ORDER = {"1": 1, "2": 2, "3": 3, "4": 4.5, "4a": 4, "4b": 4.5, "4c": 5, "5": 6, "6": 7}


def cohort(name, model):
    d = load(name)
    p = model.predict_proba(d["feats"])[:, 1]
    br = np.array([ORDER.get(str(v).strip().lower().replace(".0", ""), np.nan) for v in d["birads"]])
    df = pd.DataFrame({"g": d["group"], "y": (d["label"] == "malignant").astype(int), "p": p, "b": br})
    df = df[df["b"].notna() & (d["label"] != "normal")]
    return df.groupby("g").agg(y=("y", "max"), p=("p", "mean"), b=("b", "max")).reset_index()


def roi_pair(A, B):
    import us_lodo
    for n in us_lodo.NAMES:
        us_lodo.ROI[n] = dict(np.load(f"{us_lodo.U}/roi_{n}.npz", allow_pickle=False))
    FS, yS, gS, _ = us_lodo.table("busi", "roi")
    FA, yA, gA, bA = us_lodo.table(A, "roi")
    FB, yB, gB, bB = us_lodo.table(B, "roi")
    X, y = np.vstack([FS, FA]), np.r_[yS, yA]
    g = np.array(["busi:" + str(v) for v in gS] + [A + ":" + str(v) for v in gA])
    # penalty chosen without cohort B: train on one of {BUSI, A}, test on the other, both ways (as in us_lodo_extra B)
    sel = {}
    for al in [1, 10, 100, 1000, 10000]:
        a1 = roc_auc_score(yA, us_lodo.head(al).fit(FS, yS).predict_proba(FA)[:, 1])
        a2 = roc_auc_score(yS, us_lodo.head(al).fit(FA, yA).predict_proba(FS)[:, 1])
        sel[al] = (a1 + a2) / 2
    alpha = max(sel, key=sel.get)
    print("fusion_check ROI alpha", A, alpha, flush=True)
    pB = us_lodo.head(alpha).fit(X, y).predict_proba(FB)[:, 1]
    oof = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        oof[te] = us_lodo.head(alpha).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    out = []
    for yy, pp, gg, bb in [(yA, oof[len(yS):], gA, bA), (yB, pB, gB, bB)]:
        df = pd.DataFrame({"g": gg, "y": yy, "p": pp, "b": bb})
        df = df[df["b"].notna()]
        out.append(df.groupby("g").agg(y=("y", "max"), p=("p", "mean"), b=("b", "max")).reset_index())
    return out


def birads_lr(df):
    """BI-RADS -> likelihood ratio by a class-balanced logistic fit on the ordinal value (2, 3, 4a=4, 4=4b=4.5, 4c=5,
    5=6). A per-category table would give unseen categories (BrEaST uses 4a/4b/4c, BUS-BRA only 4) a neutral LR."""
    m = LogisticRegression(class_weight="balanced").fit(df[["b"]].values, df.y.values)
    return lambda v: np.exp(m.coef_[0][0] * np.asarray(v, float) + m.intercept_[0])


def balanced_obs(y, q, bins=5):
    """expected vs observed probability per bin under a balanced prior (weights 1/n_class)."""
    w = np.where(y == 1, 0.5 / y.sum(), 0.5 / (1 - y).sum())
    edges = np.quantile(q, np.linspace(0, 1, bins + 1)); rows = []
    for k in range(bins):
        m = (q >= edges[k]) & ((q <= edges[k + 1]) if k == bins - 1 else (q < edges[k + 1]))
        if m.sum():
            rows.append((k + 1, int(m.sum()), float(np.average(q[m], weights=w[m])), float((w[m] * y[m]).sum() / w[m].sum())))
    return rows


def main():
    mb = joblib.load("D:/git practice/unicancer-ai/app/models/ultrasound_v1.joblib")["model"]
    C = {"breast": cohort("breast", mb), "busbra": cohort("busbra", mb)}
    names = {"breast": "BrEaST (Poland)", "busbra": "BUS-BRA (Brazil)"}
    L = ["# Fusion check: radiologist BI-RADS + AI ultrasound score on the same women", "",
         "Cross-cohort protocol: every likelihood ratio and the stacked model are fitted on one cohort and tested on the other. "
         "Patients with BI-RADS and a malignant or benign label; per patient, mean model score and highest BI-RADS.", "",
         "- **v1** = whole-image model (frozen ResNet50 + logistic regression) trained on BUSI only.",
         "- **ROI** = lesion-region model trained on BUSI + the fitting cohort (penalty chosen between those two only); the fitting cohort's scores are out-of-fold. "
         "The test cohort is never used for training, calibration or stacking.", ""]
    pairs = [(m, A, B) for m in ["v1", "roi"] for A, B in [("busbra", "breast"), ("breast", "busbra")]]
    summary = []
    for mname, A, B in pairs:
        if mname == "v1":
            a, b = C[A], C[B]
        else:
            if not os.path.exists("H:/unicancer-data/ultrasound/roi_busbra.npz"):
                continue
            a, b = roi_pair(A, B)
        cal = fit_lr_calibration(a.p.values, a.y.values, names[A])
        lr_m = lambda p: np.exp(cal["a"] * logit(p) + cal["b"])  # noqa: E731
        blr = birads_lr(a)
        lr_b = blr(b.b.values)
        lr_ai = lr_m(b.p.values)
        prod = lr_ai * lr_b
        post = lambda lr: lr / (1 + lr)  # noqa: E731  balanced prior
        X_a = np.c_[logit(a.p.values), a.b.values]; X_b = np.c_[logit(b.p.values), b.b.values]
        st = LogisticRegression(class_weight="balanced").fit(X_a, a.y.values)
        q_st = st.predict_proba(X_b)[:, 1]
        y = b.y.values
        w = np.where(y == 1, 0.5 / y.sum(), 0.5 / (1 - y).sum())
        rows = []
        aucs = {}
        for nm, s, q in [("AI model alone", lr_ai, post(lr_ai)), ("Radiologist BI-RADS alone", lr_b, post(lr_b)),
                         ("LR product (app's fusion)", prod, post(prod)), ("Stacked logistic fitted on the other cohort", q_st, q_st)]:
            ci = boot_ci(y, np.log(s + 1e-12))
            aucs[nm] = roc_auc_score(y, s)
            rows.append(f"| {nm} | {aucs[nm]:.3f} ({ci[0]:.3f}-{ci[1]:.3f}) | {brier_score_loss(y, q, sample_weight=w):.3f} |")
        summary.append(f"| {mname} | {names[A]} -> {names[B]} | " + " | ".join(f"{v:.3f}" for v in aucs.values()) + " |")
        rho_m = spearmanr(np.log(lr_ai[y == 1]), b.b[y == 1]).statistic
        rho_b = spearmanr(np.log(lr_ai[y == 0]), b.b[y == 0]).statistic
        L += [f"## AI {mname}: fit on {names[A]} (n={len(a)}), test on {names[B]} (n={len(b)}: {int(y.sum())} malignant, {int((1-y).sum())} benign)", "",
              "| Evidence | AUC (95% CI) | Brier score, balanced prior (lower = better) |", "|---|---|---|"] + rows
        L += ["", f"Conditional dependence (Spearman, AI log-LR vs BI-RADS): within malignant {rho_m:.2f}, within benign {rho_b:.2f}. "
              "Zero would mean independent errors; positive values mean the two tests partly share information, so the LR product "
              "overstates certainty.", "", "Calibration of the LR product (balanced prior):", "",
              "| Bin | n | Mean predicted | Observed |", "|---|---|---|---|"]
        L += [f"| {k} | {n} | {e:.3f} | {o:.3f} |" for k, n, e, o in balanced_obs(y, post(prod))]
        L.append("")
        print(mname, A, "->", B, rows, round(rho_m, 2), round(rho_b, 2), flush=True)
    L += ["## Summary (AUC on the test cohort)", "", "| AI | Fit -> test | AI alone | BI-RADS alone | LR product | Stacked |",
          "|---|---|---|---|---|---|"] + summary + [""]
    L += ["## Caveats", "", "- BI-RADS was assigned knowing the clinical context; the AI saw only the image.",
          "- Benign vs malignant lesions only (no normal breasts). Small cohorts.", "",
          "Script: scripts/fusion_check.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
