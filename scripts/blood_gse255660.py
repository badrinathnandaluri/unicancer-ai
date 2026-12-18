"""Blood expert, third attempt: serum miRNA after an abnormal mammogram, malignant vs benign (GEO GSE255660).

Prospective, multi-site US study (Toray 3D-Gene, GPL29077). Serum drawn from women with abnormal mammograms or
imaging *before* biopsy; label = biopsy result. Cancer and benign sera were collected the same way at the same
sites, so the site/storage confound that broke GSE73002 is designed out. Authors' split: Training 174
(34 malignant / 140 benign), Test 91 (24 / 67). Extra small groups: 30 healthy, 12 cancer, 12 benign (separate
collection; scored as probes only).

  S0  confound checks: scan date and age by class; age alone as a predictor
  S1  fit on the authors' Training set, test on their Test set (L2 LR on log2 detected miRNAs, per-sample
      median-centred), plus 5-fold CV x5 on Training+Test; shuffled-label control
  S2  probes: score the 30 healthy, 12 cancer, 12 benign extra sera
  S3  explanation: top miRNAs and fold-stability
Outputs results_blood_gse255660.md and app/models/blood_v1.joblib (fit on Training only; Test kept as the
held-out evidence used for likelihood-ratio calibration).
"""
import gzip
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC = "H:/unicancer-data/blood_external/GSE255660_sm.txt.gz"
NAMES = "H:/unicancer-data/gse73002/GPL18941_table.txt"
OUT = "D:/git practice/unicancer-ai/results_blood_gse255660.md"
MODEL = "D:/git practice/unicancer-ai/app/models/blood_v1.joblib"
ALPHAS = [1.0, 10.0, 100.0]
T0 = time.time()


def load():
    rows, ids, vals = {}, [], []
    with gzip.open(SRC, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                k, *v = line.rstrip("\n").split("\t")
                rows.setdefault(k, []).append([x.strip('"') for x in v])
        cols = [c.strip('"') for c in next(fh).rstrip("\n").split("\t")][1:]
        for line in fh:
            if line.startswith("!series_matrix_table_end"):
                break
            p = line.rstrip("\n").split("\t")
            ids.append(p[0].strip('"'))
            vals.append([float(x) if x.strip('"') not in ("", "null") else np.nan for x in p[1:]])
    X = np.array(vals, dtype=np.float64).T  # samples x miRNA (linear, NaN = not detected)
    ch = rows["!Sample_characteristics_ch1"]
    title = rows["!Sample_title"][0]
    md = pd.DataFrame({"gsm": rows["!Sample_geo_accession"][0], "title": title,
                       "age": pd.to_numeric([c.replace("age: ", "") for c in ch[1]], errors="coerce"),
                       "category": [c.replace("category: ", "") for c in ch[2]],
                       "supp": rows["!Sample_supplementary_file"][0]})
    assert list(md["gsm"]) == cols
    md["cls"] = md["title"].str.extract(r"^([^\[]+)", expand=False).str.strip()
    md["date"] = md["supp"].str.extract(r"_(20\d{6})_", expand=False)
    md["month"] = md["date"].str[:6]
    names = {}
    with open(NAMES, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[0].startswith("MIMAT"):
                names[p[0]] = p[2]
    return X, np.array(ids), np.array([names.get(i, i) for i in ids]), md


def prep(X, keep):
    """log2 of detected values; undetected -> sample floor (min detected - 1); per-sample median-centring."""
    Xk = X[:, keep]
    L = np.log2(np.clip(Xk, 1e-3, None))
    floor = np.nanmin(L, axis=1, keepdims=True) - 1.0
    L = np.where(np.isnan(L), floor, L)
    return L - np.median(L, axis=1, keepdims=True)


def lr(alpha):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=5000))


def main():
    X, mimat, names, md = load()
    P = lambda *a: print(*a, flush=True)  # noqa: E731
    P(md.groupby(["category", "cls"]).size().to_dict())
    main_set = md["category"].isin(["Training", "Test"])
    malignant = md["cls"].str.contains("Cancer|Malignant", case=False) & ~md["cls"].str.contains("Non", case=False)
    y = malignant.values.astype(int)
    det = (~np.isnan(X[main_set.values])).mean(0)
    keep = det >= 0.5
    Z = prep(X, keep)
    nk = names[keep]
    P("detected miRNAs used", keep.sum())
    tr = (md["category"] == "Training").values; te = (md["category"] == "Test").values
    L = ["# Blood expert: serum miRNA after an abnormal mammogram, malignant vs benign (GSE255660)", "",
         "Data: GEO GSE255660 (prospective, multi-site, USA; Toray 3D-Gene). Serum taken before biopsy from women with an abnormal "
         f"mammogram or imaging result; label = biopsy. {int(main_set.sum())} women in the authors' Training/Test sets; "
         f"{keep.sum()} miRNAs detected in ≥ 50% of them are used (log2, undetected = sample floor, per-sample median-centred).", "",
         "| Set | Malignant | Benign | Median age (malignant / benign) |", "|---|---|---|---|"]
    for nm, m in [("Training", tr), ("Test", te)]:
        L.append(f"| {nm} | {int(y[m].sum())} | {int((1-y[m]).sum())} | {md.loc[m & (y==1), 'age'].median():.0f} / {md.loc[m & (y==0), 'age'].median():.0f} |")
    # S0 confounds
    ms = main_set.values
    age_auc = roc_auc_score(y[ms], md.loc[ms, "age"].fillna(md["age"].median()))
    ct = pd.crosstab(md.loc[ms, "month"], y[ms])
    month_auc = None
    try:
        from sklearn.preprocessing import OneHotEncoder
        oh = OneHotEncoder(handle_unknown="ignore").fit(md.loc[ms, ["month"]])
        oof = np.zeros(ms.sum())
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(ms.sum()), y[ms]):
            mm = LogisticRegression(class_weight="balanced", max_iter=2000).fit(oh.transform(md.loc[ms].iloc[a][["month"]]), y[ms][a])
            oof[b] = mm.predict_proba(oh.transform(md.loc[ms].iloc[b][["month"]]))[:, 1]
        month_auc = roc_auc_score(y[ms], oof)
    except Exception as e:  # pragma: no cover
        P("month check failed", e)
    P("age AUC", round(age_auc, 3), "scan-month AUC", month_auc)
    L += ["", "## S0. Confound checks", "",
          f"- Age alone separates malignant from benign with AUC {age_auc:.3f} (cancer patients are older; any model must beat this).",
          f"- Scan month alone (cross-validated): AUC {month_auc:.3f}. Scan months span {md.loc[ms,'month'].min()}–{md.loc[ms,'month'].max()}; "
          f"{(ct.min(axis=1) > 0).sum()} of {len(ct)} months contain both classes.", ""]
    # S1
    L += ["## S1. Malignant vs benign", "", "| Model (penalty alpha) | Authors' Test set AUC (fit on Training) | Balanced acc. | CV AUC, all 265 (5-fold x5) |", "|---|---|---|---|"]
    best = None
    for a in ALPHAS:
        m = lr(a).fit(Z[tr], y[tr]); p = m.predict_proba(Z[te])[:, 1]
        aucs = []
        for r in range(5):
            oof = np.zeros(ms.sum())
            for i, j in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(Z[ms], y[ms]):
                oof[j] = lr(a).fit(Z[ms][i], y[ms][i]).predict_proba(Z[ms][j])[:, 1]
            aucs.append(roc_auc_score(y[ms], oof))
        t_auc = roc_auc_score(y[te], p)
        L.append(f"| L2 LR ({a:g}) | {t_auc:.3f} | {balanced_accuracy_score(y[te], p >= .5):.3f} | {np.mean(aucs):.3f} ± {np.std(aucs):.3f} |")
        P("alpha", a, "test", round(t_auc, 3), "cv", round(np.mean(aucs), 3))
        if best is None or np.mean(aucs) > best[1]:
            best = (a, np.mean(aucs))
    # age + miRNA and age-only on the authors' split
    A = md["age"].fillna(md["age"].median()).values[:, None]
    m_age = lr(1.0).fit(A[tr], y[tr]); p_age = m_age.predict_proba(A[te])[:, 1]
    ZA = np.hstack([Z, A])
    m_za = lr(best[0]).fit(ZA[tr], y[tr]); p_za = m_za.predict_proba(ZA[te])[:, 1]
    rng = np.random.default_rng(0)
    m_sh = lr(best[0]).fit(Z[tr], rng.permutation(y[tr])); p_sh = m_sh.predict_proba(Z[te])[:, 1]
    # fairer alternatives: univariate top-k selection inside each fold + LR; LightGBM
    from lightgbm import LGBMClassifier
    from sklearn.feature_selection import SelectKBest, f_classif

    def topk(k):
        return make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k),
                             LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=5000))

    def gbm():
        return LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.3, class_weight="balanced",
                              n_jobs=2, verbose=-1)
    for nm, mk in [("Top-20 miRNAs (selected inside each fold) + LR", lambda: topk(20)),
                   ("Top-100 miRNAs (selected inside each fold) + LR", lambda: topk(100)), ("LightGBM", gbm)]:
        p = mk().fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
        aucs = []
        for r in range(5):
            oof = np.zeros(ms.sum())
            for i, j in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(Z[ms], y[ms]):
                oof[j] = mk().fit(Z[ms][i], y[ms][i]).predict_proba(Z[ms][j])[:, 1]
            aucs.append(roc_auc_score(y[ms], oof))
        L.append(f"| {nm} | {roc_auc_score(y[te], p):.3f} | {balanced_accuracy_score(y[te], p >= .5):.3f} | {np.mean(aucs):.3f} ± {np.std(aucs):.3f} |")
        P(nm, round(roc_auc_score(y[te], p), 3), round(np.mean(aucs), 3))
    L += [f"| Age only | {roc_auc_score(y[te], p_age):.3f} | | |",
          f"| miRNA + age, alpha {best[0]:g} | {roc_auc_score(y[te], p_za):.3f} | {balanced_accuracy_score(y[te], p_za >= .5):.3f} | |",
          f"| Control: shuffled training labels | {roc_auc_score(y[te], p_sh):.3f} | | |", "",
          f"Penalty chosen by CV on all 265 (alpha={best[0]:g}); the Test-set column is the held-out estimate.", ""]
    final = lr(best[0]).fit(Z[tr], y[tr])
    p_test = final.predict_proba(Z[te])[:, 1]
    # S2 probes
    L += ["## S2. Extra sera (never used for fitting)", "", "The 12 BreastCancer and 12 BreastBenign extras are dilution replicates (x1/x2/x4/x8, 3 replicates each) of a cancer and a benign serum, i.e. technical replicates, not 24 people. The 30 healthy donors are independent people.", "", "| Group | n arrays | Called malignant (p ≥ 0.5) | Median p |", "|---|---|---|---|"]
    for cat in ["NonCancer Healthy", "BreastBenign", "BreastCancer"]:
        mm = (md["category"] == cat).values
        if mm.sum():
            pp = final.predict_proba(Z[mm])[:, 1]
            L.append(f"| {cat} | {int(mm.sum())} | {(pp >= .5).mean():.3f} | {np.median(pp):.3f} |")
    # S3 explanation
    coefs = []
    for r in range(5):
        for i, j in StratifiedKFold(5, shuffle=True, random_state=200 + r).split(Z[ms], y[ms]):
            coefs.append(lr(best[0]).fit(Z[ms][i], y[ms][i]).steps[1][1].coef_[0])
    C = np.array(coefs); cm = C.mean(0)
    o = np.argsort(-np.abs(cm))[:15]
    stab = (np.sign(C[:, o]) == np.sign(cm[o])).mean(0)
    L += ["", "## S3. miRNAs the model leans on (mean L2 coefficient over 25 CV fits; + = higher in malignant)", "",
          "| miRNA | mean coefficient | sign agreement across fits |", "|---|---|---|"]
    L += [f"| {nk[i]} | {cm[i]:+.3f} | {s:.2f} |" for i, s in zip(o, stab)]
    L += ["", "## Caveats", "",
          "- Small: 58 malignant women in total; the Test-set AUC has a wide confidence interval.",
          "- Answers 'malignant or benign, given an abnormal mammogram', not 'cancer in a woman from the general population'.",
          "- The 30 healthy / 12 / 12 extra sera come from a separate collection; their scores test transfer, not accuracy.",
          "- Research baseline, not clinical validation.", "", f"Runtime {time.time()-T0:.0f} s. Script: scripts/blood_gse255660.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    joblib.dump({"model": final, "keep_mimat": mimat[keep], "names": nk, "alpha": best[0], "version": "blood-gse255660-v1",
                 "test_y": y[te].tolist(), "test_p": p_test.tolist(), "train_median_detected": det[keep].tolist()},
                MODEL, compress=3)
    P("wrote", OUT, MODEL)


if __name__ == "__main__":
    sys.exit(main())
