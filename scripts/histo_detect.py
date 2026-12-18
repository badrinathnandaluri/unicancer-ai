"""Image-only cancer detection on open breast histology (Phikon features + logistic regression).
Main: BreakHis malignant vs benign, PATIENT-grouped CV (3 repeated splits), image- and patient-level metrics, per magnification,
plus magnification-shift test (train 40x/100x -> test 200x/400x).
External: model trained on all BreakHis applied to BACH 2018 (cancer=InSitu+Invasive vs Normal / vs Normal+Benign), plus
within-BACH CV (image-level only; BACH has no patient ids so splits may leak -> optimistic).
Writes results_histo.md. Research baseline; benign != healthy; NOT clinical validation.
"""
import os, numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
warnings.filterwarnings("ignore")
H = r"H:\unicancer-data\histo"; RES = r"d:\git practice\unicancer-ai\results_histo.md"
out = []
def say(s=""): print(s, flush=True); out.append(s)
def mk(C=0.05): return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
d = np.load(os.path.join(H, "features_breakhis.npz"), allow_pickle=True)
X = d["f"]; y = (d["label"] == "M").astype(int); g = d["patient"].astype(str); mag = d["mag"].astype(int)
say("# Image-only cancer detection on open histology (Phikon features)"); say()
say("BreakHis: %d images, %d patients, malignant %.1f%% of images. 'Benign' = benign tumors, not healthy tissue." % (len(y), len(set(g)), 100 * y.mean())); say()
say("## BreakHis malignant vs benign, patient-grouped 5-fold CV, 3 repeated splits")
rows = []
for rep in range(3):
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, g):
        pr[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pp = pd.DataFrame({"g": g, "y": y, "p": pr}).groupby("g").agg(y=("y", "first"), p=("p", "mean"))
    rows.append(dict(img_auc=roc_auc_score(y, pr), img_bal=balanced_accuracy_score(y, pr > .5),
                     pat_auc=roc_auc_score(pp.y, pp.p), pat_bal=balanced_accuracy_score(pp.y, pp.p > .5),
                     **{"auc_%dx" % m: roc_auc_score(y[mag == m], pr[mag == m]) for m in sorted(set(mag))}))
r = pd.DataFrame(rows)
for c in r.columns: say("- %-10s %.3f ± %.3f" % (c, r[c].mean(), r[c].std(ddof=1)))
say(); say("## Magnification shift: train 40x+100x -> test 200x+400x (and reverse), patients may overlap across magnifications by design of the dataset => optimistic")
for a_, b_ in [((40, 100), (200, 400)), ((200, 400), (40, 100))]:
    tr = np.isin(mag, a_); te = np.isin(mag, b_)
    p = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    say("- train %s -> test %s: auc %.3f bal_acc %.3f" % (a_, b_, roc_auc_score(y[te], p), balanced_accuracy_score(y[te], p > .5)))
bp = os.path.join(H, "features_bach.npz")
if os.path.exists(bp):
    b = np.load(bp, allow_pickle=True); Xb = b["f"]; lb = b["label"].astype(str)
    say(); say("## External test on BACH 2018 (400 microscopy images, different lab/scanner/stain); model trained on ALL BreakHis, no BACH data used")
    m_all = mk().fit(X, y); pb = m_all.predict_proba(Xb)[:, 1]
    cancer = np.isin(lb, ["InSitu", "Invasive"])
    for nm, sel in [("cancer vs Normal", np.isin(lb, ["Normal", "InSitu", "Invasive"])), ("cancer vs Normal+Benign", np.ones(len(lb), bool)),
                    ("Invasive vs Normal", np.isin(lb, ["Normal", "Invasive"])), ("InSitu vs Normal", np.isin(lb, ["Normal", "InSitu"]))]:
        yy = np.isin(lb[sel], ["InSitu", "Invasive"]) if "Invasive vs" not in nm and "InSitu vs" not in nm else (lb[sel] != "Normal")
        say("- %-26s auc %.3f | mean prob by class: %s" % (nm, roc_auc_score(yy, pb[sel]), {k: round(float(pb[lb == k].mean()), 2) for k in ["Normal", "Benign", "InSitu", "Invasive"]}))
    say(); say("## Within-BACH 5-fold CV, Normal vs cancer (image level; no patient ids => possible leakage, optimistic)")
    sel = np.isin(lb, ["Normal", "InSitu", "Invasive"]); Xs = Xb[sel]; ys = cancer[sel].astype(int); pr = np.zeros(len(ys))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xs, ys): pr[te] = mk().fit(Xs[tr], ys[tr]).predict_proba(Xs[te])[:, 1]
    say("- auc %.3f bal_acc %.3f" % (roc_auc_score(ys, pr), balanced_accuracy_score(ys, pr > .5)))
open(RES, "w", encoding="utf-8").write("\n".join(out) + "\n")
