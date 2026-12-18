import os, numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
warnings.filterwarnings("ignore")
d = np.load(r"H:\unicancer-data\histo\features_idc.npz", allow_pickle=True)
X, y, g = d["f"], d["label"].astype(int), d["patient"].astype(str)
out = ["# IDC patches (50x50, 40x): IDC-positive vs IDC-negative, PATIENT-grouped 5-fold x3 splits (Phikon features + LR)", "",
       "%d patches, %d patients, %.1f%% positive. Negatives are non-IDC tissue from cancer patients, not healthy donors. Research baseline." % (len(y), len(set(g)), 100 * y.mean()), ""]
rows = []
for rep in range(3):
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, g):
        pr[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    rows.append(dict(patch_auc=roc_auc_score(y, pr), patch_bal=balanced_accuracy_score(y, pr > .5)))
r = pd.DataFrame(rows)
for c in r: out.append("- %-10s %.3f ± %.3f" % (c, r[c].mean(), r[c].std(ddof=1)))
open(r"d:\git practice\unicancer-ai\results_idc.md", "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out))
