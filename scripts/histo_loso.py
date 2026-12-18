"""Leave-one-site-out cancer vs non-cancer across 3 open histology sites (BreakHis, BACH, IDC), Phikon features + LR.
Label map: BreakHis malignant=1/benign=0; BACH InSitu+Invasive=1, Normal+Benign=0; IDC positive=1/negative=0.
Training sites are cell-balanced (site x class equal total weight). 'zsite' = each site z-scored with its own stats (label-free, uses unlabeled test features).
Usage: python histo_loso.py [_gray]   -> results_loso[_gray].md.  Research baseline; non-cancer != healthy donors."""
import os, sys, numpy as np, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
warnings.filterwarnings("ignore")
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
H = r"H:\unicancer-data\histo"
def ld(n): return np.load(os.path.join(H, "features_%s%s.npz" % (n, SUF)), allow_pickle=True)
a, b, c = ld("breakhis"), ld("bach"), ld("idc")
S = {"BreakHis": (a["f"], (a["label"] == "M").astype(int)),
     "BACH": (b["f"], np.isin(b["label"].astype(str), ["InSitu", "Invasive"]).astype(int)),
     "IDC": (c["f"], c["label"].astype(int))}
bach_lab = b["label"].astype(str)
z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6)
def fit_pred(train, test, align):
    Xs = [S[t][0] for t in train]; ys = [S[t][1] for t in train]
    if align: Xs = [z(x) for x in Xs]
    X = np.vstack(Xs); y = np.concatenate(ys)
    w = np.concatenate([np.where(yy == 1, 1.0 / max((yy == 1).sum(), 1), 1.0 / max((yy == 0).sum(), 1)) for yy in ys]); w = w / w.mean()
    Xt = S[test][0]; Xt = z(Xt) if align else Xt
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)); m.fit(X, y, logisticregression__sample_weight=w)
    return m.predict_proba(Xt)[:, 1]
out = ["# Leave-one-site-out cancer vs non-cancer%s (Phikon features, LR)" % (" [GRAYSCALE input]" if SUF else ""), "",
       "Held-out site never used for fitting (z-site uses its unlabeled features for per-site standardisation). Non-cancer = benign tumor / normal / non-IDC tissue, not healthy donors.", ""]
res = {}
for test in S:
    train = [k for k in S if k != test]; y = S[test][1]
    for align, nm in [(False, "raw"), (True, "zsite")]:
        p = fit_pred(train, test, align); res[(test, nm)] = roc_auc_score(y, p)
        extra = ""
        if test == "BACH": extra = " | vs Normal only: %.3f" % roc_auc_score(y[np.isin(bach_lab, ["Normal", "InSitu", "Invasive"])], p[np.isin(bach_lab, ["Normal", "InSitu", "Invasive"])])
        out.append("- test %-8s train %-16s %-6s AUC %.3f  bal_acc %.3f%s" % (test, "+".join(train), nm, res[(test, nm)], balanced_accuracy_score(y, p > .5), extra))
out.append(""); out.append("Mean held-out AUC: raw %.3f | zsite %.3f  (0.5 = chance)" % (np.mean([res[(t, "raw")] for t in S]), np.mean([res[(t, "zsite")] for t in S])))
open(r"d:\git practice\unicancer-ai\results_loso%s.md" % SUF, "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out))
