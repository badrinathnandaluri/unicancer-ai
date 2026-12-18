"""Cross-dataset check: why does BreakHis -> BACH fail? Light sklearn on cached Phikon features (seconds).
Compares: raw transfer; per-dataset feature standardisation (label-free domain alignment); reverse direction (BACH -> BreakHis);
and how well a classifier can tell the two DATASETS apart from features (large => dataset signature shortcut)."""
import os, numpy as np, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
H = r"H:\unicancer-data\histo"; out = []
def say(s=""): print(s, flush=True); out.append(s)
a = np.load(os.path.join(H, "features_breakhis.npz"), allow_pickle=True); b = np.load(os.path.join(H, "features_bach.npz"), allow_pickle=True)
Xa, ya = a["f"], (a["label"] == "M").astype(int); Xb, lb = b["f"], b["label"].astype(str)
sel = np.isin(lb, ["Normal", "InSitu", "Invasive"]); Xbs, yb = Xb[sel], (lb[sel] != "Normal").astype(int)
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000))
z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6)
say("# Cross-dataset diagnostics (BreakHis vs BACH, Phikon features)"); say()
d = np.r_[np.zeros(len(Xa)), np.ones(len(Xbs))]; Xd = np.vstack([Xa, Xbs])
p = cross_val_predict(mk(), Xd, d, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
say("- Dataset-identity classifier (BreakHis vs BACH from features, 5-fold): AUC %.3f  (1.0 = datasets trivially separable -> shortcut risk)" % roc_auc_score(d, p))
say("- BreakHis(M vs B) -> BACH(cancer vs Normal), raw features:               AUC %.3f" % roc_auc_score(yb, mk().fit(Xa, ya).predict_proba(Xbs)[:, 1]))
say("- same, each dataset z-scored with its OWN statistics (no labels used):   AUC %.3f" % roc_auc_score(yb, mk().fit(z(Xa), ya).predict_proba(z(Xbs))[:, 1]))
say("- BACH(cancer vs Normal) -> BreakHis(M vs B), raw:                        AUC %.3f" % roc_auc_score(ya, mk().fit(Xbs, yb).predict_proba(Xa)[:, 1]))
say("- same, per-dataset z-scoring:                                           AUC %.3f" % roc_auc_score(ya, mk().fit(z(Xbs), yb).predict_proba(z(Xa))[:, 1]))
open(r"d:\git practice\unicancer-ai\results_histo_shift.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
