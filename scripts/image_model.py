"""Image (CHIEF slide features) models + fusion with omics on matched TCGA-BRCA patients.

Models per task (subtype, histology):
  omics_expr           : logistic regression on expression
  omics_early          : logistic regression on expression+CNV+mutation (concatenated)
  img_meanpool         : logistic regression on mean-pooled slide features
  img_abmil            : gated attention MIL over <=2000 tile features (torch, CPU)
  late fusion          : average of probabilities (img_abmil + omics_early)
  joint meanpool+omics : logistic regression on [mean-pooled image, expression, CNV, mutation]
Same patients and the same 5 folds as baselines.py (cv_folds_by_task.csv). ABMIL early-stopping uses an
inner validation split of the TRAINING patients only. Usage: python image_model.py [--smoke]
"""
import os, sys, time, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
SMOKE = "--smoke" in sys.argv
SEED = 42
REP = int(sys.argv[sys.argv.index("--rep")+1]) if "--rep" in sys.argv else 0  # repeat k: fresh 5-fold split (seed 100+k)
torch.set_num_threads(4)
P = r"H:\unicancer-data\processed"; BAGS = r"H:\unicancer-data\slides_bags"
RES = r"d:\git practice\unicancer-ai\results_image%s%s.md" % ("_smoke" if SMOKE else "", "_rep%d" % REP if REP else "")
rd = lambda n: pd.read_parquet(os.path.join(P, n + ".parquet"))
expr, cnv, mut, clin, link = rd("expr_tumor_top5000"), rd("cnv_top5000"), rd("mutation_binary"), rd("clinical_labels"), rd("linkage")
folds_df = pd.read_csv(os.path.join(P, "cv_folds_by_task.csv"), index_col=0)
mut = mut.reindex(link.index[link["mutation"]]).fillna(0)
have = {f[:-4] for f in os.listdir(BAGS) if f.endswith(".npz")}
out = []
def say(s=""):
    print(s, flush=True); out.append(s)

def load_bag(p):
    z = np.load(os.path.join(BAGS, p + ".npz"))
    return z["tiles"], z["mean"], z["max"]

def metrics(y, proba, classes):
    pred = classes[proba.argmax(1)]
    r = {"bal_acc": balanced_accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}
    if len(classes) == 2:
        yb = (y == classes[1]).astype(int); r["auc"] = roc_auc_score(yb, proba[:, 1]); r["pr_auc"] = average_precision_score(yb, proba[:, 1])
    else:
        r["auc"] = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    return r
fmt = lambda r: " | ".join("%s %.3f" % (k, v) for k, v in r.items())

def lr(C): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=1000))

class ABMIL(nn.Module):
    def __init__(self, d=768, h=128, k=3, drop=0.25):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop))
        self.a_v = nn.Linear(h, 64); self.a_u = nn.Linear(h, 64); self.a_w = nn.Linear(64, 1)
        self.cls = nn.Linear(h, k)
    def forward(self, x):  # x: (B, N, d)
        z = self.proj(self.norm(x))
        a = self.a_w(torch.tanh(self.a_v(z)) * torch.sigmoid(self.a_u(z)))  # (B,N,1)
        a = torch.softmax(a, dim=1)
        return self.cls((a * z).sum(1))

def pad_batch(bags, ntile, train, rng):
    xs = []
    for t in bags:
        if train and t.shape[0] > ntile: t = t[rng.choice(t.shape[0], ntile, replace=False)]
        xs.append(t)
    m = min(x.shape[0] for x in xs)
    xs = [x[:m] for x in xs]
    return torch.from_numpy(np.stack(xs).astype(np.float32))

def train_abmil(tiles, y_idx, tr, te, k, seed, epochs, ntile=1000, bs=8):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr_in, va = train_test_split(tr, test_size=0.15, stratify=y_idx[tr], random_state=seed)
    cw = torch.tensor(len(tr_in) / (k * np.maximum(np.bincount(y_idx[tr_in], minlength=k), 1)), dtype=torch.float32)
    m = ABMIL(k=k); opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-3)
    lossf = nn.CrossEntropyLoss(weight=cw)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train(); perm = rng.permutation(tr_in)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            x = pad_batch([tiles[j] for j in b], ntile, True, rng); yb = torch.from_numpy(y_idx[b])
            opt.zero_grad(); lossf(m(x), yb).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, len(va), 16):
                b = va[i:i + 16]; x = pad_batch([tiles[j] for j in b], ntile, False, rng)
                vl += lossf(m(x), torch.from_numpy(y_idx[b])).item() * len(b)
            vl /= len(va)
        if vl < best - 1e-4: best, bad, best_state = vl, 0, {k_: v.clone() for k_, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 6: break
    m.load_state_dict(best_state); m.eval(); out_p = np.zeros((len(te), k))
    with torch.no_grad():
        for i in range(0, len(te), 8):
            b = te[i:i + 8]; x = pad_batch([tiles[j] for j in b], ntile, False, rng)
            out_p[i:i + len(b)] = torch.softmax(m(x), 1).numpy()
    return out_p, ep + 1

say("# Image + omics results (CHIEF slide features, CPU)%s" % (" [SMOKE TEST]" if SMOKE else ""))
say()
say("Same patients and folds as results.md. Research baselines on TCGA, not clinical validation.")
for label in ["subtype_label", "histology_label"]:
    fcol = folds_df[label].dropna()
    ids = [p for p in fcol.index if p in have and p in expr.index and p in cnv.index and p in mut.index and p in clin.index]
    if SMOKE: ids = ids[:120]
    y = clin.loc[ids, label].values.astype(str); classes = np.unique(y); k = len(classes)
    y_idx = np.searchsorted(classes, y); fold = fcol.loc[ids].values.astype(int)
    if REP:
        from sklearn.model_selection import StratifiedKFold
        fold = np.zeros(len(ids), int)
        for i, (_, t_) in enumerate(StratifiedKFold(5, shuffle=True, random_state=100 + REP).split(np.zeros(len(ids)), y_idx)): fold[t_] = i
    say(); say("## %s: %d patients with slides | classes %s" % (label, len(ids), pd.Series(y).value_counts().to_dict()))
    bags = [load_bag(p) for p in ids]
    tiles = [b[0] for b in bags]; mean = np.stack([b[1] for b in bags]); mx = np.stack([b[2] for b in bags])
    Xe, Xc, Xm = expr.loc[ids].values, cnv.loc[ids].values, mut.loc[ids].values.astype(float)
    omics = np.hstack([Xe, Xc, Xm]); joint = np.hstack([mean, omics])
    nf = 2 if SMOKE else 5
    pr = {n: np.zeros((len(ids), k)) for n in ["omics_expr", "omics_early", "img_meanpool", "img_abmil", "joint_meanpool_omics"]}
    for f in range(nf):
        te = np.where(fold == f)[0]; tr = np.where(fold != f)[0]
        if SMOKE: tr = tr[:80]
        t0 = time.time()
        for nm, X, C in [("omics_expr", Xe, 0.01), ("omics_early", omics, 0.005), ("img_meanpool", mean, 0.01), ("joint_meanpool_omics", joint, 0.005)]:
            pr[nm][te] = lr(C).fit(X[tr], y[tr]).predict_proba(X[te])
        p, ep = train_abmil(tiles, y_idx, tr, te, k, SEED + f, 2 if SMOKE else 40)
        pr["img_abmil"][te] = p
        print("  fold %d done in %.0fs (abmil epochs %d)" % (f, time.time() - t0, ep), flush=True)
    sel = np.isin(fold, list(range(nf)))
    pr["late_fusion_abmil+omics"] = (pr["img_abmil"] + pr["omics_early"]) / 2
    pr["late_fusion_abmil+expr"] = (pr["img_abmil"] + pr["omics_expr"]) / 2
    for nm, pp in pr.items():
        say("- %-26s %s" % (nm, fmt(metrics(y[sel], pp[sel], classes))))
open(RES, "w", encoding="utf-8").write("\n".join(out) + "\n")
