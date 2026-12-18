"""Cancer vs healthy breast tissue on gene expression: TCGA tumors + GTEx healthy donors.

Tests the idea "cancer data from TCGA + non-cancer data from a second source" together with the
checks that decide whether a model learns cancer or just which dataset a sample came from.
Data: UCSC Xena Toil (TCGA and GTEx run through the same alignment/quantification pipeline),
log2(TPM+0.001), female samples only (see build_toil_breast.py).

Experiments (patient/donor-grouped stratified 5-fold CV x 3 repeats; gene selection and scaling are
fitted inside each training fold; logistic regression):
  E1 source check    : TCGA adjacent-normal vs GTEx healthy. Both are non-cancer, so a high AUC means the
                       sources differ for other reasons (post-mortem vs surgical, labs, tumour field effect).
  E2 naive idea      : TCGA tumor vs GTEx healthy, plus a shuffled-label control (should be ~0.5).
  E3 TCGA-only model : train tumor vs TCGA adjacent-normal (one source, no GTEx at all), then score the
                       GTEx healthy samples it never saw. If they come out 'normal', the cancer signal
                       carries over to healthy people from another source.
  E4 shortcut probe  : train tumor vs GTEx (the naive model), then score TCGA adjacent-normal samples of
                       patients held out of training. If they come out 'cancer', the naive model learned
                       the source, not cancer.
Research baseline only, not clinical validation.
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = "H:/unicancer-data"
NPZ = f"{ROOT}/processed/toil_breast_log2tpm.npz"
CSV = f"{ROOT}/processed/toil_breast_samples.csv"
PROBEMAP = f"{ROOT}/toil/gencode.v23.annotation.gene.probemap"
OUT = "D:/git practice/unicancer-ai/results_healthy.md"
REPS, FOLDS, K = 3, 5, 5000


class TopVar(BaseEstimator, TransformerMixin):
    """Keep the k most variable genes, chosen on the training fold only."""

    def __init__(self, k=K):
        self.k = k

    def fit(self, X, y=None):
        self.idx_ = np.argsort(X.var(axis=0))[::-1][: self.k]
        return self

    def transform(self, X):
        return X[:, self.idx_]


def model():
    return make_pipeline(
        # alpha = 1/C (sklearn >= 1.10); alpha 20 == the old C 0.05
        TopVar(), StandardScaler(), LogisticRegression(alpha=20.0, class_weight="balanced", max_iter=5000)
    )


def splits(y, groups, rep):
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=100 + rep)
    return cv.split(np.zeros(len(y)), y, groups)


def fmt(vals):
    a = np.asarray(vals, dtype=float)
    return f"{a.mean():.3f} ± {a.std():.3f}"


def load():
    d = np.load(NPZ, allow_pickle=False)
    xh = d["X"]  # genes x samples, float16
    genes = d["genes"]
    meta = pd.read_csv(CSV)
    assert list(meta["sample"]) == list(d["samples"]), "sample order mismatch"
    # Label-free prefilter: genes expressed on average (mean log2 TPM > 0, i.e. TPM > ~1).
    mean = np.concatenate([xh[i : i + 5000].astype(np.float32).mean(axis=1) for i in range(0, len(xh), 5000)])
    keep = mean > 0
    X = xh[keep].T.astype(np.float32, order="C")  # samples x genes; avoids an extra full-size copy
    del xh
    return X, genes[keep], meta


def simple_cv(X, y, g, shuffle=False):
    aucs, bals = [], []
    rng = np.random.default_rng(7)
    for r in range(REPS):
        yy = rng.permutation(y) if shuffle else y
        p = np.zeros(len(y))
        for tr, te in splits(yy, g, r):
            p[te] = model().fit(X[tr], yy[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(yy, p))
        bals.append(balanced_accuracy_score(yy, (p >= 0.5).astype(int)))
    return aucs, bals


def main():
    t0 = time.time()
    X, genes, meta = load()
    grp = meta["group"].values
    pat = meta["patient"].values
    n = {k: int((grp == k).sum()) for k in ("tcga_tumor", "tcga_normal", "gtex")}
    print("samples", n, "genes after expression filter", X.shape[1], flush=True)
    res = {}

    # E1: source check (TCGA adjacent-normal = 1, GTEx healthy = 0)
    s = np.isin(grp, ["tcga_normal", "gtex"])
    y1 = (grp[s] == "tcga_normal").astype(int)
    res["E1"] = simple_cv(X[s], y1, pat[s])
    print("E1", fmt(res["E1"][0]), flush=True)
    m1 = model().fit(X[s], y1)
    idx = m1.named_steps["topvar"].idx_
    coef = m1.named_steps["logisticregression"].coef_[0]
    sym = pd.read_csv(PROBEMAP, sep="\t").set_index("id")["gene"]
    order = np.argsort(-np.abs(coef))[:15]
    top_e1 = [(sym.get(genes[idx[j]], genes[idx[j]]), coef[j]) for j in order]

    # E2: naive tumor vs GTEx, plus shuffled-label control
    s = np.isin(grp, ["tcga_tumor", "gtex"])
    y2 = (grp[s] == "tcga_tumor").astype(int)
    res["E2"] = simple_cv(X[s], y2, pat[s])
    res["E2_shuffled"] = simple_cv(X[s], y2, pat[s], shuffle=True)
    print("E2", fmt(res["E2"][0]), "shuffled", fmt(res["E2_shuffled"][0]), flush=True)

    # E3: TCGA-only model (tumor vs adjacent normal) applied to unseen GTEx healthy
    t = np.isin(grp, ["tcga_tumor", "tcga_normal"])
    Xt, yt, gt = X[t], (grp[t] == "tcga_tumor").astype(int), pat[t]
    Xg = X[grp == "gtex"]
    e3 = {k: [] for k in ("auc_int", "bal_int", "gtex_called_cancer", "normal_called_cancer",
                          "auc_tumor_vs_gtex", "auc_normal_vs_gtex", "gtex_mean_p", "normal_mean_p")}
    for r in range(REPS):
        p = np.zeros(len(yt))
        pg = []
        for tr, te in splits(yt, gt, r):
            m = model().fit(Xt[tr], yt[tr])
            p[te] = m.predict_proba(Xt[te])[:, 1]
            pg.append(m.predict_proba(Xg)[:, 1])
        pg = np.mean(pg, axis=0)
        pt, pn = p[yt == 1], p[yt == 0]
        e3["auc_int"].append(roc_auc_score(yt, p))
        e3["bal_int"].append(balanced_accuracy_score(yt, (p >= 0.5).astype(int)))
        e3["gtex_called_cancer"].append(float((pg >= 0.5).mean()))
        e3["normal_called_cancer"].append(float((pn >= 0.5).mean()))
        e3["auc_tumor_vs_gtex"].append(roc_auc_score(np.r_[np.ones(len(pt)), np.zeros(len(pg))], np.r_[pt, pg]))
        e3["auc_normal_vs_gtex"].append(roc_auc_score(np.r_[np.ones(len(pn)), np.zeros(len(pg))], np.r_[pn, pg]))
        e3["gtex_mean_p"].append(float(pg.mean()))
        e3["normal_mean_p"].append(float(pn.mean()))
    print("E3 gtex called cancer", fmt(e3["gtex_called_cancer"]), flush=True)
    del Xt, Xg  # free memory before E4

    # E4: naive model (tumor vs GTEx) applied to adjacent-normal samples of held-out patients
    s = np.isin(grp, ["tcga_tumor", "gtex"])
    Xs, ys, gs = X[s], (grp[s] == "tcga_tumor").astype(int), pat[s]
    nidx = np.where(grp == "tcga_normal")[0]
    Xn, gn = X[nidx], pat[nidx]
    e4 = {k: [] for k in ("auc_int", "normal_called_cancer", "auc_tumor_vs_normal", "normal_mean_p")}
    for r in range(REPS):
        p = np.zeros(len(ys))
        acc, cnt = np.zeros(len(nidx)), np.zeros(len(nidx))
        for tr, te in splits(ys, gs, r):
            m = model().fit(Xs[tr], ys[tr])
            p[te] = m.predict_proba(Xs[te])[:, 1]
            unseen = ~np.isin(gn, gs[tr])  # never score a normal whose patient's tumor was trained on
            if unseen.any():
                acc[unseen] += m.predict_proba(Xn[unseen])[:, 1]
                cnt[unseen] += 1
        pn = acc / np.maximum(cnt, 1)
        pt = p[ys == 1]
        e4["auc_int"].append(roc_auc_score(ys, p))
        e4["normal_called_cancer"].append(float((pn >= 0.5).mean()))
        e4["auc_tumor_vs_normal"].append(roc_auc_score(np.r_[np.ones(len(pt)), np.zeros(len(pn))], np.r_[pt, pn]))
        e4["normal_mean_p"].append(float(pn.mean()))
    print("E4 TCGA normals called cancer", fmt(e4["normal_called_cancer"]), flush=True)

    lines = [
        "# Cancer vs healthy breast tissue: TCGA tumors + GTEx healthy donors (gene expression)",
        "",
        "Data: UCSC Xena Toil hub (TCGA and GTEx processed by the same pipeline), log2(TPM+0.001), "
        "female samples only (GTEx breast is 99 male / 80 female; TCGA-BRCA is ~99% female).",
        f"Samples: TCGA tumor {n['tcga_tumor']}, TCGA adjacent-normal {n['tcga_normal']}, GTEx healthy {n['gtex']}. "
        f"Genes: {X.shape[1]} expressed (mean TPM > ~1, label-free), top-{K} by variance chosen inside each training fold.",
        f"Model: logistic regression; patient/donor-grouped stratified {FOLDS}-fold CV x {REPS} repeats; mean ± sd over repeats.",
        "",
        "| Exp | Question | Result |",
        "|---|---|---|",
        f"| E1 | Can a model tell TCGA adjacent-normal from GTEx healthy? (both non-cancer) | AUC {fmt(res['E1'][0])}, bal-acc {fmt(res['E1'][1])} |",
        f"| E2 | Naive idea: TCGA tumor vs GTEx healthy | AUC {fmt(res['E2'][0])}, bal-acc {fmt(res['E2'][1])} |",
        f"| E2 control | Same with shuffled labels (should be ~0.5) | AUC {fmt(res['E2_shuffled'][0])} |",
        f"| E3 | TCGA-only model (tumor vs adjacent-normal), internal | AUC {fmt(e3['auc_int'])}, bal-acc {fmt(e3['bal_int'])} |",
        f"| E3 | ... applied to unseen GTEx healthy: share called cancer | {fmt(e3['gtex_called_cancer'])} (mean p {fmt(e3['gtex_mean_p'])}) |",
        f"| E3 | ... TCGA adjacent-normal (held out) called cancer | {fmt(e3['normal_called_cancer'])} (mean p {fmt(e3['normal_mean_p'])}) |",
        f"| E3 | ... separates held-out tumors from GTEx healthy | AUC {fmt(e3['auc_tumor_vs_gtex'])} |",
        f"| E3 | ... scores adjacent-normal higher than GTEx healthy | AUC {fmt(e3['auc_normal_vs_gtex'])} (0.5 = same) |",
        f"| E4 | Naive model (tumor vs GTEx), internal | AUC {fmt(e4['auc_int'])} |",
        f"| E4 | ... applied to held-out TCGA adjacent-normal: share called cancer | {fmt(e4['normal_called_cancer'])} (mean p {fmt(e4['normal_mean_p'])}) |",
        f"| E4 | ... separates tumors from TCGA adjacent-normal | AUC {fmt(e4['auc_tumor_vs_normal'])} |",
        "",
        "Top genes separating TCGA adjacent-normal from GTEx healthy (E1 model on all samples; + = higher in TCGA adjacent-normal):",
        ", ".join(f"{g} ({'+' if c > 0 else '-'})" for g, c in top_e1),
        "",
        "Caveats: GTEx tissue is post-mortem and TCGA surgical; TCGA 'normal' is adjacent tissue from cancer patients; "
        "only 80 female GTEx donors; age not matched (not in the Toil phenotype); expression only (no GTEx breast slides "
        "flagged as available); one data source per class in E2/E4. Research baseline, not clinical validation.",
        f"Runtime {time.time() - t0:.0f}s. Script: scripts/healthy_vs_cancer.py",
    ]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
