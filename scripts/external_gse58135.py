"""External test of the TCGA-trained cancer-vs-normal-tissue model on an independent cohort (GEO GSE58135).

GSE58135 (one lab, Illumina RNA-seq, NCBI-processed TPM): 42 ER+ and 42 TNBC primary tumors, 51 uninvolved
breast tissue samples adjacent to tumors, 5 reduction-mammoplasty samples from women with no known cancer
(28 cell lines are excluded). The model is trained ONLY on TCGA (tumor vs adjacent normal, Toil pipeline) and is
never fitted on GSE58135: different lab, different pipeline (NCBI vs Toil), so this tests transfer.

Harmonisation (label-free): protein-coding genes with a 1:1 NCBI GeneID <-> Ensembl mapping present in both;
TPM re-normalised within this common gene set for every sample (both datasets); log2(TPM+0.001) as in Toil.
Scoring variants: A = TCGA scaling (no adaptation); B = GSE58135 standardised on its own (label-free).
AUC (ranking) is the main external metric; calls at p >= 0.5 depend on calibration across labs.
Research baseline only, not clinical validation.
"""
import gzip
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
GSE = f"{ROOT}/gse58135"
OUT = "D:/git practice/unicancer-ai/results_external_gse58135.md"
REPS, FOLDS, K = 3, 5, 5000
GROUPS = {
    "ER+ Breast Cancer Primary Tumor": "tumor_er",
    "Triple Negative Breast Cancer Primary Tumor": "tumor_tnbc",
    "Uninvolved Breast Tissue Adjacent to ER+ Primary Tumor": "adjacent_er",
    "Uninvolved Breast Tissue Adjacent to TNBC Primary Tumor": "adjacent_tnbc",
    "Reduction Mammoplasty - No known cancer": "healthy_mammoplasty",
}


class TopVar(BaseEstimator, TransformerMixin):
    """Keep the k most variable genes, chosen on the training data only."""

    def __init__(self, k=K):
        self.k = k

    def fit(self, X, y=None):
        self.idx_ = np.argsort(X.var(axis=0))[::-1][: self.k]
        return self

    def transform(self, X):
        return X[:, self.idx_]


def model():
    # alpha = 1/C (sklearn >= 1.10); same settings as healthy_vs_cancer.py
    return make_pipeline(
        TopVar(), StandardScaler(), LogisticRegression(alpha=20.0, class_weight="balanced", max_iter=5000)
    )


def fmt(vals):
    a = np.asarray(vals, dtype=float)
    return f"{a.mean():.3f} ± {a.std():.3f}"


def renorm_log(tpm):
    """samples x genes TPM -> re-normalise each sample to 1e6 within these genes -> log2(TPM+0.001)."""
    tpm = np.clip(tpm, 0, None)
    tpm = tpm / tpm.sum(axis=1, keepdims=True) * 1e6
    return np.log2(tpm + 0.001).astype(np.float32)


def gse_groups():
    with gzip.open(f"{GSE}/GSE58135_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        rows = {}
        for line in fh:
            if line.startswith("!Sample_geo_accession") or line.startswith("!Sample_source_name_ch1"):
                key, *vals = line.rstrip("\n").split("\t")
                rows[key] = [v.strip('"') for v in vals]
    return dict(zip(rows["!Sample_geo_accession"], rows["!Sample_source_name_ch1"]))


def main():
    t0 = time.time()
    # --- gene mapping: protein-coding, 1:1 NCBI GeneID <-> Ensembl
    gi = pd.read_csv(f"{GSE}/Homo_sapiens.gene_info.gz", sep="\t",
                     usecols=["GeneID", "Symbol", "dbXrefs", "type_of_gene"])
    gi = gi[gi["type_of_gene"] == "protein-coding"].copy()
    gi["ens"] = gi["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)", expand=False)
    gi = gi.dropna(subset=["ens"])
    gi = gi[~gi["ens"].duplicated(keep=False) & ~gi["GeneID"].duplicated(keep=False)]

    # --- Toil (TCGA + GTEx), genes x samples float16, values log2(TPM+0.001)
    d = np.load(f"{ROOT}/processed/toil_breast_log2tpm.npz", allow_pickle=False)
    toil_ids = pd.Series(np.arange(len(d["genes"])), index=[g.split(".")[0] for g in d["genes"]])
    toil_ids = toil_ids[~toil_ids.index.duplicated(keep="first")]
    meta = pd.read_csv(f"{ROOT}/processed/toil_breast_samples.csv")

    # --- GSE58135 TPM (genes x samples) and sample groups
    tpm = pd.read_csv(f"{GSE}/GSE58135_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz", sep="\t", index_col=0)
    src = gse_groups()
    gsm = [s for s in tpm.columns if src.get(s) in GROUPS]
    ggrp = np.array([GROUPS[src[s]] for s in gsm])

    common = gi[gi["ens"].isin(toil_ids.index) & gi["GeneID"].isin(tpm.index)]
    print(f"common protein-coding genes: {len(common)}; GSE58135 tissue samples: {len(gsm)} "
          f"{pd.Series(ggrp).value_counts().to_dict()}", flush=True)

    xh = d["X"]
    toil_lin = 2.0 ** xh[toil_ids[common["ens"]].values].astype(np.float32).T - 0.001  # samples x genes
    del xh
    Xtoil = renorm_log(toil_lin)
    del toil_lin
    Xgse = renorm_log(tpm.loc[common["GeneID"].values, gsm].to_numpy(dtype=np.float32).T)
    symbols = common["Symbol"].to_numpy()

    grp = meta["group"].values
    t = np.isin(grp, ["tcga_tumor", "tcga_normal"])
    Xt, yt, gt = Xtoil[t], (grp[t] == "tcga_tumor").astype(int), meta["patient"].values[t]
    Xg = Xtoil[grp == "gtex"]
    # label-free expression filter on TCGA training data only
    expressed = Xt.mean(axis=0) > 0
    Xt, Xg, Xgse, symbols = Xt[:, expressed], Xg[:, expressed], Xgse[:, expressed], symbols[expressed]
    print(f"expressed genes used: {Xt.shape[1]}", flush=True)

    # --- internal TCGA check with this gene set (patient-grouped CV)
    auc_int, bal_int = [], []
    for r in range(REPS):
        p = np.zeros(len(yt))
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=100 + r)
        for tr, te in cv.split(Xt, yt, gt):
            p[te] = model().fit(Xt[tr], yt[tr]).predict_proba(Xt[te])[:, 1]
        auc_int.append(roc_auc_score(yt, p))
        bal_int.append(balanced_accuracy_score(yt, (p >= 0.5).astype(int)))
    print("internal TCGA AUC", fmt(auc_int), flush=True)

    # --- final model on all TCGA; score GTEx and GSE58135 (never fitted on either)
    m = model().fit(Xt, yt)
    idx = m.named_steps["topvar"].idx_
    lr = m.named_steps["logisticregression"]
    gtex_p = m.predict_proba(Xg)[:, 1]
    pA = m.predict_proba(Xgse)[:, 1]
    Zb = Xgse[:, idx]
    Zb = (Zb - Zb.mean(axis=0)) / (Zb.std(axis=0) + 1e-6)  # label-free, GSE58135 on its own
    pB = 1.0 / (1.0 + np.exp(-(Zb @ lr.coef_[0] + lr.intercept_[0])))

    is_tumor = np.isin(ggrp, ["tumor_er", "tumor_tnbc"])
    is_adj = np.isin(ggrp, ["adjacent_er", "adjacent_tnbc"])
    is_h = ggrp == "healthy_mammoplasty"

    def summarize(p):
        out = {
            "AUC tumor vs adjacent-uninvolved": roc_auc_score(np.r_[np.ones(is_tumor.sum()), np.zeros(is_adj.sum())],
                                                              np.r_[p[is_tumor], p[is_adj]]),
            "AUC tumor vs reduction-mammoplasty (healthy)": roc_auc_score(
                np.r_[np.ones(is_tumor.sum()), np.zeros(is_h.sum())], np.r_[p[is_tumor], p[is_h]]),
            "AUC tumor vs all non-tumor": roc_auc_score(is_tumor.astype(int), p),
        }
        calls = {g: float((p[ggrp == g] >= 0.5).mean()) for g in GROUPS.values()}
        return out, calls

    sA, cA = summarize(pA)
    sB, cB = summarize(pB)
    coef = lr.coef_[0]
    order = np.argsort(-np.abs(coef))[:20]
    top = [f"{symbols[idx[j]]} ({'+' if coef[j] > 0 else '-'})" for j in order]

    n = pd.Series(ggrp).value_counts().to_dict()
    lines = [
        "# External test: TCGA-trained cancer-vs-normal-tissue model on GEO GSE58135",
        "",
        "Train: TCGA-BRCA only (Toil), tumor vs adjacent normal, female; never fitted on GSE58135 or GTEx.",
        f"Test cohort GSE58135 (one lab, NCBI-processed RNA-seq TPM): {n}. Cell lines excluded.",
        f"Genes: {Xt.shape[1]} protein-coding genes (1:1 NCBI-Ensembl mapping, expressed in TCGA); TPM re-normalised "
        f"within these genes for every sample; top-{K} variable genes (TCGA) -> scaling -> logistic regression.",
        "",
        f"Internal TCGA check with this gene set (patient-grouped {FOLDS}-fold CV x {REPS}): AUC {fmt(auc_int)}, "
        f"bal-acc {fmt(bal_int)}.",
        f"GTEx healthy (80 women, never seen) called cancer: {(gtex_p >= 0.5).mean():.3f} (mean p {gtex_p.mean():.3f}).",
        "",
        "| Metric on GSE58135 | A: TCGA scaling | B: GSE58135 standardised on its own |",
        "|---|---|---|",
    ]
    for k in sA:
        lines.append(f"| {k} | {sA[k]:.3f} | {sB[k]:.3f} |")
    for g in GROUPS.values():
        lines.append(f"| share called cancer: {g} (n={n.get(g, 0)}) | {cA[g]:.3f} | {cB[g]:.3f} |")
    lines += [
        "",
        "Reduction-mammoplasty samples (healthy), p(cancer) A / B: "
        + ", ".join(f"{a:.3f} / {b:.3f}" for a, b in zip(pA[is_h], pB[is_h])),
        "",
        "Top model genes (+ = pushes toward tumor, - = toward normal tissue): " + ", ".join(top),
        "",
        "Caveats: different lab and pipeline; only 5 healthy (reduction-mammoplasty) samples; adjacent tissue is from "
        "cancer patients; variant B depends on the cohort's tumor/normal mix; expression only. "
        "Research baseline, not clinical validation.",
        f"Runtime {time.time() - t0:.0f}s. Script: scripts/external_gse58135.py",
    ]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
