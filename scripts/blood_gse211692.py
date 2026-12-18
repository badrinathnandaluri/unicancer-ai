"""Blood expert, second attempt: serum miRNA in GSE211692 (NCC Japan, 3D-Gene GPL21263, 16,190 sera), women only.

GSE73002 showed that breast cancer vs non-cancer sera separate perfectly because of collection site / batch
(results_blood.md). GSE211692 records sex, age, the scan date (in the raw file name) and, in the sample title
prefix, the *source* of each no-cancer control (NB, XA, XB, M, CHC). It also has 626 hospital patients with benign
disease. Note: 2,871 sample titles also occur in GSE73002, so this is not an independent cohort for those people.

  G0  who is who: women by group, control source, scan year; age by group
  G1  source fingerprint: can a classifier tell each control source from hospital benign-disease patients
      (women)? AUC near 0.5 = collected and measured like hospital patients; near 1 = a different 'site'
  G2  breast cancer vs each control source (women, CV), and cross-source transfer
  G3  breast cancer vs hospital benign disease (women, CV): the fairest cancer vs no-cancer comparison available
  G4  breast cancer vs other cancers in women (is the signal breast-specific or 'any cancer / hospital')
  G5  age alone as a predictor (confound check)
Outputs results_blood_gse211692.md and caches H:/unicancer-data/processed/gse211692_women.npz.
"""
import gzip
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC = "H:/unicancer-data/gse211692"
CACHE = "H:/unicancer-data/processed/gse211692_women.npz"
OUT = "D:/git practice/unicancer-ai/results_blood_gse211692.md"
T0 = time.time()


def meta():
    rows = {}
    with gzip.open(f"{SRC}/GSE211692_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_"):
                k, *v = line.rstrip("\n").split("\t")
                rows.setdefault(k, []).append([x.strip('"') for x in v])
    ch = rows["!Sample_characteristics_ch1"]
    df = pd.DataFrame({
        "gsm": rows["!Sample_geo_accession"][0], "title": rows["!Sample_title"][0],
        "disease": [c.replace("disease state: ", "") for c in ch[0]],
        "sex": [c.replace("Sex: ", "") for c in ch[1]],
        "age": pd.to_numeric([c.replace("age: ", "") for c in ch[2]], errors="coerce"),
        "supp": rows["!Sample_supplementary_file"][0]})
    df["prefix"] = df["title"].str.extract(r"^([A-Za-z_]+)", expand=False)
    df["date"] = df["supp"].str.extract(r"_(20\d{6})_", expand=False)
    df["chip"] = df["supp"].str.extract(r"_([A-Z0-9]{7})_Cell", expand=False)
    df["year"] = df["date"].str[:4]
    return df


def load():
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        return d["X"], d["mirna"], pd.DataFrame(d["meta"].item())
    m = meta()
    women = m[m["sex"] == "Female"].reset_index(drop=True)
    want = set(women["gsm"]) | set(women["title"])
    with gzip.open(f"{SRC}/GSE211692_processed_data_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        cols = [h.strip('"') for h in header]
        print("matrix header sample:", cols[:4], len(cols), flush=True)
        keep_idx = [i for i, c in enumerate(cols) if c in want]
        ids = [cols[i] for i in keep_idx]
        mirna, vals = [], []
        for line in fh:
            p = line.rstrip("\n").split("\t")
            mirna.append(p[0].strip('"'))
            vals.append(np.array([p[i] for i in keep_idx], dtype=np.float32))
    X = np.vstack(vals).T  # samples x miRNA
    key = "gsm" if ids[0].startswith("GSM") else "title"
    women = women.set_index(key).loc[ids].reset_index()
    np.savez_compressed(CACHE, X=X, mirna=np.array(mirna), meta=np.array(women.to_dict("list"), dtype=object))
    return X, np.array(mirna), women


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=3000))


def cv_auc(X, y, reps=3):
    if y.sum() < 10 or (1 - y).sum() < 10:
        return np.nan, np.nan, None
    aucs, oofs = [], []
    for r in range(reps):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(X, y):
            oof[te] = lr().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof)); oofs.append(oof)
    return float(np.mean(aucs)), float(np.std(aucs)), np.mean(oofs, axis=0)


def main():
    X, mirna, md = load()
    P = lambda *a: print(*a, flush=True)  # noqa: E731
    # keep miRNAs detected (> 0.1 floor + margin) in >= 50% of women's sera
    det = (X > np.log2(0.1) + 0.5).mean(0) if X.min() < 0 else (X > X.min() + 0.5).mean(0)
    keep = det >= 0.5
    X = X[:, keep]; mirna = mirna[keep]
    md["grp"] = np.where(md["disease"] == "breast cancer", "BC",
                np.where(md["disease"] == "no cancer", "NC_" + md["prefix"],
                np.where(md["disease"].str.startswith("benign") | md["disease"].str.startswith("extraparenchymal"), "BENIGN", "OTHER_CA")))
    P("women", len(md), "miRNAs kept", keep.sum(), md["grp"].value_counts().to_dict())
    L = ["# Blood expert, second attempt: serum miRNA in GSE211692 (women only)", "",
         f"Data: GEO GSE211692 (NCC Japan, Toray 3D-Gene, GPL21263), {len(md)} women's sera, {keep.sum()} miRNAs detected in ≥ 50%. "
         "2,871 sample titles are shared with GSE73002, so this is a re-analysis with richer metadata, not an independent cohort.", "",
         "## G0. Groups (women)", "", "| Group | n | median age | scan years |", "|---|---|---|---|"]
    for gname, sub in md.groupby("grp"):
        L.append(f"| {gname} | {len(sub)} | {sub['age'].median():.0f} | {', '.join(f'{k}:{v}' for k, v in sub['year'].value_counts().sort_index().items())} |")
    L.append("")
    BEN = md["grp"] == "BENIGN"
    sources = [g for g in sorted(md["grp"].unique()) if g.startswith("NC_") and (md["grp"] == g).sum() >= 30]
    # G1 fingerprint
    L += ["## G1. Does each control source look like hospital patients?", "",
          "AUC of a classifier separating the source from hospital benign-disease patients (women, 5-fold CV x3). "
          "Near 0.5 = indistinguishable (collected like hospital patients); near 1 = a separate collection or batch.", "",
          "| Control source | n | AUC vs hospital benign | AUC vs breast cancer |", "|---|---|---|---|"]
    BC = md["grp"] == "BC"
    g1 = {}
    for s in sources:
        S = md["grp"] == s
        m1 = S | BEN; a1 = cv_auc(X[m1], S[m1].values.astype(int))
        m2 = S | BC; a2 = cv_auc(X[m2], BC[m2].values.astype(int))
        g1[s] = (a1[0], a2[0])
        L.append(f"| {s[3:]} | {int(S.sum())} | {a1[0]:.3f} ± {a1[1]:.3f} | {a2[0]:.3f} ± {a2[1]:.3f} |")
        P("G1", s, int(S.sum()), round(a1[0], 3), round(a2[0], 3))
    L.append("")
    # G3 BC vs hospital benign
    m3 = BC | BEN
    a3 = cv_auc(X[m3], BC[m3].values.astype(int))
    # G4 BC vs other cancers in women
    OC = md["grp"] == "OTHER_CA"
    m4 = BC | OC
    a4 = cv_auc(X[m4], BC[m4].values.astype(int))
    # cancer (any) vs benign, women
    m5 = BC | OC | BEN
    a5 = cv_auc(X[m5], (BC | OC)[m5].values.astype(int))
    # G5 age alone
    age_auc = {s: roc_auc_score(BC[BC | (md['grp'] == s)].values.astype(int), md.loc[BC | (md['grp'] == s), 'age'].fillna(md['age'].median()))
               for s in sources}
    age_ben = roc_auc_score(BC[m3].values.astype(int), md.loc[m3, "age"].fillna(md["age"].median()))
    P("G3 BC vs benign", a3[:2], "G4 BC vs other cancers", a4[:2], "any cancer vs benign", a5[:2], "age", age_ben)
    L += ["## G3-G5. Comparisons within hospital patients", "", "| Comparison (women) | n | AUC (5-fold CV x3) |", "|---|---|---|",
          f"| Breast cancer vs hospital benign disease | {int(BC.sum())} vs {int(BEN.sum())} | {a3[0]:.3f} ± {a3[1]:.3f} |",
          f"| Breast cancer vs other cancers | {int(BC.sum())} vs {int(OC.sum())} | {a4[0]:.3f} ± {a4[1]:.3f} |",
          f"| Any cancer vs hospital benign disease | {int((BC|OC).sum())} vs {int(BEN.sum())} | {a5[0]:.3f} ± {a5[1]:.3f} |",
          f"| Age alone: breast cancer vs hospital benign | | {age_ben:.3f} |", ""]
    L.append("Age alone, breast cancer vs each control source: " + ", ".join(f"{s[3:]} {v:.3f}" for s, v in age_auc.items()) + ".")
    L.append("")
    # G6 scan year as a confound: year alone, and comparisons restricted to one scan year
    yr = md["year"].fillna("NA")
    L += ["## G6. Scan year (array run date) as a confound", "", "| Comparison (women) | Year | n (BC vs other) | AUC within that year | AUC of scan year alone (all years) |", "|---|---|---|---|---|"]
    for nm, OTH in [("Breast cancer vs hospital benign", BEN), ("Breast cancer vs other cancers", OC)]:
        mm = BC | OTH
        yy = BC[mm].values.astype(int)
        yd = pd.get_dummies(yr[mm]).values.astype(float)
        oof = np.zeros(mm.sum())
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(yd, yy):
            oof[b] = LogisticRegression(class_weight="balanced").fit(yd[a], yy[a]).predict_proba(yd[b])[:, 1]
        year_auc = roc_auc_score(yy, oof)
        for y0 in sorted(yr[mm].unique()):
            m0 = mm & (yr == y0)
            nb, no = int((BC & m0).sum()), int((OTH & m0).sum())
            if nb >= 15 and no >= 15:
                a0 = cv_auc(X[m0], BC[m0].values.astype(int))
                L.append(f"| {nm} | {y0} | {nb} vs {no} | {a0[0]:.3f} ± {a0[1]:.3f} | {year_auc:.3f} |")
                P("G6", nm, y0, nb, no, round(a0[0], 3), "year-only", round(year_auc, 3))
            else:
                L.append(f"| {nm} | {y0} | {nb} vs {no} | too few | {year_auc:.3f} |")
    L.append("")
    # benign composition
    L.append("Hospital benign-disease women by type: " + ", ".join(f"{k} {v}" for k, v in md.loc[BEN, 'disease'].value_counts().items()) + ".")
    L += ["", f"Runtime {time.time()-T0:.0f} s. Script: scripts/blood_gse211692.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    np.save("H:/unicancer-data/processed/gse211692_bc_vs_benign_oof.npy", a3[2])
    P("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
