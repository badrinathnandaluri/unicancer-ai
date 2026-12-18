"""Blood expert: breast cancer vs non-cancer from serum microRNA (GEO GSE73002, Toray 3D-Gene, NCC Japan).

Person-level question: does this person's serum look like a breast cancer patient's?
Groups in GSE73002 (from GEO characteristics): breast cancer 1280, non-cancer 2686, benign breast disease 54,
prostate disease 93. Title prefixes TR_/TS_ are the authors' training/test sets.

Experiments (all on people never used to fit the model that scores them):
  E1  breast cancer vs non-cancer, stratified 5-fold x3 CV: L2 LR, L1 LR, LightGBM, shuffled-label control
  E2  authors' split: fit on TR (BC 74 + NC 1343), test on TS (BC 1206 + NC 1343)
  E3  confound probes: score benign-breast-disease (hospital, non-cancer) and prostate-disease sera with the BC-vs-NC
      model; cancer vs benign-breast CV; 'site' classifier hospital-non-cancer (benign+prostate) vs NC
  E4  hemolysis / RBC miRNAs (miR-451a, miR-16-5p, miR-486-5p, miR-92a-3p) among the top features
  E5  explanation: coefficients stable across folds, LightGBM SHAP top features
Outputs results_blood.md and H:/unicancer-data/processed/gse73002_mirna.npz (cache).
"""
import gzip
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = "H:/unicancer-data"
SRC = f"{ROOT}/gse73002"
CACHE = f"{ROOT}/processed/gse73002_mirna.npz"
OUT = "D:/git practice/unicancer-ai/results_blood.md"
RBC = ["hsa-miR-451a", "hsa-miR-16-5p", "hsa-miR-486-5p", "hsa-miR-92a-3p", "hsa-miR-144-3p"]
T0 = time.time()


def load():
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=False)
        return d["X"], d["mimat"], d["names"], d["gsm"], d["group"], d["split"]
    rows = {}
    with gzip.open(f"{SRC}/GSE73002_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith(("!Sample_title", "!Sample_geo_accession", "!Sample_characteristics_ch1")):
                k, *v = line.rstrip("\n").split("\t")
                rows.setdefault(k, []).append([x.strip('"') for x in v])
        cols = [c.strip('"') for c in next(fh).rstrip("\n").split("\t")]
        mimat, vals = [], []
        for line in fh:
            if line.startswith("!series_matrix_table_end"):
                break
            p = line.rstrip("\n").split("\t")
            mimat.append(p[0].strip('"'))
            vals.append([float(x) if x.strip('"') not in ("", "null") else np.nan for x in p[1:]])
    X = np.array(vals, dtype=np.float32).T  # samples x miRNAs
    gsm = np.array(cols[1:])
    assert list(gsm) == rows["!Sample_geo_accession"][0]
    diag = [c.replace("diagnosis: ", "") for c in rows["!Sample_characteristics_ch1"][0]]
    gmap = {"breast cancer": "BC", "non-cancer": "NC", "benign breast disease": "BBD", "prostate disease": "PD"}
    group = np.array([gmap[d] for d in diag])
    split = np.array([t.split(":")[0].split("_")[0] for t in rows["!Sample_title"][0]])  # TR / TS
    name = {}
    with open(f"{SRC}/GPL18941_table.txt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[0].startswith("MIMAT"):
                name[p[0]] = p[2]
    names = np.array([name.get(m, m) for m in mimat])
    # missing values: replace with the sample's minimum (= the 'undetected' floor used by the submitters)
    rowmin = np.nanmin(X, axis=1, keepdims=True)
    X = np.where(np.isnan(X), rowmin, X).astype(np.float32)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, X=X, mimat=np.array(mimat), names=names, gsm=gsm, group=group, split=split)
    return X, np.array(mimat), names, gsm, group, split


def lr_l2():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=3000))


def lr_l1():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=20.0, l1_ratio=1.0, solver="liblinear",
                                                              class_weight="balanced", max_iter=3000))


def lgbm():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.3, class_weight="balanced", n_jobs=2, verbose=-1)


def sens_at_spec(y, p, spec=0.95):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def cv_eval(make, X, y, reps=3, seed0=100, keep=False):
    aucs, bals, s95 = [], [], []
    oof_all = []
    coefs = []
    for r in range(reps):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed0 + r).split(X, y):
            m = make().fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
            if keep and hasattr(m, "steps"):
                coefs.append(m.steps[-1][1].coef_[0].copy())
        aucs.append(roc_auc_score(y, oof)); bals.append(balanced_accuracy_score(y, oof >= 0.5)); s95.append(sens_at_spec(y, oof))
        oof_all.append(oof)
    return {"auc": (np.mean(aucs), np.std(aucs)), "bal": (np.mean(bals), np.std(bals)), "s95": (np.mean(s95), np.std(s95)),
            "oof": np.mean(oof_all, axis=0), "coefs": np.array(coefs) if coefs else None}


def f(ms):
    return f"{ms[0]:.3f} ± {ms[1]:.3f}"


def main():
    X, mimat, names, gsm, group, split = load()
    log = []
    P = lambda *a: (print(*a, flush=True), log.append(" ".join(str(x) for x in a)))  # noqa: E731
    floor = X.min(axis=1, keepdims=True)
    detected = (X > floor + 0.05).mean(axis=0)
    keep = detected >= 0.5
    P(f"samples {X.shape[0]}, miRNAs {X.shape[1]}, detected in >=50% of sera: {keep.sum()}")
    P("groups:", dict(zip(*np.unique(group, return_counts=True))), "split x group:",
      pd.crosstab(split, group).to_dict())
    Xk = X[:, keep]
    nk = names[keep]

    lines = ["# Blood expert: breast cancer vs non-cancer from serum microRNA (GSE73002)", "",
             "Data: GEO GSE73002 (National Cancer Center Japan, Toray 3D-Gene arrays, log2 quantile-normalised by the submitters). "
             f"{X.shape[0]} sera, {X.shape[1]} miRNAs; {keep.sum()} detected in at least 50% of sera are used. Unit = one serum = one person. "
             "Groups: breast cancer (BC) 1280, non-cancer (NC) 2686, benign breast disease (BBD) 54, prostate disease (PD) 93. "
             "No age or sex is given in GEO.", ""]

    # ---------- E0 batch diagnostics
    from sklearn.decomposition import PCA
    m0 = np.isin(group, ["BC", "NC"]); y0 = (group[m0] == "BC").astype(int)
    single = np.array([roc_auc_score(y0, Xk[m0][:, j]) for j in range(Xk.shape[1])])
    single = np.maximum(single, 1 - single)
    Z = StandardScaler().fit_transform(Xk)
    pcs = PCA(5, random_state=0).fit(Z)
    S = pcs.transform(Z)
    pc_auc = [max(roc_auc_score(y0, S[m0, k]), 1 - roc_auc_score(y0, S[m0, k])) for k in range(5)]
    within = {}
    for g in ["BC", "NC"]:
        mg = group == g
        if len(np.unique(split[mg])) == 2:
            within[g] = cv_eval(lr_l2, Xk[mg], (split[mg] == "TS").astype(int), reps=1)["auc"][0]
    P("E0 single-miRNA AUC>=0.95:", int((single >= 0.95).sum()), ">=0.90:", int((single >= 0.90).sum()),
      "| PC1-5 AUC:", [round(a, 3) for a in pc_auc], "| var expl:", pcs.explained_variance_ratio_.round(3).tolist(),
      "| TR vs TS within group AUC:", {k: round(v, 3) for k, v in within.items()})
    lines += ["## E0. Batch diagnostics (before any model)", "",
              f"- Single miRNAs that alone separate BC from NC with AUC ≥ 0.95: **{int((single >= 0.95).sum())}** of {Xk.shape[1]} (≥ 0.90: {int((single >= 0.90).sum())}). Best single miRNA: {nk[np.argmax(single)]} AUC {single.max():.3f}.",
              f"- Unsupervised PCA (all sera): AUC of PC1..PC5 for BC vs NC = {', '.join(f'{a:.3f}' for a in pc_auc)} (variance explained {', '.join(f'{v:.3f}' for v in pcs.explained_variance_ratio_)}).",
              f"- Authors' TR vs TS sets told apart *within the same diagnosis* (L2 LR, 5-fold): " + ", ".join(f"{k} AUC {v:.3f}" for k, v in within.items()) + ". High values mean the two sets were measured as separate batches.",
              ""]

    # ---------- E1
    m = np.isin(group, ["BC", "NC"])
    Xm, ym = Xk[m], (group[m] == "BC").astype(int)
    res = {}
    for nm, mk in [("L2 logistic regression", lr_l2), ("L1 logistic regression (sparse)", lr_l1), ("LightGBM", lgbm)]:
        t = time.time(); res[nm] = cv_eval(mk, Xm, ym, keep=(nm.startswith("L2")))
        P(nm, "AUC", f(res[nm]["auc"]), "bal", f(res[nm]["bal"]), "sens@95spec", f(res[nm]["s95"]), f"{time.time()-t:.0f}s")
    rng = np.random.default_rng(0)
    sh = cv_eval(lr_l2, Xm, rng.permutation(ym), reps=1)
    P("shuffled labels AUC", f(sh["auc"]))
    lines += ["## E1. Breast cancer vs non-cancer, stratified 5-fold CV x3 (3966 sera)", "",
              "| Model | AUC | Balanced accuracy (p ≥ 0.5) | Sensitivity at 95% specificity |", "|---|---|---|---|"]
    for nm, r in res.items():
        lines.append(f"| {nm} | {f(r['auc'])} | {f(r['bal'])} | {f(r['s95'])} |")
    lines += [f"| Control: L2 LR on shuffled labels | {f(sh['auc'])} | {f(sh['bal'])} | {f(sh['s95'])} |", ""]

    # ---------- E2 authors' split
    tr = m & (split == "TR"); te = m & (split == "TS")
    mdl = lr_l2().fit(Xk[tr], (group[tr] == "BC").astype(int))
    pt = mdl.predict_proba(Xk[te])[:, 1]; yt = (group[te] == "BC").astype(int)
    e2 = (roc_auc_score(yt, pt), balanced_accuracy_score(yt, pt >= 0.5), sens_at_spec(yt, pt))
    P("E2 authors split: AUC %.3f bal %.3f sens@95 %.3f" % e2)
    lines += ["## E2. Authors' own split (fit on TR, test on TS)", "",
              f"Train: BC {int((group[tr]=='BC').sum())}, NC {int((group[tr]=='NC').sum())}. "
              f"Test: BC {int(yt.sum())}, NC {int((1-yt).sum())}. L2 LR: AUC {e2[0]:.3f}, balanced accuracy {e2[1]:.3f}, "
              f"sensitivity at 95% specificity {e2[2]:.3f}.", ""]

    # ---------- E3 confound probes
    full = lr_l2().fit(Xm, ym)
    probe = {}
    for g in ["BBD", "PD"]:
        pg = full.predict_proba(Xk[group == g])[:, 1]
        probe[g] = (pg >= 0.5).mean(), np.median(pg)
    oof_nc = res["L2 logistic regression"]["oof"][ym == 0]
    oof_bc = res["L2 logistic regression"]["oof"][ym == 1]
    P("E3 probes called cancer:", {k: f"{v[0]:.3f} (median p {v[1]:.3f})" for k, v in probe.items()},
      "NC held-out", f"{(oof_nc>=.5).mean():.3f}")
    # cancer vs benign breast disease (both hospital patients)
    mb = np.isin(group, ["BC", "BBD"])
    bb = cv_eval(lr_l2, Xk[mb], (group[mb] == "BC").astype(int))
    # same with model trained on BC vs NC only, scored on held-out BC (oof) vs BBD
    auc_bc_bbd_transfer = roc_auc_score(np.r_[np.ones(len(oof_bc)), np.zeros((group == "BBD").sum())],
                                        np.r_[oof_bc, full.predict_proba(Xk[group == "BBD"])[:, 1]])
    # site classifier: hospital non-cancer (BBD+PD) vs NC
    ms = np.isin(group, ["BBD", "PD", "NC"])
    site = cv_eval(lr_l2, Xk[ms], np.isin(group[ms], ["BBD", "PD"]).astype(int))
    P("E3 BC vs BBD CV AUC", f(bb["auc"]), "| BC(oof) vs BBD with BC-vs-NC model AUC %.3f" % auc_bc_bbd_transfer,
      "| site (BBD+PD vs NC) AUC", f(site["auc"]))
    lines += ["## E3. Confound probes: is it cancer or the collection setting?", "",
              "The non-cancer (NC) sera and the cancer sera may come from different settings (for example, a check-up clinic vs a cancer hospital). "
              "Benign breast disease (BBD) and prostate disease (PD) sera are non-cancer people seen in hospital, so they probe this.", "",
              "| Probe | Result |", "|---|---|",
              f"| Held-out NC called cancer (CV) | {(oof_nc>=.5).mean():.3f} |",
              f"| Held-out BC called cancer (CV) | {(oof_bc>=.5).mean():.3f} |",
              f"| BBD called cancer by the BC-vs-NC model (n={int((group=='BBD').sum())}) | {probe['BBD'][0]:.3f} (median p {probe['BBD'][1]:.3f}) |",
              f"| PD called cancer by the BC-vs-NC model (n={int((group=='PD').sum())}) | {probe['PD'][0]:.3f} (median p {probe['PD'][1]:.3f}) |",
              f"| AUC held-out BC vs BBD, same BC-vs-NC model | {auc_bc_bbd_transfer:.3f} |",
              f"| BC vs BBD trained directly, 5-fold CV x3 | AUC {f(bb['auc'])} |",
              f"| 'Site' classifier: hospital non-cancer (BBD+PD) vs NC, CV | AUC {f(site['auc'])} |", ""]

    # ---------- E4 / E5 explanation
    C = res["L2 logistic regression"]["coefs"]
    cm, cs = C.mean(0), C.std(0)
    order = np.argsort(-np.abs(cm))[:25]
    sign_stable = (np.sign(C[:, order]) == np.sign(cm[order])).all(0)
    top = pd.DataFrame({"miRNA": nk[order], "mean_coef": cm[order].round(3), "sd": cs[order].round(3),
                        "sign_stable_15_folds": sign_stable, "detected_frac": detected[keep][order].round(2)})
    P(top.head(12).to_string())
    # shap for lightgbm on full data (top 15)
    shap_lines = []
    try:
        import shap
        gb = lgbm().fit(Xm, ym)
        sub = np.random.default_rng(1).choice(len(ym), 600, replace=False)
        sv = shap.TreeExplainer(gb).shap_values(Xm[sub])
        sv = sv[1] if isinstance(sv, list) else sv
        imp = np.abs(sv).mean(0)
        o2 = np.argsort(-imp)[:15]
        shap_lines = [f"{nk[i]} ({imp[i]:.3f})" for i in o2]
        P("SHAP top:", shap_lines)
    except Exception as e:  # pragma: no cover
        P("SHAP failed:", e)
    rbc_rank = {r: int(np.where(np.argsort(-np.abs(cm)) == np.where(nk == r)[0][0])[0][0]) + 1
                for r in RBC if r in nk}
    P("RBC miRNA rank by |coef|:", rbc_rank)
    # correlation of the model's score with the hemolysis index (miR-451a minus miR-23a-3p, a common ratio)
    hemo = None
    if "hsa-miR-451a" in names and "hsa-miR-23a-3p" in names:
        hemo = X[:, names == "hsa-miR-451a"][:, 0] - X[:, names == "hsa-miR-23a-3p"][:, 0]
        oof = res["L2 logistic regression"]["oof"]
        hm = hemo[m]
        P("hemolysis index mean BC %.2f NC %.2f; corr(score, index) %.3f; AUC of index alone %.3f" % (
            hm[ym == 1].mean(), hm[ym == 0].mean(), np.corrcoef(oof, hm)[0, 1], roc_auc_score(ym, hm)))
    lines += ["## E4. Hemolysis check", ""]
    lines.append("Rank of red-blood-cell miRNAs among all features by |mean L2 coefficient|: " +
                 ", ".join(f"{k} #{v}" for k, v in rbc_rank.items()) + ".")
    if hemo is not None:
        lines.append(f"Hemolysis index (miR-451a minus miR-23a-3p, log2): mean BC {hm[ym==1].mean():.2f}, NC {hm[ym==0].mean():.2f}; "
                     f"AUC of the index alone for BC vs NC {roc_auc_score(ym, hm):.3f}; correlation with the model's held-out score "
                     f"{np.corrcoef(oof, hm)[0,1]:.3f}.")
    lines += ["", "## E5. What the model uses", "", "Top 25 miRNAs by mean L2-LR coefficient across the 15 CV fits "
              "(positive = higher in breast cancer sera):", "", top.to_markdown(index=False), ""]
    if shap_lines:
        lines += ["LightGBM mean |SHAP| top 15 (600 random sera): " + ", ".join(shap_lines) + ".", ""]
    lines += ["## Caveats", "",
              "- One country, one array platform, one lab (Toray / NCC). There is no external cohort yet.",
              "- GEO gives no age or sex. If the non-cancer group includes men or a different age mix, the model could partly learn that instead of cancer.",
              "- The cancer and control sera may differ in collection site and storage time; E3 tests this only partly (BBD n=54, PD n=93).",
              "- Research baseline, not clinical validation.", "",
              f"Runtime {time.time()-T0:.0f} s. Script: scripts/blood_mirna.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    np.save(f"{ROOT}/processed/gse73002_oof_l2.npy", res["L2 logistic regression"]["oof"])
    P("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
