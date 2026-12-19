"""Imaging expert: breast ultrasound, cancer (malignant) vs no cancer (benign or normal).

Train: BUSI (Cairo, GE scanners; 780 images, 133 normal / 437 benign / 210 malignant, no patient ids).
External tests (different country/hospital/scanners, never trained on): BrEaST-Lesions_USG (Poland), BUS-BRA (Brazil).
Features: frozen ResNet50 (ImageNet) pooled features from scripts/us_extract.py; head: standardise + L2 logistic regression.

  U0  near-duplicate clusters in BUSI (perceptual hash Hamming <= 6, or feature cosine >= 0.98) -> grouping unit
  U1  BUSI CV, 5-fold x3, grouped by duplicate cluster (vs naive ungrouped CV, to show the leak)
  U2  external tests: train on all BUSI, score BrEaST and BUS-BRA (malignant vs benign; BrEaST normals reported)
  U3  explanation check: class activation map (exact for pool->linear) on held-out BUSI lesion images; does the
      CAM peak fall inside the radiologist's lesion mask (pointing game), vs a random-point baseline = mask area
Outputs results_ultrasound.md and app/models/ultrasound_v1.joblib.
"""
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

U = "H:/unicancer-data/ultrasound"
OUT = "D:/git practice/unicancer-ai/results_ultrasound.md"
MODEL = "D:/git practice/unicancer-ai/app/models/ultrasound_v1.joblib"
ALPHAS = [1.0, 10.0, 100.0, 1000.0]
T0 = time.time()


def head(alpha):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=5000))


def clusters(ph, F, ham=6, cos=0.98):
    n = len(ph)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    x = ph.astype(np.uint64)
    pairs = 0
    Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
    S = Fn @ Fn.T
    for i in range(n):
        h = np.array([bin(int(v)).count("1") for v in (x[i] ^ x[i + 1:])]) if i + 1 < n else np.array([])
        close = np.where((h <= ham) | (S[i, i + 1:] >= cos))[0] + i + 1
        for j in close:
            a, b = find(i), find(j)
            if a != b:
                parent[a] = b
                pairs += 1
    return np.array([find(i) for i in range(n)]), pairs


def cv(X, y, groups, alpha, reps=3, grouped=True):
    aucs, bals, oofs = [], [], []
    for r in range(reps):
        oof = np.zeros(len(y))
        spl = StratifiedGroupKFold(5, shuffle=True, random_state=100 + r).split(X, y, groups) if grouped else \
            StratifiedKFold(5, shuffle=True, random_state=100 + r).split(X, y)
        folds = []
        for tr, te in spl:
            m = head(alpha).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
            folds.append((te, m))
        aucs.append(roc_auc_score(y, oof)); bals.append(balanced_accuracy_score(y, oof >= 0.5)); oofs.append(oof)
    return np.mean(aucs), np.std(aucs), np.mean(bals), np.mean(oofs, axis=0), folds


def boot_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


def load(name):
    p = f"{U}/feats_{name}.npz"
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=False)
    return {k: d[k] for k in d.files}


def main():
    lines = ["# Imaging expert: breast ultrasound, cancer vs no cancer", ""]
    P = lambda *a: print(*a, flush=True)  # noqa: E731
    b = load("busi")
    F, lab = b["feats"], b["label"]
    g, npairs = clusters(b["phash"], F)
    sizes = pd.Series(g).value_counts()
    mixed = sum(len(set(lab[g == c])) > 1 for c in sizes.index[sizes > 1])
    in_dup = int((pd.Series(g).map(sizes) > 1).sum())
    P(f"U0 clusters {len(sizes)} for {len(g)} images; {in_dup} images in multi-image clusters; mixed-label clusters {mixed}")
    lines += ["Train data: BUSI (Baheya Hospital, Cairo; GE LOGIQ E9; 780 images: 133 normal, 437 benign, 210 malignant; "
              "no patient ids). Features: frozen ResNet50 (ImageNet, timm resnet50.a1_in1k), 256 px, global-average-pooled; "
              "head: standardise + L2 logistic regression, class-balanced.", "",
              "## U0. Near-duplicates in BUSI", "",
              f"Perceptual hash (Hamming ≤ 6) or feature cosine ≥ 0.98 joins images into clusters: **{len(sizes)} clusters for 780 images**; "
              f"{in_dup} images sit in multi-image clusters; {mixed} clusters mix labels. All CV below keeps a cluster on one side of the split.", ""]

    tasks = {"cancer vs no cancer (malignant vs benign+normal)": (lab == "malignant").astype(int),
             "malignant vs benign (lesions only)": None, "abnormal vs normal": (lab != "normal").astype(int)}
    lines += ["## U1. BUSI cross-validation (5-fold x3)", "", "| Task | Penalty alpha | AUC grouped by duplicate cluster | Balanced acc. grouped | AUC naive (ungrouped) |", "|---|---|---|---|---|"]
    best = {}
    for tname, y in tasks.items():
        if y is None:
            msk = lab != "normal"; Xt, yt, gt = F[msk], (lab[msk] == "malignant").astype(int), g[msk]
        else:
            msk = np.ones(len(lab), bool); Xt, yt, gt = F, y, g
        res = []
        for a in ALPHAS:
            auc, sd, bal, oof, _ = cv(Xt, yt, gt, a)
            nauc = cv(Xt, yt, gt, a, reps=1, grouped=False)[0]
            res.append((auc, a)); lines.append(f"| {tname} | {a:g} | {auc:.3f} ± {sd:.3f} | {bal:.3f} | {nauc:.3f} |")
            P(tname, a, round(auc, 3), round(nauc, 3))
        best[tname] = max(res)[1]
    lines += ["", "The penalty is chosen on grouped CV only (never on the external sets): " +
              ", ".join(f"{k}: alpha={v:g}" for k, v in best.items()) + ".", ""]

    # ---------- U2 external
    a_main = best["cancer vs no cancer (malignant vs benign+normal)"]
    y_main = (lab == "malignant").astype(int)
    final = head(a_main).fit(F, y_main)
    lines += ["## U2. External tests (trained on all BUSI, never fitted on these)", "",
              "| Test set | n images (malignant / benign / normal) | AUC malignant vs rest (95% CI) | Sensitivity (p ≥ 0.5) | Specificity (p ≥ 0.5) |", "|---|---|---|---|---|"]
    ext_scores = {}
    for name, title in [("breast", "BrEaST-Lesions_USG (Poland)"), ("busbra", "BUS-BRA (Brazil)")]:
        d = load(name)
        if d is None:
            lines.append(f"| {title} | not available | | | |"); continue
        p = final.predict_proba(d["feats"])[:, 1]
        yy = (d["label"] == "malignant").astype(int)
        # patient level: mean over a patient's images
        dfp = pd.DataFrame({"g": d["group"], "y": yy, "p": p}).groupby("g").agg(y=("y", "max"), p=("p", "mean"))
        ci = boot_ci(dfp.y.values, dfp.p.values)
        auc = roc_auc_score(dfp.y, dfp.p)
        sens = (dfp.p[dfp.y == 1] >= .5).mean(); spec = (dfp.p[dfp.y == 0] < .5).mean()
        cnt = pd.Series(d["label"]).value_counts()
        lines.append(f"| {title}, per patient (n={len(dfp)}) | {cnt.get('malignant',0)} / {cnt.get('benign',0)} / {cnt.get('normal',0)} | "
                     f"{auc:.3f} ({ci[0]:.3f}-{ci[1]:.3f}) | {sens:.3f} | {spec:.3f} |")
        ext_scores[name] = (dfp.y.values, dfp.p.values)
        P("external", name, round(auc, 3), ci.round(3), "sens", round(sens, 3), "spec", round(spec, 3))
        if "birads" in d:
            order = {"1": 1, "2": 2, "3": 3, "4": 4.5, "4a": 4, "4b": 4.5, "4c": 5, "5": 6, "6": 7}
            br = np.array([order.get(str(v).strip().lower().replace(".0", ""), np.nan) for v in d["birads"]])
            dfr = pd.DataFrame({"g": d["group"], "y": yy, "b": br}).dropna().groupby("g").agg(y=("y", "max"), b=("b", "max"))
            if len(dfr) and dfr.y.nunique() == 2:
                rci = boot_ci(dfr.y.values, dfr.b.values)
                lines.append(f"| {title}: **radiologist BI-RADS** on the same patients (n={len(dfr)}) | | "
                             f"{roc_auc_score(dfr.y, dfr.b):.3f} ({rci[0]:.3f}-{rci[1]:.3f}) | BI-RADS ≥ 4a: {(dfr.b[dfr.y==1]>=4).mean():.3f} | {(dfr.b[dfr.y==0]<4).mean():.3f} |")
                P("BI-RADS", name, round(roc_auc_score(dfr.y, dfr.b), 3))
    lines.append("")

    # ---------- U3 CAM pointing game on held-out BUSI lesion images
    try:
        import torch
        sys.path.insert(0, os.path.dirname(__file__))
        from us_extract import load_backbone, preprocess
        from PIL import Image
        model = load_backbone()
        _, _, _, _, folds = cv(F, y_main, g, a_main, reps=1)
        hits, base, energy, n = [], [], [], 0
        has_mask = np.array([bool(m) and m != "nan" and os.path.exists(m) for m in b["mask"]])
        for te, m in folds:
            sc, lr = m.steps[0][1], m.steps[1][1]
            w = lr.coef_[0] / sc.scale_
            for i in te:
                if lab[i] == "normal" or not has_mask[i]:
                    continue
                with torch.no_grad():
                    A = model(preprocess(b["path"][i])[None])[0].numpy()  # 2048 x h x w
                cam = np.tensordot(w, A, axes=1)
                mk = np.asarray(Image.open(b["mask"][i]).convert("L").resize((cam.shape[1], cam.shape[0]), Image.NEAREST)) > 0
                if mk.sum() == 0:
                    continue
                yx = np.unravel_index(np.argmax(cam if lab[i] == "malignant" else -cam), cam.shape)
                hits.append(bool(mk[yx])); base.append(mk.mean())
                pos = np.clip(cam if lab[i] == "malignant" else -cam, 0, None)
                energy.append(pos[mk].sum() / max(pos.sum(), 1e-9))
                n += 1
        lines += ["## U3. Does the explanation point at the lesion? (held-out BUSI images with a lesion mask)", "",
                  f"Class activation maps (8×8 grid) from the fold model that did not see the image; peak of the map toward the image's own class. "
                  f"n = {n} lesion images.", "",
                  f"- Peak inside the radiologist's lesion mask: **{np.mean(hits):.3f}** (random-point baseline = mean mask area {np.mean(base):.3f}).",
                  f"- Share of the map's positive mass inside the mask: {np.mean(energy):.3f}.", ""]
        P("U3 pointing", round(np.mean(hits), 3), "baseline", round(np.mean(base), 3), "energy", round(np.mean(energy), 3))
    except Exception as e:  # pragma: no cover
        lines += ["## U3. CAM check failed: " + repr(e), ""]
        P("U3 failed", e)

    lines += ["## Caveats", "",
              "- BUSI has no patient ids; duplicate clustering approximates patient grouping. Some BUSI images carry calipers or text.",
              "- 'Normal' in BUSI means an image with no lesion, not a verified healthy woman. External sets are mostly malignant vs benign lesions, "
              "so external numbers describe *diagnosis of a found lesion*, not screening.",
              "- Frozen ImageNet features with a linear head; no fine-tuning.",
              "- Research baseline, not clinical validation.", "", f"Runtime {time.time()-T0:.0f} s. Scripts: scripts/us_extract.py, scripts/us_detect.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    joblib.dump({"model": final, "alpha": a_main, "backbone": str(b["backbone"]), "size": int(b["size"]),
                 "version": "ultrasound-v1-resnet50-lr", "external": {k: (v[0].tolist(), v[1].tolist()) for k, v in ext_scores.items()}},
                MODEL, compress=3)
    P("wrote", OUT, MODEL)


if __name__ == "__main__":
    sys.exit(main())
