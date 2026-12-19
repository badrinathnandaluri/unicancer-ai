"""Benign vs malignant from the whole mammogram, across three sites: does training on more sites transfer?

The DMID-only whole-image model worked inside DMID and failed on UK film (MIAS). For ultrasound, training on several
hospitals and choosing the penalty on the training hospitals only (nested) gave the best held-out results. This
tests the same recipe for mammography, on the task all three public sites share: is the lesion in this image
malignant or benign (normal images excluded: CMMD has none).

Sites (every image at 0.2 mm pixels, same breast mask and 224-px tile grid as mammo_dmid.py, frozen ResNet50
tile features; an image = mean of its tile features):
  CMMD  China, digital (GE Senographe DS), label per breast from biopsy, both views
  DMID  India, digital; images with a benign or malignant finding
  MIAS  UK, 1990s digitised film; images with a benign or malignant finding (needs MIAS_SCALE=phys run of
        mammo_mias.py for tiles_phys_mean.npz)
Protocol: leave one site out; the penalty is chosen by inner leave-one-site-out between the two training sites.
Baselines: one training site, penalty by 5-fold grouped CV inside it, tested on each other site.
CIs: bootstrap over women (CMMD patient, MIAS woman, DMID block of 20 consecutive images).
Writes results_mammo_multisite.md; caches H:/unicancer-data/mammo/cmmd/feats_phys_mean.npz (resumable).
"""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(__file__))
import mammo_dmid as MD  # noqa: E402
from mammo_cmmd import CM, TARGET_MM, load  # noqa: E402
from mammo_mias import MI  # noqa: E402
from us_lodo import head  # noqa: E402

OUT = f"{MD.REPO}/results_mammo_multisite.md"
BUNDLE = f"{MD.REPO}/app/models/mammo_bvm_v1.joblib"
CFEAT = f"{CM}/feats_phys_mean.npz"
ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
T0 = time.time()
P = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)  # noqa: E731


@torch.no_grad()
def cmmd_feats():
    done = dict(np.load(CFEAT, allow_pickle=False)) if os.path.exists(CFEAT) else {"path": np.array([], str), "feats": np.zeros((0, 2048), np.float16)}
    files, feats = list(done["path"]), list(done["feats"])
    seen = set(files)
    series = json.load(open(f"{CM}/series.json"))
    net = None
    for k, s in enumerate(series):
        d = f"{CM}/raw/{s['PatientID']}/{s['SeriesInstanceUID']}"
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            path = f"{d}/{f}"
            if not f.endswith(".dcm") or path in seen:
                continue
            if net is None:
                net = MD.load_backbone()
            a, side, sp = load(path)
            sc = sp / TARGET_MM
            a = np.asarray(Image.fromarray(a).resize((max(int(a.shape[1] * sc), MD.TILE), max(int(a.shape[0] * sc), MD.TILE)), Image.BOX))
            m = MD.breast_mask(a)
            xy = MD.tile_grid(m)
            if not xy:
                ys, xs = np.where(m)
                if not len(xs):
                    continue
                xy = [(int(max(0, min(xs.mean() - MD.TILE / 2, a.shape[1] - MD.TILE))), int(max(0, min(ys.mean() - MD.TILE / 2, a.shape[0] - MD.TILE))))]
            F = np.vstack([net(torch.stack([MD.to_tensor(a[y:y + MD.TILE, x:x + MD.TILE]) for x, y in xy[i:i + 32]])).mean(dim=(2, 3)).numpy()
                           for i in range(0, len(xy), 32)])
            files.append(path); feats.append(F.mean(0).astype(np.float16))
        if (k + 1) % 50 == 0 and net is not None:
            np.savez(CFEAT, path=np.array(files), feats=np.stack(feats))
            P(f"CMMD features {k+1}/{len(series)} patients, {len(files)} images")
    np.savez(CFEAT, path=np.array(files), feats=np.stack(feats))
    return np.array(files), np.stack(feats).astype(np.float32)


def sites():
    out = {}
    # CMMD: image rows with the breast's biopsy label
    files, F = cmmd_feats()
    sc = pd.read_csv(f"{CM}/scores_phys.csv")[["file", "pid", "side"]]
    clin = pd.read_excel(f"{CM}/CMMD_clinicaldata_revision.xlsx")
    t = pd.DataFrame({"file": files, "row": np.arange(len(files))}).merge(sc, on="file").merge(
        clin, left_on=["pid", "side"], right_on=["ID1", "LeftRight"], how="inner")
    out["cmmd"] = (F[t.row.values], (t.classification == "Malignant").astype(int).values, t.pid.astype(str).values)
    # DMID: mean of cached tile features; benign or malignant images only
    _, im = MD.meta()
    T = np.load(f"{MD.DM}/tiles_r50.npz", allow_pickle=False)
    order = {n: i for i, n in enumerate(T["img"])}
    keep = im[im.label.isin(["benign", "malignant"])]
    Fd = np.stack([T["feats"][T["img_idx"] == order[n]].astype(np.float32).mean(0) for n in keep.img])
    out["dmid"] = (Fd, (keep.label == "malignant").astype(int).values, ("dmid" + keep.block.astype(str)).values)
    # MIAS: features from the corrected 0.2 mm run of mammo_mias.py
    z = np.load(f"{MI}/tiles_phys_mean.npz", allow_pickle=False)
    f = pd.read_csv(f"{MI}/mias_findings.csv")
    lab = f.groupby("img").sev.agg(lambda s: "malignant" if (s == "M").any() else "benign" if (s == "B").any() else "normal")
    imgs = pd.Series(z["img"])
    k = imgs.map(lab).isin(["benign", "malignant"]).values
    out["mias"] = (z["feats"][k].astype(np.float32), (imgs[k].map(lab) == "malignant").astype(int).values,
                   ("mias" + ((imgs[k].str[3:6].astype(int) + 1) // 2).astype(str)).values)
    return out


def boot_ci_groups(y, p, g, n=1000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; v = []
    for _ in range(n):
        i = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


def fit(S, names, alpha):
    return head(alpha).fit(np.vstack([S[n][0] for n in names]), np.concatenate([S[n][1] for n in names]))


def main():
    S = sites()
    names = ["cmmd", "dmid", "mias"]
    L = ["# Mammography, benign vs malignant from the whole image, across three sites", "",
         "Every image at 0.2 mm pixels; breast mask, 224-px tiles, frozen ImageNet ResNet50, image = mean of tile features; "
         "logistic regression (standardised, class-balanced). Normal images excluded (CMMD has none).", "",
         "| Site | Images (malignant / benign) | Women or groups |", "|---|---|---|"]
    for n in names:
        X, y, g = S[n]
        L.append(f"| {n.upper()} | {y.sum()} / {(1 - y).sum()} | {len(np.unique(g))} |")
    # single-site baselines
    L += ["", "## Trained on one site, tested on the others", "",
          "Penalty chosen by 5-fold grouped cross-validation inside the training site. The diagonal is that cross-validation.", "",
          "| Trained on | " + " | ".join(f"Test {n.upper()}" for n in names) + " |", "|---|---|---|---|"]
    for tr in names:
        X, y, g = S[tr]
        cv = {}
        for a in ALPHAS:
            oof = np.zeros(len(y))
            for i, j in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
                oof[j] = head(a).fit(X[i], y[i]).predict_proba(X[j])[:, 1]
            cv[a] = (roc_auc_score(y, oof), oof)
        a = max(cv, key=lambda k: cv[k][0])
        m = fit(S, [tr], a)
        cells = []
        for te in names:
            if te == tr:
                cells.append(f"({cv[a][0]:.3f} CV, alpha {a:g})")
            else:
                p = m.predict_proba(S[te][0])[:, 1]
                lo, hi = boot_ci_groups(S[te][1], p, S[te][2])
                cells.append(f"{roc_auc_score(S[te][1], p):.3f} ({lo:.3f}-{hi:.3f})")
        L.append(f"| {tr.upper()} | " + " | ".join(cells) + " |")
        P("single", tr, cells)
    # leave one site out, nested penalty
    L += ["", "## Trained on two sites, tested on the third (penalty chosen on the two training sites only)", "",
          "| Held-out site | Inner choice (alpha) | AUC (95% CI over women) |", "|---|---|---|"]
    lodo, models = {}, {}
    for te in names:
        trs = [n for n in names if n != te]
        inner = {a: np.mean([roc_auc_score(S[b][1], fit(S, [c], a).predict_proba(S[b][0])[:, 1]) for c, b in (trs, trs[::-1])]) for a in ALPHAS}
        a = max(inner, key=inner.get)
        m = fit(S, trs, a)
        p = m.predict_proba(S[te][0])[:, 1]
        lo, hi = boot_ci_groups(S[te][1], p, S[te][2])
        lodo[te] = (S[te][1], p, S[te][2]); models[te] = m
        L.append(f"| {te.upper()} (trained on {' + '.join(t.upper() for t in trs)}) | {a:g} | {roc_auc_score(S[te][1], p):.3f} ({lo:.3f}-{hi:.3f}) |")
        P("lodo", te, a, roc_auc_score(S[te][1], p))
    full = {a: np.mean([roc_auc_score(S[t][1], fit(S, [o for o in names if o != t], a).predict_proba(S[t][0])[:, 1]) for t in names]) for a in ALPHAS}
    a_final = max(full, key=full.get)
    final = fit(S, names, a_final)
    joblib.dump({"model": final, "lodo": lodo, "lodo_models": models, "alpha_final": a_final, "version": f"mammo-bvm-v1-resnet50-mean-alpha{a_final:g}",
                 "task": "malignant vs benign, whole image (a lesion is known to be present)", "pixel_mm": TARGET_MM}, BUNDLE, compress=3)
    L += ["", f"Final model (all three sites) alpha {a_final:g}, saved to app/models/mammo_bvm_v1.joblib with the held-out scores.", "",
          "## Caveats", "",
          "- Malignant vs benign only. Screening (cancer vs no cancer, with normal images) cannot be tested across sites with this data: "
          "CMMD has no normal images.",
          "- DMID and MIAS findings were not all biopsied; CMMD's were.",
          "- Calcifications are mostly invisible at 0.2 mm pixels; the tile model sees masses and density.", "",
          f"Runtime {time.time()-T0:.0f} s. Script: scripts/mammo_multisite.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    P("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
