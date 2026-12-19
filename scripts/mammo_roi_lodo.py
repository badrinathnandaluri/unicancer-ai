"""Mammography, finding level, across sites: is this marked finding malignant?

Two sites with finding centres and radii: DMID (India, digital) and MIAS (UK, digitised film).
ROI = square crop around the finding's circle with a 25% margin, at full resolution, resized to 224 px; frozen
ResNet50 (ImageNet) features; standardised L2 logistic regression (alpha 100, class-balanced).
  F1  train on one site, test on the other (both directions), finding level, with bootstrap CI;
      reference: the radiologist's finding type (fitted on the training site)
  F2  final model on both sites for the app (app/models/mammo_roi_v1.joblib) with the cross-site scores kept
      for the likelihood-ratio calibration
Caches MIAS ROI features to H:/unicancer-data/mammo/mias/roi_r50.npz. Writes results_mammo_roi.md.
"""
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, os.path.dirname(__file__))
import mammo_dmid as MD  # noqa: E402
from mammo_mias import MI, portrait  # noqa: E402
from us_detect import boot_ci  # noqa: E402

OUT = f"{MD.REPO}/results_mammo_roi.md"
MODEL = f"{MD.REPO}/app/models/mammo_roi_v1.joblib"
T0 = time.time()


@torch.no_grad()
def mias_roi(net):
    path = f"{MI}/roi_r50.npz"
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=False))
    f = pd.read_csv(f"{MI}/mias_findings.csv")
    rows = f[f.sev.isin(["B", "M"]) & f.x.notna()].reset_index(drop=True)
    F = []
    for _, r in rows.iterrows():
        rot, tr = portrait(r.img)
        cx, cy = tr(r.x, r.y)
        s = max(2 * r.r * 1.25, 64)
        crop = rot.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((MD.TILE, MD.TILE), Image.BILINEAR)
        F.append(net(MD.to_tensor(np.asarray(crop))[None]).mean(dim=(2, 3))[0].numpy())
    out = {"feats": np.array(F, np.float32), "y": (rows.sev == "M").astype(int).values,
           "abn": np.array(rows.abn.astype(str).tolist()), "img": np.array(rows.img.astype(str).tolist())}
    np.savez_compressed(path, **out)
    return out


def main():
    net = MD.load_backbone()
    R = np.load(f"{MD.DM}/roi_r50.npz", allow_pickle=False)
    fd, _ = MD.meta()
    fr = fd.loc[R["row"]].reset_index(drop=True)
    S = {"DMID (India, digital)": {"F": R["feats"], "y": (fr.cls == "M").astype(int).values,
                                   "abn": fr.abn.astype(str).values, "g": fr.img.str[3:].astype(int).values // 20},
         "MIAS (UK, film)": None}
    m = mias_roi(net)
    S["MIAS (UK, film)"] = {"F": m["feats"], "y": m["y"], "abn": m["abn"],
                            "g": (np.array([int(i[3:6]) for i in m["img"]]) + 1) // 2}
    names = list(S)
    L = ["# Mammography, finding level, across sites (marked finding: malignant or benign?)", "",
         "ROI = square crop around the radiologist's finding circle (+25% margin), full resolution, 224 px; frozen ResNet50; "
         "standardised L2 logistic regression. " + ", ".join(f"{k}: {len(v['y'])} findings ({v['y'].sum()} malignant)" for k, v in S.items()) + ".", "",
         "| Trained on | Tested on | ROI image model AUC (95% CI) | Finding type alone (fitted on the training site) |", "|---|---|---|---|"]
    cross = {}
    for a in names:
        for b in names:
            if a == b:
                continue
            mdl = MD.lr().fit(S[a]["F"], S[a]["y"])
            p = mdl.predict_proba(S[b]["F"])[:, 1]
            ci = boot_ci(S[b]["y"], p)
            # finding types: map combined DMID labels (e.g. SPIC+ARCH) to their first component for a shared vocabulary
            ta = np.array([t.split("+")[0] for t in S[a]["abn"]])[:, None]; tb = np.array([t.split("+")[0] for t in S[b]["abn"]])[:, None]
            oh = OneHotEncoder(handle_unknown="ignore").fit(ta)
            pt = LogisticRegression(class_weight="balanced").fit(oh.transform(ta), S[a]["y"]).predict_proba(oh.transform(tb))[:, 1]
            L.append(f"| {a} | {b} | {roc_auc_score(S[b]['y'], p):.3f} ({ci[0]:.3f}-{ci[1]:.3f}) | {roc_auc_score(S[b]['y'], pt):.3f} |")
            cross[b] = (S[b]["y"].tolist(), p.tolist())
            print(a, "->", b, round(roc_auc_score(S[b]["y"], p), 3), flush=True)
    final = MD.lr().fit(np.vstack([S[k]["F"] for k in names]), np.concatenate([S[k]["y"] for k in names]))
    lodo_models = {k: MD.lr().fit(S[o]["F"], S[o]["y"]) for k in names for o in names if o != k}
    joblib.dump({"model": final, "version": "mammo-roi-v1-dmid+mias-r50-lr", "backbone": "resnet50.a1_in1k", "size": MD.TILE,
                 "margin": 0.25, "cross_site": cross, "lodo_models": {("dmid" if k.startswith("DMID") else "mias"): v for k, v in lodo_models.items()}},
                MODEL, compress=3)
    L += ["", "The final app model is trained on both sites; its honest performance is the cross-site rows above.", "",
          "## Caveats", "", "- Two sites only; MIAS is small (117 findings) and 1990s film.",
          "- A reader must mark the finding first (centre and size).", "",
          f"Runtime {time.time()-T0:.0f} s. Script: scripts/mammo_roi_lodo.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", OUT, MODEL)


if __name__ == "__main__":
    sys.exit(main())
