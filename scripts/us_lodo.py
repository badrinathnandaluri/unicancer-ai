"""Ultrasound: does it transfer across hospitals? Leave-one-dataset-out, whole image vs lesion region (ROI).

Three cohorts: BUSI (Egypt, GE E9), BrEaST (Poland, several scanners), BUS-BRA (Brazil, GE/Toshiba/U-Systems).
Task: malignant vs benign lesion (normals excluded: only BUSI has them).
  R0  ROI features: crop the lesion bounding box from the radiologist's mask (+25% margin), ResNet50 GAP features
      (same backbone as us_extract.py); cached to H:/unicancer-data/ultrasound/roi_<name>.npz
  R1  for each held-out cohort: train on the other two (patient-weighted, standardised L2 LR), test on the held-out one
      at patient level; whole-image features vs ROI features; also single-cohort training -> others
  R2  radiologist BI-RADS on the same held-out patients (BrEaST, BUS-BRA) for reference
Writes results_ultrasound_lodo.md and app/models/ultrasound_roi_v2.joblib (fixed alpha 100).
Run scripts/us_lodo_extra.py afterwards: it chooses the penalty on the training hospitals only and rebuilds the app
bundle (v2.1), which is the version the app uses.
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from us_detect import boot_ci, load  # noqa: E402
from us_extract import MEAN, STD, SIZE, load_backbone  # noqa: E402

U = "H:/unicancer-data/ultrasound"
OUT = "D:/git practice/unicancer-ai/results_ultrasound_lodo.md"
MODEL = "D:/git practice/unicancer-ai/app/models/ultrasound_roi_v2.joblib"
NAMES = {"busi": "BUSI (Egypt)", "breast": "BrEaST (Poland)", "busbra": "BUS-BRA (Brazil)"}
ORDER = {"1": 1, "2": 2, "3": 3, "4": 4.5, "4a": 4, "4b": 4.5, "4c": 5, "5": 6, "6": 7}
T0 = time.time()


def roi_box(mask_path, margin=0.25):
    m = np.asarray(Image.open(mask_path).convert("L")) > 0
    if m.sum() == 0:
        return None
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = y1 - y0 + 1, x1 - x0 + 1
    s = max(h, w) * (1 + 2 * margin)  # square box around the lesion
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    return (int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))


def crop_tensor(path, box):
    im = Image.open(path).convert("L")
    im = im.crop(box)  # PIL pads outside regions with black
    im = im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def roi_feats(name, net):
    path = f"{U}/roi_{name}.npz"
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=False))
    d = load(name)
    keep, feats, boxes = [], [], []
    for i, (p, mp) in enumerate(zip(d["path"], d["mask"])):
        if d["label"][i] == "normal" or not mp or mp == "nan" or not os.path.exists(mp):
            continue
        b = roi_box(mp)
        if b is None:
            continue
        with torch.no_grad():
            f = net(crop_tensor(p, b)[None])[0].mean(dim=(1, 2)).numpy()
        keep.append(i); feats.append(f); boxes.append(b)
        if len(keep) % 200 == 0:
            print(f"roi {name} {len(keep)} {time.time()-T0:.0f}s", flush=True)
    out = {"idx": np.array(keep), "feats": np.array(feats, np.float32), "box": np.array(boxes)}
    np.savez_compressed(path, **out)
    return out


def head(alpha=100.0):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=5000))


def table(name, rep):
    """per-image arrays for one cohort and representation ('whole' or 'roi'), lesions only."""
    d = load(name)
    if rep == "whole":
        idx = np.where(d["label"] != "normal")[0]; F = d["feats"][idx]
    else:
        r = ROI[name]; idx = r["idx"]; F = r["feats"]
    y = (d["label"][idx] == "malignant").astype(int)
    g = d["group"][idx]
    b = np.array([ORDER.get(str(v).strip().lower().replace(".0", ""), np.nan) for v in d["birads"][idx]]) if "birads" in d else np.full(len(idx), np.nan)
    return F, y, g, b


def patient(y, p, g, b=None):
    df = pd.DataFrame({"g": g, "y": y, "p": p, "b": b if b is not None else np.nan})
    return df.groupby("g").agg(y=("y", "max"), p=("p", "mean"), b=("b", "max"))


ROI = {}


def main():
    P = lambda *a: print(*a, flush=True)  # noqa: E731
    net = load_backbone()
    for n in NAMES:
        ROI[n] = roi_feats(n, net)
        P(n, "roi images", len(ROI[n]["idx"]))
    L = ["# Ultrasound across hospitals: leave-one-dataset-out, whole image vs lesion region", "",
         "Task: malignant vs benign lesion, patient level (mean over a patient's images). Features: frozen ResNet50 (ImageNet). "
         "ROI = square crop around the radiologist's lesion mask with a 25% margin (as if a reader marked the lesion). "
         "Head: standardise + L2 logistic regression (alpha 100), class-balanced. Every test cohort is a hospital the model never saw.", "",
         "| Held-out cohort | Trained on | Whole image AUC (95% CI) | Lesion ROI AUC (95% CI) | Radiologist BI-RADS AUC |", "|---|---|---|---|---|"]
    best = {}
    for test in NAMES:
        trains = [n for n in NAMES if n != test]
        for tr_set in [trains] + [[t] for t in trains]:
            cells = []
            for rep in ["whole", "roi"]:
                Xs, ys = [], []
                for t in tr_set:
                    F, y, g, _ = table(t, rep); Xs.append(F); ys.append(y)
                m = head().fit(np.vstack(Xs), np.concatenate(ys))
                F, y, g, b = table(test, rep)
                pt = patient(y, m.predict_proba(F)[:, 1], g, b)
                a = roc_auc_score(pt.y, pt.p); ci = boot_ci(pt.y.values, pt.p.values)
                cells.append(f"{a:.3f} ({ci[0]:.3f}-{ci[1]:.3f})")
                if len(tr_set) == 2:
                    best[(test, rep)] = a
                br = pt.dropna(subset=["b"])
                bir = f"{roc_auc_score(br.y, br.b):.3f}" if len(br) and br.y.nunique() == 2 else "n/a"
            L.append(f"| {NAMES[test]} | {' + '.join(NAMES[t].split(' ')[0] for t in tr_set)} | {cells[0]} | {cells[1]} | {bir} |")
            P(test, tr_set, cells)
    L += ["", "Mean AUC over the three held-out cohorts (trained on the other two): whole image "
          f"{np.mean([best[(t, 'whole')] for t in NAMES]):.3f}, lesion ROI {np.mean([best[(t, 'roi')] for t in NAMES]):.3f}.", ""]
    # final ROI model on all three cohorts for the app (its honest performance = the LODO numbers above)
    Xs, ys = [], []
    for t in NAMES:
        F, y, _, _ = table(t, "roi"); Xs.append(F); ys.append(y)
    final = head().fit(np.vstack(Xs), np.concatenate(ys))
    lodo_scores, lodo_models = {}, {}
    for test in NAMES:
        trains = [n for n in NAMES if n != test]
        m = head().fit(np.vstack([table(t, "roi")[0] for t in trains]), np.concatenate([table(t, "roi")[1] for t in trains]))
        F, y, g, b = table(test, "roi")
        pt = patient(y, m.predict_proba(F)[:, 1], g, b)
        lodo_scores[test] = (pt.y.values.tolist(), pt.p.values.tolist(), pt.b.values.tolist())
        lodo_models[test] = m  # scores demo cases from `test` with a model that never saw that hospital
    joblib.dump({"model": final, "version": "ultrasound-roi-v2-resnet50-lr", "backbone": "resnet50.a1_in1k", "size": SIZE,
                 "margin": 0.25, "lodo": lodo_scores, "lodo_models": lodo_models}, MODEL, compress=3)
    L += ["## Caveats", "", "- The ROI comes from a radiologist's mask: in use, a reader (or a detector) must mark the lesion first.",
          "- Benign vs malignant lesions only; screening for whether any lesion exists is not covered.",
          "- Three cohorts, three countries; BUSI has no patient ids (image-level groups).", "",
          f"Runtime {time.time()-T0:.0f} s. Script: scripts/us_lodo.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    P("wrote", OUT, MODEL)


if __name__ == "__main__":
    sys.exit(main())
