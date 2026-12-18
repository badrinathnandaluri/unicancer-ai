"""Fit likelihood-ratio calibrations for the fusion layer and pick the app's demo cases.

For each evidence module, Platt-scale its scores on data the model never trained on (class-balanced, so the
calibrated odds are a likelihood ratio). Writes app/models/calibration.json with a, b, cap, sizes and a
reliability table (mean predicted vs observed under a balanced prior, by score quintile).
  tissue_rna  : detection_v1 scores on GSE58135 tissue (tumor vs adjacent/healthy) + GTEx healthy (external)
  ultrasound  : ultrasound_v1 patient-level scores on BrEaST + BUS-BRA (external, malignant vs benign)
Also copies a balanced set of external ultrasound images (never trained on) to app/data/us_demo/.
"""
import json
import os
import shutil
import sys

import joblib
import numpy as np

APP = "D:/git practice/unicancer-ai/app"
sys.path.insert(0, APP)
from fusion import fit_lr_calibration, logit, lr_from_score  # noqa: E402


def reliability(scores, y, cal):
    q = np.quantile(scores, np.linspace(0, 1, 6))
    rows = []
    for k in range(5):
        m = (scores >= q[k]) & (scores <= q[k + 1]) if k == 4 else (scores >= q[k]) & (scores < q[k + 1])
        if m.sum() == 0:
            continue
        lrs = np.array([lr_from_score(s, cal)[0] for s in scores[m]])
        pred = float(np.mean(lrs / (1 + lrs)))  # balanced-prior probability
        w_pos = 0.5 / max(y.sum(), 1); w_neg = 0.5 / max((1 - y).sum(), 1)
        obs = float((y[m] * w_pos).sum() / ((y[m] * w_pos).sum() + ((1 - y[m]) * w_neg).sum()))
        rows.append({"quintile": k + 1, "n": int(m.sum()), "mean_pred_balanced": round(pred, 3), "observed_balanced": round(obs, 3)})
    return rows


def main():
    out = {}
    # ---- tissue RNA
    from detection import DetectionPredictor
    det = DetectionPredictor(f"{APP}/models/detection_v1.joblib")
    d = np.load(f"{APP}/data/demo_cases.npz", allow_pickle=False)
    p = np.array([det.score_vector(v)[0] for v in d["tpm"]])
    y = np.isin(d["label"], ["tumor_er", "tumor_tnbc"]).astype(int)
    cal = fit_lr_calibration(p, y, "GSE58135 tissue + GTEx healthy breast (external)")
    cal.update(title="Tissue RNA (biopsy sample)", level="tissue", reliability=reliability(p, y, cal))
    out["tissue_rna"] = cal
    print("tissue_rna", {k: cal[k] for k in ("a", "b", "cap_log10", "n_pos", "n_neg")})
    # ---- ultrasound
    ub = joblib.load(f"{APP}/models/ultrasound_v1.joblib")
    ys, ps = [], []
    for name, (yy, pp) in ub.get("external", {}).items():
        ys += list(yy); ps += list(pp)
    if ys:
        ys, ps = np.array(ys), np.array(ps)
        cal = fit_lr_calibration(ps, ys, "BrEaST (Poland) + BUS-BRA (Brazil) patients (external)")
        cal.update(title="Breast ultrasound (image model)", level="person", reliability=reliability(ps, ys, cal))
        out["ultrasound"] = cal
        print("ultrasound", {k: cal[k] for k in ("a", "b", "cap_log10", "n_pos", "n_neg")})
    with open(f"{APP}/models/calibration.json", "w") as fh:
        json.dump(out, fh, indent=1)
    # ---- ultrasound demo images (external, never trained on)
    feats = {n: f"H:/unicancer-data/ultrasound/feats_{n}.npz" for n in ("breast", "busbra")}
    demo, rng = [], np.random.default_rng(7)
    dst = f"{APP}/data/us_demo"
    os.makedirs(dst, exist_ok=True)
    for name, path in feats.items():
        if not os.path.exists(path):
            continue
        f = np.load(path, allow_pickle=False)
        for lab, k in [("malignant", 15), ("benign", 15), ("normal", 4)]:
            idx = np.where(f["label"] == lab)[0]
            for i in rng.choice(idx, min(k, len(idx)), replace=False):
                src = str(f["path"][i]); ext = os.path.splitext(src)[1]
                cid = f"{name}_{os.path.splitext(os.path.basename(src))[0]}".replace(" ", "_")
                shutil.copy(src, os.path.join(dst, cid + ext))
                demo.append({"id": cid, "file": cid + ext, "dataset": {"breast": "BrEaST-Lesions_USG (Poland)", "busbra": "BUS-BRA (Brazil)"}[name],
                             "label": lab})
    with open(f"{dst}/index.json", "w") as fh:
        json.dump(demo, fh, indent=1)
    print("demo ultrasound images", len(demo))


if __name__ == "__main__":
    main()
