"""Fit likelihood-ratio calibrations for the fusion layer and pick the app's demo cases.

For each evidence module, Platt-scale its scores on data the model never trained on (class-balanced, so the
calibrated odds are a likelihood ratio). Writes app/models/calibration.json with a, b, cap, sizes and a
reliability table (mean predicted vs observed under a balanced prior, by score quintile).
  mammo       : mammo_v1 out-of-fold image scores on DMID (internal grouped CV, one hospital)
  tissue_rna  : detection_v1 scores on GSE58135 tissue (tumor vs adjacent/healthy) + GTEx healthy (external)
  ultrasound  : if app/models/ultrasound_roi_v2.joblib exists (lesion-ROI model, scripts/us_lodo.py): its
                leave-one-hospital-out patient scores on BUSI + BrEaST + BUS-BRA; otherwise ultrasound_v1 patient-level
                scores on BrEaST + BUS-BRA (external, malignant vs benign)
Also copies a balanced set of ultrasound demo images to app/data/us_demo/: for the ROI model, with the lesion box
from the radiologist's mask and the cohort, so the app scores each with the model that never saw that hospital.
"""
import json
import os
import shutil
import sys

import joblib
import numpy as np
from PIL import Image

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
    roi = os.path.exists(f"{APP}/models/ultrasound_roi_v2.joblib") and os.environ.get("US_MODEL") != "v1"
    ys, ps = [], []
    if roi:
        rb = joblib.load(f"{APP}/models/ultrasound_roi_v2.joblib")
        for name, (yy, pp, _) in rb["lodo"].items():
            ys += list(yy); ps += list(pp)
        ys, ps = np.array(ys), np.array(ps)
        cal = fit_lr_calibration(ps, ys, "BUSI + BrEaST + BUS-BRA patients, each scored by a model trained on the other two hospitals")
        cal.update(title="Breast ultrasound (marked lesion)", level="lesion", reliability=reliability(ps, ys, cal))
        out["ultrasound"] = cal
        print("ultrasound ROI", {k: cal[k] for k in ("a", "b", "cap_log10", "n_pos", "n_neg")})
        ys = []
    else:
        ub = joblib.load(f"{APP}/models/ultrasound_v1.joblib")
        for name, (yy, pp) in ub.get("external", {}).items():
            ys += list(yy); ps += list(pp)
    if ys:
        ys, ps = np.array(ys), np.array(ps)
        cal = fit_lr_calibration(ps, ys, "BrEaST (Poland) + BUS-BRA (Brazil) patients (external)")
        cal.update(title="Breast ultrasound (image model)", level="person", reliability=reliability(ps, ys, cal))
        out["ultrasound"] = cal
        print("ultrasound", {k: cal[k] for k in ("a", "b", "cap_log10", "n_pos", "n_neg")})
    # ---- mammography (internal grouped CV only)
    mp = f"{APP}/models/mammo_v1.joblib"
    if os.path.exists(mp):
        ext = "H:/unicancer-data/mammo/mias/scores_1500.csv"
        if os.path.exists(ext):  # external scores (another country, film): the honest LR for a new site
            import pandas as pd
            e = pd.read_csv(ext)
            ym, pm = (e.label == "malignant").astype(int).values, e.p.values
            src = "MIAS (UK, film), external: model trained on DMID (India) only"
        else:
            o = joblib.load(mp)["oof"]
            ym, pm = np.array(o["y"]), np.array(o["p"])
            src = "DMID (India), out-of-fold scores, grouped CV within one hospital (internal only)"
        cal = fit_lr_calibration(pm, ym, src)
        cal.update(title="Mammogram (one view)", level="image", reliability=reliability(pm, ym, cal))
        out["mammo"] = cal
        print("mammo", {k: cal[k] for k in ("a", "b", "cap_log10", "n_pos", "n_neg")})
    # ---- mammography, finding level (cross-site scores: DMID->MIAS and MIAS->DMID)
    mr = f"{APP}/models/mammo_roi_v1.joblib"
    if os.path.exists(mr):
        cs = joblib.load(mr)["cross_site"]
        yf = np.concatenate([np.array(v[0]) for v in cs.values()]); pf = np.concatenate([np.array(v[1]) for v in cs.values()])
        cal = fit_lr_calibration(pf, yf, "DMID findings scored by the MIAS-trained model + MIAS findings scored by the DMID-trained model")
        cal.update(title="Mammogram (marked finding)", level="lesion", reliability=reliability(pf, yf, cal))
        out["mammo_finding"] = cal
        print("mammo_finding", {k: cal[k] for k in ("a", "b", "cap_log10", "n_pos", "n_neg")})
    with open(f"{APP}/models/calibration.json", "w") as fh:
        json.dump(out, fh, indent=1)
    # ---- ultrasound demo images
    names = {"busi": "BUSI (Egypt)", "breast": "BrEaST-Lesions_USG (Poland)", "busbra": "BUS-BRA (Brazil)"}
    plan = {"busi": [("malignant", 8), ("benign", 8)], "breast": [("malignant", 15), ("benign", 15)],
            "busbra": [("malignant", 15), ("benign", 15)]} if roi else \
           {"breast": [("malignant", 15), ("benign", 15), ("normal", 4)], "busbra": [("malignant", 15), ("benign", 15), ("normal", 4)]}
    demo, rng = [], np.random.default_rng(7)
    dst = f"{APP}/data/us_demo"
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for name, labs in plan.items():
        path = f"H:/unicancer-data/ultrasound/feats_{name}.npz"
        if not os.path.exists(path):
            continue
        f = np.load(path, allow_pickle=False)
        for lab, k in labs:
            idx = np.where(f["label"] == lab)[0]
            for i in rng.choice(idx, min(k, len(idx)), replace=False):
                src = str(f["path"][i]); ext = os.path.splitext(src)[1]
                cid = f"{name}_{os.path.splitext(os.path.basename(src))[0]}".replace(" ", "_")
                item = {"id": cid, "file": cid + ext, "dataset": names[name], "cohort": name, "label": lab}
                if roi:
                    mp = str(f["mask"][i])
                    if not mp or mp == "nan" or not os.path.exists(mp):
                        continue
                    m = np.asarray(Image.open(mp).convert("L")) > 0
                    if not m.any():
                        continue
                    yy, xx = np.where(m)
                    item["lesion_box"] = [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())]
                shutil.copy(src, os.path.join(dst, cid + ext))
                demo.append(item)
    with open(f"{dst}/index.json", "w") as fh:
        json.dump(demo, fh, indent=1)
    print("demo ultrasound images", len(demo))


if __name__ == "__main__":
    main()
