"""External test of the DMID mammography model (mammo_v1) on CMMD (China, GE Senographe DS digital mammography).

CMMD (TCIA, CC BY 4.0; Cui et al. 2021): 1,775 women, CC + MLO of the breast(s) with a biopsy-confirmed benign or
malignant lesion; labels per breast in CMMD_clinicaldata_revision.xlsx (ID1, LeftRight, Age, abnormality,
classification, subtype). DICOM, 8-bit, 0.094 mm pixels. Only breasts listed in the clinical file are used.
Every breast here has a lesion, so this tests malignant vs BENIGN (the harder half of the DMID task, which
was malignant vs normal + benign). Nothing is fitted on CMMD.
Scale: images are resized to DMID's physical pixel size after the 4x downscale (0.2 mm): factor 0.094 / 0.2.
  K1  image and breast level AUC (breast score = mean of its views); per lesion type; age-alone reference
Writes results_mammo_cmmd.md.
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

sys.path.insert(0, os.path.dirname(__file__))
import mammo_dmid as MD  # noqa: E402
from us_detect import boot_ci  # noqa: E402

CM = "H:/unicancer-data/mammo/cmmd"
OUT = f"{MD.REPO}/results_mammo_cmmd.md"
CACHE = f"{CM}/scores_phys.csv"
TARGET_MM = 0.2
T0 = time.time()
P = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)  # noqa: E731


def load(path):
    import pydicom
    d = pydicom.dcmread(path)
    a = d.pixel_array
    if a.dtype != np.uint8:
        a = (255 * (a.astype(np.float32) - a.min()) / max(float(np.ptp(a)), 1)).astype(np.uint8)
    if str(d.get("PhotometricInterpretation", "")) == "MONOCHROME1":
        a = 255 - a
    sp = float(d.get("PixelSpacing", d.get("ImagerPixelSpacing", [0.094]))[0])
    return a, str(d.get("ImageLaterality", "") or ""), sp


@torch.no_grad()
def score_all(series, model, net):
    done = pd.read_csv(CACHE) if os.path.exists(CACHE) else pd.DataFrame(columns=["pid", "file", "side", "p", "n_tiles"])
    seen = set(done.file)
    rows = []
    for k, s in enumerate(series):
        d = f"{CM}/raw/{s['PatientID']}/{s['SeriesInstanceUID']}"
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.endswith(".dcm") or f"{d}/{f}" in seen:
                continue
            a, side, sp = load(f"{d}/{f}")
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
            rows.append({"pid": s["PatientID"], "file": f"{d}/{f}", "side": side,
                         "p": float(model.predict_proba(F.mean(0, keepdims=True))[0, 1]), "n_tiles": len(xy)})
        if (k + 1) % 50 == 0:
            P(f"{k+1}/{len(series)} patients, {len(rows)} new images")
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); rows = []
            done.to_csv(CACHE, index=False)
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    done.to_csv(CACHE, index=False)
    return done


def main():
    series = json.load(open(f"{CM}/series.json"))
    clin = pd.read_excel(f"{CM}/CMMD_clinicaldata_revision.xlsx")
    model = joblib.load(MD.MODEL)["model"]
    net = MD.load_backbone()
    sc = score_all(series, model, net)
    sc = sc.merge(clin, left_on=["pid", "side"], right_on=["ID1", "LeftRight"], how="inner")
    sc["y"] = (sc.classification == "Malignant").astype(int)
    br = sc.groupby(["pid", "side"]).agg(y=("y", "first"), p=("p", "mean"), age=("Age", "first"), abn=("abnormality", "first"),
                                         sub=("subtype", "first"), n=("p", "size")).reset_index()
    ci = boot_ci(br.y.values, br.p.values)
    L = ["# Mammography external test: DMID-trained model on CMMD (China, digital)", "",
         f"CMMD breasts with a label and downloaded images: {len(br)} ({br.y.sum()} malignant, {(1-br.y).sum()} benign) from "
         f"{br.pid.nunique()} women; {len(sc)} images. Images resized to DMID's physical pixel size (0.2 mm), same tile pipeline "
         f"(median {int(sc.n_tiles.median())} tiles per image). Model: mammo_v1 (trained on all DMID, malignant vs normal + benign). "
         "Every CMMD breast has a biopsied lesion, so this is malignant vs benign only. Nothing was fitted on CMMD.", "",
         "| Level | n (malignant / benign) | AUC (95% CI) |", "|---|---|---|",
         f"| Breast (mean of its views) | {br.y.sum()} / {(1-br.y).sum()} | {roc_auc_score(br.y, br.p):.3f} ({ci[0]:.3f}-{ci[1]:.3f}) |",
         f"| Image | {sc.y.sum()} / {(1-sc.y).sum()} | {roc_auc_score(sc.y, sc.p):.3f} |"]
    for a in ["mass", "calcification", "both"]:
        s = br[br.abn == a]
        if s.y.nunique() == 2:
            L.append(f"| Breast, lesion type '{a}' | {s.y.sum()} / {(1-s.y).sum()} | {roc_auc_score(s.y, s.p):.3f} |")
    L += [f"| Reference: age alone | {br.y.sum()} / {(1-br.y).sum()} | {roc_auc_score(br.y, br.age):.3f} |", "",
          f"Calls at p >= 0.5: malignant breasts {np.mean(br.p[br.y == 1] >= .5):.2f} called cancer, benign {np.mean(br.p[br.y == 0] >= .5):.2f}.", ""]
    sub = br[br.y == 1].groupby("sub").p.agg(["size", "mean"])
    if len(sub):
        L += ["Mean score of malignant breasts by molecular subtype: " + ", ".join(f"{k} {v['mean']:.2f} (n={int(v['size'])})" for k, v in sub.iterrows()), ""]
    L += ["## Caveats", "",
          "- No normal breasts in CMMD: specificity against healthy women cannot be measured here.",
          "- Benign lesions in CMMD were biopsied, so they looked suspicious to radiologists: the hardest benign cases.",
          "- Calcifications are mostly invisible at 0.2 mm pixels; the tile model sees masses and density.",
          "- Age differs between malignant and benign women; the age-alone row shows how much that alone explains.", "",
          f"Runtime {time.time()-T0:.0f} s. Script: scripts/mammo_cmmd.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    P("wrote", OUT, roc_auc_score(br.y, br.p))


if __name__ == "__main__":
    sys.exit(main())
