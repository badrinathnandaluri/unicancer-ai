"""Demo cases for the mammography finding-level (ROI) module: each finding is scored by the model trained on the
OTHER site only (DMID findings by the MIAS-trained model and vice versa), with the class activation map drawn over
the marked region. Writes app/data/mammo_roi_demo.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, "D:/git practice/unicancer-ai/app")
import mammo_dmid as MD  # noqa: E402
from mammo_mias import MI, portrait  # noqa: E402
from ultrasound import UltrasoundPredictor, square_box  # noqa: E402

OUT = f"{MD.REPO}/app/data/mammo_roi_demo.json"


def zoom(im, box, margin=0.25):
    """crop a context window 3x the scored square (unclamped: PIL pads with black exactly as the scorer does),
    so the overlay shows the finding large; the scored pixels are identical to cropping the full image."""
    x0, y0, x1, y1 = square_box(box, margin)
    s = x1 - x0
    ctx = (x0 - s, y0 - s, x1 + s, y1 + s)
    return im.crop(ctx), [box[0] - ctx[0], box[1] - ctx[1], box[2] - ctx[0], box[3] - ctx[1]]


def main(k=6):
    up = UltrasoundPredictor(f"{MD.REPO}/app/models/mammo_roi_v1.joblib")
    rng = np.random.default_rng(11)
    cases = []
    fd, _ = MD.meta()
    fd = fd[fd.cls.isin(["B", "M"]) & fd.r.notna()]
    for cls in ["M", "B"]:
        for _, r in fd[fd.cls == cls].sample(k, random_state=int(rng.integers(1e6))).iterrows():
            im = Image.open(f"{MD.RAW}/{r.img}.tif").convert("L")
            box = [r.x - r.r, r.y - r.r, r.x + r.r, r.y + r.r]
            zi, zb = zoom(im, box)
            res = up.predict_image(zi, lesion_box=zb, cohort="dmid")
            cases.append({"id": f"{r.img}-{len(cases)}", "site": "DMID (India, digital)", "scored_by": "model trained on MIAS only",
                          "type": r.abn, "label": "malignant" if cls == "M" else "benign", "p": round(res["p"], 4),
                          "heatmap": res["explanation"]["heatmap"]})
            print(cases[-1]["id"], cls, round(res["p"], 3), flush=True)
    mf = pd.read_csv(f"{MI}/mias_findings.csv")
    mf = mf[mf.sev.isin(["B", "M"]) & mf.x.notna()]
    for cls in ["M", "B"]:
        for _, r in mf[mf.sev == cls].sample(k, random_state=int(rng.integers(1e6))).iterrows():
            rot, tr = portrait(r.img)
            cx, cy = tr(r.x, r.y)
            zi, zb = zoom(rot, [cx - r.r, cy - r.r, cx + r.r, cy + r.r])
            res = up.predict_image(zi, lesion_box=zb, cohort="mias")
            cases.append({"id": f"{r.img}-{len(cases)}", "site": "MIAS (UK, film)", "scored_by": "model trained on DMID only",
                          "type": r.abn, "label": "malignant" if cls == "M" else "benign", "p": round(res["p"], 4),
                          "heatmap": res["explanation"]["heatmap"]})
            print(cases[-1]["id"], cls, round(res["p"], 3), flush=True)
    json.dump({"cases": cases, "method": "Class activation map over the marked finding (yellow square = region scored); red pushes toward "
               "malignant, blue toward benign. Each finding is scored by the model trained on the other site only."}, open(OUT, "w"))
    print("wrote", OUT, len(cases))


if __name__ == "__main__":
    main()
