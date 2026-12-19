"""External test of the DMID mammography models on MIAS (UK, 1990s screen-film, digitised at 50 um).

MIAS v1.21 (Suckling et al. 1994): 322 mediolateral-oblique films, left/right pairs of 161 women (odd id = left,
even = right of the same woman). Truth: class (B/M) with centre (origin bottom-left) and radius, in full-resolution
pixels; images are stored sideways (4320 px wide), so they are rotated to portrait before use.
Nothing is fitted on MIAS.
  X1  image level: the app's model (mammo_v1: DMID tiles -> mean-pool LR) on MIAS images; AUC malignant vs rest,
      also per woman (max over her two images) and abnormal vs normal; pointing game on malignant images
  X2  finding level: ROI model fitted on all DMID findings, tested on MIAS findings with a centre (malignant vs benign);
      the radiologist's finding type alone, fitted on DMID, as a reference
Writes results_mammo_mias.md.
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
from us_detect import boot_ci  # noqa: E402

MI = "H:/unicancer-data/mammo/mias"
RAWM = f"{MI}/raw/MIASDBv1.21"
# scale: "1500" = resize the portrait film to 1500 px tall (what the app does with an upload);
#        "phys" = match DMID's physical pixel (DMID 50 um / 4 = 200 um; MIAS is 50 um, so divide by 4)
SCALE_MODE = os.environ.get("MIAS_SCALE", "1500")
OUT = f"{MD.REPO}/results_mammo_mias.md" if SCALE_MODE == "1500" else f"{MD.REPO}/results_mammo_mias_phys.md"
TARGET_H = 1500
T0 = time.time()
P = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)  # noqa: E731


def portrait(img):
    """open a MIAS film, rotate to portrait; return the image and a function mapping truth coords to it."""
    im = Image.open(f"{RAWM}/{img}.pgm").convert("L")
    W, H = im.size  # landscape: W = 4320
    rot = im.transpose(Image.ROTATE_90)  # counter-clockwise: new (x', y') = (y_top, W - 1 - x)

    def tr(x, y_bottom):
        y_top = H - y_bottom
        return y_top, W - 1 - x
    return rot, tr


def load_small(img):
    sub = "png" if SCALE_MODE == "1500" else "png_phys"
    p = f"{MI}/{sub}/{img}.png"
    rot, tr = portrait(img)
    sc = TARGET_H / rot.height if SCALE_MODE == "1500" else 0.25
    if not os.path.exists(p):
        os.makedirs(f"{MI}/{sub}", exist_ok=True)
        # both sides scaled by sc (before 19 Dec 08:10 the phys mode forced the height to 1500 px, stretching films ~1.4x)
        rot.resize((int(round(rot.width * sc)), int(round(rot.height * sc))), Image.BOX).save(p)
    return np.asarray(Image.open(p)), tr, sc, rot


@torch.no_grad()
def main():
    f = pd.read_csv(f"{MI}/mias_findings.csv")
    lab = f.groupby("img").sev.agg(lambda s: "malignant" if (s == "M").any() else "benign" if (s == "B").any() else "normal")
    imgs = sorted(lab.index)
    bundle = joblib.load(MD.MODEL)
    model = bundle["model"]
    net = MD.load_backbone()
    probs, hits, base, tiles_n, means = {}, [], [], [], {}
    roi_F, roi_y, roi_abn = [], [], []
    for k, img in enumerate(imgs):
        a, tr, sc, rot = load_small(img)
        xy = MD.tile_grid(MD.breast_mask(a))
        if not xy:
            m = MD.breast_mask(a); ys, xs = np.where(m)
            xy = [(int(max(0, min(xs.mean() - MD.TILE / 2, a.shape[1] - MD.TILE))), int(max(0, min(ys.mean() - MD.TILE / 2, a.shape[0] - MD.TILE))))]
        F = np.vstack([net(torch.stack([MD.to_tensor(a[y:y + MD.TILE, x:x + MD.TILE]) for x, y in xy[s:s + 32]])).mean(dim=(2, 3)).numpy()
                       for s in range(0, len(xy), 32)])
        probs[img] = float(model.predict_proba(F.mean(0, keepdims=True))[0, 1])
        means[img] = F.mean(0).astype(np.float32)
        tiles_n.append(len(xy))
        rows = f[(f.img == img) & f.x.notna()]
        if lab[img] == "malignant":
            circ = []
            for _, r in rows[rows.sev == "M"].iterrows():
                cx, cy = tr(r.x, r.y)
                circ.append((cx * sc, cy * sc, r.r * sc))
            if circ:
                sc_, lr_ = model.steps[0][1], model.steps[1][1]
                c = ((F - sc_.mean_) @ (lr_.coef_[0] / sc_.scale_)) / len(F)
                h = MD.tile_hits(xy, circ)
                hits.append(h[np.argmax(c)]); base.append(h.mean())
        for _, r in rows[rows.sev.isin(["B", "M"])].iterrows():  # ROI crops at full resolution, same recipe as DMID
            cx, cy = tr(r.x, r.y)
            s = max(2 * r.r * 1.25, 64)
            crop = rot.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((MD.TILE, MD.TILE), Image.BILINEAR)
            roi_F.append(net(MD.to_tensor(np.asarray(crop))[None]).mean(dim=(2, 3))[0].numpy())
            roi_y.append(int(r.sev == "M")); roi_abn.append(r.abn)
        if (k + 1) % 40 == 0:
            P(f"{k+1}/{len(imgs)}")
    df = pd.DataFrame({"img": imgs, "label": [lab[i] for i in imgs], "p": [probs[i] for i in imgs]})
    df["woman"] = df.img.str[3:6].astype(int).add(1) // 2
    df.to_csv(f"{MI}/scores_{SCALE_MODE}.csv", index=False)  # external scores, used by calibrate_lr.py
    np.savez_compressed(f"{MI}/tiles_{SCALE_MODE}_mean.npz", img=np.array(imgs), feats=np.stack([means[i] for i in imgs]))
    y = (df.label == "malignant").astype(int).values
    ci = boot_ci(y, df.p.values)
    w = df.groupby("woman").agg(y=("label", lambda s: int((s == "malignant").any())), p=("p", "max"))
    ab = (df.label != "normal").astype(int).values
    L = ["# Mammography external test: DMID-trained models on MIAS (UK, digitised film)", "",
         f"MIAS: {len(df)} films of {df.woman.nunique()} women; image labels: " + ", ".join(f"{k} {v}" for k, v in df.label.value_counts().items())
         + (". Films rotated to portrait and resized to 1500 px tall (as the app does with uploads)" if SCALE_MODE == "1500" else
            ". Films rotated to portrait and downscaled 4x to DMID's physical pixel size (200 um)") + ", then the same tile pipeline as DMID "
         f"(median {int(np.median(tiles_n))} tiles per image). Nothing was fitted on MIAS.", "",
         "## X1. Image level (app model mammo_v1, trained on all DMID images)", "",
         "| Task | n (pos / neg) | AUC (95% CI) |", "|---|---|---|",
         f"| Cancer in the image (malignant vs normal + benign) | {y.sum()} / {(1-y).sum()} | {roc_auc_score(y, df.p):.3f} ({ci[0]:.3f}-{ci[1]:.3f}) |",
         f"| Per woman (max over left and right) | {int(w.y.sum())} / {int((1-w.y).sum())} | {roc_auc_score(w.y, w.p):.3f} |",
         f"| Any finding vs normal (same score) | {ab.sum()} / {(1-ab).sum()} | {roc_auc_score(ab, df.p):.3f} |", "",
         f"Calls at p >= 0.5: malignant images {np.mean(df.p[y == 1] >= .5):.2f} called cancer; normal images "
         f"{np.mean(df.p[df.label == 'normal'] >= .5):.2f}; benign {np.mean(df.p[df.label == 'benign'] >= .5):.2f}.", "",
         f"Pointing: top tile overlaps the malignant finding in {np.mean(hits):.3f} of {len(hits)} malignant images "
         f"(random breast tile {np.mean(base):.3f}).", ""]
    P("X1", roc_auc_score(y, df.p), roc_auc_score(w.y, w.p))
    # X2 ROI
    R = np.load(f"{MD.DM}/roi_r50.npz", allow_pickle=False)
    fd, _ = MD.meta()
    fr = fd.loc[R["row"]].reset_index(drop=True)
    yd = (fr.cls == "M").astype(int).values
    roi = MD.lr().fit(R["feats"], yd)
    ym, Fm = np.array(roi_y), np.array(roi_F, np.float32)
    pm = roi.predict_proba(Fm)[:, 1]
    oh = OneHotEncoder(handle_unknown="ignore").fit(fr[["abn"]].values)
    typ = LogisticRegression(class_weight="balanced").fit(oh.transform(fr[["abn"]].values), yd)
    # MIAS types are single labels; DMID has combinations such as SPIC+ARCH (unseen combos map to all-zero)
    pt = typ.predict_proba(oh.transform(np.array(roi_abn)[:, None]))[:, 1]
    ci2 = boot_ci(ym, pm)
    L += ["## X2. Finding level (ROI model trained on all DMID findings)", "",
          f"MIAS findings with a centre: {len(ym)} ({ym.sum()} malignant, {(1-ym).sum()} benign).", "",
          "| Predictor | AUC |", "|---|---|",
          f"| ROI image features (LR, fitted on DMID) | {roc_auc_score(ym, pm):.3f} ({ci2[0]:.3f}-{ci2[1]:.3f}) |",
          f"| Radiologist's finding type alone (fitted on DMID) | {roc_auc_score(ym, pt):.3f} |", "",
          "## Caveats", "",
          "- MIAS is 1990s screen-film digitised at 50 um; DMID is modern full-field digital. A drop is expected and is the point of the test.",
          "- Resizing by the long side assumes similar physical pixel sizes; MIAS has some smaller films (suffix s/m), so scale varies.",
          "- 52 malignant images and 161 women: wide confidence intervals.", "",
          f"Runtime {time.time()-T0:.0f} s. Script: scripts/mammo_mias.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    P("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
