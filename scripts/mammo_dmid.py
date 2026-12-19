"""Mammography (DMID, India): is there a cancer in this mammogram, and where?

Data: DMID (Digital mammography dataset for breast cancer diagnosis research, figshare 2023/24): 510 full-field
digital mammograms (CC/MLO, left/right), each finding with type, class (B benign / M malignant / N not defined),
centre and radius. Labels from Metadata.xlsx (the figshare record); Info.txt inside the image zip is an older label
list and disagrees on 30 findings -> reported, and a sensitivity analysis excludes those images.
No patient ids: consecutive image numbers are the views of one woman (e.g. IMG003-006 = CCLT, CCRT, MLOLT, MLORT),
so all CV groups images into blocks of 20 consecutive numbers (a woman can straddle a block edge only rarely).

  M0  labels and counts; agreement of the two label files
  M1  image level, tiles: image downscaled 4x, 224-px tiles over the breast, frozen ResNet50 (ImageNet) features;
      mean-pool LR (exact per-tile contributions), max-pool LR, gated-attention MIL (PCA-64 inside each fold)
      tasks: A malignant finding vs none (normal + benign), B any finding vs normal
      controls: shuffled labels, breast density alone, view alone; label-file sensitivity
  M1b explanation check: does the top tile (contribution / attention) overlap the malignant finding's circle?
  M2  finding level (ROI): crop around each marked finding (+25% margin), malignant vs benign;
      control: the radiologist's finding type alone (spiculated mass etc.)
Writes results_mammo_dmid.md, app/models/mammo_v1.joblib (task A mean-pool model), app/data/mammo_demo.json.
"""
import base64
import io
import json
import os
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

sys.path.insert(0, os.path.dirname(__file__))
from us_detect import boot_ci  # noqa: E402
from us_extract import MEAN, STD, load_backbone  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
DM = "H:/unicancer-data/mammo/dmid"
RAW = f"{DM}/raw/TIFF Images"
PNG = f"{DM}/png4"
SCALE, TILE, MIN_BREAST = 4, 224, 0.4
REPO = "D:/git practice/unicancer-ai"
OUT = f"{REPO}/results_mammo_dmid.md"
MODEL = f"{REPO}/app/models/mammo_v1.joblib"
DEMO = f"{REPO}/app/data/mammo_demo.json"
T0 = time.time()
P = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)  # noqa: E731


# ---------------------------------------------------------------- labels
def lab_of(s):
    s = pd.Series(list(s))
    return ("malignant" if (s == "M").any() else "normal" if (s == "NORM").all()
            else "benign" if (s == "B").any() else "undefined")


def meta():
    v = pd.read_excel(f"{DM}/Metadata.xlsx", header=None).iloc[31:]
    v = v[v[0].astype(str).str.strip().str.match(r"IMG\d+$")]
    f = pd.DataFrame({"img": v[0].astype(str).str.strip(), "view": v[1].astype(str).str.strip(),
                      "tissue": v[2].astype(str).str.strip(), "abn": v[3].astype(str).str.replace(" ", "").str.strip(),
                      "cls": v[4].astype(str).str.strip().replace("nan", "NORM"),
                      "x": pd.to_numeric(v[5], errors="coerce"), "y": pd.to_numeric(v[6], errors="coerce"),
                      "r": pd.to_numeric(v[7], errors="coerce")}).reset_index(drop=True)
    info = {}
    for line in open(f"{RAW}/Info.txt", encoding="utf-8", errors="replace"):
        t = line.split()
        if t and re.match(r"IMG\d+$", t[0]):
            info.setdefault(t[0], []).append(t[3] if len(t) > 3 else "NORM")
    im = f.groupby("img").agg(view=("view", "first"), tissue=("tissue", "first"), cls=("cls", lab_of)).reset_index()
    im = im.rename(columns={"cls": "label"})
    im["label_info"] = [lab_of(info.get(i, ["NORM"])) for i in im.img]
    im["num"] = im.img.str[3:].astype(int)
    im["block"] = im.num // 20
    im = im[[os.path.exists(f"{RAW}/{i}.tif") for i in im.img]].sort_values("num").reset_index(drop=True)
    return f, im


# ---------------------------------------------------------------- images and tiles
def small(img):
    p = f"{PNG}/{img}.png"
    if os.path.exists(p):
        return np.asarray(Image.open(p))
    im = Image.open(f"{RAW}/{img}.tif").convert("L")
    s = im.resize((im.width // SCALE, im.height // SCALE), Image.BOX)
    os.makedirs(PNG, exist_ok=True)
    s.save(p)
    return np.asarray(s)


def breast_mask(a):
    m = ndimage.binary_opening(a > 20, iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    return lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))


def tile_grid(m):
    H, W = m.shape
    return [(x, y) for y in range(0, H - TILE + 1, TILE) for x in range(0, W - TILE + 1, TILE)
            if m[y:y + TILE, x:x + TILE].mean() >= MIN_BREAST]


def to_tensor(a):
    a = np.repeat((a.astype(np.float32) / 255.0)[..., None], 3, -1)
    return torch.from_numpy(((a - MEAN) / STD).transpose(2, 0, 1).copy())


@torch.no_grad()
def tile_feats(im, net):
    path = f"{DM}/tiles_r50.npz"
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=False))
    F, IDX, XY = [], [], []
    for i, img in enumerate(im.img):
        a = small(img)
        xy = tile_grid(breast_mask(a))
        if not xy:  # tiny breast: take the single best tile
            m = breast_mask(a); ys, xs = np.where(m)
            xy = [(int(max(0, min(xs.mean() - TILE / 2, a.shape[1] - TILE))), int(max(0, min(ys.mean() - TILE / 2, a.shape[0] - TILE))))]
        for s in range(0, len(xy), 32):
            batch = torch.stack([to_tensor(a[y:y + TILE, x:x + TILE]) for x, y in xy[s:s + 32]])
            F.append(net(batch).mean(dim=(2, 3)).numpy().astype(np.float16))
        IDX += [i] * len(xy); XY += xy
        if (i + 1) % 25 == 0:
            P(f"tiles {i+1}/{len(im)} ({len(IDX)} tiles)")
    out = {"feats": np.vstack(F), "img_idx": np.array(IDX), "xy": np.array(XY), "img": np.array(im.img.tolist())}
    np.savez_compressed(path, **out)
    return out


@torch.no_grad()
def roi_feats(f, net, margin=0.25):
    path = f"{DM}/roi_r50.npz"
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=False))
    rows = f[f.cls.isin(["B", "M"]) & f.r.notna() & f.r.gt(0)]
    F, keep, cache = [], [], {}
    for k, (ri, r) in enumerate(rows.iterrows()):
        if r.img not in cache:
            cache = {}  # free the previous image first (a full DMID TIFF is ~114 MB as RGBA)
            cache[r.img] = Image.open(f"{RAW}/{r.img}.tif")
        s = max(2 * r.r * (1 + margin), 64)
        box = (int(r.x - s / 2), int(r.y - s / 2), int(r.x + s / 2), int(r.y + s / 2))
        a = np.asarray(cache[r.img].crop(box).convert("L").resize((TILE, TILE), Image.BILINEAR))
        F.append(net(to_tensor(a)[None]).mean(dim=(2, 3))[0].numpy())
        keep.append(ri)
        if (k + 1) % 50 == 0:
            P(f"roi {k+1}/{len(rows)}")
    out = {"feats": np.array(F, np.float32), "row": np.array(keep)}
    np.savez_compressed(path, **out)
    return out


# ---------------------------------------------------------------- models
def lr(alpha=100.0):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=5000))


def pooled(T, idx_imgs, how):
    F, ii = T["feats"].astype(np.float32), T["img_idx"]
    fn = np.mean if how == "mean" else np.max
    return np.array([fn(F[ii == i], axis=0) for i in idx_imgs])


def tile_contrib(model, T, i):
    """exact per-tile contribution to the mean-pool LR logit (sums to logit - intercept)."""
    sc, m = model.steps[0][1], model.steps[1][1]
    w = m.coef_[0] / sc.scale_
    Fi = T["feats"][T["img_idx"] == i].astype(np.float32)
    return ((Fi - sc.mean_) @ w) / len(Fi)


class GatedMIL(nn.Module):
    def __init__(self, d=64, h=32):
        super().__init__()
        self.a, self.b, self.c = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, 1)
        self.out = nn.Linear(d, 1)
        self.drop = nn.Dropout(0.25)

    def forward(self, x):
        att = torch.softmax(self.c(torch.tanh(self.a(x)) * torch.sigmoid(self.b(x))).squeeze(-1), 0)
        return self.out(self.drop(att @ x)).squeeze(), att


def mil_fit_score(Ztr, ytr, Zte, epochs=30, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = GatedMIL(Ztr[0].shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=5e-4, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32))
    for _ in range(epochs):
        m.train()
        for k in rng.permutation(len(Ztr)):
            logit, _ = m(torch.from_numpy(Ztr[k]))
            loss = lossf(logit, torch.tensor(float(ytr[k])))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        res = [m(torch.from_numpy(z)) for z in Zte]
    return np.array([float(torch.sigmoid(r[0])) for r in res]), [r[1].numpy() for r in res]


def circles(f, img, cls=("M",)):
    r = f[(f.img == img) & f.cls.isin(cls) & f.r.notna()]
    return [(x / SCALE, y / SCALE, rr / SCALE) for x, y, rr in zip(r.x, r.y, r.r)]


def tile_hits(xy, circ):
    """for each tile (x, y), does it overlap any circle (cx, cy, r) (all at the 1/4 scale)?"""
    out = []
    for x, y in xy:
        hit = False
        for cx, cy, r in circ:
            dx = max(x - cx, 0, cx - (x + TILE)); dy = max(y - cy, 0, cy - (y + TILE))
            hit |= dx * dx + dy * dy <= r * r
        out.append(hit)
    return np.array(out, bool)


def cv_image(T, y, groups, idx_imgs, kinds, reps=3, seed0=0, collect=False):
    """grouped CV for one image-level task. returns {kind: [auc per repeat]}, oof (repeat 0), extras."""
    res = {k: [] for k in kinds}
    oof = {k: np.zeros(len(y)) for k in kinds}
    att = {}
    contrib = {}
    for rep in range(reps):
        cur = {k: np.zeros(len(y)) for k in kinds}
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed0 + rep).split(idx_imgs, y, groups):
            if "mean-pool LR" in kinds:
                Xtr, Xte = pooled(T, idx_imgs[tr], "mean"), pooled(T, idx_imgs[te], "mean")
                m = lr().fit(Xtr, y[tr]); cur["mean-pool LR"][te] = m.predict_proba(Xte)[:, 1]
                if collect and rep == 0:
                    for i in idx_imgs[te]:
                        contrib[i] = tile_contrib(m, T, i)
            if "max-pool LR" in kinds:
                m = lr().fit(pooled(T, idx_imgs[tr], "max"), y[tr])
                cur["max-pool LR"][te] = m.predict_proba(pooled(T, idx_imgs[te], "max"))[:, 1]
            if "attention MIL" in kinds:
                F, ii = T["feats"].astype(np.float32), T["img_idx"]
                trt = np.isin(ii, idx_imgs[tr])
                pca = make_pipeline(StandardScaler(), PCA(64, random_state=0)).fit(F[trt])
                Z = {i: pca.transform(F[ii == i]).astype(np.float32) for i in idx_imgs}
                p, a = mil_fit_score([Z[i] for i in idx_imgs[tr]], y[tr], [Z[i] for i in idx_imgs[te]], seed=rep)
                cur["attention MIL"][te] = p
                if collect and rep == 0:
                    for i, aa in zip(idx_imgs[te], a):
                        att[i] = aa
        for k in kinds:
            res[k].append(roc_auc_score(y, cur[k]))
            if rep == 0:
                oof[k] = cur[k]
    return res, oof, contrib, att


def fmt(aucs):
    return f"{np.mean(aucs):.3f} ± {np.std(aucs):.3f}" if len(aucs) > 1 else f"{aucs[0]:.3f}"


def render(a, T, i, values, circ_m, circ_b, width=300):
    """downscaled mammogram with per-tile colour (red = toward cancer, blue = away) and, separately, finding circles."""
    sc = width / a.shape[1]
    base = Image.fromarray(a).resize((width, int(a.shape[0] * sc)), Image.BILINEAR).convert("RGB")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    xy = T["xy"][T["img_idx"] == i]
    lim = max(np.abs(values).max(), 1e-9)
    for (x, y), v in zip(xy, values):
        al = int(150 * min(abs(v) / lim, 1))
        col = (220, 40, 30, al) if v > 0 else (30, 90, 220, al)
        d.rectangle([x * sc, y * sc, (x + TILE) * sc - 1, (y + TILE) * sc - 1], fill=col)
    out = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    with_c = out.copy(); dc = ImageDraw.Draw(with_c)
    for circ, col in [(circ_m, (255, 230, 0)), (circ_b, (0, 255, 120))]:
        for cx, cy, r in circ:
            dc.ellipse([(cx - r) * sc, (cy - r) * sc, (cx + r) * sc, (cy + r) * sc], outline=col, width=2)

    def url(im):
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return url(out), url(with_c)


# ---------------------------------------------------------------- main
def main():
    f, im = meta()
    P("images", len(im), im.label.value_counts().to_dict())
    net = load_backbone()
    T = tile_feats(im, net)
    P("tiles", T["feats"].shape)
    R = roi_feats(f, net)
    P("roi", R["feats"].shape)
    nt = np.bincount(T["img_idx"], minlength=len(im))
    L = ["# Mammography (DMID, India): is there a cancer in this mammogram, and where?", "",
         f"DMID: {len(im)} digital mammograms (CC and MLO views). Image label from the findings in Metadata.xlsx: "
         + ", ".join(f"{k} {v}" for k, v in im.label.value_counts().items()) + ". "
         "'Undefined' images (findings of class N only) are left out of the cancer task.", "",
         f"Tiles: image downscaled {SCALE}x (to about 1188 x 1500 px), 224-px tiles over the breast (>= {MIN_BREAST:.0%} breast), "
         f"frozen ResNet50 (ImageNet) features; {len(T['img_idx'])} tiles, median {int(np.median(nt))} per image. "
         "Cross-validation: 5-fold x 3 repeats, grouped in blocks of 20 consecutive image numbers (the views of one woman are consecutive).", ""]
    # ---- M0 label agreement
    agree = (im.label == im.label_info).mean()
    dis = im[im.label != im.label_info]
    L += ["## M0. Label files", "",
          f"Metadata.xlsx vs the older Info.txt: image labels agree for {agree:.1%} of images; {len(dis)} images differ "
          f"(mostly 'not defined' in Info.txt that Metadata.xlsx calls malignant). Analyses use Metadata.xlsx; a sensitivity "
          "row drops the disagreeing images.", ""]
    # ---- M1 image-level tasks
    kinds = ["mean-pool LR", "max-pool LR", "attention MIL"]
    tasks = {"A. cancer in the image (malignant vs normal + benign)": im.label.isin(["malignant", "benign", "normal"]),
             "B. any finding vs normal": im.label.notna()}
    L += ["## M1. Image level", "", "| Task | n (pos / neg) | Mean-pool LR | Max-pool LR | Attention MIL |", "|---|---|---|---|---|"]
    keep_oof = {}
    for name, sel in tasks.items():
        idx = np.where(sel.values)[0]
        y = (im.label.values[idx] == "malignant").astype(int) if name.startswith("A") else (im.label.values[idx] != "normal").astype(int)
        res, oof, contrib, att = cv_image(T, y, im.block.values[idx], idx, kinds, collect=name.startswith("A"))
        L.append(f"| {name} | {y.sum()} / {(1-y).sum()} | " + " | ".join(fmt(res[k]) for k in kinds) + " |")
        P(name, {k: fmt(v) for k, v in res.items()})
        if name.startswith("A"):
            keep_oof = dict(idx=idx, y=y, oof=oof, contrib=contrib, att=att)
    # controls for task A
    idx, y = keep_oof["idx"], keep_oof["y"]
    g = im.block.values[idx]
    rng = np.random.default_rng(0)
    sh, _, _, _ = cv_image(T, rng.permutation(y), g, idx, ["mean-pool LR"], reps=1)
    oh = OneHotEncoder(handle_unknown="ignore")
    dens = np.zeros(len(y)); view = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(idx, y, g):
        for col, store in [("tissue", dens), ("view", view)]:
            X = oh.fit(im[[col]].values[idx[tr]]).transform(im[[col]].values[idx])
            store[te] = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    ok = np.isin(idx, np.where(im.label == im.label_info)[0])
    res2, _, _, _ = cv_image(T, y[ok], g[ok], idx[ok], ["mean-pool LR"], reps=3)
    ci = boot_ci(y, keep_oof["oof"]["mean-pool LR"])
    L += ["", "Controls for task A (mean-pool LR unless stated):", "",
          f"- 95% CI of the repeat-0 out-of-fold AUC: {roc_auc_score(y, keep_oof['oof']['mean-pool LR']):.3f} ({ci[0]:.3f}-{ci[1]:.3f})",
          f"- shuffled labels: {sh['mean-pool LR'][0]:.3f}",
          f"- breast density alone (F / G / D): {roc_auc_score(y, dens):.3f}; view alone (CC/MLO, left/right): {roc_auc_score(y, view):.3f}",
          f"- only images where both label files agree (n={ok.sum()}): {fmt(res2['mean-pool LR'])}", ""]
    # ---- M1b pointing
    hits_c, hits_a, base = [], [], []
    for i in idx[y == 1]:
        circ = circles(f, im.img[i])
        if not circ or i not in keep_oof["contrib"]:
            continue
        xy = T["xy"][T["img_idx"] == i]
        h = tile_hits(xy, circ)
        hits_c.append(h[np.argmax(keep_oof["contrib"][i])])
        hits_a.append(h[np.argmax(keep_oof["att"][i])] if i in keep_oof["att"] else np.nan)
        base.append(h.mean())
    L += ["## M1b. Does the explanation point at the cancer? (held-out malignant images)", "",
          f"Top tile overlaps a malignant finding's circle: mean-pool contribution map {np.mean(hits_c):.3f}, "
          f"attention MIL {np.nanmean(hits_a):.3f}; a random breast tile would hit {np.mean(base):.3f} "
          f"(n = {len(hits_c)} images).", ""]
    P("pointing", np.mean(hits_c), np.nanmean(hits_a), np.mean(base))
    # ---- M2 ROI
    fr = f.loc[R["row"]].reset_index(drop=True)
    yr = (fr.cls == "M").astype(int).values
    blk = fr.img.str[3:].astype(int).values // 20
    pr, pt = np.zeros(len(yr)), np.zeros(len(yr))
    aucs = []
    for rep in range(3):
        cur = np.zeros(len(yr))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(R["feats"], yr, blk):
            cur[te] = lr().fit(R["feats"][tr], yr[tr]).predict_proba(R["feats"][te])[:, 1]
            if rep == 0:
                X = oh.fit(fr[["abn"]].values[tr]).transform(fr[["abn"]].values)
                pt[te] = LogisticRegression(class_weight="balanced").fit(X[tr], yr[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(yr, cur))
        if rep == 0:
            pr = cur
    ci = boot_ci(yr, pr)
    both = np.zeros(len(yr))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(R["feats"], yr, blk):
        q = np.clip(pr, 1e-6, 1 - 1e-6)
        Xt = np.c_[np.log(q / (1 - q))[:, None], oh.fit(fr[["abn"]].values[tr]).transform(fr[["abn"]].values).toarray()]
        both[te] = LogisticRegression(class_weight="balanced").fit(Xt[tr], yr[tr]).predict_proba(Xt[te])[:, 1]
    L += ["## M2. Finding level: is this marked finding malignant? (ROI crop, +25% margin)", "",
          f"n = {len(yr)} findings ({yr.sum()} malignant, {(1-yr).sum()} benign).", "",
          "| Predictor | AUC |", "|---|---|",
          f"| ROI image features (LR) | {fmt(aucs)} (repeat 0: {roc_auc_score(yr, pr):.3f}, 95% CI {ci[0]:.3f}-{ci[1]:.3f}) |",
          f"| Radiologist's finding type alone (CIRC / SPIC / MISC / CALC / ARCH / ASYM) | {roc_auc_score(yr, pt):.3f} |",
          f"| Both (type + image score, stacked; same folds, indicative) | {roc_auc_score(yr, both):.3f} |", ""]
    P("roi", fmt(aucs), roc_auc_score(yr, pt))
    # ---- final model + demo
    final = lr().fit(pooled(T, idx, "mean"), y)
    joblib.dump({"model": final, "version": "mammo-v1-dmid-r50-meanpool-lr", "backbone": "resnet50.a1_in1k", "scale": SCALE,
                 "tile": TILE, "min_breast": MIN_BREAST, "oof": {"y": y.tolist(), "p": keep_oof["oof"]["mean-pool LR"].tolist()},
                 "note": "internal grouped CV only (one hospital); scale assumes DMID resolution (about 4750 x 6000 px)"}, MODEL, compress=3)
    rng = np.random.default_rng(3)
    pick = []
    for lab, k in [("malignant", 10), ("benign", 5), ("normal", 5)]:
        cand = [i for i in idx if im.label[i] == lab and i in keep_oof["contrib"]]
        pick += list(rng.choice(cand, min(k, len(cand)), replace=False))
    demo = []
    pos = {i: k for k, i in enumerate(idx)}
    for i in pick:
        a = small(im.img[i])
        u, uc = render(a, T, i, keep_oof["contrib"][i], circles(f, im.img[i]), circles(f, im.img[i], ("B",)))
        demo.append({"id": im.img[i], "view": im.view[i], "density": im.tissue[i], "label": im.label[i],
                     "score": round(float(keep_oof["oof"]["mean-pool LR"][pos[i]]), 4), "map": u, "map_truth": uc,
                     "n_tiles": int((T["img_idx"] == i).sum())})
    os.makedirs(os.path.dirname(DEMO), exist_ok=True)
    with open(DEMO, "w") as fh:
        json.dump({"summary": L[2:5], "cases": demo,
                   "method": "Each tile's colour is its exact contribution to the score (mean-pool logistic regression on frozen "
                             "ResNet50 tile features): red pushes toward cancer, blue away. Scores are out-of-fold: the model "
                             "that scored an image never saw that image's block of 20 images."}, fh)
    L += ["## Caveats", "", "- One hospital (DMID, India); internal grouped cross-validation only. No external mammography test yet.",
          "- No patient ids: grouping by blocks of consecutive images is a best effort against same-woman leakage.",
          "- Downscaling by 4 hides most microcalcifications; the tile model sees masses and density patterns.",
          "- Finding-level (M2) needs a reader to mark the finding first.", "",
          f"Runtime {time.time()-T0:.0f} s. Script: scripts/mammo_dmid.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    P("wrote", OUT, MODEL, DEMO)


if __name__ == "__main__":
    sys.exit(main())
