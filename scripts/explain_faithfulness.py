"""Are the explanations faithful? Deletion tests for the two image explanations that are not exact by construction.

E1 Ultrasound lesion-ROI CAM (app model v2.1; each hospital scored by its held-out model). For each crop: the CAM on the
   8x8 grid of the 256-px input; blur the 16 cells (25%) the map ranks most toward the predicted class, versus 16
   random cells (5 draws), and re-score. Faithful map -> larger loss of evidence (logit moved toward 0 / the other
   class) when the highlighted cells are removed. Also: the most-supportive cells vs the least-supportive cells.
E2 Lymph-node slides, ABMIL attention (app model, r50). For every metastatic slide (micro/macro): drop the top 1%, 5%,
   10% most-attended patches, versus the same number of random patches, and re-score.
   Also on held-out slides: each centre scored by the model trained without it (slides_attention_maps.py saves
   these; centres whose held-out model is missing are skipped).
E3 Summary of the pointing tests already run (ultrasound CAM in BUSI, mammogram tiles in DMID and MIAS).
E4 Pointing test for slide attention: CAMELYON17's 50 slides with pathologists' tumour outlines (CC0, ASAP XML from
   the public camelyon-dataset bucket). A patch counts as tumour if any of 5x5 points across it falls inside a Tumor
   polygon (and outside Exclusion). Is the most-attended patch tumour? Share of tumour among the top 10? Chance =
   tumour share of the slide's patches. The model never saw the outlines (trained from slide labels only).
Writes results_explanations.md.
"""
import os
import sys
import time

import joblib
import numpy as np
import torch
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("SLIDE_ENC", "r50")
REPO = "D:/git practice/unicancer-ai"
ANN = "H:/unicancer-data/camelyon/annotations"
COORDS = "H:/unicancer-data/camelyon/c17_coords"
OUT = f"{REPO}/results_explanations.md"
T0 = time.time()
P = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)  # noqa: E731


@torch.no_grad()
def e1(n_per=60, k=16, draws=5):
    import us_lodo as U
    from us_detect import load
    from us_extract import MEAN, SIZE, STD, load_backbone
    b = joblib.load(f"{REPO}/app/models/ultrasound_roi_v2.joblib")
    net = load_backbone()
    rng = np.random.default_rng(0)
    rows = []
    for name in U.NAMES:
        r = dict(np.load(f"{U.U}/roi_{name}.npz", allow_pickle=False))
        d = load(name)
        m = b["lodo_models"][name]
        sc, lr = m.steps[0][1], m.steps[1][1]
        w = (lr.coef_[0] / sc.scale_).astype(np.float32)
        b0 = float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())
        y = (d["label"][r["idx"]] == "malignant").astype(int)
        pick = np.concatenate([rng.choice(np.where(y == c)[0], min(n_per // 2, (y == c).sum()), replace=False) for c in (0, 1)])
        for j in pick:
            im = Image.open(str(d["path"][r["idx"][j]])).convert("L").crop(tuple(int(v) for v in r["box"][j])).resize((SIZE, SIZE), Image.BILINEAR)
            blur = im.filter(ImageFilter.GaussianBlur(12))
            a0, bl = np.asarray(im, np.float32), np.asarray(blur, np.float32)

            def score(arr):
                x = np.repeat((arr / 255.0)[..., None], 3, -1)
                x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32))
                A = net(x)[0].numpy()
                return float(A.mean(axis=(1, 2)) @ w + b0), np.tensordot(w, A, axes=1)
            l0, cam = score(a0)
            s = np.sign(l0) or 1.0
            g = cam.shape[0]; cell = SIZE // g
            order = np.argsort(-(s * cam).ravel())  # most supportive of the predicted class first

            def masked(cells):
                arr = a0.copy()
                for c in cells:
                    i, jj = divmod(int(c), g)
                    arr[i * cell:(i + 1) * cell, jj * cell:(jj + 1) * cell] = bl[i * cell:(i + 1) * cell, jj * cell:(jj + 1) * cell]
                return score(arr)[0]
            top = s * (l0 - masked(order[:k]))
            low = s * (l0 - masked(order[-k:]))
            rnd = np.mean([s * (l0 - masked(rng.choice(g * g, k, replace=False))) for _ in range(draws)])
            rows.append((name, y[j], l0, top, low, rnd))
        P("E1", name, len(rows))
    return rows


def slide_models():
    """(cache, app model trained on all centres, {centre: held-out model} for the centres that have one)."""
    import slides_camelyon as S
    ck = torch.load(S.MODEL, weights_only=False, map_location="cpu")
    m = S.ABMIL(); m.load_state_dict(ck["state"]); m.eval()
    mh = {}
    for c in range(5):
        hp = f"H:/unicancer-data/camelyon/abmil_{S.ENC}_loho_c{c}.pt"
        if os.path.exists(hp):
            mh[c] = S.ABMIL(); mh[c].load_state_dict(torch.load(hp, weights_only=True)); mh[c].eval()
    return S.build_cache(S.labels()), m, mh


@torch.no_grad()
def e2(d, m, which=None, fracs=(0.01, 0.05, 0.10), draws=5):
    rng = np.random.default_rng(0)
    rows = []
    sel = np.isin(d["label"], ["micro", "macro"]) & (True if which is None else (d["center"] == which))
    for i in np.where(sel)[0]:
        x = torch.from_numpy(d["P"][d["off"][i]:d["off"][i + 1]].astype(np.float32))
        l0, att = m(x)
        l0 = float(l0); order = np.argsort(-att.numpy())
        res = [str(d["label"][i]), len(x), l0]
        for f in fracs:
            k = max(1, int(round(f * len(x))))
            keep_top = np.sort(order[k:])
            lt = float(m(x[keep_top])[0])
            lr_ = np.mean([float(m(x[np.sort(rng.choice(len(x), len(x) - k, replace=False))])[0]) for _ in range(draws)])
            res += [l0 - lt, l0 - lr_]
        rows.append(res)
    P("E2", "centre", which, len(rows))
    return rows, fracs


def tumour_patches(slide, coords, ps, n=5):
    """bool per patch: any of n x n points across the patch inside a Tumor polygon and not inside Exclusion."""
    import xml.etree.ElementTree as ET
    from matplotlib.path import Path
    f = f"{ANN}/{slide}.xml"
    if not os.path.exists(f):
        return None
    polys = {}
    for a in ET.parse(f).getroot().iter("Annotation"):
        pts = np.array([(float(c.get("X")), float(c.get("Y"))) for c in a.iter("Coordinate")])
        if len(pts) >= 3:
            polys.setdefault(a.get("PartOfGroup"), []).append(pts)
    off = (np.arange(n) + 0.5) / n * ps
    gx, gy = np.meshgrid(off, off)
    pts = (coords[:, None, :].astype(np.float64) + np.c_[gx.ravel(), gy.ravel()][None]).reshape(-1, 2)

    def inside(group):
        out = np.zeros(len(pts), bool)
        for poly in polys.get(group, []):
            lo, hi = poly.min(0), poly.max(0)
            k = np.where((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))[0]
            if len(k):
                out[k[Path(poly).contains_points(pts[k])]] = True
        return out
    return (inside("Tumor") & ~inside("Exclusion")).reshape(len(coords), -1).any(1)


@torch.no_grad()
def e4(d, m, mh):
    import h5py
    from sklearn.metrics import roc_auc_score
    rows = []
    for i, slide in enumerate(d["slide"]):
        slide = str(slide)
        if not os.path.exists(f"{ANN}/{slide}.xml") or not os.path.exists(f"{COORDS}/{slide}.h5"):
            continue
        with h5py.File(f"{COORDS}/{slide}.h5", "r") as f:
            coords = f["coords"][:]
            ps = int(f["coords"].attrs.get("patch_size", 256)) * (2 ** int(f["coords"].attrs.get("patch_level", 0)))
        x = torch.from_numpy(d["P"][d["off"][i]:d["off"][i + 1]].astype(np.float32))
        if len(coords) != len(x):
            P("E4 count mismatch", slide); continue
        t = tumour_patches(slide, coords, ps)
        for name, model in (("app", m), ("held-out", mh.get(int(d["center"][i])))):
            if model is None:
                continue
            lg, att = model(x)
            att = att.numpy().ravel()
            o = np.argsort(-att)
            rows.append({"model": name, "slide": slide, "label": str(d["label"][i]), "centre": int(d["center"][i]),
                         "n": len(x), "p": float(torch.sigmoid(lg)), "tumour_share": float(t.mean()), "top1": bool(t[o[0]]), "top10": float(t[o[:10]].mean()),
                         "auc": float(roc_auc_score(t, att)) if 0 < t.sum() < len(t) else np.nan})
    P("E4", len(rows))
    return rows


def main():
    L = ["# Are the explanations faithful?", "",
         "An explanation is faithful if the parts it highlights really drive the model's output. Removing them should "
         "change the output more than removing the same amount at random.", ""]
    import pandas as pd
    e1csv = f"{REPO}/logs/explain_e1.csv"
    if os.environ.get("EXPLAIN_REUSE_E1") == "1" and os.path.exists(e1csv):  # E1 takes ~11 min and does not change
        t = pd.read_csv(e1csv)
    else:
        t = pd.DataFrame(e1(), columns=["site", "y", "logit", "top", "low", "rnd"])
        t.to_csv(e1csv, index=False)
    L += ["## E1. Ultrasound lesion map (CAM), deletion test", "",
          "Held-out crops (each hospital scored by the model that never saw it), 60 per hospital, half malignant. The 16 of 64 "
          "map cells (25%) that most support the model's call are replaced by a heavy blur of the same image, and the image is re-scored. "
          "Number = how far the logit moved away from the call (larger = more evidence removed).", "",
          "| Hospital | Blur top-16 cells | Blur 16 random cells (mean of 5) | Blur the 16 least supportive cells | Top > random in |", "|---|---|---|---|---|"]
    for site, g in list(t.groupby("site")) + [("all", t)]:
        L.append(f"| {site} | {g.top.mean():.2f} | {g.rnd.mean():.2f} | {g.low.mean():.2f} | {np.mean(g.top > g.rnd):.0%} of {len(g)} crops |")
    d, m, mh = slide_models()
    r2, fr = e2(d, m)
    cols = ["label", "n", "logit"] + [f"{a}{int(f*100)}" for f in fr for a in ("top", "rnd")]
    s = pd.DataFrame(r2, columns=cols)
    sh = pd.DataFrame([r for c, mc in mh.items() for r in e2(d, mc, which=c)[0]], columns=cols) if mh else None
    L += ["", "## E2. Lymph-node slides (attention MIL), deletion test", "",
          f"All {len(s)} metastatic slides (micro or macro), app model (trained on all hospitals). The most-attended patches are "
          "removed from the bag, versus the same number of random patches (mean of 5). Number = drop in the logit (larger = more evidence removed).", "",
          "| Patches removed | Top-attended removed: mean logit drop | Random removed | Slides where the score falls below 0.5 (top / random) |", "|---|---|---|---|"]
    for f in fr:
        k = int(f * 100)
        flip_t = np.mean((s.logit > 0) & (s.logit - s[f"top{k}"] < 0)); flip_r = np.mean((s.logit > 0) & (s.logit - s[f"rnd{k}"] < 0))
        L.append(f"| {k}% | {s[f'top{k}'].mean():.2f} | {s[f'rnd{k}'].mean():.2f} | {flip_t:.0%} / {flip_r:.0%} |")
    if sh is not None and len(sh):
        L += ["", f"Held out: the {len(sh)} metastatic slides of centre{'s' if len(mh) > 1 else ''} {', '.join(map(str, sorted(mh)))}, "
              "each scored by the model trained on the other four centres.", "",
              "| Patches removed | Top-attended removed | Random removed | Below 0.5 after removal (top / random) |", "|---|---|---|---|"]
        for f in fr:
            k = int(f * 100)
            flip_t = np.mean((sh.logit > 0) & (sh.logit - sh[f"top{k}"] < 0)); flip_r = np.mean((sh.logit > 0) & (sh.logit - sh[f"rnd{k}"] < 0))
            L.append(f"| {k}% | {sh[f'top{k}'].mean():.2f} | {sh[f'rnd{k}'].mean():.2f} | {flip_t:.0%} / {flip_r:.0%} |")
    r4 = pd.DataFrame(e4(d, m, mh))
    L += ["", "## E4. Does slide attention point at the tumour? (pathologists' outlines)", "",
          "CAMELYON17 provides tumour outlines for 50 slides (10 per centre). The model was trained from slide labels only and never saw them. "
          "Tumour patch: any part of the 512-px patch inside an outline. Chance = share of the slide's patches that are tumour.", "",
          "| Model | Slides with outlined tumour | Top patch is tumour | Tumour share of top 10 | Chance (tumour share of all patches) | Attention AUC, tumour vs other patches (median) |",
          "|---|---|---|---|---|---|"]
    for name, g in r4.groupby("model", sort=False):
        g = g[g.tumour_share > 0]
        L.append(f"| {'app model (all centres; slide labels only)' if name == 'app' else 'held-out (each centre scored by the model trained on the other four)'} | {len(g)} | "
                 f"{g.top1.mean():.0%} | {g.top10.mean():.0%} | {g.tumour_share.mean():.1%} | {np.nanmedian(g.auc):.3f} |")
    for name in ("app", "held-out"):
        gm = r4[(r4.model == name) & (r4.tumour_share > 0)]
        for lab, g in gm.groupby("label"):
            L.append(f"| {name} model, {lab} slides only | {len(g)} | {g.top1.mean():.0%} | {g.top10.mean():.0%} | {g.tumour_share.mean():.1%} | {np.nanmedian(g.auc):.3f} |")
    h = r4[(r4.model == "held-out") & (r4.tumour_share > 0)]
    if len(h):
        pos, neg = h[h.p >= 0.5], h[h.p < 0.5]
        L += ["", f"Held out, by the model's own call: slides called positive {len(pos)}, top patch tumour in {pos.top1.mean():.0%}; "
              f"slides called negative {len(neg)}, top patch tumour in {neg.top1.mean() if len(neg) else float('nan'):.0%}."]
    r4.to_csv(f"{REPO}/logs/explain_e4_pointing.csv", index=False)
    L += ["", "## E3. Pointing tests (already reported in the module results)", "",
          "| Explanation | Test set | Top region on the lesion | Chance |", "|---|---|---|---|",
          "| Ultrasound CAM, whole-image model (v1) | BUSI, held-out folds | 0.245 | 0.100 |",
          "| Mammogram tile map (mean-pool LR) | DMID, held-out folds | 0.578 | 0.391 |",
          "| Mammogram tile map | MIAS (external film), upload scale / matched 0.2 mm scale | 0.245 / 0.388 | 0.178 / 0.265 |",
          "| Mammogram attention MIL | DMID, held-out folds | 0.461 | 0.391 |", "",
          "## What this means", "",
          "- The tissue-RNA gene contributions, the risk-factor contributions and the mammogram tile contributions are exact decompositions "
          "of linear models: faithful by construction. They are still only as meaningful as the model.",
          "- The deletion tests above check the two image explanations that are not exact once pixels or patches are removed.",
          "- E4 is the strongest test of a map: agreement with a pathologist's outline the model never saw.",
          "- A map can be faithful to the model and still point at the wrong thing. That is the pointing tests' job (E3). The mammogram map "
          "points only weakly at the cancer on film (0.39 vs 0.27 at matched scale), where the model itself also fails.", "",
          f"Runtime {time.time()-T0:.0f} s. Script: scripts/explain_faithfulness.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    P("wrote", OUT)


if __name__ == "__main__":
    main()
