"""Ultrasound lesion finder: where is the lesion? (so a reader no longer has to draw the box)

Until now the ultrasound module scored a lesion that a reader had marked. This script trains a small lesion-segmentation
head on frozen ImageNet ResNet50 features. On each hospital in turn it tests a finder that never saw that hospital.

  L0  cache: ResNet50 (timm resnet50.a1_in1k, the lesion classifier's backbone) layer3 maps of the whole image resized
      to 384 x 384 -> 1024 x 24 x 24, float16, H:/unicancer-data/ultrasound/l3full_<name>.npy; the radiologist's mask
      reduced to the same 24 x 24 grid (fraction of each cell inside the lesion).
  L1  per held-out hospital: PCA to 256 whitened channels, fitted on the training hospitals' cells only; head = 1x1 conv
      to 64, 3x3 convs (dilation 1, 2, 4), 1x1 conv -> lesion logit per cell; loss = BCE + soft Dice; 20 epochs,
      AdamW 1e-3 with cosine decay, weight decay 1e-4, batch 32, horizontal flips, each hospital weighted equally,
      seed 0. All settings were fixed before any result was seen; nothing is tuned on the held-out hospital.
  L2  box: lesion probability upsampled x4; threshold 0.5 (half the maximum if nothing reaches 0.5); the connected
      region with the largest probability mass; its bounding box in image pixels.
      Metrics on the held-out hospital's lesion images: IoU with the radiologist's lesion box; share with IoU >= 0.5
      and >= 0.3; whether the most likely cell overlaps the lesion (pointing; chance = lesion share of the grid).
      BUSI normal images: the maximum lesion probability as a 'lesion present' score.
  L3  end to end: crop the found box exactly as a reader's box is cropped (square, 25% margin) and score it with the
      lesion classifier that never saw that hospital (app bundle ultrasound_roi_v2.1, lodo_models). Patient-level AUC,
      compared with the same classifier on the radiologist's box; paired bootstrap of the difference over patients.
Writes results_ultrasound_localise.md, logs/us_localise_images.csv and app/models/us_localiser_v1.pt (finder trained
on all three hospitals, plus the three held-out finders used for demo cases).
Dry run: US_LOC_DRY=30 uses 30 images per hospital, 2 epochs, separate cache files.
"""
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from ultrasound import square_box  # noqa: E402
from us_localiser import G, H, K, S, Head, find_box, layer3, tensor  # noqa: E402
from us_detect import load  # noqa: E402
from us_extract import SIZE, load_backbone  # noqa: E402

U = "H:/unicancer-data/ultrasound"
ROOT = "D:/git practice/unicancer-ai"
DRY = int(os.environ.get("US_LOC_DRY", "0"))
OUT = f"{ROOT}/results_ultrasound_localise{'_dry' if DRY else ''}.md"
CSV = f"{ROOT}/logs/us_localise_images{'_dry' if DRY else ''}.csv"
MODEL = f"{ROOT}/app/models/us_localiser_v1{'_dry' if DRY else ''}.pt"
CLS = f"{ROOT}/app/models/ultrasound_roi_v2.joblib"
NAMES = {"busi": "BUSI (Egypt)", "breast": "BrEaST (Poland)", "busbra": "BUS-BRA (Brazil)"}
EPOCHS, LR, WD, BS, SEED, THR = (2 if DRY else 20), 1e-3, 1e-4, 32, 0, 0.5
T0 = time.time()
torch.set_num_threads(int(os.environ.get("US_LOC_THREADS", "2")))


def P(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def read_mask(mp, size):
    """radiologist's mask (union with BUSI's extra '_mask_1' files), resized to the image if needed; None if absent."""
    if not mp or mp == "nan" or not os.path.exists(mp):
        return None
    m = Image.open(mp).convert("L")
    base, ext = os.path.splitext(mp)
    extra = [f"{base}_{k}{ext}" for k in range(1, 5) if os.path.exists(f"{base}_{k}{ext}")]
    m = np.asarray(m.resize(size, Image.NEAREST) if m.size != size else m) > 0
    for q in extra:
        e = Image.open(q).convert("L")
        m = m | (np.asarray(e.resize(size, Image.NEAREST) if e.size != size else e) > 0)
    return m


def subset(d):
    """dry run: a fixed random subset with lesions and (for BUSI) normals."""
    if not DRY:
        return np.arange(len(d["path"]))
    return np.sort(np.random.default_rng(1).choice(len(d["path"]), DRY, replace=False))


def cache(name, net):
    """-> (meta dict, layer3 memmap). Meta: image index, label, group, size, lesion box, grid target, has-mask."""
    d = load(name)
    sel = subset(d)
    tag = "l3dry" if DRY else "l3full"
    fp, mp = f"{U}/{tag}_{name}.npy", f"{U}/{tag}_{name}_meta.npz"
    if os.path.exists(mp) and os.path.exists(fp):
        return dict(np.load(mp, allow_pickle=False)), np.load(fp, mmap_mode="r")
    n = len(sel)
    X = np.lib.format.open_memmap(fp + ".part", mode="w+", dtype=np.float16, shape=(n, 1024, G, G))
    T = np.zeros((n, G, G), np.float32)
    box = np.full((n, 4), -1, np.int32)
    wh = np.zeros((n, 2), np.int32)
    has = np.zeros(n, bool)
    batch, rows = [], []
    for r, i in enumerate(sel):
        im = Image.open(str(d["path"][i]))
        wh[r] = im.size
        m = read_mask(str(d["mask"][i]), im.size)
        if m is not None and m.any():
            ys, xs = np.where(m)
            box[r] = [xs.min(), ys.min(), xs.max(), ys.max()]
            has[r] = True
            ms = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((S, S), Image.NEAREST), np.float32) / 255
            T[r] = ms.reshape(G, S // G, G, S // G).mean(axis=(1, 3))
        batch.append(tensor(im, S)); rows.append(r)
        if len(batch) == 8 or r == n - 1:
            with torch.no_grad():
                X[rows] = layer3(net, torch.stack(batch)).numpy().astype(np.float16)
            batch, rows = [], []
        if (r + 1) % 200 == 0:
            P(f"L0 {name} {r + 1}/{n}")
    X.flush()
    del X
    os.replace(fp + ".part", fp)
    meta = {"idx": sel, "label": d["label"][sel], "group": d["group"][sel], "wh": wh, "box": box, "T": T, "has": has}
    np.savez(mp, **meta)
    return meta, np.load(fp, mmap_mode="r")


def usable(meta):
    """training/evaluation images: normal images (empty target) and lesion images with a mask."""
    return np.where((meta["label"] == "normal") | meta["has"])[0]


def fit_pca(parts):
    """exact covariance over every cell of the training images (streamed), top K eigenvectors, whitening scales."""
    C = np.zeros((1024, 1024)); s = np.zeros(1024); n = 0
    for X, idx in parts:
        for j in range(0, len(idx), 32):
            a = np.asarray(X[idx[j:j + 32]], np.float32).transpose(0, 2, 3, 1).reshape(-1, 1024)
            C += a.T @ a; s += a.sum(0, dtype=np.float64); n += len(a)
    mu = s / n
    C = C / n - np.outer(mu, mu)
    w, V = np.linalg.eigh(C)
    w, V = w[::-1][:K], V[:, ::-1][:, :K]
    return mu.astype(np.float32), V.astype(np.float32), np.sqrt(np.maximum(w, 1e-8)).astype(np.float32), float(w.sum() / np.trace(C))


def project(X, idx, pca):
    mu, V, sd = pca[:3]
    out = np.zeros((len(idx), K, G, G), np.float16)
    for j in range(0, len(idx), 32):
        a = np.asarray(X[idx[j:j + 32]], np.float32).transpose(0, 2, 3, 1) - mu
        out[j:j + len(a)] = ((a @ V) / sd).transpose(0, 3, 1, 2)
    return out


def train(Z, T, site):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    m = Head()
    n = len(Z)
    steps = max(n // BS, 1)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps)
    pos = float(T.mean())
    pw = torch.tensor(min((1 - pos) / max(pos, 1e-6), 10.0))
    p = np.array([1.0 / (site == s).sum() for s in site]); p /= p.sum()  # each hospital weighted equally
    for ep in range(EPOCHS):
        order = rng.choice(n, size=steps * BS, p=p)
        m.train(); tot = 0.0
        for b in range(steps):
            j = order[b * BS:(b + 1) * BS]
            z, t = torch.from_numpy(Z[j].astype(np.float32)), torch.from_numpy(T[j])
            f = torch.from_numpy(rng.random(len(j)) < 0.5)
            z[f], t[f] = z[f].flip(-1), t[f].flip(-1)
            lo = m(z)
            loss = Fnn.binary_cross_entropy_with_logits(lo, t, pos_weight=pw)
            les = t.flatten(1).sum(1) > 0
            if les.any():
                pr = torch.sigmoid(lo)
                inter = (pr * t).flatten(1).sum(1)
                den = pr.flatten(1).sum(1) + t.flatten(1).sum(1)
                loss = loss + (1 - (2 * inter + 1) / (den + 1))[les].mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            tot += float(loss.detach())
        if ep in (0, EPOCHS // 2, EPOCHS - 1):
            P(f"   epoch {ep + 1}/{EPOCHS} loss {tot / steps:.3f}")
    return m.eval()


def predict(m, Z):
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(m(torch.from_numpy(Z[j:j + 64].astype(np.float32)))).numpy()
                               for j in range(0, len(Z), 64)])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    return inter / ((a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter)


def crop_feats(net, path, box):
    im = Image.open(path).convert("L").crop(square_box(box, 0.25))
    with torch.no_grad():
        return net(tensor(im, SIZE)[None])[0].mean(dim=(1, 2)).numpy()


def paired_boot(y, p1, p2, n=1000, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    return np.percentile(v, [2.5, 97.5])


def pack(m, pca):
    return {"mu": torch.from_numpy(pca[0]), "V": torch.from_numpy(pca[1]), "sd": torch.from_numpy(pca[2]),
            "state": {k: v.clone() for k, v in m.state_dict().items()}}


def main():
    net = load_backbone()
    D = {}
    for n in NAMES:
        D[n] = cache(n, net)
        meta = D[n][0]
        P(f"L0 {n}: {len(meta['idx'])} images, {int(meta['has'].sum())} with a lesion mask, "
          f"{int((meta['label'] == 'normal').sum())} normal")
    cls = joblib.load(CLS)
    roi = {n: np.load(f"{U}/roi_{n}.npz") for n in NAMES}
    rows, bundles, e2e, loc = [], {}, {}, {}
    for test in list(NAMES) + ["all"]:
        trains = [n for n in NAMES if n != test]
        P(f"L1 held out: {test}; train {trains}")
        parts = [(D[t][1], usable(D[t][0])) for t in trains]
        pca = fit_pca(parts)
        P(f"   PCA {K} channels keep {pca[3]:.1%} of the variance")
        Z = np.concatenate([project(X, idx, pca) for X, idx in parts])
        T = np.concatenate([D[t][0]["T"][idx] for t, (_, idx) in zip(trains, parts)])
        site = np.concatenate([np.full(len(idx), t) for t, (_, idx) in zip(trains, parts)])
        m = train(Z, T, site)
        del Z
        bundles[test] = pack(m, pca)
        if test == "all":
            break
        meta, X = D[test]
        ev = usable(meta)
        prob = predict(m, project(X, ev, pca))
        d = load(test)
        rmap = {int(i): k for k, i in enumerate(roi[test]["idx"])}
        model = cls["lodo_models"][test]
        for k, r in enumerate(ev):
            b, mx = find_box(prob[k], meta["wh"][r])
            pk = np.unravel_index(np.argmax(prob[k]), prob[k].shape)
            row = {"site": test, "i": int(meta["idx"][r]), "group": str(meta["group"][r]), "label": str(meta["label"][r]),
                   "max_p": mx, "box": [round(float(v), 1) for v in b], "has": bool(meta["has"][r])}
            if meta["has"][r]:
                row.update(iou=iou(b, meta["box"][r]), point=bool(meta["T"][r][pk] > 0), chance=float((meta["T"][r] > 0).mean()))
                j = rmap.get(int(meta["idx"][r]))
                if j is not None and meta["label"][r] != "normal":
                    f_auto = crop_feats(net, str(d["path"][meta["idx"][r]]), b)
                    row.update(p_auto=float(model.predict_proba(f_auto[None])[0, 1]),
                               p_manual=float(model.predict_proba(roi[test]["feats"][j][None])[0, 1]))
            rows.append(row)
            if (k + 1) % 200 == 0:
                P(f"   scored {k + 1}/{len(ev)}")
        df = pd.DataFrame([r for r in rows if r["site"] == test])
        les = df[df.has]
        loc[test] = les
        e = les.dropna(subset=["p_auto"]).copy()
        e["y"] = (e.label == "malignant").astype(int)
        pt = e.groupby("group").agg(y=("y", "max"), a=("p_auto", "mean"), mn=("p_manual", "mean"), iou=("iou", "mean"))
        e2e[test] = pt
        P(f"   {test}: median IoU {les.iou.median():.2f}, IoU>=0.5 {np.mean(les.iou >= 0.5):.1%}, pointing {les.point.mean():.1%}"
          + (f"; AUC manual {roc_auc_score(pt.y, pt.mn):.3f} auto {roc_auc_score(pt.y, pt.a):.3f}" if pt.y.nunique() == 2 else ""))
    torch.save({"version": "us-localiser-v1-resnet50l3-pca256", "backbone": "resnet50.a1_in1k", "S": S, "G": G, "K": K,
                "H": H, "thr": THR, "models": bundles}, MODEL)
    pd.DataFrame(rows).to_csv(CSV, index=False)
    write(D, loc, e2e, pd.DataFrame(rows))


def write(D, loc, e2e, all_rows):
    L = [f"# Ultrasound lesion finder{' (DRY RUN)' if DRY else ''}: can the system find the lesion itself?", "",
         "Until now a reader had to draw a box around the lesion. Here a small segmentation head on frozen ResNet50 "
         "features (layer3, 384 px input, 24 x 24 grid, PCA 256 fitted on the training hospitals) finds it. Every number "
         "below is on a hospital the finder never saw (trained on the other two). Settings were fixed in advance: "
         f"{EPOCHS} epochs, AdamW 1e-3, BCE + Dice, threshold {THR}.", "",
         "## Where is the lesion? (lesion images, against the radiologist's outline)", "",
         "| Held-out hospital | Lesion images | Median IoU with the radiologist's box | IoU ≥ 0.5 | IoU ≥ 0.3 | Most likely cell on the lesion (chance) | Nothing above 0.5 |",
         "|---|---|---|---|---|---|---|"]
    for t, les in loc.items():
        L.append(f"| {NAMES[t]} | {len(les)} | {les.iou.median():.2f} | {np.mean(les.iou >= 0.5):.0%} | {np.mean(les.iou >= 0.3):.0%} | "
                 f"{les.point.mean():.0%} ({les.chance.mean():.0%}) | {np.mean(les.max_p < THR):.0%} |")
    b = all_rows[all_rows.site == "busi"]
    if len(b) and (b.label == "normal").any() and b.has.any():
        y = (b.label != "normal").astype(int)
        L += ["", "## Is there a lesion at all? (BUSI, the only hospital with normal images; finder trained on Poland + Brazil)", "",
              f"Maximum lesion probability as the score: AUC {roc_auc_score(y, b.max_p):.3f} for lesion images ({int(y.sum())}) "
              f"vs normal images ({int((1 - y).sum())}). At the 0.5 threshold, {np.mean(b[y == 0].max_p >= THR):.0%} of normal "
              f"images get a 'lesion found' and {np.mean(b[y == 1].max_p < THR):.0%} of lesion images get none."]
    L += ["", "## End to end: does the found box give the same answer as the radiologist's box?", "",
          "The found box is cropped exactly like a reader's box (square, 25% margin) and scored by the lesion classifier "
          "that never saw that hospital. Patient level (mean over a patient's images). Difference = found − radiologist, "
          "with a paired bootstrap 95% CI over patients.", "",
          "| Held-out hospital | Patients (malignant) | AUC, radiologist's box | AUC, found box | Difference (95% CI) |",
          "|---|---|---|---|---|"]
    for t, pt in e2e.items():
        if pt.y.nunique() < 2:
            continue
        a1, a2 = roc_auc_score(pt.y, pt.a), roc_auc_score(pt.y, pt.mn)
        ci = paired_boot(pt.y.values, pt.a.values, pt.mn.values)
        L.append(f"| {NAMES[t]} | {len(pt)} ({int(pt.y.sum())}) | {a2:.3f} | {a1:.3f} | {a1 - a2:+.3f} ({ci[0]:+.3f} to {ci[1]:+.3f}) |")
    L += ["", f"Runtime {time.time() - T0:.0f} s. Script: scripts/us_localise.py. Per-image results: "
          f"{os.path.relpath(CSV, ROOT).replace(os.sep, '/')}."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    P("wrote", OUT)


if __name__ == "__main__":
    main()
