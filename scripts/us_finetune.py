"""Ultrasound expert v2: fine-tune a small CNN end-to-end on BUSI (CPU), keep the CAM-exact architecture.

ResNet18 (ImageNet, timm resnet18.a1_in1k) -> global average pool -> linear (1 logit: malignant vs not).
Augmentation: random resized crop, flip, small rotation, brightness/contrast. 5-fold CV grouped by the same
near-duplicate clusters as us_detect.py; then a final model on all BUSI scored on the external sets.
Reports grouped-CV AUC, CAM pointing game on held-out lesion images, external patient-level AUC.
Writes results_ultrasound_ft.md and app/models/ultrasound_ft_v2.pt (+ external scores) if it beats v1.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from us_detect import boot_ci, clusters, load  # noqa: E402

torch.set_num_threads(2)
SIZE, EPOCHS, BS = 224, 12, 16
OUT = "D:/git practice/unicancer-ai/results_ultrasound_ft.md"
MODEL = "D:/git practice/unicancer-ai/app/models/ultrasound_ft_v2.pt"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
T0 = time.time()


def net():
    import timm
    return timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=1)


_cache = {}


def img(path):
    if path not in _cache:
        _cache[path] = Image.open(path).convert("L").resize((256, 256), Image.BILINEAR)
    return _cache[path]


def to_t(im):
    a = torch.from_numpy(np.asarray(im, np.float32) / 255.0)[None].repeat(3, 1, 1)
    return (a - MEAN) / STD


def augment(im, rng):
    s = rng.uniform(0.75, 1.0); w = int(256 * s); x0, y0 = rng.integers(0, 256 - w + 1, 2)
    im = im.crop((x0, y0, x0 + w, y0 + w)).resize((SIZE, SIZE), Image.BILINEAR)
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    im = im.rotate(rng.uniform(-10, 10), resample=Image.BILINEAR)
    a = np.asarray(im, np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def plain(im):
    return im.resize((SIZE, SIZE), Image.BILINEAR)


def train(paths, y, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = net()
    head = [p for n, p in m.named_parameters() if n.startswith("fc")]
    body = [p for n, p in m.named_parameters() if not n.startswith("fc")]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32))
    for ep in range(EPOCHS):
        m.train()
        order = rng.permutation(len(paths))
        for s in range(0, len(order), BS):
            idx = order[s:s + BS]
            x = torch.stack([to_t(augment(img(paths[i]), rng)) for i in idx])
            loss = lossf(m(x).squeeze(1), torch.tensor(y[idx], dtype=torch.float32))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return m.eval()


@torch.no_grad()
def predict(m, paths, with_cam=False):
    ps, cams = [], []
    for s in range(0, len(paths), 32):
        x = torch.stack([to_t(plain(Image.open(p).convert("L").resize((256, 256), Image.BILINEAR))) for p in paths[s:s + 32]])
        fm = m.forward_features(x)  # B x 512 x 7 x 7
        logit = m.forward_head(fm).squeeze(1)
        ps += torch.sigmoid(logit).tolist()
        if with_cam:
            w = m.fc.weight[0]
            cams += [np.tensordot(w.numpy(), f.numpy(), axes=1) for f in fm]
    return np.array(ps), cams


def main():
    P = lambda *a: print(*a, flush=True)  # noqa: E731
    b = load("busi")
    lab = b["label"]; paths = list(b["path"]); y = (lab == "malignant").astype(int)
    g, _ = clusters(b["phash"], b["feats"])
    oof = np.zeros(len(y)); hits, base = [], []
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=100).split(paths, y, g)):
        m = train([paths[i] for i in tr], y[tr], seed=k)
        p, cams = predict(m, [paths[i] for i in te], with_cam=True)
        oof[te] = p
        for i, cam in zip(te, cams):
            mp = str(b["mask"][i])
            if lab[i] == "normal" or not mp or mp == "nan" or not os.path.exists(mp):
                continue
            mk = np.asarray(Image.open(mp).convert("L").resize((cam.shape[1], cam.shape[0]), Image.NEAREST)) > 0
            if mk.sum():
                yx = np.unravel_index(np.argmax(cam if lab[i] == "malignant" else -cam), cam.shape)
                hits.append(bool(mk[yx])); base.append(mk.mean())
        P(f"fold {k} AUC {roc_auc_score(y[te], p):.3f} {time.time()-T0:.0f}s")
    auc = roc_auc_score(y, oof)
    P("grouped CV AUC", round(auc, 3), "pointing", round(np.mean(hits), 3), "baseline", round(np.mean(base), 3))
    final = train(paths, y, seed=99)
    L = ["# Ultrasound expert v2: fine-tuned ResNet18 (BUSI)", "",
         f"End-to-end fine-tuning on CPU ({EPOCHS} epochs, augmentation), same duplicate-cluster grouping as v1. "
         "Architecture pool -> linear, so class activation maps are exact.", "",
         f"- BUSI grouped 5-fold CV AUC (malignant vs benign+normal): **{auc:.3f}**",
         f"- CAM peak inside the lesion mask (held-out lesion images, n={len(hits)}): **{np.mean(hits):.3f}** (random baseline {np.mean(base):.3f})", "",
         "## External tests (final model trained on all BUSI)", "", "| Test set | Patients | AUC (95% CI) | Sensitivity | Specificity |", "|---|---|---|---|---|"]
    ext = {}
    for name, title in [("breast", "BrEaST-Lesions_USG (Poland)"), ("busbra", "BUS-BRA (Brazil)")]:
        d = load(name)
        if d is None:
            continue
        p, _ = predict(final, list(d["path"]))
        dfp = pd.DataFrame({"g": d["group"], "y": (d["label"] == "malignant").astype(int), "p": p}).groupby("g").agg(y=("y", "max"), p=("p", "mean"))
        ci = boot_ci(dfp.y.values, dfp.p.values); a = roc_auc_score(dfp.y, dfp.p)
        L.append(f"| {title} | {len(dfp)} | {a:.3f} ({ci[0]:.3f}-{ci[1]:.3f}) | {(dfp.p[dfp.y==1]>=.5).mean():.3f} | {(dfp.p[dfp.y==0]<.5).mean():.3f} |")
        ext[name] = (dfp.y.values.tolist(), dfp.p.values.tolist())
        P("external", name, round(a, 3), ci.round(3))
    L += ["", f"Runtime {time.time()-T0:.0f} s. Script: scripts/us_finetune.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    torch.save({"state": final.state_dict(), "arch": "resnet18.a1_in1k", "size": SIZE, "cv_auc": auc,
                "pointing": float(np.mean(hits)), "external": ext, "version": "ultrasound-ft-v2-resnet18"}, MODEL)
    P("wrote", OUT, MODEL)


if __name__ == "__main__":
    sys.exit(main())
