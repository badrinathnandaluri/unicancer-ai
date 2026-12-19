"""Ultrasound lesion-ROI with a self-supervised backbone: DINOv2 ViT-S/14 vs ImageNet ResNet50.

Same crops as us_lodo.py (square box around the radiologist's mask, +25% margin), 224 px, frozen
timm 'vit_small_patch14_dinov2.lvd142m'. Features: mean of the 256 patch tokens (a linear head on this mean gives an
exact per-patch contribution map, like CAM), the CLS token, and both.
Same protocol as us_lodo_extra.py B: leave-one-hospital-out, penalty chosen on the training hospitals only,
patient-level AUC. Caches H:/unicancer-data/ultrasound/roi_dino_<name>.npz. Writes results_ultrasound_dino.md.
"""
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import us_lodo as U  # noqa: E402
import us_lodo_extra as X  # noqa: E402
from us_detect import boot_ci, load  # noqa: E402

OUT = "D:/git practice/unicancer-ai/results_ultrasound_dino.md"
NAME = "vit_small_patch14_dinov2.lvd142m"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
T0 = time.time()


def backbone():
    import timm
    torch.set_num_threads(2)
    return timm.create_model(NAME, pretrained=True, num_classes=0, img_size=224).eval()


@torch.no_grad()
def feats(name, net):
    path = f"{U.U}/roi_dino_{name}.npz"
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=False))
    r = dict(np.load(f"{U.U}/roi_{name}.npz", allow_pickle=False))
    d = load(name)
    M, C = [], []
    batch = []

    def flush():
        x = torch.stack(batch)
        t = net.forward_features(x)  # B x (1 + 256) x 384, final norm applied
        C.append(t[:, 0].numpy()); M.append(t[:, net.num_prefix_tokens:].mean(1).numpy())
        batch.clear()
    for k, (i, b) in enumerate(zip(r["idx"], r["box"])):
        im = Image.open(str(d["path"][i])).convert("L").crop(tuple(int(v) for v in b)).convert("RGB").resize((224, 224), Image.BILINEAR)
        a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
        batch.append(torch.from_numpy(a.transpose(2, 0, 1).copy()))
        if len(batch) == 16:
            flush()
        if (k + 1) % 400 == 0:
            print(f"dino {name} {k+1}/{len(r['idx'])} {time.time()-T0:.0f}s", flush=True)
    if batch:
        flush()
    out = {"idx": r["idx"], "mean": np.vstack(M).astype(np.float32), "cls": np.vstack(C).astype(np.float32)}
    np.savez_compressed(path, **out)
    return out


def main():
    net = backbone()
    D = {n: feats(n, net) for n in U.NAMES}
    for n in U.NAMES:
        U.ROI[n] = dict(np.load(f"{U.U}/roi_{n}.npz", allow_pickle=False))
    L = ["# Ultrasound lesion-ROI: DINOv2 (self-supervised ViT-S/14) vs ImageNet ResNet50", "",
         "Same crops and protocol as results_ultrasound_lodo_extra.md (B): leave-one-hospital-out, penalty chosen on the "
         "training hospitals only, patient-level AUC on the held-out hospital.", "",
         "| Held-out hospital | ResNet50 GAP (2048) | DINOv2 patch-mean (384) | DINOv2 CLS (384) | DINOv2 CLS + patch-mean (768) |", "|---|---|---|---|---|"]
    reps = {"r50": None, "mean": lambda n: D[n]["mean"], "cls": lambda n: D[n]["cls"], "both": lambda n: np.hstack([D[n]["cls"], D[n]["mean"]])}
    means = {k: [] for k in reps}
    for test in U.NAMES:
        trains = [n for n in U.NAMES if n != test]
        cells = []
        for key, fn in reps.items():
            def get(n):
                F, y, g, b = U.table(n, "roi")
                return (F if fn is None else fn(n)), y, g, b
            score = {}
            for a in X.ALPHAS:
                s = []
                for inner in trains:
                    other = [t for t in trains if t != inner][0]
                    Fo, yo, _, _ = get(other); Fi, yi, gi, _ = get(inner)
                    s.append(X.auc_pt(yi, X.head(a).fit(Fo, yo).predict_proba(Fi)[:, 1], gi)[0])
                score[a] = np.mean(s)
            alpha = max(score, key=score.get)
            m = X.head(alpha).fit(np.vstack([get(t)[0] for t in trains]), np.concatenate([get(t)[1] for t in trains]))
            F, y, g, _ = get(test)
            a, pt = X.auc_pt(y, m.predict_proba(F)[:, 1], g)
            ci = boot_ci(pt.y.values, pt.p.values)
            means[key].append(a)
            cells.append(f"{a:.3f} ({ci[0]:.3f}-{ci[1]:.3f}), alpha {alpha}")
            print(test, key, round(a, 3), alpha, flush=True)
        L.append(f"| {U.NAMES[test]} | " + " | ".join(cells) + " |")
    L += ["", "Mean over held-out hospitals: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in means.items()) + ".", "",
          f"Runtime {time.time()-T0:.0f} s. Script: scripts/us_roi_dino.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
