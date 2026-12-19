"""Ultrasound lesion model: does fine-tuning the backbone beat frozen features on an unseen hospital?

The app's ultrasound model is a logistic regression on frozen ImageNet ResNet50 features of the lesion crop
(held-out AUC 0.884 / 0.778 / 0.795 for BUSI / BrEaST / BUS-BRA, penalty chosen on the training hospitals). Here
the last ResNet stage (layer4, ~15 M weights) and a new linear head are trained on two hospitals and tested on the
third. Same crops as us_lodo.py (lesion box + 25% margin, 256 px).
Settings fixed before looking at any test result: layer1-3 frozen (their output is cached once per crop),
BatchNorm statistics frozen, horizontal flips of the cached maps as augmentation, AdamW (layer4 lr 1e-4, head
1e-3, weight decay 1e-4), 4 epochs, batch 32, class-balanced logistic loss, seed 0. No early stopping, no tuning.
Evaluation: patient level (mean over a patient's images), bootstrap CI over patients, as in us_lodo.py.
Caches layer3 maps to H:/unicancer-data/ultrasound/l3_<name>.npy (float16, ~0.5 MB per crop).
Writes results_ultrasound_finetune.md.
(This file replaced an earlier, never-run draft that fine-tuned a ResNet18 on whole BUSI images; see git history.)
"""
import copy
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
import us_lodo as UL  # noqa: E402
from us_detect import boot_ci, load  # noqa: E402
from us_extract import load_backbone  # noqa: E402

OUT = "D:/git practice/unicancer-ai/results_ultrasound_finetune.md"
EPOCHS, BATCH, SEED = 4, 32, 0
FROZEN_B = {"busi": 0.884, "breast": 0.778, "busbra": 0.795}  # results_ultrasound_lodo_extra.md, variant B
T0 = time.time()
P = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)  # noqa: E731


def stem(net, x):
    x = net.maxpool(net.act1(net.bn1(net.conv1(x))))
    return net.layer3(net.layer2(net.layer1(x)))


@torch.no_grad()
def cache_l3(name, net):
    path = f"{UL.U}/l3_{name}.npy"
    r = dict(np.load(f"{UL.U}/roi_{name}.npz", allow_pickle=False))
    d = load(name)
    if not os.path.exists(path):
        mm = np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=np.float16, shape=(len(r["idx"]), 1024, 16, 16))
        for k, (i, b) in enumerate(zip(r["idx"], r["box"])):
            mm[k] = stem(net, UL.crop_tensor(str(d["path"][i]), tuple(int(v) for v in b))[None])[0].numpy().astype(np.float16)
            if (k + 1) % 200 == 0:
                P(f"l3 {name} {k+1}/{len(r['idx'])}")
        mm.flush(); del mm
        os.replace(path + ".tmp", path)
    X = np.load(path, mmap_mode="r")
    y = (d["label"][r["idx"]] == "malignant").astype(int)
    return X, y, d["group"][r["idx"]]


class Head(torch.nn.Module):
    def __init__(self, layer4):
        super().__init__()
        self.layer4 = layer4
        self.fc = torch.nn.Linear(2048, 1)

    def forward(self, x):
        return self.fc(self.layer4(x).mean(dim=(2, 3)))[:, 0]


def train(net, data, names):
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    m = Head(copy.deepcopy(net.layer4))
    for mod in m.layer4.modules():  # freeze BatchNorm statistics and affine terms
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.weight.requires_grad_(False); mod.bias.requires_grad_(False)
    opt = torch.optim.AdamW([{"params": [p for p in m.layer4.parameters() if p.requires_grad], "lr": 1e-4},
                             {"params": m.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    idx = [(n, k) for n in names for k in range(len(data[n][1]))]
    y_all = np.array([data[n][1][k] for n, k in idx])
    pos_w = torch.tensor((1 - y_all).sum() / max(y_all.sum(), 1), dtype=torch.float32)
    for ep in range(EPOCHS):
        m.train()
        for mod in m.layer4.modules():  # BatchNorm keeps its ImageNet running statistics
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.eval()
        order = rng.permutation(len(idx)); tot = 0.0
        for s in range(0, len(order), BATCH):
            bt = [idx[j] for j in order[s:s + BATCH]]
            x = torch.from_numpy(np.stack([np.asarray(data[n][0][k], np.float32) for n, k in bt]))
            flip = torch.from_numpy(rng.random(len(bt)) < 0.5)
            x[flip] = x[flip].flip(-1)
            yb = torch.tensor([data[n][1][k] for n, k in bt], dtype=torch.float32)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), yb, pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(bt)
        P(f"  epoch {ep+1}/{EPOCHS} loss {tot/len(idx):.4f}")
    return m.eval()


@torch.no_grad()
def predict(m, X):
    return np.concatenate([torch.sigmoid(m(torch.from_numpy(np.asarray(X[s:s + 64], np.float32)))).numpy() for s in range(0, len(X), 64)])


def main():
    net = load_backbone()
    data = {n: cache_l3(n, net) for n in UL.NAMES}
    for n in UL.NAMES:
        P(n, data[n][0].shape, int(data[n][1].sum()), "malignant")
    L = ["# Ultrasound: fine-tuning the last ResNet stage vs frozen features, on unseen hospitals", "",
         "Lesion crops as in us_lodo.py. Fine-tuned: layer4 + linear head, trained on two hospitals, tested on the third; "
         f"settings fixed in advance ({EPOCHS} epochs, AdamW, flips, BatchNorm frozen, class-balanced loss, seed {SEED}). "
         "Frozen: logistic regression on frozen features, penalty chosen on the training hospitals (the app's model).", "",
         "| Held-out hospital | Trained on | Frozen features (app) | Fine-tuned layer4 (95% CI) |", "|---|---|---|---|"]
    res = {}
    for te in UL.NAMES:
        trs = [n for n in UL.NAMES if n != te]
        P("train for", te, "on", trs)
        m = train(net, data, trs)
        X, y, g = data[te]
        pt = UL.patient(y, predict(m, X), g)
        auc = roc_auc_score(pt.y, pt.p); lo, hi = boot_ci(pt.y.values, pt.p.values)
        res[te] = auc
        L.append(f"| {UL.NAMES[te]} | {' + '.join(UL.NAMES[t] for t in trs)} | {FROZEN_B[te]:.3f} | {auc:.3f} ({lo:.3f}-{hi:.3f}) |")
        P(te, "fine-tuned AUC", round(auc, 3), "frozen", FROZEN_B[te])
    L += [f"| Mean | | {np.mean(list(FROZEN_B.values())):.3f} | {np.mean(list(res.values())):.3f} |", "",
          f"Runtime {time.time()-T0:.0f} s. Script: scripts/us_finetune.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    P("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
