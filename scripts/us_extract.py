"""Extract frozen CNN features for breast ultrasound images (CPU).

usage: python -P -E scripts/us_extract.py <manifest.csv> <out.npz>
manifest columns: path, dataset, label (normal|benign|malignant), group (patient or image id), [mask]
Saves: feats (N x 2048, ResNet50 global-average-pooled layer4, ImageNet weights), phash (N uint64),
       plus the manifest columns. The linear head trained on these features gives exact class activation maps
       (CAM) because the network is pool -> linear.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.fft import dct

BACKBONE = "resnet50.a1_in1k"
SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_backbone():
    import timm
    torch.set_num_threads(2)
    m = timm.create_model(BACKBONE, pretrained=True, num_classes=0, global_pool="")
    return m.eval()


def preprocess(path, size=SIZE):
    im = Image.open(path).convert("L").convert("RGB").resize((size, size), Image.BILINEAR)
    a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def phash(path):
    im = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.BILINEAR), np.float32)
    d = dct(dct(im, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    bits = (d > np.median(d.ravel()[1:])).ravel()  # skip the DC term when taking the median
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


@torch.no_grad()
def feature_maps(model, batch):
    return model(batch)  # B x 2048 x h x w


def main(manifest, out):
    t0 = time.time()
    df = pd.read_csv(manifest)
    model = load_backbone()
    feats, hashes = np.zeros((len(df), 2048), np.float32), np.zeros(len(df), np.uint64)
    B = 16
    for s in range(0, len(df), B):
        rows = df.iloc[s:s + B]
        x = torch.stack([preprocess(p) for p in rows["path"]])
        fm = feature_maps(model, x)
        feats[s:s + B] = fm.mean(dim=(2, 3)).numpy()
        hashes[s:s + B] = [phash(p) for p in rows["path"]]
        if (s // B) % 10 == 0:
            print(f"{s + len(rows)}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out, feats=feats, phash=hashes, backbone=BACKBONE, size=SIZE,
                        **{c: np.array(df[c].fillna("").astype(str).tolist(), dtype=str) for c in df.columns})
    print("wrote", out, feats.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
