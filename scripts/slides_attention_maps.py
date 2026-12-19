"""Attention maps for lymph-node slides (explanation for the slide module), from a model that never saw the slides.

Retrains the CAMELYON17 ABMIL with one hospital held out (default: centre 4), then for that hospital's slides draws
each tissue patch at its position (patch coordinates from HF Dearcat/CPathPatchFeature camelyon/patches/*.h5),
coloured by the model's attention (normalised within the slide). Grey = tissue with low attention.
Adds {"maps": {slide: data-URL PNG}} to app/data/slides_demo.json.
"""
import base64
import io
import json
import os
import sys

import h5py
os.environ.setdefault("SLIDE_ENC", "r50")  # coordinates match the r50 patching only
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from slides_camelyon import DEMO_JSON, ENC, build_cache, labels, train_abmil  # noqa: E402

COORDS = "H:/unicancer-data/camelyon/c17_coords"


def render(coords, att, ps, max_side=420):
    gx = (coords[:, 0] // ps).astype(int); gy = (coords[:, 1] // ps).astype(int)
    gx -= gx.min(); gy -= gy.min()
    W, H = gx.max() + 1, gy.max() + 1
    a = att / max(att.max(), 1e-12)
    img = np.ones((H, W, 3), np.float32)
    grey = np.array([0.78, 0.78, 0.8]); hot = np.array([0.80, 0.08, 0.06])
    col = grey[None] * (1 - a[:, None]) + hot[None] * a[:, None]
    img[gy, gx] = col
    im = Image.fromarray((img * 255).astype(np.uint8))
    s = max_side / max(W, H)
    im = im.resize((max(1, int(W * s)), max(1, int(H * s))), Image.NEAREST)
    buf = io.BytesIO(); im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main(centre=4):
    import torch
    d = build_cache(labels())
    lab, cen = d["label"], d["center"]
    pos = np.isin(lab, ["micro", "macro"]); use = pos | (lab == "negative")
    tr = np.where(use & (cen != centre))[0]
    m = train_abmil(d, tr, pos[tr].astype(int))
    te = np.where(cen == centre)[0]
    # choose: all macro/micro/itc slides of the centre + 6 negatives
    pick = [i for i in te if lab[i] != "negative"] + [i for i in te if lab[i] == "negative"][:6]
    maps = {}
    for i in pick:
        slide = str(d["slide"][i])
        h5p = f"{COORDS}/{slide}.h5"
        if not os.path.exists(h5p):
            continue
        with h5py.File(h5p, "r") as f:
            coords = f["coords"][:]
            ps = int(f["coords"].attrs.get("patch_size", 256)) * (2 ** int(f["coords"].attrs.get("patch_level", 0)))
        x = torch.from_numpy(d["P"][d["off"][i]:d["off"][i + 1]].astype(np.float32))
        if len(coords) != len(x):
            print("count mismatch", slide, len(coords), len(x)); continue
        with torch.no_grad():
            logit, att = m(x)
        maps[slide] = {"png": render(coords, att.numpy(), ps), "score": float(torch.sigmoid(logit)), "label": str(lab[i]),
                       "center": int(cen[i]), "n_patches": int(len(x))}
        print(slide, lab[i], round(float(torch.sigmoid(logit)), 3), flush=True)
    demo = json.load(open(DEMO_JSON))
    demo["maps"] = maps
    demo["maps_note"] = (f"Attention maps for hospital {centre}, from a model trained on the other four hospitals. "
                         "Each square is a tissue patch; red = where the model put its attention when deciding. Features: " + ENC + ".")
    json.dump(demo, open(DEMO_JSON, "w"))
    print("maps", len(maps))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
