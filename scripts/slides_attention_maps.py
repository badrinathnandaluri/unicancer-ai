"""Attention maps for lymph-node slides (explanation for the slide module), from a model that never saw the slides.

Retrains the CAMELYON17 ABMIL with one hospital held out (default: centre 4), then for that hospital's slides draws
each tissue patch at its position (patch coordinates from HF Dearcat/CPathPatchFeature camelyon/patches/*.h5),
coloured by the model's attention (normalised within the slide). Grey = tissue with low attention.
Adds {"maps": {slide: data-URL PNG}} to app/data/slides_demo.json.
For the slides with a pathologist's tumour outline (CAMELYON17 annotations, see explain_faithfulness.py), the outline
is drawn in blue around the tumour patches; the model never saw it.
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
from explain_faithfulness import tumour_patches  # noqa: E402
from slides_camelyon import DEMO_JSON, ENC, build_cache, labels, train_abmil  # noqa: E402

COORDS = "H:/unicancer-data/camelyon/c17_coords"


def render(coords, att, ps, max_side=480, tum=None):
    """grey = tissue; colour = attention rank within the slide (top 10% of patches, darkest red = most attended).
    Attention is very peaked (a few patches out of thousands), so ranks are shown, and hot patches are spread by one
    patch for visibility at this size."""
    from scipy.ndimage import maximum_filter
    gx = (coords[:, 0] // ps).astype(int); gy = (coords[:, 1] // ps).astype(int)
    gx -= gx.min(); gy -= gy.min()
    W, H = gx.max() + 1, gy.max() + 1
    rank = np.argsort(np.argsort(att)) / max(len(att) - 1, 1)  # 0 = least, 1 = most attended
    heat = np.zeros((H, W), np.float32)
    heat[gy, gx] = np.clip((rank - 0.9) / 0.1, 0, 1)
    heat = maximum_filter(heat, size=3)
    tissue = np.zeros((H, W), bool); tissue[gy, gx] = True
    tissue = maximum_filter(tissue, size=1)
    img = np.ones((H, W, 3), np.float32)
    grey = np.array([0.80, 0.80, 0.82]); hot = np.array([0.78, 0.05, 0.05]); warm = np.array([0.98, 0.72, 0.30])
    h = heat[..., None]
    col = np.where(h > 0, warm * (1 - h) + hot * h, grey)
    img[tissue | (heat > 0)] = col[tissue | (heat > 0)]
    if tum is not None and tum.any():  # pathologist's outline: a blue ring just outside the tumour patches
        from scipy.ndimage import binary_dilation
        T = np.zeros((H, W), bool); T[gy, gx] = tum
        img[binary_dilation(T, iterations=2) & ~T] = np.array([0.10, 0.35, 0.85])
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
    mp = f"H:/unicancer-data/camelyon/abmil_{ENC}_loho_c{centre}.pt"
    if os.path.exists(mp):  # the held-out model is saved so maps can be re-rendered without retraining
        from slides_camelyon import ABMIL
        m = ABMIL(); m.load_state_dict(torch.load(mp, weights_only=True)); m.eval()
    else:
        m = train_abmil(d, tr, pos[tr].astype(int))
        torch.save(m.state_dict(), mp)
    te = np.where(cen == centre)[0]
    # choose: all macro/micro/itc slides of the centre + 6 negatives
    pick = [i for i in te if lab[i] != "negative"] + [i for i in te if lab[i] == "negative"][:6]
    maps, atts = {}, {}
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
        atts[slide] = att.numpy()
        tum = tumour_patches(slide, coords, ps)
        outlined = bool(tum is not None and tum.any())
        maps[slide] = {"png": render(coords, att.numpy(), ps), "score": float(torch.sigmoid(logit)), "label": str(lab[i]),
                       "center": int(cen[i]), "n_patches": int(len(x)), "outlined": outlined}
        if outlined:  # shown only when the user reveals the truth
            maps[slide]["png_truth"] = render(coords, att.numpy(), ps, tum=tum)
        print(slide, lab[i], round(float(torch.sigmoid(logit)), 3), flush=True)
    np.savez_compressed(f"H:/unicancer-data/camelyon/att_{ENC}_c{centre}.npz", **atts)
    demo = json.load(open(DEMO_JSON))
    # merge: keep other hospitals' maps, replace this hospital's
    demo["maps"] = {k: v for k, v in demo.get("maps", {}).items() if v.get("center") != centre} | maps
    maps = demo["maps"]
    cs = sorted({v["center"] for v in maps.values()})
    demo["maps_note"] = (f"Attention maps for hospital{'s' if len(cs) > 1 else ''} {', '.join(map(str, cs))}, each from a model trained on the other four hospitals. "
                         "Grey = tissue; coloured = the 10% of patches with the most attention (dark red = most), spread slightly so they are "
                         "visible at this size. Revealing the label adds, on " + str(sum(v["outlined"] for v in maps.values())) + " slides, a blue ring around the pathologists' "
                         "tumour outline from CAMELYON17, which the model never saw. Features: " + ENC + ".")
    json.dump(demo, open(DEMO_JSON, "w"))
    print("maps", len(maps))


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["4"]):  # e.g. python slides_attention_maps.py 0 1 2 3
        main(int(c))
