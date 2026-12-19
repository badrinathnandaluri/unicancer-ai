"""Ultrasound lesion finder: proposes the lesion box, so a reader does not have to draw it.

Trained and tested by scripts/us_localise.py (results_ultrasound_localise.md). Frozen ResNet50 layer3 maps of the
whole image (384 px, 24 x 24 grid) -> PCA to 256 whitened channels -> small dilated-conv head -> lesion probability
per cell. The proposed box is the bounding box of the most probable connected region. The probability map itself is
the explanation: it shows where the finder thinks the lesion is. Demo cases use the finder that never saw their
hospital. The script imports Head, layer3 and find_box from here, so the app runs exactly the evaluated code.
"""
import base64
import io

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
S, G, K, H = 384, 24, 256, 64  # input size, grid, PCA channels, head width

CAVEATS = [
    "Research prototype, not a medical device.",
    "The finder proposes a box; a reader should check it. It was tested on hospitals it had not seen (see the evidence page).",
    "It looks for one lesion per image (the most probable region). A second lesion in the same image is not reported.",
]


def tensor(im, size):
    im = im.convert("L").convert("RGB").resize((size, size), Image.BILINEAR)
    a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def layer3(net, x):
    """timm ResNet50 up to layer3 (stride 16)."""
    x = net.maxpool(net.act1(net.bn1(net.conv1(x))))
    return net.layer3(net.layer2(net.layer1(x)))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout2d(0.1), nn.Conv2d(K, H, 1), nn.ReLU(),
            nn.Conv2d(H, H, 3, padding=1), nn.ReLU(),
            nn.Conv2d(H, H, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(H, H, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(H, 1, 1))

    def forward(self, z):
        return self.net(z)[:, 0]


def find_box(prob, wh, thr=0.5):
    """G x G lesion probability -> box (x0, y0, x1, y1) in image pixels, and the maximum probability.
    The map is upsampled x4; threshold thr (half the maximum if nothing reaches thr); the connected region with the
    largest probability mass gives the box."""
    up = F.interpolate(torch.from_numpy(np.asarray(prob, np.float32))[None, None], scale_factor=4, mode="bilinear",
                       align_corners=False)[0, 0].numpy()
    mx = float(up.max())
    lab, k = ndimage.label(up >= (thr if mx >= thr else mx / 2))
    r = int(np.argmax(ndimage.sum(up, lab, index=np.arange(1, k + 1)))) + 1
    ys, xs = np.where(lab == r)
    W, Hh = wh
    gy, gx = up.shape
    return (xs.min() * W / gx, ys.min() * Hh / gy, (xs.max() + 1) * W / gx - 1, (ys.max() + 1) * Hh / gy - 1), mx


def overlay(im, prob, box=None, ref_box=None, width=360):
    """grey image; lesion probability in orange (stronger = more likely lesion); found box in cyan, the
    radiologist's box (demo cases) in yellow."""
    base = im.convert("L")
    sc = width / base.width
    h = int(round(base.height * sc))
    g = np.asarray(base.resize((width, h), Image.BILINEAR), np.float32) / 255
    p = np.asarray(Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8)).resize((width, h), Image.BICUBIC), np.float32) / 255
    a = np.clip((p - 0.2) / 0.8, 0, 1)[..., None] * 0.65
    out = np.stack([g, g, g], -1) * (1 - a) + np.array([1.0, 0.55, 0.1]) * a
    pic = Image.fromarray((out.clip(0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(pic)
    for b, col in ((ref_box, (250, 200, 40)), (box, (40, 220, 230))):
        if b is not None:
            d.rectangle([int(b[0] * sc), int(b[1] * sc), int(b[2] * sc), int(b[3] * sc)], outline=col, width=2)
    buf = io.BytesIO()
    pic.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class LesionFinder:
    def __init__(self, path, net):
        b = torch.load(path, weights_only=True)
        self.version, self.thr, self.net = b["version"], float(b["thr"]), net
        self.models = {}
        for k, v in b["models"].items():
            h = Head()
            h.load_state_dict(v["state"])
            self.models[k] = (v["mu"].numpy(), v["V"].numpy(), v["sd"].numpy(), h.eval())

    def prob(self, im, which="all"):
        mu, V, sd, h = self.models[which]
        with torch.no_grad():
            A = layer3(self.net, tensor(im, S)[None])[0].numpy()  # 1024 x G x G
            z = (((A.transpose(1, 2, 0) - mu) @ V) / sd).transpose(2, 0, 1)
            return torch.sigmoid(h(torch.from_numpy(np.ascontiguousarray(z, np.float32))[None]))[0].numpy()

    def find(self, im, cohort=None, ref_box=None):
        which = cohort if cohort in self.models else "all"
        p = self.prob(im, which)
        box, mx = find_box(p, im.size, self.thr)
        box = [int(round(v)) for v in box]
        found = mx >= self.thr
        return {"box": box, "max_p": mx, "found": bool(found),
                "message": (f"Most likely lesion region (finder confidence {mx:.0%}). Check the box, or draw your own."
                            if found else f"No clear lesion found (highest probability {mx:.0%}). The box shows the most "
                            "likely region; draw your own if you see a lesion."),
                "map": overlay(im, p, box, ref_box),
                "model": self.version + (f" (finder without {cohort})" if which != "all" else ""),
                "method": "lesion probability per region from a segmentation head on frozen ResNet50 features; orange = "
                          "more likely lesion; cyan box = proposed lesion" + ("; yellow box = radiologist's outline" if ref_box else ""),
                "caveats": CAVEATS}
