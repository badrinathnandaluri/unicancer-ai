"""Mammography module: is there a cancer in this mammogram, and where?

Model (scripts/mammo_dmid.py): the image is downscaled 4x (DMID full-field images are about 4750 x 6000 px),
224-px tiles over the breast go through a frozen ResNet50 (ImageNet), tile features are averaged, and a
standardised logistic regression scores the image. Because the head is linear on the mean of tile features,
each tile's contribution to the logit is exact: c_t = (f_t - mu) . (w / sd) / n_tiles.
"""
import base64
import io

import joblib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TARGET_H = 1500  # DMID images after the 4x downscale

CAVEATS = [
    "Research prototype, not a medical device. Do not use for diagnosis or treatment decisions.",
    "Trained and tested on one hospital's images (DMID, India) with grouped cross-validation only: no external test yet.",
    "The image is resized to 1500 px tall to match the training scale; mammograms of other sizes or from film may score "
    "unreliably. Microcalcifications are mostly invisible at this scale.",
    "Use on a single mammogram view (CC or MLO). Other image types give meaningless output.",
]


class MammoPredictor:
    name = "imaging:mammography"

    def __init__(self, path, net=None):
        import torch
        b = joblib.load(path)
        self.bundle, self.version = b, b["version"]
        self.tile, self.min_breast = int(b["tile"]), float(b["min_breast"])
        sc, lr = b["model"].steps[0][1], b["model"].steps[1][1]
        self.mu, self.wsd = sc.mean_.astype(np.float32), (lr.coef_[0] / sc.scale_).astype(np.float32)
        self.b0 = float(lr.intercept_[0])
        if net is None:
            import timm
            torch.set_num_threads(2)
            net = timm.create_model(b["backbone"], pretrained=True, num_classes=0, global_pool="").eval()
        self.net, self.torch = net, torch

    def _prep(self, im):
        im = im.convert("L")
        sc = TARGET_H / im.height
        return np.asarray(im.resize((max(int(round(im.width * sc)), self.tile), TARGET_H), Image.BOX))

    def _mask(self, a):
        m = ndimage.binary_opening(a > 20, iterations=2)
        lab, n = ndimage.label(m)
        if n == 0:
            return m
        return lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))

    def _tiles(self, m):
        T = self.tile
        H, W = m.shape
        xy = [(x, y) for y in range(0, H - T + 1, T) for x in range(0, W - T + 1, T) if m[y:y + T, x:x + T].mean() >= self.min_breast]
        if not xy and m.any():
            ys, xs = np.where(m)
            xy = [(int(max(0, min(xs.mean() - T / 2, W - T))), int(max(0, min(ys.mean() - T / 2, H - T))))]
        return xy

    def score(self, im):
        a = self._prep(im)
        xy = self._tiles(self._mask(a))
        if not xy:
            raise ValueError("No breast tissue found in the image.")
        T = self.tile
        feats = []
        with self.torch.no_grad():
            for s in range(0, len(xy), 16):
                x = np.stack([np.repeat((a[y:y + T, x0:x0 + T].astype(np.float32) / 255.0)[..., None], 3, -1) for x0, y in xy[s:s + 16]])
                x = ((x - MEAN) / STD).transpose(0, 3, 1, 2).copy()
                feats.append(self.net(self.torch.from_numpy(x)).mean(dim=(2, 3)).numpy())
        F = np.vstack(feats)
        contrib = ((F - self.mu) @ self.wsd) / len(F)
        logit = float(contrib.sum() + self.b0)
        return 1 / (1 + np.exp(-logit)), logit, a, xy, contrib

    def overlay(self, a, xy, values, width=300):
        sc = width / a.shape[1]
        base = Image.fromarray(a).resize((width, int(a.shape[0] * sc)), Image.BILINEAR).convert("RGBA")
        ov = Image.new("RGBA", base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        lim = max(np.abs(values).max(), 1e-9)
        for (x, y), v in zip(xy, values):
            al = int(150 * min(abs(v) / lim, 1))
            d.rectangle([x * sc, y * sc, (x + self.tile) * sc - 1, (y + self.tile) * sc - 1],
                        fill=(220, 40, 30, al) if v > 0 else (30, 90, 220, al))
        buf = io.BytesIO()
        Image.alpha_composite(base, ov).convert("RGB").save(buf, "JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def predict_image(self, im):
        p, logit, a, xy, c = self.score(im)
        top, f = int(np.argmax(c)), im.height / a.shape[0]
        return {"p": p, "logit": logit, "model": self.version,
                "explanation": {"method": "exact tile contributions to the score (mean of frozen ResNet50 tile features -> "
                                          "logistic regression); red tiles push toward cancer, blue away",
                                "heatmap": self.overlay(a, xy, c), "n_tiles": len(xy),
                                "top_tile_box": [int(xy[top][0] * f), int(xy[top][1] * f), int((xy[top][0] + self.tile) * f), int((xy[top][1] + self.tile) * f)],
                                "share_positive": float(np.clip(c, 0, None).sum() / max(np.abs(c).sum(), 1e-9))},
                "caveats": CAVEATS}
