"""Ultrasound module: malignant vs not, from one breast ultrasound image, with a class activation map.

Model: frozen ResNet50 (ImageNet, timm resnet50.a1_in1k) -> global average pool -> standardise -> logistic
regression trained on BUSI (scripts/us_detect.py). Because the head is linear on pooled features, the map
CAM(x, y) = sum_k (w_k / sd_k) * A_k(x, y) is the exact per-location contribution to the logit.
"""
import base64
import io

import joblib
import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

CAVEATS = [
    "Research prototype, not a medical device. Do not use for diagnosis or treatment decisions.",
    "Trained on one hospital's images (BUSI, Cairo, GE scanners). 'Not malignant' includes benign lesions and images with no lesion.",
    "Use on breast ultrasound images only. Other image types give meaningless output.",
    "In tests the heat map peaked on the lesion in only about 1 of 4 images: the model also uses surrounding tissue and layout.",
]


class UltrasoundPredictor:
    name = "imaging:ultrasound"

    def __init__(self, path):
        import timm
        import torch
        torch.set_num_threads(2)
        b = joblib.load(path)
        self.bundle, self.version = b, b["version"]
        self.size = int(b["size"])
        self.model = b["model"]
        sc, lr = self.model.steps[0][1], self.model.steps[1][1]
        self.w = (lr.coef_[0] / sc.scale_).astype(np.float32)
        self.b0 = float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())
        self.net = timm.create_model(b["backbone"], pretrained=True, num_classes=0, global_pool="").eval()
        self.torch = torch

    def _tensor(self, im):
        im = im.convert("L").convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
        return self.torch.from_numpy(a.transpose(2, 0, 1).copy())[None]

    def score_image(self, im):
        with self.torch.no_grad():
            A = self.net(self._tensor(im))[0].numpy()  # 2048 x h x w
        f = A.mean(axis=(1, 2))
        logit = float(f @ self.w + self.b0)
        p = 1 / (1 + np.exp(-logit))
        cam = np.tensordot(self.w, A, axes=1)  # h x w, contribution per location (logit units / (h*w))
        return p, logit, cam

    @staticmethod
    def overlay(im, cam, width=360):
        """Return a PNG data URL: grey image with red (toward malignant) / blue (toward not malignant) overlay."""
        base = im.convert("L")
        h = int(round(base.height * width / base.width))
        base = base.resize((width, h), Image.BILINEAR)
        lim = max(abs(cam).max(), 1e-6)
        c = Image.fromarray(((cam / lim) * 127 + 128).clip(0, 255).astype(np.uint8)).resize((width, h), Image.BICUBIC)
        c = (np.asarray(c, np.float32) - 128) / 127
        g = np.asarray(base, np.float32) / 255
        rgb = np.stack([g, g, g], -1)
        alpha = np.clip(np.abs(c) * 0.75, 0, 0.75)[..., None]
        col = np.where(c[..., None] > 0, np.array([0.85, 0.15, 0.1]), np.array([0.1, 0.35, 0.85]))
        out = (rgb * (1 - alpha) + col * alpha).clip(0, 1)
        buf = io.BytesIO()
        Image.fromarray((out * 255).astype(np.uint8)).save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def predict_image(self, im):
        p, logit, cam = self.score_image(im)
        yx = np.unravel_index(np.argmax(cam), cam.shape)
        return {"p": p, "logit": logit,
                "explanation": {"method": "class activation map (exact for a linear head on pooled ResNet50 features); "
                                          "red = pushes toward malignant, blue = toward not malignant",
                                "heatmap": self.overlay(im, cam),
                                "peak_cell": [int(yx[0]), int(yx[1])], "grid": list(cam.shape),
                                "share_positive": float(np.clip(cam, 0, None).sum() / max(np.abs(cam).sum(), 1e-9))},
                "caveats": CAVEATS}
