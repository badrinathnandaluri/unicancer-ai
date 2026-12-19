"""Ultrasound module: malignant vs not, from one breast ultrasound image, with a class activation map.

Two bundle kinds:
  whole image (ultrasound_v1, scripts/us_detect.py): the whole frame is scored.
  lesion ROI  (ultrasound_roi_v2, scripts/us_lodo.py): a reader marks the lesion with a box; a square crop around it
              (+25% margin, as in training) is scored. Trained on three hospitals; see results_ultrasound_lodo.md.
Model: frozen ResNet50 (ImageNet, timm resnet50.a1_in1k) -> global average pool -> standardise -> logistic
regression. Because the head is linear on pooled features, the map CAM(x, y) = sum_k (w_k / sd_k) * A_k(x, y) is
the exact per-location contribution to the logit.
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


CAVEATS_ROI = [
    "Research prototype, not a medical device. Do not use for diagnosis or treatment decisions.",
    "Scores a lesion that a reader has already found and marked: it does not search the breast for lesions.",
    "Trained on three hospitals (Egypt, Poland, Brazil). Tested only on hospitals it had not seen; radiologists' BI-RADS "
    "was clearly better on the same women (see the evidence page).",
    "Use on breast ultrasound images only. Other image types give meaningless output.",
]


def square_box(lesion_box, margin=0.25):
    """lesion bounding box (x0, y0, x1, y1) -> square crop box with the training margin."""
    x0, y0, x1, y1 = [float(v) for v in lesion_box]
    s = max(y1 - y0 + 1, x1 - x0 + 1) * (1 + 2 * margin)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    return (int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))


class UltrasoundPredictor:
    name = "imaging:ultrasound"

    def __init__(self, path, net=None, caveats=None):
        import timm
        import torch
        torch.set_num_threads(2)
        b = joblib.load(path)
        self.caveats_override = caveats
        self.bundle, self.version = b, b["version"]
        self.size = int(b["size"])
        self.model = b["model"]
        sc, lr = self.model.steps[0][1], self.model.steps[1][1]
        self.w = (lr.coef_[0] / sc.scale_).astype(np.float32)
        self.b0 = float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())
        self.net = net if net is not None else timm.create_model(b["backbone"], pretrained=True, num_classes=0, global_pool="").eval()
        self.torch = torch
        self.roi = "margin" in b
        self.margin = float(b.get("margin", 0.25))
        self.cohort_models = b.get("lodo_models", {})  # cohort -> model that never saw that cohort (demo cases)

    def _weights(self, model):
        sc, lr = model.steps[0][1], model.steps[1][1]
        return (lr.coef_[0] / sc.scale_).astype(np.float32), float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())

    def _tensor(self, im):
        im = im.convert("L").convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
        return self.torch.from_numpy(a.transpose(2, 0, 1).copy())[None]

    def score_image(self, im, model=None):
        w, b0 = (self.w, self.b0) if model is None else self._weights(model)
        with self.torch.no_grad():
            A = self.net(self._tensor(im))[0].numpy()  # 2048 x h x w
        f = A.mean(axis=(1, 2))
        logit = float(f @ w + b0)
        p = 1 / (1 + np.exp(-logit))
        cam = np.tensordot(w, A, axes=1)  # h x w, contribution per location (logit units / (h*w))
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

    @staticmethod
    def overlay_roi(im, box, cam, width=360):
        """Whole image in grey, the crop square outlined, the map drawn inside the square only."""
        from PIL import ImageDraw
        base = im.convert("L")
        sc = width / base.width
        h = int(round(base.height * sc))
        g = np.asarray(base.resize((width, h), Image.BILINEAR), np.float32) / 255
        rgb = np.stack([g, g, g], -1)
        x0, y0, x1, y1 = [int(round(v * sc)) for v in box]
        bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
        lim = max(abs(cam).max(), 1e-6)
        c = Image.fromarray(((cam / lim) * 127 + 128).clip(0, 255).astype(np.uint8)).resize((bw, bh), Image.BICUBIC)
        c = (np.asarray(c, np.float32) - 128) / 127
        full = np.zeros((h, width), np.float32)
        ys, xs = slice(max(y0, 0), min(y1, h)), slice(max(x0, 0), min(x1, width))
        full[ys, xs] = c[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
        alpha = np.clip(np.abs(full) * 0.75, 0, 0.75)[..., None]
        col = np.where(full[..., None] > 0, np.array([0.85, 0.15, 0.1]), np.array([0.1, 0.35, 0.85]))
        out = Image.fromarray(((rgb * (1 - alpha) + col * alpha).clip(0, 1) * 255).astype(np.uint8))
        ImageDraw.Draw(out).rectangle([x0, y0, x1 - 1, y1 - 1], outline=(250, 200, 40), width=2)
        buf = io.BytesIO()
        out.save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def predict_image(self, im, lesion_box=None, cohort=None):
        """lesion_box (x0, y0, x1, y1) in image pixels is required for an ROI bundle; cohort picks the model that
        never saw that cohort (for demo cases from the training cohorts)."""
        model = self.cohort_models.get(cohort) if cohort else None
        if self.roi:
            if lesion_box is None:
                raise ValueError("Mark the lesion first: this module scores a marked lesion, not a whole image.")
            box = square_box(lesion_box, self.margin)
            crop = im.convert("L").crop(box)
            p, logit, cam = self.score_image(crop, model)
            heat = self.overlay_roi(im, box, cam)
            method = ("class activation map over the marked lesion region (exact for a linear head on pooled ResNet50 "
                      "features); red = pushes toward malignant, blue = toward benign; yellow square = region scored")
            caveats = CAVEATS_ROI
        else:
            p, logit, cam = self.score_image(im, model)
            heat, box = self.overlay(im, cam), None
            method = ("class activation map (exact for a linear head on pooled ResNet50 features); "
                      "red = pushes toward malignant, blue = toward not malignant")
            caveats = CAVEATS
        yx = np.unravel_index(np.argmax(cam), cam.shape)
        return {"p": p, "logit": logit, "model": self.version + (f" (fold without {cohort})" if model is not None else ""),
                "explanation": {"method": method, "heatmap": heat, "crop_box": list(box) if box else None,
                                "peak_cell": [int(yx[0]), int(yx[1])], "grid": list(cam.shape),
                                "share_positive": float(np.clip(cam, 0, None).sum() / max(np.abs(cam).sum(), 1e-9))},
                "caveats": self.caveats_override or caveats}
