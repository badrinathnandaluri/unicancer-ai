"""Extract Phikon (owkin/phikon, ViT-B/16, histopathology foundation model) features for open breast histology images.
Datasets: BreakHis (patient id in filename; benign vs malignant) and BACH 2018 microscopy (Normal/Benign/InSitu/Invasive).
Usage: python histo_features.py breakhis|bach   -> H:/unicancer-data/histo/features_<name>.npz (resumable, checkpoints every 200 images)
Waits while D:\\git practice\\.heavy-job.lock exists (2-core machine shared with another job).
"""
import os, sys, re, io, time, zipfile
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, ViTModel
torch.set_num_threads(2)
H = r"H:\unicancer-data\histo"; LOCK = r"D:\git practice\.heavy-job.lock"
name = sys.argv[1]
GRAY = os.environ.get("GRAY") == "1"; SUF = "_gray" if GRAY else ""
def wait_lock():
    while os.path.exists(LOCK): time.sleep(60)

def list_breakhis():
    z = zipfile.ZipFile(os.path.join(H, "breakhis", "BreaKHis.zip"))
    items = []
    for n in z.namelist():
        m = re.search(r"SOB_([BM])_([A-Z]+)-(\d+-\d+\w*)-(\d+)-(\d+)\.png$", n)
        if not m: continue
        items.append(dict(src=n, label=m.group(1), subtype=m.group(2), patient=m.group(3), mag=int(m.group(4))))
    return z, items

def list_bach():
    z = zipfile.ZipFile(os.path.join(H, "bach", "ICIAR2018_BACH_Challenge.zip"))
    items = []
    for n in z.namelist():
        m = re.search(r"Photos/(Normal|Benign|InSitu|Invasive)/(\w+)\.tif$", n)
        if m: items.append(dict(src=n, label=m.group(1), subtype=m.group(1), patient=m.group(2), mag=0))
    return z, items

z, items = list_breakhis() if name == "breakhis" else list_bach()
print(name, "images:", len(items), flush=True)
proc = AutoImageProcessor.from_pretrained("owkin/phikon")
model = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False).eval()
out = os.path.join(H, "features_%s%s.npz" % (name, SUF)); part = out + ".part.npz"
feats, done = [], 0
if os.path.exists(part):
    d = np.load(part); feats = list(d["f"]); done = len(feats); print("resume at", done, flush=True)
t0 = time.time(); B = 16
for i in range(done, len(items), B):
    wait_lock()
    batch = [Image.open(io.BytesIO(z.read(it["src"]))).convert("RGB") for it in items[i:i + B]]
    if name == "bach": batch = [im.resize((700, 525)) for im in batch]  # match BreakHis field of view (2048x1536 -> 700x525)
    # BreakHis 700x460 / BACH 2048x1536: resize shorter side to 224 then centre-crop via the processor
    if GRAY: batch = [im.convert("L").convert("RGB") for im in batch]
    x = proc(images=batch, return_tensors="pt")
    with torch.no_grad():
        h = model(**x).last_hidden_state[:, 0]  # CLS token
    feats.extend(h.numpy().astype(np.float32))
    if (i // B) % 12 == 0:
        np.savez(part, f=np.stack(feats)); print("%d/%d  %.1f img/s" % (len(feats), len(items), (len(feats) - done) / (time.time() - t0)), flush=True)
F = np.stack(feats)
np.savez(out, f=F, label=[it["label"] for it in items], subtype=[it["subtype"] for it in items],
         patient=[it["patient"] for it in items], mag=[it["mag"] for it in items], src=[it["src"] for it in items])
print("DONE", F.shape, flush=True)
