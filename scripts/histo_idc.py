"""IDC (Janowczyk/Kaggle) 50x50 patches: IDC-negative vs IDC-positive from the SAME slides, patient id = folder name.
Subsample up to K patches per patient per class (fixed seed), Phikon CLS features (resumable), then PATIENT-grouped CV.
Usage: python histo_idc.py   -> H:/unicancer-data/histo/features_idc.npz, d:/.../results_idc.md
Note: negatives are non-IDC tissue from cancer patients (normal ducts, stroma, DCIS...) -> not healthy donors. 50x50 px at 40x."""
import os, re, io, sys, time, zipfile, collections
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, ViTModel
torch.set_num_threads(2)
H = r"H:\unicancer-data\histo"; LOCK = r"D:\git practice\.heavy-job.lock"; K = 15
GRAY = os.environ.get("GRAY") == "1"; SUF = "_gray" if GRAY else ""
z = zipfile.ZipFile(os.path.join(H, "idc", "idc_orig.zip"))
by = collections.defaultdict(list)
for n in z.namelist():
    m = re.search(r"(\d+)/([01])/\1_idx5_x\d+_y\d+_class([01])\.png$", n)
    if m: by[(m.group(1), int(m.group(2)))].append(n)
rng = np.random.default_rng(0); items = []
for (p, c), names in sorted(by.items()):
    for n in rng.choice(sorted(names), min(K, len(names)), replace=False): items.append((n, p, c))
print("patients", len({i[1] for i in items}), "patches", len(items), "pos %.2f" % np.mean([i[2] for i in items]), flush=True)
out = os.path.join(H, "features_idc%s.npz" % SUF); part = out + ".part.npz"
proc = AutoImageProcessor.from_pretrained("owkin/phikon"); model = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False).eval()
feats = list(np.load(part)["f"]) if os.path.exists(part) else []; done = len(feats); t0 = time.time(); B = 32
for i in range(done, len(items), B):
    while os.path.exists(LOCK): time.sleep(60)
    batch = [Image.open(io.BytesIO(z.read(it[0]))).convert("RGB").resize((224, 224)) for it in items[i:i + B]]
    if GRAY: batch = [im.convert("L").convert("RGB") for im in batch]
    with torch.no_grad(): h = model(**proc(images=batch, return_tensors="pt")).last_hidden_state[:, 0]
    feats.extend(h.numpy().astype(np.float32))
    if (i // B) % 20 == 0: np.savez(part, f=np.stack(feats)); print("%d/%d %.1f img/s" % (len(feats), len(items), (len(feats) - done) / (time.time() - t0)), flush=True)
np.savez(out, f=np.stack(feats), patient=[i[1] for i in items], label=[i[2] for i in items])
print("FEATURES DONE", flush=True)
