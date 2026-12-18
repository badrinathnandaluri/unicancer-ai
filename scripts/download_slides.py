"""Resumable download of CHIEF slide features (Hugging Face Dearcat/CPathPatchFeature, apache-2.0).

For each selected patient: download the .pt tile-feature tensor, then write a compact bag:
  H:\\unicancer-data\\slides_bags\\<patient>.npz  with  tiles (<=2000 x 768 float16, fixed-seed subsample),
  mean (768 float32 over ALL tiles), max (768 float32 over ALL tiles), n_tiles.
Raw .pt files are kept in H:\\unicancer-data\\slides_chief. Subtype-labelled patients are downloaded first.
"""
import os, time, ctypes, threading
import numpy as np, pandas as pd, requests, torch
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(1)
RES = "https://huggingface.co/datasets/Dearcat/CPathPatchFeature/resolve/main/"
P = r"H:\unicancer-data\processed"; D = r"H:\unicancer-data\slides_chief"; BAGS = r"H:\unicancer-data\slides_bags"
LOG = r"H:\unicancer-data\logs\download_slides.log"
MAXT, THREADS, MIN_FREE_GB = 2000, 6, 20
os.makedirs(D, exist_ok=True); os.makedirs(BAGS, exist_ok=True)
try: ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
except Exception: pass
def log(m):
    l = time.strftime("%H:%M:%S ") + m; print(l, flush=True)
    open(LOG, "a", encoding="utf-8").write(l + "\n")
man = pd.read_csv(os.path.join(P, "slides_chief_manifest.csv"))
clin = pd.read_parquet(os.path.join(P, "clinical_labels.parquet"))
lab = set(clin.subtype_label.dropna().index)
man["prio"] = (~man.patient.isin(lab)).astype(int)
man = man.sort_values(["prio", "patient"]).reset_index(drop=True)
st = {"ok": 0, "skip": 0, "fail": 0, "bytes": 0}; lock = threading.Lock()
import shutil
def make_bag(p, patient):
    x = torch.load(p, map_location="cpu", weights_only=False).float()
    n = x.shape[0]
    import zlib
    rng = np.random.default_rng(zlib.crc32(patient.encode()))
    idx = np.sort(rng.choice(n, size=min(MAXT, n), replace=False))
    np.savez(os.path.join(BAGS, patient + ".npz"), tiles=x[idx].numpy().astype(np.float16),
             mean=x.mean(0).numpy(), max=x.max(0).values.numpy(), n_tiles=np.array(n))
def work(row):
    fn = os.path.basename(row["path"]); p = os.path.join(D, fn)
    bag = os.path.join(BAGS, row["patient"] + ".npz")
    if os.path.exists(bag) and os.path.exists(p) and os.path.getsize(p) == row["size"]:
        with lock: st["skip"] += 1
        return
    for a in range(1, 6):
        try:
            if shutil.disk_usage(D).free / 1e9 < MIN_FREE_GB: raise RuntimeError("low disk")
            if not (os.path.exists(p) and os.path.getsize(p) == row["size"]):
                tmp = p + ".part"
                with requests.get(RES + row["path"], stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for c in r.iter_content(1 << 20): f.write(c)
                if os.path.getsize(tmp) != row["size"]: raise IOError("size mismatch")
                os.replace(tmp, p)
            make_bag(p, row["patient"])
            with lock:
                st["ok"] += 1; st["bytes"] += row["size"]
                if st["ok"] % 25 == 0: log("ok=%d skip=%d fail=%d  %.1f GB" % (st["ok"], st["skip"], st["fail"], st["bytes"] / 1e9))
            return
        except RuntimeError: raise
        except Exception as e:
            time.sleep(3 * a)
            if a == 5:
                log("FAILED %s: %s" % (row["patient"], str(e)[:100]))
                with lock: st["fail"] += 1
t0 = time.time()
log("start: %d slides, %.1f GB" % (len(man), man["size"].sum() / 1e9))
try:
    with ThreadPoolExecutor(THREADS) as ex: list(ex.map(work, [r for _, r in man.iterrows()]))
except RuntimeError as e:
    log("STOPPED: %s" % e)
log("DONE %.1f min ok=%d skip=%d fail=%d" % ((time.time() - t0) / 60, st["ok"], st["skip"], st["fail"]))
