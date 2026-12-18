import requests, re, time, os, pandas as pd, torch
API = "https://huggingface.co/api/datasets/Dearcat/CPathPatchFeature?blobs=true"
RES = "https://huggingface.co/datasets/Dearcat/CPathPatchFeature/resolve/main/"
P = r"H:\unicancer-data\processed"
D = r"H:\unicancer-data\slides_chief"
os.makedirs(D, exist_ok=True)
sib = [s for s in requests.get(API, timeout=120).json()["siblings"] if s["rfilename"].startswith("brca/chief/pt_files/")]
link = pd.read_parquet(os.path.join(P, "linkage.parquet"))
core = set(link.index[link.expr_tumor & link.cnv & link.mutation])
rows = []
for s in sib:
    fn = s["rfilename"].split("/")[-1]
    m = re.match(r"(TCGA-\w\w-\w{4})-(\w\w)\w-\d\d-(DX\d+)", fn)
    if not m: continue
    rows.append({"patient": m.group(1), "sample_code": m.group(2), "dx": m.group(3), "path": s["rfilename"], "size": s.get("size") or 0})
df = pd.DataFrame(rows)
print("chief files:", len(df), "sample codes:", df.sample_code.value_counts().to_dict())
df = df[(df.sample_code == "01") & df.patient.isin(core)].sort_values(["patient", "dx"])
sel = df.drop_duplicates("patient")  # one diagnostic slide per patient (DX1 preferred)
print("selected patients:", len(sel), "total GB: %.1f" % (sel["size"].sum() / 1e9), "avg MB: %.1f" % (sel["size"].mean() / 1e6))
sel.to_csv(os.path.join(P, "slides_chief_manifest.csv"), index=False)
# speed + format probe on the smallest selected file
r0 = sel.sort_values("size").iloc[len(sel) // 2]
p = os.path.join(D, os.path.basename(r0["path"]))
t = time.time()
with requests.get(RES + r0["path"], stream=True, timeout=120) as r:
    r.raise_for_status()
    with open(p, "wb") as f:
        for c in r.iter_content(1 << 20): f.write(c)
dt = time.time() - t
print("probe download: %.1f MB in %.1fs = %.2f MB/s" % (os.path.getsize(p) / 1e6, dt, os.path.getsize(p) / 1e6 / dt))
x = torch.load(p, map_location="cpu", weights_only=False)
print("type:", type(x), "| shape:", getattr(x, "shape", None), "| dtype:", getattr(x, "dtype", None))
if isinstance(x, dict): print("keys:", list(x.keys())[:10])
