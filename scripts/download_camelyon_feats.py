"""Download pre-extracted CAMELYON patch features from Hugging Face Dearcat/CPathPatchFeature (Apache-2.0).

usage: python -P -E scripts/download_camelyon_feats.py <folder> <pattern> <outdir>
  e.g. chief/pt_files patient_ H:/unicancer-data/camelyon/c17_chief     (CAMELYON17 features, 5 hospitals)
       patches patient_ H:/unicancer-data/camelyon/c17_coords             (patch coordinates, h5)
Resumable: skips files whose size already matches; writes to .part then renames. Logs to stdout.
Files are pickled torch tensors: load them only with torch.load(..., weights_only=True).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

API = "https://huggingface.co/api/datasets/Dearcat/CPathPatchFeature/tree/main/camelyon/{enc}"
RES = "https://huggingface.co/datasets/Dearcat/CPathPatchFeature/resolve/main/camelyon/{enc}/{name}"


def list_files(enc):
    url, out = API.format(enc=enc) + "?limit=1000", []
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-downloader"})) as r:
            out += json.load(r)
            link = r.headers.get("Link") or ""
        url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    return [(os.path.basename(f["path"]), f.get("size", 0)) for f in out if f["type"] == "file"]


def main(enc, pattern, outdir):
    os.makedirs(outdir, exist_ok=True)
    files = [f for f in list_files(enc) if f[0].startswith(pattern)]
    total = sum(s for _, s in files)
    print(f"{len(files)} files, {total/1e9:.2f} GB", flush=True)
    with open(os.path.join(outdir, "_manifest.tsv"), "w") as fh:
        fh.writelines(f"{n}\t{s}\n" for n, s in files)
    done_b, t0 = 0, time.time()
    for i, (name, size) in enumerate(files):
        dst = os.path.join(outdir, name)
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            done_b += size
            continue
        for attempt in range(5):
            rc = subprocess.call(["curl", "-sL", "--fail", "--retry", "3", "-C", "-", "-o", dst + ".part",
                                  RES.format(enc=enc, name=name)])
            if rc == 0 and os.path.getsize(dst + ".part") == size:
                os.replace(dst + ".part", dst)
                break
            if os.path.exists(dst + ".part") and os.path.getsize(dst + ".part") > size:
                os.remove(dst + ".part")
            time.sleep(20 * (attempt + 1))
        else:
            print(f"FAILED {name}", flush=True)
            continue
        done_b += size
        if i % 10 == 0:
            el = time.time() - t0
            print(f"{i+1}/{len(files)} {done_b/1e9:.2f} GB, {done_b/1e6/max(el,1):.1f} MB/s", flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
