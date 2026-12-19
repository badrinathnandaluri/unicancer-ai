"""Download the CMMD mammography collection (TCIA, CC BY 4.0) series by series through the public NBIA API.

usage: python -P -E scripts/download_cmmd.py <series.json> <outdir>
series.json = https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries?Collection=CMMD
Each series is fetched as a zip (getImage) and unpacked to <outdir>/<PatientID>/<SeriesInstanceUID>/.
Resumable: a series whose folder holds the expected number of .dcm files is skipped.
"""
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="


def fetch(uid, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(API + uid, timeout=300) as r:
                return r.read()
        except Exception as e:  # network hiccup: back off and retry
            print("retry", uid[-12:], k, e, flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError("failed " + uid)


def one(s, out):
    d = os.path.join(out, s["PatientID"], s["SeriesInstanceUID"])
    if os.path.isdir(d) and len([f for f in os.listdir(d) if f.endswith(".dcm")]) >= s["ImageCount"]:
        return 0
    raw = fetch(s["SeriesInstanceUID"])
    tmp = d + ".tmp"
    os.makedirs(tmp, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for n in z.namelist():
            base = os.path.basename(n)
            if base and not base.startswith(".") and ".." not in n:
                with open(os.path.join(tmp, base), "wb") as fh:
                    fh.write(z.read(n))
    if os.path.isdir(d):  # partial folder from an interrupted run
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        os.rmdir(d)
    os.rename(tmp, d)
    return len(raw)


def main(series_json, out, workers=4):
    from concurrent.futures import ThreadPoolExecutor
    S = json.load(open(series_json))
    t0, done_bytes = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        for i, n in enumerate(ex.map(lambda s: one(s, out), S)):
            done_bytes += n
            if (i + 1) % 25 == 0:
                el = time.time() - t0
                print(f"{i+1}/{len(S)} {done_bytes/1e9:.2f} GB this run, {done_bytes/1e6/max(el,1):.1f} MB/s", flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
