"""Resumable GDC downloader for TCGA-BRCA (open-access only).

Downloads tumor + normal tissue expression, copy number (ASCAT3), mutation (MAF),
miRNA, protein, and clinical supplement files into H:\\unicancer-data\\raw.
Safe to re-run: existing files with a matching md5 are skipped.
"""
import os, sys, json, time, hashlib, threading, ctypes, csv
from concurrent.futures import ThreadPoolExecutor
import requests

B = "https://api.gdc.cancer.gov"
ROOT = r"H:\unicancer-data"
RAW = os.path.join(ROOT, "raw")
LOG = os.path.join(ROOT, "logs", "download.log")
MIN_FREE_GB = 20
THREADS = 6

def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def free_gb(path):
    import shutil
    return shutil.disk_usage(path).free / 1e9

# keep the PC awake while this process runs
try:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
except Exception:
    pass

def base_filters(data_type, workflow=None, fmt=None):
    c = [
        {"op": "=", "content": {"field": "cases.project.project_id", "value": "TCGA-BRCA"}},
        {"op": "=", "content": {"field": "access", "value": "open"}},
        {"op": "in", "content": {"field": "data_type", "value": [data_type]}},
    ]
    if workflow:
        c.append({"op": "in", "content": {"field": "analysis.workflow_type", "value": [workflow]}})
    if fmt:
        c.append({"op": "in", "content": {"field": "data_format", "value": [fmt]}})
    return {"op": "and", "content": c}

GROUPS = {
    "expression_star_counts": base_filters("Gene Expression Quantification", "STAR - Counts"),
    "copy_number_ascat3": base_filters("Gene Level Copy Number", "ASCAT3"),
    "mutation_maf": base_filters("Masked Somatic Mutation"),
    "mirna": base_filters("miRNA Expression Quantification"),
    "protein_rppa": base_filters("Protein Expression Quantification"),
    "clinical_supplement": base_filters("Clinical Supplement", None, "BCR XML"),
}
FIELDS = ",".join(["file_id", "file_name", "file_size", "md5sum", "data_type", "analysis.workflow_type",
                   "cases.submitter_id", "associated_entities.entity_submitter_id",
                   "associated_entities.entity_type"])

def list_group(name, flt):
    r = requests.get(B + "/files", params={"filters": json.dumps(flt), "size": 5000, "fields": FIELDS}, timeout=180)
    r.raise_for_status()
    hits = r.json()["data"]["hits"]
    out = []
    for h in hits:
        ents = [e["entity_submitter_id"] for e in h.get("associated_entities", [])]
        cases = [c["submitter_id"] for c in h.get("cases", [])]
        out.append({"group": name, "file_id": h["file_id"], "file_name": h["file_name"], "size": h["file_size"],
                    "md5": h["md5sum"], "case": ";".join(cases), "entities": ";".join(ents)})
    return out

def md5_of(path):
    m = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            m.update(chunk)
    return m.hexdigest()

stats = {"ok": 0, "skipped": 0, "failed": 0, "bytes": 0}
lock = threading.Lock()

def fetch(item):
    d = os.path.join(RAW, item["group"])
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, item["file_id"] + "__" + item["file_name"])
    if os.path.exists(path) and os.path.getsize(path) == item["size"] and md5_of(path) == item["md5"]:
        with lock: stats["skipped"] += 1
        return
    for attempt in range(1, 6):
        try:
            if free_gb(ROOT) < MIN_FREE_GB:
                raise RuntimeError("free space below %d GB, stopping" % MIN_FREE_GB)
            tmp = path + ".part"
            with requests.get(B + "/data/" + item["file_id"], stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if md5_of(tmp) != item["md5"]:
                raise IOError("md5 mismatch")
            os.replace(tmp, path)
            with lock:
                stats["ok"] += 1
                stats["bytes"] += item["size"]
                n = stats["ok"] + stats["skipped"]
                if n % 200 == 0:
                    log("progress: %d files done, %.2f GB downloaded, %d failed" % (n, stats["bytes"] / 1e9, stats["failed"]))
            return
        except RuntimeError:
            raise
        except Exception as e:
            time.sleep(2 * attempt)
            if attempt == 5:
                log("FAILED %s %s: %s" % (item["group"], item["file_id"], e))
                with lock: stats["failed"] += 1

def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    only = sys.argv[1:]  # optional group names
    allitems = []
    for name, flt in GROUPS.items():
        if only and name not in only:
            continue
        items = list_group(name, flt)
        log("listed %-26s files=%5d  size=%.2f GB" % (name, len(items), sum(i["size"] for i in items) / 1e9))
        allitems += items
    man = os.path.join(ROOT, "processed", "download_manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(allitems[0].keys()))
        w.writeheader(); w.writerows(allitems)
    log("manifest written: %s (%d files, %.2f GB total)" % (man, len(allitems), sum(i["size"] for i in allitems) / 1e9))
    log("free space on H: %.1f GB" % free_gb(ROOT))
    t0 = time.time()
    try:
        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(fetch, allitems))
    except RuntimeError as e:
        log("STOPPED: %s" % e)
        sys.exit(2)
    log("DONE in %.1f min: ok=%d skipped=%d failed=%d downloaded=%.2f GB" %
        ((time.time() - t0) / 60, stats["ok"], stats["skipped"], stats["failed"], stats["bytes"] / 1e9))

if __name__ == "__main__":
    main()
