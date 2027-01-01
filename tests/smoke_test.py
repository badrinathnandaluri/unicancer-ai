"""Smoke test of the app's API: every endpoint answers, bad input gets a clear 4xx, and the numbers are in range.

Runs in-process (FastAPI TestClient), no server needed. Uses only files inside the repo (demo images and cases),
plus a synthetic mammogram, so it works without the external data disk.

    python tests/smoke_test.py          # about 30-60 s; loads the shared ResNet50 once (~700 MB RAM)

Exits non-zero on the first failure. Checks behaviour, not accuracy: accuracy lives in results_*.md.
"""
import base64
import io
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
os.chdir(os.path.join(ROOT, "app"))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import server  # noqa: E402

c = TestClient(server.app)
n_ok = 0


def check(cond, what):
    global n_ok
    if not cond:
        print("FAIL:", what)
        sys.exit(1)
    n_ok += 1
    print("ok  ", what)


def get(path, status=200):
    r = c.get(path)
    check(r.status_code == status, f"GET {path} -> {r.status_code}")
    return r


def post(path, body, status=200):
    t = time.time()
    r = c.post(path, json=body)
    check(r.status_code == status, f"POST {path} -> {r.status_code} ({time.time() - t:.1f}s)"
          + ("" if r.status_code == status else " " + r.text[:200]))
    return r


def data_url(im, fmt="PNG"):
    buf = io.BytesIO(); im.save(buf, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def is_prob(x):
    return isinstance(x, (int, float)) and 0.0 <= x <= 1.0


# ---- overview and static
info = get("/api/info").json()
check("modules" in info and "calibration" in info, "info has modules and calibration")
check("\u00c2" not in json.dumps(info, ensure_ascii=False), "info text has no mojibake")
for k, cal in info["calibration"].items():
    check(cal["a"] == cal["a"] and cal["cap_log10"] > 0, f"calibration {k}: finite slope, positive cap")
check("<html" in get("/").text.lower(), "index page served")

# ---- risk
schema = get("/api/risk/schema").json()
ans = {f["field"]: f["options"][min(3, len(f["options"]) - 1)]["code"] for f in schema}
r = post("/api/risk", {"answers": ans}).json()
check(is_prob(r["p"]) and r["per_1000"] > 0, f"risk p in range ({r['per_1000']} per 1000)")
young, old = (post("/api/risk", {"answers": {"agegrp": a}}).json()["per_1000"] for a in (1, 8))
check(young < old, f"risk rises with age (35-39: {young}, 70-74: {old} per 1000)")
check(post("/api/risk", {"answers": {"agegrp": 1, "density": 9}}).json()["per_1000"] == young, "a blank (unknown) answer does not change the estimate")
post("/api/risk", {"answers": {"agegrp": 99}}, 422)

# ---- tissue RNA
cases = get("/api/cases").json()
check(len(cases) > 10, f"{len(cases)} RNA demo cases")
r = get(f"/api/cases/{cases[0]['id']}").json()
check(is_prob(r["result"]["predictions"][0]["probs"][1]), "RNA case scored")
get("/api/cases/not-a-case", 404)
tsv = get("/api/sample-upload").text.strip().split("\n")[1:]
genes = {g: float(v) for g, v in (line.split("\t") for line in tsv)}
r = post("/api/predict", {"sample_name": "smoke", "genes": genes}).json()
check(is_prob(r["predictions"][0]["probs"][1]), "RNA upload scored")
post("/api/predict", {"genes": {"ENSG0": 1.0}}, 422)

# ---- ultrasound (marked lesion)
us = get("/api/us/cases").json()
check(len(us) > 10 and all("lesion_box" in u for u in us), f"{len(us)} ultrasound demo cases with boxes")
r = get(f"/api/us/cases/{us[0]['id']}").json()
check(is_prob(r["result"]["p"]) and "fold without" in r["result"]["model"], "ultrasound demo scored by a model that never saw its hospital")
img = Image.open(os.path.join(ROOT, "app", "data", "us_demo", us[0]["id"] + ".png"))
post("/api/us/predict", {"image": data_url(img)}, 422)
r = post("/api/us/predict", {"image": data_url(img), "lesion_box": us[0]["lesion_box"]}).json()
check(is_prob(r["p"]) and r["explanation"].get("crop_box"), "ultrasound upload with box scored, crop returned")
get("/api/us/cases/nope", 404)
if get("/api/info").json()["modules"]["ultrasound"]["finder"]:  # lesion finder (only once its model is built)
    f = post("/api/us/locate", {"image": data_url(img)}).json()
    w, h = img.size
    check(len(f["box"]) == 4 and 0 <= f["box"][0] < f["box"][2] <= w and 0 <= f["box"][1] < f["box"][3] <= h, "finder box inside the image")
    check(is_prob(f["max_p"]) and f["map"].startswith("data:image/png") and f["message"], "finder returns confidence, map and message")
    r = post("/api/us/predict", {"image": data_url(img), "lesion_box": f["box"]}).json()
    check(is_prob(r["p"]), "found box can be scored like a drawn box")
    f = get(f"/api/us/cases/{us[0]['id']}/locate").json()
    check("finder without" in f["model"] and is_prob(f["p_with_found_box"]) and 0 <= f["iou_with_reader_box"] <= 1,
          "demo finder never saw the hospital; IoU and both scores returned")
    get("/api/us/cases/nope/locate", 404)
    post("/api/us/locate", {"image": "not an image"}, 422)

# ---- mammogram (whole image)
m = get("/api/mammo").json()
check(len(m["cases"]) > 5 and m["caveats"], f"{len(m['cases'])} mammogram demo cases with caveats")
get(f"/api/mammo/truth/{m['cases'][0]['id']}")
get("/api/mammo/truth/nope", 404)
syn = Image.new("L", (1000, 1500), 0)  # synthetic breast: bright half-ellipse with texture
ImageDraw.Draw(syn).ellipse((-700, 100, 800, 1400), fill=140)
a = np.asarray(syn, np.float32) + np.random.default_rng(0).normal(0, 12, (1500, 1000)) * (np.asarray(syn) > 0)
syn = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
r = post("/api/mammo/predict", {"image": data_url(syn)}).json()
check(is_prob(r["p"]) and r["explanation"]["n_tiles"] > 0, f"synthetic mammogram scored ({r['explanation']['n_tiles']} tiles)")
post("/api/mammo/predict", {"image": data_url(Image.new("L", (800, 1200), 0))}, 422)
post("/api/mammo/predict", {"image": "data:image/png;base64,bm90IGFuIGltYWdl"}, 422)

# ---- mammogram (marked finding)
f = get("/api/mammo/findings").json()
check(len(f["cases"]) > 5, f"{len(f['cases'])} finding demo cases")
post("/api/mammo/finding", {"image": data_url(syn)}, 422)
r = post("/api/mammo/finding", {"image": data_url(syn), "lesion_box": [200, 600, 360, 760]}).json()
check(is_prob(r["p"]), "marked finding scored")

# ---- slides
s = get("/api/slides").json()
check(s.get("source_file") and len(s.get("slides", [])) > 0, f"{len(s['slides'])} slides served from {s['source_file']}")

# ---- fusion
r = post("/api/fusion", {"risk_answers": ans, "mammo_case": m["cases"][0]["id"],
                         "ultrasound_case": us[0]["id"], "rna_case": cases[0]["id"]}).json()
w = r["waterfall"]
check(len(w) == 4 and is_prob(r["posterior"]), f"fusion of risk + 3 tests (posterior {r['posterior']:.3f})")
check(abs(w[-1]["prob"] - r["posterior"]) < 1e-3, "waterfall ends at the posterior")
band = "unlikely" if r["posterior"] <= 0.02 else "uncertain" if r["posterior"] < 0.95 else "likely"
check(r.get("decision") == band and r.get("decision_rule"), f"decision '{r.get('decision')}' matches the BI-RADS band of the posterior")
check(any("different people" in n for n in r["notes"]), "fusion warns that demo cases are different people")
odds = lambda p: p / (1 - p)
lr = np.prod([s_["lr"] for s_ in w[1:]])
check(abs(np.log10(odds(r["pretest"]) * lr) - np.log10(odds(r["posterior"]))) < 1e-2, "posterior odds = pre-test odds x product of LRs")
r = post("/api/fusion", {}).json()
check(abs(r["posterior"] - r["pretest"]) < 1e-9, "no evidence: posterior = pre-test")
for k in ("mammo_case", "ultrasound_case", "rna_case"):
    post("/api/fusion", {k: "nope"}, 404)

# ---- evidence pages
have = [k for k, v in server.EVIDENCE.items() if os.path.exists(os.path.join(server.REPO, v[1]))]
check(len(have) >= 10, f"{len(have)} of {len(server.EVIDENCE)} evidence pages present")
for name in have:
    get(f"/api/evidence/{name}")
get("/api/evidence/nope", 404)

print(f"\nall {n_ok} checks passed")
