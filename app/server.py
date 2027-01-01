"""UNICANCER AI app backend: multi-modal breast cancer evidence with explanations.

Run from the repo root:  python -P -E -m uvicorn --app-dir app server:app --port 8765
Then open http://127.0.0.1:8765

Modules (each validated separately; see results_*.md):
  risk        BCSC risk factors -> pre-test probability (person level)
  ultrasound  BUSI-trained image model -> likelihood ratio + heat map (person level, a found lesion)
  tissue RNA  TCGA-trained expression model -> likelihood ratio + gene contributions (biopsy tissue)
  slides      CAMELYON17 attention-MIL -> lymph-node metastasis (staging, after diagnosis)
  blood       serum miRNA: documented negative result, not used as evidence
"""
import base64
import io
import json
import os
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from detection import DetectionPredictor
from fusion import PRETEST_PRESETS, combine, make_evidence
from predictor_interface import predict_case, register
from risk import RiskModel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
M = lambda *p: os.path.join(HERE, "models", *p)  # noqa: E731
D = lambda *p: os.path.join(HERE, "data", *p)  # noqa: E731
EVIDENCE = {
    "external": ("Tissue RNA: external test (GSE58135)", "results_external_gse58135.md"),
    "healthy": ("Tissue RNA: TCGA + GTEx healthy donors", "results_healthy.md"),
    "ultrasound_lodo": ("Ultrasound: three hospitals, lesion region vs whole image", "results_ultrasound_lodo.md"),
    "ultrasound_lodo_extra": ("Ultrasound: penalty chosen on training hospitals (current model)", "results_ultrasound_lodo_extra.md"),
    "ultrasound_localise": ("Ultrasound: lesion finder (no box needed), tested on unseen hospitals", "results_ultrasound_localise.md"),
    "ultrasound_dino": ("Ultrasound: DINOv2 vs ResNet50 features", "results_ultrasound_dino.md"),
    "ultrasound": ("Ultrasound: first model, BUSI only + external tests", "results_ultrasound.md"),
    "fusion_check": ("Fusion check: AI + radiologist BI-RADS on the same women", "results_fusion_check.md"),
    "mammo": ("Mammography: DMID (India), internal", "results_mammo_dmid.md"),
    "mammo_cmmd": ("Mammography: external test on CMMD (China, digital)", "results_mammo_cmmd.md"),
    "mammo_mias": ("Mammography: external test on MIAS (UK, film)", "results_mammo_mias.md"),
    "mammo_mias_phys": ("Mammography: MIAS at matched physical scale", "results_mammo_mias_phys.md"),
    "mammo_roi": ("Mammography: marked finding across sites", "results_mammo_roi.md"),
    "risk": ("Risk factors: BCSC", "results_risk.md"),
    "explanations": ("Explanations: are they faithful? (deletion tests, pathologist outlines)", "results_explanations.md"),
    "fusion_check_cmmd": ("Fusion check 2: age + mammogram on the same women (CMMD)", "results_fusion_check_cmmd.md"),
    "slides_r50": ("Lymph-node slides: CAMELYON17 (current model, with maps)", "results_slides_camelyon17_r50.md"),
    "slides": ("Lymph-node slides: CAMELYON17 with CHIEF features", "results_slides_camelyon17.md"),
    "blood1": ("Blood miRNA: GSE73002 (confound found)", "results_blood.md"),
    "blood2": ("Blood miRNA: GSE211692 (sources and dates)", "results_blood_gse211692.md"),
    "blood3": ("Blood miRNA: GSE255660 (prospective, null)", "results_blood_gse255660.md"),
    "histo": ("Histology patches: cross-site failure", "results_loso.md"),
}
CAL = json.load(open(M("calibration.json"))) if os.path.exists(M("calibration.json")) else {}

# ---------------- tissue RNA (existing detection module)
detector = DetectionPredictor(M("detection_v1.joblib"))
register(detector)
_d = np.load(D("demo_cases.npz"), allow_pickle=False)
CASES = {str(i): {"id": str(i), "source": str(s), "label": str(lb), "desc": str(ds), "note": str(n), "row": k}
         for k, (i, s, lb, ds, n) in enumerate(zip(_d["ids"], _d["source"], _d["label"], _d["desc"], _d["note"]))}
DEMO_TPM = _d["tpm"]
TUMOR = {"tumor_er", "tumor_tnbc"}

# ---------------- risk
risk = RiskModel(M("risk_bcsc_v1.joblib"))

# ---------------- ultrasound (loaded lazily: the backbone costs ~100 MB and a few seconds)
_us = {}


US_BUNDLE = "ultrasound_roi_v2.joblib" if os.path.exists(M("ultrasound_roi_v2.joblib")) and os.environ.get("US_MODEL") != "v1" \
    else "ultrasound_v1.joblib"


def us():
    if "p" not in _us:
        from ultrasound import UltrasoundPredictor
        _us["p"] = UltrasoundPredictor(M(US_BUNDLE))
    return _us["p"]


FINDER = M("us_localiser_v1.pt")


def finder():
    if "f" not in _us:
        from us_localiser import LesionFinder
        _us["f"] = LesionFinder(FINDER, us().net)  # shares the ResNet50 (its first three stages)
    return _us["f"]


def mammo():
    if "m" not in _us:
        from mammo import MammoPredictor
        _us["m"] = MammoPredictor(M("mammo_v1.joblib"), net=us().net)  # shares the ResNet50 with the ultrasound module
    return _us["m"]


def _summaries():
    """headline numbers for the overview, read from the saved held-out scores."""
    import joblib
    from sklearn.metrics import roc_auc_score
    out = {}
    if os.path.exists(M("mammo_v1.joblib")):
        o = joblib.load(M("mammo_v1.joblib"))["oof"]
        out["mammo_cv_auc"] = round(float(roc_auc_score(o["y"], o["p"])), 3)
    if US_BUNDLE.startswith("ultrasound_roi") and os.path.exists(M(US_BUNDLE)):
        lodo = joblib.load(M(US_BUNDLE))["lodo"]
        out["us_lodo_auc"] = {k: round(float(roc_auc_score(v[0], v[1])), 3) for k, v in lodo.items()}
    return out


SUMMARY = _summaries()
MAMMO_FINDING_CAVEATS = [
    "Research prototype, not a medical device. Do not use for diagnosis or treatment decisions.",
    "Scores a finding that a reader has already marked (draw the box tightly around it); it does not search the image.",
    "Trained on DMID (India, digital) and MIAS (UK, film). Across sites: DMID-trained model on MIAS AUC 0.71, "
    "MIAS-trained model on DMID AUC 0.56. The radiologist's description of the finding was often as informative.",
]


def mammo_roi():
    if "mr" not in _us:
        from ultrasound import UltrasoundPredictor
        _us["mr"] = UltrasoundPredictor(M("mammo_roi_v1.joblib"), net=us().net, caveats=MAMMO_FINDING_CAVEATS)
    return _us["mr"]


MAMMO_ROI = json.load(open(D("mammo_roi_demo.json"))) if os.path.exists(D("mammo_roi_demo.json")) else {}
MAMMO = json.load(open(D("mammo_demo.json"))) if os.path.exists(D("mammo_demo.json")) else {}
MAMMO_BY_ID = {c["id"]: c for c in MAMMO.get("cases", [])}
US_DEMO = json.load(open(D("us_demo", "index.json"))) if os.path.exists(D("us_demo", "index.json")) else []
US_BY_ID = {c["id"]: c for c in US_DEMO}
def _slides():
    """the r50 run carries attention maps (its patch order matches the coordinates); CHIEF has scores only."""
    pref = os.environ.get("SLIDES_JSON")
    for f in ([pref] if pref else []) + ["slides_demo_r50.json", "slides_demo.json"]:
        if os.path.exists(D(f)):
            j = json.load(open(D(f)))
            if f == "slides_demo_r50.json" and not j.get("maps") and not pref:
                continue
            j["source_file"] = f
            return j
    return {}


SLIDES = _slides()

app = FastAPI(title="UNICANCER AI", version="multimodal-v1")


def evidence_for(modality, p, explanation=None, caveats=None):
    if modality not in CAL:
        return None
    c = CAL[modality]
    return make_evidence(modality, c["title"], p, c, c["level"], explanation, caveats)


@app.get("/api/info")
def info():
    b = detector.bundle
    return {"modules": {
        "risk": {"version": risk.version, "test_auc": round(risk.b["test_auc"], 3), "base_rate_per_1000": round(risk.b["base_rate_per_1000"], 2)},
        "tissue_rna": {"version": detector.version, "n_train": b["n_train"], "n_model_genes": int(len(detector.model_gene_idx)),
                       "n_gene_table": int(len(detector.ens)), "evidence": b["evidence"]},
        "ultrasound": {"available": os.path.exists(M(US_BUNDLE)), "n_demo": len(US_DEMO), "bundle": US_BUNDLE,
                       "needs_lesion_box": US_BUNDLE.startswith("ultrasound_roi"), "finder": os.path.exists(FINDER)},
        "slides": {"available": bool(SLIDES)},
        "mammo": {"available": bool(MAMMO) and os.path.exists(M("mammo_v1.joblib")), "n_demo": len(MAMMO_BY_ID),
                  "finding_available": bool(MAMMO_ROI) and os.path.exists(M("mammo_roi_v1.joblib"))},
        "blood": {"status": "not used: no validated signal (see evidence)"}},
        "calibration": CAL, "pretest_presets": PRETEST_PRESETS, "summary": SUMMARY,
        "evidence_pages": {k: v[0] for k, v in EVIDENCE.items() if os.path.exists(os.path.join(REPO, v[1]))}}


# ---------- risk
@app.get("/api/risk/schema")
def risk_schema():
    return risk.schema()


class RiskIn(BaseModel):
    answers: dict


@app.post("/api/risk")
def risk_predict(body: RiskIn):
    try:
        return risk.predict(body.answers)
    except (ValueError, TypeError) as e:
        raise HTTPException(422, str(e))


# ---------- tissue RNA
@app.get("/api/cases")
def cases():
    return [{k: v for k, v in c.items() if k != "row"} for c in CASES.values()]


@lru_cache(maxsize=512)
def _case_result(case_id):
    c = CASES[case_id]
    res = predict_case(case_id, {"omics": {"tpm_vector": DEMO_TPM[c["row"]]}}).to_dict()
    res["truth"] = {"group": c["label"], "desc": c["desc"], "is_tumor": c["label"] in TUMOR}
    return res


@app.get("/api/cases/{case_id}")
def case(case_id: str):
    if case_id not in CASES:
        raise HTTPException(404, "unknown case")
    return {"case": {k: v for k, v in CASES[case_id].items() if k != "row"}, "result": _case_result(case_id)}


class Upload(BaseModel):
    sample_name: str = "uploaded sample"
    genes: dict


@app.post("/api/predict")
def predict(body: Upload):
    if len(body.genes) < 1000:
        raise HTTPException(422, f"Only {len(body.genes)} genes received; a whole-transcriptome TPM profile is needed.")
    try:
        return predict_case(body.sample_name, {"omics": {"genes": body.genes}}).to_dict()
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/api/sample-upload", response_class=PlainTextResponse)
def sample_upload(case_id: str = "healthy"):
    pick = next(c for c in CASES.values() if c["label"] == "healthy_mammoplasty") if case_id == "healthy" else CASES.get(case_id)
    if pick is None:
        raise HTTPException(404, "unknown case")
    v = DEMO_TPM[pick["row"]]
    return "gene\ttpm\n" + "\n".join(f"{e}\t{x:.4f}" for e, x in zip(detector.ens, v)) + "\n"


# ---------- ultrasound
@app.get("/api/us/cases")
def us_cases():
    return [{k: v for k, v in c.items() if k not in ("file",)} for c in US_DEMO]


@lru_cache(maxsize=256)
def _us_case(case_id):
    c = US_BY_ID[case_id]
    im = Image.open(D("us_demo", c["file"]))
    r = us().predict_image(im, lesion_box=c.get("lesion_box"), cohort=c.get("cohort"))
    r["truth"] = {"label": c["label"], "is_malignant": c["label"] == "malignant"}
    return r


@app.get("/api/us/cases/{case_id}")
def us_case(case_id: str):
    if case_id not in US_BY_ID:
        raise HTTPException(404, "unknown case")
    r = dict(_us_case(case_id))
    ev = evidence_for("ultrasound", r["p"])
    r["evidence"] = ev.__dict__ if ev else None
    return {"case": {k: v for k, v in US_BY_ID[case_id].items() if k != "file"}, "result": r}


class ImageIn(BaseModel):
    image: str  # data URL or base64 PNG/JPEG
    lesion_box: list[float] | None = None  # x0, y0, x1, y1 in image pixels (needed by the lesion-ROI model)


def _decode_image(data):
    try:
        im = Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[-1])))
        im.load()
    except Exception:
        raise HTTPException(422, "Could not read the image. Send a PNG or JPEG.")
    if max(im.size) > 6000:
        raise HTTPException(422, "Image too large.")
    return im


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    return inter / ((a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter)


class ImageOnly(BaseModel):
    image: str  # data URL or base64 PNG/JPEG


@app.post("/api/us/locate")
def us_locate(body: ImageOnly):
    """proposes the lesion box for an uploaded image (the reader then accepts it or draws their own)."""
    if not os.path.exists(FINDER):
        raise HTTPException(404, "lesion finder not built yet")
    return finder().find(_decode_image(body.image))


@lru_cache(maxsize=128)
def _us_locate_case(case_id):
    c = US_BY_ID[case_id]
    im = Image.open(D("us_demo", c["file"]))
    rb = c.get("lesion_box")
    r = finder().find(im, cohort=c.get("cohort"), ref_box=rb)
    r["p_with_found_box"] = us().predict_image(im, lesion_box=r["box"], cohort=c.get("cohort"))["p"]
    r["p_with_reader_box"] = _us_case(case_id)["p"]
    r["iou_with_reader_box"] = round(_iou(r["box"], rb), 3) if rb else None
    return r


@app.get("/api/us/cases/{case_id}/locate")
def us_case_locate(case_id: str):
    """demo case: what the finder that never saw this hospital proposes, and the score with its box."""
    if case_id not in US_BY_ID:
        raise HTTPException(404, "unknown case")
    if not os.path.exists(FINDER):
        raise HTTPException(404, "lesion finder not built yet")
    return _us_locate_case(case_id)


@app.post("/api/us/predict")
def us_predict(body: ImageIn):
    im = _decode_image(body.image)
    b = body.lesion_box
    if b is not None and (len(b) != 4 or b[2] - b[0] < 8 or b[3] - b[1] < 8):
        raise HTTPException(422, "The lesion box must be x0, y0, x1, y1 and at least 8 pixels each way.")
    try:
        r = us().predict_image(im, lesion_box=b)
    except ValueError as e:
        raise HTTPException(422, str(e))
    ev = evidence_for("ultrasound", r["p"])
    r["evidence"] = ev.__dict__ if ev else None
    return r


# ---------- mammography (demo maps are pre-computed out-of-fold; uploads are scored live)
@app.get("/api/mammo")
def mammo_demo():
    if not MAMMO:
        raise HTTPException(404, "mammography module not built yet")
    from mammo import CAVEATS as MAMMO_CAVEATS
    out = dict(MAMMO)
    out["caveats"] = MAMMO_CAVEATS
    out["cases"] = [{k: v for k, v in c.items() if k != "map_truth"} | {"evidence": (lambda e: e.__dict__ if e else None)(evidence_for("mammo", c["score"]))}
                    for c in MAMMO["cases"]]
    return out


@app.get("/api/mammo/truth/{case_id}")
def mammo_truth(case_id: str):
    if case_id not in MAMMO_BY_ID:
        raise HTTPException(404, "unknown case")
    c = MAMMO_BY_ID[case_id]
    return {"label": c["label"], "map_truth": c["map_truth"]}


@app.post("/api/mammo/predict")
def mammo_predict(body: ImageIn):
    try:
        raw = base64.b64decode(body.image.split(",", 1)[-1])
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception:
        raise HTTPException(422, "Could not read the image. Send a PNG, JPEG or TIFF.")
    if max(im.size) > 8000:
        raise HTTPException(422, "Image too large.")
    try:
        r = mammo().predict_image(im)
    except ValueError as e:
        raise HTTPException(422, str(e))
    ev = evidence_for("mammo", r["p"])
    r["evidence"] = ev.__dict__ if ev else None
    return r


@app.get("/api/mammo/findings")
def mammo_findings():
    if not MAMMO_ROI:
        raise HTTPException(404, "finding-level mammography module not built yet")
    out = dict(MAMMO_ROI)
    out["caveats"] = MAMMO_FINDING_CAVEATS
    out["cases"] = [c | {"evidence": (lambda e: e.__dict__ if e else None)(evidence_for("mammo_finding", c["p"]))} for c in MAMMO_ROI["cases"]]
    return out


@app.post("/api/mammo/finding")
def mammo_finding(body: ImageIn):
    from ultrasound import square_box
    b = body.lesion_box
    if b is None or len(b) != 4 or b[2] - b[0] < 8 or b[3] - b[1] < 8:
        raise HTTPException(422, "Mark the finding with a box (x0, y0, x1, y1), at least 8 pixels each way.")
    try:
        raw = base64.b64decode(body.image.split(",", 1)[-1])
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception:
        raise HTTPException(422, "Could not read the image. Send a PNG, JPEG or TIFF.")
    if max(im.size) > 8000:
        raise HTTPException(422, "Image too large.")
    x0, y0, x1, y1 = square_box(b, 0.25)
    s = x1 - x0  # show the finding large: a context window 3x the scored square (same scored pixels)
    im = im.convert("L").crop((x0 - s, y0 - s, x1 + s, y1 + s))
    r = mammo_roi().predict_image(im, lesion_box=[b[0] - (x0 - s), b[1] - (y0 - s), b[2] - (x0 - s), b[3] - (y0 - s)])
    ev = evidence_for("mammo_finding", r["p"])
    r["evidence"] = ev.__dict__ if ev else None
    return r


# ---------- slides (pre-computed leave-one-hospital-out results)
@app.get("/api/slides")
def slides():
    if not SLIDES:
        raise HTTPException(404, "slide module not built yet")
    return SLIDES


# ---------- fusion
class FusionIn(BaseModel):
    pretest: float | None = None
    risk_answers: dict | None = None
    mammo_case: str | None = None
    mammo_p: float | None = None
    ultrasound_case: str | None = None
    ultrasound_p: float | None = None
    rna_case: str | None = None
    rna_p: float | None = None


@app.post("/api/fusion")
def fusion(body: FusionIn):
    steps_note = []
    if body.risk_answers:
        try:
            rr = risk.predict(body.risk_answers)
        except (ValueError, TypeError) as e:
            raise HTTPException(422, str(e))
        pre, pre_src = rr["p"], "risk factors (BCSC model)"
    elif body.pretest is not None:
        pre, pre_src = body.pretest, "chosen setting"
    else:
        pre, pre_src = PRETEST_PRESETS["screening"][0], "screening population default"
    evs = []
    if body.mammo_case or body.mammo_p is not None:
        if body.mammo_case and body.mammo_case not in MAMMO_BY_ID:
            raise HTTPException(404, "unknown mammography case")
        p = MAMMO_BY_ID[body.mammo_case]["score"] if body.mammo_case else body.mammo_p
        e = evidence_for("mammo", p)
        if e:
            evs.append(e)
    if body.ultrasound_case and body.ultrasound_case not in US_BY_ID:
        raise HTTPException(404, "unknown ultrasound case")
    if body.rna_case and body.rna_case not in CASES:
        raise HTTPException(404, "unknown RNA case")
    if body.ultrasound_case or body.ultrasound_p is not None:
        p = _us_case(body.ultrasound_case)["p"] if body.ultrasound_case else body.ultrasound_p
        e = evidence_for("ultrasound", p)
        if e:
            evs.append(e)
    if body.rna_case or body.rna_p is not None:
        p = _case_result(body.rna_case)["predictions"][0]["probs"][1] if body.rna_case else body.rna_p
        e = evidence_for("tissue_rna", p)
        if e:
            evs.append(e)
    out = combine(pre, evs)
    out["pretest_source"] = pre_src
    if any(e.modality == "ultrasound" for e in evs) and (body.risk_answers or body.pretest is None or body.pretest < 0.02):
        steps_note.append("The ultrasound likelihood ratio compares malignant with benign lesions, so it applies once a lesion "
                          "has been found. Starting from a screening-level probability (risk factors) ignores the step "
                          "'a lesion was found', which raises the odds on its own; the result is therefore conservative. "
                          "For a woman with a finding, start from the 'symptomatic' setting instead.")
    if sum(bool(x) for x in (body.mammo_case, body.ultrasound_case, body.rna_case)) > 1:
        steps_note.append("The demo cases of different tests come from different people and datasets. "
                          "Combining them only illustrates the calculation; it is not a real patient.")
    out["notes"] = steps_note
    return out


# ---------- evidence + static
@app.get("/api/evidence/{name}", response_class=PlainTextResponse)
def evidence(name: str):
    if name not in EVIDENCE or not os.path.exists(os.path.join(REPO, EVIDENCE[name][1])):
        raise HTTPException(404, "unknown evidence page")
    with open(os.path.join(REPO, EVIDENCE[name][1]), encoding="utf-8") as fh:
        return fh.read()


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")
