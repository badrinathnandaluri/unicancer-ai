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
    "ultrasound": ("Ultrasound: BUSI + external tests", "results_ultrasound.md"),
    "risk": ("Risk factors: BCSC", "results_risk.md"),
    "slides": ("Lymph-node slides: CAMELYON17", "results_slides_camelyon17.md"),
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


def us():
    if "p" not in _us:
        from ultrasound import UltrasoundPredictor
        _us["p"] = UltrasoundPredictor(M("ultrasound_v1.joblib"))
    return _us["p"]


US_DEMO = json.load(open(D("us_demo", "index.json"))) if os.path.exists(D("us_demo", "index.json")) else []
US_BY_ID = {c["id"]: c for c in US_DEMO}
SLIDES = json.load(open(D("slides_demo.json"))) if os.path.exists(D("slides_demo.json")) else {}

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
        "ultrasound": {"available": os.path.exists(M("ultrasound_v1.joblib")), "n_demo": len(US_DEMO)},
        "slides": {"available": bool(SLIDES)},
        "blood": {"status": "not used: no validated signal (see evidence)"}},
        "calibration": CAL, "pretest_presets": PRETEST_PRESETS,
        "evidence_pages": {k: v[0] for k, v in EVIDENCE.items() if os.path.exists(os.path.join(REPO, v[1]))}}


# ---------- risk
@app.get("/api/risk/schema")
def risk_schema():
    return risk.schema()


class RiskIn(BaseModel):
    answers: dict


@app.post("/api/risk")
def risk_predict(body: RiskIn):
    return risk.predict(body.answers)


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
    r = us().predict_image(im)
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


@app.post("/api/us/predict")
def us_predict(body: ImageIn):
    try:
        raw = base64.b64decode(body.image.split(",", 1)[-1])
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception:
        raise HTTPException(422, "Could not read the image. Send a PNG or JPEG.")
    if max(im.size) > 6000:
        raise HTTPException(422, "Image too large.")
    r = us().predict_image(im)
    ev = evidence_for("ultrasound", r["p"])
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
    ultrasound_case: str | None = None
    ultrasound_p: float | None = None
    rna_case: str | None = None
    rna_p: float | None = None


@app.post("/api/fusion")
def fusion(body: FusionIn):
    steps_note = []
    if body.risk_answers:
        rr = risk.predict(body.risk_answers)
        pre, pre_src = rr["p"], "risk factors (BCSC model)"
    elif body.pretest is not None:
        pre, pre_src = body.pretest, "chosen setting"
    else:
        pre, pre_src = PRETEST_PRESETS["screening"][0], "screening population default"
    evs = []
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
    if body.ultrasound_case and body.rna_case:
        steps_note.append("The ultrasound and RNA demo cases come from different people and datasets. "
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
