"""UNICANCER AI app backend (detection module).

Run from the repo root:  python -P -E -m uvicorn --app-dir app server:app --port 8765
Then open http://127.0.0.1:8765
"""
import os
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from detection import DetectionPredictor
from predictor_interface import predict_case, register

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EVIDENCE = {"external": "results_external_gse58135.md", "healthy": "results_healthy.md"}

detector = DetectionPredictor(os.path.join(HERE, "models", "detection_v1.joblib"))
register(detector)

_d = np.load(os.path.join(HERE, "data", "demo_cases.npz"), allow_pickle=False)
CASES = {
    str(i): {"id": str(i), "source": str(s), "label": str(lb), "desc": str(ds), "note": str(n), "row": k}
    for k, (i, s, lb, ds, n) in enumerate(zip(_d["ids"], _d["source"], _d["label"], _d["desc"], _d["note"]))
}
DEMO_TPM = _d["tpm"]
TRUTH = {"tumor_er": "tumor tissue", "tumor_tnbc": "tumor tissue"}  # everything else is non-tumor tissue

app = FastAPI(title="UNICANCER AI", version=detector.version)


@app.get("/api/info")
def info():
    b = detector.bundle
    return {"module": detector.name, "version": detector.version, "trained_on": b["trained_on"],
            "n_train": b["n_train"], "n_model_genes": int(len(detector.model_gene_idx)),
            "n_gene_table": int(len(detector.ens)), "threshold": detector.threshold, "evidence": b["evidence"]}


@app.get("/api/cases")
def cases():
    # true label is sent but the UI keeps it hidden until the user asks to reveal it
    return [{k: v for k, v in c.items() if k != "row"} for c in CASES.values()]


@lru_cache(maxsize=512)
def _case_result(case_id):
    c = CASES[case_id]
    res = predict_case(case_id, {"omics": {"tpm_vector": DEMO_TPM[c["row"]]}}).to_dict()
    res["truth"] = {"group": c["label"], "desc": c["desc"], "is_tumor": c["label"] in TRUTH}
    return res


@app.get("/api/cases/{case_id}")
def case(case_id: str):
    if case_id not in CASES:
        raise HTTPException(404, "unknown case")
    return {"case": {k: v for k, v in CASES[case_id].items() if k != "row"}, "result": _case_result(case_id)}


class Upload(BaseModel):
    sample_name: str = "uploaded sample"
    genes: dict  # {gene key: TPM}


@app.post("/api/predict")
def predict(body: Upload):
    if len(body.genes) < 1000:
        raise HTTPException(422, f"Only {len(body.genes)} genes received; a whole-transcriptome TPM profile is needed.")
    try:
        return predict_case(body.sample_name, {"omics": {"genes": body.genes}}).to_dict()
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/api/evidence/{name}", response_class=PlainTextResponse)
def evidence(name: str):
    if name not in EVIDENCE:
        raise HTTPException(404, "unknown evidence page")
    with open(os.path.join(REPO, EVIDENCE[name]), encoding="utf-8") as fh:
        return fh.read()


@app.get("/api/sample-upload", response_class=PlainTextResponse)
def sample_upload(case_id: str = "healthy"):
    """A ready-made upload file (gene symbol, TPM) from one demo case, so the upload path can be tried."""
    pick = next(c for c in CASES.values() if c["label"] == "healthy_mammoplasty") if case_id == "healthy" else CASES.get(case_id)
    if pick is None:
        raise HTTPException(404, "unknown case")
    v = DEMO_TPM[pick["row"]]
    lines = ["gene\ttpm"] + [f"{e}\t{x:.4f}" for e, x in zip(detector.ens, v)]
    return "\n".join(lines) + "\n"


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")
