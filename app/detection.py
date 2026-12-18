"""Detection module: is this breast tissue sample tumor or normal, from its gene expression (TPM).

Wraps app/models/detection_v1.joblib (made by scripts/export_detection_model.py) in the app's Predictor
interface. Explanations are the model's own per-sample contributions (coefficient x standardised expression).
"""
import re

import joblib
import numpy as np

import detection_model  # noqa: F401  (class definitions needed to unpickle the pipeline)
from detection_model import renorm_log
from predictor_interface import Prediction

MIN_MODEL_GENE_COVERAGE = 0.90

CAVEATS = [
    "Research prototype, not a medical device. Do not use for diagnosis or treatment decisions.",
    "Trained on TCGA breast tumors vs normal tissue taken beside tumors (TCGA-BRCA, female).",
    "It answers 'does this tissue look like tumor tissue?', not 'does this person have cancer?'.",
    "Tested on an independent lab (GEO GSE58135): 83/84 tumors called tumor; 4/51 normal samples taken "
    "beside a tumor and 0/5 healthy breast-reduction samples called tumor. GTEx healthy donors: 0/80.",
    "Input must be bulk RNA-seq TPM of breast tissue. Other tissues, counts, microarrays or single cells are out of scope.",
]


class DetectionPredictor:
    name = "omics:tumor_vs_normal"

    def __init__(self, path):
        b = joblib.load(path)
        self.bundle = b
        self.version = b["version"]
        self.model = b["model"]
        self.threshold = float(b["threshold"])
        g = b["genes"].reset_index(drop=True)
        self.ens = g["ens"].astype(str).values
        self.symbol = g["symbol"].astype(str).values
        self.geneid = g["geneid"].astype(int).values
        self.expressed = np.asarray(b["expressed"], bool)
        self.median = np.asarray(b["train_median_tpm"], np.float32)
        # index lookups for uploaded gene keys
        self.lookup = {}
        for i, (e, s, gid) in enumerate(zip(self.ens, self.symbol, self.geneid)):
            self.lookup[e.upper()] = i
            self.lookup[str(gid)] = i
            self.lookup.setdefault(s.upper(), i)
        topvar, scaler, lr = self.model.steps[0][1], self.model.steps[1][1], self.model.steps[2][1]
        expressed_idx = np.flatnonzero(self.expressed)
        self.model_gene_idx = expressed_idx[topvar.idx_]   # positions in the full gene table
        self.mean, self.scale = scaler.mean_, scaler.scale_
        self.coef = lr.coef_[0]

    # --- core scoring on a vector aligned to the gene table (linear TPM)
    def score_vector(self, tpm):
        x = renorm_log(np.asarray(tpm, np.float32)[None, :])
        p = float(self.model.predict_proba(x[:, self.expressed])[0, 1])
        z = (x[0, self.model_gene_idx] - self.mean) / self.scale
        return p, self.coef * z, x[0, self.model_gene_idx]

    def align(self, values: dict):
        """Map {gene key: TPM} onto the model's gene table. Keys: Ensembl (with or without version), symbol or NCBI GeneID."""
        vec = np.full(len(self.ens), np.nan, np.float32)
        unknown = 0
        for k, v in values.items():
            key = re.sub(r"\.\d+$", "", str(k).strip()).upper() if str(k).upper().startswith("ENSG") else str(k).strip().upper()
            i = self.lookup.get(key)
            if i is None:
                unknown += 1
                continue
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(f):
                vec[i] = f if np.isnan(vec[i]) else vec[i] + f
        present = ~np.isnan(vec)
        info = {
            "genes_given": len(values),
            "genes_matched": int(present.sum()),
            "genes_unrecognised": unknown,
            "coverage_all": round(float(present.mean()), 4),
            "coverage_model_genes": round(float(present[self.model_gene_idx].mean()), 4),
            "imputed_model_genes": int((~present[self.model_gene_idx]).sum()),
        }
        vec[~present] = self.median[~present]
        return vec, info

    def predict(self, inputs: dict) -> Prediction:
        """inputs['omics'] = {'tpm_vector': aligned array} or {'genes': {key: TPM}}."""
        om = inputs["omics"]
        caveats = list(CAVEATS)
        input_info = {}
        if "tpm_vector" in om:
            vec = np.asarray(om["tpm_vector"], np.float32)
        else:
            vec, input_info = self.align(om["genes"])
            if input_info["coverage_model_genes"] < MIN_MODEL_GENE_COVERAGE:
                raise ValueError(
                    f"Only {input_info['coverage_model_genes']:.0%} of the model's {len(self.model_gene_idx)} genes were found "
                    f"(need {MIN_MODEL_GENE_COVERAGE:.0%}). Use Ensembl IDs, gene symbols or NCBI GeneIDs.")
            if input_info["imputed_model_genes"]:
                caveats.insert(0, f"{input_info['imputed_model_genes']} of the model's genes were missing and were filled "
                                  "with the training median; the result is less certain.")
            given = np.array([float(v) for v in om["genes"].values() if _isnum(v)])
            if given.size and given.max() < 30 and (given < 0).any():
                caveats.insert(0, "Values look log-transformed (negative numbers, small maximum). The model expects linear TPM.")
        p, contrib, logexpr = self.score_vector(vec)
        order = np.argsort(contrib)
        def rows(ix):
            return [{"gene": self.symbol[self.model_gene_idx[i]], "ensembl": self.ens[self.model_gene_idx[i]],
                     "contribution": round(float(contrib[i]), 4), "log2_tpm": round(float(logexpr[i]), 2),
                     "direction_in_model": "higher = more tumor-like" if self.coef[i] > 0 else "higher = more normal-like"}
                    for i in ix]
        explanation = {
            "method": "per-sample contribution = LR coefficient x standardised log2 TPM (TCGA scaling)",
            "toward_tumor": rows(order[::-1][:10]),
            "toward_normal": rows(order[:10]),
            "intercept": round(float(self.model.steps[2][1].intercept_[0]), 4),
            "logit": round(float(contrib.sum() + self.model.steps[2][1].intercept_[0]), 4),
            "threshold": self.threshold,
            "call": "tumor tissue" if p >= self.threshold else "normal tissue",
            "input": input_info,
        }
        return Prediction(task="tumor_vs_normal_tissue", classes=["normal tissue", "tumor tissue"],
                          probs=[round(1 - p, 4), round(p, 4)], modality="omics", model_version=self.version,
                          explanation=explanation, caveats=caveats)


def _isnum(v):
    try:
        return np.isfinite(float(v))
    except (TypeError, ValueError):
        return False
