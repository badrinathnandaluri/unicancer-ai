"""Risk module: 1-year probability of a breast cancer diagnosis for a woman at a screening mammogram (BCSC model).

Gives the person's *pre-test probability*. Explanation: each factor's contribution in log-odds relative to the
average woman in the BCSC training population (contribution = coefficient of her level minus the population-
weighted mean coefficient of that factor's levels).
"""
import math

import joblib
import numpy as np
import pandas as pd

CAVEATS = [
    "Based on US women aged 35-84 having screening mammograms (BCSC, 1996-2002). Risk in other countries or years may differ.",
    "This is how common a cancer diagnosis within 1 year is among women like her. It is not a test result.",
    "Held-out AUC 0.639: risk factors separate women only modestly, as all published risk models do.",
]


class RiskModel:
    name = "risk:bcsc"

    def __init__(self, path):
        b = joblib.load(path)
        self.b, self.version = b, b["version"]
        self.model, self.enc, self.feats = b["model"], b["encoder"], b["feats"]
        self.coef = self.model.coef_[0]
        self.cols = list(b["col_names"])
        self.col_mean = np.asarray(b["col_mean"])

    def schema(self):
        return [{"field": f, "name": self.b["names"][f],
                 "options": [{"code": c, "label": self.b["labels"][f].get(c, str(c))} for c in self.b["levels"][f]]}
                for f in self.feats]

    def predict(self, answers: dict):
        row = {f: str(int(answers.get(f, 9 if 9 in self.b["levels"][f] else self.b["levels"][f][0]))) for f in self.feats}
        x = self.enc.transform(pd.DataFrame([row])[self.feats])
        p = float(self.model.predict_proba(x)[0, 1])
        contrib = []
        for f in self.feats:
            idx = [i for i, c in enumerate(self.cols) if c.startswith(f + "_")]
            chosen = [i for i in idx if x[0, i] == 1]
            if not chosen:
                continue
            avg = float((self.coef[idx] * self.col_mean[idx]).sum() / max(self.col_mean[idx].sum(), 1e-12))
            delta = float(self.coef[chosen[0]] - avg)
            contrib.append({"factor": self.b["names"][f], "level": self.b["labels"][f].get(int(row[f]), row[f]),
                            "log10_odds": round(delta / math.log(10), 4), "odds_ratio_vs_average": round(math.exp(delta), 3)})
        contrib.sort(key=lambda r: -abs(r["log10_odds"]))
        return {"p": p, "per_1000": round(p * 1000, 2), "base_rate_per_1000": round(self.b["base_rate_per_1000"], 2),
                "contributions": contrib, "caveats": CAVEATS, "version": self.version}
