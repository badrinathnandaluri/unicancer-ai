"""Risk module: 1-year probability of a breast cancer diagnosis for a woman at a screening mammogram (BCSC model).

Gives the person's *pre-test probability*.

Questions left blank (or answered 'unknown') are averaged out, not scored as the registry's 'unknown' level: the
probability is the mean model prediction over training women who gave the same answers to the questions she did
answer (if fewer than MIN_MATCH such mammograms exist, over women of her age group, with her answers substituted).
'Unknown' in the registry means a missing record and carries its own risk; a person skipping a question does not.

Explanation: for each answered question, how much that answer changed her odds compared with leaving it blank
(log-odds of the full estimate minus log-odds of the estimate without that answer).
"""
import math
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

MIN_MATCH = 2000  # mammograms needed to average over exactly matching women
CAVEATS = [
    "Based on US women aged 35-84 having screening mammograms (BCSC, 1996-2002). Risk in other countries or years may differ.",
    "This is how common a cancer diagnosis within 1 year is among women like her. It is not a test result.",
    "Held-out AUC 0.645: risk factors separate women only modestly, as all published risk models do.",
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
        self.b0 = float(self.model.intercept_[0])
        # per factor: level code -> coefficient (levels the encoder never saw count 0)
        self.lvl_coef = {f: {int(c.split("_", 1)[1]): float(self.coef[i]) for i, c in enumerate(self.cols) if c.startswith(f + "_")}
                         for f in self.feats}
        t = b.get("table")
        if t is not None:  # training women's risk-factor patterns, for averaging over blank questions
            self.codes, self.w = np.asarray(t["codes"]), np.asarray(t["count"], float)
            luts = [np.array([self.lvl_coef[f].get(v, 0.0) for v in range(256)]) for f in self.feats]
            self.C = np.stack([luts[j][self.codes[:, j]] for j in range(len(self.feats))], 1)
        else:
            self.codes = None

    def schema(self):
        return [{"field": f, "name": self.b["names"][f],
                 "options": [{"code": c, "label": self.b["labels"][f].get(c, str(c))} for c in self.b["levels"][f]]}
                for f in self.feats]

    def _answered(self, answers):
        """{factor: code} for questions answered with a real level; blanks and 'unknown' (9) are left out.
        Age group 9 is a real level (75-79), so only non-age 9s are blanks."""
        out = {}
        for f in self.feats:
            v = answers.get(f)
            if v is None or v == "":
                continue
            v = int(v)
            if v not in self.b["levels"][f]:
                raise ValueError(f"{self.b['names'][f]}: unknown answer code {v}")
            if v == 9 and f != "agegrp":
                continue
            out[f] = v
        return out

    @lru_cache(maxsize=4096)
    def _prob(self, key):
        """mean predicted probability over training women matching the answered questions (see module doc)."""
        ans = dict(key)
        if self.codes is None:  # old bundle: score blanks as 'unknown'
            lo = self.b0 + sum(self.lvl_coef[f].get(ans.get(f, 9), 0.0) for f in self.feats)
            return 1 / (1 + math.exp(-lo)), "registry 'unknown' level for blank questions", 0
        j = {f: i for i, f in enumerate(self.feats)}
        m = np.ones(len(self.w), bool)
        for f, v in ans.items():
            m &= self.codes[:, j[f]] == v
        n = self.w[m].sum()
        if n >= MIN_MATCH or not ans:
            lo = self.b0 + self.C[m].sum(1)
            how = f"averaged over {int(n):,} training mammograms with the same answers"
        else:  # too few exact matches: women of her age group, her answers substituted
            m = self.codes[:, j["agegrp"]] == ans["agegrp"] if "agegrp" in ans else np.ones(len(self.w), bool)
            n = self.w[m].sum()
            keep = [i for i, f in enumerate(self.feats) if f not in ans]
            lo = self.b0 + self.C[m][:, keep].sum(1) + sum(self.lvl_coef[f].get(v, 0.0) for f, v in ans.items())
            how = f"her answers applied to {int(n):,} training mammograms of her age group"
        p = float((self.w[m] / (1 + np.exp(-lo))).sum() / n)
        return p, how, int(n)

    def predict(self, answers: dict):
        ans = self._answered(answers)
        key = tuple(sorted(ans.items()))
        p, how, n = self._prob(key)
        lo = lambda q: math.log(q / (1 - q))
        contrib = []
        for f, v in ans.items():
            q, _, _ = self._prob(tuple(sorted((k, x) for k, x in ans.items() if k != f)))
            delta = lo(p) - lo(q)
            contrib.append({"factor": self.b["names"][f], "level": self.b["labels"][f].get(v, str(v)),
                            "log10_odds": round(delta / math.log(10), 4), "odds_ratio_vs_blank": round(math.exp(delta), 3),
                            "odds_ratio_vs_average": round(math.exp(delta), 3)})
        contrib.sort(key=lambda r: -abs(r["log10_odds"]))
        return {"p": p, "per_1000": round(p * 1000, 2), "base_rate_per_1000": round(self.b["base_rate_per_1000"], 2),
                "contributions": contrib, "answered": len(ans), "method": how,
                "caveats": CAVEATS, "version": self.version}
