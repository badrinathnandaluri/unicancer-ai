"""Person-level evidence fusion for UNICANCER AI.

No public dataset measures the same people with every modality (blood, imaging, tissue) and includes healthy
controls, so a jointly trained fusion network cannot be validated. Instead each modality expert is validated on
its own held-out / external data and reports a *likelihood ratio* (LR):

    LR(x) = P(score | cancer) / P(score | no cancer)

estimated from the expert's held-out scores (Platt scaling fitted with balanced classes, so the calibrated odds
are the LR). The person's probability of cancer is then

    posterior odds = pre-test odds x LR_blood x LR_imaging x LR_tissue ...

which is the standard way diagnostic test results are combined in evidence-based medicine. It assumes the
experts' errors are independent given the true status; this is stated in the UI and the README. Each LR is
capped to what its validation set can support, so no single test can claim more certainty than it has shown.
The explanation is the waterfall of log10 LRs (which test moved the probability, and by how much) plus each
expert's own explanation.
"""
import math
from dataclasses import asdict, dataclass, field

import numpy as np

PRETEST_PRESETS = {
    "screening": (0.005, "Women attending routine screening (about 5 cancers per 1,000 screens)"),
    "symptomatic": (0.05, "Women referred with a breast symptom such as a lump (about 1 in 20 have cancer)"),
    "study": (0.5, "Even odds (useful to see the test results alone)"),
}


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_lr_calibration(scores, y, source, cap=None):
    """Platt-scale held-out probabilities with class-balanced weights. Returns a dict usable by lr_from_score.

    scores: held-out probabilities from the expert; y: 1 = cancer / tumor; source: text naming the validation data.
    cap: max |log10 LR|; default = log10 of the smaller class size (a test on n people cannot support more).
    """
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y).astype(int)
    z = logit(scores).reshape(-1, 1)
    m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(z, y)
    a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
    n_min = int(min(y.sum(), (1 - y).sum()))
    if cap is None:
        cap = math.log10(max(n_min, 2))
    # check: mean predicted LR-based probability under balanced prior per decile (reported, not used)
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else None
    return {"a": a, "b": b, "cap_log10": float(cap), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "source": source,
            "auc": auc}


def lr_from_score(p, cal):
    l10 = (cal["a"] * float(logit(p)) + cal["b"]) / math.log(10)
    capped = max(-cal["cap_log10"], min(cal["cap_log10"], l10))
    return 10 ** capped, capped, capped != l10


@dataclass
class Evidence:
    modality: str          # 'blood' | 'imaging' | 'tissue_rna' | ...
    title: str             # human-readable test name
    score: float           # the expert's own probability
    log10_lr: float
    lr: float
    capped: bool
    validated_on: str
    level: str             # 'person' (blood, imaging) or 'tissue' (biopsy)
    explanation: dict = field(default_factory=dict)
    caveats: list = field(default_factory=list)


def make_evidence(modality, title, score, cal, level, explanation=None, caveats=None):
    lr, l10, capped = lr_from_score(score, cal)
    return Evidence(modality, title, float(score), round(l10, 4), lr, capped,
                    f"{cal['source']} ({cal['n_pos']} cancer, {cal['n_neg']} non-cancer)", level,
                    explanation or {}, caveats or [])


def combine(pretest, evidences):
    """pretest probability + list[Evidence] -> dict with posterior and waterfall (in log10 odds)."""
    pretest = float(min(max(pretest, 1e-4), 1 - 1e-4))
    lo = math.log10(pretest / (1 - pretest))
    steps = [{"step": "Pre-test probability", "log10_odds": round(lo, 4), "prob": round(pretest, 6), "delta": 0.0}]
    for e in evidences:
        lo += e.log10_lr
        steps.append({"step": e.title, "modality": e.modality, "delta": e.log10_lr, "log10_odds": round(lo, 4),
                      "prob": round(1 / (1 + 10 ** (-lo)), 6), "lr": round(e.lr, 4), "capped": e.capped})
    post = 1 / (1 + 10 ** (-lo))
    if not evidences:
        verdict = "No test results given."
    elif post >= 0.5:
        verdict = "Evidence points toward cancer"
    elif post >= pretest:
        verdict = "Probability raised above the starting point, still below 50%"
    else:
        verdict = "Evidence points away from cancer"
    return {"pretest": pretest, "posterior": post, "verdict": verdict, "waterfall": steps,
            "evidence": [asdict(e) for e in evidences],
            "assumption": "Test results are combined as independent likelihood ratios (each test validated separately; "
                          "no public dataset has all tests on the same people). Where two tests were measured on the same "
                          "women (ultrasound AI + radiologist BI-RADS, two hospitals), their errors were partly shared "
                          "(Spearman 0.1-0.4) and the multiplied result was off by up to 0.45 in probability in some score ranges: read the "
                          "final number as an illustration of how the evidence combines, not as a calibrated risk."}
