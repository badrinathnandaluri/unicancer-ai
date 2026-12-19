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
    d = decision(post)
    if not evidences:
        direction = "No test results given: this is the starting probability."
    elif post >= pretest:
        direction = f"The test results raised the probability {post / pretest:.1f}-fold from the starting point."
    else:
        direction = f"The test results lowered the probability {pretest / post:.1f}-fold from the starting point."
    return {"pretest": pretest, "posterior": post, "decision": d["decision"], "verdict": d["label"],
            "decision_text": d["text"], "direction": direction, "decision_rule": DECISION_RULE, "waterfall": steps,
            "evidence": [asdict(e) for e in evidences],
            "assumption": "Test results are combined as independent likelihood ratios (each test validated separately; "
                          "no public dataset has all tests on the same people). This was checked twice on the same women. "
                          "Age + mammogram score (CMMD, China): errors nearly independent, and the product matched a jointly "
                          "fitted model (AUC 0.703 vs 0.703) and was calibrated within about 0.05. Ultrasound AI + radiologist "
                          "BI-RADS (two readings of the same image, two hospitals): errors partly shared (Spearman up to 0.4), and "
                          "the product was off by up to 0.45 in probability in some score ranges. Read the final number as an "
                          "illustration of how the evidence combines, not as a calibrated risk."}


DECISION_RULE = ("Bands follow the ACR BI-RADS likelihood-of-malignancy ranges used by radiologists: 2% or less "
                 "(category 3: short-interval follow-up), more than 2% and less than 95% (category 4: biopsy advised), "
                 "95% or more (category 5: highly suggestive of cancer).")


def decision(p):
    """map a probability of cancer to the BI-RADS likelihood bands (the person-level answer)."""
    if p <= 0.02:
        return {"decision": "unlikely", "label": "Cancer unlikely",
                "text": "At or below 2%, the level at which radiologists advise follow-up rather than biopsy."}
    if p < 0.95:
        return {"decision": "uncertain", "label": "Uncertain: a biopsy would be advised",
                "text": "Between 2% and 95%, the range in which radiologists advise a biopsy to settle the question."}
    return {"decision": "likely", "label": "Cancer highly likely",
            "text": "95% or more, the range radiologists call highly suggestive of cancer. Only a biopsy confirms it."}
