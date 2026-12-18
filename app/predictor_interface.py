"""Interface for the new application's model layer. Replaces the old oral 'ai_layer' contract
(2 images + 60 genes + 16 clinical, fake heuristics). Keep its useful shape: dataclasses with from_dict/to_dict,
a singleton registry, one predict call returning prediction + explanation + diagnostics.
Rules: every modality optional; report modalities_used; version every artifact; calibrated thresholds only;
explanations come from the real model (LR coefficients/SHAP, ABMIL attention, tile ranks) - never from tables or blobs."""
from dataclasses import dataclass, field, asdict
from typing import Optional, Protocol

@dataclass
class Prediction:
    task: str                     # e.g. 'histology', 'subtype', 'idc_patch'
    classes: list
    probs: list                   # calibrated probabilities
    modality: str                 # 'omics' | 'slide' | 'patch' | 'fusion'
    model_version: str
    explanation: dict = field(default_factory=dict)   # e.g. {'top_features': [...], 'top_tiles': [...]}
    caveats: list = field(default_factory=list)       # shown verbatim in the UI
    def to_dict(self): return asdict(self)

@dataclass
class CaseResult:
    case_id: str
    modalities_used: list
    predictions: list
    fusion: Optional[Prediction] = None
    def to_dict(self): return asdict(self)

class Predictor(Protocol):
    name: str
    version: str
    def predict(self, inputs: dict) -> Prediction: ...

_REGISTRY: dict = {}
def register(p: Predictor): _REGISTRY[p.name] = p
def predict_case(case_id: str, inputs: dict) -> CaseResult:
    """inputs: {'omics': {...}, 'slide': path-or-bag, 'patch': image} - any subset."""
    preds = [p.predict(inputs) for p in _REGISTRY.values() if p.name.split(':')[0] in inputs]
    return CaseResult(case_id, [k for k in inputs], preds)
