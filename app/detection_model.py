"""Shared pieces of the expression-based tumor-vs-normal-tissue detector.

Used by scripts/export_detection_model.py (training/export) and by the app (detection.py), so the
saved model unpickles with the same class definitions in both places.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K = 5000


class TopVar(BaseEstimator, TransformerMixin):
    """Keep the k most variable genes, chosen on the training data only."""

    def __init__(self, k=K):
        self.k = k

    def fit(self, X, y=None):
        self.idx_ = np.argsort(X.var(axis=0))[::-1][: self.k]
        return self

    def transform(self, X):
        return X[:, self.idx_]


def make_model():
    # alpha = 1/C (sklearn >= 1.10); identical to scripts/external_gse58135.py
    return make_pipeline(
        TopVar(), StandardScaler(), LogisticRegression(alpha=20.0, class_weight="balanced", max_iter=5000)
    )


def renorm_log(tpm):
    """samples x genes TPM -> re-normalise each sample to 1e6 within these genes -> log2(TPM+0.001)."""
    tpm = np.clip(np.asarray(tpm, dtype=np.float64), 0, None)
    tpm = tpm / tpm.sum(axis=1, keepdims=True) * 1e6
    return np.log2(tpm + 0.001).astype(np.float32)
