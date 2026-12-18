"""Leak / validity audit helpers (the useful idea from the old Drive notebooks: shuffled-label check, permutation importance,
P(feature|label) tables) rewritten generically. Run these BEFORE trusting any score."""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance

def cv_auc(model, X, y, groups=None, k=5, seed=0):
    cv = GroupKFold(k) if groups is not None else StratifiedKFold(k, shuffle=True, random_state=seed)
    p = cross_val_predict(model, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)

def shuffled_label_check(model, X, y, groups=None, reps=3, seed=0):
    """AUC with permuted labels must be ~0.5. Much higher => leakage in the pipeline."""
    rng = np.random.default_rng(seed)
    return [cv_auc(model, X, rng.permutation(y), groups, seed=seed + i) for i in range(reps)]

def id_overlap(ids, train_idx, test_idx):
    """How many test rows share an id with a training row (must be 0 for patient-level claims)."""
    ids = np.asarray(ids); return int(np.isin(ids[test_idx], ids[train_idx]).sum())

def duplicate_id_report(df, id_col, value_cols):
    """Rows repeating an id: do the other columns agree? (repeated id with different clinical data = mixed patients)."""
    g = df.groupby(id_col); rep = g.size()[g.size() > 1].index
    return {c: float(df[df[id_col].isin(rep)].groupby(id_col)[c].nunique().eq(1).mean()) for c in value_cols}

def top_permutation_features(model, X_te, y_te, names, n=15, seed=0):
    r = permutation_importance(model, X_te, y_te, n_repeats=10, random_state=seed, scoring="roc_auc")
    return pd.Series(r.importances_mean, index=names).sort_values(ascending=False).head(n)

def label_dependence(df, col, label):
    """P(value | label) table: a single column that nearly determines the label is a leak or proxy."""
    return pd.crosstab(df[col], df[label], normalize="columns")
