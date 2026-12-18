"""CPU baselines on the patient-linked TCGA-BRCA dataset.

Tasks: tumor-vs-normal (expression), subtype (HR+/HER2-, HER2+, TNBC), stage (early/late), histology (ductal/lobular).
Evaluation: 5-fold CV, seed fixed, patient-grouped where a patient has >1 sample. Same patient set for every
model within a task, so unimodal vs fusion comparisons are matched. Preprocessing is fitted inside each training fold.
These are research baselines on TCGA, not clinical validation.
"""
import os, json, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
SEED = 42
P = r"H:\unicancer-data\processed"
RES = r"d:\git practice\unicancer-ai\results.md"
rd = lambda n: pd.read_parquet(os.path.join(P, n + ".parquet"))
expr_t, expr_n = rd("expr_tumor_top5000"), rd("expr_normal_top5000")
cnv, mut = rd("cnv_top5000"), rd("mutation_binary")
mir, prot = rd("mirna_tumor"), rd("protein_tumor")
clin = rd("clinical_labels"); link = rd("linkage")
out = []
def say(s=""):
    print(s, flush=True); out.append(s)

def model(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=1000))

def cv_proba(X, y, folds, C):
    classes = np.unique(y); P_ = np.zeros((len(y), len(classes)))
    for tr, te in folds:
        m = model(C).fit(X[tr], y[tr]); P_[te] = m.predict_proba(X[te])
    return P_, classes

def metrics(y, proba, classes):
    pred = classes[proba.argmax(1)]
    r = {"bal_acc": balanced_accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}
    if len(classes) == 2:
        yb = (y == classes[1]).astype(int)
        r["auc"] = roc_auc_score(yb, proba[:, 1]); r["pr_auc"] = average_precision_score(yb, proba[:, 1])
    else:
        r["auc"] = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    return r

def fmt(r): return " | ".join("%s %.3f" % (k, v) for k, v in r.items())

def clinical_features(df, exclude=()):
    cols = [c for c in ["age", "race", "histology_label", "t", "n", "m", "stage"] if c not in exclude and c in df.columns]
    X = df[cols].copy()
    if "age" in X: X["age"] = pd.to_numeric(X["age"], errors="coerce")
    return pd.get_dummies(X, dummy_na=False).astype(float)

splits = {}
say("# Baseline results (CPU, 5-fold CV, seed %d)" % SEED)
say()
say("Research baselines on TCGA-BRCA. Not clinical validation. Same patients for every model within a task.")

# ---------- Task 1: tumor vs normal (expression) ----------
say()
say("## Task 1: tumor vs normal-tissue (RNA expression only)")
paired = sorted(set(expr_n.index) & set(expr_t.index))
for name, tumors in [("all tumors (%d) vs normals (%d), patient-grouped" % (len(expr_t), len(expr_n)), list(expr_t.index)),
                     ("paired subset: %d patients, tumor vs own normal" % len(paired), paired)]:
    X = np.vstack([expr_t.loc[tumors].values, expr_n.values if name.startswith("all") else expr_n.loc[paired].values])
    y = np.array([0] * len(tumors) + [1] * (len(expr_n) if name.startswith("all") else len(paired)))
    g = np.array(tumors + (list(expr_n.index) if name.startswith("all") else paired))
    f = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
    pr, cl = cv_proba(X, y, f, 0.001)
    say("- %s: %s" % (name, fmt(metrics(y, pr, cl))))
say("- Note: tumor vs normal tissue separates easily in TCGA; a high score is expected and is not by itself impressive.")
say("  Normal samples are adjacent tissue from cancer patients, not healthy people.")

# ---------- Tasks 2-4: patient-level label tasks ----------
def run_task(title, label, mods, exclude_clin=()):
    say()
    say("## " + title)
    lab = clin[label].dropna()
    ids = [p for p in lab.index if all(p in m.index for m in mods.values())]
    y = lab.loc[ids].values.astype(str)
    say("- patients: %d | classes: %s" % (len(ids), pd.Series(y).value_counts().to_dict()))
    f = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    fold_of = np.zeros(len(y), int)
    for i, (_, te) in enumerate(f): fold_of[te] = i
    splits[label] = dict(zip(ids, fold_of.tolist()))
    probs, blocks = {}, {}
    for nm, df in mods.items():
        X = df.loc[ids].values.astype(float); blocks[nm] = X
        C = 1.0 if nm == "clinical" else 0.01
        probs[nm], cl = cv_proba(X, y, f, C)
        say("- %-22s %s" % (nm, fmt(metrics(y, probs[nm], cl))))
    omics = [k for k in mods if k != "clinical"]
    if len(omics) > 1:
        pl = np.mean([probs[k] for k in omics], axis=0)
        say("- %-22s %s" % ("late fusion (omics)", fmt(metrics(y, pl, cl))))
        Xe = np.hstack([blocks[k] for k in omics]); pe, _ = cv_proba(Xe, y, f, 0.005)
        say("- %-22s %s" % ("early fusion (omics)", fmt(metrics(y, pe, cl))))
    if "clinical" in mods and len(mods) > 1:
        pl = np.mean([probs[k] for k in mods], axis=0)
        say("- %-22s %s" % ("late fusion (all)", fmt(metrics(y, pl, cl))))

def mods_for(label_exclude):
    return {"expression": expr_t, "copy_number": cnv, "mutation": mut, "clinical": None}

# build clinical feature frames per task
for title, label, excl in [
    ("Task 2: molecular subtype (HR+/HER2-, HER2+, TNBC); clinical excludes receptor status", "subtype_label", ()),
    ("Task 3: stage early (I-II) vs late (III-IV); clinical excludes T/N/M/stage to avoid leakage", "stage_label", ("t", "n", "m", "stage")),
    ("Task 4: histology ductal vs lobular; clinical excludes histology", "histology_label", ("histology_label",))]:
    cf = clinical_features(clin, exclude=excl)
    mut_full = mut.reindex(link.index[link["mutation"]]).fillna(0)  # only patients with a mutation record
    run_task(title, label, {"expression": expr_t, "copy_number": cnv, "mutation": mut_full, "clinical": cf})

# Task 2 reference on the larger expression-only set
lab = clin["subtype_label"].dropna(); ids = [p for p in lab.index if p in expr_t.index]
y = lab.loc[ids].values.astype(str)
f = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
pr, cl = cv_proba(expr_t.loc[ids].values, y, f, 0.01)
say()
say("## Reference: subtype with expression only on the larger set (%d patients): %s" % (len(ids), fmt(metrics(y, pr, cl))))

say()
say("## Caveat on mutation")
say("Only patients with at least one mutation record are used in the mutation/fusion rows; patients with no record are excluded because absence may mean 'not sequenced'.")
pd.DataFrame(splits).to_csv(os.path.join(P, "cv_folds_by_task.csv"))
open(RES, "w", encoding="utf-8").write("\n".join(out) + "\n")
