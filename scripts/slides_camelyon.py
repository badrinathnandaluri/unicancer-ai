"""Tissue expert (histology): is there breast cancer metastasis in this lymph-node whole slide? CAMELYON17.

Data: CAMELYON17 training slides (5 Dutch hospitals, 100 slides each; labels negative / itc / micro / macro from
stages.csv), CHIEF patch features from HF Dearcat/CPathPatchFeature (camelyon/chief/pt_files, 768-d).
Validation: leave-one-hospital-out (train on 4 centres, test on the 5th, never seen).

  C0  one pass over all slides: mean- and max-pooled features + random patch sample -> PCA(128) (unsupervised,
      label-free) -> every slide's patches projected to 128-d float16 (cache on H:)
  C1  slide level, positive = micro or macro metastasis, negative = no tumour (ITC slides scored separately):
      mean-pool LR, max-pool LR, gated attention-MIL (ABMIL) on PCA patches
  C2  patient level (5 nodes per patient): patient positive if any node is micro/macro; score = max over nodes
Outputs results_slides_camelyon17.md and app/models/slides_c17_abmil.pt (+ PCA) for the app.
Patch features are pickled tensors: loaded with torch.load(weights_only=True).
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C = "H:/unicancer-data/camelyon"
ENC = os.environ.get("SLIDE_ENC", "chief")  # chief (CHIEF, 768-d) or r50 (ImageNet ResNet50, 1024-d)
SUF = "" if ENC == "chief" else f"_{ENC}"
FEAT = f"{C}/c17_{ENC}"
CACHE = f"{C}/c17_{ENC}_pca128.npz"
OUT = f"D:/git practice/unicancer-ai/results_slides_camelyon17{SUF}.md"
MODEL = f"D:/git practice/unicancer-ai/app/models/slides_c17_abmil{SUF}.pt"
DEMO_JSON = f"D:/git practice/unicancer-ai/app/data/slides_demo{SUF}.json"
ENC_NAME = {"chief": "CHIEF pathology foundation model (768-d)", "r50": "ImageNet ResNet50 (1024-d)"}[ENC]
T0 = time.time()
torch.set_num_threads(2)


def labels():
    s = pd.read_csv(f"{C}/c17_stages.csv")
    s = s[s["patient"].str.endswith(".tif")].copy()
    s["slide"] = s["patient"].str.replace(".tif", "", regex=False)
    s["pid"] = s["slide"].str.extract(r"(patient_\d+)", expand=False)
    return s.rename(columns={"stage": "label"})[["slide", "pid", "label", "center"]].reset_index(drop=True)


def build_cache(lab):
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=False)
        return {k: d[k] for k in d.files}
    files = {os.path.basename(f)[:-3]: f for f in glob.glob(f"{FEAT}/*.pt")}
    lab = lab[lab["slide"].isin(files)].reset_index(drop=True)
    rng = np.random.default_rng(0)
    means, maxs, samp, counts = [], [], [], []
    for i, s in enumerate(lab["slide"]):
        x = torch.load(files[s], weights_only=True, map_location="cpu").numpy().astype(np.float32)
        means.append(x.mean(0)); maxs.append(x.max(0)); counts.append(len(x))
        samp.append(x[rng.choice(len(x), min(300, len(x)), replace=False)])
        if i % 50 == 0:
            print(f"pass1 {i}/{len(lab)} {time.time()-T0:.0f}s", flush=True)
    pca = PCA(128, random_state=0).fit(np.vstack(samp))
    print("PCA var kept", pca.explained_variance_ratio_.sum().round(3), flush=True)
    del samp
    off = np.concatenate([[0], np.cumsum(counts)])
    proj = np.empty((off[-1], 128), np.float16)  # preallocated: no list + vstack double copy
    for i, s in enumerate(lab["slide"]):
        x = torch.load(files[s], weights_only=True, map_location="cpu").numpy().astype(np.float32)
        assert len(x) == counts[i]
        proj[off[i]:off[i + 1]] = pca.transform(x).astype(np.float16)
        if i % 50 == 0:
            print(f"pass2 {i}/{len(lab)} {time.time()-T0:.0f}s", flush=True)
    d = {"P": proj, "off": off, "mean": np.array(means), "max": np.array(maxs),
         "slide": lab["slide"].values.astype(str), "pid": lab["pid"].values.astype(str), "label": lab["label"].values.astype(str),
         "center": lab["center"].values, "pca_mean": pca.mean_.astype(np.float32), "pca_comp": pca.components_.astype(np.float32),
         "pca_var": pca.explained_variance_ratio_.astype(np.float32)}
    np.savez(CACHE, **d)
    return d


class ABMIL(nn.Module):
    """Gated attention MIL (Ilse et al. 2018)."""

    def __init__(self, d=128, h=64, drop=0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop))
        self.a, self.b = nn.Linear(h, 32), nn.Linear(h, 32)
        self.w = nn.Linear(32, 1)
        self.cls = nn.Linear(h, 1)

    def forward(self, x):
        h = self.fc(x)
        a = self.w(torch.tanh(self.a(h)) * torch.sigmoid(self.b(h))).squeeze(-1)
        att = torch.softmax(a, 0)
        return self.cls((att[:, None] * h).sum(0)).squeeze(), att


def bag(d, i, train=False, rng=None, cap=8000):
    x = d["P"][d["off"][i]:d["off"][i + 1]].astype(np.float32)
    if train and len(x) > cap:
        x = x[rng.choice(len(x), cap, replace=False)]
    return torch.from_numpy(x)


def train_abmil(d, idx, y, epochs=40, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = ABMIL()
    opt = torch.optim.Adam(m.parameters(), lr=2e-4, weight_decay=1e-4)
    pos_w = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for ep in range(epochs):
        m.train()
        for k in rng.permutation(len(idx)):
            logit, _ = m(bag(d, idx[k], True, rng))
            loss = lossf(logit, torch.tensor(float(y[k])))
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def score_abmil(m, d, idx):
    return np.array([torch.sigmoid(m(bag(d, i))[0]).item() for i in idx])


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=5000))


def main():
    P = lambda *a: print(*a, flush=True)  # noqa: E731
    d = build_cache(labels())
    lab, cen = d["label"], d["center"]
    pos = np.isin(lab, ["micro", "macro"]); neg = lab == "negative"; itc = lab == "itc"
    use = pos | neg
    y_all = pos.astype(int)
    P("slides", len(lab), dict(zip(*np.unique(lab, return_counts=True))), "PCA var", d["pca_var"].sum().round(3))
    scores = {k: np.full(len(lab), np.nan) for k in ["mean-pool LR", "max-pool LR", "ABMIL"]}
    for c in np.unique(cen):
        tr = np.where(use & (cen != c))[0]; te = np.where(cen == c)[0]
        for k, F in [("mean-pool LR", d["mean"]), ("max-pool LR", d["max"])]:
            scores[k][te] = lr().fit(F[tr], y_all[tr]).predict_proba(F[te])[:, 1]
        m = train_abmil(d, tr, y_all[tr])
        scores["ABMIL"][te] = score_abmil(m, d, te)
        P(f"centre {c} done {time.time()-T0:.0f}s", {k: round(roc_auc_score(y_all[te][use[te]], v[te][use[te]]), 3)
                                                     for k, v in scores.items()})
    L = ["# Tissue expert: lymph-node metastasis on whole slides (CAMELYON17)", "",
         "Data: CAMELYON17 training set, 5 Dutch hospitals x 20 patients x 5 lymph-node slides "
         f"({len(lab)} slides with features). Labels from the official stages.csv. Features: " + ENC_NAME + " per tissue patch, "
         f"from HF Dearcat/CPathPatchFeature; PCA to 128-d keeps {d['pca_var'].sum():.1%} of variance (fitted without labels). "
         "Validation: **leave-one-hospital-out** — every score below comes from a model that never saw that hospital.", "",
         "Slide counts: " + ", ".join(f"{k} {v}" for k, v in zip(*np.unique(lab, return_counts=True))) + ".", "",
         "## C1. Slide level: metastasis (micro or macro) vs negative", "",
         "| Model | AUC per held-out hospital (0..4) | Pooled AUC | Balanced acc. (p ≥ 0.5) | ITC slides called positive |", "|---|---|---|---|---|"]
    for k, s in scores.items():
        per = [roc_auc_score(y_all[(cen == c) & use], s[(cen == c) & use]) for c in np.unique(cen)]
        L.append(f"| {k} | {', '.join(f'{v:.3f}' for v in per)} | {roc_auc_score(y_all[use], s[use]):.3f} | "
                 f"{balanced_accuracy_score(y_all[use], s[use] >= .5):.3f} | {(s[itc] >= .5).mean():.3f} (n={int(itc.sum())}) |")
    # micro vs macro sensitivity
    k = "ABMIL"; s = scores[k]
    L += ["", f"ABMIL sensitivity at p ≥ 0.5: macro {(s[lab=='macro']>=.5).mean():.3f}, micro {(s[lab=='micro']>=.5).mean():.3f}; "
          f"specificity on negative slides {(s[neg]<.5).mean():.3f}.", ""]
    # C2 patient level
    df = pd.DataFrame({"pid": d["pid"], "y": pos.astype(int), "c": cen, **{k: v for k, v in scores.items()}})
    pt = df.groupby("pid").agg(y=("y", "max"), c=("c", "first"), **{k: (k, "max") for k in scores})
    L += ["## C2. Patient level (any node with metastasis; score = most suspicious node)", "",
          f"{len(pt)} patients, {int(pt.y.sum())} with micro/macro metastasis in at least one node (ITC-only patients count as negative).", "",
          "| Model | Patient AUC | Sensitivity | Specificity |", "|---|---|---|---|"]
    for k in scores:
        L.append(f"| {k} | {roc_auc_score(pt.y, pt[k]):.3f} | {(pt[k][pt.y==1]>=.5).mean():.3f} | {(pt[k][pt.y==0]<.5).mean():.3f} |")
    # final model on all hospitals for the app
    allidx = np.where(use)[0]
    final = train_abmil(d, allidx, y_all[allidx])
    torch.save({"state": final.state_dict(), "pca_mean": d["pca_mean"], "pca_comp": d["pca_comp"], "version": f"slides-c17-abmil-{ENC}-v1",
                "loho_scores": {k: v.tolist() for k, v in scores.items()}, "labels": lab.tolist(), "centers": cen.tolist(),
                "slides": d["slide"].tolist()}, MODEL)
    np.save(f"{C}/c17_loho_scores.npy", np.vstack([scores[k] for k in scores]))
    L += ["", "## Caveats", "",
          "- Lymph nodes of women who already have breast cancer: this detects spread (staging), not first diagnosis.",
          "- Five hospitals, all in the Netherlands; scanners differ by hospital, which the leave-one-hospital-out test covers.",
          "- PCA was fitted on patches from all hospitals without labels (unsupervised).",
          "- Research baseline, not clinical validation.", "", f"Runtime {time.time()-T0:.0f} s. Script: scripts/slides_camelyon.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    # app data: leave-one-hospital-out ABMIL scores for every slide (each from a model that never saw its hospital)
    import json
    s = scores["ABMIL"]
    per = [roc_auc_score(y_all[(cen == c) & use], s[(cen == c) & use]) for c in np.unique(cen)]
    demo = {"encoder": ENC_NAME, "description": "Lymph-node whole slides from 5 Dutch hospitals (CAMELYON17). Each slide was scored by an attention-MIL model "
                           "trained on the other four hospitals only. 'Metastasis' = micro- or macro-metastasis; ITC = isolated tumour cells.",
            "summary": [{"name": "Slide AUC, pooled", "value": f"{roc_auc_score(y_all[use], s[use]):.3f}", "note": "metastasis vs negative"},
                        {"name": "Worst hospital", "value": f"{min(per):.3f}", "note": "AUC on a hospital never seen"},
                        {"name": "Patient AUC", "value": f"{roc_auc_score(pt.y, pt['ABMIL']):.3f}", "note": "any node positive"},
                        {"name": "Macro / micro found", "value": f"{(s[lab=='macro']>=.5).mean():.0%} / {(s[lab=='micro']>=.5).mean():.0%}", "note": "at p ≥ 0.5"}],
            "slides": [{"slide": str(d["slide"][i]), "center": int(cen[i]), "label": str(lab[i]), "score": round(float(s[i]), 4)} for i in range(len(lab))],
            "caveats": ["These are lymph nodes of women already diagnosed with breast cancer: the question is spread (staging), not first diagnosis.",
                        "Five hospitals in one country. Micro-metastases (under 2 mm) are much harder than macro-metastases.",
                        "Research prototype, not a diagnosis."]}
    with open(DEMO_JSON, "w") as fh:
        json.dump(demo, fh)
    P("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
