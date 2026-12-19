"""Cheap follow-ups to us_lodo.py on the cached lesion-ROI features (no new feature extraction).

  A  per-hospital feature standardisation: z-score each hospital's ROI features with that hospital's own mean and
     sd (unsupervised; at test time it needs only unlabeled images from the new hospital)
  B  penalty strength chosen without the test hospital: inner leave-one-hospital-out over the two training hospitals
Same LODO protocol and patient-level AUC as us_lodo.py. Writes results_ultrasound_lodo_extra.md.
"""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
import us_lodo as U  # noqa: E402
from us_detect import boot_ci  # noqa: E402

OUT = "D:/git practice/unicancer-ai/results_ultrasound_lodo_extra.md"
ALPHAS = [1, 10, 100, 1000, 10000]


def head(alpha):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=5000))


def zsite(F):
    return (F - F.mean(0)) / (F.std(0) + 1e-6)


def get(name, site_z):
    F, y, g, b = U.table(name, "roi")
    return (zsite(F) if site_z else F), y, g, b


def auc_pt(y, p, g):
    pt = U.patient(y, p, g)
    return roc_auc_score(pt.y, pt.p), pt


def main():
    for n in U.NAMES:
        U.ROI[n] = dict(np.load(f"{U.U}/roi_{n}.npz", allow_pickle=False))
    L = ["# Ultrasound lesion-ROI: cheap follow-ups (leave-one-hospital-out, patient-level AUC)", "",
         "| Held-out hospital | Baseline (alpha 100) | A: per-hospital standardisation | B: alpha chosen on training hospitals | A + B |",
         "|---|---|---|---|---|"]
    means = {k: [] for k in ["base", "A", "B", "AB"]}
    for test in U.NAMES:
        trains = [n for n in U.NAMES if n != test]
        cells = []
        for key, site_z, pick in [("base", False, False), ("A", True, False), ("B", False, True), ("AB", True, True)]:
            alpha = 100
            if pick:  # inner LODO across the two training hospitals
                score = {}
                for a in ALPHAS:
                    s = []
                    for inner in trains:
                        other = [t for t in trains if t != inner][0]
                        Fo, yo, _, _ = get(other, site_z); Fi, yi, gi, _ = get(inner, site_z)
                        s.append(auc_pt(yi, head(a).fit(Fo, yo).predict_proba(Fi)[:, 1], gi)[0])
                    score[a] = np.mean(s)
                alpha = max(score, key=score.get)
            Xs = [get(t, site_z) for t in trains]
            m = head(alpha).fit(np.vstack([x[0] for x in Xs]), np.concatenate([x[1] for x in Xs]))
            F, y, g, _ = get(test, site_z)
            a, pt = auc_pt(y, m.predict_proba(F)[:, 1], g)
            ci = boot_ci(pt.y.values, pt.p.values)
            means[key].append(a)
            cells.append(f"{a:.3f} ({ci[0]:.3f}-{ci[1]:.3f})" + (f", alpha {alpha}" if pick else ""))
            print(test, key, round(a, 3), alpha, flush=True)
        L.append(f"| {U.NAMES[test]} | " + " | ".join(cells) + " |")
    # ---- C: rebuild the app bundle with B (nested alpha), no per-hospital standardisation
    import joblib
    lodo_scores, lodo_models, chosen = {}, {}, {}
    for test in U.NAMES:
        trains = [n for n in U.NAMES if n != test]
        score = {a: np.mean([auc_pt(U.table(i, "roi")[1], head(a).fit(U.table([t for t in trains if t != i][0], "roi")[0],
                                                                         U.table([t for t in trains if t != i][0], "roi")[1]).predict_proba(U.table(i, "roi")[0])[:, 1],
                                    U.table(i, "roi")[2])[0] for i in trains]) for a in ALPHAS}
        chosen[test] = max(score, key=score.get)
        m = head(chosen[test]).fit(np.vstack([U.table(t, "roi")[0] for t in trains]), np.concatenate([U.table(t, "roi")[1] for t in trains]))
        F, y, g, b = U.table(test, "roi")
        pt = U.patient(y, m.predict_proba(F)[:, 1], g, b)
        lodo_scores[test] = (pt.y.values.tolist(), pt.p.values.tolist(), pt.b.values.tolist())
        lodo_models[test] = m
    full = {a: np.mean([auc_pt(U.table(t, "roi")[1], head(a).fit(np.vstack([U.table(o, "roi")[0] for o in U.NAMES if o != t]),
                                                                   np.concatenate([U.table(o, "roi")[1] for o in U.NAMES if o != t])).predict_proba(U.table(t, "roi")[0])[:, 1],
                               U.table(t, "roi")[2])[0] for t in U.NAMES]) for a in ALPHAS}
    a_final = max(full, key=full.get)
    final = head(a_final).fit(np.vstack([U.table(t, "roi")[0] for t in U.NAMES]), np.concatenate([U.table(t, "roi")[1] for t in U.NAMES]))
    joblib.dump({"model": final, "version": f"ultrasound-roi-v2.1-resnet50-lr-alpha{a_final}", "backbone": "resnet50.a1_in1k",
                 "size": U.SIZE, "margin": 0.25, "lodo": lodo_scores, "lodo_models": lodo_models, "alpha_by_test": chosen,
                 "alpha_final": a_final}, U.MODEL, compress=3)
    L += ["", f"App bundle rebuilt with B: per held-out hospital alpha {chosen}; final model (all three hospitals) alpha {a_final}, "
          "chosen by leave-one-hospital-out over the three (" + ", ".join(f"{a}: {v:.3f}" for a, v in full.items()) + ")."]
    print("bundle", chosen, a_final, flush=True)
    L += ["", "Mean over held-out hospitals: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in means.items()) + ".", "",
          "Per-hospital standardisation uses the new hospital's own unlabeled images (transductive); in the app that would need a "
          "batch of images from the new site, so the app does not use it. The app uses B (penalty chosen only on training hospitals).", "",
          "Script: scripts/us_lodo_extra.py."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
