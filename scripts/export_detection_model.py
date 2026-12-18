"""Train and export the tumor-vs-normal-tissue detector for the app, plus held-out demo cases.

Same data, genes and model as scripts/external_gse58135.py (variant A, TCGA scaling):
  train : TCGA-BRCA tumor vs adjacent normal (Toil), female, all samples
  demo  : GSE58135 tissue samples (other lab, never trained on) + GTEx healthy women (never trained on)
Writes app/models/detection_v1.joblib and app/data/demo_cases.npz, then checks that the exported model
reproduces results_external_gse58135.md (83/84 tumors, 4/51 adjacent, 0/5 mammoplasty, 0/80 GTEx called cancer).
"""
import gzip
import json
import os
import sys
from datetime import date

import joblib
import numpy as np
import pandas as pd

APP = "D:/git practice/unicancer-ai/app"
sys.path.insert(0, APP)  # our own code folder (detection_model), not a download folder
from detection_model import make_model, renorm_log  # noqa: E402

ROOT = "H:/unicancer-data"
GSE = f"{ROOT}/gse58135"
VERSION = "detection-v1.0-tcga-lr"
GROUPS = {
    "ER+ Breast Cancer Primary Tumor": ("tumor_er", "Tumor (ER+)"),
    "Triple Negative Breast Cancer Primary Tumor": ("tumor_tnbc", "Tumor (triple-negative)"),
    "Uninvolved Breast Tissue Adjacent to ER+ Primary Tumor": ("adjacent_er", "Normal tissue beside an ER+ tumor"),
    "Uninvolved Breast Tissue Adjacent to TNBC Primary Tumor": ("adjacent_tnbc", "Normal tissue beside a triple-negative tumor"),
    "Reduction Mammoplasty - No known cancer": ("healthy_mammoplasty", "Healthy (breast-reduction surgery, no known cancer)"),
}


def main():
    gi = pd.read_csv(f"{GSE}/Homo_sapiens.gene_info.gz", sep="\t",
                     usecols=["GeneID", "Symbol", "dbXrefs", "type_of_gene"])
    gi = gi[gi["type_of_gene"] == "protein-coding"].copy()
    gi["ens"] = gi["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)", expand=False)
    gi = gi.dropna(subset=["ens"])
    gi = gi[~gi["ens"].duplicated(keep=False) & ~gi["GeneID"].duplicated(keep=False)]

    d = np.load(f"{ROOT}/processed/toil_breast_log2tpm.npz", allow_pickle=False)
    toil_ids = pd.Series(np.arange(len(d["genes"])), index=[g.split(".")[0] for g in d["genes"]])
    toil_ids = toil_ids[~toil_ids.index.duplicated(keep="first")]
    meta = pd.read_csv(f"{ROOT}/processed/toil_breast_samples.csv")
    tpm = pd.read_csv(f"{GSE}/GSE58135_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz", sep="\t", index_col=0)

    with gzip.open(f"{GSE}/GSE58135_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        rows = {}
        for line in fh:
            if line.startswith(("!Sample_geo_accession", "!Sample_source_name_ch1", "!Sample_title")):
                k, *v = line.rstrip("\n").split("\t")
                rows[k] = [x.strip('"') for x in v]
    src = dict(zip(rows["!Sample_geo_accession"], rows["!Sample_source_name_ch1"]))
    gsm = [s for s in tpm.columns if src.get(s) in GROUPS]

    common = gi[gi["ens"].isin(toil_ids.index) & gi["GeneID"].isin(tpm.index)].reset_index(drop=True)
    xh = d["X"]
    toil_lin = np.clip(2.0 ** xh[toil_ids[common["ens"]].values].astype(np.float32).T - 0.001, 0, None)
    del xh
    gse_lin = tpm.loc[common["GeneID"].values, gsm].to_numpy(dtype=np.float32).T

    grp = meta["group"].values
    t = np.isin(grp, ["tcga_tumor", "tcga_normal"])
    Xt_all = renorm_log(toil_lin[t])
    yt = (grp[t] == "tcga_tumor").astype(int)
    expressed = Xt_all.mean(axis=0) > 0
    model = make_model().fit(Xt_all[:, expressed], yt)

    # training medians (TPM within common genes) to fill genes missing from an uploaded sample
    tr_lin = 2.0 ** Xt_all - 0.001
    train_median_tpm = np.median(np.clip(tr_lin, 0, None), axis=0).astype(np.float32)
    evidence = {
        "internal_tcga_auc": "0.999 ± 0.000 (patient-grouped 5-fold CV x3)",
        "gtex_healthy_called_cancer": "0 / 80",
        "external_gse58135": {
            "auc_tumor_vs_adjacent": 0.996, "auc_tumor_vs_healthy": 1.000,
            "tumors_called_cancer": "83 / 84", "adjacent_called_cancer": "4 / 51", "healthy_called_cancer": "0 / 5",
        },
    }
    os.makedirs(f"{APP}/models", exist_ok=True)
    joblib.dump({
        "model": model, "version": VERSION, "trained_on": date.today().isoformat(),
        "genes": common[["ens", "Symbol", "GeneID"]].rename(columns={"Symbol": "symbol", "GeneID": "geneid"}),
        "expressed": expressed, "train_median_tpm": train_median_tpm, "threshold": 0.5,
        "n_train": {"tumor": int(yt.sum()), "normal": int((yt == 0).sum())}, "evidence": evidence,
    }, f"{APP}/models/detection_v1.joblib", compress=3)

    # demo cases: never used for training
    gtex = grp == "gtex"
    ids = list(gsm) + list(meta["sample"].values[gtex])
    titles = dict(zip(rows["!Sample_geo_accession"], rows["!Sample_title"]))
    source = ["GSE58135 (independent lab)"] * len(gsm) + ["GTEx (healthy donor)"] * int(gtex.sum())
    label = [GROUPS[src[s]][0] for s in gsm] + ["healthy_gtex"] * int(gtex.sum())
    desc = [GROUPS[src[s]][1] for s in gsm] + ["Healthy donor (GTEx, post-mortem)"] * int(gtex.sum())
    note = [titles.get(s, "") for s in gsm] + [""] * int(gtex.sum())
    demo_tpm = np.vstack([gse_lin, toil_lin[gtex]]).astype(np.float32)
    np.savez_compressed(f"{APP}/data/demo_cases.npz", tpm=demo_tpm, ids=np.array(ids), source=np.array(source),
                        label=np.array(label), desc=np.array(desc), note=np.array(note))

    # --- consistency check through the app's own predictor code path
    from detection import DetectionPredictor  # noqa: E402
    pred = DetectionPredictor(f"{APP}/models/detection_v1.joblib")
    p = np.array([pred.score_vector(v)[0] for v in demo_tpm])
    lab = np.array(label)
    called = {g: f"{int((p[lab == g] >= 0.5).sum())}/{int((lab == g).sum())}" for g in np.unique(lab)}
    print("called cancer by group:", json.dumps(called))
    tum = np.isin(lab, ["tumor_er", "tumor_tnbc"]); adj = np.isin(lab, ["adjacent_er", "adjacent_tnbc"])
    ok = (int((p[tum] >= .5).sum()) == 83 and int((p[adj] >= .5).sum()) == 4
          and int((p[lab == "healthy_mammoplasty"] >= .5).sum()) == 0 and int((p[lab == "healthy_gtex"] >= .5).sum()) == 0)
    print("REPRODUCES PUBLISHED RESULTS" if ok else "MISMATCH WITH PUBLISHED RESULTS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
