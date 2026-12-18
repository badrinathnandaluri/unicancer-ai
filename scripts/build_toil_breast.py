"""Extract female breast samples from the Toil TCGA+GTEx gene TPM matrix (same pipeline for both).

Groups kept (female only, because GTEx breast is mostly male and TCGA-BRCA is ~99% female):
  tcga_tumor  : TCGA breast, Primary Tumor            (cancer)
  tcga_normal : TCGA breast, Solid Tissue Normal      (adjacent normal tissue from cancer patients)
  gtex        : GTEx Breast - Mammary Tissue          (healthy donors, post-mortem)

Streams the 1.3 GB gzip once, keeping only the selected columns, so memory stays ~200 MB.
Values are Toil's log2(TPM + 0.001). Output: processed/toil_breast_log2tpm.npz + toil_breast_samples.csv
"""
import gzip
import sys
import time

import numpy as np
import pandas as pd

ROOT = "H:/unicancer-data"
PHENO = f"{ROOT}/toil/TcgaTargetGTEX_phenotype.txt.gz"
MATRIX = f"{ROOT}/toil/TcgaTargetGtex_rsem_gene_tpm.gz"
OUT_NPZ = f"{ROOT}/processed/toil_breast_log2tpm.npz"
OUT_CSV = f"{ROOT}/processed/toil_breast_samples.csv"
MAX_GENES = 61000  # the matrix has 60,498 genes


def select_samples():
    ph = pd.read_csv(PHENO, sep="\t", compression="gzip", encoding="latin-1")
    b = ph[(ph["_primary_site"] == "Breast") & (ph["_gender"] == "Female")].copy()
    group = np.select(
        [
            (b["_study"] == "TCGA") & (b["_sample_type"] == "Primary Tumor"),
            (b["_study"] == "TCGA") & (b["_sample_type"] == "Solid Tissue Normal"),
            (b["_study"] == "GTEX") & (b["_sample_type"] == "Normal Tissue"),
        ],
        ["tcga_tumor", "tcga_normal", "gtex"],
        default="",
    )
    b["group"] = group
    b = b[b["group"] != ""].copy()
    # patient/donor id for grouped CV: TCGA-XX-XXXX, GTEX-XXXXX
    b["patient"] = [
        s[:12] if s.startswith("TCGA") else "-".join(s.split("-")[:2]) for s in b["sample"]
    ]
    return b


def main():
    t0 = time.time()
    meta = select_samples()
    print("selected in phenotype:", meta["group"].value_counts().to_dict(), flush=True)
    wanted = set(meta["sample"])
    with gzip.open(MATRIX, "rt", encoding="latin-1") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        cols = [i for i, s in enumerate(header) if s in wanted]
        kept = [header[i] for i in cols]
        missing = wanted - set(kept)
        print(f"matrix has {len(header) - 1} samples; kept {len(kept)}; missing {len(missing)}", flush=True)
        X = np.empty((MAX_GENES, len(cols)), dtype=np.float16)
        genes = []
        for n, line in enumerate(fh):
            parts = line.rstrip("\n").split("\t")
            genes.append(parts[0])
            X[n] = np.asarray([parts[i] for i in cols], dtype=np.float32)
            if n % 5000 == 0:
                print(f"  {n} genes, {time.time() - t0:.0f}s", flush=True)
    X = X[: len(genes)]
    meta = meta.set_index("sample").loc[kept].reset_index()
    np.savez(OUT_NPZ, X=X, genes=np.array(genes), samples=np.array(kept))
    meta.to_csv(OUT_CSV, index=False)
    print(f"saved {X.shape} (genes x samples) to {OUT_NPZ}; groups {meta['group'].value_counts().to_dict()}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
