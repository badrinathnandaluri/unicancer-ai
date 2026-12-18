"""Build the patient-linked TCGA-BRCA dataset from the Xena GDC matrices + GDC clinical XML.

Inputs : H:\\unicancer-data\\xena\\*.tsv.gz, H:\\unicancer-data\\raw\\clinical_supplement\\*.xml
Outputs: H:\\unicancer-data\\processed\\ (matrices, labels, linkage) and unicancer-ai\\audit_report.md
Sample typing from the TCGA barcode: 01 = primary tumor, 11 = solid tissue normal.
Patient = first 12 characters of the barcode.
"""
import os, re, glob, json
import numpy as np, pandas as pd

X = r"H:\unicancer-data\xena"
XML = r"H:\unicancer-data\raw\clinical_supplement"
OUT = r"H:\unicancer-data\processed"
REPORT = r"d:\git practice\unicancer-ai\audit_report.md"
os.makedirs(OUT, exist_ok=True)
lines = []
def say(s=""):
    print(s, flush=True); lines.append(s)

def code(b): return b[13:15]
def pat(b): return b[:12]

def read_matrix(name, label):
    df = pd.read_csv(os.path.join(X, name), sep="\t", index_col=0)
    df = df.astype("float32")
    say("- %s: %d features x %d samples" % (label, df.shape[0], df.shape[1]))
    return df

def split_tumor_normal(df):
    cols = list(df.columns)
    t = sorted([c for c in cols if code(c) == "01"])
    n = sorted([c for c in cols if code(c) == "11"])
    # one tumor sample per patient (first sorted = 01A preferred)
    seen, tl = set(), []
    for c in t:
        if pat(c) not in seen:
            seen.add(pat(c)); tl.append(c)
    seen, nl = set(), []
    for c in n:
        if pat(c) not in seen:
            seen.add(pat(c)); nl.append(c)
    return tl, nl

def top_var(df, k):
    arr = df.values
    v = np.empty(arr.shape[0], dtype=np.float64)
    for i in range(0, arr.shape[0], 2000):
        v[i:i + 2000] = arr[i:i + 2000].astype("float64").var(axis=1)
    return df.iloc[np.argsort(-v)[:k]]

say("# TCGA-BRCA patient-linked dataset: audit report")
say()
say("Source: UCSC Xena GDC hub (harmonized GDC data) + GDC clinical XML. Open-access data only.")
say()
say("## Raw matrices")
expr = read_matrix("TCGA-BRCA.star_counts.tsv.gz", "RNA expression (log2(count+1))")
cnv = read_matrix("TCGA-BRCA.gene-level_ascat3.tsv.gz", "Copy number (ASCAT3, gene level)")
mir = read_matrix("TCGA-BRCA.mirna.tsv.gz", "miRNA expression")
prot = read_matrix("TCGA-BRCA.protein.tsv.gz", "Protein (RPPA)")

e_t, e_n = split_tumor_normal(expr)
c_t, _ = split_tumor_normal(cnv)
m_t, _ = split_tumor_normal(mir)
p_t, _ = split_tumor_normal(prot)
say()
say("## Samples used (one per patient and type)")
say("- Expression: %d tumor, %d normal-tissue samples" % (len(e_t), len(e_n)))
say("- Copy number tumor: %d | miRNA tumor: %d | protein tumor: %d" % (len(c_t), len(m_t), len(p_t)))
pe_t = {pat(c) for c in e_t}; pe_n = {pat(c) for c in e_n}
say("- Patients with BOTH a tumor and a normal expression sample: %d" % len(pe_t & pe_n))
say("- Patients with only a normal expression sample (no tumor expression): %d" % len(pe_n - pe_t))

# mutation: binary gene matrix over tumor samples
mut = pd.read_csv(os.path.join(X, "TCGA-BRCA.somaticmutation_wxs.tsv.gz"), sep="\t", usecols=["sample", "gene", "effect"])
mut = mut[mut["sample"].map(code) == "01"].copy()
mut["patient"] = mut["sample"].map(pat)
mut_pat = set(mut["patient"])
gcount = mut.groupby("gene")["patient"].nunique()
keep = gcount[gcount >= 15].index
mbin = (mut[mut["gene"].isin(keep)].assign(v=1)
        .pivot_table(index="patient", columns="gene", values="v", aggfunc="max", fill_value=0).astype("int8"))
say("- Mutation: %d patients with >=1 mutation record; %d genes mutated in >=15 patients kept" % (len(mut_pat), mbin.shape[1]))
say("  (caveat: patients with no record cannot be distinguished from 'not sequenced')")

# clinical (tumor rows, one per patient)
clin = pd.read_csv(os.path.join(X, "TCGA-BRCA.clinical.tsv.gz"), sep="\t", low_memory=False)
clin["patient"] = clin["sample"].map(pat); clin["scode"] = clin["sample"].map(code)
ct = clin[clin["scode"] == "01"].sort_values("sample").drop_duplicates("patient").set_index("patient")
cols = {"age_at_index.demographic": "age", "gender.demographic": "gender", "race.demographic": "race",
        "ajcc_pathologic_stage.diagnoses": "stage", "ajcc_pathologic_t.diagnoses": "t", "ajcc_pathologic_n.diagnoses": "n",
        "ajcc_pathologic_m.diagnoses": "m", "primary_diagnosis.diagnoses": "histology", "vital_status.demographic": "vital"}
clinical = ct[[c for c in cols if c in ct.columns]].rename(columns=cols)

def stage_bin(s):
    if not isinstance(s, str): return np.nan
    s = s.replace("Stage ", "").strip()
    if s in ("I", "IA", "IB", "II", "IIA", "IIB"): return "early"
    if s.startswith("III") or s.startswith("IV"): return "late"
    return np.nan
def histo(h):
    if not isinstance(h, str): return np.nan
    if h.startswith("Infiltrating duct carcinoma"): return "ductal"
    if h.startswith("Lobular carcinoma"): return "lobular"
    return np.nan
clinical["stage_label"] = clinical["stage"].map(stage_bin)
clinical["histology_label"] = clinical["histology"].map(histo)

# receptor status from XML
def tag(t, name):
    m = re.search(r"<[a-z_0-9]+:%s[^>]*>([^<]*)<" % name, t)
    return m.group(1).strip() if m else None
rec = []
for f in glob.glob(os.path.join(XML, "*.xml")):
    t = open(f, encoding="utf-8", errors="ignore").read()
    b = tag(t, "bcr_patient_barcode")
    if not b: continue
    rec.append({"patient": b,
                "er": tag(t, "breast_carcinoma_estrogen_receptor_status"),
                "pr": tag(t, "breast_carcinoma_progesterone_receptor_status"),
                "her2_ihc": tag(t, "lab_proc_her2_neu_immunohistochemistry_receptor_status"),
                "her2_fish": tag(t, "lab_procedure_her2_neu_in_situ_hybrid_outcome_type")})
rec = pd.DataFrame(rec).drop_duplicates("patient").set_index("patient")
def subtype(r):
    er, pr, ih, fi = r["er"], r["pr"], r["her2_ihc"], r["her2_fish"]
    her2_pos = (ih == "Positive") or (fi == "Positive")
    her2_neg = (ih == "Negative") or (ih == "Equivocal" and fi == "Negative") or (fi == "Negative" and ih is None)
    hr_pos = (er == "Positive") or (pr == "Positive")
    hr_neg = (er == "Negative") and (pr == "Negative")
    if her2_pos: return "HER2+"
    if hr_pos and her2_neg: return "HR+/HER2-"
    if hr_neg and her2_neg: return "TNBC"
    return np.nan
rec["subtype_label"] = rec.apply(subtype, axis=1)
clinical = clinical.join(rec[["er", "pr", "her2_ihc", "her2_fish", "subtype_label"]], how="left")
say()
say("## Labels (patient level, primary tumor)")
for c in ["subtype_label", "stage_label", "histology_label"]:
    say("- %s: %s" % (c, clinical[c].value_counts(dropna=False).to_dict()))
say("- vital status: %s" % clinical["vital"].value_counts(dropna=False).to_dict())

# feature selection (unsupervised variance; label-free)
expr_t = top_var(expr[e_t], 5000).T; expr_t.index = [pat(c) for c in expr_t.index]
expr_n = expr.loc[expr_t.columns, e_n].T; expr_n.index = [pat(c) for c in expr_n.index]
cnv_t = top_var(cnv[c_t], 5000).T; cnv_t.index = [pat(c) for c in cnv_t.index]
mir_t = mir[m_t].T; mir_t.index = [pat(c) for c in mir_t.index]
prot_t = prot[p_t].T; prot_t.index = [pat(c) for c in prot_t.index]

# linkage table
allp = sorted(set(expr_t.index) | set(expr_n.index) | set(cnv_t.index) | set(mbin.index) | set(mir_t.index) | set(prot_t.index) | set(clinical.index))
link = pd.DataFrame(index=allp)
link["expr_tumor"] = link.index.isin(expr_t.index)
link["expr_normal"] = link.index.isin(expr_n.index)
link["cnv"] = link.index.isin(cnv_t.index)
link["mutation"] = link.index.isin(mut_pat)
link["mirna"] = link.index.isin(mir_t.index)
link["protein"] = link.index.isin(prot_t.index)
link["clinical"] = link.index.isin(clinical.index)
link["slides_hf"] = np.nan  # to be checked against the Hugging Face feature repos
say()
say("## Linkage (patients with each modality; tumor samples)")
say("- Patients in table: %d" % len(link))
for c in ["expr_tumor", "expr_normal", "cnv", "mutation", "mirna", "protein", "clinical"]:
    say("- %s: %d" % (c, int(link[c].sum())))
def combo(cols): return int(link[cols].all(axis=1).sum())
say()
say("### Multi-modality overlaps (same patient)")
for cs in [["expr_tumor", "clinical"], ["expr_tumor", "cnv"], ["expr_tumor", "cnv", "mutation"],
           ["expr_tumor", "cnv", "mutation", "clinical"], ["expr_tumor", "cnv", "mutation", "mirna"],
           ["expr_tumor", "cnv", "mutation", "mirna", "protein"], ["expr_tumor", "expr_normal"]]:
    say("- %s: %d" % (" + ".join(cs), combo(cs)))
lab = clinical["subtype_label"].dropna()
say()
say("### Overlap with subtype label")
for cs in [["expr_tumor"], ["expr_tumor", "cnv"], ["expr_tumor", "cnv", "mutation"]]:
    ok = link[cs].all(axis=1) & link.index.isin(lab.index)
    say("- %s + subtype label: %d  (classes: %s)" % (" + ".join(cs), int(ok.sum()), lab[lab.index.isin(link.index[ok])].value_counts().to_dict()))

def save(df, name):
    try:
        df.to_parquet(os.path.join(OUT, name + ".parquet"))
    except Exception:
        df.to_csv(os.path.join(OUT, name + ".csv.gz"))
for df, nm in [(expr_t, "expr_tumor_top5000"), (expr_n, "expr_normal_top5000"), (cnv_t, "cnv_top5000"), (mbin, "mutation_binary"),
               (mir_t, "mirna_tumor"), (prot_t, "protein_tumor"), (clinical, "clinical_labels"), (link, "linkage")]:
    save(df, nm)
say()
say("Saved to %s" % OUT)
open(REPORT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
