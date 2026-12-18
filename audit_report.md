# TCGA-BRCA patient-linked dataset: audit report

Source: UCSC Xena GDC hub (harmonized GDC data) + GDC clinical XML. Open-access data only.

## Raw matrices
- RNA expression (log2(count+1)): 60660 features x 1226 samples
- Copy number (ASCAT3, gene level): 60623 features x 1060 samples
- miRNA expression: 1881 features x 1202 samples
- Protein (RPPA): 487 features x 919 samples

## Samples used (one per patient and type)
- Expression: 1095 tumor, 113 normal-tissue samples
- Copy number tumor: 1060 | miRNA tumor: 1078 | protein tumor: 881
- Patients with BOTH a tumor and a normal expression sample: 113
- Patients with only a normal expression sample (no tumor expression): 0
- Mutation: 969 patients with >=1 mutation record; 683 genes mutated in >=15 patients kept
  (caveat: patients with no record cannot be distinguished from 'not sequenced')

## Labels (patient level, primary tumor)
- subtype_label: {'HR+/HER2-': 556, nan: 204, 'HER2+': 197, 'TNBC': 141}
- stage_label: {'early': 804, 'late': 269, nan: 25}
- histology_label: {'ductal': 778, 'lobular': 201, nan: 119}
- vital status: {'Alive': 945, 'Dead': 152, nan: 1}

## Linkage (patients with each modality; tumor samples)
- Patients in table: 1098
- expr_tumor: 1095
- expr_normal: 113
- cnv: 1060
- mutation: 969
- mirna: 1078
- protein: 881
- clinical: 1098

### Multi-modality overlaps (same patient)
- expr_tumor + clinical: 1095
- expr_tumor + cnv: 1057
- expr_tumor + cnv + mutation: 939
- expr_tumor + cnv + mutation + clinical: 939
- expr_tumor + cnv + mutation + mirna: 923
- expr_tumor + cnv + mutation + mirna + protein: 745
- expr_tumor + expr_normal: 113

### Overlap with subtype label
- expr_tumor + subtype label: 892  (classes: {'HR+/HER2-': 555, 'HER2+': 197, 'TNBC': 140})
- expr_tumor + cnv + subtype label: 857  (classes: {'HR+/HER2-': 534, 'HER2+': 187, 'TNBC': 136})
- expr_tumor + cnv + mutation + subtype label: 762  (classes: {'HR+/HER2-': 474, 'HER2+': 171, 'TNBC': 117})

Saved to H:\unicancer-data\processed
