import numpy as np, pandas as pd, sys
sys.path.insert(0, "D:/git practice/unicancer-ai/scripts")
from blood_gse211692 import load, cv_auc
from sklearn.metrics import roc_auc_score
X, mirna, md = load()
det = (X > X.min() + 0.5).mean(0); X = X[:, det >= 0.5]
md["grp"] = np.where(md["disease"] == "breast cancer", "BC", np.where(md["disease"] == "no cancer", "NC", np.where(md["disease"].str.startswith("benign") | md["disease"].str.startswith("extraparenchymal"), "BENIGN", "OTHER_CA")))
md["month"] = md["date"].str[:6]
m15 = md["year"] == "2015"
ct = pd.crosstab(md.loc[m15, "month"], md.loc[m15, "grp"]); print(ct)
# within-month comparisons where both have >=15
for oth in ["BENIGN", "OTHER_CA"]:
    res = []
    for mo, row in ct.iterrows():
        if row.get("BC", 0) >= 15 and row.get(oth, 0) >= 15:
            mm = (md["month"] == mo) & md["grp"].isin(["BC", oth])
            a = cv_auc(X[mm.values], (md.loc[mm, "grp"] == "BC").values.astype(int), reps=1)
            res.append((mo, int(row["BC"]), int(row[oth]), round(a[0], 3)))
    print(oth, res)
# chip lot: same chip lot containing both BC and OTHER_CA?
md["lot"] = md["chip"].str[:4]
sub = md[m15 & md.grp.isin(["BC", "OTHER_CA", "BENIGN"])]
lots = pd.crosstab(sub["lot"], sub["grp"]); both = lots[(lots.get("BC", 0) > 0) & ((lots.get("OTHER_CA", 0) > 0) | (lots.get("BENIGN", 0) > 0))]
print("lots total", len(lots), "lots with BC and others", len(both)); print(both.head(20))
