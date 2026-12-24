
import pandas as pd
import glob
import numpy as np
from sklearn.metrics import roc_auc_score

files = sorted(
    glob.glob("results_clean/preds/gt_full/fold*.csv")
)

print("\nKKI SITE - FOLD-WISE DIAGNOSTICS")
print("=" * 85)

for file in files:
    df = pd.read_csv(file)
    df = df[df["site"].str.lower() == "kki"].copy()

    if len(df) == 0:
        continue

    y = df["y_true"].astype(int)
    prob = df["y_prob"].astype(float)
    pred = (prob >= 0.5).astype(int)

    hc_prob = prob[y == 0]
    adhd_prob = prob[y == 1]

    auc = (
        roc_auc_score(y, prob)
        if y.nunique() == 2 else np.nan
    )

    print("\nFile:", file.split("\\")[-1])
    print("Participants:", len(df))
    print("HC:", int((y == 0).sum()))
    print("ADHD:", int((y == 1).sum()))

    if len(hc_prob):
        print("Mean HC probability:", round(hc_prob.mean(), 4))

    if len(adhd_prob):
        print("Mean ADHD probability:", round(adhd_prob.mean(), 4))
        print("ADHD sensitivity:",
              round((pred[y == 1] == 1).mean(), 4))

    if len(hc_prob) and len(adhd_prob):
        print("ROC-AUC:", round(auc, 4))

print("\nKKI investigation completed.")
