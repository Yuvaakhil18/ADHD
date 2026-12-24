
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, recall_score, roc_auc_score,
    confusion_matrix, balanced_accuracy_score
)

path = Path(
    "results_clean/FINAL_PROJECT_RESULTS/gt_full_oof_evaluation.csv"
)
df = pd.read_csv(path)

rows = []

for (site, fold), g in df.groupby(["site", "fold"]):
    y = g["y_true"].astype(int)
    p = g["y_prob"].astype(float)
    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    auc = (
        roc_auc_score(y, p)
        if y.nunique() == 2 else np.nan
    )

    rows.append({
        "site": site,
        "fold": fold,
        "n": len(g),
        "ADHD": int((y == 1).sum()),
        "HC": int((y == 0).sum()),
        "accuracy": accuracy_score(y, pred),
        "sensitivity": recall_score(
            y, pred, zero_division=0
        ),
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "roc_auc": auc,
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp
    })

result = pd.DataFrame(rows)

for site in ["kki", "nyu"]:
    print(f"\n{'=' * 55}")
    print(site.upper())
    print(
        result[result.site.str.lower() == site]
        .round(3)
        .to_string(index=False)
    )

out = Path("results_clean/FINAL_PROJECT_RESULTS")
result.to_csv(out / "gt_full_site_fold_analysis.csv", index=False)

print("\nSaved: gt_full_site_fold_analysis.csv")
