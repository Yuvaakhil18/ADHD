
import pandas as pd
import glob
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    roc_auc_score,
    balanced_accuracy_score
)

files = sorted(
    glob.glob("results_clean/preds/gt_full/fold*.csv")
)

if len(files) != 5:
    raise ValueError(f"Expected 5 fold files, found {len(files)}")

df = pd.concat(
    [pd.read_csv(f).assign(fold=i) for i, f in enumerate(files)],
    ignore_index=True
)

if df["subject_id"].astype(str).nunique() != len(df):
    raise ValueError("Participants occur more than once across folds.")

df["y_pred"] = (df["y_prob"] >= 0.5).astype(int)

results = []

for site, group in df.groupby("site"):
    y = group["y_true"].astype(int)
    pred = group["y_pred"]
    prob = group["y_prob"]

    hc = int((y == 0).sum())
    adhd = int((y == 1).sum())

    results.append({
        "site": site,
        "participants": len(group),
        "HC": hc,
        "ADHD": adhd,
        "accuracy": accuracy_score(y, pred),
        "ADHD_sensitivity": recall_score(
            y, pred, pos_label=1, zero_division=0
        ),
        "HC_specificity": recall_score(
            y, pred, pos_label=0, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "ROC_AUC": (
            roc_auc_score(y, prob)
            if y.nunique() == 2 else np.nan
        ),
        "majority_baseline": max(hc, adhd) / len(group)
    })

result = pd.DataFrame(results)

print("\nSITE-WISE GT FULL PERFORMANCE")
print("=" * 100)
print(result.round(3).to_string(index=False))

output = Path("results_clean/diagnostics")
output.mkdir(parents=True, exist_ok=True)

result.to_csv(
    output / "sitewise_gt_full_diagnostics.csv",
    index=False
)

print("\nSaved to:", output / "sitewise_gt_full_diagnostics.csv")
print("Participants analysed:", len(df))
print("Unique participants:", df["subject_id"].nunique())
