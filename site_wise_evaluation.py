
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, balanced_accuracy_score
)

folder = Path("results_clean/preds/gt_full")
frames = []

for fold in range(5):
    path = folder / f"fold{fold}.csv"
    df = pd.read_csv(path)
    df["fold"] = fold
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# Validate prediction records
if data["subject_id"].astype(str).duplicated().any():
    raise ValueError("Duplicate subject IDs found.")

if data[["site", "y_true", "y_prob"]].isna().any().any():
    raise ValueError("Missing values found.")

if not data["y_prob"].between(0, 1).all():
    raise ValueError("Invalid probabilities found.")

data["y_pred"] = (data["y_prob"] >= 0.5).astype(int)

results = []

for site, group in data.groupby("site"):
    y = group["y_true"].astype(int)
    pred = group["y_pred"]
    prob = group["y_prob"]

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if tn + fp else np.nan
    auc = roc_auc_score(y, prob) if y.nunique() == 2 else np.nan
    ap = average_precision_score(y, prob) if y.nunique() == 2 else np.nan

    results.append({
        "site": site,
        "participants": len(group),
        "HC_actual": int((y == 0).sum()),
        "ADHD_actual": int((y == 1).sum()),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": auc,
        "average_precision": ap,
        "balanced_accuracy": balanced_accuracy_score(y, pred)
    })

result = pd.DataFrame(results)

print("\nSITE-WISE HELD-OUT PERFORMANCE")
print(result.round(3).to_string(index=False))

output = Path("results_clean/FINAL_PROJECT_RESULTS")
output.mkdir(parents=True, exist_ok=True)

result.to_csv(output / "gt_full_site_wise_metrics.csv", index=False)

print("\nSaved to:")
print(output / "gt_full_site_wise_metrics.csv")
