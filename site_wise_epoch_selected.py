
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

folder = Path("results_epoch_selected/preds/gt_full")
frames = []

for fold in range(5):
    df = pd.read_csv(folder / f"fold{fold}.csv")
    df["fold"] = fold
    frames.append(df)

data = pd.concat(frames, ignore_index=True)
data["pred"] = (data["y_prob"] >= 0.5).astype(int)

results = []

for site, g in data.groupby("site"):
    y = g["y_true"].astype(int)
    p = g["pred"]
    prob = g["y_prob"]

    tn, fp, fn, tp = confusion_matrix(
        y, p, labels=[0, 1]
    ).ravel()

    results.append({
        "site": site,
        "participants": len(g),
        "ADHD": int(y.sum()),
        "HC": int((y == 0).sum()),
        "accuracy": accuracy_score(y, p),
        "sensitivity": recall_score(y, p, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "f1": f1_score(y, p, zero_division=0),
        "roc_auc": roc_auc_score(y, prob)
    })

result = pd.DataFrame(results)
print(result.round(3).to_string(index=False))

out = Path("results_epoch_selected/tables")
out.mkdir(parents=True, exist_ok=True)
result.to_csv(out / "site_wise_metrics.csv", index=False)

print("\nSaved site-wise results.")
