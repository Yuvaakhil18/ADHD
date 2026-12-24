
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

configs = {
    "@30": "results_clean/preds/gt_full",
    "@50": "results_density/preds/gt_full@50"
}

rows = []

for density, folder in configs.items():
    path = Path(folder)

    for k in range(5):
        file = path / f"fold{k}.csv"
        d = pd.read_csv(file)

        y = d["y_true"]
        prob = d["y_prob"]
        pred = (prob >= 0.5).astype(int)

        rows.append({
            "density": density,
            "fold": k,
            "subjects": len(d),
            "accuracy": accuracy_score(y, pred),
            "sensitivity": recall_score(y, pred, zero_division=0),
            "specificity": recall_score(1-y, 1-pred, zero_division=0),
            "roc_auc": roc_auc_score(y, prob)
        })

result = pd.DataFrame(rows)

print("\nFOLD-WISE PERFORMANCE")
print(result.round(3).to_string(index=False))

print("\nMEAN AND STANDARD DEVIATION")
summary = result.groupby("density").agg(
    ["mean", "std"]
)
print(summary.round(3).to_string())
