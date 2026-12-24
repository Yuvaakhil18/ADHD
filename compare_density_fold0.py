
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score
)

files = {
    "30% density": Path("results_clean/preds/gt_full/fold0.csv"),
    "10% density": Path("results_density/preds/gt_full@10/fold0.csv")
}

for name, path in files.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

print("\nFOLD 0: GRAPH DENSITY COMPARISON")
print("=" * 70)

for name, path in files.items():
    df = pd.read_csv(path)
    y = df["y_true"].astype(int)
    p = df["y_prob"].astype(float)
    pred = (p >= 0.5).astype(int)

    print(f"\n{name}")
    print("Accuracy:", round(accuracy_score(y, pred), 3))
    print("ADHD sensitivity:", round(recall_score(y, pred), 3))
    print("Specificity:", round(recall_score(y, pred, pos_label=0), 3))
    print("Precision:", round(precision_score(y, pred, zero_division=0), 3))
    print("Balanced accuracy:", round(balanced_accuracy_score(y, pred), 3))
    print("ROC-AUC:", round(roc_auc_score(y, p), 3))
    print("PR-AUC (Average Precision):", round(average_precision_score(y, p), 3))

    if name == "30% density":
        baseline = df[["subject_id", "y_true"]].copy()
    else:
        current = df[["subject_id", "y_true"]].copy()
        if not baseline.equals(current):
            raise ValueError("Participant order or labels differ.")

print("\nBoth experiments use the same Fold 0 participants.")
