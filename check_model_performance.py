
import pandas as pd
import glob
import os

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix
)

files = sorted(
    glob.glob("results_clean/preds/gt_full/fold*.csv")
)

print("\nGT FULL - FIVE-FOLD PERFORMANCE DIAGNOSTICS")
print("=" * 90)

for file in files:
    df = pd.read_csv(file)

    y_true = df["y_true"].astype(int)
    probabilities = df["y_prob"].astype(float)
    y_pred = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    adhd_recall = recall_score(y_true, y_pred, zero_division=0)
    balanced = balanced_accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, probabilities)

    hc_count = int((y_true == 0).sum())
    adhd_count = int((y_true == 1).sum())

    majority_baseline = max(hc_count, adhd_count) / len(df)

    print("\n", os.path.basename(file))
    print("Participants:", len(df))
    print("Healthy controls:", hc_count)
    print("ADHD participants:", adhd_count)
    print("Accuracy:", round(accuracy, 3))
    print("ADHD sensitivity:", round(adhd_recall, 3))
    print("Balanced accuracy:", round(balanced, 3))
    print("ROC-AUC:", round(auc, 3))
    print("Majority-class baseline:", round(majority_baseline, 3))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

print("\nDiagnostic completed. Original results were not modified.")
