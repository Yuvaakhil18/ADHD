import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report
)

folder = Path("results_clean/preds/gt_full")

frames = []

for fold in range(5):
    file = folder / f"fold{fold}.csv"

    if not file.exists():
        raise FileNotFoundError(file)

    df = pd.read_csv(file)
    df["fold"] = fold
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# Check data integrity
print("Total predictions:", len(data))
print("Unique participants:", data["subject_id"].nunique())
print("Missing values:", data[["y_true", "y_prob"]].isna().sum().sum())

if data["subject_id"].duplicated().any():
    raise ValueError("Duplicate participant IDs detected.")

if set(data["y_true"].unique()) - {0, 1}:
    raise ValueError("Unexpected diagnosis labels.")

if not data["y_prob"].between(0, 1).all():
    raise ValueError("Invalid prediction probabilities.")

y_true = data["y_true"].astype(int)
y_prob = data["y_prob"].astype(float)
y_pred = (y_prob >= 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

print("\nCONFUSION MATRIX")
print("TN:", tn, " FP:", fp)
print("FN:", fn, " TP:", tp)

print("\nOVERALL HELD-OUT PERFORMANCE")
print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred, zero_division=0))
print("Sensitivity:", recall_score(y_true, y_pred, zero_division=0))
print("Specificity:", tn / (tn + fp) if (tn + fp) else 0)
print("F1:", f1_score(y_true, y_pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_true, y_prob))
print("Average Precision:", average_precision_score(y_true, y_prob))
print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
print("Brier Score:", brier_score_loss(y_true, y_prob))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Healthy Control", "ADHD"],
    zero_division=0
))

# Save pooled out-of-fold predictions
data["predicted_label"] = y_pred
output = Path("results_clean/FINAL_PROJECT_RESULTS")
output.mkdir(parents=True, exist_ok=True)

data.to_csv(output / "gt_full_oof_evaluation.csv", index=False)

print("\nSaved evaluation to:")
print(output / "gt_full_oof_evaluation.csv")