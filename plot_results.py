
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc,
    precision_recall_curve,
    average_precision_score
)

BASE = Path("results_clean")
PRED = BASE / "preds"
OUT = BASE / "plots"
OUT.mkdir(parents=True, exist_ok=True)

models = [
    "gt_full", "gt_nopre", "gt_noedge", "gt_nocls",
    "gt_edgeonly", "gcn", "gat", "logreg", "svm", "mlp"
]

data = {}

for model in models:
    files = sorted((PRED / model).glob("fold*.csv"))
    if len(files) != 5:
        raise ValueError(f"{model}: expected 5 fold CSVs, found {len(files)}")

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    if df["subject_id"].duplicated().any():
        raise ValueError(f"Duplicate subjects found in {model}")

    data[model] = df

# 1. GT Full confusion matrix
df = data["gt_full"]
y_true = df["y_true"].astype(int)
y_pred = (df["y_prob"] >= 0.5).astype(int)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Healthy Control", "ADHD"]
)
disp.plot(cmap="Blues", values_format="d")
plt.title("GT Full - Pooled Out-of-Fold Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT / "gt_full_confusion_matrix.png", dpi=300)
plt.close()

# 2. ROC curves
plt.figure()
for model, df in data.items():
    y = df["y_true"].astype(int)
    p = df["y_prob"].astype(float)
    fpr, tpr, _ = roc_curve(y, p)
    score = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{model} (AUC={score:.3f})")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - All Models")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "roc_curves_all_models.png", dpi=300)
plt.close()

# 3. Precision-recall curves
plt.figure()
for model, df in data.items():
    y = df["y_true"].astype(int)
    p = df["y_prob"].astype(float)
    precision, recall, _ = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)
    plt.plot(recall, precision, label=f"{model} (AP={ap:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves - All Models")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "precision_recall_curves.png", dpi=300)
plt.close()

# 4. Model comparison chart
summary = pd.read_csv(BASE / "tables" / "summary_mean_std.csv")
metrics = ["accuracy", "f1", "roc_auc"]

for metric in metrics:
    summary[metric] = summary[metric].astype(str).str.split("±").str[0].str.strip().astype(float)

summary = summary.set_index("experiment").reindex(models)

summary[metrics].plot(kind="bar", figsize=(12, 6))
plt.ylabel("Score")
plt.ylim(0, 1)
plt.title("Model Performance Comparison")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(OUT / "model_comparison.png", dpi=300)
plt.close()

print("All four plots saved successfully in:", OUT)
