
import pandas as pd
import glob
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    balanced_accuracy_score,
    roc_auc_score
)

base = Path("results_clean/preds")
models = [
    "gt_full", "gt_nopre", "gt_noedge",
    "gt_nocls", "gt_edgeonly",
    "gcn", "gat", "logreg", "svm", "mlp"
]

results = []

for model in models:
    files = sorted(glob.glob(str(base / model / "fold*.csv")))

    if len(files) != 5:
        print(f"Skipping {model}: expected 5 files, found {len(files)}")
        continue

    df = pd.concat(
        [pd.read_csv(f) for f in files],
        ignore_index=True
    )

    # Check that each participant appears once
    if df["subject_id"].astype(str).nunique() != len(df):
        raise ValueError(f"Duplicate participants in {model}")

    kki = df[df["site"].str.lower() == "kki"].copy()

    y = kki["y_true"].astype(int)
    prob = kki["y_prob"].astype(float)
    pred = (prob >= 0.5).astype(int)

    hc = int((y == 0).sum())
    adhd = int((y == 1).sum())

    results.append({
        "model": model,
        "participants": len(kki),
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
        "ROC_AUC": roc_auc_score(y, prob)
    })

result = pd.DataFrame(results)

result = result.sort_values(
    "ROC_AUC", ascending=False
)

print("\nKKI: COMPARISON OF ALL 10 MODELS")
print("=" * 100)
print(result.round(3).to_string(index=False))

out = Path("results_clean/diagnostics")
out.mkdir(parents=True, exist_ok=True)

result.to_csv(
    out / "kki_all_models_comparison.csv",
    index=False
)

print("\nSaved to:", out / "kki_all_models_comparison.csv")
print("\nOriginal models and predictions were not modified.")
