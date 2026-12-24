"""Audit held-out predictions by site for the real ADHD-200 cohort."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from training.splits import check_no_leakage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results_real")
    parser.add_argument("--fc", default="data/fc_dataset.npz")
    args = parser.parse_args()
    results = Path(args.results)
    data = np.load(args.fc, allow_pickle=True)
    subject_ids = data["subject_id"].astype(str)
    reference = pd.DataFrame({"subject_id": subject_ids, "site": data["site"], "y_true": data["y"]})
    assert reference.subject_id.is_unique
    folds = json.loads((results / "splits.json").read_text())["outer"]
    check_no_leakage(folds, subject_ids)

    records = []
    for exp_dir in sorted((results / "preds").iterdir()):
        if not exp_dir.is_dir():
            continue
        files = sorted(exp_dir.glob("fold*.csv"))
        if len(files) != len(folds):
            raise ValueError(f"{exp_dir.name}: {len(files)} prediction files, expected {len(folds)}")
        predictions = pd.concat([pd.read_csv(f, dtype={"subject_id": str}) for f in files], ignore_index=True)
        if predictions.subject_id.duplicated().any() or set(predictions.subject_id) != set(subject_ids):
            raise ValueError(f"{exp_dir.name}: subject coverage or uniqueness failed")
        merged = predictions.merge(reference, on="subject_id", suffixes=("", "_reference"), validate="one_to_one")
        if not (merged.site == merged.site_reference).all() or not (merged.y_true == merged.y_true_reference).all():
            raise ValueError(f"{exp_dir.name}: site or label mismatch")
        for site, group in merged.groupby("site"):
            y = group.y_true.to_numpy(dtype=int)
            p = group.y_prob.to_numpy(dtype=float)
            if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                raise ValueError(f"{exp_dir.name}: invalid probabilities")
            predicted = (p >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
            records.append({
                "experiment": exp_dir.name, "site": site, "n": len(y),
                "hc": int((y == 0).sum()), "adhd": int((y == 1).sum()),
                "adhd_prevalence": float(y.mean()), "predicted_adhd_rate": float(predicted.mean()),
                "mean_adhd_probability": float(p.mean()),
                "accuracy": float((y == predicted).mean()),
                "balanced_accuracy": float((tp / (tp + fn) + tn / (tn + fp)) / 2),
                "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
                "roc_auc": float(roc_auc_score(y, p)),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            })
    output = results / "tables" / "site_audit.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False)
    print(f"Saved {len(records)} model/site rows to {output}")
    print(pd.DataFrame(records).query("experiment == 'gt_full'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
