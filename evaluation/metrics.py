"""Evaluation metrics. Positive class = ADHD (label 1). Report mean +/- std across OUTER folds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)


def expected_calibration_error(y_true, y_prob, bins=10):
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y_prob >= lo) & ((y_prob < hi) if hi < 1 else (y_prob <= hi))
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if both else float("nan"),
        "pr_auc": average_precision_score(y_true, y_prob) if both else float("nan"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "brier": brier_score_loss(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


METRIC_ORDER = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc",
                "pr_auc", "balanced_accuracy", "brier", "ece"]


def summarize(preds_dir, out_dir):
    """Read results/preds/<experiment>/fold*.csv -> per-fold metrics and a mean +/- std table."""
    preds_dir, out_dir = Path(preds_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_fold, rows = [], []
    for exp_dir in sorted(p for p in preds_dir.iterdir() if p.is_dir()):
        fold_metrics = []
        for f in sorted(exp_dir.glob("fold*.csv")):
            d = pd.read_csv(f)
            m = compute_metrics(d["y_true"], d["y_prob"])
            m.update({"experiment": exp_dir.name, "fold": f.stem})
            fold_metrics.append(m)
            per_fold.append(m)
        if not fold_metrics:
            continue
        df = pd.DataFrame(fold_metrics)
        row = {"experiment": exp_dir.name, "n_folds": len(df)}
        for k in METRIC_ORDER:
            row[k] = f"{df[k].mean():.3f} ± {df[k].std(ddof=1) if len(df) > 1 else float('nan'):.3f}"
        rows.append(row)
    pd.DataFrame(per_fold).to_csv(out_dir / "per_fold_metrics.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary_mean_std.csv", index=False)
    with open(out_dir / "summary_mean_std.md", "w") as f:
        f.write(summary.to_markdown(index=False) if _has_tabulate() else summary.to_string(index=False))
    return summary


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    a = ap.parse_args()
    print(summarize(Path(a.results_dir) / "preds", Path(a.results_dir) / "tables").to_string(index=False))
