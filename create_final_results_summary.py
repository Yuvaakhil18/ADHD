
import pandas as pd
from pathlib import Path

base = Path("results_clean")
attention_dir = base / "site_adjusted_attention"
output_dir = base / "FINAL_PROJECT_RESULTS"
output_dir.mkdir(exist_ok=True)

# Load existing experiment results
metrics = pd.read_csv(base / "tables" / "summary_mean_std.csv")
attention = pd.read_csv(
    attention_dir / "site_adjusted_attention_ranked.csv"
)
stability = pd.read_csv(
    attention_dir / "foldwise_attention_stability_summary.csv"
)

roi_names = {
    7: "Frontal_Mid_L",
    28: "Rectus_R",
    29: "Insula_L",
    30: "Insula_R"
}

attention = attention[attention["significant_fdr_005"]].copy()
attention["brain_region"] = attention["roi_index"].map(roi_names)

stability["brain_region"] = stability["roi_index"].map(roi_names)

# Format classification metrics
metric_columns = [
    "experiment", "n_folds", "accuracy", "precision",
    "recall_sensitivity", "specificity", "f1",
    "roc_auc", "pr_auc", "balanced_accuracy",
    "brier", "ece"
]

# Build Markdown report
lines = []

lines.append("# ADHD Classification Project – Final Results")
lines.append("")
lines.append("## 1. Experimental Setup")
lines.append("")
lines.append("- Dataset: ADHD-200")
lines.append("- Participants: 541")
lines.append("- Brain regions: 116 AAL regions")
lines.append("- Classes: Healthy Control (0) and ADHD (1)")
lines.append("- Evaluation: Five-fold cross-validation")
lines.append("- Models evaluated: 10")
lines.append("")

lines.append("## 2. Classification Performance")
lines.append("")
lines.append(metrics[metric_columns].to_markdown(index=False))
lines.append("")

lines.append("## 3. Site- and Fold-Adjusted Attention Findings")
lines.append("")
lines.append(
    "Regression included diagnosis, scanning site and fold. "
    "HC3 robust standard errors and Benjamini–Hochberg FDR "
    "correction were used across 116 regions."
)
lines.append("")
attention_columns = [
    "roi_index", "brain_region", "adhd_effect",
    "standard_error", "p_value", "fdr_p_value", "direction"
]
lines.append(attention[attention_columns].to_markdown(index=False))
lines.append("")
lines.append(
    f"Significant regions after FDR correction: "
    f"{len(attention)} of 116."
)
lines.append("")

lines.append("## 4. Fold-Wise Attention Stability")
lines.append("")
stability_columns = [
    "roi_index", "brain_region", "mean_effect",
    "std_effect", "positive_folds", "negative_folds",
    "direction_consistency"
]
lines.append(stability[stability_columns].to_markdown(index=False))
lines.append("")

lines.append("## 5. Generated Figures")
lines.append("")
lines.append("- Classification comparison: results_clean/plots/model_comparison.png")
lines.append("- ROC curves: results_clean/plots/roc_curves_all_models.png")
lines.append("- Precision-recall curves: results_clean/plots/precision_recall_curves.png")
lines.append("- GT Full confusion matrix: results_clean/plots/gt_full_confusion_matrix.png")
lines.append("- Attention heatmaps: results_clean/attention_plots/")
lines.append("- Fold-wise stability: results_clean/site_adjusted_attention/foldwise_attention_stability.png")
lines.append("")

lines.append("## 6. Interpretation and Limitations")
lines.append("")
lines.append(
    "The full Graph Transformer achieved mean accuracy of 0.588 "
    "and mean ROC-AUC of 0.618 across five folds. Other model "
    "variants performed slightly better on individual metrics."
)
lines.append("")
lines.append(
    "Four regions showed significant group differences in CLS "
    "attention after site- and fold-adjusted regression and FDR "
    "correction. The left middle frontal gyrus and left insula "
    "showed consistent effect directions across all five folds."
)
lines.append("")
lines.append(
    "Attention values describe model focus and are not direct "
    "measurements of neural activity, causal explanations, or "
    "validated ADHD biomarkers. Classification performance was "
    "modest, and independent external validation is required."
)

report_path = output_dir / "FINAL_RESULTS_SUMMARY.md"
report_path.write_text("\n".join(lines), encoding="utf-8")

# Save separate clean CSV tables alongside the report
metrics.to_csv(output_dir / "classification_metrics.csv", index=False)
attention.to_csv(output_dir / "significant_attention_regions.csv", index=False)
stability.to_csv(output_dir / "foldwise_stability.csv", index=False)

print("Final results report created successfully.")
print("Output folder:", output_dir)
print("Report:", report_path)
print("Classification models:", len(metrics))
print("Significant attention regions:", len(attention))
print("Fold-wise regions:", len(stability))
