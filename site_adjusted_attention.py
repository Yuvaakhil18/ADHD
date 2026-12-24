
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from pathlib import Path

# Separate output folder: existing results will not be modified
OUT = Path("results_clean/site_adjusted_attention")
OUT.mkdir(parents=True, exist_ok=True)

# Load the verified 541-participant dataset
data = np.load("data/fc_dataset.npz", allow_pickle=True)

subject_ids = data["subject_id"].astype(str)
sites = data["site"].astype(str)
labels = data["y"].astype(int)

records = []

# Collect out-of-fold attention values from all five folds
for fold in range(5):
    path = Path(f"results_clean/attn/gt_full_fold{fold}.npz")

    if not path.exists():
        raise FileNotFoundError(f"Missing attention file: {path}")

    attention = np.load(path, allow_pickle=True)

    indices = attention["test_idx"].astype(int)
    fold_y = attention["y"].astype(int)
    cls_attention = attention["cls_attn"]

    # Verify participant labels and attention dimensions
    if not np.array_equal(fold_y, labels[indices]):
        raise ValueError(f"Diagnosis mismatch in fold {fold}")

    if cls_attention.shape != (len(indices), 116):
        raise ValueError(f"Unexpected attention shape in fold {fold}")

    for row, dataset_idx in enumerate(indices):
        for roi in range(116):
            records.append({
                "subject_id": subject_ids[dataset_idx],
                "site": sites[dataset_idx],
                "label": int(labels[dataset_idx]),
                "fold": str(fold),
                "roi_index": roi + 1,
                "attention": float(cls_attention[row, roi])
            })

    print(f"Fold {fold}: verified {len(indices)} participants")

df = pd.DataFrame(records)

# Confirm each participant occurs only once
if df["subject_id"].nunique() != 541:
    raise ValueError("Expected 541 unique participants.")

if df.duplicated(["subject_id", "roi_index"]).any():
    raise ValueError("Duplicate participant-region observations found.")

results = []

# Fit one adjusted regression for each of the 116 ROIs
for roi in range(1, 117):
    subset = df[df["roi_index"] == roi].copy()

    model = smf.ols(
        "attention ~ label + C(site) + C(fold)",
        data=subset
    ).fit(cov_type="HC3")

    results.append({
        "roi_index": roi,
        "adhd_effect": model.params["label"],
        "standard_error": model.bse["label"],
        "p_value": model.pvalues["label"],
        "ci_lower": model.conf_int().loc["label", 0],
        "ci_upper": model.conf_int().loc["label", 1]
    })

result_df = pd.DataFrame(results)

# Correct for testing 116 regions
result_df["fdr_p_value"] = multipletests(
    result_df["p_value"],
    method="fdr_bh"
)[1]

result_df["significant_fdr_005"] = (
    result_df["fdr_p_value"] < 0.05
)

result_df["direction"] = np.where(
    result_df["adhd_effect"] > 0,
    "ADHD higher",
    "HC higher"
)

# Add AAL region names in the next step if needed
result_df.to_csv(
    OUT / "site_adjusted_attention_all_116.csv",
    index=False
)

top = result_df.sort_values("fdr_p_value")

top.to_csv(
    OUT / "site_adjusted_attention_ranked.csv",
    index=False
)

print("\nSite- and fold-adjusted analysis completed.")
print("Participants:", df["subject_id"].nunique())
print("Regions tested:", len(result_df))
print("Significant after FDR:", int(result_df["significant_fdr_005"].sum()))

print("\nTop 15 regions:")
print(top.head(15).to_string(index=False))

print("\nSaved results to:", OUT)
