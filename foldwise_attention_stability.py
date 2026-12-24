
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from pathlib import Path

OUT = Path("results_clean/site_adjusted_attention")
OUT.mkdir(parents=True, exist_ok=True)

data = np.load("data/fc_dataset.npz", allow_pickle=True)

sites = data["site"].astype(str)
labels = data["y"].astype(int)

# Four regions significant in the pooled adjusted analysis
selected_rois = [7, 28, 29, 30]

results = []

for fold in range(5):
    a = np.load(
        f"results_clean/attn/gt_full_fold{fold}.npz",
        allow_pickle=True
    )

    indices = a["test_idx"].astype(int)
    y = a["y"].astype(int)
    attention = a["cls_attn"]

    if not np.array_equal(y, labels[indices]):
        raise ValueError(f"Label mismatch in fold {fold}")

    for roi in selected_rois:
        df = pd.DataFrame({
            "attention": attention[:, roi - 1],
            "label": y,
            "site": sites[indices]
        })

        model = smf.ols(
            "attention ~ label + C(site)",
            data=df
        ).fit(cov_type="HC3")

        results.append({
            "fold": fold,
            "roi_index": roi,
            "adhd_effect": model.params["label"],
            "p_value": model.pvalues["label"],
            "participants": len(df),
            "hc_count": int((df["label"] == 0).sum()),
            "adhd_count": int((df["label"] == 1).sum())
        })

fold_results = pd.DataFrame(results)

fold_results.to_csv(
    OUT / "foldwise_attention_effects.csv",
    index=False
)

# Summarize effect direction and magnitude across folds
summary = fold_results.groupby("roi_index").agg(
    mean_effect=("adhd_effect", "mean"),
    std_effect=("adhd_effect", "std"),
    positive_folds=("adhd_effect", lambda x: int((x > 0).sum())),
    negative_folds=("adhd_effect", lambda x: int((x < 0).sum())),
    mean_p_value=("p_value", "mean")
).reset_index()

summary["direction_consistency"] = summary.apply(
    lambda r: (
        "ADHD higher" if r["positive_folds"] == 5
        else "HC higher" if r["negative_folds"] == 5
        else "Mixed directions"
    ),
    axis=1
)

summary.to_csv(
    OUT / "foldwise_attention_stability_summary.csv",
    index=False
)

print("\nFOLD-WISE EFFECTS")
print(fold_results.to_string(index=False))

print("\nSTABILITY SUMMARY")
print(summary.to_string(index=False))

print("\nFiles saved in:", OUT)
