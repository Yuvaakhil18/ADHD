
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import mannwhitneyu
from nilearn.datasets import fetch_atlas_aal


# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ATTENTION_DIR = BASE_DIR / "results_clean" / "attn"
OUTPUT_DIR = BASE_DIR / "results_clean" / "attention_plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_ROIS = 116
ALPHA = 0.05


# --------------------------------------------------
# 2. Load AAL brain-region labels
# --------------------------------------------------

print("Loading AAL SPM12 atlas...")

atlas = fetch_atlas_aal(version="SPM12")

roi_labels = list(atlas.labels[1:])
roi_indices = list(atlas.indices[1:])

if len(roi_labels) != N_ROIS:
    raise ValueError("Expected 116 AAL brain regions.")


# --------------------------------------------------
# 3. Collect participant-level CLS attention
# --------------------------------------------------

hc_values = []
adhd_values = []

for fold in range(5):

    file_path = ATTENTION_DIR / f"gt_full_fold{fold}.npz"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    data = np.load(file_path)

    y = data["y"]
    cls_attn = data["cls_attn"]

    if cls_attn.shape != (len(y), N_ROIS):
        raise ValueError(
            f"Unexpected CLS attention shape in fold {fold}"
        )

    if not np.isfinite(cls_attn).all():
        raise ValueError(
            f"Non-finite attention values in fold {fold}"
        )

    hc_values.append(cls_attn[y == 0])
    adhd_values.append(cls_attn[y == 1])

    print(
        f"Fold {fold}: "
        f"HC={np.sum(y == 0)}, "
        f"ADHD={np.sum(y == 1)}"
    )


hc_values = np.concatenate(hc_values, axis=0)
adhd_values = np.concatenate(adhd_values, axis=0)

print("\nTotal HC participants:", len(hc_values))
print("Total ADHD participants:", len(adhd_values))


# --------------------------------------------------
# 4. Mann-Whitney U test for each ROI
# --------------------------------------------------

records = []

for i in range(N_ROIS):

    hc = hc_values[:, i]
    adhd = adhd_values[:, i]

    # Compare ADHD against HC.
    test = mannwhitneyu(
        adhd,
        hc,
        alternative="two-sided",
        method="asymptotic"
    )

    # Rank-biserial correlation:
    # Positive = higher attention in ADHD.
    # Negative = higher attention in HC.
    n_adhd = len(adhd)
    n_hc = len(hc)

    effect_size = (
        (2 * test.statistic) / (n_adhd * n_hc)
    ) - 1

    records.append({
        "ROI_Number": i + 1,
        "AAL_ID": roi_indices[i],
        "Brain_Region": roi_labels[i],
        "HC_Mean": np.mean(hc),
        "ADHD_Mean": np.mean(adhd),
        "ADHD_minus_HC": np.mean(adhd) - np.mean(hc),
        "Mann_Whitney_U": test.statistic,
        "P_Value": test.pvalue,
        "Rank_Biserial_Correlation": effect_size
    })


results = pd.DataFrame(records)


# --------------------------------------------------
# 5. Benjamini-Hochberg FDR correction
# --------------------------------------------------

p_values = results["P_Value"].to_numpy()

order = np.argsort(p_values)
sorted_p = p_values[order]

m = len(sorted_p)

adjusted_sorted = sorted_p * m / np.arange(1, m + 1)

# Enforce monotonicity from largest rank backwards.
adjusted_sorted = np.minimum.accumulate(
    adjusted_sorted[::-1]
)[::-1]

adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

adjusted_p = np.empty(m)
adjusted_p[order] = adjusted_sorted

results["FDR_Adjusted_P"] = adjusted_p

results["Significant_FDR_0.05"] = (
    results["FDR_Adjusted_P"] < ALPHA
)


# --------------------------------------------------
# 6. Sort and save results
# --------------------------------------------------

results = results.sort_values(
    "FDR_Adjusted_P"
).reset_index(drop=True)

csv_path = OUTPUT_DIR / "cls_attention_statistical_tests.csv"

results.to_csv(csv_path, index=False)


# --------------------------------------------------
# 7. Print summary
# --------------------------------------------------

significant = results[
    results["Significant_FDR_0.05"]
]

print("\n==========================================")
print("STATISTICAL TEST RESULTS")
print("==========================================")

print("Regions tested:", len(results))
print("Significant regions after FDR:", len(significant))

print("\nTop 15 regions by unadjusted p-value:")

print(
    results.sort_values("P_Value").head(15)[
        [
            "Brain_Region",
            "HC_Mean",
            "ADHD_Mean",
            "ADHD_minus_HC",
            "P_Value",
            "FDR_Adjusted_P",
            "Rank_Biserial_Correlation"
        ]
    ].to_string(index=False)
)

if len(significant) > 0:
    print("\nRegions significant after FDR correction:")
    print(
        significant[
            [
                "Brain_Region",
                "ADHD_minus_HC",
                "P_Value",
                "FDR_Adjusted_P",
                "Rank_Biserial_Correlation"
            ]
        ].to_string(index=False)
    )
else:
    print(
        "\nNo regions reached FDR-adjusted significance "
        "at the 0.05 level."
    )


# --------------------------------------------------
# 8. Plot the 20 smallest unadjusted p-values
# --------------------------------------------------

top20 = results.nsmallest(20, "P_Value").copy()

top20 = top20.sort_values("ADHD_minus_HC")

plt.figure(figsize=(12, 9))

sns.barplot(
    data=top20,
    x="ADHD_minus_HC",
    y="Brain_Region"
)

plt.axvline(0, linestyle="--", linewidth=1)

plt.title(
    "Top 20 Regions by Unadjusted Statistical Evidence"
)
plt.xlabel("ADHD Mean CLS Attention - HC Mean CLS Attention")
plt.ylabel("AAL Brain Region")

plt.tight_layout()

plot_path = OUTPUT_DIR / "cls_attention_statistical_top20.png"

plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()


# --------------------------------------------------
# 9. Completion
# --------------------------------------------------

print("\n==========================================")
print("STATISTICAL ANALYSIS COMPLETED")
print("==========================================")

print("CSV:", csv_path)
print("Plot:", plot_path)
