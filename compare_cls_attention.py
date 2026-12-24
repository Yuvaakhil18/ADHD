
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from nilearn.datasets import fetch_atlas_aal


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ATTENTION_DIR = BASE_DIR / "results_clean" / "attn"
OUTPUT_DIR = BASE_DIR / "results_clean" / "attention_plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_ROIS = 116


# --------------------------------------------------
# 2. Load AAL SPM12 region names
# --------------------------------------------------

print("Loading AAL SPM12 atlas...")

atlas = fetch_atlas_aal(version="SPM12")
roi_labels = list(atlas.labels[1:])
roi_indices = list(atlas.indices[1:])

if len(roi_labels) != N_ROIS:
    raise ValueError("AAL atlas does not contain 116 brain regions.")


# --------------------------------------------------
# 3. Collect CLS attention from all five folds
# --------------------------------------------------

hc_attention = []
adhd_attention = []

for fold in range(5):

    file_path = ATTENTION_DIR / f"gt_full_fold{fold}.npz"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing attention file: {file_path}")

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

    hc_attention.append(cls_attn[y == 0])
    adhd_attention.append(cls_attn[y == 1])

    print(
        f"Fold {fold} loaded: "
        f"HC={np.sum(y == 0)}, ADHD={np.sum(y == 1)}"
    )


# Combine subject-level attention values.
hc_attention = np.concatenate(hc_attention, axis=0)
adhd_attention = np.concatenate(adhd_attention, axis=0)

print("\nTotal HC subjects:", len(hc_attention))
print("Total ADHD subjects:", len(adhd_attention))


# --------------------------------------------------
# 4. Calculate mean attention and differences
# --------------------------------------------------

hc_mean = np.mean(hc_attention, axis=0)
adhd_mean = np.mean(adhd_attention, axis=0)

difference = adhd_mean - hc_mean

results = pd.DataFrame({
    "ROI_Number": np.arange(1, N_ROIS + 1),
    "AAL_ID": roi_indices,
    "Brain_Region": roi_labels,
    "HC_Mean_CLS_Attention": hc_mean,
    "ADHD_Mean_CLS_Attention": adhd_mean,
    "ADHD_minus_HC": difference,
    "Absolute_Difference": np.abs(difference)
})


# --------------------------------------------------
# 5. Sort and save all 116 regions
# --------------------------------------------------

results = results.sort_values(
    by="ADHD_minus_HC",
    ascending=False
)

csv_path = OUTPUT_DIR / "all_116_cls_attention_differences.csv"

results.to_csv(csv_path, index=False)

print("\nSaved all 116 region comparisons:")
print(csv_path)


# --------------------------------------------------
# 6. Select 15 largest positive and negative differences
# --------------------------------------------------

top_adhd = results.nlargest(15, "ADHD_minus_HC")

top_hc = results.nsmallest(15, "ADHD_minus_HC")

top_30 = pd.concat([top_adhd, top_hc])

print("\n15 regions with greater attention in ADHD:")
print(
    top_adhd[
        ["Brain_Region", "HC_Mean_CLS_Attention",
         "ADHD_Mean_CLS_Attention", "ADHD_minus_HC"]
    ].to_string(index=False)
)

print("\n15 regions with greater attention in Healthy Controls:")
print(
    top_hc[
        ["Brain_Region", "HC_Mean_CLS_Attention",
         "ADHD_Mean_CLS_Attention", "ADHD_minus_HC"]
    ].to_string(index=False)
)


# --------------------------------------------------
# 7. Plot the 30 largest group differences
# --------------------------------------------------

plot_data = top_30.sort_values("ADHD_minus_HC")

plt.figure(figsize=(12, 10))

sns.barplot(
    data=plot_data,
    x="ADHD_minus_HC",
    y="Brain_Region"
)

plt.axvline(0, linestyle="--", linewidth=1)

plt.title("Top 15 Positive and Negative CLS Attention Differences")
plt.xlabel("ADHD Mean Attention - HC Mean Attention")
plt.ylabel("AAL Brain Region")

plt.tight_layout()

plot_path = OUTPUT_DIR / "cls_attention_group_differences.png"

plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()


# --------------------------------------------------
# 8. Save the top 30 comparison table
# --------------------------------------------------

top_30_path = OUTPUT_DIR / "top30_cls_attention_differences.csv"

top_30.to_csv(top_30_path, index=False)


# --------------------------------------------------
# 9. Completion
# --------------------------------------------------

print("\n==========================================")
print("CLS ATTENTION GROUP COMPARISON COMPLETED")
print("==========================================")

print("All 116 regions:", csv_path)
print("Top 30 regions:", top_30_path)
print("Difference chart:", plot_path)
