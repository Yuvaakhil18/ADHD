
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from nilearn.datasets import fetch_atlas_aal


# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

ATTENTION_DIR = BASE_DIR / "results_clean" / "attn"
OUTPUT_DIR = BASE_DIR / "results_clean" / "attention_plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT = "gt_full"
N_ROIS = 116
TOP_N = 15


# --------------------------------------------------
# 2. Load and verify AAL SPM12 ROI labels
# --------------------------------------------------

print("Loading AAL SPM12 atlas...")

atlas = fetch_atlas_aal(version="SPM12")

roi_labels = list(atlas.labels[1:])
atlas_indices = list(atlas.indices[1:])

if len(roi_labels) != N_ROIS:
    raise ValueError(
        f"Expected {N_ROIS} ROI labels, found {len(roi_labels)}"
    )

print("Number of brain regions:", len(roi_labels))


# --------------------------------------------------
# 3. Load attention files from all five folds
# --------------------------------------------------

hc_attention_sum = np.zeros((N_ROIS, N_ROIS))
adhd_attention_sum = np.zeros((N_ROIS, N_ROIS))

hc_attention_count = 0
adhd_attention_count = 0

hc_cls_values = []
adhd_cls_values = []

loaded_folds = 0

for fold in range(5):

    file_path = ATTENTION_DIR / f"{EXPERIMENT}_fold{fold}.npz"

    if not file_path.exists():
        print("Missing file:", file_path)
        continue

    data = np.load(file_path)

    required_keys = [
        "y",
        "cls_attn",
        "nn_attn_hc",
        "nn_attn_adhd"
    ]

    missing = [key for key in required_keys if key not in data.files]

    if missing:
        raise ValueError(f"{file_path.name} is missing keys: {missing}")

    y = data["y"]
    cls_attn = data["cls_attn"]

    hc_matrix = data["nn_attn_hc"]
    adhd_matrix = data["nn_attn_adhd"]

    if cls_attn.shape != (len(y), N_ROIS):
        raise ValueError(
            f"Unexpected CLS attention shape in {file_path.name}: "
            f"{cls_attn.shape}"
        )

    if hc_matrix.shape != (N_ROIS, N_ROIS):
        raise ValueError("Unexpected HC attention matrix shape")

    if adhd_matrix.shape != (N_ROIS, N_ROIS):
        raise ValueError("Unexpected ADHD attention matrix shape")

    # Count subjects in this fold by class.
    hc_count = int(np.sum(y == 0))
    adhd_count = int(np.sum(y == 1))

    # Weight fold-level group matrices by the number
    # of subjects in each class in that fold.
    hc_attention_sum += hc_matrix * hc_count
    adhd_attention_sum += adhd_matrix * adhd_count

    hc_attention_count += hc_count
    adhd_attention_count += adhd_count

    # Collect subject-level CLS attention.
    if hc_count > 0:
        hc_cls_values.append(cls_attn[y == 0])

    if adhd_count > 0:
        adhd_cls_values.append(cls_attn[y == 1])

    loaded_folds += 1

    print(
        f"Loaded fold {fold}: "
        f"HC={hc_count}, ADHD={adhd_count}"
    )

if loaded_folds == 0:
    raise RuntimeError("No attention files were loaded.")

if hc_attention_count == 0 or adhd_attention_count == 0:
    raise RuntimeError("One of the classes has no attention observations.")


# --------------------------------------------------
# 4. Calculate class-wise attention averages
# --------------------------------------------------

hc_attention = hc_attention_sum / hc_attention_count
adhd_attention = adhd_attention_sum / adhd_attention_count

attention_difference = adhd_attention - hc_attention

hc_cls = np.concatenate(hc_cls_values, axis=0)
adhd_cls = np.concatenate(adhd_cls_values, axis=0)

hc_cls_mean = hc_cls.mean(axis=0)
adhd_cls_mean = adhd_cls.mean(axis=0)

print("\nAttention aggregation completed.")
print("Loaded folds:", loaded_folds)
print("HC subjects:", hc_attention_count)
print("ADHD subjects:", adhd_attention_count)


# --------------------------------------------------
# 5. Save numerical attention results
# --------------------------------------------------

np.savez_compressed(
    OUTPUT_DIR / "attention_summary.npz",
    hc_attention=hc_attention,
    adhd_attention=adhd_attention,
    attention_difference=attention_difference,
    hc_cls_mean=hc_cls_mean,
    adhd_cls_mean=adhd_cls_mean,
    roi_labels=np.array(roi_labels),
    roi_indices=np.array(atlas_indices)
)

print("Saved numerical attention summary.")


# --------------------------------------------------
# 6. Plot HC attention heatmap
# --------------------------------------------------

plt.figure(figsize=(16, 13))

sns.heatmap(
    hc_attention,
    cmap="viridis",
    xticklabels=roi_labels,
    yticklabels=roi_labels
)

plt.title("Healthy Control - Brain Attention Heatmap")
plt.xlabel("Brain Regions")
plt.ylabel("Brain Regions")
plt.xticks(rotation=90, fontsize=5)
plt.yticks(rotation=0, fontsize=5)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_hc_attention_heatmap.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 7. Plot ADHD attention heatmap
# --------------------------------------------------

plt.figure(figsize=(16, 13))

sns.heatmap(
    adhd_attention,
    cmap="viridis",
    xticklabels=roi_labels,
    yticklabels=roi_labels
)

plt.title("ADHD - Brain Attention Heatmap")
plt.xlabel("Brain Regions")
plt.ylabel("Brain Regions")
plt.xticks(rotation=90, fontsize=5)
plt.yticks(rotation=0, fontsize=5)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_adhd_attention_heatmap.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 8. Plot ADHD - HC attention difference
# --------------------------------------------------

max_difference = np.max(np.abs(attention_difference))

if max_difference == 0:
    max_difference = 1e-8

plt.figure(figsize=(16, 13))

sns.heatmap(
    attention_difference,
    cmap="coolwarm",
    center=0,
    vmin=-max_difference,
    vmax=max_difference,
    xticklabels=roi_labels,
    yticklabels=roi_labels
)

plt.title("Attention Difference: ADHD - Healthy Control")
plt.xlabel("Brain Regions")
plt.ylabel("Brain Regions")
plt.xticks(rotation=90, fontsize=5)
plt.yticks(rotation=0, fontsize=5)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_attention_difference.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. Top 15 HC brain regions by CLS attention
# --------------------------------------------------

def plot_top_regions(values, title, filename):

    top_indices = np.argsort(values)[-TOP_N:][::-1]

    top_labels = [roi_labels[i] for i in top_indices]
    top_values = values[top_indices]

    table = pd.DataFrame({
        "Brain Region": top_labels,
        "Mean CLS Attention": top_values
    })

    table.to_csv(
        OUTPUT_DIR / filename.replace(".png", ".csv"),
        index=False
    )

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=table,
        x="Mean CLS Attention",
        y="Brain Region"
    )

    plt.title(title)
    plt.xlabel("Mean CLS Attention")
    plt.ylabel("Brain Region")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.close()

    print("\n" + title)
    print(table.to_string(index=False))


plot_top_regions(
    hc_cls_mean,
    "Top 15 Brain Regions - Healthy Control",
    "04_top15_hc_regions.png"
)


# --------------------------------------------------
# 10. Top 15 ADHD brain regions by CLS attention
# --------------------------------------------------

plot_top_regions(
    adhd_cls_mean,
    "Top 15 Brain Regions - ADHD",
    "05_top15_adhd_regions.png"
)


# --------------------------------------------------
# 11. Completion
# --------------------------------------------------

print("\n======================================")
print("ATTENTION VISUALIZATION COMPLETED")
print("======================================")
print("Output folder:", OUTPUT_DIR)
print("Generated five attention visualizations.")
