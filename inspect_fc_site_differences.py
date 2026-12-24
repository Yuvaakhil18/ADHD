
import numpy as np
import pandas as pd
from pathlib import Path

# Load the verified FC dataset
data = np.load("data/fc_dataset.npz", allow_pickle=True)

fc = data["fc"]
labels = data["y"].astype(int)
sites = data["site"].astype(str)
subject_ids = data["subject_id"].astype(str)

# Extract unique edges, excluding the diagonal
n_regions = fc.shape[1]
i, j = np.triu_indices(n_regions, k=1)

records = []

for idx in range(len(fc)):
    values = fc[idx, i, j]

    records.append({
        "subject_id": subject_ids[idx],
        "site": sites[idx].lower(),
        "diagnosis": "ADHD" if labels[idx] == 1 else "HC",
        "mean_signed_fc": float(values.mean()),
        "mean_absolute_fc": float(np.abs(values).mean()),
        "fc_std": float(values.std()),
        "positive_edge_fraction": float((values > 0).mean()),
        "negative_edge_fraction": float((values < 0).mean())
    })

df = pd.DataFrame(records)

# Summarize separately by site and diagnosis
summary = df.groupby(
    ["site", "diagnosis"]
).agg(
    participants=("subject_id", "count"),
    mean_signed_fc=("mean_signed_fc", "mean"),
    mean_absolute_fc=("mean_absolute_fc", "mean"),
    fc_std=("fc_std", "mean"),
    positive_edge_fraction=("positive_edge_fraction", "mean"),
    negative_edge_fraction=("negative_edge_fraction", "mean")
).reset_index()

output = Path("results_clean/diagnostics")
output.mkdir(parents=True, exist_ok=True)

summary.to_csv(
    output / "fc_site_differences.csv",
    index=False
)

print("\nFUNCTIONAL CONNECTIVITY SUMMARY BY SITE AND DIAGNOSIS")
print("=" * 100)
print(summary.round(4).to_string(index=False))

print("\nTotal participants:", len(df))
print("Unique participants:", df["subject_id"].nunique())
print("Brain regions:", n_regions)
print("Unique FC edges:", len(i))

print("\nSaved to:", output / "fc_site_differences.csv")
print("Original dataset and model results were not modified.")
