
from pathlib import Path
import numpy as np
import pandas as pd

subjects_file = Path("data/subjects.csv")
timeseries_dir = Path("data/timeseries")

df = pd.read_csv(subjects_file, dtype={"subject_id": str})
df["subject_id"] = df["subject_id"].str.strip()

# Ensure the inclusion and exclusion columns exist.
df["included"] = False
df["exclusion_reason"] = ""

for i, row in df.iterrows():
    subject_id = row["subject_id"]
    file_path = timeseries_dir / f"{subject_id}.npy"

    if not file_path.exists():
        df.at[i, "exclusion_reason"] = "missing_timeseries"
        continue

    try:
        data = np.load(file_path, allow_pickle=False)

        if data.ndim != 2 or data.shape[1] != 116:
            df.at[i, "exclusion_reason"] = "invalid_shape"
        elif data.shape[0] < 100:
            df.at[i, "exclusion_reason"] = "too_few_timepoints"
        elif not np.isfinite(data).all():
            df.at[i, "exclusion_reason"] = "non_finite_values"
        else:
            df.at[i, "included"] = True

    except Exception as exc:
        df.at[i, "exclusion_reason"] = "load_error"

df.to_csv(subjects_file, index=False)

excluded = df.loc[~df["included"]]
df.loc[~df["included"]].to_csv(
    "data/exclusion_log.csv", index=False
)

print("\nQC SUMMARY")
print("Total subjects in manifest:", len(df))
print("Included after QC:", int(df["included"].sum()))
print("Excluded after QC:", len(excluded))
print("\nExclusion reasons:")
print(excluded["exclusion_reason"].value_counts().to_string())
print("\nIncluded subjects by label:")
print(df.loc[df["included"]].groupby("label").size().to_string())
print("\nIncluded subjects by site and label:")
print(pd.crosstab(
    df.loc[df["included"], "site"],
    df.loc[df["included"], "label"]
).to_string())
print("\nUpdated:", subjects_file)
print("Exclusion log: data/exclusion_log.csv")
