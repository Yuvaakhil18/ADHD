import pandas as pd
from pathlib import Path

pred = pd.read_csv(
    "results_clean/FINAL_PROJECT_RESULTS/gt_full_oof_evaluation.csv"
)
subjects = pd.read_csv("data/subjects.csv")

print("Subject file columns:", subjects.columns.tolist())

# Normalise participant IDs and site names
for df in [pred, subjects]:
    df["subject_id"] = (
        df["subject_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    )
    df["site"] = df["site"].astype(str).str.lower().str.strip()

# Compare predictions with the original subject table
check = pred.merge(
    subjects[["subject_id", "site", "label"]],
    on=["subject_id", "site"],
    how="left",
    indicator=True
)

print("\nPARTICIPANT ALIGNMENT")
print("Total predictions:", len(pred))
print("Matched subjects:", (check["_merge"] == "both").sum())
print("Unmatched subjects:", (check["_merge"] == "left_only").sum())

matched = check[check["_merge"] == "both"]
print("Label disagreements:", (matched["y_true"] != matched["label"]).sum())

print("\nPROBABILITY DISTRIBUTION")

bins = [0, 0.20, 0.40, 0.50, 0.60, 0.80, 1.000001]
labels = ["0–0.20", "0.20–0.40", "0.40–0.50",
          "0.50–0.60", "0.60–0.80", "0.80–1.00"]

pred["score_range"] = pd.cut(
    pred["y_prob"], bins=bins, labels=labels,
    include_lowest=True, right=False
)

for site in ["kki", "nyu"]:
    print(f"\n{site.upper()}")
    subset = pred[pred["site"].str.lower() == site]

    table = pd.crosstab(
        subset["y_true"],
        subset["score_range"]
    )
    table.index = ["Healthy Control" if i == 0 else "ADHD"
                   for i in table.index]
    print(table.to_string())

print("\nVerification complete.")