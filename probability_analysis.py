
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load existing out-of-fold predictions
source = Path(
    "results_clean/FINAL_PROJECT_RESULTS/gt_full_oof_evaluation.csv"
)

df = pd.read_csv(source)

# Check data
required = {"subject_id", "site", "y_true", "y_prob"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

if df["subject_id"].astype(str).duplicated().any():
    raise ValueError("Duplicate participant IDs found.")

if df[["site", "y_true", "y_prob"]].isna().any().any():
    raise ValueError("Missing values found.")

if not df["y_prob"].between(0, 1).all():
    raise ValueError("Invalid prediction probabilities.")

# Analyse the two sites of interest
sites = ["kki", "nyu"]
output = Path("results_clean/FINAL_PROJECT_RESULTS")
output.mkdir(parents=True, exist_ok=True)

summary = []

for site in sites:
    group = df[df["site"].str.lower() == site].copy()

    print(f"\n{'=' * 50}")
    print(f"SITE: {site.upper()}")
    print(f"Participants: {len(group)}")

    for label, name in [(0, "Healthy Control"), (1, "ADHD")]:
        scores = group.loc[group["y_true"] == label, "y_prob"]

        if len(scores) == 0:
            continue

        predicted = (scores >= 0.5).astype(int)
        correct = (predicted == label).sum()

        print(f"\n{name}")
        print("Participants:", len(scores))
        print("Correct classifications:", correct)
        print("Mean ADHD probability:", round(scores.mean(), 3))
        print("Median ADHD probability:", round(scores.median(), 3))
        print("Standard deviation:", round(scores.std(), 3))

        if label == 1:
            print("False negatives:", int((scores < 0.5).sum()))
            print("Scores below 0.20:", int((scores < 0.20).sum()))
            print("Scores from 0.40 to below 0.50:",
                  int(((scores >= 0.40) & (scores < 0.50)).sum()))
        else:
            print("False positives:", int((scores >= 0.5).sum()))

        summary.append({
            "site": site,
            "actual_class": name,
            "participants": len(scores),
            "mean_probability": scores.mean(),
            "median_probability": scores.median(),
            "std_probability": scores.std(),
            "correct_predictions": int(correct)
        })

    # Plot probability distributions by actual diagnosis
    fig, ax = plt.subplots(figsize=(8, 5))

    for label, name in [(0, "Healthy Control"), (1, "ADHD")]:
        scores = group.loc[group["y_true"] == label, "y_prob"]
        ax.hist(
            scores,
            bins=np.linspace(0, 1, 21),
            alpha=0.55,
            label=name
        )

    ax.axvline(
        0.5,
        linestyle="--",
        linewidth=1.5,
        label="Classification threshold (0.5)"
    )

    ax.set_title(f"ADHD Probability Distribution - {site.upper()}")
    ax.set_xlabel("Predicted probability of ADHD")
    ax.set_ylabel("Number of participants")
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        output / f"{site}_probability_distribution.png",
        dpi=300
    )
    plt.close(fig)

# Save summary
summary_df = pd.DataFrame(summary)
summary_df.to_csv(
    output / "kki_nyu_probability_summary.csv",
    index=False
)

print("\nAnalysis completed.")
print("Saved summary:", output / "kki_nyu_probability_summary.csv")
print("Saved graphs: KKI and NYU probability distributions")
