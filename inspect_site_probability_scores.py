
import pandas as pd
import glob

files = sorted(
    glob.glob("results_clean/preds/gt_full/fold*.csv")
)

df = pd.concat(
    [pd.read_csv(f) for f in files],
    ignore_index=True
)

print("\nADHD PROBABILITY DISTRIBUTION BY SITE")
print("=" * 90)

for site, group in df.groupby("site"):

    hc = group[group["y_true"] == 0]["y_prob"]
    adhd = group[group["y_true"] == 1]["y_prob"]

    print(f"\nSITE: {site}")
    print("Healthy Control count:", len(hc))
    print("ADHD count:", len(adhd))

    print("HC mean ADHD probability:", round(hc.mean(), 4))
    print("ADHD mean ADHD probability:", round(adhd.mean(), 4))

    print("HC median:", round(hc.median(), 4))
    print("ADHD median:", round(adhd.median(), 4))

    print(
        "ADHD minus HC probability:",
        round(adhd.mean() - hc.mean(), 4)
    )

print("\nProbability analysis completed.")
print("Original model results were not modified.")
