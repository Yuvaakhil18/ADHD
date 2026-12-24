
import pandas as pd
from pathlib import Path

configs = {
    "@10": "results_density/preds/gt_full@10",
    "@20": "results_density/preds/gt_full@20",
    "@30": "results_clean/preds/gt_full",
    "@50": "results_density/preds/gt_full@50"
}

rows = []

for density, folder in configs.items():
    path = Path(folder)
    files = sorted(path.glob("fold*.csv"))

    if len(files) != 5:
        print(f"WARNING: {density} has {len(files)} prediction files")

    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["pred"] = (d["y_prob"] >= 0.5).astype(int)

    for site, g in d.groupby("site"):
        tp = ((g.y_true == 1) & (g.pred == 1)).sum()
        fn = ((g.y_true == 1) & (g.pred == 0)).sum()
        tn = ((g.y_true == 0) & (g.pred == 0)).sum()
        fp = ((g.y_true == 0) & (g.pred == 1)).sum()

        rows.append({
            "density": density,
            "site": site,
            "n": len(g),
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "accuracy": (tp + tn) / len(g)
        })

result = pd.DataFrame(rows)

print("\nSITE-WISE DENSITY COMPARISON")
print(result.round(3).to_string(index=False))

print("\nMEAN ACCURACY BY DENSITY")
print(result.groupby("density")["accuracy"].mean().round(3))
