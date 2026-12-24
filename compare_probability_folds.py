
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

configs = {
    "@30": "results_clean/preds/gt_full",
    "@50": "results_density/preds/gt_full@50"
}

rows = []

for density, folder in configs.items():
    for fold in range(5):
        df = pd.read_csv(Path(folder) / f"fold{fold}.csv")

        hc_mean = df.loc[df.y_true == 0, "y_prob"].mean()
        adhd_mean = df.loc[df.y_true == 1, "y_prob"].mean()

        rows.append({
            "density": density,
            "fold": fold,
            "HC_mean": hc_mean,
            "ADHD_mean": adhd_mean,
            "mean_gap": adhd_mean - hc_mean,
            "ROC_AUC": roc_auc_score(df.y_true, df.y_prob)
        })

result = pd.DataFrame(rows)

print("\nCLASS PROBABILITY SEPARATION")
print(result.round(3).to_string(index=False))
