
import pandas as pd
from pathlib import Path

configs = {
    "@30": "results_clean/preds/gt_full",
    "@50": "results_density/preds/gt_full@50"
}

for density, folder in configs.items():
    print(f"\n{'='*65}")
    print(f"DENSITY: {density}")
    print(f"{'='*65}")

    for fold in range(5):
        df = pd.read_csv(Path(folder) / f"fold{fold}.csv")

        summary = df.groupby("site").agg(
            subjects=("y_true", "size"),
            HC=("y_true", lambda x: (x == 0).sum()),
            ADHD=("y_true", lambda x: (x == 1).sum())
        )

        print(f"\nFOLD {fold}")
        print(summary.to_string())
