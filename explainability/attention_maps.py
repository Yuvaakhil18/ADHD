"""STEP 7 - Interpretability from the Graph Transformer's attention.

Run:  python -m explainability.attention_maps --experiment gt_full [--region_names data/timeseries/region_names.csv]

Reads results/attn/<experiment>_fold*.npz (made by run_cv) and writes
  results/interpretability/<exp>_region_importance.csv   (mean attention per region, ADHD vs HC, difference)
  results/interpretability/<exp>_top_connections.csv     (region pairs with the largest ADHD-HC attention difference)
  results/figures/<exp>_top_regions.png, <exp>_attention_difference.png

IMPORTANT: attention shows what the model looked at. It does NOT prove causality and is NOT a clinical biomarker.
Every claim must be described as a hypothesis, compared with published literature, and validated independently.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DISCLAIMER = "Attention is not causality and not a clinical biomarker."


def aggregate(attn_dir, experiment):
    files = sorted(Path(attn_dir).glob(f"{experiment}_fold*.npz"))
    if not files:
        raise FileNotFoundError(f"no attention files for '{experiment}' in {attn_dir}")
    cls_hc, cls_adhd, nn_hc, nn_adhd = [], [], [], []
    for f in files:
        z = np.load(f)
        y = z["y"]
        cls_hc.append(z["cls_attn"][y == 0])
        cls_adhd.append(z["cls_attn"][y == 1])
        nn_hc.append(z["nn_attn_hc"])
        nn_adhd.append(z["nn_attn_adhd"])
    return (np.concatenate(cls_hc), np.concatenate(cls_adhd), np.mean(nn_hc, 0), np.mean(nn_adhd, 0), len(files))


def run(results_dir, experiment, region_names=None, top_k=15):
    results_dir = Path(results_dir)
    out_i = results_dir / "interpretability"
    out_f = results_dir / "figures"
    out_i.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    cls_hc, cls_adhd, nn_hc, nn_adhd, n_files = aggregate(results_dir / "attn", experiment)
    n = cls_hc.shape[1]
    names = list(pd.read_csv(region_names, header=None)[0]) if region_names else [f"R{i}" for i in range(n)]
    names = (names + [f"R{i}" for i in range(len(names), n)])[:n]

    df = pd.DataFrame({"region": names, "attn_HC": cls_hc.mean(0), "attn_ADHD": cls_adhd.mean(0)})
    df["diff_ADHD_minus_HC"] = df["attn_ADHD"] - df["attn_HC"]
    df["overall"] = (cls_hc.sum(0) + cls_adhd.sum(0)) / (len(cls_hc) + len(cls_adhd))
    df.sort_values("overall", ascending=False).to_csv(out_i / f"{experiment}_region_importance.csv", index=False)

    diff = nn_adhd - nn_hc
    iu = np.triu_indices(n, 1)
    sym = (diff + diff.T) / 2
    order = np.argsort(-np.abs(sym[iu]))[:top_k * 2]
    pd.DataFrame({"region_a": [names[iu[0][i]] for i in order], "region_b": [names[iu[1][i]] for i in order],
                  "attn_diff_ADHD_minus_HC": sym[iu][order]}).to_csv(out_i / f"{experiment}_top_connections.csv",
                                                                       index=False)
    top = df.sort_values("overall", ascending=False).head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top["region"], top["overall"], color="#1B7F79")
    ax.set_xlabel("mean attention from classification token")
    ax.set_title(f"Top {top_k} regions by attention ({experiment})\n{DISCLAIMER}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_f / f"{experiment}_top_regions.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    v = np.abs(sym).max() or 1
    im = ax.imshow(sym, cmap="coolwarm", vmin=-v, vmax=v)
    ax.set_title(f"Region-to-region attention: ADHD minus HC\n{DISCLAIMER}", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_f / f"{experiment}_attention_difference.png", dpi=200)
    plt.close(fig)
    print(f"Wrote interpretability files for {experiment} from {n_files} folds. {DISCLAIMER}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--experiment", default="gt_full")
    ap.add_argument("--region_names", default=None)
    ap.add_argument("--top_k", type=int, default=15)
    a = ap.parse_args()
    run(a.results_dir, a.experiment, a.region_names, a.top_k)
