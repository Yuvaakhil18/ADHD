"""STEP 8 - Figures for the report. Run:  python -m visualizations.plots --config configs/config.yaml

Makes (whatever the available results allow):
 fig02 dataset distribution | fig04 example FC | fig05/06 group-mean FC (all subjects, DESCRIPTIVE only)
 fig09/10 loss and accuracy curves | fig11 confusion matrix | fig12 ROC | fig13 PR | fig14 t-SNE embeddings
 fig17 ablation bars | fig18 baseline bars
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from evaluation.metrics import compute_metrics
from utils import ensure_dir, load_config

BASELINES = ["logreg", "svm", "mlp", "gcn", "gat", "gt_nopre", "gt_full"]
ABLATIONS = ["gt_full", "gt_nopre", "gt_noedge", "gt_nocls", "gt_edgeonly", "gcn"]


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def dataset_distribution(npz, out):
    d = np.load(npz, allow_pickle=True)
    df = pd.DataFrame({"site": d["site"], "label": np.where(d["y"] == 1, "ADHD", "HC")})
    ct = pd.crosstab(df["site"], df["label"])
    ax = ct.plot(kind="bar", color=["#D9534F", "#1B7F79"], figsize=(6, 4))
    ax.set_ylabel("subjects")
    ax.set_title("Subjects per site and label (after QC)")
    _save(ax.figure, out / "fig02_dataset_distribution.png")


def fc_figures(npz, out):
    d = np.load(npz, allow_pickle=True)
    fc, y = d["fc"], d["y"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(fc[0], cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title("Example FC matrix (one subject)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, out / "fig04_example_fc.png")
    m1, m0 = fc[y == 1].mean(0), fc[y == 0].mean(0)
    for name, m, fname in (("ADHD mean FC", m1, "fig05_adhd_fc.png"), ("HC mean FC", m0, "fig06_hc_fc.png"),
                           ("ADHD - HC (descriptive)", m1 - m0, "fig06b_fc_difference.png")):
        fig, ax = plt.subplots(figsize=(4.5, 4))
        v = 1 if "-" not in name else max(np.abs(m).max(), 1e-3)
        im = ax.imshow(m, cmap="coolwarm", vmin=-v, vmax=v)
        ax.set_title(name)
        fig.colorbar(im, ax=ax, fraction=0.046)
        _save(fig, out / fname)


def load_preds(preds_dir, exp):
    fs = sorted((Path(preds_dir) / exp).glob("fold*.csv"))
    return [pd.read_csv(f) for f in fs]


def curves(preds_dir, exps, out):
    fig_roc, ax_roc = plt.subplots(figsize=(5, 4.5))
    fig_pr, ax_pr = plt.subplots(figsize=(5, 4.5))
    for exp in exps:
        folds = load_preds(preds_dir, exp)
        if not folds:
            continue
        d = pd.concat(folds)
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_prob"])
        p, r, _ = precision_recall_curve(d["y_true"], d["y_prob"])
        ax_roc.plot(fpr, tpr, label=exp)
        ax_pr.plot(r, p, label=exp)
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (pooled test folds)")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (pooled test folds)")
    ax_roc.legend(fontsize=7)
    ax_pr.legend(fontsize=7)
    _save(fig_roc, out / "fig12_roc.png")
    _save(fig_pr, out / "fig13_pr.png")


def confusion(preds_dir, exp, out):
    folds = load_preds(preds_dir, exp)
    if not folds:
        return
    d = pd.concat(folds)
    cm = confusion_matrix(d["y_true"], (d["y_prob"] >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.8, 3.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["HC", "ADHD"], yticklabels=["HC", "ADHD"],
           xlabel="predicted", ylabel="true", title=f"Confusion matrix ({exp}, pooled folds)")
    _save(fig, out / "fig11_confusion.png")


def bar_compare(summary_csv, exps, title, fname, out):
    per = pd.read_csv(Path(summary_csv).parent / "per_fold_metrics.csv")
    rows = [(e, per[per.experiment == e]["roc_auc"], per[per.experiment == e]["balanced_accuracy"]) for e in exps
            if (per.experiment == e).any()]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r[1].mean() for r in rows], 0.4, yerr=[r[1].std(ddof=1) if len(r[1]) > 1 else 0 for r in rows],
           label="ROC-AUC", color="#1F3A5F", capsize=3)
    ax.bar(x + 0.2, [r[2].mean() for r in rows], 0.4, yerr=[r[2].std(ddof=1) if len(r[2]) > 1 else 0 for r in rows],
           label="Balanced accuracy", color="#1B7F79", capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="gray", lw=0.7, ls="--")
    ax.set_title(title + " (mean ± SD over outer folds)")
    ax.legend(fontsize=8)
    _save(fig, out / fname)


def training_curves(preds_dir, exp, out):
    js = sorted((Path(preds_dir) / exp).glob("fold*.json"))
    if not js:
        return
    h = json.load(open(js[0])).get("history", {})
    if not h or not h.get("train_loss"):
        return
    for keys, fname, ttl in ((("train_loss", "val_loss"), "fig09_loss.png", "Loss"),
                             (("train_acc", "val_acc"), "fig10_accuracy.png", "Accuracy")):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for k in keys:
            if h.get(k):
                ax.plot(h[k], label=k)
        ax.set(xlabel="epoch", title=f"{ttl} ({exp}, fold 0; final fit)")
        ax.legend()
        _save(fig, out / fname)


def embeddings(res_dir, exp, out):
    from sklearn.manifold import TSNE
    files = sorted((Path(res_dir) / "attn").glob(f"{exp}_fold*.npz"))
    if not files:
        return
    emb = np.concatenate([np.load(f)["emb"] for f in files])
    y = np.concatenate([np.load(f)["y"] for f in files])
    if len(emb) < 10:
        return
    z = TSNE(n_components=2, perplexity=min(30, max(5, len(emb) // 4)), random_state=0).fit_transform(emb)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for c, name, col in ((0, "HC", "#1B7F79"), (1, "ADHD", "#D9534F")):
        ax.scatter(z[y == c, 0], z[y == c, 1], s=12, label=name, c=col, alpha=0.7)
    ax.set_title(f"t-SNE of graph embeddings ({exp}, test subjects)")
    ax.legend()
    _save(fig, out / "fig14_tsne.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = Path(cfg["paths"]["results_dir"])
    out = ensure_dir(res / "figures")
    if Path(cfg["paths"]["fc_npz"]).exists():
        dataset_distribution(cfg["paths"]["fc_npz"], out)
        fc_figures(cfg["paths"]["fc_npz"], out)
    preds = res / "preds"
    if preds.exists():
        exps = [p.name for p in preds.iterdir() if p.is_dir()]
        curves(preds, [e for e in BASELINES if e in exps], out)
        best = "gt_full" if "gt_full" in exps else (exps[0] if exps else None)
        if best:
            confusion(preds, best, out)
            training_curves(preds, best, out)
            embeddings(res, best, out)
        s = res / "tables" / "summary_mean_std.csv"
        if s.exists():
            bar_compare(s, [e for e in BASELINES if e in exps], "Baseline comparison", "fig18_baselines.png", out)
            bar_compare(s, [e for e in ABLATIONS + sorted(e for e in exps if "@" in e) if e in exps],
                        "Ablation comparison", "fig17_ablation.png", out)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
