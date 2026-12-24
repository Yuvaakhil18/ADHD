"""Verify the local WiDS data, nested assignments and scored decisions. Aggregate figures only."""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, roc_auc_score

from training.wids_cv import SOURCE, REPORT, sheet
from training.wids_nested import PRIVATE, PUBLIC, TREES, cohort, inner, fingerprint, predict_fold


def audit_inputs():
    data, folds = cohort()
    base = json.loads((REPORT / "protocol.json").read_text())
    for name, expected in base["files"].items():
        with (SOURCE/name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    labels = sheet("TRAINING_SOLUTIONS.xlsx").loc[data["ids"], "ADHD_Outcome"]
    assert np.array_equal(labels, data["y"])
    quant = sheet("*QUANTITATIVE*.xlsx")
    cat = sheet("*CATEGORICAL*.xlsx")
    predictors = pd.concat([cat, quant], axis=1).loc[data["ids"]]
    predictors.loc[predictors.MRI_Track_Age_at_Scan <= 0, "MRI_Track_Age_at_Scan"] = np.nan
    for mode in ["background", "questionnaire"]:
        cols = base[mode]
        assert not set(cols) & {"participant_id", "ADHD_Outcome", "Sex_F", "MRI_Track_Scan_Location"}
        assert (mode == "questionnaire") == any(c.startswith("SDQ_") for c in cols)
        assert np.array_equal(predictors[cols].to_numpy(float), data[mode], equal_nan=True)
    csv, = SOURCE.glob("*CONNECTOME*.csv")
    names = [f"{a}throw_{b}thcolumn" for a, b in zip(*np.triu_indices(200, 1))]
    seen = set()
    lookup = pd.Index(data["ids"])
    for block in pd.read_csv(csv, dtype={"participant_id": str}, chunksize=400):
        idx = lookup.get_indexer(block.participant_id)
        assert idx.min() >= 0 and len(set(idx)) == len(idx) and seen.isdisjoint(idx)
        seen.update(idx)
        assert np.array_equal(block[names].to_numpy(np.float32), data["edges"][idx])
    assert len(seen) == len(lookup)
    assignment = np.full(len(lookup), -1)
    for k, f in enumerate(folds):
        for count in [1, TREES["inner_folds"]]:
            for a, b in inner(data, f, k, count):
                indices = [*a, *b, *f["cal"], *f["test"]]
                assert len(set(data["ids"][indices])) == len(indices) == len(lookup)
        assert (assignment[f["test"]] == -1).all()
        assignment[f["test"]] = k
    assert (assignment >= 0).all()
    print("Source hashes, aligned labels, metadata, connectomes and nested groups passed.", flush=True)
    return data, assignment, folds


def audit_predictions():
    data, assignment, outer = audit_inputs()
    pred = pd.read_csv(PRIVATE/"predictions.csv", dtype={"participant_id": str})
    table = pd.read_csv(PUBLIC/"summary.csv", index_col="model")
    folds = pd.read_csv(PUBLIC/"folds.csv").set_index(["model", "fold"])
    assert set(pred.model) == set(table.index) and len(table) == 26
    assert len(folds) == 5*len(table) and folds.index.is_unique and table.index.is_unique
    probs = {}
    y = data["y"]
    for name, frame in pred.groupby("model"):
        assert frame.participant_id.is_unique and len(frame) == len(y)
        g = frame.set_index("participant_id").loc[data["ids"]]
        assert np.array_equal(g.label, y) and np.array_equal(g.fold, assignment)
        assert np.allclose(g.p_adhd + g.p_other_none, 1)
        p = probs[name] = g.p_adhd.to_numpy()
        assert np.logical_and(p >= 0, p <= 1).all()
        assert np.array_equal(g.predicted_class, p >= .5)
        for k in range(-1, 5):
            mask = assignment >= 0 if k == -1 else assignment == k
            row = table.loc[name] if k == -1 else folds.loc[(name, k)]
            cm = confusion_matrix(y[mask], p[mask] >= .5)
            assert np.array_equal(cm.ravel(), row[["tn", "fp", "fn", "tp"]])
            assert cm.trace() == row.correct and np.isclose(cm.trace()/mask.sum(), row.accuracy)
            assert np.isclose(roc_auc_score(y[mask], p[mask]), row.roc_auc)
    # Changing held-out labels must not affect scoring or fusion from fixed fold fits.
    stamp = fingerprint()
    for k, f in enumerate(outer):
        blinded = y.copy()
        blinded[f["test"]] = -1
        frame, _ = predict_fold(dict(data, y=blinded), f, k, stamp)
        for name, p in probs.items():
            assert np.allclose(frame[name], p[f["test"]], atol=1e-10, rtol=0.)
    print("Held-out label masking preserved all scores.")
    print("All 26 configurations verified against private participant-level predictions.")
    return y, probs


def plot(y, probs):
    panels = [("gt_imaging", "Graph only"), ("fusion_vote_background", "Graph + background"),
              ("meta_vote_questionnaire", "Metadata vote + SDQ"),
              ("fusion_vote_questionnaire", "Graph + vote + SDQ")]
    colors = ["#225a91", "#04826d", "#b65029", "#744095"]
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    for ax, (name, title) in zip(axes.flat, panels):
        cm = confusion_matrix(y, probs[name] >= .5)
        fractions = cm/cm.sum(1, keepdims=True)
        ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(2, 2):
            ax.text(j, i, f"{cm[i,j]}\n{fractions[i,j]:.1%}", ha="center", va="center",
                    color="white" if fractions[i,j] > .55 else "#152846", fontsize=11)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Other/None", "ADHD"],
               yticklabels=["Other/None", "ADHD"], title=title, xlabel="Predicted", ylabel="Actual")
    fig.suptitle("WiDS TRAIN_NEW  |  Held-out counts and row percentages", fontsize=14)
    fig.savefig(PUBLIC/"confusion.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for (name, title), color in zip(panels, colors):
        fpr, tpr, _ = roc_curve(y, probs[name])
        precision, recall, _ = precision_recall_curve(y, probs[name])
        axes[0].plot(fpr, tpr, color=color, label=title)
        axes[1].plot(recall, precision, color=color)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].axhline(y.mean(), ls="--", color="gray")
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    axes[0].set(title="ROC", xlabel="False positive rate", ylabel="ADHD recall")
    axes[1].set(title="Precision and recall", xlabel="ADHD recall", ylabel="Precision", ylim=(0, 1.02))
    fig.suptitle("WiDS TRAIN_NEW  |  Pooled out-of-fold predictions")
    fig.savefig(PUBLIC/"curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(*audit_predictions())
