"""WiDS TRAIN_NEW development only. Run graph and boost independently, then report."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from training.splits import make_inner_splits
from training.wids_cv import GRAPH, MODEL, MODES, ROOT, SEED, TRAIN, load

PRIVATE = Path("data/wids_nested_v1")
PUBLIC = Path("results_wids_nested_v1")
LONG = dict(TRAIN, finetune_epochs=24, patience=5)


def cohort():
    data, folds = load()
    n = len(data["ids"])
    assert len(set(data["ids"])) == n == 1213
    assert sorted(i for f in folds for i in f["test"]) == list(range(n))
    for f in folds:
        assert sorted(f["train"]) == sorted(f["fit"] + f["cal"])
    PRIVATE.mkdir(exist_ok=True, parents=True)
    return data, folds


def inner(data, f, k, count):
    splits = make_inner_splits(f["fit"], data["y"], data["site"], data["ids"],
                               count, .15, SEED + k + 100, False)
    for tr, va in splits:
        assert sorted([*tr, *va]) == sorted(f["fit"])
        assert set(data["ids"][tr]).isdisjoint(data["ids"][va])
    return splits


def fingerprint():
    h = hashlib.sha256()
    for name in ("inputs.npz", "folds.json"):
        with (ROOT / name).open("rb") as stream:
            h.update(hashlib.file_digest(stream, "sha256").digest())
    return h.hexdigest()


def graph():
    import torch
    from graphs.graph_utils import FeatureScaler, build_graphs
    from models.factory import build_model
    from training.trainer import pretrain_encoder, train_classifier, predict

    data, folds = cohort()
    stamp = fingerprint()
    i, j = np.triu_indices(200, 1)
    matrices = np.zeros((len(data["ids"]), 200, 200), dtype="float32")
    matrices[:, i, j] = matrices[:, j, i] = data.pop("edges")
    nodes, adj = build_graphs(matrices, GRAPH)
    del matrices
    torch.set_num_threads(4)
    for k, f in enumerate(folds):
        start = time.monotonic()
        tr, va = inner(data, f, k, 1)[0]
        b = f["cal"] + f["test"]
        scale = FeatureScaler().fit(nodes[tr])
        x, a = scale.transform(nodes[tr]), adj[tr]
        seed = SEED + k
        torch.manual_seed(seed)
        net = build_model("gt_full", 200, MODEL)
        print("GT", k, "fit/stop/cal/eval", len(tr), len(va), len(f["cal"]), len(f["test"]), flush=True)
        losses = pretrain_encoder(net, x, a, LONG, "cpu", seed)
        print("Pretrain", k, losses, flush=True)
        hist, best = train_classifier(net, x, a, data["y"][tr], LONG, "cpu", seed,
                                      scale.transform(nodes[va]), adj[va], data["y"][va])
        assert np.isfinite(hist["val_loss"]).all()
        p, _ = predict(net, scale.transform(nodes[b]), adj[b], "cpu", batch_size=16)
        assert np.isfinite(p).all()
        np.savez(PRIVATE / f"gt{k}.npz", ids=data["ids"][b], stamp=stamp, p=p,
                 tr=tr, va=va, best=best+1, pretrain=losses, **hist)
        print("Done GT", k, "epochs/best", len(hist["val_loss"]), best+1,
              round(time.monotonic()-start, 1), "seconds", flush=True)


TREES = dict(depth=4, learning_rate=.04, max_trees=500, patience=40, inner_folds=4)


def tree_model(name, seed, rounds, stopping):
    opts = dict(learning_rate=TREES["learning_rate"], random_state=seed)
    if stopping:
        opts.update(early_stopping_rounds=TREES["patience"])
    if name == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=rounds, depth=TREES["depth"], thread_count=2,
                                  loss_function="Logloss", allow_writing_files=False,
                                  verbose=False, **opts)
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=rounds, max_depth=TREES["depth"], n_jobs=2,
                         tree_method="hist", eval_metric="logloss", **opts)


def boost(name):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    data, folds = cohort()
    stamp = fingerprint()
    y = data["y"]
    for k, f in enumerate(folds):
        seed = SEED + k
        b = f["cal"] + f["test"]
        out = dict(ids=data["ids"][b], stamp=stamp)
        splits = inner(data, f, k, TREES["inner_folds"])
        assert sorted(i for _, v in splits for i in v) == sorted(f["fit"])
        for mode in MODES:
            x = data[mode]
            assert not np.isinf(x).any()
            used = []
            for j, (tr, va) in enumerate(splits):
                model = tree_model(name, seed+j, TREES["max_trees"], True)
                model.fit(x[tr], y[tr], eval_set=[(x[va], y[va])], verbose=False)
                best = model.get_best_iteration() if name == "cat" else model.best_iteration
                used.append(int(best)+1)
            count = int(np.median(used))
            assert 1 <= count <= TREES["max_trees"]
            out[mode+"_rounds"] = used
            for part, dest in [("fit", b), ("train", f["test"])]:
                a = f[part]
                assert set(a).isdisjoint(dest)
                model = tree_model(name, seed, count, False)
                model.fit(x[a], y[a])
                out[mode+"_"+part] = model.predict_proba(x[dest])[:, 1]
                if name == "cat":
                    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegression(C=.25, max_iter=1000))
                    lr.fit(x[a], y[a])
                    out["lr_"+mode+"_"+part] = lr.predict_proba(x[dest])[:, 1]
            print(name, k, mode, used, "refit", count, flush=True)
        np.savez(PRIVATE / f"{name}{k}.npz", **out)


def calibrated(y_cal, *scores):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features = logit(np.clip(np.column_stack(scores).astype(float), 1e-6, 1-1e-6))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.25))
    model.fit(features[:len(y_cal)], y_cal)
    return model.predict_proba(features[len(y_cal):])[:, 1]


def predict_fold(data, f, k, stamp):
    import pandas as pd

    scores = {}
    for name in ("gt", "cat", "xgb"):
        with np.load(PRIVATE / f"{name}{k}.npz") as blob:
            assert blob["stamp"].item() == stamp
            assert np.array_equal(blob["ids"], data["ids"][f["cal"] + f["test"]])
            scores[name] = dict(blob)
    gt = scores["gt"]
    tr, va = inner(data, f, k, 1)[0]
    assert np.array_equal(gt["tr"], tr) and np.array_equal(gt["va"], va)
    trace = dict(fold=k, core=len(tr), stop=len(va), cal=len(f["cal"]), outer=len(f["test"]),
                 best_epoch=int(gt["best"]), epochs=len(gt["val_loss"]),
                 best_loss=float(gt["val_loss"][int(gt["best"])-1]))
    y = data["y"]
    test = f["test"]
    y_cal = y[f["cal"]]
    frame = pd.DataFrame(dict(participant_id=data["ids"][test], fold=k, label=y[test]))
    frame["majority"] = y[f["train"]].mean()
    frame["gt_imaging"] = calibrated(y_cal, gt["p"])
    for mode in MODES:
        for name in ("cat", "xgb"):
            trace[name+"_"+mode] = scores[name][mode+"_rounds"].tolist()
        for part in ("train", "fit"):
            key = mode+"_"+part
            base = {name: scores[name][key] for name in ("cat", "xgb")}
            base["lr"] = scores["cat"]["lr_"+key]
            base["vote"] = np.mean(list(base.values()), axis=0)
            for name, p in base.items():
                assert np.isfinite(p).all() and np.logical_and(p >= 0, p <= 1).all()
                if part == "train":
                    frame["full_"+name+"_"+mode] = p
                else:
                    frame["meta_"+name+"_"+mode] = calibrated(y_cal, p)
                    frame["fusion_"+name+"_"+mode] = calibrated(y_cal, p, gt["p"])
    return frame, trace


def report():
    import pandas as pd
    from scipy.stats import binomtest
    from evaluation.metrics import compute_metrics
    from importlib.metadata import version

    data, folds = cohort()
    stamp = fingerprint()
    frames, trace = zip(*(predict_fold(data, f, k, stamp) for k, f in enumerate(folds)))
    d = pd.concat(frames, ignore_index=True)
    assert d.participant_id.is_unique and len(d) == len(data["ids"])
    rows, paired, preds = [], [], []
    for name in d.columns[3:]:
        p = d[name]
        assert p.between(0, 1).all()
        preds.append(d.iloc[:, :3].assign(model=name, p_adhd=p, p_other_none=1-p,
                                          predicted_class=(p >= .5).astype(int)))
        for fold, g in [("all", d), *d.groupby("fold")]:
            stats = compute_metrics(g.label.to_numpy(), g[name].to_numpy())
            correct = stats["tp"] + stats["tn"]
            low, high = binomtest(correct, len(g)).proportion_ci(method="wilson")
            rows.append(dict(model=name, fold=fold, n=len(g), correct=correct,
                             ci_low=low, ci_high=high, **stats))
        if name.startswith("fusion_"):
            baseline = name.replace("fusion_", "meta_")
            good = (p >= .5) == d.label
            old = (d[baseline] >= .5) == d.label
            paired.append(dict(model=name, reference=baseline, gained=(good & ~old).sum(),
                               lost=(old & ~good).sum(), delta=good.mean()-old.mean()))
    PUBLIC.mkdir(exist_ok=True)
    pd.concat(preds).to_csv(PRIVATE/"predictions.csv", index=False)
    records = pd.DataFrame(rows)
    per_fold = records[records.fold != "all"]
    per_fold.to_csv(PUBLIC/"folds.csv", index=False)
    means = per_fold.groupby("model").accuracy.agg(["mean", "std"])
    table = records[records.fold == "all"].set_index("model").join(means)
    table.to_csv(PUBLIC/"summary.csv")
    pd.DataFrame(paired).to_csv(PUBLIC/"paired.csv", index=False)
    versions = {m: version(m) for m in ["numpy", "scipy", "pandas", "scikit-learn", "torch",
                                        "catboost", "xgboost", "threadpoolctl"]}
    protocol = dict(training=LONG, trees=TREES, graph=GRAPH, model=MODEL, seed=SEED,
                    threshold=.5, calibration_C=.25, versions=versions, history=trace)
    (PUBLIC/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    print(table[["correct", "accuracy", "std", "recall_sensitivity", "specificity", "roc_auc"]].round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["graph", "cat", "xgb", "report"])
    stage = parser.parse_args().stage
    with threadpool_limits(limits=2):
        if stage in ("cat", "xgb"):
            boost(stage)
        elif stage == "graph":
            graph()
        else:
            report()
