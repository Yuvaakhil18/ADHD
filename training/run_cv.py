"""STEP 5 - Cross-validated experiments (baselines, proposed model, ablations) on IDENTICAL splits.

Examples
  python -m training.run_cv --experiments logreg svm mlp gcn gat gt_nopre gt_full
  python -m training.run_cv --experiments gt_full gt_nopre gt_noedge gt_nocls gt_edgeonly gt_full@10 gt_full@50
  python -m training.run_cv --config configs/synthetic_demo.yaml --experiments logreg svm     (demo data)

For every outer fold:  inner split(s) -> choose settings -> (pre-train on training subjects only) -> fine-tune
-> predict the untouched test subjects -> results/preds/<experiment>/fold<k>.csv
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluation.metrics import summarize
from graphs.graph_utils import FeatureScaler, build_graphs, upper_triangle
from models.factory import GT_VARIANTS, build_model, kind_of, parse_experiment
from training.splits import (check_no_leakage, load_splits, make_inner_splits, make_outer_splits,
                             save_splits)
from utils import ensure_dir, get_device, load_config, seed_all


def get_or_make_splits(cfg, y, site, sid):
    path = Path(cfg["paths"]["splits_json"])
    if path.exists():
        folds = load_splits(path)
        print(f"Re-using saved splits: {path}")
    else:
        folds = make_outer_splits(y, site, sid, cfg["cv"]["outer_folds"], cfg["seed"], cfg["cv"]["stratify_by_site"])
        save_splits(folds, path, meta={"seed": cfg["seed"], "n_subjects": int(len(y))})
        print(f"Created and saved splits: {path}")
    check_no_leakage(folds, sid)
    return folds


def run_sklearn(base, fc, y, tr, te, inner, cfg, seed):
    from models.baselines import fit_predict_sklearn
    grid = {"logreg": cfg["baselines"]["logreg_C"], "svm": cfg["baselines"]["svm_C"],
            "mlp": cfg["baselines"]["mlp_alpha"]}[base]
    Xflat = upper_triangle(fc)
    return fit_predict_sklearn(base, Xflat, y, np.sort(tr), te, inner, grid, seed)


def run_torch(exp, base, value, fc, y, tr, te, inner, cfg, device, seed, fold, save_dir):
    import torch
    from training.trainer import extract_attention, predict, pretrain_encoder, train_classifier
    kind = kind_of(base)
    tcfg, mcfg = cfg["train"], cfg["model"]
    gcfg = dict(cfg["graph"])
    if value is not None:
        gcfg["value"] = value                          # ablation F: sparsification level from the name
        if gcfg["mode"] == "none":
            gcfg["mode"] = "topk_percent"
    feat_kind = GT_VARIANTS[base][3] if kind == "gt" else "profile"
    do_pre = GT_VARIANTS[base][2] if kind == "gt" else False
    X_all, A_all = build_graphs(fc, gcfg, feat_kind)
    in_dim = X_all.shape[2]

    def scaled(train_idx, *others):
        if feat_kind == "identity":
            return [X_all[i] for i in (train_idx, *others)]
        sc = FeatureScaler().fit(X_all[train_idx])          # fitted on training subjects ONLY
        return [sc.transform(X_all[i]) for i in (train_idx, *others)]

    grid = tcfg["grid"]
    combos = list(itertools.product(grid["lr"], grid["d"]))
    pre_cache, records = {}, []
    for lr, d in combos:
        aucs, epochs = [], []
        for si, (itr, iva) in enumerate(inner):
            Xtr, Xva = scaled(itr, iva)
            seed_all(seed + si)
            model = build_model(base, in_dim, mcfg, d=d)
            if do_pre:
                key = (d, si)
                if key not in pre_cache:
                    pretrain_encoder(model, Xtr, A_all[itr], tcfg, device, seed + si)
                    pre_cache[key] = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    model.load_state_dict(pre_cache[key])
            hist, best_ep = train_classifier(model, Xtr, A_all[itr], y[itr], tcfg, device, seed + si,
                                             Xva, A_all[iva], y[iva], lr=lr)
            p, _ = predict(model, Xva, A_all[iva], device)
            aucs.append(roc_auc_score(y[iva], p) if len(np.unique(y[iva])) == 2 else 0.5)
            epochs.append(best_ep + 1)
        records.append({"lr": lr, "d": d, "val_auc": float(np.mean(aucs)), "epochs": int(np.median(epochs))})
    best = max(records, key=lambda r: r["val_auc"])

    # final model: all outer-training subjects, best setting, fixed number of epochs; test subjects untouched
    Xtr, Xte = scaled(tr, te)
    seed_all(seed + 999)
    model = build_model(base, in_dim, mcfg, d=best["d"])
    pre_hist = []
    if do_pre:
        pre_hist = pretrain_encoder(model, Xtr, A_all[tr], tcfg, device, seed + 999)
    hist, _ = train_classifier(model, Xtr, A_all[tr], y[tr], tcfg, device, seed + 999, lr=best["lr"],
                               epochs=max(tcfg.get("min_final_epochs", 5), best["epochs"]))
    prob, emb = predict(model, Xte, A_all[te], device)

    extra = {"best": best, "search": records, "pretrain_loss": pre_hist, "history": hist}
    ckpt_dir = ensure_dir(cfg["paths"]["checkpoints_dir"])
    torch.save(model.state_dict(), ckpt_dir / f"{exp}_fold{fold}.pt")
    if kind == "gt":
        att = extract_attention(model, Xte, A_all[te], y[te], device)
        ensure_dir(save_dir / "attn")
        np.savez_compressed(save_dir / "attn" / f"{exp}_fold{fold}.npz", emb=emb, y=y[te], test_idx=te, **att)
    return prob, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--experiments", nargs="+", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="run only these outer folds (0-based)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg["seed"]

    d = np.load(cfg["paths"]["fc_npz"], allow_pickle=True)
    fc, y, site, sid = d["fc"], d["y"].astype(int), d["site"], d["subject_id"]
    print(f"Loaded {len(y)} subjects, N = {fc.shape[1]} regions, ADHD = {int(y.sum())}, HC = {int((1 - y).sum())}")
    folds = get_or_make_splits(cfg, y, site, sid)
    res_dir = ensure_dir(cfg["paths"]["results_dir"])
    device = None

    for k, f in enumerate(folds):
        if args.folds is not None and k not in args.folds:
            continue
        tr, te = np.array(f["train"]), np.array(f["test"])
        inner = make_inner_splits(tr, y, site, sid, cfg["cv"]["inner_folds"], cfg["cv"]["inner_val_fraction"],
                                  seed + k, cfg["cv"]["stratify_by_site"])
        for exp in args.experiments:
            out_csv = res_dir / "preds" / exp / f"fold{k}.csv"
            if out_csv.exists() and not args.overwrite:
                print(f"[fold {k}] {exp}: exists, skipping")
                continue
            base, value = parse_experiment(exp)
            kind = kind_of(base)
            print(f"[fold {k}] running {exp} ...")
            if kind == "sklearn":
                prob, extra = run_sklearn(base, fc, y, tr, te, inner, cfg, seed + k)
            else:
                if device is None:
                    device = get_device(cfg["train"]["device"])
                prob, extra = run_torch(exp, base, value, fc, y, tr, te, inner, cfg, device, seed + k, k, res_dir)
            ensure_dir(out_csv.parent)
            prob = np.asarray(prob, dtype=float)
            pd.DataFrame({
                "subject_id": sid[te],
                "site": site[te],
                "y_true": y[te],
                "y_prob": prob,  # retained for compatibility with existing evaluators
                "predicted_class": (prob >= 0.5).astype(int),
                "p_adhd": prob,
                "p_healthy_control": 1.0 - prob,
            }).to_csv(out_csv, index=False)
            with open(out_csv.with_suffix(".json"), "w") as fh:
                json.dump(extra, fh, default=float)

    print("\nSummary (mean ± std over outer folds; REAL numbers computed from your runs):")
    print(summarize(res_dir / "preds", res_dir / "tables").to_string(index=False))


if __name__ == "__main__":
    main()
