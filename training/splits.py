"""Subject-level cross-validation splits (prevents data leakage).

Rules:
* Splitting is done by SUBJECT: all scans of one subject stay on the same side.
* Splits are created ONCE, saved to results/splits.json, and reused by every model and ablation.
* Outer folds give the test scores. Inner splits (inside each outer-training part) are used to choose
  settings and stop early. Test subjects are never used for anything except the final score.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def make_strata(y, site, use_site, min_count):
    """Stratify by label (and by site+label when every stratum is big enough)."""
    y = np.asarray(y).astype(int)
    if not use_site:
        return y
    strata = np.array([f"{s}|{l}" for s, l in zip(site, y)])
    vals, counts = np.unique(strata, return_counts=True)
    if counts.min() < min_count:
        return y          # some strata too small: fall back to label-only stratification
    return strata


def make_outer_splits(y, site, subject_id, n_folds=5, seed=42, stratify_by_site=True):
    strata = make_strata(y, site, stratify_by_site, n_folds)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for tr, te in sgkf.split(np.zeros(len(y)), strata, groups=subject_id):
        folds.append({"train": tr.tolist(), "test": te.tolist()})
    return folds


def make_inner_splits(train_idx, y, site, subject_id, n_inner=1, val_fraction=0.2, seed=0, stratify_by_site=True):
    """Return a list of (inner_train_idx, val_idx) using only the given outer-training subjects."""
    train_idx = np.asarray(train_idx)
    y_t, s_t, g_t = np.asarray(y)[train_idx], np.asarray(site)[train_idx], np.asarray(subject_id)[train_idx]
    k = max(2, int(round(1.0 / val_fraction))) if n_inner <= 1 else n_inner
    strata = make_strata(y_t, s_t, stratify_by_site, k)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    out = []
    for i, (tr, va) in enumerate(sgkf.split(np.zeros(len(train_idx)), strata, groups=g_t)):
        out.append((train_idx[tr], train_idx[va]))
        if n_inner <= 1:
            break                   # "nested-lite": one inner validation split
    return out


def check_no_leakage(folds, subject_id):
    """Raise AssertionError if any subject appears in both train and test of a fold, or in two test folds."""
    subject_id = np.asarray(subject_id)
    seen_test = set()
    for k, f in enumerate(folds):
        tr, te = set(subject_id[f["train"]]), set(subject_id[f["test"]])
        assert not (tr & te), f"LEAKAGE in outer fold {k}: {sorted(tr & te)[:5]} in both train and test"
        assert not (seen_test & te), f"subject appears in the test part of two folds (fold {k})"
        seen_test |= te
    assert len(seen_test) == len(set(subject_id)), "some subjects never appear in any test fold"
    return True


def save_splits(folds, path, meta=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"meta": meta or {}, "outer": folds}, f)


def load_splits(path):
    with open(path) as f:
        return json.load(f)["outer"]
