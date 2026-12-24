"""STEP 4 - Turn an FC matrix into a brain graph G = (V, A, X).

V : the N brain regions (nodes)
A : N x N weighted adjacency = FC values that survive sparsification (symmetric)
X : N x F node features. Default 'profile': node i's feature vector is row i of the FC matrix (F = N).
    'identity': one-hot region id (F = N) - used only for the "edge-only" ablation.
"""
import numpy as np


def sparsify(fc, mode="topk_percent", value=30, use_abs=True, self_loops=False):
    """Keep only strong edges. The kept edges keep their signed FC value; the others become 0."""
    n = fc.shape[0]
    a = np.array(fc, dtype=np.float32, copy=True)
    np.fill_diagonal(a, 0.0)
    if mode == "none":
        mask = np.ones_like(a, dtype=bool)
    else:
        score = np.abs(a) if use_abs else a
        iu = np.triu_indices(n, k=1)
        if mode == "topk_percent":
            thr = np.percentile(score[iu], 100.0 - float(value))
        elif mode == "threshold":
            thr = float(value)
        else:
            raise ValueError(f"unknown sparsification mode: {mode}")
        mask = score >= thr
    mask = np.triu(mask, 1)
    mask = mask | mask.T                   # symmetric by construction
    a = a * mask
    if self_loops:
        np.fill_diagonal(a, 1.0)
    return a


def node_features(fc, kind="profile"):
    n = fc.shape[0]
    if kind == "profile":
        x = np.array(fc, dtype=np.float32, copy=True)
        np.fill_diagonal(x, 0.0)
        return x
    if kind == "identity":
        return np.eye(n, dtype=np.float32)
    raise ValueError(f"unknown node feature kind: {kind}")


def build_graphs(fc_all, graph_cfg, feature_kind=None):
    """fc_all: S x N x N -> (X: S x N x F, A: S x N x N)."""
    kind = feature_kind or graph_cfg.get("node_features", "profile")
    A = np.stack([sparsify(f, graph_cfg["mode"], graph_cfg["value"], graph_cfg["use_abs"],
                           graph_cfg["self_loops"]) for f in fc_all])
    X = np.stack([node_features(f, kind) for f in fc_all])
    return X, A


class FeatureScaler:
    """Global mean/std scaling. FIT ON TRAINING SUBJECTS ONLY, then apply to validation/test."""

    def fit(self, X_train):
        self.mean_ = float(X_train.mean())
        self.std_ = float(X_train.std()) + 1e-8
        return self

    def transform(self, X):
        return ((X - self.mean_) / self.std_).astype(np.float32)


def upper_triangle(fc_all):
    """S x N x N -> S x (N*(N-1)/2) flattened unique edges (for LR / SVM / MLP baselines)."""
    n = fc_all.shape[1]
    iu = np.triu_indices(n, k=1)
    return fc_all[:, iu[0], iu[1]]
