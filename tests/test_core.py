"""Sanity tests. Run:  python -m tests.test_core   (or: pytest -q)
The torch tests are skipped automatically when PyTorch is not installed."""
import numpy as np

from connectivity.compute_fc import pearson_fc
from graphs.graph_utils import FeatureScaler, node_features, sparsify, upper_triangle
from training.splits import check_no_leakage, make_inner_splits, make_outer_splits
from utils import torch_available


def test_fc_properties():
    ts = np.random.default_rng(0).standard_normal((120, 12))
    fc, flat = pearson_fc(ts)
    assert fc.shape == (12, 12) and np.allclose(fc, fc.T) and np.allclose(np.diag(fc), 1) and flat == 0
    assert fc.min() >= -1.0001 and fc.max() <= 1.0001


def test_flat_region_is_handled():
    ts = np.random.default_rng(1).standard_normal((100, 6))
    ts[:, 2] = 3.0
    fc, flat = pearson_fc(ts)
    assert np.isfinite(fc).all() and flat > 0


def test_sparsify_symmetric_and_density():
    fc, _ = pearson_fc(np.random.default_rng(2).standard_normal((150, 20)))
    a = sparsify(fc, "topk_percent", 30)
    assert np.allclose(a, a.T) and np.allclose(np.diag(a), 0)
    density = (np.triu(a, 1) != 0).sum() / (20 * 19 / 2)
    assert 0.25 <= density <= 0.36, density
    assert np.allclose(np.diag(sparsify(fc, "topk_percent", 30, self_loops=True)), 1)


def test_node_features_and_flatten():
    fc, _ = pearson_fc(np.random.default_rng(3).standard_normal((100, 8)))
    assert node_features(fc).shape == (8, 8) and node_features(fc, "identity").trace() == 8
    assert upper_triangle(fc[None]).shape == (1, 8 * 7 // 2)


def test_scaler_uses_train_only():
    tr, te = np.zeros((4, 3, 3)), np.ones((2, 3, 3)) * 5
    sc = FeatureScaler().fit(tr)
    assert abs(sc.mean_) < 1e-9 and sc.transform(te).mean() > 1e3   # test values do not influence the statistics


def test_splits_no_leakage_and_inner_inside_train():
    n = 100
    y = np.array([i % 2 for i in range(n)])
    site = np.array(["A", "B", "C", "D"] * 25)
    sid = np.array([f"s{i}" for i in range(n)])
    folds = make_outer_splits(y, site, sid, 5, seed=1)
    assert check_no_leakage(folds, sid)
    f = folds[0]
    inner = make_inner_splits(f["train"], y, site, sid, 1, 0.2, seed=1)
    tr, va = inner[0]
    assert set(tr) | set(va) <= set(f["train"]) and not (set(tr) & set(va)) and not (set(va) & set(f["test"]))


def test_duplicate_scans_of_a_subject_stay_together():
    sid = np.array([f"s{i // 2}" for i in range(80)])           # every subject has 2 scans
    y = np.array([(i // 2) % 2 for i in range(80)])
    site = np.array(["A"] * 80)
    folds = make_outer_splits(y, site, sid, 5, seed=0, stratify_by_site=False)
    assert check_no_leakage(folds, sid)


def test_model_shapes():
    if not torch_available():
        print("skipped (torch not installed)")
        return
    import torch
    from models.factory import GT_VARIANTS, build_model
    cfg = {"d": 16, "heads": 2, "layers": 2, "ff_mult": 2, "dropout": 0.1}
    X, A = torch.randn(3, 10, 10), torch.randn(3, 10, 10)
    for name in list(GT_VARIANTS) + ["gcn", "gat"]:
        m = build_model(name, 10, cfg)
        logits, g, _ = m(X, A)
        assert logits.shape == (3, 2) and g.shape == (3, 16), name
    m = build_model("gt_full", 10, cfg)
    _, nodes, attn = m.encode(X, A, return_attn=True)
    assert nodes.shape == (3, 10, 16) and attn[0].shape == (3, 2, 11, 11)
    xh, ah = m.reconstruct(nodes)
    assert xh.shape == X.shape and ah.shape == (3, 10, 10)
    loss = torch.nn.functional.mse_loss(xh, X) + m.classifier(nodes.mean(1)).sum() * 0
    loss.backward()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all tests passed")
