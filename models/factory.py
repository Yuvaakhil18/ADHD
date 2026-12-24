"""Experiment registry: every model / ablation is a short name.

Naming:  <variant>[@<percent>]   e.g.  gt_full   or   gt_full@10  (keep top 10% edges; ablation F)

Variant       edge  token  pretrain  node features   Meaning
gt_full       yes   yes    yes       profile         A  full model
gt_nopre      yes   yes    no        profile         B  without pre-training
gt_noedge     no    yes    yes       profile         C  without edge embedding (also G "node-only")
gcn / gat     -     -      no        profile         D  simplified graph models (baselines 4 and 5)
gt_nocls      yes   no     yes       profile         E  mean pooling instead of classification token
gt_edgeonly   yes   yes    yes       identity        G  edges carry the information, nodes only have an id
logreg, svm, mlp  (scikit-learn on flattened FC)     baselines 1-3
"""
GT_VARIANTS = {
    #               use_edge use_cls pretrain feature_kind
    "gt_full":     (True,  True,  True,  "profile"),
    "gt_nopre":    (True,  True,  False, "profile"),
    "gt_noedge":   (False, True,  True,  "profile"),
    "gt_nocls":    (True,  False, True,  "profile"),
    "gt_edgeonly": (True,  True,  True,  "identity"),
}
GNN_VARIANTS = {"gcn": "profile", "gat": "profile"}
SKLEARN_VARIANTS = ["logreg", "svm", "mlp"]


def parse_experiment(name):
    """'gt_full@10' -> ('gt_full', 10.0);  'svm' -> ('svm', None)."""
    if "@" in name:
        base, val = name.split("@")
        return base, float(val)
    return name, None


def kind_of(base):
    if base in GT_VARIANTS:
        return "gt"
    if base in GNN_VARIANTS:
        return "gnn"
    if base in SKLEARN_VARIANTS:
        return "sklearn"
    raise ValueError(f"unknown experiment '{base}'. Known: {list(GT_VARIANTS) + list(GNN_VARIANTS) + SKLEARN_VARIANTS}")


def build_model(base, in_dim, mcfg, d=None):
    # torch is imported here (not at the top) so the sklearn-only baselines run without PyTorch installed
    from models.gnn_baselines import DenseGAT, DenseGCN
    from models.graph_transformer import BrainGraphTransformer
    d = d or mcfg["d"]
    if base in GT_VARIANTS:
        use_edge, use_cls, _, _ = GT_VARIANTS[base]
        return BrainGraphTransformer(in_dim, d=d, heads=mcfg["heads"], layers=mcfg["layers"],
                                     ff_mult=mcfg["ff_mult"], dropout=mcfg["dropout"],
                                     use_edge=use_edge, use_cls=use_cls)
    if base == "gcn":
        return DenseGCN(in_dim, d=d, layers=mcfg["layers"], dropout=mcfg["dropout"])
    if base == "gat":
        return DenseGAT(in_dim, d=d, layers=mcfg["layers"], heads=mcfg["heads"], dropout=mcfg["dropout"])
    raise ValueError(base)
