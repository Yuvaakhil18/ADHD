"""Pipeline smoke test on SYNTHETIC (made-up) data. It proves the code runs end to end.
The numbers it prints say NOTHING about ADHD or real brains - never put them in your report.

Run:  python run_synthetic_demo.py            (uses PyTorch models too if torch is installed)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from connectivity.compute_fc import pearson_fc
from utils import load_config, torch_available


def make_synthetic(out_npz, n_subj=150, n_regions=30, t=150, seed=0):
    rng = np.random.default_rng(seed)
    sites = np.array(["SiteA", "SiteB", "SiteC"])
    y = np.array([i % 2 for i in range(n_subj)])                # 0 = HC, 1 = ADHD (balanced toy data)
    site = sites[rng.integers(0, 3, n_subj)]
    sid = np.array([f"S{i:04d}" for i in range(n_subj)])
    base = rng.standard_normal((n_regions, 4))
    fcs = []
    for i in range(n_subj):
        load = base + 0.3 * rng.standard_normal(base.shape)
        if y[i] == 1:                                            # toy group difference in a few regions
            load[:8, 0] += 0.35
        cov = load @ load.T + np.eye(n_regions) * (1.5 + 0.5 * (site[i] == "SiteB"))
        ts = rng.multivariate_normal(np.zeros(n_regions), cov, size=t)
        fc, _ = pearson_fc(ts)
        fcs.append(fc)
    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, fc=np.stack(fcs), y=y, site=site, subject_id=sid,
                        age=np.full(n_subj, np.nan), sex=np.array(["NA"] * n_subj))


def main():
    cfg = load_config("configs/config.yaml")
    cfg["paths"].update({"fc_npz": "data/synthetic/fc_dataset.npz", "splits_json": "results/synthetic/splits.json",
                         "results_dir": "results/synthetic", "checkpoints_dir": "checkpoints/synthetic"})
    cfg["train"].update({"pretrain_epochs": 3, "finetune_epochs": 8, "patience": 4, "batch_size": 16,
                         "grid": {"lr": [0.001], "d": [16]}})
    cfg["model"].update({"d": 16, "heads": 2, "layers": 1})
    cfg["graph"].update({"value": 30})
    cfg["baselines"].update({"logreg_C": [0.01, 0.1], "svm_C": [0.01, 0.1], "mlp_alpha": [0.01]})
    Path("configs/synthetic_demo.yaml").write_text(yaml.safe_dump(cfg))
    make_synthetic(cfg["paths"]["fc_npz"])
    exps = ["logreg", "svm", "mlp"]
    if torch_available():
        exps += ["gcn", "gat", "gt_nopre", "gt_full", "gt_noedge", "gt_full@10"]
    else:
        print("PyTorch not installed: running the scikit-learn baselines only.")
    cmd = [sys.executable, "-m", "training.run_cv", "--config", "configs/synthetic_demo.yaml",
           "--overwrite", "--experiments"] + exps
    subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, "-m", "visualizations.plots", "--config", "configs/synthetic_demo.yaml"], check=True)
    if torch_available():
        subprocess.run([sys.executable, "-m", "explainability.attention_maps", "--results_dir", "results/synthetic",
                        "--experiment", "gt_full"], check=True)
    print("\nDemo finished. Look in results/synthetic/ (tables, figures, interpretability).")


if __name__ == "__main__":
    main()
