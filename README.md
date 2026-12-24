# ADHD Classification from Resting-State fMRI Functional Connectivity Networks Using a Graph Transformer-Based Foundation Model.

This B.Tech research project classifies ADHD versus healthy controls from resting-state fMRI. It evaluates whether graph attention, learned edge embeddings, and self-supervised pretraining improve classification over conventional and graph neural network baselines.

The implementation is a small-scale, independent study inspired by Wang et al., *A graph transformer-based foundation model for brain functional connectivity network*, Pattern Recognition 169, 111988 (2026), DOI 10.1016/j.patcog.2025.111988. Pretraining is performed within each training split of this study. The reference paper used large-scale UK Biobank pretraining.

## Additional dataset and acknowledgment

We used the [WiDS Datathon 2025 competition on Kaggle](https://www.kaggle.com/competitions/widsdatathon2025), *Unraveling the Mysteries of the Female Brain* (Sex Patterns in ADHD), for a separate academic experiment. We thank Women in Data Science, the Healthy Brain Network and the Reproducible Brain Charts project for making this research possible.

We used the supplied TRAIN_NEW functional connectomes, metadata and ADHD labels for 1,213 participants. We compared imaging alone, metadata alone and their combination on five participant-grouped folds. The WiDS target was ADHD versus Other/None, distinct from the ADHD-200 healthy-control comparison. These are [development results](results_wids_nested_v1/README.md), not a Kaggle leaderboard score.

Obtain the [competition files](https://www.kaggle.com/competitions/widsdatathon2025/data) directly from Kaggle under the [competition rules](https://www.kaggle.com/competitions/widsdatathon2025/rules). This repository excludes participant records and individual predictions. See [local setup](data/README.md).

## Architecture and workflow

1. Build a subject table, apply quality control, and extract region time series from preprocessed fMRI or existing AAL time-series files.
2. Compute Pearson functional connectivity (FC) and build a graph per scan. Regions are nodes, FC profiles supply node features, and signed FC values supply edge weights. Graph density is configurable.
3. Project node features into embeddings. A learned edge encoder supplies per-head attention biases. A classification token pools the graph representation for a two-class prediction.
4. Pretrain the encoder as a denoising autoencoder by masking node features and reconstructing features and adjacency. Fine-tune with class-weighted cross-entropy.
5. Evaluate with subject-grouped cross-validation and train-only scaling and pretraining. Compare logistic regression, SVM, MLP, GCN, and GAT against the Transformer. Ablations remove pretraining, edge biases, or the classification token, use identity node features, or vary graph density.
6. Summarize fold metrics and examine attention, group differences, and fold stability.

The project uses Python, NumPy, SciPy, pandas, scikit-learn, PyTorch, nibabel, nilearn, Matplotlib, Seaborn, and statsmodels.

## Installation and synthetic demo

Use Python 3.11 and run the commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python run_synthetic_demo.py
```

On macOS or Linux, activate with `source .venv/bin/activate`. To install the CPU-only PyTorch build on Windows, run `python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu` before installing the requirements. For other builds, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/).

The synthetic demo creates its own FC inputs, runs baselines and neural models, and writes outputs to `results/synthetic/` and `checkpoints/synthetic/`. Its scores measure performance on simulated data. The automated suite lives under `tests/`. The root-level `test_attention_significance.py` is a research analysis script that requires locally generated attention files and an AAL atlas.

## Run on ADHD-200

Follow [data/README.md](data/README.md) to obtain authorized access to the phenotypic data and preprocessed scans or AAL time series. Check the `[VERIFY]` settings in the YAML against your data, including column names, label codes, file paths, atlas, and scan TR. The FC step expects 116 regions.

```text
python -m preprocessing.build_subject_table --config configs/config_clean.yaml
python -m connectivity.extract_timeseries --config configs/config_clean.yaml
python -m connectivity.compute_fc --config configs/config_clean.yaml
python -m training.run_cv --config configs/config_clean.yaml --experiments logreg svm mlp gcn gat gt_full gt_nopre gt_noedge gt_nocls gt_edgeonly gt_full@10 gt_full@20 gt_full@50
python -m evaluation.metrics --results_dir results_clean
python -m explainability.attention_maps --results_dir results_clean --experiment gt_full
python -m visualizations.plots --config configs/config_clean.yaml
```

For existing AAL `.1D` time series, add `--precomputed <aal_directory>` to the extraction command. For ROI names in the attention plots, supply `--region_names data/timeseries/region_names.csv` when that file is available. The training runner creates and reuses the saved subject-grouped splits. For a new cohort or row ordering, use a new splits path. To retain the bundled experiment outputs while rerunning analyses, use a copy of the YAML with fresh results and checkpoint directories.

## Checkpoints, inference, and results

The `checkpoints*/` directories contain fold-specific PyTorch state dictionaries. The matching YAML files are in `configs/`. Each experiment's fold JSON in its results directory records the selected hyperparameters. The weights are stored directly in Git.

Run `python demo_inference.py` to reproduce the original clean Fold 0 predictions after restoring these three files from your authorized local copy of the experiment.

- `data/fc_dataset.npz` with the original FC matrices in the original row order
- `results_clean/splits.json` with the original split indices
- `results_clean/preds/gt_full/fold0.csv` with the original reference predictions

The demo fits the feature scaler on the original training fold, loads `checkpoints_clean/gt_full_fold0.pt`, compares probabilities against the reference, and saves local predictions and embeddings. A fresh training run can generate equivalent file types for a new cohort or split.

The [final results report](results_clean/FINAL_PROJECT_RESULTS/FINAL_RESULTS_SUMMARY.md) documents the original cohort, aggregate performance, and attention findings. The clean experiment reports a mean five-fold ROC-AUC of 0.618 for `gt_full`. Attention summaries describe model behavior. This research prototype requires external validation before any clinical application.

## Repository layout

| Path | Contents |
| --- | --- |
| `preprocessing/`, `connectivity/`, `graphs/` | Subject QC, time series, FC, and graph features |
| `models/`, `training/`, `evaluation/` | Models, pretraining, fine-tuning, split handling, and metrics |
| `explainability/`, `visualizations/` | Attention aggregation and figures |
| `configs/`, `tests/` | Experiment settings and automated sanity tests |
| `checkpoints*/`, `results*/`, `experiments_balanced/` | Model weights, fold training metadata, and aggregate experiment outputs |

Keep ADHD-200 scans, phenotypes, time series, participant-level FC, split membership, predictions, embeddings, and attention arrays in authorized local storage.
