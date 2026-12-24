# Reproduce the experiments

Run PowerShell from the project root. The completed runs used the existing `.venv` with Python 3.13.5, PyTorch 2.12.0+cpu and scikit-learn 1.7.2. Keep the supplied requirements and record the full installed environment before changing dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip freeze > environment_snapshot.txt
```

Inputs required: `data/raw/phenotypic/adhd200_preprocessed_phenotypics.tsv` and extracted `data/raw/aal/` Athena AAL .1D derivatives. These are preprocessed regional time series; raw MRI preprocessing is outside this executed workflow.

```powershell
.\.venv\Scripts\python.exe -m preprocessing.build_subject_table --config configs/config_real_data.yaml
.\.venv\Scripts\python.exe -m connectivity.extract_timeseries --config configs/config_real_data.yaml --precomputed data/raw/aal
.\.venv\Scripts\python.exe -m connectivity.compute_fc --config configs/config_real_data.yaml
```

Use the supplied split files only with the exact saved cohort and ordering. The LOSO split JSON records subject order and the held-out site for every fold. If the cohort changes, create new splits and output directories. Existing prediction files are skipped by the runner; use `--overwrite` only when intentionally rerunning.

```powershell
.\.venv\Scripts\python.exe -m training.run_cv --config configs/config_real_full.yaml --experiments logreg svm mlp gcn gat gt_full gt_nopre gt_noedge gt_nocls gt_edgeonly
.\.venv\Scripts\python.exe -m training.run_cv --config configs/config_real_loso.yaml --experiments logreg svm mlp gcn gat gt_full gt_nopre gt_noedge gt_nocls gt_edgeonly
.\.venv\Scripts\python.exe -m visualizations.plots --config configs/config_real_full.yaml
.\.venv\Scripts\python.exe -m visualizations.plots --config configs/config_real_loso.yaml
.\.venv\Scripts\python.exe -m evaluation.site_audit --results results_real --fc data/fc_dataset.npz
.\.venv\Scripts\python.exe -m evaluation.site_audit --results results_loso --fc data/fc_dataset.npz
.\.venv\Scripts\python.exe -m evaluation.improvement_study
```

The sensitivity script creates its own 70/100 time-point cohorts from saved regional arrays, verifies the original FC cohort, and performs outer and inner leave-one-site-out evaluation. It writes into `results_sensitivity` and does not replace the primary FC dataset. Its model is an exploratory logistic-regression improvement study, not a rerun of all ten graph experiments.

Refer to `FINAL_REPORT.md` for interpretations and limitations. Report mean site-fold metrics separately from pooled participant metrics. Do not mix synthetic results or bundled old outputs into these experiments.
