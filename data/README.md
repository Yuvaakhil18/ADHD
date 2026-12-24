# WiDS 2025 setup and local testing


### Set up a Windows laptop

Install Git and Python 3.13. Open PowerShell in the folder where you want the project. The commands below use the virtual environment directly, so activation is optional.

    git clone https://github.com/Yuvaakhil18/ADHD.git
    cd ADHD
    py -3.13 -m venv .venv_repro
    .\.venv_repro\Scripts\python.exe -m pip install -r requirements-wids.txt

### Get the WiDS inputs

Sign in with your own Kaggle account, review and accept the [competition rules](https://www.kaggle.com/competitions/widsdatathon2025/rules), then download the [WiDS Datathon 2025 data](https://www.kaggle.com/competitions/widsdatathon2025/data). Extract the updated TRAIN_NEW folder so these paths exist under the cloned repository.

    widsdatathon2025/TRAIN_NEW/TRAINING_SOLUTIONS.xlsx
    widsdatathon2025/TRAIN_NEW/TRAIN_CATEGORICAL_METADATA_new.xlsx
    widsdatathon2025/TRAIN_NEW/TRAIN_FUNCTIONAL_CONNECTOME_MATRICES_new_36P_Pearson.csv
    widsdatathon2025/TRAIN_NEW/TRAIN_QUANTITATIVE_METADATA_new.xlsx

The [input manifest](../results_wids_cv_v1/protocol.json) includes SHA-256 hashes for these files. Keep participant records and predictions local. The WiDS run does not require ADHD-200, TRAIN_OLD or TEST.

### Rebuild and verify the WiDS experiment

Run these commands in order from the repository root. Prepare builds the local cache and participant folds. The next three commands train the models. Wait for all three to finish before generating the report.

    .\.venv_repro\Scripts\python.exe -m training.wids_cv prepare
    .\.venv_repro\Scripts\python.exe -m training.wids_nested graph
    .\.venv_repro\Scripts\python.exe -m training.wids_nested cat
    .\.venv_repro\Scripts\python.exe -m training.wids_nested xgb
    .\.venv_repro\Scripts\python.exe -m training.wids_nested report
    .\.venv_repro\Scripts\python.exe -m evaluation.wids_nested_audit

Compare the [aggregate results](../results_wids_nested_v1/summary.csv) with the [experiment report](../results_wids_nested_v1/README.md). Reporting and auditing refresh the tracked tables and plots. Use a fresh clone for reproduction. On a laptop with a completed run, the last command alone checks predictions and refreshes plots without retraining.
