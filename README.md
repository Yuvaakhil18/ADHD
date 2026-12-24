# WiDS 2025 ADHD classification

This project compares functional connectomes, metadata and their combination for ADHD versus Other/None in the [WiDS Datathon 2025](https://www.kaggle.com/competitions/widsdatathon2025). We thank Women in Data Science, the Healthy Brain Network and the Reproducible Brain Charts project. Follow the [competition rules](https://www.kaggle.com/competitions/widsdatathon2025/rules) and keep participant data local.

## Saved CatBoost result

The full CatBoost metadata model with SDQ questionnaires classified 968 of 1,213 participants correctly (79.80%). See the row named 'full_cat_questionnaire' in the [results table](results_wids_nested_v1/summary.csv). This is a five-fold development estimate. Questionnaire responses overlap with ADHD symptoms. The score does not measure imaging alone or establish clinical validity.

## Continue locally

From the project root, verify saved predictions without retraining.

    .\.venv_repro\Scripts\python.exe -m evaluation.wids_nested_audit

See [setup](data/README.md), the [nested comparison](results_wids_nested_v1/README.md) and the [baseline study](results_wids_cv_v1/README.md). The private inputs are in widsdatathon2025/TRAIN_NEW. The cached inputs and folds are in data/wids_cv_v1. The nested predictions are in data/wids_nested_v1/predictions.csv.
