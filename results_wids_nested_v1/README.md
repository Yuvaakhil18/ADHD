# WiDS 2025 nested development comparison

The target is ADHD versus Other/None in TRAIN_NEW. The 1,213 participants include 831 ADHD and 382 Other/None. Predicting ADHD for everyone gets 68.51% accuracy and zero specificity. At least 971 correct predictions are needed for 80%. The project uses supplied 200-region connectomes, with no local raw-scan preprocessing in this experiment.

## Findings

**The highest observed accuracy was 79.97% (970/1,213), one correct decision short of 80%.** This was a calibrated metadata ensemble using SDQ. The five fold accuracies were 79.42%, 79.84%, 78.60%, 80.17% and 81.82% (mean 79.97%, sample SD 1.19 percentage points). The approximate pooled 95% Wilson interval was 77.62% to 82.12%. This is a descriptive comparison across configurations, with no independent confirmation of the winning row.

| Configuration | Correct | Accuracy | ADHD recall | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority ADHD | 831 | 68.51% | 100% | 0% | - |
| Graph Transformer alone | 828 | 68.26% | 99.64% | 0% | 0.491 |
| Calibrated metadata vote without SDQ | 838 | 69.08% | 99.16% | 3.66% | 0.560 |
| CatBoost with SDQ, full refit | 968 | 79.80% | 90.61% | 56.28% | 0.834 |
| XGBoost with SDQ, full refit | 962 | 79.31% | 91.34% | 53.14% | 0.824 |
| Calibrated metadata vote with SDQ | 970 | 79.97% | 90.13% | 57.85% | 0.833 |
| Graph + vote with SDQ | 966 | 79.64% | 89.77% | 57.59% | 0.829 |
| Graph + CatBoost with SDQ | 967 | 79.72% | 90.01% | 57.33% | 0.829 |
| Graph + logistic regression with SDQ | 967 | 79.72% | 89.05% | 59.42% | 0.827 |

The leading metadata ensemble classified 749 ADHD and 221 Other/None participants correctly. It missed 82 ADHD cases and misclassified 161 Other/None participants. Adding the graph corrected 11 decisions but lost 15. The best graph combinations tied at 967 correct. The original four-epoch graph plus logistic metadata pilot had 962 correct. Imaging alone fell from 829 to 828 correct and recognized zero Other/None participants. The large performance difference tracks questionnaire availability. There is no consistent evidence of added value from imaging here.

Early stopping restored epochs 5, 8, 1, 1 and 3 after 10, 13, 6, 6 and 8 supervised epochs. The audit checked all 26 rows against the participant-level scores. Masking the held-out labels during the calibration and fusion replay preserved all predictions from the fixed base fits.

## How to read the results

- [Summary](summary.csv) pools the five held-out groups. Mean and sample standard deviation refer to fold accuracy. Wilson intervals are approximate and omit dependence across folds, site clustering and model comparisons.
- [Folds](folds.csv) gives per-fold confusion counts and metrics. ADHD is the positive class. [Paired changes](paired.csv) counts the correct decisions gained and lost after adding graph scores to the matching metadata calibration. [Protocol](protocol.json) includes per-fold training durations in epochs and inner tree counts.
- [Confusion matrices](confusion.png) and [ROC and precision-recall curves](curves.png) compare representative imaging, background and questionnaire configurations.
- Background uses 13 age, handedness, color vision, parenting and parental education/occupation measures. Questionnaire adds nine Strengths and Difficulties Questionnaire (SDQ) fields, including hyperactivity and overlapping composites. These are symptom proxies. Their timing relative to diagnosis and independence from the diagnostic process cannot be verified. Treat all SDQ results as exploratory. See the [predictor list and input hashes](../results_wids_cv_v1/protocol.json).
- These are development comparisons on previously examined folds. They do not establish generalization to unseen sites, independent clinical cohorts or ADHD versus healthy controls. Family relationships were unavailable. No WiDS competition test or ADHD-200 holdout data enter this run. There is no clinical validation.

## Protocol

1. Reuse the [pilot](../results_wids_cv_v1/README.md) participant-grouped, diagnosis-stratified outer folds. The seed is 42. For each outer fold, reserve 194 or 195 from the training partition solely for calibration and fusion. The remaining 776 form the fit pool. All decision thresholds are 0.5. Participant ID, sex target, site and enrollment fields are excluded from predictors.
2. For the Transformer, divide the fit pool into 665 for optimization and 111 for early stopping using the first split of seven grouped folds. Use seed 142 plus fold index for this split and 42 plus fold index for initialization and training. Keep the signed strongest 20% of edges by magnitude for each participant, full connectivity profiles as nodes, and a zero diagonal. Fit the node scaler and masked pretraining on the 665 only. Train up to 24 supervised epochs, restore the lowest weighted validation loss with a 0.0001 improvement tolerance and patience of five. The pilot used all 776 for four supervised epochs, so this comparison also changes the number of optimization participants.
3. For CatBoost and XGBoost use four grouped inner folds of the fit pool, seed 142 plus fold index. Use native missing-value handling, depth four and learning rate 0.04. Choose the number of trees by inner validation log loss with 40 rounds of patience and a 500-tree cap. Refit using the integer part of the median of the four selected counts. Logistic regression uses training-only median imputation, standardization and C=0.25. Vote averages the three probabilities equally.
4. Full rows refit metadata on all outer training participants with frozen settings and no calibration. Meta and fusion rows use metadata fitted on 776, then use the reserved calibration group to train standardized logistic regression on metadata log odds alone or together with the graph log odds. Graph-only uses the same calibration method on a single score. No calibration participant influences early stopping. Compare fusion against its matching meta row to isolate the contribution of imaging.
5. The outer groups are used for scoring. Comparing many rows on these folds can make the highest observed score optimistic. No threshold search or outer-fold model selection is part of the training procedure.

## Reproduce locally

Use Python 3.13 from the repository root. Obtain the [competition data](https://www.kaggle.com/competitions/widsdatathon2025/data) under the applicable access terms. Place the four updated files in widsdatathon2025/TRAIN_NEW. Run prepare only when building the local cache. The graph, cat and xgb commands can run in separate terminals after preparation. Wait for all three to finish before reporting.

    python -m pip install -r requirements-wids.txt
    python -m training.wids_cv prepare
    python -m training.wids_nested graph
    python -m training.wids_nested cat
    python -m training.wids_nested xgb
    python -m training.wids_nested report
    python -m evaluation.wids_nested_audit

Use a clean working copy to preserve earlier runs. Leave Python assertions enabled. The audit checks original input hashes, alignment by ID, metadata values, connectivity ordering, group separation and all exported decisions. Participant predictions and intermediate scores stay under data/wids_nested_v1. Numeric classes 1 and 0 denote ADHD and Other/None, respectively. Keep source records and individual predictions private.
