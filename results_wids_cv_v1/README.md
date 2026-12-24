# WiDS 2025 development benchmark

Source: https://www.kaggle.com/competitions/widsdatathon2025/data
Use the updated TRAIN_NEW release locally under widsdatathon2025. The four input hashes, predictors and neural configuration are recorded in protocol.json. Kaggle competition terms apply. Keep participant records and predictions private.

## Evaluation design

The target is ADHD (831) versus Other/None (382). The majority baseline always predicts ADHD. An overall accuracy of at least 80% requires 971 correct out of 1,213. All metrics are development estimates from the same five participant folds. Comparisons across model families are exploratory. The competition test labels are unavailable. The data provide no reliable family grouping or independent verification of the original scan processing.

Participant ID joins all tables one to one. Every participant has one complete, unique 19,900-edge vector. Pair names specify the upper triangle for 200 regions. Build symmetric matrices with zero diagonal. Use each full row as a node profile and retain the strongest 20% of absolute edges per participant with their signed weights. The competition supplies connectivity directly.

StratifiedGroupKFold uses diagnosis strata and participant groups with seed 42. Each outer training partition contains 776 fitting participants and a disjoint calibration partition of 194 or 195. The inner split uses seed 42 plus the zero-based fold. All six learners use the same assignments. Inputs for modeling exclude participant ID, Sex_F, study site, MRI location, enrollment year, ethnicity and race. MRI location is used for subgroup reports only. IDs in the fit, calibration and evaluation sets are disjoint. Each participant receives exactly one held-out prediction per configuration.

- Imaging: use standardized edge vectors for logistic regression, linear SVM and MLP. For GCN, GAT and the Graph Transformer, fit the global node scaler on fitting participants. The CPU pilot uses 4 supervised epochs. The Transformer also uses one training-only masked reconstruction epoch. MLP training reached its 60-iteration limit in this run. Bound its log odds to +/-14 before calibration.
- Background: age at scan, handedness, color vision, parenting scores and parental education and occupation. Treat nonpositive ages as missing. Impute with fitting medians, scale on fitting participants, and use regularized logistic regression. Barratt scores enter as numeric measures.
- Questionnaire: background plus all nine SDQ variables, including hyperactivity and related composite scales. This exploratory analysis has symptom overlap with diagnosis. Individual assessment timing and diagnostic independence cannot be established from these files.
- The calibration partition trains a logistic model on standardized scores of the fitted classifiers. Use one input for imaging-only or metadata-only scoring, and two for multimodal late fusion. All decisions use a fixed 0.5 cutoff. The same imaging fits support all three conditions. A high accuracy can coexist with almost zero specificity because ADHD is the majority class.

## Reproduction

From the repository root, use the existing .venv_repro Python 3.13 environment. Execute these modules in order.

    python -m training.wids_cv prepare
    python -m training.wids_cv classical
    python -m training.wids_cv graphs
    python -m training.wids_cv report
    python -m evaluation.wids_diagnostics

The private data/wids_cv_v1 directory contains the exact folds, predictions and scores. Summary accuracy pools held-out participants. Mean and std use the five fold accuracies. Wilson intervals approximate participant sampling uncertainty and omit fold dependence, site clustering and model selection. In paired.csv, gains and losses count changed correct classifications versus corresponding metadata-only models. Paired sign tests are descriptive and unadjusted for multiple comparisons. Location -1 indicates missing scanner information.
