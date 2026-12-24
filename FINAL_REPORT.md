# ADHD classification from preprocessed Athena AAL time series

## Inputs and implemented workflow

The project uses downloaded ADHD-200 Athena AAL regional time series, not locally preprocessed raw MRI scans. The loader selects session_1/rest_1 snwmrda AAL derivatives and reads 116 regional columns after two metadata columns. Pearson correlations produce 116-by-116 functional-connectivity matrices. Graph construction, five baseline families, a Graph Transformer and four ablations are implemented.

The primary cohort contains 502 participants: 280 controls and 222 ADHD. From 973 phenotype rows, 67 were excluded for QC, 26 for diagnosis, and 152 for site class counts. Of the remaining 728, 154 lacked matching time series and 72 fell below 100 time points. Those 72 are all from site 6. See `results_real/RUN_REPORT.md` for retained site counts.

## Primary evaluation

All ten experiments completed five participant-grouped folds and a separate four-fold leave-one-site-out evaluation. Within each outer training fold, a single validation split controlled settings/stopping. The graph-model search was reduced to learning rate 0.001 and embedding size 32. Probabilities, class predictions and subject IDs are saved per fold. The outputs passed subject coverage and outer split checks.

The full Graph Transformer reached mean ROC-AUC 0.588 and accuracy 0.562 on participant-grouped folds. On unseen sites, its mean ROC-AUC was 0.541 and balanced accuracy 0.507. Edge-only had the highest unseen-site mean balanced accuracy among those variants, 0.594. This does not establish reliable generalization, clinical utility, or foundation-model status. All-control pooled accuracy is 55.8%, which illustrates why accuracy alone is insufficient.

## Investigation and bounded improvement study

The FC data are finite, symmetric and contain no identical subject matrices. The 574 available subjects' diagnosis mappings and site assignments were checked against the source phenotype table; all matched after numeric diagnosis parsing. Classical feature scaling is fitted inside training pipelines. Graph feature scaling is fitted on training subjects. The raw-volume filtering settings are not executed on the supplied precomputed time-series path.

An additional exploratory model used balanced logistic regression with training-only univariate edge selection and scaling. Candidate edge counts were 100, 500 and all; regularization C values were 0.001 and 0.01. Inner leave-one-training-site-out balanced accuracy selected settings independently for each outer held-out site. The prediction threshold remained 0.5. No outer test labels selected the candidate settings. The study itself was motivated by previously observed results, so its findings require independent confirmation.

At 100 time points, the new model's mean unseen-site accuracy/balanced accuracy/AUC were 0.513/0.509/0.538. This did not establish a useful improvement over the original models.

## Time-point sensitivity

Lowering the cutoff to 70 retains 574 participants and adds site 6 (38 controls and 34 ADHD). No other FC quality rule changed, and recomputed FC values for the original 502 participants matched their saved matrices. On the same four original test sites, the exploratory model's mean accuracy/balanced accuracy/AUC changed to 0.576/0.563/0.608. On newly included site 6, AUC was 0.526 and balanced accuracy 0.553. Averaging all five test sites gives accuracy 0.569, balanced accuracy 0.561 and AUC 0.591.

This comparison changes training-site composition as well as scan length eligibility. It cannot isolate an effect of scan length or prove 70 is the optimal cutoff. Performance changes were uneven across sites. Keep the original 502-person analysis primary and report this as sensitivity analysis. No result supports 90% accuracy.

## Deliverables

- `results_real/`: primary five-fold metrics, predictions, figures and site audit.
- `results_loso/`: unseen-site metrics, predictions, figures and report.
- `results_sensitivity/`: expanded cohort manifest, selected inner settings, site metrics and predictions.
- `REPRODUCE.md`: exact commands and environment guidance.

The main remaining limitation is weak, unstable unseen-site prediction. Further harmonization or model changes need training-only selection and a new independent evaluation before stronger claims. Bundled synthetic examples and older checkpoints are not evidence for these real-data results.
