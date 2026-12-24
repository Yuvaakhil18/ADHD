# ADHD-200 diagnostic audit

Source material includes results_real/RUN_REPORT.md, configs/config_real_full.yaml and preprocessed Athena AAL regional series. No raw MRI processing or new tuning. All metrics here concern research classification.

1. All 502 development IDs matched site records, consolidated diagnosis, time series and recomputed matrices. DX 0 gives 280 controls. DX 1, 2 and 3 give 126, 8 and 88 ADHD participants.
2. Always predicting control gives 55.8%. Test HC/ADHD counts were 62/39, 58/43, 56/44, 54/46 and 50/50. See balance.csv for training counts.
3. Seed 42 regenerated the grouped folds. Each ID tested exactly once without training overlap. Reviewed subject-level Pearson and shrinkage, training-only scaling, tangent reference, supervised selection and graph pretraining in the audited pipelines. Original site screening used combined metadata. Recomputing eligibility on development alone retained the same sites. Many exploratory comparisons on these folds can make winning development scores optimistic.
4. Of 973 records, reserve 197 competition participants. The remaining 776 became 724 after QC, 580 after site eligibility, 574 with usable series and 502 after requiring 100 frames. All 72 lost at this cutoff were OHSU (38 HC and 34 ADHD). This changes site coverage. The original combined accounting was 973 minus 26 unmapped, 67 QC and 152 site exclusions, leaving 728. Of 154 unavailable training series, 148 were competition records and six header-only. Only first runs entered analysis. 157 extra runs were excluded.
5. No missing, constant, duplicate, nonfinite or asymmetric development matrices. All matched source Pearson values and shrinkage cache within numerical tolerance. The shared ordered 116 AAL header is in atlas_order.json. Anatomical localization was not independently verified. Pearson diagonal ones are omitted from 6,670 edges and zeroed in graphs.
6. Grouped site prediction reached 97.4% vs 38.0% largest site. ADHD prevalence was 40.3%, 27.5%, 48.8%, 54.2% for sites 1,3,4,5. Tangent ADHD recall was 57.1%, 4.5%, 40%, 85.4%. Site association alone cannot identify scanner causality. See breakdown.csv for all fold, site and pooled metrics.
7. All 50 original fold metrics reproduced to rounding. Fresh classical, tangent and enriched refits plus checkpoint replay for seven graph configurations changed zero classes. Largest probability difference 0.00000108. Original graph training was not repeated from scratch. Five-fold mean accuracy ± sample SD was 56.16 ± 3.73 percentage points for original GT, 60.94 ± 5.58 enriched and 66.51 ± 8.72 tangent.
8. At 0.5, pooled development TN/FP/FN/TP and ROC-AUC were 160/120/100/122 and .583 for original GT, 177/103/93/129 and .621 enriched, 193/87/81/141 and .682 tangent. Original GT predicted no ADHD in fold 0 and 90 of 100 in fold 4. See calibration.csv for reliability bins.

## Locked competition evaluation

Development-only refits, fixed 0.5 threshold. File hashes and settings in independent/protocol.json and freeze.json. Prediction digest saved before scoring. IDs and exact time series disjoint. This is a previously unscored same-site subset with public labels and prior metadata inspection, not prospective blinded validation. Excluded 25 permission flags, 69 outside eligible sites and 11 QC failures. Remaining 49 Peking, 8 KKI and 35 NYU included 49 ADHD and 43 HC. Full metrics in independent/metrics.csv. Predictions are private. Class 1 denotes ADHD.

Model | Correct | Accuracy (95% Wilson interval) | TN/FP/FN/TP | ROC-AUC | Brier | ECE
---|---|---|---|---|---|---
Tangent logistic |56/92|60.9% (50.7–70.2%)|35/8/28/21|.687|.235|.121
Enriched GT |53/92|57.6% (47.4–67.2%)|28/15/24/25|.571|.248|.104
Development majority |43/92|46.7% (36.9–56.9%)|43/0/49/0|.500|.257|.090

Intervals assume independent participants and omit site clustering. The three-correct difference does not establish superiority. Keep this test closed. Next diagnostic is a development-only within-site label permutation test with fixed folds and fixed tangent pipeline. Compare true pooled and within-site AUC against the permuted distribution.

## Reproduction

Use a separate working copy containing original inputs, caches, splits, checkpoints and predictions, without results_locked_audit. From project root in the existing .venv_repro environment run in order. The last three stages intentionally refuse to overwrite frozen outputs.

    python -m evaluation.development_checks
    python -m evaluation.locked_reproduction scores
    python -m evaluation.locked_reproduction classic
    python -m evaluation.locked_reproduction replay
    python -m evaluation.locked_reproduction enriched
    python -m evaluation.frozen_competition lock
    python -m evaluation.frozen_competition infer
    python -m evaluation.frozen_competition score
