# Longer enriched Graph Transformer study

This study uses the 502 development participants, the previously saved five grouped folds, and four leave-one-site-out folds. It never loads the competition holdout. Input is the original connectivity profile plus nine regional descriptors from results_enriched/nodes.npz. No augmented views are used. The two-layer, two-head Graph Transformer has hidden dimension 16, a CLS token and signed edge bias. No old model weights are read.

## Reproduce from the project root

Use the existing reproduction environment. The first two commands may run concurrently, then run the audit. Use a new output directory in the training script for a clean rerun because completed fold JSON files are skipped on resume.

    python -m training.long_enriched scratch
    python -m training.long_enriched ssl
    python -m evaluation.long_enriched_audit

The optional long_enriched_loso worker evaluates the same SSL held-site jobs in reverse. It is unnecessary for a sequential rerun.

## Protocol

- Three matched seed schedules start at 45, 145 and 245, with 10 times the zero-based fold number added. Fold assignments and validation IDs are identical across arms and seeds.
- Within the outer training participants, reserve one approximately 20% participant-grouped validation split stratified by diagnosis and site where feasible. Even for held-site evaluation this validation set comes only from the remaining sites. It is an internal validation split, not a second leave-one-site-out evaluation.
- Learn scaling on the inner fit subset. The SSL arm also learns a denoising node and edge reconstruction objective using only that subset for four epochs. No external data or labels enter reconstruction.
- Select the epoch by class-weighted validation cross-entropy, with a 24-epoch maximum, patience four and a minimum loss improvement of 0.0001. Fine-tuning uses AdamW, learning rate 0.001, weight decay 0.01 and batches of 32.
- Reinitialize and refit scaling, optional pretraining and supervision on all outer training participants. Record weights at epoch four and the selected epoch on the same trajectory. A selected epoch earlier than four is retained. Only then generate outer test probabilities for each prespecified arm. Use a fixed 0.5 classification threshold.
- Each evaluation directory contains verified.csv for per-fold performance, seed_means.csv for per-seed fold means and the separate equal-probability average, between_seeds.csv for variation across seeds, sites.csv for pooled site performance and changes.csv for paired prediction changes. Each seed folder stores predictions, histories, fitted scalers, weights and split indices. The average folder contains averaged probabilities, curves, confusion matrices and tables.

The equal-weight prediction average uses all three seeds and is different from the arithmetic mean of their scores. Test sites receive equal weight in reported held-site means. The same individuals are reused across seeds. Seed variation measures training variability, not population uncertainty. Treat all comparisons as exploratory because these development folds were previously examined.
