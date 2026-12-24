# Enriched regional features and augmentation

Use the original 502-person AAL development cohort only. Inputs are the existing 116-region time series. The official test release is outside this workflow. The original folds and earlier benchmark predictions remain unchanged.

## Reproduction

Run from the repository root in the existing reproduction environment. Run the first two commands independently. Once both finish, the four model commands can run concurrently. Audit after they finish.

    python -m training.enriched_views features
    python -m training.enriched_views augment
    python -m training.enriched_models sage 0
    python -m training.enriched_models sage 1
    python -m training.enriched_models gt 0
    python -m training.enriched_models gt 1
    python -m evaluation.enriched_audit

The last model argument enables augmentation when set to 1. Original scans are used for epochs 1 and 3. On epochs 2 and 4 the augmented arm uses one reproducible random 90% contiguous crop plus Gaussian noise scaled to 5% of each region's cropped SD. Graphs and features are recomputed on that view. No training view crosses a fold boundary. Only the original scans are evaluated. Standardization is fitted using original training participants exclusively.

## Model and input details

GraphSAGE uses three mean-aggregation layers with a 32-dimensional hidden representation, binary neighborhoods from the strongest 30% of absolute correlations, and global mean pooling. The compact Graph Transformer uses two layers, two heads, a 16-dimensional representation, signed edge bias and a CLS token. Both are supervised from scratch for four epochs at a fixed seed per fold. This is a limited screening experiment, not a replication of any published model. Changing the input dimension changes the initial parameter draw even with the same seed.

Both models start with a region's 116-entry connectivity profile. Enriched inputs add nine regional descriptors listed in protocol.json. Frequencies use the site repetition times reported in [Spec-RWKV, ADHD-200 acquisition table](https://www.mdpi.com/2076-3425/16/5/455). These are site defaults, not participant-specific NIfTI header measurements. Spectral features are computed on the available preprocessed signals.

Read grouped and loso separately. Accuracy is an unweighted mean across participant folds or held-out sites. Each directory contains fold metrics, paired prediction changes, within-site metrics, figures, model states and probability CSVs. Prior exploration of this cohort limits generalization claims. Do not select a final test threshold from these results.
