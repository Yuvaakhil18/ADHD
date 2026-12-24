# AAL tangent and Graph Transformer hybrid

This is a development experiment on 502 participants. The official competition test files are outside this workflow. No prior model weights are loaded for training. Earlier predictions are used only for numerical control checks.

## Reproduction

From the project root in the reproduction environment with the existing FC, enriched descriptor and shrinkage caches, run the first two commands in separate terminals, followed by the audit. The runs write into results_hybrid_nested.

    python -m training.hybrid_nested grouped
    python -m training.hybrid_nested loso
    python -m evaluation.hybrid_audit

## Method

- Keep the existing five participant folds and four held-out sites. Within each outer training set, use three participant-grouped validation folds or rotate the three remaining training sites as validation sites. Never split windows as participants.
- Train a fresh two-layer enriched Graph Transformer for four epochs per split. Each fit learns scaling from its own training participants. Use 116 connectivity values and nine statistical and spectral descriptors per region. Use the previous matched supervised schedule, with no augmentation or pretraining. Seed is 45 plus ten times the outer fold index.
- Produce a 16-dimensional CLS vector and a 112-dimensional representation obtained by pooling regional states onto seven fixed orthonormal directions. This adapts the projection and aggregation in [BrainNetworkTransformer cluster.py](https://github.com/Wayfear/BrainNetworkTransformer/blob/8a588aadad0166209269fa114e5df4e42209e207/source/models/BNT/ptdec/cluster.py) and [dec.py](https://github.com/Wayfear/BrainNetworkTransformer/blob/8a588aadad0166209269fa114e5df4e42209e207/source/models/BNT/ptdec/dec.py). We use QR and the existing encoder directly. Upstream MIT notice in training/BNT_LICENSE.txt. This is an adaptation of pooling only.
- Independently compute the tangent reference from training-only log-mean shrinkage matrices. Standardize the 6,670 off-diagonal tangent values and embedding coordinates on training data. Concatenate scaled blocks with the specified fraction of total feature variance allocated to embeddings. Each branch is trained within the split. The classifier fits the supervised encoder's training embeddings, as in a two-stage representation pipeline. This can overfit within the training partition. Validation and test embeddings always come from encoders that excluded those participants.
- Fit balanced logistic regression with C=0.0001 and threshold 0.5. Select pooling type and embedding share (1%, 10%, 50%) by mean inner ROC-AUC, with ties going to the first protocol entry. Refit from scratch on the full outer training set. The nested arm always includes an embedding. The separate tangent control has zero embedding weight. Fixed 10% comparisons are secondary and must not be selected using outer scores.
- Compare means across outer folds or across sites. Accuracy and AUC can move in different directions. Inspect verified.csv, changes.csv, sites.csv, tables and figures in each scheme directory. Per-fold JSON records contain index sets and inner scores. The audit checks each held-out probability against a replay using the saved encoder, scalers, pooling and regression parameters.
- This is a single seed schedule and a repeatedly examined cohort. A small numerical change does not establish independent generalization. Keep the official test sealed until the final protocol is fixed.
