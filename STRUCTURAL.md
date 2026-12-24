# Structural MRI and functional connectivity comparison

This optional experiment uses the 502 development participants only. The input is derived structural MRI measurements, not raw T1 images. Regional data files and all participant outputs stay local. Follow the ADHD-200 access, usage and acknowledgment terms. [Neuro Bureau](https://neurobureau.projects.nitrc.org/ADHD200/) and [official FreeSurfer 5.3 archive listing](https://s3.amazonaws.com/fcp-indi?list-type=2&prefix=data/Projects/ADHD200/surfaces/freesurfer/5.3/&delimiter=/).

## Inputs and reproduction

Use the existing Python environment. Requires the original development data/fc_dataset.npz, site phenotypic CSVs in data/raw/aal, results_real and results_loso split files, results_nested_grouped connectivity cache and protocol, and results_fc_probes/tangent reference predictions. From the repository root run the following in order. The two fusion jobs can run concurrently.

    python -m preprocessing.fetch_structural
    python -m preprocessing.structural_table
    python -m training.structural_fusion grouped
    python -m training.structural_fusion loso
    python -m evaluation.structural_audit

The first command requests only aseg.stats, lh.aparc.stats and rh.aparc.stats from the FreeSurfer 5.3 archive for IDs in the development dataset. A separate coverage check of fMRIPrep derivatives found only 365 complete sets. Do not mix releases. No competition test features or predictions enter this experiment.

## Method

The FreeSurfer 5.3 files were complete for 500 participants. Verify internal subject and hemisphere fields, 68 cortical thicknesses, 68 cortical volumes and 14 subcortical volumes. Divide volumes by the individual estimated intracranial volume. Require finite positive measurements and site QC_Anatomical_1 equal to 1. One record failed numerical checks and 22 other complete records lacked an explicit pass. This is a conservative participant-level eligibility rule. The first-run flag does not guarantee that the FreeSurfer reconstruction used only that acquisition. No visual inspection of segmentations was performed.

For the primary comparison, retain 477 participants (267 controls and 210 ADHD) on the original outer assignments. Fit all transforms on training data separately at each level. Use three inner folds or rotate the remaining training sites. Select among anatomical variance shares of 1%, 5%, 20% and 50% by mean inner ROC-AUC. Use balanced logistic regression with C=0.0001 and threshold 0.5 in every branch. Record predictions per participant. A secondary comparison covers all 502 by using the original functional prediction when anatomy is unavailable. The 477-person classifier and the original 502-person classifier have different training sets.

## Exploratory results

| Model | Participants | Grouped accuracy | Mean held-site accuracy |
|---|---:|---:|---:|
| Structural measurements | 477 | 60.0% | 52.1% |
| Tangent functional connectivity | 477 | 66.1% | 53.8% |
| Nested fusion | 477 | 64.4% | 51.3% |
| Original functional benchmark | 502 | 66.5% | 56.1% |
| Fusion with functional fallback | 502 | 64.7% | 51.5% |

These are unweighted means of five grouped folds or four held-out sites. The matched fusion corrected five errors and introduced thirteen in the grouped comparison. Retain the functional benchmark. Scores are exploratory because these development participants have been evaluated repeatedly. The structural experiment uses logistic regression to isolate the additional input's value. It does not measure structural fusion with every neural architecture.

Read results_structural53/checked.csv for audited metrics, audit.csv for eligibility, and the grouped and loso subdirectories for inner choices, figures, fitted parameters and paired results. Keep all these directories out of version control.
