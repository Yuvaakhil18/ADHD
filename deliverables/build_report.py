from pathlib import Path
import csv
from docx import Document
from docx.shared import Inches, Pt, RGBColor

ROOT=Path(__file__).resolve().parents[1]
doc=Document(); sec=doc.sections[0]
sec.top_margin=sec.bottom_margin=Inches(.7)
sec.left_margin=sec.right_margin=Inches(.75)
style=doc.styles['Normal'];style.font.name='Arial';style.font.size=Pt(10)
style.paragraph_format.space_after=Pt(7)
for name in ['Title','Heading 1','Heading 2']:
    doc.styles[name].font.name='Arial';doc.styles[name].font.color.rgb=RGBColor(0,0,0)
def p(text): doc.add_paragraph(text)
def h(text): doc.add_heading(text,1)
def page(title): doc.add_page_break();h(title)
def table(headers,rows):
    t=doc.add_table(rows=1, cols=len(headers));t.style='Light Shading Accent 1'
    for c,v in zip(t.rows[0].cells,headers):c.text=v
    for row in rows:
        for c,v in zip(t.add_row().cells,row):c.text=str(v)
def metrics(path):
    with open(ROOT/path,encoding='utf-8') as f: rows=list(csv.DictReader(f))
    table(['Experiment','Accuracy mean ± SD','F1 mean ± SD','ROC AUC mean ± SD'],[[r['experiment'],r['accuracy'],r['f1'],r['roc_auc']] for r in rows])

doc.add_paragraph('ADHD classification from preprocessed AAL time series',style='Title')
p('Final technical report | Graph Transformer experiments')
h('Abstract')
p('This project evaluates ADHD versus healthy-control classification using functional connectivity derived from ADHD-200 preprocessed Athena AAL regional time series. The primary cohort contains 502 participants and 116 regions. Five baseline models, a Graph Transformer and four ablations were evaluated on participant-grouped folds and on completely held-out scanning sites. The full Graph Transformer achieved mean accuracy 56.2% and ROC-AUC 0.588 in the participant-grouped evaluation; unseen-site accuracy was 53.2% and ROC-AUC 0.541. The implemented pipeline and prediction workflow function, but the results show weak transfer across sites. A cutoff sensitivity experiment is reported separately and does not support a 90% accuracy claim.')
h('Objective and scope')
p('The goal is an experimentally reproducible binary classification project with model comparisons, ablations, metrics, plots and subject-level probabilities. The inputs are already preprocessed regional time series. Raw MRI preprocessing and fresh atlas extraction were not performed locally. The system is a research demonstration and is not clinically validated.')
h('Deliverables')
p('The project includes data preparation and FC construction, graph and model implementations, saved predictions and checkpoints, site audits, cutoff sensitivity results, a self-contained graph-model bundle, inference commands and environment instructions. The presentation accompanies this report.')

page('Data and cohort construction')
p('The loader selects Athena snwmrda session_1/rest_1 AAL derivatives. It reads 116 regional columns after two metadata columns. Phenotype subject IDs are normalized for filename matching. DX 0 is mapped to healthy control; DX 1, 2 and 3 are combined as ADHD. Source labels and sites were verified for all 574 available subjects.')
table(['Stage','Participants'],[['Phenotype manifest',973],['Excluded for quality flag',67],['Excluded for unknown diagnosis',26],['Excluded by site class counts',152],['Eligible phenotype rows',728],['No matching time series',154],['Matched regional series',574],['Excluded below 100 time points',72],['Primary cohort',502]])
p('The primary cohort has 280 controls and 222 ADHD participants. A site is eligible only if both classes meet the configured count rule. The time-point threshold is a study choice; all excluded short scans belong to site 6.')
table(['Site','Controls','ADHD','Total'],[[1,114,77,191],[3,58,22,80],[4,21,20,41],[5,87,103,190]])
p('No duplicate subject IDs or identical FC matrices were found. FC matrices are finite and symmetric. These checks establish internal consistency, not clinical validity or absence of all imaging artifacts.')

page('Methods and evaluation')
p('Pearson correlations between regional time series produce one 116 by 116 connectivity matrix per subject. Fisher transformation is disabled in the primary run. Node features are FC rows with diagonal entries removed. Edges retain the strongest 30% by absolute correlation, preserving signed values. GCN uses absolute adjacency for normalization; GAT uses connectivity as its attention mask.')
p('The Graph Transformer uses dimension 32, four attention heads, two layers and dropout 0.1 in the reduced search. It includes edge representations and a CLS readout. Training-only denoising pretraining reconstructs node and adjacency information. Ablations remove pretraining, edge embeddings or the CLS token, or replace profile features with node identity in the edge-only configuration.')
p('Classical baselines use the unique upper-triangle FC edges. Logistic Regression, linear SVM and MLP use training-fitted scaling. The GCN, GAT and Transformer use training-fitted graph-feature scaling. Model choices use one inner validation split per outer fold; this is not full nested cross-validation. The graph-model search was reduced to learning rate 0.001 and dimension 32 for the deadline.')
p('Five participant-grouped folds share identical splits across experiments. A separate four-fold leave-one-site-out evaluation excludes each test site entirely from training. Pretraining, fitting and scaling use training participants only. Outer test subjects supply the final predictions. Reported table means and standard deviations are across folds, not confidence intervals.')
p('Accuracy, precision, sensitivity, specificity, F1 and ROC-AUC are calculated at a fixed 0.5 classification threshold. Confusion matrices and ROC and precision-recall curves are generated from out-of-fold predictions. Class probabilities are model scores and have not received independent calibration validation.')

page('Participant grouped results')
metrics('results_real/tables/summary_mean_std.csv')
p('The no-CLS ablation has the highest mean accuracy, 60.5%; the no-pretraining variant has the highest mean ROC-AUC, 0.637. The full Graph Transformer does not outperform every comparator. No significance test establishes superiority. All ten models have five prediction files and exactly 502 unique out-of-fold subjects.')
doc.add_picture(str(ROOT/'results_real/figures/fig17_ablation.png'),width=Inches(5.5))
p('Figure 1. Primary ablation comparison. Error bars are fold standard deviations.')

page('Unseen site evaluation')
metrics('results_loso/tables/summary_mean_std.csv')
p('Each site contributes one outer test fold; test sizes range from 41 to 191. The full Graph Transformer has mean balanced accuracy 0.507, near chance. Site 3 accuracy of 71.3% accompanies ADHD sensitivity of only 4.5%. The model predicts ADHD for only 3.8% of that site. This illustrates why accuracy is insufficient when class proportions vary.')
p('Edge-only has the highest mean balanced accuracy among the tested variants, 0.594, and ROC-AUC 0.577. An all-control classifier reaches 55.8% pooled accuracy on this cohort with zero ADHD sensitivity. These experiments show weak unseen-site performance and do not establish reliable diagnostic utility.')
p('The participant-grouped site audit also found weak site-3 performance across models. Those within-site observations alone do not isolate the cause; the explicit unseen-site experiment confirms that transfer remains a problem.')

page('Cutoff sensitivity and improvement study')
p('A bounded exploratory classifier used balanced Logistic Regression, training-only edge selection and scaling. Candidate edge counts were 100, 500 and all; C values were 0.001 and 0.01. Inner leave-one-training-site-out balanced accuracy selected settings. Each outer test site remained excluded from fitting and tuning. Because the study was motivated by previously observed results, independent confirmation is still required.')
table(['Evaluation','Accuracy','Balanced accuracy','ROC AUC'],[['100 time points / original sites','0.513','0.509','0.538'],['70 time points / same four test sites','0.576','0.563','0.608'],['70 time points / all five test sites','0.569','0.561','0.591'],['New site 6 alone','0.542','0.553','0.526']])
p('Lowering the cutoff retains 574 subjects by adding 38 controls and 34 ADHD participants from site 6. Recomputed FC values for the original 502 participants matched the saved matrices. The comparison changes both scan eligibility and training-site composition. It cannot isolate scan length as the cause of the change or establish an optimal threshold. The original 502-person analysis remains primary.')
p('The selected classifier did not establish a useful improvement on the original cohort. The expanded-cohort average improves but results are uneven by site, and site 6 remains weak. No tested setting supports a 90% accuracy claim.')

page('Reusable inference and reproducibility')
p('The exported full-Transformer fold-0 bundle contains weights, model architecture, graph settings, fitted scaling values, input requirements and training-subject provenance. Export verifies that the bundle reproduces all 101 saved held-out predictions. Prediction consumes a CSV with subject_id and timeseries_path, and requires Athena AAL 116-region order. It supports compatible NPY series and original AAL .1D files, validates shape and scan length, and outputs class and both probabilities.')
p('The bundle represents one verified cross-validation fold. It is not a final model trained on all subjects. Predictions flag IDs seen in its training data so demonstration examples cannot be mistaken for independent evaluation. New subjects must follow the same preprocessing and ROI ordering; array shape alone cannot verify anatomical ordering.')
p('Use REPRODUCE.md and deliverables/INFERENCE.md for exact commands. The supplied dependency list and environment snapshots record the tested Python 3.13 environment. Fresh-environment checks and their scope are recorded in deliverables/REPRODUCIBILITY.md. Reproducing checkpoint predictions does not constitute a repeat of every long training run.')
h('Limitations and conclusions')
p('The implemented experiment satisfies the computational workflow, comparison and output requirements. Scientific performance remains modest, with unstable sensitivity across sites and no independent clinical validation. No foundation-model status is established by within-cohort pretraining. Future work should examine site-specific acquisition and preprocessing, training-only harmonization, additional cohorts and independent external validation.')
h('References and source records')
p('ADHD-200 Preprocessed documentation: https://preprocessed-connectomes-project.org/adhd200/ . Bellec et al., The Neuro Bureau ADHD-200 Preprocessed repository, NeuroImage 144 (2017), 275–286. Pipeline and dataset citations should accompany use.')
p('Brain Network Transformer reference implementation: https://github.com/Wayfear/BrainNetworkTransformer . The present local architecture is not claimed as an exact reproduction of that repository or its published results.')
p('Project evidence: results_real, results_loso and results_sensitivity tables, split JSON files, configurations and saved predictions. Synthetic demonstrations and bundled older checkpoints are excluded from the reported real-data results.')
doc.save(ROOT/'deliverables/ADHD_Final_Report.docx')
