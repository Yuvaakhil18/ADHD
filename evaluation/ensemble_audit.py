"""Verify prediction alignment and compare calibration with equal averaging."""
from training.crossfit_ensemble import root, folds, ids, z, y, output, summarize, names
from visualizations.plots import curves, confusion
import numpy as np
import pandas as pd

for k,f in enumerate(folds):
    te = np.array(f['test'])
    scores = []
    for model in ['gt_full','gat','logreg']:
        d = pd.read_csv(f'results_real/preds/{model}/fold{k}.csv',dtype={'subject_id':str})
        assert np.array_equal(d.subject_id,ids[te]) and np.array_equal(d.y_true,y[te])
        scores.append(d.y_prob)
    output(root,'original_mean',k,z,te,np.mean(scores,axis=0),dict(models=['gt_full','gat','logreg'],weights='equal'))
    inner = pd.read_csv(root/f'inner{k}.csv',dtype={'subject_id':str})
    assert np.array_equal(inner.subject_id,ids[f['train']])
    for model in names+['platt_lr','platt_gt','platt_gat','mean','original_mean','stack']:
        d = pd.read_csv(root/'preds'/model/f'fold{k}.csv',dtype={'subject_id':str})
        assert np.array_equal(d.subject_id,ids[te]) and np.array_equal(d.y_true,y[te])
        assert d.p_adhd.between(0,1).all() and np.allclose(d.p_adhd+d.p_healthy_control,1)
        assert np.allclose(d.p_adhd,d.y_prob) and np.array_equal(d.predicted_class,d.y_prob>=.5)
s = summarize(root/'preds',root/'tables')
print(s[['experiment','accuracy','recall_sensitivity','specificity','roc_auc','brier']].to_string(index=False))
figs = root/'figures'
figs.mkdir(exist_ok=True)
curves(root/'preds',['gt','platt_gt','lr','mean','original_mean','stack'],figs)
for name in s.experiment:
    folder = figs/name
    folder.mkdir(exist_ok=True)
    confusion(root/'preds',name,folder)
