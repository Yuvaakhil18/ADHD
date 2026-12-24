from pathlib import Path
import json
import numpy as np
import pandas as pd
from training.paired_atlas import ids,z
from training.atlas_fusion import aligned
from evaluation.metrics import compute_metrics
from visualizations.plots import curves,confusion
root=Path('results_run_probes')
scans=pd.read_csv(root/'multi/scans.csv',dtype={'subject_id':str})
repeat=set(scans.loc[scans.reason=='included','subject_id'])
assert repeat<=set(ids)
print('repeat site counts',np.unique(z['site'][np.isin(ids,list(repeat))],return_counts=True))
rows=[]
for scheme in ['grouped','loso']:
    ref=Path('results_fc_probes/tangent')/scheme
    folds=json.loads((ref/'splits.json').read_text())['outer']
    for mode,names in [('multi',['multi']),('dynamic',['dynamic','combined'])]:
        dest=root/mode/scheme
        assert json.loads((dest/'splits.json').read_text())['outer']==folds
        figs=dest/'figures'
        figs.mkdir(exist_ok=True)
        curves(dest/'preds',names,figs)
        for name in names:
            (figs/name).mkdir(exist_ok=True)
            confusion(dest/'preds',name,figs/name)
    for name,folder in [('tangent',ref),('multi',root/'multi'/scheme),('dynamic',root/'dynamic'/scheme),('combined',root/'dynamic'/scheme)]:
        scores=np.full(len(ids),np.nan)
        for k,f in enumerate(folds):
            te=np.array(f['test'])
            assert np.isnan(scores[te]).all()
            p=aligned(folder/'preds'/name/f'fold{k}.csv',te)
            scores[te]=p
            rows.append(dict(scheme=scheme,name=name,fold=k,n=len(te),**compute_metrics(z['y'][te],p)))
        assert np.isfinite(scores).all()
        mask=np.isin(ids,list(repeat))
        sub=compute_metrics(z['y'][mask],scores[mask])
        print(scheme,name,'repeat correct',sub['tn']+sub['tp'],'/',mask.sum())
        rows.append(dict(scheme=scheme,name=name,fold='repeat_pooled',n=mask.sum(),**sub))
d=pd.DataFrame(rows)
d.to_csv(root/'verified_metrics.csv',index=False)
print(d[d.fold!='repeat_pooled'].groupby(['scheme','name'])[['accuracy','recall_sensitivity','specificity','balanced_accuracy','roc_auc']].mean().round(4).to_string())
