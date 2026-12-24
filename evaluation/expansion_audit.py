"""Descriptive paired audit only. No selection or threshold changes."""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from evaluation.metrics import compute_metrics
from visualizations.plots import curves,confusion
root=Path('results_expansion')
d=pd.read_csv(root/'cohort.csv',dtype={'subject_id':str})
assert d.subject_id.is_unique
print(pd.crosstab(d.site,d.label))
print(pd.crosstab(d.site,d.quality,dropna=False))
rows=[]
for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
    dest=root/scheme
    folds=json.loads((dest/'splits.json').read_text())['outer']
    orig=json.loads(Path(folder,'splits.json').read_text())['outer']
    preds={}
    for name,path in [('expanded',dest/'preds/expanded'),('baseline',Path('results_fc_probes/tangent')/scheme/'preds/tangent')]:
        n=574 if name=='expanded' else 502
        p=np.full(n,np.nan)
        for k,f in enumerate(folds if n==574 else orig):
            te=f['test']
            v=pd.read_csv(path/f'fold{k}.csv',dtype={'subject_id':str})
            assert np.array_equal(d.subject_id.iloc[te],v.subject_id) and np.array_equal(d.label.iloc[te],v.y_true)
            assert np.isnan(p[te]).all() and np.allclose(v.p_adhd+v.p_healthy_control,1)
            assert np.array_equal(v.predicted_class,v.p_adhd>=.5)
            p[te]=v.p_adhd
        assert np.isfinite(p).all()
        preds[name]=p[:502]>=.5
        for s in np.unique(d.site[:n]):
            i=np.where(d.site[:n]==s)[0]
            rows.append(dict(model=name,scheme=scheme,site=s,n=len(i),**compute_metrics(d.label.iloc[i],p[i])))
    a,b=[preds[m]==d.label.values[:502] for m in ['baseline','expanded']]
    print(scheme,'corrected',sum(~a&b),'lost',sum(a&~b),'both wrong',sum(~a&~b))
    figs=dest/'figures'
    figs.mkdir(exist_ok=True)
    curves(dest/'preds',['expanded'],figs)
    confusion(dest/'preds','expanded',figs)
r=pd.DataFrame(rows)
r.to_csv(root/'site_audit.csv',index=False)
print(r.pivot(index='site',columns=['scheme','model'],values='accuracy').round(3))
print(r.pivot(index='site',columns=['scheme','model'],values='roc_auc').round(3))
