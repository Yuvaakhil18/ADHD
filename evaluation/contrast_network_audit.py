"""Recompute paired fold, site and pooled error differences from CSV predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from training.paired_atlas import ids,z
from training.atlas_fusion import aligned
from training.splits import check_no_leakage
from evaluation.metrics import compute_metrics
from visualizations.plots import curves,confusion
root=Path('results_contrast_network')
rows=[];sites=[];changes=[]
for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
    folds=json.loads(Path(folder,'splits.json').read_text())['outer']
    check_no_leakage(folds,ids)
    p={}
    for branch,names in [('network',['control','networks','combined']),('contrast',['scratch','supcon'])]:
        dest=root/branch/scheme
        assert json.loads((dest/'splits.json').read_text())['outer']==folds
        figs=dest/'figures'
        figs.mkdir(exist_ok=True)
        for name in names:
            d=Path('results_site_ssl/ssl')/scheme if name=='scratch' else dest
            p[name]=np.full(len(ids),np.nan)
            for k,f in enumerate(folds):
                te=f['test']
                path=d/'preds'/name/f'fold{k}.csv'
                q=aligned(path,te)
                assert np.isnan(p[name][te]).all()
                p[name][te]=q
                m=json.loads(path.with_suffix('.json').read_text())
                if name=='supcon':
                    assert len(m['loss_ce_contrast'])==4 and np.isfinite(m['loss_ce_contrast']).all()
                    assert (dest/f'fold{k}.pt').exists()
                if branch=='network': assert sum(m['sizes'])==116 and len(m['sizes'])==7
                rows.append(dict(scheme=scheme,model=name,fold=k,n=len(te),**compute_metrics(z['y'][te],q)))
            assert np.isfinite(p[name]).all()
            for s in np.unique(z['site']):
                ix=z['site']==s
                sites.append(dict(scheme=scheme,model=name,site=s,n=int(sum(ix)),**compute_metrics(z['y'][ix],p[name][ix])))
            if name!='scratch':
                (figs/name).mkdir(exist_ok=True)
                confusion(dest/'preds',name,figs/name)
            if name!=names[0]:
                before=(p[names[0]]>=.5)==z['y']
                after=(p[name]>=.5)==z['y']
                changes.append(dict(scheme=scheme,model=name,reference=names[0],fixed=sum(~before&after),lost=sum(before&~after)))
        curves(dest/'preds',[n for n in names if n!='scratch'],figs)
for title,records in [('verified',rows),('sites',sites),('paired',changes)]:
    pd.DataFrame(records).to_csv(root/f'{title}.csv',index=False)
print(pd.DataFrame(rows).groupby(['scheme','model'])[['accuracy','balanced_accuracy','recall_sensitivity','specificity','roc_auc']].mean().round(4).to_string())
print(pd.DataFrame(changes).to_string(index=False))
print(pd.DataFrame(sites).query('site==3 and scheme=="grouped"')[['model','tn','fp','fn','tp']].to_string(index=False))
