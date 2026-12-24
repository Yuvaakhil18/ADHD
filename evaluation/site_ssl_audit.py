"""Rebuild tables from predictions and verify training-only projections."""
import sys
import pandas as pd
import numpy as np
from training.site_ssl import root,ids,site,y,b,json,aligned,compute_metrics
from visualizations.plots import curves,confusion
from pathlib import Path

def audit(mode):
    rows=[]
    names=['control','projected'] if mode=='site' else ['scratch','original','masked']
    for scheme,source in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/mode/scheme
        folds=json.loads((dest/'splits.json').read_text())['outer']
        assert folds==json.loads(Path(source,'splits.json').read_text())['outer']
        b.check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            if mode=='site':
                basis=np.load(dest/f'basis{k}.npy')
                x=np.load(Path('results_atlas_exploratory')/scheme/f'aal{k}.npy').astype(float)
                reduced=x[tr]-(x[tr]@basis.T)@basis
                means=np.stack([reduced[site[tr]==s].mean(0) for s in np.unique(site[tr])])
                assert np.max(np.abs(means-means.mean(0)))<1e-8
            for name in names:
                path=dest/'preds'/name/f'fold{k}.csv'
                p=aligned(path,te)
                meta=json.loads(path.with_suffix('.json').read_text())
                if mode=='ssl':
                    assert len(meta['pretrain_loss'])==(0 if name=='scratch' else 3)
                    assert np.isfinite(meta['pretrain_loss']).all()
                    assert (dest/f'{name}{k}.pt').is_file()
                rows.append(dict(scheme=scheme,model=name,fold=k,n=len(te),**compute_metrics(y[te],p)))
        figs=dest/'figures'
        figs.mkdir(exist_ok=True)
        curves(dest/'preds',names,figs)
        for name in names:
            (figs/name).mkdir(exist_ok=True)
            confusion(dest/'preds',name,figs/name)
    df=pd.DataFrame(rows)
    df.to_csv(root/mode/'verified.csv',index=False)
    print(df.groupby(['scheme','model'])[['accuracy','balanced_accuracy','recall_sensitivity','specificity','roc_auc']].mean().round(4).to_string())
if __name__=='__main__': audit(sys.argv[1])
