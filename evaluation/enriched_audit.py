"""Audit all eight predictions per participant and compare to each architecture's control."""
import json,sys
import numpy as np
import pandas as pd
from training.enriched_views import root,ids,z,splits
from training.atlas_fusion import aligned
from evaluation.metrics import compute_metrics,summarize
from visualizations.plots import curves,confusion

def audit(scheme):
    dest=root/scheme
    names=[a+n for a in ['gt','sage'] for n in ['_base','_base_aug','_features','_features_aug']]
    rows=[]; changes=[]; sites=[]
    scores={n:np.full(len(ids),np.nan) for n in names}
    for s,k,tr,te in splits():
        if s!=scheme: continue
        with np.load(root/f'{scheme}{k}.npz') as cache:
            assert np.array_equal(ids[tr],cache['ids']) and set(cache['ids']).isdisjoint(ids[te])
            assert np.isfinite(cache['fc']).all() and np.isfinite(cache['v']).all()
        for name in names:
            path=dest/'preds'/name/f'fold{k}.csv'
            assert path.with_suffix('.pt').exists()
            m=json.loads(path.with_suffix('.json').read_text())
            assert m['train']==tr.tolist() and m['test']==te.tolist()
            assert m['augmented']==name.endswith('_aug') and m['features']==('features' in name)
            assert np.isnan(scores[name][te]).all()
            p=aligned(path,te)
            scores[name][te]=p
            rows.append(dict(model=name,fold=k,n=len(te),**compute_metrics(z['y'][te],p)))
    for name,p in scores.items():
        assert np.isfinite(p).all()
        for site in np.unique(z['site']):
            ix=z['site']==site
            sites.append(dict(model=name,site=site,n=int(ix.sum()),**compute_metrics(z['y'][ix],p[ix])))
        ref=name.split('_')[0]+'_base'
        right=(p>=.5)==z['y']
        before=(scores[ref]>=.5)==z['y']
        changes.append(dict(model=name,baseline=ref,fixed=int((right&~before).sum()),lost=int((before&~right).sum())))
    pd.DataFrame(rows).to_csv(dest/'verified.csv',index=False)
    pd.DataFrame(changes).to_csv(dest/'paired.csv',index=False)
    pd.DataFrame(sites).to_csv(dest/'sites.csv',index=False)
    stats=summarize(dest/'preds',dest/'tables')
    print(scheme,stats[['experiment','accuracy','recall_sensitivity','specificity','roc_auc']].to_string(index=False),flush=True)
    figs=dest/'figures'
    figs.mkdir(exist_ok=True)
    for arch in ['gt','sage']:
        out=figs/arch
        out.mkdir(exist_ok=True)
        curves(dest/'preds',[n for n in names if n.startswith(arch)],out)
    for n in names:
        (figs/n).mkdir(exist_ok=True)
        confusion(dest/'preds',n,figs/n)
if __name__=='__main__':
    for s in sys.argv[1:] or ['grouped','loso']: audit(s)
