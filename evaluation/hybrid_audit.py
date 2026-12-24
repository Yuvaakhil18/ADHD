"""Recompute held-out predictions from the saved outer-fit parameters."""
from training.hybrid_nested import root,base,grid,ids,site,source,y,z,splits,spectral,upper_triangle,aligned,summaries
from pathlib import Path
import json,sys,torch
import numpy as np
import pandas as pd
from scipy.special import expit
from evaluation.metrics import compute_metrics
from threadpoolctl import threadpool_limits
from visualizations.plots import curves,confusion

def audit(scheme):
    dest=root/scheme
    names=['control','cls','bnt','nested']
    cov=np.load('results_nested_grouped/connectivity.npz')['shrinkage'].astype(float)
    logs=spectral(cov,np.log)
    nodes,adj=base.build_graphs(z['fc'],base.cfg['graph'])
    v=np.load(source/'nodes.npz')['v']
    rows=[]; sites=[];changes=[]
    scores={name:np.full(len(ids),np.nan) for name in names}
    for s,k,tr,te in splits():
        if s!=scheme: continue
        with np.load(dest/f'scalers{k}.npz') as st:
            w=st['whitener']
            assert np.allclose(w,spectral(-.5*logs[tr].mean(0),np.exp))
            assert np.allclose(st['mu'],v[tr].mean((0,1))) and np.allclose(st['mean'],nodes[tr].mean())
            x=np.concatenate([(nodes[te]-st['mean'].item())/st['std'].item(),(v[te]-st['mu'])/st['sd']],axis=-1)
            model=base.build_model('gt_full',125,base.cfg['model'])
            model.load_state_dict(torch.load(dest/f'gt{k}.pt',map_location='cpu',weights_only=True))
            reps,c=summaries(model,x,adj[te],45+10*k)
            assert np.allclose(c.numpy(),st['centers'])
            reps['tangent']=upper_triangle(spectral(w@cov[te]@w,np.log))
            for n in reps: reps[n]=(reps[n]-st[n+'_mean'])/st[n+'_scale']
        for name in names:
            path=dest/'preds'/name/f'fold{k}.csv'
            meta=json.loads(path.with_suffix('.json').read_text())
            assert meta['train']==tr.tolist() and meta['test']==te.tolist()
            assert sorted(i for f in meta['inner'] for i in f['val'])==sorted(tr)
            for f in meta['inner']:
                assert sorted(f['train']+f['val'])==sorted(tr)
                if scheme=='loso': assert set(site[f['train']]).isdisjoint(site[f['val']])
            choice=grid[np.argmax(np.mean(meta['inner_auc'],axis=0))]
            assert choice==tuple(meta['chosen'])
            pool,r=meta['used']
            if name=='nested': assert (pool,r)==choice
            t=reps['tangent']
            mat=t if not r else np.column_stack([t*np.sqrt(1-r),reps[pool]*np.sqrt(r*t.shape[1]/reps[pool].shape[1])])
            weights=np.load(path.with_suffix('.npz'))
            replay=expit(mat@weights['coef'][0]+weights['intercept'][0])
            p=aligned(path,te)
            assert np.allclose(p,replay,atol=1e-5),np.max(np.abs(p-replay))
            assert np.isnan(scores[name][te]).all()
            scores[name][te]=p
            rows.append(dict(model=name,fold=k,n=len(te),pool=pool,weight=r,**compute_metrics(y[te],p)))
    figs=dest/'figures'
    figs.mkdir(exist_ok=True)
    curves(dest/'preds',names,figs)
    for name,p in scores.items():
        assert np.isfinite(p).all()
        (figs/name).mkdir(exist_ok=True)
        confusion(dest/'preds',name,figs/name)
        for loc in np.unique(site):
            ix=site==loc
            sites.append(dict(model=name,site=loc,n=int(ix.sum()),**compute_metrics(y[ix],p[ix])))
        old=(scores['control']>=.5)==y
        now=(p>=.5)==y
        changes.append(dict(model=name,fixed=sum(now&~old),lost=sum(old&~now)))
    for file,values in [('verified',rows),('sites',sites),('changes',changes)]:
        pd.DataFrame(values).to_csv(dest/f'{file}.csv',index=False)
    print(scheme,pd.DataFrame(rows).groupby('model')[['accuracy','balanced_accuracy','recall_sensitivity','specificity','roc_auc']].mean().round(4).to_string())
    print(changes)
    print(pd.DataFrame(sites).query('site==3')[['model','tn','fp','fn','tp']])
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for scheme in sys.argv[1:] or ['grouped','loso']: audit(scheme)
