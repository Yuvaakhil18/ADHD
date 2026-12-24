"""Verify a complete scheme, including the predeclared all-seed probability average."""
import json,sys
import numpy as np
import pandas as pd
from training.long_enriched import root,seeds,inner,ids,z,site,y,base,splits
from training.atlas_fusion import aligned
from evaluation.metrics import compute_metrics,summarize
from visualizations.plots import curves,confusion
from pathlib import Path

names=['scratch_four','scratch','ssl_four','ssl']
def selected(losses):
    best=np.inf
    stale=0
    for i,val in enumerate(losses,1):
        assert stale<4
        if val<best-1e-4: best,best_epoch,stale=val,i,0
        else: stale+=1
    assert stale==4 or len(losses)==24
    return best_epoch

def audit(scheme):
    out=root/scheme
    rows=[]; detail=[]; paired=[]
    fs=[f for f in splits() if f[0]==scheme]
    for _,k,tr,te in fs:
        a,b=inner(tr,k)
        preds={n:[] for n in names}
        for seed in seeds:
            for n in names:
                f=out/str(seed)/'preds'/n/f'fold{k}.csv'
                assert f.with_suffix('.pt').exists()
                meta=json.loads(f.with_suffix('.json').read_text())
                assert meta['train']==tr.tolist() and meta['test']==te.tolist()
                assert meta['inner_train']==a.tolist() and meta['validation']==b.tolist()
                assert meta['seed']==seed+10*k
                assert meta['selected']==selected(meta['validation_loss'])
                assert meta['epochs']==(4 if n.endswith('four') else meta['selected'])
                for key in ('pretrain_inner','pretrain_outer'):
                    assert len(meta[key])==(4 if n.startswith('ssl') else 0) and np.isfinite(meta[key]).all()
                p=aligned(f,te)
                if seed==45 and n=='scratch_four':
                    prior=aligned(Path('results_enriched')/scheme/'preds/gt_features'/f'fold{k}.csv',te)
                    assert np.allclose(prior,p,atol=1e-5)
                if meta['selected']==4 and not n.endswith('four'): assert np.allclose(preds[n+'_four'][-1],p)
                preds[n].append(p)
                rows.append(dict(model=n,seed=seed,fold=k,n=len(te),epochs=meta['epochs'],**compute_metrics(y[te],p)))
        for n,values in preds.items():
            p=np.mean(values,axis=0)
            base.output(out/'average',n,k,z,te,p,dict(seeds=seeds,weights='equal',threshold=.5))
            rows.append(dict(model=n,seed='average',fold=k,n=len(te),**compute_metrics(y[te],p)))
    for seed in seeds+['average']:
        path=out/str(seed)
        summarize(path/'preds',path/'tables')
        probs={}
        for n in names:
            p=np.full(len(ids),np.nan)
            for _,k,tr,te in fs:
                assert np.isnan(p[te]).all()
                p[te]=aligned(path/'preds'/n/f'fold{k}.csv',te)
            assert np.isfinite(p).all()
            probs[n]=p
            for s in np.unique(site):
                ix=site==s
                detail.append(dict(seed=seed,model=n,site=s,n=int(ix.sum()),**compute_metrics(y[ix],p[ix])))
        for control,candidate in [('scratch_four','scratch'),('ssl_four','ssl'),('scratch','ssl'),('scratch_four','ssl_four')]:
            aa=(probs[control]>=.5)==y
            bb=(probs[candidate]>=.5)==y
            paired.append(dict(seed=seed,control=control,candidate=candidate,fixed=sum(~aa&bb),lost=sum(aa&~bb)))
    df=pd.DataFrame(rows)
    df.to_csv(out/'verified.csv',index=False)
    pd.DataFrame(detail).to_csv(out/'sites.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'changes.csv',index=False)
    metrics=['accuracy','balanced_accuracy','recall_sensitivity','specificity','roc_auc','f1','precision']
    means=df.groupby(['model','seed'])[metrics].mean()
    means.to_csv(out/'seed_means.csv')
    print(scheme,means.round(4).to_string(),flush=True)
    stats=df[df.seed!='average'].groupby(['model','seed'])[metrics].mean().groupby('model').agg(['mean','std'])
    stats.to_csv(out/'between_seeds.csv')
    print(stats['accuracy'],flush=True)
    figs=out/'average/figures'
    figs.mkdir(exist_ok=True)
    curves(out/'average/preds',names,figs)
    for n in names:
        (figs/n).mkdir(exist_ok=True)
        confusion(out/'average/preds',n,figs/n)
if __name__=='__main__':
    for scheme in sys.argv[1:] or ['grouped','loso']: audit(scheme)
