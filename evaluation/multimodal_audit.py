"""Verify all multimodal predictions and fitted transforms from local development data."""
from training.multimodal_gt import (root,structural,cohort,inputs,partitions,transform,probabilities,
    modes,seeds,MultimodalGT,z,ids,spectral,upper_triangle,summarize)
from training.atlas_fusion import aligned
from evaluation.metrics import compute_metrics
from visualizations.plots import curves,confusion
import json,numpy as np,pandas as pd,torch
from threadpoolctl import threadpool_limits

site,y=z['site'],z['y']
def main():
    x,good,regions,vol,thick=cohort()
    cov=inputs()
    logs=spectral(cov,np.log)
    rows=[]; paired=[]; sites=[]
    for scheme in ['grouped','loso']:
        dest=root/scheme
        scores={n:np.full(len(ids),np.nan) for n in modes+['fc']}
        for k,tr,te in partitions(scheme,good):
            w=spectral(-.5*logs[tr].mean(0),np.exp)
            tangent=upper_triangle(spectral(w@cov[tr]@w,np.log))
            for n in scores:
                folder=(structural/scheme if n=='fc' else dest)/'preds'/n
                path=folder/f'fold{k}.csv'
                p=aligned(path,te)
                assert np.isnan(scores[n][te]).all()
                scores[n][te]=p
                rows.append(dict(scheme=scheme,model=n,fold=k,seed='average' if n!='fc' else 'reference',n=len(te),**compute_metrics(y[te],p)))
                if n=='fc': continue
                meta=json.loads(path.with_suffix('.json').read_text())
                assert meta['train']==tr.tolist() and meta['test']==te.tolist() and meta['regions']==regions
                with np.load(folder/f'fold{k}_transform.npz') as st:
                    assert np.allclose(w,st['whitener'])
                    for prefix,values in [('a',x[tr]),('t',tangent)]:
                        assert np.allclose(values.mean(0),st[prefix+'mean'])
                        assert np.allclose(values.std(0),st[prefix+'scale'])
                    e,a=transform(te,x,vol,thick,cov,st)
                saved=np.load(folder/f'fold{k}_scores.npy')
                assert np.allclose(saved.mean(0),p,atol=1e-6)
                for seed,ref in zip(seeds,saved,strict=True):
                    net=MultimodalGT(n)
                    net.load_state_dict(torch.load(folder/f'fold{k}_seed{seed}.pt',map_location='cpu',weights_only=True))
                    pred=probabilities(net,e,a)
                    assert np.allclose(pred,ref,atol=1e-6)
                    rows.append(dict(scheme=scheme,model=n,fold=k,seed=str(seed),n=len(te),**compute_metrics(y[te],pred)))
        for n,p in scores.items():
            assert np.array_equal(np.isfinite(p),good)
            for loc in np.unique(site[good]):
                mask=good&(site==loc)
                sites.append(dict(scheme=scheme,model=n,site=loc,n=mask.sum(),**compute_metrics(y[mask],p[mask])))
            if n!='cross':
                b=(p[good]>=.5)==y[good]
                c=(scores['cross'][good]>=.5)==y[good]
                paired.append(dict(scheme=scheme,control=n,fixed=sum(~b&c),lost=sum(b&~c)))
        summarize(dest/'preds',dest/'tables')
        figs=dest/'figures'
        figs.mkdir(exist_ok=True)
        curves(dest/'preds',modes,figs)
        for n in modes:
            (figs/n).mkdir(exist_ok=True)
            confusion(dest/'preds',n,figs/n)
    df=pd.DataFrame(rows)
    df.to_csv(root/'verified.csv',index=False)
    pd.DataFrame(paired).to_csv(root/'paired.csv',index=False)
    pd.DataFrame(sites).to_csv(root/'sites.csv',index=False)
    print(df[df.seed.isin(['average','reference'])].groupby(['scheme','model'])[['accuracy','balanced_accuracy','recall_sensitivity','specificity','roc_auc']].mean().round(4).to_string())
    print(df.groupby(['scheme','model','seed']).accuracy.mean().unstack().round(4))
    print(pd.DataFrame(paired))
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): main()


