"""Development comparison of PLV GraphSAGE and a fixed probability blend."""
import numpy as np
import pandas as pd
import torch
from scipy.signal import hilbert
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits
from training.enriched_models import MeanSAGE, fit
from evaluation.development_checks import ids, y, site, folds, dest

def graph(ts):
    phase = np.exp(1j*np.angle(hilbert(ts-ts.mean(0), axis=0)))
    plv = np.abs(phase.conj().T @ phase)/len(ts)
    np.fill_diagonal(plv,0)
    mask = plv >= np.partition(plv,-15,axis=1)[:, -15,None]
    return plv, mask | mask.T

def predict(train, test, seed):
    assert set(ids[train]).isdisjoint(ids[test])
    torch.manual_seed(seed)
    mean = nodes[train].mean(0)
    scale = nodes[train].std(0).clip(min=1e-6)
    def transform(index):
        return torch.tensor((nodes[index]-mean)/scale,dtype=torch.float32)
    model = MeanSAGE(nodes.shape[-1])
    fit(model, [(transform(train),adj[train])], y[train], seed)
    model.eval()
    with torch.no_grad():
        return model(transform(test),adj[test])[0].softmax(1)[:,1].numpy()

torch.set_num_threads(1)
with threadpool_limits(limits=1):
    prior=pd.read_csv(dest/'nested_threshold_predictions.csv',dtype={'subject_id':str}).set_index('subject_id',verify_integrity=True)
    eligible=np.isin(ids,prior.index)
    assert eligible.sum()==len(prior)==501 and len(set(ids))==len(ids)
    matrices,edges=zip(*(graph(np.load(f'data/timeseries/{s}.npy').astype(float)) for s in ids))
    extra=np.load('results_enriched/nodes.npz')
    assert np.array_equal(ids,extra['ids'])
    nodes=np.concatenate([np.stack(matrices),extra['v']],axis=2).astype('float32')
    adj=torch.tensor(np.stack(edges))
    parts=[]
    for k,fold in enumerate(folds):
        train,test=[np.array(fold[key])[eligible[fold[key]]] for key in ('train','test')]
        inner=StratifiedGroupKFold(3,shuffle=True,random_state=42+k)
        p=np.full(len(train),np.nan)
        for j,(a,b) in enumerate(inner.split(train,site[train]*10+y[train],ids[train])):
            p[b]=predict(train[a],train[b],100*k+j)
        assert np.isfinite(p).all()
        threshold=max(np.arange(30,71)/100,key=lambda t:(balanced_accuracy_score(y[train],p>=t),-abs(.5-t)))
        result=prior.loc[ids[test]].copy()
        assert (result.fold==k).all() and np.array_equal(result.label,y[test])
        result['sage']=predict(train,test,100*k+3)
        result['sage_threshold']=threshold
        result['blend']=.75*result.p_adhd+.25*result.sage
        result['blend_threshold']=.75*result.threshold+.25*threshold
        parts.append(result)
        print('fold',k,threshold,flush=True)
    data=pd.concat(parts,verify_integrity=True)
    assert len(data)==501
    data.to_csv(dest/'plv_sage_predictions.csv')
    rows=[]
    for scope,g in [('all',data),('KKI',data[data.site==3]),*data.groupby('fold')]:
        for name,cut in [('p_adhd','threshold'),('sage','sage_threshold'),('blend','blend_threshold')]:
            pred=g[name]>=g[cut]
            rows.append([scope,name,len(g),sum(pred==g.label),sum(pred&(g.label==1)),sum(pred&(g.label==0)),roc_auc_score(g.label,g[name])])
    metrics=pd.DataFrame(rows,columns=['scope','model','n','correct','tp','fp','auc'])
    metrics.to_csv(dest/'plv_sage_metrics.csv',index=False)
    print(metrics.head(6))
