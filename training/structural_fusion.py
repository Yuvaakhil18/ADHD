"""Nested structural plus AAL tangent probes. No official holdout inputs."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from training.paired_atlas import z,ids,data,digest
from training.fc_probes import spectral,upper_triangle,check_no_leakage,make_inner_splits,output,summarize
from training.atlas_fusion import aligned
from evaluation.metrics import compute_metrics
from preprocessing.structural_table import out
from visualizations.plots import curves,confusion

y,site=z['y'],z['site']
grid=[.01,.05,.2,.5]
def run(scheme):
    assert scheme in ('grouped','loso')
    src=Path('results_nested_grouped')
    protocol=json.loads((src/'protocol.json').read_text())
    assert protocol['subject_order']==ids.tolist() and digest(data)==protocol['data_sha256']
    d=np.load(out/'structural.npz')
    assert np.array_equal(d['ids'],ids) and len(set(ids))==len(ids)==502
    anatomy=d['x']
    assert anatomy.shape==(502,150)
    good=np.isfinite(anatomy).all(1)
    assert np.all(good|np.isnan(anatomy).all(1))
    cov=np.load(src/'connectivity.npz')['shrinkage'].astype(float)
    logs=spectral(cov,np.log)
    src='results_real' if scheme=='grouped' else 'results_loso'
    folds=json.loads(Path(src,'splits.json').read_text())['outer']
    check_no_leakage(folds,ids)
    dest=out/scheme
    dest.mkdir(exist_ok=True)
    metrics=[];paired=[]
    def features(a,b):
        assert set(ids[a]).isdisjoint(ids[b]) and good[np.r_[a,b]].all()
        if scheme=='loso': assert set(site[a]).isdisjoint(site[b])
        w=spectral(-.5*logs[a].mean(0),np.exp)
        t=upper_triangle(spectral(w@cov[np.r_[a,b]]@w,np.log))
        st=StandardScaler().fit(t[:len(a)])
        sa=StandardScaler().fit(anatomy[a])
        u=sa.transform(anatomy[np.r_[a,b]])*np.sqrt(t.shape[1]/anatomy.shape[1])
        return st.transform(t),u,dict(whitener=w,tmean=st.mean_,tscale=st.scale_,amean=sa.mean_,ascale=sa.scale_)
    for k,f in enumerate(folds):
        tr,te=np.array(f['train']),np.array(f['test'])
        tr=tr[good[tr]]
        test=te[good[te]]
        inner=make_inner_splits(tr,y,site,ids,3,.2,42+k,True) if scheme=='grouped' else [
            (tr[site[tr]!=s],tr[site[tr]==s]) for s in np.unique(site[tr])]
        assert sorted(i for _,b in inner for i in b)==sorted(tr)
        def fit(a,t,u,r):
            x=t if r==0 else u if r==1 else np.column_stack([np.sqrt(1-r)*t,np.sqrt(r)*u])
            model=LogisticRegression(C=.0001,class_weight='balanced',solver='liblinear',random_state=45+10*k)
            p=model.fit(x[:len(a)],y[a]).predict_proba(x[len(a):])[:,1]
            return p,model
        scores=[]
        for a,b in inner:
            assert sorted(np.r_[a,b])==sorted(tr)
            t,u,_=features(a,b)
            scores.append([roc_auc_score(y[b],fit(a,t,u,r)[0]) for r in grid])
        best=grid[np.argmax(np.mean(scores,0))]
        t,u,scalers=features(tr,test)
        np.savez(dest/f'fold{k}_scalers.npz',**scalers)
        meta=dict(train=tr.tolist(),test=test.tolist(),inner=[dict(train=a.tolist(),val=b.tolist()) for a,b in inner],
            grid=grid,inner_auc=scores,chosen=best,C=.0001,threshold=.5,seed=45+10*k)
        probs={}
        for name,r in [('fc',0),('anatomy',1),('fusion',best)]:
            p,model=fit(tr,t,u,r)
            output(dest,name,k,z,test,p,dict(meta,anatomical_share=r))
            path=dest/'preds'/name/f'fold{k}.csv'
            probs[name]=aligned(path,test)
            np.savez(path.with_suffix('.npz'),coef=model.coef_,intercept=model.intercept_)
            metrics.append(dict(scope='matched',fold=k,model=name,n=len(test),**compute_metrics(y[test],p)))
        ref=aligned(Path('results_fc_probes/tangent')/scheme/'preds/tangent'/f'fold{k}.csv',te)
        p=ref.copy()
        p[good[te]]=probs['fusion']
        allpath=dest/'full'
        output(allpath,'fallback',k,z,te,p,dict(meta,full_test=te.tolist(),fallback='original FC for unavailable structural records'))
        aligned(allpath/'preds/fallback'/f'fold{k}.csv',te)
        for scope,index,control,candidate in [('matched',test,probs['fc'],probs['fusion']),('full',te,ref,p)]:
            before=(control>=.5)==y[index]
            after=(candidate>=.5)==y[index]
            paired.append(dict(scope=scope,fold=k,n=len(index),fixed=sum(~before&after),lost=sum(before&~after)))
        for name,prob in [('original',ref),('fallback',p)]:
            metrics.append(dict(scope='full',fold=k,model=name,n=len(te),**compute_metrics(y[te],prob)))
        print(scheme,k,len(test),best,flush=True)
    df=pd.DataFrame(metrics)
    df.to_csv(dest/'verified.csv',index=False)
    pd.DataFrame(paired).to_csv(dest/'paired.csv',index=False)
    print(df.groupby('model')[['accuracy','balanced_accuracy','recall_sensitivity','specificity','roc_auc']].mean().round(4).to_string())
    summarize(dest/'preds',dest/'tables')
    figs=dest/'figures'
    figs.mkdir(exist_ok=True)
    curves(dest/'preds',['fc','anatomy','fusion'],figs)
    for name in ['fc','anatomy','fusion']:
        (figs/name).mkdir(exist_ok=True)
        confusion(dest/'preds',name,figs/name)
if __name__=='__main__':
    with threadpool_limits(limits=1): run(sys.argv[1])
