"""Fixed LR probes, nested ANOVA edge count and train-reference tangent mapping."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from training.systematic_study import output, summarize, upper_triangle, check_no_leakage, make_inner_splits

def spectral(a,fn):
    v,u=np.linalg.eigh((a+a.swapaxes(-1,-2))/2)
    if fn is np.log: assert v.min()>0
    return (u*fn(v)[...,None,:])@u.swapaxes(-1,-2)

def run(mode):
    assert mode in ('tangent','selection')
    data=Path('data/fc_dataset.npz')
    z=dict(np.load(data,allow_pickle=True))
    ids,y,site=z['subject_id'].astype(str),z['y'],z['site']
    assert len(set(ids))==len(ids)==502
    source=Path('results_nested_grouped')
    protocol=json.loads((source/'protocol.json').read_text())
    assert protocol['subject_order']==ids.tolist() and protocol['data_sha256']==hashlib.sha256(data.read_bytes()).hexdigest()
    tangent=mode=='tangent'
    if tangent:
        cov=np.load(source/'connectivity.npz')['shrinkage'].astype(float)
        logs=spectral(cov,np.log)
    x=upper_triangle(cov if tangent else z['fc'])
    for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
        root=Path('results_fc_probes')/mode/scheme
        root.mkdir(parents=True,exist_ok=True)
        splits=Path(folder,'splits.json')
        folds=json.loads(splits.read_text())['outer']
        check_no_leakage(folds,ids)
        (root/'splits.json').write_text(splits.read_text())
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(502))
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            clf=LogisticRegression(C=.0001,class_weight='balanced',solver='liblinear',random_state=45+10*k)
            pipe=Pipeline([('select',SelectKBest(k='all')),('scale',StandardScaler()),('lr',clf)])
            meta=dict(C=.0001,seed=45+10*k,threshold=.5,input='shrinkage' if tangent else 'pearson')
            def save(name,model,X,extra):
                p=model.predict_proba(X[te])[:,1]
                assert np.isfinite(p).all()
                output(root,name,k,z,te,p,{**meta,**extra})
            save(meta['input'],pipe.fit(x[tr],y[tr]),x,{})
            if tangent:
                # Log-Euclidean training mean raised to -1/2, then affine tangent coordinates.
                w=spectral(-.5*logs[tr].mean(0),np.exp)
                np.save(root/f'whitener{k}.npy',w)
                features=upper_triangle(spectral(w@cov@w,np.log))
                save(mode,pipe.fit(features[tr],y[tr]),features,dict(reference='training log-Euclidean mean',diagonal=False))
            else:
                if scheme=='grouped':
                    pairs=make_inner_splits(tr,y,site,ids,3,.2,42+k,True)
                    pos={i:j for j,i in enumerate(tr)}
                    cv=[(np.array([pos[i] for i in a]),np.array([pos[i] for i in b])) for a,b in pairs]
                else: cv=list(LeaveOneGroupOut().split(x[tr],y[tr],site[tr]))
                for a,b in cv:
                    assert sorted(np.r_[a,b])==list(range(len(tr)))
                    if scheme=='loso': assert set(site[tr[a]]).isdisjoint(site[tr[b]])
                counts=[50,200,500,1500,3000,'all']
                search=GridSearchCV(pipe,{'select__k':counts},cv=cv,scoring='roc_auc',error_score='raise')
                search.fit(x[tr],y[tr])
                save(mode,search,x,dict(counts=counts,chosen=search.best_params_,auc=search.cv_results_['mean_test_score'].tolist(),
                    inner=[dict(train=tr[a].tolist(),validation=tr[b].tolist()) for a,b in cv],
                    indices=search.best_estimator_['select'].get_support(indices=True).tolist()))
            print(mode,scheme,k,flush=True)
        print(summarize(root/'preds',root/'tables')[['experiment','accuracy','roc_auc','recall_sensitivity']])
if __name__=='__main__':
    with threadpool_limits(limits=1): run(sys.argv[1])
