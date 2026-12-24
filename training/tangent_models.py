"""Exploratory AAL tangent experiments. Run once for each of svm, selection, gt."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from training.fc_probes import spectral, upper_triangle, output, check_no_leakage, make_inner_splits, summarize

def run(mode):
    assert mode in ('svm','selection','gt')
    data=Path('data/fc_dataset.npz')
    z=dict(np.load(data,allow_pickle=True))
    ids,y,site=z['subject_id'].astype(str),z['y'],z['site']
    source=Path('results_nested_grouped')
    protocol=json.loads((source/'protocol.json').read_text())
    assert len(set(ids))==len(ids)==502 and ids.tolist()==protocol['subject_order']
    assert hashlib.sha256(data.read_bytes()).hexdigest()==protocol['data_sha256']
    cov=np.load(source/'connectivity.npz')['shrinkage'].astype(float)
    logs=spectral(cov,np.log)
    def tangent(a,b):
        w=spectral(-.5*logs[a].mean(0),np.exp)
        return spectral(w@cov[np.r_[a,b]]@w,np.log),w
    if mode=='gt':
        from training import crossfit_ensemble as base
        base.torch.set_num_threads(1)
    for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
        root=Path('results_tangent_models')/mode/scheme
        root.mkdir(parents=True,exist_ok=True)
        split=Path(folder,'splits.json').read_text()
        (root/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(len(ids)))
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            seed=45+10*k
            meta=dict(seed=seed,threshold=.5,data_sha256=protocol['data_sha256'])
            if mode!='gt':
                inner=make_inner_splits(tr,y,site,ids,3,.2,42+k,True) if scheme=='grouped' else [
                    (tr[site[tr]!=s],tr[site[tr]==s]) for s in np.unique(site[tr])]
                grid=[.0001,.001,.01,.1] if mode=='svm' else [50,200,500,1500,3000,'all']
                scores=[]
                oof=np.full((len(grid),len(ids)),np.nan)
                def score(mat,a,param,final=False):
                    x=upper_triangle(mat)
                    if mode=='selection':
                        sel=SelectKBest(k=param).fit(x[:len(a)],y[a])
                        x=sel.transform(x)
                        if final: meta.update(indices=sel.get_support(indices=True).tolist(),C=.0001)
                    x=StandardScaler().fit(x[:len(a)]).transform(x)
                    model=(SVC(kernel='linear',C=param,class_weight='balanced') if mode=='svm' else
                           LogisticRegression(C=.0001,class_weight='balanced',solver='liblinear',random_state=seed))
                    model.fit(x[:len(a)],y[a])
                    return model.decision_function(x[len(a):])
                for a,b in inner:
                    assert sorted(np.r_[a,b])==sorted(tr) and np.isnan(oof[:,b]).all()
                    if scheme=='loso': assert set(site[a]).isdisjoint(site[b])
                    mat,_=tangent(a,b)
                    for i,param in enumerate(grid): oof[i,b]=score(mat,a,param)
                    scores.append([roc_auc_score(y[b],v) for v in oof[:,b]])
                assert np.isfinite(oof[:,tr]).all() and np.isnan(oof[:,te]).all()
                best=np.argmax(np.mean(scores,axis=0))
                meta.update(grid=grid,chosen=grid[best],inner_auc=scores,
                            inner=[dict(train=a.tolist(),validation=b.tolist()) for a,b in inner])
            mat,w=tangent(tr,te)
            assert np.allclose(w,np.load(Path('results_fc_probes/tangent')/scheme/f'whitener{k}.npy'))
            if mode=='gt':
                nodes,adj=base.build_graphs(mat,base.cfg['graph'])
                n=len(tr)
                x=base.FeatureScaler().fit(nodes[:n]).transform(nodes)
                base.seed_all(seed)
                model=base.build_model('gt_nopre',116,base.cfg['model'])
                base.train_classifier(model,x[:n],adj[:n],y[tr],base.cfg['train'],'cpu',seed,epochs=base.epochs)
                p=base.predict(model,x[n:],adj[n:],'cpu')[0]
                meta.update(model=base.cfg['model'],graph=base.cfg['graph'],train=base.cfg['train'],epochs=base.epochs,pretraining=False)
                base.torch.save(model.state_dict(),root/f'gt{k}.pt')
            else:
                margin=score(mat,tr,grid[best],True)
                if mode=='svm':
                    cal=LogisticRegression().fit(oof[best,tr,None],y[tr])
                    p=cal.predict_proba(margin[:,None])[:,1]
                    meta.update(slope=cal.coef_.item(),intercept=cal.intercept_.item())
                else: p=1/(1+np.exp(-margin))
            assert np.isfinite(p).all()
            output(root,mode,k,z,te,p,meta)
            print(mode,scheme,k,flush=True)
        print(summarize(root/'preds',root/'tables')[['accuracy','roc_auc','recall_sensitivity']])
if __name__=='__main__':
    with threadpool_limits(limits=1): run(sys.argv[1])
