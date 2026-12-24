"""Fixed comparisons with the saved tangent benchmark. Run pca, spikes, kki, audit."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from training.paired_atlas import ids,z,data,digest
from training.fc_probes import spectral,upper_triangle,output,summarize,check_no_leakage,make_inner_splits
from training.atlas_fusion import aligned
from training.run_probes import shrink
from evaluation.metrics import compute_metrics
root=Path('results_motion_pca')
site,y=z['site'],z['y']
kk=site==3
grid=[10,30,60,100]

def kki():
    path=Path('data/raw/aal/KKI')
    ph=pd.read_csv(path/'KKI_phenotypic.csv').set_index('ScanDir ID').loc[ids[kk].astype(int)]
    assert ph.index.is_unique
    m=pd.read_csv(path/'KKI_motion.csv',skipinitialspace=True)
    m['subject_id']=m.File.str.extract(r'^rp_(\d+)_session_1_rest_1\.1D$')[0]
    m=m.dropna(subset=['subject_id']).set_index('subject_id')
    assert m.index.is_unique
    t=m.reindex(ids[kk])[['Max Motion (mm)','Max Rotation (degree)']].copy()
    t.columns=['translation','rotation']
    t['dx']=ph.DX.to_numpy()
    t['qc']=ph.QC_Rest_1.to_numpy()
    t['label']=y[kk]
    t['frames']=[len(np.load(f'data/timeseries/{s}.npy')) for s in t.index]
    t['discordant']=(t.dx.map({0:0,1:1,2:1,3:1})!=t.label)
    print('KKI missing',t.isna().sum().to_dict(),'discordant',t.discordant.sum(),flush=True)
    print(pd.crosstab([t.frames,t.qc],t.label),flush=True)
    t.to_csv(root/'kki_source.csv')
    return t.reindex(ids)[['translation','rotation']].to_numpy(float)

def filter_frames():
    out=[];rows=[]
    for sid in ids:
        ts=np.load(f'data/timeseries/{sid}.npy')
        norm=(ts-ts.mean(0))/(ts.std(0)+1e-8)
        delta=np.sqrt(np.mean(np.diff(norm,axis=0)**2,axis=1))
        med=np.median(delta)
        cutoff=med+3*1.4826*np.median(abs(delta-med))
        flag=delta>cutoff
        keep=~(np.r_[False,flag]|np.r_[flag,False])
        use=keep.sum()>=100
        out.append(shrink(ts[keep] if use else ts))
        rows.append(dict(subject_id=sid,frames=len(ts),flagged=int(sum(~keep)),removed=int(sum(~keep)) if use else 0,fallback=not use))
    pd.DataFrame(rows).to_csv(root/'frame_audit.csv',index=False)
    return np.stack(out).astype(float)

def features(cov,logs,a,b):
    w=spectral(-.5*logs[a].mean(0),np.exp)
    x=upper_triangle(spectral(w@cov[np.r_[a,b]]@w,np.log))
    x=StandardScaler().fit(x[:len(a)]).transform(x)
    return x[:len(a)],x[len(a):]

def project(x,v):
    # Exact thin PCA via the training Gram matrix. No whitening.
    vals,u=np.linalg.eigh(x@x.T)
    j=np.arange(-1,-max(grid)-1,-1)
    assert vals[j].min()>0
    basis=(x.T@u[:,j])/np.sqrt(vals[j])
    assert np.allclose(basis.T@basis,np.eye(len(j)),atol=1e-6)
    return x@basis,v@basis

def run(mode):
    root.mkdir(exist_ok=True)
    src=Path('results_nested_grouped')
    protocol=json.loads((src/'protocol.json').read_text())
    assert len(set(ids))==502 and protocol['subject_order']==ids.tolist() and protocol['data_sha256']==digest(data)
    if mode=='kki': motion=kki()
    if mode=='spikes': cov=filter_frames()
    else: cov=np.load(src/'connectivity.npz')['shrinkage'].astype(float)
    logs=spectral(cov,np.log)
    for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
        if mode=='kki' and scheme=='loso': continue
        dest=root/mode/scheme
        dest.mkdir(parents=True,exist_ok=True)
        split=Path(folder,'splits.json').read_text()
        (dest/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(502))
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            seed=45+10*k
            def pred(x,v,a):
                return LogisticRegression(C=.0001,solver='liblinear',class_weight='balanced',random_state=seed).fit(x,y[a]).predict_proba(v)[:,1]
            meta=dict(seed=seed,C=.0001,threshold=.5)
            if mode=='pca':
                inner=make_inner_splits(tr,y,site,ids,3,.2,42+k,True) if scheme=='grouped' else [(tr[site[tr]!=s],tr[site[tr]==s]) for s in np.unique(site[tr])]
                scores=[]
                for a,b in inner:
                    assert sorted(np.r_[a,b])==sorted(tr)
                    if scheme=='loso': assert set(site[a]).isdisjoint(site[b])
                    X,V=project(*features(cov,logs,a,b))
                    scores.append([roc_auc_score(y[b],pred(X[:,:n],V[:,:n],a)) for n in grid])
                chosen=grid[np.argmax(np.mean(scores,0))]
                meta.update(grid=grid,chosen=chosen,inner_auc=scores,inner=[dict(train=a.tolist(),val=b.tolist()) for a,b in inner])
            x,v=features(cov,logs,tr,te)
            if mode!='spikes':
                ref=aligned(Path('results_fc_probes/tangent')/scheme/'preds/tangent'/f'fold{k}.csv',te)
                assert np.allclose(pred(x,v,tr),ref,atol=1e-6)
            if mode=='pca':
                x,v=project(x,v)
                x,v=x[:,:chosen],v[:,:chosen]
            if mode=='kki':
                good=kk & np.isfinite(motion).all(1)
                a,b=good[tr],good[te]
                scale=StandardScaler().fit(np.log1p(motion[tr[a]]))
                M=scale.transform(np.log1p(motion[tr[a]]))
                weights=np.linalg.lstsq(M,x[a],rcond=None)[0]
                x[a]-=M@weights
                v[b]-=scale.transform(np.log1p(motion[te[b]]))@weights
                meta.update(usable_train=int(a.sum()),usable_test=int(b.sum()))
            output(dest,mode,k,z,te,pred(x,v,tr),meta)
            print(mode,scheme,k,flush=True)
        print(summarize(dest/'preds',dest/'tables')[['accuracy','roc_auc']])
if __name__=='__main__':
    with threadpool_limits(limits=1): run(sys.argv[1])
