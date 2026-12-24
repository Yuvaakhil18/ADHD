"""Nested AAL tangent plus enriched GT hybrid. Never reads the official holdout."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from training.long_enriched import base,ids,z,data,digest,source,splits,make_inner_splits,site,y,cfg
from training.fc_probes import spectral,upper_triangle
from training.atlas_fusion import aligned

root=Path('results_hybrid_nested')
grid=[(pool,w) for w in (.01,.1,.5) for pool in ('cls','bnt')]

@torch.no_grad()
def summaries(model,x,adj,seed):
    # Adapted projection and pooling, Xuan Kan (2022), MIT, see BNT_LICENSE.txt.
    # Wayfear/BrainNetworkTransformer 8a588aad, ptdec/{cluster,dec}.py
    # Fixed orthonormal centers via QR, operating directly on final node states.
    model.eval()
    g=torch.Generator().manual_seed(seed)
    centers=torch.linalg.qr(torch.randn(16,7,generator=g)).Q
    cls=[]; pooled=[]
    for start in range(0,len(x),32):
        sl=slice(start,start+32)
        c,h,_=model.encode(torch.from_numpy(x[sl]),torch.from_numpy(adj[sl]))
        assign=torch.softmax((h@centers).square(),dim=-1)
        pooled.append((assign.transpose(1,2)@h).flatten(1))
        cls.append(c)
    return dict(cls=torch.cat(cls).numpy(),bnt=torch.cat(pooled).numpy()),centers

def run(scheme):
    assert scheme in ('grouped','loso')
    dest=root/scheme
    dest.mkdir(exist_ok=True,parents=True)
    proto=json.loads((source/'protocol.json').read_text())
    assert proto['sha256']==digest(data) and len(set(ids))==502
    saved=np.load(source/'nodes.npz')
    assert np.array_equal(saved['ids'],ids)
    v=saved['v']
    cache=Path('results_nested_grouped')
    assert json.loads((cache/'protocol.json').read_text())['subject_order']==ids.tolist()
    cov=np.load(cache/'connectivity.npz')['shrinkage'].astype(float)
    logs=spectral(cov,np.log)
    nodes,adj=base.build_graphs(z['fc'],base.cfg['graph'])
    protocol=dict(grid=grid,inner=3,selection='mean inner ROC-AUC, first maximum',seed='45+10*k',
        C=.0001,threshold=.5,epochs=4,graph=base.cfg['graph'],model=base.cfg['model'],data=proto,
        lr=.001,batch_size=32,weight_decay=.01,pretraining=False)
    (dest/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for s,k,tr,te in splits():
        if s!=scheme: continue
        seed=45+10*k
        inner=make_inner_splits(tr,y,site,ids,3,.2,42+k,True) if s=='grouped' else [
            (tr[site[tr]!=loc],tr[site[tr]==loc]) for loc in np.unique(site[tr])]
        assert sorted(i for a,b in inner for i in b)==sorted(tr)
        def blocks(a,b,outer=False):
            assert set(ids[a]).isdisjoint(ids[b])
            if s=='loso': assert set(site[a]).isdisjoint(site[b])
            ix=np.r_[a,b]; n=len(a)
            w=spectral(-.5*logs[a].mean(0),np.exp)
            t=upper_triangle(spectral(w@cov[ix]@w,np.log))
            scaler=base.FeatureScaler().fit(nodes[a])
            mu=v[a].mean((0,1));sd=v[a].std((0,1)).clip(min=1e-6)
            x=np.concatenate([scaler.transform(nodes[ix]),(v[ix]-mu)/sd],axis=-1)
            base.seed_all(seed)
            model=base.build_model('gt_full',125,base.cfg['model'])
            base.seed_all(seed+100)
            base.train_classifier(model,x[:n],adj[a],y[a],cfg,'cpu',seed,epochs=4)
            reps,centers=summaries(model,x,adj[ix],seed)
            reps['tangent']=t
            stats=dict(whitener=w,mean=scaler.mean_,std=scaler.std_,mu=mu,sd=sd,centers=centers.numpy())
            for name,arr in reps.items():
                st=StandardScaler().fit(arr[:n])
                reps[name]=st.transform(arr).astype(float)
                stats[name+'_mean']=st.mean_
                stats[name+'_scale']=st.scale_
            if outer:
                torch.save(model.state_dict(),dest/f'gt{k}.pt')
                np.savez(dest/f'scalers{k}.npz',**stats)
                p=base.predict(model,x[n:],adj[b],'cpu')[0]
                assert np.allclose(p,aligned(source/s/'preds/gt_features'/f'fold{k}.csv',b),atol=1e-5)
            return reps
        def fit(reps,a,pool,weight):
            t=reps['tangent']
            x=t if not weight else np.column_stack([np.sqrt(1-weight)*t,
                np.sqrt(weight*t.shape[1]/reps[pool].shape[1])*reps[pool]])
            clf=LogisticRegression(C=.0001,solver='liblinear',class_weight='balanced',random_state=seed)
            clf.fit(x[:len(a)],y[a])
            return clf.predict_proba(x[len(a):])[:,1],clf
        auc=[]
        for i,(a,b) in enumerate(inner):
            assert sorted(np.r_[a,b])==sorted(tr)
            r=blocks(a,b)
            auc.append([roc_auc_score(y[b],fit(r,a,*params)[0]) for params in grid])
            print(s,k,'inner',i,flush=True)
        chosen=grid[np.argmax(np.mean(auc,axis=0))]
        info=dict(train=tr.tolist(),test=te.tolist(),inner=[dict(train=a.tolist(),val=b.tolist()) for a,b in inner],
                  inner_auc=auc,chosen=chosen,seed=seed)
        r=blocks(tr,te,True)
        for name,params in [('control',('cls',0)),('cls',('cls',.1)),('bnt',('bnt',.1)),('nested',chosen)]:
            p,clf=fit(r,tr,*params)
            if name=='control':
                ref=aligned(Path('results_fc_probes/tangent')/s/'preds/tangent'/f'fold{k}.csv',te)
                assert np.allclose(p,ref,atol=1e-6)
            base.output(dest,name,k,z,te,p,dict(info,used=params))
            np.savez(dest/'preds'/name/f'fold{k}.npz',coef=clf.coef_,intercept=clf.intercept_)
        print(s,k,'selected',chosen,flush=True)
    print(base.summarize(dest/'preds',dest/'tables')[['experiment','accuracy','roc_auc']])
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): run(sys.argv[1])
