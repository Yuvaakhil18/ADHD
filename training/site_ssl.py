"""Fixed-budget paired experiments. Run with argument site or ssl."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from training import crossfit_ensemble as b
from training.paired_atlas import data,digest

from training.atlas_fusion import aligned
from training.trainer import pretrain_encoder
from evaluation.metrics import compute_metrics

root=Path('results_site_ssl')
ids,y,site=b.ids,b.y,b.z['site']

def masked(model,x,a,seed,epochs):
    # Hide both directions of each sampled edge in BOTH channels.
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=b.cfg['train']['weight_decay'])
    hist=[]
    model.train()
    for _ in range(epochs):
        losses=[]
        for idx in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/32))):
            X,A=torch.from_numpy(x[idx]),torch.from_numpy(a[idx])
            mask=torch.triu(torch.rand_like(X)<.30,diagonal=1)
            mask=mask|mask.transpose(1,2)
            g,h,_=model.encode(X.masked_fill(mask,0),A.masked_fill(mask,0))
            Xh,Ah=model.reconstruct(h)
            loss=((Xh-X)[mask]**2).mean()+((Ah-A)[mask]**2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append(loss.item())
        hist.append(float(np.mean(losses)))
    assert np.isfinite(hist).all()
    return hist

def main(mode):
    assert mode in ['site','ssl']
    src=Path('results_nested_grouped')
    protocol=json.loads((src/'protocol.json').read_text())
    assert ids.tolist()==protocol['subject_order'] and digest(data)==protocol['data_sha256']
    assert len(set(ids))==len(ids)==502
    b.cfg['model'].update(layers=2)
    cfg=dict(b.cfg['train'],pretrain_epochs=3,pretrain_lr=.001)
    rows=[]
    for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/mode/scheme
        dest.mkdir(parents=True,exist_ok=True)
        split=Path(folder,'splits.json').read_text()
        (dest/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        b.check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(502))
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            seed=45+10*k
            def save(name,p,meta):
                b.output(dest,name,k,b.z,te,p,dict(seed=seed,threshold=.5,**meta))
                q=aligned(dest/'preds'/name/f'fold{k}.csv',te)
                rows.append(dict(scheme=scheme,model=name,fold=k,n=len(te),**compute_metrics(y[te],q)))
            if mode=='site':
                ref=Path('results_atlas_exploratory')/scheme
                assert json.loads((ref/'splits.json').read_text())['outer']==folds
                x=np.load(ref/f'aal{k}.npy').astype(float)
                centers=np.stack([x[tr[site[tr]==s]].mean(0) for s in np.unique(site[tr])])
                _,_,v=np.linalg.svd(centers-centers.mean(0),full_matrices=False)
                basis=v[:len(centers)-1]
                np.save(dest/f'basis{k}.npy',basis)
                for name,features in [('control',x),('projected',x-(x@basis.T)@basis)]:
                    clf=LogisticRegression(C=.0001,class_weight='balanced',solver='liblinear',random_state=seed)
                    clf.fit(features[tr],y[tr])
                    p=clf.predict_proba(features[te])[:,1]
                    if name=='control':
                        assert np.allclose(p,aligned(ref/'preds/aal'/f'fold{k}.csv',te),atol=1e-6)
                    save(name,p,dict(C=.0001,removed_dimensions=len(basis) if name=='projected' else 0))
            else:
                if k==0: nodes,adj=b.build_graphs(b.z['fc'],b.cfg['graph'])
                x=b.FeatureScaler().fit(nodes[tr]).transform(nodes)
                for name in ['scratch','original','masked']:
                    b.seed_all(seed)
                    model=b.build_model('gt_full',116,b.cfg['model'])
                    history=[]
                    if name=='original': history=pretrain_encoder(model,x[tr],adj[tr],cfg,'cpu',seed)
                    if name=='masked': history=masked(model,x[tr],adj[tr],seed,3)
                    b.seed_all(seed+100)
                    b.train_classifier(model,x[tr],adj[tr],y[tr],cfg,'cpu',seed,epochs=4)
                    p=b.predict(model,x[te],adj[te],'cpu')[0]
                    torch.save(model.state_dict(),dest/f'{name}{k}.pt')
                    save(name,p,dict(pretrain_loss=history,model=b.cfg['model'],graph=b.cfg['graph'],train=cfg,
                        finetune_epochs=4,pretrain_epochs=len(history),mask_rate=.3 if name=='masked' else cfg['mask_ratio']))
            print(mode,scheme,k,flush=True)
        print(b.summarize(dest/'preds',dest/'tables')[['experiment','accuracy','roc_auc']])
    pd.DataFrame(rows).to_csv(root/mode/'verified.csv',index=False)
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): main(sys.argv[1])

