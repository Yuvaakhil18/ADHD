"""Fixed-loss comparison to results_site_ssl scratch. No test-based stopping."""
from training import crossfit_ensemble as b
from training.trainer import _batches
from training.paired_atlas import digest,data
from training.atlas_fusion import aligned
from threadpoolctl import threadpool_limits
from pathlib import Path
import json,numpy as np,torch
import torch.nn.functional as F

def contrast(g,y):
    g=F.normalize(g,dim=1)
    logits=g@g.T/.1
    diag=torch.eye(len(y),dtype=torch.bool)
    pos=(y[:,None]==y[None,:]) & ~diag
    count=pos.sum(1)
    if not count.any(): return logits.sum()*0
    lp=F.log_softmax(logits.masked_fill(diag,-torch.inf),dim=1)
    return -(lp.masked_fill(~pos,0).sum(1)/count.clamp_min(1))[count>0].mean()

def fit(model,x,a,y,seed):
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    w=torch.tensor(len(y)/(2*np.bincount(y)),dtype=torch.float32)
    X,A,Y=torch.from_numpy(x),torch.from_numpy(a),torch.as_tensor(y,dtype=torch.long)
    history=[]
    for epoch in range(4):
        model.train()
        losses=[]
        for idx in _batches(len(y),32,True,rng):
            logits,g,_=model(X[idx],A[idx])
            ce=F.cross_entropy(logits,Y[idx],weight=w)
            sc=contrast(g,Y[idx])
            opt.zero_grad()
            (ce+.1*sc).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append([ce.item(),sc.item()])
        history.append(np.mean(losses,axis=0).tolist())
    assert np.isfinite(history).all()
    return history

def main():
    protocol=json.loads(Path('results_nested_grouped/protocol.json').read_text())
    assert protocol['data_sha256']==digest(data) and b.ids.tolist()==protocol['subject_order']
    b.cfg['model'].update(layers=2)
    nodes,adj=b.build_graphs(b.z['fc'],b.cfg['graph'])
    for scheme,src in [('grouped','results_real'),('loso','results_loso')]:
        dest=Path('results_contrast_network/contrast')/scheme
        dest.mkdir(parents=True,exist_ok=True)
        ref=Path('results_site_ssl/ssl')/scheme
        split=Path(src,'splits.json').read_text()
        assert json.loads(split)==json.loads((ref/'splits.json').read_text())
        (dest/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        b.check_no_leakage(folds,b.ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(502))
            if scheme=='loso': assert set(b.z['site'][tr]).isdisjoint(b.z['site'][te])
            control=ref/'preds/scratch'/f'fold{k}.csv'
            aligned(control,te)
            meta=json.loads(control.with_suffix('.json').read_text())
            seed=45+10*k
            assert meta['seed']==seed and meta['model']==b.cfg['model'] and meta['graph']==b.cfg['graph']
            x=b.FeatureScaler().fit(nodes[tr]).transform(nodes)
            b.seed_all(seed)
            model=b.build_model('gt_full',116,b.cfg['model'])
            b.seed_all(seed+100)
            hist=fit(model,x[tr],adj[tr],b.y[tr],seed)
            p=b.predict(model,x[te],adj[te],'cpu')[0]
            torch.save(model.state_dict(),dest/f'fold{k}.pt')
            b.output(dest,'supcon',k,b.z,te,p,dict(seed=seed,temperature=.1,weight=.1,epochs=4,loss_ce_contrast=hist,model=b.cfg['model'],graph=b.cfg['graph']))
            print(scheme,k,flush=True)
        print(b.summarize(dest/'preds',dest/'tables')[['accuracy','roc_auc']])
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): main()
