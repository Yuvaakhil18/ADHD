"""Paired enriched GT budget study. Run one worker per arm. Never access the official test."""
from pathlib import Path
import json,sys,time,copy
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from training import crossfit_ensemble as base
from training.trainer import pretrain_encoder,train_classifier,_batches,predict
from training.enriched_views import splits,ids,z,digest,data,root as source
from training.splits import make_inner_splits

root=Path('results_long_enriched')
seeds=[45,145,245]
base.cfg['model'].update(layers=2)
cfg=dict(base.cfg['train'],pretrain_epochs=4,finetune_epochs=24,patience=4,lr=.001,batch_size=32)
site,y=z['site'],z['y']

def inner(tr,k):
    a,b=make_inner_splits(tr,y,site,ids,1,.2,730+k,True)[0]
    assert sorted(np.r_[a,b])==sorted(tr) and set(ids[a]).isdisjoint(ids[b])
    return a,b

def refit(model,x,a,labels,seed,selected):
    """Save fixed four-epoch and selected states from the same fresh trajectory."""
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    w=torch.tensor(len(labels)/(2*np.bincount(labels)),dtype=torch.float32)
    lossfn=torch.nn.CrossEntropyLoss(weight=w)
    x,a,t=torch.from_numpy(x),torch.from_numpy(a),torch.as_tensor(labels,dtype=torch.long)
    states={}
    for ep in range(1,max(4,selected)+1):
        model.train()
        for i in _batches(len(labels),32,True,rng):
            logits,_,_=model(x[i],a[i])
            loss=lossfn(logits,t[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        if ep in [4,selected]: states[ep]=copy.deepcopy(model.state_dict())
    return states

def run(arm):
    assert arm in ('scratch','ssl')
    proto=json.loads((source/'protocol.json').read_text())
    assert digest(data)==proto['sha256'] and len(set(ids))==len(ids)==502
    saved=np.load(source/'nodes.npz')
    assert np.array_equal(saved['ids'],ids)
    v=saved['v']
    nodes,adj=base.build_graphs(z['fc'],base.cfg['graph'])
    def scaled(ix):
        scale=base.FeatureScaler().fit(nodes[ix])
        mu=v[ix].mean((0,1)); sd=v[ix].std((0,1)).clip(min=1e-6)
        return np.concatenate([scale.transform(nodes),(v-mu)/sd],axis=-1),dict(mean=float(scale.mean_),std=float(scale.std_),mu=mu.tolist(),sd=sd.tolist())
    def start(ix,x,seed):
        base.seed_all(seed)
        model=base.build_model('gt_full',125,base.cfg['model'])
        losses=[]
        if arm=='ssl': losses=pretrain_encoder(model,x[ix],adj[ix],cfg,'cpu',seed)
        base.seed_all(seed+100)
        return model,losses
    for scheme,k,tr,te in splits():
        a,b=inner(tr,k)
        xt,_=scaled(a)
        xf,scale=scaled(tr)
        for seed0 in seeds:
            seed=seed0+10*k
            dest=root/scheme/str(seed0)
            marker=dest/'preds'/arm/f'fold{k}.json'
            if marker.exists(): continue
            now=time.monotonic()
            model,ssl1=start(a,xt,seed)
            hist,best=train_classifier(model,xt[a],adj[a],y[a],cfg,'cpu',seed,xt[b],adj[b],y[b])
            selected=best+1
            assert 1<=selected<=24 and np.isfinite(hist['val_loss']).all()
            print(arm,scheme,k,seed0,'inner',len(hist['val_loss']),'selected',selected,flush=True)
            model,ssl2=start(tr,xf,seed)
            states=refit(model,xf[tr],adj[tr],y[tr],seed,selected)
            meta=dict(seed=seed,train=tr.tolist(),test=te.tolist(),inner_train=a.tolist(),validation=b.tolist(),
                pretrain_inner=ssl1,pretrain_outer=ssl2,validation_loss=hist['val_loss'],selected=selected,
                model=base.cfg['model'],graph=base.cfg['graph'],training=cfg,threshold=.5,scaling=scale,sha256=proto['sha256'])
            for name,epoch in [(arm+'_four',4),(arm,selected)]:
                model.load_state_dict(states[epoch])
                p=predict(model,xf[te],adj[te],'cpu')[0]
                assert np.isfinite(p).all()
                d=dest/'preds'/name
                d.mkdir(parents=True,exist_ok=True)
                torch.save(states[epoch],d/f'fold{k}.pt')
                base.output(dest,name,k,z,te,p,dict(meta,epochs=epoch))
            print('done',arm,scheme,k,seed0,round(time.monotonic()-now,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): run(sys.argv[1])
