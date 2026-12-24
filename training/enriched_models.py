"""Two-by-two ablation on the original 502, with fixed supervised training budget."""
import sys,json
import torch
from torch import nn
import numpy as np
from threadpoolctl import threadpool_limits
from training import crossfit_ensemble as base
from training.enriched_views import root,ids,z,splits
from training.trainer import _batches
from training.atlas_fusion import aligned
from pathlib import Path

class MeanSAGE(nn.Module):
    def __init__(self,din):
        super().__init__()
        self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(2*d,32),nn.LayerNorm(32),nn.ReLU(),nn.Dropout(.1)) for d in [din,32,32]])
        self.classifier=nn.Linear(32,2)
    def forward(self,x,a):
        adj=(a!=0).float()
        adj=adj/adj.sum(-1,keepdim=True).clamp_min(1)
        for block in self.blocks:
            x=block(torch.cat((x,adj@x),-1))
        g=x.mean(1)
        return self.classifier(g),g,None

def fit(model,views,y,seed):
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(2*np.bincount(y)),dtype=torch.float32))
    target=torch.as_tensor(y,dtype=torch.long)
    history=[]
    for epoch in range(4):
        model.train()
        x,a=views[epoch%len(views)]
        total=0.
        for idx in _batches(len(y),32,True,rng):
            logits,_,_=model(x[idx],a[idx])
            loss=loss_fn(logits,target[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=loss.item()*len(idx)
        history.append(total/len(y))
    assert np.isfinite(history).all()
    return history

def run(arch,aug):
    assert arch in ['gt','sage'] and aug in [0,1]
    base.cfg['model'].update(layers=2)
    nodes,adj=base.build_graphs(z['fc'],base.cfg['graph'])
    saved=np.load(root/'nodes.npz')
    assert np.array_equal(saved['ids'],ids)
    v=saved['v']
    for scheme,k,tr,te in splits():
        dest=root/scheme
        scale=base.FeatureScaler().fit(nodes[tr])
        x=scale.transform(nodes)
        mu=v[tr].mean((0,1));sd=v[tr].std((0,1)).clip(min=1e-6)
        extra=(v-mu)/sd
        if aug:
            cache=np.load(root/f'{scheme}{k}.npz')
            assert np.array_equal(cache['ids'],ids[tr]) and set(cache['ids']).isdisjoint(ids[te])
            xn,an=base.build_graphs(cache['fc'],base.cfg['graph'])
            xn=scale.transform(xn)
            vn=(cache['v']-mu)/sd
        for enriched in [False,True]:
            name=arch+('_features' if enriched else '_base')+('_aug' if aug else '')
            X=np.concatenate([x,extra],axis=-1) if enriched else x
            views=[(torch.from_numpy(X[tr]),torch.from_numpy(adj[tr]))]
            if aug:
                Xn=np.concatenate([xn,vn],axis=-1) if enriched else xn
                views.append((torch.from_numpy(Xn),torch.from_numpy(an)))
            seed=45+10*k
            base.seed_all(seed)
            model=MeanSAGE(X.shape[-1]) if arch=='sage' else base.build_model('gt_full',X.shape[-1],base.cfg['model'])
            base.seed_all(seed+100)
            hist=fit(model,views,z['y'][tr],seed)
            p=base.predict(model,X[te],adj[te],'cpu')[0]
            if name=='gt_base':
                ref=aligned(Path('results_site_ssl/ssl')/scheme/'preds/scratch'/f'fold{k}.csv',te)
                assert np.allclose(p,ref,atol=1e-5),np.max(abs(p-ref))
            meta=dict(seed=seed,epochs=4,threshold=.5,train=tr.tolist(),test=te.tolist(),augmented=bool(aug),features=enriched,
                loss=hist,graph=base.cfg['graph'],architecture=base.cfg['model'] if arch=='gt' else dict(layers=3,d=32,aggregator='mean'),
                lr=.001,weight_decay=.01,batch_size=32,pretrain=False)
            base.output(dest,name,k,z,te,p,meta)
            torch.save(dict(weights=model.state_dict(),mean=scale.mean_,std=scale.std_,feature_mean=torch.tensor(mu),
                feature_std=torch.tensor(sd)),dest/'preds'/name/f'fold{k}.pt')
            print(scheme,k,name,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): run(sys.argv[1],int(sys.argv[2]))
