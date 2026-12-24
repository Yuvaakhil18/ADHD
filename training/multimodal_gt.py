"""Fixed-budget paired study. One worker per modality configuration."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models.multimodal_gt import MultimodalGT
from training.paired_atlas import z,ids,digest,data
from training.fc_probes import spectral,upper_triangle,output,check_no_leakage,summarize
from training.trainer import _batches
from utils import seed_all
from preprocessing.structural_table import out as structural

root=Path('results_multimodal_gt')
modes=['functional','pooled','cross']
seeds=[45,145,245]
epochs=6

def cohort():
    d=np.load(structural/'structural.npz')
    assert np.array_equal(d['ids'],ids) and len(set(ids))==502
    x=d['x']
    good=np.isfinite(x).all(1)
    audit=pd.read_csv(structural/'audit.csv',dtype={'subject_id':str})
    assert np.array_equal(audit.subject_id,ids) and np.array_equal(good,audit.reason=='included')
    assert good.sum()==477 and np.array_equal(audit.label,z['y']) and np.array_equal(audit.site,z['site'])
    names=d['columns'].tolist()
    cortical=[n[:-7] for n in names if n.endswith('_volume')]
    sub=[n for n in names if n.startswith('aseg_')]
    assert len(cortical)==68 and len(sub)==14 and len(set(names))==150
    vol=[names.index(n+'_volume') for n in cortical]+[names.index(n) for n in sub]
    thick=[names.index(n+'_thickness') for n in cortical]
    assert sorted(vol+thick)==list(range(150))
    return x,good,cortical+sub,vol,thick

def partitions(scheme,good):
    src='results_real' if scheme=='grouped' else 'results_loso'
    folds=json.loads(Path(src,'splits.json').read_text())['outer']
    check_no_leakage(folds,ids)
    for k,f in enumerate(folds):
        a,b=np.array(f['train']),np.array(f['test'])
        tr,te=a[good[a]],b[good[b]]
        assert sorted(np.r_[tr,te])==np.flatnonzero(good).tolist()
        if scheme=='loso': assert set(z['site'][tr]).isdisjoint(z['site'][te])
        ref=json.loads((structural/scheme/'preds/fc'/f'fold{k}.json').read_text())
        assert ref['train']==tr.tolist() and ref['test']==te.tolist()
        yield k,tr,te

def transform(ix,x,vol,thick,cov,stats):
    t=upper_triangle(spectral(stats['whitener']@cov[ix]@stats['whitener'],np.log))
    t=(t-stats['tmean'])/stats['tscale']
    i,j=np.triu_indices(116,1)
    edges=np.zeros((len(ix),116,116),dtype='float32')
    edges[:,i,j]=edges[:,j,i]=t
    a=(x[ix]-stats['amean'])/stats['ascale']
    nodes=np.zeros((len(ix),82,3),dtype='float32')
    nodes[:,:,0]=a[:,vol]
    nodes[:,:68,1]=a[:,thick]
    nodes[:,:68,2]=1
    assert np.isfinite(nodes).all() and np.isfinite(edges).all()
    return torch.from_numpy(edges),torch.from_numpy(nodes)

def inputs():
    src=Path('results_nested_grouped')
    proto=json.loads((src/'protocol.json').read_text())
    assert proto['subject_order']==ids.tolist() and digest(data)==proto['data_sha256']
    return np.load(src/'connectivity.npz')['shrinkage'].astype(float)

@torch.no_grad()
def probabilities(model,edges,nodes):
    model.eval()
    return torch.cat([model(edges[i:i+32],nodes[i:i+32]).softmax(1)[:,1] for i in range(0,len(edges),32)]).numpy()

def run(mode):
    assert mode in modes
    x,good,regions,vol,thick=cohort()
    cov=inputs()
    logs=spectral(cov,np.log)
    for scheme in ['grouped','loso']:
        dest=root/scheme
        for k,tr,te in partitions(scheme,good):
            w=spectral(-.5*logs[tr].mean(0),np.exp)
            tangent=upper_triangle(spectral(w@cov[tr]@w,np.log))
            st=StandardScaler().fit(tangent)
            sa=StandardScaler().fit(x[tr])
            stats=dict(whitener=w,tmean=st.mean_,tscale=st.scale_,amean=sa.mean_,ascale=sa.scale_)
            with np.load(structural/scheme/f'fold{k}_scalers.npz') as prior:
                for key in stats: assert np.allclose(stats[key],prior[key])
            e,a=transform(tr,x,vol,thick,cov,stats)
            et,at=transform(te,x,vol,thick,cov,stats)
            y=torch.as_tensor(z['y'][tr],dtype=torch.long)
            loss_fn=torch.nn.CrossEntropyLoss(weight=len(tr)/(2*torch.bincount(y).float()))
            folder=dest/'preds'/mode
            folder.mkdir(parents=True,exist_ok=True)
            np.savez(folder/f'fold{k}_transform.npz',**stats)
            predictions=[]; histories=[]
            for start in seeds:
                seed=start+10*k
                seed_all(seed)
                rng=np.random.default_rng(seed)
                model=MultimodalGT(mode)
                opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
                losses=[]
                for ep in range(epochs):
                    model.train()
                    total=0.
                    for i in _batches(len(tr),32,True,rng):
                        opt.zero_grad()
                        loss=loss_fn(model(e[i],a[i]),y[i])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        opt.step()
                        total+=loss.item()*len(i)
                    losses.append(total/len(tr))
                assert np.isfinite(losses).all()
                torch.save(model.state_dict(),folder/f'fold{k}_seed{start}.pt')
                predictions.append(probabilities(model,et,at))
                histories.append(losses)
            np.save(folder/f'fold{k}_scores.npy',np.stack(predictions))
            output(dest,mode,k,z,te,np.mean(predictions,0),dict(mode=mode,seeds=[s+10*k for s in seeds],
                regions=regions,epochs=epochs,train=tr.tolist(),test=te.tolist(),losses=histories,
                threshold=.5,lr=.001,weight_decay=.01,batch_size=32))
            print(mode,scheme,k,len(te),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): run(sys.argv[1])
