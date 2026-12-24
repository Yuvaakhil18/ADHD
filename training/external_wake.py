"""External transfer pilot. Lehue (2025), doi:10.5281/zenodo.16755776 CC BY 4.0.
Tagliazucchi et al. (2012). Wake segments converted to correlations. No external diagnoses used.
"""
import hashlib,io,zipfile,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from training.site_ssl import b,ids,site,y,aligned,compute_metrics,pretrain_encoder
from visualizations.plots import curves,confusion

def external():
    path=Path('data/raw/BOLD_empirical_AAL90_ZENODO.zip')
    assert hashlib.md5(path.read_bytes()).hexdigest()=='96e2267046d15042174a01d8e10cd2e7'
    graphs=[]; counts=[]
    with zipfile.ZipFile(path) as f:
        def read(n): return np.load(io.BytesIO(f.read(n)),allow_pickle=False)
        for n in sorted(f.namelist()):
            if 'BOLD_complete_nonfilt_' not in n: continue
            x=read(n)
            stage=read(n.replace('BOLD_complete_nonfilt','align_stages'))
            assert x.shape==(len(stage),116) and np.isfinite(x).all()
            edges=np.diff(np.r_[0,(stage==0).astype(int),0])
            before=len(graphs)
            for i,j in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
                for t in range(i,j-99,100):
                    ts=x[t:t+100]
                    if np.min(ts.std(0))>1e-8: graphs.append(np.corrcoef(ts.T))
            counts.append(len(graphs)-before)
    print('external records, usable, windows',len(counts),sum(i>0 for i in counts),len(graphs),flush=True)
    assert len(graphs)>0
    return np.stack(graphs),counts

def run():
    root=Path('results_external_wake')
    root.mkdir(exist_ok=True)
    b.cfg['model'].update(layers=2)
    cfg=dict(b.cfg['train'],pretrain_epochs=10,pretrain_lr=.001)
    fc,counts=external()
    X,A=b.build_graphs(fc,b.cfg['graph'])
    X=b.FeatureScaler().fit(X).transform(X)
    b.seed_all(42)
    ext=b.build_model('gt_full',116,b.cfg['model'])
    hist=pretrain_encoder(ext,X,A,cfg,'cpu',42)
    assert np.isfinite(hist).all()
    torch.save(ext.layers.state_dict(),root/'external_layers.pt')
    (root/'protocol.json').write_text(json.dumps(dict(source='Fernando Lehue (2025), BOLD timeseries, Wake + NREM, AAL90 + BF + LC, https://doi.org/10.5281/zenodo.16755776 CC BY 4.0 https://creativecommons.org/licenses/by/4.0/; Tagliazucchi et al. 2012',
        transformation='100-frame nonoverlapping contiguous wake correlations, all 116 supplied columns. Transfer transformer blocks only. ROI order unverified.',
        counts=counts,seed=42,history=hist,model=b.cfg['model'],graph=b.cfg['graph'],train=cfg),indent=2))
    nodes,adj=b.build_graphs(b.z['fc'],b.cfg['graph'])
    rows=[]
    for scheme,folder in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/scheme
        dest.mkdir(exist_ok=True)
        split=Path(folder,'splits.json').read_text()
        (dest/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        ref=Path('results_site_ssl/ssl')/scheme
        assert json.loads((ref/'splits.json').read_text())['outer']==folds
        b.check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(502))
            if scheme=='loso': assert set(site[tr]).isdisjoint(site[te])
            seed=45+10*k
            x=b.FeatureScaler().fit(nodes[tr]).transform(nodes)
            b.seed_all(seed)
            model=b.build_model('gt_full',116,b.cfg['model'])
            model.layers.load_state_dict(ext.layers.state_dict())
            b.seed_all(seed+100)
            b.train_classifier(model,x[tr],adj[tr],y[tr],cfg,'cpu',seed,epochs=4)
            p=b.predict(model,x[te],adj[te],'cpu')[0]
            torch.save(model.state_dict(),dest/f'fold{k}.pt')
            b.output(dest,'external',k,b.z,te,p,dict(seed=seed,epochs=4))
            for name in ['scratch','original','external']:
                path=(dest if name=='external' else ref)/'preds'/name/f'fold{k}.csv'
                prob=aligned(path,te)
                rows.append(dict(scheme=scheme,model=name,fold=k,n=len(te),**compute_metrics(y[te],prob)))
            print(scheme,k,flush=True)
        b.summarize(dest/'preds',dest/'tables')
        figs=dest/'figures'
        figs.mkdir(exist_ok=True)
        curves(dest/'preds',['external'],figs)
        confusion(dest/'preds','external',figs)
    d=pd.DataFrame(rows)
    d.to_csv(root/'verified.csv',index=False)
    print(d.groupby(['scheme','model'])[['accuracy','balanced_accuracy','roc_auc']].mean())
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1): run()
