"""Training-derived functional communities, without assuming canonical network labels."""
import json
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import squareform
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from training.paired_atlas import z,ids,data,digest
from training.fc_probes import spectral,upper_triangle,output,summarize,check_no_leakage
from training.atlas_fusion import aligned

def run():
    src=Path('results_nested_grouped')
    proto=json.loads((src/'protocol.json').read_text())
    assert digest(data)==proto['data_sha256'] and ids.tolist()==proto['subject_order']
    cov=np.load(src/'connectivity.npz')['shrinkage'].astype(float)
    assert np.allclose(cov,cov.transpose(0,2,1))
    logs=spectral(cov,np.log)
    manifest=json.loads(Path('results_atlas_exploratory/aal.json').read_text())
    headers=set()
    for sid in ids:
        with (Path('data/raw/aal')/manifest[sid]['member']).open() as f:
            headers.add(tuple(f.readline().split()[2:]))
    assert len(headers)==1
    labels=list(headers.pop())
    assert len(set(labels))==116
    i,j=np.triu_indices(116,1)
    for scheme,src in [('grouped','results_real'),('loso','results_loso')]:
        dest=Path('results_contrast_network/network')/scheme
        dest.mkdir(parents=True,exist_ok=True)
        split=Path(src,'splits.json').read_text()
        (dest/'splits.json').write_text(split)
        folds=json.loads(split)['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(502))
            if scheme=='loso': assert set(z['site'][tr]).isdisjoint(z['site'][te])
            dist=1-cov[tr].mean(0)
            np.fill_diagonal(dist,0)
            groups=cut_tree(linkage(squareform((dist+dist.T)/2),method='average'),n_clusters=7).ravel()
            w=spectral(-.5*logs[tr].mean(0),np.exp)
            edges=upper_triangle(spectral(w@cov@w,np.log))
            pair=7*np.minimum(groups[i],groups[j])+np.maximum(groups[i],groups[j])
            block=np.column_stack([edges[:,pair==s].mean(1) for s in np.unique(pair)])
            def scale(x): return StandardScaler().fit(x[tr]).transform(x)
            a=scale(edges)
            b=scale(block)*np.sqrt(a.shape[1]/block.shape[1])
            seed=45+10*k
            for name,x in [('control',a),('networks',b),('combined',np.column_stack([a,b])/np.sqrt(2))]:
                model=LogisticRegression(C=.0001,class_weight='balanced',random_state=seed,solver='liblinear')
                p=model.fit(x[tr],z['y'][tr]).predict_proba(x[te])[:,1]
                if name=='control':
                    ref=aligned(Path('results_fc_probes/tangent')/scheme/'preds/tangent'/f'fold{k}.csv',te)
                    assert np.allclose(p,ref,atol=1e-6)
                output(dest,name,k,z,te,p,dict(seed=seed,C=.0001,threshold=.5,roi=labels,communities=groups.tolist(),
                    sizes=np.bincount(groups).tolist(),network_pairs=np.unique(pair).tolist()))
            print(scheme,k,np.bincount(groups),flush=True)
        print(summarize(dest/'preds',dest/'tables')[['experiment','accuracy','roc_auc']])
if __name__=='__main__':
    with threadpool_limits(limits=1): run()
