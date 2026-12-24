"""Fixed comparisons. Athena CC200 may overlap test subjects at atlas construction."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from training.paired_atlas import root,z,ids,data,digest
from training.fc_probes import spectral,upper_triangle,output,summarize,check_no_leakage
from evaluation.metrics import compute_metrics

def aligned(path,te):
    d=pd.read_csv(path,dtype={'subject_id':str})
    assert np.array_equal(d.subject_id,ids[te]) and np.array_equal(d.y_true,z['y'][te])
    assert np.allclose(d.p_adhd+d.p_healthy_control,1) and np.array_equal(d.predicted_class,d.p_adhd>=.5)
    assert np.allclose(d.p_adhd,d.y_prob) and d.p_adhd.between(0,1).all()
    return d.y_prob.to_numpy()

def run(mode):
    assert mode in ('aal','paired','audit')
    if mode=='aal':
        src=Path('results_nested_grouped')
        record=json.loads((src/'protocol.json').read_text())
        assert record['subject_order']==ids.tolist() and record['data_sha256']==digest(data)
        cov=np.load(src/'connectivity.npz')['shrinkage'].astype(float)
    elif mode=='paired':
        record=json.loads((root/'paired.json').read_text())
        assert list(record['subjects'])==ids.tolist() and record['dataset_sha256']==digest(data)
        cov=np.load(root/'cc200.npy').astype(float)
    if mode!='audit': logs=spectral(cov,np.log)
    rows=[]
    for scheme,source in [('grouped','results_real'),('loso','results_loso')]:
        dest=root/scheme
        dest.mkdir(exist_ok=True)
        split=Path(source,'splits.json').read_text()
        if mode=='aal': (dest/'splits.json').write_text(split)
        assert split==(dest/'splits.json').read_text()
        folds=json.loads(split)['outer']
        check_no_leakage(folds,ids)
        for k,f in enumerate(folds):
            tr,te=np.array(f['train']),np.array(f['test'])
            assert sorted(np.r_[tr,te])==list(range(502))
            if scheme=='loso': assert set(z['site'][tr]).isdisjoint(z['site'][te])
            def saved(name):
                return aligned(dest/'preds'/name/f'fold{k}.csv',te)
            if mode=='audit':
                for name in ['aal','cc200','fusion','mean']:
                    p=saved(name)
                    if name=='mean': assert np.allclose(p,(saved('aal')+saved('cc200'))/2)
                    rows.append(dict(scheme=scheme,model=name,fold=k,site=z['site'][te[0]] if scheme=='loso' else 'mixed',
                        n=len(te),**compute_metrics(z['y'][te],p)))
                continue
            w=spectral(-.5*logs[tr].mean(0),np.exp)
            x=upper_triangle(spectral(w@cov@w,np.log))
            x=StandardScaler().fit(x[tr]).transform(x)
            assert np.isfinite(x).all()
            seed=45+10*k
            def fit(features):
                model=LogisticRegression(C=.0001,solver='liblinear',class_weight='balanced',random_state=seed)
                model.fit(features[tr],z['y'][tr])
                return model.predict_proba(features[te])[:,1]
            def write(name,p,weights):
                output(dest,name,k,z,te,p,dict(seed=seed,C=.0001,threshold=.5,weights=weights,
                    scope='Exploratory. ADHD-200-derived CC200 has possible atlas overlap.' if name!='aal' else 'AAL reference'))
            cache=dest/f'aal{k}.npy'
            if mode=='aal':
                p=fit(x)
                original=aligned(Path('results_fc_probes/tangent')/scheme/'preds/tangent'/f'fold{k}.csv',te)
                assert np.allclose(original,p,atol=1e-6)
                np.save(cache,x.astype('float32'))
                write('aal',p,[1,0])
            else:
                a=np.load(cache)
                # Normalize each block's total training variance to the AAL feature count.
                factor=np.sqrt(a.shape[1]/x.shape[1])
                p=fit(x*factor)
                write('cc200',p,[0,factor])
                fused=np.column_stack([a,x*factor])/np.sqrt(2)
                write('fusion',fit(fused),[1/np.sqrt(2),factor/np.sqrt(2)])
                write('mean',(saved('aal')+p)/2,[.5,.5])
            print(mode,scheme,k,flush=True)
        if mode=='audit':
            from visualizations.plots import curves,confusion
            summary=summarize(dest/'preds',dest/'tables')
            print(scheme,summary[['experiment','accuracy','recall_sensitivity','balanced_accuracy','roc_auc']].to_string(index=False))
            figs=dest/'figures'
            figs.mkdir(exist_ok=True)
            curves(dest/'preds',list(summary.experiment),figs)
            for name in summary.experiment:
                (figs/name).mkdir(exist_ok=True)
                confusion(dest/'preds',name,figs/name)
    if rows: pd.DataFrame(rows).to_csv(root/'verified_metrics.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1): run(sys.argv[1])
